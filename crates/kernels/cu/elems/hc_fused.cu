// ============================================================================
// Qwen4 Hyper-Connection 层融合（2026-12-06）
//
// ① owl_hc_norm_concat_f16
//    4 条 stream 各自 group RMSNorm×(1+w)，直接写进同一个 [T, 4H] 缓冲。
//    旧链 = 4×rmsnorm + concat_cols = 5 个 kernel、5 份全局中间；本核
//    1 个 kernel、4 个 block/token，输出布局就是 down 矩阵要的列序。
//
// ② owl_hc_combine4_f16
//    out[c] = stream[c] + block_out ⊙ injection[c,t]（c=0..3）
//    `injection` 是 [HC,T] 标量表（2026-12-09 起；旧版是 [HC,T,H] 平面）。
//    旧链 = 4×mul + 4×add = 8 个 kernel；本核一次写 [4,T,H]。
// ============================================================================
#include <cuda_fp16.h>

// ============================================================================
// HC 融合核的 **normed → q8_1 侧输出**（2026-12-22）
//
// `owl_hc_norm_concat_quant_f16` / `owl_hc_combine_norm_quant_f16` 在写 normed
// 的同时把同一份 f16 值量化成 MMVQ 的 `block_q8_1`（36B：half2 d,s + 32 int8）。
// 省掉随后 `owl_gguf_quant_act_f16` 一发（80 发/轮）。
//
// 8 个连续元素/线程、4 线程一组 = 32 元素块（H=2048, block=256 恰好一趟）。
// 归约树严格复现 `owl_gguf_quant_act_f16` 的 32-lane xor 树：
//   - offset16 ↔ 组内线程 sub^2（flip bit1）
//   - offset8  ↔ sub^1（flip bit0）
//   - offset4/2/1 ↔ 本线程 8 元素数组的 e^4/e^2/e^1
// 故 d / sum / q 与两发链逐字节相同（门 = 对拍）。
// ============================================================================
struct OwlHcQ81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(OwlHcQ81) == 36, "q8_1 block 必须 36 B");

__device__ __forceinline__ void owl_hc_quant8_store(
    const __half * __restrict__ oh, void * __restrict__ xq, int token, int c, int H,
    int tid) {
    float x[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = __half2float(oh[e]);
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(x[e]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 32));
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = x[e] + __shfl_xor_sync(0xffffffffu, x[e], 2, 32);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = v[e] + __shfl_xor_sync(0xffffffffu, v[e], 1, 32);
    }
    const float q0 = (v[0] + v[4]) + (v[2] + v[6]);
    const float q1 = (v[1] + v[5]) + (v[3] + v[7]);
    const float sum = q0 + q1;
    const float d = amax / 127.0f;
    const int sub = tid & 3;
    const int blk = (tid >> 2);  // H=2048: 每线程仅一趟 ⇒ col/32 == tid/4
    OwlHcQ81 * y = reinterpret_cast<OwlHcQ81 *>(xq) +
                   (size_t) token * (size_t) (4 * H / 32) +
                   (size_t) c * (size_t) (H / 32) + blk;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        y->qs[sub * 8 + e] = amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(x[e] / d);
    }
    if (sub == 0) {
        reinterpret_cast<__half &>(y->ds.x) = __float2half(d);
        reinterpret_cast<__half &>(y->ds.y) = __float2half(sum);
    }
}

// ---- 4 stream norm：grid=(T,4)，block=256；dynamic smem = warps*4 B ----
extern "C" __global__ void owl_hc_norm_concat_f16(
    const __half* __restrict__ s0,
    const __half* __restrict__ s1,
    const __half* __restrict__ s2,
    const __half* __restrict__ s3,
    const __half* __restrict__ alpha,
    const int T, const int H, const int hc,
    const float eps,
    __half* __restrict__ out) {
    extern __shared__ float smem[];
    const int c = (int)blockIdx.y;
    if (c >= hc || hc != 4) __trap();
    const int t = (int)blockIdx.x;
    const __half* x = (c == 0) ? s0 : (c == 1) ? s1 : (c == 2) ? s2 : s3;
    const __half* a = alpha + (size_t)c * H;
    __half* y = out + (size_t)t * (hc * H) + (size_t)c * H;
    const __half* xin = x + (size_t)t * H;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    constexpr int VEC = 8;  // half
    float local = 0.0f;
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xin + col);
            const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const float v = __half2float(h[e]);
                local += v * v;
            }
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float v = __half2float(xin[col]);
            local += v * v;
        }
    }
    // warp 内 xor 归约 + 每 warp 一槽（与 rmsnorm.cu 同式）
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xffffffffu, local, off);
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local;
    __syncthreads();
    if ((tid >> 5) == 0) {
        const int nw = (stride + 31) >> 5;
        float v = ((tid & 31) < nw) ? smem[tid & 31] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if ((tid & 31) == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(smem[0] / (float)H + eps);
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xin + col);
            const __half* h = reinterpret_cast<const __half*>(&raw);
            uint4 o;
            __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const float w = 1.0f + __half2float(a[col + e]);
                oh[e] = __float2half(__half2float(h[e]) * inv * w);
            }
            *reinterpret_cast<uint4*>(y + col) = o;
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float w = 1.0f + __half2float(a[col]);
            y[col] = __float2half(__half2float(xin[col]) * inv * w);
        }
    }
}

extern "C" __global__ void owl_hc_norm_concat_quant_f16(
    const __half* __restrict__ s0,
    const __half* __restrict__ s1,
    const __half* __restrict__ s2,
    const __half* __restrict__ s3,
    const __half* __restrict__ alpha,
    void * __restrict__ xq,
    const int T, const int H, const int hc,
    const float eps,
    __half* __restrict__ out) {
    extern __shared__ float smem[];
    const int c = (int)blockIdx.y;
    if (c >= hc || hc != 4) __trap();
    if ((H % 2048) != 0) __trap();  // block=256×VEC=8：整趟才能严格复现归约树
    const int t = (int)blockIdx.x;
    const __half* x = (c == 0) ? s0 : (c == 1) ? s1 : (c == 2) ? s2 : s3;
    const __half* a = alpha + (size_t)c * H;
    __half* y = out + (size_t)t * (hc * H) + (size_t)c * H;
    const __half* xin = x + (size_t)t * H;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    constexpr int VEC = 8;  // half
    float local = 0.0f;
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xin + col);
            const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const float v = __half2float(h[e]);
                local += v * v;
            }
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float v = __half2float(xin[col]);
            local += v * v;
        }
    }
    // warp 内 xor 归约 + 每 warp 一槽（与 rmsnorm.cu 同式）
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xffffffffu, local, off);
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local;
    __syncthreads();
    if ((tid >> 5) == 0) {
        const int nw = (stride + 31) >> 5;
        float v = ((tid & 31) < nw) ? smem[tid & 31] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if ((tid & 31) == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(smem[0] / (float)H + eps);
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xin + col);
            const __half* h = reinterpret_cast<const __half*>(&raw);
            uint4 o;
            __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const float w = 1.0f + __half2float(a[col + e]);
                oh[e] = __float2half(__half2float(h[e]) * inv * w);
            }
            *reinterpret_cast<uint4*>(y + col) = o;
            owl_hc_quant8_store(oh, xq, t, c, H, tid);
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float w = 1.0f + __half2float(a[col]);
            y[col] = __float2half(__half2float(xin[col]) * inv * w);
        }
    }
}


// ---- 4 stream combine：grid=(ceil(T*H/512),4)，block=256，每线程 half2 ----
extern "C" __global__ void owl_hc_combine4_f16(
    const __half* __restrict__ s0,
    const __half* __restrict__ s1,
    const __half* __restrict__ s2,
    const __half* __restrict__ s3,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inj,   // [HC, T]（每 (c,token) 一个标量）
    const int T, const int H, const int hc,
    __half* __restrict__ out) {
    const int c = (int)blockIdx.y;
    if (c >= hc || hc != 4) __trap();
    const int plane = T * H;
    const __half* s = (c == 0) ? s0 : (c == 1) ? s1 : (c == 2) ? s2 : s3;
    const __half* inrow = inj + (size_t)c * T;   // 本 stream 的 [T] 标量行
    __half* y = out + (size_t)c * plane;
    const int base = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 2;
    if (base + 1 < plane) {
        const __half2 sv = *reinterpret_cast<const __half2*>(s + base);
        const __half2 bv = *reinterpret_cast<const __half2*>(block_out + base);
        const float ivs = __half2float(inrow[base / H]);
        const __half2 iv = __floats2half2_rn(ivs, ivs);
        const float2 sf = __half22float2(sv);
        const float2 bf = __half22float2(bv);
        const float2 in = __half22float2(iv);
        // 旧链 = mul 核(f16 舍入) + add 核(f16 舍入) ⇒ 这里显式先铸积。
        const __half2 prod = __floats2half2_rn(bf.x * in.x, bf.y * in.y);
        const float2 pf = __half22float2(prod);
        *reinterpret_cast<__half2*>(y + base) =
            __floats2half2_rn(sf.x + pf.x, sf.y + pf.y);
    } else if (base < plane) {
        const float sf = __half2float(s[base]);
        const float bf = __half2float(block_out[base]);
        const float in = __half2float(inrow[base / H]);
        const __half prod = __float2half(bf * in);
        y[base] = __float2half(sf + __half2float(prod));
    }
}

// ============================================================================
// ③ `owl_hc_combine_norm_f16` —— **combine4 + norm_concat 单核**（F1a，2026-12-10）
//
// 旧链两发（每个 HC 边界一对）：
//   ① `owl_hc_combine4_f16`：`res[c] = f16(s_c + f16(f16(block_out)·f16(inj[c,t])))`
//      ⇒ 写 [4,T,H]（T=8 时 128 KB），
//   ② `owl_hc_norm_concat_f16`：把 res[c] 整行读回来做 group RMSNorm×(1+α)
//      ⇒ 写 normed [T,4H]。
// 本核：grid=(T,4) —— 一个 CTA 拥有 (token, stream) 的**整行** ⇒ combine 的结果
// 留在寄存器里直接做归约，res 仍写回（下游 combine 还要它），normed 顺带写出。
//
// 逐位要点（与两个旧核**同式**）：
//   - combine：prod 先铸 f16、再相加铸 f16（旧链的两次舍入）；
//   - norm：Σv² 按 (col = tid·8, +stride·8) 次序 f32 累加 → warp xor 归约 →
//     smem 每 warp 一槽 → warp0 再 xor → `inv = rsqrtf(Σ/H + eps)`；
//     写 = `f16( f16(combined) · inv · (1+α) )`。
// 前提：`hc == 4`、`H % 8 == 0`；block = 256（归约树与旧核同 blockDim）。
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
owl_hc_combine_norm_f16(
    const __half* __restrict__ s0,
    const __half* __restrict__ s1,
    const __half* __restrict__ s2,
    const __half* __restrict__ s3,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inj,     // [HC, T]
    const __half* __restrict__ alpha,   // [HC*H]（norm 权重，逐 stream 段）
    const int T, const int H, const int hc,
    const float eps,
    __half* __restrict__ res_out,       // [HC, T, H]（inout：combine 结果照写）
    __half* __restrict__ out) {         // [T, HC*H]（normed）
    extern __shared__ float smem[];
    const int c = (int)blockIdx.y;
    if (c >= hc || hc != 4) __trap();
    const int t = (int)blockIdx.x;
    const __half* s = (c == 0) ? s0 : (c == 1) ? s1 : (c == 2) ? s2 : s3;
    const __half* inrow = inj + (size_t)c * T;
    __half* res = res_out + (size_t)c * (size_t)T * (size_t)H;
    __half* y = out + (size_t)t * (size_t)(hc * H) + (size_t)c * H;
    const __half* a = alpha + (size_t)c * H;
    const __half* xin = s + (size_t)t * H;
    const __half* bin = block_out + (size_t)t * H;
    const float iv = __half2float(inrow[t]);

    const int tid = (int)threadIdx.x;
    const int stride = blockDim.x;
    constexpr int VEC = 8;
    // 单趟：combine（两次 f16 舍入）→ 写 res → 累加 Σv²
    __half hold[VEC];
    float local = 0.0f;
    int nchunks = 0;
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 sraw = *reinterpret_cast<const uint4*>(xin + col);
            const uint4 braw = *reinterpret_cast<const uint4*>(bin + col);
            const __half* hs = reinterpret_cast<const __half*>(&sraw);
            const __half* hb = reinterpret_cast<const __half*>(&braw);
            uint4 o;
            __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const __half prod = __float2half(__half2float(hb[e]) * iv);
                oh[e] = __float2half(__half2float(hs[e]) + __half2float(prod));
                const float v = __half2float(oh[e]);
                local += v * v;
            }
            *reinterpret_cast<uint4*>(res + (size_t)t * H + col) = o;
            if (nchunks == 0) {
#pragma unroll
                for (int e = 0; e < VEC; ++e) hold[e] = oh[e];
            }
            ++nchunks;
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const __half prod = __float2half(__half2float(bin[col]) * iv);
            const __half v = __float2half(__half2float(xin[col]) + __half2float(prod));
            res[(size_t)t * H + col] = v;
            local += __half2float(v) * __half2float(v);
        }
        nchunks = 99;  // 非 8 对齐 ⇒ 第二趟重读
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xffffffffu, local, off);
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local;
    __syncthreads();
    if ((tid >> 5) == 0) {
        const int nw = (stride + 31) >> 5;
        float v = ((tid & 31) < nw) ? smem[tid & 31] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if ((tid & 31) == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(smem[0] / (float)H + eps);
    if ((H % VEC) == 0) {
        {
            for (int col = tid * VEC; col < H; col += stride * VEC) {
                const uint4 raw = *reinterpret_cast<const uint4*>(res + (size_t)t * H + col);
                const __half* h = reinterpret_cast<const __half*>(&raw);
                uint4 o;
                __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    const float w = 1.0f + __half2float(a[col + e]);
                    oh[e] = __float2half(__half2float(h[e]) * inv * w);
                }
                *reinterpret_cast<uint4*>(y + col) = o;
            }
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float w = 1.0f + __half2float(a[col]);
            y[col] = __float2half(__half2float(res[(size_t)t * H + col]) * inv * w);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
owl_hc_combine_norm_quant_f16(
    const __half* __restrict__ s0,
    const __half* __restrict__ s1,
    const __half* __restrict__ s2,
    const __half* __restrict__ s3,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inj,     // [HC, T]
    const __half* __restrict__ alpha,   // [HC*H]（norm 权重，逐 stream 段）
    const int T, const int H, const int hc,
    const float eps,
    __half* __restrict__ res_out,       // [HC, T, H]（inout：combine 结果照写）
    void * __restrict__ xq,             // [T, 4H/32] q8_1（MMVQ 侧输出）
    __half* __restrict__ out) {         // [T, HC*H]（normed）
    extern __shared__ float smem[];
    const int c = (int)blockIdx.y;
    if (c >= hc || hc != 4) __trap();
    if ((H % 2048) != 0) __trap();
    const int t = (int)blockIdx.x;
    const __half* s = (c == 0) ? s0 : (c == 1) ? s1 : (c == 2) ? s2 : s3;
    const __half* inrow = inj + (size_t)c * T;
    __half* res = res_out + (size_t)c * (size_t)T * (size_t)H;
    __half* y = out + (size_t)t * (size_t)(hc * H) + (size_t)c * H;
    const __half* a = alpha + (size_t)c * H;
    const __half* xin = s + (size_t)t * H;
    const __half* bin = block_out + (size_t)t * H;
    const float iv = __half2float(inrow[t]);

    const int tid = (int)threadIdx.x;
    const int stride = blockDim.x;
    constexpr int VEC = 8;
    // 单趟：combine（两次 f16 舍入）→ 写 res → 累加 Σv²
    __half hold[VEC];
    float local = 0.0f;
    int nchunks = 0;
    if ((H % VEC) == 0) {
        for (int col = tid * VEC; col < H; col += stride * VEC) {
            const uint4 sraw = *reinterpret_cast<const uint4*>(xin + col);
            const uint4 braw = *reinterpret_cast<const uint4*>(bin + col);
            const __half* hs = reinterpret_cast<const __half*>(&sraw);
            const __half* hb = reinterpret_cast<const __half*>(&braw);
            uint4 o;
            __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
            for (int e = 0; e < VEC; ++e) {
                const __half prod = __float2half(__half2float(hb[e]) * iv);
                oh[e] = __float2half(__half2float(hs[e]) + __half2float(prod));
                const float v = __half2float(oh[e]);
                local += v * v;
            }
            *reinterpret_cast<uint4*>(res + (size_t)t * H + col) = o;
            if (nchunks == 0) {
#pragma unroll
                for (int e = 0; e < VEC; ++e) hold[e] = oh[e];
            }
            ++nchunks;
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const __half prod = __float2half(__half2float(bin[col]) * iv);
            const __half v = __float2half(__half2float(xin[col]) + __half2float(prod));
            res[(size_t)t * H + col] = v;
            local += __half2float(v) * __half2float(v);
        }
        nchunks = 99;  // 非 8 对齐 ⇒ 第二趟重读
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_xor_sync(0xffffffffu, local, off);
    }
    if ((tid & 31) == 0) smem[tid >> 5] = local;
    __syncthreads();
    if ((tid >> 5) == 0) {
        const int nw = (stride + 31) >> 5;
        float v = ((tid & 31) < nw) ? smem[tid & 31] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if ((tid & 31) == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(smem[0] / (float)H + eps);
    if ((H % VEC) == 0) {
        {
            for (int col = tid * VEC; col < H; col += stride * VEC) {
                const uint4 raw = *reinterpret_cast<const uint4*>(res + (size_t)t * H + col);
                const __half* h = reinterpret_cast<const __half*>(&raw);
                uint4 o;
                __half* oh = reinterpret_cast<__half*>(&o);
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    const float w = 1.0f + __half2float(a[col + e]);
                    oh[e] = __float2half(__half2float(h[e]) * inv * w);
                }
                *reinterpret_cast<uint4*>(y + col) = o;
                owl_hc_quant8_store(oh, xq, t, c, H, tid);
            }
        }
    } else {
        for (int col = tid; col < H; col += stride) {
            const float w = 1.0f + __half2float(a[col]);
            y[col] = __float2half(__half2float(res[(size_t)t * H + col]) * inv * w);
        }
    }
}
