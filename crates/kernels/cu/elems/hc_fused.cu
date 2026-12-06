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
#include <cstdint>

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
