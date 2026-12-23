// ============================================================================
// owl 基础算子族 —— **AWQ-INT4(g32) MoE expert GEMV**（decode 形态，2026-12-05）
//
// 为什么需要：grouped GEMM 在 decode 时用 BM=64 只跑 1 行 token（32~64× 补零），
// 且 down 的 `grid.x = hidden/128` × E 个 CTA 全是小方块。带宽形态应换成
// 「一 warp 一行、16 B/lane、x 行落 shared」。
//
// 语义（与 W4A16 grouped GEMM 逐字同律）:
//   y[t, r] = Σ_k (q[r,k] - zp[r,k/32]) · s[r,k/32] · x[t,k]
//   - 权重 nibble = 无符号 q（0..15，CT `pack_to_int32` 落盘即 q）；
//   - zp 沿 out 8 行/word（LSB 先），`zp = (word >> 4*(r%8)) & 0xF`；
//   - scale = BF16 [rows, cols/32]。
//
// 几何：
//   block = 4 warp（128）；`qsplit = clamp(cols/1024, 1, 4)`（每 lane 16B =
//   32 nibble，一 warp 覆盖 32×32 = 1024 元素）；`rows_per_cta = 4/qsplit`。
//   grid = (ceil(rows / rows_per_cta), n)；block.y = dispatch 行，expert 由
//   `off[E+1]` 二分查出。
//
// 契约：`xe [n, cols] F16` · `off [E+1] F32` · `w [E*rows, cols/2] U8` ·
//       `s [E*rows, groups] BF16` · `zp [E*ceil(rows/8), groups] U32` ·
//       i32 n/rows/cols/groups/e/qsplit · `ye [n, rows] F16`。
//       动态 shared = (cols + cols/32 + 1)×2 B。
// ============================================================================

#include <cuda_fp16.h>
#include <math.h>

#define OWL_W4G_WARPS 4
#define OWL_W4G_LANES 32
#define OWL_W4G_CHUNK 32  // 每 lane 16 B = 32 个 nibble
#define OWL_W4G_XPAD 32
/// **在飞权重块数**（2026-12-11）：1 = 旧形（先算后取）；2 = 现役（算一块、取下一块）；
/// 3 = 主循环一次发两块 load（2 块在飞）。算术逐位不变（同一份 tile 宏）。
#ifndef OWL_W4G_PF
#define OWL_W4G_PF 2
#endif

__device__ __forceinline__ float owl_w4g_bf16(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// warp 内一个 lane 的部分和（两级软件流水）。
__device__ __forceinline__ float owl_w4g_lane_acc(
    const unsigned char* __restrict__ wrow,  // [cols/2]
    const unsigned short* __restrict__ srow, // [groups]
    const unsigned* __restrict__ zrow,       // [groups]（该行所在的 word 行）
    const __half* __restrict__ xs,
    const int cols, const int groups, const int lane, const int q, const int qsplit,
    const int zshift) {
    // 窄矩阵（down: cols=512）用 8 B/lane = 16 nibble，32 lane 正好铺满；
    // 旧 16 B/lane 会让 16 个 lane 的 base 越过 qlen，半 warp 空转。
    if (qsplit == 1 && cols <= 512) {
        const int base = lane * 16;
        if (base >= cols) return 0.0f;
        const uint2 cur = *reinterpret_cast<const uint2*>(wrow + base / 2);
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&cur);
        const int g = base / 32;
        const float sk = owl_w4g_bf16(srow[g]);
        const int z = (int)((zrow[g] >> zshift) & 0xFu);
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lo = (int)(b[i] & 0xF) - z;
            const int hi = (int)(b[i] >> 4) - z;
            const int h = base + 2 * i;
            // **成对读（2026-12-10）**：pad 改 2/32 ⇒ 偏移恒偶、4 B 对齐 ⇒ 一次
            // `__half2` 读替代两次标量 half 读（bank 序仍跨 lane 无冲突：步长 34 half）。
            const __half2 xv = *reinterpret_cast<const __half2*>(&xs[h + ((h >> 5) << 1)]);
            part = __fmaf_rn((float)lo, __low2float(xv), part);
            part = __fmaf_rn((float)hi, __high2float(xv), part);
        }
        return part * sk;
    }

    const int qlen = cols / qsplit;
    const int q0 = q * qlen;
    const int q1 = q0 + qlen;
    const int step = OWL_W4G_LANES * OWL_W4G_CHUNK;
    float acc = 0.0f;
    int base = q0 + lane * OWL_W4G_CHUNK;
    uint4 cur = make_uint4(0, 0, 0, 0);
    if (base < q1) cur = *reinterpret_cast<const uint4*>(wrow + base / 2);
    // 一块的算术（唯一一份：各在飞深度共用 ⇒ 逐位一致）
#define OWL_W4G_TILE(blk, b0)                                                          \
    do {                                                                               \
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&(blk));        \
        const int g = (b0) / OWL_W4G_CHUNK;                                            \
        const float sk = owl_w4g_bf16(srow[g]);                                         \
        const int z = (int)((zrow[g] >> zshift) & 0xFu);                                \
        float part = 0.0f;                                                              \
        _Pragma("unroll") for (int i = 0; i < 16; ++i) {                                \
            const int lo = (int)(b[i] & 0xF) - z;                                       \
            const int hi = (int)(b[i] >> 4) - z;                                        \
            const int h = (b0) + 2 * i;                                                 \
            const __half2 xv = *reinterpret_cast<const __half2*>(&xs[h + ((h >> 5) << 1)]); \
            part = __fmaf_rn((float)lo, __low2float(xv), part);                         \
            part = __fmaf_rn((float)hi, __high2float(xv), part);                        \
        }                                                                               \
        acc = __fmaf_rn(part, sk, acc);                                                 \
    } while (0)

#if OWL_W4G_PF >= 3
    // 两块在飞：一次发 base / base+step 两条 LDG，再各算一块。
    uint4 c0 = make_uint4(0, 0, 0, 0), c1 = make_uint4(0, 0, 0, 0);
    if (base < q1) c0 = *reinterpret_cast<const uint4*>(wrow + base / 2);
    if (base + step < q1) c1 = *reinterpret_cast<const uint4*>(wrow + (base + step) / 2);
    for (; base + step < q1; base += 2 * step) {
        uint4 c2 = make_uint4(0, 0, 0, 0), c3 = make_uint4(0, 0, 0, 0);
        const int nb = base + 2 * step;
        if (nb < q1) c2 = *reinterpret_cast<const uint4*>(wrow + nb / 2);
        if (nb + step < q1) c3 = *reinterpret_cast<const uint4*>(wrow + (nb + step) / 2);
        OWL_W4G_TILE(c0, base);
        OWL_W4G_TILE(c1, base + step);
        c0 = c2;
        c1 = c3;
    }
    if (base < q1) OWL_W4G_TILE(c0, base);
    if (base + step < q1) OWL_W4G_TILE(c1, base + step);
#else
    for (; base < q1; base += step) {
        uint4 nxt = make_uint4(0, 0, 0, 0);
        const int nbase = base + step;
        if (nbase < q1) nxt = *reinterpret_cast<const uint4*>(wrow + nbase / 2);
        OWL_W4G_TILE(cur, base);
        cur = nxt;
    }
#endif
#undef OWL_W4G_TILE
    return acc;
}

// x 行搬进 shared（每 32 half 一个 pad，与 FP8 GEMV 同 swizzle）。
__device__ __forceinline__ void owl_w4g_stage(
    const __half* __restrict__ xrow, __half* xs, const int cols, const int tid,
    const int nthreads) {
    // pad 2/32（2026-12-10）：为 half2 成对读保 4 B 对齐（1/32 会给出奇数 half 偏移）
    for (int j = tid; j < cols; j += nthreads) xs[j + ((j >> 5) << 1)] = xrow[j];
}

extern "C" __global__ void owl_moe_expert_gemv_w4a16_f16(
    const __half* __restrict__ xe,        // [n, cols]
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups] int4-packed
    const int n, const int rows, const int cols, const int groups, const int e,
    const int qsplit, const int rpw, __half* __restrict__ ye) {
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);
    __shared__ float red[OWL_W4G_WARPS * 8];

    const int r = (int)blockIdx.y;
    if (r >= n) return;
    int lo = 0, hi = e;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)off[mid] <= r) lo = mid; else hi = mid;
    }
    const int ex = lo;
    if ((float)r >= off[ex + 1]) return;

    // blockDim.y = 每个 CTA 的「warp 行组」数；一行组 = 4 个 warp
    // （qsplit=1 时 4 行）。增大 y 减少 CTA 数并摊薄 xe 行重复搬。
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rows_per_row = OWL_W4G_WARPS / qsplit;
    const int rows_per_cta = rows_per_row * (int)blockDim.y * rpw;
    const int row0 = (int)blockIdx.x * rows_per_cta;
    const int stid = tid + (int)threadIdx.y * (int)blockDim.x;
    const int snthreads = (int)(blockDim.x * blockDim.y);

    owl_w4g_stage(xe + (size_t)r * cols, xs, cols, stid, snthreads);
    __syncthreads();

    const int row_local = (int)threadIdx.y * rows_per_row + warp / qsplit;
    const int q = warp % qsplit;
    const int row_base = row0 + row_local * rpw;
    for (int k = 0; k < rpw; ++k) {
        const int row = row_base + k;
        if (row >= rows) break;
        const size_t bank_row = (size_t)ex * (size_t)rows + (size_t)row;
        // zp 的打包行号是 **expert 内**的 out 行（每 8 行一字）
        const unsigned* zrow =
            zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
            (size_t)(row >> 3) * (size_t)groups;
        float acc = owl_w4g_lane_acc(w + bank_row * (size_t)(cols / 2),
                                     s + bank_row * (size_t)groups, zrow, xs, cols, groups,
                                     lane, q, qsplit, 4 * (row & 7));
#pragma unroll
        for (int off2 = 16; off2 > 0; off2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off2);
        if (qsplit == 1) {
            if (lane == 0) ye[(size_t)r * rows + row] = __float2half(acc);
        } else if (lane == 0) {
            red[row_local * qsplit + q] = acc;
        }
        if (qsplit == 1) continue;
        __syncthreads();
        if (tid < rows_per_cta) {
            const int rr = row0 + tid;
            if (rr < rows) {
                float sum = 0.0f;
                for (int i = 0; i < qsplit; ++i) sum += red[tid * qsplit + i];
                ye[(size_t)r * rows + rr] = __float2half(sum);
            }
        }
        __syncthreads();
    }
}

/// A 行越界计数（`src_row` 上界门量具）
__device__ unsigned g_gsrc_bad_row = 0;

extern "C" __global__ void owl_moe_expert_gemv_w4a16_gsrc_f16(
    const __half* __restrict__ xe,        // [T, cols]（本档 = token 序，行由 src_row 取）
    const float* __restrict__ off,        // [E+1]
    const float* __restrict__ src_row,    // [n]（token 行号；gather 折进）
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups] int4-packed
    const int n, const int rows, const int cols, const int groups, const int e,
    const int qsplit, const int rpw, __half* __restrict__ ye) {
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);
    __shared__ float red[OWL_W4G_WARPS * 8];

    const int r = (int)blockIdx.y;
    if (r >= n) return;
    int lo = 0, hi = e;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)off[mid] <= r) lo = mid; else hi = mid;
    }
    const int ex = lo;
    if ((float)r >= off[ex + 1]) return;

    // blockDim.y = 每个 CTA 的「warp 行组」数；一行组 = 4 个 warp
    // （qsplit=1 时 4 行）。增大 y 减少 CTA 数并摊薄 xe 行重复搬。
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rows_per_row = OWL_W4G_WARPS / qsplit;
    const int rows_per_cta = rows_per_row * (int)blockDim.y * rpw;
    const int row0 = (int)blockIdx.x * rows_per_cta;
    const int stid = tid + (int)threadIdx.y * (int)blockDim.x;
    const int snthreads = (int)(blockDim.x * blockDim.y);

    {
        // **A 行上界门**（2026-12-16 越界案）：`src_row` 是**设备侧数据**
        // （`disp` 的 token 段），核里没有 token 行数可判 —— 但 `src_row[r]`
        // 必 < 行数 ≤ n（entries = T·K），所以 `>= n` 一定是坏的。坏行会变成
        // `xe + row*cols` 的天文地址（FAULT_PDE 现场）。
        const int rr = (int)src_row[r];
        if (r >= 0 && (rr < 0 || rr >= n)) {
            if (atomicAdd(&g_gsrc_bad_row, 1u) < 8u) {
                printf("[moe-gsrc] src_row 越界: r=%d val=%d (n=%d rows=%d cols=%d)\n",
                       r, rr, n, rows, cols);
            }
            return;
        }
    }
    owl_w4g_stage(xe + (size_t)(int)src_row[r] * cols, xs, cols, stid, snthreads);
    __syncthreads();

    const int row_local = (int)threadIdx.y * rows_per_row + warp / qsplit;
    const int q = warp % qsplit;
    const int row_base = row0 + row_local * rpw;
    for (int k = 0; k < rpw; ++k) {
        const int row = row_base + k;
        if (row >= rows) break;
        const size_t bank_row = (size_t)ex * (size_t)rows + (size_t)row;
        // zp 的打包行号是 **expert 内**的 out 行（每 8 行一字）
        const unsigned* zrow =
            zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
            (size_t)(row >> 3) * (size_t)groups;
        float acc = owl_w4g_lane_acc(w + bank_row * (size_t)(cols / 2),
                                     s + bank_row * (size_t)groups, zrow, xs, cols, groups,
                                     lane, q, qsplit, 4 * (row & 7));
#pragma unroll
        for (int off2 = 16; off2 > 0; off2 >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off2);
        if (qsplit == 1) {
            if (lane == 0) ye[(size_t)r * rows + row] = __float2half(acc);
        } else if (lane == 0) {
            red[row_local * qsplit + q] = acc;
        }
        if (qsplit == 1) continue;
        __syncthreads();
        if (tid < rows_per_cta) {
            const int rr = row0 + tid;
            if (rr < rows) {
                float sum = 0.0f;
                for (int i = 0; i < qsplit; ++i) sum += red[tid * qsplit + i];
                ye[(size_t)r * rows + rr] = __float2half(sum);
            }
        }
        __syncthreads();
    }
}

/// **gate|up|SiLU 单发 GEMV（decode T=1 的 gsrc 档）**：与
/// `gate gsrc GEMV + up gsrc GEMV + owl_silu_and_mul_f16` **逐位相同**。
/// 同一个 warp 行先算 gate 再算 up（同一 `owl_w4g_lane_acc` 累加/归约序），
/// lane0 用与 silu_mul 核相同的 f16 舍入 → f32 silu·up → f16 写入；
/// x 行只 stage 一次、三发并一发（生产 decode 40 层/步）。
extern "C" __global__ void owl_moe_expert_gemv_w4a16_gsrc_gu_silu_f16(
    const __half* __restrict__ xe,        // [T, cols]（token 序，行由 src_row 取）
    const float* __restrict__ off,        // [E+1]
    const float* __restrict__ src_row,    // [n]（entry → token 行）
    const unsigned char* __restrict__ wg, // [E*rows, cols/2]
    const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg,
    const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su,
    const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    const int rpw, __half* __restrict__ ye) {
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);

    const int r = (int)blockIdx.y;
    if (r >= n) return;
    int lo = 0, hi = e;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)off[mid] <= r) lo = mid; else hi = mid;
    }
    const int ex = lo;
    if ((float)r >= off[ex + 1]) return;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // qsplit == 1（driver 恒为 1）：4 warp × blockDim.y，每 warp 串行 rpw 行。
    const int rows_per_cta = 4 * (int)blockDim.y * rpw;
    const int row0 = (int)blockIdx.x * rows_per_cta;
    const int stid = tid + (int)threadIdx.y * (int)blockDim.x;
    const int snthreads = (int)(blockDim.x * blockDim.y);
    {
        const int rr = (int)src_row[r];
        if (r >= 0 && (rr < 0 || rr >= n)) {
            if (atomicAdd(&g_gsrc_bad_row, 1u) < 8u) {
                printf("[moe-gsrc-gu] src_row 越界: r=%d val=%d (n=%d rows=%d cols=%d)\n",
                       r, rr, n, rows, cols);
            }
            return;
        }
    }
    owl_w4g_stage(xe + (size_t)(int)src_row[r] * cols, xs, cols, stid, snthreads);
    __syncthreads();

    const int row_local = (int)threadIdx.y * 4 + warp;
    const int row_base = row0 + row_local * rpw;
    for (int k = 0; k < rpw; ++k) {
        const int row = row_base + k;
        if (row >= rows) break;
        const size_t bank_row = (size_t)ex * (size_t)rows + (size_t)row;
        const unsigned* zrow_g =
            zg + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
            (size_t)(row >> 3) * (size_t)groups;
        const unsigned* zrow_u =
            zu + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
            (size_t)(row >> 3) * (size_t)groups;
        const int zshift = 4 * (row & 7);
        float acc_g = owl_w4g_lane_acc(wg + bank_row * (size_t)(cols / 2),
                                       sg + bank_row * (size_t)groups, zrow_g, xs, cols,
                                       groups, lane, 0, 1, zshift);
        float acc_u = owl_w4g_lane_acc(wu + bank_row * (size_t)(cols / 2),
                                       su + bank_row * (size_t)groups, zrow_u, xs, cols,
                                       groups, lane, 0, 1, zshift);
#pragma unroll
        for (int off2 = 16; off2 > 0; off2 >>= 1) {
            acc_g += __shfl_down_sync(0xffffffffu, acc_g, off2);
            acc_u += __shfl_down_sync(0xffffffffu, acc_u, off2);
        }
        if (lane == 0) {
            const __half gh = __float2half(acc_g);
            const __half uh = __float2half(acc_u);
            const float g = __half2float(gh);
            const float u = __half2float(uh);
            ye[(size_t)r * rows + row] = __float2half((g / (1.0f + expf(-g))) * u);
        }
    }
}
