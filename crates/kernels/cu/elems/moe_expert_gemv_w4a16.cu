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

#define OWL_W4G_WARPS 4
#define OWL_W4G_LANES 32
#define OWL_W4G_CHUNK 32  // 每 lane 16 B = 32 个 nibble
#define OWL_W4G_XPAD 32
// down+combine 单核的每 warp 行数上限（驱动侧 rpw ≤ 4）
#define OWL_DC_RPW_MAX 4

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
    for (; base < q1; base += step) {
        uint4 nxt = make_uint4(0, 0, 0, 0);
        const int nbase = base + step;
        if (nbase < q1) nxt = *reinterpret_cast<const uint4*>(wrow + nbase / 2);
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&cur);
        const int g = base / OWL_W4G_CHUNK;
        const float sk = owl_w4g_bf16(srow[g]);
        const int z = (int)((zrow[g] >> zshift) & 0xFu);
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int lo = (int)(b[i] & 0xF) - z;
            const int hi = (int)(b[i] >> 4) - z;
            const int h = base + 2 * i;
            // **成对读（2026-12-10）**：pad 改 2/32 ⇒ 偏移恒偶、4 B 对齐 ⇒ 一次
            // `__half2` 读替代两次标量 half 读（bank 序仍跨 lane 无冲突：步长 34 half）。
            const __half2 xv = *reinterpret_cast<const __half2*>(&xs[h + ((h >> 5) << 1)]);
            part = __fmaf_rn((float)lo, __low2float(xv), part);
            part = __fmaf_rn((float)hi, __high2float(xv), part);
        }
        acc = __fmaf_rn(part, sk, acc);
        cur = nxt;
    }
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

// ============================================================================
// **down + combine 单核**（2026-12-10 F5；Qwen4 decode/verify）
//
// 旧链两发：
//   ① `owl_moe_expert_gemv_w4a16`：grid=(rows 瓦片, entries)，写 `ye[pos, :]`
//      ⇒ [T·K, H] 一次全局往返；
//   ② `owl_moe_combine_f16`：grid=(T, H 瓦片)，每 token 按 j=0..K-1 读 8 个
//      entry 行做 `acc += w_j · f16(ye[pos_j])`。
//
// **并行轴重构**（不是"epilogue 搬家"）：本核 grid=(rows 瓦片, **token**)，把
// combine 的归约域整个搬进 CTA —— 一个 CTA 同时拥有「某 token 的全部 K 个
// entry」的同一 rows 瓦片，于是
//   - `[T·K, H]` 中间张量**不再落盘**（写一次即最终结果）；
//   - 权重字节不变（仍按 entry 读同一批行，K=8 时 4MB/L2 可容纳）；
//   - 累加序与 `owl_moe_combine_f16` **同为 j 升序 f32**，且 GEMM 仍逐 entry
//     走 `owl_w4g_lane_acc` + warp 归约（同式）⇒ **逐位一致**。
//
// 契约：`disp [3n]`（n = t·k；`disp[n+pos]` = 该 entry 的权重，
//       `disp[2n + tok·k + j]` = token tok 的第 j 个 entry 位置）、`off [E+1]`。
// 只接 `qsplit == 1`（窄 cols；driver 资格门保证）。
// ============================================================================
extern "C" __global__ void owl_moe_expert_down_combine_w4a16_f16(
    const __half* __restrict__ xe,        // [n, cols]（dispatch 序）
    const float* __restrict__ off,        // [E+1]
    const float* __restrict__ disp,       // [3n]
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups]
    const int n, const int t, const int k,
    const int rows, const int cols, const int groups, const int e,
    const int rpw, __half* __restrict__ y) {
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);

    const int tok = (int)blockIdx.y;
    if (tok >= t) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rows_per_row = OWL_W4G_WARPS;          // qsplit == 1
    const int rows_per_cta = rows_per_row * (int)blockDim.y * rpw;
    const int row0 = (int)blockIdx.x * rows_per_cta;
    const int row_local = (int)threadIdx.y * rows_per_row + warp;
    const int stid = tid + (int)threadIdx.y * (int)blockDim.x;
    const int snthreads = (int)(blockDim.x * blockDim.y);

    float comb[OWL_DC_RPW_MAX];
#pragma unroll
    for (int i = 0; i < OWL_DC_RPW_MAX; ++i) comb[i] = 0.0f;

    for (int j = 0; j < k; ++j) {
        const int pos = (int)disp[2 * n + tok * k + j];
        const float wj = disp[n + pos];
        // 该 entry 的专家（dispatch 序按 expert 分块 ⇒ 二分）
        int lo = 0, hi = e;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if ((int)off[mid] <= pos) lo = mid; else hi = mid;
        }
        const int ex = lo;
        if ((float)pos >= off[ex + 1]) continue;

        __syncthreads();  // 上一轮的 xs 读完
        owl_w4g_stage(xe + (size_t)pos * cols, xs, cols, stid, snthreads);
        __syncthreads();

        for (int kk = 0; kk < rpw; ++kk) {
            const int row = row0 + row_local * rpw + kk;
            if (row >= rows) break;
            const size_t bank_row = (size_t)ex * (size_t)rows + (size_t)row;
            const unsigned* zrow =
                zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
                (size_t)(row >> 3) * (size_t)groups;
            float acc = owl_w4g_lane_acc(w + bank_row * (size_t)(cols / 2),
                                         s + bank_row * (size_t)groups, zrow, xs,
                                         cols, groups, lane, 0, 1, 4 * (row & 7));
#pragma unroll
            for (int off2 = 16; off2 > 0; off2 >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off2);
            if (lane == 0) {
                // 旧链：down 先落 f16，combine 再读 f16 ⇒ 这里同样先舍一次
                const __half y16 = __float2half(acc);
                comb[kk] += wj * __half2float(y16);
            }
        }
    }

    if (lane == 0) {
        for (int kk = 0; kk < rpw && kk < OWL_DC_RPW_MAX; ++kk) {
            const int row = row0 + row_local * rpw + kk;
            if (row < rows) y[(size_t)tok * rows + row] = __float2half(comb[kk]);
        }
    }
}
