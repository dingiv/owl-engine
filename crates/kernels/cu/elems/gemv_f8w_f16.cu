// ============================================================================
// owl 基础算子族 —— **FP8(e4m3) 块缩放 W8A16 GEMV**（decode 形态，2026-12-04）
//
// 为什么需要它：`gemm_f8w_a16_tc_mt` 的 grid 是 `(rows/128, tokens/64)`，
// decode（tokens=1）时只有 `rows/128` 个 CTA —— [1024,2048] 实测 127 µs
// ≈ 16 GB/s（3090 Ti 峰值 936 GB/s）。带宽形态必须换：
// 一 warp 一行、16 B/lane、x 行落 shared（块内共用）、fp32 累加 + warp 归约。
//
// ## 几何：4 warp/CTA，`qsplit` 个 warp 切一行的 K
// `block = 128`；每 CTA 管 `4/qsplit` 行，`(row_local, q) = (warp/qsplit, warp%qsplit)`：
//
// - `qsplit = 4`（cols ≥ 2048）：1 行/CTA，K 四等分，shared 固定序归约；
// - `qsplit = 2`：2 行/CTA；
// - `qsplit = 1`（cols ≤ 512）：4 行/CTA，一 warp 一行，无归约。
//
// 为什么按 cols 选（实测 m=1）：
//   - 一律 4 切：[1024×2048] 279 GB/s（7.5 µs）但 [2048×512] 退化到 107 GB/s
//     （每片只有 128 元素 ⇒ 32 lane 里只有 8 个有活）；
//   - 每 warp 至少要能铺满 32×16 = 512 元素 ⇒ `qsplit = min(4, cols/512)`。
//
// 另外两个已实测的形态（[1024×2048] m=1）：8 warp/CTA 一行一 warp（128 CTA）
// 182 GB/s；4 warp/CTA 一行一 warp（256 CTA）198 GB/s —— 都低于按 K 切分。
//
// ## 两个入口
// - `owl_gemv_f8w_f16`：普通矩阵 `[rows, cols]`，grid = (行块, tokens)；
// - `owl_moe_expert_gemv_f8w_f16`：**expert bank** `[E*rows, cols]`，
//   grid = (行块, n)，block.y = **dispatch 行**，expert 由 `off[E+1]` 二分查出。
//   语义 = 对每个 dispatch 行做一次单 token GEMV（decode 时每个 expert
//   通常只有 1~2 个 token，MT GEMM 的 BM=64 补零浪费 30~60×）。
//
// ## 语义（与 GEMM 版逐字同律）
//   y[token, r] = Σ_k e4m3(w[r,k]) · s[r/128, k/128] · x[token, k]
// 块缩放按 `base >> 7` 取（16 元素 chunk 整除 128 ⇒ 永不跨 scale 块）。
//
// 契约：`w [rows, cols] U8(e4m3)` · `s [ceil(rows/128), nkb] f32` ·
//       `x [tokens, cols] f16` · i32 rows/cols/tokens/nkb/qsplit · `y [tokens, rows] f16`。
// 动态 shared = (cols + cols/32 + 1)×2 B（x 行，**每 32 half 一个 pad**）。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define OWL_F8G_WARPS 4
#define OWL_F8G_CHUNK 16  // 每 lane 一次读 16 B = 16 个 e4m3
#define OWL_F8G_XPAD 32   // x 行 swizzle：每 32 half 一个 pad

// e4m3 → float（**纯位运算**，位精确；subnormal 走 2^-9 分支，NaN 透传）。
__device__ __forceinline__ float owl_f8g_to_f(unsigned int b) {
    const unsigned int sb = (b & 0x80u) << 24;  // 符号 → f32 bit31
    const unsigned int e = (b >> 3) & 0xFu;
    const unsigned int m = b & 0x7u;
    if (e != 0u) {
        if (e == 15u && m == 7u) return __uint_as_float(sb | 0x7FC00000u);  // NaN
        return __uint_as_float(sb | ((e + 120u) << 23) | (m << 20));
    }
    if (m == 0u) return __uint_as_float(sb);
    const unsigned int k = 31u - __clz(m);
    return __uint_as_float(sb | ((118u + k) << 23) | (((m << (3u - k)) & 0x7u) << 20));
}

// warp 内一个 lane 的部分和（两级软件流水：先取下一 chunk 的 16 B）。
__device__ __forceinline__ float owl_f8g_lane_acc(
    const unsigned char* __restrict__ wrow,
    const float* __restrict__ srow,
    const __half* __restrict__ xs,
    const float* __restrict__ lut,
    const int cols, const int lane, const int q, const int qsplit) {
    const int qlen = cols / qsplit;
    const int q0 = q * qlen;
    const int q1 = q0 + qlen;
    const int step = 32 * OWL_F8G_CHUNK;
    float acc = 0.0f;
    int base = q0 + lane * OWL_F8G_CHUNK;
    uint4 cur = make_uint4(0, 0, 0, 0);
    if (base < q1) cur = *reinterpret_cast<const uint4*>(wrow + base);
    for (; base < q1; base += step) {
        uint4 nxt = make_uint4(0, 0, 0, 0);
        const int nbase = base + step;
        if (nbase < q1) nxt = *reinterpret_cast<const uint4*>(wrow + nbase);
        const unsigned char* b = reinterpret_cast<const unsigned char*>(&cur);
        const float sk = srow[base >> 7];
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < OWL_F8G_CHUNK; ++i) {
            const int h = base + i;
            const float xv = __half2float(xs[h + (h >> 5)]);
            part = __fmaf_rn(lut[b[i]], xv, part);
        }
        acc = __fmaf_rn(part, sk, acc);
        cur = nxt;
    }
    return acc;
}

// 把 x 行搬进 shared（带 pad）+ 建 e4m3 LUT。
__device__ __forceinline__ void owl_f8g_stage(
    const __half* __restrict__ xrow, __half* xs, float* lut,
    const int cols, const int tid, const int nthreads) {
    for (int i = tid; i < 256; i += nthreads) lut[i] = owl_f8g_to_f((unsigned int)i);
    for (int j = tid; j < cols; j += nthreads) xs[j + (j >> 5)] = xrow[j];
}

extern "C" __global__ void owl_gemv_f8w_f16(
    const unsigned char* __restrict__ w,  // [rows, cols] e4m3
    const float* __restrict__ s,          // [ceil(rows/128), nkb]
    const __half* __restrict__ x,         // [tokens, cols]
    const int rows, const int cols, const int tokens, const int nkb,
    const int qsplit,
    __half* __restrict__ y) {             // [tokens, rows]
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);
    __shared__ float red[OWL_F8G_WARPS];
    __shared__ float lut[256];

    const int token = (int)blockIdx.y;
    if (token >= tokens) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rows_per_cta = OWL_F8G_WARPS / qsplit;
    const int row0 = (int)blockIdx.x * rows_per_cta;

    owl_f8g_stage(x + (size_t)token * cols, xs, lut, cols, tid, (int)blockDim.x);
    __syncthreads();

    const int row_local = warp / qsplit;
    const int q = warp - row_local * qsplit;
    const int row = row0 + row_local;
    if (row >= rows) return;

    float acc = owl_f8g_lane_acc(w + (size_t)row * cols, s + (size_t)(row >> 7) * nkb,
                                 xs, lut, cols, lane, q, qsplit);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (qsplit == 1) {
        if (lane == 0) y[(size_t)token * rows + row] = __float2half(acc);
        return;
    }
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid < rows_per_cta) {
        const int r = row0 + tid;
        if (r < rows) {
            float sum = 0.0f;
            for (int i = 0; i < qsplit; ++i) sum += red[tid * qsplit + i];
            y[(size_t)token * rows + r] = __float2half(sum);
        }
    }
}

// ============================================================================
// **MoE expert GEMV**：bank `[E*rows, cols]`，block.y = dispatch 行。
//
// `off[E+1]` 是 dispatch 的 expert 边界（前缀和），第 r 行的 expert =
// 满足 `off[e] <= r < off[e+1]` 的 e（二分，E ≤ 1024 ⇒ ≤10 次 load）。
// 空 expert（off[e]==off[e+1]）不会被任何 r 命中。
// ============================================================================
extern "C" __global__ void owl_moe_expert_gemv_f8w_f16(
    const __half* __restrict__ xe,        // [n, cols]（dispatch 序）
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols] e4m3
    const float* __restrict__ s,          // [E*rows/128, nkb]
    const int n, const int rows, const int cols, const int nkb, const int e,
    const int qsplit,
    __half* __restrict__ ye) {            // [n, rows]
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);
    __shared__ float red[OWL_F8G_WARPS];
    __shared__ float lut[256];

    const int r = (int)blockIdx.y;
    if (r >= n) return;
    // 二分：最后一个 off[x] <= r 的 x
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
    const int rows_per_cta = OWL_F8G_WARPS / qsplit;
    const int row0 = (int)blockIdx.x * rows_per_cta;

    owl_f8g_stage(xe + (size_t)r * cols, xs, lut, cols, tid, (int)blockDim.x);
    __syncthreads();

    const int row_local = warp / qsplit;
    const int q = warp - row_local * qsplit;
    const int row = row0 + row_local;
    if (row >= rows) return;

    const size_t bank_row = (size_t)ex * (size_t)rows + (size_t)row;
    float acc = owl_f8g_lane_acc(w + bank_row * (size_t)cols,
                                 s + (bank_row >> 7) * (size_t)nkb,
                                 xs, lut, cols, lane, q, qsplit);
#pragma unroll
    for (int off2 = 16; off2 > 0; off2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off2);
    if (qsplit == 1) {
        if (lane == 0) ye[(size_t)r * rows + row] = __float2half(acc);
        return;
    }
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (tid < rows_per_cta) {
        const int rr = row0 + tid;
        if (rr < rows) {
            float sum = 0.0f;
            for (int i = 0; i < qsplit; ++i) sum += red[tid * qsplit + i];
            ye[(size_t)r * rows + rr] = __float2half(sum);
        }
    }
}
