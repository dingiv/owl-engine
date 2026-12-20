// owl_gemv_f16 —— **小 m 的 F16 稠密 matvec/matmul**（2026-12-14，刀 A1）。
//
// 动机：MTP 草稿层的稠密件是 `QuantPlan::F16`，1~2 行激活走的是 cuBLAS
// `matmul_nt`（实测 **95 µs/步**，而按字节 k=n=2048 ⇒ 8 MB ⇒ 地板 ~9 µs）。
// cuBLAS 在 m≤4 的小形状上纯属浪费：它按 GEMM 铺 tile，而这里一行输出只要
// 一条 warp 扫 k。
//
// 形态：`y[m, n] = x[m, k] @ w[n, k]^T`（w 行主序 = checkpoint 的 [out, in]，
// 与 `matmul_nt` 的 nt 读法同源，零转置）。
//   网格 = (ceil(n / 8), m)，块 = 256（8 warp）；
//   每个 warp 负责一行输出：沿 k 以 float4（8 个 half）步进，float 累加，
//   warp 内 shuffle 归约，lane0 写回 `y[m][n_idx] = (half)acc`。
//
// 契约：`k % 8 == 0`（float4 对齐前提，否则调用方回退 cuBLAS）；行基址
// `w + n_idx * k` 恒 16 B 对齐（k 是 8 的倍数 ⇒ k*2B 是 16B 的倍数）。

#include <cuda_fp16.h>

extern "C" __global__ __launch_bounds__(256) void owl_gemv_f16(
    const __half* __restrict__ x,   // [m, k]
    const __half* __restrict__ w,   // [n, k]（= [out, in] 行主序）
    __half* __restrict__ y,         // [m, n]
    const int m, const int k, const int n) {
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = (int)blockIdx.y;              // 激活行
    const int n_idx = (int)blockIdx.x * 8 + warp; // 输出行
    if (row >= m || n_idx >= n) {
        return;
    }
    const __half* __restrict__ xr = x + (size_t)row * (size_t)k;
    const __half* __restrict__ wr = w + (size_t)n_idx * (size_t)k;
    float acc = 0.0f;
    // 每轮 8 个 half（16 B），lane 间按 8·32 = 256 个元素跨步
    const int step = 256;
    for (int c = lane * 8; c + 7 < k; c += step) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + c);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 xf = __half22float2(xh[e]);
            const float2 wf = __half22float2(wh[e]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    // 尾部（k 不是 8 的倍数时由调用方回退；这里仍写全以防直调）
    for (int c = lane + (k / step) * step; c < k; c += 32) {
        acc = fmaf(__half2float(xr[c]), __half2float(wr[c]), acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[(size_t)row * (size_t)n + n_idx] = __float2half(acc);
    }
}

// ============================================================================
// **F16 GEMV-multi（小 m：2..=8）**：4 warp/CTA 各管 1 行（grid=n/4），权重只读
// 一遍，x 按 K=512 分块进 shared（16 half + 2 pad/组，32 组/块）。
// 背景：F16 稠密件（GDN 投影 F16）在 verify m=5 走 cuBLAS CUTLASS GEMM，
// 30 层 ×3 矩阵 = 3.07ms/轮（64MB/层）；本核按行铺开、字节只读一遍。
// 契约：k % 16 == 0；2 <= m <= 8；x [m,k] / w [n,k] / y [m,n] F16。
// ============================================================================
#define OWL_F16M_KCHUNK 512
#define OWL_F16M_TOKMAX 8
#define OWL_F16M_XSTRIDE 576

extern "C" __global__ __launch_bounds__(128) void owl_gemv_f16_multi(
    const __half* __restrict__ x,   // [m, k]
    const __half* __restrict__ w,   // [n, k]
    __half* __restrict__ y,         // [m, n]
    const int m, const int k, const int n) {
    extern __shared__ unsigned char xs_raw[];
    __half* xs = reinterpret_cast<__half*>(xs_raw);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int R = 4;
    const int row0 = (int)blockIdx.x * (4 * R) + warp * R;
    const int nt = m > OWL_F16M_TOKMAX ? OWL_F16M_TOKMAX : m;

    float acc[R][OWL_F16M_TOKMAX];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < OWL_F16M_TOKMAX; ++t) acc[r][t] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += OWL_F16M_KCHUNK) {
        int klen = k - k0;
        if (klen > OWL_F16M_KCHUNK) klen = OWL_F16M_KCHUNK;
        for (int t = 0; t < nt; ++t) {
            const __half* xr = x + (size_t)t * k + k0;
            __half* dst = xs + t * OWL_F16M_XSTRIDE;
            for (int j = tid; j < klen; j += 128) {
                dst[(j >> 4) * 18 + (j & 15)] = xr[j];
            }
        }
        __syncthreads();
        const int col_local = lane * 16;
        if (col_local < klen) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= n) continue;
                const __half* wp = w + (size_t)row * k + k0 + col_local;
                const uint4 u0 = *reinterpret_cast<const uint4*>(wp);
                const uint4 u1 = *reinterpret_cast<const uint4*>(wp + 8);
                const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
                const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
                float wv[16];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h0[e]);
                    wv[2 * e] = f.x;
                    wv[2 * e + 1] = f.y;
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h1[e]);
                    wv[8 + 2 * e] = f.x;
                    wv[8 + 2 * e + 1] = f.y;
                }
                for (int t = 0; t < nt; ++t) {
                    const __half* xp = xs + t * OWL_F16M_XSTRIDE + lane * 18;
                    float part = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        part = __fmaf_rn(wv[i], __half2float(xp[i]), part);
                    }
                    acc[r][t] += part;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        if (row >= n) continue;
        for (int t = 0; t < nt; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[(size_t)t * n + row] = __float2half(v);
        }
    }
}
