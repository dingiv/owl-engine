// ============================================================================
// owl 语义算子族 —— **MoE router logits（tiled F32 NT GEMM）**（2026-12-06）
//
// 为什么单独一个核：Qwen4 的 router 权重是 **F32**（[E,H]；F16 会翻转 top-k），
// 原先走 `owl_matmul_nt_f32` —— 一线程一输出的**标量**核：
//   out[r,c] = Σ_p a[r,p]·b[c,p]，每个输出串行读 2048 次全局。
// 实测 T=1024 / E=256 / H=2048：**2.82 ms/层**（61% 的 MoE GPU 时间）。
//
// 本核 = 64×64×16 分块 + shared 复用 + 每线程 4×4 寄存器累加：
//   - A/B 的 k 段各搬一次（float4 载入；越界补 0）；
//   - f32 累加（**不做 TF32**，保持 router 语义）；
//   - 只给 MoE router 用（vision/其它 f32 matmul 仍走原核，数值路径不动）。
//
// **2026-12-09 改：smem 转置成 `[k][row]` + 内层 float4 读**
//   旧版 `as[row][k]`，内层每个 p 要 8 条标量 smem 读（av[4]+bv[4]）才喂
//   16 条 FMA ⇒ ncu 口径下 smem/MIO 是主限（本核 24.6 ms、7 TFLOPS = 20% 峰值）。
//   转置后 av/bv 各一条 `ld.shared.v4`（4 条读 → 2 条），装载改为
//   `ld.global.v4` + 4 条分散 smem 写。**累加序（p 升序）不变 ⇒ 逐位一致**。
//   stride 取 68 float（16 B 对齐 + `4·row` 落不同 bank）。
//
// 契约：`a [m,k] F32` · `b [n,k] F32`（nt）· `out [m,n] F32` · i32 m/k/n。
// grid=(ceil(m/64), ceil(n/64))，block=256，静态 shared 8.7 KiB。
// ============================================================================

#include <cstdint>

#define OWL_RMM_BM 64
#define OWL_RMM_BN 64
#define OWL_RMM_BK 16
#define OWL_RMM_THREADS 256
#define OWL_RMM_STRIDE (OWL_RMM_BM + 4)

extern "C" __global__ void owl_router_matmul_nt_f32(
    const float* __restrict__ a,   // [m, k]
    const float* __restrict__ b,   // [n, k]
    float* __restrict__ out,       // [m, n]
    const int m, const int k, const int n) {
    // 转置布局：as[k][m]，bs[k][n]（float4 读）
    __shared__ float as[OWL_RMM_BK][OWL_RMM_STRIDE];
    __shared__ float bs[OWL_RMM_BK][OWL_RMM_STRIDE];

    const int tid = (int)threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int m0 = (int)blockIdx.x * OWL_RMM_BM;
    const int n0 = (int)blockIdx.y * OWL_RMM_BN;

    // 每线程搬 4 个连续 k（idx = tid*4 → row=idx/16, kcol=idx%16）
    const int lr = (tid * 4) / OWL_RMM_BK;
    const int lc = (tid * 4) % OWL_RMM_BK;
    const int ar = m0 + lr;
    const int br = n0 + lr;

    float acc[4][4] = {};

    for (int k0 = 0; k0 < k; k0 += OWL_RMM_BK) {
        // 4 个连续 k 一次 float4 载入（对齐且不越界时）；否则标量兜底
        const bool va = (ar < m) && (k0 + lc + 3 < k) && (((k0 + lc) & 3) == 0);
        if (va) {
            const float4 v =
                *reinterpret_cast<const float4*>(a + (size_t)ar * k + k0 + lc);
            as[lc + 0][lr] = v.x;
            as[lc + 1][lr] = v.y;
            as[lc + 2][lr] = v.z;
            as[lc + 3][lr] = v.w;
        } else if (ar < m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = k0 + lc + i;
                as[lc + i][lr] = (kk < k) ? a[(size_t)ar * k + kk] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) as[lc + i][lr] = 0.0f;
        }
        const bool vb = (br < n) && (k0 + lc + 3 < k) && (((k0 + lc) & 3) == 0);
        if (vb) {
            const float4 v =
                *reinterpret_cast<const float4*>(b + (size_t)br * k + k0 + lc);
            bs[lc + 0][lr] = v.x;
            bs[lc + 1][lr] = v.y;
            bs[lc + 2][lr] = v.z;
            bs[lc + 3][lr] = v.w;
        } else if (br < n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kk = k0 + lc + i;
                bs[lc + i][lr] = (kk < k) ? b[(size_t)br * k + kk] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) bs[lc + i][lr] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int p = 0; p < OWL_RMM_BK; ++p) {
            const float4 av = *reinterpret_cast<const float4*>(&as[p][ty * 4]);
            const float4 bv = *reinterpret_cast<const float4*>(&bs[p][tx * 4]);
            const float a4[4] = {av.x, av.y, av.z, av.w};
            const float b4[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a4[i], b4[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + ty * 4 + i;
        if (r >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + tx * 4 + j;
            if (c < n) out[(size_t)r * n + c] = acc[i][j];
        }
    }
}
