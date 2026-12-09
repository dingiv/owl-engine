// owl_moe_expert_down_group_f16 —— **按专家分组、块内多 entry 复用权重**的 down GEMV
// （2026-12-14 刀 C，形态照抄 Strata `native_down_lds_kernel`
//  `repos/Strata/engine/src/kernels/cuda/iq_kernels.cu:6355-6358`）。
//
// ## 为什么（读他们的代码读出来的）
//
// 现役 `owl_moe_expert_gemv_w4a16_gsrc_f16` 的 grid.y = **entry**（`blockIdx.y = r`，
// `moe_expert_gemv_w4a16.cu:225`）⇒ 每个 entry 一个 CTA，各自把该专家的权重行
// **再读一遍**。verify 一轮 24~40 个 entry、只有 ~8 个不同专家 ⇒ 权重被读 3~5 倍。
// Strata 的 down 核相反：grid.y = **专家组**，块内层循环 entry、每次把 ≤4 个 entry 的
// 激活搬进 shared，**一行权重只读一次喂 4 个 entry**（原文注释：
// "the group's q8_1 h rows in LDS, the tokens inside the k loop"）。
// 实测他们 12.6 µs/发，我们 30.1 µs/发（同字节）。
//
// ## 本核形态
//
//   grid = (ceil(rows / (WARPS·rpw)), n)，block = 128（4 warp），warp 一行。
//   CTA `r = blockIdx.y`：二分 `off[]` 找到专家 `ex`；**只有 `off[ex] == r` 的 CTA
//   继续**（其余立刻返回 —— 网格保持静态，图可直接捕获，废弃 CTA 只花一个 early-return）。
//   块内把 `[off[ex], off[ex+1])` 的 entry 按 4 个一组：每轮把 ≤4 行激活搬进 shared，
//   然后逐行读一次权重、同时算 4 个 entry 的点积。
//
// ## 逐位一致
//
//   单 entry 的部分和与归约序与现役 GEMV **完全相同**（同 8 B/lane × 16 nibble 的
//   16 乘加序、同 warp shuffle 树）⇒ 与旧核输出**逐 bit 相同**（门：台子
//   `moe_down_group_bench` 与 e2e 逐字节 hash）。
//
// 契约：`xe [n, cols] F16`（entry 序）· `off [E+1] F32` · `w [E*rows, cols/2] U8` ·
//       `s [E*rows, groups] BF16` · `zp [E*ceil(rows/8), groups] U32` ·
//       i32 n/rows/cols/groups/e/rpw · `ye [n, rows] F16`。
//       仅接 `cols <= 512` 且 `cols % 32 == 0`（down 档；其它形状回旧核）。

#include <cuda_fp16.h>

#define OWL_DG_WARPS 4
#define OWL_DG_NT 4  // 每个 CTA 一轮最多几个 entry（= Strata 的 LDS_NT）

__device__ __forceinline__ float owl_dg_bf16(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

extern "C" __global__ __launch_bounds__(128) void owl_moe_expert_down_group_f16(
    const __half* __restrict__ xe,        // [n, cols]
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups]
    const int n, const int rows, const int cols, const int groups, const int e,
    const int rpw,                        // 每 warp 每轮行数（1 = 一 warp 一行）
    __half* __restrict__ ye) {            // [n, rows]
    extern __shared__ __half xs[];        // [OWL_DG_NT][cols + pad]
    const int pad = 2;                    // 与旧核同：每 32 half 垫 2（half2 4B 对齐）
    const int stride = cols + ((cols + 31) >> 5) * pad;

    const int r = (int)blockIdx.y;
    if (r >= n) return;
    int lo = 0, hi = e;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)off[mid] <= r) lo = mid; else hi = mid;
    }
    const int ex = lo;
    if ((int)off[ex] != r) return;  // 只有该专家的**第一个** entry 的 CTA 干活
    const int e0 = r;
    const int e1 = (ex + 1 < e) ? (int)off[ex + 1] : n;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = (int)blockIdx.x * OWL_DG_WARPS * rpw;

    for (int c0 = e0; c0 < e1; c0 += OWL_DG_NT) {
        const int cn = min(OWL_DG_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const __half* src = xe + (size_t)(c0 + j) * (size_t)cols;
            __half* dst = xs + (size_t)j * (size_t)stride;
            for (int i = tid; i < cols; i += 128) dst[i + ((i >> 5) << 1)] = src[i];
        }
        __syncthreads();

        // **多行在飞**（2026-12-14）：cols ≤ 512 时一行权重只有 8 B/lane 一次 LDG，
        // 单行串行是**纯延迟**（实测 80~106 GB/s，离峰值 8×）。这里一次发
        // KROWS 行的 LDG 再算 ⇒ 8 B×KROWS 的 MLP。
        constexpr int KROWS = 4;
        for (int k0 = 0; k0 < rpw; k0 += KROWS) {
            const int nr = min(KROWS, rpw - k0);
            uint2 wv[KROWS];
            size_t bank_row[KROWS];
            const unsigned* zrowv[KROWS];
            float skv[KROWS];
            int zv[KROWS];
            int rows_v[KROWS];
#pragma unroll
            for (int q = 0; q < KROWS; ++q) {
                if (q >= nr) break;
                const int row = row0 + warp * rpw + k0 + q;
                rows_v[q] = row;
                if (row >= rows) { wv[q] = make_uint2(0, 0); skv[q] = 0.0f; zv[q] = 0; bank_row[q] = 0; zrowv[q] = nullptr; continue; }
                bank_row[q] = (size_t)ex * (size_t)rows + (size_t)row;
                const unsigned char* wrow = w + bank_row[q] * (size_t)(cols / 2);
                const int base = lane * 16;
                wv[q] = *reinterpret_cast<const uint2*>(wrow + base / 2);
                skv[q] = owl_dg_bf16(s[bank_row[q] * (size_t)groups + base / 32]);
                zrowv[q] = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups +
                           (size_t)(row >> 3) * (size_t)groups;
                zv[q] = (int)((zrowv[q][base / 32] >> (4 * (row & 7))) & 0xFu);
            }
#pragma unroll
            for (int q = 0; q < KROWS; ++q) {
                if (q >= nr || rows_v[q] >= rows) break;
                const unsigned char* b = reinterpret_cast<const unsigned char*>(&wv[q]);
                float acc[OWL_DG_NT];
#pragma unroll
                for (int j = 0; j < OWL_DG_NT; ++j) {
                    if (j >= cn) break;
                    float part = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int lo_ = (int)(b[i] & 0xF) - zv[q];
                        const int hi_ = (int)(b[i] >> 4) - zv[q];
                        const int h = lane * 16 + 2 * i;
                        const __half* xr = xs + (size_t)j * (size_t)stride;
                        const __half2 xv = *reinterpret_cast<const __half2*>(&xr[h + ((h >> 5) << 1)]);
                        part = __fmaf_rn((float)lo_, __low2float(xv), part);
                        part = __fmaf_rn((float)hi_, __high2float(xv), part);
                    }
                    acc[j] = part * skv[q];
                }
#pragma unroll
                for (int j = 0; j < OWL_DG_NT; ++j) {
                    if (j >= cn) break;
                    float a = acc[j];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
                    if (lane == 0) ye[(size_t)(c0 + j) * (size_t)rows + (size_t)rows_v[q]] = __float2half(a);
                }
            }
        }
    }
}
