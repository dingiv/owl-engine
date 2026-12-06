// ============================================================================
// owl 基础算子族 —— **W4A16 g32 GEMV v2：n 方向 4 行交织**（2026-12-10）
//
// # 为什么有 v2（v1 的病）
//
// v1（`dense_gemv_w4a16_g32.cu`）是"**一个 16 B 载荷只伺候 1 个输出行**"：
// 每 16 B 只换 8 个 k 的 8 个 MAC，x 的读取量与权重同级 ⇒ 实测
// `in_proj_qkv 8192×2048` 只有 **387 GB/s（38% 峰值）**，而 marlin 是 647 GB/s。
//
// v2 的结构取自业界 m≤8 量化 GEMM 的通用做法（TensorRT-LLM
// `weightOnlyBatchedGemv` 的 ColumnMajorInterleaved、exllama 的 4 行/块、
// llama.cpp 的 warp 内 k 切分）——**只借结构，代码在本文件重写**：
//   - **装载期把 4 个相邻输出行交织进同一个 16 B 块**：一次载荷 = 8 k × 4 行
//     ⇒ 同样的 DRAM 流量下 MAC 数 ×4、x 读取量 ÷4、lane 的 MLP ×4；
//   - 每 lane 固定吃"一个 8-k 子块"，warp 内 4 个 lane 拼满一个 32-k 组
//     （g32 组 = 32 k）⇒ scale/zp 按组取，无跨组拆分；
//   - 4 个 f32 累加器（每行一个），收尾做 4 次 warp 归约；
//   - m=1 专用（verify/propose 另做 MT 档，见 v1 的 mt 入口）。
//
// # 交织布局（装载期由 `pack_g32_il4` 产出；**与 v1 的 bank 不兼容**）
//
//   rows 按 4 行一簇（cluster c = rows/4），groups = cols/32，每 32 k 一组 4 个 16 B 子块：
//     offset(c, g, t) = ((c * groups + g) * 4 + t) * 16  (字节)
//     子块 t 覆盖 k = g*32 + t*8 .. +8
//     子块内字节 2j   = (q(row0,k) | q(row1,k) << 4)，k = g*32 + t*8 + j
//                2j+1 = (q(row2,k) | q(row3,k) << 4)
//   scale：`[rows, groups]` f16（与 v1 同）；zp：`[ceil(rows/8), groups]` 4-bit/行（同 v1，
//   因为 4 行一簇恒落在同一个 u32 字内 ⇒ 一次读就够 4 行）。
//
// # 算术（与 g32 GEMM 同式）
//
//   y[r] = Σ_k ((q − zp[r,k/32]) · s[r,k/32]) · x[k]，`(q−zp)·s` 先舍入 f16，
//   再 f16 × f16 → f32 累加，末次 `__float2half`。归约序与 GEMM 不同 ⇒ 门用容差。
//
// 前提：`cols % 256 == 0`（groups % 8 == 0，warp-step 才正好 8 组）、`rows % 4 == 0`。
// ============================================================================

#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define OWL_IL_WARPS 8
#define OWL_IL_KSTEP 256          // 每 warp-step 的 k 数（8 组 × 32）
#define OWL_IL_XSTR (OWL_IL_KSTEP + 16)

// 16 B 子块（8 k × 4 行）解到 4 个累加器
__device__ __forceinline__ void owl_il4_mac(
    const uint4 wv, const __half* __restrict__ xk, const unsigned zw,
    const int zbase, const float sc[4], float acc[4]) {
    const unsigned char* b = reinterpret_cast<const unsigned char*>(&wv);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int b01 = (int)b[2 * j];
        const int b23 = (int)b[2 * j + 1];
        const float xv = __half2float(xk[j]);
        const int q[4] = {
            (b01 & 0xF), ((b01 >> 4) & 0xF), (b23 & 0xF), ((b23 >> 4) & 0xF)};
        (void)zw;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float wf = __half2float(__float2half((float)(q[r] - zbase) * sc[r]));
            acc[r] = __fmaf_rn(wf, xv, acc[r]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(OWL_IL_WARPS * 32)
owl_gemv_w4a16_g32_il4_f16(
    const unsigned int* __restrict__ w,   // 交织 bank（见文件头）
    const unsigned short* __restrict__ s, // [rows, groups] f16
    const unsigned* __restrict__ z,       // [ceil(rows/8), groups] 4-bit/行
    const __half* __restrict__ x,         // [tokens, cols]
    const int tokens, const int rows, const int cols,
    __half* __restrict__ y) {             // [tokens, rows]（末参 = 输出）
    extern __shared__ __half xs[];        // [XSTR]（块内共用；按 k-step 滚动）
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int cluster = (int)blockIdx.x * OWL_IL_WARPS + warp;
    const int r0 = cluster * 4;
    const int groups = cols >> 5;
    const int t = lane & 3;               // 8-k 子块
    const int gstep = lane >> 2;          // 0..7：本 lane 在该 warp-step 里负责的组

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool alive = (r0 < rows);

    for (int tok = 0; tok < tokens; ++tok) {
        const __half* xrow = x + (size_t)tok * cols;
        float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g0 = 0; g0 < groups; g0 += 8) {
            // 本 step 的 256 个 k 落 shared（8 warp 共用同一段）
            const int kbase = g0 * 32;
            for (int j = tid; j < OWL_IL_KSTEP; j += (int)blockDim.x) {
                const int k = kbase + j;
                xs[j] = (k < cols) ? xrow[k] : __float2half(0.0f);
            }
            __syncthreads();
            if (alive) {
                const int g = g0 + gstep;
                if (g < groups) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const unsigned char*>(w) +
                        (((size_t)cluster * groups + g) * 4 + t) * 16);
                    const __half* xk = xs + (gstep * 32 + t * 8);
                    const unsigned zw = z[(size_t)(r0 >> 3) * groups + g];
                    float sc[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        sc[r] = __half2float(
                            __ushort_as_half(s[(size_t)(r0 + r) * groups + g]));
                    }
                    // 4 行的 zp 在同一个字里（r0 是 4 的倍数 ⇒ 落在同一 u32）
                    const int zsh = 4 * (r0 & 7);
                    (void)zw;
                    (void)zsh;
                    // 每行 zp 分别取（同一字不同 nibble）
                    float accTmp[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) accTmp[r] = (float)((zw >> (zsh + 4 * r)) & 0xFu);
                    // 逐行：把 zp 折进 (q − zp)：用 s 与 zp 各一版
                    // 为省指令，逐行展开 8 k。
                    const unsigned char* b = reinterpret_cast<const unsigned char*>(&wv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int b01 = (int)b[2 * j];
                        const int b23 = (int)b[2 * j + 1];
                        const float xv = __half2float(xk[j]);
                        const int q[4] = {(b01 & 0xF), ((b01 >> 4) & 0xF),
                                          (b23 & 0xF), ((b23 >> 4) & 0xF)};
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float wf = __half2float(__float2half(
                                (float)(q[r] - (int)accTmp[r]) * sc[r]));
                            a4[r] = __fmaf_rn(wf, xv, a4[r]);
                        }
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = a4[r];
        if (!alive) return;
        // 行归约（快路：token 通常 =1）
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r0 + r < rows) {
                    y[(size_t)tok * rows + r0 + r] = __float2half(acc[r]);
                }
            }
        }
        if (tok + 1 < tokens) {
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[r] = 0.0f;
            __syncthreads();
        }
    }
}
