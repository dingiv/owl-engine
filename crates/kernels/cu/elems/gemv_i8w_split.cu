// ============================================================================
// owl 基础算子族 —— **int8 权重 GEMV 的 k 切分档**（2026-12-12）
//
// # 抄作对象（逐项对照，不是"参考"）
//
// `repos/Strata/engine/src/q4lite/q4_gemv.cu:16` `k_s8_split<WPR,UNR,NT>`
// （Strata 全部 91 行；本文件 = 同结构 + owl 的 dtype/尺度契约）：
//
// | Strata（q4_gemv.cu） | 本文件 |
// |---|---|
// | `RPB = 4 / WPR`；block=128，4 warp | 同（`RPB = 4/WPR`，`__launch_bounds__(128)`）|
// | `part = warp % WPR`，`sb = part; sb += WPR` | 同（沿 K 的 superblock 切）|
// | `g = lane>>3`，`idx0 = g*64 + (lane&7)*8` | 同（1 superblock = 256 个 k = 4 组 × 64）|
// | `uint2 w = *(uint2*)(qr + sb*256 + idx0)` ⇒ 8 int8/lane | 同（8 B/lane，warp 连成 256 B）|
// | `#pragma unroll UNR`（UNR=8）⇒ 8 条 load 在飞 | 同 |
// | `acc[t] += eff * s`，`acc[NT]` 累加器 | 同（NT 个 token 共享一份权重读）|
// | warp `__shfl_xor` 归约 + `part_sum[4][NT]` 定序合并 | 同结构，**owl 用 `__shfl_down`**（与 `owl_gemv_i8w_f16` 同序）|
// | `grid = ceil(rows / RPB)`，`launch<NT>` 按 nsb 选档 | 同（`nsb>=16→WPR4`，`nsb>=4→WPR2`）|
// | 不用 dp4a（显式 int8→float） | 同（激活是 f16/bf16，没有 int8×int8）|
//
// # 与 Strata 的两处**语义差异**（owl 契约；不是优化选择）
//
// 1. **尺度是 per-row**（`scale[rows] f32`）；Strata 是 per-group（`K/64` 个）。
//    ⇒ 乘在 warp 归约之前（与现役 `owl_gemv_i8w_f16` 同序）；分段求和的结构不变。
// 2. **激活是 f16/bf16**（Strata 是 f32）：每 lane 每 superblock 读 16 B
//    （8 个 T）而不是 2×`float4`。
//
// # 本核存在的两条理由（都对现役 `owl_gemv_i8w_f16` 的实测病灶）
//
// - **x 不进 shared**：Strata 从 global 直读 x。owlm=1 核每 block 灌 `cols*2` B
//   进 shared —— lm_head（2048 列 × 31k block）白读 **124 MB/发**，权重才 0.5 GB。
// - **窄 rows 时 CTA 不够**：qc 的 `hc down 256×8192` 在"一行一 warp、8 warp/块"
//   下只有 32 个 CTA（84 SM 空一半），且每 warp 串行走完 8192 个 k。
//   本核 WPR=4 ⇒ **CTA = rows**、每 warp 只走 cols/4。
//
// 约束：`cols % 256 == 0`（superblock 整除；driver 资格门）· `cols >= 1024`
// （`nsb >= 4`；更窄的形状回落旧核，别把 256 列的矩阵拆成 4 份）·
// `rows`/`tokens` 任意（row 越界 warp 跳过计算并照常过 barrier）。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ---- 激活 dtype 桥（f16/bf16 同体；只换 load 与写回）----
template <typename T>
__device__ __forceinline__ float owl_gwsplit_to_f(T x);
template <>
__device__ __forceinline__ float owl_gwsplit_to_f<__half>(__half x) {
    return __half2float(x);
}
template <>
__device__ __forceinline__ float owl_gwsplit_to_f<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
template <typename T>
__device__ __forceinline__ T owl_gwsplit_from_f(float x);
template <>
__device__ __forceinline__ __half owl_gwsplit_from_f<__half>(float x) {
    return __float2half(x);
}
template <>
__device__ __forceinline__ __nv_bfloat16 owl_gwsplit_from_f<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

/// 16 B 的激活（8 个 T）→ 8 个 float（与 Strata 的 `float4 xa, xb` 同位）。
template <typename T>
__device__ __forceinline__ void owl_gwsplit_x8(const uint4 v, float* __restrict__ o);

template <>
__device__ __forceinline__ void owl_gwsplit_x8<__half>(const uint4 v, float* __restrict__ o) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = __low2float(h[i]);
        o[2 * i + 1] = __high2float(h[i]);
    }
}
template <>
__device__ __forceinline__ void owl_gwsplit_x8<__nv_bfloat16>(
    const uint4 v, float* __restrict__ o) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = __low2float(h[i]);
        o[2 * i + 1] = __high2float(h[i]);
    }
}

/// 主体：`q4_gemv.cu:16-60` 的逐行对应（注释里 `S:` 指 Strata 行号）。
template <typename T, int WPR, int UNR, int NT>
__device__ __forceinline__ void owl_gemv_i8w_split_body(
    const signed char* __restrict__ w,  // [rows, cols] int8（行主）
    const float* __restrict__ scale,    // [rows] per-row 对称尺度
    const T* __restrict__ x,            // [tokens, cols]
    const int rows,
    const int cols,
    const int tokens,
    T* __restrict__ y) {                // [tokens, rows]（末参 = 输出）
    constexpr int RPB = 4 / WPR;        // S:18 —— 一块 4 warp ⇒ 每块 RPB 行
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR;  // S:20
    const int part = warp % WPR;          // S:20
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = cols >> 8;            // S:21 —— superblock = 256 个 k
    const int token0 = (int)blockIdx.y * NT;
    int nt = tokens - token0;
    if (nt > NT) nt = NT;

    const int g = lane >> 3;                     // S:25 —— 一个 superblock 的 4 个 64 组
    const int idx0 = g * 64 + (lane & 7) * 8;    // S:25 —— 8 int8/lane
    const bool valid = row < rows;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    if (valid) {
        const signed char* qr = w + (size_t)row * cols;   // S:26
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {        // S:29
            const uint2 wv =
                *reinterpret_cast<const uint2*>(qr + (size_t)sb * 256 + idx0);  // S:31
            const unsigned int ww[2] = {wv.x, wv.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                // 缺的 token 整段跳过（不读 x、不算），比"补 0 行"少一倍无效算术。
                if (t >= nt) continue;
                const T* xp = x + (size_t)(token0 + t) * cols + (size_t)sb * 256 + idx0;
                const uint4 xv = *reinterpret_cast<const uint4*>(xp);  // 8 个 T = 16 B
                float xs[8];
                owl_gwsplit_x8<T>(xv, xs);
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int q =
                        (int)(signed char)((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu);  // S:38
                    s = __fmaf_rn((float)q, xs[j], s);                           // S:38
                }
                acc[t] += s;                                                      // S:39
            }
        }
        // owl 契约：per-row 尺度，乘在归约之前（与 `owl_gemv_i8w_f16` 同序）。
        const float sc = scale[row];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] *= sc;
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);  // S:45
        }
    }

    if (WPR == 1) {
        if (valid && lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nt) {
                    y[(size_t)(token0 + t) * rows + row] = owl_gwsplit_from_f<T>(acc[t]);
                }
            }
        }
    } else {
        __shared__ float part_sum[4][NT];  // S:50
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (lane == 0) part_sum[warp][t] = acc[t];
        }
        __syncthreads();
        if (lane == 0 && part == 0 && valid) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt) continue;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];  // S:56 —— 定序
                y[(size_t)(token0 + t) * rows + row] = owl_gwsplit_from_f<T>(r);
            }
        }
    }
}

// ---- 入口：WPR ∈ {2,4}（`nsb>=16→4`、`nsb>=4→2`）× NT ∈ {1,8} × {f16,bf16} ----
//
// NT=1 = decode m=1（现役 head 的形状：无 token 循环、无 `nt` 判断）；
// NT=8 = 多 token（2..8 用 `ifo (t < nt)` 裁，9.. 由 `grid.y` 分 tile）。
#define OWL_I8W_SPLIT_ENTRY(WPR, NT, T, NAME, SUFFIX)                            \
    extern "C" __global__ void __launch_bounds__(128)                            \
    owl_gemv_i8w_split_w##WPR##_nt##NT##_##SUFFIX(                               \
        const signed char* __restrict__ w, const float* __restrict__ scale,       \
        const T* __restrict__ x, const int rows, const int cols,                  \
        const int tokens, T* __restrict__ y) {                                    \
        owl_gemv_i8w_split_body<T, WPR, 8, NT>(w, scale, x, rows, cols, tokens, y); \
    }

OWL_I8W_SPLIT_ENTRY(2, 1, __half, _, f16)
OWL_I8W_SPLIT_ENTRY(2, 8, __half, _, f16)
OWL_I8W_SPLIT_ENTRY(4, 1, __half, _, f16)
OWL_I8W_SPLIT_ENTRY(4, 8, __half, _, f16)

OWL_I8W_SPLIT_ENTRY(2, 1, __nv_bfloat16, _, bf16)
OWL_I8W_SPLIT_ENTRY(2, 8, __nv_bfloat16, _, bf16)
OWL_I8W_SPLIT_ENTRY(4, 1, __nv_bfloat16, _, bf16)
OWL_I8W_SPLIT_ENTRY(4, 8, __nv_bfloat16, _, bf16)
