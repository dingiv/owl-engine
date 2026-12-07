// ============================================================================
// owl 基础算子族 —— **W4A16 × g32 的 GEMV / 小 m GEMM**（2026-12-10）
//
// # 为什么有它
//
// marlin 是 persistent GEMM：`blocks = sms = 84`，工作量 = `(n/tile_n) × ceil(m/16)`。
// m=1 时窄 n 形状只有 2–16 个 tile ⇒ 84 个 SM 里 2–10% 有活（实测 hc down 256×8192
// 只有 **77 GB/s = 7.6% 峰值**），且我们这条 FFI 面没有 split-k
// （`use_fp32_reduce` 对 f16 恒假 / `use_atomic_add=false` / c_tmp 4B 占位）
// ⇒ 深 k 切不开。decode / verify / propose 三条 m≤8 的路全部踩这个形状。
//
// 本核 = **我们自己的 m≤8 档**（骨架直接复用 `gemv_i8w_f16.cu`：lm_head 用它跑到
// **945 GB/s = 峰值**）：
//   - m=1：**一行一 warp**，行内按 16 B(`uint4` = 32 nibble = **恰好一个 g32 组**)
//     切；x 那一行先落 shared 块内共用；fp32 累加 + 5 步 warp 归约；
//   - 2≤m≤8：**权重只读一遍**（TOK_TILE 个 token 复用同一份权重读），
//     与 `gemv_i8w_f16` 的 MT 路同构（verify m=8 / propose m=7 就是这一档）。
//
// # 数据口径（= `Linear::g32_bank`，与 `owl_dense_gemm_w4a16_g32_f16` 同 bank）
//
//   w  : U32 `[rows, cols/8]`（字节视图 = `[rows, cols/2]` u8，**AWQ 序：LSB = 偶 k**）
//   s  : F16 `[rows, groups]`，groups = cols/32（每 32 个 k 一个尺度）
//   z  : U32 `[ceil(rows/8), groups]`，每 u32 = 同一 group 上 8 行的 4-bit zp
//        ⇒ `zp = (z[(row>>3)*groups + g] >> (4*(row&7))) & 0xF`
//
// 算术与 g32 GEMM **同式**：`(q − zp) · s` 先舍入成 f16（`__floats2half2_rn`），
// 再 f16 × f16 → f32 累加，末次 `__float2half`。累加次序与 GEMM 不同
// （warp 归约 vs mma k 序）⇒ 门用 **2e-4 相对**，不用逐位。
//
// 前提：`cols % 512 == 0`（m=1 路按 warp-step 1024 k 走不到尾；driver 资格门保证
// 用 512 的整数倍）、`cols % 32 == 0`、`rows` 任意（m=1 路逐行判界，
// MT 路由 driver 保证 `rows % (WARPS*ROWS_PER_WARP) == 0`）。
// ============================================================================

#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define OWL_W4G_WARPS 8          // m=1：一行一 warp，block = 8 warp
#define OWL_W4G_KSTEP 32         // 每 lane 每次吃 32 个 k（16 B = 一个 g32 组）
#define OWL_W4G_KI (2 * OWL_W4G_KSTEP)   // 一个 warp-step 覆盖的 k = 1024

#define OWL_W4G_MT_TOK 8         // MT 档 token 数（verify 8 / propose 7 同核）
#define OWL_W4G_MT_RPW 4         // 每 warp 负责 4 行输出
#define OWL_W4G_MT_ROWS 32       // 每 block 32 行（8 warp × 4）
#define OWL_W4G_MT_KT 512        // k tile：512 = 16 个 g32 组
#define OWL_W4G_MT_XSTRIDE (OWL_W4G_MT_KT + 32)

// 16 B（32 nibble = 1 组）→ 32 个 f16 权重（(q−zp)·s，一次 f16 舍入，与 GEMM 同）
// 写法与 `moe_expert_w4a16_v2.cu::gud_pair` 同源：低 nibble = 偶 k。
__device__ __forceinline__ void owl_w4g_expand16(
    const uint4 wv, const float s, const int zp, __half* __restrict__ out) {
    const unsigned* w32 = reinterpret_cast<const unsigned*>(&wv);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int byi = (w32[u] >> (8 * b)) & 0xFF;
            const int q0 = (byi & 0xF) - zp;
            const int q1 = ((byi >> 4) & 0xF) - zp;
            const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
            out[u * 8 + b * 2] = __low2half(o);
            out[u * 8 + b * 2 + 1] = __high2half(o);
        }
    }
}

// ---------------------------------------------------------------------------
// m=1：一行一 warp（与 gemv_i8w_f16 同几何，只换权重解码）
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_f16(
    const unsigned int* __restrict__ w,   // [rows, cols/8]（nibble）
    const unsigned short* __restrict__ s, // [rows, groups] f16
    const unsigned* __restrict__ z,       // [ceil(rows/8), groups] 4-bit/行
    const __half* __restrict__ x,         // [tokens, cols]
    const int rows, const int cols,
    __half* __restrict__ y) {             // [tokens, rows]（末参 = 输出）
    extern __shared__ __half xs[];        // cols（块内共用）
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * OWL_W4G_WARPS + warp;
    const int groups = cols >> 5;

    const __half* xrow = x + (size_t)token * cols;
    for (int j = tid; j < cols; j += (int)blockDim.x) xs[j] = xrow[j];
    __syncthreads();
    if (row >= rows) return;

    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(w) + (size_t)row * (cols / 2);
    const unsigned short* srow = s + (size_t)row * groups;
    const unsigned* zrow = z + (size_t)(row >> 3) * groups;
    const int zsh = 4 * (row & 7);

    float acc = 0.0f;
    // lane 每次吃 32 k；warp 一次覆盖 1024 k
    for (int base = lane * OWL_W4G_KSTEP; base < cols;
         base += 32 * OWL_W4G_KSTEP) {
        const int g = base >> 5;
        const float sc = __half2float(__ushort_as_half(srow[g]));
        const int zp = (int)((zrow[g] >> zsh) & 0xFu);
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (base >> 1));
        __half wf[OWL_W4G_KSTEP];
        owl_w4g_expand16(wv, sc, zp, wf);
#pragma unroll
        for (int i = 0; i < OWL_W4G_KSTEP; ++i) {
            acc = __fmaf_rn(__half2float(wf[i]), __half2float(xs[base + i]), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)token * rows + row] = __float2half(acc);
}
// ---------------------------------------------------------------------------
// **同一 GEMV + scale·silu epilogue**（2026-12-10，HC down 用）
//
// 干掉 HC 链上的 `owl_scale_silu_f16` 一发 + 一次 [T,rows] 写回/重读。
//
// **逐位等价**：旧链 = GEMV 落 f16 → scale 核 `f16(f16(x)·s)` → silu 核
// `f16(silu(t))`（见 scale_silu.cu:37-38 的两处舍入点）。这里在寄存器里
// 复现同一顺序的三次 f16 舍入，所以输出与旧链**逐字节相同**。
// ---------------------------------------------------------------------------
__device__ __forceinline__ float owl_w4g_silu_f(float t) {
    return t / (1.0f + __expf(-t));
}

extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_g_silu_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const float escale,
    __half* __restrict__ y) {
    extern __shared__ __half xs[];   // cols 个 half（driver 给 smem = cols*2）
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row = blockIdx.x * OWL_W4G_WARPS + warp;
    const int groups = cols >> 5;
    const __half* xrow = x + (size_t)token * cols;
    for (int j = tid; j < cols; j += (int)blockDim.x) xs[j] = xrow[j];
    __syncthreads();
    if (row >= rows) return;
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(w) + (size_t)row * (cols / 2);
    const unsigned short* srow = s + (size_t)row * groups;
    const unsigned* zrow = z + (size_t)(row >> 3) * groups;
    const int zsh = 4 * (row & 7);
    float acc = 0.0f;
    for (int base = lane * OWL_W4G_KSTEP; base < cols; base += 32 * OWL_W4G_KSTEP) {
        const int g = base >> 5;
        const float sc = __half2float(__ushort_as_half(srow[g]));
        const int zp = (int)((zrow[g] >> zsh) & 0xFu);
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (base >> 1));
        __half wf[OWL_W4G_KSTEP];
        owl_w4g_expand16(wv, sc, zp, wf);
#pragma unroll
        for (int i = 0; i < OWL_W4G_KSTEP; ++i) {
            acc = __fmaf_rn(__half2float(wf[i]), __half2float(xs[base + i]), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        // 旧链三次 f16 舍入（GEMV 落盘 → scale 落盘 → silu 落盘）
        const __half h0 = __float2half(acc);
        const float t = __half2float(__float2half(__half2float(h0) * escale));
        y[(size_t)token * rows + row] = __float2half(owl_w4g_silu_f(t));
    }
}

// ---------------------------------------------------------------------------
// 2 ≤ m ≤ 8：权重读一遍服务 TOK_N 个 token（verify / propose 主路）
//
// 几何与 `gemv_i8w_f16` 的 MT 档同构：block = 32 行输出 × TOK_N token；
// x 的 k-tile 先落 shared（`k + (k>>5)` swizzle 消 bank conflict），
// 权重每 16 B 组解码一次 × TOK_N 个累加器。
// ---------------------------------------------------------------------------
template <int TOK_N>
__device__ __forceinline__ void owl_w4g_mt_body(
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z,
    const __half* __restrict__ x,
    const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    extern __shared__ float xs0[];       // [TOK_N][XSTRIDE]（float 单位，swizzle 保对齐）
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int token0 = (int)blockIdx.y * TOK_N;
    int nt = tokens - token0;
    if (nt > TOK_N) nt = TOK_N;
    const int row0 = ((int)blockIdx.x * OWL_W4G_WARPS + warp) * OWL_W4G_MT_RPW;
    const int groups = cols >> 5;

    float acc[OWL_W4G_MT_RPW][TOK_N];
#pragma unroll
    for (int r = 0; r < OWL_W4G_MT_RPW; ++r) {
#pragma unroll
        for (int t = 0; t < TOK_N; ++t) acc[r][t] = 0.0f;
    }

    for (int k0 = 0; k0 < cols; k0 += OWL_W4G_MT_KT) {
        int kt = cols - k0;
        if (kt > OWL_W4G_MT_KT) kt = OWL_W4G_MT_KT;
        // 固定装 TOK_N 个 token：尾部补 0，内层不逐 t 判 nt
#pragma unroll
        for (int t = 0; t < TOK_N; ++t) {
            const bool has = (t < nt);
            const int tt = has ? t : 0;   // 越界指针钳到 0（capture 安全）
            const __half* xrow = x + (size_t)(token0 + tt) * cols + k0;
            float* srow = xs0 + t * OWL_W4G_MT_XSTRIDE;
            for (int k = tid; k < kt; k += (int)blockDim.x) {
                srow[k + (k >> 5)] = has ? __half2float(xrow[k]) : 0.0f;
            }
        }
        __syncthreads();

        if (row0 < rows) {
            // 每 lane 每步 32 k（一个 g32 组）⇒ scale/zp 各一次
            for (int base = lane * OWL_W4G_KSTEP; base < kt;
                 base += 32 * OWL_W4G_KSTEP) {
                const int g = (k0 + base) >> 5;
                uint4 wv[OWL_W4G_MT_RPW];
#pragma unroll
                for (int r = 0; r < OWL_W4G_MT_RPW; ++r) {
                    wv[r] = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const unsigned char*>(w) +
                        (size_t)(row0 + r) * (cols / 2) + (k0 >> 1) + (base >> 1));
                }
#pragma unroll
                for (int r = 0; r < OWL_W4G_MT_RPW; ++r) {
                    const int zsh = 4 * ((row0 + r) & 7);
                    const unsigned* zrow = z + (size_t)((row0 + r) >> 3) * groups;
                    const float sc =
                        __half2float(__ushort_as_half(s[(size_t)(row0 + r) * groups + g]));
                    const int zp = (int)((zrow[g] >> zsh) & 0xFu);
                    __half wf[OWL_W4G_KSTEP];
                    owl_w4g_expand16(wv[r], sc, zp, wf);
                    // x 必须按 **每个 k** 取（swizzle 位置 = k + (k>>5)）：
                    // 权重是 4 行共用，x 是 TOK_N 个 token 共用 ⇒ 内层按 i 取
                    // half2（1 次 LDS.32 拿 2 个 k），LDS:FMA = 1:2。
#pragma unroll
                    for (int i = 0; i < OWL_W4G_KSTEP; ++i) {
                        const int kk = base + i;
                        const int xoff = kk + (kk >> 5);
                        const float w1 = __half2float(wf[i]);
#pragma unroll
                        for (int t = 0; t < TOK_N; ++t) {
                            acc[r][t] = __fmaf_rn(w1, xs0[t * OWL_W4G_MT_XSTRIDE + xoff],
                                                  acc[r][t]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < rows) {
#pragma unroll
        for (int r = 0; r < OWL_W4G_MT_RPW; ++r) {
#pragma unroll
            for (int t = 0; t < TOK_N; ++t) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[r][t] += __shfl_down_sync(0xffffffffu, acc[r][t], off);
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < OWL_W4G_MT_RPW; ++r) {
#pragma unroll
                for (int t = 0; t < TOK_N; ++t) {
                    if (t < nt && row0 + r < rows) {
                        y[(size_t)(token0 + t) * rows + row0 + r] =
                            __float2half(acc[r][t]);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemm_w4a16_g32_mt8_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    owl_w4g_mt_body<8>(w, s, z, x, rows, cols, tokens, y);
}

extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemm_w4a16_g32_mt7_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    owl_w4g_mt_body<7>(w, s, z, x, rows, cols, tokens, y);
}

// ---------------------------------------------------------------------------
// **warp 级 k 切分档**（2026-12-10）：窄 rows 时把 k 切成 WPR 段并行
//
// 病：m=1 一行一 warp ⇒ CTA 数 = rows/8（hc down 只有 32、k/v 64），84 个 SM 空一半以上；
// 每 warp 要串行跑完 cols 个 k（8192 = 8 个 lane-step，延迟掩盖不足）。
// 法：一个 block 的 8 个 warp 里，**WPR 个 warp 共担同一行**、各吃 cols/WPR 的 k 段；
// 收尾在 smem 里按 **sub 升序**相加（确定性，无 atomic）⇒ 单发、零额外 scratch。
// CTA 数 = rows / (8/WPR)：WPR=4 时 hc down 32→128、k/v 64→256。
//
// 约束：cols % (WPR * 32) == 0（生产 2048/8192 对 WPR∈{1,2,4} 均满足）。
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_wpr_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int wpr,
    __half* __restrict__ y) {
    extern __shared__ __half xs[];          // cols（块内共用）
    __shared__ float part[OWL_W4G_WARPS];   // 每 warp 一个部分和（按 warp 序）
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rpb = OWL_W4G_WARPS / wpr;              // 每 block 行数
    const int sub = warp % wpr;                       // 本 warp 的 k 段
    const int row = blockIdx.x * rpb + warp / wpr;
    const int groups = cols >> 5;
    const int kseg = cols / wpr;

    const __half* xrow = x + (size_t)token * cols;
    for (int j = tid; j < cols; j += (int)blockDim.x) xs[j] = xrow[j];
    __syncthreads();

    float acc = 0.0f;
    if (row < rows) {
        const unsigned char* wrow =
            reinterpret_cast<const unsigned char*>(w) + (size_t)row * (cols / 2);
        const unsigned short* srow = s + (size_t)row * groups;
        const unsigned* zrow = z + (size_t)(row >> 3) * groups;
        const int zsh = 4 * (row & 7);
        const int kb = sub * kseg;
        for (int base = kb + lane * OWL_W4G_KSTEP; base < kb + kseg;
             base += 32 * OWL_W4G_KSTEP) {
            const int g = base >> 5;
            const float sc = __half2float(__ushort_as_half(srow[g]));
            const int zp = (int)((zrow[g] >> zsh) & 0xFu);
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (base >> 1));
            __half wf[OWL_W4G_KSTEP];
            owl_w4g_expand16(wv, sc, zp, wf);
#pragma unroll
            for (int i = 0; i < OWL_W4G_KSTEP; ++i) {
                acc = __fmaf_rn(__half2float(wf[i]), __half2float(xs[base + i]), acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    // 每行由 [r*WPR, (r+1)*WPR) 的 warp 分担 ⇒ 按 sub 升序加（确定性）
    if (warp < rpb && lane == 0) {
        float v = 0.0f;
        for (int q = 0; q < wpr; ++q) v += part[warp * wpr + q];
        const int rr = blockIdx.x * rpb + warp;
        if (rr < rows) y[(size_t)token * rows + rr] = __float2half(v);
    }
}

// ---------------------------------------------------------------------------
// **x 直读 global 档**（2026-12-10；WPR/shared staging 的反面教训）
//
// 实测：把 x 灌 shared 是**纯浪费** —— 每 block 灌一整行（hc down 16 KB × 32 block
// = 512 KB/发，权重才 1 MB ⇒ 流量 +50%，带宽从 ~250 掉到 123 GB/s）。
// 而 x 只有几 KB、被所有 block 读同一份 ⇒ 天然住 **L2**（几 TB/s），
// 直读即可；warp 内 lane 的 32 个 half 连成 64 B、整 warp 2 KB 连续 ⇒ 合并读。
// 本档 = 去 staging 版（无 `__syncthreads`、无 smem）。
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_g_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols,
    __half* __restrict__ y) {
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * OWL_W4G_WARPS + warp;
    if (row >= rows) return;
    const int groups = cols >> 5;
    const __half* xrow = x + (size_t)token * cols;
    const unsigned char* wrow =
        reinterpret_cast<const unsigned char*>(w) + (size_t)row * (cols / 2);
    const unsigned short* srow = s + (size_t)row * groups;
    const unsigned* zrow = z + (size_t)(row >> 3) * groups;
    const int zsh = 4 * (row & 7);

    float acc = 0.0f;
    for (int base = lane * OWL_W4G_KSTEP; base < cols;
         base += 32 * OWL_W4G_KSTEP) {
        const int g = base >> 5;
        const float sc = __half2float(__ushort_as_half(srow[g]));
        const int zp = (int)((zrow[g] >> zsh) & 0xFu);
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (base >> 1));
        // x：本 lane 的 **32 个 half = 64 B = 4 个 uint4**（不是 2 个！）
        // ⚠️ 2026-12-10 定谳：旧版只读 2 个 uint4（16 half）却索引 0..31
        // ⇒ 越界读 ⇒ hc down(256×8192) 输出溢出/NaN（LAW 探针 ±5.7e4、
        // 51/256 非有限；转成 marlin/g32 GEMM 后正确 ⇒ 单点在本核）。
        const uint4 xa = *reinterpret_cast<const uint4*>(xrow + base);
        const uint4 xb = *reinterpret_cast<const uint4*>(xrow + base + 8);
        const uint4 xc = *reinterpret_cast<const uint4*>(xrow + base + 16);
        const uint4 xd = *reinterpret_cast<const uint4*>(xrow + base + 24);
        const unsigned xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                                 xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
        __half wf[OWL_W4G_KSTEP];
        owl_w4g_expand16(wv, sc, zp, wf);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const unsigned u = xw[i >> 1];
            const unsigned short hb =
                (unsigned short)((i & 1) ? (u >> 16) : (u & 0xFFFFu));
            acc = __fmaf_rn(__half2float(wf[i]), __half2float(__ushort_as_half(hb)), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)token * rows + row] = __float2half(acc);
}

// ---------------------------------------------------------------------------
// **WPR + x 直读 global 档**（2026-12-12）—— 抄 Strata `q4_gemv.cu:16 k_s8_split`
//
// 上面 `_wpr_f16` 的门诊结论（2026-12-10 实测 hc down 8.5 → 12.5 µs）**不是 k 切分
// 的错**，是它仍把 x 灌 shared：每 block 灌一整行（hc down 16 KB × block 数），
// 权重才 1 MB ⇒ 流量 +50%，block 越多放大越多。Strata 的做法里 x 从不进 shared
// （`q4_gemv.cu:34` 直接 `float4` 读全局），靠"x 只有几 KB ⇒ 天然住 L2"。
//
// 本档 = `_g_f16` 的 x 直读姿势 + `_wpr_f16` 的 k 切分收尾（定序、无 atomic）。
// 语义与 `_g_f16` **同**（同 `(q−zp)·s` 先舍入 f16 的算术）；差别只有 f32 求和
// 顺序（k 分段）⇒ 门用 2e-4 相对容差，不是逐位门。
//
// 约束：`cols % (wpr * 32) == 0`（生产 2048/8192 × wpr∈{2,4} 满足）。
// ---------------------------------------------------------------------------
/// lane 负责的 32 个 k（`2 × uint4` 于旧版是错的：32 个 half = 4 × uint4）。
__device__ __forceinline__ float owl_w4g_g_split_lane(
    const unsigned char* __restrict__ wrow, const unsigned short* __restrict__ srow,
    const unsigned* __restrict__ zrow, const __half* __restrict__ xrow,
    const int base, const float sc, const int zp) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (base >> 1));
    const uint4 xa = *reinterpret_cast<const uint4*>(xrow + base);
    const uint4 xb = *reinterpret_cast<const uint4*>(xrow + base + 8);
    const uint4 xc = *reinterpret_cast<const uint4*>(xrow + base + 16);
    const uint4 xd = *reinterpret_cast<const uint4*>(xrow + base + 24);
    const unsigned xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                             xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    __half wf[OWL_W4G_KSTEP];
    owl_w4g_expand16(wv, sc, zp, wf);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < OWL_W4G_KSTEP; ++i) {
        const unsigned u = xw[i >> 1];
        const unsigned short hb = (unsigned short)((i & 1) ? (u >> 16) : (u & 0xFFFFu));
        acc = __fmaf_rn(__half2float(wf[i]), __half2float(__ushort_as_half(hb)), acc);
    }
    return acc;
}

/// **wpr 的生产选档**（drv 侧 `dense_gemv_w4a16_g32_g_silu_wpr` 必须同式）:
/// hc down 是这张表的唯一消费者 —— cols ≥ 8192 用 4（每 warp 2 个 lane-step），
/// 其余用 2；cols < 1024 不给本核（拆给 2 个 warp 只剩 1 步，反而不如一行一 warp）。
__device__ __forceinline__ int owl_w4g_gwpr_from_cols(const int cols) {
    return cols >= 8192 ? 4 : 2;
}

template <bool SILU>
__device__ __forceinline__ void owl_w4g_gwpr_body(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int wpr, const float escale,
    __half* __restrict__ y) {
    __shared__ float part[OWL_W4G_WARPS];
    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpb = OWL_W4G_WARPS / wpr;
    const int sub = warp % wpr;
    const int row = blockIdx.x * rpb + warp / wpr;
    const int groups = cols >> 5;
    const int kseg = cols / wpr;
    const __half* xrow = x + (size_t)token * cols;
    float acc = 0.0f;
    if (row < rows) {
        const unsigned char* wrow =
            reinterpret_cast<const unsigned char*>(w) + (size_t)row * (cols / 2);
        const unsigned short* srow = s + (size_t)row * groups;
        const unsigned* zrow = z + (size_t)(row >> 3) * groups;
        const int zsh = 4 * (row & 7);
        const int kb = sub * kseg;
        for (int base = kb + lane * OWL_W4G_KSTEP; base < kb + kseg;
             base += 32 * OWL_W4G_KSTEP) {
            const int g = base >> 5;
            acc += owl_w4g_g_split_lane(
                wrow, srow, zrow, xrow, base, __half2float(__ushort_as_half(srow[g])),
                (int)((zrow[g] >> zsh) & 0xFu));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (warp < rpb && lane == 0) {
        float v = 0.0f;
        for (int q = 0; q < wpr; ++q) v += part[warp * wpr + q];  // 定序（sub 升序）
        const int rr = blockIdx.x * rpb + warp;
        if (rr < rows) {
            if (SILU) {
                // 旧链三次 f16 舍入逐字复现（GEMV 落盘 → scale → silu，见 `_g_silu` 头注）
                const __half h0 = __float2half(v);
                const float t = __half2float(__float2half(__half2float(h0) * escale));
                y[(size_t)token * rows + rr] = __float2half(owl_w4g_silu_f(t));
            } else {
                y[(size_t)token * rows + rr] = __float2half(v);
            }
        }
    }
}

/// 纯 GEMV 版（对应 `owl_gemv_w4a16_g32_g_f16`；wpr 由调用方显式给，供台子扫档）。
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_gwpr_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int wpr,
    __half* __restrict__ y) {
    owl_w4g_gwpr_body<false>(w, s, z, x, rows, cols, wpr, 0.0f, y);
}

/// `scale·silu` epilogue 版（对应 `owl_gemv_w4a16_g32_g_silu_f16`；wpr 显式）。
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_gwpr_silu_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const int wpr, const float escale,
    __half* __restrict__ y) {
    owl_w4g_gwpr_body<true>(w, s, z, x, rows, cols, wpr, escale, y);
}

/// **生产入口**：签名与 `owl_gemv_w4a16_g32_g_silu_f16` **逐字相同**（7 张量/标量 +
/// 输出），wpr 在核内按 `owl_w4g_gwpr_from_cols` 定 ⇒ driver 只换入口名即可，
/// 模型侧零改动（与 `dense_gemm_w4a16_g32_add_shared_f16` 同款 name-swap）。
extern "C" __global__ void __launch_bounds__(OWL_W4G_WARPS * 32)
owl_gemv_w4a16_g32_g_silu_wpr_f16(
    const unsigned int* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ z, const __half* __restrict__ x,
    const int rows, const int cols, const float escale,
    __half* __restrict__ y) {
    owl_w4g_gwpr_body<true>(w, s, z, x, rows, cols, owl_w4g_gwpr_from_cols(cols),
                            escale, y);
}
