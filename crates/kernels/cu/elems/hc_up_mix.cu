// ============================================================================
// owl 语义算子族 —— **HC up（W4A16 g32）+ mix 单核**（2026-12-10，F3）
//
// 旧链（每 HC 块 2 发）：
//   ① `owl_dense_gemm_w4a16_g32_f16`：up = low[T,256] · Wup^T，Wup [4H,256]
//      ⇒ 写 [T, 4H]（T=5 时 80 KB），
//   ② `owl_hc_mix_gate_inject_f16`：out[t,d] = (1/4)·Σ_c xn[c,t,d]·σ(up[t,c·H+d])
//      ⇒ 再把 ① 的 [T,4H] 整块读回来。
//
// 本核把两发并成 **一发**（`up` 的 fragment **不落盘**）：
//   grid = (H/32)  ← 一个 CTA 负责 **4 条 stream 的同一 32 列段**
//   block = **256**（8 warp）：
//     warps 0–3 = up+mix（与 ① 的 tile 同骨架，名字 barrier 1）
//     warps 4–7 = inject 归约（名字 barrier 2）
//   两组**并发**、写各自的输出（`out[T,H]` / `inj[HC,T]`），互不等待。
//   inject 段用 4 个 warp **模拟旧的 8 个 warp**（每线程带 lo/hi 两个累加器，
//   对应旧 tid 与 tid+128；smem 槽 2w / 2w+1，最后仍按 0..7 顺序求和）
//   ⇒ 与 `owl_hc_inject_f16`（block 256）**逐位相同**。
//
// 分件帐（3080，生产几何 t=5）：up_gemm 6.99 + mix 3.0 + inject 5.09 µs；
// 并发后 = max(GEMM+mix, inject) + launch ≈ 9.5~10 µs ⇒ 每个 HC 块 −5 µs。
// 关键：`d` 的求和域（4 条 stream 的同列）必须落在同一 CTA 内 —— 旧 ② 的
// CTA 只覆盖一条 stream（grid.x = H/32 但 up 的行按 stream 分段），跨 CTA
// 就只能读全局。这里把「列段」当并行轴、把 stream 当**循环**，于是
//   - `low` 行只 stage 一次（旧 ① 里每 CTA 也要 stage 一次，但只有 1/4 的
//     CTA 数量 ⇒ 本核 low 读量 = 旧的 1/4）；
//   - 权重字节不变（4 条 stream × 32 行 × k/2，全 bank 一遍）；
//   - `up` 的 [T,4H] 写 + 读**整个消失**。
//
// 算术逐位同旧链：
//   - up 侧与 `owl_dense_gemm_w4a16_g32_f16` 的 cols==BK 档（`gud_body_dense`）
//     同式：`(q−zp)·s` 一次 f16 舍入、k 升序、mma.m16n8k16 同序、末次 f16；
//   - mix 侧与 `owl_hc_mix_gate_f16` 同式：`g = 1/(1+expf(-f32(u)))`、
//     `acc = fmaf(f32(xn), g, acc)`（c 升序）、`out = f16(acc · 1/HC)`。
//   门 = `hc_up_mix_matches_chain`（旧链 up→mix 逐字节）。
//
// 前提：`H % 32 == 0`、`k(lowrank) == 256`、`hc == 4`、`t ≤ 16`（单 m-tile）。
// ============================================================================
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define HUM_HC 4
#define HUM_THREADS 256
#define HUM_GEMM_THREADS 128
#define HUM_BN 32            // 每条 stream 的输出列宽（= 一个 CTA 的列段）
#define HUM_BK 256           // k = hc_lowrank
#define HUM_GROUPS (HUM_BK / 32)
#define HUM_WSTRIDE (HUM_BK / 2 + 16)
#define HUM_DBM 16
#define HUM_DSTRIDE (HUM_BK + 8)
#define HUM_WCHUNKS (HUM_BN * (HUM_BK / 32))

// 与旧的 g32 装载面同式（dense g32 bank：scale 是 f16 位型、nibble = 无符号 q）
__device__ __forceinline__ float hum_sc(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ unsigned int hum_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

// 命名 barrier（PTX `bar.sync <id>, <count>`）：两组各 128 线程，互不干扰
__device__ __forceinline__ void hum_bar1() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void hum_bar2() { asm volatile("bar.sync 2, 128;" ::: "memory"); }

extern "C" __global__ void __launch_bounds__(HUM_THREADS)
owl_hc_up_mix_f16(
    const __half* __restrict__ low,       // [T, BK]
    const unsigned int* __restrict__ w,   // [HC*H, BK/8] U32（nibble bank）
    const unsigned short* __restrict__ s, // [HC*H, BK/32] f16
    const unsigned* __restrict__ zp,      // [HC*H/8, BK/32] U32
    const __half* __restrict__ xn,        // [T, HC*H]（normed 拼接）
    const __half* __restrict__ winj,      // [HC, HC*H]（block_inject 权重）
    const int t, const int h,
    __half* __restrict__ inj,             // [HC, T]
    __half* __restrict__ out) {           // [T, H]
    __shared__ __half wsum[HUM_BN][HUM_DSTRIDE];
    __shared__ float s_sc[HUM_BN][HUM_GROUPS];
    __shared__ int s_zp[HUM_BN][HUM_GROUPS];
    __shared__ __half as[HUM_DBM][HUM_DSTRIDE];

    const int tid_all = (int)threadIdx.x;
    const int block_n = (int)blockIdx.x * HUM_BN;   // 列段（0..h-32）
    if (block_n >= h || t <= 0) return;

    // ---- warps 4–7：inject 归约（与 `owl_hc_inject_f16` 的 256-thread 树逐位同）----
    if (tid_all >= HUM_GEMM_THREADS) {
        const int token = (int)blockIdx.x;   // 每 token 一个 CTA 做 inject
        if (token >= t) return;
        __shared__ float ired[HUM_HC][8];
        const int tid = tid_all - HUM_GEMM_THREADS;    // 0..127
        const int lane = tid & 31;
        const int warp = tid >> 5;                      // 0..3（模拟旧 8 个 warp）
        const size_t nvec = (size_t)h & ~(size_t)7;
        float acc[2][HUM_HC];
#pragma unroll
        for (int v = 0; v < 2; ++v)
#pragma unroll
            for (int c = 0; c < HUM_HC; ++c) acc[v][c] = 0.0f;
        // 旧 block 256 ⇒ 元素 i = u*8 + k*2048；本组 128 线程各带 u = tid 与 tid+128
#pragma unroll
        for (int s = 0; s < HUM_HC; ++s) {
            const __half* xrow = xn + (size_t)token * (size_t)(HUM_HC * h) + (size_t)s * h;
            const __half* ws = winj + (size_t)s * h;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const size_t u = (size_t)tid + (size_t)v * 128u;
                for (size_t i = u * 8; i < nvec; i += (size_t)256 * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4*>(xrow + i);
                    const __half* hx = reinterpret_cast<const __half*>(&vx);
#pragma unroll
                    for (int c = 0; c < HUM_HC; ++c) {
                        const uint4 vw = *reinterpret_cast<const uint4*>(
                            ws + (size_t)c * (size_t)HUM_HC * h + i);
                        const __half* hw = reinterpret_cast<const __half*>(&vw);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[v][c] = fmaf(__half2float(hx[e]),
                                             __half2float(hw[e]), acc[v][c]);
                        }
                    }
                }
                for (size_t i = nvec + u; i < (size_t)h; i += (size_t)256) {
                    const float xv = __half2float(xrow[i]);
#pragma unroll
                    for (int c = 0; c < HUM_HC; ++c) {
                        acc[v][c] = fmaf(xv, __half2float(ws[(size_t)c * (size_t)HUM_HC * h + i]),
                                         acc[v][c]);
                    }
                }
            }
        }
        // warp 归约（与旧同序）+ 槽位 2w / 2w+1
#pragma unroll
        for (int v = 0; v < 2; ++v) {
#pragma unroll
            for (int c = 0; c < HUM_HC; ++c) {
                float a = acc[v][c];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
                if (lane == 0) ired[c][2 * warp + v] = a;
            }
        }
        hum_bar2();
        if (tid == 0) {
            const float inv = 1.0f / (float)HUM_HC;
#pragma unroll
            for (int c = 0; c < HUM_HC; ++c) {
                float sum = 0.0f;
                for (int i = 0; i < 8; ++i) sum += ired[c][i];
                inj[(size_t)c * (size_t)t + token] =
                    __float2half(2.0f / (1.0f + __expf(-sum * inv)));
            }
        }
        return;
    }

    // ---- warps 0–3：up + mix ----
    const int tid = tid_all;
    const int lane = tid & 31;
    const int warp = tid >> 5;          // 0..3
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);

    // ① A（low）一次落 smem：16 行 × 256 halves（高行补零）
    {
        const int H8 = HUM_BK / 8;                  // 每行 32 个 uint4
        for (int c = 0; c < HUM_DBM * H8 / HUM_GEMM_THREADS; ++c) {
            const int idx = tid + c * HUM_GEMM_THREADS;
            const int r = idx / H8;
            const int j = idx % H8;
            const bool ok = r < t;
            *reinterpret_cast<uint4*>(&as[r][j * 8]) =
                ok ? *reinterpret_cast<const uint4*>(low + (size_t)r * HUM_BK + (size_t)j * 8)
                   : make_uint4(0, 0, 0, 0);
        }
    }

    // ② 逐 stream：wsum 展开 → mma → mix 累加（c 升序，与旧链同序）
    float mix[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // (token g / g+8) × (col 2t4 / +1)
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_kh = (lane >> 4) * 8;
    const unsigned a_base = (unsigned)__cvta_generic_to_shared(&as[a_row][a_kh]);

    for (int c = 0; c < HUM_HC; ++c) {
        const int row0 = c * h + block_n;       // bank 行（全局）
        const int bn = warp * 8 + g;            // 本 lane 的行（段内局部）
        const int wn = row0 + bn;
        hum_bar1();
        if (t4 == 0) {
#pragma unroll
            for (int q = 0; q < HUM_GROUPS; ++q) {
                s_sc[bn][q] = hum_sc(s[(size_t)wn * HUM_GROUPS + q]);
                s_zp[bn][q] =
                    (int)((zp[(size_t)(wn >> 3) * HUM_GROUPS + q] >> (4 * (wn & 7))) & 0xFu);
            }
        }
        hum_bar1();
        // 权重展开（每 lane 2 组 × 16 字节）
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
            const int q = 2 * t4 + hq;
            unsigned char raw[16];
            *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(
                wb + (size_t)wn * (HUM_BK / 2) + (size_t)q * 16);
            unsigned* dst = reinterpret_cast<unsigned*>(&wsum[bn][q * 32]);
            const float sc = s_sc[bn][q];
            const int zpp = s_zp[bn][q];
#pragma unroll
            for (int b = 0; b < 16; ++b) dst[b] = hum_pair(&raw[b], sc, zpp);
        }
        hum_bar1();

        float cc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < HUM_BK; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_base + (unsigned)kk * 2u));
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&wsum[bn][kk + 2 * t4]);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(&wsum[bn][kk + 2 * t4 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        // ③ mix 累加：本 lane 的两行 × 两列（`col + 1 < h` 与旧 GEMM 同界）
        const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rloc = g + rh * 8;
            if (rloc < t && col + 1 < h) {
                const __half* xrow = xn + (size_t)rloc * (size_t)(HUM_HC * h) + (size_t)c * h;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float u16 = __half2float(__float2half(cc[2 * rh + e]));
                    const float gate = 1.0f / (1.0f + __expf(-u16));
                    mix[2 * rh + e] =
                        fmaf(__half2float(xrow[col + e]), gate, mix[2 * rh + e]);
                }
            }
        }
    }

    // ④ 写回：out = f16(acc · 1/HC)（与 `owl_hc_mix_gate_f16` 同式）
    {
        const int col = block_n + warp * 8 + t4 * 2;
        const float inv = 1.0f / (float)HUM_HC;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rloc = g + rh * 8;
            if (rloc < t && col + 1 < h) {
                out[(size_t)rloc * h + col] = __float2half(mix[2 * rh] * inv);
                out[(size_t)rloc * h + col + 1] = __float2half(mix[2 * rh + 1] * inv);
            }
        }
    }
}
