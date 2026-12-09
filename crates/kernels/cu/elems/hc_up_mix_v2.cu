// ============================================================================
// owl 语义算子族 —— **HC up（W4A16 g32）+ mix 单核 v2**（2026-12-13，F3b 候选）
//
// 与 `hc_up_mix.cu`（v1）**算术逐位相同**（dequant 同式、mma 同序、mix 同 c 升序），
// 只改**调度**。v1 的 ncu 判据：Duration 10.5µs · DRAM 14% · 占用 9.87% ·
// grid=64 CTA（< 84 SM）⇒ 并行度/延迟界，不是带宽或算力界。
// v1 的每 CTA 关键路径（4 条 stream **串行**）：
//     bar → scale/zp 落 smem → bar → 权重 16B 载入 → 32 次 dequant 写 smem → bar → mma
//   ⇒ 每 stream 2 次全局往返 + 3 次 bar（合计 12 bar），且下一 stream 的权重载入
//     被 bar 挡住，无法提前发射。
//
// v2 三处调度改动（**不动算术**）：
//   ① **权重全预取**：4 stream × 2 chunk 的 16B 权重 + 各自 scale/zp 全部在循环前
//      发射（每 lane 24 条独立载入 = 160B 在飞），循环里只剩寄存器→smem 的 dequant；
//   ② **scale/zp 不再落 smem**：每 lane 自己要的就是 (bn, q=2t4/2t4+1) 两个值
//      （同 warp 的 4 个 t4 lane 合起来正好 16B 连续），省掉每 stream 的两次 bar；
//   ③ **wsum 双缓冲**：下一 stream 的 dequant 写另一块 ⇒ 去掉 mma 后的 WAR bar。
//   合计 bar：1（A 就绪）+ 4（每 stream 1 次）= 5（v1 = 12）。
//
//   ④ **inject 任务与 token 解耦**：v1 是「CTA i 做 token i 的全部 4 条 c」
//      （只有 5 个 CTA × 128 线程 = 640 线程扛 400KB）；v2 改成
//      「任务 = (c, token)，1 任务/CTA」⇒ HC·t 个 CTA（t=5 时 20 个）各 128 线程。
//      **归约树逐位不变**：任务内部仍是 128 线程、u = tid / tid+128、
//      4 warp×2 槽、最后按 0..7 顺序求和 —— 与 v1 的每-c 累加完全同序。
//
// 前提：`H % 32 == 0`、`k(lowrank) == 256`、`hc == 4`、`t ≤ gridDim.x / hc`、`t ≤ 16`。
// ============================================================================
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define HUM2_HC 4
#define HUM2_THREADS 256
#define HUM2_GEMM_THREADS 128
#ifndef HUM2_BN
#define HUM2_BN 32
#endif
#define HUM2_BK 256
#define HUM2_GROUPS (HUM2_BK / 32)
#define HUM2_DBM 16
#define HUM2_DSTRIDE (HUM2_BK + 8)

__device__ __forceinline__ float hum2_sc(unsigned short bits) {
    return __half2float(__ushort_as_half(bits));
}

// 与 v1 `hum_pair` 同式：nibble 无符号 q、减 zp、乘 f16 位型 scale、一次 f16 舍入
__device__ __forceinline__ unsigned int hum2_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

// 命名 barrier：up 组（warps 0–3）与 inject 组（warps 4–7）各 128 线程
__device__ __forceinline__ void hum2_bar1() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void hum2_bar2() { asm volatile("bar.sync 2, 128;" ::: "memory"); }


// ---- 台子探针（HUM2_PROBE）：本 CTA 的阶段时钟（仅 blockIdx.x==0 / warp0 / lane0 写）----
#ifdef HUM2_PROBE
#define HUM2_STAMP(slot)                                                     \
    do {                                                                     \
        if (blockIdx.x == 0 && tid_all == 0) {                                   \
            unsigned long long now = clock64();                              \
            ((unsigned*)inj)[slot] = (unsigned)(now - hum2_t_prev);          \
            hum2_t_prev = now;                                               \
        }                                                                    \
    } while (0)
#else
#define HUM2_STAMP(slot) do { } while (0)
#endif

extern "C" __global__ void __launch_bounds__(HUM2_THREADS)
owl_hc_up_mix2_f16(
    const __half* __restrict__ low,       // [T, BK]
    const unsigned int* __restrict__ w,   // [HC*H, BK/8] U32（nibble bank）
    const unsigned short* __restrict__ s, // [HC*H, BK/32] f16
    const unsigned* __restrict__ zp,      // [HC*H/8, BK/32] U32
    const __half* __restrict__ xn,        // [T, HC*H]（normed 拼接）
    const __half* __restrict__ winj,      // [HC, HC*H]（block_inject 权重）
    const int t, const int h,
    __half* __restrict__ inj,             // [HC, T]
    __half* __restrict__ out) {           // [T, H]
    __shared__ __half wsum[2][HUM2_BN][HUM2_DSTRIDE];
    __shared__ __half as[HUM2_DBM][HUM2_DSTRIDE];

    const int tid_all = (int)threadIdx.x;
    const int block_n = (int)blockIdx.x * HUM2_BN;
#ifdef HUM2_PROBE
    unsigned long long hum2_t_prev = clock64();
    unsigned long long hum2_t0 = hum2_t_prev;
#endif
    if (block_n >= h || t <= 0) return;

    // ---- warps 4–7：inject 归约，任务 = (c, token) ----
#ifdef HUM2_NO_INJ
    if (tid_all >= HUM2_GEMM_THREADS) return;
#else
    if (tid_all >= HUM2_GEMM_THREADS) {
        const int task = (int)blockIdx.x;
        if (task >= HUM2_HC * t) return;
        const int ci = task % HUM2_HC;
        const int token = task / HUM2_HC;
        __shared__ float ired[HUM2_HC][8];
        const int tid = tid_all - HUM2_GEMM_THREADS;   // 0..127
        const int lane = tid & 31;
        const int warp = tid >> 5;                      // 0..3（模拟旧 8 个 warp）
        const size_t nvec = (size_t)h & ~(size_t)7;
        float acc[2] = {0.0f, 0.0f};
        const __half* wc = winj + (size_t)ci * (size_t)(HUM2_HC * h);
#pragma unroll
        for (int si = 0; si < HUM2_HC; ++si) {
            const __half* xrow =
                xn + (size_t)token * (size_t)(HUM2_HC * h) + (size_t)si * h;
            const __half* ws = wc + (size_t)si * h;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const size_t u = (size_t)tid + (size_t)v * 128u;
                for (size_t i = u * 8; i < nvec; i += (size_t)256 * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4*>(xrow + i);
                    const __half* hx = reinterpret_cast<const __half*>(&vx);
                    const uint4 vw = *reinterpret_cast<const uint4*>(ws + i);
                    const __half* hw = reinterpret_cast<const __half*>(&vw);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[v] = fmaf(__half2float(hx[e]), __half2float(hw[e]), acc[v]);
                    }
                }
                for (size_t i = nvec + u; i < (size_t)h; i += (size_t)256) {
                    acc[v] = fmaf(__half2float(xrow[i]), __half2float(ws[i]), acc[v]);
                }
            }
        }
        // warp 归约（与 v1 同序）+ 槽位 2w / 2w+1
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            float a = acc[v];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) ired[ci][2 * warp + v] = a;
        }
        hum2_bar2();
        if (tid == 0) {
            const float inv = 1.0f / (float)HUM2_HC;
            float sum = 0.0f;
            for (int i = 0; i < 8; ++i) sum += ired[ci][i];
            inj[(size_t)ci * (size_t)t + token] =
                __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
        return;
    }
#endif

#ifdef HUM2_NO_GEMM
    return;
#endif
    // ---- warps 0–3：up + mix ----
    const int tid = tid_all;
    const int lane = tid & 31;
    const int warp = tid >> 5;          // 0..3
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int bn = warp * 8 + g;        // 本 lane 在本 stream 32 行里的局部行

    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);

    // ① 权重 + scale/zp **全预取**（4 stream × 2 chunk，每 lane 24 条独立载入）
    uint4 raw[HUM2_HC][2];
    float sc[HUM2_HC][2];
    int zpp[HUM2_HC][2];
#pragma unroll
    for (int c = 0; c < HUM2_HC; ++c) {
        const int wn = c * h + block_n + bn;
        const unsigned char* rowb = wb + (size_t)wn * (HUM2_BK / 2);
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
            const int q = 2 * t4 + hq;
            raw[c][hq] = *reinterpret_cast<const uint4*>(rowb + (size_t)q * 16);
            sc[c][hq] = hum2_sc(s[(size_t)wn * HUM2_GROUPS + q]);
            zpp[c][hq] = (int)((zp[(size_t)(wn >> 3) * HUM2_GROUPS + q] >>
                                (4 * (wn & 7))) & 0xFu);
        }
    }

    HUM2_STAMP(0);   // ① 权重/scale/zp 发射（寄存器）
    // ② A（low）一次落 smem：16 行 × 256 halves（高行补零）
    {
        const int H8 = HUM2_BK / 8;
        for (int c = 0; c < HUM2_DBM * H8 / HUM2_GEMM_THREADS; ++c) {
            const int idx = tid + c * HUM2_GEMM_THREADS;
            const int r = idx / H8;
            const int j = idx % H8;
            const bool ok = r < t;
            *reinterpret_cast<uint4*>(&as[r][j * 8]) =
                ok ? *reinterpret_cast<const uint4*>(low + (size_t)r * HUM2_BK +
                                                     (size_t)j * 8)
                   : make_uint4(0, 0, 0, 0);
        }
    }
    HUM2_STAMP(1);   // ② low 载入 → smem
    hum2_bar1();   // as 就绪（wsum 首轮无人读过，无需 WAR）
    HUM2_STAMP(2);   // bar（等 4 个 warp 的 low + 权重完成）

    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_kh = (lane >> 4) * 8;
    const unsigned a_base = (unsigned)__cvta_generic_to_shared(&as[a_row][a_kh]);

    float mix[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // (token g / g+8) × (col 2t4 / +1)
    const int col = block_n + warp * 8 + t4 * 2;

#pragma unroll
    for (int c = 0; c < HUM2_HC; ++c) {
        const int buf = c & 1;
        if (c >= 2) hum2_bar1();   // WAR：第 c-2 个 stream 的 mma 读完同一块缓冲
        // dequant（寄存器 → smem，两 chunk）
#pragma unroll
        for (int hq = 0; hq < 2; ++hq) {
            const int q = 2 * t4 + hq;
            const unsigned char* rp = reinterpret_cast<const unsigned char*>(&raw[c][hq]);
            unsigned* dst = reinterpret_cast<unsigned*>(&wsum[buf][bn][q * 32]);
#pragma unroll
            for (int b = 0; b < 16; ++b) dst[b] = hum2_pair(&rp[b], sc[c][hq], zpp[c][hq]);
        }
        hum2_bar1();   // wsum 就绪
        HUM2_STAMP(3 + 2 * c);   // dequant + bar（第 c 个 stream）
        float cc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < HUM2_BK; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_base + (unsigned)kk * 2u));
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&wsum[buf][bn][kk + 2 * t4]);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(&wsum[buf][bn][kk + 2 * t4 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        HUM2_STAMP(4 + 2 * c);   // mma（第 c 个 stream）
        // mix 累加：本 lane 的两行 × 两列（`col + 1 < h` 与旧 GEMM 同界）
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rloc = g + rh * 8;
            if (rloc < t && col + 1 < h) {
                const __half* xrow =
                    xn + (size_t)rloc * (size_t)(HUM2_HC * h) + (size_t)c * h;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float u16 = __half2float(__float2half(cc[2 * rh + e]));
                    const float gate = 1.0f / (1.0f + __expf(-u16));
                    mix[2 * rh + e] = fmaf(__half2float(xrow[col + e]), gate, mix[2 * rh + e]);
                }
            }
        }
    }

    HUM2_STAMP(12);   // 4 条 stream 的 mix（含 xn 载入）
    // ③ 写回：out = f16(acc · 1/HC)
    {
        const float inv = 1.0f / (float)HUM2_HC;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rloc = g + rh * 8;
            if (rloc < t && col + 1 < h) {
                out[(size_t)rloc * h + col] = __float2half(mix[2 * rh] * inv);
                out[(size_t)rloc * h + col + 1] = __float2half(mix[2 * rh + 1] * inv);
            }
        }
    }
#ifdef HUM2_PROBE
    if (blockIdx.x == 0 && tid_all == 0) {
        ((unsigned*)inj)[13] = (unsigned)(clock64() - hum2_t0);
    }
#endif
}
