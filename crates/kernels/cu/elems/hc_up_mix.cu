// ============================================================================
// owl 语义算子族 —— **HC up（W4A16 g32）+ mix 单核（v4，2026-12-13 起为生产实现）**
//
// 台子账见 roadmap.local §38：v1 8.5~9.0µs → 本实现 5.6~5.9µs（1.45~1.6×），
// 与旧链（gemm+mix+inject）**逐字节相同**（台子门 v3/v4 均 0 差异）。
//
// 相对 v2（7.42µs，逐字节）的四处改动，**算术逐位不变**：
//
// ① **16 warp / 512 线程**：v1/v2 的 CTA 只有 4 个 GEMM warp（1 warp/调度器），
//    dequant/mma 的每条 LDS→mma 依赖链都无处藏（探针：每 stream dequant 1700 +
//    mma 870 cyc）。v4 把 warp 拆成 (stream c, 8 列组 cg) = 4×4 = 16 warp
//    （4 warp/调度器），每 warp 的 dequant/mma 都是 v2 的 1/4。
//    每 warp 的 smem 缓冲 = 8 行 × (128+8) halves（k 分两半滚，行跨度 136 halves
//    ⇒ 8 行落 bank 4g、4 个 t4 落 +0..3，mma 的 B 读 32 个 lane 全无冲突）。
// ② **dequant 走 f16 半精度**：`(q−zp)·s` 里 (q−zp) 是 ≤15 的整数（f16 精确），
//    再乘 f16 的 s ⇒ **一次 f16 舍入 = 与旧链 f32 乘再舍入逐位相同**。
//    所以 nibble→half2 用 256 项 LUT（1 条 LDS，省掉 2 条 quarter-rate 的 I2F），
//    再 `__hsub2` / `__hmul2`（全速），把 dequant 从「quarter-rate 转换」里救出来。
//
// mix：mma 的 fragment 约定与 v2 同（lane 的 cc[0..3] = token g/g+8 × 列 2t4/2t4+1），
// 先 f16 舍入写 `up_s[c][col][t]`（复用 `asbuf` 的 smem 空间，靠一次 __syncthreads 隔开）
// 再由 160 个线程按 **c 升序** 读 4 条 stream 做 σ/fma ⇒ 与旧链同序。
//
// inject：与 v2 同 —— 独立 CTA（任务 = (c, token)，128 线程 8 槽归约树逐位同），
// grid = h/32 + 4·t（t=5 ⇒ 84 CTA = 84 SM）。
//
// 前提：`H % 32 == 0`、`hc == 4`、`k == 256`、`t ≤ 16`。
// ============================================================================
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define HUM4_HC 4
#define HUM4_BN 32
#define HUM4_THREADS 512
#define HUM4_BK 256
#define HUM4_KH 128                       // 每次滚 k 的一半
#define HUM4_CS 34                        // 每个 32-k chunk 的跨度（17 words，奇数）
#define HUM4_S (4 * HUM4_CS)              // 每行跨度 136 halves：bank = 4g + 17·chunk + t4
                                          // ⇒ 32 个 (g,chunk) 组合落 32 个不同 bank
#define HUM4_DBM 16
#define HUM4_DSTRIDE (HUM4_BK + 8)
#define HUM4_TMAX 16
#define HUM4_UP_C 33                      // up_s 的 c 跨度（33×18 = 297 words ⇒ bank +9）
#define HUM4_UP_T 18

#ifdef HUM4_PROBE
#define HUM4_STAMP(slot)                                                     \
    do {                                                                     \
        if (blockIdx.x == 0 && tid == 0) {                                   \
            unsigned long long now = clock64();                              \
            ((unsigned*)inj)[slot] = (unsigned)(now - hum4_t_prev);          \
            hum4_t_prev = now;                                               \
        }                                                                    \
    } while (0)
#else
#define HUM4_STAMP(slot) do { } while (0)
#endif

// f16(1024+q) 的位型 = 0x6400 + q（q ≤ 15 时指数恒定、尾数恰好是 q）⇒ 两个 nibble
// 一次加法定型：(0x6400+q1)<<16 | (0x6400+q0) = (byte&0xF | (byte&0xF0)<<12) + 0x64006400
__device__ __forceinline__ __half2 hum4_q1024(unsigned byte) {
    const unsigned v = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const unsigned bits = v + 0x64006400u;
    return *reinterpret_cast<const __half2*>(&bits);
}

extern "C" __global__ void __launch_bounds__(HUM4_THREADS)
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
    __shared__ __half asbuf[HUM4_DBM][HUM4_DSTRIDE];   // 8.25 KB（后半复用为 up_s）
    __shared__ __half wsum[16][8][HUM4_S];             // 34.8 KB
    __shared__ unsigned lut[1];                        // （已废：改整数位型技巧，留位对齐）
    __shared__ float ired[8];

    const int nb = h / HUM4_BN;
    const int bx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t <= 0) return;
#ifdef HUM4_PROBE
    unsigned long long hum4_t_prev = clock64();
    unsigned long long hum4_t0 = hum4_t_prev;
#endif

    // ---- 独立 CTA：inject 任务 (c, token)（与 v1/v2 逐位同的 128 线程树）----
    if (bx >= nb) {
#ifdef HUM4_NO_INJ
        return;
#endif
        const int task = bx - nb;
        if (task >= HUM4_HC * t || tid >= 128) return;
        const int ci = task % HUM4_HC;
        const int token = task / HUM4_HC;
        const int lane = tid & 31;
        const int warp = tid >> 5;                      // 0..3
        const size_t nvec = (size_t)h & ~(size_t)7;
        float acc[2] = {0.0f, 0.0f};
        const __half* wc = winj + (size_t)ci * (size_t)(HUM4_HC * h);
#pragma unroll
        for (int si = 0; si < HUM4_HC; ++si) {
            const __half* xrow =
                xn + (size_t)token * (size_t)(HUM4_HC * h) + (size_t)si * h;
            const __half* ws = wc + (size_t)si * h;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const size_t u = (size_t)tid + (size_t)v * 128u;
                for (size_t i = u * 8; i < nvec; i += (size_t)256 * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4*>(xrow + i);
                    const uint4 vw = *reinterpret_cast<const uint4*>(ws + i);
                    const __half2* px = reinterpret_cast<const __half2*>(&vx);
                    const __half2* pw = reinterpret_cast<const __half2*>(&vw);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const __half2 hx = px[e];
                        const __half2 hw = pw[e];
                        acc[v] = fmaf(__low2float(hx), __low2float(hw), acc[v]);
                        acc[v] = fmaf(__high2float(hx), __high2float(hw), acc[v]);
                    }
                }
                for (size_t i = nvec + u; i < (size_t)h; i += (size_t)256) {
                    acc[v] = fmaf(__half2float(xrow[i]), __half2float(ws[i]), acc[v]);
                }
            }
        }
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            float a = acc[v];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) ired[2 * warp + v] = a;
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (tid == 0) {
            const float inv = 1.0f / (float)HUM4_HC;
            float sum = 0.0f;
            for (int i = 0; i < 8; ++i) sum += ired[i];
            inj[(size_t)ci * (size_t)t + token] =
                __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
        return;
    }

    const int block_n = bx * HUM4_BN;

    // ① （LUT 已由 hum4_q1024 的整数技巧替代）
    (void)lut;

    // ② low 的 LDG 先发（寄存器），再发权重（避免「STS 等 DRAM」把后面的 LDG 堵住）
    const int lr = tid >> 5;          // 行（token）
    const int lj = tid & 31;          // 每行 32 个 uint4
    uint4 vlow = make_uint4(0, 0, 0, 0);
    if (lr < t) vlow = *reinterpret_cast<const uint4*>(low + (size_t)lr * HUM4_BK +
                                                       (size_t)lj * 8);

    // ③ warp = (stream c, 8 列组)；lane = (warp 内行 g, k-half 内的 chunk qh)
    const int warp = tid >> 5;        // 0..15
    const int lane = tid & 31;
    const int c = warp & 3;
    const int cg = warp >> 2;         // 0..3
    const int g = lane >> 2;          // 0..7（8 列之一）
    const int qh = lane & 3;          // k-half 内 4 个 32-k chunk 之一
    const int t4 = qh;                // mma fragment 的 (k = 2·t4) 与输出列 2·t4 同一 lane

    const int dcol = block_n + cg * 8 + g;
    const int wn = c * h + dcol;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w) +
                              (size_t)wn * (HUM4_BK / 2);

    // 两个 k-half 的权重 + scale/zp 全预取
    uint4 raw[2];
    float sc[2];
    int zpv[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        raw[hh] = *reinterpret_cast<const uint4*>(wb + (size_t)hh * 64 + (size_t)qh * 16);
        // chunk 的字节偏移 = hh·64 + qh·16 ⇒ k = 128hh + 32qh ⇒ g32 组号 = 4hh + qh
        const int grp = 4 * hh + qh;
        sc[hh] = __half2float(__ushort_as_half(s[(size_t)wn * 8 + grp]));
        zpv[hh] = (int)((zp[(size_t)(wn >> 3) * 8 + grp] >> (4 * (wn & 7))) & 0xFu);
    }

    // ③' mix 的 xn 预取：mix 段 1582cyc 全是这 4 条冷 DRAM 读，提前发就全藏住
    const int nmix = t * HUM4_BN;
    int mix_tt = 0, mix_d = 0;
    unsigned xp[4] = {0u, 0u, 0u, 0u};
    if (tid < nmix) {
        mix_tt = tid / HUM4_BN;
        mix_d = block_n + (tid % HUM4_BN);
        const __half* px = xn + (size_t)mix_tt * (size_t)(HUM4_HC * h) + mix_d;
#pragma unroll
        for (int ci = 0; ci < HUM4_HC; ++ci) {
            xp[ci] = *reinterpret_cast<const unsigned*>(px + (size_t)ci * h);
        }
    }

    HUM4_STAMP(0);   // ① LDG 发射（low + 权重 + scale/zp + mix 的 xn）
    // ④ low 落 smem（l 行 × 32 chunk，一行 256 halves = 32×16B）
    if (lr < t) {
        __half* dst = &asbuf[lr][lj * 8];
        dst[0] = __ushort_as_half((unsigned short)(vlow.x & 0xFFFFu));
        dst[1] = __ushort_as_half((unsigned short)(vlow.x >> 16));
        dst[2] = __ushort_as_half((unsigned short)(vlow.y & 0xFFFFu));
        dst[3] = __ushort_as_half((unsigned short)(vlow.y >> 16));
        dst[4] = __ushort_as_half((unsigned short)(vlow.z & 0xFFFFu));
        dst[5] = __ushort_as_half((unsigned short)(vlow.z >> 16));
        dst[6] = __ushort_as_half((unsigned short)(vlow.w & 0xFFFFu));
        dst[7] = __ushort_as_half((unsigned short)(vlow.w >> 16));
    }
    __syncthreads();   // LUT + low 就绪
    HUM4_STAMP(1);   // ② bar（等 low LDG 回来 + LUT）

    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_kh = (lane >> 4) * 8;
    const unsigned a_base = (unsigned)__cvta_generic_to_shared(&asbuf[a_row][a_kh]);

    __half* wrow = &wsum[warp][g][0];
    float cc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        __syncwarp();
        // dequant：本 lane 的 16 B = 32 个 nibble → 32 个 halves，写 wsum[warp][g][32·qh + 2b]
        {
            // 减 (1024 + zp)：f16 在 [1024,2047] 区间内 ulp = 1，两整数相减精确
            const __half2 hzp = __floats2half2_rn((float)(1024 + zpv[hh]),
                                                 (float)(1024 + zpv[hh]));
            const __half2 hs = __floats2half2_rn(sc[hh], sc[hh]);
            const unsigned* words = reinterpret_cast<const unsigned*>(&raw[hh]);
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const unsigned byte = (words[b >> 2] >> (8 * (b & 3))) & 0xFFu;
                const __half2 q2 = hum4_q1024(byte);
                const __half2 d = __hmul2(__hsub2(q2, hzp), hs);
                *reinterpret_cast<__half2*>(&wrow[HUM4_CS * qh + 2 * b]) = d;
            }
        }
        __syncwarp();
        // 8 步 mma（k 升序；A 在 asbuf 的该 half 段）
#pragma unroll
        for (int kk = 0; kk < HUM4_KH; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_base + (unsigned)(hh * HUM4_KH + kk) * 2u));
            const int kb = (kk >> 5) * HUM4_CS + (kk & 31);   // chunk 有 2 halves 的间隙
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&wrow[kb + 2 * t4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&wrow[kb + 2 * t4 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(cc[0]), "+f"(cc[1]), "+f"(cc[2]), "+f"(cc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __syncwarp();
    HUM4_STAMP(3);   // ③ 两个 k-half 的 dequant + mma

    // ⑤ 等全部 warp 读完 asbuf，再把它当 up_s 用
    __syncthreads();
    HUM4_STAMP(4);
    __half* up_s = &asbuf[0][0];
    {
        const int col = cg * 8 + t4 * 2;
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int rloc = g + rh * 8;
            if (rloc < t && block_n + col + 1 < h) {
                up_s[((size_t)c * HUM4_UP_C + col) * HUM4_UP_T + rloc] =
                    __float2half(cc[2 * rh]);
                up_s[((size_t)c * HUM4_UP_C + col + 1) * HUM4_UP_T + rloc] =
                    __float2half(cc[2 * rh + 1]);
            }
        }
    }
    __syncthreads();
    HUM4_STAMP(5);   // ④ up 落 smem

    // ⑥ gate + mix（c 升序 fma，与旧链同序）
    if (tid < nmix) {
        const int col = tid % HUM4_BN;
        const float inv = 1.0f / (float)HUM4_HC;
        float acc = 0.0f;
#pragma unroll
        for (int ci = 0; ci < HUM4_HC; ++ci) {
            const float u =
                __half2float(up_s[((size_t)ci * HUM4_UP_C + col) * HUM4_UP_T + mix_tt]);
            const float gate = 1.0f / (1.0f + __expf(-u));
            const float xv =
                __half2float(__ushort_as_half((unsigned short)(xp[ci] & 0xFFFFu)));
            acc = fmaf(xv, gate, acc);
        }
        out[(size_t)mix_tt * h + mix_d] = __float2half(acc * inv);
    }
    HUM4_STAMP(6);   // ⑤ gate + mix
#ifdef HUM4_PROBE
    if (blockIdx.x == 0 && tid == 0) {
        ((unsigned*)inj)[13] = (unsigned)(clock64() - hum4_t0);
    }
#endif
}
