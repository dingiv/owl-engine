// ============================================================================
// owl 语义算子族 —— **HC up（W4A16 g32）+ mix 单核 v3**（2026-12-13，F3c 候选）
//
// 与 v1/v2 的差别：**扔掉 tensor core，改 GEMV（m = T ≤ 16，mma 浪费 11/16）**。
//
// 判据链（本机实测，见 roadmap §38）：
//   v1（mma，4 warp/CTA，4 条 stream 串行）：8.9~10.5 µs/发（ncu DRAM 14%、占用 9.9%）
//   v2（权重全预取 + scale/zp 不落 smem + wsum 双缓冲 + inject 任务解耦）：7.4 µs
//     探针钟（clock64，1.86 GHz）拆件：载入往返 ~1.2k cyc，dequant 4×~1.7k cyc，
//     mma 4×~0.87k cyc ⇒ **mma 段是 ldmatrix→LDS→mma 的串行链**（1 warp/scheduler，
//     没有 TLP 可藏）；而 GA102 的 fp16 张量核在 m=5 时有效吞吐 228×5/16 ≈ 71 MAC/cyc/SM，
//     **低于纯 fp32 的 128 MAC/cyc/SM** ⇒ mma 这条路在 m ≤ 8 时结构上就不划算。
//
// v3 形态（512 线程 = 16 warp，一条 stream × 8 列 = 一个 warp）：
//   · 每 lane 独占 **一行（c,d）的 1/4**（k 的一 quarter = 64 个 nibble = 2×16 B 连续载入），
//     warp 的 32 lane 合起来正好是 8 行 × 128 B = 1 KB **连续**（行跨度 = 128 B）；
//   · nibble 解包一次进寄存器（32 个 f16x2），**不落 smem、无 ldmatrix、无 barrier**；
//   · `low`（down 的输出，k=256）落 smem 供**广播**（quarter 间 padded 72 halves ⇒ 4 个
//     quarter 落 4 个不同 bank，同 quarter 的 8 个 lane 是同址 multicast ⇒ 无冲突）；
//   · 5~16 个 token 串行累加（fp32、k 升序），每 lane 每 token 64 FMA；
//   · 4 lane 的 quarter 用 `__shfl_down_sync(..., width=4)` 两阶归约；
//   · gate/sigmoid/mix 由**第二批线程**从 `up_s` 读 4 条 stream 做（c 升序 fma，
//     与旧链同序；σ 的输入是 f16(up)，与旧链同舍入点）；
//   · **inject 走独立 CTA**（任务 = (c, token)，128 线程的归约树与 v1 逐位同），
//     grid = h/32 + 4·t（t=5 ⇒ 84 CTA = 84 SM，正好铺满）。
//
// 逐位性：mix/gate/inject 与旧链**逐字节同**；`up` 的 k 求和顺序变了
// （mma 的 16×m16n8k16 链 → 每 lane 64 项 + 4 路归约）⇒ f32 差 ~1e-7 相对，
// 经 f16 舍入后是 0~1 ULP 的差异 ⇒ 门用 **ULP 直方图**（`bad_mix` 必须是 0 或 ≤1 ULP）。
//
// 前提：`H % 32 == 0`、`hc == 4`、`k == 256`、`t ≤ 16`。
// ============================================================================
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#define HUM3_HC 4
#define HUM3_BN 32
#define HUM3_THREADS 512
#define HUM3_BK 256
#define HUM3_QS 4            // 一行分 4 个 quarter
#define HUM3_QLEN 64          // 每 quarter 的 k 数
#define HUM3_QPAD 68          // low_s 的 quarter 跨度（f32；68 words ⇒ q0..q3 落 bank 0/4/8/12）
#define HUM3_TMAX 16
#define HUM3_COLPAD 8         // up_s 的列跨度（4 条 c + 4 pad）

__device__ __forceinline__ float hum3_lo(unsigned u) {
    return __half2float(__ushort_as_half((unsigned short)(u & 0xFFFFu)));
}
__device__ __forceinline__ float hum3_hi(unsigned u) {
    return __half2float(__ushort_as_half((unsigned short)(u >> 16)));
}

// 一个字节（2 nibble）→ f16x2：(q−zp)·s（与 v1 `hum_pair` 同式、同一次 f16 舍入）
__device__ __forceinline__ unsigned hum3_pair(unsigned char byte, float s, int zp) {
    const int q0 = ((int)(byte & 0xF) - zp);
    const int q1 = ((int)((byte >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

#ifdef HUM3_PROBE
#define HUM3_STAMP(slot)                                                     \
    do {                                                                     \
        if (blockIdx.x == 0 && tid == 0) {                                   \
            unsigned long long now = clock64();                              \
            ((unsigned*)inj)[slot] = (unsigned)(now - hum3_t_prev);          \
            hum3_t_prev = now;                                               \
        }                                                                    \
    } while (0)
#else
#define HUM3_STAMP(slot) do { } while (0)
#endif

extern "C" __global__ void __launch_bounds__(HUM3_THREADS)
owl_hc_up_mix3_f16(
    const __half* __restrict__ low,       // [T, BK]
    const unsigned int* __restrict__ w,   // [HC*H, BK/8] U32（nibble bank）
    const unsigned short* __restrict__ s, // [HC*H, BK/32] f16
    const unsigned* __restrict__ zp,      // [HC*H/8, BK/32] U32
    const __half* __restrict__ xn,        // [T, HC*H]（normed 拼接）
    const __half* __restrict__ winj,      // [HC, HC*H]（block_inject 权重）
    const int t, const int h,
    __half* __restrict__ inj,             // [HC, T]
    __half* __restrict__ out) {           // [T, H]
    __shared__ float low_s[HUM3_TMAX][HUM3_QS][HUM3_QPAD];
    __shared__ __half up_s[HUM3_TMAX][HUM3_BN][HUM3_COLPAD];

    const int nb = h / HUM3_BN;
    const int bx = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t <= 0) return;
#ifdef HUM3_PROBE
    unsigned long long hum3_t_prev = clock64();
    unsigned long long hum3_t0 = hum3_t_prev;
    unsigned long long hum3_gt0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(hum3_gt0));
#endif

    // ---- 独立 CTA：inject 任务 (c, token) ----
#ifdef HUM3_PROBE
    if (bx >= nb) return;
#endif
    if (bx >= nb) {
        const int task = bx - nb;
        if (task >= HUM3_HC * t || tid >= 128) return;
        const int ci = task % HUM3_HC;
        const int token = task / HUM3_HC;
        __shared__ float ired[8];
        const int lane = tid & 31;
        const int warp = tid >> 5;                      // 0..3
        const size_t nvec = (size_t)h & ~(size_t)7;
        float acc[2] = {0.0f, 0.0f};
        const __half* wc = winj + (size_t)ci * (size_t)(HUM3_HC * h);
#pragma unroll
        for (int si = 0; si < HUM3_HC; ++si) {
            const __half* xrow =
                xn + (size_t)token * (size_t)(HUM3_HC * h) + (size_t)si * h;
            const __half* ws = wc + (size_t)si * h;
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const size_t u = (size_t)tid + (size_t)v * 128u;
                for (size_t i = u * 8; i < nvec; i += (size_t)256 * 8) {
                    const uint4 vx = *reinterpret_cast<const uint4*>(xrow + i);
                    const uint4 vw = *reinterpret_cast<const uint4*>(ws + i);
                    // 与 v1 同序：e 升序、si 升序、v 各自独立累加
                    acc[v] = fmaf(hum3_lo(vx.x), hum3_lo(vw.x), acc[v]);
                    acc[v] = fmaf(hum3_hi(vx.x), hum3_hi(vw.x), acc[v]);
                    acc[v] = fmaf(hum3_lo(vx.y), hum3_lo(vw.y), acc[v]);
                    acc[v] = fmaf(hum3_hi(vx.y), hum3_hi(vw.y), acc[v]);
                    acc[v] = fmaf(hum3_lo(vx.z), hum3_lo(vw.z), acc[v]);
                    acc[v] = fmaf(hum3_hi(vx.z), hum3_hi(vw.z), acc[v]);
                    acc[v] = fmaf(hum3_lo(vx.w), hum3_lo(vw.w), acc[v]);
                    acc[v] = fmaf(hum3_hi(vx.w), hum3_hi(vw.w), acc[v]);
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
            const float inv = 1.0f / (float)HUM3_HC;
            float sum = 0.0f;
            for (int i = 0; i < 8; ++i) sum += ired[i];
            inj[(size_t)ci * (size_t)t + token] =
                __float2half(2.0f / (1.0f + __expf(-sum * inv)));
        }
        return;
    }

    // ---------------- GEMM + mix 段 ----------------
    const int block_n = bx * HUM3_BN;

    // ① low → 寄存器（**先发射 LDG**；STS 留到权重 LDG 之后，避免同 warp 里
    //    「STS 等 DRAM」把后面的权重 LDG 一起堵死 —— v3 首版就在这里多花了一个往返）
    const int nvec = t * (HUM3_BK / 8);   // uint4 数（每 uint4 = 8 个 half）
    const bool has_low = tid < nvec;
    float lf[8];
    if (has_low) {
        const uint4 v = *reinterpret_cast<const uint4*>(low + (size_t)tid * 8);
        lf[0] = hum3_lo(v.x); lf[1] = hum3_hi(v.x);
        lf[2] = hum3_lo(v.y); lf[3] = hum3_hi(v.y);
        lf[4] = hum3_lo(v.z); lf[5] = hum3_hi(v.z);
        lf[6] = hum3_lo(v.w); lf[7] = hum3_hi(v.w);
    }

    HUM3_STAMP(0);   // ① low 发射（→ smem）
    // ② warp = (stream c, 8 列组)；lane = (行 r, k quarter)
    const int warp = tid >> 5;               // 0..15
    const int lane = tid & 31;
    const int c = warp & 3;
    const int cg = warp >> 2;                // 0..3
    const int r = lane >> 2;                 // 0..7
    const int qs = lane & 3;                 // k quarter

    const int dcol = block_n + cg * 8 + r;
    const int wn = c * h + dcol;
    const unsigned char* rowb = reinterpret_cast<const unsigned char*>(w) +
                                (size_t)wn * (HUM3_BK / 2) + (size_t)qs * 32;
    // 权重全预取：本 lane 的 32 B（64 个 nibble）连续
    const uint4 w0 = *reinterpret_cast<const uint4*>(rowb);
    const uint4 w1 = *reinterpret_cast<const uint4*>(rowb + 16);
    // 两个 g32 组的 scale/zp
    const float sc0 = __half2float(__ushort_as_half(s[(size_t)wn * (HUM3_BK / 32) + 2 * qs]));
    const float sc1 = __half2float(__ushort_as_half(s[(size_t)wn * (HUM3_BK / 32) + 2 * qs + 1]));
    const int zp0 =
        (int)((zp[(size_t)(wn >> 3) * (HUM3_BK / 32) + 2 * qs] >> (4 * (wn & 7))) & 0xFu);
    const int zp1 =
        (int)((zp[(size_t)(wn >> 3) * (HUM3_BK / 32) + 2 * qs + 1] >> (4 * (wn & 7))) & 0xFu);

    // ③ nibble 解包一次进寄存器（32 个 f16x2 = 64 个 k 值）
    unsigned qd[32];
    // 注意：**不能**取 uint4 的地址（ptxas 会把局部数组落到 local memory）；
    // b 是常量（全展开）⇒ 三元式在编译期折叠成字段选择
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        const unsigned word = (b < 4) ? w0.x : (b < 8) ? w0.y : (b < 12) ? w0.z : w0.w;
        const unsigned byte = (word >> (8 * (b & 3))) & 0xFFu;
        qd[b] = hum3_pair((unsigned char)byte, sc0, zp0);
    }
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        const unsigned word = (b < 4) ? w1.x : (b < 8) ? w1.y : (b < 12) ? w1.z : w1.w;
        const unsigned byte = (word >> (8 * (b & 3))) & 0xFFu;
        qd[16 + b] = hum3_pair((unsigned char)byte, sc1, zp1);
    }

    HUM3_STAMP(1);   // ② 权重/scale/zp 载入 + qd 解包
    if (has_low) {
        const int tt = tid >> 5;              // /32（每 token 32 个 uint4）
        const int rem = tid & 31;
        const int qs = rem >> 3;
        const int j = rem & 7;
        float* dst = &low_s[tt][qs][j * 8];
        dst[0] = lf[0]; dst[1] = lf[1]; dst[2] = lf[2]; dst[3] = lf[3];
        dst[4] = lf[4]; dst[5] = lf[5]; dst[6] = lf[6]; dst[7] = lf[7];
    }
    __syncthreads();   // low_s 就绪
    HUM3_STAMP(2);   // ③ bar（等 low 落 smem）

    // ④ 逐 token：k 升序累加（每 lane 64 项）→ 4 lane 归约 → 写 up_s
    for (int tt = 0; tt < t; ++tt) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {   // 16 个 float4 = 本 lane 的 64 个 k（升序）
            const float4 vl = *reinterpret_cast<const float4*>(&low_s[tt][qs][j * 4]);
            a = fmaf(hum3_lo(qd[2 * j]), vl.x, a);
            a = fmaf(hum3_hi(qd[2 * j]), vl.y, a);
            a = fmaf(hum3_lo(qd[2 * j + 1]), vl.z, a);
            a = fmaf(hum3_hi(qd[2 * j + 1]), vl.w, a);
        }
        a += __shfl_down_sync(0xffffffffu, a, 2, 4);
        a += __shfl_down_sync(0xffffffffu, a, 1, 4);
        if (qs == 0) up_s[tt][cg * 8 + r][c] = __float2half(a);
        HUM3_STAMP(3 + (tt < 8 ? tt : 7));
    }

    HUM3_STAMP(11);   // ④ 全部 token 累加
    __syncthreads();   // up_s 就绪

    // ⑤ gate + mix（c 升序 fma，与旧链同序）
    {
        const int nmix = t * HUM3_BN;
        const float inv = 1.0f / (float)HUM3_HC;
        for (int idx = tid; idx < nmix; idx += HUM3_THREADS) {
            const int tt = idx / HUM3_BN;
            const int col = idx % HUM3_BN;
            const int d = block_n + col;
            float acc = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HUM3_HC; ++cc) {
                const float u = __half2float(up_s[tt][col][cc]);
                const float gate = 1.0f / (1.0f + __expf(-u));
                acc = fmaf(__half2float(xn[(size_t)tt * (size_t)(HUM3_HC * h) +
                                           (size_t)cc * h + d]),
                           gate, acc);
            }
            out[(size_t)tt * h + d] = __float2half(acc * inv);
        }
    }
    HUM3_STAMP(12);   // ⑤ gate + mix
#ifdef HUM3_PROBE
    if (blockIdx.x == 0 && tid == 0) {
        unsigned long long gt1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
        ((unsigned*)inj)[13] = (unsigned)(clock64() - hum3_t0);
        ((unsigned*)inj)[14] = (unsigned)(gt1 - hum3_gt0);   // ns
    }
#endif
}
