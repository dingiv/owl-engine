// ============================================================================
// owl 基础算子族 —— **MoE expert gate+up+SiLU 单核融合 v2**（2026-12-08）
//
// 为什么有 v2（v1 的定谳数据，全部在 crates/kernels/tests/moe_expert_gu_bench.rs 里可复跑）:
//   ① 纯装载地板（同 tile 形状、零计算）：BK=128（每行 64 B）→ 63.2 µs / 564 GB/s；
//      BK=256（每行 128 B = 整 cache line）→ **40.7 µs / 876 GB/s（94% 峰值）**；
//      float4 纯流读同字节 42.7 µs。⇒ **权重行的连续字节数 < 128 B 就拿不到带宽**。
//   ② v1 在 BK=128 下 90 µs，其中装载地板 63 µs ⇒ 计算只多摊 27 µs；但 smem 21.5 KB
//      只给 4 CTA/SM（16 warps），且每级 `cp.async.wait_group 0` 把整级排空 ⇒ 4 个 CTA
//      相位锁死后一起等 DRAM，计算与装载几乎不重叠。
//   ③ BK=256 直接搬进 v1（A 走直读省 smem）→ 4 CTA/SM、87 µs：地板降到 41 µs，
//      但计算仍摊 46 µs ⇒ **瓶颈从“装载形状”变成“重叠不足（常驻 warp 太少）”**。
//      同一份代码把 A 或 B 整条抽掉都不省时间（no-A 88 µs / no-B 70 µs）⇒ 不是字节量，
//      是“等待”本身；把 smem 压到 21.5 KB 以下才是加常驻的正道。
//
// v2 结构（学 Strata moe_mma.cuh 的“单级 smem + 下一级原始字节进寄存器”）:
//   - **单级** smem 只存 raw nibble（32 行 × 128 B × 2 矩阵 ≈ 9.2 KB），不双缓冲；
//     下一级的 raw 字节用 `LDG.128` 提前打进**寄存器**（每线程 4×16 B = 16 regs），
//     预取不占 smem ⇒ 每 CTA ≈ 13.4 KB（含 A），常驻 **6~8 CTA/SM**（v1 是 4）。
//   - 每个 k-step（BK=256）一次 `LDG`（下一级）→ 一次 `STS`（本级）→ 16 步 mma；
//     LDG 的整段延迟被本级 mma 覆盖。
//   - **A 只存 8 行**（verify 每专家 ≤ 8 entries；`(g+8)&7 = g` 别名 ⇒ mma 的 M 高 8 行
//     复算同一批行，结果丢弃）⇒ A smem 8×264×2 = 4.2 KB，且 A fragment 由 4 条 LDS 降到 2 条。
//   - scale/zp 进**寄存器**（每级 2×LDG.128 + 2×LDG.32；kk 循环全展开 ⇒ 索引是编译期常量，
//     不落 local），smem 里不再有 scale 面。
//   - 算术与 v1 **逐位一致**：`(float)q * s` 后一次 f16 舍入（scale 是 bf16 ⇒ 转 f16 无损），
//     silu·up 同 v1 的两次铸半再 float 计算。
//
// 前提：`cols % 256 == 0`（Qwen4 H=2048 ✓）；否则调用方走 v1。
// ============================================================================

#include <cuda_fp16.h>
typedef unsigned int uint32_t;

// **可覆盖**（2026-12-14 波量化台子 `gu2_wave_bench` 用 -D 扫 BN/线程数；
// 生产不带 -D ⇒ 与旧值逐字同）
#ifndef GU2_BN
#define GU2_BN 32
#endif
#define GU2_BK 256
#define GU2_GROUPS (GU2_BK / 32)
// v4：scale/zp 全 k 组一次装进 smem 的上界（Qwen4 H=2048 ⇒ groups=64）
#ifndef GU2_MAXG
#define GU2_MAXG 64
#endif
#define GU2_WSTRIDE (GU2_BK / 2 + 16)
#define GU2_ABM 8
#define GU2_ASTRIDE (GU2_BK + 8)
#define GU2_ACHUNKS (GU2_ABM * (GU2_BK / 8))
#define GU2_WCHUNKS (GU2_BN * (GU2_BK / 32))
#ifndef GU2_THREADS
#define GU2_THREADS 128
#endif
// A（激活）走全局直读（L1/L2 热，唯一数据 8×256×2 = 4 KB/级）：省 4.2 KB smem 换常驻 CTA。
// 2026-12-08 实测：见 bench（A 只有 160 KB/发，L2 命中 ⇒ 抽掉它几乎不省时间）。
#ifndef OWL_GU2_A_GLOBAL
#define OWL_GU2_A_GLOBAL 0
#endif
// 反量化走 half2（1024 技巧 + hsub2/hmul2，无 I2F）；舍入与标量路**逐位一致**
// （2026-12-10 台子实测：t=5 生产几何 24.97 → 21.82 µs/发，−12.6%；
//   同台子 `[check]` 与旧链 gate→up→silu_and_mul 逐字节 0 差异 ⇒ 默认开）
#ifndef OWL_GU2_DEQ_H2
#define OWL_GU2_DEQ_H2 1
#endif

__device__ __forceinline__ float gu2_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// 与 v1 / cu/ln/silu_and_mul.cu 同算术（逐位一致）
__device__ __forceinline__ unsigned int gu2_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

// 两个「k 相隔 8」的字节 → 2 个 half2（各 2 个权重），scale/zp 在 half2 域折。
// 1024 技巧：f16 位型 0x6400 + q（q ≤ 15）恰好等于 1024 + q（f16 在 1024 处的间距 = 1）⇒
// hsub2 出去再 hmul2 就是**一次舍入**的 q·s，与标量路 f16(RN(q*s)) 逐位同。
__device__ __forceinline__ void gu2_pair_h2(
    unsigned char ba, unsigned char bb, __half2 s2, __half2 zp2,
    unsigned int& lo, unsigned int& hi) {
    // mma 的 B 寄存器 = {k=2t4, k=2t4+1}（同字节的低/高半字节）与 {k+8, k+9}（下一个字节）
    const unsigned int plo = 0x64006400u | (unsigned int)(ba & 0xF) |
                             (((unsigned int)(ba >> 4) & 0xF) << 16);
    const unsigned int phi = 0x64006400u | (unsigned int)(bb & 0xF) |
                             (((unsigned int)(bb >> 4) & 0xF) << 16);
    __half2 a = __hsub2(*reinterpret_cast<const __half2*>(&plo), zp2);
    __half2 b = __hsub2(*reinterpret_cast<const __half2*>(&phi), zp2);
    a = __hmul2(a, s2);
    b = __hmul2(b, s2);
    lo = *reinterpret_cast<const unsigned int*>(&a);
    hi = *reinterpret_cast<const unsigned int*>(&b);
}

__device__ __forceinline__ __half gu2_silu_mul(float g0, float u0) {
    const __half gh = __float2half(g0);
    const __half uh = __float2half(u0);
    const float g = __half2float(gh);
    const float u = __half2float(uh);
    return __float2half((g / (1.0f + expf(-g))) * u);
}

// 一级权重（BN 行 × BK nibble）× 2 矩阵 → 寄存器；越界行按 0 字节（v1 同语义）
__device__ __forceinline__ void gu2_fetch(
    uint4* p0, uint4* p1,
    const unsigned char* __restrict__ w0, const unsigned char* __restrict__ w1,
    int rows, int cols, int block_n, int k0, int tid) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tid + c * GU2_THREADS;
        const int r = idx / (GU2_BK / 32);
        const int off = (idx % (GU2_BK / 32)) * 16;
        const int n = block_n + r;
        const bool ok = n < rows;
        const unsigned char* s0 = ok ? w0 + (size_t)n * (cols / 2) + k0 / 2 + off : w0;
        const unsigned char* s1 = ok ? w1 + (size_t)n * (cols / 2) + k0 / 2 + off : w1;
        p0[c] = ok ? *reinterpret_cast<const uint4*>(s0) : make_uint4(0, 0, 0, 0);
        p1[c] = ok ? *reinterpret_cast<const uint4*>(s1) : make_uint4(0, 0, 0, 0);
    }
}

// A（激活）一级：8 行 × BK halves（`src_row` 非空时按 token 行 gather）
__device__ __forceinline__ void gu2_fetch_a(
    uint4* pa, const __half* __restrict__ x, int cols, int m_base,
    int m_count, int k0, int tid, const float* __restrict__ src_row) {
#pragma unroll
    for (int c = 0; c < (GU2_ACHUNKS / GU2_THREADS); ++c) {
        const int idx = tid + c * GU2_THREADS;
        const int r = idx / (GU2_BK / 8);
        const int j = idx % (GU2_BK / 8);
        const bool ok = r < m_count;
        const int arow = (src_row && ok) ? (int)src_row[m_base + r] : (m_base + r);
        const __half* src = ok ? x + (size_t)arow * cols + k0 + j * 8 : x;
        pa[c] = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
    }
}

// **占用率实验闸**（2026-12-08 ncu 定谳）：生产内实测 DRAM 47.6% / SM 29% / IPC 1.68 /
// 118 regs/线程 ⇒ 4 CTA/SM、occupancy 25.9% ⇒ **延迟受限**（两个管都半闲）。
// `GU2_MIN_CTA` = `__launch_bounds__` 的 minBlocksPerMultiprocessor，用寄存器上限换常驻：
// 6 CTA ⇒ 每线程 ≤ 65536/(128·6) = 85 regs（编译器可能 spill，实测为准）。
#ifndef GU2_MIN_CTA
#define GU2_MIN_CTA 4
#endif
// 入口体（模板化：`GSRC` = A 行来自 `src_row` 的 gather 而非连续行）
template <int GSRC>
__device__ __forceinline__ void gu2_body(
    const __half* __restrict__ xe,        // [n, cols] 或 [T, cols]（GSRC）
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ wg,
    const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg,
    const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su,
    const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    const float* __restrict__ src_row,
    __half* __restrict__ y) {
    __shared__ unsigned char bs0[GU2_BN][GU2_WSTRIDE];
    __shared__ unsigned char bs1[GU2_BN][GU2_WSTRIDE];
#if OWL_GU2_A_GLOBAL
    __shared__ __half as[1][GU2_ASTRIDE];
#else
    __shared__ __half as[GU2_ABM][GU2_ASTRIDE];
#endif

    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* wge = wg + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sge = sg + (size_t)ex * rows * (size_t)groups;
    const unsigned* zge = zg + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const unsigned char* wue = wu + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sue = su + (size_t)ex * rows * (size_t)groups;
    const unsigned* zue = zu + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GU2_BN;
    const int bn = warp * 8 + g;              // 本 lane 的输出行（smem 行号）
    const int wn = block_n + bn;              // 权重全局行号

    // 每专家最多 8 个 entry 一轮（>8 时分段，权重重读一次，生产上 T=5/top_k=8 不会触发）
    for (int m = start; m < stop; m += GU2_ABM) {
        const int cnt = min(GU2_ABM, stop - m);

        float c0[4] = {}, c1[4] = {};

        // 预取级 0（权重 + 激活）
        uint4 p0[2], p1[2], pa[GU2_ACHUNKS / GU2_THREADS];
        gu2_fetch(p0, p1, wge, wue, rows, cols, block_n, 0, tid);
#if !OWL_GU2_A_GLOBAL
        gu2_fetch_a(pa, xe, cols, m, cnt, 0, tid, GSRC ? src_row : nullptr);
#endif

        for (int k0 = 0; k0 < cols; k0 += GU2_BK) {
            // ── 本级落 smem（单级：上一级的 mma 已在上一轮 `__syncthreads()` 后收尾）
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int idx = tid + c * GU2_THREADS;
                const int r = idx / (GU2_BK / 32);
                const int o = (idx % (GU2_BK / 32)) * 16;
                *reinterpret_cast<uint4*>(&bs0[r][o]) = p0[c];
                *reinterpret_cast<uint4*>(&bs1[r][o]) = p1[c];
            }
#if !OWL_GU2_A_GLOBAL
#pragma unroll
            for (int c = 0; c < (GU2_ACHUNKS / GU2_THREADS); ++c) {
                const int idx = tid + c * GU2_THREADS;
                const int r = idx / (GU2_BK / 8);
                const int j = idx % (GU2_BK / 8);
                *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[c];
            }
#endif
            __syncthreads();

            // ── 下一级进寄存器（延迟由下面的 16 步 mma 覆盖）
            if (k0 + GU2_BK < cols) {
                gu2_fetch(p0, p1, wge, wue, rows, cols, block_n, k0 + GU2_BK, tid);
#if !OWL_GU2_A_GLOBAL
                gu2_fetch_a(pa, xe, cols, m, cnt, k0 + GU2_BK, tid,
                            GSRC ? src_row : nullptr);
#endif
            }

            // ── scale/zp 进寄存器（本级 8 个 k32 组；wn 固定 ⇒ 基址固定）。
            // 向量化：8 个 bf16 scale = 16 B；8 个组的 zp 字 = 32 B（每字 8 行的 4-bit zp）。
            const int q0i = k0 / 32;
            float gs[GU2_GROUPS], us[GU2_GROUPS];
            int gzp[GU2_GROUPS], uzp[GU2_GROUPS];
            {
                const uint4 gv = *reinterpret_cast<const uint4*>(sge + (size_t)wn * groups + q0i);
                const uint4 uv = *reinterpret_cast<const uint4*>(sue + (size_t)wn * groups + q0i);
                const unsigned short* gw = reinterpret_cast<const unsigned short*>(&gv);
                const unsigned short* uw = reinterpret_cast<const unsigned short*>(&uv);
                const size_t zi = (size_t)(wn >> 3) * groups + q0i;
                const uint4 zv0 = *reinterpret_cast<const uint4*>(zge + zi);
                const uint4 zv1 = *reinterpret_cast<const uint4*>(zge + zi + 4);
                const uint4 zu0 = *reinterpret_cast<const uint4*>(zue + zi);
                const uint4 zu1 = *reinterpret_cast<const uint4*>(zue + zi + 4);
                const unsigned* z0 = reinterpret_cast<const unsigned*>(&zv0);
                const unsigned* z1 = reinterpret_cast<const unsigned*>(&zv1);
                const unsigned* w0z = reinterpret_cast<const unsigned*>(&zu0);
                const unsigned* w1z = reinterpret_cast<const unsigned*>(&zu1);
                const int shift = 4 * (wn & 7);
#pragma unroll
                for (int q = 0; q < GU2_GROUPS; ++q) {
                    gs[q] = gu2_bf16_to_f(gw[q]);
                    us[q] = gu2_bf16_to_f(uw[q]);
                    gzp[q] = (int)((q < 4 ? z0[q] : z1[q - 4]) >> shift) & 0xF;
                    uzp[q] = (int)((q < 4 ? w0z[q] : w1z[q - 4]) >> shift) & 0xF;
                }
            }

#if OWL_GU2_DEQ_H2
            __half2 s2g[GU2_GROUPS], z2g[GU2_GROUPS], s2u[GU2_GROUPS], z2u[GU2_GROUPS];
#pragma unroll
            for (int q = 0; q < GU2_GROUPS; ++q) {
                s2g[q] = __float2half2_rn(gs[q]);
                s2u[q] = __float2half2_rn(us[q]);
                z2g[q] = __floats2half2_rn(1024.0f + (float)gzp[q], 1024.0f + (float)gzp[q]);
                z2u[q] = __floats2half2_rn(1024.0f + (float)uzp[q], 1024.0f + (float)uzp[q]);
            }
#endif
            // ── 16 步 mma（全展开：qg 是编译期常量 ⇒ scale 都留在寄存器）
#pragma unroll
            for (int kk = 0; kk < GU2_BK; kk += 16) {
                const int qg = kk >> 5;
                const unsigned char* p00 = &bs0[bn][kk / 2 + t4];
                const unsigned char* p10 = &bs1[bn][kk / 2 + t4];
                uint32_t g00, g01, u00, u01;
#if OWL_GU2_DEQ_H2
                gu2_pair_h2(p00[0], p00[4], s2g[qg], z2g[qg], g00, g01);
                gu2_pair_h2(p10[0], p10[4], s2u[qg], z2u[qg], u00, u01);
#else
                g00 = gu2_pair(p00, gs[qg], gzp[qg]);
                g01 = gu2_pair(p00 + 4, gs[qg], gzp[qg]);
                u00 = gu2_pair(p10, us[qg], uzp[qg]);
                u01 = gu2_pair(p10 + 4, us[qg], uzp[qg]);
#endif
                // A：8 行别名 ⇒ 高 8 行与低 8 行同一批值（结果丢弃）
#if OWL_GU2_A_GLOBAL
                const int kg = k0 + kk + 2 * t4;
                const bool okg = (m + g) < n && (kg + 9) < cols;
                const int grow = (src_row && (m + g) < n) ? (int)src_row[m + g] : (m + g);
                const uint32_t* ax = okg ? reinterpret_cast<const uint32_t*>(
                    &xe[(size_t)grow * cols + kg]) : nullptr;
                const uint32_t a0 = ax ? ax[0] : 0u;
                const uint32_t a2 = ax ? ax[4] : 0u;
#else
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
#endif
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                    : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(g00), "r"(g01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                    : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(u00), "r"(u01));
            }
        }

        // ── epilogue：C 的 fragment 布局 = (token g, 输出列 2t4 / 2t4+1)；
        // token g+8 那半（c0[2]/c0[3]）是 A 别名复算出来的行，**丢弃**。
        {
            const int col = block_n + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                y[(size_t)(m + g) * rows + col] = gu2_silu_mul(c0[0], c1[0]);
                y[(size_t)(m + g) * rows + col + 1] = gu2_silu_mul(c0[1], c1[1]);
            }
        }
    }
}

// ============================================================================
// 两个入口（同一份 `gu2_body`，编译期内联 ⇒ 两档逐位同）
//   ① `..._v2_f16`      ：A 行 = 连续 dispatch 序（旧行为，一字未变）
//   ② `..._v2_gsrc_f16` ：A 行 = `src_row` gather（刀 A 的「gather 折进 GEMM」档；
//                         2026-12-10 F6：让 Qwen4 decode/verify 也能吃
//                         gate|up|silu 单核，而不是 gsrc×2 + silu_mul）
// ============================================================================
extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v2_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu2_body<0>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                nullptr, y);
}

extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const float* __restrict__ src_row,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu2_body<1>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                src_row, y);
}

// ============================================================================
// v3（2026-12-14）：**两级寄存器预取（ping-pong）** —— 严格按 ncu 判据改
//
// 判据（生产形状 D=34 / 40 entries，`moe_expert_gu_bench` 单发）：
//   long_scoreboard 3.94（主犯） / math_pipe 1.28 / barrier 0.61 / wait 0.54
//   Issued Warp/Scheduler 0.45，No Eligible **54.9%**，active warps 3.76
//   ⇒ **不是屏障、不是占用（4 CTA/SM 已由寄存器定死）**，是"只有 1 级权重在飞"
//     盖不住 DRAM 延迟（LDG 600~800 cyc vs 本级 16 步 mma）。
//
// 结构：把 k 循环按 2 级展开，权重预取用 A/B 两组寄存器交替（ping-pong）；
//   每步「STS 本级 → 立刻把 k0+2·BK 装进刚消费掉的那组」⇒ **常驻 2 级在飞**。
//   寄存器代价 +16/线程（111→~127，仍 ≤128 ⇒ 4 CTA/SM 不掉档）；smem 与 v2 同。
//   算术与 v2 **逐位同**：同一 k 序、同一 16 步 mma、同一 dequant/silu。
// ============================================================================

// 一步：STS(本级 cur) → 预取 k0+PFD·BK 进 cur → A 预取 k0+BK → scale/zp → 16 步 mma
#define GU2_PP_STEP(K0, C0, C1)                                                \
    {                                                                          \
        __syncthreads();                                                       \
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {                        \
            const int idx_ = tid + c * GU2_THREADS;                            \
            const int r_ = idx_ / (GU2_BK / 32);                               \
            const int o_ = (idx_ % (GU2_BK / 32)) * 16;                        \
            *reinterpret_cast<uint4*>(&bs0[r_][o_]) = C0[c];                   \
            *reinterpret_cast<uint4*>(&bs1[r_][o_]) = C1[c];                   \
        }                                                                      \
        _Pragma("unroll") for (int c = 0; c < (GU2_ACHUNKS / GU2_THREADS); ++c) { \
            const int idx_ = tid + c * GU2_THREADS;                            \
            const int r_ = idx_ / (GU2_BK / 8);                                \
            const int j_ = idx_ % (GU2_BK / 8);                                \
            *reinterpret_cast<uint4*>(&as[r_][j_ * 8]) = pa[c];                \
        }                                                                      \
        __syncthreads();                                                       \
        if ((K0) + 2 * GU2_BK < cols) {                                        \
            gu2_fetch(C0, C1, wge, wue, rows, cols, block_n, (K0) + 2 * GU2_BK, tid); \
        }                                                                      \
        if ((K0) + GU2_BK < cols) {                                            \
            gu2_fetch_a(pa, xe, cols, m, cnt, (K0) + GU2_BK, tid,              \
                        GSRC ? src_row : nullptr);                             \
        }                                                                      \
        const int q0i_ = (K0) / 32;                                            \
        float gs[GU2_GROUPS], us[GU2_GROUPS];                                  \
        int gzp[GU2_GROUPS], uzp[GU2_GROUPS];                                  \
        {                                                                      \
            const uint4 gv = *reinterpret_cast<const uint4*>(sge + (size_t)wn * groups + q0i_); \
            const uint4 uv = *reinterpret_cast<const uint4*>(sue + (size_t)wn * groups + q0i_); \
            const unsigned short* gw = reinterpret_cast<const unsigned short*>(&gv); \
            const unsigned short* uw = reinterpret_cast<const unsigned short*>(&uv); \
            const size_t zi = (size_t)(wn >> 3) * groups + q0i_;                \
            const uint4 zv0 = *reinterpret_cast<const uint4*>(zge + zi);        \
            const uint4 zv1 = *reinterpret_cast<const uint4*>(zge + zi + 4);    \
            const uint4 zu0 = *reinterpret_cast<const uint4*>(zue + zi);        \
            const uint4 zu1 = *reinterpret_cast<const uint4*>(zue + zi + 4);    \
            const unsigned* z0 = reinterpret_cast<const unsigned*>(&zv0);       \
            const unsigned* z1 = reinterpret_cast<const unsigned*>(&zv1);       \
            const unsigned* w0z = reinterpret_cast<const unsigned*>(&zu0);      \
            const unsigned* w1z = reinterpret_cast<const unsigned*>(&zu1);      \
            const int shift = 4 * (wn & 7);                                    \
            _Pragma("unroll") for (int q = 0; q < GU2_GROUPS; ++q) {            \
                gs[q] = gu2_bf16_to_f(gw[q]);                                  \
                us[q] = gu2_bf16_to_f(uw[q]);                                  \
                gzp[q] = (int)((q < 4 ? z0[q] : z1[q - 4]) >> shift) & 0xF;    \
                uzp[q] = (int)((q < 4 ? w0z[q] : w1z[q - 4]) >> shift) & 0xF;  \
            }                                                                  \
        }                                                                      \
        __half2 s2g[GU2_GROUPS], z2g[GU2_GROUPS], s2u[GU2_GROUPS], z2u[GU2_GROUPS]; \
        _Pragma("unroll") for (int q = 0; q < GU2_GROUPS; ++q) {                \
            s2g[q] = __float2half2_rn(gs[q]);                                   \
            s2u[q] = __float2half2_rn(us[q]);                                   \
            z2g[q] = __floats2half2_rn(1024.0f + (float)gzp[q], 1024.0f + (float)gzp[q]); \
            z2u[q] = __floats2half2_rn(1024.0f + (float)uzp[q], 1024.0f + (float)uzp[q]); \
        }                                                                      \
        _Pragma("unroll") for (int kk = 0; kk < GU2_BK; kk += 16) {             \
            const int qg = kk >> 5;                                            \
            const unsigned char* p00 = &bs0[bn][kk / 2 + t4];                  \
            const unsigned char* p10 = &bs1[bn][kk / 2 + t4];                  \
            uint32_t g00, g01, u00, u01;                                       \
            gu2_pair_h2(p00[0], p00[4], s2g[qg], z2g[qg], g00, g01);           \
            gu2_pair_h2(p10[0], p10[4], s2u[qg], z2u[qg], u00, u01);           \
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]); \
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                         : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])     \
                         : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(g00), "r"(g01)); \
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                         : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])     \
                         : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(u00), "r"(u01)); \
        }                                                                      \
    }

template <int GSRC>
__device__ __forceinline__ void gu2_body_pp(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    const float* __restrict__ src_row,
    __half* __restrict__ y) {
    __shared__ unsigned char bs0[GU2_BN][GU2_WSTRIDE];
    __shared__ unsigned char bs1[GU2_BN][GU2_WSTRIDE];
    __shared__ __half as[GU2_ABM][GU2_ASTRIDE];

    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* wge = wg + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sge = sg + (size_t)ex * rows * (size_t)groups;
    const unsigned* zge = zg + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const unsigned char* wue = wu + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sue = su + (size_t)ex * rows * (size_t)groups;
    const unsigned* zue = zu + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GU2_BN;
    const int bn = warp * 8 + g;
    const int wn = block_n + bn;

    for (int m = start; m < stop; m += GU2_ABM) {
        const int cnt = min(GU2_ABM, stop - m);
        float c0[4] = {}, c1[4] = {};

        uint4 pa[GU2_ACHUNKS / GU2_THREADS];
        uint4 A0[2], A1[2], B0[2], B1[2];
        gu2_fetch(A0, A1, wge, wue, rows, cols, block_n, 0, tid);
        gu2_fetch(B0, B1, wge, wue, rows, cols, block_n, GU2_BK, tid);
        gu2_fetch_a(pa, xe, cols, m, cnt, 0, tid, GSRC ? src_row : nullptr);

        int k0 = 0;
        for (; k0 + 2 * GU2_BK <= cols; k0 += 2 * GU2_BK) {
            GU2_PP_STEP(k0, A0, A1);
            GU2_PP_STEP(k0 + GU2_BK, B0, B1);
        }
        if (k0 < cols) { GU2_PP_STEP(k0, A0, A1); k0 += GU2_BK; }
        if (k0 < cols) { GU2_PP_STEP(k0, B0, B1); }

        {
            const int col = block_n + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                y[(size_t)(m + g) * rows + col] = gu2_silu_mul(c0[0], c1[0]);
                y[(size_t)(m + g) * rows + col + 1] = gu2_silu_mul(c0[1], c1[1]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v3_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu2_body_pp<0>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                   nullptr, y);
}

extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v3_gsrc_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const float* __restrict__ src_row,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu2_body_pp<1>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                   src_row, y);
}

// ============================================================================
// v4（2026-12-14）：**scale/zp 提到 k 循环外**（照 Strata `Split::load` 的形态）
//
// 判据：`gu3_pp_bench` 的消融显示这 6 条「用完才 load」的全局读值 1.05~1.07×；
//   它们的量极小（本 CTA 32 行 × 64 组 × 2 矩阵 = 8 KB scale + 2 KB zp，全 L2/冷，
//   每级只需其中 1/8），却**在每次 mma 之前才发起**（`gs[q]` 直接喂 s2g → 第一条 mma
//   就依赖它）。所以一次装进 smem，k 循环里只做 LDS。
//
// 代价：+10 KB smem（13.4 → 23.4 KB）。寄存器限 4 CTA/SM ⇒ 常驻**不掉档**。
// 算术逐位同：`gs/us/gzp/uzp` 的值与地址语义一字未改，只是搬家。
// ============================================================================
template <int GSRC>
__device__ __forceinline__ void gu4_body(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    const float* __restrict__ src_row,
    __half* __restrict__ y) {
    __shared__ unsigned char bs0[GU2_BN][GU2_WSTRIDE];
    __shared__ unsigned char bs1[GU2_BN][GU2_WSTRIDE];
    __shared__ __half as[GU2_ABM][GU2_ASTRIDE];
    // 本 CTA 的 32 行 × 全部 k 组（cols/32）的 scale 与 zp：装一次，k 循环只读 smem
    // 行跨距 +8 half（= +16 B，仍 16 B 对齐；128 B 正好 32 bank ⇒ 不 pad 就是 8 路 bank 冲突，
    // 实测 0.92×）：144 B/行 ⇒ 36 word ⇒ 每行错开 4 个 bank
    __shared__ unsigned short ssg[GU2_BN][GU2_MAXG + 8];
    __shared__ unsigned short ssu[GU2_BN][GU2_MAXG + 8];
    __shared__ unsigned szg[GU2_BN / 8][GU2_MAXG + 1];
    __shared__ unsigned szu[GU2_BN / 8][GU2_MAXG + 1];

    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* wge = wg + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sge = sg + (size_t)ex * rows * (size_t)groups;
    const unsigned* zge = zg + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const unsigned char* wue = wu + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sue = su + (size_t)ex * rows * (size_t)groups;
    const unsigned* zue = zu + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GU2_BN;
    const int bn = warp * 8 + g;
    const int wn = block_n + bn;

    // ── 一次性把本 CTA 的 scale/zp 装进 smem（协作装载：每线程 4 个 uint4 + 4 个字）
    {
        // scale：32 行 × groups 个 bf16 → 每线程按 8 个一组（uint4）
        const int gvec = groups / 8;                      // 8 个 bf16 = 1 个 uint4
        const int vec_per_mat = GU2_BN * gvec;
        for (int i = tid; i < vec_per_mat; i += GU2_THREADS) {
            const int r = i / gvec;
            const int j = (i % gvec) * 8;
            const int row = block_n + r;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            if (row < rows) {
                v0 = *reinterpret_cast<const uint4*>(sge + (size_t)row * groups + j);
                v1 = *reinterpret_cast<const uint4*>(sue + (size_t)row * groups + j);
            }
            *reinterpret_cast<uint4*>(&ssg[r][j]) = v0;
            *reinterpret_cast<uint4*>(&ssu[r][j]) = v1;
        }
        // zp：4 个行组 × groups 个字
        const int z_per_mat = (GU2_BN / 8) * groups;
        for (int i = tid; i < z_per_mat; i += GU2_THREADS) {
            const int r = i / groups;
            const int j = i % groups;
            const int row = block_n + r * 8;
            unsigned z0 = 0, z1 = 0;
            if (row < rows) {
                z0 = zge[(size_t)(row >> 3) * groups + j];
                z1 = zue[(size_t)(row >> 3) * groups + j];
            }
            szg[r][j] = z0;
            szu[r][j] = z1;
        }
    }

    {
        // groups % 8 的尾巴按标量补（生产 groups=64 恒空跑；不写就是静默读到旧值）
        for (int i = tid; i < GU2_BN; i += GU2_THREADS) {
            const int row = block_n + i;
            for (int j = (groups / 8) * 8; j < groups; ++j) {
                ssg[i][j] = (row < rows) ? sge[(size_t)row * groups + j] : 0;
                ssu[i][j] = (row < rows) ? sue[(size_t)row * groups + j] : 0;
            }
        }
    }

    for (int m = start; m < stop; m += GU2_ABM) {
        const int cnt = min(GU2_ABM, stop - m);
        float c0[4] = {}, c1[4] = {};

        uint4 p0[2], p1[2], pa[GU2_ACHUNKS / GU2_THREADS];
        gu2_fetch(p0, p1, wge, wue, rows, cols, block_n, 0, tid);
        gu2_fetch_a(pa, xe, cols, m, cnt, 0, tid, GSRC ? src_row : nullptr);
        __syncthreads();   // smem scale/zp 的装载对本 CTA 全体可见（也挡住上一轮 m 的 bs 复用）

        for (int k0 = 0; k0 < cols; k0 += GU2_BK) {
            __syncthreads();
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int idx = tid + c * GU2_THREADS;
                const int r = idx / (GU2_BK / 32);
                const int o = (idx % (GU2_BK / 32)) * 16;
                *reinterpret_cast<uint4*>(&bs0[r][o]) = p0[c];
                *reinterpret_cast<uint4*>(&bs1[r][o]) = p1[c];
            }
#pragma unroll
            for (int c = 0; c < (GU2_ACHUNKS / GU2_THREADS); ++c) {
                const int idx = tid + c * GU2_THREADS;
                const int r = idx / (GU2_BK / 8);
                const int j = idx % (GU2_BK / 8);
                *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[c];
            }
            __syncthreads();

            if (k0 + GU2_BK < cols) {
                gu2_fetch(p0, p1, wge, wue, rows, cols, block_n, k0 + GU2_BK, tid);
                gu2_fetch_a(pa, xe, cols, m, cnt, k0 + GU2_BK, tid,
                            GSRC ? src_row : nullptr);
            }

            const int q0i = k0 / 32;
            float gs[GU2_GROUPS], us[GU2_GROUPS];
            int gzp[GU2_GROUPS], uzp[GU2_GROUPS];
            {
                const int shift = 4 * (wn & 7);
                const int zr = bn >> 3;
#pragma unroll
                for (int q = 0; q < GU2_GROUPS; ++q) {
                    gs[q] = gu2_bf16_to_f(ssg[bn][q0i + q]);
                    us[q] = gu2_bf16_to_f(ssu[bn][q0i + q]);
                    gzp[q] = (int)(szg[zr][q0i + q] >> shift) & 0xF;
                    uzp[q] = (int)(szu[zr][q0i + q] >> shift) & 0xF;
                }
            }
            __half2 s2g[GU2_GROUPS], z2g[GU2_GROUPS], s2u[GU2_GROUPS], z2u[GU2_GROUPS];
#pragma unroll
            for (int q = 0; q < GU2_GROUPS; ++q) {
                s2g[q] = __float2half2_rn(gs[q]);
                s2u[q] = __float2half2_rn(us[q]);
                z2g[q] = __floats2half2_rn(1024.0f + (float)gzp[q], 1024.0f + (float)gzp[q]);
                z2u[q] = __floats2half2_rn(1024.0f + (float)uzp[q], 1024.0f + (float)uzp[q]);
            }
#pragma unroll
            for (int kk = 0; kk < GU2_BK; kk += 16) {
                const int qg = kk >> 5;
                const unsigned char* p00 = &bs0[bn][kk / 2 + t4];
                const unsigned char* p10 = &bs1[bn][kk / 2 + t4];
                uint32_t g00, g01, u00, u01;
                gu2_pair_h2(p00[0], p00[4], s2g[qg], z2g[qg], g00, g01);
                gu2_pair_h2(p10[0], p10[4], s2u[qg], z2u[qg], u00, u01);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c0[0]), "+f"(c0[1]), "+f"(c0[2]), "+f"(c0[3])
                    : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(g00), "r"(g01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c1[0]), "+f"(c1[1]), "+f"(c1[2]), "+f"(c1[3])
                    : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(u00), "r"(u01));
            }
        }

        {
            const int col = block_n + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                y[(size_t)(m + g) * rows + col] = gu2_silu_mul(c0[0], c1[0]);
                y[(size_t)(m + g) * rows + col + 1] = gu2_silu_mul(c0[1], c1[1]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v4_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu4_body<0>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                nullptr, y);
}

extern "C" __global__ void __launch_bounds__(GU2_THREADS, GU2_MIN_CTA)
owl_moe_expert_gate_up_silu_w4a16_v4_gsrc_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const float* __restrict__ src_row,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg, const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su, const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    gu4_body<1>(xe, off, wg, sg, zg, wu, su, zu, n, rows, cols, groups, e,
                src_row, y);
}
