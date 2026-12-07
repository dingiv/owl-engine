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

#define GU2_BN 32
#define GU2_BK 256
#define GU2_GROUPS (GU2_BK / 32)
#define GU2_WSTRIDE (GU2_BK / 2 + 16)
#define GU2_ABM 8
#define GU2_ASTRIDE (GU2_BK + 8)
#define GU2_ACHUNKS (GU2_ABM * (GU2_BK / 8))
#define GU2_WCHUNKS (GU2_BN * (GU2_BK / 32))
#define GU2_THREADS 128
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
                const int arow = (GSRC && (m + g) < n) ? (int)src_row[m + g] : (m + g);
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
