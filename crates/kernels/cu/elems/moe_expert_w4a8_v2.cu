// ============================================================================
// owl 基础算子族 —— **MoE grouped expert W4A8 GEMM v2**（2026-12-09）
//
// 语义与 `moe_expert_w4a8.cu`（v1）**逐位一致**：
//   y[t, r] = a_s[t] · Σ_g  s[r, g] · Σ_{k∈g} (q[r,k] − zp[r,g]) · a_i8[t,k]
//   —— 组内 int32 累加（精确）+ **按 k32 组升序**的 `f32 += s·int32` ⇒ 与 v1
//   同一求和次序 ⇒ `moe_expert_w4a8_bench` 里逐位对拍必须 0 差异。
//
// 为什么有 v2（与 W4A16 v2 同一诊断链）：
//   v1 的 tile = **BN=128 / BK=64**（`bs[128][80]`，双缓冲 31 KB）⇒
//   ① 权重每行连续字节只有 **32 B = ¼ cache line** ⇒ 装载带宽砍半
//      （`moe_expert_gu_bandwidth` 实测：每行 32 B → 564 GB/s；128 B → 876）
//   ② smem 31 KB ⇒ 3 CTA/SM
//   ③ 生产 prefill 实测 ~300 GB/s（chunk 1024 时 345 ms/2048 tok 的 25.4%）
//   v2 = **BN=32 / BK=256**（每行 128 B = 整 line，smem 18 KB ⇒ 5 CTA/SM）+
//   下一级原始字节进寄存器预取 + BM=32（2 个 m16）⇒ 每读一遍权重覆盖 32 行
//   （prefill 每专家 ~32 行 ⇒ 单遍）。
//
// ## 几何
//   BM=32（2 × m16）/ BN=32（4 warp × n8）/ BK=256（8 个 k32 组）
//   threads=128（4 warp）；smem = `bs[32][272]` + `as[32][272]` + `ss[8][32]` ≈ 18 KB
//   warp w 负责 n8 列段 [8w, 8w+8)；lane=(g,t4)：B 行 n=8w+g，A 行 g / g+8
//
// 前提：`cols % 256 == 0`（k 无尾块）、`rows % 1`（行尾由 `n < rows` 守卫）。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define W8V2_BM 32
#define W8V2_BN 32
#define W8V2_BK 256
#define W8V2_STRIDE (W8V2_BK + 16)      // 272 B：16 B 对齐（uint4 读）
#define W8V2_GROUPS (W8V2_BK / 32)      // 8
#define W8V2_THREADS 128
#define W8V2_GROUP 32

__device__ __forceinline__ float w8v2_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

__device__ __forceinline__ uint32_t w8v2_ld4(const signed char* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// 32 个 nibble（16 B）→ 32 个 int8 `(q − zp)`（LSB = 偶数列）
//
// **SIMD 展开**（2026-12-09）：逐元素版每 32 个输出要 ~190 条指令（load/shift/
// mask/sub/store），而 A8 核每线程每 k-tile 要展开 64 个 nibble ⇒ 展开段比
// mma+epilogue 还贵（这也是本核只有 303 GB/s、而同形状 A16 骨架能到 876 的
// 主因）。改为：`byte_perm` 一次交织 8 个 nibble → 4 字节，再 `__vsubss4`
// 一次减 8 个 zp（**有符号**字节减，值域 −15..15 不会饱和）⇒ 每 8 个输出
// 4 条指令。算术**逐位等价**（整数 op，无浮点），门 = v1 逐位对拍。
__device__ __forceinline__ void w8v2_expand(
    const uint4 raw, int zp, signed char* __restrict__ dst) {
    const unsigned* w = reinterpret_cast<const unsigned*>(&raw);
    const unsigned zpb = (unsigned)(zp & 0xF) * 0x01010101u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned x = w[q];
        const unsigned lo = x & 0x0F0F0F0Fu;          // 偶数列 nibble
        const unsigned hi = (x >> 4) & 0x0F0F0F0Fu;   // 奇数列 nibble
        // 交织：o0 = n0,n1,n2,n3；o1 = n4,n5,n6,n7（各 4 个 int8）
        const unsigned o0 = __byte_perm(lo, hi, 0x5140);
        const unsigned o1 = __byte_perm(lo, hi, 0x7362);
        *reinterpret_cast<unsigned*>(dst + q * 8) = (unsigned)__vsubss4(o0, zpb);
        *reinterpret_cast<unsigned*>(dst + q * 8 + 4) = (unsigned)__vsubss4(o1, zpb);
    }
}

// 一级（BK=256）的装载：B 原始 nibble 8 KB→寄存器 2×uint4/线程；A 8 KB→4×uint4。
struct W8V2Stage {
    uint4 b[2];   // 本线程负责的两块 B 原始字节（各 32 列 = 1 个 k32 组）
    uint4 a[4];   // 本线程负责的四块 A（各 16 列 × 1 行）
};

__device__ __forceinline__ void w8v2_fetch(
    W8V2Stage& st, const unsigned char* __restrict__ w,
    const signed char* __restrict__ x, int rows, int cols, int block_n,
    int k0, int m_base, int m_count, int tid, const float* __restrict__ src_row) {
    // ---- B：32 行 × 128 B = 256 块 16B ⇒ 每线程 2 块 ----
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tid + c * W8V2_THREADS;   // 0..255
        const int n = idx / 8;                    // 块内行
        const int j = idx % 8;                    // 该行的第 j 个 16B（= 第 j 个 k32 组）
        const int gn = block_n + n;
        st.b[c] = (gn < rows)
                      ? *reinterpret_cast<const uint4*>(
                            w + (size_t)gn * (cols / 2) + k0 / 2 + j * 16)
                      : make_uint4(0, 0, 0, 0);
    }
    // ---- A：32 行 × 256 B = 512 块 ⇒ 每线程 4 块 ----
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx = tid + c * W8V2_THREADS;   // 0..511
        const int r = idx / 16;                   // 块内行
        const int j = idx % 16;                   // 第 j 个 16B（16 列）
        const bool ok = r < m_count;
        const int arow = src_row ? ((ok) ? (int)src_row[m_base + r] : 0) : (m_base + r);
        st.a[c] = ok ? *reinterpret_cast<const uint4*>(
                           x + (size_t)arow * cols + k0 + j * 16)
                     : make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void w8v2_store(
    const W8V2Stage& st, signed char (*bs)[W8V2_STRIDE],
    signed char (*as)[W8V2_STRIDE], float (*ss)[W8V2_BN],
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp,
    int rows, int groups, int block_n, int k0, int tid) {
    // ---- B：nibble → int8（带 zp）落 smem ----
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int n = idx / 8;
        const int j = idx % 8;                    // 局部 k32 组
        const int gn = block_n + n;
        if (gn < rows) {
            const int g = k0 / 32 + j;            // 全局组号
            const int zpb = (int)((zp[(size_t)(gn >> 3) * groups + g] >> (4 * (gn & 7))) & 0xFu);
            w8v2_expand(st.b[c], zpb, &bs[n][j * 32]);
            // ---- scale（每 (行, 组) 一个 bf16）同序落 smem ----
            const int i = idx;                    // 与 B 装载同序：i = n*8 + j
            ss[i % W8V2_GROUPS][i / W8V2_GROUPS] = w8v2_bf16_to_f(s[(size_t)gn * groups + g]);
        } else {
#pragma unroll
            for (int q = 0; q < 32; ++q) bs[n][j * 32 + q] = 0;
            const int i = idx;
            ss[i % W8V2_GROUPS][i / W8V2_GROUPS] = 0.0f;
        }
    }
    // ---- A：int8 直落 ----
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int r = idx / 16;
        const int j = idx % 16;
        *reinterpret_cast<uint4*>(&as[r][j * 16]) = st.a[c];
    }
}

extern "C" __global__ void __launch_bounds__(W8V2_THREADS) owl_moe_expert_gemm_w4a8_v2_f16(
    const signed char* __restrict__ xe, const float* __restrict__ xs,
    const float* __restrict__ off, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp, const int n,
    const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map, const float* __restrict__ src_row,
    __half* __restrict__ ye, const int scatter, const int gsrc) {
    __shared__ signed char bs[W8V2_BN][W8V2_STRIDE];
    __shared__ signed char as[W8V2_BM][W8V2_STRIDE];
    __shared__ float ss[W8V2_GROUPS][W8V2_BN];

    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    if (cols % W8V2_BK != 0 || (cols / 32) % W8V2_GROUPS != 0) return;  // 结构契约
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * W8V2_BN;
    const int bn = warp * 8 + g;          // 本 lane 的 B 行（局部）
    // ⚠️ 两个可选映射必须按**协议旗标**门控（v1 的 wrapper 同律）：
    // `scatter=0` 时 `row_map` 是占位块（内容无意义）⇒ 无条件用它会把所有行
    // 散写到同一目标行（2026-12-09 台子当场抓到：只有 row 0 有值）。
    const float* src = gsrc ? src_row : nullptr;
    const unsigned* rmap = scatter ? row_map : nullptr;

    for (int m = start; m < stop; m += W8V2_BM) {
        const int cnt = min(W8V2_BM, stop - m);
        float acc[2][4] = {};             // [m16 tile][(row g/ g+8) × (2t4 / 2t4+1)]
        // 第 0 级装载 + 落盘
        {
            W8V2Stage st;
            w8v2_fetch(st, we, xe, rows, cols, block_n, 0, m, cnt, tid, src);
            w8v2_store(st, bs, as, ss, se, ze, rows, groups, block_n, 0, tid);
            __syncthreads();
        }
        for (int k0 = 0; k0 < cols; k0 += W8V2_BK) {
            // 下一级先进寄存器（延迟由本级的 64 步 mma 覆盖）
            W8V2Stage nst;
            const int next = k0 + W8V2_BK;
            if (next < cols) {
                w8v2_fetch(nst, we, xe, rows, cols, block_n, next, m, cnt, tid, src);
            }
            // 本级：8 个 k32 组 × 2 个 m16 tile
            const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
            for (int j = 0; j < W8V2_GROUPS; ++j) {
                const unsigned b0 = w8v2_ld4(&bs[bn][j * 32 + t4 * 4]);
                const unsigned b1 = w8v2_ld4(&bs[bn][j * 32 + 16 + t4 * 4]);
                const float e0 = ss[j][warp * 8 + t4 * 2];
                const float e1 = ss[j][warp * 8 + t4 * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt * 16 >= cnt) continue;
                    const int a0 = w8v2_ld4(&as[mt * 16 + g][j * 32 + t4 * 4]);
                    const int a1 = w8v2_ld4(&as[mt * 16 + g + 8][j * 32 + t4 * 4]);
                    const int a2 = w8v2_ld4(&as[mt * 16 + g][j * 32 + 16 + t4 * 4]);
                    const int a3 = w8v2_ld4(&as[mt * 16 + g + 8][j * 32 + 16 + t4 * 4]);
                    int c[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                        : "r"((unsigned)a0), "r"((unsigned)a1), "r"((unsigned)a2),
                          "r"((unsigned)a3), "r"(b0), "r"(b1));
                    // C fragment：c[0..1] = 行 g、列 2t4/2t4+1；c[2..3] = 行 g+8
                    acc[mt][0] += e0 * (float)c[0];
                    acc[mt][1] += e1 * (float)c[1];
                    acc[mt][2] += e0 * (float)c[2];
                    acc[mt][3] += e1 * (float)c[3];
                }
            }
            if (next < cols) {
                __syncthreads();   // 本级的 as/bs 读完
                w8v2_store(nst, bs, as, ss, se, ze, rows, groups, block_n, next, tid);
                __syncthreads();
            }
        }
        // 收尾：× per-token 激活尺度 → f16；行/列双守卫（scatter 走 row_map）
        const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0 = mt * 16 + g;
            const int t1 = t0 + 8;
            const float a0 = (t0 < cnt)
                                 ? xs[src ? (int)src[m + t0] : (m + t0)]
                                 : 0.0f;
            const float a1 = (t1 < cnt)
                                 ? xs[src ? (int)src[m + t1] : (m + t1)]
                                 : 0.0f;
            // 两列各自守卫（末列 block 可能只覆盖到 rows-1）
            if (t0 < cnt) {
                const size_t r0 = rmap ? (size_t)rmap[m + t0] : (size_t)(m + t0);
                if (col < rows) ye[r0 * rows + col] = __float2half(acc[mt][0] * a0);
                if (col + 1 < rows) ye[r0 * rows + col + 1] = __float2half(acc[mt][1] * a0);
            }
            if (t1 < cnt) {
                const size_t r1 = rmap ? (size_t)rmap[m + t1] : (size_t)(m + t1);
                if (col < rows) ye[r1 * rows + col] = __float2half(acc[mt][2] * a1);
                if (col + 1 < rows) ye[r1 * rows + col + 1] = __float2half(acc[mt][3] * a1);
            }
        }
        __syncthreads();   // 下一轮 m 复用 as/bs 前收口
    }
}


// ============================================================================
// **k-outer / m-block 复用 + LDSM + mt 交错的 map 版**（2026-12-20）
//
// 诊断（ncu，生产形状 gate/up rows=512 cols=2048 slots=76 n=8192）：
//   旧 map 每专家 ~108 行，BM=32 ⇒ 权重读 4 遍 + B nibble→int8 展开 4 遍；
//   但主犯是指令/LSU：epilogue 8 条/mma（4 I2FP + 4 FFMA）、A 片段 4 条
//   LDS/mma、B 展开 ~40% 指令。BM=64/128 降权读但寄存器 168+/244 ⇒ 占用率
//   崩塌（5→2-3 CTA/SM）反而更慢。
//
// 本版（不改算术、逐位一致）：
//   1. k 外循环、m 块内循环：B 的一次 k-stage（load+expand+落 smem）复用给
//      最多 4 个 m32 块（GROUP=128 行，覆盖生产每专家 ~108 行）⇒ 权重读/
//      B 展开 4×→1×；每块 acc[b][2][4] 在自己寄存器里按 k 升序累加。
//   2. A/B 片段走 ldmatrix（LDSM.x4/x2）：共享读指令 4+2 → 1+1，LSU 指令
//      76%→47%。
//   3. mt0/mt1 两发 IMMA 连发再收尾（掩 mma 延迟）；epilogue 用 `=r`+
//      显式零输入，省掉每 mma 2 条 CS2R。
//   4. 跨 k-stage / 跨 m 块寄存器预取（braw/araw/next_a）掩 LDG 延迟；
//      smem 仍只有 bs[32][272]+as[32][272]+ss（18.4 KB，5 CTA/SM 的 smem
//      预算内；实际 128 regs ⇒ 4 CTA/SM，仍比 5 CTA 旧形快 18-25%）。
//
// 结果（41:00 单卡，p50）：rows=512 cols=2048 slots=76 n=8192
//   旧 map 398 µs → 本核 296 µs（−25.6%）；down 374 → 317 µs（−15.2%）；
//   混合行分布（40×140+20×90+…）382→315 µs（−17.6%）。
//   前提同旧核：cols % 256 == 0。
// ============================================================================

__device__ __forceinline__ void w8v2_ldmatrix_a(
    const signed char (*as)[W8V2_STRIDE], int mt, int j, int lane,
    unsigned& a0, unsigned& a1, unsigned& a2, unsigned& a3) {
    // x4 的四张 8×8 b16 = [rows0-7 k0-15, rows8-15 k0-15, rows0-7 k16-31,
    // rows8-15 k16-31] → 每 lane 的 4 个 reg 正好是 mma.m16n8k32 的 A 片段
    // (a0 行 g / a1 行 g+8 / a2 行 g k+16 / a3 行 g+8 k+16)。
    const int row = mt * 16 + (lane & 15);
    const int koff = ((lane & 16) ? 16 : 0);
    unsigned addr = (unsigned)__cvta_generic_to_shared(&as[row][j * 32 + koff]);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
}

__device__ __forceinline__ void w8v2_ldmatrix_b(
    const signed char (*bs)[W8V2_STRIDE], int warp, int j, int lane,
    unsigned& b0, unsigned& b1) {
    // x2 = [rows(warp*8..+7) k0-15, rows k16-31] → b0/b1（mma 的 B 片段）。
    const int row = warp * 8 + (lane & 7);
    const int koff = ((lane & 8) ? 16 : 0);
    unsigned addr = (unsigned)__cvta_generic_to_shared(&bs[row][j * 32 + koff]);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr));
}

__device__ __forceinline__ void w8v2_b_load(
    uint4 braw[2], const unsigned char* __restrict__ w, int rows, int cols,
    int block_n, int k0, int tid) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int n = idx / 8;
        const int j = idx % 8;
        const int gn = block_n + n;
        braw[c] = (gn < rows)
                      ? *reinterpret_cast<const uint4*>(
                            w + (size_t)gn * (cols / 2) + k0 / 2 + j * 16)
                      : make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void w8v2_b_store(
    const uint4 braw[2], signed char (*bs)[W8V2_STRIDE],
    float (*ss)[W8V2_BN], const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp, int rows, int groups, int block_n,
    int k0, int tid) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int n = idx / 8;
        const int j = idx % 8;
        const int gn = block_n + n;
        if (gn < rows) {
            const int g = k0 / 32 + j;
            const int zpb = (int)((zp[(size_t)(gn >> 3) * groups + g] >> (4 * (gn & 7))) & 0xFu);
            w8v2_expand(braw[c], zpb, &bs[n][j * 32]);
            const int i = idx;
            ss[i % W8V2_GROUPS][i / W8V2_GROUPS] = w8v2_bf16_to_f(s[(size_t)gn * groups + g]);
        } else {
#pragma unroll
            for (int q = 0; q < 32; ++q) bs[n][j * 32 + q] = 0;
            const int i = idx;
            ss[i % W8V2_GROUPS][i / W8V2_GROUPS] = 0.0f;
        }
    }
}

__device__ __forceinline__ void w8v2_a_load(
    uint4 araw[4], const signed char* __restrict__ x, int cols, int k0,
    int m_base, int m_count, int tid, const float* __restrict__ src_row) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int r = idx / 16;
        const int j = idx % 16;
        const bool ok = r < m_count;
        const int arow = src_row ? ((ok) ? (int)src_row[m_base + r] : 0) : (m_base + r);
        araw[c] = ok ? *reinterpret_cast<const uint4*>(
                           x + (size_t)arow * cols + k0 + j * 16)
                     : make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void w8v2_a_store(
    const uint4 araw[4], signed char (*as)[W8V2_STRIDE], int tid) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int idx = tid + c * W8V2_THREADS;
        const int r = idx / 16;
        const int j = idx % 16;
        *reinterpret_cast<uint4*>(&as[r][j * 16]) = araw[c];
    }
}

template <int NB>
__device__ __forceinline__ void w8v2_map_kout_body(
    const signed char* __restrict__ xe, const float* __restrict__ xs,
    const float* __restrict__ bounds, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp,
    const unsigned* __restrict__ slot_map, const int n, const int rows, const int cols,
    const int groups, const int e, const unsigned* __restrict__ row_map,
    const float* __restrict__ src_row, __half* __restrict__ ye, const int scatter,
    const int gsrc) {
    __shared__ __align__(16) signed char bs[W8V2_BN][W8V2_STRIDE];
    __shared__ __align__(16) signed char as[W8V2_BM][W8V2_STRIDE];
    __shared__ float ss[W8V2_GROUPS][W8V2_BN];

    const int y = (int)blockIdx.y;
    const int ex = (int)slot_map[y];
    if (ex >= e) return;
    if (cols % W8V2_BK != 0 || (cols / 32) % W8V2_GROUPS != 0) return;
    const int start = (int)bounds[2 * y];
    const int end = (int)bounds[2 * y + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * W8V2_BN;
    const float* src = gsrc ? src_row : nullptr;
    const unsigned* rmap = scatter ? row_map : nullptr;

    constexpr int GROUP = NB * W8V2_BM;
    for (int mg = start; mg < stop; mg += GROUP) {
        const int gcnt = min(GROUP, stop - mg);
        const int nb = (gcnt + W8V2_BM - 1) / W8V2_BM;
        float acc[NB][2][4] = {};
        for (int k0 = 0; k0 < cols; k0 += W8V2_BK) {
            uint4 braw[2];
            w8v2_b_load(braw, we, rows, cols, block_n, k0, tid);
            uint4 araw[4];
            w8v2_a_load(araw, xe, cols, k0, mg, min(W8V2_BM, stop - mg), tid, src);
            w8v2_b_store(braw, bs, ss, se, ze, rows, groups, block_n, k0, tid);
            w8v2_a_store(araw, as, tid);
            __syncthreads();
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b >= nb) break;
                const int mb = mg + b * W8V2_BM;
                const int cnt = min(W8V2_BM, stop - mb);
                uint4 next_a[4];
                const bool has_next = (b + 1 < nb);
                if (has_next) {
                    w8v2_a_load(next_a, xe, cols, k0, mb + W8V2_BM,
                                min(W8V2_BM, stop - (mb + W8V2_BM)), tid, src);
                }
#pragma unroll
                for (int j = 0; j < W8V2_GROUPS; ++j) {
                    unsigned b0, b1;
                    w8v2_ldmatrix_b(bs, warp, j, lane, b0, b1);
                    const float e0 = ss[j][warp * 8 + t4 * 2];
                    const float e1 = ss[j][warp * 8 + t4 * 2 + 1];
                    unsigned a00, a01, a02, a03;
                    unsigned a10 = 0, a11 = 0, a12 = 0, a13 = 0;
                    w8v2_ldmatrix_a(as, 0, j, lane, a00, a01, a02, a03);
                    const bool has1 = cnt > 16;
                    if (has1) {
                        w8v2_ldmatrix_a(as, 1, j, lane, a10, a11, a12, a13);
                    }
                    int c0[4];
                    int c1[4];
                    const int z = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                        : "=r"(c0[0]), "=r"(c0[1]), "=r"(c0[2]), "=r"(c0[3])
                        : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1),
                          "r"(z), "r"(z), "r"(z), "r"(z));
                    if (has1) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                            : "=r"(c1[0]), "=r"(c1[1]), "=r"(c1[2]), "=r"(c1[3])
                            : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1),
                              "r"(z), "r"(z), "r"(z), "r"(z));
                    }
                    acc[b][0][0] += e0 * (float)c0[0];
                    acc[b][0][1] += e1 * (float)c0[1];
                    acc[b][0][2] += e0 * (float)c0[2];
                    acc[b][0][3] += e1 * (float)c0[3];
                    if (has1) {
                        acc[b][1][0] += e0 * (float)c1[0];
                        acc[b][1][1] += e1 * (float)c1[1];
                        acc[b][1][2] += e0 * (float)c1[2];
                        acc[b][1][3] += e1 * (float)c1[3];
                    }
                }
                __syncthreads();
                if (has_next) {
                    w8v2_a_store(next_a, as, tid);
                    __syncthreads();
                }
            }
        }
        // 收尾：× per-token 激活尺度 → f16（行/列双守卫；scatter 走 row_map）
        const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nb) break;
            const int mb = mg + b * W8V2_BM;
            const int cnt = min(W8V2_BM, stop - mb);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int t0 = mt * 16 + g;
                const int t1 = t0 + 8;
                const float a0 = (t0 < cnt)
                                     ? xs[src ? (int)src[mb + t0] : (mb + t0)]
                                     : 0.0f;
                const float a1 = (t1 < cnt)
                                     ? xs[src ? (int)src[mb + t1] : (mb + t1)]
                                     : 0.0f;
                if (t0 < cnt) {
                    const size_t r0 = rmap ? (size_t)rmap[mb + t0] : (size_t)(mb + t0);
                    if (col < rows) ye[r0 * rows + col] = __float2half(acc[b][mt][0] * a0);
                    if (col + 1 < rows) ye[r0 * rows + col + 1] = __float2half(acc[b][mt][1] * a0);
                }
                if (t1 < cnt) {
                    const size_t r1 = rmap ? (size_t)rmap[mb + t1] : (size_t)(mb + t1);
                    if (col < rows) ye[r1 * rows + col] = __float2half(acc[b][mt][2] * a1);
                    if (col + 1 < rows) ye[r1 * rows + col + 1] = __float2half(acc[b][mt][3] * a1);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(W8V2_THREADS) owl_moe_expert_gemm_w4a8_map_kout_f16(
    const signed char* __restrict__ xe, const float* __restrict__ xs,
    const float* __restrict__ bounds, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp,
    const unsigned* __restrict__ slot_map, const int n, const int rows,
    const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map, const float* __restrict__ src_row,
    __half* __restrict__ ye, const int scatter, const int gsrc) {
    w8v2_map_kout_body<4>(xe, xs, bounds, w, s, zp, slot_map, n, rows, cols, groups,
                          e, row_map, src_row, ye, scatter, gsrc);
}

// 两波/ring 的 bounds+slot_map 版：与 v2 grouped 同 body/同算术，只把
// (ex, start, end) 的来源换成 (slot_map[y], bounds[2y], bounds[2y+1])。
extern "C" __global__ void __launch_bounds__(W8V2_THREADS) owl_moe_expert_gemm_w4a8_map_f16(
    const signed char* __restrict__ xe, const float* __restrict__ xs,
    const float* __restrict__ bounds, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp,
    const unsigned* __restrict__ slot_map, const int n, const int rows, const int cols,
    const int groups, const int e, const unsigned* __restrict__ row_map,
    const float* __restrict__ src_row, __half* __restrict__ ye, const int scatter,
    const int gsrc) {
    __shared__ signed char bs[W8V2_BN][W8V2_STRIDE];
    __shared__ signed char as[W8V2_BM][W8V2_STRIDE];
    __shared__ float ss[W8V2_GROUPS][W8V2_BN];

    const int y = (int)blockIdx.y;
    const int ex = (int)slot_map[y];
    if (ex >= e) return;
    if (cols % W8V2_BK != 0 || (cols / 32) % W8V2_GROUPS != 0) return;  // 结构契约
    const int start = (int)bounds[2 * y];
    const int end = (int)bounds[2 * y + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * W8V2_BN;
    const int bn = warp * 8 + g;          // 本 lane 的 B 行（局部）
    // ⚠️ 两个可选映射必须按**协议旗标**门控（v1 的 wrapper 同律）：
    // `scatter=0` 时 `row_map` 是占位块（内容无意义）⇒ 无条件用它会把所有行
    // 散写到同一目标行（2026-12-09 台子当场抓到：只有 row 0 有值）。
    const float* src = gsrc ? src_row : nullptr;
    const unsigned* rmap = scatter ? row_map : nullptr;

    for (int m = start; m < stop; m += W8V2_BM) {
        const int cnt = min(W8V2_BM, stop - m);
        float acc[2][4] = {};             // [m16 tile][(row g/ g+8) × (2t4 / 2t4+1)]
        // 第 0 级装载 + 落盘
        {
            W8V2Stage st;
            w8v2_fetch(st, we, xe, rows, cols, block_n, 0, m, cnt, tid, src);
            w8v2_store(st, bs, as, ss, se, ze, rows, groups, block_n, 0, tid);
            __syncthreads();
        }
        for (int k0 = 0; k0 < cols; k0 += W8V2_BK) {
            // 下一级先进寄存器（延迟由本级的 64 步 mma 覆盖）
            W8V2Stage nst;
            const int next = k0 + W8V2_BK;
            if (next < cols) {
                w8v2_fetch(nst, we, xe, rows, cols, block_n, next, m, cnt, tid, src);
            }
            // 本级：8 个 k32 组 × 2 个 m16 tile
            const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
            for (int j = 0; j < W8V2_GROUPS; ++j) {
                const unsigned b0 = w8v2_ld4(&bs[bn][j * 32 + t4 * 4]);
                const unsigned b1 = w8v2_ld4(&bs[bn][j * 32 + 16 + t4 * 4]);
                const float e0 = ss[j][warp * 8 + t4 * 2];
                const float e1 = ss[j][warp * 8 + t4 * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt * 16 >= cnt) continue;
                    const int a0 = w8v2_ld4(&as[mt * 16 + g][j * 32 + t4 * 4]);
                    const int a1 = w8v2_ld4(&as[mt * 16 + g + 8][j * 32 + t4 * 4]);
                    const int a2 = w8v2_ld4(&as[mt * 16 + g][j * 32 + 16 + t4 * 4]);
                    const int a3 = w8v2_ld4(&as[mt * 16 + g + 8][j * 32 + 16 + t4 * 4]);
                    int c[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                        : "r"((unsigned)a0), "r"((unsigned)a1), "r"((unsigned)a2),
                          "r"((unsigned)a3), "r"(b0), "r"(b1));
                    // C fragment：c[0..1] = 行 g、列 2t4/2t4+1；c[2..3] = 行 g+8
                    acc[mt][0] += e0 * (float)c[0];
                    acc[mt][1] += e1 * (float)c[1];
                    acc[mt][2] += e0 * (float)c[2];
                    acc[mt][3] += e1 * (float)c[3];
                }
            }
            if (next < cols) {
                __syncthreads();   // 本级的 as/bs 读完
                w8v2_store(nst, bs, as, ss, se, ze, rows, groups, block_n, next, tid);
                __syncthreads();
            }
        }
        // 收尾：× per-token 激活尺度 → f16；行/列双守卫（scatter 走 row_map）
        const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0 = mt * 16 + g;
            const int t1 = t0 + 8;
            const float a0 = (t0 < cnt)
                                 ? xs[src ? (int)src[m + t0] : (m + t0)]
                                 : 0.0f;
            const float a1 = (t1 < cnt)
                                 ? xs[src ? (int)src[m + t1] : (m + t1)]
                                 : 0.0f;
            // 两列各自守卫（末列 block 可能只覆盖到 rows-1）
            if (t0 < cnt) {
                const size_t r0 = rmap ? (size_t)rmap[m + t0] : (size_t)(m + t0);
                if (col < rows) ye[r0 * rows + col] = __float2half(acc[mt][0] * a0);
                if (col + 1 < rows) ye[r0 * rows + col + 1] = __float2half(acc[mt][1] * a0);
            }
            if (t1 < cnt) {
                const size_t r1 = rmap ? (size_t)rmap[m + t1] : (size_t)(m + t1);
                if (col < rows) ye[r1 * rows + col] = __float2half(acc[mt][2] * a1);
                if (col + 1 < rows) ye[r1 * rows + col + 1] = __float2half(acc[mt][3] * a1);
            }
        }
        __syncthreads();   // 下一轮 m 复用 as/bs 前收口
    }
}
