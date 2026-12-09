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
