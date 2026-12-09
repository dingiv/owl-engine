// ============================================================================
// **W4A16 g32 权重流算子家族**（2026-12-13，F4）—— 稠密投影与 MoE 专家共用同一 body
//
// 设计稿：`roadmap.local/2026-12-13-稠密搭专家车-算子家族-设计稿.md`
//
// 与现役 `moe_expert_w4a16_v2.cu` 的 `gud_body` 相比，本 body 只改**指令与调度**，
// **算术逐位不变**（门：对 `owl_moe_expert_gemm_w4a16_v2_f16` 逐字节）：
//
//  ① **dequant 落 smem 一次**（f16，行跨度 264 halves ⇒ 8 行落 bank 4g、4 个 t4 落 +0..3，
//     mma 的 B 读 32 lane 全无冲突），mma 从 smem 读 b0/b1 —— 而不是像 gud_body 那样
//     **每个 k-step 在寄存器里现 dequant**（每 lane 每 16-k 步 2 次 `gud_pair` ≈ 20 条指令，
//     占该核指令数的 ~90%）。
//  ② **nibble→f16 走位型技巧**：`f16(1024+q).bits = 0x6400 + q`（q ≤ 15 时指数恒定），
//     两个 nibble 一次加法成型：(0x6400+q1)<<16 | (0x6400+q0) = (b&0xF | (b&0xF0)<<12) + 0x64006400。
//     `(q−zp)` 是 ≤15 的整数、f16 精确 ⇒ **一次 f16 舍入 = 与旧链 f32 乘再舍入逐位相同**；
//     彻底去掉 quarter-rate 的 I2F。
//     ⚠️ scale 必须是 f16 位型：MoE bank 存的是 **bf16**，本核在 prologue 里把它
//     **精确**转成 f16（bf16 的 8 位有效数字 ⊂ f16 的 11 位，范围内无损）。
//  ③ **一个 CTA 扫 NT 个列 tile**（`fam_nt`）：A（token 行）只 stage 一次，被 NT 个 tile 复用
//     —— 现役核每个 (expert, 32 列) CTA 都要重 stage 一遍 A（down 形状 A 的字节数 = 权重的
//     字节数，等于白读一半），且 prologue 的 DRAM 往返只摊在 2 个 k-chunk 上。
//
// 行来源（RowSource）在本核里统一为 `src_row`（nullptr = 恒等，即稠密）；作业表 = `ids`。
// 尾巴（Epilogue）目前只开 `none`；`silu+scale` / `combine` 走同一写回点的模板参数（后续加）。
//
// 前提：`rows % (BN·NT) == 0`、`cols % BK == 0`、`groups == cols/32`。
// ============================================================================
#include <cuda_fp16.h>
typedef unsigned int uint32_t;

#ifndef FAM_BN
#define FAM_BN 32
#endif
#ifndef FAM_BK
#define FAM_BK 256
#endif
#define FAM_THREADS 128
#define FAM_GROUPS (FAM_BK / 32)
#define FAM_ABM 8
#define FAM_WSTRIDE (FAM_BK + 8)     // 264 halves = 132 words：行间差 4 个 bank
#define FAM_ASTRIDE (FAM_BK + 8)
#define FAM_WCHUNKS (FAM_BN * (FAM_BK / 32))     // 权重 16B chunk 数
#define FAM_ACHUNKS (FAM_ABM * (FAM_BK / 8))     // A 16B chunk 数

__device__ __forceinline__ float fam_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// 一个字节（2 nibble）→ f16x2：(q − zp) · s（与旧链 f32 乘一次舍入逐位同）
// 同上但直接出 B fragment 用的 u32（f16x2 位型）
__device__ __forceinline__ uint32_t fam_deq_u32(
    const unsigned char* p, float sc, int zp) {
    const unsigned byte = (unsigned)(*p);
    const unsigned v = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const unsigned bits = v + 0x64006400u;
    const __half2 q = *reinterpret_cast<const __half2*>(&bits);
    const __half2 hzp = __floats2half2_rn((float)(1024 + zp), (float)(1024 + zp));
    const __half2 hs = __floats2half2_rn(sc, sc);
    const __half2 d = __hmul2(__hsub2(q, hzp), hs);
    return *reinterpret_cast<const uint32_t*>(&d);
}

__device__ __forceinline__ __half2 fam_deq(unsigned byte, __half2 hzp, __half2 hs) {
    const unsigned v = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const unsigned bits = v + 0x64006400u;   // f16(1024+q1) << 16 | f16(1024+q0)
    const __half2 q = *reinterpret_cast<const __half2*>(&bits);
    return __hmul2(__hsub2(q, hzp), hs);      // (q−zp) 精确；乘 s 一次 f16 舍入
}

template <int SC_F16>
__device__ __forceinline__ float fam_scale(unsigned short bits) {
    return SC_F16 ? __half2float(__ushort_as_half(bits)) : fam_bf16_to_f(bits);
}

template <int NT, int SC_F16>
__device__ __forceinline__ void fam_body(
    const __half* __restrict__ xe,        // [tokens, cols]
    const float* __restrict__ off,        // [E+1]（行区间）
    const unsigned char* __restrict__ w,  // bank [E][rows][cols/2]（nibble）
    const unsigned short* __restrict__ se,// bank [E][rows][groups]（**bf16 位型**）
    const unsigned* __restrict__ ze,      // bank [E][rows/8][groups]（U32 nibble zp）
    const int n, const int rows, const int cols, const int groups, const int e,
    const float* __restrict__ src_row,    // row → token（gather；nullptr = 恒等）
    const unsigned* __restrict__ ids,     // 作业表：job → expert（nullptr ⇒ blockIdx.y）
    __half* __restrict__ ye, __half (*wsum)[FAM_WSTRIDE], __half (*as)[FAM_ASTRIDE]) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;                 // 0..3
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int bn_w = warp * 8 + g;
    const int n0 = (int)blockIdx.x * (FAM_BN * NT);

    const int ex = ids ? (int)ids[blockIdx.y] : (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sbe = se + (size_t)ex * rows * (size_t)groups;
    const unsigned* zbe = ze + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    // 每个 m tile（8 行）→ 每个 k-chunk → 每个列 tile
    for (int m = start; m < stop; m += FAM_ABM) {
        const int cnt = min(FAM_ABM, stop - m);
        float acc[NT][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        for (int k0 = 0; k0 < cols; k0 += FAM_BK) {
            // ── A 段：8 行 × BK（src_row gather）──
            {
                uint4 pa[FAM_ACHUNKS / FAM_THREADS];
#pragma unroll
                for (int c = 0; c < (FAM_ACHUNKS / FAM_THREADS); ++c) {
                    const int idx = tid + c * FAM_THREADS;
                    const int r = idx / (FAM_BK / 8);
                    const int j = idx % (FAM_BK / 8);
                    const bool ok = r < cnt;
                    const int arow = (src_row && ok) ? (int)src_row[m + r] : (m + r);
                    pa[c] = ok ? *reinterpret_cast<const uint4*>(
                                     xe + (size_t)arow * cols + k0 + j * 8)
                               : make_uint4(0, 0, 0, 0);
                }
                if (k0 > 0) __syncthreads();    // 上一轮 wsum 读完
#pragma unroll
                for (int c = 0; c < (FAM_ACHUNKS / FAM_THREADS); ++c) {
                    const int idx = tid + c * FAM_THREADS;
                    const int r = idx / (FAM_BK / 8);
                    const int j = idx % (FAM_BK / 8);
                    *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[c];
                }
            }

            for (int it = 0; it < NT; ++it) {
                const int block_n = n0 + it * FAM_BN;
                // 本 tile 的权重 16B chunk 预取（WCHUNKS/THREADS = 2）
                uint4 pw[FAM_WCHUNKS / FAM_THREADS];
#pragma unroll
                for (int c = 0; c < (FAM_WCHUNKS / FAM_THREADS); ++c) {
                    const int idx = tid + c * FAM_THREADS;
                    const int r = idx / (FAM_BK / 32);
                    const int o = (idx % (FAM_BK / 32)) * 16;
                    pw[c] = *reinterpret_cast<const uint4*>(
                        we + (size_t)(block_n + r) * (cols / 2) + k0 / 2 + o);
                }
                if (it > 0) __syncthreads();   // 上一 tile 的 mma 读完 wsum

                // dequant → wsum（f16）。本 lane 的 16B chunk：q = idx%8（128%8==0
                // ⇒ c 内不变），行 = idx/8。scale/zp 直接按 (行,组) 全局取（L2 热，
                // 每 lane 4 次），**不落 runtime 下标数组**（否则落 local memory）。
#pragma unroll
                for (int c = 0; c < (FAM_WCHUNKS / FAM_THREADS); ++c) {
                    const int idx = tid + c * FAM_THREADS;
                    const int r = idx / (FAM_BK / 32);
                    const int q = idx % (FAM_BK / 32);
                    const int wnr = block_n + r;
                    const int grp = k0 / 32 + q;
                    const float scr = __half2float(__float2half(
                        fam_scale<SC_F16>(sbe[(size_t)wnr * groups + grp])));
                    const int zzr = (int)((zbe[(size_t)(wnr >> 3) * groups + grp] >>
                                           (4 * (wnr & 7))) & 0xFu);
                    const __half2 hs = __floats2half2_rn(scr, scr);
                    const __half2 hzp =
                        __floats2half2_rn((float)(1024 + zzr), (float)(1024 + zzr));
                    const unsigned* words = reinterpret_cast<const unsigned*>(&pw[c]);
                    __half* dst = &wsum[r][q * 32];
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const unsigned byte = (words[b >> 2] >> (8 * (b & 3))) & 0xFFu;
                        *reinterpret_cast<__half2*>(&dst[2 * b]) =
                            fam_deq((unsigned char)byte, hzp, hs);
                    }
                }
                __syncthreads();

                // ── 16 步 mma（k 升序；B 从 wsum 读）──
#pragma unroll
                for (int kk = 0; kk < FAM_BK; kk += 16) {
                    const uint32_t b0 =
                        *reinterpret_cast<const uint32_t*>(&wsum[bn_w][kk + 2 * t4]);
                    const uint32_t b1 =
                        *reinterpret_cast<const uint32_t*>(&wsum[bn_w][kk + 2 * t4 + 8]);
                    const uint32_t a0 =
                        *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
                    const uint32_t a2 =
                        *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[it][0]), "+f"(acc[it][1]), "+f"(acc[it][2]),
                          "+f"(acc[it][3])
                        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();   // 本轮 wsum/as 读完（下一轮可覆盖）
        }

        // ── epilogue：C fragment = (token g, 列 2t4 / 2t4+1)；token g+8 半丢弃 ──
        for (int it = 0; it < NT; ++it) {
            const int col = n0 + it * FAM_BN + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                const int row = m + g;
                const size_t base = (size_t)row * rows + (size_t)col;
                ye[base] = __float2half(acc[it][0]);
                ye[base + 1] = __float2half(acc[it][1]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(FAM_THREADS)
owl_w4a16_mm_grouped_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze, const int n, const int rows, const int cols,
    const int groups, const int e, const float* __restrict__ src_row,
    const unsigned* __restrict__ ids, __half* __restrict__ ye, const int nt);

template <int NT, int SC_F16>
__device__ __forceinline__ void fam_entry(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze, const int n, const int rows, const int cols,
    const int groups, const int e, const float* __restrict__ src_row,
    const unsigned* __restrict__ ids, __half* __restrict__ ye) {
    extern __shared__ __half smem[];
    __half (*wsum)[FAM_WSTRIDE] = reinterpret_cast<__half (*)[FAM_WSTRIDE]>(smem);
    __half (*as)[FAM_ASTRIDE] =
        reinterpret_cast<__half (*)[FAM_ASTRIDE]>(&wsum[FAM_BN][0]);
    fam_body<NT, SC_F16>(xe, off, w, se, ze, n, rows, cols, groups, e, src_row, ids,
                         ye, wsum, as);
}

extern "C" __global__ void __launch_bounds__(FAM_THREADS)
owl_w4a16_mm_grouped_f16(
    const __half* __restrict__ xe, const float* __restrict__ off,
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze, const int n, const int rows, const int cols,
    const int groups, const int e, const float* __restrict__ src_row,
    const unsigned* __restrict__ ids, __half* __restrict__ ye, const int nt) {
    // nt: 低位 = NT（1/2/4），bit4 = scale 是 f16 位型（dense bank）
    const int nt_ = nt & 7;
    const bool s16 = (nt & 16) != 0;
    if (s16) {
        switch (nt_) {
            case 1: fam_entry<1, 1>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                    src_row, ids, ye); break;
            case 2: fam_entry<2, 1>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                    src_row, ids, ye); break;
            default: fam_entry<4, 1>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                     src_row, ids, ye); break;
        }
    } else {
        switch (nt_) {
            case 1: fam_entry<1, 0>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                    src_row, ids, ye); break;
            case 2: fam_entry<2, 0>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                    src_row, ids, ye); break;
            default: fam_entry<4, 0>(xe, off, w, se, ze, n, rows, cols, groups, e,
                                     src_row, ids, ye); break;
        }
    }
}

// ============================================================================
// **家族 · 稠密臂（TC）**：`owl_w4a16_mm_dense_tc_f16`（2026-12-13，照 Strata
// `k_tc_dense` 的三件：**64 行 tile + cp.async 2 级流水 + K 切分 nz**）
//
// 与现役 `owl_dense_gemm_w4a16_g32_f16`（BN=32/BK=256、无流水、256 CTA）**同算术**：
// dequant `(q−zp)·s` 一次 f16 舍入、mma.m16n8k16 k 升序；`nz == 1` 时**逐字节同**
// （nz > 1 只是把 k 切成 nz 段求和 ⇒ f32 求和序变，判据放宽到 ≤1 f16 ULP）。
//
// 几何：grid = (rows/64, nz)，block 128（4 warp），每 warp 管 16 个输出行（2 个 n-tile）；
//       BK=128（每 stage = 64 行 × 64 B = 4 KB）。
// ============================================================================
#ifndef DTC_THREADS
#define DTC_THREADS 256
#endif
#ifndef DTC_BM
#define DTC_BM ((DTC_THREADS / 32) * 8)   // 每 warp 8 行（= 1 个 n-tile）
#endif
#ifndef DTC_BK
#define DTC_BK 128
#endif
#ifndef DTC_STAGES
#define DTC_STAGES 2
#endif
#define DTC_GROUPS (DTC_BK / 32)         // 4
#define DTC_WB (DTC_BK / 2)              // 每行每 chunk 的字节数（64）
#define DTC_WSTRIDE (DTC_WB + 16)        // 80 B：行间差 20 words ⇒ 8 行落 8 个不同 bank
#define DTC_ABM 16
#define DTC_ASTRIDE (DTC_BK + 8)

__device__ __forceinline__ void dtc_cpasync16(void* smem_dst, const void* gmem_src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void dtc_cpasync_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void dtc_cpasync_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// nibble 权重一级 → smem（16B 粒度，越界行填 0）
__device__ __forceinline__ void dtc_stage_w(
    signed char (*bs)[DTC_WSTRIDE], const unsigned char* __restrict__ we,
    int rows, int cols, int block_n, int k0, int tid) {
    constexpr int NCH = (DTC_BM * DTC_WB) / 16;      // 每 stage 的 16B 块数
#pragma unroll
    for (int c = 0; c < NCH / DTC_THREADS; ++c) {
        const int idx = tid + c * DTC_THREADS;
        const int r = idx / (DTC_WB / 16);
        const int o = (idx % (DTC_WB / 16)) * 16;
        const int n = block_n + r;
        if (n < rows) {
            dtc_cpasync16(&bs[r][o], we + (size_t)n * (cols / 2) + k0 / 2 + o);
        } else {
            unsigned zero = 0u;
            *reinterpret_cast<unsigned*>(&bs[r][o]) = zero;
            *reinterpret_cast<unsigned*>(&bs[r][o + 4]) = zero;
            *reinterpret_cast<unsigned*>(&bs[r][o + 8]) = zero;
            *reinterpret_cast<unsigned*>(&bs[r][o + 12]) = zero;
        }
    }
}

// out[t][r] = Σ_z part[z][t][r]（定序，f32 → f16）
extern "C" __global__ void owl_w4a16_mm_sumz_f32(
    const float* __restrict__ part, int nz, size_t zstride, int n, int rows,
    __half* __restrict__ out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * rows) return;
    const int t = (int)(i / rows);
    const int r = (int)(i % rows);
    float acc = 0.0f;
    for (int z = 0; z < nz; ++z)
        acc += part[(size_t)z * zstride + (size_t)t * rows + r];
    out[i] = __float2half(acc);
}

extern "C" __global__ void __launch_bounds__(DTC_THREADS)
owl_w4a16_mm_dense_tc_f16(
    const __half* __restrict__ xe,        // [n, cols] 激活（f16）
    const unsigned char* __restrict__ w,  // [rows][cols/2] nibble
    const unsigned short* __restrict__ se,// [rows][groups] f16 scale
    const unsigned* __restrict__ ze,      // [rows/8][groups] U32 zp
    const int rows, const int cols, const int groups, const int n,
    const int nchunk_per_z,               // 每 z 片吃多少 k-chunk
    float* __restrict__ outz,             // nz>1 时的 partial（f32，[nz][n][rows]）
    __half* __restrict__ out) {           // nz==1 时直接落 f16
    __shared__ signed char bs[DTC_STAGES][DTC_BM][DTC_WSTRIDE];
    __shared__ __half as[DTC_ABM][DTC_ASTRIDE];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * DTC_BM;
    const int z = (int)blockIdx.z;

    // 本 z 片的 k 范围
    const int k_begin = z * nchunk_per_z * DTC_BK;
    const int k_end = k_begin + nchunk_per_z * DTC_BK;
    const int cfirst = k_begin / DTC_BK, clast = k_end / DTC_BK;

    // 每个 warp 管 8 行（1 个 n-tile）：行 bn0 = warp*8 + g
    const int bn0 = warp * 8 + g;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // N 级流水：先填 STAGES-1 个 stage
#pragma unroll
    for (int s = 0; s < DTC_STAGES - 1; ++s) {
        if (cfirst + s < clast) {
            dtc_stage_w(bs[s], w, rows, cols, block_n, (cfirst + s) * DTC_BK, tid);
            dtc_cpasync_commit();
        }
    }

    for (int ci = cfirst; ci < clast; ++ci) {
        const int k0 = ci * DTC_BK;
        const int stage = ci % DTC_STAGES;
        // 上一轮 mma 读完「将被本轮预取覆写的缓冲」之后才允许写
        __syncthreads();
        const int nx = ci + DTC_STAGES - 1;
        if (nx < clast) {
            dtc_stage_w(bs[nx % DTC_STAGES], w, rows, cols, block_n, nx * DTC_BK, tid);
            dtc_cpasync_commit();
        }
        // A 段：n 行 × BK（f16，LDG→reg→STS）
        {
            constexpr int ACH = (DTC_ABM * DTC_BK) / 8;
            constexpr int APC = (ACH + DTC_THREADS - 1) / DTC_THREADS;
            uint4 pa[APC];
#pragma unroll
            for (int c = 0; c < APC; ++c) {
                const int idx = tid + c * DTC_THREADS;
                const int r = idx / (DTC_BK / 8);
                const int j = idx % (DTC_BK / 8);
                pa[c] = (idx < ACH && r < n)
                            ? *reinterpret_cast<const uint4*>(xe + (size_t)r * cols + k0 + j * 8)
                            : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int c = 0; c < APC; ++c) {
                const int idx = tid + c * DTC_THREADS;
                if (idx < ACH) {
                    const int r = idx / (DTC_BK / 8);
                    const int j = idx % (DTC_BK / 8);
                    *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[c];
                }
            }
        }
        dtc_cpasync_wait<DTC_STAGES - 2>();   // 本轮 stage 到齐（其余照旧在飞）
        __syncthreads();
        // scale/zp：本 lane 的两行 × DTC_GROUPS 组
        float sc[1][DTC_GROUPS];
        int zz[1][DTC_GROUPS];
        {
            const int wnr[1] = {block_n + bn0};
#pragma unroll
            for (int r = 0; r < 1; ++r) {
                const int wn = wnr[r];
                const size_t si = (size_t)wn * groups + k0 / 32;
                const size_t zi = (size_t)(wn >> 3) * groups + k0 / 32;
#pragma unroll
                for (int q = 0; q < DTC_GROUPS; q += 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(ze + zi + q);
                    const unsigned* u = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        zz[r][q + i] = (int)(u[i] >> (4 * (wn & 7))) & 0xF;
                }
#pragma unroll
                for (int q = 0; q < DTC_GROUPS; q += 4) {
                    const uint2 v = *reinterpret_cast<const uint2*>(se + si + q);
                    const unsigned short* h = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        sc[r][q + i] = __half2float(__ushort_as_half(h[i]));
                }
            }
        }
        // 8 步 mma（k 升序；B 从 smem nibble 现 dequant）
#pragma unroll
        for (int kk = 0; kk < DTC_BK; kk += 16) {
            const int qg = kk >> 5;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
            // 8 行别名（与现役同）：m=g / m=g+8 用同一批 A 值，高 8 行结果丢弃

            const unsigned char* p0 = reinterpret_cast<const unsigned char*>(&bs[stage][bn0][kk / 2 + t4]);
            const uint32_t b0 = fam_deq_u32(p0, sc[0][qg], zz[0][qg]);
            const uint32_t b1 = fam_deq_u32(p0 + 4, sc[0][qg], zz[0][qg]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc0[0]), "+f"(acc0[1]), "+f"(acc0[2]), "+f"(acc0[3])
                : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));

        }
    }

    // epilogue：C fragment = (token g, 列 2t4/2t4+1)（此处列 = 输出行/权重行）
    const int col0 = block_n + warp * 8 + t4 * 2;
    {
        const int col = col0;
        float* acc = acc0;
        if (g < n && col + 1 < rows) {
            const size_t base = (size_t)g * rows + (size_t)col;
            if (outz) {
                outz[(size_t)z * (size_t)n * rows + base] = acc[0];
                outz[(size_t)z * (size_t)n * rows + base + 1] = acc[1];
            } else {
                out[base] = __float2half(acc[0]);
                out[base + 1] = __float2half(acc[1]);
            }
        }
    }
}

// ============================================================================
// **家族 · 小矩阵臂：gate⊕up 两矩阵单发 + swiglu 折进收尾**（2026-12-13，S1'）
//
// 生产判据（§9.2）：`shared gate_up`（两个 512×2048）marlin 各 6.79µs / **175 GB/s(17%)**
// + `silu_and_mul_merged` 1.15µs ⇒ 每层 ~14.7µs × 40 层 = 0.59ms/步。
// 本核：**两个矩阵同一个 CTA 内做**（共用 A 的 staging、共用一次发射），
// 逐位同 `owl_silu_and_mul_merged_f16`（`f16(silu(f16(g)) * f16(u))`）。
// K 切分 nz 供小 rows（512/BM=16 CTA）时顶 CTA 数；partial 走 f32 + `gu2_finish` 定序收尾。
// ============================================================================
extern "C" __global__ void __launch_bounds__(DTC_THREADS)
owl_w4a16_mm_gu2_f16(
    const __half* __restrict__ xe,
    const unsigned char* __restrict__ wg, const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg,
    const int rows, const int cols, const int groups, const int n,
    const int nchunk_per_z,
    float* __restrict__ part,            // [2][nz][n][half]：g 段在前、u 段在后
    unsigned* __restrict__ ticket,       // [gridDim.x] u32：每列块一个计数（用完清零）
    __half* __restrict__ out) {          // [n, half]：ticket 收尾直接落它（nz>1 时唯一输出）
    // **合并 bank 布局**（生产 `gate_up_proj [2I, H]`）：gate = 行 [0, half)，up = 行 [half, 2·half)
    const int half = rows >> 1;
    __shared__ signed char bg[2][DTC_BM][DTC_WSTRIDE];
    __shared__ signed char bu[2][DTC_BM][DTC_WSTRIDE];
    __shared__ __half as[DTC_ABM][DTC_ASTRIDE];
    __shared__ int s_done;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * DTC_BM;
    const int z = (int)blockIdx.z;
    const int cfirst = z * nchunk_per_z, clast = cfirst + nchunk_per_z;
    const int bn0 = warp * 8 + g;
    const size_t zn = (size_t)n * (size_t)half;
    float* pg_out = part + (size_t)z * zn;
    float* pu_out = part + (size_t)nchunk_per_z * 0 /*unused*/ * 0 + (size_t)zn * 0;
    (void)pu_out;
    float* pu_base = part + ((size_t)1 * (size_t)gridDim.z + (size_t)z) * zn;

    float accg[4] = {0, 0, 0, 0}, accu[4] = {0, 0, 0, 0};

    // 预取首片（两矩阵各一组）
    dtc_stage_w(bg[0], wg, half, cols, block_n, cfirst * DTC_BK, tid);
    dtc_cpasync_commit();
    dtc_stage_w(bu[0], wg, rows, cols, half + block_n, cfirst * DTC_BK, tid);
    dtc_cpasync_commit();

    for (int ci = cfirst; ci < clast; ++ci) {
        const int k0 = ci * DTC_BK;
        const int cur = (ci - cfirst) & 1, nxt = cur ^ 1;
        __syncthreads();                     // 上一轮 mma 读完 bg[cur]/bu[cur]
        if (ci + 1 < clast) {
            dtc_stage_w(bg[nxt], wg, half, cols, block_n, k0 + DTC_BK, tid);
            dtc_cpasync_commit();
            dtc_stage_w(bu[nxt], wg, rows, cols, half + block_n, k0 + DTC_BK, tid);
            dtc_cpasync_commit();
        }
        {   // A 段
            constexpr int ACH = (DTC_ABM * DTC_BK) / 8;
            constexpr int APC = (ACH + DTC_THREADS - 1) / DTC_THREADS;
            uint4 pa[APC];
#pragma unroll
            for (int c = 0; c < APC; ++c) {
                const int idx = tid + c * DTC_THREADS;
                const int r = idx / (DTC_BK / 8);
                const int j = idx % (DTC_BK / 8);
                pa[c] = (idx < ACH && r < n)
                            ? *reinterpret_cast<const uint4*>(xe + (size_t)r * cols + k0 + j * 8)
                            : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int c = 0; c < APC; ++c) {
                const int idx = tid + c * DTC_THREADS;
                if (idx < ACH) {
                    const int r = idx / (DTC_BK / 8);
                    const int j = idx % (DTC_BK / 8);
                    *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[c];
                }
            }
        }
        if (ci + 1 < clast) dtc_cpasync_wait<2>();
        else dtc_cpasync_wait<0>();
        __syncthreads();

        float scg[DTC_GROUPS], scu[DTC_GROUPS];
        int zzg[DTC_GROUPS], zzu[DTC_GROUPS];
        {
            const int wn = block_n + bn0;
            const int wnu = wn + half;
            const size_t srow = (size_t)wn * groups + k0 / 32;
            const size_t srowu = (size_t)wnu * groups + k0 / 32;
            const size_t zrow = (size_t)(wn >> 3) * groups + k0 / 32;
            const size_t zrowu = (size_t)(wnu >> 3) * groups + k0 / 32;
#pragma unroll
            for (int q = 0; q < DTC_GROUPS; q += 4) {
                const uint4 vg = *reinterpret_cast<const uint4*>(zg + zrow + q);
                const uint4 vu = *reinterpret_cast<const uint4*>(zg + zrowu + q);
                const unsigned* ug = reinterpret_cast<const unsigned*>(&vg);
                const unsigned* uu = reinterpret_cast<const unsigned*>(&vu);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    zzg[q + i] = (int)(ug[i] >> (4 * (wn & 7))) & 0xF;
                    zzu[q + i] = (int)(uu[i] >> (4 * (wnu & 7))) & 0xF;
                }
                const uint2 vgs = *reinterpret_cast<const uint2*>(sg + srow + q);
                const uint2 vus = *reinterpret_cast<const uint2*>(sg + srowu + q);
                const unsigned short* hg = reinterpret_cast<const unsigned short*>(&vgs);
                const unsigned short* hu = reinterpret_cast<const unsigned short*>(&vus);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    scg[q + i] = __half2float(__ushort_as_half(hg[i]));
                    scu[q + i] = __half2float(__ushort_as_half(hu[i]));
                }
            }
        }
#pragma unroll
        for (int kk = 0; kk < DTC_BK; kk += 16) {
            const int qg = kk >> 5;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
            const unsigned char* qgp =
                reinterpret_cast<const unsigned char*>(&bg[cur][bn0][kk / 2 + t4]);
            const unsigned char* qup =
                reinterpret_cast<const unsigned char*>(&bu[cur][bn0][kk / 2 + t4]);
            const uint32_t b0g = fam_deq_u32(qgp, scg[qg], zzg[qg]);
            const uint32_t b1g = fam_deq_u32(qgp + 4, scg[qg], zzg[qg]);
            const uint32_t b0u = fam_deq_u32(qup, scu[qg], zzu[qg]);
            const uint32_t b1u = fam_deq_u32(qup + 4, scu[qg], zzu[qg]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(accg[0]), "+f"(accg[1]), "+f"(accg[2]), "+f"(accg[3])
                : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0g), "r"(b1g));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(accu[0]), "+f"(accu[1]), "+f"(accu[2]), "+f"(accu[3])
                : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0u), "r"(b1u));
        }
    }
    const int col = block_n + warp * 8 + t4 * 2;
    if (g < n && col + 1 < half) {
        const size_t base = (size_t)g * (size_t)half + (size_t)col;   // 每 token 步长 = half
        pg_out[base] = accg[0];
        pg_out[base + 1] = accg[1];
        pu_base[base] = accu[0];
        pu_base[base + 1] = accu[1];
    }
    if (!ticket || gridDim.z == 1) {
        if (!ticket) {
            // nz == 1 且无 ticket：调用方自己去跑 finish（兼容旧路径）
        } else {
            // nz == 1 + ticket：本 CTA 直接收尾自己那 32 列
            for (int idx = tid; idx < n * DTC_BM; idx += DTC_THREADS) {
                const int tt = idx / DTC_BM, cc = block_n + idx % DTC_BM;
                if (cc >= half) continue;
                const size_t i = (size_t)tt * (size_t)half + (size_t)cc;
                const float gf = __half2float(__float2half(pg_out[i]));
                const float uf = __half2float(__float2half(pu_base[i]));
                out[i] = __float2half((gf / (1.0f + expf(-gf))) * uf);
            }
        }
        return;
    }
    // nz > 1：写 partial → fence → 计数，**最后到的 CTA** 做定序求和 + swiglu，并把计数清 0
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned old = atomicAdd(&ticket[blockIdx.x], 1u);
        s_done = (old == (unsigned)(gridDim.z - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_done) return;
    for (int idx = tid; idx < n * DTC_BM; idx += DTC_THREADS) {
        const int tt = idx / DTC_BM, cc = block_n + idx % DTC_BM;
        if (cc >= half) continue;
        const size_t i = (size_t)tt * (size_t)half + (size_t)cc;
        float accg2 = 0.0f, accu2 = 0.0f;
        for (int z2 = 0; z2 < (int)gridDim.z; ++z2) {
            accg2 += part[(size_t)z2 * zn + i];
            accu2 += part[((size_t)gridDim.z + (size_t)z2) * zn + i];
        }
        const float gf = __half2float(__float2half(accg2));
        const float uf = __half2float(__float2half(accu2));
        out[i] = __float2half((gf / (1.0f + expf(-gf))) * uf);
    }
    __syncthreads();
    if (tid == 0) ticket[blockIdx.x] = 0u;   // 供下一次 replay
}

// 收尾：g = Σ_z part[z]，u = Σ_z part[nz+z]，out = f16(silu(f16(g)) * f16(u))
extern "C" __global__ void owl_w4a16_mm_gu2_finish_f32(
    const float* __restrict__ part, int nz, size_t zn, int n, int rows,
    __half* __restrict__ out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * rows) return;
    float accg = 0.0f, accu = 0.0f;
    for (int z = 0; z < nz; ++z) {
        accg += part[(size_t)z * zn + i];
        accu += part[((size_t)nz + (size_t)z) * zn + i];
    }
    const float gf = __half2float(__float2half(accg));   // 生产 silu 用 expf（非 __expf）
    const float uf = __half2float(__float2half(accu));
    out[i] = __float2half((gf / (1.0f + expf(-gf))) * uf);
}
