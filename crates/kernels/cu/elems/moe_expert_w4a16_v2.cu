// ============================================================================
// owl 基础算子族 —— **W4A16 GEMM v2**（2026-12-08）
//
// 两个入口，**同一份 tile body**（`gud_body`，编译期内联 ⇒ 两档逐位同）:
//   ① `owl_moe_expert_gemm_w4a16_v2_f16`（MoE grouped down 投影；
//      `off`/`row_map`/`src_row` 三个可选协议面，scale 是 **bf16**）
//   ② `owl_dense_gemm_w4a16_g32_f16`（dense 单矩阵，E=1、无 off/无映射；
//      scale 是 **f16** —— dense g32 bank 的口径，见 §装载面）
//
// 语义与 `moe_expert_w4a16.cu`（v1）**逐位一致**：
//   y[row_map?row_map[m]:m, n] = Σ_k (q[n,k] − zp[n,k/32]) · s[n,k/32] · x[src_row?src_row[m]:m, k]
//   k 升序累加、epilogue 一次 `__float2half` ⇒ f16 结果逐位同。
//
// 为什么有 v2（装载地板探针 `crates/kernels/tests/moe_expert_gu_bandwidth.rs` ③）:
//   down 形状（rows=2048/H、cols=512/I）同字节、零计算：
//     生产档 BN=128 / BK=64（**每行 32 B = 1/4 cache line**）→ 577 GB/s（62%）
//     候选   BN=32  / BK=512（**每行 256 B = 2 条 line**）→ 875 GB/s（94%）
//     候选   BN=32  / BK=256（**每行 128 B = 整 line**）→ 同量级（gate/up 形状实测 875）
//   v2 取 **BK=256**：行仍整 line，而 smem 从 17 KB 降到 8.6 KB ⇒ 常驻 3 → 6~7 CTA/SM。
//   生产 v1 实测 41 µs/发（17.4 MB 单 bank ⇒ 424 GB/s）⇒ 它已在自己形状的地板之上，
//   换形状把地板从 ≈30 µs 压到 ≈20 µs（单 bank 折算）。
//
// 结构（沿用 gate/up v2 的骨架）:
//   - **单级** smem：raw nibble（BN=32 行 × BK/2 字节）+ A 8 行（`(g+8)&7` 别名，
//     verify 每专家 ≤8 entries；高 8 行是复算，丢弃）；
//   - 下一级 raw 经 `LDG.128` 进**寄存器**（预取不占 smem），LDG 延迟被本级 mma 覆盖；
//   - scale/zp 进**寄存器**（每级 2×LDG.128 scale + 4×LDG.128 zp 字，按 k32 组展开）；
//   - `row_map`（收尾 scatter）与 `src_row`（A 行 gather）两个可选映射**保留**
//     （dense 档传 nullptr ⇒ 直通；编译期常量折叠在调用点）。
//
// 前提：`cols % 256 == 0`、`cols/32 % 8 == 0`、`rows % 32 == 0`。
// ============================================================================

#include <cuda_fp16.h>
typedef unsigned int uint32_t;

// 紧凑 grid（见 MoE 入口的映射说明；驱动按 `n < e` 选 grid.y = n）
#ifndef GUD_COMPACT
#define GUD_COMPACT 0
#endif
// 最小驻留 block 数（寄存器上限旋钮；0 = 不指定）。ncu 判据：down 被
// **寄存器限到 7 block/SM**（smem 可容 10）⇒ 占用率 47%，33% stall 在 smem scoreboard。
#ifndef GUD_MINBLOCKS
#define GUD_MINBLOCKS 0
#endif
#ifndef GUD_BN
#define GUD_BN 32
#endif
// BK 可编译期覆写（台子扫参用：down 形状 k=512 单级 vs 两级）
#ifndef GUD_BK
#define GUD_BK 256   // 128 B/行 = 整 cache line；smem 8.6 KB ⇒ 6~7 CTA/SM
#endif
#define GUD_GROUPS (GUD_BK / 32)
#define GUD_WSTRIDE (GUD_BK / 2 + 16)
#ifndef GUD_ABM
#define GUD_ABM 8
#endif
#define GUD_ASTRIDE (GUD_BK + 8)
#define GUD_ACHUNKS (GUD_ABM * (GUD_BK / 8))
#define GUD_WCHUNKS (GUD_BN * (GUD_BK / 32))
#ifndef GUD_THREADS
#define GUD_THREADS 128
#endif

__device__ __forceinline__ float gud_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// scale 解码（**编译期**分档；不做运行时分支）：
//   SC_BF16=0 ⇒ bf16 位型（MoE 专家 bank：检查点原样 bf16）
//   SC_BF16=1 ⇒ f16 位型（dense g32 bank：装载面 `pack_scales_into` 的产物）
template <int SC_BF16>
__device__ __forceinline__ float gud_sc(unsigned short bits) {
    return SC_BF16 ? __half2float(__ushort_as_half(bits)) : gud_bf16_to_f(bits);
}

// 与 v1 同算术（`(q − zp) · s` 后一次 f16 舍入）
__device__ __forceinline__ unsigned int gud_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

// ---------------------------------------------------------------------------
// **add_shared_gated epilogue（F2b，2026-12-10）**
//
// 把 `owl_add_shared_gated_f16` 折进 GEMM 的写回点：省 1 发 + 一次 [T,H]
// 往返。与 `cu/elems/add_shared_gated.cu` **逐式同源**的三次 f16 舍入：
//   ① g    = f16(sg[tok])                       （sgate 先铸 f16）
//   ② sh   = f16(acc)                           （GEMM 结果落 f16）
//   ③ term = f16(sh / (1 + expf(-g)))           （gate_mul 的除法 + f16）
//   ④ y    = f16(routed[tok,col] + term)        （add 的 f16）
// `ASG=0` 时只做 ② ⇒ 与旧入口逐位同（编译期常量折叠，无运行期分支）。
// `ridx` = routed 的**按 token** 索引（`tok*rows+col`），与写回槽各自独立
// （grouped 档 row_map 会让写回槽 ≠ token 行；ASG 只在 dense 档开）。
template <int ASG>
__device__ __forceinline__ __half gud_epi(
    float acc, const __half* __restrict__ routed, const float* __restrict__ sg,
    int sg_stride, int sg_col, int tok, size_t ridx) {
    const __half sh = __float2half(acc);
    if (!ASG) return sh;
    const float g = __half2float(
        __float2half(sg[(size_t)tok * (size_t)sg_stride + (size_t)sg_col]));
    const float term =
        __half2float(__float2half(__half2float(sh) / (1.0f + __expf(-g))));
    return __float2half(__half2float(routed[ridx]) + term);
}

// 一级权重 → 寄存器（越界行零填充，与 v1 的 cp.async size=0 同语义）
__device__ __forceinline__ void gud_fetch(
    uint4* p, const unsigned char* __restrict__ w, int rows, int cols,
    int block_n, int k0, int tid) {
#pragma unroll
    for (int c = 0; c < (GUD_WCHUNKS / GUD_THREADS); ++c) {
        const int idx = tid + c * GUD_THREADS;
        const int r = idx / (GUD_BK / 32);
        const int off = (idx % (GUD_BK / 32)) * 16;
        const int n = block_n + r;
        const bool ok = n < rows;
        const unsigned char* s = ok ? w + (size_t)n * (cols / 2) + k0 / 2 + off : w;
        p[c] = ok ? *reinterpret_cast<const uint4*>(s) : make_uint4(0, 0, 0, 0);
    }
}

// A 级（gather 折进来：行来源 = src_row ? src_row[m+r] : m+r）
__device__ __forceinline__ void gud_fetch_a(
    uint4* pa, const __half* __restrict__ x, int cols, int m_base, int m_count,
    int k0, int tid, const float* __restrict__ src_row) {
#pragma unroll
    for (int c = 0; c < (GUD_ACHUNKS / GUD_THREADS); ++c) {
        const int idx = tid + c * GUD_THREADS;
        const int r = idx / (GUD_BK / 8);
        const int j = idx % (GUD_BK / 8);
        const bool ok = r < m_count;
        const int arow = (src_row && ok) ? (int)src_row[m_base + r] : (m_base + r);
        const __half* src = ok ? x + (size_t)arow * cols + k0 + j * 8 : x;
        pa[c] = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
    }
}

// A 级 **silu 折进**（2026-12-15）：A 来自 gate_up 的**打包输出** [rows, 2*cols]
// （gate 半区在前、up 半区在后）⇒ staging 现算
//   `a = f16( (g / (1 + expf(-g))) * u )`
// 与 `owl_silu_and_mul_merged_f16`（`cu/ln/silu_and_mul.cu`）**逐式同源**：
// 同一个 `expf`（不是 `__expf`）、同一个单次 f16 舍入点 ⇒ 输出字节不变。
// 代价：A 读翻倍（[n,2I] 而非 [n,I]，但同一小块常驻 L2）与每元素一次 expf。
__device__ __forceinline__ void gud_fetch_a_silu(
    uint4* pa, const __half* __restrict__ x, int cols, int m_base, int m_count,
    int k0, int tid) {
#pragma unroll
    for (int c = 0; c < (GUD_ACHUNKS / GUD_THREADS); ++c) {
        const int idx = tid + c * GUD_THREADS;
        const int r = idx / (GUD_BK / 8);
        const int j = idx % (GUD_BK / 8);
        uint4 out = make_uint4(0, 0, 0, 0);
        if (r < m_count) {
            const __half* src =
                x + (size_t)(m_base + r) * (size_t)(2 * cols) + k0 + j * 8;
            unsigned short* o = reinterpret_cast<unsigned short*>(&out);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gf = __half2float(src[e]);
                const float uf = __half2float(src[cols + e]);
                o[e] = __half_as_ushort(
                    __float2half((gf / (1.0f + expf(-gf))) * uf));
            }
        }
        pa[c] = out;
    }
}

// ---------------------------------------------------------------------------
// tile body（两个入口共用）：A 行窗口 [start, stop) 按 8 行分块；
// 每 block 负责 `blockIdx.x` 的 32 个输出行。
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// **dense 专用 body（2026-12-09）**：权重**一次展开**进 smem + 满 m16
//
// 旧 `gud_body_bk1` 的两个浪费（hc up 在 prefill m=1024 时只有 29 TFLOPS）：
//   ① nibble→f16 的 `(q-zp)·s` 展开在 **每个 8 行 m 块里重做一遍**（128 次）；
//   ② ABM=8 让 m16 只用一半（`{a0,a0,a2,a2}` 把 g+8 别名回 g）⇒ mma 加倍。
// 本 body：权重展开一次（f16 落 `wsum`），m 块 16 行、A 片用满 m16。
// **算术逐位不变**：仍是 `(q − zp)·s` 一次 f16 舍入、k 升序累加、末次 f16。
// smem ≈ 26.8 KB（wsum 16.9 + as 8.4 + 表 2.0）⇒ 3 CTA/SM。
// ---------------------------------------------------------------------------
#define GUD_DBM 16
#define GUD_DSTRIDE (GUD_BK + 8)   // 264 halves：`4·row` 错开 bank

#if GUD_BK <= 256
template <int SC_BF16, int ASG>
__device__ __forceinline__ void gud_body_dense(
    const __half* __restrict__ xe,
    const unsigned char* __restrict__ we,
    const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze,
    int n, int rows, int cols, int groups,
    const __half* __restrict__ add_routed,
    const float* __restrict__ add_sg,
    int sg_stride, int sg_col,
    __half* __restrict__ ye) {
    __shared__ __half wsum[GUD_BN][GUD_DSTRIDE];
    __shared__ float s_sc[GUD_BN][GUD_GROUPS];
    __shared__ int s_zp[GUD_BN][GUD_GROUPS];
    __shared__ __half as[GUD_DBM][GUD_DSTRIDE];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GUD_BN;
    const int bn = warp * 8 + g;               // 本 lane 的权重行（局部）
    const int wn = block_n + bn;
    // 契约：rows % 32 == 0（driver 资格门保证）⇒ wn 恒 < rows
    const bool ok = wn < rows;

    // ① scale/zp 表（每行 8 组；供展开用）
    if (t4 == 0) {
#pragma unroll
        for (int q = 0; q < GUD_GROUPS; ++q) {
            if (ok) {
                const size_t si = (size_t)wn * groups + q;
                s_sc[bn][q] = gud_sc<SC_BF16>(se[si]);
                s_zp[bn][q] =
                    (int)((ze[(size_t)(wn >> 3) * groups + q] >> (4 * (wn & 7))) & 0xFu);
            } else {
                s_sc[bn][q] = 0.0f;
                s_zp[bn][q] = 0;
            }
        }
    }
    __syncthreads();

    // ② 权重一次展开：thread (warp,g,t4) 负责 row bn 的第 2t4 / 2t4+1 组
#pragma unroll
    for (int hq = 0; hq < 2; ++hq) {
        const int q = 2 * t4 + hq;
        const float s = s_sc[bn][q];
        const int zp = s_zp[bn][q];
        unsigned char raw[16];
        if (ok) {
            const unsigned char* src = we + (size_t)wn * (cols / 2) + (size_t)q * 16;
            *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(src);
        } else {
#pragma unroll
            for (int b = 0; b < 16; ++b) raw[b] = 0;
        }
        unsigned* dst = reinterpret_cast<unsigned*>(&wsum[bn][q * 32]);
#pragma unroll
        for (int b = 0; b < 16; ++b) dst[b] = gud_pair(&raw[b], s, zp);
    }
    __syncthreads();

    const int H = GUD_BK / 8;                  // 每行 32 个 uint4
    // **ldmatrix 取片**（2026-12-09）：旧版每步 6 条 smem 标量读（a0..a3,b0,b1）
    // 才喂 1 条 mma ⇒ smem issue 是主限。改成
    //   A: `ldmatrix.x4` 一次拿 4 个寄存器（tile 序 = a0..a3）
    //   B: `ldmatrix.x2.trans`（wsum 是 [n][k]，转置后就是 B 的 (k,n) 片）
    // + `mma.m16n8k16`。每步从 6 条读降到 2 条；数值逐个元素不变。
    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;   // 0..15
    const int a_kh = (lane >> 4) * 8;                      // 0 / 8
    const unsigned a_base =
        (unsigned)__cvta_generic_to_shared(&as[a_row][a_kh]);
    for (int m = 0; m < n; m += GUD_DBM) {
        const int cnt = min(GUD_DBM, n - m);
        float c[4] = {};
        uint4 pa[GUD_DBM * H / GUD_THREADS];
#pragma unroll
        for (int cc = 0; cc < GUD_DBM * H / GUD_THREADS; ++cc) {
            const int idx = tid + cc * GUD_THREADS;
            const int r = idx / H;
            const int j = idx % H;
            const bool aok = r < cnt;
            pa[cc] = aok ? *reinterpret_cast<const uint4*>(
                               xe + (size_t)(m + r) * cols + (size_t)j * 8)
                         : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();                       // 上一轮的 as 读完
#pragma unroll
        for (int cc = 0; cc < GUD_DBM * H / GUD_THREADS; ++cc) {
            const int idx = tid + cc * GUD_THREADS;
            const int r = idx / H;
            const int j = idx % H;
            *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[cc];
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < GUD_BK; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_base + (unsigned)kk * 2u));
            // B 保持标量双读（`.trans` 要求 tile 是 [k][n] 行主序，而 wsum 是 [n][k]；
            // 换成转置布局需要重排装载面，留给下一轮）。
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&wsum[bn][kk + 2 * t4]);
            const uint32_t b1 =
                *reinterpret_cast<const uint32_t*>(&wsum[bn][kk + 2 * t4 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        {
            const int col = block_n + warp * 8 + t4 * 2;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int rloc = g + rh * 8;
                if (rloc < cnt && col + 1 < rows) {
                    const int row = m + rloc;   // token（routed 的行）
                    const size_t base = (size_t)row * (size_t)rows + (size_t)col;
                    ye[base] = gud_epi<ASG>(c[2 * rh], add_routed, add_sg,
                                            sg_stride, sg_col, row, base);
                    ye[base + 1] = gud_epi<ASG>(c[2 * rh + 1], add_routed, add_sg,
                                                sg_stride, sg_col, row, base + 1);
                }
            }
        }
    }
}

#endif // GUD_BK <= 256（dense body 的 smem 随 BK 放大：BK=512 会超 48 KiB）

template <int SC_BF16, int ASG, int ASILU = 0>
__device__ __forceinline__ void gud_body(
    const __half* __restrict__ xe,
    const unsigned char* __restrict__ we,
    const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze,
    int n, int rows, int cols, int groups, int start, int stop,
    const unsigned* __restrict__ row_map,
    const float* __restrict__ src_row,
    const __half* __restrict__ add_routed,
    const float* __restrict__ add_sg,
    int sg_stride, int sg_col,
    __half* __restrict__ ye,
    int k_begin, int k_end, float* __restrict__ part) {
    __shared__ unsigned char bs[GUD_BN][GUD_WSTRIDE];
    __shared__ __half as[GUD_ABM][GUD_ASTRIDE];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GUD_BN;
    const int bn = warp * 8 + g;              // 本 lane 负责的权重行（smem 行 / 输出列）
    const int wn = block_n + bn;
    const float* src = src_row;
    const unsigned* rmap = row_map;

    for (int m = start; m < stop; m += GUD_ABM) {
        const int cnt = min(GUD_ABM, stop - m);

        float c[4] = {};

        uint4 p[GUD_WCHUNKS / GUD_THREADS], pa[GUD_ACHUNKS / GUD_THREADS];
        gud_fetch(p, we, rows, cols, block_n, k_begin, tid);
        // ASILU>0：A 是 gate_up 打包行（行跨距 2*cols）⇒ staging 现算 silu
        if (ASILU)
            gud_fetch_a_silu(pa, xe, cols, m, cnt, k_begin, tid);
        else
            gud_fetch_a(pa, xe, cols, m, cnt, k_begin, tid, src);

        for (int k0 = k_begin; k0 < k_end; k0 += GUD_BK) {
            __syncthreads();
#pragma unroll
            for (int cch = 0; cch < (GUD_WCHUNKS / GUD_THREADS); ++cch) {
                const int idx = tid + cch * GUD_THREADS;
                const int r = idx / (GUD_BK / 32);
                const int o = (idx % (GUD_BK / 32)) * 16;
                *reinterpret_cast<uint4*>(&bs[r][o]) = p[cch];
            }
#pragma unroll
            for (int cch = 0; cch < (GUD_ACHUNKS / GUD_THREADS); ++cch) {
                const int idx = tid + cch * GUD_THREADS;
                const int r = idx / (GUD_BK / 8);
                const int j = idx % (GUD_BK / 8);
                *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[cch];
            }
            __syncthreads();

            // 下一级进寄存器（延迟由本级的 32 步 mma 覆盖）
            if (k0 + GUD_BK < k_end) {
                gud_fetch(p, we, rows, cols, block_n, k0 + GUD_BK, tid);
                if (ASILU)
                    gud_fetch_a_silu(pa, xe, cols, m, cnt, k0 + GUD_BK, tid);
                else
                    gud_fetch_a(pa, xe, cols, m, cnt, k0 + GUD_BK, tid, src);
            }

            // scale/zp 进寄存器（本级 16 个 k32 组；wn 固定 ⇒ 基址固定、向量化取）
            const int q0i = k0 / 32;
            float sc[GUD_GROUPS];
            int zz[GUD_GROUPS];
            {
                const size_t si = (size_t)wn * groups + q0i;
                const size_t zi = (size_t)(wn >> 3) * groups + q0i;
                unsigned short sw[GUD_GROUPS];
#pragma unroll
                for (int q = 0; q < GUD_GROUPS; q += 8) {
                    const uint4 v = *reinterpret_cast<const uint4*>(se + si + q);
                    const unsigned short* h = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
                    for (int i = 0; i < 8; ++i) sw[q + i] = h[i];
                }
#pragma unroll
                for (int q = 0; q < GUD_GROUPS; q += 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(ze + zi + q);
                    const unsigned* u = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        zz[q + i] = (int)(u[i] >> (4 * (wn & 7))) & 0xF;
                    }
                }
#pragma unroll
                for (int q = 0; q < GUD_GROUPS; ++q) sc[q] = gud_sc<SC_BF16>(sw[q]);
            }

            // 32 步 mma（全展开：qg 是编译期常量 ⇒ scale 常驻寄存器）
#pragma unroll
            for (int kk = 0; kk < GUD_BK; kk += 16) {
                const int qg = kk >> 5;
                const unsigned char* p0 = &bs[bn][kk / 2 + t4];
                const uint32_t b0 = gud_pair(p0, sc[qg], zz[qg]);
                const uint32_t b1 = gud_pair(p0 + 4, sc[qg], zz[qg]);
                // A：8 行别名 ⇒ 高 8 行 = 同一批值的复算（结果丢弃）
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
            }
        }

        // ── epilogue：C 的 fragment 布局 = (token g, 输出列 2t4 / 2t4+1)；token g+8 那半丢弃
        {
            const int col = block_n + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                const int row = m + g;                  // token（routed 的行）
                const size_t dst = rmap ? (size_t)rmap[row] : (size_t)row;
                const size_t base = dst * (size_t)rows + (size_t)col;
                const size_t ridx = (size_t)row * (size_t)rows + (size_t)col;
                if (part) {
                    part[ridx] = c[0];
                    part[ridx + 1] = c[1];
                } else {
                    ye[base] = gud_epi<ASG>(c[0], add_routed, add_sg,
                                            sg_stride, sg_col, row, ridx);
                    ye[base + 1] = gud_epi<ASG>(c[1], add_routed, add_sg,
                                                sg_stride, sg_col, row, ridx + 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// **单级 k 专用 body**（`cols == GUD_BK`；2026-12-08 补）：
// 原 `gud_body` 把「权重 smem 填 + scale/zp 读」放在 **m tile 之内** —— 对
// decode（T≤8，一个 tile）无所谓，但 **prefill**（m = chunk 256 ⇒ 32 个 tile）
// 会把同一块 B 与同一批 scale/zp **重读 32 遍**（实测每发 4.5 → 150 µs）。
// 单级 k 时权重与 scale/zp 与 m **无关** ⇒ 全部提到 m 循环外，循环内只剩
// A 的填充与 16 步 mma。算术顺序与 `gud_body` **逐个输出元素完全一致**
// （k 升序、同一 mma 序列、epilogue 同式）⇒ 门 = `dense_g32_bench` 逐位对拍。
// ---------------------------------------------------------------------------
template <int SC_BF16>
__device__ __forceinline__ void gud_body_bk1(
    const __half* __restrict__ xe,
    const unsigned char* __restrict__ we,
    const unsigned short* __restrict__ se,
    const unsigned* __restrict__ ze,
    int n, int rows, int cols, int groups,
    __half* __restrict__ ye) {
    __shared__ unsigned char bs[GUD_BN][GUD_WSTRIDE];
    __shared__ __half as[GUD_ABM][GUD_ASTRIDE];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * GUD_BN;
    const int bn = warp * 8 + g;
    const int wn = block_n + bn;

    // ① 权重一级 → smem（整次核只做这一次）
    {
        uint4 p[GUD_WCHUNKS / GUD_THREADS];
        gud_fetch(p, we, rows, cols, block_n, 0, tid);
#pragma unroll
        for (int cch = 0; cch < (GUD_WCHUNKS / GUD_THREADS); ++cch) {
            const int idx = tid + cch * GUD_THREADS;
            const int r = idx / (GUD_BK / 32);
            const int o = (idx % (GUD_BK / 32)) * 16;
            *reinterpret_cast<uint4*>(&bs[r][o]) = p[cch];
        }
    }
    // ② scale/zp 一级 → 寄存器（同样只读一次）
    float sc[GUD_GROUPS];
    int zz[GUD_GROUPS];
    {
        const size_t si = (size_t)wn * groups;
        const size_t zi = (size_t)(wn >> 3) * groups;
        unsigned short sw[GUD_GROUPS];
#pragma unroll
        for (int q = 0; q < GUD_GROUPS; q += 8) {
            const uint4 v = *reinterpret_cast<const uint4*>(se + si + q);
            const unsigned short* h = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
            for (int i = 0; i < 8; ++i) sw[q + i] = h[i];
        }
#pragma unroll
        for (int q = 0; q < GUD_GROUPS; q += 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(ze + zi + q);
            const unsigned* u = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                zz[q + i] = (int)(u[i] >> (4 * (wn & 7))) & 0xF;
            }
        }
#pragma unroll
        for (int q = 0; q < GUD_GROUPS; ++q) sc[q] = gud_sc<SC_BF16>(sw[q]);
    }
    __syncthreads();

    for (int m = 0; m < n; m += GUD_ABM) {
        const int cnt = min(GUD_ABM, n - m);
        float c[4] = {};
        uint4 pa[GUD_ACHUNKS / GUD_THREADS];
        gud_fetch_a(pa, xe, cols, m, cnt, 0, tid, nullptr);
        __syncthreads();  // 上一轮 as 读完
#pragma unroll
        for (int cch = 0; cch < (GUD_ACHUNKS / GUD_THREADS); ++cch) {
            const int idx = tid + cch * GUD_THREADS;
            const int r = idx / (GUD_BK / 8);
            const int j = idx % (GUD_BK / 8);
            *reinterpret_cast<uint4*>(&as[r][j * 8]) = pa[cch];
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < GUD_BK; kk += 16) {
            const int qg = kk >> 5;
            const unsigned char* p0 = &bs[bn][kk / 2 + t4];
            const uint32_t b0 = gud_pair(p0, sc[qg], zz[qg]);
            const uint32_t b1 = gud_pair(p0 + 4, sc[qg], zz[qg]);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&as[g][kk + 2 * t4 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
        }
        {
            const int col = block_n + warp * 8 + t4 * 2;
            if (g < cnt && col + 1 < rows) {
                const int row = m + g;
                ye[row * rows + col] = __float2half(c[0]);
                ye[row * rows + col + 1] = __float2half(c[1]);
            }
        }
    }
}

// ① MoE grouped（生产 down 投影；scale = bf16）
#if GUD_MINBLOCKS > 0
extern "C" __global__ void __launch_bounds__(GUD_THREADS, GUD_MINBLOCKS)
owl_moe_expert_gemm_w4a16_v2_f16(
#else
extern "C" __global__ void __launch_bounds__(GUD_THREADS) owl_moe_expert_gemm_w4a16_v2_f16(
#endif

    const __half* __restrict__ xe,
    const float* __restrict__ off,
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map,
    const float* __restrict__ src_row,
    __half* __restrict__ ye,
    const int scatter_mode, const int gsrc) {
    const bool scatter = (scatter_mode == 1);
    const bool use_ids = (scatter_mode == 2);
    // ids 作业表（scatter_mode=2：grid.y=n，ids 走 src_row 通道；down 的 src_row 本就不用）
    const int ex = use_ids ? (int)src_row[blockIdx.y] : (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;

    gud_body<0, 0>(xe, we, se, ze, n, rows, cols, groups, start, stop,
                   (scatter && row_map) ? row_map : nullptr,
                   (gsrc && src_row) ? src_row : nullptr,
                   nullptr, nullptr, 0, 0, ye, 0, cols, nullptr);
}

#if GUD_COMPACT == 2
// **ids 作业表档（台子验证用入口）**：grid.y = entries，ex 直接读 router ids。
// 与生产入口同一 body/算术；差别只在 ex 的来源（O(1)，不做 O(E) 扫描）。
extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_moe_expert_gemm_w4a16_v2_ids_f16(
    const __half* __restrict__ xe,
    const float* __restrict__ off,
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map,
    const float* __restrict__ src_row,
    const float* __restrict__ expert_ids,
    __half* __restrict__ ye,
    const int scatter, const int gsrc) {
    const int ex = (int)expert_ids[blockIdx.y];
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    gud_body<0, 0>(xe, we, se, ze, n, rows, cols, groups, start, stop,
                   (scatter && row_map) ? row_map : nullptr,
                   (gsrc && src_row) ? src_row : nullptr,
                   nullptr, nullptr, 0, 0, ye);
}
#endif

// ② dense 单矩阵（`hc up` 等装载期留了 g32 bank 的小矩阵；scale = **f16**）
//    A 行 = 调用形状的 token 数（decode 5 / prefill chunk），按 8 行分块循环。
// ⚠️ `w` 的线 dtype 是 **U32**（装载面的 nibble bank 与 marlin 臂共用同一源键
// `{base}.packed_raw`，槽声明 = U32 `[rows, cols/8]`）；核内按字节看。
#if GUD_BK <= 256
extern "C" __global__ void __launch_bounds__(GUD_THREADS) owl_dense_gemm_w4a16_g32_f16(
    const __half* __restrict__ xe,
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups,
    __half* __restrict__ ye) {
    if (n <= 0) return;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
    // `cols == BK`（生产 hc up: k=256）走**单级 k 专用 body**（权重只装一次；
    // prefill 的 m=chunk 不再重读 B）。其余形状仍走通用 body（行为不变）。
    if (cols == GUD_BK) {
        gud_body_dense<1, 0>(xe, wb, s, zp, n, rows, cols, groups,
                             nullptr, nullptr, 0, 0, ye);
    } else {
        gud_body<1, 0>(xe, wb, s, zp, n, rows, cols, groups, 0, n, nullptr, nullptr,
                       nullptr, nullptr, 0, 0, ye, 0, cols, nullptr);
    }
}

// ③ dense 单矩阵 **+ add_shared_gated epilogue**（F2b，2026-12-10；MoE shared-down）
//    与 ② 同 tile body、同算术；只把写回点的 `__float2half(acc)` 换成
//    `gud_epi<1>`（= dense_gemm → cast_16 → add_shared_gated 旧链的逐位复现）。
//    `routed` = [n, rows]、`sg` = [n, sg_stride] 的 `sg_col` 列（路线合流档）。
extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_dense_gemm_w4a16_g32_add_shared_f16(
    const __half* __restrict__ xe,
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups,
    const __half* __restrict__ routed,
    const float* __restrict__ sg,
    const int sg_stride, const int sg_col,
    __half* __restrict__ ye) {
    if (n <= 0) return;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
    if (cols == GUD_BK) {
        gud_body_dense<1, 1>(xe, wb, s, zp, n, rows, cols, groups,
                             routed, sg, sg_stride, sg_col, ye);
    } else {
        gud_body<1, 1>(xe, wb, s, zp, n, rows, cols, groups, 0, n, nullptr, nullptr,
                       routed, sg, sg_stride, sg_col, ye, 0, cols, nullptr);
    }
}

// ③b 同 ③ 的 **routed-first 参数序**（仅图求值顺序需要：MoE shared-down
//     在 K64 CPU-bridge 重叠档里要让 routed 分支先求值(内含 hit→shared
//     gate_up→CPU wait)，再读已 memo 的 h 做 down+add；核体/算术与 ③ 同一份）。
extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_dense_gemm_w4a16_g32_add_shared_rev_f16(
    const __half* __restrict__ routed,
    const __half* __restrict__ xe,
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups,
    const float* __restrict__ sg,
    const int sg_stride, const int sg_col,
    __half* __restrict__ ye) {
    if (n <= 0) return;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
    if (cols == GUD_BK) {
        gud_body_dense<1, 1>(xe, wb, s, zp, n, rows, cols, groups,
                             routed, sg, sg_stride, sg_col, ye);
    } else {
        gud_body<1, 1>(xe, wb, s, zp, n, rows, cols, groups, 0, n, nullptr, nullptr,
                       routed, sg, sg_stride, sg_col, ye, 0, cols, nullptr);
    }
}

// ④ dense 单矩阵 **+ add_shared epilogue + A 现算 silu**（2026-12-15）：
//    A 来自 shared gate_up 的**打包输出** [n, 2*cols]（gate 半区在前、up 半区在后），
//    staging 里现算 `f16(silu(g)*u)` ⇒ 整条链少一发 `owl_silu_and_mul_merged_f16`
//    （每层 −1 节点）与一次 [n,cols] 往返。数值与「silu_and_mul_merged → add_shared」
//    **逐位同**（同一 expf、同一单次 f16 舍入点）。
//    只走通用 body（不挑 `cols == GUD_BK` 的单级快路）—— 形状不同但语义与算术不变。
extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_dense_gemm_w4a16_g32_add_shared_silu_f16(
    const __half* __restrict__ xe,
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups,
    const __half* __restrict__ routed,
    const float* __restrict__ sg,
    const int sg_stride, const int sg_col,
    __half* __restrict__ ye) {
    if (n <= 0) return;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
    gud_body<1, 1, 1>(xe, wb, s, zp, n, rows, cols, groups, 0, n, nullptr, nullptr,
                      routed, sg, sg_stride, sg_col, ye, 0, cols, nullptr);
}

// ---------------------------------------------------------------------------
// **split-K dense g32 GEMM + f32 部分和归约**（2026-12-11，小形状 Marlin 替代）
//
// 病：hc down 256×8192 在 dense g32 GEMM 只有 8 个 CTA（rows/32），
// m=5 实测 23.9µs；Marlin 9.87µs。K 向切 ksplit 份后 CTA 数 ×8，
// 每份权重只读 1/8，部分和落 f32 workspace，再由 reduce 核按 split 升序
// 求和写回 f16（HC down 可挂 scale·silu）。
//
// partial 布局 = [ksplit][n][rows] f32；reduce 输入同布局。
// 前提：cols % (ksplit * GUD_BK) == 0（hc 8192/8=1024、gate 2048/4=512）。
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gud_silu_f(float t) {
    return t / (1.0f + __expf(-t));
}

extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_dense_gemm_w4a16_g32_ksplit_f16(
    const __half* __restrict__ xe,
    const unsigned int* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const int n, const int rows, const int cols, const int groups,
    const int ksplit, float* __restrict__ part) {
    if (n <= 0 || ksplit <= 0) return;
    const int kseg = cols / ksplit;
    const int k0 = (int)blockIdx.y * kseg;
    const int k1 = k0 + kseg;
    float* pb = part + (size_t)blockIdx.y * (size_t)n * (size_t)rows;
    const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
    gud_body<1, 0>(xe, wb, s, zp, n, rows, cols, groups, 0, n,
                   nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr,
                   k0, k1, pb);
}

extern "C" __global__ void __launch_bounds__(256)
owl_dense_gemm_w4a16_g32_ksplit_reduce_f16(
    const float* __restrict__ part, const int n, const int rows,
    const int ksplit, const int mode, const float escale,
    __half* __restrict__ y) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int total = n * rows;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int q = 0; q < ksplit; ++q)
        sum += part[(size_t)q * (size_t)total + (size_t)idx];
    if (mode == 1) {
        // 与旧链三次 f16 舍入一致：GEMV 落 f16 → scale → silu
        const __half h0 = __float2half(sum);
        const float t = __half2float(__float2half(__half2float(h0) * escale));
        y[idx] = __float2half(gud_silu_f(t));
    } else {
        y[idx] = __float2half(sum);
    }
}

#endif // GUD_BK <= 256：dense 入口（缺 BK=512 档；down 走本文件 MoE 入口，dense 恒 256）
