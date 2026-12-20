// ============================================================================
// owl 基础算子族 —— **FP8(e4m3) 块缩放 W8A16 GEMM**（sm86，2026-12-04）
//
// 语义（Qwen4 官方 checkpoint 的 expert 权重形态）:
//
//   y[t, r] = Σ_k  e4m3(w[r,k]) · s[r/128, k/128] · x[t,k]
//
//   - `w  [rows, cols] U8`：e4m3 位模式（**不是** int8 数值）；
//   - `s  [ceil(rows/128), ceil(cols/128)] f32`：`weight_scale_inv`
//     （block-FP8 的块缩放，128×128 一格）；
//   - `x  [tokens, cols] T`（f16/bf16），`y [tokens, rows] T`。
//
// ## 为什么按块缩放而不是 per-row
// Qwen4 的 expert 权重是 **block-FP8**（128×128 一格 scale，`qwen4_fp8`）。
// 现有 `gemm_i8w_a16_tc*` 只有 per-row 的 `sw[rows]`，把 128 列共享的 scale
// 摊成每行一个会静默改语义。本核的 `s` 直接吃 block 网格，**不做任何近似**。
//
// ## 缩放装在哪一步（本版选 B 侧寄存器）
// BK=64 整除 128 ⇒ 一个 k-tile 只落在一个 k-block 里；BN=128 ⇒ 一个 CTA
// 只落在一个 r-block 里 ⇒ **整个 B tile 共享一个标量 scale**。
// 于是反量化 = `e4m3 → half` 后乘该标量，在 MMA fragment 组装处完成
// （每 k16 步 4 个 pair、每个 pair 一次 `__hmul2`），A/B shared 仍是 1 B/元素，
// 静态 shared ≈ 38 KB（与 int8 版同量级）。
//
// ## e4m3 → half 的位精确转换
// sm86 **没有** `cvt.rn.f16.e4m3x2`（sm89 起才有），所以手写位运算：
//   normal:   half = sign | ((e+8)<<10) | (m<<7)        （bias 7→15）
//   subnormal(e==0, m≠0): m×2^-9 在半精度里全是规格数 ⇒ 逐位可算
//   NaN(0x7F/0xFF): 输出 half NaN（**不静默变成 480**）
// 权重里的 NaN 会经 `Law::OutputFinite` 在门里响亮暴露。
//
// ## Tile
//   BM=64（4×m16）/ BN=128（8 warp × 2 个 n8 段）/ BK=64 + 双缓冲 cp.async。
//   grid = (ceil(rows/128), ceil(tokens/64))。
//   与 `gemm_i8w_a16_tc_mt` 同分块 ⇒ 同一套 M/N 边界结论可直接复用。
//
// 约束：`cols % 128 == 0`（否则一个 k-tile 会跨 scale 块）、`tokens >= 1`。
//
// **两种字节编码并存（2026-12-20）**：
//   - 专家 bank（`moe_expert_*` / 标准 `mt_*` 入口）：检查点原生 E4M3FN，
//     `owl_f8mt_hbits` 含 subnormal/NaN；
//   - dense block-FP8（`Fp8BlockPack` 装载期量化 → `_lin_*` / `smallm_*`）：
//     线性正规码 `value=(1+m/8)*2^(e-7)`（无 subnormal/NaN，0x7F=480，
//     全零块 scale=0），两字节一次 `prmt+移位+加` 无分支转换。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#define OWL_F8MT_BM 64
#define OWL_F8MT_BK 64
#define OWL_F8MT_A_STRIDE (OWL_F8MT_BK + 8)
#define OWL_F8MT_B_STRIDE (OWL_F8MT_BK + 16)
#define OWL_F8MT_BN 128
#define OWL_F8MT_M_TILES 4
#define OWL_F8MT_SCALE_BLOCK 128

// ── e4m3 → half 位模式（见头注）───────────────────────────────────────────
__device__ __forceinline__ unsigned int owl_f8mt_hbits(unsigned int b) {
    const unsigned int sb = (b & 0x80u) << 8;      // 符号 → half bit15
    const unsigned int e = (b >> 3) & 0xFu;
    const unsigned int m = b & 0x7u;
    if (e != 0u) {
        if (e == 15u && m == 7u) return sb | 0x7E00u;  // e4m3 NaN → half NaN
        return sb | ((e + 8u) << 10) | (m << 7);       // bias 7 → 15
    }
    if (m == 0u) return sb;                            // ±0
    // subnormal: m × 2^-9 = 1.f × 2^(k-9)，k = floor(log2 m) ∈ 0..2
    const unsigned int k = 31u - __clz(m);
    return sb | ((6u + k) << 10) | (((m << (3u - k)) & 0x7u) << 7);
}

__device__ __forceinline__ unsigned int owl_f8mt_pack2(unsigned int lo, unsigned int hi) {
    return owl_f8mt_hbits(lo) | (owl_f8mt_hbits(hi) << 16);
}

// Linear-normal dense FP8 pair conversion: e4m3-shaped byte -> half via
//   low7 = e<<3|m,  value = (1+m/8)*2^(e-7)
// i.e. half bits = (low7<<7) + 0x2000, sign at bit15.  Two bytes packed in
// one 32-bit op (no LUT, no branch; matches transform::encode_fp8_linear).
__device__ __forceinline__ unsigned int owl_f8sm_pair_fast(unsigned int w) {
    const unsigned int u = __byte_perm(w, 0u, 0x4140u);
    const unsigned int low = u & 0x007F007Fu;
    const unsigned int sgn = (u & 0x00800080u) << 8;
    return sgn | ((low << 7) + 0x20002000u);
}

template <typename T, bool BF16>
__device__ __forceinline__ unsigned int owl_f8mt_pair_lin(
    const unsigned char* p, float ws, __half2 ws2) {
    const unsigned short w = *reinterpret_cast<const unsigned short*>(p);
    const unsigned int bits = owl_f8sm_pair_fast((unsigned int)w);
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    if constexpr (BF16) {
        const float2 f = __half22float2(v);
        const __nv_bfloat162 o = __floats2bfloat162_rn(f.x * ws, f.y * ws);
        return *reinterpret_cast<const unsigned int*>(&o);
    } else {
        const __half2 o = __hmul2(v, ws2);
        return *reinterpret_cast<const unsigned int*>(&o);
    }
}

template <typename T> __device__ __forceinline__ T owl_f8mt_from_f(float x);
template <> __device__ __forceinline__ __half owl_f8mt_from_f<__half>(float x) {
    return __float2half(x);
}
template <> __device__ __forceinline__ __nv_bfloat16 owl_f8mt_from_f<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

// 两个 e4m3 字节 → 一个 T 的 half2/bf162，**已乘块缩放**。
template <typename T, bool BF16>
__device__ __forceinline__ unsigned int owl_f8mt_pair(
    const unsigned char* p, float ws, __half2 ws2) {
    const unsigned int bits = owl_f8mt_pack2(p[0], p[1]);
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    if constexpr (BF16) {
        const float2 f = __half22float2(v);
        const __nv_bfloat162 o = __floats2bfloat162_rn(f.x * ws, f.y * ws);
        return *reinterpret_cast<const unsigned int*>(&o);
    } else {
        const __half2 o = __hmul2(v, ws2);
        return *reinterpret_cast<const unsigned int*>(&o);
    }
}

// ── cp.async 16B（valid=false 时 src-size=0 ⇒ 零填充，不读全局）───────────
__device__ __forceinline__ void owl_f8mt_cp_async_16(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz));
#else
    uint4 v = {0, 0, 0, 0};
    if (valid) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void owl_f8mt_cp_async_16_ca(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz));
#else
    uint4 v = {0, 0, 0, 0};
    if (valid) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void owl_f8mt_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void owl_f8mt_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

template <typename T>
__device__ __forceinline__ void owl_f8mt_load_tile(
    T (*as)[OWL_F8MT_A_STRIDE],
    unsigned char (*bs)[OWL_F8MT_B_STRIDE],
    const unsigned char* __restrict__ w,
    const T* __restrict__ x,
    int rows, int cols, int m_base, int m_count, int block_n, int k0, int kt,
    int tid, int nthreads) {
    // A：BM 行 × (BK/8) 个 16B 块
    //
    // **m_count 不是 m_base + count**：grouped 入口的 m_base 是全局 dispatch
    // 行号（可以 > BM），有效行数单独给。旧签名把 `m_count` 当 `tokens` 用，
    // 在 m_base > 0 时把所有行判成越界（moe_expert_gemm 的 r>=5 全零）。
    for (int idx = tid; idx < OWL_F8MT_BM * (OWL_F8MT_BK / 8); idx += nthreads) {
        const int r = idx / (OWL_F8MT_BK / 8);
        const int j = idx % (OWL_F8MT_BK / 8);
        const bool ok = r < m_count && (j * 8 + 7) < kt;
        const T* src = ok ? x + (size_t)(m_base + r) * cols + k0 + j * 8 : x;
        owl_f8mt_cp_async_16(&as[r][j * 8], src, ok);
    }
    // B：BN 行权重 × (BK/16) 个 16B 块（e4m3 = 1 B/元素）
    for (int idx = tid; idx < OWL_F8MT_BN * (OWL_F8MT_BK / 16); idx += nthreads) {
        const int r = idx / (OWL_F8MT_BK / 16);
        const int j = idx % (OWL_F8MT_BK / 16);
        const int n = block_n + r;
        const bool ok = n < rows && (j * 16 + 15) < kt;
        const unsigned char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
        owl_f8mt_cp_async_16(&bs[r][j * 16], src, ok);
    }
    owl_f8mt_cp_commit();
}

template <typename T, bool BF16, bool LIN = false>
__device__ __forceinline__ void owl_f8w_tile_body(
    const unsigned char* __restrict__ w,   // [rows, cols]（已按 expert 偏移）
    const float* __restrict__ s,           // [rows/128, nkb]（已按 expert 偏移）
    const T* __restrict__ x,               // [n, cols]
    int rows, int cols, int nkb,
    int m_base,                            // 本 tile 的第一行 token（**全局**行号）
    int m_count,                           // 本 tile 的有效行数（<= BM）
    int block_n,                           // 本 CTA 的权重行起点（expert 内局部位）
    T* __restrict__ y) {                   // [n, rows]
    // A 与 out 共用同一块 shared（前向用完 A 才写 out）。
    __shared__ union {
        T a[2][OWL_F8MT_BM][OWL_F8MT_A_STRIDE];
        T o[OWL_F8MT_BM][OWL_F8MT_BN];
    } sc;
    __shared__ unsigned char bs[2][OWL_F8MT_BN][OWL_F8MT_B_STRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int warp_off_n = warp * 16;

    float c[OWL_F8MT_M_TILES][2][4] = {};

    int kt0 = cols;
    if (kt0 > OWL_F8MT_BK) kt0 = OWL_F8MT_BK;
    owl_f8mt_load_tile<T>(sc.a[0], bs[0], w, x, rows, cols, m_base, m_count, block_n, 0,
                          kt0, tid, (int)blockDim.x);

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_F8MT_BK) {
        int kt = cols - k0;
        if (kt > OWL_F8MT_BK) kt = OWL_F8MT_BK;

        // 块缩放：本 tile 的 (r-block, k-block) 唯一 ⇒ 整个 B tile 一个标量。
        const size_t srow =
            (size_t)(block_n / OWL_F8MT_SCALE_BLOCK) * (size_t)nkb +
            (size_t)(k0 / OWL_F8MT_SCALE_BLOCK);
        const float ws = s[srow];

        owl_f8mt_cp_wait();
        __syncthreads();

        const int next = k0 + OWL_F8MT_BK;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_F8MT_BK) nkt = OWL_F8MT_BK;
            owl_f8mt_load_tile<T>(sc.a[stage ^ 1], bs[stage ^ 1], w, x, rows, cols, m_base,
                                  m_count, block_n, next, nkt, tid, (int)blockDim.x);
        }

        const __half2 ws2 = __float2half2_rn(ws);
        for (int kk = 0; kk < kt; kk += 16) {
            // B fragment 与 M tile 无关 ⇒ 每 k16 步解包一次，4 个 M tile 共用。
            const int bn0 = warp_off_n + g;
            const int bn1 = bn0 + 8;
            const unsigned char* p0 = &bs[stage][bn0][kk + 2 * t4];
            const unsigned char* p1 = &bs[stage][bn1][kk + 2 * t4];
            const uint32_t b00 = LIN ? owl_f8mt_pair_lin<T, BF16>(p0, ws, ws2) : owl_f8mt_pair<T, BF16>(p0, ws, ws2);
            const uint32_t b01 = LIN ? owl_f8mt_pair_lin<T, BF16>(p0 + 8, ws, ws2) : owl_f8mt_pair<T, BF16>(p0 + 8, ws, ws2);
            const uint32_t b10 = LIN ? owl_f8mt_pair_lin<T, BF16>(p1, ws, ws2) : owl_f8mt_pair<T, BF16>(p1, ws, ws2);
            const uint32_t b11 = LIN ? owl_f8mt_pair_lin<T, BF16>(p1 + 8, ws, ws2) : owl_f8mt_pair<T, BF16>(p1 + 8, ws, ws2);
#pragma unroll
            for (int mt = 0; mt < OWL_F8MT_M_TILES; ++mt) {
                if (mt * 16 >= m_count) continue;  // 整块 A 行都在 token 外
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(
                    &sc.a[stage][mt * 16 + g][kk + 2 * t4]);
                a[1] = *reinterpret_cast<const uint32_t*>(
                    &sc.a[stage][mt * 16 + g + 8][kk + 2 * t4]);
                a[2] = *reinterpret_cast<const uint32_t*>(
                    &sc.a[stage][mt * 16 + g][kk + 2 * t4 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(
                    &sc.a[stage][mt * 16 + g + 8][kk + 2 * t4 + 8]);
                if constexpr (BF16) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mt][0][0]), "+f"(c[mt][0][1]), "+f"(c[mt][0][2]),
                          "+f"(c[mt][0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00),
                          "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mt][1][0]), "+f"(c[mt][1][1]), "+f"(c[mt][1][2]),
                          "+f"(c[mt][1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10),
                          "r"(b11));
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mt][0][0]), "+f"(c[mt][0][1]), "+f"(c[mt][0][2]),
                          "+f"(c[mt][0][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00),
                          "r"(b01));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[mt][1][0]), "+f"(c[mt][1][1]), "+f"(c[mt][1][2]),
                          "+f"(c[mt][1][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10),
                          "r"(b11));
                }
            }
        }
        stage ^= 1;
    }

    // **栅栏是必须的**：`sc.o` 与 `sc.a` 是同一块 shared（union），尾码一开写
    // 就会覆盖 A —— 先收齐所有 warp 的 MMA 读，否则是数据竞争（实测 64/32
    // 分块对拍出现 1 元素 1 ULP 漂移）。缩放已在 B 侧乘过 ⇒ 尾码无 per-row sw。
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < OWL_F8MT_M_TILES; ++mt) {
        const int t0 = mt * 16 + g;
        const int t1 = t0 + 8;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const int col = warp_off_n + seg * 8 + t4 * 2;
            if (t0 < m_count) {
                sc.o[mt * 16 + g][col] = owl_f8mt_from_f<T>(c[mt][seg][0]);
                sc.o[mt * 16 + g][col + 1] = owl_f8mt_from_f<T>(c[mt][seg][1]);
            }
            if (t1 < m_count) {
                sc.o[mt * 16 + g + 8][col] = owl_f8mt_from_f<T>(c[mt][seg][2]);
                sc.o[mt * 16 + g + 8][col + 1] = owl_f8mt_from_f<T>(c[mt][seg][3]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_F8MT_BM * OWL_F8MT_BN; idx += (int)blockDim.x) {
        const int t = idx / OWL_F8MT_BN;
        const int col = idx % OWL_F8MT_BN;
        const int m = m_base + t;
        const int n = block_n + col;
        if (t < m_count && n < rows) {
            y[(size_t)m * rows + n] = sc.o[t][col];
        }
    }
    // 同一块 shared 会被下一次 tile 复用（MoE 的 m 循环）⇒ 走前先收齐。
    __syncthreads();
}


// ============================================================================
// **FP8 小块缩放 W8A16 小 m（1..=8）张量核 GEMM**（2026-12-20 线性正规编码）
// m16n8k16 f16 MMA；M=16 行只用到 tokens≤8 行；BN 行、BK=64、K GROUPS 组切分；
// 权重按 `encode_fp8_linear` 的线性正规码存储，转换 = 无 LUT/无分支的位运算。
// 约束：cols%256==0（GROUPS=4 整除 nchunks）、tokens 1..=8。
// ============================================================================
#define OWL_F8SM_BK 64
#define OWL_F8SM_ASTRIDE (OWL_F8SM_BK + 8)
#define OWL_F8SM_BSTRIDE (OWL_F8SM_BK + 16)

template <int BN, int GROUPS>
__device__ __forceinline__ void owl_f8sm_body(
    const unsigned char* __restrict__ w,
    const float* __restrict__ s,
    const __half* __restrict__ x,
    const int rows, const int cols, const int tokens, const int nkb,
    __half* __restrict__ y) {
    constexpr int WPG = BN / 8;
    constexpr int GTHREADS = WPG * 32;
    constexpr int BK = OWL_F8SM_BK;
    constexpr int ASTR = OWL_F8SM_ASTRIDE;
    constexpr int BSTR = OWL_F8SM_BSTRIDE;
    __shared__ unsigned char bs[GROUPS][2][BN][BSTR];
    __shared__ __half as[GROUPS][2][8][ASTR];
    __shared__ float red[GROUPS][WPG * 64];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = warp / WPG;
    const int lw = warp % WPG;
    const int ltid = tid - grp * GTHREADS;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * BN;
    const int nchunks = cols / BK;
    const int cpg = nchunks / GROUPS;
    const int c_base = grp * cpg;
    auto load = [&](int stage, int k0) {
        const int bchunks = BN * (BK / 16);
        for (int idx = ltid; idx < bchunks; idx += GTHREADS) {
            const int r = idx / (BK / 16);
            const int j = idx % (BK / 16);
            const int n = block_n + r;
            const bool ok = n < rows;
            const unsigned char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
            owl_f8mt_cp_async_16(&bs[grp][stage][r][j * 16], src, ok);
        }
        const int achunks = tokens * (BK / 8);
        for (int idx = ltid; idx < achunks; idx += GTHREADS) {
            const int t = idx / (BK / 8);
            const int j = idx % (BK / 8);
            owl_f8mt_cp_async_16_ca(&as[grp][stage][t][j * 8],
                                    x + (size_t)t * cols + k0 + j * 8, true);
        }
        owl_f8mt_cp_commit();
    };
    load(0, c_base * BK);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    int stage = 0;
    for (int j = 0; j < cpg; ++j) {
        owl_f8mt_cp_wait();
        asm volatile("bar.sync %0, %1;" :: "r"(grp + 1), "r"(GTHREADS));
        if (j + 1 < cpg) load(stage ^ 1, (c_base + j + 1) * BK);
        const int k0 = (c_base + j) * BK;
        const float ws = s[(size_t)(block_n / OWL_F8MT_SCALE_BLOCK) * (size_t)nkb +
                           (size_t)(k0 / OWL_F8MT_SCALE_BLOCK)];
        const __half2 ws2 = __float2half2_rn(ws);
        for (int kk = 0; kk < BK; kk += 16) {
            const unsigned char* p0 = &bs[grp][stage][lw * 8 + g][kk + 2 * t4];
            const unsigned short w0 = *reinterpret_cast<const unsigned short*>(p0);
            const unsigned short w1 = *reinterpret_cast<const unsigned short*>(p0 + 8);
            uint32_t bits0 = owl_f8sm_pair_fast((unsigned int)w0);
            uint32_t bits1 = owl_f8sm_pair_fast((unsigned int)w1);
            __half2 hv0 = *reinterpret_cast<__half2*>(&bits0);
            __half2 hv1 = *reinterpret_cast<__half2*>(&bits1);
            __half2 sb0 = __hmul2(hv0, ws2);
            __half2 sb1 = __hmul2(hv1, ws2);
            const uint32_t b0 = *reinterpret_cast<uint32_t*>(&sb0);
            const uint32_t b1 = *reinterpret_cast<uint32_t*>(&sb1);
            uint32_t a0 = 0, a2 = 0;
            if (g < tokens) {
                a0 = *reinterpret_cast<const uint32_t*>(&as[grp][stage][g][kk + 2 * t4]);
                a2 = *reinterpret_cast<const uint32_t*>(&as[grp][stage][g][kk + 2 * t4 + 8]);
            }
            const uint32_t a1 = 0, a3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        stage ^= 1;
    }
    red[grp][lw * 64 + lane * 2] = c0;
    red[grp][lw * 64 + lane * 2 + 1] = c1;
    __syncthreads();
    if (grp == 0) {
        const int row0 = block_n + lw * 8 + 2 * t4;
        if (g < tokens) {
            float v0 = red[0][lw * 64 + lane * 2];
            float v1 = red[0][lw * 64 + lane * 2 + 1];
#pragma unroll
            for (int q = 1; q < GROUPS; ++q) {
                v0 += red[q][lw * 64 + lane * 2];
                v1 += red[q][lw * 64 + lane * 2 + 1];
            }
            if (row0 < rows) y[(size_t)g * rows + row0] = __float2half(v0);
            if (row0 + 1 < rows) y[(size_t)g * rows + row0 + 1] = __float2half(v1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 2)
owl_gemm_f8w_a16_tc_smallm_f16(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    owl_f8sm_body<32, 4>(w, s, x, rows, cols, tokens, nkb, y);
}

extern "C" __global__ void __launch_bounds__(128, 6)
owl_gemm_f8w_a16_tc_smallm_f16_b8(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    owl_f8sm_body<8, 4>(w, s, x, rows, cols, tokens, nkb, y);
}

// dynamic-shared variant: GROUPS=8 (BN=32, 1024 threads, 67584 B) for mid rows.
template <int BN, int GROUPS>
__device__ __forceinline__ void owl_f8sm_dyn_body(
    unsigned char* __restrict__ dynmem,
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    constexpr int WPG = BN / 8;
    constexpr int GTHREADS = WPG * 32;
    constexpr int BK = OWL_F8SM_BK;
    constexpr int ASTR = OWL_F8SM_ASTRIDE;
    constexpr int BSTR = OWL_F8SM_BSTRIDE;
    constexpr int BS_SZ = GROUPS * 2 * BN * BSTR;
    constexpr int AS_SZ = GROUPS * 2 * 8 * ASTR * 2;
    unsigned char* bs = dynmem;
    __half* as = reinterpret_cast<__half*>(dynmem + BS_SZ);
    float* red = reinterpret_cast<float*>(dynmem + BS_SZ + AS_SZ);
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int grp = warp / WPG;
    const int lw = warp % WPG;
    const int ltid = tid - grp * GTHREADS;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * BN;
    const int nchunks = cols / BK;
    const int cpg = nchunks / GROUPS;
    const int c_base = grp * cpg;
    auto Bptr = [&](int st, int r) -> unsigned char* {
        return bs + (((grp * 2 + st) * BN + r) * BSTR);
    };
    auto Aptr = [&](int st, int t) -> __half* {
        return as + (((grp * 2 + st) * 8 + t) * ASTR);
    };
    auto load = [&](int stage, int k0) {
        const int bchunks = BN * (BK / 16);
        for (int idx = ltid; idx < bchunks; idx += GTHREADS) {
            const int r = idx / (BK / 16);
            const int j = idx % (BK / 16);
            const int n = block_n + r;
            const bool ok = n < rows;
            const unsigned char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
            owl_f8mt_cp_async_16(Bptr(stage, r) + j * 16, src, ok);
        }
        const int achunks = tokens * (BK / 8);
        for (int idx = ltid; idx < achunks; idx += GTHREADS) {
            const int t = idx / (BK / 8);
            const int j = idx % (BK / 8);
            owl_f8mt_cp_async_16_ca(Aptr(stage, t) + j * 8,
                                    x + (size_t)t * cols + k0 + j * 8, true);
        }
        owl_f8mt_cp_commit();
    };
    load(0, c_base * BK);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    int stage = 0;
    for (int j = 0; j < cpg; ++j) {
        owl_f8mt_cp_wait();
        asm volatile("bar.sync %0, %1;" :: "r"(grp + 1), "r"(GTHREADS));
        if (j + 1 < cpg) load(stage ^ 1, (c_base + j + 1) * BK);
        const int k0 = (c_base + j) * BK;
        const float ws = s[(size_t)(block_n / OWL_F8MT_SCALE_BLOCK) * (size_t)nkb +
                           (size_t)(k0 / OWL_F8MT_SCALE_BLOCK)];
        const __half2 ws2 = __float2half2_rn(ws);
        for (int kk = 0; kk < BK; kk += 16) {
            const unsigned char* p0 = Bptr(stage, lw * 8 + g) + kk + 2 * t4;
            const unsigned short w0 = *reinterpret_cast<const unsigned short*>(p0);
            const unsigned short w1 = *reinterpret_cast<const unsigned short*>(p0 + 8);
            uint32_t bits0 = owl_f8sm_pair_fast((unsigned int)w0);
            uint32_t bits1 = owl_f8sm_pair_fast((unsigned int)w1);
            __half2 hv0 = *reinterpret_cast<__half2*>(&bits0);
            __half2 hv1 = *reinterpret_cast<__half2*>(&bits1);
            __half2 sb0 = __hmul2(hv0, ws2);
            __half2 sb1 = __hmul2(hv1, ws2);
            const uint32_t b0 = *reinterpret_cast<uint32_t*>(&sb0);
            const uint32_t b1 = *reinterpret_cast<uint32_t*>(&sb1);
            uint32_t a0 = 0, a2 = 0;
            if (g < tokens) {
                a0 = *reinterpret_cast<const uint32_t*>(Aptr(stage, g) + kk + 2 * t4);
                a2 = *reinterpret_cast<const uint32_t*>(Aptr(stage, g) + kk + 2 * t4 + 8);
            }
            const uint32_t a1 = 0, a3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        stage ^= 1;
    }
    red[(grp * WPG + lw) * 64 + lane * 2] = c0;
    red[(grp * WPG + lw) * 64 + lane * 2 + 1] = c1;
    __syncthreads();
    if (grp == 0) {
        const int row0 = block_n + lw * 8 + 2 * t4;
        if (g < tokens) {
            float v0 = red[(lw) * 64 + lane * 2];
            float v1 = red[(lw) * 64 + lane * 2 + 1];
#pragma unroll
            for (int q = 1; q < GROUPS; ++q) {
                v0 += red[(q * WPG + lw) * 64 + lane * 2];
                v1 += red[(q * WPG + lw) * 64 + lane * 2 + 1];
            }
            if (row0 < rows) y[(size_t)g * rows + row0] = __float2half(v0);
            if (row0 + 1 < rows) y[(size_t)g * rows + row0 + 1] = __float2half(v1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024, 1)
owl_gemm_f8w_a16_tc_smallm_f16_g8(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    extern __shared__ unsigned char dynmem[];
    owl_f8sm_dyn_body<32, 8>(dynmem, w, s, x, rows, cols, tokens, nkb, y);
}

extern "C" __global__ void owl_gemm_f8w_a16_tc_mt_f16(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    const int m_base = (int)blockIdx.y * OWL_F8MT_BM;
    if (m_base >= tokens) return;
    const int m_count = min(OWL_F8MT_BM, tokens - m_base);
    owl_f8w_tile_body<__half, false>(w, s, x, rows, cols, nkb, m_base, m_count,
                                     (int)blockIdx.x * OWL_F8MT_BN, y);
}

extern "C" __global__ void owl_gemm_f8w_a16_tc_mt_bf16(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __nv_bfloat16* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __nv_bfloat16* __restrict__ y) {
    const int m_base = (int)blockIdx.y * OWL_F8MT_BM;
    if (m_base >= tokens) return;
    const int m_count = min(OWL_F8MT_BM, tokens - m_base);
    owl_f8w_tile_body<__nv_bfloat16, true>(w, s, x, rows, cols, nkb, m_base, m_count,
                                           (int)blockIdx.x * OWL_F8MT_BN, y);
}


extern "C" __global__ void owl_gemm_f8w_lin_a16_tc_mt_f16(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __half* __restrict__ y) {
    const int m_base = (int)blockIdx.y * OWL_F8MT_BM;
    if (m_base >= tokens) return;
    const int m_count = min(OWL_F8MT_BM, tokens - m_base);
    owl_f8w_tile_body<__half, false, true>(w, s, x, rows, cols, nkb, m_base, m_count,
                                           (int)blockIdx.x * OWL_F8MT_BN, y);
}

extern "C" __global__ void owl_gemm_f8w_lin_a16_tc_mt_bf16(
    const unsigned char* __restrict__ w, const float* __restrict__ s,
    const __nv_bfloat16* __restrict__ x, const int rows, const int cols, const int tokens,
    const int nkb, __nv_bfloat16* __restrict__ y) {
    const int m_base = (int)blockIdx.y * OWL_F8MT_BM;
    if (m_base >= tokens) return;
    const int m_count = min(OWL_F8MT_BM, tokens - m_base);
    owl_f8w_tile_body<__nv_bfloat16, true, true>(w, s, x, rows, cols, nkb, m_base, m_count,
                                                 (int)blockIdx.x * OWL_F8MT_BN, y);
}

// ============================================================================
// **MoE grouped expert GEMM**（2026-12-04）
//
// 与 `owl_gemm_f8w_a16_tc_mt_*` **同一套 tile 算术**，区别只有三处：
//
// 1. `grid = (ceil(rows/BN), E)`：**block.y = expert**，不是 m-tile；
// 2. 每个 block 从 `off[e]..off[e+1]` 拿到自己的 token 段，按 BM 逐块算完
//    （expert 的 token 数可以远大于 BM，块内循环）；
// 3. 权重/缩放指针按 expert 偏移：`w + e*rows*cols`、`s + (e*rows/128)*nkb`
//    （`rows` 是**单 expert** 的行数；bank 布局 = `[E*rows, cols]`）。
//
// 为什么这样设计（而不是 host 循环发 per-expert GEMM）：
// - 模型层是**纯图构建**，forward 里没有 D2H 回读 ⇒ expert 分组必须在设备上；
// - 没有任何 per-expert 的动态 grid：E 是静态的，空 expert 的 block 读一次
//    `off[]` 就退出（decode 时 256 个 block 里只有 ≤8 个有活）。
//
// 负载不均（某 expert 吃很多 token）由块内循环吸收；正确性不依赖分布。
// ============================================================================
extern "C" __global__ void owl_moe_expert_gemm_f8w_f16(
    const __half* __restrict__ xe,        // [n, cols]（dispatch 序）
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols] e4m3
    const float* __restrict__ s,          // [E*rows/128, nkb]
    const int n, const int rows, const int cols, const int nkb, const int e,
    __half* __restrict__ ye) {            // [n, rows]
    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const unsigned char* we = w + (size_t)ex * rows * cols;
    const float* se = s + (size_t)((size_t)ex * (size_t)rows / OWL_F8MT_SCALE_BLOCK) * (size_t)nkb;
    const int block_n = (int)blockIdx.x * OWL_F8MT_BN;
    for (int m = start; m < stop; m += OWL_F8MT_BM) {
        const int cnt = min(OWL_F8MT_BM, stop - m);
        owl_f8w_tile_body<__half, false>(we, se, xe, rows, cols, nkb, m, cnt, block_n, ye);
    }
}
