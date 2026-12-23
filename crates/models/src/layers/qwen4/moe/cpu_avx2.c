// AMD EPYC (Zen 3) AVX2/FMA CPU expert kernel for owl AWQ-g32.
//
// Format (same as cu/elems/moe_expert_w4a16.cu and paged_cpu.rs):
//   w     [rows, cols/2]  nibble pair, low nibble = even column
//   scale [rows, cols/32] bf16
//   zp    [rows/8, cols/32] u32, 4 bits per output row (row%8)
//   qx    [cols] int8, per-32-column group
//   xs    [cols/32] f32 activation scale
//   xsum  [cols/32] i32 sum(qx) per group
//
// The row dot is the same arithmetic order as the Rust AVX2 path:
//   acc += fma(float(madd(maddubs(q_w, q_x))), scale_w*scale_x, acc)
// and the scalar correction z*sum(qx)*scale is subtracted once after the
// horizontal reduction.  Four output rows share one qx load.
//
// This file is compiled only on x86_64 with -mavx2 -mfma.  The Rust caller
// gates every call on is_x86_feature_detected!(avx2/fma).

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

static inline float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

static inline void dot4(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                        int row0, int rows, int cols, const int8_t* x,
                        const float* xs, const int32_t* xsum, float* y) {
    const int groups = cols / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc[4];
    float corr[4];
    int shift[4];
    const uint8_t* wr[4];
    const uint16_t* sr[4];
    const uint32_t* zr[4];

    for (int j = 0; j < rows; ++j) {
        const int row = row0 + j;
        acc[j] = _mm256_setzero_ps();
        shift[j] = 4 * (row & 7);
        wr[j] = w + (size_t)row * (size_t)(cols / 2);
        sr[j] = sc + (size_t)row * (size_t)groups;
        zr[j] = zp + (size_t)(row >> 3) * (size_t)groups;
        // next four rows' first cache lines
        _mm_prefetch((const char*)(wr[j] + 256), _MM_HINT_T0);
    }

    for (int g = 0; g < groups; ++g) {
        const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + g * 32));
        const float xscale = xs[g];
        const int32_t xsumg = xsum[g];
        for (int j = 0; j < rows; ++j) {
            const __m128i bytes = _mm_loadu_si128((const __m128i*)(wr[j] + g * 16));
            const __m128i lo = _mm_and_si128(bytes, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            const __m128i i0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i i1 = _mm_unpackhi_epi8(lo, hi);
            const __m256i q = _mm256_set_m128i(i1, i0);
            const __m256i prod = _mm256_maddubs_epi16(q, xv);
            const __m256i s32 = _mm256_madd_epi16(prod, ones);
            const int z = (int)((zr[j][g] >> shift[j]) & 0x0f);
            const float sf = bf16_to_f32(sr[j][g]) * xscale;
            corr[j] += (float)(z * xsumg) * sf;
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(sf), acc[j]);
        }
        if ((g & 15) == 0) {
            for (int j = 0; j < rows; ++j) {
                _mm_prefetch((const char*)(wr[j] + (g + 32) * 16), _MM_HINT_T0);
                _mm_prefetch((const char*)(wr[j] + (g + 64) * 16), _MM_HINT_T0);
            }
        }
    }
    for (int j = 0; j < rows; ++j)
        y[j] = hsum256(acc[j]) - corr[j];
}


// Eight output rows share one qx load.  Zen 3 has 16 YMM registers: 8 acc +
// q/xv/prod/s32/ones/mask fits.  More streams give the L2/L3 prefetchers
// enough MLP; four rows measured only ~27-30 GB/s aggregate on 23 workers.
static inline void dot8(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                        int row0, int cols, const int8_t* x,
                        const float* xs, const int32_t* xsum, float* y) {
    const int groups = cols / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m256 acc[8];
    int shift[8];
    const uint8_t* wr[8];
    const uint16_t* sr[8];
    // **zp 冗余消除**（2026-12-14）：dot8 的 8 个 out 行共享同一个
    // `(row>>3, g)` word —— 旧代码每行各 load 一次同一个 u32（8×）。
    // 这里只留一个行指针，内层每 group 读一次、再按 8 个 4-bit 字段拆。
    const uint32_t* zrow = zp + (size_t)(row0 >> 3) * (size_t)groups;

#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const int row = row0 + j;
        acc[j] = _mm256_setzero_ps();
        shift[j] = 4 * (row & 7);
        wr[j] = w + (size_t)row * (size_t)(cols / 2);
        sr[j] = sc + (size_t)row * (size_t)groups;
        // **深预取**（2026-12-19）：行宽 cols/2 = 1 KB；原来只提前 256 B ⇒
        // DRAM 延迟（~300 cycle）盖不住，实测每核只有 3.6 GB/s（峰值 8~12）。
        // 这里提前 1 KB（整行）+ 行首两行，让 8 个流各有 2~3 条线在飞。
        _mm_prefetch((const char*)(wr[j] + 256), _MM_HINT_T0);
        _mm_prefetch((const char*)(wr[j] + 512), _MM_HINT_T0);
        _mm_prefetch((const char*)(sr[j] + 32), _MM_HINT_T0);
    }
    _mm_prefetch((const char*)(zrow + 16), _MM_HINT_T0);

#pragma GCC unroll 4
    for (int g = 0; g < groups; ++g) {
        const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + g * 32));
        const float xscale = xs[g];
        const int32_t xsumg = xsum[g];
        const uint32_t zw = zrow[g];
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            const __m128i bytes = _mm_loadu_si128((const __m128i*)(wr[j] + g * 16));
            const __m128i lo = _mm_and_si128(bytes, mask);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
            const __m128i i0 = _mm_unpacklo_epi8(lo, hi);
            const __m128i i1 = _mm_unpackhi_epi8(lo, hi);
            const __m256i q = _mm256_set_m128i(i1, i0);
            const __m256i prod = _mm256_maddubs_epi16(q, xv);
            const __m256i s32 = _mm256_madd_epi16(prod, ones);
            const int z = (int)((zw >> shift[j]) & 0x0f);
            // 修正只作用在 lane 0 一次：s32 的 8 个 lane 是 32 列的 8 个
            // 4 元素部分和；`z*Σqx` 是整组 32 列的修正，不能每个 lane 都减。
            const __m256i zc = _mm256_setr_epi32(z * xsumg, 0, 0, 0, 0, 0, 0, 0);
            const __m256i s32c = _mm256_sub_epi32(s32, zc);
            const float sf = bf16_to_f32(sr[j][g]) * xscale;
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32c), _mm256_set1_ps(sf), acc[j]);
        }
        // 提前 32 组（512 B）+ 64 组（1 KB）：两条线在飞/流
        if ((g & 7) == 0) {
#pragma GCC unroll 8
            for (int j = 0; j < 8; ++j) {
                _mm_prefetch((const char*)(wr[j] + (g + 32) * 16), _MM_HINT_T0);
                _mm_prefetch((const char*)(wr[j] + (g + 64) * 16), _MM_HINT_T0);
            }
        }
    }
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j)
        y[j] = hsum256(acc[j]);
}

// **负结果记录（2026-12-19）**：试过"4 行 × 2 累加器"（把 K 维拆两条 FMA 链
// 提升 ILP，同样 8 个 YMM）—— 台子 394 µs vs dot8 的 357 µs（更差），且破坏与
// 单行核的逐位等价。同样被否掉的还有：m 行共享一次权重读（356~380 µs，持平）、
// 更深预取（一次 176 µs 后反复 309 µs，属邻卡噪声）。⇒ 这个核的下一步必须是
// **GEMM 式重写**（8×4 tile + K 分块 + 软件流水），不是继续调参。

// Compute output rows [r0, r1) of one AWQ expert against one quantized row.
// `y` points at the FIRST output of the range (local [0, r1-r0)).
// Returns 0 on success, -1 on a malformed geometry (caller reports the error).
int owl_awq_gemv_i8_rows_m(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                           int rows, int cols,
                           const int8_t* const* qx, const float* const* xs,
                           const int32_t* const* xsum, int m,
                           int r0, int r1, float* const* y);

int owl_awq_gemv_i8_range(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                          int rows, int cols, const int8_t* qx,
                          const float* xs, const int32_t* xsum,
                          int r0, int r1, float* y) {
    if (!w || !sc || !zp || !qx || !xs || !xsum || !y) return -1;
    if (cols <= 0 || (cols & 31) != 0 || rows <= 0 || (rows & 7) != 0) return -1;
    if (r0 < 0 || r1 < r0 || r1 > rows) return -1;
    // 单行区间与 m 行核走同一实现（同一 f32 归约/校正序）⇒ 两者逐位一致。
    // r0 为奇数只可能是外部单测的任意区间：沿用旧 dot8/dot4 路径。
    if ((r0 & 1) == 0) {
        const int8_t* qxa[1] = {qx};
        const float* xsa[1] = {xs};
        const int32_t* xsuma[1] = {xsum};
        float* ya[1] = {y};
        return owl_awq_gemv_i8_rows_m(w, sc, zp, rows, cols, qxa, xsa, xsuma, 1, r0, r1, ya);
    }
    for (int r = r0; r < r1; r += 8) {
        int n = r1 - r;
        if (n >= 8) {
            dot8(w, sc, zp, r, cols, qx, xs, xsum, y + (r - r0));
        } else {
            if (n > 4) n = 4;
            dot4(w, sc, zp, r, n, cols, qx, xs, xsum, y + (r - r0));
        }
    }
    return 0;
}

// ── **m 行共享一次权重读**（2026-12-18；投机 verify 用）──────────────────
// 单行核每行把整份权重读一遍：verify 的 t=6 行 ⇒ 同一专家的 1.5 MB 被读 6 次，
// K=64 时 8 专家/层 ⇒ 12 MB×6 = 72 MB/层（≈760 µs/层，CPU 腿成了 verify 主项）。
// 这里**每 (row, g) 只读一次权重**，与 m 个激活行各做一次 maddubs ⇒ 权重流量
// 回到 12 MB/层（≈120 µs/层），算术量 ×m（本来就有余量）。
//
// 数值口径与 `dot8` 逐式一致：s32 先在 int32 里减 z*Σqx（只减 lane 0），
// 再转 f32 乘 scale_w*scale_x 做 FMA 累加。
// 输出布局：`y[a * y_stride + (r - r0)]`（每行一段，段内是输出行号）。
// **2 行 × 3 激活**的一趟内层：`acc[2][3]` + `q0/q1` + 一 xv 复用 ≈ 13 个 YMM，
// 仍装在 Zen3 的 16 个寄存器里。一次 weight 读喂 **2 行 × 3 激活 = 6 个点积**，
// 把每字节权重的指令数从"1 行 × m"的 ~3.5 压到 ~1.6（m=5 时 2 趟）。
// 算术序与单行核逐字相同（int32 里减 z·Σqx，再 cvt + FMA），因此**逐位一致**。
// **na / nrows 常量 + 指针提到循环外**（2026-12-19）：
// 旧实现把 `na` 当运行时变量 ⇒ GCC 不能展开 act 循环，`acc[][]` 只能留在栈上，
// 还把 `qx[a]/xs[a]/xsum[a]` 的指针取用、zp 半字节抽取（shr/and）、shift 量
// 每 (行·激活·组) 重算一遍 —— nsys 之外的实测线索：反汇编内层 ~19 条/(行·激活·组)，
// 其中 5~6 条是这些重算 + 5 条 acc 存取。这里把 `na`/`nrows` 变成
// `always_inline` 的**常量实参**（`owl_awq_gemv_i8_rows_m` 里 switch 分派），
// act 循环就能全展开，acc 回到寄存器，零点抽取提到组循环外。
//
// 算术序（maddubs → madd → int32 减 z·Σqx 只减 lane 0 → cvt → FMA，group 升序、
// 每 2 行共享一次权重读）与旧实现**逐字相同** ⇒ 输出逐位一致。
static inline void bf16_row_to_f32(const uint16_t* s, int groups, float* out) {
    int g = 0;
    for (; g + 8 <= groups; g += 8) {
        const __m128i v = _mm_loadu_si128((const __m128i*)(s + g));
        const __m256i w = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16);
        _mm256_storeu_ps(out + g, _mm256_castsi256_ps(w));
    }
    for (; g < groups; ++g) out[g] = bf16_to_f32(s[g]);
}

static inline __attribute__((always_inline)) void rows2_acts_n(
    const uint8_t* w, const uint16_t* sc, const uint32_t* zp, int cols,
    const int8_t* const* qx, const float* const* xs, const int32_t* const* xsum,
    int a0, const int na, int r, const int nrows, float* const* y, int r0) {
    const int groups = cols / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const uint8_t* wr0 = w + (size_t)r * (size_t)(cols / 2);
    const uint8_t* wr1 = wr0 + (size_t)(cols / 2);
    const uint16_t* sr0 = sc + (size_t)r * (size_t)groups;
    const uint16_t* sr1 = sr0 + groups;
    const uint32_t* zr0 = zp + (size_t)(r >> 3) * (size_t)groups;
    const uint32_t* zr1 = zp + (size_t)((r + 1) >> 3) * (size_t)groups;
    const int sh0 = 4 * (r & 7), sh1 = 4 * ((r + 1) & 7);
    __m256 acc[2][5];
    for (int j = 0; j < nrows; ++j)
#pragma GCC unroll 5
        for (int a = 0; a < na; ++a) acc[j][a] = _mm256_setzero_ps();
    // 零点校正按 (output row, activation row) 在 k 循环外算：
    //   corr[j][a] = Σ_g (z[j,g]·xsum[a,g]) · sf[j,a,g]
    // 主循环因此不再每点做 imul+vmovd+vpsubd（3 条/点），只留
    // maddubs→madd→cvt→broadcast→fma；代价是 k 循环后一次向量化的
    // 校正归约（每 8 组一条 FMA）。算术上是同一和，f32 舍入顺序从
    // 「每组先整数减零点再乘 sf」变为「f32 乘加后减独立校正和」（差 ~1e-6）。
    float corr[2][5];
    for (int j = 0; j < nrows; ++j)
        for (int a = 0; a < na; ++a) corr[j][a] = 0.0f;
    _mm_prefetch((const char*)(wr0 + 512), _MM_HINT_T0);
    _mm_prefetch((const char*)(wr1 + 512), _MM_HINT_T0);
    for (int g0 = 0; g0 < groups; g0 += 64) {
        const int gn = (groups - g0 < 64) ? (groups - g0) : 64;
        float s0[64], s1[64];
        bf16_row_to_f32(sr0 + g0, gn, s0);
        if (nrows > 1) bf16_row_to_f32(sr1 + g0, gn, s1);
        float sf[2][5][64];
        for (int a = 0; a < na; ++a) {
            const float* xa = xs[a0 + a] + g0;
            for (int j = 0; j < nrows; ++j) {
                const float* sj = (j == 0) ? s0 : s1;
                float* out = sf[j][a];
                int gi = 0;
                for (; gi + 8 <= gn; gi += 8)
                    _mm256_storeu_ps(out + gi, _mm256_mul_ps(_mm256_loadu_ps(sj + gi),
                                                            _mm256_loadu_ps(xa + gi)));
                for (; gi < gn; ++gi) out[gi] = sj[gi] * xa[gi];
            }
        }
        for (int gi = 0; gi < gn; ++gi) {
            const int g = g0 + gi;
            const __m128i b0 = _mm_loadu_si128((const __m128i*)(wr0 + (size_t)g * 16));
            const __m128i l0 = _mm_and_si128(b0, mask);
            const __m128i h0 = _mm_and_si128(_mm_srli_epi16(b0, 4), mask);
            const __m256i q0 = _mm256_set_m128i(_mm_unpackhi_epi8(l0, h0),
                                                _mm_unpacklo_epi8(l0, h0));
            __m256i q1 = q0;
            if (nrows > 1) {
                const __m128i b1 = _mm_loadu_si128((const __m128i*)(wr1 + (size_t)g * 16));
                const __m128i l1 = _mm_and_si128(b1, mask);
                const __m128i h1 = _mm_and_si128(_mm_srli_epi16(b1, 4), mask);
                q1 = _mm256_set_m128i(_mm_unpackhi_epi8(l1, h1),
                                      _mm_unpacklo_epi8(l1, h1));
            }
#pragma GCC unroll 5
            for (int a = 0; a < na; ++a) {
                const int ai = a0 + a;
                const __m256i xv =
                    _mm256_loadu_si256((const __m256i*)(qx[ai] + (size_t)g * 32));
                const __m256i s32r0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xv), ones);
                acc[0][a] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(s32r0),
                    _mm256_set1_ps(sf[0][a][gi]), acc[0][a]);
                if (nrows > 1) {
                    const __m256i s32r1 =
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), ones);
                    acc[1][a] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(s32r1),
                        _mm256_set1_ps(sf[1][a][gi]), acc[1][a]);
                }
            }
            if ((g & 7) == 0) {
                _mm_prefetch((const char*)(wr0 + (size_t)(g + 24) * 16), _MM_HINT_T0);
                _mm_prefetch((const char*)(wr1 + (size_t)(g + 24) * 16), _MM_HINT_T0);
            }
        }
        // 零点校正归约（按 chunk，向量化跨组）。
        float zf[2][64];
        const __m256i mask_v = _mm256_set1_epi32(0x0f);
        for (int j = 0; j < nrows; ++j) {
            const uint32_t* zr = (j == 0) ? zr0 : zr1;
            const int sh = (j == 0) ? sh0 : sh1;
            const __m256i shv = _mm256_set1_epi32(sh);
            int gi = 0;
            for (; gi + 8 <= gn; gi += 8) {
                const __m256i z = _mm256_and_si256(
                    _mm256_srlv_epi32(
                        _mm256_loadu_si256((const __m256i*)(zr + g0 + gi)), shv),
                    mask_v);
                _mm256_storeu_ps(&zf[j][gi], _mm256_cvtepi32_ps(z));
            }
            for (; gi < gn; ++gi) zf[j][gi] = (float)((zr[g0 + gi] >> sh) & 0x0f);
        }
        for (int a = 0; a < na; ++a) {
            const int ai = a0 + a;
            for (int j = 0; j < nrows; ++j) {
                int gi = 0;
                __m256 cs = _mm256_setzero_ps();
                for (; gi + 8 <= gn; gi += 8) {
                    const __m256 z = _mm256_loadu_ps(&zf[j][gi]);
                    const __m256 xv = _mm256_cvtepi32_ps(
                        _mm256_loadu_si256((const __m256i*)(xsum[ai] + g0 + gi)));
                    const __m256 sfv = _mm256_loadu_ps(&sf[j][a][gi]);
                    cs = _mm256_fmadd_ps(_mm256_mul_ps(z, xv), sfv, cs);
                }
                float c = hsum256(cs);
                for (; gi < gn; ++gi)
                    c += zf[j][gi] * (float)xsum[ai][g0 + gi] * sf[j][a][gi];
                corr[j][a] += c;
            }
        }
    }
    for (int a = 0; a < na; ++a) {
        y[a0 + a][r - r0] = hsum256(acc[0][a]) - corr[0][a];
        if (nrows > 1) y[a0 + a][r + 1 - r0] = hsum256(acc[1][a]) - corr[1][a];
    }
}


// ── **m=1 双组 packing 快核**（2026-12-22）：一次 32 B 权重读覆盖两个相邻
// 32 列组（16 B/组），低/高 128-bit 通道分别是组 2p / 2p+1 的 int32 部分和。
// 省掉旧 dot8 的 unpack/insert（每组 3~4 条）：
//   b = load32(组 2p | 组 2p+1)
//   lo = b & 0x0f（偶列 nibble），hi = (b>>4) & 0x0f（奇列 nibble）
//   s32 = madd(maddubs(lo, x_even_pair), ones) + madd(maddubs(hi, x_odd_pair), ones)
//   acc += cvt(s32) * [sf(2p)×4 | sf(2p+1)×4]
// x 在调用前一次性拆成偶/奇列并配成两组成 32 B（pack_x_pairs）。
// 零点仍按旧式移到组循环外（每 (行, 0..4 列块) 的独立 f32 校正和），
// 数值与旧 rows2_acts_n 同阶（~1e-6 相对；不是逐位）。
#define OWL_M1_MAX_PAIRS 64

static inline void pack_x_pairs(const int8_t* __restrict__ x, int pairs,
                                __m256i* __restrict__ xe, __m256i* __restrict__ xo) {
    const __m256i em = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
                                        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i om = _mm256_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1,
                                        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int p = 0; p < pairs; ++p) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i*)(x + (size_t)(2 * p) * 32));
        const __m256i v1 = _mm256_loadu_si256((const __m256i*)(x + (size_t)(2 * p + 1) * 32));
        const __m256i e0 = _mm256_shuffle_epi8(v0, em);
        const __m256i e1 = _mm256_shuffle_epi8(v1, em);
        const __m256i o0 = _mm256_shuffle_epi8(v0, om);
        const __m256i o1 = _mm256_shuffle_epi8(v1, om);
        xe[p] = _mm256_unpacklo_epi64(_mm256_permute2x128_si256(e0, e1, 0x20),
                                      _mm256_permute2x128_si256(e0, e1, 0x31));
        xo[p] = _mm256_unpacklo_epi64(_mm256_permute2x128_si256(o0, o1, 0x20),
                                      _mm256_permute2x128_si256(o0, o1, 0x31));
    }
}


// 4 行 × 2 组 tile；r/r1 均偶，cols 是 64 的倍数（groups 偶）。
static inline void gemv_m1_pair_tile4(
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ sc,
    const uint32_t* __restrict__ zp, int cols, int groups,
    const __m256i* __restrict__ xe, const __m256i* __restrict__ xo,
    const float* __restrict__ xs, const int32_t* __restrict__ xsum,
    int r, int r0, int rows, float* __restrict__ y) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i maskw = _mm256_set1_epi8(0x0f);
    const uint8_t* wr[4];
    const uint16_t* sr[4];
    const uint32_t* zr[4];
    int sh[4];
    __m256 acc[4];
    float corr[4];
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const int row = r + j;
        wr[j] = w + (size_t)row * (size_t)(cols / 2);
        sr[j] = sc + (size_t)row * (size_t)groups;
        zr[j] = zp + (size_t)(row >> 3) * (size_t)groups;
        sh[j] = 4 * (row & 7);
        acc[j] = _mm256_setzero_ps();
        corr[j] = 0.0f;
    }
    for (int g0 = 0; g0 < groups; g0 += 64) {
        const int gn = (groups - g0 < 64) ? (groups - g0) : 64;
        const int np = gn / 2;
        float sf[4][64];
        // **bf16 scale × xs 一次成型**（2026-12-22）：旧实现先 bf16_row_to_f32
        // 写 sf、再单独循环乘 xs（多一次 sf 读+写）。合并后每 8 组只做
        // load u16 → cvt/slli → mul xs → store，逐位同（同一乘法序）。
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const uint16_t* srj = sr[j] + g0;
            const float* xa = xs + g0;
            int gi = 0;
            for (; gi + 8 <= gn; gi += 8) {
                const __m128i v = _mm_loadu_si128((const __m128i*)(srj + gi));
                const __m256 sw = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
                _mm256_storeu_ps(&sf[j][gi],
                                 _mm256_mul_ps(sw, _mm256_loadu_ps(xa + gi)));
            }
            for (; gi < gn; ++gi) sf[j][gi] = bf16_to_f32(srj[gi]) * xa[gi];
        }
        const int pbase = g0 / 2;
        for (int pi = 0; pi < np; ++pi) {
            const int g = g0 + 2 * pi;
            const __m256i xev = xe[pbase + pi];
            const __m256i xov = xo[pbase + pi];
            // **预取距离 1024 B**（2026-12-23）：down 每行 cols/2=256 B
            // ⇒ 提前 4 行（下一 4-row tile）；gate/up 每行 1024 B ⇒ 下一行
            // 同列。纯 hint 不改算术/访存。台子：micro 热权重 32.8→31.0µs；
            // e=200 冷 DRAM 交错 A/B 差异大（1024 vs 256 中位 ~0.6%）但无负；
            // 线上 debug p1 entries=6 桶 41.9→35.0µs、8 桶48.8→39.4µs。
            // 256/512/2048/4096 单距离均不优于 1024。
            // 预取**同一列的下一 tile 四行**（行距 = cols/2；gate/up 4096 B、
            // down 1024 B）：旧式固定 +1024 对 down 恰是 4 行（下一 tile），对
            // gate/up 只是下一行（本 tile 内、同轮马上要 load 的流）⇒ 下一
            // tile 的 rows1..3 实际没提前取。r+4≥rows 的末 tile 不发。
            if (r + 4 < rows && (pi & 1) == 0) {
#pragma GCC unroll 4
                for (int j = 0; j < 4; ++j)
                    _mm_prefetch((const char*)(wr[j] + (size_t)g * 16 +
                                               4 * (size_t)(cols / 2)),
                                 _MM_HINT_T0);
            }
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i wv = _mm256_loadu_si256(
                    (const __m256i*)(wr[j] + (size_t)g * 16));
                const __m256i lo = _mm256_and_si256(wv, maskw);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(wv, 4), maskw);
                const __m256i se = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xev), ones);
                const __m256i so = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xov), ones);
                const __m256 s32f = _mm256_cvtepi32_ps(_mm256_add_epi32(se, so));
                const __m128 s0 = _mm_broadcast_ss(&sf[j][2 * pi]);
                const __m128 s1 = _mm_broadcast_ss(&sf[j][2 * pi + 1]);
                const __m256 sv = _mm256_insertf128_ps(_mm256_castps128_ps256(s0), s1, 1);
                acc[j] = _mm256_fmadd_ps(s32f, sv, acc[j]);
            }
        }
        // 校正和（4 行共享同一个 8-row zp 字与 xsum 转换；r 是 4 的倍数 ⇒
        // 4 行的 shift = sh0 + 4j 都落在同一 u32 字内）。
        float xf[64];
        {
            int gi = 0;
            for (; gi + 8 <= gn; gi += 8)
                _mm256_storeu_ps(xf + gi, _mm256_cvtepi32_ps(
                    _mm256_loadu_si256((const __m256i*)(xsum + g0 + gi))));
            for (; gi < gn; ++gi) xf[gi] = (float)xsum[g0 + gi];
        }
        const __m256i m4 = _mm256_set1_epi32(0x0f);
        __m256i shv4[4];
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) shv4[j] = _mm256_set1_epi32(sh[0] + 4 * j);
        __m256 cs[4];
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) cs[j] = _mm256_setzero_ps();
        int gi = 0;
        for (; gi + 8 <= gn; gi += 8) {
            const __m256i zw = _mm256_loadu_si256((const __m256i*)(zr[0] + g0 + gi));
            const __m256 xf8 = _mm256_loadu_ps(xf + gi);
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m256i z = _mm256_and_si256(_mm256_srlv_epi32(zw, shv4[j]), m4);
                const __m256 zf = _mm256_cvtepi32_ps(z);
                cs[j] = _mm256_fmadd_ps(_mm256_mul_ps(zf, xf8),
                                        _mm256_loadu_ps(sf[j] + gi), cs[j]);
            }
        }
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            float c = hsum256(cs[j]);
            for (int k = gi; k < gn; ++k)
                c += (float)((zr[0][g0 + k] >> (sh[0] + 4 * j)) & 0x0f) *
                     (float)xsum[g0 + k] * sf[j][k];
            corr[j] += c;
        }
    }
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
        y[r + j - r0] = hsum256(acc[j]) - corr[j];
}





// `m` 行共享一次权重读（投机 verify 用）。
//
// **m=1/2**（decode + 绝大多数 verify miss）走 2026-12-22 的双组打包快核
// `gemv_m1_pair_tile4`（每 32 B 权重读覆盖 2 个相邻 32 列组，低/高 128-bit
// 通道分别是组 2p/2p+1 的 int32 部分和；x 一次性拆偶/奇列成对打包；
// 冷 DRAM 每行提前 256 B 预取）。按激活行分别调用，同一 4 行权重段跨激活行
// 留在 L1；m=2 的输出与逐行 m=1 调用逐位相同。
// **m≥3** 保留旧 `rows2_acts_n`（2 行 × 最多 5 激活行共享一次权重读；
// 与快核的 f32 归约分组不同 ⇒ 与 m=1/2 同阶但不逐位相同，门是 2e-4 相对）。
// 输出布局 `y[a][r - r0]`（每激活行一段）。
int owl_awq_gemv_i8_rows_m(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                           int rows, int cols,
                           const int8_t* const* qx, const float* const* xs,
                           const int32_t* const* xsum, int m,
                           int r0, int r1, float* const* y) {
    if (!w || !sc || !zp || !qx || !xs || !xsum || !y) return -1;
    if (cols <= 0 || (cols & 31) != 0 || rows <= 0 || (rows & 7) != 0) return -1;
    if (m <= 0 || m > 8) return -1;
    for (int a = 0; a < m; ++a)
        if (!qx[a] || !xs[a] || !xsum[a] || !y[a]) return -1;
    if (r0 < 0 || r1 < r0 || r1 > rows) return -1;
    if ((r0 & 1) != 0) return -1;   // 成对行走：起点必须偶数
    int r = r0;
    if (((cols & 63) == 0) && (cols / 64 <= OWL_M1_MAX_PAIRS) && ((r0 & 3) == 0)) {
        const int pairs = cols / 64;
        const int groups = cols / 32;
        __m256i xe[8][OWL_M1_MAX_PAIRS];
        __m256i xo[8][OWL_M1_MAX_PAIRS];
        for (int a = 0; a < m; ++a) pack_x_pairs(qx[a], pairs, xe[a], xo[a]);
        // row tile 外层、激活行内层：同一 4 行权重段（4 KB）跨 m 行热在 L1。
        for (; r + 4 <= r1; r += 4) {
            for (int a = 0; a < m; ++a)
                gemv_m1_pair_tile4(w, sc, zp, cols, groups, xe[a], xo[a], xs[a], xsum[a], r,
                                   r0, rows, y[a]);
        }
    }
    for (; r < r1; r += 2) {
        const int nrows = (r + 1 < r1) ? 2 : 1;
        for (int a0 = 0; a0 < m; a0 += 5) {
            const int na = (m - a0 < 5) ? (m - a0) : 5;
            if (nrows == 2) {
                switch (na) {
                case 5: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 5, r, 2, y, r0); break;
                case 4: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 4, r, 2, y, r0); break;
                case 3: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 3, r, 2, y, r0); break;
                case 2: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 2, r, 2, y, r0); break;
                default: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 1, r, 2, y, r0); break;
                }
            } else {
                switch (na) {
                case 5: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 5, r, 1, y, r0); break;
                case 4: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 4, r, 1, y, r0); break;
                case 3: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 3, r, 1, y, r0); break;
                case 2: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 2, r, 1, y, r0); break;
                default: rows2_acts_n(w, sc, zp, cols, qx, xs, xsum, a0, 1, r, 1, y, r0); break;
                }
            }
        }
    }
    return 0;
}
