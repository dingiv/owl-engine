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
int owl_awq_gemv_i8_range(const uint8_t* w, const uint16_t* sc, const uint32_t* zp,
                          int rows, int cols, const int8_t* qx,
                          const float* xs, const int32_t* xsum,
                          int r0, int r1, float* y) {
    if (!w || !sc || !zp || !qx || !xs || !xsum || !y) return -1;
    if (cols <= 0 || (cols & 31) != 0 || rows <= 0 || (rows & 7) != 0) return -1;
    if (r0 < 0 || r1 < r0 || r1 > rows) return -1;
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
    _mm_prefetch((const char*)(wr0 + 512), _MM_HINT_T0);
    _mm_prefetch((const char*)(wr1 + 512), _MM_HINT_T0);
    // 一片最多 64 组：栈上 2×64 f32 = 512 B，正好覆盖 cols=2048（64 组）。
    for (int g0 = 0; g0 < groups; g0 += 64) {
        const int gn = (groups - g0 < 64) ? (groups - g0) : 64;
        float s0[64], s1[64];
        bf16_row_to_f32(sr0 + g0, gn, s0);
        if (nrows > 1) bf16_row_to_f32(sr1 + g0, gn, s1);
        // sf[j][a][gi] = scale_w(行 j, 组) * scale_x(激活 a, 组)：**外积**。
        // 每 pass 约 na*nrows*8 = 80 条 vmulps，换掉内层每 (行·激活·组) 的
        // `vmulss`（占一条 FP 乘管）+ 寄存器广播，内层改成
        // `vbroadcastss (mem)` —— 走 load 管，不占 FP 端口。乘积逐位不变。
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
            // 零点 nibble：每 (行, 组) 一次，**不在 act 循环里**
            const int z00 = (int)((zr0[g] >> sh0) & 0x0f);
            int z10 = 0;
            if (nrows > 1) z10 = (int)((zr1[g] >> sh1) & 0x0f);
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
                const int xsg = xsum[ai][g];
                const __m256i s32r0 =
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q0, xv), ones);
                const __m256i zc0 = _mm256_setr_epi32(z00 * xsg, 0, 0, 0, 0, 0, 0, 0);
                acc[0][a] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(s32r0, zc0)),
                    _mm256_set1_ps(sf[0][a][gi]), acc[0][a]);
                if (nrows > 1) {
                    const __m256i s32r1 =
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), ones);
                    const __m256i zc1 = _mm256_setr_epi32(z10 * xsg, 0, 0, 0, 0, 0, 0, 0);
                    acc[1][a] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_sub_epi32(s32r1, zc1)),
                        _mm256_set1_ps(sf[1][a][gi]), acc[1][a]);
                }
            }
            if ((g & 7) == 0) {
                _mm_prefetch((const char*)(wr0 + (size_t)(g + 24) * 16), _MM_HINT_T0);
                _mm_prefetch((const char*)(wr1 + (size_t)(g + 24) * 16), _MM_HINT_T0);
            }
        }
    }
    for (int a = 0; a < na; ++a) {
        y[a0 + a][r - r0] = hsum256(acc[0][a]);
        if (nrows > 1) y[a0 + a][r + 1 - r0] = hsum256(acc[1][a]);
    }
}

// `m` 行共享一次权重读（2026-12-18；投机 verify 用）。
//
// 结构：**2 个输出行 × 最多 5 个激活行**为一趟（见 `rows2_acts_n`），激活行多于
// 一趟时分趟重扫权重。`na`/`nrows` 都按常量分派（各 5/2 种组合），让 act 循环
// 全展开、acc 留在寄存器。输出布局 `y[a][r - r0]`（每激活行一段）。
// 算术序与单行核逐字相同 ⇒ 逐位一致。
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
    for (int r = r0; r < r1; r += 2) {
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
