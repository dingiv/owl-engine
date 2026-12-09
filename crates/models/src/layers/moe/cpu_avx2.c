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
        corr[j] = 0.0f;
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
            for (int j = 0; j < rows; ++j)
                _mm_prefetch((const char*)(wr[j] + (g + 4) * 16), _MM_HINT_T0);
        }
    }
    for (int j = 0; j < rows; ++j)
        y[j] = hsum256(acc[j]) - corr[j];
}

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
    for (int r = r0; r < r1; r += 4) {
        int n = r1 - r;
        if (n > 4) n = 4;
        dot4(w, sc, zp, r, n, cols, qx, xs, xsum, y + (r - r0));
    }
    return 0;
}
