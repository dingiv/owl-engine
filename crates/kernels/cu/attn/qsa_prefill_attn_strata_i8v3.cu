// ============================================================================
// owl QSA prefill int8 注意力 —— **Strata i8v3 结构移植档**（2026-12-12）
//
// 来源思路：Strata `engine/src/kernels/cuda/qsa_prompt_attn.cu::
// prompt_attn_i8v3_kernel`。本文件只保留它的**执行结构**，不照搬它的
// 3×int8 Q/K 精度方案：
//   · CTA = 1 token × 1 个 KV 头（grid=(T,Hkv)），4 warp / 128 线程；
//     每个 warp 独占 64 维切片，K/V 用 cp.async 双缓冲，CH=32 cell 一 chunk；
//   · score 仍走 owl s8 的**单次 int8 MMA**（Q per-(row,64dim) absmax 量化，
//     K int8 原样；每个 32 维 K 组一个 fp16 scale），比 Strata 的 3-part Q
//     少 2/3 的 score MMA；
//   · PV 沿用 Strata 的 **P 三字节拆分 + V int8 原样**：
//     P*Vscale 量化成 h/l/m 三个 8-bit 部分，三次 `mma.s8` 在 fp32 里精确
//     合成；V 不再反量化成 f16，smem 从 17KB 降到 8KB；
//   · 输出仍融合 gate sigmoid，ABI 与旧 s8 核完全一致。
//
// 旧 s8 核是 1 CTA/token、16 头、两个 KV pass、16 cell 一瓦片、V 反量化成
// f16（23.9KB smem / 4 CTA/SM）。本档是 2 CTA/token、8 头、单 pass、
// 32 cell 一 chunk、V int8（约 25KB smem / 3 CTA/SM + cp.async）。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;
typedef signed char int8_t;
#else
#include <stdint.h>
#endif

#define QSA_HD 256
#define QSA_G 8                 // query heads per KV head (Hq/Hkv = 16/2)
#define QSA_CH 32               // cells per chunk
#define QSA_THREADS 128         // 4 warps
// **NaN 第一现场自报**（诊断开关；生产必须 0）——2026-12-16 视频面 NaN 案：
// 首现层 = layer 3（第一个 QSA 全注意力层）。报告“哪一类量先出现非有限”：
// q/gate/kscale/vscale/p(概率)/acc，并给出第一个坏 cell 的 phys 行号。
#define QSA_I8V3_NANPROBE 0
#define QSA_QS (QSA_HD + 8)
#define QSA_NEG_INF (-3.0e38f)

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define QSA_SM80 1
#else
#define QSA_SM80 0
#endif

__device__ __forceinline__ int qsa_swz(int cell, int byte) {
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void qsa_cp_async16(void* smem, const void* gmem, bool valid) {
#if QSA_SM80
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem),
                 "r"(valid ? 16 : 0));
#else
    (void)smem; (void)gmem; (void)valid;
    __trap();
#endif
}
__device__ __forceinline__ void qsa_cp_commit() {
#if QSA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void qsa_cp_wait1() {
#if QSA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
__device__ __forceinline__ void qsa_imma16832(int* c, const uint32_t* a, const uint32_t* b) {
#if QSA_SM80
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b;
    __trap();
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m
__device__ __forceinline__ void qsa_split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);
    l = r >> 8;
    m = r & 255;
}
__device__ __forceinline__ uint32_t qsa_pack4(int a, int b, int c, int d) {
    return (uint32_t)(a & 0xff) | ((uint32_t)(b & 0xff) << 8) |
           ((uint32_t)(c & 0xff) << 16) | ((uint32_t)(d & 0xff) << 24);
}
__device__ __forceinline__ float qsa_join3(int h, int l, int m) {
    return (float)h + (float)((l << 8) + m) * (1.0f / 65536.0f);
}
__device__ __forceinline__ void qsa_tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                          uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

struct QsaSmem3 {
    int8_t kv[4][2][QSA_CH][64];       // warp, K/V, cell, 64 dims (16B pieces, XOR swizzled)
    float sc[4][2][2][QSA_CH];         // warp, K/V, 32-dim group, cell
    float part[4][QSA_G][QSA_CH + 1];  // q.k per warp
    float p[QSA_G][QSA_CH + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

extern "C" __global__ void __launch_bounds__(QSA_THREADS, 3)
owl_qsa_prefill_attn_strata_i8v3_f16(
    const __half* __restrict__ q,            // [T, Hq, D]
    const signed char* __restrict__ k,       // [nb, page, Hkv, D]
    const __half* __restrict__ kscale,       // [nb, page, Hkv, 8]
    const signed char* __restrict__ v,
    const __half* __restrict__ vscale,       // [nb, page, Hkv]
    const __half* __restrict__ gate,         // [T, Hq, D]
    const int* __restrict__ selection,       // [T, W] token ids, -1 pad
    const int* __restrict__ valid,           // [T]
    const float* __restrict__ block_table,   // [requests, max_pages]
    const int* __restrict__ token_to_req,    // [T]
    const int* __restrict__ dep,             // unused
    int T, int Hq, int Hkv, int D, int W,
    int page, int max_pages,
    __half* __restrict__ out) {
    if (Hq != 16 || Hkv != 2 || D != QSA_HD || W <= 0 || page <= 0) __trap();
    (void)dep;
    const int qi = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    if (qi >= T) return;
    if (kvh >= Hkv) return;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;   // 0..7 (heads)
    const int tig = lane & 3;    // 0..3 (4 bytes)
    const int dim0 = warp * 64;

#if QSA_I8V3_NANPROBE
    int fl_rawq = 0;   // bit6 = 原始 q 输入含 NaN
#endif
    const int req = token_to_req[qi];
    const int n = (valid[qi] < W) ? valid[qi] : W;
    const int n_chunks = (n + QSA_CH - 1) / QSA_CH;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)QSA_HD);

    __shared__ QsaSmem3 M;
#if QSA_I8V3_NANPROBE
    __shared__ int dbg[4];
    if (tid < 4) dbg[tid] = 0;
#endif

    if (tid < 16) {
        M.mrow[tid] = QSA_NEG_INF;
        M.lsum[tid] = 0.0f;
        M.alpha[tid] = 0.0f;
    }

    // ---- Q: per (row, 64-dim warp slice) absmax -> int8; fragments in registers ----
    uint32_t qa[2][4];
    float qinv[2];
    {
        float x[2][2][2][4];  // [row half][k-step][k half][4 dims]
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                    if (row < QSA_G) {
                        const __half* p = q + ((long long)qi * Hq + kvh * QSA_G + row) * QSA_HD +
                                          dim0 + ks * 32 + kh * 16 + tig * 4;
                        v0 = __half2float(p[0]);
                        v1 = __half2float(p[1]);
                        v2 = __half2float(p[2]);
                        v3 = __half2float(p[3]);
                    }
                    x[rh][ks][kh][0] = v0;
                    x[rh][ks][kh][1] = v1;
                    x[rh][ks][kh][2] = v2;
                    x[rh][ks][kh][3] = v3;
#if QSA_I8V3_NANPROBE
                    if (!(v0 == v0) || !(v1 == v1) || !(v2 == v2) || !(v3 == v3)) fl_rawq |= 64;
#endif
                    const float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    mx[rh] = fmaxf(mx[rh], a);
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
            }
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = (mx[rh] > 0.0f) ? (127.0f / mx[rh]) : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rh = r & 1;
                const int kh = r >> 1;
                int q0, q1, q2, q3;
                q0 = __float2int_rn(x[rh][ks][kh][0] * up[rh]);
                q1 = __float2int_rn(x[rh][ks][kh][1] * up[rh]);
                q2 = __float2int_rn(x[rh][ks][kh][2] * up[rh]);
                q3 = __float2int_rn(x[rh][ks][kh][3] * up[rh]);
                qa[ks][r] = qsa_pack4(q0, q1, q2, q3);
            }
        }
    }

    auto cell_of = [&](int c) -> int { return (c < n) ? selection[(long long)qi * W + c] : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const int pg = cell / page;
        if (pg >= max_pages) return -1;
        const int phys = __float2int_rn(block_table[(long long)req * max_pages + pg]);
        return (phys >= 0) ? ((long long)phys * page + (cell % page)) : -1;
    };
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? k : v;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j;
            const int cell = idx >> 2;
            const int pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? ((size_t)rr * Hkv + kvh) * QSA_HD + dim0 + pc * 16 : 0;
            qsa_cp_async16(&M.kv[warp][kv][0][0] + qsa_swz(cell, pc * 16), pool + off, ok);
        }
        const long long rr = r;
        if (kv == 0) {
#pragma unroll
            for (int gg = 0; gg < 2; ++gg) {
                M.sc[warp][0][gg][lane] =
                    (rr >= 0) ? __half2float(kscale[((size_t)rr * Hkv + kvh) * 8 + 2 * warp + gg])
                              : 0.0f;
            }
        } else {
            M.sc[warp][1][0][lane] =
                (rr >= 0) ? __half2float(vscale[(size_t)rr * Hkv + kvh]) : 0.0f;
            M.sc[warp][1][1][lane] = 0.0f;
        }
    };

    long long r_nxt = row_of(cell_of(lane));
    issue(r_nxt, 0);
    qsa_cp_commit();
    issue(r_nxt, 1);
    qsa_cp_commit();
    r_nxt = row_of(cell_of(QSA_CH + lane));
    int cell_nn = cell_of(2 * QSA_CH + lane);
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &M.kv[warp][0][0][0];
    const int8_t* V = &M.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * QSA_CH;
        const bool more = ci + 1 < n_chunks;
        qsa_cp_wait1();
        __syncwarp();

        // ---- score: 4 n8 tiles x 2 k-steps; one int8 MMA per 32-dim group ----
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int ci0[4] = {0, 0, 0, 0}, ci1[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + qsa_swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + qsa_swz(cell, ks * 32 + 16 + tig * 4));
                int* cc = (ks == 0) ? ci0 : ci1;
                qsa_imma16832(cc, qa[ks], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s00 = M.sc[warp][0][0][c], s01 = M.sc[warp][0][0][c + 1];
            const float s10 = M.sc[warp][0][1][c], s11 = M.sc[warp][0][1][c + 1];
            const float q0 = qinv[0], q1 = qinv[1];
            M.part[warp][gid][c] = (float)ci0[0] * q0 * s00 + (float)ci1[0] * q0 * s10;
            M.part[warp][gid][c + 1] = (float)ci0[1] * q0 * s01 + (float)ci1[1] * q0 * s11;
            if (gid + 8 < QSA_G) {
                M.part[warp][gid + 8][c] = (float)ci0[2] * q1 * s00 + (float)ci1[2] * q1 * s10;
                M.part[warp][gid + 8][c + 1] =
                    (float)ci0[3] * q1 * s01 + (float)ci1[3] * q1 * s11;
            }
        }
        __syncwarp();
        if (more) issue(r_nxt, 0);
        qsa_cp_commit();
        __syncthreads();

        // ---- online softmax over the 4 warps' 64-dim partials ----
        if (tid < QSA_G * 8) {
            const int r = tid >> 3;
            const int sub = tid & 7;
            float x[4], mx = QSA_NEG_INF;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (c0 + c < n)
                           ? (((M.part[0][r][c] + M.part[1][r][c]) + M.part[2][r][c]) +
                              M.part[3][r][c]) *
                                 scale_log2
                           : QSA_NEG_INF;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = M.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == QSA_NEG_INF) ? 0.0f : exp2f(x[j] - m_new);
                M.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = (m_old == QSA_NEG_INF) ? 0.0f : exp2f(m_old - m_new);
                M.alpha[r] = a;
                M.lsum[r] = fmaf(M.lsum[r], a, sum);
                M.mrow[r] = m_new;
            }
        }
        __syncthreads();
        qsa_cp_wait1();
        __syncwarp();

        // ---- P x V: P*Vscale split into 3 int8 bytes; V int8 stays as codes ----
        {
            uint32_t pa[3][4];
            float pinv[2];
            {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8;
                    const int cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float vs = (row < QSA_G) ? M.sc[warp][1][0][cb + e] : 0.0f;
                        a[r][e] = (row < QSA_G) ? M.p[row][cb + e] * vs : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) {
                        mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    }
                    up[rh] = (mx[rh] > 0.0f) ? (127.0f / mx[rh]) : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) qsa_split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = qsa_pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = qsa_pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = qsa_pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            uint32_t bv[2][8];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + qsa_swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                qsa_tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                qsa_tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();
            if (more) issue(r_nxt, 1);
            qsa_cp_commit();
            const float a0 = M.alpha[gid], a1 = M.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                qsa_imma16832(ch, pa[0], b);
                qsa_imma16832(cl, pa[1], b);
                qsa_imma16832(cm, pa[2], b);
                acc[j][0] = fmaf(acc[j][0], a0, qsa_join3(ch[0], cl[0], cm[0]) * pinv[0]);
                acc[j][1] = fmaf(acc[j][1], a0, qsa_join3(ch[1], cl[1], cm[1]) * pinv[0]);
                if (gid + 8 < QSA_G) {
                    acc[j][2] = fmaf(acc[j][2], a1, qsa_join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, qsa_join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * QSA_CH + lane);
    }
    __syncthreads();

    const float l0 = M.lsum[gid];
    const float l1 = (gid + 8 < QSA_G) ? M.lsum[gid + 8] : 0.0f;
    const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#if QSA_I8V3_NANPROBE
    // bit0=q/qinv  bit1=acc  bit2=vscale  bit3=kscale  bit4=gate  bit5=lsum
    int fl = 0;
    if (!(qinv[0] == qinv[0]) || (gid + 8 < QSA_G && !(qinv[1] == qinv[1]))) fl |= 1;
    if (!(acc[0][0] == acc[0][0]) || !(acc[7][0] == acc[7][0]) || !(acc[0][3] == acc[0][3]))
        fl |= 2;
    if (!(M.sc[warp][1][0][lane] == M.sc[warp][1][0][lane])) fl |= 4;
    if (!(M.sc[warp][0][0][lane] == M.sc[warp][0][0][lane])) fl |= 8;
    if (!(l0 == l0)) fl |= 32;
    fl |= fl_rawq;
#endif
    const long long obase = (long long)qi * Hq * QSA_HD + (long long)kvh * QSA_G * QSA_HD;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = dim0 + 16 * tig + j;
        const int d1 = d0 + 8;
        const long long g0 = obase + (long long)gid * QSA_HD;
        const long long g1 = obase + (long long)(gid + 8) * QSA_HD;
        const __half* gp0 = gate + g0;
        const __half* gp1 = gate + g1;
#if QSA_I8V3_NANPROBE
        {
            const float gv0 = __half2float(gp0[d0]);
            const float gv1 = __half2float(gp0[d1]);
            if (!(gv0 == gv0) || !(gv1 == gv1)) fl |= 16;
            if (gid + 8 < QSA_G) {
                const float gv2 = __half2float(gp1[d0]);
                const float gv3 = __half2float(gp1[d1]);
                if (!(gv2 == gv2) || !(gv3 == gv3)) fl |= 16;
            }
        }
#endif
        out[g0 + d0] = __float2half((acc[j][0] * i0) / (1.0f + expf(-__half2float(gp0[d0]))));
        out[g0 + d1] = __float2half((acc[j][1] * i0) / (1.0f + expf(-__half2float(gp0[d1]))));
        if (gid + 8 < QSA_G) {
            out[g1 + d0] = __float2half((acc[j][2] * i1) / (1.0f + expf(-__half2float(gp1[d0]))));
            out[g1 + d1] = __float2half((acc[j][3] * i1) / (1.0f + expf(-__half2float(gp1[d1]))));
        }
    }
#if QSA_I8V3_NANPROBE
    if (fl) atomicOr(&dbg[0], fl);
    __syncthreads();
    if (tid == 0 && dbg[0] != 0 && atomicAdd(&dbg[1], 1) < 6) {
        // 第一个坏 cell：按 selection→block_table→phys 行回查 kscale/vscale 位型
        int bad_c = -1, bad_cell = -1, bad_phys = -1;
        unsigned short bsc = 0;
        for (int c = 0; c < n && c < W; ++c) {
            const int cell = selection[(long long)qi * W + c];
            if (cell < 0) continue;
            const int pg = cell / page;
            if (pg >= max_pages) {
                bad_c = c;
                bad_cell = cell;
                bad_phys = -2;
                break;
            }
            const int phys = __float2int_rn(block_table[(long long)req * max_pages + pg]);
            const long long row = (phys >= 0) ? ((long long)phys * page + (cell % page)) : -1;
            if (row < 0) {
                bad_c = c;
                bad_cell = cell;
                bad_phys = phys;
                break;
            }
            unsigned short s0 =
                *reinterpret_cast<const unsigned short*>(&kscale[(row * Hkv + kvh) * 8]);
            // f16 NaN 判据（不引 intrinsic）：阶码全 1 且尾数非 0。
            if ((s0 & 0x7c00u) == 0x7c00u && (s0 & 0x03ffu) != 0u) {
                bad_c = c;
                bad_cell = cell;
                bad_phys = phys;
                bsc = s0;
                break;
            }
        }
        const int sel0 = (n > 0) ? selection[(long long)qi * W] : -2;
        const int sel_last = (n > 0) ? selection[(long long)qi * W + n - 1] : -2;
        printf("[qsa-nan] qi=%d T=%d n=%d W=%d req=%d page=%d maxp=%d fl=%d lsum0=%08x acc0=%08x sel0=%d sellast=%d bad_c=%d cell=%d phys=%d ksc=%04x\\n",
               qi, T, n, W, req, page, max_pages, dbg[0], __float_as_int(l0), __float_as_int(acc[0][0]),
               sel0, sel_last, bad_c, bad_cell, bad_phys, (int)bsc);
        dbg[0] = 0;
    }
#endif
}
