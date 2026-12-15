// ============================================================================
// owl 基础算子族 —— **MoE grouped expert W4A8 GEMM**（sm86，2026-12-06）
//
// 语义（与 W4A16 逐字同式，只是 A 侧走 int8 张量核）：
//
//   y[t, r] = a_s[t] · Σ_g  s[r, g] · Σ_{k∈g} (q[r,k] - zp[r,g]) · a_i8[t,k]
//
//   - `w  [E·rows, cols/2] U8`：CT packed nibble（LSB = 偶数列），**布局与
//     W4A16 完全一致** —— 本档不需要任何权重重排；
//   - `s  [E·rows, cols/32] BF16`：per-(out, k32) 组缩放；
//   - `zp [E·ceil(rows/8), cols/32] U32`：每 word 沿 out 压 8 个 4-bit 零值；
//   - `a  [n, cols] I8` + `a_s [n] F32`：per-token int8 激活（absmax/127）；
//   - `y  [n, rows] F16`。
//
// ## 算术：为什么必须"per-group epilogue"
//
// int8 MMA 只能给出整数和 `Σ (q-zp)·a`；而 `s[r,g]` 沿 k 分组变化 ⇒ 不能像
// W8A8（per-row 权重缩放）那样收尾一次乘。本核按 **k32 一组**：
//   ① 组内零初始化 int32 累加器 → `mma.m16n8k32.s8.s8.s32`；
//   ② 立刻 `f32_acc += s[n,g] · i32_acc`（每元素一次 FMA）。
// 一组 8 发 mma 覆盖 8×(16×8×32)=32K MAC，epilogue 只有 32 个标量 FMA
// ⇒ 开销 <4%，换来的是 int8 张量核（sm86 上 f16 的 2×）。
//
// ## Tile / shared（与 W4A16 同几何，便于逐位对拍）
//   BM=64（4×m16）/ BN=128（8 warp × 16 列 = 2×n8）/ BK=64（2 个 k32 组）
//   A: int8 [2][BM][BK+16]；B: int8 [2][BN][BK+16]（解 nibble + 减 zp 后落盘）
//   s: 每 stage 两个组的 [BN] 浮点；out 与 A 的 shared 复用（同 W4A16 律）。
//
// ## A 行 / 收尾行映射（与 W4A16 同名同义）
//   `src_row`（gsrc）：A 行 r 读 `xe[src_row[m_base+r]]`，缩放取 `a_s[src_row]`；
//   `row_map`（scatter）：结果写到 `row_map[m]` 行。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define OWL_W8_BM 64
#define OWL_W8_BN 128
#define OWL_W8_BK 64
#define OWL_W8_A_STRIDE (OWL_W8_BK + 16)
#define OWL_W8_B_STRIDE (OWL_W8_BK + 16)
#define OWL_W8_M_TILES 4
#define OWL_W8_GROUP 32

// bf16 位型 → float（scale 文件里是 bf16；位精确）
__device__ __forceinline__ float owl_w8_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

__device__ __forceinline__ uint32_t owl_w8_ld4(const signed char* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// 16 B nibble（32 列）→ 32 个 int8 `(q - zp)`；LSB = 偶数列。
__device__ __forceinline__ void owl_w8_expand_group(
    const unsigned char* __restrict__ src, int zp, signed char* __restrict__ dst) {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int b = (int)src[j >> 1];
        const int nib = (j & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
        dst[j] = (signed char)(nib - zp);
    }
}

// 上一 tile 的 A/B 用寄存器先接住（隐藏全局延迟），tile 边界再落 shared。
struct OwlW8Stage {
    uint4 a;      // A: BM×BK/16 = 256 个 16B 块 ⇒ 每线程 1 块
    uint4 b;      // B: BN×(BK/32) = 256 个 16B nibble 块 ⇒ 每线程 1 块
    float s0;     // 本 stage 两个组里、本线程负责的那一项（BN×2 = 256）
    unsigned zp;  // B 展开用的 zp word（本线程那格）
};

__device__ __forceinline__ void owl_w8_load_stage(
    OwlW8Stage& st, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp,
    const signed char* __restrict__ x, const float* __restrict__ src_row,
    int rows, int cols, int groups, int m_base, int m_count, int block_n,
    int k0, int kt, int tid) {
    // ---- A：一行 16 个 int8（16 列）----
    {
        const int r = tid / (OWL_W8_BK / 16);
        const int j = tid % (OWL_W8_BK / 16);
        const bool ok = r < m_count && (j * 16 + 15) < kt;
        const int row = src_row ? (int)src_row[m_base + r] : (m_base + r);
        st.a = ok ? *reinterpret_cast<const uint4*>(x + (size_t)row * cols + k0 + j * 16)
                  : make_uint4(0, 0, 0, 0);
    }
    // ---- B：一格 = (n, 组内第 j 个 32 列) 的 16 B nibble ----
    {
        const int r = tid / (OWL_W8_BK / 32);
        const int j = tid % (OWL_W8_BK / 32);
        const int n = block_n + r;
        const int g = (k0 >> 5) + j;
        const bool ok = n < rows && (j * 32 + 31) < kt;
        st.b = ok ? *reinterpret_cast<const uint4*>(w + (size_t)n * (cols / 2) + g * 16)
                  : make_uint4(0, 0, 0, 0);
        st.zp = (n < rows) ? zp[(size_t)(n >> 3) * groups + g] : 0u;
        st.s0 = (n < rows) ? owl_w8_bf16_to_f(s[(size_t)n * groups + g]) : 0.0f;
    }
}

__device__ __forceinline__ void owl_w8_store_stage(
    const OwlW8Stage& st, signed char (*as)[OWL_W8_A_STRIDE],
    signed char (*bs)[OWL_W8_B_STRIDE], float (*ss)[OWL_W8_BN], int tid, int rows,
    int m_count, int block_n, int kt) {
    {
        const int r = tid / (OWL_W8_BK / 16);
        const int j = tid % (OWL_W8_BK / 16);
        const bool ok = r < m_count && (j * 16 + 15) < kt;
        const uint4 v = ok ? st.a : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&as[r][j * 16]) = v;
    }
    {
        const int r = tid / (OWL_W8_BK / 32);
        const int j = tid % (OWL_W8_BK / 32);
        const int n = block_n + r;
        signed char* d = &bs[r][j * 32];
        if (n < rows && (j * 32 + 31) < kt) {
            const int zpb = (int)((st.zp >> (4 * (n & 7))) & 0xFu);
            const unsigned char* src = reinterpret_cast<const unsigned char*>(&st.b);
            owl_w8_expand_group(src, zpb, d);
        } else {
#pragma unroll
            for (int q = 0; q < 32; ++q) d[q] = 0;
        }
    }
    {
        // 与 `owl_w8_load_stage` 的 B 映射严格同序：tid = r*2 + j
        // （r = 本 block 内的 n 下标，j = tile 内第几个 k32 组）。
        const int j = tid & 1;
        const int r = tid >> 1;
        ss[j][r] = st.s0;
    }
}

// A int8 + B int8（已减 zp）→ per-k32 组 epilogue 的 f32 累加。
static __device__ __forceinline__ void owl_w4a8_tile_body(
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp, const signed char* __restrict__ x,
    const float* __restrict__ xs, int rows, int cols, int groups, int m_base,
    int m_count, int block_n, __half* __restrict__ y,
    const unsigned* __restrict__ row_map, const float* __restrict__ src_row) {
    __shared__ union {
        signed char a[2][OWL_W8_BM][OWL_W8_A_STRIDE];
        __half o[OWL_W8_BM][OWL_W8_BN];
    } sh;
    __shared__ signed char bs[2][OWL_W8_BN][OWL_W8_B_STRIDE];
    __shared__ float ss[2][2][OWL_W8_BN];

    if (blockDim.x != OWL_W8_BN * 2 || cols % OWL_W8_BK != 0) {
        // 结构契约：256 线程（BN×2 个 16B 装载口）；cols 必须 64 对齐。
        return;
    }
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int warp_off_n = warp * 16;

    float acc[OWL_W8_M_TILES][2][4] = {};

    int kt0 = cols;
    if (kt0 > OWL_W8_BK) kt0 = OWL_W8_BK;
    {
        OwlW8Stage st;
        owl_w8_load_stage(st, w, s, zp, x, src_row, rows, cols, groups, m_base, m_count,
                          block_n, 0, kt0, tid);
        owl_w8_store_stage(st, sh.a[0], bs[0], ss[0], tid, rows, m_count, block_n, kt0);
    }

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_W8_BK) {
        int kt = cols - k0;
        if (kt > OWL_W8_BK) kt = OWL_W8_BK;

        __syncthreads();

        // 下一 tile 先取到寄存器（全局延迟藏在本次计算后面）。
        const int next = k0 + OWL_W8_BK;
        OwlW8Stage nst;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_W8_BK) nkt = OWL_W8_BK;
            owl_w8_load_stage(nst, w, s, zp, x, src_row, rows, cols, groups, m_base,
                              m_count, block_n, next, nkt, tid);
        }

        // ---- 本 tile：每 32 列（一个 k32 组）一次 int32 MMA + f32 epilogue ----
        for (int kk = 0; kk < kt; kk += 32) {
            const int jg = kk >> 5;
            const int n0 = warp_off_n + g;  // B fragment 的列（本 lane 持有）
            // **epilogue 的 scale 必须按输出列取**（C fragment 的列由 t4 定，
            // 不是本 lane 的 B 列）—— 这是 W4A8 与 W4A16 的唯一算术差异点：
            // W4A16 在 B 反量化时就把 scale 贴到 B 值上，所以没有这层映射。
            const int c0 = warp_off_n + t4 * 2;
            const int c1 = c0 + 8;
            const float e00 = ss[stage][jg][c0];
            const float e01 = ss[stage][jg][c0 + 1];
            const float e10 = ss[stage][jg][c1];
            const float e11 = ss[stage][jg][c1 + 1];

            uint32_t b0[2], b1[2];
            b0[0] = owl_w8_ld4(&bs[stage][n0][kk + t4 * 4]);
            b0[1] = owl_w8_ld4(&bs[stage][n0][kk + 16 + t4 * 4]);
            b1[0] = owl_w8_ld4(&bs[stage][n0 + 8][kk + t4 * 4]);
            b1[1] = owl_w8_ld4(&bs[stage][n0 + 8][kk + 16 + t4 * 4]);

#pragma unroll
            for (int mt = 0; mt < OWL_W8_M_TILES; ++mt) {
                if (mt * 16 >= m_count) continue;
                uint32_t a[4];
                a[0] = owl_w8_ld4(&sh.a[stage][mt * 16 + g][kk + t4 * 4]);
                a[1] = owl_w8_ld4(&sh.a[stage][mt * 16 + g + 8][kk + t4 * 4]);
                a[2] = owl_w8_ld4(&sh.a[stage][mt * 16 + g][kk + 16 + t4 * 4]);
                a[3] = owl_w8_ld4(&sh.a[stage][mt * 16 + g + 8][kk + 16 + t4 * 4]);
                int c0[4] = {0, 0, 0, 0};
                int c1[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0[0]), "+r"(c0[1]), "+r"(c0[2]), "+r"(c0[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0[0]), "r"(b0[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c1[0]), "+r"(c1[1]), "+r"(c1[2]), "+r"(c1[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b1[0]), "r"(b1[1]));
                // C fragment: c[0..1] = 行 m、列 2t4 / 2t4+1；c[2..3] = 行 m+8。
                acc[mt][0][0] += e00 * (float)c0[0];
                acc[mt][0][1] += e01 * (float)c0[1];
                acc[mt][0][2] += e00 * (float)c0[2];
                acc[mt][0][3] += e01 * (float)c0[3];
                acc[mt][1][0] += e10 * (float)c1[0];
                acc[mt][1][1] += e11 * (float)c1[1];
                acc[mt][1][2] += e10 * (float)c1[2];
                acc[mt][1][3] += e11 * (float)c1[3];
            }
        }

        __syncthreads();
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_W8_BK) nkt = OWL_W8_BK;
            owl_w8_store_stage(nst, sh.a[stage ^ 1], bs[stage ^ 1], ss[stage ^ 1], tid, rows,
                               m_count, block_n, nkt);
        }
        stage ^= 1;
    }

    // 收尾：乘 per-token 激活缩放，写 f16（shared 复用与 W4A16 同律）。
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < OWL_W8_M_TILES; ++mt) {
        const int t0 = mt * 16 + g;
        const int t1 = t0 + 8;
        const float a0 = (t0 < m_count)
                             ? xs[src_row ? (int)src_row[m_base + t0] : (m_base + t0)]
                             : 0.0f;
        const float a1 = (t1 < m_count)
                             ? xs[src_row ? (int)src_row[m_base + t1] : (m_base + t1)]
                             : 0.0f;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const int col = warp_off_n + seg * 8 + t4 * 2;
            if (t0 < m_count) {
                sh.o[t0][col] = __float2half(acc[mt][seg][0] * a0);
                sh.o[t0][col + 1] = __float2half(acc[mt][seg][1] * a0);
            }
            if (t1 < m_count) {
                sh.o[t1][col] = __float2half(acc[mt][seg][2] * a1);
                sh.o[t1][col + 1] = __float2half(acc[mt][seg][3] * a1);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_W8_BM * OWL_W8_BN; idx += (int)blockDim.x) {
        const int t = idx / OWL_W8_BN;
        const int col = idx % OWL_W8_BN;
        const int m = m_base + t;
        const int n = block_n + col;
        if (t < m_count && n < rows) {
            const size_t dst = row_map ? (size_t)row_map[m] : (size_t)m;
            y[dst * rows + n] = sh.o[t][col];
        }
    }
    __syncthreads();
}

/// `off[E+1]` 分组的 W4A8 GEMM（与 W4A16 同 wrapper）。
extern "C" __global__ void owl_moe_expert_gemm_w4a8_f16(
    const signed char* __restrict__ xe, const float* __restrict__ xs,
    const float* __restrict__ off, const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s, const unsigned* __restrict__ zp, const int n,
    const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map, const float* __restrict__ src_row,
    __half* __restrict__ ye, const int scatter, const int gsrc) {
    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const int block_n = (int)blockIdx.x * OWL_W8_BN;
    for (int m = start; m < stop; m += OWL_W8_BM) {
        const int cnt = min(OWL_W8_BM, stop - m);
        owl_w4a8_tile_body(we, se, ze, xe, xs, rows, cols, groups, m, cnt, block_n, ye,
                           scatter ? row_map : nullptr, gsrc ? src_row : nullptr);
    }
}

// ---------------------------------------------------------------------------
// per-token int8 激活量化（MoE 用；**无全局因子** —— 与 dense W4A8 的
// `quant_int8_row` 同量化式，只是不需要 marlin 的 int16 归一化因子）。
//   q[t,k] = cvt.rni.sat.s8(x[t,k] · 127/absmax_t)；scale[t] = absmax_t/127
// ---------------------------------------------------------------------------
extern "C" __global__ void owl_moe_quant_i8_row_f16(
    const __half* __restrict__ x, int rows, int cols, float* __restrict__ scales,
    signed char* __restrict__ q) {
    __shared__ float red[32];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float amax = 0.0f;
    for (int k = tid; k < cols; k += (int)blockDim.x) {
        amax = fmaxf(amax, fabsf(__half2float(x[(size_t)row * cols + k])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    const float absmax = red[0];
    const float scale = fmaxf(absmax / 127.0f, 1e-6f);
    const float inv = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;
    if (tid == 0) scales[row] = scale;
    for (int k = tid; k < cols; k += (int)blockDim.x) {
        float v = __half2float(x[(size_t)row * cols + k]) * inv;
        v = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        q[(size_t)row * cols + k] = (signed char)(int)v;
    }
}

// ── map 版（2026-12-20）：只量化 bounds 覆盖的行（ring/wave 批量）──
// 旧形每批都量化整张 [n, cols]（8192×512 × 3 波 = 12.6M 元素/层，占
// compute 流 ~1.4ms/层）。先一发单 CTA 把 bounds 邻域写成 U8 mask[n]，
// 再按 row mask 早退，只对有效行做逐位相同的行量化。
extern "C" __global__ void owl_moe_quant_rowmask_u8(
    const float* __restrict__ bounds,    // [2*slots]
    const unsigned* __restrict__ slot_map, // [slots]
    unsigned char* __restrict__ mask,    // [n]
    const int n, const int slots) {
    (void)slot_map;
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < n; i += (int)blockDim.x) mask[i] = 0u;
    __syncthreads();
    for (int s = 0; s < slots; ++s) {
        int start = (int)bounds[2 * s];
        int end = (int)bounds[2 * s + 1];
        if (start < 0) start = 0;
        if (end > n) end = n;
        for (int i = start + tid; i < end; i += (int)blockDim.x) mask[i] = 1u;
    }
}

extern "C" __global__ void owl_moe_quant_i8_row_map_f16(
    const __half* __restrict__ x, int rows, int cols,
    const unsigned char* __restrict__ mask,
    float* __restrict__ scales, signed char* __restrict__ q) {
    __shared__ float red[32];
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    if (mask[row] == 0u) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float amax = 0.0f;
    for (int k = tid; k < cols; k += (int)blockDim.x) {
        amax = fmaxf(amax, fabsf(__half2float(x[(size_t)row * cols + k])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    const float absmax = red[0];
    const float scale = fmaxf(absmax / 127.0f, 1e-6f);
    const float inv = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;
    if (tid == 0) scales[row] = scale;
    for (int k = tid; k < cols; k += (int)blockDim.x) {
        float v = __half2float(x[(size_t)row * cols + k]) * inv;
        v = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        q[(size_t)row * cols + k] = (signed char)(int)v;
    }
}
