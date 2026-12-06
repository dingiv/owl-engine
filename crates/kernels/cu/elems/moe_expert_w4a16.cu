// ============================================================================
// owl 基础算子族 —— **MoE grouped expert W4A16 GEMM**（sm86，2026-12-05）
//
// 语义（AWQ-INT4 / compressed-tensors pack-quantized，g32 非对称）:
//
//   y[t, r] = Σ_k  (q[r,k] - zp[r, k/32]) · s[r, k/32] · x[t,k]
//
//   - `w  [E·rows, cols/2] U8`：每字节两个 nibble（LSB = 偶数列）。
//     CT `pack_to_int32` 的落盘 nibble = **无符号 q**（0..15；量化器存的
//     `q-8` 已被 +8 offset 抵消）⇒ 解码就是 nibble 本身；
//   - `s  [E·rows, cols/32] BF16`：per-(out, k32) 组缩放；
//   - `zp [E·ceil(rows/8), cols/32] U32`：每 word 沿 out 压 8 个 int4
//     （无符号 zp，LSB 先）；
//   - `x  [n, cols] F16`（dispatch 序），`y [n, rows] F16`。
//
// 与 `gemm_f8w_a16_tc.cu` 的 grouped 核同构：
//   grid = (ceil(rows/128), E)，blockIdx.y = expert，token 段由
//   `off[e]..off[e+1]` 在设备上取（块内按 BM=64 循环）。
//   差别只在 B 侧：4bit 载入 + per-(row, k32) 反量化（e4m3 块缩放 → g32）。
//
// ## 反量化位置
// BK=64 覆盖两个 k32 组 ⇒ 每个 k-tile 预取 `[2][BN]` 的 (scale, zp) 到
// shared（256 项），fragment 组装处做 `(q - zp) · s` 后进 MMA。
// A 侧仍是 f16（**不做 int8 激活**；W4A8 臂留给后续，本核 = W4A16）。
//
// ## Tile
//   BM=64（4×m16）/ BN=128（8 warp × 16 行 = 2 个 n8 段）/ BK=64 + 双缓冲。
//   约束：`cols % 64 == 0`、`rows % 8 == 0`、`cols % 32 == 0`。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define OWL_W4MT_BM 16
#define OWL_W4MT_BK 64
#define OWL_W4MT_A_STRIDE (OWL_W4MT_BK + 8)
#define OWL_W4MT_B_STRIDE (OWL_W4MT_BK / 2 + 16)
#define OWL_W4MT_BN 128
#define OWL_W4MT_M_TILES 1
#define OWL_W4MT_GROUP 32

// bf16 位型 → float（scale 文件里是 bf16；不做舍入，位精确）
__device__ __forceinline__ float owl_w4_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// 一个字节的两个 nibble → half2，**已乘组缩放**：
//   值 = (q - zp) · s，q/zp 都是落盘的无符号 nibble（0..15）。
__device__ __forceinline__ unsigned int owl_w4_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

// ── cp.async 16B（valid=false 时 src-size=0 ⇒ 零填充）────────────────────
__device__ __forceinline__ void owl_w4_cp_async_16(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(sz));
#else
    uint4 v = {0, 0, 0, 0};
    if (valid) v = *reinterpret_cast<const uint4*>(src);
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void owl_w4_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void owl_w4_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

// A tile（f16）+ B tile（nibble）+ 本 tile 两个 k32 组的 (scale, zp)。
template <typename T>
__device__ __forceinline__ void owl_w4_load_tile(
    T (*as)[OWL_W4MT_A_STRIDE],
    unsigned char (*bs)[OWL_W4MT_B_STRIDE],
    float (*ss)[OWL_W4MT_BN],
    unsigned char (*zz)[OWL_W4MT_BN],
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ sc,
    const unsigned* __restrict__ zp,
    const T* __restrict__ x,
    int rows, int cols, int groups,
    int m_base, int m_count, int block_n, int k0, int kt,
    int tid, int nthreads,
    // **A 行来源映射**（可空;刀 A）：非空时 A 行 r 读 `x[src_row[m_base+r]]` ——
    // 即把 gather 折进 GEMM（省一发核 + 一个 [n,H] 打包缓冲）。
    const float* __restrict__ src_row) {
    // A：BM 行 × (BK/8) 个 16B 块（f16 = 8 元素 / 16B）
    for (int idx = tid; idx < OWL_W4MT_BM * (OWL_W4MT_BK / 8); idx += nthreads) {
        const int r = idx / (OWL_W4MT_BK / 8);
        const int j = idx % (OWL_W4MT_BK / 8);
        const bool ok = r < m_count && (j * 8 + 7) < kt;
        const size_t arow = src_row ? (size_t)(int)src_row[m_base + r] : (size_t)(m_base + r);
        const T* src = ok ? x + arow * (size_t)cols + k0 + j * 8 : x;
        owl_w4_cp_async_16(&as[r][j * 8], src, ok);
    }
    // B：BN 行 × (BK/2) 字节 = 2 个 16B 块（每 16B = 32 个 nibble = 32 列）
    for (int idx = tid; idx < OWL_W4MT_BN * (OWL_W4MT_BK / 32); idx += nthreads) {
        const int r = idx / (OWL_W4MT_BK / 32);
        const int j = idx % (OWL_W4MT_BK / 32);
        const int n = block_n + r;
        const bool ok = n < rows && (j * 32 + 31) < kt;
        const unsigned char* src = ok ? w + (size_t)n * (cols / 2) + k0 / 2 + j * 16 : w;
        owl_w4_cp_async_16(&bs[r][j * 16], src, ok);
    }
    // scale / zp：本 tile 的两个 k32 组（k0 是 64 的整倍 ⇒ 组对齐）
    const int g0 = k0 / OWL_W4MT_GROUP;
    for (int idx = tid; idx < (OWL_W4MT_BK / 32) * OWL_W4MT_BN; idx += nthreads) {
        const int g = idx / OWL_W4MT_BN;
        const int r = idx % OWL_W4MT_BN;
        const int n = block_n + r;
        if (n < rows) {
            ss[g][r] = owl_w4_bf16_to_f(sc[(size_t)n * groups + g0 + g]);
            const unsigned word = zp[(size_t)(n >> 3) * groups + g0 + g];
            zz[g][r] = (unsigned char)((word >> (4 * (n & 7))) & 0xFu);
        } else {
            ss[g][r] = 0.0f;
            zz[g][r] = 0;
        }
    }
    owl_w4_cp_commit();
}

template <typename T>
__device__ __forceinline__ void owl_w4a16_tile_body(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ s,
    const unsigned* __restrict__ zp,
    const T* __restrict__ x,
    int rows, int cols, int groups,
    int m_base, int m_count, int block_n,
    T* __restrict__ y,
    // **收尾行映射**（可空）：非空时把 dispatch 行 m 写到 `row_map[m]` 行 ——
    // 即把 unpermute 折进 GEMM 收尾（刀 A；2026-12-06）。空 = 原样（同块序）。
    const unsigned* __restrict__ row_map,
    // **A 行来源映射**（可空）：非空时 A 行读 `x[src_row[m]]`（gather 折进来）。
    const float* __restrict__ src_row) {
    __shared__ union {
        T a[2][OWL_W4MT_BM][OWL_W4MT_A_STRIDE];
        T o[OWL_W4MT_BM][OWL_W4MT_BN];
    } sc;
    __shared__ unsigned char bs[2][OWL_W4MT_BN][OWL_W4MT_B_STRIDE];
    // scale/zp 也**按 stage 双缓冲**：下一 tile 的 load 在当前 tile 的 MMA
    // 之前就发出（cp.async 异步但这两个数组是同步写），单缓冲会被覆写。
    __shared__ float ss[2][2][OWL_W4MT_BN];
    __shared__ unsigned char zz[2][2][OWL_W4MT_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int warp_off_n = warp * 16;

    float c[OWL_W4MT_M_TILES][2][4] = {};

    int kt0 = cols;
    if (kt0 > OWL_W4MT_BK) kt0 = OWL_W4MT_BK;
    owl_w4_load_tile<T>(sc.a[0], bs[0], ss[0], zz[0], w, s, zp, x, rows, cols, groups, m_base,
                        m_count, block_n, 0, kt0, tid, (int)blockDim.x, src_row);

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_W4MT_BK) {
        int kt = cols - k0;
        if (kt > OWL_W4MT_BK) kt = OWL_W4MT_BK;

        owl_w4_cp_wait();
        __syncthreads();

        const int next = k0 + OWL_W4MT_BK;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_W4MT_BK) nkt = OWL_W4MT_BK;
            owl_w4_load_tile<T>(sc.a[stage ^ 1], bs[stage ^ 1], ss[stage ^ 1], zz[stage ^ 1],
                                w, s, zp, x, rows, cols, groups, m_base,
                                m_count, block_n, next, nkt, tid, (int)blockDim.x, src_row);
        }

        for (int kk = 0; kk < kt; kk += 16) {
            const int qg = kk >> 5;  // 本 k16 落在 tile 内第几个 k32 组（0/1）
            // B fragment 与 M tile 无关 ⇒ 每 k16 步解包一次，4 个 M tile 共用。
            const int bn0 = warp_off_n + g;
            const int bn1 = bn0 + 8;
            const unsigned char* p0 = &bs[stage][bn0][kk / 2 + t4];
            const unsigned char* p1 = &bs[stage][bn1][kk / 2 + t4];
            const float s0 = ss[stage][qg][bn0];
            const float s1 = ss[stage][qg][bn1];
            const int z0 = (int)zz[stage][qg][bn0];
            const int z1 = (int)zz[stage][qg][bn1];
            const uint32_t b00 = owl_w4_pair(p0, s0, z0);
            const uint32_t b01 = owl_w4_pair(p0 + 4, s0, z0);
            const uint32_t b10 = owl_w4_pair(p1, s1, z1);
            const uint32_t b11 = owl_w4_pair(p1 + 4, s1, z1);
#pragma unroll
            for (int mt = 0; mt < OWL_W4MT_M_TILES; ++mt) {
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
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mt][0][0]), "+f"(c[mt][0][1]), "+f"(c[mt][0][2]),
                      "+f"(c[mt][0][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[mt][1][0]), "+f"(c[mt][1][1]), "+f"(c[mt][1][2]),
                      "+f"(c[mt][1][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10), "r"(b11));
            }
        }
        stage ^= 1;
    }

    // 收齐 MMA 读再复用同一块 shared 写 out（与 FP8 版同律）。
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < OWL_W4MT_M_TILES; ++mt) {
        const int t0 = mt * 16 + g;
        const int t1 = t0 + 8;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const int col = warp_off_n + seg * 8 + t4 * 2;
            if (t0 < m_count) {
                sc.o[t0][col] = __float2half(c[mt][seg][0]);
                sc.o[t0][col + 1] = __float2half(c[mt][seg][1]);
            }
            if (t1 < m_count) {
                sc.o[t1][col] = __float2half(c[mt][seg][2]);
                sc.o[t1][col + 1] = __float2half(c[mt][seg][3]);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_W4MT_BM * OWL_W4MT_BN; idx += (int)blockDim.x) {
        const int t = idx / OWL_W4MT_BN;
        const int col = idx % OWL_W4MT_BN;
        const int m = m_base + t;
        const int n = block_n + col;
        if (t < m_count && n < rows) {
            const size_t dst =
                row_map ? (size_t)row_map[m] : (size_t)m;
            y[dst * rows + n] = sc.o[t][col];
        }
    }
    __syncthreads();
}

extern "C" __global__ void owl_moe_expert_gemm_w4a16_f16(
    const __half* __restrict__ xe,        // [n, cols]
    const float* __restrict__ off,        // [E+1]
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups] int4-packed
    const int n, const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map,  // 收尾行映射（scatter=0 时不读）
    const float* __restrict__ src_row,    // A 行来源映射（gsrc=0 时不读）
    __half* __restrict__ ye,              // [n, rows]（scatter=1 时 = entry 序）
    const int scatter, const int gsrc) {
    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const int block_n = (int)blockIdx.x * OWL_W4MT_BN;
    for (int m = start; m < stop; m += OWL_W4MT_BM) {
        const int cnt = min(OWL_W4MT_BM, stop - m);
        owl_w4a16_tile_body<__half>(we, se, ze, xe, rows, cols, groups, m, cnt, block_n, ye,
                                    scatter ? row_map : nullptr,
                                    gsrc ? src_row : nullptr);
    }
}

// ============================================================================
// **两波 GEMM（命中/缺失分离；2026-12-05 刀 B）**
//
// 旧形态：一条 GEMM 覆盖全部 K 槽 ⇒ 必须等 miss 的 copy 全部完成才能开算。
// 本档：`bounds[2n]` = 每波每行的 [start,end)（不是前缀和！槽可以不相邻），
// `slot_map[n]` = 波内第 y 行对应的**槽号**（权重 B 的寻址用它）。
// ⇒ 命中波（权重已在 VRAM）可以先算，miss 波等 copy 完成后再算。
//
// 与 `owl_moe_expert_gemm_w4a16_f16` 逐元素同算术（同一 tile body、同一
// scale/zp 解码），只是寻址改由 bounds/slot_map 给出；K=E 档不选本档。
extern "C" __global__ void owl_moe_expert_gemm_w4a16_map_f16(
    const __half* __restrict__ xe,        // [n, cols]
    const float* __restrict__ bounds,     // [2*waves] 每行 [start,end)（小整数，f32 精确）
    const unsigned char* __restrict__ w,  // [E*rows, cols/2] nibble
    const unsigned short* __restrict__ s, // [E*rows, groups] bf16
    const unsigned* __restrict__ zp,      // [E*ceil(rows/8), groups] int4-packed
    const unsigned* __restrict__ slot_map,// [waves] 波内行 → 槽号
    const int n, const int rows, const int cols, const int groups, const int e,
    const unsigned* __restrict__ row_map,  // 收尾行映射（scatter=0 时不读）
    const float* __restrict__ src_row,    // A 行来源映射（gsrc=0 时不读）
    __half* __restrict__ ye,              // [n, rows]（scatter=1 时 = entry 序）
    const int scatter, const int gsrc) {
    const int y = (int)blockIdx.y;
    const int ex = (int)slot_map[y];
    if (ex >= e) return;
    const int start = (int)bounds[2 * y];
    const int end = (int)bounds[2 * y + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const unsigned char* we = w + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* se = s + (size_t)ex * rows * (size_t)groups;
    const unsigned* ze = zp + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const int block_n = (int)blockIdx.x * OWL_W4MT_BN;
    for (int m = start; m < stop; m += OWL_W4MT_BM) {
        const int cnt = min(OWL_W4MT_BM, stop - m);
        owl_w4a16_tile_body<__half>(we, se, ze, xe, rows, cols, groups, m, cnt, block_n, ye,
                                    scatter ? row_map : nullptr,
                                    gsrc ? src_row : nullptr);
    }
}

// ============================================================================
// **波划分**（刀 B）：从 plan（miss 的 (expert, slot) 对）+ 有序槽偏移，
// 把 K 个槽拆成互不相交的两波（hit / miss），各自给出
// `slots[n]` + `bounds[2n]` + `n`。
//
// `off[K+1]` 是 dispatch 序的前缀和（槽 s 的行区间 = [off[s], off[s+1])）；
// 本核把它转成**按波的逐行边界**（槽不相邻也成立）。
// 一个 block（K ≤ 1024）足够：miss 标记 O(K)，两段填充各 O(K)。
extern "C" __global__ void owl_moe_wave_split(
    const unsigned* __restrict__ plan,       // [2K] miss: (expert, slot)
    const unsigned* __restrict__ plan_count, // [1]
    const float* __restrict__ off,           // [K+1]
    unsigned* __restrict__ hit_slots,        // [K]
    float* __restrict__ hit_bounds,          // [2K]
    unsigned* __restrict__ n_hit,            // [1]
    unsigned* __restrict__ miss_slots,       // [K]
    float* __restrict__ miss_bounds,         // [2K]
    unsigned* __restrict__ n_miss,           // [1]
    int k) {
    extern __shared__ unsigned char smem[];
    unsigned char* is_miss = smem;            // [k]
    for (int s = (int)threadIdx.x; s < k; s += (int)blockDim.x) {
        is_miss[s] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int c = (int)plan_count[0];
        for (int i = 0; i < c; ++i) {
            const int s = (int)plan[2 * i + 1];
            if (s >= 0 && s < k) {
                is_miss[s] = 1;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int h = 0, m = 0;
        for (int s = 0; s < k; ++s) {
            const int start = (int)off[s];
            const int end = (s + 1 <= k) ? (int)off[s + 1] : start;
            if (!is_miss[s]) {
                hit_slots[h] = (unsigned)s;
                hit_bounds[2 * h] = (float)start;
                hit_bounds[2 * h + 1] = (float)end;
                ++h;
            }
        }
        for (int s = 0; s < k; ++s) {
            const int start = (int)off[s];
            const int end = (s + 1 <= k) ? (int)off[s + 1] : start;
            if (is_miss[s]) {
                miss_slots[m] = (unsigned)s;
                miss_bounds[2 * m] = (float)start;
                miss_bounds[2 * m + 1] = (float)end;
                ++m;
            }
        }
        n_hit[0] = (unsigned)h;
        n_miss[0] = (unsigned)m;
        // **尾部清零**:map GEMM 的发散 grid 恒取 K 行(波数在发射期定死),
        // 不收口的行必须是**空区间** —— 否则上一 chunk 的残留 bounds 会让
        // 核把同一批行算两遍(命中波/缺失波互相写穿)。O(K),一块核内。
        for (int y = h; y < k; ++y) {
            hit_bounds[2 * y] = 0.0f;
            hit_bounds[2 * y + 1] = 0.0f;
        }
        for (int y = m; y < k; ++y) {
            miss_bounds[2 * y] = 0.0f;
            miss_bounds[2 * y + 1] = 0.0f;
        }
    }
}
