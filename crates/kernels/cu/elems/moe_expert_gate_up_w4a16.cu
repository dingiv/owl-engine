// ============================================================================
// owl 基础算子族 —— **MoE expert gate+up+SiLU 单核融合**（2026-12-06）
//
// 语义（AWQ-INT4 / pack-quantized g32 非对称）:
//   h[e,t,r] = silu(gate_e[t,r]) ⊙ up_e[t,r]
//   gate/up 都是 W4A16；输出只有 [n, I]，不再落 gate/up 两份全局中间。
//
// 与 `moe_expert_w4a16.cu` 的 grouped GEMM 同算术、同 B 侧解码：
//   - 同一 expert、同一 block_n 的 gate/up 两个权重 tile 在同一次 K 循环里
//     解码；A tile 只搬一次；
//   - 结束时 c_gate/c_up 先各自铸 F16（与分开两核 + silu_and_mul 的边界
//     逐位一致），再用 float 做 `g/(1+exp(-g))*up`。
//
// Tile（只服务 verify T<=16；纯 decode 仍走 GEMV）:
//   BM=32（2×m16，T<=16）、BN=64（4 warp × 16 行）、BK=128 双缓冲。
//   grid = (ceil(rows/64), E)，block 128。
//   shared ≈ A 17.4KB + 2×B 20.5KB + scales/zp 2.5KB ≈ 40KB < 48KB。
//
// 2026-12-05 结构修：旧 BN=128/BK=64 只有 `ceil(I/128)*E` 个 CTA
// （Qwen4 I=512/E=8 ⇒ 32 CTA，76 SM 只开 42%），且每行只有 32B 连续
// 权重（2×16B）⇒ 全局 32B sector 命中率低。改 BN=64/BK=128 后
// CTA 数 ×2（64 个）且每行 64B 连续，读带宽与占用同时抬。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define OWL_GU_BM 16
#define OWL_GU_BK 128
#define OWL_GU_A_STRIDE (OWL_GU_BK + 8)
#define OWL_GU_B_STRIDE (OWL_GU_BK / 2 + 16)
// **每 warp 的 n8 tile 数**（2026-12-08 实验闸）：BN = 4 warps × 8 × NW。
// NW=1 = 现役（BN=32）；NW=2/4 用同一份 A 覆盖 64/128 个输出行 ⇒ A 重读 ÷2/÷4，
// 且 mma 数同比例涨（同一比喻：B 字节与 mma 同向涨，A 只摊薄）⇒
// “NW 翻倍后每发是 2×（mma/带宽主导）还是 ≈1×（装载延迟主导）”直接把瓶颈摊开。
#ifndef OWL_GU_NW
#define OWL_GU_NW 1
#endif
// **每 CTA 的 warps**（2026-12-08 实验闸，缺省 4 = 现役）：BN = WARPS × 8 × NW。
// 作用不是“多算”，而是提高每 SM 的 warp 数 ⇒ 同时飞出的 cp.async 请求变多。
#ifndef OWL_GU_WARPS
#define OWL_GU_WARPS 4
#endif
// 消融闸（只在基准里开；生产恒为 0）：
//   OWL_GU_NOMMA=1 → 把 2 条 mma 换成 2 条依赖同批操作数的 f32 加（保留全部取数/展开）
//   OWL_GU_NOB=1   → 跳过 B（权重 nibble）的 cp.async，只留 A 与 scale/zp
#ifndef OWL_GU_NOMMA
#define OWL_GU_NOMMA 0
#endif
#ifndef OWL_GU_NOB
#define OWL_GU_NOB 0
#endif
#ifndef OWL_GU_NOA
#define OWL_GU_NOA 0
#endif
#define OWL_GU_BN (8 * OWL_GU_NW * OWL_GU_WARPS)

// mma 消融闸：NOMMA=1 时用 4 条 f32 加（依赖同一批操作数）替掉 mma，
// 保留 A-fragment / 权重展开 / 地址计算的全部数据流 ⇒ 时间差就是张量核的代价。
#if OWL_GU_NOMMA
#define OWL_GU_HMMA(cc, aa, bb0, bb1)                     \
    (cc)[0] += __uint_as_float((aa)[0] ^ (bb0) ^ (bb1));  \
    (cc)[1] += __uint_as_float((aa)[1] ^ (bb0) ^ (bb1));  \
    (cc)[2] += __uint_as_float((aa)[2] ^ (bb0) ^ (bb1));  \
    (cc)[3] += __uint_as_float((aa)[3] ^ (bb0) ^ (bb1));
#else
#define OWL_GU_HMMA(cc, aa, bb0, bb1)                                          \
    asm volatile(                                                             \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "                  \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"             \
        : "+f"((cc)[0]), "+f"((cc)[1]), "+f"((cc)[2]), "+f"((cc)[3])         \
        : "r"((aa)[0]), "r"((aa)[1]), "r"((aa)[2]), "r"((aa)[3]),           \
          "r"(bb0), "r"(bb1));
#endif
// A 直读开关（2026-12-08 实测：**缺省关**）——A 全在 L1/L2，但直读跨 8 行/4 KB stride
// 被 rows/BN=16 个 CTA 重读），staging 只白占 8.7 KB smem ⇒ 占用率 2→3 CTA/SM。
// **流水级数**（2026-12-08）：2 = 现状；3/4 = 更多在飞字节（Strata moe_mma.cuh：
// “下一 tile 的原始权重取进寄存器，同时张量核跑当前 tile”）。smem 线性涨。
#ifndef OWL_GU_STAGES
#define OWL_GU_STAGES 2
#endif
#ifndef OWL_GU_A_GLOBAL
#define OWL_GU_A_GLOBAL 0
#endif
#define OWL_GU_M_TILES 1
#define OWL_GU_GROUP 32

__device__ __forceinline__ float owl_gu_bf16_to_f(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

__device__ __forceinline__ unsigned int owl_gu_pair(
    const unsigned char* p, float s, int zp) {
    const int b = (int)(*p);
    const int q0 = ((b & 0xF) - zp);
    const int q1 = (((b >> 4) & 0xF) - zp);
    const __half2 o = __floats2half2_rn((float)q0 * s, (float)q1 * s);
    return *reinterpret_cast<const unsigned int*>(&o);
}

__device__ __forceinline__ void owl_gu_cp_async_16(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ void owl_gu_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
template <int N>
__device__ __forceinline__ void owl_gu_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

template <typename T>
__device__ __forceinline__ void owl_gu_load_tile(
    T (*as)[OWL_GU_A_STRIDE],
    unsigned char (*bs0)[OWL_GU_B_STRIDE],
    unsigned char (*bs1)[OWL_GU_B_STRIDE],
    float (*ss0)[OWL_GU_BN], unsigned char (*zz0)[OWL_GU_BN],
    float (*ss1)[OWL_GU_BN], unsigned char (*zz1)[OWL_GU_BN],
    const unsigned char* __restrict__ w0,
    const unsigned short* __restrict__ sc0,
    const unsigned* __restrict__ zp0,
    const unsigned char* __restrict__ w1,
    const unsigned short* __restrict__ sc1,
    const unsigned* __restrict__ zp1,
    const T* __restrict__ x,
    int rows, int cols, int groups,
    int m_base, int m_count, int block_n, int k0, int kt,
    int tid, int nthreads) {
#if !OWL_GU_A_GLOBAL && !OWL_GU_NOA
    // A：BM 行 × 8 个 16B 块（f16 = 8 元素 / 16B）
    for (int idx = tid; idx < OWL_GU_BM * (OWL_GU_BK / 8); idx += nthreads) {
        const int r = idx / (OWL_GU_BK / 8);
        const int j = idx % (OWL_GU_BK / 8);
        const bool ok = r < m_count && (j * 8 + 7) < kt;
        const T* src = ok ? x + (size_t)(m_base + r) * cols + k0 + j * 8 : x;
        owl_gu_cp_async_16(&as[r][j * 8], src, ok);
    }
#else
    (void)as; (void)m_count; (void)x;
#endif
    // 两个 B 矩阵各 BN 行 × 2 个 16B 块（每 16B = 32 nibble）
#if OWL_GU_NOB
    (void)bs0; (void)bs1; (void)w0; (void)w1; (void)k0;
#else
    for (int idx = tid; idx < OWL_GU_BN * (OWL_GU_BK / 32); idx += nthreads) {
        const int r = idx / (OWL_GU_BK / 32);
        const int j = idx % (OWL_GU_BK / 32);
        const int n = block_n + r;
        const bool ok = n < rows && (j * 32 + 31) < kt;
        const unsigned char* s0 = ok ? w0 + (size_t)n * (cols / 2) + k0 / 2 + j * 16 : w0;
        const unsigned char* s1 = ok ? w1 + (size_t)n * (cols / 2) + k0 / 2 + j * 16 : w1;
        owl_gu_cp_async_16(&bs0[r][j * 16], s0, ok);
        owl_gu_cp_async_16(&bs1[r][j * 16], s1, ok);
    }
#endif
    // 两个矩阵的 scale/zp（本 tile 的两个 k32 组）
    const int g0 = k0 / OWL_GU_GROUP;
    for (int idx = tid; idx < (OWL_GU_BK / 32) * OWL_GU_BN; idx += nthreads) {
        const int g = idx / OWL_GU_BN;
        const int r = idx % OWL_GU_BN;
        const int n = block_n + r;
        if (n < rows) {
            ss0[g][r] = owl_gu_bf16_to_f(sc0[(size_t)n * groups + g0 + g]);
            const unsigned w0z = zp0[(size_t)(n >> 3) * groups + g0 + g];
            zz0[g][r] = (unsigned char)((w0z >> (4 * (n & 7))) & 0xFu);
            ss1[g][r] = owl_gu_bf16_to_f(sc1[(size_t)n * groups + g0 + g]);
            const unsigned w1z = zp1[(size_t)(n >> 3) * groups + g0 + g];
            zz1[g][r] = (unsigned char)((w1z >> (4 * (n & 7))) & 0xFu);
        } else {
            ss0[g][r] = ss1[g][r] = 0.0f;
            zz0[g][r] = zz1[g][r] = 0;
        }
    }
    owl_gu_cp_commit();
}

// 与 cu/ln/silu_and_mul.cu 逐位一致：先把两个投影各自铸 F16，再 float 计算。
__device__ __forceinline__ __half owl_gu_silu_mul(float g0, float u0) {
    const __half gh = __float2half(g0);
    const __half uh = __float2half(u0);
    const float g = __half2float(gh);
    const float u = __half2float(uh);
    return __float2half((g / (1.0f + expf(-g))) * u);
}

template <typename T>
__device__ __forceinline__ void owl_gu_tile_body(
    const unsigned char* __restrict__ w0,
    const unsigned short* __restrict__ s0,
    const unsigned* __restrict__ zp0,
    const unsigned char* __restrict__ w1,
    const unsigned short* __restrict__ s1,
    const unsigned* __restrict__ zp1,
    const T* __restrict__ x,
    int rows, int cols, int groups,
    int m_base, int m_count, int block_n,
    T* __restrict__ y) {
#if !OWL_GU_A_GLOBAL
    __shared__ T as[OWL_GU_STAGES][OWL_GU_BM][OWL_GU_A_STRIDE];
#else
    // A 走全局：loader 的 A 槽不需要（占位 nullptr，编译期整段剔除）
    __shared__ T as[1][OWL_GU_BM][OWL_GU_A_STRIDE];
#endif
    __shared__ unsigned char bs0[OWL_GU_STAGES][OWL_GU_BN][OWL_GU_B_STRIDE];
    __shared__ unsigned char bs1[OWL_GU_STAGES][OWL_GU_BN][OWL_GU_B_STRIDE];
    __shared__ float ss0[OWL_GU_STAGES][OWL_GU_BK / 32][OWL_GU_BN];
    __shared__ unsigned char zz0[OWL_GU_STAGES][OWL_GU_BK / 32][OWL_GU_BN];
    __shared__ float ss1[OWL_GU_STAGES][OWL_GU_BK / 32][OWL_GU_BN];
    __shared__ unsigned char zz1[OWL_GU_STAGES][OWL_GU_BK / 32][OWL_GU_BN];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int warp_off_n = warp * 8 * OWL_GU_NW;

    float c0[OWL_GU_M_TILES][OWL_GU_NW][4] = {};
    float c1[OWL_GU_M_TILES][OWL_GU_NW][4] = {};

    // **多级流水**（OWL_GU_STAGES）：先预取 STAGES-1 个 tile，之后每轮等最老的一级、
    // 再补最远的一级 ⇒ 在飞 tile 数 = STAGES-1（8 warps/SM 下每个 SM 的在飞字节随级数线性涨）。
    constexpr int PREFETCH = OWL_GU_STAGES - 1;
#pragma unroll
    for (int p = 0; p < PREFETCH; ++p) {
        const int k0 = p * OWL_GU_BK;
        if (k0 >= cols) break;
        int kt = cols - k0;
        if (kt > OWL_GU_BK) kt = OWL_GU_BK;
        owl_gu_load_tile<T>(as[p], bs0[p], bs1[p], ss0[p], zz0[p], ss1[p], zz1[p], w0, s0,
                            zp0, w1, s1, zp1, x, rows, cols, groups, m_base, m_count, block_n,
                            k0, kt, tid, (int)blockDim.x);
    }

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_GU_BK) {
        int kt = cols - k0;
        if (kt > OWL_GU_BK) kt = OWL_GU_BK;

        owl_gu_cp_wait<PREFETCH - 1>();
        __syncthreads();

        // 补最远的一级：tile 序号 k0 + PREFETCH*BK，槽位 (stage + PREFETCH) % STAGES
        const int next = k0 + PREFETCH * OWL_GU_BK;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_GU_BK) nkt = OWL_GU_BK;
            const int ns = (stage + PREFETCH) % OWL_GU_STAGES;
            owl_gu_load_tile<T>(as[ns], bs0[ns], bs1[ns], ss0[ns], zz0[ns], ss1[ns], zz1[ns],
                                w0, s0, zp0, w1, s1, zp1, x, rows, cols, groups, m_base,
                                m_count, block_n, next, nkt, tid, (int)blockDim.x);
        }

        for (int kk = 0; kk < kt; kk += 16) {
            const int qg = kk >> 5;
            // **A fragment 只取一次**（2026-12-08）：mt 一份、被 NW 个 n8 tile 与
            // gate/up 两个矩阵公用 ⇒ NW 翻倍时 A 侧取数不变，只有 B 侧跟着涨。
            uint32_t a[OWL_GU_M_TILES][4];
#pragma unroll
            for (int mt = 0; mt < OWL_GU_M_TILES; ++mt) {
#if OWL_GU_A_GLOBAL
                // A 直读（L1/L2；唯一数据 160 KB/发）——越界/无效行给 0，
                // 与 staging 的零填充语义**逐位一致**（同一 f16 值、同一 mma 序）。
                const int kg = k0 + kk + 2 * t4;
                const int r0 = m_base + mt * 16 + g;
                const int r1 = r0 + 8;
                const bool o01 = (r0 < m_count) && (kg + 1 < cols);
                const bool o11 = (r1 < m_count) && (kg + 1 < cols);
                const bool o09 = (r0 < m_count) && (kg + 9 < cols);
                const bool o19 = (r1 < m_count) && (kg + 9 < cols);
                a[mt][0] = o01 ? *reinterpret_cast<const uint32_t*>(&x[(size_t)r0 * cols + kg]) : 0u;
                a[mt][1] = o11 ? *reinterpret_cast<const uint32_t*>(&x[(size_t)r1 * cols + kg]) : 0u;
                a[mt][2] = o09 ? *reinterpret_cast<const uint32_t*>(&x[(size_t)r0 * cols + kg + 8]) : 0u;
                a[mt][3] = o19 ? *reinterpret_cast<const uint32_t*>(&x[(size_t)r1 * cols + kg + 8]) : 0u;
#else
                a[mt][0] = *reinterpret_cast<const uint32_t*>(
                    &as[stage][mt * 16 + g][kk + 2 * t4]);
                a[mt][1] = *reinterpret_cast<const uint32_t*>(
                    &as[stage][mt * 16 + g + 8][kk + 2 * t4]);
                a[mt][2] = *reinterpret_cast<const uint32_t*>(
                    &as[stage][mt * 16 + g][kk + 2 * t4 + 8]);
                a[mt][3] = *reinterpret_cast<const uint32_t*>(
                    &as[stage][mt * 16 + g + 8][kk + 2 * t4 + 8]);
#endif
            }
#pragma unroll
            for (int nw = 0; nw < OWL_GU_NW; ++nw) {
                const int bn = warp_off_n + 8 * nw + g;
                const unsigned char* p00 = &bs0[stage][bn][kk / 2 + t4];
                const unsigned char* p10 = &bs1[stage][bn][kk / 2 + t4];
                const float gs0 = ss0[stage][qg][bn];
                const float us0 = ss1[stage][qg][bn];
                const int gz0 = (int)zz0[stage][qg][bn];
                const int uz0 = (int)zz1[stage][qg][bn];
                const uint32_t g00 = owl_gu_pair(p00, gs0, gz0);
                const uint32_t g01 = owl_gu_pair(p00 + 4, gs0, gz0);
                const uint32_t u00 = owl_gu_pair(p10, us0, uz0);
                const uint32_t u01 = owl_gu_pair(p10 + 4, us0, uz0);
#pragma unroll
                for (int mt = 0; mt < OWL_GU_M_TILES; ++mt) {
                    if (mt * 16 >= m_count) continue;
                    OWL_GU_HMMA(c0[mt][nw], a[mt], g00, g01);
                    OWL_GU_HMMA(c1[mt][nw], a[mt], u00, u01);
                }
            }
        }
        stage = (stage + 1) % OWL_GU_STAGES;
    }

    // 直接写 [n, rows]；不再需要共享 out，也没有后续 shared 复用。
#pragma unroll
    for (int mt = 0; mt < OWL_GU_M_TILES; ++mt) {
#pragma unroll
        for (int nw = 0; nw < OWL_GU_NW; ++nw) {
            const int t0 = mt * 16 + g;
            const int t1 = t0 + 8;
            const int col = block_n + warp_off_n + 8 * nw + t4 * 2;
            if (t0 < m_count && col < rows) {
                y[(size_t)(m_base + t0) * rows + col] =
                    owl_gu_silu_mul(c0[mt][nw][0], c1[mt][nw][0]);
                y[(size_t)(m_base + t0) * rows + col + 1] =
                    owl_gu_silu_mul(c0[mt][nw][1], c1[mt][nw][1]);
            }
            if (t1 < m_count && col < rows) {
                y[(size_t)(m_base + t1) * rows + col] =
                    owl_gu_silu_mul(c0[mt][nw][2], c1[mt][nw][2]);
                y[(size_t)(m_base + t1) * rows + col + 1] =
                    owl_gu_silu_mul(c0[mt][nw][3], c1[mt][nw][3]);
            }
        }
    }
}

extern "C" __global__ void owl_moe_expert_gate_up_silu_w4a16_f16(
    const __half* __restrict__ xe,
    const float* __restrict__ off,
    const unsigned char* __restrict__ wg,
    const unsigned short* __restrict__ sg,
    const unsigned* __restrict__ zg,
    const unsigned char* __restrict__ wu,
    const unsigned short* __restrict__ su,
    const unsigned* __restrict__ zu,
    const int n, const int rows, const int cols, const int groups, const int e,
    __half* __restrict__ y) {
    const int ex = (int)blockIdx.y;
    if (ex >= e) return;
    const int start = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;

    const unsigned char* wge = wg + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sge = sg + (size_t)ex * rows * (size_t)groups;
    const unsigned* zge = zg + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const unsigned char* wue = wu + (size_t)ex * rows * (size_t)(cols / 2);
    const unsigned short* sue = su + (size_t)ex * rows * (size_t)groups;
    const unsigned* zue = zu + (size_t)ex * (size_t)((rows + 7) / 8) * (size_t)groups;
    const int block_n = (int)blockIdx.x * OWL_GU_BN;
    for (int m = start; m < stop; m += OWL_GU_BM) {
        const int cnt = min(OWL_GU_BM, stop - m);
        owl_gu_tile_body<__half>(wge, sge, zge, wue, sue, zue, xe, rows, cols, groups, m,
                                 cnt, block_n, y);
    }
}
