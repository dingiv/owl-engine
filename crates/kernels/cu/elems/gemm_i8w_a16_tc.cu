// ============================================================================
// owl 基础算子族 —— **W8A16 多头 GEMM(f16 Tensor Core + 在线反量化)**
//
// 语义与 `gemv_i8w_mt*` 相同:
//   y[t, r] = sw[r] · Σ_k w_i8[r,k] · x_t[t,k]
// 但算术走 **f16/bf16 Tensor Core**:
//   - HBM 读 int8 权重(1 B/参数;不落 f16 副本);
//   - B tile 进 shared 仍是 int8;
//   - 每个 MMA fragment 在寄存器里 `int8 → half/bf16`(Marlin 的同款
//     “压缩读 + 近端反量化”流水);
//   - 激活保持 f16/bf16,不做 W8A8 的激活量化 ⇒ 质量仍是 W8A16。
//
// 为什么不是 int8 MMA:W8A16 的 A 是 f16,`mma.s8s8s32` 吃不了;把 A 量化
// 成 int8 就是 W8A8(会掉质量)。所以这里用 f16/bf16 MMA,只把 B 侧的
// int8 权重在线展开。
//
// # Tile
//   M=16(1..16 token,不足补零);N=8 权重行/warp;CTA 8 warp = 64 行;
//   K_TILE=128 + **双缓冲 cp.async**;A shared `2×16×136`(f16/bf16);
//   B shared `2×64×144`(int8);out shared `16×64`;静态 shared ≈ 29 KB
//   ⇒ 3 block/SM。B 的 global 读 16B/row 连续;A 也按 16B 搬。
//   sm<80 无 cp.async ⇒ 回退同步 16B 拷贝（语义不变）。
//
// 契约:`w [rows,cols] I8` / `sw [rows] f32` / `x [tokens,cols] T` /
//       i32 rows, cols, tokens / `y [tokens,rows] T`。
// 约束:`cols % 16 == 0`;`2 <= tokens <= 16`;`rows > 0`。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#define OWL_A16TC_TOK_PAD 16
#define OWL_A16TC_K_TILE 128
#define OWL_A16TC_WARPS 8
#define OWL_A16TC_ROWS_PER_WARP 8

template <typename T> __device__ __forceinline__ T owl_a16tc_from_int(int v);
template <> __device__ __forceinline__ __half owl_a16tc_from_int<__half>(int v) {
    return __int2half_rn(v);
}
template <> __device__ __forceinline__ __nv_bfloat16 owl_a16tc_from_int<__nv_bfloat16>(int v) {
    return __int2bfloat16_rn(v);
}

template <typename T> __device__ __forceinline__ uint32_t owl_a16tc_pack2(T a, T b);
template <> __device__ __forceinline__ uint32_t owl_a16tc_pack2<__half>(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
template <> __device__ __forceinline__ uint32_t owl_a16tc_pack2<__nv_bfloat16>(
    __nv_bfloat16 a, __nv_bfloat16 b) {
    const __nv_bfloat162 h = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <typename T> __device__ __forceinline__ T owl_a16tc_from_f(float x);
template <> __device__ __forceinline__ __half owl_a16tc_from_f<__half>(float x) {
    return __float2half(x);
}
template <> __device__ __forceinline__ __nv_bfloat16 owl_a16tc_from_f<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

// cp.async 16B；valid=false 时 src-size=0（零填充，不读全局）。
__device__ __forceinline__ void owl_a16tc_cp_async_16(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ void owl_a16tc_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void owl_a16tc_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

// 把一帧 A/B 搬进 shared（A 只搬 tokens 行；无效 A 行由调用方一次性清零）。
template <typename T, int ROWS_PER_BLOCK, int KTILE>
__device__ __forceinline__ void owl_a16tc_load_tile(
    T (*as)[KTILE + 8],
    signed char (*bs)[KTILE + 16],
    const signed char* __restrict__ w,
    const T* __restrict__ x,
    int rows, int cols, int tokens, int block_n, int k0, int kt, int tid, int nthreads) {
    for (int idx = tid; idx < tokens * (KTILE / 8); idx += nthreads) {
        const int r = idx / (KTILE / 8);
        const int j = idx % (KTILE / 8);
        const bool ok = j * 8 + 7 < kt;
        const T* src = ok ? x + (size_t)r * cols + k0 + j * 8 : x;
        owl_a16tc_cp_async_16(&as[r][j * 8], src, ok);
    }
    for (int idx = tid; idx < ROWS_PER_BLOCK * (KTILE / 16);
         idx += nthreads) {
        const int r = idx / (KTILE / 16);
        const int j = idx % (KTILE / 16);
        const int n = block_n + r;
        const bool ok = n < rows && j * 16 + 15 < kt;
        const signed char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
        owl_a16tc_cp_async_16(&bs[r][j * 16], src, ok);
    }
    owl_a16tc_cp_commit();
}

template <typename T, bool BF16, int WARPS, int KTILE>
__device__ __forceinline__ void owl_gemm_i8w_a16_tc_body(
    const signed char* __restrict__ w,  // [rows, cols] int8
    const float* __restrict__ sw,       // [rows]
    const T* __restrict__ x,            // [tokens, cols] f16/bf16
    int rows, int cols, int tokens,
    T* __restrict__ y) {                // [tokens, rows]
    constexpr int ROWS_PER_BLOCK = WARPS * OWL_A16TC_ROWS_PER_WARP;
    constexpr int A_STRIDE = KTILE + 8;
    constexpr int B_STRIDE = KTILE + 16;
    __shared__ T as[2][OWL_A16TC_TOK_PAD][A_STRIDE];
    __shared__ signed char bs[2][ROWS_PER_BLOCK][B_STRIDE];
    __shared__ T os[OWL_A16TC_TOK_PAD][ROWS_PER_BLOCK];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * ROWS_PER_BLOCK;
    const int warp_n = block_n + warp * OWL_A16TC_ROWS_PER_WARP;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // 无效 A 行在两个 stage 中都恒为零；只清一次，之后不再写。
    for (int idx = tid; idx < 2 * (OWL_A16TC_TOK_PAD - tokens) * A_STRIDE;
         idx += (int)blockDim.x) {
        const int stage = idx / ((OWL_A16TC_TOK_PAD - tokens) * A_STRIDE);
        const int rem = idx % ((OWL_A16TC_TOK_PAD - tokens) * A_STRIDE);
        const int r = rem / A_STRIDE;
        const int j = rem % A_STRIDE;
        as[stage][tokens + r][j] = owl_a16tc_from_f<T>(0.0f);
    }
    __syncthreads();

    int kt0 = cols;
    if (kt0 > KTILE) kt0 = KTILE;
    owl_a16tc_load_tile<T, ROWS_PER_BLOCK, KTILE>(as[0], bs[0], w, x, rows, cols, tokens,
                                                 block_n, 0, kt0, tid, (int)blockDim.x);

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += KTILE) {
        int kt = cols - k0;
        if (kt > KTILE) kt = KTILE;

        owl_a16tc_cp_wait();
        __syncthreads();

        const int next = k0 + KTILE;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > KTILE) nkt = KTILE;
            owl_a16tc_load_tile<T, ROWS_PER_BLOCK, KTILE>(as[stage ^ 1], bs[stage ^ 1], w, x,
                                                          rows, cols, tokens, block_n, next,
                                                          nkt, tid, (int)blockDim.x);
        }

        for (int kk = 0; kk < kt; kk += 16) {
            uint32_t a[4], b[2];
            a[0] = *reinterpret_cast<const uint32_t*>(&as[stage][g][kk + 2 * t4]);
            a[1] = *reinterpret_cast<const uint32_t*>(&as[stage][g + 8][kk + 2 * t4]);
            a[2] = *reinterpret_cast<const uint32_t*>(&as[stage][g][kk + 2 * t4 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&as[stage][g + 8][kk + 2 * t4 + 8]);
            const int n = warp * 8 + g;
            const signed char* bp0 = &bs[stage][n][kk + 2 * t4];
            const signed char* bp1 = &bs[stage][n][kk + 2 * t4 + 8];
            b[0] = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)bp0[0]),
                owl_a16tc_from_int<T>((int)bp0[1]));
            b[1] = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)bp1[0]),
                owl_a16tc_from_int<T>((int)bp1[1]));
            if constexpr (BF16) {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                      "r"(b[0]), "r"(b[1]));
            } else {
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                      "r"(b[0]), "r"(b[1]));
            }
        }
        stage ^= 1;
    }

    // MMA 是 m16n8k16 ⇒ **M 的 16 行全在寄存器里**:
    //   c[0],c[1] = row g;c[2],c[3] = row g+8(同一列对)。
    // 2026-11-27:旧码只落 row 0..7(把 tokens 硬限在 8),批 verify 的 T=16
    // 因此掉到 GEMV 多头臂(实测 6.0ms/发 vs 本核 1.5ms)⇒ 两路都落盘。
    if (g < tokens) {
        const int n = warp_n + t4 * 2;
        const float s0 = (n < rows) ? sw[n] : 0.0f;
        const float s1 = (n + 1 < rows) ? sw[n + 1] : 0.0f;
        os[g][warp * 8 + t4 * 2] = owl_a16tc_from_f<T>(c[0] * s0);
        os[g][warp * 8 + t4 * 2 + 1] = owl_a16tc_from_f<T>(c[1] * s1);
        if (g + 8 < tokens) {
            os[g + 8][warp * 8 + t4 * 2] = owl_a16tc_from_f<T>(c[2] * s0);
            os[g + 8][warp * 8 + t4 * 2 + 1] = owl_a16tc_from_f<T>(c[3] * s1);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_A16TC_TOK_PAD * ROWS_PER_BLOCK;
         idx += (int)blockDim.x) {
        const int t = idx / ROWS_PER_BLOCK;
        const int col = idx % ROWS_PER_BLOCK;
        const int n = block_n + col;
        if (t < tokens && n < rows) {
            y[(size_t)t * rows + n] = os[t][col];
        }
    }
}

extern "C" __global__ void owl_gemm_i8w_a16_tc_f16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    owl_gemm_i8w_a16_tc_body<__half, false, OWL_A16TC_WARPS, OWL_A16TC_K_TILE>(
        w, sw, x, rows, cols, tokens, y);
}

extern "C" __global__ void owl_gemm_i8w_a16_tc_bf16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const __nv_bfloat16* __restrict__ x, const int rows, const int cols, const int tokens,
    __nv_bfloat16* __restrict__ y) {
    owl_gemm_i8w_a16_tc_body<__nv_bfloat16, true, OWL_A16TC_WARPS, OWL_A16TC_K_TILE>(
        w, sw, x, rows, cols, tokens, y);
}

// **N=32 / 4 warp 变体（2026-12-06）**：与 8-warp 版逐字同算术，只把
// 每 CTA 的权重行数 64→32。小 N（shared expert 512/2048、dense 2048）
// 在 4080 上只有 8/32 个 CTA，GPU 大半空转；4 warp 让 CTA 数翻倍。
extern "C" __global__ void owl_gemm_i8w_a16_tc32_f16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    // K_TILE=256：K 循环 16→8 段，shared ≈ 35 KB（仍 <48 KB 静态顶）。
    owl_gemm_i8w_a16_tc_body<__half, false, 4, 256>(w, sw, x, rows, cols, tokens, y);
}

// ============================================================================
// **W8A16 多头 GEMM —— M 分块版（MT）**
//
// 与上面 `owl_gemm_i8w_a16_tc_*` **同一条算术**（int8 权重在 shared，MMA
// fragment 在寄存器里展开成 f16/bf16，激活保持 f16/bf16 ⇒ 精度仍是 W8A16），
// 唯一区别是 **M 方向分块**：上面那版把 M 钉死在 16 行，prefill 的大 m 只能
// 退到 f16 备份权重（多 +0.75GB 且带宽翻倍）。本版让一个 CTA 一次吃
// **BM = 64 行 token**，B tile（权重）在 shared 里服务这 64 行 —— 权重读量
// 从 `m/16` 遍降到 `m/64` 遍。
//
// # Tile
//   M = 64（4 × m16；token 数不足补零）; N = 64 行权重 / CTA（8 warp × 8 行）;
//   K_TILE = 64 + **双缓冲 cp.async**；A shared `2×64×72`（f16/bf16）；
//   B shared `2×64×80`（int8）；out shared `64×64`；静态 shared ≈ 36 KB
//   ⇒ 2 block/SM（sm86 48KB 静态顶）。
//   grid = (ceil(rows/64), ceil(tokens/64)) —— 每个 CTA 各自独占一段 M。
//
// 契约与 a16 版逐字相同（`sw [rows]` per-row 对称 + A 不量化 ⇒ 与 f16 备份
// 只是 int8 权重解包的舍入差，不是 W8A8 的激活税）。
// 约束：`cols % 16 == 0`；`tokens >= 2`；`rows > 0`。
// ============================================================================

#define OWL_A16MT_BM 64
#define OWL_A16MT_BK 64
#define OWL_A16MT_A_STRIDE (OWL_A16MT_BK + 8)
#define OWL_A16MT_B_STRIDE (OWL_A16MT_BK + 16)
// **BN = 128**（2026-12-04 单算子台定谳）：每 warp 管 2 个 n8 段 ⇒ 同一个
// A fragment 服务 2 个 MMA，A 方向的 LDS 读按 FLOP 摊薄一半。
// 基线（BN=64）实测 61 TFLOPS = sm89 f16 峰值 30%，且与 m 无关（69 GB/s
// 远未触带宽墙）⇒ 瓶颈就是 A/B 的 shared 读，与 MMA 速率不匹配。
#define OWL_A16MT_ROWS_PER_BLOCK 128
#define OWL_A16MT_M_TILES 4
#define OWL_A16MT_WARPS 8

template <typename T>
__device__ __forceinline__ void owl_a16mt_load_tile(
    T (*as)[OWL_A16MT_A_STRIDE],
    signed char (*bs)[OWL_A16MT_B_STRIDE],
    const signed char* __restrict__ w,
    const T* __restrict__ x,
    int rows, int cols, int m0, int tokens, int block_n, int k0, int kt,
    int tid, int nthreads) {
    // A：BM 行 × (BK/8) 个 16B 块；行越界 / k 越界一律零填充（cp.async src-size=0）
    for (int idx = tid; idx < OWL_A16MT_BM * (OWL_A16MT_BK / 8); idx += nthreads) {
        const int r = idx / (OWL_A16MT_BK / 8);
        const int j = idx % (OWL_A16MT_BK / 8);
        const bool ok = (m0 + r) < tokens && (j * 8 + 7) < kt;
        const T* src = ok ? x + (size_t)(m0 + r) * cols + k0 + j * 8 : x;
        owl_a16tc_cp_async_16(&as[r][j * 8], src, ok);
    }
    // B：BN 行权重 × (BK/16) 个 16B 块，global 侧按 row 连续
    for (int idx = tid; idx < OWL_A16MT_ROWS_PER_BLOCK * (OWL_A16MT_BK / 16);
         idx += nthreads) {
        const int r = idx / (OWL_A16MT_BK / 16);
        const int j = idx % (OWL_A16MT_BK / 16);
        const int n = block_n + r;
        const bool ok = n < rows && (j * 16 + 15) < kt;
        const signed char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
        owl_a16tc_cp_async_16(&bs[r][j * 16], src, ok);
    }
    owl_a16tc_cp_commit();
}

template <typename T, bool BF16>
__device__ __forceinline__ void owl_gemm_i8w_a16_tc_mt_body(
    const signed char* __restrict__ w,
    const float* __restrict__ sw,
    const T* __restrict__ x,
    int rows, int cols, int tokens,
    T* __restrict__ y) {
    // A 与 out 共用同一块 shared（前向用完 A 才写 out）。
    __shared__ union {
        T a[2][OWL_A16MT_BM][OWL_A16MT_A_STRIDE];
        T o[OWL_A16MT_BM][OWL_A16MT_ROWS_PER_BLOCK];
    } sc;
    __shared__ signed char bs[2][OWL_A16MT_ROWS_PER_BLOCK][OWL_A16MT_B_STRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * OWL_A16MT_ROWS_PER_BLOCK;
    const int m0 = (int)blockIdx.y * OWL_A16MT_BM;
    // 每 warp 2 个 n8 段（0..7 与 8..15 行）
    const int warp_off_n = warp * 16;

    float c[OWL_A16MT_M_TILES][2][4] = {};

    int kt0 = cols;
    if (kt0 > OWL_A16MT_BK) kt0 = OWL_A16MT_BK;
    owl_a16mt_load_tile<T>(sc.a[0], bs[0], w, x, rows, cols, m0, tokens, block_n, 0,
                           kt0, tid, (int)blockDim.x);

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_A16MT_BK) {
        int kt = cols - k0;
        if (kt > OWL_A16MT_BK) kt = OWL_A16MT_BK;

        owl_a16tc_cp_wait();
        __syncthreads();

        const int next = k0 + OWL_A16MT_BK;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_A16MT_BK) nkt = OWL_A16MT_BK;
            owl_a16mt_load_tile<T>(sc.a[stage ^ 1], bs[stage ^ 1], w, x, rows, cols, m0,
                                   tokens, block_n, next, nkt, tid, (int)blockDim.x);
        }

        for (int kk = 0; kk < kt; kk += 16) {
            // B fragment 与 M tile 无关 ⇒ 每 k16 步解包一次，4 个 M tile 共用。
            const int bn0 = warp_off_n + g;
            const int bn1 = bn0 + 8;
            const signed char* p0 = &bs[stage][bn0][kk + 2 * t4];
            const signed char* p1 = &bs[stage][bn1][kk + 2 * t4];
            const uint32_t b00 = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)p0[0]), owl_a16tc_from_int<T>((int)p0[1]));
            const uint32_t b01 = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)p0[8]), owl_a16tc_from_int<T>((int)p0[9]));
            const uint32_t b10 = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)p1[0]), owl_a16tc_from_int<T>((int)p1[1]));
            const uint32_t b11 = owl_a16tc_pack2<T>(
                owl_a16tc_from_int<T>((int)p1[8]), owl_a16tc_from_int<T>((int)p1[9]));
#pragma unroll
            for (int mt = 0; mt < OWL_A16MT_M_TILES; ++mt) {
                if (m0 + mt * 16 >= tokens) continue; // 整块 A 行都在 token 外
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

    // **栅栏是必须的**（2026-12-04 补）：`sc.o` 与 `sc.a` 同一块 shared，
    // 尾码写 out 会覆盖 A 而其它 warp 可能还在读 A fragment（数据竞争；
    // FP8 兄弟核已实测到 1 元素 1 ULP 漂移，本核同结构同修）。
    __syncthreads();
    // MMA m16n8k16：c[0..1] = row g，c[2..3] = row g+8（同一列对）。
#pragma unroll
    for (int mt = 0; mt < OWL_A16MT_M_TILES; ++mt) {
        const int t0 = m0 + mt * 16 + g;
        const int t1 = t0 + 8;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const int n = block_n + warp_off_n + seg * 8 + t4 * 2;
            const float s0 = (n < rows) ? sw[n] : 0.0f;
            const float s1 = (n + 1 < rows) ? sw[n + 1] : 0.0f;
            const int col = warp_off_n + seg * 8 + t4 * 2;
            if (t0 < tokens) {
                sc.o[mt * 16 + g][col] =
                    owl_a16tc_from_f<T>(c[mt][seg][0] * s0);
                sc.o[mt * 16 + g][col + 1] =
                    owl_a16tc_from_f<T>(c[mt][seg][1] * s1);
            }
            if (t1 < tokens) {
                sc.o[mt * 16 + g + 8][col] =
                    owl_a16tc_from_f<T>(c[mt][seg][2] * s0);
                sc.o[mt * 16 + g + 8][col + 1] =
                    owl_a16tc_from_f<T>(c[mt][seg][3] * s1);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_A16MT_BM * OWL_A16MT_ROWS_PER_BLOCK;
         idx += (int)blockDim.x) {
        const int t = idx / OWL_A16MT_ROWS_PER_BLOCK;
        const int col = idx % OWL_A16MT_ROWS_PER_BLOCK;
        const int m = m0 + t;
        const int n = block_n + col;
        if (m < tokens && n < rows) {
            y[(size_t)m * rows + n] = sc.o[t][col];
        }
    }
}

extern "C" __global__ void owl_gemm_i8w_a16_tc_mt_f16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const __half* __restrict__ x, const int rows, const int cols, const int tokens,
    __half* __restrict__ y) {
    owl_gemm_i8w_a16_tc_mt_body<__half, false>(w, sw, x, rows, cols, tokens, y);
}

extern "C" __global__ void owl_gemm_i8w_a16_tc_mt_bf16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const __nv_bfloat16* __restrict__ x, const int rows, const int cols, const int tokens,
    __nv_bfloat16* __restrict__ y) {
    owl_gemm_i8w_a16_tc_mt_body<__nv_bfloat16, true>(w, sw, x, rows, cols, tokens, y);
}

// ============================================================================
// **W8A16 多头 GEMM —— M 分块版（MT）**
//
// 与上面 `owl_gemm_i8w_a16_tc_*` **同一条算术**（int8 权重在 shared，MMA
// fragment 在寄存器里展开成 f16/bf16，激活保持 f16/bf16 ⇒ 精度仍是 W8A16），
// 唯一区别是 **M 方向分块**：上面那版把 M 钉死在 16 行，prefill 的大 m 只能
// 退到 f16 备份权重（多 +0.75GB 且带宽翻倍）。本版让一个 CTA 一次吃
// **BM = 64 行 token**，B tile（权重）在 shared 里服务这 64 行 —— 权重读量
// 从 `m/16` 遍降到 `m/64` 遍。
//
// # Tile
//   M = 64（4 × m16；token 数不足补零）; N = 64 行权重 / CTA（8 warp × 8 行）;
//   K_TILE = 64 + **双缓冲 cp.async**；A shared `2×64×72`（f16/bf16）；
//   B shared `2×64×80`（int8）；out shared `64×64`；静态 shared ≈ 36 KB
//   ⇒ 2 block/SM（sm86 48KB 静态顶）。
//   grid = (ceil(rows/64), ceil(tokens/64)) —— 每个 CTA 各自独占一段 M。
//
// 契约与 a16 版逐字相同（`sw [rows]` per-row 对称 + A 不量化 ⇒ 与 f16 备份
// 只是 int8 权重解包的舍入差，不是 W8A8 的激活税）。
// 约束：`cols % 16 == 0`；`tokens >= 2`；`rows > 0`。
// ============================================================================

#define OWL_A16MT_BM 64
#define OWL_A16MT_BK 64
#define OWL_A16MT_A_STRIDE (OWL_A16MT_BK + 8)
#define OWL_A16MT_B_STRIDE (OWL_A16MT_BK + 16)
// **BN = 128**（2026-12-04 单算子台定谳）：每 warp 管 2 个 n8 段 ⇒ 同一个
// A fragment 服务 2 个 MMA，A 方向的 LDS 读按 FLOP 摊薄一半。
// 基线（BN=64）实测 61 TFLOPS = sm89 f16 峰值 30%，且与 m 无关（69 GB/s
// 远未触带宽墙）⇒ 瓶颈就是 A/B 的 shared 读，与 MMA 速率不匹配。
#define OWL_A16MT_ROWS_PER_BLOCK 128
#define OWL_A16MT_M_TILES 4
#define OWL_A16MT_WARPS 8
