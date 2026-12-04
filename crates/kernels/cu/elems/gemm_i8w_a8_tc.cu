// ============================================================================
// owl 基础算子族 —— **W8A8 多头 GEMM(int8 Tensor Core)**
//
// 语义与 `gemv_i8w_a8_mt*` 逐位相同:
//   y[t, r] = (sw[r] · sx[t]) · Σ_k w_i8[r,k] · q_i8[t,k]
// 区别只在算术:sm80+ 的 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
// (int8 IMMA)代替 `__dp4a`。**SM86 有 int8 Tensor Core、没有 fp8 TC** ——
// 这条是本机唯一可用的 8-bit 矩阵乘硬件路径;不要把它写成 fp8。
//
// # 形状/Tile
//
// - M = 16(固定):spec 只有 7/8 个 token,其余行补 0;A = 激活 [tokens, K]。
// - N = 8 权重行/MMA;一个 warp 一条 N=8 的竖条。
// - K = 32/MMA;block 先按 K_TILE=512 把 **B 的 64 行**搬进 shared,
//   再让 8 warp 各自从 shared 取 B fragment —— 关键是 B 的 global 读
//   一次 16B、按 row 连续(8 行 × 512B),而不是每 warp 散读 16B。
// - 一个 block 覆盖 64 个权重行;grid.x = ceil(rows/64)。
// - A 也按 K_TILE 搬进 shared;A 的 16 行在 block 内共享。
// - 输出先落 shared [8,64],再按 token 行连续写 y([tokens, rows])。
//
// # 为什么不用 8 行 MMA
//
// Ampere 的 int8 IMMA 档位是 m16n8k32;M=7/8 只能补到 16(50% 算力空转)。
// 这条路的墙是**权重带宽**,不是算力,所以补行不改变量级;实测 3080
// 124160×5120/tokens=8 ≈ 1.07 ms(0.635 GB,~590 GB/s),dp4a 版 ≈ 1.33 ms。
//
// 契约:`w [rows,cols] I8` / `sw [rows] f32` / `q [tokens,cols] I8` /
//       `sx [tokens] f32` / i32 rows,cols,tokens / `y [tokens,rows]` T。
// 约束:`cols % 32 == 0`;`2 <= tokens <= 8`;`rows > 0`。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#define OWL_TC_TOK_PAD 16
#define OWL_TC_K_TILE 512
#define OWL_TC_A_STRIDE (OWL_TC_K_TILE + 16)
#define OWL_TC_B_STRIDE (OWL_TC_K_TILE + 16)
#define OWL_TC_ROWS_PER_BLOCK 64
#define OWL_TC_WARPS 8

template <typename T> __device__ __forceinline__ T owl_tc_from_f(float x);
template <> __device__ __forceinline__ __half owl_tc_from_f<__half>(float x) {
    return __float2half(x);
}
template <> __device__ __forceinline__ __nv_bfloat16 owl_tc_from_f<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

__device__ __forceinline__ uint32_t owl_tc_ld4(const signed char* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

template <typename T>
__device__ __forceinline__ void owl_gemm_i8w_a8_tc_body(
    const signed char* __restrict__ w,  // [rows, cols]
    const float* __restrict__ sw,       // [rows]
    const signed char* __restrict__ q,  // [tokens, cols]
    const float* __restrict__ sx,       // [tokens]
    int rows, int cols, int tokens,
    T* __restrict__ y) {                // [tokens, rows]
    __shared__ signed char as[OWL_TC_TOK_PAD][OWL_TC_A_STRIDE];
    __shared__ signed char bs[OWL_TC_ROWS_PER_BLOCK][OWL_TC_B_STRIDE];
    __shared__ T os[8][OWL_TC_ROWS_PER_BLOCK];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;      // 0..7:MMA 的 row group
    const int t4 = lane & 3;      // 0..3:4-byte K group
    const int block_n = (int)blockIdx.x * OWL_TC_ROWS_PER_BLOCK;
    const int warp_n = block_n + warp * 8;

    int c[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < cols; k0 += OWL_TC_K_TILE) {
        int kt = cols - k0;
        if (kt > OWL_TC_K_TILE) kt = OWL_TC_K_TILE;

        // A tile:16 行 × 512B;行 >= tokens 或 k >= kt 写 0。
        for (int idx = tid; idx < OWL_TC_TOK_PAD * (OWL_TC_K_TILE / 4);
             idx += (int)blockDim.x) {
            const int r = idx / (OWL_TC_K_TILE / 4);
            const int j = idx % (OWL_TC_K_TILE / 4);
            uint32_t v = 0;
            if (r < tokens && j * 4 + 3 < kt) {
                v = owl_tc_ld4(q + (size_t)r * cols + k0 + j * 4);
            }
            *reinterpret_cast<uint32_t*>(&as[r][j * 4]) = v;
        }
        // B tile:64 行 × 512B,global 侧按 row 连续 16B 搬。
        for (int idx = tid; idx < OWL_TC_ROWS_PER_BLOCK * (OWL_TC_K_TILE / 16);
             idx += (int)blockDim.x) {
            const int r = idx / (OWL_TC_K_TILE / 16);
            const int j = idx % (OWL_TC_K_TILE / 16);
            const int n = block_n + r;
            uint4 v = {0, 0, 0, 0};
            if (n < rows && j * 16 + 15 < kt) {
                v = *reinterpret_cast<const uint4*>(w + (size_t)n * cols + k0 + j * 16);
            }
            *reinterpret_cast<uint4*>(&bs[r][j * 16]) = v;
        }
        __syncthreads();

        for (int kk = 0; kk < kt; kk += 32) {
            uint32_t a[4], b[2];
            a[0] = owl_tc_ld4(&as[g][kk + t4 * 4]);
            a[1] = owl_tc_ld4(&as[g + 8][kk + t4 * 4]);
            a[2] = owl_tc_ld4(&as[g][kk + 16 + t4 * 4]);
            a[3] = owl_tc_ld4(&as[g + 8][kk + 16 + t4 * 4]);
            const int n = warp * 8 + g;
            b[0] = owl_tc_ld4(&bs[n][kk + t4 * 4]);
            b[1] = owl_tc_ld4(&bs[n][kk + 16 + t4 * 4]);
            // int8×int8 → int32;不启用 satfinite(和 dp4a 一样精确整数和)。
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                  "r"(b[0]), "r"(b[1]));
        }
        __syncthreads();
    }

    // 只消费 MMA 的 row 0..7(c0/c1);row 8..15 对 tokens<=8 全是补零。
    if (g < tokens) {
        const int n = warp_n + t4 * 2;
        const float s0 = (n < rows) ? sw[n] * sx[g] : 0.0f;
        const float s1 = (n + 1 < rows) ? sw[n + 1] * sx[g] : 0.0f;
        os[g][warp * 8 + t4 * 2] = owl_tc_from_f<T>((float)c[0] * s0);
        os[g][warp * 8 + t4 * 2 + 1] = owl_tc_from_f<T>((float)c[1] * s1);
    }
    __syncthreads();
    // 按 token 行连续写;每 block 覆盖 64 个权重列。
    for (int idx = tid; idx < 8 * OWL_TC_ROWS_PER_BLOCK; idx += (int)blockDim.x) {
        const int t = idx / OWL_TC_ROWS_PER_BLOCK;
        const int col = idx % OWL_TC_ROWS_PER_BLOCK;
        const int n = block_n + col;
        if (t < tokens && n < rows) {
            y[(size_t)t * rows + n] = os[t][col];
        }
    }
}

extern "C" __global__ void owl_gemm_i8w_a8_tc_f16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const signed char* __restrict__ q, const float* __restrict__ sx,
    const int rows, const int cols, const int tokens, __half* __restrict__ y) {
    owl_gemm_i8w_a8_tc_body<__half>(w, sw, q, sx, rows, cols, tokens, y);
}

extern "C" __global__ void owl_gemm_i8w_a8_tc_bf16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const signed char* __restrict__ q, const float* __restrict__ sx,
    const int rows, const int cols, const int tokens,
    __nv_bfloat16* __restrict__ y) {
    owl_gemm_i8w_a8_tc_body<__nv_bfloat16>(w, sw, q, sx, rows, cols, tokens, y);
}

// ============================================================================
// **W8A8 多头 GEMM —— M 分块版（MT）**
//
// 与上面 `owl_gemm_i8w_a8_tc_*`（M=16 固定）**同一条算术**：
//   y[t, r] = (sw[r] · sx[t]) · Σ_k w_i8[r,k] · q_i8[t,k]
// 但一个 CTA 吃 **BM=64 行 token × BN=128 行权重**，B tile（权重）在 shared
// 里服务 64 行 —— 权重读量从 `m/16` 遍降到 `m/64` 遍；每 warp 管 2 个 n8 段
// ⇒ A fragment 复用 2×（与 W8A16 MT 版同一条 BN=128 结论）。
//
// # 为什么比 W8A16 快
// `mma.m16n8k32.s8.s8.s32`（int8 张量核）在 sm89 上的峰值是 f16 MMA 的 **2×**
// （消费级 Ada：f16 只有 int8 的一半）。代价是激活要先量化成 int8
// （per-token 对称，`owl_quant_i8_act_{scale,q}` 两发，~10 µs/层）。
//
// # Tile
//   BM=64（4×m16）/ BN=128（8 warp × 16 列 = 2×n8）/ BK=64（2×k32）
//   + 双缓冲 cp.async；A `2×64×72`（int8）；B `2×128×80`（int8）；
//   out `64×128`（f16，与 A 共用 shared）；静态 shared ≈ 31 KB。
//   grid = (ceil(rows/128), ceil(tokens/64))。
//
// 契约：`w [rows,cols] I8` / `sw [rows] f32` / `q [tokens,cols] I8` /
//       `sx [tokens] f32` / i32 rows, cols, tokens / `y [tokens,rows] T`。
// 约束：`cols % 32 == 0`；`tokens >= 2`。
// ============================================================================

#define OWL_A8MT_BM 64
#define OWL_A8MT_BK 64
#define OWL_A8MT_A_STRIDE (OWL_A8MT_BK + 16)
#define OWL_A8MT_B_STRIDE (OWL_A8MT_BK + 16)
#define OWL_A8MT_BN 128
#define OWL_A8MT_M_TILES 4
#define OWL_A8MT_WARPS 8

// cp.async 16B（与 a16 版同语义；sm<80 回退同步拷贝）
__device__ __forceinline__ void owl_a8mt_cp_async_16(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ void owl_a8mt_cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n");
#endif
}
__device__ __forceinline__ void owl_a8mt_cp_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

__device__ __forceinline__ uint32_t owl_a8mt_ld4(const signed char* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

template <typename T>
__device__ __forceinline__ void owl_a8mt_load_tile(
    signed char (*as)[OWL_A8MT_A_STRIDE],
    signed char (*bs)[OWL_A8MT_B_STRIDE],
    const signed char* __restrict__ w,
    const signed char* __restrict__ q,
    int rows, int cols, int m0, int tokens, int block_n, int k0, int kt,
    int tid, int nthreads) {
    // A：BM 行 × (BK/16) 个 16B 块（int8）
    for (int idx = tid; idx < OWL_A8MT_BM * (OWL_A8MT_BK / 16); idx += nthreads) {
        const int r = idx / (OWL_A8MT_BK / 16);
        const int j = idx % (OWL_A8MT_BK / 16);
        const bool ok = (m0 + r) < tokens && (j * 16 + 15) < kt;
        const signed char* src = ok ? q + (size_t)(m0 + r) * cols + k0 + j * 16 : q;
        owl_a8mt_cp_async_16(&as[r][j * 16], src, ok);
    }
    // B：BN 行权重 × (BK/16) 个 16B 块
    for (int idx = tid; idx < OWL_A8MT_BN * (OWL_A8MT_BK / 16); idx += nthreads) {
        const int r = idx / (OWL_A8MT_BK / 16);
        const int j = idx % (OWL_A8MT_BK / 16);
        const int n = block_n + r;
        const bool ok = n < rows && (j * 16 + 15) < kt;
        const signed char* src = ok ? w + (size_t)n * cols + k0 + j * 16 : w;
        owl_a8mt_cp_async_16(&bs[r][j * 16], src, ok);
    }
    owl_a8mt_cp_commit();
}

template <typename T>
__device__ __forceinline__ void owl_gemm_i8w_a8_tc_mt_body(
    const signed char* __restrict__ w,   // [rows, cols] int8
    const float* __restrict__ sw,        // [rows]
    const signed char* __restrict__ q,   // [tokens, cols] int8（已量化）
    const float* __restrict__ sx,        // [tokens]
    int rows, int cols, int tokens,
    T* __restrict__ y) {                 // [tokens, rows]
    // A 与 out 共用（前向用完 A 才写 out）
    __shared__ union {
        signed char a[2][OWL_A8MT_BM][OWL_A8MT_A_STRIDE];
        T o[OWL_A8MT_BM][OWL_A8MT_BN];
    } sc;
    __shared__ signed char bs[2][OWL_A8MT_BN][OWL_A8MT_B_STRIDE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int block_n = (int)blockIdx.x * OWL_A8MT_BN;
    const int m0 = (int)blockIdx.y * OWL_A8MT_BM;
    const int warp_off_n = warp * 16;

    int c[OWL_A8MT_M_TILES][2][4] = {};

    int kt0 = cols;
    if (kt0 > OWL_A8MT_BK) kt0 = OWL_A8MT_BK;
    owl_a8mt_load_tile<T>(sc.a[0], bs[0], w, q, rows, cols, m0, tokens, block_n, 0,
                          kt0, tid, (int)blockDim.x);

    int stage = 0;
    for (int k0 = 0; k0 < cols; k0 += OWL_A8MT_BK) {
        int kt = cols - k0;
        if (kt > OWL_A8MT_BK) kt = OWL_A8MT_BK;

        owl_a8mt_cp_wait();
        __syncthreads();

        const int next = k0 + OWL_A8MT_BK;
        if (next < cols) {
            int nkt = cols - next;
            if (nkt > OWL_A8MT_BK) nkt = OWL_A8MT_BK;
            owl_a8mt_load_tile<T>(sc.a[stage ^ 1], bs[stage ^ 1], w, q, rows, cols, m0,
                                  tokens, block_n, next, nkt, tid, (int)blockDim.x);
        }

        for (int kk = 0; kk < kt; kk += 32) {
            const int bn0 = warp_off_n + g;
            const int bn1 = bn0 + 8;
            const uint32_t b00 = owl_a8mt_ld4(&bs[stage][bn0][kk + t4 * 4]);
            const uint32_t b01 = owl_a8mt_ld4(&bs[stage][bn0][kk + 16 + t4 * 4]);
            const uint32_t b10 = owl_a8mt_ld4(&bs[stage][bn1][kk + t4 * 4]);
            const uint32_t b11 = owl_a8mt_ld4(&bs[stage][bn1][kk + 16 + t4 * 4]);
#pragma unroll
            for (int mt = 0; mt < OWL_A8MT_M_TILES; ++mt) {
                if (m0 + mt * 16 >= tokens) continue;
                uint32_t a[4];
                a[0] = owl_a8mt_ld4(&sc.a[stage][mt * 16 + g][kk + t4 * 4]);
                a[1] = owl_a8mt_ld4(&sc.a[stage][mt * 16 + g + 8][kk + t4 * 4]);
                a[2] = owl_a8mt_ld4(&sc.a[stage][mt * 16 + g][kk + 16 + t4 * 4]);
                a[3] = owl_a8mt_ld4(&sc.a[stage][mt * 16 + g + 8][kk + 16 + t4 * 4]);
                // int8×int8 → int32（不启用 satfinite，与 dp4a 同精确整数和）
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c[mt][0][0]), "+r"(c[mt][0][1]), "+r"(c[mt][0][2]),
                      "+r"(c[mt][0][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00),
                      "r"(b01));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c[mt][1][0]), "+r"(c[mt][1][1]), "+r"(c[mt][1][2]),
                      "+r"(c[mt][1][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b10),
                      "r"(b11));
            }
        }
        stage ^= 1;
    }

    // epilogue：c[0..1] = row g，c[2..3] = row g+8（同一列对）
#pragma unroll
    for (int mt = 0; mt < OWL_A8MT_M_TILES; ++mt) {
        const int t0 = m0 + mt * 16 + g;
        const int t1 = t0 + 8;
        const float f0 = (t0 < tokens) ? sx[t0] : 0.0f;
        const float f1 = (t1 < tokens) ? sx[t1] : 0.0f;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            const int n = block_n + warp_off_n + seg * 8 + t4 * 2;
            const float s0 = (n < rows) ? sw[n] : 0.0f;
            const float s1 = (n + 1 < rows) ? sw[n + 1] : 0.0f;
            const int col = warp_off_n + seg * 8 + t4 * 2;
            if (t0 < tokens) {
                sc.o[mt * 16 + g][col] =
                    owl_tc_from_f<T>((float)c[mt][seg][0] * s0 * f0);
                sc.o[mt * 16 + g][col + 1] =
                    owl_tc_from_f<T>((float)c[mt][seg][1] * s1 * f0);
            }
            if (t1 < tokens) {
                sc.o[mt * 16 + g + 8][col] =
                    owl_tc_from_f<T>((float)c[mt][seg][2] * s0 * f1);
                sc.o[mt * 16 + g + 8][col + 1] =
                    owl_tc_from_f<T>((float)c[mt][seg][3] * s1 * f1);
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < OWL_A8MT_BM * OWL_A8MT_BN; idx += (int)blockDim.x) {
        const int t = idx / OWL_A8MT_BN;
        const int col = idx % OWL_A8MT_BN;
        const int m = m0 + t;
        const int n = block_n + col;
        if (m < tokens && n < rows) {
            y[(size_t)m * rows + n] = sc.o[t][col];
        }
    }
}

extern "C" __global__ void owl_gemm_i8w_a8_tc_mt_f16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const signed char* __restrict__ q, const float* __restrict__ sx,
    const int rows, const int cols, const int tokens, __half* __restrict__ y) {
    owl_gemm_i8w_a8_tc_mt_body<__half>(w, sw, q, sx, rows, cols, tokens, y);
}

extern "C" __global__ void owl_gemm_i8w_a8_tc_mt_bf16(
    const signed char* __restrict__ w, const float* __restrict__ sw,
    const signed char* __restrict__ q, const float* __restrict__ sx,
    const int rows, const int cols, const int tokens,
    __nv_bfloat16* __restrict__ y) {
    owl_gemm_i8w_a8_tc_mt_body<__nv_bfloat16>(w, sw, q, sx, rows, cols, tokens, y);
}
