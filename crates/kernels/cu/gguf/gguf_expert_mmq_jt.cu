// ============================================================================
// owl GGUF 族:**专家 MMA（列内循环版，P7）**（2026-12-13 W6）
//
// 与 `gguf_expert_mmq.cu`（P5/P5b，直接调 `mul_mat_q`）**同语义同 ABI**，
// 只把 m 方向 tile 的下标 `jt` 从 `blockIdx.y` 换成**设备侧循环**。
//
// 为什么（2026-12-13 定谳）：`mul_mat_q` 在 `!stream_k` 分支里把 `jt` 取成
// `blockIdx.y`，而 grid.y 只能按 `ceil(m_pad/J)` 铺（m_pad ∝ entries）。
// 每个专家实际只有 `entries/slots` 行 ⇒ grid=(16,80,256)=327k CTA 里只有
// 4k 有活：**3.2 ms/发 全是空 CTA 的调度价，真算只有 ~0.3 ms**。
// 本文件把 `jt` 收进 CTA 内循环 ⇒ `grid = (rows/I, 1, slots)`，空 CTA 归零。
//
// 做法：`mul_mat_q_process_tile<ty,J,false>` 已经是 `__device__`（vendor2 的
// P1 补丁），本文件照抄 `mul_mat_q` 的 `!stream_k` 分支（offset 计算 + ids
// 装载 + tile 调用）并加一层 `for (jt ...)` 循环。**不改 vendor2 的任何一行。**
//
// 登记：`vendor2/README.md` 的 P7（派生自 `mmq.cuh:1001-1062`，MIT）。
// ============================================================================
#include "vendor2/mmq.cu"

__device__ __forceinline__ uint3 owl_jt_fastdiv_init(uint32_t d) {
    uint32_t ll = 0;
    while (ll < 32 && (uint32_t{ 1 } << ll) < d) {
        ++ll;
    }
    const uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << ll) - d) / d + 1);
    return make_uint3(mp, ll, d);
}

// 参数表与 `gguf_expert_mmq.cu` **完全一致**（同一 ABI，便于同门对拍）。
#define OWL_EXPERT_MMQ_JT(NAME, TYPE, J)                                                     \
    extern "C" __global__ __launch_bounds__(256, 1) void NAME(                               \
        const void * __restrict__ vx, const void * __restrict__ vy,                          \
        const int32_t * __restrict__ bounds, const int32_t * __restrict__ ids,               \
        __half * __restrict__ out, int slots, int rows, int k, int m_pad) {                  \
        constexpr ggml_type ty = TYPE;                                                       \
        constexpr int jj = J;                                                                \
        constexpr int qk = ggml_cuda_type_traits<ty>::qk;                                    \
        constexpr int nthreads = 256;                                                        \
        constexpr int warp_size = 32;                                                        \
        constexpr int nwarps = nthreads / warp_size;                                         \
        (void) slots;                                                                        \
        extern __shared__ int ids_dst_shared[];                                              \
        const int it = (int) blockIdx.x;                                                     \
        const int zt = (int) blockIdx.z;                                                     \
        const int col_low = (int) bounds[zt];                                                \
        const int col_high = (int) bounds[zt + 1];                                           \
        const int col_diff = col_high - col_low;                                             \
        if (col_diff <= 0) {                                                                 \
            return;                                                                          \
        }                                                                                    \
        const int blocks_per_row = k / qk;                                                   \
        /* 权重槽基址（zt·槽字节）+ 本 CTA 的行窗（it·I）——与 mul_mat_q 同式 */               \
        const int offset_x = zt * rows * blocks_per_row + it * (int) 128 * blocks_per_row;    \
        const int tile_x_max_i = rows - it * (int) 128 - 1;                                   \
        const long long y_lane = sizeof(block_q8_1_mmq) / sizeof(int);                        \
        for (int jt = 0; jt * jj < col_diff; ++jt) {                                          \
            for (int j0 = 0; j0 < jj; j0 += nwarps * warp_size) {                             \
                const int j = j0 + (int) threadIdx.y * warp_size + (int) threadIdx.x;         \
                if (j0 + nwarps * warp_size > jj && j >= jj) {                                \
                    break;                                                                    \
                }                                                                             \
                ids_dst_shared[j] = ids[col_low + jt * jj + j];                                \
            }                                                                                 \
            __syncthreads();                                                                  \
            const int tile_y_max_j = col_diff - jt * jj - 1;                                  \
            mul_mat_q_process_tile<ty, jj, false, false>(                                            \
                (const char *) vx, offset_x,                                                  \
                (const int *) vy + (long long) (col_low + jt * jj) * y_lane,                  \
                ids_dst_shared, out + it * (int) 128, nullptr, nullptr,                       \
                blocks_per_row, m_pad, rows, tile_x_max_i, tile_y_max_j, 0,                   \
                blocks_per_row);                                                              \
            __syncthreads();                                                                  \
        }                                                                                    \
    }

// **J 档选择**（2026-12-13 W7）：空 CTA 已随 P7 消失后，**tile 浪费**重新成为
// 主要矛盾 —— 每专家实际 `est = entries/slots` 行（chunk 2048 ⇒ 64），
// J=208 时 3.25× 的行是白算的。⇒ 按 est 选 72（覆盖 est ≤ 72）或 208。
OWL_EXPERT_MMQ_JT(owl_gguf_expert_mmq_jt_iq4xs_j72, GGML_TYPE_IQ4_XS, 72)
OWL_EXPERT_MMQ_JT(owl_gguf_expert_mmq_jt_q4k_j72, GGML_TYPE_Q4_K, 72)
OWL_EXPERT_MMQ_JT(owl_gguf_expert_mmq_jt_iq4xs, GGML_TYPE_IQ4_XS, 208)
OWL_EXPERT_MMQ_JT(owl_gguf_expert_mmq_jt_q4k, GGML_TYPE_Q4_K, 208)
