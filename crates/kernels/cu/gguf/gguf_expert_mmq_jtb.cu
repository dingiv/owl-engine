// ============================================================================
// owl GGUF 族：**专家 MMA（多 J 分档，P8）**（2026-12-13 W14）
//
// 与 `gguf_expert_mmq_jt.cu`（P7，单一 J）**同语义同 ABI**，区别只在列窗 J 的
// 选择从"编译期定死"变成"**按本专家实际行数在核内分档**"。
//
// 为什么（2026-12-13 台子 + nsys 定谳）：
//   * 专家核在台子上已在 **DRAM 79%**（571 GB/s / 736）、SM 58.7%，单发下限
//     = 权重块 142 MB 一趟 ≈ 305 µs（生产实测最小值）；
//   * 但生产每发 **双峰**（305…856 µs，中位 497）⇒ 总流量是下限的 **1.78×**：
//     P7 的 jt 循环在 `col_diff > J` 时**把该专家的权重 tile 整块重读一遍**，
//     而 router 的真实热度让相当一批专家越过 72 行。
//   * 标定模型（两组实测拟合）：`t ∝ max(traffic, 0.706 × compute)`，
//     `traffic = Σ ceil(c/J)`、`compute = Σ (J/72)` ⇒ J=72 与 J=208 的交点 ≈
//     c≈100；**按专家选档**可让 traffic 归到 1 而下限的 compute 只涨一点：
//       c ≤ 72  → J=72 （traffic 1, compute 1.00）
//       c ≤ 136 → J=136（traffic 1, compute 1.89，覆盖到 136 行不重读）
//       c > 136 → J=208 列窗循环（traffic ceil(c/208)）
//
// **数值逐位不变**：J 只改列窗的划分，不改每个输出元素沿 k 的累加序
// ⇒ 与 P7 档、与 P5 稠密 MMQ2 逐位相同（门：`gpu_gguf_expert_mmq_jt_matches_base`
// 与 `gpu_gguf_moe_layer_matches_cpu_reference`）。
//
// smem：取三档的**最大**（J=208 ⇒ `mmq2_smem_for(ty,208)`）。三档的占用率本来
// 就都是 1 CTA/SM（寄存器 166 与 smem 双限），分档不额外掉档。
//
// 登记：`vendor2/README.md` 的 P8（派生自 `mmq.cuh` 的 `mul_mat_q` !stream_k 分支）。
// ============================================================================
#include "vendor2/mmq.cu"

// **阶梯**：按"最近的不小于本专家行数的档"取列窗 ⇒ 热专家的权重块只读一遍。
// 实测（2026-12-13 W14，生产 nsys）：3 档 {72,136,208} 已吃掉大部分收益
// （gate/up 86.5→81.3 ms）；再加密到 5 档 {+104,+176} **无额外收益**
// （82.0 ms）⇒ 保留 3 档（少两个 vendor 配置空档、少两份核体）。
#define OWL_JTB_J1 72
#define OWL_JTB_J3 136
#define OWL_JTB_J5 208

/// 一个列窗：装载 ids + 调 `mul_mat_q_process_tile`（与 P7 档逐字同构）。
template <ggml_type ty, int J>
__device__ __forceinline__ void owl_jtb_window(const char * __restrict__ vx,
                                               int offset_x,
                                               const int * __restrict__ ysrc,
                                               const int * __restrict__ ids,
                                               int col_low, int jt, int tile_y_max_j,
                                               int blocks_per_row, int m_pad, int rows,
                                               int tile_x_max_i, __half * __restrict__ dst) {
    constexpr int nwarps = 256 / 32;
    constexpr int warp_size = 32;
    constexpr long long y_lane = sizeof(block_q8_1_mmq) / sizeof(int);
    extern __shared__ int ids_dst_shared[];
    for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
        const int j = j0 + (int) threadIdx.y * warp_size + (int) threadIdx.x;
        if (j >= J) {
            break;
        }
        ids_dst_shared[j] = ids[col_low + jt * J + j];
    }
    __syncthreads();
    // ⚠️ A 窗口起点必须是 **col_low + jt·J**（少写 col_low = 读到别的专家的 token 行；
    // 2026-12-13 由 `gpu_gguf_expert_mmq_jt_matches_base` 的 P8 分支抓到）。
    mul_mat_q_process_tile<ty, J, false, false>(vx, offset_x,
                                                ysrc + (long long) (col_low + jt * J) * y_lane,
                                                ids_dst_shared, dst, nullptr, nullptr,
                                                blocks_per_row, m_pad, rows, tile_x_max_i,
                                                tile_y_max_j, 0, blocks_per_row);
    __syncthreads();
}

/// 一趟覆盖（`col_diff ≤ J`）：窗口从 0 开始，`tile_y_max_j = col_diff - 1`
#define OWL_JTB_ONE(J)                                                                       \
    owl_jtb_window<ty, J>((const char *) vx, offset_x, (const int *) vy, ids, col_low, 0,     \
                          col_diff - 1, blocks_per_row, m_pad, rows, tile_x_max_i, dst)

#define OWL_EXPERT_MMQ_JTB(NAME, TYPE)                                                       \
    extern "C" __global__ __launch_bounds__(256, 1) void NAME(                               \
        const void * __restrict__ vx, const void * __restrict__ vy,                          \
        const int32_t * __restrict__ bounds, const int32_t * __restrict__ ids,               \
        __half * __restrict__ out, int slots, int rows, int k, int m_pad) {                  \
        constexpr ggml_type ty = TYPE;                                                       \
        constexpr int qk = ggml_cuda_type_traits<ty>::qk;                                    \
        (void) slots;                                                                        \
        const int it = (int) blockIdx.x;                                                     \
        const int zt = (int) blockIdx.z;                                                     \
        const int col_low = (int) bounds[zt];                                                \
        const int col_high = (int) bounds[zt + 1];                                           \
        const int col_diff = col_high - col_low;                                             \
        if (col_diff <= 0) {                                                                 \
            return;                                                                          \
        }                                                                                    \
        const int blocks_per_row = k / qk;                                                   \
        const int offset_x = zt * rows * blocks_per_row + it * (int) 128 * blocks_per_row;    \
        const int tile_x_max_i = rows - it * (int) 128 - 1;                                  \
        __half * dst = out + it * (int) 128;                                                 \
        if (col_diff <= OWL_JTB_J1) {                                                        \
            OWL_JTB_ONE(OWL_JTB_J1);                                                         \
        } else if (col_diff <= OWL_JTB_J3) {                                                 \
            OWL_JTB_ONE(OWL_JTB_J3);                                                         \
        } else if (col_diff <= OWL_JTB_J5) {                                                 \
            OWL_JTB_ONE(OWL_JTB_J5);                                                         \
        } else {                                                                             \
            for (int jt = 0; jt * OWL_JTB_J5 < col_diff; ++jt) {                             \
                const int ty_max = col_diff - jt * OWL_JTB_J5 - 1;                           \
                owl_jtb_window<ty, OWL_JTB_J5>((const char *) vx, offset_x, (const int *) vy, \
                                               ids, col_low, jt, ty_max, blocks_per_row,      \
                                               m_pad, rows, tile_x_max_i, dst);               \
            }                                                                                \
        }                                                                                    \
    }

OWL_EXPERT_MMQ_JTB(owl_gguf_expert_mmq_jtb_iq4xs, GGML_TYPE_IQ4_XS)
OWL_EXPERT_MMQ_JTB(owl_gguf_expert_mmq_jtb_q4k, GGML_TYPE_Q4_K)
