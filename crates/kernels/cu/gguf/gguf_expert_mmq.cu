// ============================================================================
// owl GGUF 族:**专家 GEMM 的 MMA 档**（2026-12-13 W3；设计见 roadmap.local §10.5）
//
// 动机（nsys + 台子，2026-12-13）：prefill 的 **72%** 是专家 GEMM，而现役
// grouped 标量核只有 **4.1 TFLOPS** / 折算权重 12–17 GB/s —— 病根是一列 CTA
// 顺序吃自己那 64 条 entry，**每条 entry 都把整行权重从 DRAM 再读一遍**
//（每层 8 GB 冗余流量）。同仓 dense prefill 走 `vendor2` 的 int8-MMA 有 103 TFLOPS。
//
// 本文件把同一个 `mul_mat_q` 的 **MoE 分支**接出来：
//
//   `if (ids_dst) { col_low=expert_bounds[zt]; col_high=expert_bounds[zt+1]; … }`
//   （`vendor2/mmq.cuh:1021`）—— 每专家**精确行区间**（无需 padding）、
//   权重基址 = `zt·stride_channel_x`、输出行由 `ids_dst` 散射。
//   `grid = (ceil(rows/I), ceil(max_cols/J), slots)`；计数不足的 tile 在核内
//   `if (jt*J >= col_diff) return;` 早退。
//
// 前置：`vendor2/mmq-config-ampere.cuh` 的 **P5**（J=48 档 stream_k=false）——
// 上游该分支只在 `!stream_k` 时编译，而 IQ4_XS/Q4_K 原表所有档都 stream_k=true。
//
// # 槽位契约（与 `ops/gguf.rs::GgufExpertMmq*` 逐参对位）
//
//   vx     槽 bank：逐槽整块 `[slots][rows][k/qk 块]`（与 MMVQ 专家核同一布局）
//   vy     MMQ 激活：`owl_mmq2_quant_q8_1_{d4,ds4}` 的产物 `[k/128][m_pad]`
//   bounds `int32[slots+1]`：dispatch 序的每槽行区间（= route 的 `off[]` 取整）
//   ids    `int32[entries]`：dispatch 行 → 输出行。**本仓输出就是 dispatch 序**
//          ⇒ 传恒等表（`0..entries-1`）；留参数是为了将来直接散射回 token 序
//   out    `[entries][rows]` f16
//
// 归属：owl 自有适配层；内核体 = `vendor2/`（MIT，FROZEN + P5 登记）。
// ============================================================================
#include "vendor2/mmq.cu"

namespace owl_expert_mmq {

__device__ __forceinline__ uint3 fastdiv_init(uint32_t d) {
    uint32_t ll = 0;
    while (ll < 32 && (uint32_t{ 1 } << ll) < d) {
        ++ll;
    }
    const uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << ll) - d) / d + 1);
    return make_uint3(mp, ll, d);
}

}  // namespace owl_expert_mmq

// J 档：`I = 128`、`nthreads = 256`、`occupancy = 1`（与 P5/P5b 配置行一致）。
//
// **J 的选择是延迟杠杆**（2026-12-13 W3b）：`grid.y = ceil(m_pad/J)`，而每个
// 专家实际只有 `entries/slots` 条 ⇒ J 远大于 count 时列数暴涨、**空 CTA**
// 吃掉整发时间（实测 q4k down 3.5 ms/发里有 ~3 ms 是空 CTA）。
// 调用方按 `count_est = entries/slots` 选档：≤96 用 48、更大用 136。
#define OWL_EXPERT_MMQ_WRAP(NAME, TYPE, J)                                                   \
    extern "C" __global__ __launch_bounds__(256, 1) void NAME(                               \
        const void * __restrict__ vx, const void * __restrict__ vy,                          \
        const int32_t * __restrict__ bounds, const int32_t * __restrict__ ids,               \
        __half * __restrict__ out, int slots, int rows, int k, int m_pad) {                  \
        constexpr ggml_type ty = TYPE;                                                       \
        constexpr int jj = J;                                                                \
        constexpr int qk = ggml_cuda_type_traits<ty>::qk;                                    \
        const uint3 bp = owl_expert_mmq::fastdiv_init((uint32_t) (k / qk));                  \
        const uint3 one = make_uint3(1u, 0u, 1u);                                            \
        const uint3 nch = owl_expert_mmq::fastdiv_init((uint32_t) slots);                    \
        /* !stream_k 分支不用 ntx；给 1 免得除零 */                                          \
        const uint3 ntx = make_uint3(1u, 0u, 1u);                                            \
        mul_mat_q<ty, jj, false>(                                                            \
            (const char *) vx, (const int *) vy, ids, bounds, out, nullptr, nullptr,         \
            bp, rows, m_pad, k / qk, m_pad, rows,                                            \
            one, nch, rows * (k / qk), 0, 0,                                                 \
            one, one, 0, 0, 0, ntx);                                                         \
    }

OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_iq4xs, GGML_TYPE_IQ4_XS, 48)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_q4k, GGML_TYPE_Q4_K, 48)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_iq4xs_j72, GGML_TYPE_IQ4_XS, 72)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_q4k_j72, GGML_TYPE_Q4_K, 72)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_iq4xs_j136, GGML_TYPE_IQ4_XS, 136)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_q4k_j136, GGML_TYPE_Q4_K, 136)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_iq4xs_j208, GGML_TYPE_IQ4_XS, 208)
OWL_EXPERT_MMQ_WRAP(owl_gguf_expert_mmq_q4k_j208, GGML_TYPE_Q4_K, 208)
