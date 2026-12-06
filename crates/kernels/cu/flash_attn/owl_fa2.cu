// ============================================================================
// **FlashAttention-2 varlen forward** —— vLLM vendored FA2 的 host 调度口。
//
// 来源：packages/vllm/.deps/vllm-flash-attn-src（BSD-3-Clause，Tri Dao /
// vLLM contributors；完整 LICENSE 在 ../vendor/LICENSE）。
//
// 2026-12-06 **按 head_dim 拆 TU**（编译提速）：
//   * 本文件只剩校验 + 按 `head_dim ∈ {64, 72}` 路由 —— **不 include 任何
//     vendor 头**，编译 ~0.2 s（此前它和两个模板实例化挤在一个 TU 里，
//     单 TU 50.6 s / 4.3 GB RSS）；
//   * 两个臂各一个 TU：`owl_fa2_hd64.cu` / `owl_fa2_hd96.cu`，并行编译。
// 契约与 ABI 逐字未变（`owl_fa2_varlen_fwd_f16` 名字/签名不动 ⇒ Rust 零改动）。
// ============================================================================
#include "owl_fa2_abi.h"

extern "C" int owl_fa2_varlen_fwd_f16(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream) {
  // 校验在下游臂里也有一份(臂自证);这里先拒明显错的参数的唯一理由是
  // 让**路由错误**与**参数错误**分得开(日志/返回码不同)。
  if (head_dim == 64) {
    return owl_fa2_varlen_fwd_f16_hd64(q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch,
                                       total_q, max_seqlen, heads, head_dim, scale, stream);
  }
  if (head_dim == 72) {
    return owl_fa2_varlen_fwd_f16_hd96(q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch,
                                       total_q, max_seqlen, heads, head_dim, scale, stream);
  }
  return (int)cudaErrorInvalidValue;
}
