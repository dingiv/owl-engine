// ============================================================================
// FlashAttention-2 varlen forward —— **hd72 臂（padded 80）**
//
// 视觉塔 head_dim=72 的专用实例化：复用 vendored FA2 原版核体/launch 模板，
// 只把 traits 换成 `OwlFa2Hd72Padded80Traits`（kHeadDim=80，见该头注）。
// 相比上游 hdim96 路径（HEADDIM_SWITCH(72)→96）少算 72..79 之外的 16 列，
// 输出与 hdim96 路径逐位一致（多出的 72..79 列本来就是 0，且不写回）。
//
// 契约与 ABI 逐字不变：q/k/v/out `[total_q,heads,72]` f16；cu int32；任意
// batch / rows / max_seqlen（不绑定分辨率或 patch 数）。
// ============================================================================
#include "owl_fa2_common.h"
#include "owl_fa2_hd72_traits.h"

namespace {
template <typename T, bool Is_causal>
void run_mha_fwd_owl_hd72(FLASH_NAMESPACE::Flash_fwd_params &params,
                          cudaStream_t stream) {
  FLASH_NAMESPACE::run_flash_fwd<
      OwlFa2Hd72Padded80Traits<128, 64, 4>, false, Is_causal>(params, stream);
}
}  // namespace

extern "C" int owl_fa2_varlen_fwd_f16_hd72(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream) {
  int bad = owl_fa2::validate(q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch, total_q,
                              max_seqlen, heads, head_dim);
  if (bad != 0) return bad;
  if (head_dim != 72) return (int)cudaErrorInvalidValue;  // 臂自证:配错档就拒
  FLASH_NAMESPACE::Flash_fwd_params p = owl_fa2::make_params(
      q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch, total_q, max_seqlen, heads, head_dim,
      scale);
  run_mha_fwd_owl_hd72<cutlass::half_t, false>(p, stream);
  return (int)cudaGetLastError();
}
