// ============================================================================
// FlashAttention-2 varlen 前向 —— **hd64 臂**(视觉塔 head_dim=64)
//
// 2026-12-06 编译提速拆解:本 TU 只实例化 `run_mha_fwd_hdim64`。合并 TU 时
// 两臂同时实例化 ⇒ 单 TU 50.6 s / 4.3 GB RSS;拆开后两臂并行,墙钟 32 s。
// 共享骨架(校验 + params 填充)在 `owl_fa2_common.h`。
// ============================================================================
#include "owl_fa2_common.h"

extern "C" int owl_fa2_varlen_fwd_f16_hd64(
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, float* lse_ptr, int32_t* cu_dev,
    int batch, int total_q, int max_seqlen,
    int heads, int head_dim, float scale,
    cudaStream_t stream) {
  int bad = owl_fa2::validate(q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch, total_q,
                             max_seqlen, heads, head_dim);
  if (bad != 0) return bad;
  if (head_dim != 64) return (int)cudaErrorInvalidValue;  // 臂自证:配错档就拒
  FLASH_NAMESPACE::Flash_fwd_params p = owl_fa2::make_params(
      q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, cu_dev, batch, total_q, max_seqlen, heads, head_dim,
      scale);
  FLASH_NAMESPACE::run_mha_fwd_hdim64<cutlass::half_t, false>(p, stream);
  return (int)cudaGetLastError();
}
