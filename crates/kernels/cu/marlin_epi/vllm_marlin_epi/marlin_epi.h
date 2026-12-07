// 隔离版 Marlin 的最终 C 写回 epilogue（2026-12-10，feat/marlin-epi-isolated）。
//
// 只服务 `marlin_epi_gemm_w4a16_awq_scale_silu`：HC down 的
// `f16(silu(f16(C * scale)))`。原 `marlin::Marlin` 不 include 本文件。
#ifndef OWL_MARLIN_EPI_H
#define OWL_MARLIN_EPI_H

#include <cuda_fp16.h>

// 与 `owl_scale_silu_f16` 的三次舍入逐位一致：
//   1. C 已是 f16；
//   2. scale 先落 f16；
//   3. silu 结果再落 f16。
__device__ __forceinline__ int4 owl_marlin_epi_scale_silu_int4(
    int4 v, float scale) {
  __half* h = reinterpret_cast<__half*>(&v);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float t =
        __half2float(__float2half(__half2float(h[i]) * scale));
    h[i] = __float2half(t / (1.0f + __expf(-t)));
  }
  return v;
}

#endif
