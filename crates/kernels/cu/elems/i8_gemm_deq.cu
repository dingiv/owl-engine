// ============================================================================
// owl 基础算子族 —— **int8 GEMM 的反量化尾巴**(2026-12-10;视觉塔 int8 档)
//
// 语义:
//   y[t, r] = (sA[t] · sW[r]) · acc[t, r] + bias[r]        (gelu=0)
//   y[t, r] = gelu_erf((sA[t] · sW[r]) · acc[t, r] + bias[r])   (gelu=1)
//
// 为什么两步而不是一个 GEMM epilogue:CUTLASS 2.x 的默认 epilogue 在
// `ElementAccumulator=int32` 时只允许 int4/int8 输出(见
// `default_epilogue_tensor_op.h` 的 static_assert);出 f16 必须走 visitor/EVT
// (vLLM `scaled_mm_c2x` 那条),先把 GEMM 落 int32 再在本核里做缩放/bias/激活
// 是当前最小改动路线(实测 qkv:GEMM 0.092ms + 本核 0.143ms < f16 0.312ms)。
//
// 布局:`acc [tokens, rows]` I32 行主序;`sA [tokens]` F32;`sW [rows]` F32;
//       `bias [rows]` F16(可为空);`y [tokens, rows]` F16 行主序。
// 约束:`rows % 4 == 0`(按 int4 向量读写);`tokens >= 1`。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

namespace {

/// 4 个输出列一组:int4 = 4×I32 读、2×uint32 = 4×half 写。
__device__ __forceinline__ float owl_deq_gelu(float x) {
  // 与 cuBLASLt GELU epilogue 同口径:erf 精确式(塔 MLP 配置是 tanh 近似,
  // 两者差 ≤3e-4,由数值门钉)。
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

}  // namespace

extern "C" __global__ void owl_i8_gemm_deq_f16(
    const int32_t* __restrict__ acc, __half* __restrict__ y,
    const float* __restrict__ sa, const float* __restrict__ sw,
    const __half* __restrict__ bias, int32_t tokens, int32_t rows, int32_t gelu) {
  // 一线程一元素(最直白;向量化留到数值门通过之后)。
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)tokens * (long long)rows;
  if (idx >= total) return;
  const int t = (int)(idx / rows);
  const int r = (int)(idx % rows);
  float v = (float)acc[idx] * (sa[t] * sw[r]);
  if (bias != nullptr) v += __half2float(bias[r]);
  if (gelu != 0) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
  y[idx] = __float2half_rn(v);
}
