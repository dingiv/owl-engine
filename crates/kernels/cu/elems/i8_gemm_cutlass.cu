// ============================================================================
// owl 基础算子族 —— **int8 × int8 → int32 的 CUTLASS GEMM**(2026-12-10)
//
// 视觉塔 int8 档的第一步(第二步 = `i8_gemm_deq.cu` 反量化 + bias + gelu)。
//
// # 语义(owl Linear 惯例)
//   C[m, n] = X[m, k] · W[n, k]^T     全 int8 输入、**int32 输出**
//   X 行主序 [m,k];W 行主序 [n,k];C 行主序 [m,n]。
//
// # 为什么是 int32 输出
// CUTLASS 2.x 默认 epilogue 在 `ElementAccumulator=int32` 时只允许
// int4/int8 输出(`default_epilogue_tensor_op.h` 的 static_assert);
// 出 f16 需要 visitor/EVT 那一套(工作量大),当前路线 = 两步。
//
// # A/B 角色(踩过,勿反)
// 上面的语义对应
//   ElementA = **X** (RowMajor),  ElementB = **W** (ColumnMajor, ld = k)
// 写成 A=W、B=X 会算出转置 [n,m]:前 n 行对、m%128 的尾巴恒 0,
// 看起来像"尾块没写",实为角色错(实测 m=3520、n=3456 时尾 64 行全 0)。
//
// # 构建
// 本 TU 是**唯一**引入完整 CUTLASS 头的地方(build.rs 按需给这一个 .cu 加
// `-I <repos/cutlass>/include`);owl 自带的 `cu/cutlass` 是裁剪快照
// (`gemm/device/` 为空),不能用于这里,也不要在全局覆盖它。
//
// # 实测(4080 SUPER / sm_89)
//   3520×1152×3456(qkv):0.092 ms ≈ 305 TOPS(f16 cuBLAS 0.312 ms)。
// ============================================================================

#include <cstdint>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"

namespace {

using OwlI8Gemm = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,                              // A = X [m,k]
    int8_t, cutlass::layout::ColumnMajor,                           // B = W [n,k] (ld=k)
    int32_t, cutlass::layout::RowMajor,                             // C [m,n]
    int32_t,                                                        // 累加 int32
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 64>,                         // CTA
    cutlass::gemm::GemmShape<64, 64, 64>,                           // warp
    cutlass::gemm::GemmShape<16, 8, 32>,                            // IMMA
    cutlass::epilogue::thread::LinearCombination<
        int32_t, 1, int32_t, float,
        cutlass::epilogue::thread::ScaleType::Default>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3 /* stages */>;

}  // namespace

/// `c = x · w^T`(int8 入、int32 出)。返回 0 = 成功;非 0 = CUDA/状态码。
extern "C" int owl_i8_gemm_c32(const void* x_ptr, const void* w_ptr, void* c_ptr,
                               int32_t m, int32_t n, int32_t k,
                               cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return (int)cudaErrorInvalidValue;

  auto const* x = static_cast<int8_t const*>(x_ptr);
  auto const* w = static_cast<int8_t const*>(w_ptr);
  auto* c = static_cast<int32_t*>(c_ptr);

  OwlI8Gemm gemm;
  OwlI8Gemm::Arguments args({m, n, k},                              // M, N, K
                            {x, k},                                // A = X
                            {w, k},                                // B = W
                            {c, n},                                // C
                            {c, n},                                // D(同 C)
                            {1.0f, 0.0f});                         // alpha, beta
  auto st = gemm.can_implement(args);
  if (st != cutlass::Status::kSuccess) return (int)cudaErrorInvalidValue;
  size_t ws_bytes = gemm.get_workspace_size(args);
  void* ws = nullptr;
  if (ws_bytes != 0) {
    if (cudaMallocAsync(&ws, ws_bytes, stream) != cudaSuccess)
      return (int)cudaGetLastError();
  }
  st = gemm.initialize(args, ws, stream);
  if (st == cutlass::Status::kSuccess) st = gemm.run(stream);
  if (ws != nullptr) cudaFreeAsync(ws, stream);
  if (st != cutlass::Status::kSuccess) return (int)cudaErrorLaunchFailure;
  return (int)cudaGetLastError();
}
