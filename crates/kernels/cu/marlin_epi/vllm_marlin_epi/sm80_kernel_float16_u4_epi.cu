// 隔离版 Marlin 实例（2026-12-10，feat/marlin-epi-isolated）。
//
// 只实例化 `marlin_epi_selector.h` 引用的 f16 × kU4 × group_blocks=2 变体；
// 符号在 `marlin_epi` 命名空间，与原 `marlin::Marlin<...>` 不重定义。
#define MARLIN_NAMESPACE_NAME marlin_epi
#include "marlin_epi_kernel.h"
#include "marlin_template_epi.h"

namespace MARLIN_NAMESPACE_NAME {

template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 1, 8, 8, true, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 8, 4, true, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 4, 8, true, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 1, 8, 8, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 8, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 1, 4, 8, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 2, 16, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 2, 8, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 2, 4, 8, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 3, 16, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 3, 8, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 3, 4, 8, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 256, 4, 16, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 4, 8, 4, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);
template __global__ void Marlin<vllm::kFloat16.id(), vllm::kU4.id(), vllm::kFloat16.id(), vllm::kFloat16.id(), 128, 4, 4, 8, false, 4, 2, false>(MARLIN_EPI_KERNEL_PARAMS);

}  // namespace MARLIN_NAMESPACE_NAME
