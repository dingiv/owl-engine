// ============================================================================
// owl 窄切物化拷贝(2026-10-13 C 轮自 cu/owl/attention.cu 按**算子族**拆出 ——
// 一算子一 `.cu`,与 ops/elems.rs 的 `owl_narrow_strided_*` 声明对望)。
//
// port 自旧世界 dry_kernels.cu + 新世界契约改造。
// dst[idx] = src[r * src_dim + start + d]:attn_output_gate 的 per-head
// [value|gate] 切分用(两次发射,start=0 / head_dim,outer = tokens*heads,
// src_dim = 2*head_dim);GDN conv 输出三段切分同款复用。
// 标量形参 = size_t(与 Arg::U64 8 字节严格对位);输出块固定末参(契约 4)。
// f16 变体 = 纯 gather 拷贝,无数值转换(half 位型直搬)。
// ============================================================================
#include <cuda_fp16.h>

// 非连续窄切物化拷贝(dst[idx] = src[r * src_dim + start + d]):
// attn_output_gate 的 per-head [value|gate] 切分用(两次发射,start=0 / head_dim,
// outer = tokens*heads,src_dim = 2*head_dim);GDN conv 输出三段切分同款复用。
// 标量形参 = size_t(与 Arg::U64/arg_usize 8 字节严格对位);
// 输出块固定末参(槽序契约 4)。
extern "C" __global__ void owl_narrow_strided_f32(
    const float* src,
    size_t outer, size_t src_dim, size_t start, size_t out_dim,
    float* dst) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = outer * out_dim;
    if (idx >= total) return;
    unsigned long long r = idx / out_dim;
    unsigned long long d = idx % out_dim;
    dst[idx] = src[r * src_dim + start + d];
}

// f16 基线变体(F3):纯 gather 拷贝,无数值转换(half 位型直搬)。
//
// **2026-12-06 向量化**：`start/src_dim/out_dim` 都是 8 的整倍且 16B 对齐时，
// 每线程搬 8 个 half（uint4）；否则退回原标量路径（逐位相同）。
extern "C" __global__ void owl_narrow_strided_f16(
    const __half* src,
    size_t outer, size_t src_dim, size_t start, size_t out_dim,
    __half* dst) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nth = (size_t)gridDim.x * blockDim.x;
    const bool vec_ok = ((start % 8u) == 0u) && ((src_dim % 8u) == 0u) &&
                        ((out_dim % 8u) == 0u) &&
                        ((((unsigned long long)src | (unsigned long long)dst) & 15ull) == 0ull);
    if (vec_ok) {
        const size_t chunks = out_dim / 8u;
        const size_t total = outer * chunks;
        for (size_t c = tid; c < total; c += nth) {
            const size_t r = c / chunks;
            const size_t dc = c % chunks;
            const size_t s = r * src_dim + start + dc * 8u;
            const size_t d = r * out_dim + dc * 8u;
            *reinterpret_cast<uint4*>(dst + d) = *reinterpret_cast<const uint4*>(src + s);
        }
    } else {
        const size_t total = outer * out_dim;
        for (size_t idx = tid; idx < total; idx += nth) {
            const size_t r = idx / out_dim;
            const size_t d = idx % out_dim;
            dst[idx] = src[r * src_dim + start + d];
        }
    }
}
