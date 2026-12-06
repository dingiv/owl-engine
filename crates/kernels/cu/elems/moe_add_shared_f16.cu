// ============================================================================
// owl 语义算子族 —— **MoE shared-expert epilogue 融合**（2026-12-10）
//
// 语义（与旧 4 发链逐位同式）：
//   y[t, c] = routed[t, c] + half(half(shared[t, c] * sigmoid(half(sgate[t]))))
//
// 旧链：
//   cast_f32_f16(sgate) -> HeadGateExpand -> GateMul -> AddF16
// 这里收成一发。核内保留两次 f16 舍入点（sgate 先铸半、gate*mul 先铸半），
// 且 sigmoid 用 `__expf` + 除法（与 `sigmoid_gate_mul_f16.cu` 同式）。
//
// 布局：routed/shared/y 都是 [t, h] 行主序；sgate 是 `[t * sg_stride]` 里的
// **第 sg_col 列**（旧链：连续 `[t]` ⇒ stride=1, col=0；router + shared-gate
// 合流档：`[t, E+1]` logits 的末列 ⇒ stride=E+1, col=E）。
// 几何：grid = ceil(t*h / (256*8))，block = 256；16B uint4 主路 + 标量尾。
// ============================================================================

#include <cuda_fp16.h>

__device__ __forceinline__ float owl_mas_sgate(
    const float* __restrict__ sgate, int row, int stride, int col) {
    return sgate[(size_t)row * (size_t)stride + (size_t)col];
}

extern "C" __global__ void owl_moe_add_shared_f16(
    const __half* __restrict__ routed,
    const __half* __restrict__ shared,
    const float* __restrict__ sgate,
    const int sg_stride, const int sg_col,
    __half* __restrict__ y,
    const int t, const int h) {
    const size_t n = (size_t)t * (size_t)h;
    const size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i + 8u <= n) {
        const uint4 vr = *reinterpret_cast<const uint4*>(routed + i);
        const uint4 vs = *reinterpret_cast<const uint4*>(shared + i);
        const __half* hr = reinterpret_cast<const __half*>(&vr);
        const __half* hs = reinterpret_cast<const __half*>(&vs);
        uint4 vo;
        __half* ho = reinterpret_cast<__half*>(&vo);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const size_t j = i + (size_t)e;
            const int row = (int)(j / (size_t)h);
            const __half sg_h = __float2half(owl_mas_sgate(sgate, row, sg_stride, sg_col));
            const float g = __half2float(sg_h);
            const float denom = 1.0f + __expf(-g);
            const float sh = __half2float(hs[e]);
            const __half gm = __float2half(sh / denom);
            const float r = __half2float(hr[e]);
            ho[e] = __float2half(r + __half2float(gm));
        }
        *reinterpret_cast<uint4*>(y + i) = vo;
        return;
    }
    for (size_t j = i; j < n; ++j) {
        const int row = (int)(j / (size_t)h);
        const __half sg_h = __float2half(owl_mas_sgate(sgate, row, sg_stride, sg_col));
        const float g = __half2float(sg_h);
        const float denom = 1.0f + __expf(-g);
        const float sh = __half2float(shared[j]);
        const __half gm = __float2half(sh / denom);
        y[j] = __float2half(__half2float(routed[j]) + __half2float(gm));
    }
}
