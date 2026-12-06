// ============================================================================
// owl 逐元素 scale→silu 融合（2026-12-09）
//
// 语义 = 逐位等价于 `owl_scale_f16(x, n, scale)` 后再 `owl_silu_f16`：
//   中间结果按 f16 落盘一次（scale 核写 T），再读回算 silu —— 融合核在
//   寄存器里复现这一步 `__float2half`，数值逐位相同（门 = scale_silu_matches_chain）。
//
// 动机：HC 链里 `scale16(low, 1/hc).silu()` 每层 2 次（40 层 = 80 发/步），
// 两个 1-CTA 级小核的固定成本远大于 4 KB 数据本身。
//
// 槽序契约（注册表 params 同序；输出块固定末参）：
//   T x, i32 n, f32 scale, T out
// ============================================================================
#include <cuda_fp16.h>

__device__ __forceinline__ float owl_ss_silu_f(float x) {
    return x / (1.0f + expf(-x));
}

extern "C" __global__ void owl_scale_silu_f16(
    const __half* __restrict__ x, int n, float scale, __half* __restrict__ out) {
    constexpr int VEC = 8;
    const size_t nn = (size_t)n;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nth = (size_t)gridDim.x * blockDim.x;
    const bool aligned =
        ((((unsigned long long)x | (unsigned long long)out) & 15ull) == 0ull);
    const size_t nvec = aligned ? (nn / VEC) * VEC : 0;
    for (size_t i = tid * VEC; i < nvec; i += nth * VEC) {
        const uint4 vx = *reinterpret_cast<const uint4*>(x + i);
        const __half* hx = reinterpret_cast<const __half*>(&vx);
        uint4 vo;
        __half* ho = reinterpret_cast<__half*>(&vo);
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            // scale 核的落盘（f16）→ silu 核的读入：逐位同式
            const float t = __half2float(__float2half(__half2float(hx[e]) * scale));
            ho[e] = __float2half(owl_ss_silu_f(t));
        }
        *reinterpret_cast<uint4*>(out + i) = vo;
    }
    if (aligned) {
        const size_t i = nvec + tid;
        if (i < nn) {
            const float t = __half2float(__float2half(__half2float(x[i]) * scale));
            out[i] = __float2half(owl_ss_silu_f(t));
        }
    } else {
        for (size_t i = tid; i < nn; i += nth) {
            const float t = __half2float(__float2half(__half2float(x[i]) * scale));
            out[i] = __float2half(owl_ss_silu_f(t));
        }
    }
}
