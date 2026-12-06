// ============================================================================
// owl 逐元素乘常数(2026-10-20;GGUF 草稿 GEMM 的动态范围护栏)
//
// 为什么需要它:GGUF 块型 GEMM 的输出核写 `half*`(**F16 上限 65504**),
// 而 DFlash2 草稿的执行域是 BF16(BF16 才装得下残差流的动态范围)。草稿的
// GEMM 输出实测可达 ~6e4 ⇒ 直接 F16 落盘会饱和成 inf(静默 NaN 塌陷)。
//
// 用法 = **成对**的纯指数移位(2⁻ᵏ / 2ᵏ,k = 6):
//   x' = x · 2⁻⁶   (F16 输入侧,使 GEMM 输出 ≤ 65504)
//   y' = y_f16 → bf16 · 2⁶  (输出侧;2 的幂在 bf16 上**精确**,零舍入)
// 语义与"BF16 输出 GEMM"等价(相对精度仍由 F16 的 10-bit 尾数决定)。
//
// 槽序契约(注册表 params 同序;输出块固定末参):
//   T x, i32 n, f32 scale, T out
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// **2026-12-06 向量化**：VEC 元素/线程；逐元素 float 乘 + 回 T，逐位同式。
#define OWL_SCALE_KERNEL(NAME, T, VEC, TOF, FROMF) \
extern "C" __global__ void NAME(const T* __restrict__ x, int n, float scale, T* __restrict__ out) { \
    const size_t nn = (size_t)n; \
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x; \
    const size_t nth = (size_t)gridDim.x * blockDim.x; \
    const bool aligned = ((((unsigned long long)x | (unsigned long long)out) & 15ull) == 0ull); \
    const size_t nvec = aligned ? (nn / VEC) * VEC : 0; \
    for (size_t i = tid * VEC; i < nvec; i += nth * VEC) { \
        const uint4 vx = *reinterpret_cast<const uint4*>(x + i); \
        const T *hx = reinterpret_cast<const T*>(&vx); \
        uint4 vo; \
        T *ho = reinterpret_cast<T*>(&vo); \
        _Pragma("unroll") \
        for (int e = 0; e < VEC; ++e) { ho[e] = FROMF(TOF(hx[e]) * scale); } \
        *reinterpret_cast<uint4*>(out + i) = vo; \
    } \
    if (aligned) { \
        const size_t i = nvec + tid; \
        if (i < nn) { out[i] = FROMF(TOF(x[i]) * scale); } \
    } else { \
        for (size_t i = tid; i < nn; i += nth) { out[i] = FROMF(TOF(x[i]) * scale); } \
    } \
}

OWL_SCALE_KERNEL(owl_scale_f16, __half, 8, __half2float, __float2half)
OWL_SCALE_KERNEL(owl_scale_bf16, __nv_bfloat16, 8, __bfloat162float, __float2bfloat16)
