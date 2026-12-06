// owl 语义算子族:逐元素二元加(f32/f16/bf16)(2026-10-13 C 轮自 cu/owl/ops_pair.cu 按**算子族**拆出
// —— 一算子一 `.cu`,与 ops/elems.rs 的 `owl_add_*` 声明对望)。
//
// 宏展开模式(nvrtc 铁律:禁 host launcher/禁模板具名实例 —— 模板同单元
// 双实例会撞 PTX 入口名,server 按 load_function(name) 找核)。
// 实例行**自带类型化形参**(宏第三参 PARAMS)—— C2 签名互证按实例行解析
// (宏定义不携带类型,机器对账以实例为准)。
//
// 规则:读 T → to_float → float 计算 → from_float 写 T(存储换档,计算
// 精度不换档 —— float 累计)。命名统一前缀 owl_;**输出块固定末参**
// (槽序契约 4);标量 size_t/i32 与 Arg::U64/I32 严格对位。
// bf16 臂(E5-DF3 同日十四):DFlash2 草稿路径 BF16 化消费(fc 部分和累加)。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ---- dtype 桥(三 dtype;float 为恒等)----
template <typename T> __device__ __forceinline__ float owl_to_float(T x);
template <> __device__ __forceinline__ float owl_to_float<float>(float x) { return x; }
template <> __device__ __forceinline__ float owl_to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float owl_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ __forceinline__ float owl_from_float(float x);
template <> __device__ __forceinline__ float owl_from_float<float>(float x) { return x; }
template <> __device__ __forceinline__ float owl_from_float<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ float owl_from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// ---- add:out[i] = a[i] + b[i](残差)----
//
// **2026-12-06 向量化**：grid 由 `lower_kernel` 按 VEC 收窄（每线程 VEC 个
// 元素），16B 对齐走 `uint4` 主路；逐元素仍是 `float(a)+float(b)` 再回 T，
// 与旧标量核**逐位同式**。未对齐/尾部退回标量 grid-stride。
#define OWL_ADD_KERNEL(NAME, T, VEC, PARAMS) \
extern "C" __global__ void NAME PARAMS { \
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x; \
    const size_t nth = (size_t)gridDim.x * blockDim.x; \
    const bool aligned = ((((unsigned long long)a | (unsigned long long)b | \
                            (unsigned long long)out) & 15ull) == 0ull); \
    const size_t nvec = aligned ? (n / VEC) * VEC : 0; \
    for (size_t i = tid * VEC; i < nvec; i += nth * VEC) { \
        const uint4 va = *reinterpret_cast<const uint4*>(a + i); \
        const uint4 vb = *reinterpret_cast<const uint4*>(b + i); \
        const T *ha = reinterpret_cast<const T*>(&va); \
        const T *hb = reinterpret_cast<const T*>(&vb); \
        uint4 vo; \
        T *ho = reinterpret_cast<T*>(&vo); \
        _Pragma("unroll") \
        for (int e = 0; e < VEC; ++e) { \
            ho[e] = owl_from_float<T>(owl_to_float<T>(ha[e]) + owl_to_float<T>(hb[e])); \
        } \
        *reinterpret_cast<uint4*>(out + i) = vo; \
    } \
    if (aligned) { \
        const size_t i = nvec + tid; \
        if (i < n) { out[i] = owl_from_float<T>(owl_to_float<T>(a[i]) + owl_to_float<T>(b[i])); } \
    } else { \
        for (size_t i = tid; i < n; i += nth) { \
            out[i] = owl_from_float<T>(owl_to_float<T>(a[i]) + owl_to_float<T>(b[i])); \
        } \
    } \
}

OWL_ADD_KERNEL(owl_add_f32, float, 4, (const float* a, const float* b, float* out, const size_t n))
OWL_ADD_KERNEL(owl_add_f16, __half, 8, (const __half* a, const __half* b, __half* out, const size_t n))
OWL_ADD_KERNEL(owl_add_bf16, __nv_bfloat16, 8, (const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, const size_t n))
