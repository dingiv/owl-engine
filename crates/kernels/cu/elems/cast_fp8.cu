// f16 → FP8(e4m3) 量化铸（视觉塔 fp8 GEMM 的激活/权重入口；2026-12-11）
//
// 语义：`out[i] = satfinite_e4m3(x[i] * inv_scale)`。
//
// ⚠️ 为什么用**固定** inv_scale 而不是 amax 动态缩放：e4m3 是**浮点**格式
// （4 位指数 + 3 位尾数），正常数区间的**相对精度与缩放无关**；动态 amax 只
// 影响越界钳位（SATFINITE）与次正规下界。塔的线性层输入量级稳定（LN 后
// ~N(0,1)），固定量程换来「少一发 amax 归约核 + 少一次全张量读」。
// 量程常数在 models 侧（`vision::FP8_*`），本核只吃 inv_scale。
//
// 输出末参（契约 4）。
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

// 4 个 float → 4 个 e4m3 字节（打包成一个 u32；e4m3x2 转换指令）
__device__ __forceinline__ unsigned int owl_pack4_e4m3(float a, float b, float c, float d) {
    const unsigned int lo =
        (unsigned int)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const unsigned int hi =
        (unsigned int)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

// **每线程 8 元素**（16B 读 / 8B 写）：激活铸是纯带宽核，标量版在
// 3520 patch 上是 111 发 × ~20µs；向量化后 ~1.3ms/轮（2026-12-11）。
// grid 由 models `vector_width("owl_cast_fp8_f16") = 8` 对齐。
extern "C" __global__ void owl_cast_fp8_f16(const __half *__restrict__ x,
                                            int n,
                                            float inv_scale,
                                            unsigned char *__restrict__ out) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
    if (aligned && i + 8 <= n) {
        const uint4 v = *reinterpret_cast<const uint4 *>(x + i);
        const __half2 h0 = *reinterpret_cast<const __half2 *>(&v.x);
        const __half2 h1 = *reinterpret_cast<const __half2 *>(&v.y);
        const __half2 h2 = *reinterpret_cast<const __half2 *>(&v.z);
        const __half2 h3 = *reinterpret_cast<const __half2 *>(&v.w);
        const unsigned int w0 = owl_pack4_e4m3(__half2float(h0.x) * inv_scale,
                                               __half2float(h0.y) * inv_scale,
                                               __half2float(h1.x) * inv_scale,
                                               __half2float(h1.y) * inv_scale);
        const unsigned int w1 = owl_pack4_e4m3(__half2float(h2.x) * inv_scale,
                                               __half2float(h2.y) * inv_scale,
                                               __half2float(h3.x) * inv_scale,
                                               __half2float(h3.y) * inv_scale);
        uint2 o;
        o.x = w0;
        o.y = w1;
        *reinterpret_cast<uint2 *>(out + i) = o;
        return;
    }
    // 尾巴/非对齐：逐元素跑完本线程的 8 元素（grid 仍按 /8 展开）
    for (int t = 0; t < 8; ++t) {
        const int j = i + t;
        if (j < n) {
            out[j] = (unsigned char)__nv_cvt_float_to_fp8(
                __half2float(x[j]) * inv_scale, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

// bf16 源（视觉塔权重源 = BF16 checkpoint；装载期设备铸臂用）
extern "C" __global__ void owl_cast_fp8_bf16(const __nv_bfloat16 *__restrict__ x,
                                             int n,
                                             float inv_scale,
                                             unsigned char *__restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __bfloat162float(x[i]) * inv_scale;
        out[i] = (unsigned char)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}
