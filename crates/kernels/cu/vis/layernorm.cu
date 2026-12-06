// owl 视觉塔算子族:LayerNorm(affine;f32/f16/bf16)(2026-10-15 vision-tower 第一刀)。
//
// 与 `ops/vis.rs` 的 `owl_layernorm_*` 声明对望(参数序逐字对齐,机器门 =
// `tests/op_tables.rs`)。
//
// 为什么单开一族:主干只有 RMSNorm(`owl_rmsnorm_*`,×(1+w) 语义、无均值、无
// bias);Qwen3.5-VL 视觉塔 27 层 × 2 个 norm 全是 **LayerNorm(affine, eps=1e-6)**
// —— 去均值 + 有 bias,不能靠喂参绕过(见 docs/arch/vision-tower-设计与CPU对拍.md §1.2 #5)。
//
// 数值口径(two-pass,与 torch.nn.LayerNorm 对齐):
//   ① mean = Σx / n(先归约一次)
//   ② var  = Σ(x-mean)² / n(biased;第二遍归约)⇒ 不做 E[x²]-mean²(抵消风险)
//   ③ y = (x-mean)·rsqrt(var+eps)·weight + bias
// 全链 float 累计(读 T → float → 写 T);**输出块固定末参**(槽序契约 4);
// 标量 i32/f32 与 Arg::I32/F32 严格对位。

#include <cuda_fp16.h>
#include <cuda_bf16.h>

// dtype 桥(本 TU 私有;`owl_to_float` 家族名已被 rmsnorm.cu 占用 ⇒ 前缀分域)
template <typename T> __device__ __forceinline__ float vis_to_float(T x);
template <> __device__ __forceinline__ float vis_to_float<float>(float x) { return x; }
template <> __device__ __forceinline__ float vis_to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float vis_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ __forceinline__ T vis_from_float(float x);
template <> __device__ __forceinline__ float vis_from_float<float>(float x) { return x; }
template <> __device__ __forceinline__ __half vis_from_float<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 vis_from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// 块内求和归约(结果落 smem[0];两次调用之间调用方自行 __syncthreads)
#define VIS_ROW_REDUCE(LOAD_EXPR)                                                  \
    {                                                                              \
        float local = 0.0f;                                                        \
        for (int c = threadIdx.x; c < n; c += blockDim.x) { local += (LOAD_EXPR); } \
        smem[threadIdx.x] = local;                                                 \
        __syncthreads();                                                           \
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {                             \
            if (threadIdx.x < s) { smem[threadIdx.x] += smem[threadIdx.x + s]; }    \
            __syncthreads();                                                       \
        }                                                                          \
    }

#define OWL_LAYERNORM_KERNEL(NAME, T, PARAMS)                                              \
extern "C" __global__ void NAME PARAMS {                                                   \
    extern __shared__ float smem[];                                                        \
    const int row = blockIdx.x;                                                            \
    const T *xin = x + (size_t)row * n;                                                    \
    T *y = out + (size_t)row * n;                                                          \
    if (n <= 0) { return; }                                                                \
    VIS_ROW_REDUCE(vis_to_float(xin[c]))                                                   \
    const float mean = smem[0] / (float)n;                                                 \
    __syncthreads();                                                                       \
    VIS_ROW_REDUCE((vis_to_float(xin[c]) - mean) * (vis_to_float(xin[c]) - mean))           \
    const float inv = rsqrtf(smem[0] / (float)n + eps);                                     \
    for (int c = threadIdx.x; c < n; c += blockDim.x) {                                     \
        const float xn = (vis_to_float(xin[c]) - mean) * inv;                               \
        y[c] = vis_from_float<T>(xn * vis_to_float(weight[c]) + vis_to_float(bias[c]));     \
    }                                                                                      \
}

// ⚠️ 实例行**必须单行**(签名互证门 `cu_sig::cu_params_of` 逐行解析,见 op_tables.rs):
OWL_LAYERNORM_KERNEL(owl_layernorm_f32, float, (const float* x, const float* weight, const float* bias, float* out, const int n, const float eps))
// **f16 专用向量化版（2026-12-01）**：视觉塔 n=1152/4304 恒偶，逐 half2
// 装载/写回（两趟归约仍保留 two-pass 数值口径）；尾部奇数元素回退标量。
// 原标量版 110 次调用 5.7ms（CUPTI），half2 把每线程访存指令数减半。
extern "C" __global__ void owl_layernorm_f16(
    const __half* x, const __half* weight, const __half* bias, __half* out,
    const int n, const float eps)
{
    extern __shared__ float smem[];
    const int row = blockIdx.x;
    const __half *xin = x + (size_t)row * n;
    __half *y = out + (size_t)row * n;
    if (n <= 0) { return; }
    const int step = blockDim.x * 2;

    float local = 0.0f;
    int c = threadIdx.x * 2;
    for (; c + 1 < n; c += step) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(xin + c));
        local += f.x + f.y;
    }
    if (c < n) { local += __half2float(xin[c]); }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { smem[threadIdx.x] += smem[threadIdx.x + s]; }
        __syncthreads();
    }
    const float mean = smem[0] / (float)n;
    __syncthreads();

    local = 0.0f;
    c = threadIdx.x * 2;
    for (; c + 1 < n; c += step) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(xin + c));
        const float d0 = f.x - mean;
        const float d1 = f.y - mean;
        local += d0 * d0 + d1 * d1;
    }
    if (c < n) {
        const float d = __half2float(xin[c]) - mean;
        local += d * d;
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { smem[threadIdx.x] += smem[threadIdx.x + s]; }
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / (float)n + eps);

    c = threadIdx.x * 2;
    for (; c + 1 < n; c += step) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(xin + c));
        const float2 w = __half22float2(*reinterpret_cast<const __half2*>(weight + c));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(bias + c));
        const __half2 o = __floats2half2_rn(
            (f.x - mean) * inv * w.x + b.x,
            (f.y - mean) * inv * w.y + b.y);
        *reinterpret_cast<__half2*>(y + c) = o;
    }
    if (c < n) {
        y[c] = __float2half((__half2float(xin[c]) - mean) * inv * __half2float(weight[c]) + __half2float(bias[c]));
    }
}
OWL_LAYERNORM_KERNEL(owl_layernorm_bf16, __nv_bfloat16, (const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, __nv_bfloat16* out, const int n, const float eps))

// ============================================================================
// ⑥ Add + LayerNorm 融合（2026-12-07 视觉塔性能刀）
//
// 塔的残差链每层两次 `x += y; ln = LayerNorm(x)`：旧路径两发核 + 一次多余的
// `x` 全量读回。本核一次写 **两个输出**：
//   · `sum`（= 新的残差基，下一层 residual 用）
//   · `out`（= LN(sum)，norm2/norm1 用）
// ⇒ 省 1 发/层（27 层 ≈ 54 发）+ 一次 [T,hidden] 读写。
//
// 语义与两步逐位同源：`sum` 先落 f16（与 `owl_add_f16` 同舍入），LN 从**落盘
// 后的 sum** 读（与旧路径 LayerNorm 读 f16 sum 一致）；two-pass mean/var
// 口径照抄 §上方（不做 E[x²]-mean²）。
//
// 槽序：`ln_out` 是 **dest**（`Op::CallDst` 的 O 槽 = 节点值，消费者天然依赖），
// `sum_out` 是**侧输出**（`t_inout` 父块；它的消费者同时依赖 ln 的后继 ⇒
// 对写者有传递依赖）。参数序与 `ops/vis.rs::AddLayernormF16` 逐字对齐。
// ============================================================================
extern "C" __global__ void owl_add_layernorm_f16(
    const __half* x, const __half* addend,
    const __half* weight, const __half* bias,
    __half* ln_out, __half* sum_out,
    const int n, const float eps)
{
    extern __shared__ float smem[];
    const int row = blockIdx.x;
    const __half *xin = x + (size_t)row * n;
    const __half *ain = addend + (size_t)row * n;
    __half *srow = sum_out + (size_t)row * n;
    __half *y = ln_out + (size_t)row * n;
    if (n <= 0) { return; }

    // ① sum = x + addend（落 f16）+ Σ
    float local = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float v = __half2float(xin[c]) + __half2float(ain[c]);
        srow[c] = __float2half(v);
        local += v;
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { smem[threadIdx.x] += smem[threadIdx.x + s]; }
        __syncthreads();
    }
    const float mean = smem[0] / (float)n;
    __syncthreads();

    // ② var = Σ(sum-mean)²
    local = 0.0f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float d = __half2float(srow[c]) - mean;
        local += d * d;
    }
    smem[threadIdx.x] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { smem[threadIdx.x] += smem[threadIdx.x + s]; }
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / (float)n + eps);

    // ③ out = (sum-mean)·inv·w + b
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float xn = (__half2float(srow[c]) - mean) * inv;
        y[c] = __float2half(xn * __half2float(weight[c]) + __half2float(bias[c]));
    }
}
