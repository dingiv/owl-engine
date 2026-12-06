// owl_ple_gate_f16 —— PLE 门控 + 双 RMSNorm(单核融合)。
//
// 语义(与 `crates/models/src/ple/math.rs::ple_gate` 逐元素等价):
//
//   d      = <RMSNorm(key_c), RMSNorm(hidden_c)> / sqrt(H)
//   g      = sigmoid(sign(d) · sqrt(max(|d|, 1e-6)))
//   gated  = g · value                      # 每个 branch 一份(共享 value)
//   conv_in= RMSNorm(gated_c)               # 每 branch 独立
//
// 布局:
//   key    [T, C]   C = hc·H(每 token 一条,行内 branch-major)
//   value  [T, H]
//   hidden [T, C]
//   nk/nq/ncw [C](零中心:×(1+w))
//   out    [T, 2C](前半 = gated,后半 = conv_in;单输出块,免二次分发)
//
// 归约纪律:全部 f32 累加 + warp 树 + 跨 warp 共享内存树(确定性:同输入
// 同输出,与 block/线程数无关的固定形状 ⇒ 图回放安全)。RMSNorm 用
// `rsqrtf(mean(x²)+eps)`,与 host 参考的 `1/sqrt(...)` 在 f32 上等价到
// 1 ulp;出口 f16 RNE。

#include <cuda_fp16.h>
#include <cstddef>

namespace {

/// 确定性块内求和(8 个 warp 以内;blockDim.x = 256)
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = (blockDim.x + 31) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    __syncthreads(); // 上一轮消费者读完 smem[0] 再覆盖
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    float r = (threadIdx.x < nwarp) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            r += __shfl_down_sync(0xffffffffu, r, off);
        }
        if (lane == 0) {
            smem[0] = r;
        }
    }
    __syncthreads();
    return smem[0];
}

}  // namespace

extern "C" __global__ void owl_ple_gate_f16(
    const __half* __restrict__ key,    // [T, C]
    const __half* __restrict__ value,  // [T, H]
    const __half* __restrict__ hidden, // [T, C]
    const __half* __restrict__ nk,     // [C]
    const __half* __restrict__ nq,     // [C]
    const __half* __restrict__ ncw,    // [C]
    size_t T,
    size_t H,
    size_t hc,
    float eps,
    __half* __restrict__ out) // [T, 2C]
{
    __shared__ float smem[32];
    const size_t tb = blockIdx.x; // t·hc + b
    const size_t t = tb / hc;
    const size_t b = tb - t * hc;
    const size_t C = H * hc;
    const size_t row = t * C + b * H;
    const size_t vrow = t * H;
    const size_t nb = b * H;

    // ① 两路 RMS 的平方和(同一趟读)
    float sk = 0.0f;
    float sq = 0.0f;
    for (size_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float k = __half2float(key[row + j]);
        const float q = __half2float(hidden[row + j]);
        sk += k * k;
        sq += q * q;
    }
    sk = block_sum(sk, smem);
    sq = block_sum(sq, smem);
    const float inv_k = rsqrtf(sk / (float)H + eps);
    const float inv_q = rsqrtf(sq / (float)H + eps);

    // ② 归一化点积(RMSNorm 各自 per-branch,零中心 ×(1+w))
    float dot = 0.0f;
    for (size_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float kn = __half2float(key[row + j]) * inv_k * (1.0f + __half2float(nk[nb + j]));
        const float qn =
            __half2float(hidden[row + j]) * inv_q * (1.0f + __half2float(nq[nb + j]));
        dot += kn * qn;
    }
    dot = block_sum(dot, smem);

    // ③ 门控标量(sign·sqrt(max(|d|,1e-6)) 的 sigmoid)
    const float d = dot / sqrtf((float)H);
    const float ad = fmaxf(fabsf(d), 1e-6f);
    const float sign = (d < 0.0f) ? -1.0f : ((d > 0.0f) ? 1.0f : 0.0f);
    const float g = 1.0f / (1.0f + expf(-(sign * sqrtf(ad))));

    // ④ gated 的 RMS(用 f32 原值算,不经过 f16 回读)
    float sg = 0.0f;
    for (size_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float gv = g * __half2float(value[vrow + j]);
        sg += gv * gv;
    }
    sg = block_sum(sg, smem);
    const float inv_g = rsqrtf(sg / (float)H + eps);

    // ⑤ 写出口:gated 前半 + conv_in 后半
    for (size_t j = threadIdx.x; j < H; j += blockDim.x) {
        const float gv = g * __half2float(value[vrow + j]);
        out[row + j] = __float2half_rn(gv);
        const float cv = gv * inv_g * (1.0f + __half2float(ncw[nb + j]));
        out[T * C + row + j] = __float2half_rn(cv);
    }
}
