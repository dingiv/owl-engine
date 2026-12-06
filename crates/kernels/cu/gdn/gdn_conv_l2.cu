// ============================================================================
// GDN 核族:q/k 的 causal conv + L2 norm 单发
//
// 来源形状:/home/div/Documents/codes/repos/Strata/engine/src/kernels/cuda/
//   verify_kernels.cu::gdn_conv_l2_multi_kernel
//   (真实收益点:conv 输出不落全局再读,且一次 launch 同时完成 conv+silu+
//    L2;owl 旧链 = conv_fwd + l2norm 两发。)
//
// 映射(与 owl_gdn_l2norm_f16 同归约序,保证 q_n/k_n 位型不变):
//   grid = ceil(tokens*nk / 8), block = 256 (8 warps)
//   一 warp 一 (token, k-head);lane 持 4 个 channel:
//     i = lane, lane+32, lane+64, lane+96
//   conv: sum = x_t*w3 + h0*w0 + h1*w1 + h2*w2; silu
//   y 先按 F16 舍入(旧链 conv 输出是 F16),再平方做 L2:
//     sumsq = Σ y^2; 5 步 shfl_down; inv = rsqrt(sumsq + eps)
//   out = F16(y * inv)
//   token==0 的 warp 还写回 conv state = 本序列末 3 个输入 x(与 conv_fwd 同式)。
// ============================================================================

#include <cuda_fp16.h>

__device__ __forceinline__ float gdn_cl2_to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ __half gdn_cl2_from_float(float x) { return __float2half(x); }

__device__ __forceinline__ float gdn_cl2_warp_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

extern "C" __global__ void owl_gdn_conv_l2_f16(
    const __half *__restrict__ x,        // [total, nk*kd]
    const __half *__restrict__ w,        // [nk*kd, 4]
    float *__restrict__ state,           // [max_slots, nk*kd, 3]
    float *__restrict__ state_out,       // 同形;out == in ⇒ 原地
    const float *__restrict__ slots,     // [batch](负 = 全跳)
    const float *__restrict__ cu_seqlens, // [batch + 1]
    int batch, int tokens, int nk, int kd, float eps, int silu,
    __half *__restrict__ out) {          // [tokens, nk, kd]
    constexpr int WARPS = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31u;
    const int row = blockIdx.x * WARPS + warp;
    if (row >= tokens * nk) return;

    const int t = row / nk;
    const int head = row - t * nk;
    const int seq = blockIdx.y;
    if (seq >= batch) return;
    const int slot = (int)slots[seq];
    const int start = (int)cu_seqlens[seq];
    const int end = (int)cu_seqlens[seq + 1];
    const int seq_len = end - start;
    if (t >= seq_len) return;

    const int d = nk * kd;
    const __half *xrow = x + (size_t)(start + t) * d;
    __half *orow = out + (size_t)(start + t) * d;
    const int ch0 = head * kd;

    float yv[4];
    float st_old[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32 * j;
        const int ch = ch0 + c;
        const __half *wp = w + (size_t)ch * 4;
        const float w0 = gdn_cl2_to_float(wp[0]);
        const float w1 = gdn_cl2_to_float(wp[1]);
        const float w2 = gdn_cl2_to_float(wp[2]);
        const float w3 = gdn_cl2_to_float(wp[3]);
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (slot >= 0) {
            const float *sp = state + ((size_t)slot * d + ch) * 3;
            st_old[j][0] = sp[0];
            st_old[j][1] = sp[1];
            st_old[j][2] = sp[2];
        } else {
            st_old[j][0] = 0.0f;
            st_old[j][1] = 0.0f;
            st_old[j][2] = 0.0f;
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int pos = t - 3 + k;   // [hist(3) | x_0..]
            float hv;
            if (pos >= 0) {
                hv = gdn_cl2_to_float(xrow[(size_t)(pos - t) * d + ch]);
            } else if (slot >= 0) {
                hv = st_old[j][pos + 3];
            } else {
                hv = 0.0f;
            }
            if (k == 0) h0 = hv;
            else if (k == 1) h1 = hv;
            else h2 = hv;
        }
        const float xt = gdn_cl2_to_float(xrow[ch]);
        float sum = xt * w3;
        sum = __fmaf_rn(h0, w0, sum);
        sum = __fmaf_rn(h1, w1, sum);
        sum = __fmaf_rn(h2, w2, sum);
        if (silu) sum /= (1.0f + __expf(-sum));
        yv[j] = gdn_cl2_to_float(gdn_cl2_from_float(sum));
    }

    float sumsq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sumsq = __fmaf_rn(yv[j], yv[j], sumsq);
    }
    const float total = gdn_cl2_warp_sum(sumsq);
    const float inv = rsqrtf(fmaxf(total, 0.0f) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32 * j;
        orow[ch0 + c] = gdn_cl2_from_float(yv[j] * inv);
    }

    // state 写回:每序列只由 t==0 的 warp 写;末 3 个输入 = [hist | x] 的尾部。
    if (t == 0 && slot >= 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = lane + 32 * j;
            const int ch = ch0 + c;
            float *dst = state_out + ((size_t)slot * d + ch) * 3;
            const int n = seq_len;
            if (n >= 3) {
                dst[0] = gdn_cl2_to_float(x[(size_t)(end - 3) * d + ch]);
                dst[1] = gdn_cl2_to_float(x[(size_t)(end - 2) * d + ch]);
                dst[2] = gdn_cl2_to_float(x[(size_t)(end - 1) * d + ch]);
            } else {
                // 与 conv_fwd 的 hist_for_row(end) 退化同式:旧三槽 + 输入移位
                float h0 = st_old[j][0], h1 = st_old[j][1], h2 = st_old[j][2];
                for (int i = 0; i < n; ++i) {
                    const float xv = gdn_cl2_to_float(x[(size_t)(start + i) * d + ch]);
                    h0 = h1;
                    h1 = h2;
                    h2 = xv;
                }
                dst[0] = h0;
                dst[1] = h1;
                dst[2] = h2;
            }
        }
    }
}
