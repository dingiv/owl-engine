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

// ============================================================================
// ④ `owl_gdn_conv3_f16` —— **q|k|v 三段 conv 单发**（F8a，2026-12-10）
//
// 旧链（verify 档，每 GDN 层）：6 发 `narrow_strided`（q/k/v 的 x 段 + 3 个
// conv 权重段）+ `conv_l2(q)` + `conv_l2(k)` + `conv_fwd(v)` = **9 发**。
// 本核：x 走**基址+行跨距+段偏移**、权重走**行段偏移**（`conv1d` 的 q|k|v 段
// 行号 0 / kd / 2kd），grid.y = 3 个 segment ⇒ 3 发变 1 发、6 个 narrow 消失。
//
// 逐位要点（与 `owl_gdn_conv_l2_f16` / `owl_gdn_conv_fwd_f16` **同式**）：
//   - conv：`sum = x_t·w3 + h0·w0 + h1·w1 + h2·w2`（同 fma 序）→ 先铸 f16；
//   - seg<2（q/k）：再做 L2（同 5 步 shfl_down 归约、`rsqrtf(max(total,0)+eps)`）；
//   - seg==2（v）：只做 silu（`sum/(1+expf(-sum))`），输出直接是 f16；
//   - state 写回：`t==0` 的 warp 写「本序列末 3 个输入」，len<3 时按移位寄存器
//     退化（与 conv_fwd 的 `hist_for_row(end)` 同式）。
// 前提：`kd == vd`（本核按 `max(nk,nv)` 铺 warp；两段通道宽相同）、
//       `act_silu == false`（Qwen4 的 sigmoid 档；Qwen3.5 的 silu 走旧路）。
// ============================================================================
extern "C" __global__ void owl_gdn_conv3_f16(
    const __half *__restrict__ x,          // [tokens, stride]（qkv 基址）
    const __half *__restrict__ w,          // [nk*kd + nk*kd + nv*vd, 4]
    float *__restrict__ st_q, float *__restrict__ stq_out,
    float *__restrict__ st_k, float *__restrict__ stk_out,
    float *__restrict__ st_v, float *__restrict__ stv_out,
    const float *__restrict__ slots,
    const float *__restrict__ cu_seqlens,
    int batch, int tokens, int nk, int kd, int nv, int vd, int stride,
    float eps, int write_state,
    __half *__restrict__ out_q,           // [T, nk, kd]
    __half *__restrict__ out_k,           // [T, nk, kd]
    __half *__restrict__ out_v) {          // [T, nv, vd]（节点输出）
    constexpr int WARPS = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31u;
    const int seg = (int)blockIdx.y;       // 0=q 1=k 2=v
    if (seg > 2) return;
    const int heads = (seg == 2) ? nv : nk;
    const int row = blockIdx.x * WARPS + warp;
    if (row >= tokens * heads) return;

    const int t = row / heads;
    const int head = row - t * heads;
    const int seq = blockIdx.z;
    if (seq >= batch) return;
    const int slot = (int)slots[seq];
    const int start = (int)cu_seqlens[seq];
    const int end = (int)cu_seqlens[seq + 1];
    const int seq_len = end - start;
    if (t >= seq_len) return;

    // 段偏移（qkv 的**列偏移** = 段总宽，不是单 head 宽）与 conv 权重的行偏移
    const int kdim = nk * kd;              // q/k 段总宽（key_dim）
    const int xoff = (seg == 0) ? 0 : (seg == 1 ? kdim : 2 * kdim);
    const int wrow0 = xoff;                // conv1d 行序 = q|k|v 段拼接
    float *st_in = (seg == 0) ? st_q : (seg == 1 ? st_k : st_v);
    float *st_out = (seg == 0) ? stq_out : (seg == 1 ? stk_out : stv_out);
    // 三段各写**独立缓冲**：verify 的 fold 记录（tap）把 q_n/k_n/v_c 当
    // step 输出，切片视图的 block 是整块 ⇒ 会撞「归约 ≠ 声明」门。
    __half *out = (seg == 0) ? out_q : (seg == 1 ? out_k : out_v);

    const __half *xrow = x + (size_t)(start + t) * (size_t)stride + (size_t)xoff;
    __half *orow = out + (size_t)(start + t) * (size_t)heads * (size_t)kd;
    const int ch0 = head * kd;
    const size_t std = (size_t)heads * (size_t)kd;   // 段内行跨距（= out 的行距）

    float yv[4];
    float st_old[4][3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = lane + 32 * j;
        const int ch = ch0 + c;
        const __half *wp = w + (size_t)(wrow0 + ch) * 4;
        const float w0 = gdn_cl2_to_float(wp[0]);
        const float w1 = gdn_cl2_to_float(wp[1]);
        const float w2 = gdn_cl2_to_float(wp[2]);
        const float w3 = gdn_cl2_to_float(wp[3]);
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
        if (slot >= 0) {
            const float *sp = st_in + ((size_t)slot * std + (size_t)ch) * 3;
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
            const int pos = t - 3 + k;
            float hv;
            if (pos >= 0) {
                hv = gdn_cl2_to_float(xrow[(size_t)(pos - t) * (size_t)stride + ch]);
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
        // 三段都先 silu（旧链 conv_l2 的 silu=1 / conv_fwd 的 silu 分支同式）
        sum /= (1.0f + __expf(-sum));
        if (seg == 2) {
            // v 段：silu 后直接落 f16
            orow[ch0 + c] = gdn_cl2_from_float(sum);
            yv[j] = 0.0f;
        } else {
            // q/k 段：先铸 f16（旧链 conv 输出是 f16），再进 L2
            yv[j] = gdn_cl2_to_float(gdn_cl2_from_float(sum));
        }
    }

    if (seg != 2) {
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
    }

    // state 写回（每序列只由 t==0 的 warp 写；`write_state=0` = spec verify 档，
    // 出态由 fold 的 conv 重放提交 ⇒ 这条写是白写）
    if (write_state != 0 && t == 0 && slot >= 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = lane + 32 * j;
            const int ch = ch0 + c;
            float *dst = st_out + ((size_t)slot * std + (size_t)ch) * 3;
            const int n = seq_len;
            if (n >= 3) {
                dst[0] = gdn_cl2_to_float(x[(size_t)(end - 3) * (size_t)stride + (size_t)xoff + ch]);
                dst[1] = gdn_cl2_to_float(x[(size_t)(end - 2) * (size_t)stride + (size_t)xoff + ch]);
                dst[2] = gdn_cl2_to_float(x[(size_t)(end - 1) * (size_t)stride + (size_t)xoff + ch]);
            } else {
                float h0 = st_old[j][0], h1 = st_old[j][1], h2 = st_old[j][2];
                for (int i = 0; i < n; ++i) {
                    const float xv = gdn_cl2_to_float(
                        x[(size_t)(start + i) * (size_t)stride + (size_t)xoff + ch]);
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
