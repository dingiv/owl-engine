// ============================================================================
// GDN 核族:fold replay 的 q/k/v 三段 conv 单发
//
// fold 路径的 conv 输出**被丢弃**(只保留 conv state 副作用),因此不需要
// 一次 call 产出三个精确输出块 —— 这是 tap/fold 精确块契约下可安全融合的
// 一段。q/k/v 三段各用自己的 state 与权重,grid.z 选段:
//   z=0 q → 写 out(仅此段有输出,形状 [tokens, dq])
//   z=1 k / z=2 v → 只更新 state,不写 out
//
// 算术与 `owl_gdn_conv_fwd_f16` 的 t 循环逐式同源:
//   sum = x_t*w3 + hist0*w0 + hist1*w1 + hist2*w2; silu;
//   state = 本序列末 3 个**输入** x(不是 conv 输出)。
// m1 = accepted prefix + 1 ≤ 8,故不做 tile 并行;seq_len<3 的 state 用
// 旧三槽 + 输入移位(与 conv_fwd 的 `hist_for_row(end)` 退化同式)。
//
// **打包输入（2026-12-15）**：x_q/x_k/x_v 可以是**同一个打包基址**（fold 记录
// r0 = q|k|v 拼接行），段内寻址 = `base + row*xs + xo[seg] + channel`：
//   * `xs` = 打包行跨距（元素数；<=0 时退化为旧语义 xs = dim）；
//   * `xo_q/xo_k/xo_v` = 三段在行内的列偏移（旧路传 0）。
// 旧语义（三段各自连续的 [tokens, dim]）用 xs=dim, xo=0 表达，逐位同。
// 打包档把 verify 图里每层 3 发 `narrow_strided` 归零（30 层 ≈ −90 节点）。
// ============================================================================

#include <cuda_fp16.h>

__device__ __forceinline__ float gdn_cr3_to_float(__half x) { return __half2float(x); }
__device__ __forceinline__ __half gdn_cr3_from_float(float x) { return __float2half(x); }

extern "C" __global__ void owl_gdn_conv_replay3_f16(
    const __half *__restrict__ x_q,      // [total_tokens, dq]
    const __half *__restrict__ x_k,      // [total_tokens, dk]
    const __half *__restrict__ x_v,      // [total_tokens, dv]
    const __half *__restrict__ w_q,      // [dq, 4]
    const __half *__restrict__ w_k,      // [dk, 4]
    const __half *__restrict__ w_v,      // [dv, 4]
    float *__restrict__ st_q,            // [max_slots, dq, 3]
    float *__restrict__ st_k,
    float *__restrict__ st_v,
    float *__restrict__ st_q_out,
    float *__restrict__ st_k_out,
    float *__restrict__ st_v_out,
    const float *__restrict__ slots,     // [batch](负 = 全跳)
    const float *__restrict__ cu_seqlens, // [batch + 1]
    int batch, int dq, int dk, int dv, int silu,
    int xs,                              // 打包行跨距(<=0 ⇒ 退回旧语义 xs = dim)
    int xo_q, int xo_k, int xo_v,        // 三段在行内的列偏移(旧路 = 0)
    __half *__restrict__ out) {          // [total_tokens, dq](末参 = 输出)
    const int seg = blockIdx.z;
    if (seg < 0 || seg > 2) return;
    const int seq_idx = blockIdx.y;
    if (seq_idx >= batch) return;

    const int dim = seg == 0 ? dq : (seg == 1 ? dk : dv);
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= dim) return;

    const int slot = (int)slots[seq_idx];
    const int start = (int)cu_seqlens[seq_idx];
    const int end = (int)cu_seqlens[seq_idx + 1];
    const int seq_len = end - start;
    if (seq_len <= 0) return;

    const __half *x = seg == 0 ? x_q : (seg == 1 ? x_k : x_v);
    const int xoff = seg == 0 ? xo_q : (seg == 1 ? xo_k : xo_v);
    const int x_stride = xs > 0 ? xs : dim;
    const __half *w = seg == 0 ? w_q : (seg == 1 ? w_k : w_v);
    float *st = seg == 0 ? st_q : (seg == 1 ? st_k : st_v);
    float *st_out = seg == 0 ? st_q_out : (seg == 1 ? st_k_out : st_v_out);
    const bool valid = slot >= 0;

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float *state = nullptr;
    if (valid) {
        state = st + ((size_t)slot * dim + channel) * 3;
        h0 = state[0];
        h1 = state[1];
        h2 = state[2];
    }

    const __half *wp = w + (size_t)channel * 4;
    const float w0 = gdn_cr3_to_float(wp[0]);
    const float w1 = gdn_cr3_to_float(wp[1]);
    const float w2 = gdn_cr3_to_float(wp[2]);
    const float w3 = gdn_cr3_to_float(wp[3]);

    for (int t = 0; t < seq_len; ++t) {
        const float x_t =
            gdn_cr3_to_float(x[(size_t)(start + t) * (size_t)x_stride + (size_t)xoff + channel]);
        float sum = x_t * w3;
        sum = __fmaf_rn(h0, w0, sum);
        sum = __fmaf_rn(h1, w1, sum);
        sum = __fmaf_rn(h2, w2, sum);
        if (silu) sum /= (1.0f + __expf(-sum));
        if (seg == 0) {
            out[(size_t)(start + t) * dq + channel] = gdn_cr3_from_float(sum);
        }
        h0 = h1;
        h1 = h2;
        h2 = x_t;
    }

    if (valid) {
        float *dst = st_out + ((size_t)slot * dim + channel) * 3;
        dst[0] = h0;
        dst[1] = h1;
        dst[2] = h2;
    }
}
