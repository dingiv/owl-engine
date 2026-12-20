// owl_ple_conv_*_f16 —— PLE 的跨步 dilated depthwise short conv + SiLU。
//
// 语义(与 `crates/models/src/ple/math.rs::DilatedConvState` 等价):
//
//   decode 单步: for k in 0..K:
//       tap = k·D
//       v   = (tap < S) ? state[c, tap] : x_t[c]        # 最后一 tap = 当前 token
//       acc += w[c,k]·v
//   out_t[c] = SiLU(acc);state = (state ++ x) 的最后 S 个 token
//
// 两个核 = 两种批形:
// - **prefill**:单序列 T 个 token(一次吃一个 chunk;数学上等于逐 token 步进,
//   门在 `ple_lookup_gate` / models 单测里锁死);
// - **step**:B 条序列各 1 token(`slots[b]` 给出各自的 state 槽;同槽重复
//   = 调用方错误,核内不做仲裁)。
//
// 布局:
//   x      [T, C] / [B, C]      f16(channels = hc·H)
//   w      [C, K]               f16(depthwise:每通道 K 个系数)
//   state  [slots, C, S]        f32(跨步状态;S = (K-1)·D)
//   slots  [1] / [B]            f32(槽号;< 0 = padding:跳写 state 与 out)
//   out    [T, C] / [B, C]      f16(SiLU 后)
//
// 线程映射(两核同构):block = (32, y),warp 内连续 32 通道 ⇒ x/out 合并访存;
// prefill 的 y 维分摊 token,每通道由唯一线程在结尾写 state(无竞态)。

#include <cuda_fp16.h>
#include <cstddef>

namespace {

__device__ __forceinline__ float silu_f(float v) {
    return v * (1.0f / (1.0f + expf(-v)));
}

/// prefill 状态推进:把 `new_len` 个 token 的左移/追加逻辑集中在这里。
/// `state_len` = (K-1)·D(与 x 的 token 数无关)。
__device__ __forceinline__ void advance_state(
    float* __restrict__ st,  // [state_len] 本通道
    const __half* __restrict__ x, // [T, C](列 c)
    size_t t_tokens,
    size_t c,
    size_t C,
    size_t state_len)
{
    if (t_tokens >= state_len) {
        for (size_t i = 0; i < state_len; ++i) {
            st[i] = __half2float(x[(t_tokens - state_len + i) * C + c]);
        }
    } else {
        // 旧状态尾部 (state_len - t) 个,再接本 chunk
        for (size_t i = 0; i + t_tokens < state_len; ++i) {
            st[i] = st[i + t_tokens];
        }
        for (size_t i = 0; i < t_tokens; ++i) {
            st[state_len - t_tokens + i] = __half2float(x[i * C + c]);
        }
    }
}

}  // namespace

/// **prefill**:单序列,`slots[0]` = 槽号。
extern "C" __global__ void owl_ple_conv_prefill_f16(
    const __half* __restrict__ x,     // [T, C]
    const __half* __restrict__ w,     // [C, K]
    float* __restrict__ state,        // [slots, C, state_len]
    const float* __restrict__ slots,  // [1]
    size_t T,
    size_t C,
    size_t K,
    size_t D,
    size_t state_len,
    __half* __restrict__ out) // [T, C]
{
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    const int slot = (int)slots[0];
    float* st = state + (size_t)slot * C * state_len + c * state_len;

    for (size_t t = threadIdx.y; t < T; t += blockDim.y) {
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const size_t h = t + k * D;
            const float v = (h < state_len) ? st[h]
                                            : __half2float(x[(h - state_len) * C + c]);
            acc += __half2float(w[c * K + k]) * v;
        }
        out[t * C + c] = __float2half_rn(silu_f(acc));
    }

    __syncthreads(); // 全部 token 读完 x/state 后再推进状态
    if (threadIdx.y == 0 && slot >= 0) {
        advance_state(st, x, T, c, C, state_len);
    }
}

/// **step**:B 条序列 × 1 token(各用自己的 state 槽)。
extern "C" __global__ void owl_ple_conv_step_f16(
    const __half* __restrict__ x,     // [B, C]
    const __half* __restrict__ w,     // [C, K]
    float* __restrict__ state,        // [slots, C, state_len]
    const float* __restrict__ slots,  // [B]
    size_t B,
    size_t C,
    size_t K,
    size_t D,
    size_t state_len,
    __half* __restrict__ out) // [B, C]
{
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t b = blockIdx.y;
    if (c >= C || b >= B) {
        return;
    }
    const int slot = (int)slots[b];
    if (slot < 0) {
        return; // padding:不写 state、不写 out(与 GDN 同律)
    }
    float* st = state + (size_t)slot * C * state_len + c * state_len;
    const float xt = __half2float(x[b * C + c]);

    float acc = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        const size_t tap = k * D;
        const float v = (tap < state_len) ? st[tap] : xt;
        acc += __half2float(w[c * K + k]) * v;
    }
    out[b * C + c] = __float2half_rn(silu_f(acc));

    for (size_t i = 0; i + 1 < state_len; ++i) {
        st[i] = st[i + 1];
    }
    if (state_len > 0) {
        st[state_len - 1] = xt;
    }
}

// ============================================================================
// 投机 verify 专用：conv 输出照旧（读旧 state），但**不原地改 state**；
// 把「接受前 n 行（n=1..T）」的 conv 状态候选写到 state_cand[T,C,S]。
// host 收 m 后按 n=m+1 拷回主 state（与 QSA carry candidates 同律）。
// ============================================================================
extern "C" __global__ void owl_ple_conv_prefill_spec_f16(
    const __half* __restrict__ x,     // [T, C]
    const __half* __restrict__ w,     // [C, K]
    const float* __restrict__ state,  // [slots, C, state_len]（只读）
    const float* __restrict__ slots,  // [1]
    size_t T,
    size_t C,
    size_t K,
    size_t D,
    size_t state_len,
    float* __restrict__ state_cand,   // [T, C, state_len]（候选；n=1..T）
    __half* __restrict__ out)         // [T, C]
{
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    const int slot = (int)slots[0];
    const float* st = state + (size_t)(slot >= 0 ? slot : 0) * C * state_len +
                      c * state_len;

    for (size_t t = threadIdx.y; t < T; t += blockDim.y) {
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
            const size_t h = t + k * D;
            const float v = (h < state_len) ? st[h]
                                            : __half2float(x[(h - state_len) * C + c]);
            acc += __half2float(w[c * K + k]) * v;
        }
        out[t * C + c] = __float2half_rn(silu_f(acc));
    }

    __syncthreads();
    if (threadIdx.y == 0 && slot >= 0) {
        for (size_t n = 1; n <= T; ++n) {
            float* dst = state_cand + ((n - 1) * C + c) * state_len;
            if (n >= state_len) {
                for (size_t i = 0; i < state_len; ++i) {
                    dst[i] = __half2float(x[(n - state_len + i) * C + c]);
                }
            } else {
                for (size_t i = 0; i + n < state_len; ++i) {
                    dst[i] = st[i + n];
                }
                for (size_t i = 0; i < n; ++i) {
                    dst[state_len - n + i] = __half2float(x[i * C + c]);
                }
            }
        }
    }
}
