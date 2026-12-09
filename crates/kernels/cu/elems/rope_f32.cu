#include <cuda_fp16.h>

// rope:rotate-half partial(Qwen3.5 实测配对;rotary_dim 64/256,pair (i, i+half))
// ⚠️ 2026-09-26 实证翻案:config `mrope_interleaved` 指三网格在频率维交错
// (recomposition_frequencies slice(·,·,3)),非 GPT-J 相邻对 —— HF 探针裁决
// rotate-half maxdiff 6e-8 / 相邻对 2.5(qwen3_5 modeling 源码同证:
// apply_rotary_pos_emb = rotate_half 形态,attention forward 无重排)。
// fused 不做(q/k 独立发射,单输出契约);一 block 一 token。
// 标量形参 = size_t(与 Arg::U64/arg_usize 8 字节严格对位);
// 输出块固定末参(槽序契约 4)。
extern "C" __global__ void owl_rope_half_partial_f32(
    const float* x,            // [tokens, heads, head_dim]
    const float* cos_t,        // [max_pos, half]
    const float* sin_t,        // [max_pos, half]
    const float* pos,          // [tokens](f32 数值形态)
    size_t heads, size_t head_dim, size_t half,
    float* out) {              // [tokens, heads, head_dim]
    unsigned int t = blockIdx.x;
    unsigned int p = (unsigned int)pos[t];
    const float* c = cos_t + (unsigned long long)p * half;
    const float* s = sin_t + (unsigned long long)p * half;
    // 每对 (head, i) 只算一次；旧实现让 128 个线程各自跑完整 heads×half
    // 循环并写同一地址，视觉塔 13 层因此白付 ~27ms。
    for (unsigned int idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const float* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        float* od = out + ((unsigned long long)t * heads + h) * head_dim;
        float a = xs[i], b = xs[i + half];
        od[i]        = a * c[i] - b * s[i];
        od[i + half] = b * c[i] + a * s[i];
    }
    for (unsigned int h = 0; h < heads; ++h) {
        const float* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        float* od = out + ((unsigned long long)t * heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];   // partial:旋转维之外直通
        }
    }
}

// f16 基线变体(F3):x/表 half → float 旋转 → 写 half;pos 恒 f32。
// 语义与 f32 版逐式同源(rotate-half partial;partial 维直通)。
extern "C" __global__ void owl_rope_half_partial_f16(
    const __half* x,           // [tokens, heads, head_dim]
    const __half* cos_t,       // [max_pos, half]
    const __half* sin_t,       // [max_pos, half]
    const float* pos,          // [tokens](f32 数值形态)
    size_t heads, size_t head_dim, size_t half,
    __half* out) {             // [tokens, heads, head_dim]
    unsigned int t = blockIdx.x;
    unsigned int p = (unsigned int)pos[t];
    const __half* c = cos_t + (unsigned long long)p * half;
    const __half* s = sin_t + (unsigned long long)p * half;
    // 每对 (head, i) 只算一次（旧实现 128 线程重复同一 heads×half 循环）。
    for (unsigned int idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const __half* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long)t * heads + h) * head_dim;
        float a = __half2float(xs[i]), b = __half2float(xs[i + half]);
        float cf = __half2float(c[i]), sf = __half2float(s[i]);
        od[i]        = __float2half(a * cf - b * sf);
        od[i + half] = __float2half(b * cf + a * sf);
    }
    for (unsigned int h = 0; h < heads; ++h) {
        const __half* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long)t * heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];   // partial:旋转维之外直通
        }
    }
}

// ── 逆 rope(derope):rotate-half 的逆 ────────────────────────────────────────
// 用途(KVMem 位置一致性,2026-10-27):host/NVMe 层要存**去位置的 raw K**
// (论文 KVMem §4.4 的 authority),恢复时再按**紧凑位置** re-RoPE。
// 正向: od[i] = a·c − b·s; od[i+half] = b·c + a·s
// 逆:   od[i] = a·c + b·s; od[i+half] = b·c − a·s   (即 θ → −θ)
// 逐式与 `owl_store::derope_pair` 同源(单源律:那支是 host 参考)。
extern "C" __global__ void owl_derope_half_partial_f32(
    const float* x,            // [tokens, heads, head_dim](post-RoPE)
    const float* cos_t,        // [max_pos, half]
    const float* sin_t,        // [max_pos, half]
    const float* pos,          // [tokens](原位置)
    size_t heads, size_t head_dim, size_t half,
    float* out) {              // [tokens, heads, head_dim](raw K)
    unsigned int t = blockIdx.x;
    unsigned int p = (unsigned int)pos[t];
    const float* c = cos_t + (unsigned long long)p * half;
    const float* s = sin_t + (unsigned long long)p * half;
    // 每对 (head, i) 只算一次（与正向 rope 同修）。
    for (unsigned int idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const float* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        float* od = out + ((unsigned long long)t * heads + h) * head_dim;
        float a = xs[i], b = xs[i + half];
        od[i]        = a * c[i] + b * s[i];
        od[i + half] = b * c[i] - a * s[i];
    }
    for (unsigned int h = 0; h < heads; ++h) {
        const float* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        float* od = out + ((unsigned long long)t * heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];   // partial:旋转维之外直通
        }
    }
}

extern "C" __global__ void owl_derope_half_partial_f16(
    const __half* x,
    const __half* cos_t,
    const __half* sin_t,
    const float* pos,
    size_t heads, size_t head_dim, size_t half,
    __half* out) {
    unsigned int t = blockIdx.x;
    unsigned int p = (unsigned int)pos[t];
    const __half* c = cos_t + (unsigned long long)p * half;
    const __half* s = sin_t + (unsigned long long)p * half;
    // 每对 (head, i) 只算一次（与正向 rope 同修）。
    for (unsigned int idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const __half* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long)t * heads + h) * head_dim;
        float a = __half2float(xs[i]), b = __half2float(xs[i + half]);
        float cf = __half2float(c[i]), sf = __half2float(s[i]);
        od[i]        = __float2half(a * cf + b * sf);
        od[i + half] = __float2half(b * cf - a * sf);
    }
    for (unsigned int h = 0; h < heads; ++h) {
        const __half* xs = x + ((unsigned long long)t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long)t * heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];
        }
    }
}

// ---------------------------------------------------------------------------
// **按 head 切分档**（2026-12-13 W15）：decode 只有 `tokens` 个 CTA（8 发），
// 32 KB 的活被 8 个 SM 拖着走（实测 6.5 µs ≈ 纯延迟）。本档把 head 维铺到
// `blockIdx.y`（= `gridDim.y` 份，无需新参数 ⇒ 与基线档**同 ABI**），
// 让 decode 也用满 SM。**逐元素同式**（同一 lane 算同一 pair）⇒ 逐位不变。
//
// 契约：`grid=(tokens, hs, 1)`；本核按 `ceil(heads/hs)` 自行分段。
extern "C" __global__ void owl_rope_half_partial_f16_split(
    const __half* x, const __half* cos_t, const __half* sin_t, const float* pos,
    size_t heads, size_t head_dim, size_t half, __half* out) {
    const unsigned int t = blockIdx.x;
    const unsigned int hs = gridDim.y;
    const unsigned int chunk = (unsigned int) ((heads + hs - 1) / hs);
    const unsigned int h0 = blockIdx.y * chunk;
    const unsigned int h1 = (h0 + chunk < heads) ? (h0 + chunk) : (unsigned int) heads;
    if (h0 >= h1) {
        return;
    }
    const unsigned int p = (unsigned int) pos[t];
    const __half* c = cos_t + (unsigned long long) p * half;
    const __half* s = sin_t + (unsigned long long) p * half;
    for (unsigned int idx = threadIdx.x; idx < (h1 - h0) * half; idx += blockDim.x) {
        const unsigned int h = h0 + idx / half;
        const unsigned int i = idx % half;
        const __half* xs = x + ((unsigned long long) t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long) t * heads + h) * head_dim;
        const float a = __half2float(xs[i]), b = __half2float(xs[i + half]);
        const float cf = __half2float(c[i]), sf = __half2float(s[i]);
        od[i] = __float2half(a * cf - b * sf);
        od[i + half] = __float2half(b * cf + a * sf);
    }
    for (unsigned int h = h0; h < h1; ++h) {
        const __half* xs = x + ((unsigned long long) t * heads + h) * head_dim;
        __half* od = out + ((unsigned long long) t * heads + h) * head_dim;
        for (unsigned int d = 2 * (unsigned int) half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];   // partial:旋转维之外直通
        }
    }
}

extern "C" __global__ void owl_rope_half_partial_f32_split(
    const float* x, const float* cos_t, const float* sin_t, const float* pos,
    size_t heads, size_t head_dim, size_t half, float* out) {
    const unsigned int t = blockIdx.x;
    const unsigned int hs = gridDim.y;
    const unsigned int chunk = (unsigned int) ((heads + hs - 1) / hs);
    const unsigned int h0 = blockIdx.y * chunk;
    const unsigned int h1 = (h0 + chunk < heads) ? (h0 + chunk) : (unsigned int) heads;
    if (h0 >= h1) {
        return;
    }
    const unsigned int p = (unsigned int) pos[t];
    const float* c = cos_t + (unsigned long long) p * half;
    const float* s = sin_t + (unsigned long long) p * half;
    for (unsigned int idx = threadIdx.x; idx < (h1 - h0) * half; idx += blockDim.x) {
        const unsigned int h = h0 + idx / half;
        const unsigned int i = idx % half;
        const float* xs = x + ((unsigned long long) t * heads + h) * head_dim;
        float* od = out + ((unsigned long long) t * heads + h) * head_dim;
        const float a = xs[i], b = xs[i + half];
        od[i] = a * c[i] - b * s[i];
        od[i + half] = b * c[i] + a * s[i];
    }
    for (unsigned int h = h0; h < h1; ++h) {
        const float* xs = x + ((unsigned long long) t * heads + h) * head_dim;
        float* od = out + ((unsigned long long) t * heads + h) * head_dim;
        for (unsigned int d = 2 * (unsigned int) half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];
        }
    }
}

// ── q/k 双路 rope（2026-12-13）：同 `owl_rope_half_partial_f16` 的逐元素算式，
//    一次发射写 q 与 k（Qwen4 全层每层两发 → 一发）。逐位相等由单元台子
//    `rope_dual_bench` 钉住（同 cos/sin/pos/head_dim，q/k 各用自己的 heads）。
// 前提：block = tokens、blockDim = 128、pos 为 [tokens]（f32 数值过线）。
extern "C" __global__ void owl_rope_half_partial_dual_f16(
    const __half* xq, const __half* xk,
    const __half* cos_t, const __half* sin_t, const float* pos,
    size_t q_heads, size_t k_heads, size_t head_dim, size_t half,
    __half* oq, __half* ok) {
    const unsigned int t = blockIdx.x;
    const unsigned int p = (unsigned int)pos[t];
    const __half* c = cos_t + (unsigned long long)p * half;
    const __half* s = sin_t + (unsigned long long)p * half;
    // q 段
    for (unsigned int idx = threadIdx.x; idx < q_heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const __half* xs = xq + ((unsigned long long)t * q_heads + h) * head_dim;
        __half* od = oq + ((unsigned long long)t * q_heads + h) * head_dim;
        const float a = __half2float(xs[i]), b = __half2float(xs[i + half]);
        const float cf = __half2float(c[i]), sf = __half2float(s[i]);
        od[i] = __float2half(a * cf - b * sf);
        od[i + half] = __float2half(b * cf + a * sf);
    }
    for (unsigned int h = 0; h < q_heads; ++h) {
        const __half* xs = xq + ((unsigned long long)t * q_heads + h) * head_dim;
        __half* od = oq + ((unsigned long long)t * q_heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];
        }
    }
    // k 段（同式，独立 heads）
    for (unsigned int idx = threadIdx.x; idx < k_heads * half; idx += blockDim.x) {
        const unsigned int h = idx / half;
        const unsigned int i = idx % half;
        const __half* xs = xk + ((unsigned long long)t * k_heads + h) * head_dim;
        __half* od = ok + ((unsigned long long)t * k_heads + h) * head_dim;
        const float a = __half2float(xs[i]), b = __half2float(xs[i + half]);
        const float cf = __half2float(c[i]), sf = __half2float(s[i]);
        od[i] = __float2half(a * cf - b * sf);
        od[i + half] = __float2half(b * cf + a * sf);
    }
    for (unsigned int h = 0; h < k_heads; ++h) {
        const __half* xs = xk + ((unsigned long long)t * k_heads + h) * head_dim;
        __half* od = ok + ((unsigned long long)t * k_heads + h) * head_dim;
        for (unsigned int d = 2 * half + threadIdx.x; d < head_dim; d += blockDim.x) {
            od[d] = xs[d];
        }
    }
}
