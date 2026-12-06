// owl_head_gate_expand_f16 —— per-head 标量门 → per-dim 门（Spark-X2.6）
//
// 输入 gate [T, hq]（每 head 一个标量），输出 [T, hq*hd]：
//   out[t, h, d] = gate[t, h]
// 纯复制、无算术；下游沿用既有 owl_sigmoid_gate_mul_f16（out = x·sigmoid(gate)）。
// 这样 Spark 的 g_proj 只在权重里存 hq 行，不再把 hq×hd 行复制进 q_proj。

#include <cuda_fp16.h>

extern "C" __global__ void owl_head_gate_expand_f16(
    const __half* __restrict__ gate,  // [T*hq]
    size_t n,                         // T*hq*hd
    size_t hd,                        // head_dim
    __half* __restrict__ out) {       // [n]
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nth = (size_t)gridDim.x * blockDim.x;
    // **2026-12-06 向量化**：head_dim 是 8 的整倍时，一个 16B 块属于同一
    // head ⇒ 取一个 gate 标量复制 8 份。逐元素仍是 `out[p]=gate[p/hd]`，
    // 位型直搬。未对齐/非整倍退回标量 grid-stride。
    const bool vec_ok = ((hd % 8u) == 0u) && ((((unsigned long long)out) & 15ull) == 0ull);
    if (vec_ok) {
        const size_t nchunk = n / 8u;
        for (size_t c = tid; c < nchunk; c += nth) {
            const size_t p = c * 8u;
            const __half g = gate[p / hd];
            uint4 vo;
            __half *ho = reinterpret_cast<__half*>(&vo);
#pragma unroll
            for (int e = 0; e < 8; ++e) { ho[e] = g; }
            *reinterpret_cast<uint4*>(out + p) = vo;
        }
        const size_t tail = nchunk * 8u;
        const size_t i = tail + tid;
        if (i < n) { out[i] = gate[i / hd]; }
    } else {
        for (size_t p = tid; p < n; p += nth) { out[p] = gate[p / hd]; }
    }
}
