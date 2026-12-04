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
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = i; p < n; p += stride) {
        out[p] = gate[p / hd];
    }
}
