// ============================================================================
// owl MoE shared-expert 收尾融合（2026-12-09）
//
//   out[t,h] = routed[t,h] + shared[t,h] · σ( f16(sg[t]) )
//
// 逐位等价于旧四节点链：
//   sg16 = cast_f32_f16(sg)          （f16 落盘一次）
//   gate = head_gate_expand(sg16)    （纯复制）
//   term = sigmoid_gate_mul(gate, shared)  （term = f16(shared / (1+exp(-g)))）
//   out  = add(routed, term)         （out = f16(routed + term)）
// 核内逐步复现上述 f16 舍入，门 = add_shared_gated_matches_chain。
//
// 动机：MoE 每层 4 发（cast/expand/gate_mul/add），40 层 = 160 发/步；
// 数据只有 [T,H]×2，固定成本远大于算术。
//
// 槽序契约（注册表 params 同序；输出块固定末参）：
//   T routed, T shared, T sg, i32 sg_stride, i32 sg_col,
//   sz tokens, sz hidden, T out
//
// `sg` 可以是连续 `[T]`（旧链：stride=1, col=0），也可以是
// `[T, E+1]` logits 的末列（router + shared-gate 合流档：stride=E+1, col=E）。
// ============================================================================
#include <cuda_fp16.h>

__device__ __forceinline__ float owl_asg_sg_at(
    const float* __restrict__ sg, int row, int stride, int col) {
    return sg[(size_t)row * (size_t)stride + (size_t)col];
}

__device__ __forceinline__ float owl_asg_sigmoid_of_gate(float sg) {
    // 旧链：cast→f16→gate_mul 读 f16
    const __half g16 = __float2half(sg);
    return __half2float(g16);
}

extern "C" __global__ void owl_add_shared_gated_f16(
    const __half* __restrict__ routed,
    const __half* __restrict__ shared,
    const float* __restrict__ sg,
    int sg_stride, int sg_col,
    size_t tokens, size_t hidden,
    __half* __restrict__ out) {
    constexpr int VEC = 8;
    const size_t n = tokens * hidden;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nth = (size_t)gridDim.x * blockDim.x;
    const bool aligned = hidden % VEC == 0 &&
        ((((unsigned long long)routed | (unsigned long long)shared |
           (unsigned long long)out) & 15ull) == 0ull);
    const size_t nvec = aligned ? (n / VEC) * VEC : 0;
    for (size_t i = tid * VEC; i < nvec; i += nth * VEC) {
        const size_t tok = i / hidden;  // hidden % VEC == 0 ⇒ 整块同 token
        const float gf = owl_asg_sigmoid_of_gate(
            owl_asg_sg_at(sg, (int)tok, sg_stride, sg_col));
        const float denom = 1.0f + __expf(-gf);
        const uint4 va = *reinterpret_cast<const uint4*>(routed + i);
        const uint4 vb = *reinterpret_cast<const uint4*>(shared + i);
        const __half* ha = reinterpret_cast<const __half*>(&va);
        const __half* hb = reinterpret_cast<const __half*>(&vb);
        uint4 vo;
        __half* ho = reinterpret_cast<__half*>(&vo);
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
            // gate_mul: f16(x / (1+exp(-g))) —— 除法与 expf 逐式同源
            const float term =
                __half2float(__float2half(__half2float(hb[e]) / denom));
            // add: f16(a + b)
            ho[e] = __float2half(__half2float(ha[e]) + term);
        }
        *reinterpret_cast<uint4*>(out + i) = vo;
    }
    if (aligned) {
        const size_t i = nvec + tid;
        if (i < n) {
            const size_t tok = i / hidden;
            const float gf = owl_asg_sigmoid_of_gate(
                owl_asg_sg_at(sg, (int)tok, sg_stride, sg_col));
            const float term =
                __half2float(__float2half(__half2float(shared[i]) / (1.0f + __expf(-gf))));
            out[i] = __float2half(__half2float(routed[i]) + term);
        }
    } else {
        for (size_t i = tid; i < n; i += nth) {
            const size_t tok = i / hidden;
            const float gf = owl_asg_sigmoid_of_gate(
                owl_asg_sg_at(sg, (int)tok, sg_stride, sg_col));
            const float term =
                __half2float(__float2half(__half2float(shared[i]) / (1.0f + __expf(-gf))));
            out[i] = __float2half(__half2float(routed[i]) + term);
        }
    }
}
