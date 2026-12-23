// ============================================================================
// owl GGUF 族:dequant-in-kernel GEMM(**MMVQ**:一个 warp 一行输出)。
//
// 来源与改动登记:移植自 `repos/attention.rs/.../gguf_gemm.cu` 的
// `gguf_gemm_kernel`(其头注:"adapted from llama.cpp ggml-cuda")。本仓改动:
//
//   **H2 零运行期设备查询**:上游 `gguf_gemm()` 用 `cudaGetDeviceProperties`
//   在发射期查 CC,且核内 `if (size_m >= 8) 走 prefill tile` 分派 —— 本仓
//   全部去掉:arch 由 boot 期定(编译期 gencode + 调用方选入口),prefill
//   tile 臂**尚未移植**(设计 R2 挂账:prefill 优化二期,先保正确性)。
//   **H1 零分配**:上游核内 `cudaMallocAsync` 装 q8_1 中间缓冲 ⇒ 本仓由调用方
//   传入(见 `gguf_quant.cu`),本核**纯读**。
//   **H3 逐型入口**:上游 `quant_type` 是裸 int switch(0..14)⇒ 本仓**每型一个
//   `extern "C"` 入口**(名字 = `family::gguf::entry_for(ty)`,准入表逐型点名)。
//   `out_off`/`out_ld` 新增:支持**分段合并写**(GDN 的 qkv⊕z 两段异型,各写
//   输出张量的不同列窗 —— 设计 §十一 11.5)。
//
// 写法:**共享 `__device__` 模板体 + 逐型字面 wrapper**(体只写一次;wrapper
// 是字面核形态 ⇒ `cu_sig` 取证面可直接互证,不用宏实例行)。
//
// # 发射契约(声明面 `ops/gguf.rs` 逐参对位)
//
//   grid  = (ceil(n / n_warps), m);block = (32, n_warps, 1)
//   lane = threadIdx.x;warp = threadIdx.y;n_warps = blockDim.y
//   行 = blockIdx.x * n_warps + warp(权重的**外维**);m 索引 = blockIdx.y
//
// 权重按 GGUF 块布局**原样**读(`dequant 在核内`),激活必须先过
// `owl_gguf_quant_act_*`(q8_1 块,`k_padded` 为 32 的倍数)。
// 每次 `vec_dot` 调用的归约序**与形状无关**(设计 TP 纪律:归约块数不随
// batch 变)⇒ 同权重同输入 = 逐位可复现。
// ============================================================================
#include "gguf.cuh"

// 行已定档的 body（`row`/`m_idx` 由调用方给）：单矩阵入口按 `blockIdx` 算，
// **多矩阵扁平入口**按设备表算 —— 两档共用本函数 ⇒ 逐位同源。
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_mmvq_rows_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld, int row, int m_idx) {
    const int lane = threadIdx.x;
    if (row >= n || m_idx >= m) {
        return;
    }
    const int weight_blocks_per_row = k / qk;
    const int input_blocks_per_row = k_padded / QK8_1;
    const block_q_t * __restrict__ weight_row =
        reinterpret_cast<const block_q_t *>(weights) + (size_t) row * weight_blocks_per_row;
    const block_q8_1 * __restrict__ input_row =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) m_idx * input_blocks_per_row;
    float acc = 0.0f;
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    for (int k_block = lane / (qi / vdr); k_block < weight_blocks_per_row; k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (lane % (qi / vdr));
        acc += vec_dot_q_cuda(&weight_row[k_block], &input_row[input_block], quant_index);
    }
    const float value = warp_reduce_sum(acc);
    if (lane == 0) {
        out[(size_t) m_idx * out_ld + out_off + row] = __float2half(value);
    }
}

// 单矩阵入口用的薄壳：行 = `blockIdx.x` 的 warp 序、`m_idx` = `blockIdx.y`
// （与重构前**逐指令同**：这两个量原来就在 body 开头算）。
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_mmvq_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_rows_body<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld,
        blockIdx.x * blockDim.y + threadIdx.y, blockIdx.y);
}

// **HC down 专用 Q8_0 MMVQ + scale·silu epilogue**（与 GEMM→f16→scale_silu 逐位同）
//
// 旧链 = `owl_gguf_gemm_q8_0` 落 f16 → `owl_scale_silu_f16` 读 f16、乘 scale、
// 落 f16、再 silu 落 f16（scale_silu.cu 注释的三处舍入）。这里在写回前按同一
// 顺序复现，省掉每层 1 发 + 1 次写回/重读。
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_mmvq_ss_rows_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld, float scale, int row, int m_idx) {
    const int lane = threadIdx.x;
    if (row >= n || m_idx >= m) {
        return;
    }
    const int weight_blocks_per_row = k / qk;
    const int input_blocks_per_row = k_padded / QK8_1;
    const block_q_t * __restrict__ weight_row =
        reinterpret_cast<const block_q_t *>(weights) + (size_t) row * weight_blocks_per_row;
    const block_q8_1 * __restrict__ input_row =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) m_idx * input_blocks_per_row;
    float acc = 0.0f;
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    for (int k_block = lane / (qi / vdr); k_block < weight_blocks_per_row;
         k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (lane % (qi / vdr));
        acc += vec_dot_q_cuda(&weight_row[k_block], &input_row[input_block], quant_index);
    }
    const float value = warp_reduce_sum(acc);
    if (lane == 0) {
        const __half h = __float2half(value);
        const float t = __half2float(__float2half(__half2float(h) * scale));
        out[(size_t) m_idx * out_ld + out_off + row] =
            __float2half(t / (1.0f + expf(-t)));
    }
}

extern "C" __global__ void owl_gguf_gemm_q8_0_scale_silu(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld, float scale) {
    owl_gguf_mmvq_ss_rows_body<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ,
                               vec_dot_q8_0_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld, scale,
        blockIdx.x * blockDim.y + threadIdx.y, blockIdx.y);
}

// **HC down Q8_0 MMVQ + scale·silu：CTA 内双 K 半段（8 warp / 4 行×2 半段）**
// 旧核每 (row, token) 一个 warp（block=(32,4)、grid=(n/4,m)）；生产 256×8192×m3
// 只有 64×3 个 block、每行 1 warp 串行 256 个块（16 iter/lane），延迟/占用不足。
// 本核保持 grid 不变，block 变 (32,8)：4 行 × 2 个 K 半段 warp；每 warp 只跑一半
// 块，lane0 把部分和写 shared，再由 half0 lane0 按「前半+后半」相加后做与旧核
// **逐式相同**的 f16 舍入/scale/silu。前提：k % qk == 0、k_padded 同源。
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_mmvq_ss_rows_body_ks2(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld, float scale, int row, int m_idx, int half, float * __restrict__ red) {
    const int lane = threadIdx.x;
    const bool valid = row < n && m_idx < m;
    const int total_blocks = k / qk;
    const int mid = total_blocks / 2;
    const int kb_start = half ? mid : 0;
    const int kb_end = half ? total_blocks : mid;
    float acc = 0.0f;
    if (valid && kb_start < kb_end) {
        const int weight_blocks_per_row = total_blocks;
        const int input_blocks_per_row = k_padded / QK8_1;
        const block_q_t * __restrict__ weight_row =
            reinterpret_cast<const block_q_t *>(weights) + (size_t) row * weight_blocks_per_row;
        const block_q8_1 * __restrict__ input_row =
            reinterpret_cast<const block_q8_1 *>(xq) + (size_t) m_idx * input_blocks_per_row;
        const int blocks_per_iter = vdr * WARP_SIZE / qi;
        const int lane_start = lane / (qi / vdr);
        const int quant_index = vdr * (lane % (qi / vdr));
        for (int k_block = kb_start + lane_start; k_block < kb_end;
             k_block += blocks_per_iter) {
            const int input_block = k_block * (qk / QK8_1);
            acc += vec_dot_q_cuda(&weight_row[k_block], &input_row[input_block], quant_index);
        }
    }
    const float value = warp_reduce_sum(acc);
    if (lane == 0) red[half] = value;
    __syncthreads();
    if (half == 0 && lane == 0 && valid) {
        const float total = red[0] + red[1];
        const __half h = __float2half(total);
        const float t = __half2float(__float2half(__half2float(h) * scale));
        out[(size_t) m_idx * out_ld + out_off + row] =
            __float2half(t / (1.0f + expf(-t)));
    }
}

extern "C" __global__ void owl_gguf_gemm_q8_0_scale_silu_ks2(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld, float scale) {
    __shared__ float red[4][2];
    const int ty = (int) threadIdx.y; // 0..7
    const int row = (int) blockIdx.x * 4 + (ty & 3);
    const int half = ty >> 2;
    const int m_idx = (int) blockIdx.y;
    owl_gguf_mmvq_ss_rows_body_ks2<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ,
                                   vec_dot_q8_0_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld, scale, row, m_idx, half,
        red[ty & 3]);
}

// ---- M1 实例集(四型;设计 REQ-GGUF-04);加型 = 加一个 wrapper + 加一条声明 ----

extern "C" __global__ void owl_gguf_gemm_q8_0(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_q4k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_q5k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_q6k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

// ---- IQ 族(2026-10-20;REQ-GGUF-04):权重块字节直读 + q8_1 激活 ----
//
// `vec_dot_iq*_q8_1` 住在 `gguf.cuh`(逐块解 32/256 元素后与 q8_1 点积);
// `VDR/QI` 的取值决定 warp 内分工(见 `gguf_mmvq_body` 的 `blocks_per_iter`)。
// 数值门 = `kernel_gate` 的 IQ 对拍(参考 = CPU `dequant_row` 的 f64 GEMM)。

extern "C" __global__ void owl_gguf_gemm_iq4nl(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_IQ4_NL, QI_IQ4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ,
                       vec_dot_iq4_nl_q8_1>(weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq4xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                       vec_dot_iq4_xs_q8_1>(weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq3xxs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_IQ3_XXS, QI_IQ3_XXS, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ,
                       vec_dot_iq3_xxs_q8_1>(weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq3s(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_IQ3_S, QI_IQ3_S, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ,
                       vec_dot_iq3_s_q8_1>(weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

// ---- 27B UD 档补六型(2026-10-20):K-quant Q2_K/Q3_K + IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S ----

extern "C" __global__ void owl_gguf_gemm_q2k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_q3k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq2xxs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI_IQ2_XXS, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq2xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI_IQ2_XS, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq2s(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI_IQ2_S, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}

extern "C" __global__ void owl_gguf_gemm_iq1s(
    const void * __restrict__ weights, const void * __restrict__ xq,
    __half * __restrict__ out, int m, int n, int k, int k_padded, int out_off,
    int out_ld) {
    owl_gguf_mmvq_body<QK_K, QI_IQ1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1>(
        weights, xq, out, m, n, k, k_padded, out_off, out_ld);
}
