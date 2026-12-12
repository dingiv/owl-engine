// owl 语义算子族:**matmul f32 手写核**(2026-10-13 C 轮自 cu/owl/ops_pair.cu
// 按**算子族**拆出 —— 一算子一 `.cu`,与 ops/elems.rs 的 `owl_matmul*_f32`
// 声明对望)。
//
// f16 基线 matmul 走 cuBLAS foreign 通道(eval dtype 路由),不养手写变体;
// 本文件 = 单元锚保留(host f32 参考对拍)。
// 槽序契约:三 T + i32 m/k/n;输出块**非末参**(二维 grid 行主序,契约 4 例外)。

// ---- matmul f32 手写核(单元锚保留;[m,k]×[k,n] 行主序,grid 二维)----
// f16 基线 matmul 走 cuBLAS foreign 通道(eval dtype 路由),不养手写变体。
extern "C" __global__ void owl_matmul_f32(
    const float* a, const float* b, float* out,
    const int m, const int k, const int n) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < m && c < n) {
        float acc = 0.0f;
        for (int p = 0; p < k; p++) {
            acc += a[(size_t)r * k + p] * b[(size_t)p * n + c];
        }
        out[(size_t)r * n + c] = acc;
    }
}

// nt 变体:B 按 [n, k] 行主序直读(lm_head/tied embedding 形态;
// 权重保持 checkpoint 原布局,免 host 转置与第二份显存)。
//
// **2026-12-06 decode/small-M GEMV 快路**：Qwen4 每层 router [E,H] +
// shared_gate [1,H] 都是 F32 matmul；旧核一线程一个输出、每线程串行 k 次
// 标量读。m<=8（decode T=1、spec verify T=depth+1）改 **warp/输出**：
// blockIdx.y = token，每 lane float4 读 16B，warp shuffle 归约；网格由
// `lower_matmul_nt` 在 m<=8 时改为 `(ceil(n/8), m)`、block 256。
extern "C" __global__ void owl_matmul_nt_f32(
    const float* a, const float* b, float* out,
    const int m, const int k, const int n) {
    if (m <= 8) {
        const int tok = (int)blockIdx.y;
        const float* at = a + (size_t)tok * k;
        float* ot = out + (size_t)tok * n;
        const int lane = (int)(threadIdx.x & 31u);
        const int warp = (int)(threadIdx.x >> 5) + (int)blockIdx.x * (int)(blockDim.x >> 5);
        if (warp >= n) return;
        const float* brow = b + (size_t)warp * k;
        float acc = 0.0f;
        // **16B 对齐前提**（2026-12-12 修）：`at`/`brow` 是"块基址 + 行号 × k"，
        // float4 读要求 **`k % 4 == 0` 且两个指针都 16B 对齐**。旧实现无守卫
        // ⇒ 小 k（测试夹具 / 嵌入档）直接 `CUDA_ERROR_MISALIGNED_ADDRESS`（fatal，
        // 会把整个上下文毒化：实测 `gpu_gdn_layer_matches_host` 等层金标全在首个
        // alloc 上误报）。且旧标量尾的步进取 4·lane，`k % 4 != 0` 时**漏算元素**。
        // 对齐档走原路（求和序逐位不变）；否则退回纯标量（lane 起步、32 步长）。
        const bool vec_ok = (k % 4 == 0) &&
                            ((((size_t)at | (size_t)brow) & 0xF) == 0);
        if (vec_ok) {
            int p = lane * 4;
            for (; p + 4 <= k; p += 32 * 4) {
                const float4 va = *reinterpret_cast<const float4*>(at + p);
                const float4 vb = *reinterpret_cast<const float4*>(brow + p);
                acc += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
            }
            for (; p < k; p += 32) {
                acc += at[p] * brow[p];
            }
        } else {
            for (int q = lane; q < k; q += 32) {
                acc += at[q] * brow[q];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) ot[warp] = acc;
        return;
    }
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < m && c < n) {
        const float* brow = b + (size_t)c * k;
        float acc = 0.0f;
        for (int p = 0; p < k; p++) {
            acc += a[(size_t)r * k + p] * brow[p];
        }
        out[(size_t)r * n + c] = acc;
    }
}
