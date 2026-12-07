// ============================================================================
// DFlash2 草稿核族:selector 格打分 + 贪心 walk(_score_edges + sample_path 融合)(2026-10-13 C 轮自 cu/owl/dflash2.cu 按**算子族**
// 拆出 —— 一算子一 `.cu`,与 ops/dflash.rs 的声明对望)。
//
// 上游语义锚 = packages/sglang python/sglang/srt/models/dflash.py +
// kernels/ops/speculative/dflash.py(sglang-dflash-patch 分支,逐式对拍)。
//
// 数值律:输入 f16/bf16,累计 f32,输出随槽(契约 5:索引量 f32 过线;词表
// id < 2²⁴ 精确)。平局取最小索引(与 owl_argmax / torch.topk sorted 语义
// 一致,host 对拍同律)。输出块固定末参(槽序契约 4)。
//
//   score[e,p,c] = unary[e,c] + Σ_r A[pred(e,p)][r] · proj[e][r] · B[cand[e,c]][r]
//   pred(e=0,p)  = anchor(所有 p 同值);pred(e>0,p) = cand[e-1][p]
//   walk: idx0 = argmax_c score[0,0,c];idx_e = argmax_c score[e,idx_{e-1},c]
//
// bf16 变体:proj/a_tab/b_tab bf16(码本/投影原生 BF16);cand/unary/
// anchor/out 仍 f32(契约 5 不变)。
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#ifdef __CUDACC_RTC__
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

// ---------------------------------------------------------------------------
// 3) selector:格打分 + 贪心 walk(sglang _score_edges + sample_path
//    greedy 臂融合;单块)
//
//   score[e,p,c] = unary[e,c] + Σ_r A[pred(e,p)][r] · proj[e][r] · B[cand[e,c]][r]
//   pred(e=0,p)  = anchor(所有 p 同值);pred(e>0,p) = cand[e-1][p]
//   walk: idx0 = argmax_c score[0,0,c];idx_e = argmax_c score[e,idx_{e-1},c]
//         tok[e] = cand[e][idx_e]
//
// proj = hidden_projection(h)[S, R] f16(声明侧 Linear 产出);cand/unary
// = topk 输出 f32。A/B = 前驱/后继码本 [vocab, R] f16。输出 scores(对拍
// 观测面)+ toks [S] f32。平局取小索引(host 对拍同律)。
// ---------------------------------------------------------------------------
extern "C" __global__ void owl_dflash_select_f16(
    const float* __restrict__ cand,   // [S, K]
    const float* __restrict__ unary,  // [S, K](topk 值半区)
    const __half* __restrict__ proj,  // [S, R]
    const float* __restrict__ anchor, // [1]
    const __half* __restrict__ a_tab, // [vocab, R](predecessor_codebook)
    const __half* __restrict__ b_tab, // [vocab, R](successor_codebook)
    int slots,                        // S = K_draft(7);打分含 slot 0
    int k_top,                        // K = 16
    int rank,                         // R = 256
    float* __restrict__ out) {        // [S·(K·K+1)]:[0..S) = toks(f32),[S..S+S·K·K) = scores(对拍观测面)
    const int S = slots, K = k_top, R = rank;
    const int items = S * K * K;
    const float anc = anchor[0];
    float* __restrict__ toks = out;             // [S]
    float* __restrict__ scores = out + S;       // [S, K, K]

    for (int it = threadIdx.x; it < items; it += blockDim.x) {
        const int e = it / (K * K);
        const int pc = it % (K * K);
        const int p = pc / K;
        const int c = pc % K;
        const float pred_id = (e == 0) ? anc : cand[(e - 1) * K + p];
        const float cand_id = cand[e * K + c];
        const __half* arow = a_tab + (long long)pred_id * R;
        const __half* brow = b_tab + (long long)cand_id * R;
        const __half* prow = proj + (long long)e * R;
        float dot = 0.0f;
        for (int r = 0; r < R; ++r) {
            dot += __half2float(arow[r]) * __half2float(prow[r]) * __half2float(brow[r]);
        }
        scores[it] = unary[e * K + c] + dot;
    }
    __syncthreads();

    // 贪心 walk(单线程;S×K = 112 步,µs 级)
    if (threadIdx.x == 0) {
        int idx = 0;
        for (int e = 0; e < S; ++e) {
            const float* row = scores + (long long)e * K * K + (long long)idx * K;
            float best = row[0]; int bi = 0;
            for (int c = 1; c < K; ++c) {
                if (row[c] > best) { best = row[c]; bi = c; }
            }
            idx = bi;
            toks[e] = cand[e * K + idx];
        }
    }
}

// ---- BF16 变体(proj/a_tab/b_tab bf16,码本/投影原生 BF16;
//      cand/unary/anchor/out 仍 f32,契约 5 不变)----
//
// **2026-12-10 优化**：旧版每计算一个 (e,p,c) 都从 global 重读 a_tab/b_tab
// 的 256 维行；7×16×16=1792 个 item × 2 行 × 256 bf16 ≈ 1.8 MB 随机读，
// 单 CTA 下实测 84 µs（21 GB/s，延迟链）。本版按 e 顺序把本层实际用到的
// 16 条 a 行 + 16 条 b 行 **一次性搬进 shared**（16 KB），打分只读 smem；
// 算术式与遍历序（r=0..R-1）逐字不变，因此输出约定不变。
//
// 约束：K=16（DFlash2 固定）、S≤16、R≤256；超出响亮 trap（不静默截断）。
#define DFSEL_K 16
#define DFSEL_MAX_ROWS 16
#define DFSEL_MAX_R 256
// 行间 padding：s_b[c][r] 的 16 个 c 若 stride=256 half，会全部落在同一 bank
// (512B 整数倍) ⇒ 16-way conflict；+8 half 让每行错开 16B。
#define DFSEL_ROW_STRIDE (DFSEL_MAX_R + 8)

extern "C" __global__ void owl_dflash_select_bf16(
    const float* __restrict__ cand,   // [S, K]
    const float* __restrict__ unary,  // [S, K](topk 值半区)
    const __nv_bfloat16* __restrict__ proj,  // [S, R]
    const float* __restrict__ anchor, // [1]
    const __nv_bfloat16* __restrict__ a_tab, // [vocab, R](predecessor_codebook)
    const __nv_bfloat16* __restrict__ b_tab, // [vocab, R](successor_codebook)
    int slots,                        // S = K_draft(7);打分含 slot 0
    int k_top,                        // K = 16
    int rank,                         // R = 256
    float* __restrict__ out) {        // [S·(K·K+1)]:[0..S) = toks,[S..) = scores
    const int S = slots, K = k_top, R = rank;
    if (K != DFSEL_K || S < 1 || S > DFSEL_MAX_ROWS || R < 1 || R > DFSEL_MAX_R ||
        blockDim.x != 256) {
        __trap();
    }
    const int tid = (int)threadIdx.x;
    float* __restrict__ toks = out;             // [S]
    float* __restrict__ scores = out + S;       // [S, K, K]

    __shared__ __nv_bfloat16 s_proj[DFSEL_MAX_ROWS * DFSEL_MAX_R];
    __shared__ __nv_bfloat16 s_a[DFSEL_K * DFSEL_ROW_STRIDE];
    __shared__ __nv_bfloat16 s_b[DFSEL_K * DFSEL_ROW_STRIDE];
    __shared__ float s_score[DFSEL_K * DFSEL_K];
    __shared__ int s_cand[DFSEL_MAX_ROWS * DFSEL_K];
    __shared__ int s_aid[DFSEL_K];
    __shared__ int s_bid[DFSEL_K];

    // 候选 id 与 proj 行只搬一次；每层 a/b 行按 e 复用。
    for (int i = tid; i < S * K; i += 256) s_cand[i] = (int)cand[i];
    for (int i = tid; i < S * R; i += 256) s_proj[i] = proj[i];
    __syncthreads();

    int idx = 0;
    for (int e = 0; e < S; ++e) {
        if (tid < K) {
            s_aid[tid] = (e == 0) ? (int)anchor[0] : s_cand[(e - 1) * K + tid];
            s_bid[tid] = s_cand[e * K + tid];
        }
        __syncthreads();

        // 本 e 的 16 条前驱码本行 + 16 条后继码本行 → shared。
        for (int i = tid; i < K * R; i += 256) {
            const int row = i / R;
            const int r = i - row * R;
            s_a[row * DFSEL_ROW_STRIDE + r] = a_tab[(long long)s_aid[row] * R + r];
            s_b[row * DFSEL_ROW_STRIDE + r] = b_tab[(long long)s_bid[row] * R + r];
        }
        __syncthreads();

        // 一个线程一个 (p,c)；算术式与旧版逐字同序。
        const int p = tid / K;
        const int c = tid - p * K;
        const __nv_bfloat16* ar = s_a + p * DFSEL_ROW_STRIDE;
        const __nv_bfloat16* br = s_b + c * DFSEL_ROW_STRIDE;
        const __nv_bfloat16* pr = s_proj + e * R;
        float dot = 0.0f;
        for (int r = 0; r < R; ++r) {
            dot += __bfloat162float(ar[r]) * __bfloat162float(pr[r]) *
                   __bfloat162float(br[r]);
        }
        const float sc = unary[e * K + c] + dot;
        s_score[p * K + c] = sc;
        scores[(long long)e * K * K + p * K + c] = sc;
        __syncthreads();

        if (tid == 0) {
            const float* row = s_score + (long long)idx * K;
            float best = row[0];
            int bi = 0;
            for (int c2 = 1; c2 < K; ++c2) {
                if (row[c2] > best) { best = row[c2]; bi = c2; }
            }
            idx = bi;
            toks[e] = cand[e * K + idx];
        }
        __syncthreads();
    }
}
