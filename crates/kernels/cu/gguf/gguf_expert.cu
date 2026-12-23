// ============================================================================
// owl GGUF 族:**专家 GEMM(槽间接 MMVQ)**(2026-12-13;Qwen4 GGUF 点火)
//
// 与 `gguf_gemm.cu` 的 `owl_gguf_mmvq_body` **同体同算术**(同一 `vec_dot_q_cuda`
// 调用序、同一归约序 ⇒ 同权重同输入逐位可复现),只多一层**槽间接**:
//
//   entry（= dispatch 序里的一条「token×专家」路由）──slot_of_entry[]──► 槽
//   权重 = 槽 bank 里该槽的整块 `[rows, row_bytes]`（GGUF 块字节原样）
//   激活 = 同一 entry 行的 q8_1 块（`xe` 已按 dispatch 序 gather 过）
//
// 为什么用「一 entry 一发」而不是把 E 个专家塞进一个 tile:槽 bank 是
// **逐槽整块**(`blk.N.ffn_*_exps` 的 3D 张量按 expert 连续切片,已验证
// `nbytes == E×ff×row_bytes`),而 GGUF 的 `vec_dot` 逐行读权重块 ——
// 把专家的行区间拼进同一 tile 只是多一层整数运算,对每条 entry 仍要重读
// 自己专家的全部行。故最小正确形态 = 每 entry 读自己专家(见设计 §6.5
// 与 §7 R2;prefill 的按专家分组复用 = 后续优化,不改本 ABI)。
//
// # 发射契约(声明面 `ops/gguf.rs::GgufExpertGemm*` 逐参对位)
//
//   grid  = (ceil(rows / n_warps), slots);block = (32, n_warps, 1)
//   lane = threadIdx.x;warp = threadIdx.y;n_warps = blockDim.y
//   slot = blockIdx.y;本槽的 entry 区间 = `off[slot]..off[slot+1]`(dispatch 序)
//   输出行 = blockIdx.x * n_warps + warp
//   `out[e * out_ld + out_off + row] = dot(槽权重行 row, 激活行 src_row[e] | e)`
//
// `off[]` = 本族**统一的分组派发接口**(与 `moe_expert_gemm_w4a16_v2` 同槽序);
// `src_row` 在场时激活行 = `src_row[e]`(免 gather),否则 = `e`;**输出恒按
// entry 序写**(与 gsrc 族同律:两个 entry 可指向同一 token 行)。
// `out_off/out_ld` 与稠密臂同义。
// ============================================================================
#include "gguf.cuh"

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ float owl_gguf_expert_dot(
    const void * __restrict__ wslot, // 本槽的权重整块 [rows, row_bytes]
    const block_q8_1 * __restrict__ in, int row, int k, int k_padded) {
    const int lane = threadIdx.x;
    const int weight_blocks_per_row = k / qk;
    const int input_blocks_per_row = k_padded / QK8_1;
    const block_q_t * __restrict__ weight_row =
        reinterpret_cast<const block_q_t *>(wslot) + (size_t) row * weight_blocks_per_row;
    float acc = 0.0f;
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    for (int k_block = lane / (qi / vdr); k_block < weight_blocks_per_row;
         k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (lane % (qi / vdr));
        acc += vec_dot_q_cuda(&weight_row[k_block], &in[input_block], quant_index);
    }
    return warp_reduce_sum(acc);
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_gemm_body(
    const void * __restrict__ weights,            // [slots, rows, row_bytes]
    const void * __restrict__ xq,                 // [entries, k_padded/32] q8_1
    const float * __restrict__ off,               // [slots+1]
    const float * __restrict__ src_row,           // [entries]（gsrc=0 时不读）
    __half * __restrict__ out,
    int n, int entries, int rows, int k, int k_padded, int out_off, int out_ld,
    int gsrc) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_warps = blockDim.y;
    const int row = blockIdx.x * n_warps + warp;
    const int slot = blockIdx.y;
    if (row >= rows || slot >= n) {
        return;
    }
    const int start = (int) off[slot];
    const int stop = min((int) off[slot + 1], entries);
    if (start >= stop) {
        return;
    }
    // 槽块 = rows × (k/qk) 个块（块宽由型定 ⇒ 编译期常量）
    const size_t weight_blocks_per_row = k / qk;
    const size_t slot_bytes = (size_t) rows * weight_blocks_per_row * sizeof(block_q_t);
    const void * __restrict__ wslot =
        reinterpret_cast<const char *>(weights) + (size_t) slot * slot_bytes;
    const int input_blocks_per_row = k_padded / QK8_1;
    // 输出行恒 = **entry 序**（dispatch 序），`src_row` 只选 A 行 ——
    // 与 `moe_expert_gate_up_w4a16_v2_gsrc` 同律（两个 entry 可同一 token）。
    // `gsrc` 是**运行时标量**（本仓没有空指针通道，见 `no_src_row` 注）；
    // 取 0 时根本不读 `src_row`（与 gsrc 族的模板旗标同语义）。
    for (int e = start; e < stop; ++e) {
        const int arow = gsrc ? (int) src_row[e] : e;
        const block_q8_1 * __restrict__ in =
            reinterpret_cast<const block_q8_1 *>(xq) + (size_t) arow * input_blocks_per_row;
        const float value = owl_gguf_expert_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
            wslot, in, row, k, k_padded);
        if (lane == 0) {
            out[(size_t) e * out_ld + out_off + row] = __float2half(value);
        }
    }
}

// ---- 实例集(只列**有门**的型;加型 = 加一个 wrapper + 一条声明 + driver 一行) ----

// Qwen4 UD-IQ4_XS 实测:routed expert 的 gate/up = IQ4_XS、down = Q4_K
// (40 层同型,见 `qwen4_gguf::tests` 的 [expert-ty] 断言)。

// ---------------------------------------------------------------------------
// **per-entry 档**（2026-12-13，decode 提速）：grid.y = **entries**（T×top_k），
// 每条 entry 读自己的槽号（route[entry]）—— 全驻留档 slot == expert id。
//
// 为什么：grouped 档的 grid.y = **槽数**（Qwen4 = 256），而 decode 一步只有
// `top_k`=8 条 entry ⇒ 256×ceil(rows/8) 个 CTA 里只有 8 列有活，其余立即
// return —— 实测每发 70 µs（q4k，2048 行 × 8 专家 ≈ 18.9 MB，带宽地板 ~24 µs）。
// ---------------------------------------------------------------------------
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_gemm_entry_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route,          // [entries] 专家号（全驻留 ⇒ 槽号）
    const float * __restrict__ src_row,        // [entries]（gsrc=0 时不读）
    __half * __restrict__ out,
    int entries, int rows, int k, int k_padded, int out_off, int out_ld, int gsrc) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_warps = blockDim.y;
    const int row = blockIdx.x * n_warps + warp;
    const int entry = blockIdx.y;
    if (row >= rows || entry >= entries) {
        return;
    }
    if (route[entry] < 0.0f) {
        return;  // 越窗条目（EP）：本 rank 不负责这一条
    }
    const unsigned slot = (unsigned) route[entry];
    const size_t weight_blocks_per_row = k / qk;
    const size_t slot_bytes = (size_t) rows * weight_blocks_per_row * sizeof(block_q_t);
    const void * __restrict__ wslot =
        reinterpret_cast<const char *>(weights) + (size_t) slot * slot_bytes;
    const int arow = gsrc ? (int) src_row[entry] : entry;
    const block_q8_1 * __restrict__ in =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) arow * (k_padded / QK8_1);
    const float value = owl_gguf_expert_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
        wslot, in, row, k, k_padded);
    if (lane == 0) {
        out[(size_t) entry * out_ld + out_off + row] = __float2half(value);
    }
}

// **Q5_K 档**（2026-12-13 W20）：Qwen4 GGUF 的 **MTP 块**（`blk.{trunk}`）三件
// 专家都是 Q5_K（主干是 IQ4_XS/Q4_K）⇒ 本族必须有 Q5_K 实例，否则草稿层
// 的 MoE 当场响亮拒（`owl_gguf_expert_gemm_disp: Q5_K 未移植`）。
extern "C" __global__ void owl_gguf_expert_gemm_entry_q6k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                    vec_dot_q6_K_q8_1>(weights, xq, route, src_row, out,
                                                       entries, rows, k, k_padded, out_off,
                                                       out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry_q5k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                    vec_dot_q5_K_q8_1>(weights, xq, route, src_row, out,
                                                       entries, rows, k, k_padded, out_off,
                                                       out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry_iq4xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry_body<QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                    vec_dot_iq4_xs_q8_1>(weights, xq, route, src_row, out,
                                                         entries, rows, k, k_padded, out_off,
                                                         out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry_q4k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry_body<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                                    vec_dot_q4_K_q8_1>(weights, xq, route, src_row, out,
                                                       entries, rows, k, k_padded, out_off,
                                                       out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_q6k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                              vec_dot_q6_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                 rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_q5k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                              vec_dot_q5_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                 rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_iq4xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_body<QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                              vec_dot_iq4_xs_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                   rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_q4k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_body<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                              vec_dot_q4_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                 rows, k, k_padded, out_off, out_ld, gsrc);
}

// ---------------------------------------------------------------------------
// **dispatch 序 per-entry 档**（2026-12-13 W1）：`grid.y = entries`，槽号
// **由 `off[]` 二分得到**，不需要任何 `route` 张量。
//
// 为什么：per-entry 档（上）已证明比 grouped 档快 3.7~9.6×（台子
// `crates/kernels/tests/gguf_expert_bench.rs`：生产形状 entries=8，
// gate/up 28.4→7.7 µs、down 99.7→10.4 µs），但它的 `route[]` 必须是
// **dispatch 序的槽号表**，而模型侧手上只有原始路由序的 `ids`（错序接线曾
// 让层金标给 1.16）。`off[]` 恰好就是 dispatch 序的来源（槽 e 占
// `[off[e], off[e+1])` 这一段 entry）⇒ 核内 `upper_bound(off, entry)` 即得槽号，
// 零新增张量、零新增发射、与 grouped 档**逐位同序**（输出行仍是 dispatch 序）。
//
// 成本：每 CTA 一次 8 步二分（`off` 在 L2；同列 CTA 读同一批地址）。
// ---------------------------------------------------------------------------
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_gemm_disp_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off,              // [n+1] 槽区间前缀和（dispatch 序）
    const float * __restrict__ src_row,          // [entries]（gsrc=0 时不读）
    __half * __restrict__ out,
    int n, int entries, int rows, int k, int k_padded, int out_off, int out_ld, int gsrc) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_warps = blockDim.y;
    const int row = blockIdx.x * n_warps + warp;
    const int entry = blockIdx.y;
    if (row >= rows || entry >= entries) {
        return;
    }
    // 槽号 = upper_bound(off, entry) - 1（`off` 非降、off[0]=0、off[n]=entries）
    int lo = 0;
    int hi = n;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int) off[mid] <= entry) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const unsigned slot = (unsigned) lo;
    const size_t weight_blocks_per_row = k / qk;
    const size_t slot_bytes = (size_t) rows * weight_blocks_per_row * sizeof(block_q_t);
    const void * __restrict__ wslot =
        reinterpret_cast<const char *>(weights) + (size_t) slot * slot_bytes;
    const int arow = gsrc ? (int) src_row[entry] : entry;
    const block_q8_1 * __restrict__ in =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) arow * (k_padded / QK8_1);
    const float value = owl_gguf_expert_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
        wslot, in, row, k, k_padded);
    if (lane == 0) {
        out[(size_t) entry * out_ld + out_off + row] = __float2half(value);
    }
}

extern "C" __global__ void owl_gguf_expert_gemm_disp_q6k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_disp_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                   vec_dot_q6_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                      rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_disp_q5k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_disp_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                   vec_dot_q5_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                      rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_disp_iq4xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_disp_body<QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                   vec_dot_iq4_xs_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                        rows, k, k_padded, out_off, out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_disp_q4k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ off, const float * __restrict__ src_row,
    __half * __restrict__ out, int n, int entries, int rows, int k, int k_padded,
    int out_off, int out_ld, int gsrc) {
    owl_gguf_expert_gemm_disp_body<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                                   vec_dot_q4_K_q8_1>(weights, xq, off, src_row, out, n, entries,
                                                      rows, k, k_padded, out_off, out_ld, gsrc);
}

// ---------------------------------------------------------------------------
// **gate|up 一发（含 silu + 激活量化）**（2026-12-13 W23 = 施工单 §40.3-B）
//
// 对标 Strata `gu_fused`（40.7 发 × 20.9 µs/轮）。我们此前每层每步要发
// **4 发**：gate MMVQ → up MMVQ → silu_mul → quant_act；前三发读同一份
// `q8_1` 激活、后两发只搬 8 KB，实际成本全是**每发的斜坡+排空**（一发
// 4.5 MB 权重的 launch 里 ~6 µs 是固定价）。合成一发 = 固定价只付一次，
// 且 gate/up 两个权重流在同一个 k 循环里**交织**（两条独立累加链 ⇒
// 访存延迟互相掩盖），实测/预期 −0.3~0.4 ms/轮（§40.3-B）。
//
// ABI 与语义：
//   * 槽号 = `upper_bound(off, entry) - 1`（与 `disp` 档同律，零新张量）
//   * `wg` / `wu` = **两个独立槽 bank**（同几何、同块型；生产档 gate == up 型）
//   * 输出 `xq_out` = **act 的 q8_1**（`[entries, rows/32]` 块）—— 直接喂 down
//   * act 的算术必须与参考路**逐位同源**：`silu(g)⊙u` 在 f32 上算完
//     **过一道 f16 舍入**（参考路把它写成 f16 再量化）⇒ 本核也 `__float2half`
//     再转回 f32 参与块内 max/sum 归约。
//
// 发射契约：
//   grid = (rows/32, entries)、block = (32, 8)
//   一个 CTA 覆盖**恰好 32 行**（= 一个 q8_1 块），8 个 warp 各算 4 行；
//   算完的 act 落 `s_act[32]`（f32），`warp 0` 按 `quantize_q8_1` **同式**
//   （lanes 元素一一对应、同 `warp_reduce_*` 归约树）写 `d`/`sum`/`q`。
//   `rows % 32 != 0` = 调用方违约（模型侧有门），尾行按 0（与上游同）。
// ---------------------------------------------------------------------------
// `OWL_GU_WARPS` = blockDim.y；每 CTA 固定 32 行（q8_1 块的元素数）。
static const int OWL_GU_WARPS = 8;
static const int OWL_GU_BLOCK_ROWS = 32;

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ float2 owl_gguf_expert_gu_dot(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const block_q8_1 * __restrict__ in, int row, int k, int k_padded) {
    const int lane = threadIdx.x;
    const int weight_blocks_per_row = k / qk;
    const block_q_t * __restrict__ g_row =
        reinterpret_cast<const block_q_t *>(wg) + (size_t) row * weight_blocks_per_row;
    const block_q_t * __restrict__ u_row =
        reinterpret_cast<const block_q_t *>(wu) + (size_t) row * weight_blocks_per_row;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    for (int k_block = lane / (qi / vdr); k_block < weight_blocks_per_row;
         k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (lane % (qi / vdr));
        // 两个 dot **各自**保持与单发档完全相同的累加序（逐位可复现）
        acc_g += vec_dot_q_cuda(&g_row[k_block], &in[input_block], quant_index);
        acc_u += vec_dot_q_cuda(&u_row[k_block], &in[input_block], quant_index);
    }
    return make_float2(warp_reduce_sum(acc_g), warp_reduce_sum(acc_u));
}

// **16-lane subwarp 版（IQ4_XS k=2048 专用）**：IQ4_XS 每个 256 块需要
// `qi/vdr = 2` 个 lane，2048/256 = 8 块恰好 16 lane；旧 32-lane warp 的
// 后 16 lane 恒空转（`k_block = lane/2 >= 8` 被循环条件挡住）。改成两个
// 16-lane 半 warp 各算一行（同 CTA 同 entry），每行仍是一轮 8 块 ⇒ 加法序
// 与旧核逐位相同（旧的 32-lane reduce 只是把半 warp 的 0 加进树），吞吐 ×2。
// 只在 `k_block_count == vdr * 16 / qi`（恰一轮）时启用，其它 k 回旧 32-lane。
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ float2 owl_gguf_expert_gu_dot_sub16_iq4xs(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const block_q8_1 * __restrict__ in, int row, int k, int k_padded, int sub_lane) {
    const int weight_blocks_per_row = k / qk;
    const block_q_t * __restrict__ g_row =
        reinterpret_cast<const block_q_t *>(wg) + (size_t) row * weight_blocks_per_row;
    const block_q_t * __restrict__ u_row =
        reinterpret_cast<const block_q_t *>(wu) + (size_t) row * weight_blocks_per_row;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    const int blocks_per_iter = vdr * 16 / qi;  // IQ4_XS: 4*16/8 = 8 = 恰好一轮
    for (int k_block = sub_lane / (qi / vdr); k_block < weight_blocks_per_row;
         k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (sub_lane % (qi / vdr));
        acc_g += vec_dot_q_cuda(&g_row[k_block], &in[input_block], quant_index);
        acc_u += vec_dot_q_cuda(&u_row[k_block], &in[input_block], quant_index);
    }
    const int sub = threadIdx.x >> 4;
    const unsigned mask = 0xffffu << (sub * 16);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(mask, acc_g, off, 16);
        acc_u += __shfl_xor_sync(mask, acc_u, off, 16);
    }
    return make_float2(acc_g, acc_u);
}

// `VIA_ROUTE`（2026-12-16 M5-i）：`false` = 老语义（`off` 是 `[n+1]` 前缀和，槽号靠
// 每 CTA 二分）；`true` = `off` 实为 **`route[entries]`**（entry→槽号，一次 load）。
// 二分在 down 档已被证明是 20 µs/层 的浪费（`gguf_expert_bench` 冷权重 + nsys），
// 这里用同一个模板出两个符号，避免复制整段核体。
template <bool VIA_ROUTE, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_gu_disp_body(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ off,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_warps = blockDim.y;
    const int entry = blockIdx.y;
    if (entry >= entries) {
        return;
    }
    // 槽号：route 档 = 一次 load；disp 档 = upper_bound(off, entry) - 1
    unsigned slot;
    if (VIA_ROUTE) {
        // **越窗条目（EP）**：route 表写 -1 ⇒ 本 rank 不负责，整 entry 早退。
        if (off[entry] < 0.0f) {
            return;
        }
        slot = (unsigned) off[entry];
    } else {
        int lo = 0;
        int hi = n;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if ((int) off[mid] <= entry) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        slot = (unsigned) lo;
    }
    const size_t weight_blocks_per_row = k / qk;
    const size_t slot_bytes = (size_t) rows * weight_blocks_per_row * sizeof(block_q_t);
    const void * __restrict__ gslot =
        reinterpret_cast<const char *>(wg) + (size_t) slot * slot_bytes;
    const void * __restrict__ uslot =
        reinterpret_cast<const char *>(wu) + (size_t) slot * slot_bytes;
    const int arow = gsrc ? (int) src_row[entry] : entry;
    const block_q8_1 * __restrict__ in =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) arow * (k_padded / QK8_1);
    const int base_row = blockIdx.x * OWL_GU_BLOCK_ROWS;
    __shared__ float s_act[OWL_GU_BLOCK_ROWS];
    constexpr bool kSub16Iq4Xs = (qk == QK_IQ4_XS && qi == QI_IQ4_XS &&
                                  vdr == VDR_IQ4_XS_Q8_1_MMVQ);
    if constexpr (kSub16Iq4Xs) {
        // k=2048（8 个 256 块）恰好 16 lane 一轮；尾行/其它 k 仍回退 32-lane。
        const bool use_sub16 = (k / qk) == (vdr * 16 / qi);
        if (use_sub16) {
            const int sub = threadIdx.x >> 4;
            const int sl = threadIdx.x & 15;
            const int sw = warp * 2 + sub;
            const int n_sw = n_warps * 2;
            for (int r = sw; r < OWL_GU_BLOCK_ROWS; r += n_sw) {
                const int row = base_row + r;
                float2 v = make_float2(0.0f, 0.0f);
                if (row < rows) {
                    v = owl_gguf_expert_gu_dot_sub16_iq4xs<qk, qi, block_q_t, vdr,
                                                          vec_dot_q_cuda>(
                        gslot, uslot, in, row, k, k_padded, sl);
                }
                if (sl == 0) {
                    const float g = __half2float(__float2half(v.x));
                    const float u = __half2float(__float2half(v.y));
                    const float act = (g / (1.0f + expf(-g))) * u;
                    s_act[r] = __half2float(__float2half(act));
                }
            }
        } else {
            for (int r = warp; r < OWL_GU_BLOCK_ROWS; r += n_warps) {
                const int row = base_row + r;
                float2 v = make_float2(0.0f, 0.0f);
                if (row < rows) {
                    v = owl_gguf_expert_gu_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
                        gslot, uslot, in, row, k, k_padded);
                }
                if (lane == 0) {
                    const float g = __half2float(__float2half(v.x));
                    const float u = __half2float(__float2half(v.y));
                    const float act = (g / (1.0f + expf(-g))) * u;
                    s_act[r] = __half2float(__float2half(act));
                }
            }
        }
    } else {
        for (int r = warp; r < OWL_GU_BLOCK_ROWS; r += n_warps) {
            const int row = base_row + r;
            float2 v = make_float2(0.0f, 0.0f);
            if (row < rows) {
                v = owl_gguf_expert_gu_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(
                    gslot, uslot, in, row, k, k_padded);
            }
            if (lane == 0) {
                // **两道 f16 舍入都要过**：参考路把 gate/up 各自写成 f16（MMVQ 的输出
                // 就是 `__float2half`），silu 再从 f16 读；act 也落 f16 后由量化核
                // 读回。少了其中任一道 = 尾数低位差 ⇒ 块内 max/sum 偶发不同。
                const float g = __half2float(__float2half(v.x));
                const float u = __half2float(__float2half(v.y));
                // 与 `owl_silu_and_mul_f16` 同式（g/(1+e^-g)*u，f32 中间 → f16）
                const float act = (g / (1.0f + expf(-g))) * u;
                s_act[r] = __half2float(__float2half(act));
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        // 一段 = 一个 q8_1 块；lane ↔ 元素（与 `quantize_q8_1` 的 for 无别：
        // 同 32 元素、同 warp_reduce_max/sum 树、同 d/sum 落点）
        const int iqs = lane;
        const int row = base_row + iqs;
        const float xi = row < rows ? s_act[iqs] : 0.0f;
        float amax = fabsf(xi);
        float sum = xi;
        amax = warp_reduce_max(amax);
        sum = warp_reduce_sum(sum);
        const float d = amax / 127;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        block_q8_1 * y = reinterpret_cast<block_q8_1 *>(xq_out) +
                         (size_t) entry * (rows / QK8_1) + blockIdx.x;
        y->qs[iqs] = q;
        if (iqs == 0) {
            reinterpret_cast<half &>(y->ds.x) = __float2half(d);
            reinterpret_cast<half &>(y->ds.y) = __float2half(sum);
        }
    }
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_disp_iq4xs(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ off,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<false, QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                 vec_dot_iq4_xs_q8_1>(wg, wu, xq, off, src_row, xq_out, n,
                                                      entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_disp_q4k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ off,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<false, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                                 vec_dot_q4_K_q8_1>(wg, wu, xq, off, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_disp_q5k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ off,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<false, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                 vec_dot_q5_K_q8_1>(wg, wu, xq, off, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_disp_q6k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ off,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<false, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                 vec_dot_q6_K_q8_1>(wg, wu, xq, off, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

// ===========================================================================
// **entry → 槽号 反查表**（2026-12-16 M5-g）：把 `disp` 档每 CTA 一次的二分
// 挪进**一发 1 CTA** 的核里。
//
// 病（台子 + 冷权重定谳）：`owl_gguf_expert_gemm_disp_body` 每个 CTA 都要
// `upper_bound(off, entry)`，n=256 ⇒ 8 次**依赖**的 L2 读；down 档
// grid=(512,32)=16384 CTA ⇒ 串行前奏与实测差同量级
// （engine 56 µs vs 冷台子 `entry` 36 µs，生产形状 entries=32）。
// 修法：本核一次写出 `route[entries]`，GEMM 改走 `entry` 档（一次 load）。
// 契约：`off` 非降、`off[0]=0`、`off[n]=entries`（与 `owl_moe_offsets_f32` 一致）。
// ===========================================================================
// ⚠️ 形参顺序 = `KernelSpec::PARAMS` 的顺序（父张量 → 输出 → 标量）：
// 写成 (off, n, entries, route) 会把指针当 int 传 ⇒ ILLEGAL_ADDRESS（踩过）。
extern "C" __global__ void owl_gguf_expert_route_from_off(
    const float * __restrict__ off, float * __restrict__ route, int n, int entries) {
    const int e = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= entries) return;
    // **越窗条目**（EP）：`off[n]` = 有效条目数 ⇒ 之后的 entry 没有归宿，
    // 写 -1，entry 档/gu 档 GEMM 见到负号直接早退（省掉整条 entry 的 MMVQ）。
    if (e >= (int) off[n]) {
        route[e] = -1.0f;
        return;
    }
    int lo = 0;
    int hi = n;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int) off[mid] <= e) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    route[e] = (float) lo;
}

// ===========================================================================
// **gate|up 融合核的 route 档**（2026-12-16 M5-i）：与 `_gu_disp_` 同一核体，
// 只把槽号来源从「每 CTA 二分 `off[]`」换成「一次读 `route[entry]`」。
// 依据：`gguf_expert_bench` 冷权重下 `entry` 档 28.5 µs vs engine 的 disp 40.6 µs
// （生产形状 entries=32）；down 档已用同法拿到 56→36.9 µs。
// ===========================================================================
extern "C" __global__ void owl_gguf_expert_gemm_gu_entry_iq4xs(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ route,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<true, QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                 vec_dot_iq4_xs_q8_1>(wg, wu, xq, route, src_row, xq_out, n,
                                                      entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_entry_q4k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ route,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<true, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                                 vec_dot_q4_K_q8_1>(wg, wu, xq, route, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_entry_q5k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ route,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<true, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                 vec_dot_q5_K_q8_1>(wg, wu, xq, route, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_gu_entry_q6k(
    const void * __restrict__ wg, const void * __restrict__ wu,
    const void * __restrict__ xq, const float * __restrict__ route,
    const float * __restrict__ src_row, void * __restrict__ xq_out,
    int n, int entries, int rows, int k, int k_padded, int gsrc) {
    owl_gguf_expert_gu_disp_body<true, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                 vec_dot_q6_K_q8_1>(wg, wu, xq, route, src_row, xq_out, n,
                                                    entries, rows, k, k_padded, gsrc);
}

// ===========================================================================
// **两行/流水**（2026-12-16 M5-k）：短 k（down = 288 B/行）时一个 warp 只读一行
// ⇒ 每次迭代只有 288 B 在飞，DRAM burst 摊不开（台子冷档：k=512 的 down 527 GB/s、
// 同型 k=2048 628 GB/s ⇒ **短 k 才是主因**，不是并行度）。
//
// 做法：一个 warp 同时算**相邻两行**（同一专家、同一条激活行 ⇒ 激活零额外流量），
// 权重读变 576 B 连续 ⇒ 同样的 k 循环里字节翻倍、请求数不变。
// 累加序与单行档**逐位相同**（每行仍是同一 `vec_dot_*` 的同一 k 序）。
// ===========================================================================
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_dot_r2(
    const void * __restrict__ wslot, const block_q8_1 * __restrict__ in, int row0, int k,
    int k_padded, float * __restrict__ acc0, float * __restrict__ acc1) {
    const int lane = threadIdx.x;
    const int weight_blocks_per_row = k / qk;
    const block_q_t * __restrict__ r0 =
        reinterpret_cast<const block_q_t *>(wslot) + (size_t) row0 * weight_blocks_per_row;
    const block_q_t * __restrict__ r1 = r0 + weight_blocks_per_row;  // 相邻行（同槽内连续）
    const int blocks_per_iter = vdr * WARP_SIZE / qi;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (int k_block = lane / (qi / vdr); k_block < weight_blocks_per_row;
         k_block += blocks_per_iter) {
        const int input_block = k_block * (qk / QK8_1);
        const int quant_index = vdr * (lane % (qi / vdr));
        a0 += vec_dot_q_cuda(&r0[k_block], &in[input_block], quant_index);
        a1 += vec_dot_q_cuda(&r1[k_block], &in[input_block], quant_index);
    }
    *acc0 = warp_reduce_sum(a0);
    *acc1 = warp_reduce_sum(a1);
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
__device__ __forceinline__ void owl_gguf_expert_gemm_entry2_body(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded, int out_off,
    int out_ld, int gsrc) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n_warps = blockDim.y;
    const int row0 = (blockIdx.x * n_warps + warp) * 2;
    const int entry = blockIdx.y;
    if (row0 >= rows || entry >= entries) {
        return;
    }
    if (route[entry] < 0.0f) {
        return;  // 越窗条目（EP）：本 rank 不负责这一条
    }
    const unsigned slot = (unsigned) route[entry];
    const size_t weight_blocks_per_row = k / qk;
    const size_t slot_bytes = (size_t) rows * weight_blocks_per_row * sizeof(block_q_t);
    const void * __restrict__ wslot =
        reinterpret_cast<const char *>(weights) + (size_t) slot * slot_bytes;
    const int arow = gsrc ? (int) src_row[entry] : entry;
    const block_q8_1 * __restrict__ in =
        reinterpret_cast<const block_q8_1 *>(xq) + (size_t) arow * (k_padded / QK8_1);
    float v0 = 0.0f;
    float v1 = 0.0f;
    if (row0 + 1 < rows) {
        owl_gguf_expert_dot_r2<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(wslot, in, row0, k,
                                                                       k_padded, &v0, &v1);
    } else {
        // 奇数尾行：退回单行
        v0 = owl_gguf_expert_dot<qk, qi, block_q_t, vdr, vec_dot_q_cuda>(wslot, in, row0, k,
                                                                        k_padded);
    }
    if (lane == 0) {
        out[(size_t) entry * out_ld + out_off + row0] = __float2half(v0);
        if (row0 + 1 < rows) {
            out[(size_t) entry * out_ld + out_off + row0 + 1] = __float2half(v1);
        }
    }
}

extern "C" __global__ void owl_gguf_expert_gemm_entry2_iq4xs(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded, int out_off,
    int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry2_body<QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ,
                                     vec_dot_iq4_xs_q8_1>(weights, xq, route, src_row, out,
                                                          entries, rows, k, k_padded, out_off,
                                                          out_ld, gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry2_q4k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded, int out_off,
    int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry2_body<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ,
                                     vec_dot_q4_K_q8_1>(weights, xq, route, src_row, out, entries,
                                                        rows, k, k_padded, out_off, out_ld,
                                                        gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry2_q5k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded, int out_off,
    int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry2_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                     vec_dot_q5_K_q8_1>(weights, xq, route, src_row, out, entries,
                                                        rows, k, k_padded, out_off, out_ld,
                                                        gsrc);
}

extern "C" __global__ void owl_gguf_expert_gemm_entry2_q6k(
    const void * __restrict__ weights, const void * __restrict__ xq,
    const float * __restrict__ route, const float * __restrict__ src_row,
    __half * __restrict__ out, int entries, int rows, int k, int k_padded, int out_off,
    int out_ld, int gsrc) {
    owl_gguf_expert_gemm_entry2_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                     vec_dot_q6_K_q8_1>(weights, xq, route, src_row, out, entries,
                                                        rows, k, k_padded, out_off, out_ld,
                                                        gsrc);
}
