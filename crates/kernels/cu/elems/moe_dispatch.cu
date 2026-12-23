// ============================================================================
// owl 语义算子族 —— **MoE dispatch / combine**（2026-12-04）
//
// Strata 的 `route → dispatch → combine` 里，router（`owl_moe_router_f32`）
// 已经给出每 token 的 `(expert ids, weights)`；本文件负责把
// **token×slot 的二维事实**铺平成**expert 主序的一维事实**，并在算完
// expert 之后按 token 收回来。
//
// ## 为什么需要它（而不是在 Rust 里按 expert 展开）
// Qwen4 = 256 experts × 8 slots。若按 expert 在 host 上分组，每层要一次
// D2H 同步 + 主机排序；40 层 × 每步 = 解码延迟不可接受，而且分组顺序会
// 随调度漂移（非确定）。本文件的两个核把分组做在**设备上**、把顺序钉成
// **确定性**（槽号升序），host 只读一次小表（E+1 个前缀和）。
//
// ## 三个核
//
// 1. `owl_moe_offsets_f32(ids[n], off[E+1], n, E, skip)`
//    - 统计每个 expert 的槽数（shared 原子加，**只影响计数不影响顺序**），
//      再由 thread 0 做前缀和 ⇒ `off[0]=0`, `off[e+1]=off[e]+count(e)`。
//    - `off[E] == n` 当且仅当所有 id 都落在 `[0,E)`（调用方/测试据此校验；
//      越界 id 会被**跳过**，不静默改派到 0 号 expert）。
//    - `skip >= 0` ⇒ 等于 `skip` 的 id 是**声明的哨兵**：不计数、不告警
//      （paged 多波档「非本波 = slots」；该档 `off[E] < n` 是设计内事实）。
//
// 2. `owl_moe_dispatch_f32(ids[n], w[n], off[E+1], out[3n], n, E, K)`
//    - 一个 block 管一个 expert，对**槽号升序**做块级 stream compaction：
//      `out[pos]      = token(i/K)`
//      `out[n + pos]  = w[i]`
//      `out[2n + i]   = pos`（`pos_of_slot`，combine 的反查表）
//      其中 `pos = off[e] + (本 expert 内第几个命中)`。
//    - 确定性来源：chunk 按 `start` 升序、warp 内 `__popc(mask & lanemask_lt)`、
//      warp 间按 warp 号升序 —— 与线程调度无关。
//
// 3. `owl_moe_combine_f32(ye[n,H], disp[3n], y[T,H], T, K, H)`
//    - 一行 token 一个 block；按 **slot 0..K-1** 的固定顺序读
//      `pos = disp[2n + t*K + j]`、`w = disp[n + pos]`，累加 `w · ye[pos]`。
//      ⇒ 加法顺序固定，不走 atomicAdd（f32 原子加的求和序不确定）。
//
// 约束：`E <= 1024`（shared 计数表）、`K >= 1`、`n = T*K`、`H >= 1`。
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_fp16.h>

#define OWL_MOE_MAX_E 1024

/// combine 的 `pos` 越界计数（上界门量具；定义必须在所有用点之前）
__device__ unsigned g_moe_pos_bad = 0;


// ── ① 每 expert 计数 + 前缀和 ─────────────────────────────────────────────
/// 未覆盖槽计数（2026-12-16 越界案量具）
__device__ unsigned g_moe_slot_gap = 0;
/// 已上报过的 `n`（每种规模只打一次：prefill n 大、decode/草稿步 n 小，
/// 全局计数会把小 n 的现场挤掉 —— 第一版就吃过这个亏）
__device__ unsigned g_moe_gap_seen[16];
__device__ unsigned g_moe_gap_seen_n = 0;

extern "C" __global__ void owl_moe_offsets_f32(
    const float* __restrict__ ids,  // [n] 整数 f32
    float* __restrict__ off,        // [E+1]
    const int n, const int e, const int skip) {
    __shared__ unsigned int cnt[OWL_MOE_MAX_E];
    __shared__ unsigned int bad_id;
    const int tid = (int)threadIdx.x;
    if (tid == 0) bad_id = 0u;
    for (int i = tid; i < e; i += (int)blockDim.x) cnt[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int x = (int)ids[i];
        // **调用方声明的哨兵**（`skip >= 0`，例如 paged 多波的「非本波 = K」）：
        // 不计数、**不告警** —— 它是约定，不是坏数据。
        if (x == skip) continue;
        if (x >= 0 && x < e) atomicAdd(&cnt[x], 1u);
        else {
            // 越界专家 id：不会进 cnt ⇒ 铺平表尾部留空。**首 8 例连位置打印**
            // （位置 = i，值 = x）—— 看位置分布就能分辨"整段错数据"还是"个别坏"。
            const unsigned k0 = atomicAdd(&bad_id, 1u);
            if (k0 < 8u) {
                printf("[moe-offsets] 越界 id: pos=%d val=%d (n=%d E=%d)\n", i, x, n, e);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int s = 0u;
        for (int i = 0; i < e; ++i) {
            off[i] = (float)s;
            s += cnt[i];
        }
        off[e] = (float)s;
        // **未覆盖槽告警**：`off[e] < n` ⇒ 铺平表 [s, n) 不会被 dispatch 写到，
        // 消费方（`src_row = disp[0..n]` 再 `xe + (int)src_row[r]*cols`）读到的
        // 就是 uninit 残渣 —— 残渣当行号 = 天文地址（FAULT_PDE 现场）。
        // **声明了哨兵时这是设计内事实**（哨兵条目本就不铺平）⇒ 不报。
        if ((int)s != n && skip < 0) {
            atomicAdd(&g_moe_slot_gap, 1u);
            // 按 `n` 去重（每种规模一次）：小 n（草稿步/verify）的现场不能被
            // prefill 的大 n 挤掉。
            bool fresh = false;
            for (unsigned q = 0; q < g_moe_gap_seen_n && q < 16u; ++q) {
                if (g_moe_gap_seen[q] == (unsigned)n) { fresh = false; break; }
                fresh = true;
            }
            if (g_moe_gap_seen_n == 0u) fresh = true;
            unsigned slot = g_moe_gap_seen_n;
            if (fresh && slot < 16u) {
                g_moe_gap_seen[slot] = (unsigned)n;
                g_moe_gap_seen_n = slot + 1u;
                printf("[moe-offsets] 未覆盖槽 off[E]=%u ≠ n=%d（E=%d，越界 id=%u 个）\n",
                       s, n, e, bad_id);
            }
        }
    }
}

// ── ② expert 主序铺平（块级 stream compaction，确定性）───────────────────
extern "C" __global__ void owl_moe_dispatch_f32(
    const float* __restrict__ ids,      // [n]
    const float* __restrict__ weights,  // [n]
    const float* __restrict__ off,      // [E+1]
    float* __restrict__ out,            // [3n]: token | weight | pos_of_slot
    unsigned* __restrict__ inv,         // [n]: 铺平位置 → entry（刀 A：GEMM 收尾散射用）
    const int n, const int e, const int k) {
    const int ex = (int)blockIdx.x;
    if (ex >= e) return;
    const int base = (int)off[ex];
    const int end = (int)off[ex + 1];
    if (base == end) return;  // 本 expert 无槽
    // 越窗条目（`id < 0`）不铺平；token 段保持调用方的零初值（合法行 0）。

    __shared__ unsigned int wcnt[32];
    __shared__ unsigned int woff[32];
    __shared__ unsigned int chunk;

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    int written = 0;

    for (int start = 0; start < n; start += (int)blockDim.x) {
        const int i = start + tid;
        const bool hit = (i < n) && ((int)ids[i] == ex);
        const unsigned int mask = __ballot_sync(0xffffffffu, hit);
        const int rank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) wcnt[warp] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            unsigned int s = 0u;
            for (int w = 0; w < nwarp; ++w) {
                woff[w] = s;
                s += wcnt[w];
            }
            chunk = s;
        }
        __syncthreads();
        if (hit) {
            const int pos = base + written + (int)woff[warp] + rank;
            out[pos] = (float)(i / k);   // token 下标
            out[n + pos] = weights[i];   // 路由权重
            out[2 * n + i] = (float)pos; // 反查表（entry → 铺平位置）
            inv[pos] = (unsigned)i;      // 正查表（铺平位置 → entry）
        }
        __syncthreads();
        written += (int)chunk;
    }
    // 覆盖性自检留在调用方：`off[E] == n` 且每个 `pos_of_slot` 都在
    // `[off[expert], off[expert+1])` 内（见 `moe_dispatch_*` 门）。
}

// ── ③ 按 token 收回（固定 slot 序，无 atomic）────────────────────────────
// 两个入口：f32（参考/CPU 锚）与 f16（生产：expert GEMM 的输出 dtype）。
// 累加恒在 f32，只换读写宽度 —— 前者给对拍用，后者给模型链路用。
extern "C" __global__ void owl_moe_combine_f32(
    const float* __restrict__ ye,    // [n, H] expert 输出（dispatch 序）
    const float* __restrict__ disp,  // [3n]
    float* __restrict__ y,           // [T, H]
    const int t, const int k, const int h) {
    const int n = t * k;
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    for (int c = (int)(blockIdx.y * blockDim.x) + tid; c < h; c += (int)blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int pos = (int)disp[2 * n + row * k + j];
            if (pos < 0 || pos >= n) {
                if (atomicAdd(&g_moe_pos_bad, 1u) < 8u) {
                    printf("[moe-combine] pos 越界: t=%d row=%d j=%d pos=%d (n=%d k=%d)\n",
                           t, row, j, pos, n, k);
                }
                continue;
            }
            const float w = disp[n + pos];
            acc += w * ye[(size_t)pos * h + c];
        }
        y[(size_t)row * h + c] = acc;
    }
}

extern "C" __global__ void owl_moe_combine_f16(
    const __half* __restrict__ ye,   // [n, H] expert 输出（dispatch 序）
    const float* __restrict__ disp,  // [3n]
    __half* __restrict__ y,          // [T, H]
    const int t, const int k, const int h) {
    const int n = t * k;
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    // **8 值/线程（uint4）**（2026-12-09）：旧写法每元素 8 次 strided f16 标量读，
    // 本核在 prefill 只有 ~305 GB/s（同形状手写带宽核可到 700+）。逐元素累加序
    // 不变（j 外层、c 内层）⇒ **逐位一致**。
    const int stride = nthreads * 8;
    const int col0 = (int)blockIdx.y * stride;
    const int nvec = h & ~7;
    // **K=8 直线档**（生产 top_k 恒 8，2026-12-13）：先把 8 条 (pos,w) 全取出来，
    // 再发 8 个独立的 uint4 载入 —— 通用写法的 `for j` 每轮都要先读 disp 才能算
    // 地址，8 次载入被串成一条依赖链（本核只有 t 个块，延迟全暴露）。实测
    // 2.96 → 2.50 µs/层（台子 `moe_control_bench`），累加序不变 ⇒ 逐位一致。
    if (k == 8) {
        int pos[8];
        float w[8];
        // **pos 上界门**（2026-12-16 越界案）：一次验证全部 8 条（坏值压成 0/0
        // 并只在真坏时告警一次）。旧写法把「校验+printf 分支」放进 8 次展开循环，
        // 每线程都走 8 个分支；生产 k=8 直线档因此比无门候选慢 ~0.6µs/层。
        int bad = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pos[j] = (int)disp[2 * n + row * 8 + j];
            if (pos[j] < 0 || pos[j] >= n) {
                bad = 1;
                pos[j] = 0;
            }
        }
        if (bad) {
            if (atomicAdd(&g_moe_pos_bad, 1u) < 8u) {
                printf("[moe-combine] pos 越界: t=%d row=%d (n=%d k=%d)\n", t, row, n, k);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = 0.0f;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = disp[n + pos[j]];
            }
        }
        for (int c = col0 + tid * 8; c < nvec; c += stride) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 v = *reinterpret_cast<const uint4*>(ye + (size_t)pos[j] * h + c);
                const __half* hv = reinterpret_cast<const __half*>(&v);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += w[j] * __half2float(hv[e]);
            }
            uint4 ov;
            __half* ho = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int e = 0; e < 8; ++e) ho[e] = __float2half(acc[e]);
            *reinterpret_cast<uint4*>(y + (size_t)row * h + c) = ov;
        }
        for (int c = nvec + col0 + tid; c < h; c += stride) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc += w[j] * __half2float(ye[(size_t)pos[j] * h + c]);
            y[(size_t)row * h + c] = __float2half(acc);
        }
        return;
    }
    // 通用档（k ≠ 8）：保持原写法
    for (int c = col0 + tid * 8; c < nvec; c += stride) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < k; ++j) {
            const int pos = (int)disp[2 * n + row * k + j];
            const float w = disp[n + pos];
            const uint4 v = *reinterpret_cast<const uint4*>(ye + (size_t)pos * h + c);
            const __half* hv = reinterpret_cast<const __half*>(&v);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[e] += w * __half2float(hv[e]);
            }
        }
        uint4 ov;
        __half* ho = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int e = 0; e < 8; ++e) ho[e] = __float2half(acc[e]);
        *reinterpret_cast<uint4*>(y + (size_t)row * h + c) = ov;
    }
    // 尾部（h 非 8 的倍数）：保持标量路径
    for (int c = nvec + col0 + tid; c < h; c += stride) {
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int pos = (int)disp[2 * n + row * k + j];
            const float w = disp[n + pos];
            acc += w * __half2float(ye[(size_t)pos * h + c]);
        }
        y[(size_t)row * h + c] = __float2half(acc);
    }
}

// ── ③ **单 CTA 融合**：直方图 + 前缀（off）+ 铺平（out/inv）一发（2026-12-13）
// 动机：offsets（2.5µs）+ dispatch（1.7µs）→ 一发（省一次 launch + 一遍 ids 读）。
// off 是**节点的真输出**（O 槽末位）；out/inv 按 `t_out` 槽由调用方给块
// （同 `MoeWaveSplit` 的可用先例）。单 CTA + 串行 perm（n = T·K ≤ 64）⇒
// 与两发的**输出逐字节相同**（整数直方图、i 升序 compaction）。
extern "C" __global__ void owl_moe_dispatch_off_f32(
    const float* __restrict__ ids,      // [n]
    const float* __restrict__ weights,  // [n]
    float* __restrict__ out,            // [3n]（token | weight | pos）
    unsigned* __restrict__ inv,         // [n]（铺平位置 → entry）
    float* __restrict__ off,            // [E+1]（O 槽，末位张量）
    const int n, const int e, const int k) {
    __shared__ unsigned int cnt[OWL_MOE_MAX_E];
    __shared__ unsigned int curs[OWL_MOE_MAX_E];
    __shared__ float s_ids[64];
    __shared__ float s_w[64];
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < e; i += (int)blockDim.x) cnt[i] = 0u;
    // ids/weights 先并行搬 shared（n ≤ 64；串行全局读会每次 ~20ns → +5µs）
    for (int i = tid; i < n && i < 64; i += (int)blockDim.x) {
        s_ids[i] = ids[i];
        s_w[i] = weights[i];
    }
    __syncthreads();
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int x = (int)((i < 64) ? s_ids[i] : ids[i]);
        if (x >= 0 && x < e) atomicAdd(&cnt[x], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned int acc = 0u;
        for (int i = 0; i < e; ++i) {
            curs[i] = acc;
            off[i] = (float)acc;
            acc += cnt[i];
        }
        off[e] = (float)acc;
        // 铺平：i 升序 ⇒ pos = off[id] + 之前同 id 的条数（= 游标自增）
        for (int i = 0; i < n && i < 64; ++i) {
            const int ex = (int)s_ids[i];
            if (ex < 0 || ex >= e) continue;   // 越界 id 与旧核一致：不铺平
            const unsigned int pos = curs[ex]++;
            out[pos] = (float)(i / k);
            out[n + pos] = s_w[i];
            out[2 * n + i] = (float)pos;
            inv[pos] = (unsigned int)i;
        }
    }
}

// ── ④ **rank 版 plan**：off 直接按「更小 id 的条数」算、perm 直接按排名写（2026-12-13）
// 避开单 CTA 的**串行前缀/串行 perm**：n ≤ 64 时全部并行（每线程扫 n 次）。
// 语义与 offsets+dispatch 逐字节相同：
//   off[e] = #{i | id_i < e}；pos_i = #{j | id_j < id_i 或 (id_j==id_i 且 j<i)}。
extern "C" __global__ void owl_moe_rank_plan_f32(
    const float* __restrict__ ids,
    const float* __restrict__ weights,
    float* __restrict__ disp,       // [3n]
    unsigned* __restrict__ inv,     // [n]
    float* __restrict__ route,      // [n]（dispatch 位 → 槽号；越窗 -1）
    float* __restrict__ off,        // [E+1]（O 槽，末位）
    const int n, const int e, const int k) {
    __shared__ float s_ids[64];
    __shared__ float s_w[64];
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < n && i < 64; i += (int)blockDim.x) {
        s_ids[i] = ids[i];
        s_w[i] = weights[i];
    }
    __syncthreads();
    if (tid < n && tid < 64) {
        const float my = s_ids[tid];
        const int ex = (int)my;
        if (ex >= 0 && ex < e) {
            int rank = 0;
            for (int j = 0; j < n && j < 64; ++j) {
                const float oj = s_ids[j];
                if (oj >= 0.0f && (oj < my || (oj == my && j < tid))) ++rank;
            }
            const unsigned int pos = (unsigned int)rank;
            disp[pos] = (float)(tid / k);
            disp[n + pos] = s_w[tid];
            disp[2 * n + tid] = (float)pos;
            inv[pos] = (unsigned int)tid;
            route[pos] = (float)ex;
        }
        // 越窗条目（`id < 0`）不写 disp：调用方给**清零**的 disp 缓冲
        // （token=0 是合法行；值被 `combine_masked` 丢掉）。在核内写 0 会与
        // 别的条目的 `disp[pos]` 同址竞态 ⇒ 必须由调用方保证零初值。
    }
    if (tid < e) {
        const float ee = (float)tid;
        int c = 0;
        for (int j = 0; j < n && j < 64; ++j) {
            const float oj = s_ids[j];
            if (oj >= 0.0f && oj < ee) ++c;
        }
        off[tid] = (float)c;
    }
    if (tid == 0) {
        // `off[e]` = **有效条目数**（`off[e] < n` ⇔ 有越窗条目）。
        int c = 0;
        for (int j = 0; j < n && j < 64; ++j) {
            if (s_ids[j] >= 0.0f) ++c;
        }
        off[e] = (float)c;
        for (int j = c; j < n && j < 64; ++j) route[j] = -1.0f;
    }
}

// ── ⑤ **专家窗口本地化**（EP；2026-12-17）─────────────────────────────────
//
// `ids` 是 router 的**全局**专家号（0..E_global）；本 rank 的 bank 只驻留
// `[base, base+count)`。本核把 route 平面改成**本地**事实：
//
//   id ∈ [base, base+count) ⇒ (w, id−base)   ← 本 rank 负责这条 entry
//   否则                     ⇒ (0, −1)       ← 本 rank 不负责这条 entry
//
// 越窗 id 写 **−1**（2026-12-17 第二刀）：`offsets`/`dispatch`/`rank_plan`
// 都跳过负号（`off[e]` = 有效条数），`owl_gguf_expert_route_from_off` 对
// `e ≥ off[n]` 写 −1，`entry`/`entry2`/`gu_entry` 见负号整条早退 ⇒ 本 rank
// **不为对端条目白算 GEMM**（prefill 2366 → 3250 t/s 的那一刀）。
// 下游 combine 必须走 masked 档（`w==0` 不读 pos），且窗口档的 disp 缓冲
// 必须由调用方预清零（核内写 0 会与别的条目 `disp[pos]` 同址竞态）。
//
// 布局与 `front`/`cpu_publish` 同律：`out = weights' ‖ ids'`（各 n）。
extern "C" __global__ void owl_moe_localize_f32(
    const float* __restrict__ weights,  // [n] 全局权重（已 norm_topk）
    const float* __restrict__ ids,      // [n] 全局专家号
    float* __restrict__ out,            // [2n]：本地权重 ‖ 本地 id
    const int n, const int base, const int count) {
    const int i = (int)(blockIdx.x * blockDim.x + (int)threadIdx.x);
    if (i >= n) return;
    const int ex = (int)ids[i];
    const bool local = ex >= base && ex < base + count;
    out[i] = local ? weights[i] : 0.0f;
    // 越窗 = **-1**（`off`/`dispatch`/`rank_plan` 都跳过负号 ⇒ 本 rank 不算
    // 对端的条目；combine 用 masked 档，w=0 的 entry 不读 pos）。
    out[n + i] = local ? (float)(ex - base) : -1.0f;
}
