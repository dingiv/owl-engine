// ============================================================================
// owl 语义算子族 —— **MoE 前奏三合一**（2026-12-13 W16，decode 发射结构第一刀）
//
//   ① route      ：logits → softmax → stable top-k → renormalize ⇒ weights/ids
//   ② offsets    ：ids 直方图 + 升序前缀和                ⇒ off[E+1]
//   ③ dispatch   ：expert 主序 stream compaction（槽号升序）⇒ disp[3K]
//
// ## 为什么合并
// 这三发是链上的**串行小核**（生产 nsys：route 6.1 + offsets 1.95 +
// dispatch 1.38 ≈ 9.4 µs/层，×40 层 ≈ 0.38 ms/token）。台子定谳它们的身体
// 既不是带宽也不是算术，而是**依赖延迟**：ncu 给 `owl_moe_router_f32`
// IPC 0.56，且 e=8,k=2（几乎无数据）就要 2.53 µs ⇒ 每轮 top-k 的
// `__shfl`+`__syncthreads` 依赖链 ≈ 1 µs/轮。
//
// ## 结构：**名次选择（rank-based）**，不排序、不归约
// 上一条版本（8 轮 warp 归约 + 两段式归并）在台子上只赢 1.6 µs，生产上
// 反而与三发打平（10.6 vs 9.4 µs）—— 因为 K 轮 × 5 步 u64 shuffle 全是
// **串行依赖**。本版换成**并行名次**：
//
//   `rank(i) = #{ j : p_j > p_i 或 (p_j == p_i 且 j < i) }`
//
// E ≤ 1024 个候选、block = 256 线程 ⇒ 每线程扫一遍共享里的 p[]（**全 warp
// 广播读**，1 事务/步），算出自己的名次；`rank < K` 的线程直接写
// `s_val[rank] / s_idx[rank]`（名次即槽位，天然就是 top-k 的顺序）。
// 全程 **0 次 shuffle 归约、0 次逐轮屏障**（总共 5 条屏障），延迟只跟 E 成正比
// 而不跟 K 成正比。并列口径与 `torch.topk` 一致（同值取小索引）。
//
// ## 只接 **t == 1**（decode / 单 token）
// `owl_moe_router_f32` 的发射几何是 grid=(T,1) —— **一 token 一 CTA**，每个
// CTA 只看得见自己那 k 个 id。所以它顺手写的 off 只是**本 token 的直方图**
// （多 token 时是"最后一个 CTA 的计数"，T>1 必错；这就是 2026-12-10 两次
// off 复用失败退化成 "!!!!" 的物理原因，见融合清单 §12.2）。本核反过来：
// **单 CTA 做完整个前奏** ⇒ 直方图天然是全局的。
//
// ## 只接 `norm_topk == 1`
// `norm_topk == 0` 时权重 = p[id] / p_total，而 p_total 是**全部 E 个概率的
// f32 和** —— f32 加法不满足结合律，换归约树就会差最后几位。本核不做那份
// 树，故该档在模型侧**响亮拒**（回落三发链），不静默改语义。
//
// ## 输出布局（单缓冲，避免两输出记账）
//   `out` F32 共 `2K + (E+1) + 3K` 个元素：
//     [0, K)               槽位权重（按 t*K+j；t=1 ⇒ 就是 j）
//     [K, 2K)              expert 下标（整数 f32）
//     [2K, 2K+E+1)         off：off[e] = 起始槽，off[E] = 槽数（= K）
//     [2K+E+1, +3K)        disp：token | weight | pos_of_slot
//   与三发版的**逐位一致性**（门 `gpu_moe_front_matches_three_launches`）：
//     - max：`fmaxf` 精确可结合 ⇒ 归约树无关；
//     - top-k：名次由 `(p 降序, 索引升序)` 唯一确定 = 选择键口径；
//     - sel_sum（norm_topk=1）= thread0 按名次升序串行相加，与旧核**同序**；
//     - off / pos 全是整数 ⇒ 并行前缀和与串行前缀和同值；
//     - disp 的 pos 由「同 expert 内槽号升序的名次」唯一确定。
//
// 约束：`E <= 1024`、`1 <= K <= 32`、block = 256、t = 1、`norm_topk == 1`。
// ============================================================================

#include <cstdint>

#define OWL_FRONT_MAX_E 1024
#define OWL_FRONT_MAX_K 32
#define OWL_FRONT_WARPS 8

// warp 内**整数**包含式前缀和（整数 ⇒ 与串行前缀和同值）。
// ⚠ 判据必须是 **lane**（warp 内秩），不是 threadIdx.x —— 用后者会让 warp ≥ 1
// 的 lane0 也把自己加进去（本核第一版就在 off[112] 上现形：38 vs 7）。
__device__ __forceinline__ int owl_front_warp_scan(int v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += o;
    }
    return v;
}

/// 参数越界 / 索引越界计数（2026-12-16 越界案量具）
__device__ unsigned g_front_bad = 0;

extern "C" __global__ void owl_moe_front_f32(
    const float* __restrict__ logits,  // [1, lstride]，前 E 列有效
    float* __restrict__ out,           // [2K | E+1 | 3K]（见文件头）
    const int e, const int lstride, const int k, const int norm_topk) {
    __shared__ float sb[OWL_FRONT_MAX_E];   // logits
    __shared__ float sp[OWL_FRONT_MAX_E];   // p = exp(logit - max)
    __shared__ float s_val[OWL_FRONT_MAX_K];
    __shared__ int s_idx[OWL_FRONT_MAX_K];
    __shared__ int s_wtot[OWL_FRONT_WARPS];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = (int)(blockDim.x >> 5);
    // **入口参数门**（2026-12-16 越界案）：`e`/`k` 是 host 标量，本核此前**完全
    // 不校验** —— 而 `s_idx[]` 只在 `rank < k` 时被写，若 `e == 0`（或 `k > E_MAX`
    // 撑爆共享数组）⇒ `s_idx` 从未初始化 ⇒ `off[ex]` 天文地址 ⇒ MMU fault。
    if (tid == 0 && (e <= 0 || e > OWL_FRONT_MAX_E || k <= 0 || k > OWL_FRONT_MAX_K ||
                     blockDim.x != 256)) {
        if (atomicAdd(&g_front_bad, 1u) < 8u) {
            printf("[moe-front] 参数越界 e=%d k=%d lstride=%d (E_MAX=%d K_MAX=%d blockDim=%d)\n",
                   e, k, lstride, OWL_FRONT_MAX_E, OWL_FRONT_MAX_K, (int)blockDim.x);
        }
    }
    // 每个线程负责的**连续** expert 段：`[tbase, tend)`（E ≤ blockDim ⇒ 1 个）
    const int se = (e + (int)blockDim.x - 1) / (int)blockDim.x;
    const int tbase = tid * se;
    const int tend = min(e, tbase + se);

    // ── ① logits → 共享（warp 归约求 max：fmaxf 精确可结合 ⇒ 与旧核同值）────
    for (int i = tid; i < e; i += (int)blockDim.x) sb[i] = logits[i];
    __syncthreads();
    // **max 走块归约**（2026-12-16）：原版每个线程都广播扫一遍 E（O(E) 串行环），
    // 与 ③ 的名次环同价 —— 而它只需 E 个元素的最大值。改成「本线程负责的元素求
    // 局部 max → warp 归约 → 跨 warp 归约」。`fmaxf` 精确可结合 ⇒ 与广播扫
    // **逐位同值**（本文件头已立此判据，三发链逐位门仍绿）。
    float m = -INFINITY;
    for (int i = tbase; i < tend; ++i) m = fmaxf(m, sb[i]);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    __shared__ float s_mx[OWL_FRONT_WARPS];
    if (lane == 0) s_mx[warp] = m;
    __syncthreads();
    float gmax = s_mx[0];
    for (int w = 1; w < nwarp; ++w) gmax = fmaxf(gmax, s_mx[w]);

    // ── ② p = exp(logit - max)（独立缓冲，免"原地覆盖 vs 别人还在读"的竞态）──
    for (int i = tid; i < e; i += (int)blockDim.x) sp[i] = expf(sb[i] - gmax);
    __syncthreads();

    // ── ③ 名次选择：rank = #{ j : (p_j, -j) > (p_i, -i) }（并行、无归约）───
    // 每个线程管 `Se` 个连续候选（E ≤ blockDim 时 Se = 1，与线程一一对应）。
    // ⚠ 内层是 **O(E) 的广播读**：动态上界 ⇒ 编译器不会展开，逐次共享 load 的
    // 30 cycle 延迟全暴露（本核第一版 7.6 µs 里 ~6 µs 就是这两趟）。
    // 这里按 `float4` 手工展开 4 路 + 指针自增（共享基址定长，vec 化安全）。
    for (int i = tbase; i < tend; ++i) {
        const float pi = sp[i];
        int rank = 0;
        const float4* v = reinterpret_cast<const float4*>(sp);
        const int n4 = e >> 2;
        if (e == 256) {
            // **E=256 专化档**（2026-12-16）：生产唯一形状。`n4` 定长 64 ⇒ 展开生效，
            // 4 个**独立**整数累加器把 `sp[]` 广播读的 ILP 打满（原版动态上界 ⇒
            // 编译器不敢展开，实测 256 元素的环占掉本核 7.5/10.9 µs）。
            // 逐位口径与原环**逐元素同式**（同比较、同 `j<i` 并列判据；整数求和
            // 与顺序无关）⇒ q8/off/disp 结果不变。
            int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll 8
            for (int j4 = 0; j4 < 64; ++j4) {
                const float4 pj = v[j4];
                const int j = j4 << 2;
                r0 += (pj.x > pi || (pj.x == pi && j < i)) ? 1 : 0;
                r1 += (pj.y > pi || (pj.y == pi && j + 1 < i)) ? 1 : 0;
                r2 += (pj.z > pi || (pj.z == pi && j + 2 < i)) ? 1 : 0;
                r3 += (pj.w > pi || (pj.w == pi && j + 3 < i)) ? 1 : 0;
            }
            rank = r0 + r1 + r2 + r3;
        } else {
        for (int j4 = 0; j4 < n4; ++j4) {
            const float4 pj = v[j4];
            const int j = j4 << 2;
            rank += (pj.x > pi || (pj.x == pi && j < i)) ? 1 : 0;
            rank += (pj.y > pi || (pj.y == pi && j + 1 < i)) ? 1 : 0;
            rank += (pj.z > pi || (pj.z == pi && j + 2 < i)) ? 1 : 0;
            rank += (pj.w > pi || (pj.w == pi && j + 3 < i)) ? 1 : 0;
        }
        for (int j = n4 << 2; j < e; ++j) {
            const float pj = sp[j];
            if (pj > pi || (pj == pi && j < i)) ++rank;
        }
        }
        if (rank < k) {
            s_val[rank] = pi;          // 名次即槽位：天然就是 top-k 的顺序
            s_idx[rank] = i;
        }
    }
    __syncthreads();

    // ── ④ 归一化 + 落盘权重/下标（thread0 串行；与旧核**同序**）─────────────
    float* ow = out;
    float* oi = out + k;
    float ssum = 1.0f;
    if (tid == 0) {
        float s = 0.0f;
        if (norm_topk) {
            for (int q = 0; q < k; ++q) s += s_val[q];
        }
        ssum = s;
        if (!(ssum > 0.0f)) ssum = 1.0f;   // 全零概率 ⇒ 权重 0（不写 NaN）
        for (int j = 0; j < k; ++j) {
            ow[j] = s_val[j] / ssum;
            oi[j] = (float)s_idx[j];
        }
    }

    // ── ⑤ offsets：每线程管 `Se` 个连续 expert ⇒ 计数 → warp 扫描 → 跨 warp 基址
    float* off = out + 2 * k;
    int my_cnt = 0;
    for (int i = tbase; i < tend; ++i) {
        int c = 0;
        for (int q = 0; q < k; ++q) {
            if (s_idx[q] == i) ++c;
        }
        my_cnt += c;
    }
    const int inc = owl_front_warp_scan(my_cnt, lane);
    if (lane == 31) s_wtot[warp] = inc;      // 本 warp 段总计数（含）
    __syncthreads();
    int seg = 0;
    for (int w = 0; w < nwarp; ++w) {
        if (w < warp) seg += s_wtot[w];
    }
    int acc = seg + inc - my_cnt;
    for (int i = tbase; i < tend; ++i) {
        int c = 0;
        for (int q = 0; q < k; ++q) {
            if (s_idx[q] == i) ++c;
        }
        off[i] = (float)acc;
        acc += c;
    }
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < nwarp; ++w) tot += s_wtot[w];
        off[e] = (float)tot;                 // off[E] = 总槽数（= k）
    }
    __syncthreads();

    // ── ⑥ dispatch：expert 主序铺平（槽号升序，确定性）──────────────────────
    // t = 1 ⇒ 槽号 = entry 号 = i，token 恒 0；pos = off[expert] + 同名次。
    // 与 `owl_moe_dispatch_f32` 的块级 compaction **同值**（唯一性决定）。
    if (tid == 0) {
        float* dt = out + 2 * k + (e + 1);   // token
        float* dw = dt + k;                  // weight
        float* dp = dw + k;                  // pos_of_slot（combine 的反查表）
        for (int i = 0; i < k; ++i) {
            const int ex = s_idx[i];
            // **ex 域门**：`s_idx` 只在 `rank < k` 时写；e==0 / k>E_MAX 时它是残渣。
            if (ex < 0 || ex >= e) {
                if (atomicAdd(&g_front_bad, 1u) < 8u) {
                    printf("[moe-front] s_idx 越界 i=%d ex=%d (e=%d k=%d)\n", i, ex, e, k);
                }
                continue;
            }
            int rk = 0;
            for (int j = 0; j < i; ++j) {
                if (s_idx[j] == ex) ++rk;
            }
            const int pos = (int)off[ex] + rk;
            // **pos 域门**：唯一合法域是 [0, k)（off[e] == k 是设计不变量）。
            if (pos < 0 || pos >= k) {
                if (atomicAdd(&g_front_bad, 1u) < 8u) {
                    printf("[moe-front] pos 越界 i=%d pos=%d (e=%d k=%d off_ex=%d rk=%d)\n",
                           i, pos, e, k, (int)off[ex], rk);
                }
                continue;
            }
            dt[pos] = (float)(i / k);        // t = 1 ⇒ 0（写成 i/k 表达"token 号"）
            dw[pos] = s_val[i] / ssum;
            dp[i] = (float)pos;
        }
    }
}
