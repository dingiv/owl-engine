// ============================================================================
// owl 语义算子族 —— **Paged Experts**（2026-12-05）
//
// 目标：routed expert 权重常驻 **pinned host**（UVA），显存只留每层 K 个槽；
// 每步按路由在**设备上**做 LRU 落户 + H2D 搬页，再跑既有 grouped FP8 GEMM。
//
// 参考：sglang `paged_experts`（K 槽表 / waves / captured decode 的设备端
// LRU + page-in）与 Strata 的 VRAM resident tier（slot + residency table）。
//
// ## 七个核
//
// 1. `owl_moe_paged_plan_f32`   设备端落户：命中保留、未命中占空闲槽（LRU）、
//                              被驱逐者清表；多波时按 (resident 先, 槽号, id)
//                              稳定排序后 rank/K 分波。**单 block 串行落户**
//                              （确定性;E·K ≤ 1024² 的扫描在 µs 级）。
// 2. `owl_moe_paged_copy`       host → 槽：6 段（gate/up/down × 权重/scale），
//                              单波按 plan[] 的 miss 表，多波按 waves/step_slot。
// 3. `owl_moe_paged_slot_ids`   每波把 entry 的 expert 映成槽号；非本波 → K
//                              （offsets 只统计 < E 的 id ⇒ 自然跳过）。
// 4. `owl_moe_paged_clear_f32`  disp 缓冲清零（dispatch 只写命中位置）。
// 5. `owl_moe_paged_gather_f16` 只 gather 命中 entry（weight != 0）。
// 6. `owl_moe_paged_unpermute_f16` 每波把 dispatch 序输出按 entry 原序写回
//                              merged（只写本波命中 entry）。
// 7. `owl_moe_paged_combine_f16` entry 原序一次 top-k 求和（加法序与全驻留
//                              版 `owl_moe_combine_f16` 相同 ⇒ 逐位一致）。
//
// ## 不变量
//
// - 槽表是唯一事实：`res_slot[e] ∈ [0,K) ∪ {0xFFFFFFFF}`；
// - 一个 entry 只属于一个波；merged 的每个 entry 恰好被写一次；
// - 全部核无 host 工作、无动态 grid ⇒ 可入图；
// - 排序/求和顺序全部由数据下标决定，不依赖线程调度。
// ============================================================================

#include <cuda_fp16.h>
#include <cstdint>

#define OWL_PAGED_MAX_E 1024
#define OWL_PAGED_MAX_K 1024
/// copy 核的行内分段数（grid.x = E × SPLIT；见核内注释）
#define OWL_PAGED_COPY_SPLIT 16

// ── ① 设备端落户（单 block；thread 0 串行写状态，计数走 shared 原子）──────
//
// 单波（need ≤ K）：命中保留原槽并刷新 lastuse；未命中按 LRU 占未用槽。
// 多波（need > K）：resident 优先 + 槽号升序 + 非驻留 id 升序，rank/K 分波；
// 每个 expert 都搬（槽被前一波覆盖），步末槽表 = 最后一波。
// P0 诊断（2026-12-07）：把「miss 专家的行数分布」写死 4 个阈值（8/16/26/64）。
//
// 为什么要它：CPU 腿（miss 专家交 host 算）的盈亏平衡 = 26 行（搬页 195µs vs
// 7.5µs/行），而 miss 集是**最冷的那几个专家** —— 它们的行数分布必须实测，
// 不能用全体均值（上一轮就是这么判错的）。阈值写死是刻意的：这是**测量**，
// 不是策略；真正的策略件（`[store.moe] cpu_rows_max`）在 P1 才落。
// 布局：stat[0]=n_miss, [1]=rows_miss, 之后每个阈值 2 个字 (n, rows)；
//      **stat[16 + x] = 专家 x 的路由行数累积**（跨步只增不清，放置档的数据源）。
__device__ __forceinline__ void owl_paged_stat_write(
    const unsigned* cnt, const unsigned* page, unsigned* stat, const int e) {
    const int th[4] = {8, 16, 26, 64};
    unsigned nm = 0u, rm = 0u;
    unsigned n_le[4] = {0u, 0u, 0u, 0u}, r_le[4] = {0u, 0u, 0u, 0u};
    for (int x = 0; x < e; ++x) {
        // **路由热度直方图**（2026-12-07；跨步累积在 stat[16..16+E)）：
        // `cnt[x]` = 本步专家 x 的行数（x 未被路由则为 0），**驻留命中也算**
        // —— 放置档要的是"谁被路由得多"，与是否搬页无关。
        if (cnt[x] != 0u) stat[16 + x] += cnt[x];
        if (page[x] == 0u) continue;
        const unsigned rows = cnt[x];
        ++nm;
        rm += rows;
        for (int i = 0; i < 4; ++i) {
            if ((int)rows <= th[i]) {
                ++n_le[i];
                r_le[i] += rows;
            }
        }
    }
    stat[0] = nm;
    stat[1] = rm;
    for (int i = 0; i < 4; ++i) {
        stat[2 + 2 * i] = n_le[i];
        stat[3 + 2 * i] = r_le[i];
    }
}

// ── 换页事件环（2026-12-11 审计）──────────────────────────────────────────
//
// `miss` 只回答"换了几次"，答不了"顶掉的该不该顶"。事件环把每次驱逐的
// (in, out, out 的 lastuse) 落到 host-mapped `stat` 块尾部，host 侧审计账
// （`owl_store::moe_audit`）再拿它和热度直方图对账。
//
// 布局（u32；`base = 16 + E`，见 `owl_paged_stat_write` 的热度直方图）：
//   stat[base + 0] = **累计换页事件条数**（单调；环写游标 = 条数 % 容量）
//   stat[base + 1] = 环容量（**host 声明**；0 = 不记 —— 测试夹具即 0）
//   stat[base + 2] = 记录步长（**host 声明**，必须 ≥ 5）
//   stat[base + 3 + i*stride + {0..4}] = (step, in, out, out_lastuse, kind)
//                         kind: 0 = 空闲槽改嫁（旧主本步未被路由），
//                               1 = 单波 LRU 选受害槽，2 = 多波覆盖受害槽。
//
// 为什么步长/容量由 host 给：两侧各写一份常量迟早不配对（越界写穿别的块）。
// 这里只认 host 声明的布局，容量 0 就整段跳过。
// 只有 thread 0 写（落户本身串行）⇒ 无原子；**稳态全命中不写**（不进快路）。
__device__ __forceinline__ void owl_paged_evict_write(
    unsigned* stat, const int e, const unsigned step, const int x_in,
    const unsigned x_out, const unsigned out_lastuse, const unsigned kind) {
    unsigned* base = stat + 16 + e;
    const unsigned cap = base[1];
    if (cap == 0u) return;
    const unsigned stride = base[2];
    const unsigned cur = base[0];
    unsigned* r = base + 3 + (unsigned long long)(cur % cap) * stride;
    r[0] = step;
    r[1] = (unsigned)x_in;
    r[2] = x_out;
    r[3] = out_lastuse;
    r[4] = kind;
    // 游标最后写：host 侧以"条数"为准，半写记录不会被当成有效（下一次写才覆盖）。
    base[0] = cur + 1u;
}

extern "C" __global__ void owl_moe_paged_plan_f32(
    const float* __restrict__ ids,        // [n] 路由 id（平面 [T·K]）
    unsigned* __restrict__ res_slot,      // [E]  resident: 槽号或 0xFFFFFFFF
    unsigned* __restrict__ res_expert,    // [K]  槽 → expert（驱逐反查）
    unsigned* __restrict__ lastuse,       // [K]  LRU 时间戳
    unsigned* __restrict__ step,          // [1]  层内步号
    unsigned* __restrict__ waves,         // [E]  -1 = 未路由，否则波号
    unsigned* __restrict__ step_slot,     // [E]  本步 expert → 槽（跨波有效）
    unsigned* __restrict__ plan,          // [2K] 单波 miss：(expert, slot)
    unsigned* __restrict__ plan_count,    // [1]
    unsigned* __restrict__ hits,          // [E] 路由命中计数（LFU）
    unsigned* __restrict__ page,          // [E] 本步需搬页（1）/ 驻留命中（0）
    unsigned* __restrict__ stat,          // [16 + E] P0 诊断 + 热度直方图（见下）
    const int n, const int e, const int k, const int policy) {
    __shared__ unsigned cnt[OWL_PAGED_MAX_E];
    __shared__ int order[OWL_PAGED_MAX_E];
    __shared__ int miss[OWL_PAGED_MAX_K];
    __shared__ unsigned char used[OWL_PAGED_MAX_K];
    // 多波驻留感知（刀 B 第二步）的临时表：全部 ≤ K/E
    __shared__ int free_slots[OWL_PAGED_MAX_K];
    __shared__ int nnew_list[OWL_PAGED_MAX_E];
    __shared__ int pend[OWL_PAGED_MAX_E];
    __shared__ unsigned char evicted[OWL_PAGED_MAX_K];
    /// **整步口径**的"会被覆盖"标记（`evicted` 每波重置，这个不重置 ——
    /// wave 0 的 victim/rest 切分要的是"本步任何时刻会被覆盖"的槽）。
    __shared__ unsigned char overwritten[OWL_PAGED_MAX_K];

    const int tid = (int)threadIdx.x;
    for (int i = tid; i < e; i += (int)blockDim.x) cnt[i] = 0u;
    __syncthreads();
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int x = (int)ids[i];
        if (x >= 0 && x < e) atomicAdd(&cnt[x], 1u);
    }
    __syncthreads();

    // **无 miss 快速路**（2026-12-13）：decode 绝大多数步所有 routed expert
    // 都在槽里。旧路径仍由 thread 0 串行扫 E/K、清三张表、走 LRU 分支，
    // 每层 ~48 µs；这里用全 block 并行确认"全命中"，然后并行刷新
    // waves/step_slot/page/lastuse，直接返回。只有真的 miss 才落回串行落户。
    __shared__ int s_all_hit;
    __shared__ unsigned s_ns;
    if (tid == 0) s_all_hit = 1;
    __syncthreads();
    int bad = 0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        const int x = (int)ids[i];
        const int s = (x >= 0 && x < e) ? (int)res_slot[x] : -1;
        if (!(s >= 0 && s < k && (int)res_expert[s] == x)) bad = 1;
    }
    if (bad) atomicExch(&s_all_hit, 0);
    __syncthreads();
    const bool lfu_decode = (policy == 1 && n <= 8);
    if (s_all_hit && (policy == 0 || policy == 2 || policy == 3 || lfu_decode)) {
        if (tid == 0) {
            const unsigned ns = step[0] + 1u;
            step[0] = ns;
            s_ns = ns;
            plan_count[0] = 0;
            stat[0] = 0u;
            stat[1] = 0u;
            for (int i = 0; i < 4; ++i) {
                stat[2 + 2 * i] = 0u;
                stat[3 + 2 * i] = 0u;
            }
        }
        __syncthreads();
        // LFU 的全命中层也走这里：频率账按 x 并行更新（老化+本步计数同线程，
        // 不需要中间屏障）。否则全命中层仍由 thread 0 串行扫 E，plan 会从
        // 4µs 抬到 ~39µs —— 这正是 LFU 之前“命中率变好、总时间反而慢”的主因。
        if (lfu_decode) {
            for (int x = tid; x < e; x += (int)blockDim.x) {
                unsigned h = hits[x];
                if ((s_ns & 1023u) == 0u) h >>= 1;
                if (cnt[x] != 0u) {
                    h += cnt[x];
                    if (h > 0xFFFFu) h = 0xFFFFu;
                }
                hits[x] = h;
            }
        }
        for (int i = tid; i < n; i += (int)blockDim.x) {
            const int x = (int)ids[i];
            const int s = (int)res_slot[x];
            waves[x] = 0u;
            step_slot[x] = (unsigned)s;
            page[x] = 0u;
            lastuse[s] = s_ns;
        }
        for (int x = tid; x < e; x += (int)blockDim.x) {
            if (cnt[x] != 0u) stat[16 + x] += cnt[x];
        }
        return;
    }

    if (tid != 0) return;

    // 需要的 expert（升序；确定性）
    int need_n = 0;
    for (int x = 0; x < e; ++x)
        if (cnt[x] > 0) order[need_n++] = x;

    const unsigned ns = step[0] + 1u;
    step[0] = ns;

    // ── 命中计数（LFU）：每 1024 步整体减半（老化），再加本步命中 ──
    // **LFU 只记 decode**（n<=8）：prefill 会把 256 个 expert 全部路由一遍，
    // 旧的 hits 被抬平，LFU 到 decode 时保留的是 prefill 的“热”，实测 miss
    // 翻倍。decode 步才累计频率，LFU 才有意义。
    if (policy == 1 && n <= 8) {
        if ((ns & 1023u) == 0u) {
            for (int x = 0; x < e; ++x) hits[x] >>= 1;
        }
        for (int x = 0; x < e; ++x) {
            if (cnt[x] != 0u) {
                const unsigned h = hits[x] + cnt[x];
                hits[x] = (h < 0xFFFFu) ? h : 0xFFFFu;
            }
        }
    }

    // 只清 [0,E)：`waves` 是 [E] 块；按 MAX_E 清会越界写穿后续块
    // （2026-12-05 实测：K=64 单波整模 logits 全 NaN，K=32/8 多波侥幸未中）。
    for (int i = 0; i < e; ++i) waves[i] = 0xFFFFFFFFu;
    for (int x = 0; x < e; ++x) {
        step_slot[x] = 0xFFFFFFFFu;
        page[x] = 0u;
    }

    // **静态 decode 热集**（policy=2，n<=8）：命中保槽；miss 只写 page=1，
    // 不选 victim、不落 plan。热集 = prefill 结束时的 resident 集。
    if ((policy == 2 || policy == 3) && n <= 8) {
        int nmiss = 0;
        for (int i = 0; i < need_n; ++i) {
            const int x = order[i];
            const int s = (int)res_slot[x];
            if (s >= 0 && s < k && ((int)res_expert[s] == x)) {
                waves[x] = 0u;
                step_slot[x] = (unsigned)s;
                lastuse[s] = ns;
            } else {
                res_slot[x] = 0xFFFFFFFFu;
                waves[x] = 0xFFFFFFFFu;
                step_slot[x] = 0xFFFFFFFFu;
                page[x] = 1u;
                ++nmiss;
            }
        }
        plan_count[0] = 0u;
        owl_paged_stat_write(cnt, page, stat, e);
        return;
    }

    if (need_n <= k) {
        // ── 单波：命中保留 + LRU 占位 ──
        for (int s = 0; s < k; ++s) used[s] = 0;
        int nmiss = 0;
        for (int i = 0; i < need_n; ++i) {
            const int x = order[i];
            const int s = (int)res_slot[x];
            // **双向一致才认命中**（2026-12-12）：多波档的空闲槽改嫁时若漏清旧
            // `res_slot`，下一轮单波会在这里把「槽里是别人的权重」当成命中。
            // 多波 ① 早已双向校验；单波这条也补上，状态脏时按 miss 重建。
            if (s >= 0 && s < k && ((int)res_expert[s] == x) && !used[s]) {
                used[s] = 1;
                waves[x] = 0u;
                step_slot[x] = (unsigned)s;
                lastuse[s] = ns;
            } else {
                res_slot[x] = 0xFFFFFFFFu;
                miss[nmiss++] = x;
            }
        }
        int c = 0;
        for (int i = 0; i < nmiss; ++i) {
            const int x = miss[i];
            // victim = 未被本步命中的槽：LRU（lastuse 最小）或
            // LFU（hits 最小，同 hits 再比 lastuse；同值取小槽号）。
            int v = -1;
            unsigned best_hits = 0xFFFFFFFFu;
            unsigned best_last = 0xFFFFFFFFu;
            for (int s = 0; s < k; ++s) {
                if (used[s]) continue;
                unsigned h = 0u;
                if (policy != 0) {
                    const int re = (int)res_expert[s];
                    if (re >= 0 && re < e) h = hits[re];
                }
                const bool better = (v < 0) || (h < best_hits) ||
                                    (h == best_hits && lastuse[s] < best_last);
                if (better) {
                    v = s;
                    best_hits = h;
                    best_last = lastuse[s];
                }
            }
            if (v < 0) {  // 结构性不可达（need ≤ K 且命中槽互不重复）
                waves[x] = 0xFFFFFFFFu;
                step_slot[x] = 0xFFFFFFFFu;
                continue;
            }
            used[v] = 1;
            page[x] = 1u;
            const unsigned old = res_expert[v];
            if (old != 0xFFFFFFFFu && (int)old < e) {
                res_slot[old] = 0xFFFFFFFFu;
                // 审计：单波 LRU 的受害槽（`best_last` = 被顶者最后一次被用到的步号）。
                owl_paged_evict_write(stat, e, ns, x, old, best_last, 1u);
            }
            res_expert[v] = (unsigned)x;
            res_slot[x] = (unsigned)v;
            step_slot[x] = (unsigned)v;
            waves[x] = 0u;
            lastuse[v] = ns;
            plan[2 * c] = (unsigned)x;
            plan[2 * c + 1] = (unsigned)v;
            ++c;
        }
        plan_count[0] = (unsigned)c;
        owl_paged_stat_write(cnt, page, stat, e);
        return;
    }

    // ── 多波：**驻留感知**（2026-12-06 刀 B 第二步）─────────────────────
    //
    // 旧形态（作废）：清空整张槽表 → resident 优先排序 → **每波把该波全部
    // expert 照搬**。后果：E=256/K=176 的 prefill 每层每 chunk 搬 256 个 expert
    // （17.3 GB/chunk），而真正缺的只有 E−K=80 个（3.2× 浪费；实测单卡
    // 610 tok/s 全部由它解释）。
    //
    // 新形态（三条不变量）：
    //   ① **驻留者保槽**：res_slot[x] 与 res_expert[res_slot[x]] 双向一致才认命中，
    //      page=0、waves=0（这一步**不搬**）；
    //   ② 新专家先占**空闲槽**（槽内 expert 本步未路由）⇒ 也要搬，进 wave 0；
    //   ③ 剩下的新专家按 (hits, lastuse) 选受害槽，排到 wave 1..（每波 ≤ K 个，
    //      槽号 i%K）——受害槽里的 expert 已在 wave 0 算完，覆盖安全。
    //
    // 稳态：E=256/K=176 且全路由时每步 = 176 命中 + 80 搬页（不是 256）。
    // `plan_count` 在多波档只作**诊断计数**（copy 走 `page` 标记，不看 plan 表）。
    {
        // ① 驻留者认领（清 used[] 前先把「槽内 expert 本步是否被路由」记下来：
        //    被路由但没认领成功 = 状态不一致，按新专家处理并清 res_slot）
        for (int s = 0; s < k; ++s) used[s] = 0;
        for (int i = 0; i < need_n; ++i) {
            const int x = order[i];
            const int s = (int)res_slot[x];
            const bool ok = (s >= 0) && (s < k) && ((int)res_expert[s] == x) && !used[s];
            if (ok) {
                used[s] = 1;
                waves[x] = 0u;
                step_slot[x] = (unsigned)s;
                page[x] = 0u;
                lastuse[s] = ns;
            } else {
                res_slot[x] = 0xFFFFFFFFu;
            }
        }

        // ② 空闲槽：未被驻留者占用 **且** 槽内 expert 本步未路由（可无条件覆盖）
        int nfree = 0;
        for (int s = 0; s < k; ++s) {
            if (used[s]) continue;
            const int re = (int)res_expert[s];
            const bool routed = (re >= 0) && (re < e) && (cnt[re] > 0);
            if (routed) continue;  // 结构性不可达（被路由的槽必被认领或已不一致）
            free_slots[nfree++] = s;
        }

        // ③ 新专家（need 升序，确定性）：先吃空闲槽（wave 0），其余排队
        int nnew = 0;
        for (int i = 0; i < need_n; ++i) {
            const int x = order[i];
            if ((int)res_slot[x] >= 0) continue;
            nnew_list[nnew++] = x;
        }
        int fi = 0;
        int npend = 0;
        int npaged = 0;
        for (int i = 0; i < nnew; ++i) {
            const int x = nnew_list[i];
            if (fi < nfree) {
                const int s = free_slots[fi++];
                // **空闲槽改嫁必须清旧主**（2026-12-12）：旧 expert 本步未路由，
                // 但它的 `res_slot` 仍指着 s；不清就会在下一步被单波误认命中
                // （实测：prefill 多波 → decode 前几 token 后突然换专家，输出分叉）。
                const unsigned old = res_expert[s];
                if (old != 0xFFFFFFFFu && (int)old < e && (int)old != x) {
                    res_slot[old] = 0xFFFFFFFFu;
                    // 审计：空闲槽改嫁（旧主本步未被路由 ⇒ 不是"顶掉热的"）。
                    owl_paged_evict_write(stat, e, ns, x, old, lastuse[s], 0u);
                }
                res_slot[x] = (unsigned)s;
                res_expert[s] = (unsigned)x;
                step_slot[x] = (unsigned)s;
                waves[x] = 0u;
                page[x] = 1u;
                used[s] = 1;
                lastuse[s] = ns;
                ++npaged;
            } else {
                pend[npend++] = x;
            }
        }

        // ④ 剩余新专家：wave 1..（槽号 i%K；受害槽按 (hits, lastuse) 从冷到热）
        //
        // wave ≥1 的槽会被**覆盖**，所以选槽 = 选"驱逐谁"：policy=0(LRU) 只看
        // lastuse，policy=1(LFU) 先比 hits。每条选择 O(K)，总共 O(pend·K)。
        for (int s = 0; s < k; ++s) {
            evicted[s] = 0;
            overwritten[s] = 0;
        }
        for (int i = 0; i < npend; ++i) {
            const int x = pend[i];
            // **每波重置"本波已征用"表**:一波 ≤ K 个 expert,下一波可以（而且必须）
            // 复用同一批槽 —— 那些槽的数据在本波 GEMM 之后就没用了。
            // （初版漏了这条 ⇒ 第 2 波及以后无槽可用、expert 直接不落户 ⇒ 零输出。）
            if ((i % k) == 0) {
                for (int s = 0; s < k; ++s) evicted[s] = 0;
            }
            int v = -1;
            unsigned best_hits = 0xFFFFFFFFu;
            unsigned best_last = 0xFFFFFFFFu;
            for (int s = 0; s < k; ++s) {
                if (evicted[s]) continue;  // 本步已被别的 pending 专家征用
                unsigned h = 0u;
                if (policy != 0) {
                    const int re = (int)res_expert[s];
                    if (re >= 0 && re < e) h = hits[re];
                }
                const bool better = (v < 0) || (h < best_hits) ||
                                    (h == best_hits && lastuse[s] < best_last);
                if (better) {
                    v = s;
                    best_hits = h;
                    best_last = lastuse[s];
                }
            }
            if (v < 0) {  // 结构性不可达（pend ≤ K）
                waves[x] = 0xFFFFFFFFu;
                step_slot[x] = 0xFFFFFFFFu;
                page[x] = 0u;
                continue;
            }
            evicted[v] = 1;
            overwritten[v] = 1;
            const unsigned old = res_expert[v];
            if (old != 0xFFFFFFFFu && (int)old < e) {
                res_slot[old] = 0xFFFFFFFFu;
                // 审计：多波覆盖（受害槽按 (hits, lastuse) 从冷到热选，`best_last` 是它的末次）。
                owl_paged_evict_write(stat, e, ns, x, old, best_last, 2u);
            }
            res_expert[v] = (unsigned)x;
            res_slot[x] = (unsigned)v;
            step_slot[x] = (unsigned)v;
            waves[x] = (unsigned)(1 + i / k);
            page[x] = 1u;
            lastuse[v] = ns;
            ++npaged;
        }
        // **安全槽清单**（刀 B 收尾；口径与单波档相反 —— 见下面注释）：
        // 多波档 `plan[]` 装**本步不会被覆盖的槽**，引擎过 `wave_split` 求补
        // ⇒ `hit_*` = **受害槽**（先算那批）、`miss_*` = 安全槽（可与 wave 1
        // 的搬页并行算）。为什么装补集：`wave_split` 的 dst 是 `hit_slots`，
        // 而受害槽要当"先算那段"的 `slot_map`（值透传 ⇒ 天然 split→GEMM 的序）。
        int nsafe = 0;
        for (int s = 0; s < k; ++s) {
            if (overwritten[s]) continue;
            plan[2 * nsafe] = 0xFFFFFFFFu;  // 求补只用 slot 位
            plan[2 * nsafe + 1] = (unsigned)s;
            ++nsafe;
        }
        plan_count[0] = (unsigned)nsafe;
        owl_paged_stat_write(cnt, page, stat, e);
    }
}

// ── ② host → 槽（6 段）──────────────────────────────────────────────────
//
// mode 0（单波）：按 plan[0..plan_count) 的 (expert, slot) 搬 miss。
// mode 1（多波）：搬本波全部 expert（waves[e] == wave）。
extern "C" __global__ void owl_moe_paged_copy(
    const unsigned* __restrict__ plan,
    const unsigned* __restrict__ plan_count,
    const unsigned* __restrict__ waves,
    const unsigned* __restrict__ step_slot,
    const unsigned* __restrict__ page,     // [E] 0 = 驻留命中（不搬）/ 1 = 需搬
    const __half* __restrict__ dep,        // 不解引用：本波的执行边（WAR/RAW 串行）
    const unsigned char* __restrict__ hg,   // gate   [E, rows·cols] F8
    const unsigned char* __restrict__ hu,   // up
    const unsigned char* __restrict__ hd,   // down
    const unsigned char* __restrict__ hgs,  // gate scale  [E, ...] F32
    const unsigned char* __restrict__ hus,
    const unsigned char* __restrict__ hds,
    unsigned char* __restrict__ dg,         // gate   [K, rows·cols] F8
    unsigned char* __restrict__ du,
    unsigned char* __restrict__ dd,
    unsigned char* __restrict__ dgs,
    unsigned char* __restrict__ dus,
    unsigned char* __restrict__ dds,
    const unsigned long long bg,
    const unsigned long long bu,
    const unsigned long long bd,
    const unsigned long long bgs,
    const unsigned long long bus,
    const unsigned long long bds,
    const int e, const int k, const int wave, const int mode) {
    // grid.x = E × SPLIT：x = expert 维，part = 行内第几段
    const int part = (int)blockIdx.x % OWL_PAGED_COPY_SPLIT;
    const int xstep = (int)(gridDim.x / OWL_PAGED_COPY_SPLIT);
    int x = (int)(blockIdx.x / OWL_PAGED_COPY_SPLIT);
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const unsigned long long stride = 16ull * (unsigned long long)nthreads;
    while (true) {
        int eidx;
        int slot;
        if (mode == 0) {
            const unsigned c = plan_count[0];
            if ((unsigned)x >= c) return;
            eidx = (int)plan[2 * x];
            slot = (int)plan[2 * x + 1];
        } else {
            eidx = x;
            if (eidx >= e) return;
            // 驻留感知：本波不搬/已驻留的 expert 跳过
            if ((int)waves[eidx] != wave || page[eidx] == 0u) {
                x += xstep;
                if (x >= e) return;
                continue;
            }
            slot = (int)step_slot[eidx];
        }
        if (eidx < 0 || slot < 0 || slot >= k) {
            if (mode != 0) return;
            x += xstep;
            continue;
        }

        const unsigned char* src;
        unsigned char* dst;
        unsigned long long bytes;
        switch (blockIdx.y) {
            case 0: src = hg;  dst = dg;  bytes = bg;  break;
            case 1: src = hu;  dst = du;  bytes = bu;  break;
            case 2: src = hd;  dst = dd;  bytes = bd;  break;
            case 3: src = hgs; dst = dgs; bytes = bgs; break;
            case 4: src = hus; dst = dus; bytes = bus; break;
            default: src = hds; dst = dds; bytes = bds; break;
        }
        if (bytes != 0) {
            src += (unsigned long long)eidx * bytes;
            dst += (unsigned long long)slot * bytes;
            unsigned long long chunk = (bytes + OWL_PAGED_COPY_SPLIT - 1) / OWL_PAGED_COPY_SPLIT;
            chunk = (chunk + 15ull) & ~15ull;
            const unsigned long long lo = (unsigned long long)part * chunk;
            const unsigned long long hi = (lo + chunk < bytes) ? (lo + chunk) : bytes;
            if (lo < hi) {
                unsigned long long off = lo + (unsigned long long)tid * 16ull;
                for (; off + 4ull * stride <= hi; off += 4ull * stride) {
                    const uint4 a = __ldg(reinterpret_cast<const uint4*>(src + off));
                    const uint4 b = __ldg(reinterpret_cast<const uint4*>(src + off + stride));
                    const uint4 c = __ldg(reinterpret_cast<const uint4*>(src + off + 2ull * stride));
                    const uint4 d = __ldg(reinterpret_cast<const uint4*>(src + off + 3ull * stride));
                    *reinterpret_cast<uint4*>(dst + off) = a;
                    *reinterpret_cast<uint4*>(dst + off + stride) = b;
                    *reinterpret_cast<uint4*>(dst + off + 2ull * stride) = c;
                    *reinterpret_cast<uint4*>(dst + off + 3ull * stride) = d;
                }
                for (; off + 16ull <= hi; off += stride) {
                    *reinterpret_cast<uint4*>(dst + off) = __ldg(reinterpret_cast<const uint4*>(src + off));
                }
                for (unsigned long long i = (hi / 16ull) * 16ull + (unsigned long long)tid; i < hi;
                     i += (unsigned long long)nthreads) {
                    dst[i] = src[i];
                }
            }
        }
        if (mode != 0) return;
        x += xstep;
    }

}

// ── ③ 每波 entry → 槽号 ─────────────────────────────────────────────────
__device__ __forceinline__ void owl_paged_slot_ids_body(
    const float* __restrict__ ids,        // [n]
    const float* __restrict__ weights,    // [n]
    const unsigned* __restrict__ waves,   // [E]
    const unsigned* __restrict__ step_slot,  // [E]
    const unsigned* __restrict__ plan_count, // 不解引用：plan → slot_ids 的边
    const unsigned char* __restrict__ dep,   // 不解引用：copy → slot_ids 的边
    float* __restrict__ out_ids,          // [n]（非本波 = K）
    float* __restrict__ out_w,            // [n]（非本波 = 0）
    float* __restrict__ off,              // [K+1]（仅 single：本波每槽计数前缀和）
    const int n, const int e, const int k, const int wave, const int single) {
    __shared__ unsigned cnt[OWL_PAGED_MAX_K];
    const int tid = (int)threadIdx.x;
    if (single) {
        // 单波：一个 block 收口 slot_ids + offsets（n ≤ K ≤ 1024）。
        for (int s = tid; s < k; s += (int)blockDim.x) cnt[s] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += (int)blockDim.x) {
            const int x = (int)ids[i];
            const bool ok = (x >= 0) && (x < e) && ((int)waves[x] == wave);
            // **槽号上界门（2026-12-16 定谳）**：`step_slot` 用 `slots`（= e）当
            // "本步未派槽"哨兵。旧实现只判 waves 命中就透传 ⇒ 哨兵 e 既不被
            // dispatch 计数、也不写铺平表 ⇒ 表里留**未初始化洞**；t>1 档消费方
            // 把洞里残渣当权重/行号 ⇒ NaN 进残差流 / 越界读。
            // 修：非法槽号压到**专家 0 + 权重 0**，保证 `off[e] == n` 满覆盖。
            const bool slot_ok = ok && (int)step_slot[x] < e;
            const int s = slot_ok ? (int)step_slot[x] : 0;
            out_ids[i] = (float)s;
            out_w[i] = slot_ok ? weights[i] : 0.0f;
            if (slot_ok && s >= 0 && s < k) atomicAdd(&cnt[s], 1u);
            // FIXME(单波计数口径)：`cnt` 只数 `slot_ok`，但上面把 skip 条目压成了
            // **槽 0** ⇒ `dispatch` 会把它们写进槽 0 的 bucket（`off[1]-off[0]` 只
            // 数了 slot_ok 个）⇒ 越界到槽 1 的区间、可能改写别人的 `disp` 权重。
            // 今天不可达（`plan` 的单波分支总会给路由到的 expert 派槽），故保持
            // 2026-12-16 的崩溃修复原样；真要接线时把 skip 条目也计入 `cnt[0]`。
        }
        __syncthreads();
        if (tid == 0) {
            unsigned acc = 0u;
            for (int s = 0; s < k; ++s) {
                off[s] = (float)acc;
                acc += cnt[s];
            }
            off[k] = (float)acc;
        }
        return;
    }
    for (int i = (int)blockIdx.x * (int)blockDim.x + (int)tid; i < n;
         i += (int)blockDim.x * (int)gridDim.x) {
        const int x = (int)ids[i];
        const bool ok = (x >= 0) && (x < e) && ((int)waves[x] == wave);
        // **非本波/非法槽 ⇒ 写哨兵 `k`（2026-12-08 定谳）**。
        //
        // 这里必须写 `k`（= `slots`），**不能**写 0：多波档的覆盖不变量是
        // 「`merged` 的每个 entry **恰好**被本波写一次」，而 `unpermute` 的守卫
        // 是 `ids_r[ent] >= k` ⇒ 写 0 会让**每个波**都把**全部** entry 当命中：
        //   · `offsets` 把它们计进槽 0 的 bucket（`off` 涨到 n）；
        //   · `dispatch` 给它们真 pos（权重 0）；
        //   · `unpermute` 于是写 `merged[ent]`（不是本波的 entry 也写！）
        // ⇒ 后一个波用槽 0 的专家输出**覆盖掉前一波已经写对的 entry**。
        // 实测（E=8/K=4/T=3/entries=6，`probe_multi_wave_merged_coverage`）：
        // 两波各报 `hits=6`，token 0 的 0.6·e0+0.4·e1 被抹成 1.0·e4。
        // 写哨兵后 `offsets/dispatch/gather` 自然跳过（id 必须 `< slots`），
        // 本波不碰的 `disp` 位置也没人读（`combine_entries` 只读 `merged`）。
        const bool in_wave = ok && (int)step_slot[x] < k;
        out_ids[i] = in_wave ? (float)(int)step_slot[x] : (float)k;
        out_w[i] = in_wave ? weights[i] : 0.0f;
    }
}

// 同一份 body，两个入口名：dep 槽的声明 dtype 不同（FP8 e4m3 vs AWQ u8），
// 执行边只取指针、不解引用 ⇒ 算术/布局完全一致。
extern "C" __global__ void owl_moe_paged_slot_ids_f32(
    const float* __restrict__ ids, const float* __restrict__ weights,
    const unsigned* __restrict__ waves, const unsigned* __restrict__ step_slot,
    const unsigned* __restrict__ plan_count, const unsigned char* __restrict__ dep,
    float* __restrict__ out_ids, float* __restrict__ out_w, float* __restrict__ off,
    const int n, const int e, const int k, const int wave, const int single) {
    owl_paged_slot_ids_body(ids, weights, waves, step_slot, plan_count, dep, out_ids,
                            out_w, off, n, e, k, wave, single);
}

extern "C" __global__ void owl_moe_paged_slot_ids_f32_awq(
    const float* __restrict__ ids, const float* __restrict__ weights,
    const unsigned* __restrict__ waves, const unsigned* __restrict__ step_slot,
    const unsigned* __restrict__ plan_count, const unsigned char* __restrict__ dep,
    float* __restrict__ out_ids, float* __restrict__ out_w, float* __restrict__ off,
    const int n, const int e, const int k, const int wave, const int single) {
    owl_paged_slot_ids_body(ids, weights, waves, step_slot, plan_count, dep, out_ids,
                            out_w, off, n, e, k, wave, single);
}

// ── ③d CPU/GUP 拆分决策（P0：只统计；2026-12-07）────────────────────
//
// 为什么需要它：CPU 腿的盈亏平衡由**每专家行数**决定（搬页 195 µs/专家 vs CPU
// 7.5 µs/行 ⇒ 26 行），而 miss 集是"最冷的 20 个专家"——它们的行数分布必须实测，
// 不能用全体 256 个专家的均值（上一轮就是错在这里）。
//
// 本核只做**纯函数式**的划分与计数，不改任何状态：
//   cpu_flag[x] = (page[x]!=0 && rows_x ≤ rows_max) ? 1 : 0
//   stat[]      = { n_miss, rows_miss, n_cpu, rows_cpu }
// 后续（P1）再由 slot_ids 掩掉 cpu_flag 的 entry、由 host 侧算这些专家。
extern "C" __global__ void owl_moe_paged_cpu_split(
    const unsigned* __restrict__ page,     // [E] 1 = 本步需搬页（miss）
    const float* __restrict__ off,         // [E+1] 按**专家**的 dispatch 行前缀和
    unsigned* __restrict__ stat,           // [4] n_miss | rows_miss | n_cpu | rows_cpu
    const int e, const int rows_max) {
    if (threadIdx.x != 0) return;
    unsigned n_miss = 0u, rows_miss = 0u, n_cpu = 0u, rows_cpu = 0u;
    for (int x = 0; x < e; ++x) {
        const int lo = (int)off[x];
        const int hi = (int)off[x + 1];
        const int rows = (hi > lo) ? (hi - lo) : 0;
        if (page[x] == 0u) continue;
        ++n_miss;
        rows_miss += (unsigned)rows;
        if (rows <= rows_max) {
            ++n_cpu;
            rows_cpu += (unsigned)rows;
        }
    }
    stat[0] = n_miss;
    stat[1] = rows_miss;
    stat[2] = n_cpu;
    stat[3] = rows_cpu;
}

// ── ④ 只 gather 命中位置（dispatch 把命中压实到 [0, n_hits)）─────────
extern "C" __global__ void owl_moe_paged_gather_f16(
    const __half* __restrict__ x,          // [T, H]
    const float* __restrict__ token_ids,   // [n]（dispatch 序）
    const float* __restrict__ off,         // [K+1]；off[K] = 命中位置数
    __half* __restrict__ xe,               // [n, H]
    const int n, const int h, const int k) {
    const int nh = (int)off[k];
    if (nh <= 0 || nh > n) return;
    const int tid = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    const int nth = (int)blockDim.x * (int)gridDim.x;
    // **16B 向量化**：H % 8 == 0 且两端 16B 对齐时，一行 = H/8 个 uint4。
    // gather 是纯拷贝（L2 命中为主），标量版实测 148 GB/s；向量版到链路/缓存上限。
    if ((h & 7) == 0 &&
        (((uintptr_t)x | (uintptr_t)xe | (uintptr_t)h) & 15u) == 0u) {
        const int h8 = h >> 3;
        const long long total = (long long)nh * (long long)h8;
        for (long long i = tid; i < total; i += nth) {
            const int pos = (int)(i / h8);
            const int j = (int)(i - (long long)pos * h8);
            const float4* src = reinterpret_cast<const float4*>(
                x + (size_t)(int)token_ids[pos] * (size_t)h) + j;
            float4* dst = reinterpret_cast<float4*>(xe) + i;
            *dst = *src;
        }
        return;
    }
    const long long total = (long long)nh * (long long)h;
    for (long long i = tid; i < total; i += nth) {
        const int pos = (int)(i / h);
        const int d = (int)(i - (long long)pos * h);
        xe[i] = x[(size_t)(int)token_ids[pos] * (size_t)h + (size_t)d];
    }
}

// ── ⑥ dispatch 序 → entry 原序（只写本波命中）──────────────────────────
extern "C" __global__ void owl_moe_paged_unpermute_f16(
    const __half* __restrict__ ye,       // [n, H] dispatch 序
    const float* __restrict__ disp,      // [3n]
    const float* __restrict__ ids_r,     // [n]（< K = 本波命中）
    __half* __restrict__ merged,         // [n, H] entry 原序
    const int n, const int h, const int k) {
    const long long total = (long long)n * (long long)h;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)blockDim.x * gridDim.x) {
        const int ent = (int)(i / h);
        if ((int)ids_r[ent] >= k) continue;
        const int pos = (int)disp[2 * n + ent];
        const int d = (int)(i - (long long)ent * h);
        merged[i] = ye[(size_t)pos * (size_t)h + (size_t)d];
    }
}

// ── ⑦ entry 原序 top-k 求和（与 owl_moe_combine_f16 同加法序）───────────
extern "C" __global__ void owl_moe_paged_combine_f16(
    const __half* __restrict__ merged,   // [T·K, H]
    const float* __restrict__ weights,   // [T·K]
    __half* __restrict__ y,              // [T, H]
    const int t, const int k, const int h) {
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    for (int c = (int)(blockIdx.y * blockDim.x) + tid; c < h; c += (int)blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int ent = row * k + j;
            const float w = weights[ent];
            // CPU-miss entry（weight=0）不参与 GPU combine；它的 merged/pos
            // 本来就没有被 dispatch 写过，跳过也避免 0 * uninit = NaN。
            if (w == 0.0f) continue;
            acc += w * __half2float(merged[(size_t)ent * (size_t)h + (size_t)c]);
        }
        y[(size_t)row * (size_t)h + (size_t)c] = __float2half(acc);
    }
}

// ── ⑦b CPU-miss 掩码版 slot-order combine ─────────────────────────────
//
// 单波 paged 档用的是 slot-order `owl_moe_combine_f16`：它先读
// `disp[2n + row*k + j]` 再读权重。CPU entry 的 id 被置 -1 后 dispatch
// 不会给它的 pos 赋值，旧 combine 会读未初始化 pos → NaN（实测 "!!!!"）。
// 本核先看 route weight：0 直接跳过，不读 pos；只有 GPU hit entry 才走
// 原 slot-order 累加。加法序与 `owl_moe_combine_f16` 相同。
extern "C" __global__ void owl_moe_combine_masked_f16(
    const __half* __restrict__ ye,        // [n, H] dispatch 序
    const float* __restrict__ disp,       // [3n]
    const float* __restrict__ route_w,    // [n] entry 原序；CPU entry = 0
    __half* __restrict__ y,               // [T, H]
    const int t, const int k, const int h) {
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int n = t * k;
    const int tid = (int)threadIdx.x;
    for (int c = (int)(blockIdx.y * blockDim.x) + tid; c < h; c += (int)blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int ent = row * k + j;
            if (route_w[ent] == 0.0f) continue;
            const int pos = (int)disp[2 * n + ent];
            const float w = disp[n + pos];
            acc += w * __half2float(ye[(size_t)pos * h + c]);
        }
        y[(size_t)row * h + c] = __float2half(acc);
    }
}

// ── ⑧ AWQ-INT4 的 9 段搬页（gate/up/down × 权重/scale/zp）───────────────
//
// 语义与 `owl_moe_paged_copy` 逐字相同（plan/waves/step_slot 的选择、行内
// SPLIT 四段、16B 尾路径），只是段数 6 → 9。**不复用六段核**：段数不同
// 就是不同签名；把 6 段硬塞成 9 段会在 scale/zp 上静默错位。
extern "C" __global__ void owl_moe_paged_copy_awq(
    const unsigned* __restrict__ plan,
    const unsigned* __restrict__ plan_count,
    const unsigned* __restrict__ waves,
    const unsigned* __restrict__ step_slot,
    const unsigned* __restrict__ page,     // [E] 0 = 驻留命中（不搬）/ 1 = 需搬
    const __half* __restrict__ dep,        // 不解引用：执行边
    const unsigned char* __restrict__ hg,   // gate   [E, rows·cols/2] nibble
    const unsigned char* __restrict__ hu,
    const unsigned char* __restrict__ hd,
    const unsigned char* __restrict__ hgs,  // gate scale [E, rows·cols/32] BF16
    const unsigned char* __restrict__ hus,
    const unsigned char* __restrict__ hds,
    const unsigned char* __restrict__ hgz,  // gate zp [E, ceil(rows/8)·cols/32] U32
    const unsigned char* __restrict__ huz,
    const unsigned char* __restrict__ hdz,
    unsigned char* __restrict__ dg,
    unsigned char* __restrict__ du,
    unsigned char* __restrict__ dd,
    unsigned char* __restrict__ dgs,
    unsigned char* __restrict__ dus,
    unsigned char* __restrict__ dds,
    unsigned char* __restrict__ dgz,
    unsigned char* __restrict__ duz,
    unsigned char* __restrict__ ddz,
    const unsigned long long bg,
    const unsigned long long bu,
    const unsigned long long bd,
    const unsigned long long bgs,
    const unsigned long long bus,
    const unsigned long long bds,
    const unsigned long long bgz,
    const unsigned long long buz,
    const unsigned long long bdz,
    const int e, const int k, const int wave, const int mode) {
    const int part = (int)blockIdx.x % OWL_PAGED_COPY_SPLIT;
    const int xstep = (int)(gridDim.x / OWL_PAGED_COPY_SPLIT);
    int x = (int)(blockIdx.x / OWL_PAGED_COPY_SPLIT);
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const unsigned long long stride = 16ull * (unsigned long long)nthreads;
    while (true) {
        int eidx;
        int slot;
        if (mode == 0) {
            const unsigned c = plan_count[0];
            if ((unsigned)x >= c) return;
            eidx = (int)plan[2 * x];
            slot = (int)plan[2 * x + 1];
        } else {
            eidx = x;
            if (eidx >= e) return;
            if ((int)waves[eidx] != wave || page[eidx] == 0u) {
                x += xstep;
                if (x >= e) return;
                continue;
            }
            slot = (int)step_slot[eidx];
        }
        if (eidx < 0 || slot < 0 || slot >= k) {
            if (mode != 0) return;
            x += xstep;
            continue;
        }

        const unsigned char* src;
        unsigned char* dst;
        unsigned long long bytes;
        switch (blockIdx.y) {
            case 0: src = hg;  dst = dg;  bytes = bg;  break;
            case 1: src = hu;  dst = du;  bytes = bu;  break;
            case 2: src = hd;  dst = dd;  bytes = bd;  break;
            case 3: src = hgs; dst = dgs; bytes = bgs; break;
            case 4: src = hus; dst = dus; bytes = bus; break;
            case 5: src = hds; dst = dds; bytes = bds; break;
            case 6: src = hgz; dst = dgz; bytes = bgz; break;
            case 7: src = huz; dst = duz; bytes = buz; break;
            default: src = hdz; dst = ddz; bytes = bdz; break;
        }
        if (bytes != 0) {
            src += (unsigned long long)eidx * bytes;
            dst += (unsigned long long)slot * bytes;
            unsigned long long chunk = (bytes + OWL_PAGED_COPY_SPLIT - 1) / OWL_PAGED_COPY_SPLIT;
            chunk = (chunk + 15ull) & ~15ull;
            const unsigned long long lo = (unsigned long long)part * chunk;
            const unsigned long long hi = (lo + chunk < bytes) ? (lo + chunk) : bytes;
            if (lo < hi) {
                unsigned long long off = lo + (unsigned long long)tid * 16ull;
                // P1: 8 in-flight 16B host reads per thread.  With SPLIT=16 the
                // per-CTA chunk is 8*stride, so this loop covers it in one pass;
                // the old 4-load loop left only half the chunk in flight.
                for (; off + 8ull * stride <= hi; off += 8ull * stride) {
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(src + off));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(src + off + stride));
                    const uint4 a2 = __ldg(reinterpret_cast<const uint4*>(src + off + 2ull * stride));
                    const uint4 a3 = __ldg(reinterpret_cast<const uint4*>(src + off + 3ull * stride));
                    const uint4 a4 = __ldg(reinterpret_cast<const uint4*>(src + off + 4ull * stride));
                    const uint4 a5 = __ldg(reinterpret_cast<const uint4*>(src + off + 5ull * stride));
                    const uint4 a6 = __ldg(reinterpret_cast<const uint4*>(src + off + 6ull * stride));
                    const uint4 a7 = __ldg(reinterpret_cast<const uint4*>(src + off + 7ull * stride));
                    *reinterpret_cast<uint4*>(dst + off) = a0;
                    *reinterpret_cast<uint4*>(dst + off + stride) = a1;
                    *reinterpret_cast<uint4*>(dst + off + 2ull * stride) = a2;
                    *reinterpret_cast<uint4*>(dst + off + 3ull * stride) = a3;
                    *reinterpret_cast<uint4*>(dst + off + 4ull * stride) = a4;
                    *reinterpret_cast<uint4*>(dst + off + 5ull * stride) = a5;
                    *reinterpret_cast<uint4*>(dst + off + 6ull * stride) = a6;
                    *reinterpret_cast<uint4*>(dst + off + 7ull * stride) = a7;
                }
                for (; off + 16ull <= hi; off += stride) {
                    *reinterpret_cast<uint4*>(dst + off) = __ldg(reinterpret_cast<const uint4*>(src + off));
                }
                for (unsigned long long i = (hi / 16ull) * 16ull + (unsigned long long)tid; i < hi;
                     i += (unsigned long long)nthreads) {
                    dst[i] = src[i];
                }
            }
        }
        if (mode != 0) return;
        x += xstep;
    }

}

// ── ⑨ AWQ 九段 **ring 复制**（2026-12-12 第二刀）────────────────────────
//
// 与 `owl_moe_paged_copy_awq` 同九段/同分段/同 16B 路径；差别只在**源**：
// 源是 host 的 `experts[batch*R + slot]`，目标是 ring 的第 `slot` 行。
// 不读 plan/waves/state —— 供 prefill 的 ring 批处理用（copy(batch+1)
// 与 GEMM(batch) 在两条流上重叠）。
extern "C" __global__ void owl_moe_paged_copy_awq_ring(
    const unsigned* __restrict__ experts,   // [P] host expert ids
    const __half* __restrict__ dep,         // 不解引用：执行边（流路由）
    const unsigned char* __restrict__ hg,
    const unsigned char* __restrict__ hu,
    const unsigned char* __restrict__ hd,
    const unsigned char* __restrict__ hgs,
    const unsigned char* __restrict__ hus,
    const unsigned char* __restrict__ hds,
    const unsigned char* __restrict__ hgz,
    const unsigned char* __restrict__ huz,
    const unsigned char* __restrict__ hdz,
    unsigned char* __restrict__ dg,
    unsigned char* __restrict__ du,
    unsigned char* __restrict__ dd,
    unsigned char* __restrict__ dgs,
    unsigned char* __restrict__ dus,
    unsigned char* __restrict__ dds,
    unsigned char* __restrict__ dgz,
    unsigned char* __restrict__ duz,
    unsigned char* __restrict__ ddz,
    const unsigned long long bg,
    const unsigned long long bu,
    const unsigned long long bd,
    const unsigned long long bgs,
    const unsigned long long bus,
    const unsigned long long bds,
    const unsigned long long bgz,
    const unsigned long long buz,
    const unsigned long long bdz,
    const int e, const int batch, const int count, const int r, const int ring_off) {
    const int local = (int)blockIdx.x / OWL_PAGED_COPY_SPLIT;
    const int part = (int)blockIdx.x % OWL_PAGED_COPY_SPLIT;
    if (local >= count) return;
    const int ex = (int)experts[(size_t)batch * (size_t)count + (size_t)local];
    const int slot = ring_off + local;
    if (ex < 0 || ex >= e) return;

    const unsigned char* src;
    unsigned char* dst;
    unsigned long long bytes;
    switch (blockIdx.y) {
        case 0: src = hg;  dst = dg;  bytes = bg;  break;
        case 1: src = hu;  dst = du;  bytes = bu;  break;
        case 2: src = hd;  dst = dd;  bytes = bd;  break;
        case 3: src = hgs; dst = dgs; bytes = bgs; break;
        case 4: src = hus; dst = dus; bytes = bus; break;
        case 5: src = hds; dst = dds; bytes = bds; break;
        case 6: src = hgz; dst = dgz; bytes = bgz; break;
        case 7: src = huz; dst = duz; bytes = buz; break;
        default: src = hdz; dst = ddz; bytes = bdz; break;
    }
    if (bytes == 0) return;
    src += (unsigned long long)ex * bytes;
    dst += (unsigned long long)slot * bytes;

    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    unsigned long long chunk = (bytes + OWL_PAGED_COPY_SPLIT - 1) / OWL_PAGED_COPY_SPLIT;
    // 每个 part 的起点必须 16B 对齐（否则 uint4 路径越界/错读；SPLIT>8
    // 时 chunk 往往不是 16 的倍数 —— 2026-12-12 门抓到）。
    chunk = (chunk + 15ull) & ~15ull;
    const unsigned long long lo = (unsigned long long)part * chunk;
    const unsigned long long hi = (lo + chunk < bytes) ? (lo + chunk) : bytes;
    if (lo >= hi) return;
    const unsigned long long stride = 16ull * (unsigned long long)nthreads;
    unsigned long long off = lo + (unsigned long long)tid * 16ull;
    for (; off + 4ull * stride <= hi; off += 4ull * stride) {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(src + off));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(src + off + stride));
        const uint4 c = __ldg(reinterpret_cast<const uint4*>(src + off + 2ull * stride));
        const uint4 d = __ldg(reinterpret_cast<const uint4*>(src + off + 3ull * stride));
        *reinterpret_cast<uint4*>(dst + off) = a;
        *reinterpret_cast<uint4*>(dst + off + stride) = b;
        *reinterpret_cast<uint4*>(dst + off + 2ull * stride) = c;
        *reinterpret_cast<uint4*>(dst + off + 3ull * stride) = d;
    }
    for (; off + 16ull <= hi; off += stride)
        *reinterpret_cast<uint4*>(dst + off) = __ldg(reinterpret_cast<const uint4*>(src + off));
    for (unsigned long long i = (hi / 16ull) * 16ull + (unsigned long long)tid; i < hi;
         i += (unsigned long long)nthreads)
        dst[i] = src[i];
}

// ── ⑨b ring 的 **bounds 感知 silu·mul**（2026-12-12）────────────────────
//
// `expert_waves_map` 每批只写 bounds 覆盖的行，但普通 `owl_silu_and_mul_f16`
// 会对整个 [entries, I] 再算一遍 —— R=8 时 8 批 = 8 倍冗余。本核只遍历
// 本批 `slot_map[y]` 的 [start,end) 行；空槽早退。算术与
// `owl_silu_and_mul_f16` 逐位相同（half2 + float 中间）。
extern "C" __global__ void owl_moe_paged_silu_mul_map_f16(
    const __half* __restrict__ g,
    const __half* __restrict__ u,
    const float* __restrict__ bounds,   // [2*slots] 每槽 [start,end)
    const unsigned* __restrict__ slot_map, // [slots]
    __half* __restrict__ out,
    const int n, const int rows, const int slots) {
    const int y = (int)blockIdx.y;
    if (y >= slots) return;
    if (slot_map[y] >= (unsigned)slots) return;
    const int start = (int)bounds[2 * y];
    const int end = (int)bounds[2 * y + 1];
    if (start >= end || start >= n) return;
    const int stop = (end < n) ? end : n;
    const int stride = (int)blockDim.x * 2;
    for (int m = start; m < stop; ++m) {
        for (int c = (int)blockIdx.x * stride + (int)threadIdx.x * 2; c + 1 < rows; c += (int)gridDim.x * stride) {
            const __half2 gv = *reinterpret_cast<const __half2*>(g + (size_t)m * rows + c);
            const __half2 uv = *reinterpret_cast<const __half2*>(u + (size_t)m * rows + c);
            const float2 gf = __half22float2(gv);
            const float2 uf = __half22float2(uv);
            float2 r;
            r.x = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
            r.y = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
            *reinterpret_cast<__half2*>(out + (size_t)m * rows + c) = __floats2half2_rn(r.x, r.y);
        }
    }
}

// ── ⑩ ring/prefill 的 bounds + slot_map 生成（2026-12-12 第二刀）────────
//
// mode 0（resident）：`experts` = res_expert[K]，逐槽校验 res_slot；
//                     valid → bounds=off[expert]，slot_map=槽号。
// mode 1（host batch）：`experts` = host_experts[P]；本批
//                     [batch*count, +count) 映到 ring 的
//                     [ring_off, ring_off+count) 半区；其余槽空。
// 输出 `bounds[2*s]` 与 `slot_map[s]`；空槽两值都清零，map GEMM 早退。
extern "C" __global__ void owl_moe_paged_map_from_list(
    const unsigned* __restrict__ experts,
    const unsigned* __restrict__ res_slot,
    const float* __restrict__ off,
    float* __restrict__ bounds,
    unsigned* __restrict__ slots,
    const int n, const int s, const int batch, const int count,
    const int ring_off, const int mode) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= s) return;
    int ex = -1;
    int slot = -1;
    if (mode == 0) {
        if (i < n) {
            ex = (int)experts[i];
            if (ex >= 0 && res_slot[ex] == (unsigned)i) slot = i;
        }
    } else {
        const int local = i - ring_off;
        if (local >= 0 && local < count) {
            const int j = batch * count + local;
            if (j < n) {
                ex = (int)experts[j];
                slot = i;
            }
        }
    }
    if (slot >= 0 && ex >= 0) {
        bounds[2 * i] = off[ex];
        bounds[2 * i + 1] = off[ex + 1];
        slots[i] = (unsigned)slot;
    } else {
        bounds[2 * i] = 0.0f;
        bounds[2 * i + 1] = 0.0f;
        slots[i] = 0u;
    }
}

// ── ⑩ graph 内等待宿主 flag（CPU 协同的地基）────────────────────────────
//
// CPU pool 写完 mapped 结果后把 flag 递增；图谱里的这个 kernel 自旋等待。
// 它不碰 host API，因此可被 CUDA Graph 捕获；单线程读 volatile host UVA。
extern "C" __global__ void owl_moe_wait_flag_u32(
    const unsigned* __restrict__ flag,
    const int target,
    const int max_spins,
    unsigned* __restrict__ done) {
    if (threadIdx.x != 0) return;
    volatile const unsigned* p = flag;
    int spins = 0;
    while ((int)(*p) < target) {
        __nanosleep(64);
        if (max_spins > 0 && ++spins >= max_spins) break;
    }
    done[0] = ((int)(*p) >= target) ? 1u : 0u;
}

// ── ⑪ CPU-miss 协同 publish（graph 内，一条 CTA）────────────────────────
//
// 输入本轮 route 平面 + x；输出：
//   masked 设备路（CPU entry 的 weight/id 置 0 ⇒ GPU 只跑 resident hit）
//   host 数组（expert / row / weight / x）给持久 CPU pool；
//   最后把 host 序号 req +1。CPU 写 done >= req 后，图内 wait 解开。
//
// `weight` 对 CPU entry 保留真实权重（combine 核用），GPU entry 写 0；
// `parts` 只由 CPU 写，因此 GPU entry 的旧值不会被消费。
extern "C" __global__ void owl_moe_cpu_publish_f32(
    const float* __restrict__ ids,
    const float* __restrict__ weights,
    const unsigned* __restrict__ page,
    const unsigned* __restrict__ res_slot,
    const unsigned* __restrict__ res_expert,
    const int slots,
    const unsigned* __restrict__ dep,
    const __half* __restrict__ x,
    float* __restrict__ masked,
    unsigned* __restrict__ h_expert,
    unsigned* __restrict__ h_row,
    float* __restrict__ h_weight,
    float* __restrict__ h_x,
    unsigned* __restrict__ h_n,
    unsigned* __restrict__ h_req,
    const int n,
    const int k,
    const int t,
    const int h,
    const int gpu_experts,
    const int experts,
    const int max_cpu,
    const int static_mask) {
    (void)dep;
    (void)page;
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    // 单 CTA：entry 顺序写 + cpu budget 选择只由 thread 0 做，n <= 16*32，
    // 串行 128 项远小于 CPU 腿本身；GPU 侧并行只留 x 拷贝。
    if (tid == 0) {
        int used = 0;
        for (int i = 0; i < n; ++i) {
            const int ex = (int)ids[i];
            const bool valid = ex >= 0 && ex < experts;
            // static 直接按 resident 表判：publish 不再依赖 plan 写 page 的时序。
            const int rs = valid ? (int)res_slot[ex] : -1;
            const bool resident =
                rs >= 0 && rs < slots && ((int)res_expert[rs] == ex);
            const bool cpu = valid && (static_mask ? !resident : (ex >= gpu_experts));
            const bool take = cpu && (static_mask || max_cpu <= 0 || used < max_cpu);
            if (take) ++used;
            const int row = (k > 0) ? (i / k) : 0;
            // 未选中的 CPU entry 把 expert 写 0：CPU 侧按 >= gpu_experts
            // 过滤，天然跳过；GPU 看到原 id，仍会 copy/GEMM。
            h_expert[i] = (unsigned)(take ? ex : (valid && !cpu ? ex : 0));
            h_row[i] = (unsigned)row;
            h_weight[i] = take ? weights[i] : 0.0f;
            masked[i] = take ? 0.0f : weights[i];
            // -1 = CPU entry：plan 忽略、slot_ids 映到 K、dispatch 不铺平。
            // 单波 combine 走 `owl_moe_combine_masked_f16`（先看 route_w==0
            // 跳过，不读未初始化 pos），所以这里可以安全用 -1。
            masked[n + i] = take ? -1.0f : ids[i];
        }
        h_n[0] = (unsigned)n;
    }
    for (int i = tid; i < t * h; i += (int)blockDim.x * (int)gridDim.x) {
        h_x[i] = __half2float(x[i]);
    }
    // 每个写者先做系统级 fence，再让 thread 0 递增 req：CPU 看到 req 时
    // host 数组已完整。单 dispatcher/单 writer ⇒ 不需要 system atomic。
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        h_n[0] = (unsigned)n;
        __threadfence_system();
        volatile unsigned* r = h_req;
        *r = *r + 1u;
    }
}

// ── ⑫ 图内等待动态 target（req/done 都来自 host-mapped 账）──────────────
//
// `dep` 只建立“hit GEMM 之后再等”的数据边（不读）。target 每次回放从
// host 的 req 读 ⇒ 同一张 captured graph 可重复使用，不需要改标量参数。
extern "C" __global__ void owl_moe_cpu_wait_u32(
    const __half* __restrict__ dep,
    const unsigned* __restrict__ done,
    const unsigned* __restrict__ req,
    const int max_spins,
    unsigned* __restrict__ ok) {
    (void)dep;
    if (threadIdx.x != 0) return;
    volatile const unsigned* d = done;
    volatile const unsigned* r = req;
    const unsigned target = *r;
    int spins = 0;
    while (*d < target) {
        __nanosleep(64);
        if (max_spins > 0 && ++spins >= max_spins) break;
    }
    __threadfence_system();
    ok[0] = (*d >= target) ? 1u : 0u;
}



// ── ⑬ decode hit/miss 分流（T=1 两波；2026-12-13）─────────────────────
// page[expert] = 0 命中 / 1 miss。输出 packed [4n]：
// hit_ids ‖ hit_w ‖ miss_ids ‖ miss_w；另一波置 -1 / 0。
extern "C" __global__ void owl_moe_paged_split_page_f32(
    const float* __restrict__ ids,
    const float* __restrict__ weights,
    const unsigned* __restrict__ page,
    float* __restrict__ out,
    const int n, const int e) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n) return;
    const int ex = (int)ids[i];
    const bool valid = ex >= 0 && ex < e;
    const bool miss = valid && page[ex] != 0u;
    out[i] = (valid && !miss) ? ids[i] : -1.0f;
    out[n + i] = (valid && !miss) ? weights[i] : 0.0f;
    out[2 * n + i] = miss ? ids[i] : -1.0f;
    out[3 * n + i] = miss ? weights[i] : 0.0f;
}
