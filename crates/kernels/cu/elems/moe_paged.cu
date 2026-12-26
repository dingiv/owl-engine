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
    const unsigned* cnt, const unsigned* page, unsigned* stat, const int e,
    const int count_heat) {
    const int th[4] = {8, 16, 26, 64};
    unsigned nm = 0u, rm = 0u;
    unsigned n_le[4] = {0u, 0u, 0u, 0u}, r_le[4] = {0u, 0u, 0u, 0u};
    for (int x = 0; x < e; ++x) {
        // **路由热度直方图**（2026-12-07；跨步累积在 stat[16..16+E)）：
        // `cnt[x]` = 本步专家 x 的行数（x 未被路由则为 0），**驻留命中也算**
        // —— 放置档要的是"谁被路由得多"，与是否搬页无关。
        // **2026-12-19：只为图内窗口档计数**（热度开关由调用方传 `count_heat`）。
        // 理由：prefill 的 1.3 万条/层会把直方图刷成"几乎均匀"，用它算出的
        // top-K 覆盖率（91%）与实际 verify 命中率（~0）完全脱节 —— 档必须按
        // **贵的那条路**（verify 窗口）统计。
        if (cnt[x] != 0u && count_heat) stat[16 + x] += cnt[x]; // routed-row count (Strata usage)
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
    const int n, const int e, const int k, const int policy,
    // **CPU 桥容量**（0 = 无桥）。>0 时本轮 miss 由主机 CPU 算，
    // 静态档**不搬页**（否则搬运与 CPU 算力双付：K=64 verify 一轮 75 ms 里
    // 77% 是 owl_moe_paged_copy_awq）。判据必须显式传：prefill 也走这个核，
    // 那边没有桥，miss 必须搬。
    const int bridge_entries,
    // **PCIe 车道份额**（0..256；对标 Strata `--pcie-frac` / `pcie_num_of`）：
    // 有桥时把本轮 distinct miss 的**最后** pcie_num/256 个留给 GPU 直接读 host
    // （零拷贝），其余交 CPU ⇒ 两条车道并行。
    const int pcie_num,
    // **top_k**（每 token 路由几个专家）。`k` 是槽数，两者不同 ——
    // 直方图判据要用它：只看 verify 窗口（t ≥ 2 ⇔ n > top_k）。
    const int bridge_topk) {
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

    // ── **静态热集 decode 轻路**（2026-12-18）──────────────────────────
    // 旧形：miss 落到下面 thread 0 的串行段 —— 它要扫/清 E 张表
    // （order 构建 + waves/step_slot/page 三张 [E] 清零），E=256 时
    // **32~44 µs/层**（nsys 实测 39 发/步 1.24 ms；K=51 档 0.65 ms）。
    // 静态档 decode **不选 victim、不落 plan**，唯一要做的是按本轮 n 个
    // routed expert 写「命中保槽 / miss 标 page」——纯 O(n) 且可全块并行。
    // 非路由项的 waves/step_slot/page 保留旧值无害：下游（slot_ids /
    // publish）只按本轮 entries 读，下一次被路由时必被重写。
    // **有桥 + 桥能装下本轮**（2026-12-18 修）：旧条件只放 decode（n≤8），
    // verify 的 n=48 掉回串行路径 ⇒ 照样排 copy（nsys：copy_awq 1.89 ms/层、
    // 40 层 = 75 ms/轮 = verify 的 77%），而 CPU 桥**同时**又算了这批专家。
    // **有桥 + 桥装得下本轮** ⇒ 静态档不搬页（miss 由主机 CPU 算）。
    // 前提（2026-12-18 已钉）：paged 路的 combine 在 `bridge.is_some()` 时走
    // `combine_masked`（跳过 w==0 的 CPU entry，不读未初始化 pos），
    // 且 static 的 plan 在本轮 publish 之前发射。
    // **静态桥 + 全 CPU 车道快路（2026-12-21 投机 verify）**：
    // `pcie_num==0` 时无需路由序 rank/分流；distinct 路由专家 = `cnt[x]>0`
    // （histogram 已算好）⇒ 直接按 E 并行，不再 O(n²) 查重、也不按 ids[i]
    // 重复扫描。写面与旧静路逐项等价（命中保槽/刷新 lastuse，miss 标 2）。
    if ((policy == 2 || policy == 3) && bridge_entries > 0 && n <= bridge_entries &&
        pcie_num == 0) {
        __shared__ unsigned s_static_ns2;
        __shared__ unsigned s_hit2, s_miss2;
        if (tid == 0) {
            s_static_ns2 = step[0] + 1u;
            step[0] = s_static_ns2;
            plan_count[0] = 0u;
            s_hit2 = 0u;
            s_miss2 = 0u;
        }
        __syncthreads();
        for (int x = tid; x < e; x += (int)blockDim.x) {
            if (cnt[x] == 0u) continue;
            const int s = (int)res_slot[x];
            if (s >= 0 && s < k && (int)res_expert[s] == x) {
                atomicAdd(&s_hit2, 1u);
                waves[x] = 0u;
                step_slot[x] = (unsigned)s;
                page[x] = 0u;
                lastuse[s] = s_static_ns2;
            } else {
                atomicAdd(&s_miss2, 1u);
                res_slot[x] = 0xFFFFFFFFu;
                waves[x] = 0xFFFFFFFFu;
                step_slot[x] = 0xFFFFFFFFu;
                page[x] = 2u;
            }
            stat[16 + x] += cnt[x];
        }
        __syncthreads();
        if (tid == 0) {
            if (s_hit2 != 0u) stat[14] += s_hit2;
            if (s_miss2 != 0u) stat[15] += s_miss2;
        }
        return;
    }

    if ((policy == 2 || policy == 3) && bridge_entries > 0 && n <= bridge_entries) {
        __shared__ unsigned s_static_ns;
        __shared__ int s_miss_total;
        // **命中账探针**（2026-12-19）：本轮 distinct 路由专家里有多少 resident
        // （hit）与 miss，累计进 stat[14]/[15]。零 D2H（host-mapped），
        // 用来把"命中率低"与"档不对"分开。
        __shared__ unsigned s_hit, s_miss;
        if (tid == 0) {
            s_static_ns = step[0] + 1u;
            step[0] = s_static_ns;
            plan_count[0] = 0u;
            // distinct miss 总数（有桥且要分车道时才数；n ≤ bridge_entries 很小）
            int total = 0;
            if (bridge_entries > 0 && pcie_num > 0) {
                for (int i = 0; i < n; ++i) {
                    const int x = (int)ids[i];
                    if (x < 0 || x >= e) continue;
                    const int rs = (int)res_slot[x];
                    if (rs >= 0 && rs < k && (int)res_expert[rs] == x) continue;
                    bool dup = false;
                    for (int j = 0; j < i; ++j)
                        if ((int)ids[j] == x) { dup = true; break; }
                    if (!dup) ++total;
                }
            }
            s_miss_total = total;
            s_hit = 0u;
            s_miss = 0u;
        }
        __syncthreads();
        for (int i = tid; i < n; i += (int)blockDim.x) {
            const int x = (int)ids[i];
            if (x < 0 || x >= e) continue;
            // **去重守卫**：ids 可能重复（top-k 实现不保证唯一）。只有第一次出现的
            // 线程写表/计数 —— 旧串行路径每个 expert 也只 `stat += 1` 一次；
            // 不加这道闸，多线程会重复计数 + 丢更新（+= 是读改写）。n<=8 ⇒ O(n²) 无成本。
            bool dup = false;
            for (int j = 0; j < i; ++j) {
                if ((int)ids[j] == x) { dup = true; break; }
            }
            if (dup) continue;
            const int s_seed = (int)res_slot[x];
            if (s_seed >= 0 && s_seed < k && (int)res_expert[s_seed] == x) atomicAdd(&s_hit, 1u);
            else atomicAdd(&s_miss, 1u);
            const int s = s_seed;
            if (s >= 0 && s < k && (int)res_expert[s] == x) {
                waves[x] = 0u;
                step_slot[x] = (unsigned)s;
                page[x] = 0u;   // kind = resident（槽）
                lastuse[s] = s_static_ns;
            } else {
                // 有桥：distinct miss 按路由序的前 (1 - pcie_num/256) 交 CPU（kind 2），
                // 最后 pcie_num/256 留给 GPU 读 host（kind 1）。
                unsigned kind = 2u;
                if (bridge_entries > 0 && pcie_num > 0) {
                    // **路由序**上这是第几个 distinct miss（确定性，不用原子）
                    int rank = 0;
                    for (int j = 0; j < i; ++j) {
                        const int y = (int)ids[j];
                        if (y < 0 || y >= e || y == x) continue;
                        const int ys = (int)res_slot[y];
                        if (ys >= 0 && ys < k && (int)res_expert[ys] == y) continue;
                        bool dup = false;
                        for (int q = 0; q < j; ++q)
                            if ((int)ids[q] == y) { dup = true; break; }
                        if (!dup) ++rank;
                    }
                    // 最后 pcie_num/256 个 miss → GPU 读 host（kind 1），其余 → CPU（2）
                    if ((rank + 1) * 256 > (int)s_miss_total * (256 - pcie_num)) kind = 1u;
                }
                res_slot[x] = 0xFFFFFFFFu;
                waves[x] = 0xFFFFFFFFu;
                step_slot[x] = 0xFFFFFFFFu;
                page[x] = kind;
            }
            // 热度直方图（与串行段的 `stat[16+x] += cnt[x]` 同口径）。
            // **只统计 verify 窗口（n > top_k ⇒ t ≥ 2，2026-12-19）**：裸 decode 的
            // 路由已经被每层 top-K 覆盖到 100%（实测 `裸步 miss=0`），而 verify 的
            // 草稿行走另一套分布、miss ~95% —— 热度档要为**贵的那条路**优化。
            // 串行段（prefill / 无桥）仍按老口径写，互不影响（两条路互斥）。
            const unsigned c = cnt[x];
            if (c != 0u) stat[16 + x] += c; // routed-row count (Strata usage)
        }
        __syncthreads();
        if (tid == 0) {
            // 单线程写 ⇒ 不需要原子（host-mapped，GPU 写 host 读）
            if (s_hit != 0u) stat[14] += s_hit;
            if (s_miss != 0u) stat[15] += s_miss;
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
    // **有桥 + 桥能装下本轮**（2026-12-18 修）：旧条件只放 decode（n≤8），
    // verify 的 n=48 掉回串行路径 ⇒ 照样排 copy（nsys：copy_awq 1.89 ms/层、
    // 40 层 = 75 ms/轮 = verify 的 77%），而 CPU 桥**同时**又算了这批专家。
    // **有桥 + 桥装得下本轮** ⇒ 静态档不搬页（miss 由主机 CPU 算）。
    // 前提（2026-12-18 已钉）：paged 路的 combine 在 `bridge.is_some()` 时走
    // `combine_masked`（跳过 w==0 的 CPU entry，不读未初始化 pos），
    // 且 static 的 plan 在本轮 publish 之前发射。
    if ((policy == 2 || policy == 3) && bridge_entries > 0 && n <= bridge_entries) {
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
        owl_paged_stat_write(cnt, page, stat, e, bridge_entries > 0 && n <= bridge_entries);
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
        owl_paged_stat_write(cnt, page, stat, e, bridge_entries > 0 && n <= bridge_entries);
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
        owl_paged_stat_write(cnt, page, stat, e, bridge_entries > 0 && n <= bridge_entries);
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
            // **无效条目的两种消费面**（2026-12-17 重修；本节两处旧判据都是错的）：
            //
            // ① 哨兵值：`plan` 写的"本步未派槽"是 `0xFFFFFFFF`（不是 `e`）。
            //    旧码 `(int)step_slot[x] < e` 是**有符号**比较 ⇒ `-1 < e` 恒真 ⇒
            //    哨兵被当合法槽号透传（`out_ids = -1` 且**权重非零**），
            //    `offsets` 又跳过负 id ⇒ 铺平表留洞里还挂着真权重（NaN/越界读）。
            //    改用**无符号** `< k`：0xFFFFFFFF 自然落进 invalid。
            // ② 洞的填充方式按波数分（这是 K<E 静默错值的根）：
            //    · 单波（`single`）：必须**满覆盖**（`off[k] == n`）——
            //      ids 作业表 GEMM（grid.y = n）与 t>1 消费方按 off 取行。
            //      故 invalid 压到**槽 0 + 权重 0**。
            //    · 多波：invalid = **非本波**条目。它们各自的真值在**自己那一波**
            //      算过并写进 `merged`。若这里也压到槽 0，它们会被当成本波的行
            //      再算一遍（用槽 0 的权重！）并由 `unpermute`/scatter 写回
            //      `merged[entry]` ⇒ **盖掉前几波的正确值**。故多波必须留洞，
            //      哨兵回落 `k`（与 `unpermute` 的 `ids_r[ent] >= k` 跳行判据配套）。
            const bool slot_ok = ok && (step_slot[x] < (unsigned)k);
            const int s = slot_ok ? (int)step_slot[x] : 0;
            out_ids[i] = (float)s;
            out_w[i] = slot_ok ? weights[i] : 0.0f;
            // 计进 `cnt[0]`（含 skip 条目）⇒ `off[k] == n` 与 dispatch 的桶区间
            // 严格一致；`cpu_bridge` 的 masked 条目（id=-1,w=0）也必须计入槽 0 桶，
            // 否则 `off[k]` 少于 n 会把 dispatch 写越界（2026-12-20 定位）。
            if (slot_ok) atomicAdd(&cnt[s], 1u);
            else atomicAdd(&cnt[0], 1u);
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
        // 多波：非本波条目留**洞**（哨兵 `k`），见 single 分支 ② 的注。
        // 判据必须**无符号**：`plan` 的"未派槽"哨兵是 `0xFFFFFFFF`，
        // 有符号比较会让它冒充合法槽号。
        const bool slot_ok = ok && (step_slot[x] < (unsigned)k);
        out_ids[i] = slot_ok ? (float)(int)step_slot[x] : (float)k;
        out_w[i] = slot_ok ? weights[i] : 0.0f;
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
    const int nthreads = (int)blockDim.x;
    // 8 值/线程（uint4）：与 owl_moe_combine_f16 同形（2026-12-21）。
    // 逐元素累加序不变（j 外层、8 个 c 并行）⇒ 逐位一致。
    const int stride = nthreads * 8;
    const int col0 = (int)blockIdx.y * stride;
    const int nvec = h & ~7;
    // 非 8 倍数的 h 走标量兜底（避免 uint4 行首未对齐）
    if ((h & 7) != 0) {
        for (int c = (int)blockIdx.y * nthreads + tid; c < h;
             c += nthreads * (int)gridDim.y) {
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
        return;
    }
    if (k == 8) {
        int pos[8];
        float w[8];
        bool act[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ent = row * 8 + j;
            const float ww = route_w[ent];
            act[j] = (ww != 0.0f);
            if (act[j]) {
                pos[j] = (int)disp[2 * n + ent];
                w[j] = disp[n + pos[j]];
            } else {
                pos[j] = 0;
                w[j] = 0.0f;
            }
        }
        for (int c = col0 + tid * 8; c < nvec; c += stride) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!act[j]) continue;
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
        // 尾部（h % 8）只在 blockIdx.y==0 的线程 0..7 处理
        if (blockIdx.y == 0 && tid < h - nvec) {
            const int c = nvec + tid;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!act[j]) continue;
                acc += w[j] * __half2float(ye[(size_t)pos[j] * h + c]);
            }
            y[(size_t)row * h + c] = __float2half(acc);
        }
        return;
    }
    // 通用 k（非 8）：同矢量几何，逐 j 读 disp/route_w（保持原加法序）
    for (int c0 = col0 + tid * 8; c0 < nvec; c0 += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < k; ++j) {
            const int ent = row * k + j;
            if (route_w[ent] == 0.0f) continue;
            const int pos = (int)disp[2 * n + ent];
            const float w = disp[n + pos];
            const uint4 v = *reinterpret_cast<const uint4*>(ye + (size_t)pos * h + c0);
            const __half* hv = reinterpret_cast<const __half*>(&v);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += w * __half2float(hv[e]);
        }
        uint4 ov;
        __half* ho = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int e = 0; e < 8; ++e) ho[e] = __float2half(acc[e]);
        *reinterpret_cast<uint4*>(y + (size_t)row * h + c0) = ov;
    }
    if (blockIdx.y == 0 && tid < h - nvec) {
        const int c = nvec + tid;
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
    // **persistent 小 grid**（2026-12-20）：旧形 grid=(R*16, 9) 最多 4608 个
    // block（多数是空 block 早退），且 copy 核在另一条流上占满 SM 的 warp 槽，
    // 把同层 COMPUTE 流上的核（尤其 quant_i8_row 3.1ms vs 单独 0.18ms！）饿死
    // 10~20×。改成固定 ≤96 block 的持久 grid：每个 block 依次领
    // (segment, expert_local, part) 任务，PCIe 在飞字节够（96×256×4×16B=1.5MB），
    // 而 SM 占用只剩 1 block/SM 量级，compute 核可同驻。
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const unsigned long long stride = 16ull * (unsigned long long)nthreads;
    const int total = count * OWL_PAGED_COPY_SPLIT * 9;
    for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
        const int seg = task / (count * OWL_PAGED_COPY_SPLIT);
        const int rem = task - seg * (count * OWL_PAGED_COPY_SPLIT);
        const int local = rem / OWL_PAGED_COPY_SPLIT;
        const int part = rem - local * OWL_PAGED_COPY_SPLIT;
        if (local >= count) continue;
        const int ex = (int)experts[(size_t)batch + (size_t)local];
        const int slot = ring_off + local;
        if (ex < 0 || ex >= e) continue;

        const unsigned char* src;
        unsigned char* dst;
        unsigned long long bytes;
        switch (seg) {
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
        if (bytes == 0) continue;
        src += (unsigned long long)ex * bytes;
        dst += (unsigned long long)slot * bytes;
        unsigned long long chunk =
            (bytes + OWL_PAGED_COPY_SPLIT - 1) / OWL_PAGED_COPY_SPLIT;
        chunk = (chunk + 15ull) & ~15ull;
        const unsigned long long lo = (unsigned long long)part * chunk;
        const unsigned long long hi = (lo + chunk < bytes) ? (lo + chunk) : bytes;
        if (lo >= hi) continue;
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
            *reinterpret_cast<uint4*>(dst + off) =
                __ldg(reinterpret_cast<const uint4*>(src + off));
        for (unsigned long long i = (hi / 16ull) * 16ull + (unsigned long long)tid;
             i < hi; i += (unsigned long long)nthreads)
            dst[i] = src[i];
    }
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
            const int j = batch + local;   // batch = 起始下标（见 copy_ring 同注）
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
    const int static_mask,
    unsigned* __restrict__ d_row,
    float* __restrict__ d_weight) {
    (void)dep;
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    __shared__ int s_used;
    __shared__ unsigned s_rowmask;
    __shared__ unsigned s_ex[256];
    __shared__ float s_w[256];
    __shared__ unsigned char s_take[256];
    if (threadIdx.x == 0) {
        s_used = (blockIdx.x == 0) ? 0 : -1;
        s_rowmask = (blockIdx.x == 0) ? 0u : 0xFFFFFFFFu;
    }
    __syncthreads();
    if (n <= 256 && max_cpu <= 0) {
        // 路由扫描与 masked（设备）写并行（按 entry 全部线程参与）；
        // host 数组仍由 thread 0 按原序写（保持写合并，CPU 读端不抖）。
        for (int i = tid; i < n; i += (int)blockDim.x) {
            const int ex = (int)ids[i];
            const bool valid = ex >= 0 && ex < experts;
            const bool cpu = valid && (static_mask ? (page[ex] >= 2u) : (ex >= gpu_experts));
            const bool take = cpu;
            const float w = weights[i];
            s_take[i] = (unsigned char)(take ? 1 : 0);
            s_ex[i] = (unsigned)(take ? ex : (valid && !cpu ? ex : 0));
            s_w[i] = take ? w : 0.0f;
            masked[i] = take ? 0.0f : w;
            masked[n + i] = take ? -1.0f : ids[i];
            d_row[i] = take ? (unsigned)((k > 0) ? (i / k) : 0) : 0u;
            d_weight[i] = s_w[i];
        }
        __syncthreads();
        if (tid == 0) {
            int used = 0;
            unsigned rowmask = 0u;
            for (int i = 0; i < n; ++i) {
                const bool take = s_take[i] != 0;
                if (take) ++used;
                const int row = (k > 0) ? (i / k) : 0;
                h_expert[i] = s_ex[i];
                if (take) {
                    h_row[i] = (unsigned)row;
                    if (row < 32) rowmask |= 1u << row;
                }
                h_weight[i] = s_w[i];
            }
            h_n[0] = (unsigned)n;
            s_used = used;
            s_rowmask = rowmask;
        }
    } else if (tid == 0) {
        // 超过共享表容量的旧路径（当前 max_entries≤128 不达；保留契约）。
        int used = 0;
        unsigned rowmask = 0u;
        for (int i = 0; i < n; ++i) {
            const int ex = (int)ids[i];
            const bool valid = ex >= 0 && ex < experts;
            const bool cpu = valid && (static_mask ? (page[ex] >= 2u) : (ex >= gpu_experts));
            const bool take = cpu && (static_mask || max_cpu <= 0 || used < max_cpu);
            if (take) ++used;
            const int row = (k > 0) ? (i / k) : 0;
            h_expert[i] = (unsigned)(take ? ex : (valid && !cpu ? ex : 0));
            if (take) {
                h_row[i] = (unsigned)row;
                if (row < 32) rowmask |= 1u << row;
            }
            h_weight[i] = take ? weights[i] : 0.0f;
            masked[i] = take ? 0.0f : weights[i];
            masked[n + i] = take ? -1.0f : ids[i];
            d_row[i] = take ? (unsigned)row : 0u;
            d_weight[i] = take ? weights[i] : 0.0f;
        }
        h_n[0] = (unsigned)n;
        s_used = used;
        s_rowmask = rowmask;
    }
    __syncthreads();
    if (s_used == 0) return;
    const unsigned rowmask = s_rowmask;
    for (int i = tid; i < t * h; i += (int)blockDim.x * (int)gridDim.x) {
        const int row = i / h;
        if (row >= 32 || ((rowmask >> row) & 1u) == 0u) continue;
        h_x[i] = __half2float(x[i]);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        h_n[0] = (unsigned)n;
        __threadfence_system();
        volatile unsigned* r = h_req;
        *r = *r + 1u;
    }
}


// ── ⑪b **plan + cpu_publish + slot_ids 三合一前端**（2026-12-22）────────
//
// 静态热集 + CPU 桥 + `pcie_num==0` + 单波（entries ≤ slots, n ≤ 256）的
// decode/verify 快路：一个 CTA 里按序完成
//   1) 直方图 cnt[x]（与 plan 同）；
//   2) plan 静态桥快路：命中保槽 + miss 标 page=2（与 plan 的
//      `(policy==2||3) && bridge_entries>0 && n<=bridge_entries && pcie_num==0`
//      分支逐项同写面）；
//   3) publish：写 masked route（CPU entry w/id 置 0）+ host 数组 + 设备
//      row/weight 镜像（与 `owl_moe_cpu_publish_f32` 同写面）；
//   4) slot_ids 单波语义：`out_ids/out_w/off`（v* = 本波槽号，无效/CPU 压槽 0
//      计 cnt_slot[0]；与 `owl_moe_paged_slot_ids_f32(-awq)` single 臂同）；
//   5) 有 CPU 行时：h_x 仅拷活跃行（8 列向量化）+ 单次 `__threadfence_system`
//      （h_n 已提前写）后 `h_req++`。
// 顺序：host 数组里 h_n 写入在唯一 fence 之前 ⇒ 少一次系统 fence（旧 publish
// 两个 fence）。数值/状态写面与三发链逐字节一致（门：临时桥对拍 + verify）。
extern "C" __global__ void owl_moe_paged_bridge_front_f32(
    const float* __restrict__ ids,
    const float* __restrict__ weights,
    unsigned* __restrict__ res_slot,
    const unsigned* __restrict__ res_expert,
    unsigned* __restrict__ lastuse,
    unsigned* __restrict__ step,
    unsigned* __restrict__ waves,
    unsigned* __restrict__ step_slot,
    unsigned* __restrict__ plan_count,
    unsigned* __restrict__ page,
    unsigned* __restrict__ stat,
    const __half* __restrict__ x,
    float* __restrict__ masked,
    float* __restrict__ out_ids,
    float* __restrict__ out_w,
    float* __restrict__ off,
    unsigned* __restrict__ h_expert,
    unsigned* __restrict__ h_row,
    float* __restrict__ h_weight,
    float* __restrict__ h_x,
    unsigned* __restrict__ h_n,
    unsigned* __restrict__ h_req,
    unsigned* __restrict__ d_row,
    float* __restrict__ d_weight,
    const int n, const int e, const int slots, const int topk, const int t, const int h) {
    __shared__ unsigned cnt[OWL_PAGED_MAX_E];
    __shared__ unsigned cnt_slot[OWL_PAGED_MAX_K];
    __shared__ unsigned s_ex[256];
    __shared__ float s_w[256];
    __shared__ unsigned char s_take[256];
    __shared__ unsigned s_rowmask;
    __shared__ unsigned s_hit, s_miss, s_ns;
    const int tid = (int)threadIdx.x;
    const int nth = (int)blockDim.x;

    // 1) 直方图（与 plan 同：只计有效 id 的出现次数；只用于 cnt[x]>0 判据）
    for (int x = tid; x < e; x += nth) cnt[x] = 0u;
    for (int s = tid; s < slots; s += nth) cnt_slot[s] = 0u;
    if (tid == 0) {
        s_hit = 0u;
        s_miss = 0u;
        s_rowmask = 0u;
    }
    __syncthreads();
    for (int i = tid; i < n; i += nth) {
        const int x = (int)ids[i];
        if (x >= 0 && x < e) atomicAdd(&cnt[x], 1u);
    }
    if (tid == 0) {
        const unsigned ns = step[0] + 1u;
        step[0] = ns;
        s_ns = ns;
        plan_count[0] = 0u;
    }
    __syncthreads();
    const unsigned ns = s_ns;

    // 2) plan 静态桥快路（`settings`: static + bridge + pcie_num==0）
    for (int x = tid; x < e; x += nth) {
        if (cnt[x] == 0u) continue;
        const int s = (int)res_slot[x];
        if (s >= 0 && s < slots && (int)res_expert[s] == x) {
            atomicAdd(&s_hit, 1u);
            waves[x] = 0u;
            step_slot[x] = (unsigned)s;
            page[x] = 0u;
            lastuse[s] = ns;
        } else {
            atomicAdd(&s_miss, 1u);
            res_slot[x] = 0xFFFFFFFFu;
            waves[x] = 0xFFFFFFFFu;
            step_slot[x] = 0xFFFFFFFFu;
            page[x] = 2u;
        }
        stat[16 + x] += cnt[x];
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned hh = s_hit, mm = s_miss;
        if (hh != 0u) stat[14] += hh;
        if (mm != 0u) stat[15] += mm;
    }

    // 3a) **提前发布给 CPU**：先算 take/共享表并把 host 数组（h_expert/row/
    // weight）并行写完；rowmask 用 shared atomicOr。随后拷 h_x、系统 fence、
    // req++，**CPU 立刻开跑**；GPU 侧的 masked/out_ids/off/cnt_slot 在 3b
    // 继续写（同 CTA/同 kernel，回放顺序不变），与 CPU consume 重叠。旧形把
    // 3b 全做完才发布，白丢 ~数µs/层。
    for (int i = tid; i < n; i += nth) {
        const int ex = (int)ids[i];
        const bool valid = ex >= 0 && ex < e;
        const bool cpu = valid && (page[ex] >= 2u);
        const bool take = cpu;
        const float w = weights[i];
        const int row = (topk > 0) ? (i / topk) : 0;
        s_take[i] = (unsigned char)(take ? 1 : 0);
        s_ex[i] = (unsigned)(valid ? ex : 0);
        s_w[i] = take ? w : 0.0f;
        h_expert[i] = s_ex[i];
        if (take) {
            h_row[i] = (unsigned)row;
            if (row < 32) atomicOr(&s_rowmask, 1u << row);
        }
        h_weight[i] = s_w[i];
    }
    __syncthreads();
    const unsigned rowmask = s_rowmask;

    // 5) h_x：只拷有 CPU entry 的行；8 列向量化（16B half 读 → 两 16B f32 写）
    if (rowmask != 0u) {
        const int h8 = h >> 3;
        for (int row = 0; row < t && row < 32; ++row) {
            if (((rowmask >> row) & 1u) == 0u) continue;
            const __half* xr = x + (size_t)row * (size_t)h;
            float* hr = h_x + (size_t)row * (size_t)h;
            if ((h & 7) == 0 && (((uintptr_t)xr | (uintptr_t)hr) & 15u) == 0u) {
                for (int c8 = tid; c8 < h8; c8 += nth) {
                    const uint4 v = *reinterpret_cast<const uint4*>(xr + (size_t)c8 * 8);
                    const __half* hv = reinterpret_cast<const __half*>(&v);
                    float4 o0, o1;
                    o0.x = __half2float(hv[0]); o0.y = __half2float(hv[1]);
                    o0.z = __half2float(hv[2]); o0.w = __half2float(hv[3]);
                    o1.x = __half2float(hv[4]); o1.y = __half2float(hv[5]);
                    o1.z = __half2float(hv[6]); o1.w = __half2float(hv[7]);
                    *reinterpret_cast<float4*>(hr + (size_t)c8 * 8) = o0;
                    *reinterpret_cast<float4*>(hr + (size_t)c8 * 8 + 4) = o1;
                }
            } else {
                for (int c = tid; c < h; c += nth) hr[c] = __half2float(xr[c]);
            }
        }
        if (tid == 0) h_n[0] = (unsigned)n;
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            volatile unsigned* r = h_req;
            *r = *r + 1u;
        }
    }

    // 3b) GPU 侧写面（masked/d_row/d_weight/out_ids/out_w/cnt_slot/off）：
    // 与 CPU consume 重叠；GPU 下一 kernel 在 bridge_front 整体完成后才启动。
    for (int i = tid; i < n; i += nth) {
        const int ex = (int)ids[i];
        const bool valid = ex >= 0 && ex < e;
        const bool take = s_take[i] != 0;
        const float w = weights[i];
        const float mw = take ? 0.0f : w;
        const float mid = take ? -1.0f : ids[i];
        masked[i] = mw;
        masked[n + i] = mid;
        const int row = (topk > 0) ? (i / topk) : 0;
        d_row[i] = take ? (unsigned)row : 0u;
        d_weight[i] = s_w[i];
        // slot_ids single 臂：对 masked id/weight 做本波映射（pcie_num==0 ⇒
        // 非 CPU 的有效 entry 必是 resident 命中；waves/step_slot 已在上面写好）
        const int mx = (int)mid;
        const bool ok = (mx >= 0) && (mx < e) && (waves[mx] == 0u);
        const bool slot_ok = ok && (step_slot[mx] < (unsigned)slots);
        const int s = slot_ok ? (int)step_slot[mx] : 0;
        out_ids[i] = (float)s;
        out_w[i] = slot_ok ? mw : 0.0f;
        atomicAdd(&cnt_slot[s], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        unsigned acc = 0u;
        for (int s = 0; s < slots; ++s) {
            off[s] = (float)acc;
            acc += cnt_slot[s];
        }
        off[slots] = (float)acc;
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
    unsigned dv = *d;
    while (dv < target) {
        __nanosleep(64);
        if (max_spins > 0 && ++spins >= max_spins) break;
        dv = *d;
    }
    __threadfence_system();
    ok[0] = (dv >= target) ? 1u : 0u;
}



// ── ⑬ decode hit/miss 分流（T=1 两波；2026-12-13）─────────────────────
// page[expert] = 0 命中 / 1 miss。输出 packed [4n]：
// hit_ids ‖ hit_w ‖ miss_ids ‖ miss_w；另一波置 -1 / 0。
// **三分类路由分拣**（2026-12-18；对标 Strata 的 `kind[] = {-1 CPU, 0 VRAM, 1 PCIe}`）：
// `page[ex]` 现在是 **kind**（0 = resident 槽、1 = GPU 直接读 host（PCIe 车道）、
// 2 = CPU 车道）。CPU 车道由 `cpu_publish` 屏蔽，GPU 侧只跑 0 和 1 两条：
//   out[0..n)   = hit   (id, w)
//   out[n..2n)  = hit   w
//   out[2n..3n) = pcie  id
//   out[3n..4n) = pcie  w
//   out[4n..5n) = cpu   id
//   out[5n..6n) = cpu   w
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
    const unsigned kind = valid ? page[ex] : 0u;
    const bool hit = valid && kind == 0u;
    const bool pcie = valid && kind == 1u;
    const bool cpu = valid && kind >= 2u;
    out[i] = hit ? ids[i] : -1.0f;
    out[n + i] = hit ? weights[i] : 0.0f;
    out[2 * n + i] = pcie ? ids[i] : -1.0f;
    out[3 * n + i] = pcie ? weights[i] : 0.0f;
    out[4 * n + i] = cpu ? ids[i] : -1.0f;
    out[5 * n + i] = cpu ? weights[i] : 0.0f;
}


// ── ⑭ prefill CPU share（2026-12-20）─────────────────────────────────────
//
// 静态切分：ring.host_experts 的前段走 GPU ring 拷贝，尾部 cpu_experts 个
// 交空闲 CPU 池（host bank 直读、零 PCIe）。LSB 顺序与 decode bridge 互不影响：
//   · `prefill_publish`：单 CTA 写 masked route（设备）+ 共享 host 账
//     （weight/expert）+ 每层 n，最后 req++（dispatcher 见 req!=done 就 taker）；
//   · `quant_act_i8_row_host_f16`：把 x16 [t,H] 按 QuantAct 的 per-32 组规约
//     （scale/group_sum）直接写到 host-mapped 缓冲 —— CPU 端零量化；
//   · `combine_cpu_prefill_f32`：每 token row 一个 block，按 top-k 逐条看
//     cpu_flag；CPU entry 加 weight*parts[entry]（parts 是 host-mapped，
//     只读真正 CPU 的行），其余只读 routed。
extern "C" __global__ void owl_moe_paged_prefill_publish_f32(
    const float* __restrict__ ids,       // [n]
    const float* __restrict__ weights,   // [n]
    const unsigned* __restrict__ cpu_flag, // [e] 1 = CPU
    const unsigned* __restrict__ dep,    // [1] 执行边（x 量化先完成），不解引用
    float* __restrict__ masked,          // [2n] out（masked weights ‖ masked ids）
    float* __restrict__ h_weight,        // [n] host-mapped
    unsigned* __restrict__ h_expert,     // [n] host-mapped
    unsigned* __restrict__ h_n,          // [1] host-mapped（每层）
    unsigned* __restrict__ h_req,        // [1] host-mapped（每层）
    const int n, const int k, const int e) {
    (void)dep;
    (void)k;
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    for (int i = tid; i < n; i += nt) {
        const int ex = (int)ids[i];
        const bool cpu = (ex >= 0 && ex < e && cpu_flag[ex] != 0u);
        h_weight[i] = cpu ? weights[i] : 0.0f;
        h_expert[i] = cpu ? (unsigned)ex : 0u;
        masked[i] = cpu ? 0.0f : weights[i];
        masked[n + i] = cpu ? -1.0f : ids[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        h_n[0] = (unsigned)n;
        __threadfence_system();
        volatile unsigned* r = h_req;
        *r = *r + 1u;
    }
}

// **行块 + 稀疏行过滤 + 行连续合并写**（2026-12-26）：旧版 1 block = 一行内
// 8 个 32 列组（grid = t·gpr），x/scale/sum 被 8 个不同 block 各写 32B 碎片
// （kernel→sysmem 实测 3.1GB/s）；且 CPU share 只有部分 token 行真正有 CPU
// entry，其余行写出即浪费。现在 1 block = 1 token 行（grid=t，block=256，
// 动态 smem = h + groups*8 字节）：
//   · 先用 ids/cpu_flag 判该行是否有 CPU entry（__syncthreads_or），没有 ⇒
//     整行跳过（零读零写）；
//   · 有 ⇒ 8 warp 轮转覆盖各行组；算式/归约序与旧版及 CPU QuantAct 逐位一致；
//   · 结果落 shared 后按行连续写出：x 用 uint4（512B/warp 合并），scale/sum
//     整行 256B 连续（float4/uint4），把 kernel→sysmem 写合并拉满。
extern "C" __global__ void owl_moe_quant_act_i8_row_host_f16(
    const __half* __restrict__ x,          // [t, h]
    const float* __restrict__ ids,         // [t*k] 原路由平面（未 mask）
    const unsigned* __restrict__ cpu_flag, // [e] 1 = CPU
    signed char* __restrict__ xq_x,        // [t, h] host-mapped
    float* __restrict__ xq_scale,          // [t, g] host-mapped
    unsigned* __restrict__ xq_sum,         // [t, g] host-mapped（i32 位型）
    const unsigned* __restrict__ dep,      // [1+] 执行边（select 先完成），不解引用
    unsigned* __restrict__ dep_out,        // [1] 设备（节点输出 / 依赖锚）
    const int t, const int h, const int k, const int e) {
    (void)dep;
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    const int tid = (int)threadIdx.x;
    if (blockIdx.x == 0 && tid == 0) dep_out[0] = 1u;
    int need = 0;
    const int base = row * k;
    for (int j = tid; j < k; j += (int)blockDim.x) {
        const int ex = (int)ids[base + j];
        if (ex >= 0 && ex < e && cpu_flag[ex] != 0u) need = 1;
    }
    if (!__syncthreads_or(need)) return;

    const int groups = h / 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarp = (int)blockDim.x >> 5;
    extern __shared__ uint4 smem_raw[];
    signed char* sx = reinterpret_cast<signed char*>(smem_raw);
    float* sscale = reinterpret_cast<float*>(sx + h);
    unsigned* ssum = reinterpret_cast<unsigned*>(sscale + groups);

    const __half* xrow = x + (size_t)row * (size_t)h;
    for (int g = warp; g < groups; g += nwarp) {
        const int c = g * 32 + lane;
        const float v = __half2float(xrow[c]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float scale = fmaxf(__fdiv_rn(amax, 127.0f), 1e-6f);
        const float inv = (amax > 0.0f) ? __fdiv_rn(127.0f, amax) : 0.0f;
        const float y = __fmul_rn(v, inv);
        const float cs = copysignf(0.5f, y);
        float rr = __fadd_rn(y, cs);
        rr = fminf(fmaxf(rr, -127.0f), 127.0f);
        const int q = (int)rr;   // 截断向零（= Rust `as i32` / cvttps）
        int s = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        sx[g * 32 + lane] = (signed char)q;
        if (lane == 0) {
            sscale[g] = scale;
            ssum[g] = (unsigned)s;
        }
    }
    __syncthreads();

    // x：整行 16B 向量合并写（h 为 32 的整倍 ⇒ h%16==0）
    signed char* dx = xq_x + (size_t)row * (size_t)h;
    const int nvec = h / 16;
    for (int i = tid; i < nvec; i += (int)blockDim.x)
        reinterpret_cast<uint4*>(dx)[i] = smem_raw[i];

    // scale / sum：整行连续写（4 个一组向量化）；groups 非 4 倍时退回标量
    const size_t soff = (size_t)row * (size_t)groups;
    if ((groups & 3) == 0) {
        const int ng4 = groups / 4;
        if (tid < ng4)
            reinterpret_cast<float4*>(xq_scale + soff)[tid] =
                reinterpret_cast<const float4*>(sscale)[tid];
        else if (tid >= 32 && tid < 32 + ng4)
            reinterpret_cast<uint4*>(xq_sum + soff)[tid - 32] =
                reinterpret_cast<const uint4*>(ssum)[tid - 32];
    } else {
        for (int i = tid; i < groups; i += (int)blockDim.x) {
            xq_scale[soff + i] = sscale[i];
            xq_sum[soff + i] = ssum[i];
        }
    }
}

extern "C" __global__ void owl_moe_combine_cpu_prefill_f32(
    const __half* __restrict__ routed,     // [t, h]
    const float* __restrict__ ids,         // [n]
    const float* __restrict__ weights,     // [n]
    const unsigned* __restrict__ cpu_flag, // [e]
    const float* __restrict__ parts,       // [n, h] host-mapped（按 entry 下标）
    const unsigned* __restrict__ dep,      // [1] 只建边，不读
    __half* __restrict__ out,              // [t, h]
    const int t, const int k, const int h, const int e) {
    (void)dep;
    const int row = (int)blockIdx.x;
    if (row >= t) return;
    __shared__ float sw[32];
    __shared__ int sc[32];
    const int tid = (int)threadIdx.x;
    if (tid < k && tid < 32) {
        const int ent = row * k + tid;
        const int ex = (int)ids[ent];
        const bool cpu = (ex >= 0 && ex < e && cpu_flag[ex] != 0u);
        sc[tid] = cpu ? 1 : 0;
        sw[tid] = cpu ? weights[ent] : 0.0f;
    }
    __syncthreads();
    const int col = (int)blockIdx.y * (int)blockDim.x + tid;
    if (col >= h) return;
    float acc = __half2float(routed[(size_t)row * (size_t)h + (size_t)col]);
    for (int j = 0; j < k && j < 32; ++j) {
        if (sc[j]) {
            const size_t ent = (size_t)(row * k + j);
            acc += sw[j] * parts[ent * (size_t)h + (size_t)col];
        }
    }
    out[(size_t)row * (size_t)h + (size_t)col] = __float2half(acc);
}

// ── ⑮ prefill CPU share：按本轮路由行数挑「最省的 C 个非驻留专家」给 CPU ──
//
// 固定结构（静态 DAG 里 batch 数不能变）：GPU ring 只搬**固定 G 个**
// 非驻留专家（本轮路由行数最多的 G 个），其余非驻留路由专家交 CPU 池
// （最省的；若它们全路由，则正好 C = E−K−G 个）。E ≤ 256（Qwen4）。
// 输出：
//   cpu_flag[E]   = 1（CPU）/ 0；
//   stream_list[G]= GPU ring 的专家 id（前 valid_gpu 有效，尾部 0xFFFFFFFF 哨兵）；
// 同时天然修复 adaptive 换槽后「静态 host_experts 列表过期」的问题：
// 驻留判定读本层 res_slot/res_expert，完全不依赖装载期列表。
// 排序：256 项 bitonic（key = count<<32 | expert；非候选 = 全 F，排到尾部）。
extern "C" __global__ void owl_moe_paged_select_cpu_f32(
    const float* __restrict__ off,          // [e+1] 未 mask 的每专家行数前缀和
    const unsigned* __restrict__ res_slot,  // [e]
    const unsigned* __restrict__ res_expert,// [k]
    unsigned* __restrict__ cpu_flag,        // [e] inout（覆写 0/1）
    unsigned* __restrict__ stream_list,     // [g_gpu] out（>g_gpu 的尾部不写）
    const int e, const int k, const int g_gpu) {
    __shared__ unsigned long long keys[256];
    const int tid = (int)threadIdx.x;
    if (tid < 256) {
        unsigned long long key = 0xFFFFFFFFFFFFFFFFull;
        if (tid < e) {
            const unsigned lo = (unsigned)(off[tid] + 0.5f);
            const unsigned hi = (unsigned)(off[tid + 1] + 0.5f);
            const unsigned c = (hi > lo) ? (hi - lo) : 0u;
            const unsigned rs = res_slot[tid];
            const bool resident = (rs < (unsigned)k && res_expert[rs] == (unsigned)tid);
            if (!resident && c > 0u) key = ((unsigned long long)c << 32) | (unsigned)tid;
            cpu_flag[tid] = 0u;
        }
        keys[tid] = key;
    }
    __syncthreads();
    for (int k2 = 2; k2 <= 256; k2 <<= 1) {
        for (int j = k2 >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const unsigned long long a = keys[tid];
                    const unsigned long long b = keys[ixj];
                    const bool asc = ((tid & k2) == 0);
                    if (asc ? (a > b) : (a < b)) {
                        keys[tid] = b;
                        keys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        int valid = 0;
        for (int i = 0; i < 256; ++i) {
            if (keys[i] == 0xFFFFFFFFFFFFFFFFull) break;
            ++valid;
        }
        int gpu_n = (valid < g_gpu) ? valid : g_gpu;
        const int cpu_n = valid - gpu_n;
        for (int i = 0; i < cpu_n; ++i) {
            const unsigned ex = (unsigned)(keys[i] & 0xFFFFFFFFull);
            cpu_flag[ex] = 1u;
        }
        for (int i = 0; i < g_gpu; ++i) {
            stream_list[i] = (i < gpu_n)
                                 ? (unsigned)(keys[cpu_n + i] & 0xFFFFFFFFull)
                                 : 0xFFFFFFFFu;
        }
    }
}
