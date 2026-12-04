//! **调度政策**：准入与相位 —— **两个互不耦合的状态机**（纯数据/纯函数）。
//!
//! # 为什么单独成文件
//!
//! 准入（"谁能进"）与相位（"这一拍谁跑"）是**两件事**，混在 `schedule()` 里会互相
//! 污染判据（历史教训：三套"谁该走"的判据，见 store 设计卷 §30）。本模块：
//!
//! - **零 I/O、零设备、零引擎类型**（只 `use std`）—— 单测不需要卡；
//! - **事实全部由外部注入**：每次调用把 `StoreFacts`（store 的池/层账）与
//!   `&[TurnFacts]`（引擎的活跃/队首事实）传进来；本模块**不查**任何全局/单例；
//! - **状态机只记自己的账**（会话守卫、退避时刻、时间片游标），不碰会话/KV/GDN。
//!   内存是否够由 store 的 `plan_admission` 判；本模块不再算第二套容量。
//!
//! # 两个状态机
//!
//! ```text
//! ┌─────────────── Admission（准入）───────────────┐   ┌────────── PhaseSched（相位）──────────┐
//! │ 输入: StoreFacts + 队首/活跃 TurnFacts           │   │ 输入: &[TurnFacts]（相位/欠账）        │
//! │ 状态: 会话守卫 / 退避表(页账在 store Grant)     │   │ 状态: rr 游标 / 距上一片 prefill 的拍数 │
//! │ 输出: Admit | Hold | Reject{reason,retry_after}  │   │ 输出: Plan{kind, turn}                 │
//! │ 律: A1..A4（见下）                               │   │ 律: P1..P4（见下）                     │
//! └──────────────────────────────────────────────────┘   └────────────────────────────────────────┘
//! ```
//!
//! 两者的唯一共同输入是 `TurnFacts` 的**只读快照**；**没有共享可变状态**。
//!
//! # 不变式
//!
//! ## 准入（Admission）
//! - **A1 单一放行口**：引擎先问本模块 `decide_slots`（槽位/同会话/退避），
//!   再问 store `plan_admission`（完整预算/腾位）；两边都 `Admit` 才启动。
//!   其它路径不得自行判定"容量够"。
//! - **A2 内存口径归 store**：租约/地板/腾位计划由 `plan_admission` /
//!   `ReservationLedger` 持有；本模块只读 `StoreFacts.in_flight_turns`，
//!   不再算第二套 `need_pages`。
//! - **A3 在跑者不受新人影响**：预留账满 ⇒ 新人 `Hold`/`Reject`，**绝不**驱逐/收缩
//!   已在跑的 turn（"实质性进展"底线）。
//! - **A4 拒绝可行动**：必带 `Reason`（内存/槽位/会话/排队超时）+ `retry_after_ms`。
//!
//! ## 相位（PhaseSched）
//! - **P1 在位者 ITL 上界**：每 [`SLICE_EVERY`] 拍 decode 之后**至多**插一片
//!   prefill；由此 `ITL_A ≤ solo_ITL + slice_ms / (SLICE_EVERY + 1)`（可写成门）。
//!   节奏是**内核常数**（2026-11-16 用户裁决）；操作员没有旋钮。
//! - **P2 一片一个 turn**：prefill 片 = **引擎的正常一步**（`prefill_chunk` ∩
//!   剩余，含块长/页对齐规则），一次只喂一个；片长**不在本模块**（一处口径）。
//! - **P3 批优先**：全活跃都在 gen 且批位够 ⇒ `BatchDecode`（权重摊薄）；
//!   相位混合 ⇒ 单动作（批门要求同相位，不许硬拼）；
//! - **P4 公平**：prefill 新 owner 按 **SJF-remaining + cache-hit + aging**
//!   （非抢占；owner 跑完 prefill 才换人）；gen 挑 round-robin。
//!
//! # 与引擎的接线（2026-11-18 现行）
//!
//! ```text
//! schedule:
//!   decide_slots(store_facts, head, now)        // 先判槽位/会话/退避
//!   store.plan_admission(floor, ctx, ...)       // 再纯 dry-run，判完整预算/腾位
//!     ├ Admit    -> store.commit_admission(实际值) -> start
//!     ├ EvictThen-> engine 执行 plan_need/swap -> 重新 plan
//!     └ Queue/Reject -> 留队/出队 + 事件
//! 每拍执行:
//!   match phase.next(&actives, batch_ok, Instant::now()) { Some(Plan{..}) => 发对应 StepAction, None => Idle }
//! ```

use std::collections::{BTreeMap, BTreeSet};

// ===========================================================================
// §1 静态几何（boot 派生一次；由引擎注入）
// ===========================================================================

/// 调度几何（**静态**；改这些必须重启引擎 —— 与配置链同律）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// 池页宽（token/页；现役 32）
    pub page: usize,
    /// 批位上限（`[runtime] max_batch`；1 = 串行）
    pub max_batch: usize,
    /// GDN 状态格数（每条活跃 turn 占一格）
    pub gdn_slots: usize,
    /// 超卖两扇门都开（`select_decode ∧ select_partial`）
    pub oversub: bool,
    /// 超卖档：每条 turn 的设备工作集页数（`ceil(workspace_per_req / page)`）
    pub workspace_pages: usize,
    /// 超卖档：本拍 prefill chunk 页数（`ceil(prefill_chunk / page)`）
    pub chunk_pages: usize,
    /// 池保留页（增长/腾挪余量；几页级，**不是**按比例）
    pub reserve_pages: usize,
    // **`slice_every` / `slice_tokens` 已删**（2026-11-16 用户裁决 B）：
    // 相位节奏收成内核常数 [`SLICE_EVERY`]，片长归引擎的正常 prefill 步
    // （`prefill_chunk` ∩ 剩余）—— 旧键读两次是两套规范。
    // **公平性三旋钮已删**（2026-11-16 用户裁决）：一轮在 submit 时就按
    // 「上下文 + 本请求输出上限」预留整份预算（`TurnFacts::max_new`），
    // 装不下即拒/排队 ⇒ 在跑者天然不被新人挤占，不需要"给新人留头寸"/
    // "在位者最小生成量"/"队列上限"这三个补丁旋钮。
    // 2026-11-17 裁决 A："本请求输出上限" = 请求 max_tokens（被 `max_generation_length`
    // 与窗口夹过），**不是**整档 cap —— 后者会把近窗 prompt 挤出准入。
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            page: 32,
            max_batch: 1,
            gdn_slots: 1,
            oversub: false,
            workspace_pages: 0,
            chunk_pages: 0,
            reserve_pages: 8,
        }
    }
}

// ===========================================================================
// §1.5 **可回收余量（单源算式）**
// ===========================================================================

/// 余量里的**安全边**（页）。很小 —— 它只是给"计划与执行之间的漂移"留的。
///
/// 为什么不能大：每多 1 页 = 少 32 tok 的**可用上下文**（超卖档的密集区间
/// 直接跟着缩）；旧式在这里多扣一个 `workspace`（1024 页）直接把密集区间
/// 从 47.7k 压到 37.4k（2026-10-27 实测定谳）。
pub const RECLAIM_SAFETY_PAGES: usize = 8;

/// **池回收余量（页）—— 单源算式**。
///
/// # 谁用（必须只有这两处）
///
/// 1. `exec/coverage.rs::reconcile_residency` 的**懒沉**门槛
///    （池空闲 ≥ 余量 ⇒ 本轮不沉，整链常驻）；
/// 2. `scheduler.rs::plan_prefix_reuse` 的**命中面裁剪**
///    （`命中块 ≤ 池 − 余量`）。
///
/// 两处各算一套 = 2026-10-27 立案的缺陷 P1-2：懒沉按 `chunk + 8` 算，命中面
/// 却按 `chunk + workspace + 2` 算 ⇒ 同一个"池还剩多少能用"得到两个答案。
/// 后果（2026-10-28 实测，`ws=32768` 档的 22.9k prompt）：
/// `命中面 716 块 > 池可容 402（池 1492 − 新写/工作集 1090）⇒ 裁到 256 块`
/// ⇒ 6.5k token 白重算。
///
/// # 判据（为什么只有 `chunk + 安全边`）
///
/// turn 起始 `execute_begin` **一次性**回灌命中面 ⇒ 峰值驻留 =
/// **命中面 + 本 chunk 新写**。工作集（`sink`/`recent`/`top-k`）是命中面的
/// **子集** —— 它们本来就要常驻，不是额外开销，扣第二遍就是白丢容量。
/// 工作集 + 驻留尾装不装得下，由 boot 侧独立校验（见 `boot_pool_floor`），
/// 不靠这里重复扣。
///
/// `chunk_pages` = `ceil(prefill_chunk / page)`（调用方算好传入，避免两处
/// 对 `div_ceil` 的口径再分家）。
pub fn reclaim_margin(chunk_pages: usize) -> usize {
    chunk_pages.max(1) + RECLAIM_SAFETY_PAGES
}

/// **前缀命中面是否需要按池余量裁剪**（纯函数，单源）。
///
/// `max_hit = cap - reclaim_margin(chunk)` 是给「命中面之外还要新写一个
/// 完整 chunk」留的余量。但 turn 起点分配目标 = **整条 prompt**：
/// 只要 `prompt_pages <= cap`，命中面 + 尾部新写就装得下，不需要裁。
/// 32k 满池命中（Spark 实测：1009 块命中 / target 1010 / free 1）若仍按
/// `max_hit` 裁到 984，会额外要 26 个新槽并把启动打爆。
///
/// 只有 prompt 本身超过池容量（测试小池 / 超卖档）才需要裁剪；超卖档
/// 走懒回灌（`lazy_stage`），同样不适用本余量。
pub fn prefix_hit_needs_cap(
    lazy_stage: bool,
    m_raw: usize,
    max_hit: usize,
    prompt_pages: usize,
    cap: usize,
) -> bool {
    !lazy_stage && m_raw > max_hit && prompt_pages > cap
}

/// **懒回灌待回灌项的下标判据**（纯函数;单源）。
///
/// 命中面里只回灌「起点视图要读的那一批」：`sink 块` ++ `recent 窗`。
///
/// ⚠️ **上界 `i < m` 不是可选项**（2026-10-28 实测 500）：
/// `reuse_face` 会把复用面 `m` 裁到「**有 GDN 快照的边界**」（尾块重算 / 无快照
/// 边界），而 `m < matched_blocks` —— 命中块清单来自整条匹配面，尾部那些块
/// **不在本 turn 的会话块表里**（`block_table = chain[..m]`）。若它们恰好已下沉
/// 到宿主（超池后的必然态），就会混进回灌清单 ⇒ 段边界回灌写表时
/// `回灌下标 m 越界(表长 m)` 整发 500。
///
/// 现场：代码 review 任务、上下文 29.2%/262k(≈76.5k tok，刚好跨过池 76.4k)、
/// 第 5 轮 read 后报错。
#[inline]
pub fn lazy_pending_keep(i: usize, m: usize, sink_blocks: usize, recent_lo: usize) -> bool {
    i < m && (i < sink_blocks || i >= recent_lo)
}

// ===========================================================================
// §2 外部注入的事实（只读快照）
// ===========================================================================

/// **store 的账**（唯一内存事实源；引擎每拍注入，不许自己反推）
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreFacts {
    /// 设备池空闲页（`nb − 已占`）
    pub free_pages: usize,
    /// 设备池里"可回收的缓存页"（非活跃、非预留；可被驱逐/下沉）
    pub cache_pages: usize,
    /// 准入账已预留页（store 侧 `ReservationLedger` 的**准入面批准总量**）
    pub reserved_pages: usize,
    /// 在册 turn 数（store 侧 grant 的 turn 去重；槽位策略用）
    pub in_flight_turns: usize,
    /// 宿主层空闲页（超卖档的下沉腿；不超卖档 = 0 也无妨）
    pub host_free_pages: usize,
    /// 宿主层**已驻留**页（超卖档；只作**同前缀复用**的可用性判据）。
    ///
    /// 为什么需要:超卖档的"要下沉多少页"(`TurnFacts::offload_pages`)按
    /// **整条链 − 设备工作集**算；但前缀命中时这些块**已经在宿主持有同一份内容**
    /// (同前缀 ⇒ 同块身份)。只看 `host_free` 会把它们**双算** ⇒ 第二个 255k
    /// 追问被 `no_memory` 拒（2026-10-28 实测:首个 255k 请求成功、同文档追问 429）。
    pub host_used_pages: usize,
    /// 磁盘层空闲页（0 = 无磁盘腿）
    pub disk_free_pages: usize,
}

impl StoreFacts {
    /// 设备侧"可支配页" = 空闲 + 可回收缓存 − 保留（饱和减）
    pub fn usable_pages(&self, reserve: usize) -> usize {
        (self.free_pages + self.cache_pages).saturating_sub(reserve)
    }
}

/// 一条 turn 的只读事实（队首或活跃；引擎注入）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurnFacts {
    pub turn: u64,
    pub session: u64,
    /// prompt token 数（已 tokenize）
    pub prompt_tokens: usize,
    /// **已驻留会话前缀**（`cached_hit`；0 = 无复用）。
    ///
    /// 准入/封顶必须把这段当作"已在池里"而不是再要一份：
    /// 旧算式把 `session_held` 与全量 ctx 地板相加，128k 会话每轮都被
    /// 双算，最终把 `max_new` 压到 0 并拒掉明明放得下的请求
    /// （2026-11-13 真机 turn5：ctx 133597 + 已驻留 131904 ⇒ 4175+4122 > 8192）。
    pub cached_tokens: usize,
    /// 本 turn 生成预算（含预算收缩前的请求值）
    pub max_new: usize,
    /// 已喂入的 prompt token 数（prefill 进度；= prompt_tokens 即进 gen）
    pub fed: usize,
    /// 已产出 token 数（gen 进度）
    pub out_len: usize,
    pub phase: PhaseSz,
    /// 投机档（depth > 0）—— 批门要求无投机
    pub spec: bool,
}

/// 相位（**事实**，不是决策）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSz {
    /// `fed < prompt_tokens`
    Prefill,
    /// `fed == prompt_tokens`，正常 decode
    Gen,
    /// 投机轮（verify/spec）
    Spec,
}

impl TurnFacts {
    /// 复用的会话前缀（不超过 prompt 本身）。
    pub fn reusable_prefix(&self) -> usize {
        self.cached_tokens.min(self.prompt_tokens)
    }

    /// **本 turn 真正需要新进设备的 prompt 段**（总 prompt − 已驻留前缀）。
    pub fn incremental_prompt(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.reusable_prefix())
    }

    /// **超卖档：需要沉到宿主/磁盘的页数**（= 全量 ctx − 设备工作集）。
    /// 非超卖 = 0（全量驻留，不沉）。
    pub fn offload_pages(&self, l: &Limits) -> usize {
        if !l.oversub {
            return 0;
        }
        let total = self.prompt_tokens.saturating_add(self.max_new);
        let resident = l
            .workspace_pages
            .saturating_add(l.chunk_pages)
            .saturating_mul(l.page.max(1));
        total.saturating_sub(resident).div_ceil(l.page.max(1))
    }

    /// 距 prompt 灌完还差多少 token（0 = 已进 gen）
    pub fn prefill_left(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.fed)
    }

    /// **A2 预留口径**：本 turn 需要多少设备页。
    ///
    /// `max_new` = **本 turn 的输出预算**（submit 时取请求 max_tokens，被
    /// `max_generation_length` 与上下文窗口夹过；2026-11-17 裁决 A），不再有"按剩余
    /// 空间反推封顶"这一步 —— 装不下就是装不下（准入拒/排队），绝不把在跑
    /// 者的预算切一块给新人。
    pub fn need_pages(&self, l: &Limits) -> usize {
        if l.oversub {
            // 超卖：只驻工作集 + 本拍 chunk（生成预算不额外占设备）
            l.workspace_pages + l.chunk_pages
        } else {
            // 不超卖：**新增链段**（未驻留 prompt + 生成预算）必须驻留；
            // 已驻留前缀在 `session_held` 里，不能再要一份。
            let tokens = self.incremental_prompt().saturating_add(self.max_new);
            tokens.div_ceil(l.page.max(1)).max(1)
        }
    }
}

// ===========================================================================
// §3 准入状态机（Admission）
// ===========================================================================

/// 容量快照（诊断/门用；一次判定的中间结果，纯值）
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    /// 槽位上限 = `min(max_batch, gdn_slots)`（并发唯一真源 = gdn_slots）
    pub n_slots: usize,
    /// 内存上限（当前事实下还能再进几个同尺寸 turn）
    pub n_mem: usize,
    /// 实际放行上限 = `min(n_slots, n_mem, 活跃+已预留的余额)`
    pub n_eff: usize,
    /// 设备池已用页（含预留）
    pub used_pages: usize,
    /// 设备池可支配页
    pub usable_pages: usize,
    /// 在跑 turn 里最大的一份预留页（诊断；页账仍以 store 单源为准）
    pub largest_running_pages: usize,
}

/// 拒绝原因（**必须可行动**；服务面据此翻 429/409 + `Retry-After`）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// 槽位满（批位/GDN 格/请求上限）
    NoSlot,
    /// 设备内存不足（不超卖：Σctx；超卖：工作集 × N）
    NoMemory {
        need_pages: usize,
        free_pages: usize,
    },
    /// 同会话已有活跃/排队 turn（引擎不变量；服务面应已串行）
    SessionBusy,
    /// 排队超时（服务面按 `retry_after_ms` 退避）
    QueueTimeout { waited_ms: u64 },
}

impl Reason {
    /// 稳定的机器可读标签（进日志/JSON；**不许**用 `Debug` 当协议）
    pub fn code(self) -> &'static str {
        match self {
            Reason::NoSlot => "no_slot",
            Reason::NoMemory { .. } => "no_memory",
            Reason::SessionBusy => "session_busy",
            Reason::QueueTimeout { .. } => "queue_timeout",
        }
    }
}

/// 准入判决
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// 放行（引擎：借 GDN 行 + 长块链 + 入活跃）
    Admit,
    /// 留队首（下一拍再判；**不算失败**）
    Hold,
    /// 拒绝（出队 + 事件；服务面翻 429 + `Retry-After`）
    Reject { reason: Reason, retry_after_ms: u32 },
}

/// 准入状态机
///
/// **页账不在这里**：`reserved_pages`/`in_flight_turns` 由 store 的
/// `ReservationLedger` 注入 `StoreFacts`；本状态机只保留会话守卫与退避。
#[derive(Debug, Default)]
pub struct Admission {
    /// 会话 → 在场 turn（同会话并发守卫；值 = turn id）
    sess_turn: BTreeMap<u64, u64>,
    /// 退避表：会话 → 最近一次拒绝时刻（毫秒；防打摆子）
    backoff: BTreeMap<u64, u64>,
    /// 已放行的 turn 集合（幂等；重复 `Admit` 不允许）
    once: BTreeSet<u64>,
}

impl Admission {
    pub fn new() -> Self {
        Self::default()
    }

    /// **本轮生成预算**（token；2026-11-16 用户裁决）。
    ///
    /// 不再"按剩余空间反推封顶"：预算在 submit 时定死 = `min(max_generation_length,
    /// max_context_length − prompt)`，由 [`TurnFacts::max_new`] 带进 store `plan_admission`。
    /// **本函数只作诊断/历史对照**；生产放行由 store plan 决定，不切在跑者份额。
    ///
    /// `running` = 活跃 turn（它们已占预留）；`incoming` = 待判 turn。
    pub fn capacity(
        &self,
        l: &Limits,
        s: &StoreFacts,
        running: &[TurnFacts],
        incoming: &TurnFacts,
    ) -> Capacity {
        // **页账单源 = store**（`reserved_pages` 就是在跑 turn 的预留;不许再
        // 叠加 `running` 的 need —— 那会双算（本骨架第一版就踩了,测试抓到））。
        let used_pages = s.reserved_pages;
        let usable = s.usable_pages(l.reserve_pages);
        let n_slots = l.max_batch.min(l.gdn_slots).max(1);
        // 预留 = 整份预算（prompt 新增段 + 生成预算）；不再有"按剩余反推"。
        let per_turn = incoming.need_pages(l).max(1);
        let n_mem = if !l.oversub {
            usable / per_turn
        } else {
            // 超卖档：设备工作集之外的空间要落宿主/磁盘 ⇒ 两腿取小
            let offload = incoming.offload_pages(l).max(1);
            let n_host = (s.host_free_pages.saturating_add(s.disk_free_pages)) / offload;
            (usable / per_turn).min(n_host)
        };
        // `running` 的用途 = 诊断（最大在跑 turn 的尺寸;门/日志读）
        let largest_running = running.iter().map(|t| t.need_pages(l)).max().unwrap_or(0);
        glue(capacity_result(
            n_slots,
            n_mem,
            used_pages,
            usable,
            largest_running,
        ))
    }

    /// **生产放行判定**：只做槽位/同会话/退避；内存是否够由 store 的
    /// `plan_admission` 决定（scheduler 先调本函数，再 plan/commit）。
    pub fn decide_slots(
        &mut self,
        l: &Limits,
        s: &StoreFacts,
        head: &TurnFacts,
        now_ms: u64,
    ) -> Verdict {
        // ① 同会话守卫（引擎不变量：同会话两 turn 会共享 KV/GDN = 互踩）
        // **只排队，不拒绝**：唯一允许拒服务的是资源不足；同会话串行是
        // 调度顺序，不是失败。等前一个 turn 收口后本 turn 自然放行。
        if let Some(t) = self.sess_turn.get(&head.session) {
            if *t != head.turn {
                return Verdict::Hold;
            }
        }
        // ② 槽位（并发上限 = min(max_batch, gdn_slots)）
        let n_slots = l.max_batch.min(l.gdn_slots).max(1);
        if s.in_flight_turns >= n_slots {
            return Verdict::Hold;
        }
        // ③ 退避（同会话刚被拒过 ⇒ 本拍不重判）
        if let Some(ts) = self.backoff.get(&head.session) {
            if now_ms.saturating_sub(*ts) < 200 {
                return Verdict::Hold;
            }
        }
        Verdict::Admit
    }

    /// **测试/诊断专用**：旧的“槽位 + 容量”判决，保留为历史对照。
    /// 生产路径走 [`Self::decide_slots`] + store `plan_admission`。
    #[cfg(test)]
    pub fn decide(
        &mut self,
        l: &Limits,
        s: &StoreFacts,
        running: &[TurnFacts],
        head: &TurnFacts,
        now_ms: u64,
    ) -> Verdict {
        // ① 同会话守卫（同 decide_slots：串行 = 排队，不是拒绝）
        if let Some(t) = self.sess_turn.get(&head.session) {
            if *t != head.turn {
                return Verdict::Hold;
            }
        }
        // ② 槽位 / 预算装得下吗（**整份预算**：上下文 + 最大输出长度）
        let cap = self.capacity(l, s, running, head);
        let need = head.need_pages(l);
        if need > cap.usable_pages {
            return Verdict::Reject {
                reason: Reason::NoMemory {
                    need_pages: need,
                    free_pages: cap.usable_pages,
                },
                retry_after_ms: 1000,
            };
        }
        // **超卖档：宿主/磁盘腿**（被挤出去的上下文必须有地方落）
        if l.oversub {
            let off = head.offload_pages(l);
            // **宿主腿**:空闲 + **已驻留** 都算可用 —— 前缀命中的块在宿主里
            // 已经是同一份内容(`offload_pages` 按整链算 ⇒ 不加上就双算)。
            // 真放不下时 store 的下沉会响亮 `Exhausted`(不静默),所以这里不必保守到拒。
            let host = s
                .host_free_pages
                .saturating_add(s.host_used_pages)
                .saturating_add(s.disk_free_pages);
            if off > host {
                return Verdict::Reject {
                    reason: Reason::NoMemory {
                        need_pages: off,
                        free_pages: host,
                    },
                    retry_after_ms: 1000,
                };
            }
        }
        if s.in_flight_turns >= cap.n_slots {
            return Verdict::Hold; // 槽满但内存够 ⇒ 排队（不是失败）
        }
        // ③ 退避（同会话刚被拒过 ⇒ 本拍不重判，避免同一拍反复出队/入队）
        if let Some(ts) = self.backoff.get(&head.session) {
            if now_ms.saturating_sub(*ts) < 200 {
                return Verdict::Hold;
            }
        }
        Verdict::Admit
    }

    /// 引擎在**真正起 turn 后**回报（会话守卫/幂等；页账由 store grant 记）。
    pub fn note_started(&mut self, t: &TurnFacts) {
        if self.once.insert(t.turn) {
            self.sess_turn.insert(t.session, t.turn);
        }
    }

    /// 引擎在 turn 终了（complete/abandon/拒）后回报（会话守卫归还）。
    pub fn note_finished(&mut self, turn: u64) {
        self.once.remove(&turn);
        self.sess_turn.retain(|_, t| *t != turn);
    }

    /// 记账拒绝（供退避用；服务面/引擎在拒时调用）。
    pub fn note_rejected(&mut self, session: u64, now_ms: u64, reason: Reason) {
        let _ = reason;
        self.backoff.insert(session, now_ms);
    }

    pub fn in_flight(&self) -> usize {
        self.once.len()
    }
}

/// 小工具：把中间量装进 [`Capacity`]（保持结构体字段全显式）
fn capacity_result(
    n_slots: usize,
    n_mem: usize,
    used_pages: usize,
    usable_pages: usize,
    largest_running_pages: usize,
) -> Capacity {
    Capacity {
        n_slots,
        n_mem,
        n_eff: n_slots.min(n_mem),
        used_pages,
        usable_pages,
        largest_running_pages,
    }
}

/// 恒等（占位：保留"结果必须过一处构造"的形状，便于后续加审计）
fn glue(c: Capacity) -> Capacity {
    c
}

// ===========================================================================
// §4 相位状态机（PhaseSched）
// ===========================================================================

/// **时间片节奏（内核常数）**：每 `SLICE_EVERY` 拍 decode 之后**至多**插一片
/// prefill（= 在位者 ITL 上界的实现）；慢 decode 由 [`PREFILL_INTERVAL_MS`]
/// 再兜底提前。
///
/// 2026-11-29 C2 复测（单 3090 Ti / 2.6k 新请求 / 片长 256）：
/// - 2 拍：A while-B **24.6 t/s**、during p50 **152.6ms**、B TTFT 2.28s；
/// - 4 拍：A while-B **55.9–61.3 t/s**、during p50 **32.1–32.8ms**、
///   B TTFT **2.65–2.73s**（一次外部负载下 3.8s）。
///   ⇒ 短 prefill 选 4 拍：A 的典型间隔回到 solo 水平，B TTFT 只涨 ~0.4s；
///   片长仍由 [`PREFILL_SLICE_TOKENS`] 限。
///
/// **长 prefill 改用 2 拍**（`remaining > PREFILL_LONG_REMAINING`）：8.8k
/// prompt 若也走 4 拍，B TTFT 会被 decode 配额拉到 20s 级；长请求的片数多，
/// 每片少给 2 拍 decode 换 TTFT，短请求仍享受 4 拍平滑。
pub const SLICE_EVERY: usize = 4;
/// 长 prefill（剩余 > [`PREFILL_LONG_REMAINING`]）的 decode 拍数。
pub const SLICE_EVERY_LONG: usize = 2;
/// 短/长 prefill 的分界（token；剩余大于它走 [`SLICE_EVERY_LONG`]）。
pub const PREFILL_LONG_REMAINING: usize = 4096;

/// **时间预算兜底（ms）**：自上一片 prefill **完成**起，若在位 decode 的拍数还没到
/// [`SLICE_EVERY`]，但墙钟已经过去这么久，就提前插下一片。
///
/// 为什么需要它：`SLICE_EVERY` 是“拍数”，同样的 4 拍在 AL 高时可能是
/// 120ms，在降级/长 ctx 时可能是 300ms。只按拍数会让第二个请求的 TTFT
/// 被第一个请求的 decode 速度拖长（实测同一 C2 配方 B 墙钟 2.6–4.0s）。
/// 时间兜底把上界重新钉到墙钟：快 decode 仍走 4 拍（不抢在位者），
/// 慢 decode 提前插片（第二个请求的 TTFT 不随 AL 漂移）。
///
/// 这是引擎常数：100ms 由 prefill 片本身 ~120–146ms + 一拍 decode
/// 的 C2 余量反推；不是操作员旋钮。
pub const PREFILL_INTERVAL_MS: u64 = 100;

/// **缓存命中/同会话追问的 prefill 优先级加成**（2026-11-28 用户裁决）：
/// 追问的 prefill 通常极短（prefix cache），先跑完先 decode 对交互体验最好。
/// 只影响 **选新 owner** 的排序，不抢占当前 owner（避免 prefill 串台）。
pub const PREFILL_CACHE_PRIORITY: u32 = 2;

/// **aging 粒度**：一个 pending prefill 每等 `PREFILL_AGING_SLICES` 次
/// prefill 决策，有效优先级 +1（防持续短请求把长 prompt 饿死）。
pub const PREFILL_AGING_SLICES: u32 = 4;

/// aging 上限（避免无限插队；达到后仍按剩余长度排序）。
pub const PREFILL_AGING_MAX: u32 = 4;

/// **有 gen 在跑时的 prefill 片长上限**（2026-11-28 用户裁决 C2）。
///
/// 没有 gen 时 prefill 用满 `prefill_chunk`（TTFT 优先）；
/// 有 gen 时每片 ≤ 此值。2026-11-29 实测（单 3090 / 2.6k）：256 tok 片
/// **120–146ms**、128 tok 片 **64ms**；128 片数翻倍 ⇒ B TTFT 2.7→5.1s，
/// 192 也更差（总 decode 配额随片数增加）⇒ **256 是折中点**。
/// 引擎常数（不设旋钮）：操作员既算不出也不该算 —— 与 `SLICE_EVERY` 同律。
pub const PREFILL_SLICE_TOKENS: usize = 256;

/// 本拍 prefill 的**块长上限**：有 gen 时 `min(prefill_chunk, PREFILL_SLICE_TOKENS)`，
/// 无 gen 时用满 `prefill_chunk`。调度器把它交给 `prefill_step_chunk_msg`。
pub fn prefill_cap(prefill_chunk: usize, has_gen: bool) -> usize {
    let chunk = prefill_chunk.max(1);
    if has_gen {
        chunk.min(PREFILL_SLICE_TOKENS)
    } else {
        chunk
    }
}

/// 本拍动作（**只表达"谁/什么相位"**；片长/设备派生量留给引擎）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 灌一片 prefill（片长 = 引擎的正常一步：`prefill_chunk` ∩ 剩余）
    Prefill,
    /// 单行 decode
    Decode,
    /// 多行 decode（批；`batch_ok` 由引擎按硬件/投机/选择层事实注入）
    BatchDecode,
}

/// 本拍计划
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kind: Kind,
    /// 目标 turn（BatchDecode = 0，表示"全部可批的 gen 行"）
    pub turn: u64,
}

/// 相位状态机
#[derive(Debug, Default)]
pub struct PhaseSched {
    /// 距上一片 prefill 的 decode 拍数（P1）
    decodes_since_slice: usize,
    /// gen 相位 round-robin 游标（P4）
    rr: usize,
    /// 上一拍挑中的 turn（同优先级时轮转用；0 = 无）
    last: u64,
    /// **prefill 独占 owner**（并发档）：一个 turn 的 prefill 从首片到末片
    /// 连续跑完，才允许另一个 pending turn 开始 prefill。
    ///
    /// 为什么不是"逐片轮转/抢占"：多个 prefill 共用一个 session 图的输入槽 /
    /// FI 表 / 末块 logits 面；逐片交替会让两个 turn 的 prefill 状态串台
    /// （实测：同 prompt 两路 greedy 首 token 后即分叉，AL 3.23→2.1）。
    /// decode 仍可并发；只有 prefill 串行化，单 turn 路径零变化。
    /// **新 owner** 按 SJF-remaining + cache-hit + aging 选；高优先级不抢占。
    prefill_owner: Option<u64>,
    /// **pending prefill 的等待计数**（key = turn id；每次 prefill 决策给
    /// 未选中的 pending +1、选中的清零）。aging 用；不跨 turn 生命周期。
    prefill_wait: std::collections::HashMap<u64, u32>,
    /// 上一片 prefill **完成**的墙钟时刻（时间预算兜底；`None` = 当前没有
    /// prefill 欠账）。只由本机读写，decision 仍是“谁跑/何时插片”。
    last_prefill_at: Option<std::time::Instant>,
    /// 上一拍发出的 prefill 是否尚未在下一拍确认完成。prefill 的墙钟必须
    /// 从**执行完**起算，不能从发出决策时起算（否则 prefill 自身 ~140ms
    /// 会让下一拍立即再次命中时间预算 ⇒ 连续 prefill 饿死 decode）。
    prefill_in_flight: bool,
}

impl PhaseSched {
    pub fn new() -> Self {
        Self::default()
    }

    /// **本拍计划**（纯函数 + 两个游标；`batch_ok` = 引擎的批门外因，
    /// 如 TP/选择层/投机/带图 turn —— 本模块不判断这些，只接受一个布尔）。
    ///
    /// **片长不在这里**：prefill 片 = 引擎的正常一步（`prefill_chunk` ∩ 剩余，
    /// 含块长/页对齐规则）。本机只决定**谁跑**与**何时插片** —— 一处口径。
    pub fn next(
        &mut self,
        actives: &[TurnFacts],
        batch_ok: bool,
        now: std::time::Instant,
    ) -> Option<Plan> {
        if actives.is_empty() {
            self.prefill_owner = None;
            self.prefill_wait.clear();
            self.last_prefill_at = None;
            self.prefill_in_flight = false;
            return None;
        }
        // 上一拍是 prefill：本拍才拿到它的完成时刻（prefill 自身耗时不
        // 计入 decode 配额，否则会连续插片把在位者冻住）。
        if self.prefill_in_flight {
            self.last_prefill_at = Some(now);
            self.prefill_in_flight = false;
        }
        // 相位分类
        let gen: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase != PhaseSz::Prefill)
            .collect();
        let pending: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase == PhaseSz::Prefill)
            .collect();
        if pending.is_empty() {
            self.prefill_owner = None;
            self.prefill_wait.clear();
            self.last_prefill_at = None;
            self.prefill_in_flight = false;
        }

        // P3:全 gen ⇒ 批（批本身就是"人人前进"，不受时间片约束）。
        // 行数（min(活跃, max_batch)）由引擎按自己的几何闸——本机只说"该批"。
        if pending.is_empty() {
            if gen.len() >= 2 && batch_ok {
                self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
                self.last = 0;
                return Some(Plan {
                    kind: Kind::BatchDecode,
                    turn: 0,
                });
            }
            let tid = self.pick_gen(&gen);
            self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
            self.last = tid;
            return Some(Plan {
                kind: Kind::Decode,
                turn: tid,
            });
        }

        // 有 prefill 欠账：没有 gen 可跑 ⇒ prefill **独占**（不切片）。
        // 判据：切片只为"保护在位者"；没有在位者时切片只会白拉长自己的 TTFT
        // （真机实测 106→638ms，2026-10-20）。
        if gen.is_empty() {
            let t = self.pick_prefill_owned(&pending);
            self.decodes_since_slice = 0;
            self.prefill_in_flight = true;
            self.last = t.turn;
            return Some(Plan {
                kind: Kind::Prefill,
                turn: t.turn,
            });
        }

        // P1：每 `every` 拍 decode 之后插一片；若拍数没到但墙钟
        // 已经超过 [`PREFILL_INTERVAL_MS`]，也提前插片（时间预算兜底）。
        // `every` 按**当前/下一个 owner** 的剩余长度选：短 prefill 4 拍（A 平滑），
        // 长 prefill 2 拍（B TTFT 不被 decode 配额拖爆）。用 owner 而不是
        // “全部 pending”：否则等在后排的短请求会把长 owner 的节奏也改成 4 拍。
        let pacing = self
            .prefill_owner
            .and_then(|id| pending.iter().find(|t| t.turn == id).copied())
            .unwrap_or_else(|| {
                pending
                    .iter()
                    .min_by_key(|t| (t.prefill_left(), t.turn))
                    .copied()
                    .expect("pending 非空")
            });
        let every = if pacing.prefill_left() > PREFILL_LONG_REMAINING {
            SLICE_EVERY_LONG
        } else {
            SLICE_EVERY
        };
        let interval_due = self.decodes_since_slice > 0
            && self.last_prefill_at.is_some_and(|t| {
                now.saturating_duration_since(t)
                    >= std::time::Duration::from_millis(PREFILL_INTERVAL_MS)
            });
        if self.decodes_since_slice >= every || interval_due {
            let t = self.pick_prefill_owned(&pending);
            self.decodes_since_slice = 0;
            self.prefill_in_flight = true;
            self.last = t.turn;
            return Some(Plan {
                kind: Kind::Prefill,
                turn: t.turn,
            });
        }

        // 否则 decode（相位混合时批门不成立 ⇒ 单行）
        let tid = self.pick_gen(&gen);
        self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
        self.last = tid;
        Some(Plan {
            kind: Kind::Decode,
            turn: tid,
        })
    }

    /// prefill owner 选择：owner 仍在 pending 就继续；否则按
    /// **SJF-remaining + cache-hit 优先 + aging** 挑新 owner（2026-11-28 裁决）。
    ///
    /// 非抢占：owner 一旦选定就跑到 prefill 完成（多个 prefill 共用一个
    /// session 图输入槽/FI 表，逐片换人会串台，旧实测 AL 3.23→2.1）。
    /// 高优先级/aging 只影响**下一个 owner**，不打断当前 owner。
    fn pick_prefill_owned<'a>(&mut self, pending: &[&'a TurnFacts]) -> &'a TurnFacts {
        debug_assert!(!pending.is_empty(), "pick_prefill_owned: 空集不许进来");
        let keep = self
            .prefill_owner
            .and_then(|id| pending.iter().find(|t| t.turn == id).copied());
        let chosen = match keep {
            Some(t) => t,
            None => {
                let t = pick_prefill_sjf(pending, &self.prefill_wait);
                self.prefill_owner = Some(t.turn);
                t
            }
        };
        // 每次 prefill 决策：选中的清零（在推进），其余 +1（aging 账）。
        // 只保留 pending 的账，turn 离开自动清掉。
        let mut live = std::collections::HashSet::with_capacity(pending.len());
        for t in pending {
            live.insert(t.turn);
            let w = self.prefill_wait.entry(t.turn).or_insert(0);
            if t.turn == chosen.turn {
                *w = 0;
            } else {
                *w = w.saturating_add(1);
            }
        }
        self.prefill_wait.retain(|id, _| live.contains(id));
        chosen
    }

    /// P4:round-robin（跳过上一拍挑中的；单元素时直接返回其 turn id）。
    ///
    /// 返回 **turn id** 而不是引用:调用方紧接着要改自己的游标(借用不可交叠)。
    /// **全 gen 但本拍不能批**（spec 未就绪/有洞/降级）⇒ 取单 turn。
    ///
    /// 与 `next` 的 Decode 臂**同一套轮转律**（`pick_gen` + `decodes_since_slice`），
    /// 只是入口事实是「全 gen」（`next` 在 `batch_ok` 时直接返回 BatchDecode，
    /// 不带 turn）。S4：批/单的决策统一在 scheduler，本方法只服务「批不成」的
    /// 单 turn 回退。
    pub fn pick_decode_turn(&mut self, actives: &[TurnFacts]) -> Option<u64> {
        let gen: Vec<&TurnFacts> = actives
            .iter()
            .filter(|t| t.phase != PhaseSz::Prefill)
            .collect();
        if gen.is_empty() {
            return None;
        }
        let tid = self.pick_gen(&gen);
        self.decodes_since_slice = self.decodes_since_slice.saturating_add(1);
        self.last = tid;
        Some(tid)
    }

    fn pick_gen(&mut self, gen: &[&TurnFacts]) -> u64 {
        debug_assert!(!gen.is_empty(), "pick_gen: 空集不许进来（调用方已判）");
        if gen.len() == 1 {
            return gen[0].turn;
        }
        let n = gen.len();
        let mut i = self.rr % n;
        if gen[i].turn == self.last {
            i = (i + 1) % n;
        }
        self.rr = (i + 1) % n;
        gen[i].turn
    }
}

/// **prefill 排序键**：优先级降序 → 剩余升序 → turn id 升序。
///
/// - `priority = cache_hit * 2 + min(wait / AGING, AGING_MAX)`；
///   `cache_hit = cached_tokens > 0`（同会话追问/前缀命中）；
/// - `remaining = prompt_tokens - fed`（SJF；剩余最短先）。
fn prefill_rank(t: &TurnFacts, wait: u32) -> (std::cmp::Reverse<u32>, usize, u64) {
    let cache_hit = u32::from(t.cached_tokens > 0) * PREFILL_CACHE_PRIORITY;
    let aging = (wait / PREFILL_AGING_SLICES).min(PREFILL_AGING_MAX);
    let remaining = t.prompt_tokens.saturating_sub(t.fed);
    (std::cmp::Reverse(cache_hit + aging), remaining, t.turn)
}

/// 新 owner 选择：SJF-remaining + cache-hit + aging（见 [`prefill_rank`]）。
fn pick_prefill_sjf<'a>(
    pending: &[&'a TurnFacts],
    wait: &std::collections::HashMap<u64, u32>,
) -> &'a TurnFacts {
    debug_assert!(!pending.is_empty(), "pick_prefill_sjf: 空集不许进来");
    let mut best = pending[0];
    let mut best_key = prefill_rank(best, wait.get(&best.turn).copied().unwrap_or(0));
    for t in &pending[1..] {
        let key = prefill_rank(t, wait.get(&t.turn).copied().unwrap_or(0));
        if key < best_key {
            best = t;
            best_key = key;
        }
    }
    best
}

// ===========================================================================
// §5 单测（纯；零 GPU）
// ===========================================================================

/// 相位测试的默认墙钟：每次取当前时刻，短测试内不会触发
/// [`PREFILL_INTERVAL_MS`] 时间兜底（需要测时显式传基准时刻）。
#[cfg(test)]
fn now0() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 余量**单源**(P1-2):懒沉与命中面裁剪必须用同一份算式 —— 两处各算
    /// 一套就是"同一个池给出两个可用答案"(实测把 22.9k prompt 的复用面从
    /// 1420 块砍到 402 块)。这里钉住算式本身,防止再被某个调用点"顺手加一项"。
    #[test]
    fn reclaim_margin_is_single_source() {
        // chunk 64 页(2048 tok / 32)= 常态;余量 = chunk + 安全边(8)
        assert_eq!(reclaim_margin(64), 72);
        // 退化输入不许产生 0(0 余量 = 命中面可以吃光池)
        assert_eq!(reclaim_margin(0), 1 + RECLAIM_SAFETY_PAGES);
        // 安全边必须远小于工作集档 —— 否则又回到"白砍密集区间"的老路
        // (常量关系 ⇒ 编译期判,不进运行期)
        const _: () = assert!(RECLAIM_SAFETY_PAGES <= 16);
        // 32k 满池命中：target 1010 <= cap 1024 ⇒ 不裁（否则 984 + 26 新槽打爆）。
        assert!(!prefix_hit_needs_cap(false, 1009, 984, 1010, 1024));
        // prompt 本身超过池 ⇒ 才裁。
        assert!(prefix_hit_needs_cap(false, 2000, 984, 3000, 1024));
        // 懒回灌（超卖）不走这条余量。
        assert!(!prefix_hit_needs_cap(true, 2000, 984, 3000, 1024));
        // 命中面本来就没超过余量 ⇒ 不裁。
        assert!(!prefix_hit_needs_cap(false, 900, 984, 1100, 1024));
    }

    /// 懒回灌的待回灌下标判据:必须**两侧都夹**——
    /// 上界 `i < m`(复用面)与下界结构(sink ∨ recent 窗)。
    ///
    /// 实测现场(2026-10-28):`m = 2094 < matched = 2095`(尾块无快照被裁)且
    /// 尾块已沉宿主 ⇒ 旧式只判「sink ∨ recent」就把 `i = 2094` 留在清单里 ⇒
    /// 回灌写表越界(表长 2094)= 整发 500。
    #[test]
    fn lazy_pending_keep_clamps_both_sides() {
        let (m, sink, recent_lo) = (2094usize, 2usize, 2062usize);
        assert!(
            !lazy_pending_keep(m, m, sink, recent_lo),
            "上界:超出复用面一律不收"
        );
        assert!(!lazy_pending_keep(m + 1, m, sink, recent_lo));
        assert!(
            lazy_pending_keep(m - 1, m, sink, recent_lo),
            "recent 窗内收"
        );
        assert!(lazy_pending_keep(0, m, sink, recent_lo), "sink 收");
        assert!(
            !lazy_pending_keep(sink, m, sink, recent_lo),
            "sink 与 recent 之间是洞"
        );
        assert!(!lazy_pending_keep(recent_lo - 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(recent_lo, m, sink, recent_lo));
        // 短链退化:m = 4 页时 recent 窗覆盖全链 ⇒ 全部收(退化为旧全量回灌)
        assert!((0..4).all(|i| lazy_pending_keep(i, 4, 2, 0)));
    }

    fn limits_non_oversub() -> Limits {
        Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            reserve_pages: 8,
            ..Default::default()
        }
    }

    fn limits_oversub() -> Limits {
        Limits {
            page: 32,
            max_batch: 8,
            gdn_slots: 8,
            oversub: true,
            workspace_pages: 32, // 1024 tok
            chunk_pages: 32,     // 1024 tok
            reserve_pages: 8,
        }
    }

    fn turn(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt, // 默认已进 gen
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    fn store(free: usize, cache: usize) -> StoreFacts {
        StoreFacts {
            free_pages: free,
            cache_pages: cache,
            host_free_pages: 1 << 20,
            ..Default::default()
        }
    }

    /// **已驻留前缀不双算**（2026-11-13 真机 turn5）：
    /// 1000 tok prompt 里 900 已命中，池只该为新增 100 + 200 gen 留页。
    #[test]
    fn cached_prefix_is_not_double_counted_in_need() {
        let l = Limits {
            page: 32,
            max_batch: 1,
            gdn_slots: 1,
            reserve_pages: 8,
            ..Default::default()
        };
        let s = StoreFacts {
            free_pages: 20,
            ..Default::default()
        };
        let mut t = turn(1, 1, 1000, 200);
        t.cached_tokens = 900;
        assert_eq!(t.reusable_prefix(), 900);
        assert_eq!(t.incremental_prompt(), 100);
        assert_eq!(t.need_pages(&l), 10, "300 新增 tok / 32 = 10 页");
        let c = Admission::new().capacity(&l, &s, &[], &t);
        assert_eq!(c.n_mem, 1, "20 页池装得下一份 10 页的预留");
    }

    /// 不超卖：两路各 4k prompt + 4k gen（256 页）在 528 页池里 ⇒ 2 个；
    /// 满 ctx（512 页）⇒ 1 个。
    #[test]
    fn non_oversub_capacity_follows_ctx() {
        let l = limits_non_oversub();
        let a = Admission::new();
        let s = store(520, 0);
        let t = turn(1, 10, 4096, 4096);
        assert_eq!(t.need_pages(&l), 256);
        let cap = a.capacity(&l, &s, &[], &t);
        assert_eq!(cap.n_mem, 2);
        let big = turn(2, 11, 8192, 8192);
        assert_eq!(big.need_pages(&l), 512);
        let cap = a.capacity(&l, &s, &[], &big);
        assert_eq!(cap.n_mem, 1);
        // 两路 half ctx 已在跑（store 已记 512 页预留）⇒ 新人放不下
        let running = [turn(1, 10, 4096, 4096), turn(2, 11, 4096, 4096)];
        let busy = StoreFacts {
            free_pages: 8,
            reserved_pages: 512,
            ..Default::default()
        };
        let cap = a.capacity(&l, &busy, &running, &turn(3, 12, 4096, 4096));
        assert_eq!(cap.n_mem, 0, "两份已占满 512 页，第三个不许进");
        assert_eq!(cap.largest_running_pages, 256, "诊断面:最大在跑预留");
    }

    /// 超卖：N 只跟工作集有关（1024 页池 / 64 页 = 15），与 ctx 无关。
    #[test]
    fn oversub_capacity_ignores_ctx() {
        let l = limits_oversub();
        let a = Admission::new();
        let s = store(1016, 0);
        let small = turn(1, 10, 2048, 2048);
        let huge = turn(2, 11, 200_000, 8192);
        assert_eq!(small.need_pages(&l), 64);
        assert_eq!(huge.need_pages(&l), 64, "超卖:只驻工作集");
        assert_eq!(a.capacity(&l, &s, &[], &small).n_mem, 15);
        assert_eq!(a.capacity(&l, &s, &[], &huge).n_mem, 15);
    }

    /// 准入：内存够 ⇒ 放行；槽满 ⇒ Hold（不是拒绝）；同会话 ⇒ 拒；在跑者不被挤。
    #[test]
    fn admission_verdicts_are_explicit() {
        let l = limits_non_oversub();
        let s = store(520, 0);
        let mut a = Admission::new();
        let t1 = turn(1, 10, 4096, 4096); // 256 页
        assert_eq!(a.decide(&l, &s, &[], &t1, 0), Verdict::Admit);
        a.note_started(&t1);
        // 同会话第二 turn ⇒ Hold（排队，不是拒绝）
        let dup = turn(2, 10, 1024, 1024);
        assert_eq!(a.decide(&l, &s, &[t1], &dup, 0), Verdict::Hold);
        // 新会话 + 槽位还有 1 个 ⇒ Admit（页账由 store 注入:第一人已占 256）
        let s1 = StoreFacts {
            free_pages: 264,
            reserved_pages: 256,
            in_flight_turns: 1,
            ..Default::default()
        };
        let t2 = turn(3, 11, 1024, 1024); // 64 页
        assert_eq!(a.decide(&l, &s1, &[t1], &t2, 0), Verdict::Admit);
        a.note_started(&t2);
        // 槽位满（2）⇒ 第三人 Hold（内存仍够:320/512）
        let s2 = StoreFacts {
            free_pages: 200,
            reserved_pages: 320,
            in_flight_turns: 2,
            ..Default::default()
        };
        let t3 = turn(4, 12, 1024, 1024);
        assert_eq!(a.decide(&l, &s2, &[t1, t2], &t3, 0), Verdict::Hold);
        // 在跑者终了 ⇒ 名额与预留一起回来（剩第二人的 64 页）
        a.note_finished(1);
        assert_eq!(a.in_flight(), 1);
    }

    /// **生产放行口**：`decide_slots` 只做会话/槽位/退避；内存由 store plan 管。
    #[test]
    fn decide_slots_checks_session_slots_and_backoff() {
        let l = limits_non_oversub(); // max_batch = gdn_slots = 2
        let mut a = Admission::new();
        let t1 = turn(1, 10, 1024, 64);
        assert_eq!(a.decide_slots(&l, &store(100, 0), &t1, 0), Verdict::Admit);
        a.note_started(&t1);

        // 同会话第二个 turn：会话守卫先于槽位，排队而非拒绝
        let dup = turn(2, 10, 1024, 64);
        assert_eq!(a.decide_slots(&l, &store(100, 0), &dup, 0), Verdict::Hold);

        // 槽满：Hold，不是拒绝
        let busy = StoreFacts {
            in_flight_turns: 2,
            ..store(100, 0)
        };
        assert_eq!(
            a.decide_slots(&l, &busy, &turn(3, 11, 1024, 64), 0),
            Verdict::Hold
        );

        // 退避窗口：200ms 内 Hold，过期后 Admit
        a.note_rejected(11, 1_000, Reason::NoSlot);
        assert_eq!(
            a.decide_slots(&l, &store(100, 0), &turn(4, 11, 1024, 64), 1_199),
            Verdict::Hold
        );
        assert_eq!(
            a.decide_slots(&l, &store(100, 0), &turn(4, 11, 1024, 64), 1_200),
            Verdict::Admit
        );
    }

    /// **用户裁决门（2026-11-16；2026-11-17 A 修订口径）**：预算 =
    /// 上下文 + 本请求输出上限，装不下 ⇒ 拒；**在跑者已预留的空间不会被
    /// 新人挤占**（也不需要给新人留头寸 —— 它自己的预算先要装得下）。
    #[test]
    fn budget_is_ctx_plus_max_output_and_not_squeezable() {
        let l = Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            reserve_pages: 8,
            ..Default::default()
        };
        let mut a = Admission::new();
        // 200K 池 = 6250 页；可用 = 6242 页 = 199,744 tok
        let s0 = StoreFacts {
            free_pages: 6250,
            ..Default::default()
        };
        // A：ctx 142K + 预算 50K ⇒ 6000 页
        let ta = turn(1, 10, 142_000, 50_000);
        assert_eq!(ta.need_pages(&l), 6000);
        assert_eq!(a.decide(&l, &s0, &[], &ta, 0), Verdict::Admit);
        a.note_started(&ta);
        // B：ctx 300 + 预算 8192 ⇒ 266 页 > 剩余 242 ⇒ **拒**（不是挤压 A）
        let tb = turn(2, 11, 300, 8192);
        assert_eq!(tb.need_pages(&l), 266);
        let s1 = StoreFacts {
            free_pages: 250,
            reserved_pages: 6000,
            in_flight_turns: 1,
            ..Default::default()
        };
        match a.decide(&l, &s1, &[ta], &tb, 0) {
            Verdict::Reject {
                reason:
                    Reason::NoMemory {
                        need_pages,
                        free_pages,
                    },
                ..
            } => {
                assert_eq!((need_pages, free_pages), (266, 242));
                assert_eq!(
                    Reason::NoMemory {
                        need_pages,
                        free_pages
                    }
                    .code(),
                    "no_memory"
                );
            }
            other => panic!("预算装不下应拒，得到 {other:?}"),
        }
        // A 终了 ⇒ 预留回来 ⇒ B 放行（B 的预算从来没被改写过）
        a.note_finished(1);
        let s2 = StoreFacts {
            free_pages: 6250,
            ..Default::default()
        };
        assert_eq!(a.decide(&l, &s2, &[], &tb, 0), Verdict::Admit);
        assert_eq!(tb.max_new, 8192, "预算不得被准入改写（不再有封顶）");
    }

    /// **预留预算 = min(本档最大输出, 上下文窗口余量)**（submit 侧算式）。
    #[test]
    fn reserve_is_capped_by_context_window() {
        let max_context_length = 32_768usize;
        // 32k 窗口 / 32k 最大输出：ctx 30k ⇒ 预算只剩 2,768（窗口是硬边界）
        assert_eq!(
            32_768usize.min(max_context_length.saturating_sub(30_000)),
            2_768
        );
        // 8k 最大输出 / 32k 窗口：小 ctx ⇒ 预算 = 配置的最大输出
        let cap = 8_192usize;
        assert_eq!(cap.min(max_context_length - 1_000), 8_192);
        // 同一档，ctx 30k ⇒ 预算被窗口压到 2,768
        assert_eq!(cap.min(max_context_length - 30_000), 2_768);
    }

    /// 相位：全 gen 两行 ⇒ BatchDecode；混合 ⇒ 每 `SLICE_EVERY` 拍 decode 后
    /// 插 1 片 prefill；独跑 prefill 不被切片（片长归引擎）。
    #[test]
    fn phase_slices_prefill_after_slice_every_decodes() {
        let mut p = PhaseSched::new();
        let mut gen = turn(1, 10, 128, 64);
        let mut pre = turn(2, 11, 4096, 64);
        pre.fed = 0;
        pre.phase = PhaseSz::Prefill;
        let two = [gen, pre];
        // 前 `SLICE_EVERY` 拍：decode（每拍一次）
        for k in 0..SLICE_EVERY {
            assert_eq!(
                p.next(&two, true, now0()),
                Some(Plan {
                    kind: Kind::Decode,
                    turn: 1
                }),
                "第 {k} 拍应为 Decode（时间片未到）"
            );
        }
        // 第 `SLICE_EVERY + 1` 拍：prefill 片
        assert_eq!(
            p.next(&two, true, now0()),
            Some(Plan {
                kind: Kind::Prefill,
                turn: 2
            }),
            "时间片到点应插一片 prefill"
        );
        // 全 gen ⇒ 批
        gen.phase = PhaseSz::Gen;
        pre.phase = PhaseSz::Gen;
        let two = [gen, pre];
        assert_eq!(
            p.next(&two, true, now0()),
            Some(Plan {
                kind: Kind::BatchDecode,
                turn: 0
            })
        );
        // 只剩 gen 一人 ⇒ 单行
        assert_eq!(
            p.next(&[gen], true, now0()),
            Some(Plan {
                kind: Kind::Decode,
                turn: 1
            })
        );
        // 空集 ⇒ None
        assert_eq!(p.next(&[], true, now0()), None);
    }
}

// ===========================================================================
// §6 场景模拟（时间线；两个状态机按引擎的调用序拼起来，纯逻辑零 GPU）
// ===========================================================================
#[cfg(test)]
mod scenario_tests {
    use super::*;
    use std::collections::BTreeMap;

    /// 时间线模拟器的 prefill 步长（= 引擎的 `prefill_chunk` ∩ 剩余；测试取
    /// 小值以便拍数可控 —— 片长归引擎，策略模块不再携带它）。
    const SIM_PREFILL_CHUNK: usize = 64;

    /// 时间线模拟器：**每拍** = ①准入（队列→活跃）②相位（谁跑）③推进/终局。
    /// 与引擎的调用序一致（`decide` → `note_started` → `phase.next` → 推进 → `note_finished`）。
    pub(super) struct Sim {
        l: Limits,
        adm: Admission,
        ph: PhaseSched,
        queued: Vec<TurnFacts>,
        actives: Vec<TurnFacts>,
        total_pages: usize,
        /// 宿主腿（超卖档用；非超卖档不读）
        host_pages: usize,
        now: u64,
        pub(super) finished: Vec<u64>,
        pub(super) rejected: Vec<(u64, Reason)>,
        pub(super) clamped: Vec<(u64, usize)>,
        pub(super) kinds: Vec<Kind>,
        /// 每 turn：上一次推进之后的拍数 / 历史最大停顿（gen 相位才计）
        gap: BTreeMap<u64, usize>,
        max_gap: BTreeMap<u64, usize>,
    }

    impl Sim {
        pub(super) fn new(l: Limits, total_pages: usize) -> Self {
            Self {
                l,
                adm: Admission::new(),
                ph: PhaseSched::new(),
                queued: Vec::new(),
                actives: Vec::new(),
                total_pages,
                host_pages: 1 << 20,
                now: 0,
                finished: Vec::new(),
                rejected: Vec::new(),
                clamped: Vec::new(),
                kinds: Vec::new(),
                gap: BTreeMap::new(),
                max_gap: BTreeMap::new(),
            }
        }

        /// store 事实（页账单源 = 活跃 turn 的 grant 总量；模拟 store 账）
        fn store(&self) -> StoreFacts {
            let used: usize = self.actives.iter().map(|t| t.need_pages(&self.l)).sum();
            StoreFacts {
                free_pages: self.total_pages.saturating_sub(used),
                reserved_pages: used,
                in_flight_turns: self.actives.len(),
                host_free_pages: self.host_pages,
                ..Default::default()
            }
        }

        pub(super) fn submit(&mut self, t: TurnFacts) {
            self.queued.push(t);
        }

        /// 一拍；返回 false = 彻底空了（无人可跑）
        pub(super) fn step(&mut self) -> bool {
            self.now += 1;
            // ① 准入
            while let Some(head) = self.queued.first().copied() {
                let s = self.store();
                match self.adm.decide(&self.l, &s, &self.actives, &head, self.now) {
                    Verdict::Admit => {
                        // 预算在 submit 时定死（不再有"按剩余反推封顶"）
                        let t = self.queued.remove(0);
                        self.adm.note_started(&t);
                        self.actives.push(t);
                    }
                    Verdict::Hold => break,
                    Verdict::Reject { reason, .. } => {
                        let t = self.queued.remove(0);
                        self.adm.note_rejected(t.session, self.now, reason);
                        self.rejected.push((t.turn, reason));
                    }
                }
            }
            if self.actives.is_empty() {
                return false;
            }
            // ② 相位
            let Some(plan) = self.ph.next(&self.actives, true, now0()) else {
                return false;
            };
            self.kinds.push(plan.kind);
            // ③ 推进
            let mut advanced: Vec<u64> = Vec::new();
            match plan.kind {
                Kind::Prefill => {
                    if let Some(t) = self.actives.iter_mut().find(|t| t.turn == plan.turn) {
                        t.fed = (t.fed + SIM_PREFILL_CHUNK).min(t.prompt_tokens);
                        if t.fed >= t.prompt_tokens {
                            t.phase = PhaseSz::Gen;
                        }
                        advanced.push(t.turn);
                    }
                }
                Kind::Decode => {
                    if let Some(t) = self.actives.iter_mut().find(|t| t.turn == plan.turn) {
                        t.out_len += 1;
                        advanced.push(t.turn);
                    }
                }
                Kind::BatchDecode => {
                    for t in self.actives.iter_mut() {
                        if t.phase != PhaseSz::Prefill {
                            t.out_len += 1;
                            advanced.push(t.turn);
                        }
                    }
                }
            }
            // ④ 停顿统计（只算 gen 相位：prefill 中的等待是应然）
            let ids: Vec<u64> = self.actives.iter().map(|t| t.turn).collect();
            for id in ids {
                let g = self.gap.entry(id).or_insert(0);
                if advanced.contains(&id) {
                    let v = *g;
                    *g = 0;
                    let m = self.max_gap.entry(id).or_insert(0);
                    *m = (*m).max(v);
                } else if self
                    .actives
                    .iter()
                    .any(|t| t.turn == id && t.phase != PhaseSz::Prefill)
                {
                    *g += 1;
                }
            }
            // ⑤ 终局
            let done: Vec<u64> = self
                .actives
                .iter()
                .filter(|t| t.out_len >= t.max_new)
                .map(|t| t.turn)
                .collect();
            for id in done {
                self.actives.retain(|t| t.turn != id);
                self.adm.note_finished(id);
                self.finished.push(id);
            }
            true
        }

        pub(super) fn run_until_idle(&mut self, max_steps: usize) -> usize {
            let mut n = 0;
            while n < max_steps && self.step() {
                n += 1;
            }
            n
        }
    }

    fn two_slot() -> Limits {
        Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            reserve_pages: 8,
            ..Default::default()
        }
    }

    fn gen_turn(id: u64, sess: u64, prompt: usize, max_new: usize, out: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt,
            out_len: out,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    pub(super) fn fresh(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: 0,
            out_len: 0,
            phase: PhaseSz::Prefill,
            spec: false,
        }
    }

    /// **用户场景**：200K 池 / A 已 150K（142K prompt + 8K 已生成）/ B 全新。
    /// 预期：B 被准入（不拒）、两人都跑完、A 的停顿 ≤ K+1 拍（时间片生效）。
    #[test]
    fn user_case_200k_incumbent_then_fresh_arrival() {
        let mut sim = Sim::new(two_slot(), 6250);
        sim.submit(gen_turn(1, 10, 142_000, 8_064, 8_000));
        assert!(sim.step(), "A 应进活跃");
        sim.submit(fresh(2, 11, 300, 64));
        let steps = sim.run_until_idle(4000);
        assert_eq!(sim.finished.len(), 2, "两人都应跑完（{steps} 拍）");
        assert!(sim.rejected.is_empty(), "B 不该被拒：{:?}", sim.rejected);
        assert!(
            sim.clamped.is_empty(),
            "本例 cap 充足，不该夹：{:?}",
            sim.clamped
        );
        let gap = *sim.max_gap.get(&1).unwrap_or(&0);
        assert!(
            gap <= SLICE_EVERY + 1,
            "A 的最大停顿 {gap} 拍应 ≤ SLICE_EVERY+1"
        );
    }

    /// 在位者吃满池（prompt 199,680 ≈ 6240 页）⇒ 新人**拒**（no_memory），
    /// 等 A 终了后重提 ⇒ 放行。
    #[test]
    fn full_pool_rejects_then_admits_after_incumbent_finishes() {
        let mut sim = Sim::new(two_slot(), 6250);
        sim.submit(gen_turn(1, 10, 199_680, 64, 0));
        assert!(sim.step());
        sim.submit(fresh(2, 11, 300, 64));
        let _ = sim.run_until_idle(4000);
        assert_eq!(sim.rejected.len(), 1, "应拒一次");
        assert_eq!(sim.rejected[0].0, 2);
        assert!(matches!(sim.rejected[0].1, Reason::NoMemory { .. }));
        assert_eq!(sim.rejected[0].1.code(), "no_memory");
        assert_eq!(sim.finished, vec![1]);
        // 客户端按 Retry-After 退避后重提（新 turn id；时间前进越过退避窗）
        sim.now += 500;
        sim.submit(fresh(3, 11, 300, 64));
        let _ = sim.run_until_idle(4000);
        assert!(sim.finished.contains(&3), "A 终了后 B 应能进");
    }

    /// 同时到达：一拍内两人都准入；都进 gen 后走 BatchDecode；两人都完成。
    #[test]
    fn simultaneous_arrivals_share_a_batch() {
        let mut sim = Sim::new(two_slot(), 6250);
        // prefill 是串行 owner：max_new 太小时，先完成 prefill 的一路会在
        // 另一路进 gen 前就生成完 ⇒ 永远看不到 BatchDecode。用足够长的输出
        // 让两路真正进入重叠 gen。
        sim.submit(fresh(1, 10, 300, 128));
        sim.submit(fresh(2, 11, 300, 128));
        let steps = sim.run_until_idle(4000);
        assert_eq!(sim.finished.len(), 2, "两人都应完成（{steps} 拍）");
        assert!(
            sim.kinds.contains(&Kind::BatchDecode),
            "同时到达应出现批 decode（kinds={:?}）",
            sim.kinds
                .iter()
                .filter(|k| **k == Kind::BatchDecode)
                .count()
        );
    }

    /// GDN 格 = 1（槽位满）⇒ 新人 **Hold**（排队，不是拒）；前者终了后自动放行。
    #[test]
    fn slot_exhaustion_holds_instead_of_rejecting() {
        let mut l = two_slot();
        l.gdn_slots = 1;
        l.max_batch = 1;
        let mut sim = Sim::new(l, 6250);
        sim.submit(gen_turn(1, 10, 1_000, 32, 0));
        assert!(sim.step());
        sim.submit(fresh(2, 11, 300, 32));
        let _ = sim.run_until_idle(4000);
        assert!(
            sim.rejected.is_empty(),
            "槽满应 Hold 而不是拒：{:?}",
            sim.rejected
        );
        assert_eq!(sim.finished.len(), 2, "前者终了后第二个应被放行");
    }

    /// 超卖档：200K 上下文的两个 turn 在 32K 池上同住（只驻工作集）。
    #[test]
    fn oversub_two_huge_contexts_coexist() {
        let l = Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            oversub: true,
            workspace_pages: 32,
            chunk_pages: 32,
            reserve_pages: 8,
        };
        let mut sim = Sim::new(l, 1024); // 32K 池
        sim.submit(fresh(1, 10, 200_000, 32));
        sim.submit(fresh(2, 11, 200_000, 32));
        let _ = sim.run_until_idle(20000);
        assert_eq!(sim.finished.len(), 2, "超卖档两人应都能跑完");
        assert!(sim.rejected.is_empty());
    }
}

// ===========================================================================
// §7 边界用例（纯；每个都是"真机上会遇到的一种情形"）
// ===========================================================================
#[cfg(test)]
mod edge_tests {
    use super::*;

    fn l() -> Limits {
        Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            reserve_pages: 8,
            ..Default::default()
        }
    }

    fn gen(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt,
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    fn pre(id: u64, sess: u64, prompt: usize, fed: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed,
            out_len: 0,
            phase: PhaseSz::Prefill,
            spec: false,
        }
    }

    fn store(free: usize, cache: usize, reserved: usize) -> StoreFacts {
        StoreFacts {
            free_pages: free,
            cache_pages: cache,
            reserved_pages: reserved,
            host_free_pages: 1 << 20,
            ..Default::default()
        }
    }

    // ── 准入：退避 / 会话互斥 / 幂等 ──────────────────────────────

    /// 拒绝后立刻重试 = Hold（退避窗 200ms）；越过窗口 = Admit。
    ///
    /// 注：同会话在跑时的重试会先被 `SessionBusy` 拦住（优先级更高）；
    /// 退避只对"**新会话**曾被临时拒（内存/槽位）"生效。
    #[test]
    fn reject_backoff_is_honored_then_expires() {
        let l = l();
        let s = store(6250, 0, 0);
        let mut a = Admission::new();
        let t = gen(1, 20, 100, 32);
        a.note_rejected(
            20,
            5000,
            Reason::NoMemory {
                need_pages: 1,
                free_pages: 0,
            },
        );
        assert_eq!(
            a.decide(&l, &s, &[], &t, 5100),
            Verdict::Hold,
            "退避窗内应 Hold"
        );
        assert_eq!(
            a.decide(&l, &s, &[], &t, 5300),
            Verdict::Admit,
            "越过窗口应放行"
        );
    }

    /// 同会话 exclusivity：A 在跑 ⇒ 同会话新 turn = SessionBusy；A 终了后放行。
    #[test]
    fn same_session_is_exclusive_until_finish() {
        let l = l();
        let s = store(6250, 0, 0);
        let mut a = Admission::new();
        let a1 = gen(1, 77, 1000, 64);
        assert_eq!(a.decide(&l, &s, &[], &a1, 0), Verdict::Admit);
        a.note_started(&a1);
        let a2 = gen(2, 77, 500, 64);
        assert_eq!(
            a.decide(&l, &s, &[a1], &a2, 0),
            Verdict::Hold,
            "同会话应排队等待，不拒绝"
        );
        a.note_finished(1);
        assert_eq!(
            a.decide(&l, &s, &[], &a2, 10_000),
            Verdict::Admit,
            "前者终了后应放行"
        );
    }

    /// note_started / note_finished 幂等（重复调用不许重复记账/下溢）。
    #[test]
    fn ledger_notes_are_idempotent() {
        let mut a = Admission::new();
        let t = gen(1, 10, 1000, 64);
        a.note_started(&t);
        a.note_started(&t);
        assert_eq!(a.in_flight(), 1);
        a.note_finished(1);
        a.note_finished(1);
        assert_eq!(a.in_flight(), 0);
    }

    // ── 准入：容量算式边界 ───────────────────────────────────────

    /// prompt 恰好占满可用池 ⇒ 预算装不下 ⇒ 拒（不是"进来再夹生成"）。
    #[test]
    fn prompt_that_fills_pool_is_rejected() {
        let l = l();
        let s = store(6250, 0, 0); // usable = 6242 页 = 199,744 tok
        let mut a = Admission::new();
        // prompt = 199,744（= 恰好用满）⇒ cap 0
        let t = TurnFacts {
            turn: 1,
            session: 1,
            prompt_tokens: 199_744,
            cached_tokens: 0,
            max_new: 64,
            fed: 0,
            out_len: 0,
            phase: PhaseSz::Prefill,
            spec: false,
        };
        assert_eq!(t.need_pages(&l), 6244, "199,744 + 64 tok = 6244 页");
        assert!(matches!(
            a.decide(&l, &s, &[], &t, 0),
            Verdict::Reject {
                reason: Reason::NoMemory { .. },
                ..
            }
        ));
    }

    /// 超卖档：生成预算**不占设备** ⇒ 预算再大也只按工作集算页。
    #[test]
    fn oversub_budget_does_not_touch_device_pages() {
        let mut l = l();
        l.oversub = true;
        l.workspace_pages = 32;
        l.chunk_pages = 32;
        let s = store(4, 0, 0); // 只剩 4 页，但超卖只看工作集
        let t = gen(1, 10, 200_000, 2_000_000);
        let a = Admission::new();
        assert_eq!(t.need_pages(&l), 64, "超卖只看工作集 + chunk");
        assert_eq!(
            a.capacity(&l, &s, &[], &t).n_mem,
            0,
            "但设备侧仍按工作集算不进来"
        );
    }

    /// 缓存页可回收 ⇒ 计入容量；保留页要扣。
    #[test]
    fn cache_counts_but_reserve_is_subtracted() {
        let l = l();
        let a = Admission::new();
        let t = gen(1, 10, 1024, 1024); // 64 页/人
        assert_eq!(
            a.capacity(&l, &store(100, 0, 0), &[], &t).n_mem,
            1,
            "(100−8)/64 = 1"
        );
        assert_eq!(
            a.capacity(&l, &store(100, 100, 0), &[], &t).n_mem,
            3,
            "(200−8)/64 = 3"
        );
        assert_eq!(store(100, 0, 0).usable_pages(8), 92);
        assert_eq!(store(100, 0, 0).usable_pages(50), 50);
    }

    /// `n_eff = min(n_slots, n_mem)`。
    #[test]
    fn n_eff_is_min_of_slots_and_memory() {
        let l = l();
        let a = Admission::new();
        let huge = gen(1, 10, 32, 352); // 384 tok = 12 页
        let tiny = gen(2, 11, 32, 352);
        let c = a.capacity(&l, &store(20, 0, 0), &[], &tiny); // usable 12 页 / 12 页
        assert_eq!((c.n_slots, c.n_mem, c.n_eff), (2, 1, 1), "内存成为瓶颈");
        let c = a.capacity(&l, &store(6250, 0, 0), &[], &huge);
        assert_eq!((c.n_slots, c.n_eff), (2, 2), "槽位成为瓶颈");
        assert!(c.n_mem >= 2, "内存侧远超槽位（n_mem={}）", c.n_mem);
    }

    /// 单调性：空闲页只增不减坏容量；ctx 只增不减好容量。
    #[test]
    fn capacity_is_monotone() {
        let l = l();
        let a = Admission::new();
        let t = gen(1, 10, 2048, 2048);
        let mut prev = 0;
        for free in (100..=1000).step_by(50) {
            let n = a.capacity(&l, &store(free, 0, 0), &[], &t).n_mem;
            assert!(n >= prev, "空闲页增加不许让 n_mem 下降（{prev} → {n}）");
            prev = n;
        }
        let mut prev = usize::MAX;
        for prompt in (256..=4000).step_by(256) {
            let t = gen(1, 10, prompt, 2048);
            let n = a.capacity(&l, &store(6250, 0, 0), &[], &t).n_mem;
            assert!(n <= prev, "ctx 增加不许让 n_mem 上升（{prev} → {n}）");
            prev = n;
        }
    }

    // ── 相位：时间片常数 / 独跑 / 公平 / 投机 ─────────────────────

    /// 混合相位：先 decode，满 `SLICE_EVERY` 拍才插一片 prefill —— 在位者
    /// ITL 上界的实现（旧 K=0 的"prefill 独占"会把 decode 冻结 3.8s）。
    #[test]
    fn phase_mixed_decodes_until_slice_due() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 1000, 0, 64);
        for _ in 0..SLICE_EVERY {
            assert_eq!(
                p.next(&[a, b], true, now0()).expect("plan").kind,
                Kind::Decode,
                "时间片未到必须让在位者前进"
            );
        }
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Prefill,
            "时间片到点插一片"
        );
        // 片付过 ⇒ 游标归零，再走一轮 decode
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
    }

    /// 没有 gen 可跑 ⇒ prefill **独占**（不切片；否则白拉长自己的 TTFT）。
    #[test]
    fn phase_lone_prefill_is_not_sliced() {
        let mut p = PhaseSched::new();
        let b = pre(2, 11, 1000, 100, 64); // 剩 900
        for _ in 0..3 {
            let plan = p.next(&[b], true, now0()).expect("plan");
            assert_eq!(
                (plan.kind, plan.turn),
                (Kind::Prefill, 2),
                "独跑应一直 prefill（片长归引擎）"
            );
        }
    }

    /// gen 轮转公平：3 人依次轮转，不连续点同一个。
    #[test]
    fn phase_gen_round_robin_is_fair() {
        let mut p = PhaseSched::new();
        let acts = [
            gen(1, 10, 100, 64),
            gen(2, 11, 100, 64),
            gen(3, 12, 100, 64),
        ];
        let mut seq = Vec::new();
        for _ in 0..6 {
            seq.push(p.next(&acts, false, now0()).expect("plan").turn);
        }
        assert_eq!(seq, vec![1, 2, 3, 1, 2, 3], "round-robin 应轮满一圈再回头");
    }

    /// 投机相位（`Spec`）算 gen：它可以被 decode，不算 prefill 欠账。
    #[test]
    fn phase_spec_is_gen_not_prefill() {
        let mut p = PhaseSched::new();
        let mut spec = gen(1, 10, 100, 64);
        spec.phase = PhaseSz::Spec;
        let b = pre(2, 11, 1000, 0, 64);
        let first = p.next(&[spec, b], true, now0()).expect("plan");
        assert_eq!(
            (first.kind, first.turn),
            (Kind::Decode, 1),
            "Spec 应能先跑 decode"
        );
    }

    /// C2：有 gen 时切片 ≤ PREFILL_SLICE_TOKENS；无 gen 时用满 chunk。
    #[test]
    fn phase_prefill_cap_bounds_slice_when_gen() {
        assert_eq!(prefill_cap(2048, false), 2048, "无 gen：TTFT 优先，用满");
        assert_eq!(
            prefill_cap(2048, true),
            PREFILL_SLICE_TOKENS,
            "有 gen：有界切片"
        );
        assert_eq!(prefill_cap(128, true), 128, "小于上限：不放大");
        assert_eq!(prefill_cap(0, false), 1, "0 也必须是正长度");
    }

    /// **prefill owner 粘住**：owner 未离开 pending 前不换人；
    /// owner 完成（离开 pending）后才让下一个 pending turn 开始。
    /// 新 owner 按 SJF-remaining 选（2026-11-28 裁决）。
    #[test]
    fn phase_prefill_owner_sticks_until_done() {
        let mut p = PhaseSched::new();
        let a = pre(3, 10, 1000, 50, 64); // 剩 950
        let b = pre(5, 11, 1000, 200, 64); // 剩 800 ⇒ SJF 选 b
        assert_eq!(p.next(&[a, b], true, now0()).expect("plan").turn, 5);
        // b 仍欠 prefill（fed 前进但未完成）⇒ 继续 b
        let mut b2 = b;
        b2.fed = 500; // 剩 500
        assert_eq!(p.next(&[a, b2], true, now0()).expect("plan").turn, 5);
        // b 完成（离开 pending）⇒ 有 gen 时先 decode 2 拍，再插 a 的 prefill
        let mut b3 = b2;
        b3.phase = PhaseSz::Gen;
        let mut saw_a = false;
        for _ in 0..(SLICE_EVERY + 2) {
            let plan = p.next(&[a, b3], true, now0()).expect("plan");
            match plan.kind {
                Kind::Decode => assert_eq!(plan.turn, 5, "b 完成后先 decode b"),
                Kind::Prefill => {
                    assert_eq!(plan.turn, 3, "decode 配额用尽后 owner 切到 a");
                    saw_a = true;
                    break;
                }
                Kind::BatchDecode => panic!("单 gen 不应出现 BatchDecode"),
            }
        }
        assert!(saw_a, "应在 {SLICE_EVERY} 拍 decode 后插入 a 的 prefill");
    }

    /// prefill 挑选：**SJF-remaining** 优先；同剩余按 turn id 定序（确定性）。
    #[test]
    fn phase_prefill_picks_shortest_remaining_then_smallest_turn() {
        let mut p = PhaseSched::new();
        let a = pre(5, 10, 1000, 200, 64); // 剩 800
        let b = pre(3, 11, 1000, 50, 64); // 剩 950
        let plan = p.next(&[a, b], true, now0()).expect("plan");
        assert_eq!(plan.turn, 5, "剩余最短者先（SJF）");
        let c = pre(7, 12, 1000, 200, 64); // 剩 800，与 a 同
        let mut p2 = PhaseSched::new();
        let plan = p2.next(&[c, a], true, now0()).expect("plan");
        assert_eq!(plan.turn, 5, "同剩余 ⇒ turn id 小者先");
    }

    /// 长 prefill（剩余 > 4096）只等 2 拍 decode；短 prefill 等 4 拍。
    #[test]
    fn phase_long_prefill_uses_two_ticks() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 9000, 0, 64); // 剩 9000 ⇒ 长
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Decode
        );
        assert_eq!(
            p.next(&[a, b], true, now0()).expect("plan").kind,
            Kind::Prefill,
            "长 prefill 第 3 拍必须插片（2 拍配额）"
        );
    }

    /// 时间预算兜底：拍数未到（1 拍 < SLICE_EVERY），但墙钟超过
    /// `PREFILL_INTERVAL_MS` 时，必须提前插 prefill —— 第二个请求的 TTFT
    /// 不能被在位者的慢 decode 拖长。
    #[test]
    fn phase_prefill_time_budget_preempts_decode_count() {
        let mut p = PhaseSched::new();
        let a = gen(1, 10, 100, 64);
        let b = pre(2, 11, 1000, 0, 64);
        let t0 = std::time::Instant::now();
        // 先跑满短 prefill 的 decode 配额，触发第一片 prefill（建立 last_prefill_at）
        for k in 0..SLICE_EVERY {
            assert_eq!(
                p.next(
                    &[a, b],
                    true,
                    t0 + std::time::Duration::from_millis(k as u64)
                )
                .expect("plan")
                .kind,
                Kind::Decode
            );
        }
        assert_eq!(
            p.next(
                &[a, b],
                true,
                t0 + std::time::Duration::from_millis(SLICE_EVERY as u64)
            )
            .expect("plan")
            .kind,
            Kind::Prefill
        );
        // 片后只走 1 拍；按拍数还差 1 拍，但墙钟已过 100ms ⇒ 提前插片
        // 下一拍确认上一片完成（计时从完成时刻起），并走 1 拍 decode
        assert_eq!(
            p.next(&[a, b], true, t0 + std::time::Duration::from_millis(3))
                .expect("plan")
                .kind,
            Kind::Decode
        );
        // 拍数只有 1（< SLICE_EVERY），但墙钟已过 100ms ⇒ 提前插片
        assert_eq!(
            p.next(&[a, b], true, t0 + std::time::Duration::from_millis(150))
                .expect("plan")
                .kind,
            Kind::Prefill,
            "超过 PREFILL_INTERVAL_MS 必须提前插片"
        );
    }

    /// cache-hit/追问优先：剩余更长也应先跑（前缀命中 ⇒ 很快能进 decode）。
    #[test]
    fn phase_prefill_cache_hit_outranks_short_normal() {
        let mut p = PhaseSched::new();
        let normal = pre(3, 10, 800, 0, 64); // 剩 800，无缓存
        let mut cached = pre(5, 11, 1500, 600, 64); // 剩 900，但 cached_tokens=600
        cached.cached_tokens = 600;
        // 注意 pre() 的 prompt=1500/fed=600 ⇒ 剩 900；cache-hit 优先级 2 > 0
        assert_eq!(
            p.next(&[normal, cached], true, now0()).expect("plan").turn,
            5
        );
    }

    /// aging：长 prompt 等待足够多次 prefill 决策后，优先级压过普通短请求。
    #[test]
    fn phase_prefill_aging_beats_starvation() {
        let long = pre(3, 10, 2000, 0, 64); // 剩 2000
        let short = pre(5, 11, 100, 0, 64); // 剩 100
                                            // 不进状态机，直接钉排序键：
        let k_short = prefill_rank(&short, 0);
        assert!(k_short < prefill_rank(&long, 0), "初始 SJF：短请求先");
        // 等 8 次决策（aging +2）后，长请求优先于普通短请求
        let k_long_aged = prefill_rank(&long, 8);
        assert!(k_long_aged < prefill_rank(&short, 0), "aging 后长请求先");
        // aging 上限：wait 16 即到上限 4，再加也不会无限插队
        assert_eq!(
            prefill_rank(&long, 16).0,
            prefill_rank(&long, 1000).0,
            "aging 到上限后不再增长"
        );
    }

    // ── 时间线：三人合批 / 夹紧终局 ───────────────────────────────

    /// 三人同时到达（三个槽）⇒ 都进、出现批 decode、都完成。
    #[test]
    fn three_simultaneous_arrivals_all_finish() {
        use super::scenario_tests::Sim; // 复用时间线模拟器
        let mut l = l();
        l.max_batch = 3;
        l.gdn_slots = 3;
        let mut sim = Sim::new(l, 6250);
        for i in 0..3 {
            // 同上：输出预算要足够长，才能跨过串行 prefill 进入重叠 gen。
            sim.submit(super::scenario_tests::fresh(i + 1, 10 + i, 300, 128));
        }
        let _ = sim.run_until_idle(5000);
        assert_eq!(sim.finished.len(), 3, "三人都应完成");
        assert!(sim.kinds.contains(&Kind::BatchDecode), "应出现批 decode");
        assert!(sim.rejected.is_empty());
    }
}

// ===========================================================================
// §8 更多边界用例（预算夹紧 / 缓存回收 / 不扰动 / 超卖容量 / 事件序）
// ===========================================================================
#[cfg(test)]
mod more_tests {
    use super::*;

    fn l() -> Limits {
        Limits {
            page: 32,
            max_batch: 2,
            gdn_slots: 2,
            reserve_pages: 8,
            ..Default::default()
        }
    }

    fn gen(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt,
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    fn store(free: usize, cache: usize, reserved: usize) -> StoreFacts {
        StoreFacts {
            free_pages: free,
            cache_pages: cache,
            reserved_pages: reserved,
            host_free_pages: 1 << 20,
            ..Default::default()
        }
    }

    /// **A3**：判决（拒绝新人）不许改在跑者的账 —— `admitted`/预留页一字不动。
    #[test]
    fn admission_does_not_disturb_the_running() {
        let l = l();
        let mut a = Admission::new();
        let running = gen(1, 10, 199_000, 64);
        a.note_started(&running);
        let before = a.in_flight();
        let used = running.need_pages(&l);
        let s2 = StoreFacts {
            free_pages: 6250 - used,
            reserved_pages: used,
            in_flight_turns: 1,
            host_free_pages: 1 << 20,
            ..Default::default()
        };
        let newcomer = gen(2, 11, 1000, 64);
        let v = a.decide(&l, &s2, &[running], &newcomer, 0);
        assert!(
            matches!(
                v,
                Verdict::Reject {
                    reason: Reason::NoMemory { .. },
                    ..
                }
            ),
            "{v:?}"
        );
        assert_eq!(a.in_flight(), before, "在跑者名额不许被拒新扰动");
    }

    /// **缓存页可回收**：`free=0` 但 `cache>0` 时仍能进人（先逐缓存，不逐活跃）。
    #[test]
    fn cache_only_pool_can_still_admit() {
        let l = l();
        let a = Admission::new();
        let t = gen(1, 10, 1024, 1024); // 64 页
        let c = a.capacity(&l, &store(0, 100, 0), &[], &t);
        assert_eq!(c.usable_pages, 92, "usable = cache − reserve");
        assert_eq!(c.n_mem, 1);
        // 缓存太少 ⇒ 进不来（不像"free=0 就必拒"，缓存是真容量）
        let c = a.capacity(&l, &store(0, 40, 0), &[], &t);
        assert_eq!(c.n_mem, 0);
    }

    /// `usable_pages` 饱和减：reserve 大于 free 不许下溢。
    #[test]
    fn usable_saturates_instead_of_underflow() {
        assert_eq!(store(4, 0, 0).usable_pages(8), 0);
        assert_eq!(store(0, 0, 0).usable_pages(0), 0);
        assert_eq!(store(10, 10, 0).usable_pages(8), 12);
    }

    /// **超卖容量**：同一请求形状下，容量只由工作集决定，与 ctx 无关（已有单测），
    /// 这里补"多人已占 ⇒ 余额按人扣"的算式：15 人额度里已占 14 人 ⇒ 还能进 1。
    #[test]
    fn oversub_remaining_capacity_is_per_workspace() {
        let mut l = l();
        l.oversub = true;
        l.workspace_pages = 32;
        l.chunk_pages = 32;
        l.max_batch = 16;
        l.gdn_slots = 16;
        let a = Admission::new();
        let t = gen(1, 10, 10_000, 64);
        // 1024 页池：usable 1016；每人对 64 页 ⇒ 15
        assert_eq!(a.capacity(&l, &store(1024, 0, 0), &[], &t).n_mem, 15);
        // 已预留 14 人 = 896 页 ⇒ 余额 120 页 ⇒ 还能进 1
        let c = a.capacity(&l, &store(1024 - 896, 0, 896), &[], &t);
        assert_eq!(c.n_mem, ((1024 - 896) - 8) / 64);
        assert_eq!(c.n_mem, 1);
    }

    /// **事件序**：准入拒绝走 `pending_events`，且同一拍里 `Failed` 只出现一次。
    /// （引擎侧的接入在 `scheduler.rs`；这里用模拟器验语义：拒 → 记录 → 不再重复。）
    #[test]
    fn rejected_turn_is_recorded_once_and_not_retried() {
        use super::scenario_tests::{fresh, Sim};
        let mut sim = Sim::new(l(), 6250);
        sim.submit(gen(1, 10, 199_000, 64));
        assert!(sim.step(), "在位者应进活跃");
        sim.submit(fresh(2, 11, 1500, 64));
        // 同一拍内反复判：只应拒一次（出队后不再重判）
        let _ = sim.step();
        let _ = sim.step();
        assert_eq!(
            sim.rejected.len(),
            1,
            "同一 turn 只许被拒一次：{:?}",
            sim.rejected
        );
        assert_eq!(sim.rejected[0].0, 2);
    }
}

// ===========================================================================
// §9 P0 验收（超卖宿主腿 / 磁盘腿）
// ===========================================================================
#[cfg(test)]
mod p0_tests {
    use super::*;

    fn l() -> Limits {
        Limits {
            page: 32,
            max_batch: 1,
            gdn_slots: 1,
            reserve_pages: 8,
            ..Default::default()
        }
    }

    fn gen(id: u64, sess: u64, prompt: usize, max_new: usize) -> TurnFacts {
        TurnFacts {
            turn: id,
            session: sess,
            prompt_tokens: prompt,
            cached_tokens: 0,
            max_new,
            fed: prompt,
            out_len: 0,
            phase: PhaseSz::Gen,
            spec: false,
        }
    }

    fn store(free: usize) -> StoreFacts {
        StoreFacts {
            free_pages: free,
            ..Default::default()
        }
    }

    /// **P0-3 超卖宿主腿**：设备装得下、宿主装不下 ⇒ 拒（不许"进来再丢块"）。
    #[test]
    fn oversub_host_leg_gates_admission() {
        let mut l = l();
        l.oversub = true;
        l.workspace_pages = 32;
        l.chunk_pages = 32;
        l.max_batch = 2;
        l.gdn_slots = 2;
        let mut a = Admission::new();
        let t = gen(1, 10, 200_000, 64);
        let off = t.offload_pages(&l);
        assert!(off > 6000, "20 万 ctx 应要沉 {off} 页");
        // 宿主够 ⇒ 放行
        let ok = StoreFacts {
            free_pages: 1024,
            host_free_pages: off + 10,
            ..Default::default()
        };
        assert_eq!(a.decide(&l, &ok, &[], &t, 0), Verdict::Admit);
        // 宿主不够 ⇒ 拒（NoMemory 报的是**宿主页**收支）
        let tight = StoreFacts {
            free_pages: 1024,
            host_free_pages: off / 2,
            ..Default::default()
        };
        match a.decide(&l, &tight, &[], &t, 0) {
            Verdict::Reject {
                reason:
                    Reason::NoMemory {
                        need_pages,
                        free_pages,
                    },
                ..
            } => {
                assert_eq!(need_pages, off);
                assert_eq!(free_pages, off / 2);
            }
            other => panic!("宿主不够应拒，得到 {other:?}"),
        }
        // 容量侧也按宿主截断
        let c = a.capacity(&l, &tight, &[], &t);
        assert!(c.n_mem <= (off / 2) / off.max(1) + 1);
    }

    /// **P2 磁盘腿**：宿主满时磁盘空位顶上（`host + disk` 是一条“能落哪儿”的账）。
    /// 旧行为 `disk_free_pages: 0` ⇒ 配了盘也拒新。
    #[test]
    fn oversub_disk_leg_counts_when_host_is_full() {
        let mut l = l();
        l.oversub = true;
        l.workspace_pages = 32;
        l.chunk_pages = 32;
        l.max_batch = 2;
        l.gdn_slots = 2;
        let mut a = Admission::new();
        let t = gen(1, 10, 200_000, 64);
        let off = t.offload_pages(&l);
        assert!(off > 6000, "20 万 ctx 应要沉 {off} 页");
        let s = StoreFacts {
            free_pages: 1024,
            host_free_pages: 0,
            disk_free_pages: off + 10,
            ..Default::default()
        };
        assert_eq!(
            a.decide(&l, &s, &[], &t, 0),
            Verdict::Admit,
            "宿主满但盘够 ⇒ 放行"
        );
        assert!(
            a.capacity(&l, &s, &[], &t).n_mem >= 1,
            "容量侧同样把盘算进去"
        );
    }

    /// 非超卖档不看宿主（全量驻留设备）—— 回归：别把 host 门误开。
    #[test]
    fn non_oversub_ignores_host_tier() {
        let l = l();
        let s = StoreFacts {
            free_pages: 6250,
            host_free_pages: 0,
            ..Default::default()
        };
        let mut a = Admission::new();
        assert_eq!(
            a.decide(&l, &s, &[], &gen(1, 10, 1000, 64), 0),
            Verdict::Admit
        );
    }
}

#[cfg(test)]
mod pick_decode_tests {
    use super::*;

    fn f(turn: u64, phase: PhaseSz) -> TurnFacts {
        TurnFacts {
            turn,
            session: turn,
            prompt_tokens: 100,
            cached_tokens: 0,
            max_new: 64,
            fed: if phase == PhaseSz::Prefill { 32 } else { 100 },
            out_len: 0,
            phase,
            spec: true,
        }
    }

    /// S4：全 gen 批不成时的单 turn 回退必须**跳过 prefill**，并在 gen 间轮转。
    #[test]
    fn pick_decode_turn_skips_prefill_and_rotates() {
        let facts = [
            f(1, PhaseSz::Prefill),
            f(2, PhaseSz::Gen),
            f(3, PhaseSz::Spec),
        ];
        let mut s = PhaseSched::default();
        assert_eq!(s.pick_decode_turn(&facts), Some(2));
        assert_eq!(s.pick_decode_turn(&facts), Some(3));
        assert_eq!(s.pick_decode_turn(&facts), Some(2));
    }

    #[test]
    fn pick_decode_turn_none_when_all_prefill() {
        let facts = [f(1, PhaseSz::Prefill), f(2, PhaseSz::Prefill)];
        let mut s = PhaseSched::default();
        assert_eq!(s.pick_decode_turn(&facts), None);
    }
}
