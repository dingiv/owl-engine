//! 引擎钩子框架(§14)—— store 的插入语义:**"给你一个需求,谁该离开、谁该进来?"**
//!
//! ```text
//! 相一 plan_capacity(need, protect, room) -> Verdict   纯 host、零 I/O(任意时刻可调,含捕获窗内)
//!        ├─ plan_gpu_only          GPU only          Drop
//!        ├─ plan_gpu_host          GPU + Host        GPU → Host → Drop
//!        └─ plan_gpu_host_disk     GPU + Host + Disk GPU → Host → Disk → Drop
//! 相二 apply(face, &Verdict)                            段边界、async、显式收 face(搬运归 engine 执行)
//! ```
//!
//! 级联只由**实际启用的池**决定；engine 只消费 hook 的 `Verdict`，不在 engine
//! 里复制一套“先 Host 再 Disk”的判据。
//!
//! # 判据唯一(2026-10-19 收口;§30)
//!
//! 在本次收口之前,"谁该走"有三套规范:`hooks::plan`(只吃 KV 块账房)、
//! `StoreCore::plan_evict`(两个账域合并,但**零调用点**)、`KvStore::ensure_for_len`(同步兜底)。
//! 现在**唯一产地 = [`plan_capacity`]**,并且:
//!
//! - **两个账域同堂但淘汰策略独立**:KV 链/叶候选走会话冷度 + 树形策略；GDN
//!   快照候选走自己的 `Transient → History 均匀/稀疏 → Tail 旧边界先 → Fork`
//!   策略，二者只在三层容量票上汇总，不共用出序算法；
//! - **双目标**:`Need.slots`(KV 设备槽)与 `Need.snap_bytes`(状态快照域设备字节)
//!   各自独立满足 —— KV 缺槽不能靠丢快照补,反之亦然;
//! - **批次档位**:`Transient` 快照(生成段,逐出即丢、零代价)先于其它候选;
//!   同档内才由策略对象排序(事实档 ≠ 策略)。
//!
//! 次序律(§12.3,唯一正确顺序):
//! **① 先下沉**(宿主有位就搬,内容不丢)→ **② 再驱逐**(宿主满,真丢)→ **③ 仍不足 ⇒ 拒**
//! (绝不动活跃面;抢占 = 另一个功能,S2b 的状态快照域配合后再说)。
//!
//! 两相之间状态可变 ⇒ `apply` **重验**:引用变了(`Busy`)只**跳过该条**,不是错误。

use crate::pool::{Protected, StoreCore};
use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};
use crate::kv::KvBlockStore;
use crate::policy::{EvictCandidate, EvictPolicy, ResourceDomain};
use crate::gdn::{SnapDurability, StateStore};
use crate::tier::Tier;

/// 钩子需求(§12 需求侧的落点):**要几个设备槽/多少状态字节,为什么**。
///
/// 两个字段是**两个账域的独立目标**(§30.2):
/// - `slots` = KV 设备槽(32 token 页)要腾出的量;
/// - `snap_bytes` = 状态快照域(GDN 快照)要腾出的设备字节(0 = 不动快照);
/// - `host_kv_slots` = **KV 宿主前缀块数**(HostPressure;只出 `Sink::Disk` 票);
/// - `host_snap_slots` = **快照宿主条数**(HostPressure;每张票 1 条)。
///
/// 压力/空转节点里它们是"**目标腾出量**"(零缺口也搬);准入/增长节点里
/// `slots` 读作"**我想要多少空闲槽**"(`plan_capacity` 会再减 `slots_free`
/// 折成腾位目标 ⇒ 传"已扣过 free 的差额"会被再扣一次,腾位变 no-op)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    /// 需要的**空闲**设备槽数(KV 块账房;单位 = 空闲槽,不是总量,也不是
    /// "要搬走的块数")。
    ///
    /// - `Admit`/`Grow`:本步要新占多少槽(缺口的**上界**);
    /// - `Pressure`/`Idle`:直接就是目标腾出量。
    ///
    /// 两种读法单位一致(都是对"空闲槽"的期望),差别只在 `plan_capacity`
    /// 是否再减当前 `slots_free`;契约由 `grow_need_is_absolute_free_slots_not_deficit` 单测钉住。
    pub(crate) slots: usize,
    /// 需要的**状态快照域设备字节**(快照;0 = 不动状态快照域)。
    pub(crate) snap_bytes: usize,
    /// HostPressure:KV 宿主**从 root 起的前缀块数**。
    pub(crate) host_kv_slots: usize,
    /// HostPressure:快照宿主条数(每张 Disk 票一条)。
    pub(crate) host_snap_slots: usize,
    /// 需求来源(打点/排障口径;H1 准入 / H2 增长 / H5 空转整理 / N6 压力)。
    pub(crate) why: NeedWhy,
}

impl Need {
    /// 构造(状态快照域/宿主目标缺省 0 —— 绝大多数节点只动 KV 设备槽)。
    pub fn kv(slots: usize, why: NeedWhy) -> Self {
        Self {
            slots,
            snap_bytes: 0,
            host_kv_slots: 0,
            host_snap_slots: 0,
            why,
        }
    }

    /// 带状态快照域目标的容量需求。
    pub fn snap(slots: usize, snap_bytes: usize, why: NeedWhy) -> Self {
        Self {
            slots,
            snap_bytes,
            host_kv_slots: 0,
            host_snap_slots: 0,
            why,
        }
    }

    /// **宿主压力票**：KV 前缀 / 快照条数分域给目标；只把宿主冷面挪去磁盘。
    pub fn host(kv_slots: usize, snap_slots: usize) -> Self {
        Self {
            slots: 0,
            snap_bytes: 0,
            host_kv_slots: kv_slots,
            host_snap_slots: snap_slots,
            why: NeedWhy::HostPressure,
        }
    }

    /// 是否零需求(KV / 状态快照域 / 两条宿主层都不动)。
    pub fn is_zero(&self) -> bool {
        self.slots == 0
            && self.snap_bytes == 0
            && self.host_kv_slots == 0
            && self.host_snap_slots == 0
    }

    /// KV 设备槽目标。
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// 状态快照域设备字节目标。
    pub fn snap_bytes(&self) -> usize {
        self.snap_bytes
    }

    /// KV 宿主前缀块数目标。
    pub fn host_kv_slots(&self) -> usize {
        self.host_kv_slots
    }

    /// 状态快照域宿主条数目标。
    pub fn host_snap_slots(&self) -> usize {
        self.host_snap_slots
    }

    /// 需求来源。
    pub fn why(&self) -> NeedWhy {
        self.why
    }

    /// 去掉 KV 设备槽目标（该账域宿主层未启用时不产生无谓驱逐）。
    pub(crate) fn without_kv_slots(mut self) -> Self {
        self.slots = 0;
        self
    }

    /// 去掉状态快照域目标（该账域宿主层未启用时不产生无谓驱逐）。
    pub(crate) fn without_snap_bytes(mut self) -> Self {
        self.snap_bytes = 0;
        self
    }
}

/// 需求来源(与 §14.3 的钩子表一一对应)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedWhy {
    /// H1:turn 准入(`Δ_j = ceil(N_j/32) − 命中块数`)。
    Admit,
    /// H2:块表增长(prefill chunk 间 / decode 跨页 / spec verify 行)。
    Grow,
    /// H5:空转整理(无活跃 turn;冷资产下沉)。
    Idle,
    /// **N6 压力节点**(缺口 3;2026-10-19):**零缺口也搬** —— 驱动/池告急时
    /// 主动把冷面腾到宿主(pressure 次序 = 先下沉、再驱逐、仍不足才拒),
    /// `slots`/`snap_bytes` 读作"**目标腾出量**"(不是缺口)。与其它节点的区别
    /// 只有一条:不吃 `free >= 目标` 早退(压力下"手上有货"也要整理)。
    Pressure,
    /// **宿主压力**(P1-3 后续):宿主满/低 ⇒ 只把宿主冷面挪到磁盘,
    /// **跳过 GPU→Host**,不把设备面再压进已经紧的宿主。
    HostPressure,
}

/// 一块该去哪儿(次序:Host → Disk → Drop;§12.3 的三步唯一正确顺序)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sink {
    /// 下沉到宿主层(内容留,纳秒级可达)。
    Host,
    /// **再下沉到磁盘层**(宿主也满;内容留,毫秒级可达 —— S6)。
    Disk,
    /// 驱逐(宿主与磁盘都满;内容丢,下次重算)。
    Drop,
}

/// "谁该离开"的一条(**两个账域同一种票**,§30.1)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictOut {
    /// KV 块账房：Host 尾段下沉（`span` = 设备尾段块数）、Disk 根前缀、或 Drop 叶段。
    Kv {
        /// 块身份(链级条目 = **链尾**)。
        chain: ChainHash,
        /// 去哪。
        sink: Sink,
        /// 覆盖面:`span = 1` = 单块;`span > 1` = **整条链**(§14.6 链级卸载:
        /// 从链尾向链头搬完,`chain` 是链尾)。
        ///
        /// - `Sink::Host` / `Sink::Drop`:值 = **设备槽数**;
        /// - `Sink::Disk`(S6.1):值 = 从**根**起要搬盘的块数;整链压力票 = 链长,
        ///   HostPressure 可只取前缀(盘上仍是 root 连续的可用前缀)。
        span: usize,
    },
    /// 状态快照域:快照(粒度 = 单张快照;`SnapKey` 是内容身份)。
    Snap {
        /// 快照键。
        key: SnapKey,
        /// 去哪(`Host` = 下沉宿主;`Drop` = 丢内容)。
        sink: Sink,
    },
}

impl EvictOut {
    /// 去哪(报告/打点口径)。
    pub fn sink(&self) -> Sink {
        match self {
            EvictOut::Kv { sink, .. } | EvictOut::Snap { sink, .. } => *sink,
        }
    }

    /// **KV 槽当量**(状态快照域 = 0;两个账域目标分开记账,不能互相折算)。
    pub fn kv_span(&self) -> usize {
        match self {
            EvictOut::Kv { span, .. } => *span,
            EvictOut::Snap { .. } => 0,
        }
    }

    /// 状态快照域票?(报告/打点口径)
    pub fn is_snap(&self) -> bool {
        matches!(self, EvictOut::Snap { .. })
    }

    /// KV 票的链身份（状态快照域 = `None`；逐票诊断用）。
    pub fn chain(&self) -> Option<ChainHash> {
        match self {
            EvictOut::Kv { chain, .. } => Some(*chain),
            EvictOut::Snap { .. } => None,
        }
    }
}

/// **决策单**(§14.2):谁走 / 谁进 / 拒。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// 谁该离开(按序执行;`Busy` 的在 `apply` 里跳过)。
    pub out: Vec<EvictOut>,
    /// 谁该进来(需物化的 **KV** 回灌清单;H4 用。状态快照域回灌走 `snap_onload` 快路)。
    pub in_: Vec<ChainHash>,
    /// 谁都不该动(**响亮拒**;含具体数字,§12.3 第③步)。
    pub deny: Option<String>,
}

impl Verdict {
    /// 是否无事可做。
    pub fn is_noop(&self) -> bool {
        self.out.is_empty() && self.in_.is_empty() && self.deny.is_none()
    }
}

/// `apply` 的实际结果(打点口径:**判**了多少、**搬**成了多少)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// 实际下沉成功数(KV 块)。
    pub offloaded: usize,
    /// 实际驱逐数(KV 块)。
    pub dropped: usize,
    /// 实际回灌数(KV 块)。
    pub onloaded: usize,
    /// 实际**溢写到磁盘**的 KV 块数(内容移动:宿主 → 磁盘)。
    pub spilled: usize,
    /// 实际溢写到磁盘的快照张数。
    pub snap_spilled: usize,
    /// 实际下沉成功的快照张数。
    pub snap_offloaded: usize,
    /// 实际丢弃的快照张数。
    pub snap_dropped: usize,
    /// 因活跃面(`Busy`/不在设备)被跳过的条数。
    pub skipped_busy: usize,
}

/// **各层可容纳量**(两个账域 × 各层;§30.2)。
///
/// ⚠️ **不实现 `Default`**（2026-11-13 API 收口）：全零 `Room` 会让
/// `plan_capacity` 落到 `plan_gpu_only`（单池档）并静默 `Drop` —— 一个
/// `..Default::default()` 就能把三层档降成单池。构造必须逐字段显式给。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// 宿主层是否**配置为开启**（KV 块账房或状态快照域任一有预算；与“这一拍满没满”无关）。
    pub host_enabled: bool,
    /// KV 块账房宿主**还能装几个块**。
    pub host_kv_slots: usize,
    /// 状态快照域宿主**还能装几张快照**。
    pub host_snap_slots: usize,
    /// KV 块账房磁盘**还能装几个块**(0 = 盘层关)。
    pub disk_kv_slots: usize,
    /// 状态快照域磁盘**还能装几张快照**(0 = 盘层关)。
    pub disk_snap_slots: usize,
    /// 盘层是否**配置为开启**（与 `disk_*_slots = 0` 区分：满盘仍是三池档，
    /// 只是这一拍没有可写槽）。
    pub disk_enabled: bool,
    /// **整枝塌缩开关**(`[kvmem].bulk_drop_when_tier_full`):链这一轮搬不走时
    /// 是否允许一张票丢整段。`false` = 只逐块(内容优先保留)。
    pub bulk_drop_when_tier_full: bool,
}

/// Host 尾段票的 headroom（页）。缺口之外多搬一点，避免下一拍立刻再搬。
const HOST_TAIL_HEADROOM: usize = 64;

/// **Host 尾段 span 封顶**：不允许“缺 96 页、搬 4690 页”。
///
/// `full` = 链上设备块数；`remain` = 本拍缺口。结果至少 1，至多
/// `remain + HOST_TAIL_HEADROOM`，再与整链取小。
fn host_tail_span(full: usize, remain: usize) -> usize {
    full.min(remain.saturating_add(HOST_TAIL_HEADROOM).max(1))
}

/// 从链尾向内、遇到 `protect` 块即停的连续块数（Drop 票的路径上限）。
///
/// `evict_candidates` 只按**叶**过滤 protect；一张整枝 Drop 票可能跨过
/// 被保护的复用前缀。计划器必须再用本函数把 span 截在保护块之前。
fn protected_tail_span(kv: &KvBlockStore, tail: ChainHash, protect: &[ChainHash]) -> usize {
    let mut n = 0usize;
    for h in kv.chain_blocks(tail).iter().rev() {
        if protect.contains(h) {
            break;
        }
        n += 1;
    }
    n
}

#[allow(dead_code)]
impl crate::kv::KvBlockStore {
    /// **容量计划**（对象入口；转调同模块纯函数）。
    pub fn plan_capacity(
        &self,
        state: &StateStore,
        policy: &dyn EvictPolicy,
        need: Need,
        protect_chains: &[ChainHash],
        protect_snaps: &[SnapKey],
        room: Room,
    ) -> StoreResult<Verdict> {
        plan_capacity(
            self,
            state,
            policy,
            need,
            protect_chains,
            protect_snaps,
            room,
        )
    }
}

/// **相一：判**（纯 host、零 I/O）。按实际启用的层数分派到三个专用调度器：
///
/// ```text
/// GPU only          plan_gpu_only          Drop
/// GPU + Host        plan_gpu_host          GPU → Host → Drop
/// GPU + Host + Disk plan_gpu_host_disk     GPU → Host → Disk → Drop
/// ```
///
/// 层数由 `room.host_enabled` 与 `room.disk_enabled` 决定（宿主可能是
/// 只有状态快照域开、KV 块账房关的档位）；**不是**由
/// “这一拍还有没有空槽”决定。满盘仍是三池档，只是这一拍没有 Disk 票。
#[allow(dead_code)]
pub fn plan_capacity(
    kv: &KvBlockStore,
    state: &StateStore,
    policy: &dyn EvictPolicy,
    need: Need,
    protect_chains: &[ChainHash],
    protect_snaps: &[SnapKey],
    room: Room,
) -> StoreResult<Verdict> {
    plan_capacity_scoped(
        kv,
        state,
        policy,
        need,
        protect_chains,
        protect_snaps,
        &[],
        room,
    )
}

/// **唯一生产入口**。`active_sessions` 仅保留调用面兼容；不在淘汰层按
/// 会话整包硬排除（见 `order_candidates_scoped`）。
#[allow(clippy::too_many_arguments)] // 账本规划入口显式列出保护面/容量面参数
pub fn plan_capacity_scoped(
    kv: &KvBlockStore,
    state: &StateStore,
    policy: &dyn EvictPolicy,
    need: Need,
    protect_chains: &[ChainHash],
    protect_snaps: &[SnapKey],
    active_sessions: &[u64],
    room: Room,
) -> StoreResult<Verdict> {
    let mut v = if !room.host_enabled {
        plan_gpu_only(
            kv,
            state,
            policy,
            need,
            protect_chains,
            protect_snaps,
            active_sessions,
            room,
        )
    } else if room.disk_enabled {
        plan_gpu_host_disk(
            kv,
            state,
            policy,
            need,
            protect_chains,
            protect_snaps,
            active_sessions,
            room,
        )
    } else {
        plan_gpu_host(
            kv,
            state,
            policy,
            need,
            protect_chains,
            protect_snaps,
            active_sessions,
            room,
        )
    }?;
    // A6：同一 chain 只出一张票；设备面总量封顶 `缺口 + headroom`。
    // HostPressure 的 Disk 票不按设备槽预算截断（它搬的是宿主前缀）。
    let host_only = need.host_kv_slots > 0 || need.host_snap_slots > 0;
    let force = matches!(
        need.why,
        NeedWhy::Pressure | NeedWhy::Idle | NeedWhy::HostPressure
    );
    let kv_goal = if force {
        need.slots
            .min(kv.slots_total().saturating_sub(kv.slots_free()))
    } else {
        need.slots.saturating_sub(kv.slots_free())
    };
    let budget = (!host_only && need.slots > 0).then(|| kv_goal.saturating_add(HOST_TAIL_HEADROOM));
    sanitize_kv_tickets(&mut v, budget);
    Ok(v)
}

/// A6：同一 chain 去重；`budget` = Host/Drop 设备票的总 span 上限。
/// Disk 票不计入设备预算（它腾的是宿主，不是设备槽）。
fn sanitize_kv_tickets(v: &mut Verdict, budget: Option<usize>) {
    let mut seen: std::collections::BTreeSet<ChainHash> = std::collections::BTreeSet::new();
    let mut used = 0usize;
    v.out.retain_mut(|item| {
        let EvictOut::Kv { chain, sink, span } = item else {
            return true;
        };
        if !seen.insert(*chain) {
            return false;
        }
        if *sink == Sink::Disk {
            return true;
        }
        let Some(budget) = budget else {
            return true;
        };
        if used >= budget {
            return false;
        }
        let remain = budget - used;
        if *span > remain {
            *span = remain;
        }
        if *span == 0 {
            return false;
        }
        used = used.saturating_add(*span);
        true
    });
}

/// **单池档：只有 GPU。** 没有下一级可移，缺口只能 `Drop`。
///
/// 仍遵守统一淘汰序：KV 叶按会话冷热 + `EvictPolicy`，GDN 快照按
/// `Transient → History → Tail`。整枝塌缩的 `span` 与本拍缺口封顶，
/// 避免过度承诺。
#[allow(clippy::too_many_arguments)] // 账本规划入口显式列出保护面/容量面参数
pub fn plan_gpu_only(
    kv: &KvBlockStore,
    state: &StateStore,
    policy: &dyn EvictPolicy,
    need: Need,
    protect_chains: &[ChainHash],
    protect_snaps: &[SnapKey],
    active_sessions: &[u64],
    _room: Room,
) -> StoreResult<Verdict> {
    let mut v = Verdict::default();
    if need.is_zero() {
        return Ok(v);
    }
    let force = matches!(
        need.why,
        NeedWhy::Pressure | NeedWhy::Idle | NeedWhy::HostPressure
    );
    if !force
        && need.slots <= kv.slots_free()
        && need.snap_bytes == 0
        && need.host_kv_slots == 0
        && need.host_snap_slots == 0
    {
        return Ok(v);
    }
    // 单池档没有宿主/磁盘，宿主压力目标无处可去 ⇒ 响亮拒，不假装成功。
    if need.host_kv_slots > 0 || need.host_snap_slots > 0 {
        v.deny = Some(format!(
            "{} 判据：只有 GPU 池，HostPressure 目标 {} KV 块/{} 快照无法满足",
            kv.label(),
            need.host_kv_slots,
            need.host_snap_slots
        ));
        return Ok(v);
    }
    let kv_goal = if force {
        need.slots
            .min(kv.slots_total().saturating_sub(kv.slots_free()))
    } else {
        need.slots.saturating_sub(kv.slots_free())
    };
    let snap_goal = need.snap_bytes;
    let mut got_slots = 0usize;
    let mut got_snap = 0usize;
    let mut cands: Vec<EvictCandidate> = Vec::new();
    if got_slots < kv_goal {
        cands.extend(kv.evict_candidates(protect_chains).into_iter().filter(|c| {
            c.tier == Tier::Gpu && c.chain.is_some_and(|chain| kv.device_leaf_is_cache(chain))
        }));
    }
    if got_snap < snap_goal {
        cands.extend(
            state
                .evict_candidates(protect_snaps)
                .into_iter()
                .filter(|c| c.tier == Tier::Gpu),
        );
    }
    for c in order_evict_candidates(policy, cands, state, active_sessions)? {
        if got_slots >= kv_goal && got_snap >= snap_goal {
            break;
        }
        match c.domain {
            ResourceDomain::Kv => {
                let Some(tail) = c.chain else { continue };
                if got_slots >= kv_goal {
                    continue;
                }
                let span_full = kv.collapsible_span(tail);
                let droppable = kv.droppable_tail_span(tail);
                let protect_span = protected_tail_span(kv, tail, protect_chains);
                if protect_span == 0 {
                    continue; // 叶就在保护面内：整枝不可越
                }
                let span = span_full
                    .min(droppable)
                    .min(protect_span)
                    .clamp(1, kv_goal.saturating_sub(got_slots));
                v.out.push(EvictOut::Kv {
                    chain: tail,
                    sink: Sink::Drop,
                    span,
                });
                got_slots += span;
            }
            ResourceDomain::State => {
                let Some(key) = c.snap else { continue };
                if got_snap >= snap_goal || !state.snap_drop_allowed(key) {
                    // A4：共享/Turn pin 不 Drop；单 Session 软 holder 允许无下一层时 Drop。
                    continue;
                }
                v.out.push(EvictOut::Snap {
                    key,
                    sink: Sink::Drop,
                });
                got_snap += c.bytes;
            }
        }
    }
    if got_slots < kv_goal || got_snap < snap_goal {
        v.deny = Some(format!(
            "{} 判据：只有 GPU 池，KV 需求 {} 槽（自由 {}），状态快照域需求 {} B；\
             可丢面凑出 {} 槽/{} B（短 {} 槽/{} B）",
            kv.label(),
            kv_goal,
            kv.slots_free(),
            snap_goal,
            got_slots,
            got_snap,
            kv_goal.saturating_sub(got_slots),
            snap_goal.saturating_sub(got_snap)
        ));
    }
    Ok(v)
}

/// **双池档：GPU + Host。** 设备缺口先 `GPU → Host`；宿主也装不下时才
/// `Drop`。磁盘层即使物理存在也不参与（`Room` 的盘槽被清零）。
#[allow(clippy::too_many_arguments)] // 账本规划入口显式列出保护面/容量面参数
pub fn plan_gpu_host(
    kv: &KvBlockStore,
    state: &StateStore,
    policy: &dyn EvictPolicy,
    need: Need,
    protect_chains: &[ChainHash],
    protect_snaps: &[SnapKey],
    active_sessions: &[u64],
    room: Room,
) -> StoreResult<Verdict> {
    let mut room = room;
    room.disk_enabled = false;
    room.disk_kv_slots = 0;
    room.disk_snap_slots = 0;
    plan_gpu_host_disk(
        kv,
        state,
        policy,
        need,
        protect_chains,
        protect_snaps,
        active_sessions,
        room,
    )
}

/// **三池档：GPU + Host + Disk。** 完整级联：
///
/// `GPU --(Host 有槽)--> Host --(Disk 有槽)--> Disk --(都满)--> Drop`
///
/// 召回方向相反：设备命中优先，`slot = None` 的宿主/盘内容再由上层按近到远
/// 回灌。本函数只出“谁离开”的计划，不搬内容。
///
/// # 判据(唯一产地)
///
/// 1. **候选同表**:KV 链级下沉候选(§14.6)+ 状态快照域快照候选 + (宿主满后)
///    KV 叶级驱逐候选,全部转成 [`EvictCandidate`];
/// 2. **策略出序**:`Transient` 快照先走(事实档),同档内 [`EvictPolicy::order`]
///    (含 LRFU/召回信号);
/// 3. **先沉后逐**:轮一只出 `Sink::Host`(宿主有位且装得下);轮 1.5 把宿主
///    冷面溢写到 `Disk`;轮二对仍未满足的目标出 `Sink::Drop`(KV 按**叶**,
///    不动链头);
/// 4. **双目标独立**:`slots`(KV 槽)与 `snap_bytes`(状态快照域字节)分别判"够没够";
/// 5. 仍不足 ⇒ `deny`(**响亮**,带两个账域数字;不许动活跃面)。
///
/// `protect_chains` = 活跃 turn 的 KV 链 + 显式点名;`protect_snaps` = 点名保住的快照。
/// 保护块带高权重（可 Host/Disk 降级）；Drop 由 `protected_tail_span` 截断。
#[allow(clippy::too_many_arguments)] // 账本规划入口显式列出保护面/容量面参数
pub fn plan_gpu_host_disk(
    kv: &KvBlockStore,
    state: &StateStore,
    policy: &dyn EvictPolicy,
    need: Need,
    protect_chains: &[ChainHash],
    protect_snaps: &[SnapKey],
    active_sessions: &[u64],
    room: Room,
) -> StoreResult<Verdict> {
    let mut v = Verdict::default();
    if need.is_zero() {
        return Ok(v);
    }
    let force = matches!(
        need.why,
        NeedWhy::Pressure | NeedWhy::Idle | NeedWhy::HostPressure
    );
    // 非压力/空转:零缺口 ⇒ 不动任何人。状态快照域/宿主目标只有压力/空转节点才给
    // (`snap_bytes/host_*_slots > 0` 且非 force 属调用方错配 —— 仍按"要腾"处理,
    // 不静默忽略)。
    if !force
        && need.slots <= kv.slots_free()
        && need.snap_bytes == 0
        && need.host_kv_slots == 0
        && need.host_snap_slots == 0
    {
        return Ok(v);
    }

    let slot_bytes = kv.slot_bytes().max(1);
    // 目标(force = 指定量,夹在"已用量"内;非 force = 缺口)
    let kv_goal = if force {
        need.slots
            .min(kv.slots_total().saturating_sub(kv.slots_free()))
    } else {
        need.slots.saturating_sub(kv.slots_free())
    };
    let snap_goal = need.snap_bytes;
    // HostPressure 只腾宿主:设备 kv_blocks 的两个目标归零,轮一不产生 GPU→Host 票。
    // KV/快照分域:两者的槽单位不同,不能合成一个 host_goal。
    let host_disk_only = need.host_kv_slots > 0 || need.host_snap_slots > 0;
    let host_kv_goal = need.host_kv_slots;
    let host_snap_goal = need.host_snap_slots;

    let mut got_slots = 0usize;
    let mut got_snap = 0usize;
    let mut got_host_kv = 0usize;
    let mut got_host_snap = 0usize;
    // 软保护：picked 不再以 protect_chains 预填 —— 保护链可以进 Host/Disk
    // 候选（只带高权重）；Drop 由 `protected_tail_span` 截断。
    let mut picked: Vec<ChainHash> = Vec::new();
    let mut kv_host_room = if host_disk_only {
        0
    } else {
        room.host_kv_slots
    };
    // 诊断面（deny 报文用）：入口余位 + 轮零探到的最小可沉链跨度。
    let host_room0 = kv_host_room;
    let mut min0: Option<usize> = None;
    let mut snap_host_room = if host_disk_only {
        0
    } else {
        room.host_snap_slots
    };

    // ── 轮一候选（**提前算**：轮零要用"按策略实际要沉的这组链"判断宿主余位） ──
    //
    // 为什么要提前：轮零的旧判据只看"缺口 ≤ 宿主余位"（`goal` 槽），而轮一
    // 出票的单位是**整链**（`span` 槽）。余位夹在两者之间时（goal=67 < 余位
    // =526 < 链=786），轮零认为"房间够"不腾、轮一又装不下任何链 ⇒ 计划死锁
    // （2026-11-08 长活服务第 7 轮定谳：每拍只凑 5–6 槽，24k turn 必 500）。
    let mut cands: Vec<EvictCandidate> = Vec::new();
    // 诊断快照：轮一入场时的候选数与首条设备块（`cands` 随后按值消费）。
    let mut diag_cands = (0usize, 0usize);
    if got_slots < kv_goal {
        let want = (kv_goal - got_slots).max(1);
        for c in kv.chain_offload_candidates_soft(want) {
            cands.push(EvictCandidate {
                domain: ResourceDomain::Kv,
                tier: Tier::Gpu,
                // 整链下沉腾出的设备字节(span 由 bytes/slot_bytes 还原)
                bytes: c.dev_blocks * slot_bytes,
                last_use: c.last_use,
                protect_weight: if protect_chains.contains(&c.tail) {
                    crate::policy::PROTECT_WEIGHT
                } else {
                    0
                },
                session: kv.session_of(c.tail),
                depth: kv.depth_of(c.tail),
                chain: Some(c.tail),
                snap: None,
            });
            if diag_cands.0 == 0 {
                diag_cands = (1, c.dev_blocks);
            }
        }
        diag_cands.0 = diag_cands.0.max(cands.len());
    }

    // ── 轮零：宿主满 ⇒ 先腾宿主位（否则轮一无位可出票） ─────────────────────
    //
    // 次序与三层级律一致：**能搬盘就搬盘（内容留）** → **再丢最冷（内容真丢）**。
    // 为什么必须在轮一之前：轮一只在 `host_kv_room` 内出票；宿主满时它一张不出，
    // 轮二只能丢**新算好的设备块**（更热），而旧的宿主冷链永远躺着 ——
    // 双卡 1M 实测：上一 turn 的宿主块一直不逐 ⇒ 第二个长 turn 硬错。
    let mut host_relief = false;
    let mut host_relief_host = false;
    let mut disk_kv = room.disk_kv_slots;
    let mut disk_snap = room.disk_snap_slots;
    if kv.host_enabled() && got_slots < kv_goal {
        let want = (kv_goal - got_slots).max(1);
        // **宿主该腾多少？** 不是“缺口 − 余位”，而是“装下轮一实际要沉的这组链”。
        //
        // 旧判据只看缺口（goal 槽），轮一出票却是**整链**（span 槽）：余位夹在
        // 两者之间（goal=67 < 余位=526 < 链=786）时，轮零认为“房间够”不腾、
        // 轮一又装不下任何链 ⇒ 计划死锁（2026-11-08 长活服务第 7 轮定谳：
        // 每拍只凑 5–6 槽，24k turn 必 500）。
        //
        // **口径必须与轮一的出票形状一致**（2026-12-03 fork 现场定谳）：
        // 轮一自 2026-11-29 起搬的是**尾段**（`host_tail_span` = `remain + headroom`），
        // 不再是整链；旧实现按"每沉一条链就吃掉整条链的宿主槽"累计 `Σ span`
        // ⇒ 两条 1213 块的链算成 2426 槽需求，把本来只要 1220 槽的缺口放大
        // 一倍：先整链搬盘、再丢宿主 1219 块（内容真丢、树从 6 叶掉到 4 叶）。
        let mut acc = 0usize;
        for c in &cands {
            if acc >= want {
                break;
            }
            acc = acc.saturating_add((c.bytes / slot_bytes).max(1));
        }
        // 候选凑不满 goal ⇒ 腾了也白腾（真正不足由轮二按政策处理）；
        // 需求比整个宿主预算还大 ⇒ 腾空也装不下（F4“链 > 宿主”档），不做无谓牺牲。
        let need_room = if acc >= want {
            want.saturating_add(HOST_TAIL_HEADROOM).min(acc)
        } else {
            0
        };
        let mut short = if need_room > 0 && need_room <= kv.host_total_slots() {
            min0 = Some(need_room);
            need_room.saturating_sub(kv_host_room)
        } else {
            0
        };
        if short > 0 && disk_kv > 0 {
            // 整链搬盘（与轮 1.5 同判据：半链无复用价值）；执行序在下文 Host 票之前。
            //
            // **必须排除保护面**（2026-12-03 两长上下文轮转现场）：旧实现只防
            // `picked`，宿主满时会把**当前请求自己的前缀**整链搬盘，随后回灌
            // 又要从盘读回来（实测每轮多 93 ms 盘→宿主 + 630 MiB 写放大）。
            // 与下面 host-prune 分支的 `prune_protect` 同一律。
            let mut spill_protect = picked.clone();
            spill_protect.extend_from_slice(protect_chains);
            for (tail, span, _) in kv.host_chain_candidates(&spill_protect) {
                if short == 0 {
                    break;
                }
                if span == 0 || span > disk_kv {
                    continue;
                }
                v.out.push(EvictOut::Kv {
                    chain: tail,
                    sink: Sink::Disk,
                    span,
                });
                picked.push(tail);
                disk_kv -= span;
                kv_host_room += span;
                short -= span;
                host_relief = true;
            }
        }
        if short > 0 {
            // 盘也装不下（或无盘层）⇒ 丢宿主最冷：从链尾向内削，前缀留着。
            //
            // ── **轮零.4：先让快照让位**（2026-12-03 用户裁决） ─────────────
            //
            // 律：**KV 是恢复面，快照是加速面** —— 宿主侧与盘侧同一条律。
            // 盘侧早就写了"快照绝不再逐 KV"，宿主侧却直接丢宿主 KV、快照躺着
            // 不动。6×40K 规模实测：宿主 760 MiB 快照 + 2.3 GiB KV，回灌要位时
            // 丢了 15,714 块 KV（内容真丢），而盘上还空着 2.3 GiB。
            //
            // 次序与三层级律一致：能搬盘就搬盘（内容留）→ 搬不动才丢快照 →
            // 最后才轮到宿主 KV（下面那段）。
            if short > 0 {
                let mut snap_cands: Vec<EvictCandidate> = state
                    .evict_candidates(protect_snaps)
                    .into_iter()
                    .filter(|c| c.tier == Tier::Host && c.snap.is_some())
                    .filter(|c| {
                        c.snap.is_some_and(|k| {
                            state.snap_durability(k) != Some(SnapDurability::Transient)
                        })
                    })
                    .collect();
                snap_cands = order_snap_victims_scoped(policy, snap_cands, state, active_sessions)?;
                for c in snap_cands {
                    if short == 0 {
                        break;
                    }
                    let Some(key) = c.snap else { continue };
                    if !state.snap_drop_allowed(key) {
                        continue;
                    }
                    // 有盘位先搬盘（内容不丢），否则才丢；一张快照按
                    // `snap_bytes / slot_bytes` 折成 KV 槽。
                    let sink = if disk_snap > 0 {
                        disk_snap -= 1;
                        Sink::Disk
                    } else {
                        Sink::Drop
                    };
                    let freed = c.bytes.div_ceil(slot_bytes).max(1);
                    v.out.push(EvictOut::Snap { key, sink });
                    short = short.saturating_sub(freed);
                    kv_host_room += freed;
                    host_relief = true;
                }
            }

            // ⚠️ **一张票可带 span**（只跨连续的宿主块）：旧实现一链一票只丢 1 块，
            // 而宿主里往往只有几条长链 ⇒ 要腾 786 槽却只能出 4 票（2026-11-08
            // 第 7 轮：轮零腾不动 ⇒ 轮一继续零票）。执行侧 `prune_branch(span)`
            // 逐块丢宿主副本；`host_droppable_tail_span` 保证不跨到设备块。
            let mut need = short;
            // **保护面必须包含调用方点名链**（2026-11-30 盘层现场）：
            // `picked` 只是本拍已出 Disk/Host 票的链；待回灌/活跃前缀不在其中。
            // 旧代码只防 `picked`，宿主满时会把 `protect_chains`（例如
            // `store_load` 的整批 pending_load 块）当最冷 drop ⇒ 随后
            // `plan_onload` 撞 `身份未登记:块 … 不在宿主层`。
            let mut prune_protect = picked.clone();
            prune_protect.extend_from_slice(protect_chains);
            for chain in kv.host_prune_candidates(&prune_protect, need) {
                if need == 0 {
                    break;
                }
                let span = kv.host_droppable_tail_span(chain).max(1).min(need);
                v.out.push(EvictOut::Kv {
                    chain,
                    sink: Sink::Drop,
                    span,
                });
                picked.push(chain);
                kv_host_room += span;
                need -= span;
            }
        }
    }

    // ── 轮零（状态快照域）：宿主快照满且无盘 ⇒ 先淘汰更冷的宿主快照 ─────────
    //
    // 没有磁盘时，宿主快照满会让轮一完全不出 Host 票；轮二只从 GPU 快照
    // 里 Drop ⇒ 若宿主是更冷的 History、设备是 Tail，会先丢 Tail，违反
    // `Transient → History → Tail`。这里按角色/新鲜度做一对一配对：
    // 只有宿主 victim 不比它要换下的 GPU 候选更热时才 Drop 宿主。
    if !host_disk_only && got_snap < snap_goal && snap_host_room == 0 && room.disk_snap_slots == 0 {
        let snap_key = |c: &EvictCandidate| {
            let Some(k) = c.snap else {
                return (3u8, 0u64, c.last_use);
            };
            if state.snap_durability(k) == Some(SnapDurability::Transient) {
                return (0, 0, c.last_use);
            }
            match state
                .snap_role(k)
                .unwrap_or(crate::gdn::SnapRole::History)
            {
                crate::gdn::SnapRole::History => (1, c.last_use, 0),
                crate::gdn::SnapRole::Tail => (2, c.depth as u64, c.last_use),
                // 分叉锚点：淘汰序最后（分支复用的唯一入口）。
                crate::gdn::SnapRole::Fork => (3, c.depth as u64, c.last_use),
            }
        };
        let gpu = order_snap_victims_scoped(
            policy,
            state
                .evict_candidates(protect_snaps)
                .into_iter()
                .filter(|c| {
                    c.tier == Tier::Gpu
                        && c.snap.is_some_and(|k| {
                            state.snap_durability(k) != Some(SnapDurability::Transient)
                        })
                })
                .collect(),
            state,
            active_sessions,
        )?;
        let host = order_snap_victims_scoped(
            policy,
            state
                .evict_candidates(protect_snaps)
                .into_iter()
                .filter(|c| c.tier == Tier::Host && c.snap.is_some())
                .collect(),
            state,
            active_sessions,
        )?;
        // 需要几张 GPU 快照下沉才能覆盖 snap_goal。
        let mut need = 0usize;
        let mut bytes = 0usize;
        for c in &gpu {
            if bytes >= snap_goal {
                break;
            }
            if c.bytes > 0 {
                need += 1;
                bytes += c.bytes;
            }
        }
        for (g, h) in gpu.iter().take(need).zip(host.iter()) {
            if snap_key(h) > snap_key(g) {
                break;
            }
            let Some(key) = h.snap else { continue };
            if !state.snap_drop_allowed(key) {
                continue;
            }
            v.out.push(EvictOut::Snap {
                key,
                sink: Sink::Drop,
            });
            snap_host_room += 1;
        }
    }

    if got_snap < snap_goal {
        cands.extend(
            state
                .evict_candidates(protect_snaps)
                .into_iter()
                .filter(|c| c.tier == Tier::Gpu),
        );
    }
    for c in order_evict_candidates(policy, cands, state, active_sessions)? {
        if got_slots >= kv_goal && got_snap >= snap_goal {
            break;
        }
        match c.domain {
            ResourceDomain::Kv => {
                let Some(tail) = c.chain else { continue };
                if got_slots >= kv_goal {
                    continue;
                }
                // **尾段 Host 票**（2026-11-29 §32.5）：不再整链下沉。
                // span 取未保护尾段，并封顶 `缺口 + headroom`，避免
                // “缺 96 页、搬 4690 页”。半截链在设备上保留前缀，
                // 后续仍可继续命中。
                let full_span = c.bytes / slot_bytes;
                let remain = kv_goal.saturating_sub(got_slots).max(1);
                let span = host_tail_span(full_span, remain);
                if span == 0 || span > kv_host_room {
                    continue;
                }
                v.out.push(EvictOut::Kv {
                    chain: tail,
                    sink: Sink::Host,
                    span,
                });
                picked.push(tail);
                kv_host_room -= span;
                got_slots += span;
            }
            ResourceDomain::State => {
                let Some(key) = c.snap else { continue };
                if got_snap >= snap_goal || snap_host_room == 0 {
                    continue;
                }
                // 生成段快照 = 逐出即丢(下沉一条 159 MiB 换不回共享价值)
                if state.snap_durability(key) == Some(SnapDurability::Transient) {
                    continue;
                }
                v.out.push(EvictOut::Snap {
                    key,
                    sink: Sink::Host,
                });
                snap_host_room -= 1;
                got_snap += c.bytes;
            }
        }
    }

    // ── 轮 1.5:**宿主满 ⇒ 把宿主里最冷的挪到磁盘**(腾宿主位;内容不丢) ────────
    //
    // 层级律:**逐层**(设备 → 宿主 → 磁盘)。设备上的块不直连磁盘 —— 先落宿主
    // (轮一),宿主满了再把宿主里最冷的挪到盘(本轮的活),于是**下一拍**宿主有位,
    // 轮一就能继续接设备块。代价 = 一拍延迟(需求/压力节点每拍都跑 ⇒ 实际可忽略),
    // 换来的是**内容永不先丢**(用户裁决 2026-10-19:不急着丢)。
    //
    // `Transient` 快照照旧不写盘(写 159 MiB 换不回共享价值 ⇒ 只配 Drop)。
    if disk_kv > 0 || disk_snap > 0 {
        let mut cands15: Vec<EvictCandidate> = Vec::new();
        if room.disk_kv_slots > 0 {
            // **整链搬盘**(S6.1):只挪宿主里的叶会拆散链 ⇒ 盘上只剩尾部,
            // 重启重建不出"从根起的前缀"(命中语义要求连续)⇒ 必须**整链都在宿主**
            // 才出票;链装不下 = 不出票(半链无复用价值,与 §14.6 同一律)。
            //
            // ⚠️ **不排除本拍轮一的票**:`apply_verdict` 按序执行(Host 在前、Disk 在后)
            // ⇒ 同拍可以"设备 → 宿主 → 磁盘"两跳完成;排除掉就永远只能搬"上一拍的宿主"
            // (真机定谳:轮一刚沉的链被 `picked` 挡掉 ⇒ 磁盘票恒零)。
            for (tail, span, last_use) in kv.host_chain_candidates(&picked) {
                if span == 0 || span > disk_kv || picked.contains(&tail) {
                    continue;
                }
                cands15.push(EvictCandidate {
                    domain: ResourceDomain::Kv,
                    tier: Tier::Host,
                    // 用 span 编码"整链块数"(engine 按 `chain_blocks` 逐块搬)
                    bytes: span * slot_bytes,
                    last_use,
                    protect_weight: 0,
                    session: kv.session_of(tail),
                    depth: kv.depth_of(tail),
                    chain: Some(tail),
                    snap: None,
                });
                if cands15.len() >= room.disk_kv_slots {
                    break;
                }
            }
        }
        if disk_snap > 0 {
            // 同 KV 的次序理由:本拍轮一刚沉到宿主的快照也可以在 Disk 票里继续走
            // (执行序 Host → Disk),不因 `already_snap` 挡掉。
            cands15.extend(
                state
                    .evict_candidates(protect_snaps)
                    .into_iter()
                    .filter(|c| c.tier == Tier::Host)
                    .filter(|c| {
                        c.snap
                            .map(|k| state.snap_durability(k) != Some(SnapDurability::Transient))
                            .unwrap_or(true)
                    }),
            );
        }
        for c in order_evict_candidates(policy, cands15, state, active_sessions)? {
            if disk_kv == 0 && disk_snap == 0 {
                break;
            }
            match c.domain {
                ResourceDomain::Kv => {
                    let Some(tail) = c.chain else { continue };
                    let span = (c.bytes / slot_bytes).max(1);
                    if disk_kv == 0 || span > disk_kv {
                        continue;
                    }
                    let take = if host_disk_only {
                        if got_host_kv >= host_kv_goal {
                            continue;
                        }
                        span.min(host_kv_goal - got_host_kv)
                    } else {
                        span
                    };
                    if take == 0 {
                        continue;
                    }
                    v.out.push(EvictOut::Kv {
                        chain: tail,
                        sink: Sink::Disk,
                        span: take,
                    });
                    picked.push(tail);
                    disk_kv -= take;
                    got_host_kv += take;
                    host_relief_host = true;
                }
                ResourceDomain::State => {
                    let Some(key) = c.snap else { continue };
                    if disk_snap == 0 {
                        continue;
                    }
                    if host_disk_only && got_host_snap >= host_snap_goal {
                        continue;
                    }
                    v.out.push(EvictOut::Snap {
                        key,
                        sink: Sink::Disk,
                    });
                    disk_snap -= 1;
                    got_host_snap += 1;
                    // **设备侧“腾出字节”也要记账**（2026-12-04）：
                    // Disk 票把快照搬出设备，等价于满足了 `snap_goal`；
                    // 旧实现只加 `got_host_snap` ⇒ 缺口没凑够也不 deny
                    // （计划面静默欠账，S11 门抓到）。
                    if !host_disk_only {
                        got_snap += c.bytes;
                    }
                    host_relief_host = true;
                }
            }
        }
    }

    // ── 轮二:宿主与磁盘都放不下 ⇒ 驱逐(内容真丢;次序律最后一步) ───────────
    //
    // **`host_relief` 优先**(内容不丢):本轮已把宿主里最冷的挪去磁盘 ⇒
    // 宿主位下一拍就回来。此时**不做 Drop、不 deny** —— 设备缺口留一拍
    // (节点每拍都跑);代价是那一拍 `ensure_for_len` 可能响亮拒,而丢掉的是内容。
    let mut n_bulk = 0usize;
    let mut n_trickle = 0usize;
    let mut n_cands2 = 0usize;
    if !host_disk_only
        && !host_relief
        && !host_relief_host
        && (got_slots < kv_goal || got_snap < snap_goal)
    {
        let mut cands2: Vec<EvictCandidate> = Vec::new();
        if got_slots < kv_goal {
            // 叶级:丢尾部不动链头(前缀仍可复用)。已出票的链尾已在 `picked` 里。
            // **P0 修正**：活跃 turn/会话持着的块 `refs > 1`，plan 不得把它
            // 列进 Drop 票（执行侧只会 Busy 跳过，制造 plan 级过度承诺）。
            cands2.extend(kv.evict_candidates(&picked).into_iter().filter(|c| {
                c.tier == Tier::Gpu && c.chain.is_some_and(|chain| kv.device_leaf_is_cache(chain))
            }));
        }
        if got_snap < snap_goal {
            cands2.extend(
                state
                    .evict_candidates(protect_snaps)
                    .into_iter()
                    .filter(|c| {
                        c.tier == Tier::Gpu
                            && !v.out.iter().any(
                                |o| matches!(o, EvictOut::Snap { key, .. } if Some(*key) == c.snap),
                            )
                    }),
            );
        }
        n_cands2 = cands2.len();
        for c in order_evict_candidates(policy, cands2, state, active_sessions)? {
            if got_slots >= kv_goal && got_snap >= snap_goal {
                break;
            }
            match c.domain {
                ResourceDomain::Kv => {
                    let Some(tail) = c.chain else { continue };
                    if got_slots >= kv_goal {
                        continue;
                    }
                    // **整枝塌缩**（2026-10-23）：一张票 = 从叶往上到**分叉点**的整段
                    // （只走"父无兄弟"的唯一子链；共享前缀永远不动）。执行侧
                    // `prune_branch` 再逐块校验引用（活跃会话持有则停）。
                    // **整枝塌缩只在"没有分层可搬"时启用**(2026-10-23):
                    // 有宿主/磁盘层时保持逐块(既有语义:先让链缩小到装得进宿主,
                    // 再由轮一/轮 1.5 搬走 —— 内容不丢);没有分层时逐块要 O(深度)
                    // 个调度轮,整枝一次丢才合理。
                    // 何时允许整枝：
                    // · **没有分层可搬**（宿主/磁盘都没有）⇒ 只能丢，一次丢干净；
                    // · **这条链这一轮搬不走**：装不下宿主余位，**或前缀被活跃面
                    //   钉住**（`chain_down_span = None`：链内某块 refs≠1）。
                    //   后一种是 2026-11-08 定谳的池毒化：活跃 turn 持着一块
                    //   共享前缀 ⇒ 所有共享该前缀的缓存链全都不可下沉；逐块丢
                    //   在“长链 × 多链”上每拍只能凑 5–9 槽（实测），起 267 槽
                    //   的 turn 永远凑不够。
                    // · 或开了 `bulk_drop_when_tier_full` 且装不下（既有语义）。
                    // 有分层且装得下且无人钉住 ⇒ 保持逐块（轮一/轮 1.5 会搬走）。
                    //
                    // ⚠️ 塌缩长度必须**∩ 从尾向内连续可丢的长度**：
                    // `collapsible_span` 只看分叉点，可能跨过被钉住的中间块；
                    // `prune_branch` 会在那里停 ⇒ 计划不可越过（否则本拍腾位
                    // 过度承诺，`got_slots` 虚高，下一步还是撞墙）。
                    let span_full = kv.collapsible_span(tail);
                    let droppable = kv.droppable_tail_span(tail);
                    let no_tier = room.host_kv_slots == 0 && room.disk_kv_slots == 0;
                    let busy = kv.chain_dev_span(tail).is_none();
                    let tier_cannot_take = busy || span_full > kv_host_room;
                    // **无盘层 + 前场节点（Admit/Grow）**：宿主就是终点站，链装不下
                    // 余位时只能丢；整枝丢的**损失上界 = 本拍缺口**（`goal - got`
                    // 封顶），与逐块丢相同，但逐块每拍每链只丢 1 块 ⇒ 长链永远追不上
                    // 缺口（2026-11-08 第 7 轮：9 条长链 + 一个活跃 turn ⇒ 每拍 5–6 槽）。
                    //
                    // 压力/空转（force）**不走这条**：那些节点每拍可重试，逐块把链
                    // 削到装得进宿主再下沉 = 内容优先保留（`drop_span_stays_one…` 门）。
                    let no_disk = room.disk_kv_slots == 0;
                    let bulk = no_tier
                        || busy
                        || (!force && no_disk && tier_cannot_take)
                        || (room.bulk_drop_when_tier_full && tier_cannot_take);
                    let protect_span = protected_tail_span(kv, tail, protect_chains);
                    if protect_span == 0 {
                        continue; // 叶就在保护面内：整枝不可越
                    }
                    let span = if bulk {
                        span_full
                            .min(droppable)
                            .min(protect_span)
                            .clamp(1, kv_goal - got_slots)
                    } else {
                        1
                    };
                    if bulk {
                        n_bulk += 1;
                    } else {
                        n_trickle += 1;
                    }
                    v.out.push(EvictOut::Kv {
                        chain: tail,
                        sink: Sink::Drop,
                        span,
                    });
                    got_slots += span;
                }
                ResourceDomain::State => {
                    let Some(key) = c.snap else { continue };
                    if got_snap >= snap_goal || !state.snap_drop_allowed(key) {
                        // A4：共享/Turn pin 不 Drop；单 Session 软 holder 允许无下一层时 Drop。
                        continue;
                    }
                    v.out.push(EvictOut::Snap {
                        key,
                        sink: Sink::Drop,
                    });
                    got_snap += c.bytes;
                }
            }
        }
    }

    // **诊断（低频）**：有设备叶候选、零 Host 票、却走了 Drop —— 说明轮一
    // 的"宿主余位"判据与轮二的候选面不一致。这一行直接给出三个数：
    // 候选首条的设备块数 / 轮一入场余位 / 当前余位（2026-12-03 fork 现场）。
    let n_host_tickets = v.out.iter().filter(|o| o.sink() == Sink::Host).count();
    let n_drop_tickets = v.out.iter().filter(|o| o.sink() == Sink::Drop).count();
    if n_host_tickets == 0 && n_drop_tickets > 0 && diag_cands.0 > 0 {
        owl_shared::log_info!(
            "store",
            "分叉诊断: 候选 {} 条 / 首条设备块 {} / 轮一余位 {} / 现余位 {} / 目标 {} 块",
            diag_cands.0,
            diag_cands.1,
            host_room0,
            kv_host_room,
            kv_goal
        );
    }

    // ── ③ 仍不足 ⇒ 拒(不许动活跃面;腾过宿主的一拍不算"凑不够") ──────────
    let host_kv_short = got_host_kv < host_kv_goal;
    let host_snap_short = got_host_snap < host_snap_goal;
    // **“下一拍还能继续搬”才算乐观**（2026-12-04）：
    // 旧判据只要本轮出过一张 relief 票就不 deny —— 盘位只有 1、需求 3 张时，
    // 下一拍已无盘可写，缺口永远补不上却不报账（S11 门抓到）。
    // 现在要求：出过票 **且** 盘层还有余位，才把缺口留到下一拍。
    let relief_has_next = (host_relief || host_relief_host) && (disk_kv > 0 || disk_snap > 0);
    if host_kv_short
        || host_snap_short
        || (!relief_has_next && (got_slots < kv_goal || got_snap < snap_goal))
    {
        let mut why = format!(
            "{} 判据:KV 需求 {} 槽(自由 {}),状态快照域需求 {} B,宿主需求 {} KV 块/{} 快照;\
             可搬面凑出 {} 槽/{} B/{} KV 宿主块/{} 宿主快照\
             (短 {} 槽/{} B/{} KV/{} 快照);\
             轮零余位 {} 槽/最小可沉链 {:?};轮二候选 {} 条(整枝 {}/逐块 {});\
             宿主预算 KV {} B/{} 槽、状态快照域 {} 张",
            kv.label(),
            kv_goal,
            kv.slots_free(),
            snap_goal,
            host_kv_goal,
            host_snap_goal,
            got_slots,
            got_snap,
            got_host_kv,
            got_host_snap,
            kv_goal.saturating_sub(got_slots),
            snap_goal.saturating_sub(got_snap),
            host_kv_goal.saturating_sub(got_host_kv),
            host_snap_goal.saturating_sub(got_host_snap),
            host_room0,
            min0,
            n_cands2,
            n_bulk,
            n_trickle,
            kv.host_budget_bytes(),
            room.host_kv_slots,
            room.host_snap_slots,
        );
        if force {
            why.push_str("(压力/空转:目标腾出量)");
        }
        v.deny = Some(why);
    }
    Ok(v)
}

/// **同一会话组内只重排状态快照域**（v4）：KV 候选位置不变，快照按
/// `Transient → History → Tail`；History 保持 `policy.order` 的新鲜度序，
/// Tail 按边界深度（最老先走）。目的 = host 下沉/溢盘时不要在 History
/// 之前先搬 Tail。
fn order_state_in_session(group: &mut [EvictCandidate], state: &StateStore) {
    use crate::gdn::{SnapDurability, SnapRole};
    let idx: Vec<usize> = group
        .iter()
        .enumerate()
        .filter(|(_, c)| c.domain == ResourceDomain::State)
        .map(|(i, _)| i)
        .collect();
    if idx.len() < 2 {
        return;
    }
    let mut snaps: Vec<EvictCandidate> = idx.iter().map(|&i| group[i].clone()).collect();
    // `sort_by_key` 稳定 ⇒ History 保留 policy 的 LRU/LRFU 序。
    snaps.sort_by_key(|c| {
        let Some(k) = c.snap else {
            return (3u8, 0usize, 0u64);
        };
        if state.snap_durability(k) == Some(SnapDurability::Transient) {
            return (0, 0, 0);
        }
        match state.snap_role(k).unwrap_or(SnapRole::History) {
            SnapRole::History => (1, 0, 0),
            SnapRole::Tail => (2, c.depth, 0),
            // 分叉锚点：同组内排在 Tail 之后（最后才动）。
            SnapRole::Fork => (3, c.depth, 0),
        }
    });
    for (slot, c) in idx.into_iter().zip(snaps) {
        group[slot] = c;
    }
}

/// **KV 淘汰出序**：顺序只按候选的会话归属（冷热/保护权重）与策略算。
///
/// `active_sessions` 仅是调用方会话事实，**不得作为整会话硬排除**：
/// 同一会话里本次请求命中的前缀已在 `protect_chains` 里受保护；前缀之后的
/// 旧尾（stale tail）必须可下沉/过期，否则单会话请求会被自己的旧链锁死
/// （现场：完整预算欠 122 页，可驱逐字节 3.4GB，但所有候选因 session 被
/// 整包过滤 ⇒ 候选 0 票 ⇒ 误报 `回收不可执行`）。真正的保护粒度是
/// 块级 `protect_chains` / 槽引用 `refs`，不是 session id。
pub(crate) fn order_candidates_scoped(
    policy: &dyn EvictPolicy,
    cands: Vec<EvictCandidate>,
    state: &StateStore,
    _active_sessions: &[u64],
) -> StoreResult<Vec<EvictCandidate>> {
    // ① **事实档**:`Transient` 快照最前(生成段,逐出即丢、零代价)
    let mut first: Vec<EvictCandidate> = Vec::new();
    let mut rest: Vec<EvictCandidate> = Vec::new();
    for c in cands {
        let transient = c.domain == ResourceDomain::State
            && c.snap
                .map(|k| state.snap_durability(k) == Some(SnapDurability::Transient))
                .unwrap_or(false);
        if transient {
            first.push(c);
        } else {
            rest.push(c);
        }
    }
    policy.order(&mut first)?;

    // ② **会话档 + 策略档（2026-10-23 改判：去掉"深度为主键"）**
    //
    // 前缀缓存是**树**（内容身份 = 父链哈希）：一个节点可以有多个孩子 = 分叉。
    // 在这种结构里做淘汰，只有两条规则站得住：
    //   1. **只有叶可逐**（结构律，由 `PrefixTree` 保证 —— 逐父节点会孤儿化整条子树）；
    //   2. **叶之间按"这一枝有多冷"排**（策略律；LRU 缺省 = 历史更久的那枝先走）。
    //
    // 旧实现把 `depth` 当**全局主键**（深者先逐），它的本意是"每个会话先削自己的
    // 末端"，但在树形分叉下 depth 与"冷热"无关：会把**刚用过的活尾巴**先逐掉，
    // 却留下一条更冷、更短的枝（与快照面 2026-10-23 修掉的是同一个病）。
    // 现在：会话之间按"该会话**最近一次使用**"（`max(last_use)`，冷会话先，
    // 无主最后）；**会话内交给 `EvictPolicy`（缺省 LRU）**。`depth` 仍记账
    // （诊断/口径），但不再参与排序。
    //
    // ⚠️ 不能用 `min(last_use)`：长会话的旧前缀会让整个会话被误判成冷会话，
    // 150K 单会话真机就是被这个键先挑走的（2026-11-29 §32.5）。
    let mut sess_recent: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    let mut sess_protect: std::collections::BTreeMap<u64, u16> = std::collections::BTreeMap::new();
    for c in &rest {
        let e = sess_recent.entry(c.session).or_insert(0);
        *e = (*e).max(c.last_use);
        let p = sess_protect.entry(c.session).or_insert(0);
        *p = (*p).max(c.protect_weight);
    }
    let mut groups: std::collections::BTreeMap<u64, Vec<EvictCandidate>> =
        std::collections::BTreeMap::new();
    for c in rest {
        groups.entry(c.session).or_default().push(c);
    }
    let mut keys: Vec<u64> = groups.keys().copied().collect();
    // 会话档：有 protect_weight 的整组排后；活跃/排队会话再作为**软优先级**
    // 排到空闲会话之后（不是整包硬排除）。同一会话内部仍由 EvictPolicy 出序。
    // 这样先回收空闲会话的冷缓存，只有没有别的候选时才动活跃会话的未保护旧尾。
    keys.sort_by_key(|s| {
        (
            *s == crate::policy::NO_SESSION,
            *sess_protect.get(s).unwrap_or(&0),
            usize::from(_active_sessions.contains(s)),
            *sess_recent.get(s).unwrap_or(&0),
        )
    });
    let mut ordered: Vec<EvictCandidate> =
        Vec::with_capacity(groups.values().map(|g| g.len()).sum());
    for k in keys {
        if let Some(mut g) = groups.remove(&k) {
            policy.order(&mut g)?;
            order_state_in_session(&mut g, state);
            ordered.extend(g);
        }
    }
    Ok(first.into_iter().chain(ordered).collect())
}

/// 同一角色内按会话冷度分组，再交给策略/深度序。
fn order_snap_role_group(
    policy: &dyn EvictPolicy,
    group: Vec<EvictCandidate>,
    tail_by_depth: bool,
) -> StoreResult<Vec<EvictCandidate>> {
    // **会话冷度 = 最近一次使用（max）**：长会话的一张老 History 不能把
    // 整条会话误判成冷会话（旧 min 口径会把活跃长会话先淘汰）。
    let mut sess_cold: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    for c in &group {
        let e = sess_cold.entry(c.session).or_insert(0);
        *e = (*e).max(c.last_use);
    }
    let mut by_session: std::collections::BTreeMap<u64, Vec<EvictCandidate>> =
        std::collections::BTreeMap::new();
    for c in group {
        by_session.entry(c.session).or_default().push(c);
    }
    let mut keys: Vec<u64> = by_session.keys().copied().collect();
    keys.sort_by_key(|s| {
        (
            *s == crate::policy::NO_SESSION,
            *sess_cold.get(s).unwrap_or(&0),
        )
    });
    let mut out = Vec::new();
    for k in keys {
        if let Some(mut g) = by_session.remove(&k) {
            if tail_by_depth {
                // Tail：只从最老的边界开始，最新尾锚点最后。
                g.sort_by_key(|c| (c.depth, c.last_use));
            } else {
                // History：局部密度优先（与 `StateStore::admit_snap` 同一口径）。
                order_uniform_history(policy, &mut g)?;
            }
            out.extend(g);
        }
    }
    Ok(out)
}

/// **History 快照的均匀性出序**：反复删“左右相邻 gap 之和最小”的内部点。
///
/// 与 `StateStore::admit_snap` 的单次 victim 选择同一口径：从密集处先削，
/// 端点保留；少于 3 个点时回退到 `EvictPolicy`（通常是 LRU）。
fn order_uniform_history(
    policy: &dyn EvictPolicy,
    group: &mut Vec<EvictCandidate>,
) -> StoreResult<()> {
    if group.len() < 3 {
        return policy.order(group);
    }
    let mut remaining: Vec<EvictCandidate> = group.clone();
    let mut out = Vec::with_capacity(group.len());
    while remaining.len() >= 3 {
        // F10：len ≥ 3 ⇒ 内部点 `1..len-1` 至少有一个。第一个内部点直接作初值，
        // 类型上即非空，无需 `Option` / `expect`。比较 = 四元组字典序（与原 `better`
        // 逻辑等价），并列时取下标靠前者（严格小于才替换）。
        let mut best = uniform_gap_key(&remaining, 1);
        for i in 2..remaining.len() - 1 {
            let key = uniform_gap_key(&remaining, i);
            if (key.0, key.1, key.2, key.3) < (best.0, best.1, best.2, best.3) {
                best = key;
            }
        }
        out.push(remaining.remove(best.4));
    }
    policy.order(&mut remaining)?;
    out.extend(remaining);
    *group = out;
    Ok(())
}

/// 均匀性出序的内部点键：`(左右 gap 之和, 较大 gap, last_use, depth, 下标)`，越小越先逐。
/// 要求 `1 <= i <= len-2`（调用方保证；越界即结构性错误，由索引检查兜底）。
fn uniform_gap_key(rem: &[EvictCandidate], i: usize) -> (u128, u128, u64, usize, usize) {
    let left = rem[i].depth.saturating_sub(rem[i - 1].depth) as u128;
    let right = rem[i + 1].depth.saturating_sub(rem[i].depth) as u128;
    (
        left + right,
        left.max(right),
        rem[i].last_use,
        rem[i].depth,
        i,
    )
}

/// **快照槽位出序**(专用;2026-10-23 —— 与 KV 块的"末端先削"脱钩)。
///
/// 为什么不能沿用 [`order_candidates`] 的会话深度档:那条规则是为 **KV 块**
/// 立的(父块被逐 ⇒ 子链不可达),对**快照**并不成立 —— 每条快照按自己的边界
/// 身份独立键控,逐掉浅的不会让深的失效。而"深度大者先逐"恰好会**先逐掉
/// 最有用的一条**:会话**上一轮的尾巴**既是指令续写的前缀复用面,也是
/// 前缀无感删除的 GDN 恢复点(实测:滑窗 6 轮后 `snap_device_slots=4/16` 都把尾巴
/// 逐掉 ⇒ 删除退化为全量重算)。
///
/// v4 语义 = **Transient → History → Tail**:
/// 1. `Transient`(生成段快照,逐出零代价)最前;
/// 2. `History` 先走（会话冷度；同会话内按局部密度，从密集处先逐）；
/// 3. `Tail` 最后走，且从最老边界开始（最新尾锚点最后）。
pub(crate) fn order_snap_victims(
    policy: &dyn EvictPolicy,
    cands: Vec<EvictCandidate>,
    state: &StateStore,
) -> StoreResult<Vec<EvictCandidate>> {
    order_snap_victims_scoped(policy, cands, state, &[])
}

/// **快照专用出序（独立于 KV 的淘汰策略）**。
///
/// v4 语义 = **Transient → History → Tail → Fork**：
/// 1. `Transient`（生成段快照，逐出即丢、零代价）最前；
/// 2. `History` 次之，同会话内按均匀/局部密度淘汰（从密集处先削）；
/// 3. `Tail` 最后才动，且从最老边界（depth 小）开始，最新尾最后；
/// 4. `Fork` 分叉锚点保护到最后。
///
/// **不按 KV 的活跃会话硬排除**：快照只靠 Tail 保护与 `protect` 点名硬面；
/// 活跃会话的旧 History 仍可被稀疏淘汰，否则槽满会跳过新 Tail 捕获，
/// 前缀复用面只能退回旧快照（TTFT 阶梯抬升）。
/// `active_sessions` 仅为调用面兼容保留，不参与快照候选过滤。
pub(crate) fn order_snap_victims_scoped(
    policy: &dyn EvictPolicy,
    cands: Vec<EvictCandidate>,
    state: &StateStore,
    _active_sessions: &[u64],
) -> StoreResult<Vec<EvictCandidate>> {
    use crate::gdn::{SnapDurability, SnapRole};
    let mut transient = Vec::new();
    let mut history = Vec::new();
    let mut tail = Vec::new();
    let mut fork = Vec::new();
    for c in cands {
        if c.snap.and_then(|k| state.snap_durability(k)) == Some(SnapDurability::Transient) {
            transient.push(c);
            continue;
        }
        match c
            .snap
            .and_then(|k| state.snap_role(k))
            .unwrap_or(SnapRole::History)
        {
            SnapRole::History => history.push(c),
            SnapRole::Tail => tail.push(c),
            SnapRole::Fork => fork.push(c),
        }
    }
    policy.order(&mut transient)?;
    let mut out = transient;
    out.extend(order_snap_role_group(policy, history, false)?);
    out.extend(order_snap_role_group(policy, tail, true)?);
    out.extend(order_snap_role_group(policy, fork, true)?);
    Ok(out)
}

/// **混合域候选**：KV 与快照各自用本账域淘汰策略出序，再拼成同一批票。
/// 两个账域目标（`Need.slots` / `Need.snap_bytes`）互相独立，不能把快照候选
/// 交给 KV 的会话/树策略排序；`active_sessions` 参数不参与整包过滤。
fn order_evict_candidates(
    policy: &dyn EvictPolicy,
    cands: Vec<EvictCandidate>,
    state: &StateStore,
    active_sessions: &[u64],
) -> StoreResult<Vec<EvictCandidate>> {
    let (kv, snaps): (Vec<_>, Vec<_>) = cands
        .into_iter()
        .partition(|c| c.domain == ResourceDomain::Kv);
    let mut out = order_candidates_scoped(policy, kv, state, active_sessions)?;
    out.extend(order_snap_victims_scoped(
        policy,
        snaps,
        state,
        active_sessions,
    )?);
    Ok(out)
}

// ===========================================================================
// StoreCore 容量计划入口（原 `tier/hooks/core.rs`）
// ===========================================================================

impl StoreCore {
    /// **共享宿主层的可用字节**（唯一口径：预算余量 + 两个账域空转缓冲）。
    ///
    /// 为什么必须把空转加回来（2026-12-03 定谳）：`SharedTierBudget::used_bytes()`
    /// 按设计包含"空转缓冲"（已分配、可立即复用的 pinned 块）。若计划面只看
    /// `available_bytes()`，这些可复用缓冲就成了"既占预算又不可用"，宿主看起来
    /// 永远满 —— 实测 resident 950 MiB / 池 8 GiB 却报 `available = 4.3 MiB`，
    /// 于是把 KV 整链判给磁盘，下一轮再从盘读回（每轮 +55~227 ms TTFT）。
    ///
    /// 执行面 `HostTier::free_slots()` 早就把空转加回来了；计划面必须同源。
    pub(crate) fn host_spare_bytes(&self) -> StoreResult<usize> {
        match self.kv_blocks.shared_host_budget() {
            Some(b) => Ok(b
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .available_bytes()
                .saturating_add(self.kv_blocks.host_free_bytes())
                .saturating_add(self.snapshot.host.free_bytes())),
            // 非共享档：两个账域各自一本账，等价于各自的 free_slots × 单块字节。
            None => Ok(self
                .kv_blocks
                .host_free_slots()?
                .saturating_mul(self.kv_blocks.host_slot_bytes())
                .saturating_add(
                    self.snapshot
                        .host
                        .free_slots()?
                        .saturating_mul(self.snap_file_bytes()),
                )),
        }
    }

    /// **唯一调度入口**(§30):给需求 ⇒ 两个账域统一的“谁走谁进/拒”。纯 host、零 I/O。
    ///
    /// 判据全在 [`crate::tier::hooks::plan_capacity`](唯一产地);本方法只做两件事:
    /// 算各层可容纳量与“盘层是否启用”、把 `StoreCore` 的两个账域账与策略对象递进去。
    /// engine 在**段边界**调本方法取单,自己发 `swap`/`drop`(§21 裁决)。
    pub fn plan_need(
        &self,
        need: crate::tier::hooks::Need,
        protect: &Protected,
    ) -> StoreResult<crate::tier::hooks::Verdict> {
        // **共享池的容量视图**（2026-11-18）：两个账域看到的是同一本余量。
        // `plan_capacity` 仍按“KV 槽 / 快照条”两个单位出票，所以这里按需求
        // 字节把总余量**保守切分**（份额之和 ≤ 总余量；不会双算）。
        let host_only = need.host_kv_slots > 0 || need.host_snap_slots > 0;
        let kv_slot = self.kv_blocks.host_slot_bytes().max(1);
        let snap_slot = self.snap_file_bytes().max(1);
        let kv_demand = need
            .host_kv_slots
            .saturating_mul(kv_slot)
            .saturating_add(if host_only {
                0
            } else {
                need.slots.saturating_mul(kv_slot)
            });
        let snap_demand = need
            .host_snap_slots
            .saturating_mul(snap_slot)
            .saturating_add(need.snap_bytes);
        // **两层「还剩多少」必须同源**（2026-12-03 定谳，别再用第二套口径）。
        //
        // `SharedTierBudget::used_bytes()` 按设计**含空转缓冲**（已分配、可复用
        // 的 pinned 块）。若计划面只用 `available_bytes()`，空转就成了"既占预算
        // 又不可用"，宿主看起来永远是满的 —— 实测：真实 resident 950 MiB / 池
        // 8 GiB，而计划面读到 `available = 4.3 MiB`，于是把 KV 整链判给磁盘，
        // 下一轮再从盘读回（每轮 +55~227 ms 的 TTFT，纯属账目自伤）。
        //
        // 执行面 `HostTier::free_slots()` 早已把空转加回来（`free.len() +
        // shared_free / block`）。计划面必须用同一式子：可用 = 预算余量 +
        // 两个账域空转缓冲。
        let (host_kv_slots, host_snap_slots) = {
            let spare = self.host_spare_bytes()?;
            let (kv_bytes, snap_bytes) = split_shared_bytes(spare, kv_demand, snap_demand);
            (kv_bytes / kv_slot, snap_bytes / snap_slot)
        };
        let disk_kv_block = self
            .disk
            .kv
            .as_ref()
            .map(|d| d.block_bytes())
            .unwrap_or(1)
            .max(1);
        let disk_snap_block = self
            .disk
            .snap
            .as_ref()
            .map(|d| d.block_bytes())
            .unwrap_or(1)
            .max(1);
        let disk_kv_demand = need
            .host_kv_slots
            .saturating_mul(disk_kv_block)
            .saturating_add(if host_only {
                0
            } else {
                need.slots.saturating_mul(disk_kv_block)
            });
        let disk_snap_demand = need
            .host_snap_slots
            .saturating_mul(disk_snap_block)
            .saturating_add(need.snap_bytes);
        let (disk_kv_slots, disk_snap_slots) = match self.disk.kv.as_ref() {
            Some(d) => {
                let free = match d.shared_budget() {
                    Some(b) => b
                        .lock()
                        .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                        .available_bytes(),
                    None => d.budget_bytes().saturating_sub(d.used_bytes()),
                };
                let (kv_bytes, snap_bytes) =
                    split_shared_bytes(free, disk_kv_demand, disk_snap_demand);
                (kv_bytes / disk_kv_block, snap_bytes / disk_snap_block)
            }
            None => (0, 0),
        };
        let room = crate::tier::hooks::Room {
            host_enabled: self.kv_blocks.host_enabled() || self.snapshot.host.budget_bytes() > 0,
            host_kv_slots,
            host_snap_slots,
            disk_kv_slots,
            disk_snap_slots,
            disk_enabled: self.disk.kv.is_some() || self.disk.snap.is_some(),
            bulk_drop_when_tier_full: self.gate.bulk_drop_when_tier_full,
        };
        crate::tier::hooks::plan_capacity_scoped(
            &self.kv_blocks,
            &self.snapshot.state,
            self.gate.evict.as_ref(),
            need,
            &protect.chains,
            &protect.snaps,
            &protect.active_sessions,
            room,
        )
    }
}

/// 按需求字节把共享余量切成两份（份额之和 ≤ `free`）。
///
/// 目的不是“公平”，而是**不超发**：`plan_capacity` 的两个账域槽位单位不同，
/// 若各自都拿总余量就会双算。需求为零的一侧拿 0；两侧都有需求时按字节比例。
fn split_shared_bytes(free: usize, a: usize, b: usize) -> (usize, usize) {
    if a == 0 && b == 0 {
        return (0, 0);
    }
    if a == 0 {
        return (0, free);
    }
    if b == 0 {
        return (free, 0);
    }
    let total = a as u128 + b as u128;
    let a_share = (free as u128 * a as u128 / total) as usize;
    (a_share.min(free), free - a_share.min(free))
}

// **自证(§30.4)**:判据唯一由本文件的 `plan_capacity` 承担 ——
// `StoreCore::plan_need` 是唯一生产入口,`StoreCore::plan_evict`/旧 `hooks::plan` 已删除;
// `KvStore::ensure_for_len` 已改为**纯分配**(Phase 2,2026-10-25),
// 不再逐缓存；`ops.ensure_evicted` 是回归门（应恒 0）。

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::id::ChainHash;
    use crate::policy::EvictPolicyKind;

    fn cand(session: u64, depth: usize, last_use: u64, chain: u64) -> EvictCandidate {
        EvictCandidate {
            domain: ResourceDomain::Kv,
            tier: Tier::Gpu,
            bytes: 1,
            last_use,
            protect_weight: 0,
            chain: Some(ChainHash::new(chain)),
            snap: None,
            session,
            depth,
        }
    }

    /// A6：同 chain 去重；设备票总量封顶；Disk 票不占设备预算。
    /// F10 回归：均匀性出序并列时取 depth 小者（口径与重写前一致）。
    #[test]
    fn uniform_history_tie_breaks_by_depth() {
        // depth 0/1/5/6：内部点 1 与 2 的 (gap 和, 最大 gap) 并列 ⇒ depth 小者先逐
        let mut g = vec![
            cand(1, 0, 5, 1),
            cand(1, 1, 5, 2),
            cand(1, 5, 5, 3),
            cand(1, 6, 5, 4),
        ];
        order_uniform_history(&crate::policy::LruPolicy, &mut g).expect("出序");
        assert_eq!(g[0].depth, 1, "并列时 depth 小者先逐");
        assert_eq!(g[1].depth, 5);
    }

    #[test]
    fn kv_tickets_are_deduped_and_device_budget_capped() {
        let c1 = ChainHash::new(1);
        let c2 = ChainHash::new(2);
        let c3 = ChainHash::new(3);
        let mut v = Verdict {
            out: vec![
                EvictOut::Kv {
                    chain: c1,
                    sink: Sink::Drop,
                    span: 100,
                },
                EvictOut::Kv {
                    chain: c1,
                    sink: Sink::Host,
                    span: 50,
                },
                EvictOut::Kv {
                    chain: c2,
                    sink: Sink::Host,
                    span: 100,
                },
                EvictOut::Kv {
                    chain: c3,
                    sink: Sink::Disk,
                    span: 999,
                },
                EvictOut::Snap {
                    key: SnapKey::at_boundary(ChainHash::new(9)),
                    sink: Sink::Drop,
                },
            ],
            ..Verdict::default()
        };
        sanitize_kv_tickets(&mut v, Some(120));
        let kv: Vec<(ChainHash, Sink, usize)> = v
            .out
            .iter()
            .filter_map(|o| match o {
                EvictOut::Kv { chain, sink, span } => Some((*chain, *sink, *span)),
                EvictOut::Snap { .. } => None,
            })
            .collect();
        assert_eq!(
            kv,
            vec![
                (c1, Sink::Drop, 100),
                (c2, Sink::Host, 20),
                (c3, Sink::Disk, 999),
            ],
            "c1 重复被去重；c2 被预算截断；Disk 不受设备预算"
        );
        assert!(
            v.out.iter().any(|o| o.is_snap()),
            "快照票不得被 KV 预算误删"
        );
    }

    /// **树形分叉的出序**（2026-10-23 改判）：叶之间按**冷热**（历史更久的那枝先），
    /// 不按深度 —— 深度与"这一枝有多冷"无关，深度优先会把刚用过的活尾巴先逐掉。
    #[test]
    fn branch_victim_is_the_coldest_not_the_deepest() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let cands = vec![
            cand(1, 90, 100, 1), // 很深,但刚用过(活尾巴)
            cand(1, 3, 5, 2),    // 很浅,但最冷(旧分叉)
            cand(1, 50, 200, 3), // 更深更新
        ];
        let order = order_candidates_scoped(policy.as_ref(), cands, &state, &[]).expect("出序");
        assert_eq!(
            order[0].chain,
            Some(ChainHash::new(2)),
            "先逐最冷的那枝(不按深度)"
        );
        assert_eq!(order[2].chain, Some(ChainHash::new(3)), "最新的最后走");
    }

    /// **长会话的旧前缀不得把整个会话拖冷**（2026-11-29 §32.5）。
    ///
    /// 旧实现按 `min(last_use)` 排 session：session 7 有很老的 prefix，
    /// 即使它的 tail 刚用过，也会被排到 session 9 前面。新实现按 `max`，
    /// 应让真正更冷的 session 9 先走。
    #[test]
    fn long_session_old_prefix_is_not_cold() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let cands = vec![
            cand(7, 1, 10, 1),    // 150K 长会话的旧前缀（很老）
            cand(7, 90, 1000, 2), // 同会话刚用过的活尾巴
            cand(9, 3, 500, 3),   // 真正更冷的会话
        ];
        let order = order_candidates_scoped(policy.as_ref(), cands, &state, &[]).expect("出序");
        assert_eq!(order[0].session, 9, "应按会话最近使用排，而不是最老前缀");
        assert_eq!(order[0].chain, Some(ChainHash::new(3)));
    }

    /// **Host 票不允许整链放大**：缺 96 页时最多搬 96+64 页。
    #[test]
    fn host_span_is_capped_to_need_plus_headroom() {
        assert_eq!(super::host_tail_span(4690, 96), 160);
        assert_eq!(super::host_tail_span(8, 96), 8);
        assert_eq!(super::host_tail_span(0, 96), 0);
    }

    /// **软保护权重**：同会话内，高 protect_weight 必须排在普通缓存之后。
    #[test]
    fn protected_candidate_sorts_last() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let mut hot = cand(7, 1, 5, 1);
        hot.protect_weight = crate::policy::PROTECT_WEIGHT;
        let cold = cand(7, 2, 10, 2);
        let order =
            order_candidates_scoped(policy.as_ref(), vec![hot, cold], &state, &[]).expect("出序");
        assert_eq!(order[0].chain, Some(ChainHash::new(2)), "普通缓存先走");
        assert_eq!(order[1].chain, Some(ChainHash::new(1)), "保护块排最后");
    }

    /// **跨会话软保护**：受保护会话即使更老，也排在普通会话之后。
    #[test]
    fn protected_session_is_not_first() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let mut protected = cand(7, 9, 5, 1);
        protected.protect_weight = crate::policy::PROTECT_WEIGHT;
        let normal = cand(9, 1, 10, 2);
        let order = order_candidates_scoped(policy.as_ref(), vec![protected, normal], &state, &[])
            .expect("出序");
        assert_eq!(order[0].session, 9, "普通会话先走");
        assert_eq!(order[1].session, 7, "受保护会话排后");
    }

    /// 会话之间：**冷会话先走**（无主最后），会话内仍是新鲜度。
    #[test]
    fn cold_session_is_evicted_before_hot_one() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let cands = vec![
            cand(7, 40, 900, 1), // 热会话
            cand(9, 2, 10, 2),   // 冷会话
            cand(7, 80, 950, 3),
        ];
        let order = order_candidates_scoped(policy.as_ref(), cands, &state, &[]).expect("出序");
        assert_eq!(order[0].chain, Some(ChainHash::new(2)), "冷会话先走");
    }

    /// 快照出序也必须带会话档：冷会话的 History 先于热会话的 History。
    #[test]
    fn snapshots_prefer_cold_session_within_same_role() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let mut hot = cand(7, 1, 900, 1);
        hot.domain = ResourceDomain::State;
        hot.snap = Some(SnapKey::at_boundary(ChainHash::new(11)));
        let mut cold = cand(9, 1, 10, 2);
        cold.domain = ResourceDomain::State;
        cold.snap = Some(SnapKey::at_boundary(ChainHash::new(12)));
        let order = order_snap_victims(policy.as_ref(), vec![hot, cold], &state).expect("出序");
        assert_eq!(
            order[0].snap,
            Some(SnapKey::at_boundary(ChainHash::new(12))),
            "冷会话快照先走"
        );
    }

    /// 混合域出序：同一会话内 **History 先于更冷的 Tail** ——
    /// host 下沉/溢盘不能在 History 之前先搬 Tail。
    #[test]
    fn history_snapshot_goes_before_colder_tail() {
        let mut state = StateStore::new(1, 1);
        let tail = SnapKey::at_boundary(ChainHash::new(0xD1));
        let history = SnapKey::at_boundary(ChainHash::new(0xE1));
        // tail 先登记 ⇒ last_use 更小（LRU 会先逐它）；角色序必须让 History 先走。
        state.register_snap_owned_role(
            tail,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            1,
            90,
            crate::gdn::SnapRole::Tail,
        );
        state.register_snap_owned_role(
            history,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            1,
            40,
            crate::gdn::SnapRole::History,
        );
        let cands = state.evict_candidates(&[]);
        let policy = EvictPolicyKind::Lru.build();
        let order = order_candidates_scoped(policy.as_ref(), cands, &state, &[]).expect("出序");
        assert_eq!(order[0].snap, Some(history), "History 先于更冷的 Tail");
        assert_eq!(order[1].snap, Some(tail));

        let order =
            order_snap_victims(policy.as_ref(), state.evict_candidates(&[]), &state).expect("出序");
        assert_eq!(order[0].snap, Some(history), "专用快照序同样 History 先走");
        assert_eq!(order[1].snap, Some(tail));
    }

    /// **KV 活跃会话不是整包硬排除**：会话里未受保护的前缀后旧尾必须可
    /// 下沉/过期；保护由 `protect_chains` 的块级名单与槽引用 `refs` 表达，
    /// 否则单会话请求会被自己的旧链锁死（完整预算欠页但候选全被过滤）。
    #[test]
    fn active_session_kv_is_not_hard_excluded_from_eviction_order() {
        let state = StateStore::new(1, 1);
        let active = cand(7, 10, 5, 1);
        let idle = cand(9, 10, 10, 2);
        let policy = EvictPolicyKind::Lru.build();
        let order = order_candidates_scoped(policy.as_ref(), vec![active, idle], &state, &[7])
            .expect("出序");
        assert_eq!(
            order.len(),
            2,
            "活跃会话的未保护 KV 候选不得被整包过滤: {order:?}"
        );
        assert_eq!(
            order[0].chain,
            Some(ChainHash::new(2)),
            "空闲会话的冷候选先于活跃会话（软优先级）: {order:?}"
        );
        assert_eq!(
            order[1].chain,
            Some(ChainHash::new(1)),
            "活跃会话的未保护旧尾仍在候选里（只在无空闲候选时兜底）: {order:?}"
        );
    }

    /// **快照不按 KV 活跃会话整包过滤**：只由 Tail/History 角色与显式
    /// protect 保护；活跃会话的旧 History 必须可被均匀/稀疏淘汰，否则
    /// 设备槽满会跳过新 Tail 捕获，前缀复用面退回旧锚点。
    #[test]
    fn snapshots_are_not_filtered_by_active_session_scope() {
        let mut state = StateStore::new(1, 1);
        let active_key = SnapKey::at_boundary(ChainHash::new(0xA1));
        let idle_key = SnapKey::at_boundary(ChainHash::new(0xB1));
        state.register_snap_owned_role(
            active_key,
            1,
            Tier::Gpu,
            crate::gdn::SnapDurability::Durable,
            7,
            10,
            crate::gdn::SnapRole::History,
        );
        state.register_snap_owned_role(
            idle_key,
            1,
            Tier::Gpu,
            crate::gdn::SnapDurability::Durable,
            9,
            10,
            crate::gdn::SnapRole::History,
        );
        let policy = EvictPolicyKind::Lru.build();
        let order =
            order_snap_victims_scoped(policy.as_ref(), state.evict_candidates(&[]), &state, &[7])
                .expect("出序");
        assert_eq!(order.len(), 2, "快照不该因活跃会话被整包过滤: {order:?}");
        assert_eq!(
            order[0].snap,
            Some(active_key),
            "更冷的活跃会话 History 先走"
        );
        assert_eq!(order[1].snap, Some(idle_key));
    }

    /// **快照 History 按局部密度削，不按 KV 的 LRU**：最老的端点保留，
    /// 密集簇内部点先淘汰；History 空后才动 Tail。
    #[test]
    fn snapshot_history_uses_uniform_density_not_lru() {
        let mut state = StateStore::new(1, 1);
        let endpoint = SnapKey::at_boundary(ChainHash::new(0xC1));
        let dense_a = SnapKey::at_boundary(ChainHash::new(0xC2));
        let dense_b = SnapKey::at_boundary(ChainHash::new(0xC3));
        let dense_c = SnapKey::at_boundary(ChainHash::new(0xC4));
        let tail = SnapKey::at_boundary(ChainHash::new(0xC5));
        for (i, (key, depth)) in [
            (endpoint, 1usize),
            (dense_a, 1000),
            (dense_b, 1001),
            (dense_c, 1002),
        ]
        .into_iter()
        .enumerate()
        {
            state.register_snap_owned_role(
                key,
                1,
                Tier::Gpu,
                SnapDurability::Durable,
                7,
                depth,
                crate::gdn::SnapRole::History,
            );
            // 故意让端点看起来最新，检验不是按 last_use/LRU。
            if i == 0 {
                state.touch(key);
                state.touch(key);
                state.touch(key);
            }
        }
        state.register_snap_owned_role(
            tail,
            1,
            Tier::Gpu,
            SnapDurability::Durable,
            7,
            2000,
            crate::gdn::SnapRole::Tail,
        );
        let policy = EvictPolicyKind::Lru.build();
        let order =
            order_snap_victims(policy.as_ref(), state.evict_candidates(&[]), &state).expect("出序");
        assert_eq!(order[0].snap, Some(dense_b), "密集簇中心先于最老端点");
        let tail_idx = order
            .iter()
            .position(|c| c.snap == Some(tail))
            .expect("Tail 在序中");
        assert_eq!(tail_idx, order.len() - 1, "Tail 最后才动");
    }

    /// **快照会话冷度必须按最近使用（max）而不是最老一张（min）**：
    /// 长活跃会话有一张很老的 History，不能被整体当成冷会话先踢。
    #[test]
    fn snapshot_session_coldness_uses_most_recent_use() {
        let state = StateStore::new(1, 1);
        let policy = EvictPolicyKind::Lru.build();
        let mut hot_old = cand(7, 1, 10, 1);
        hot_old.domain = ResourceDomain::State;
        hot_old.snap = Some(SnapKey::at_boundary(ChainHash::new(0x11)));
        let mut hot_new = cand(7, 90, 1000, 2);
        hot_new.domain = ResourceDomain::State;
        hot_new.snap = Some(SnapKey::at_boundary(ChainHash::new(0x12)));
        let mut cold = cand(9, 20, 500, 3);
        cold.domain = ResourceDomain::State;
        cold.snap = Some(SnapKey::at_boundary(ChainHash::new(0x13)));
        let order =
            order_snap_victims_scoped(policy.as_ref(), vec![hot_old, hot_new, cold], &state, &[])
                .expect("出序");
        assert_eq!(
            order[0].session, 9,
            "应先踢真正更冷的会话 9，而不是活跃/长会话 7"
        );
    }
}
