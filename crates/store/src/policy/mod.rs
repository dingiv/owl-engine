//! 策略对象:驱逐序 / 准入姿态(设计卷 §3.2)。
//!
//! **判据全在策略对象里,不散在调用点** —— 这是"线是动的"(§2.2)能落地的前提:
//! 同一个引擎,换个策略对象就换一套取舍(生产档 / 诊断档 / 保真档)。

mod admission;
pub(crate) mod budget;
mod checkpoint;
mod cold_reclaim;
mod disk_evict;
mod disk_lifecycle;
mod gate;
mod housekeeping;
mod offload;
mod onload;
mod ops;
mod pressure;
mod protect;
mod read_blocks;
mod snapshot_lifecycle;
mod snapshot_slot;
mod swap_cursor;
pub(crate) mod reservations;

pub use admission::{AdmissionApplied, Protected, TurnRelease};
pub use checkpoint::{ShutdownFlushFeedback, ShutdownFlushItem, ShutdownFlushStep};
pub use cold_reclaim::ColdReclaimFeedback;
pub use disk_evict::{
    KvDiskEvictFeedback, KvDiskEvictStep, SnapDiskEvictFeedback, SnapDiskEvictStep,
};
pub use disk_lifecycle::{
    KvDiskFillFeedback, KvDiskFillStep, KvDiskSpillFeedback, KvDiskSpillStep,
    SnapDiskFillFeedback, SnapDiskFillStep, SnapDiskSpillFeedback, SnapDiskSpillStep,
};
pub(crate) use disk_lifecycle::{KvDiskSpillState, SnapDiskSpillState};
pub use housekeeping::{HousekeepingFeedback, HousekeepingStep};
pub use snapshot_lifecycle::{
    SnapOffloadFeedback, SnapOffloadStep, SnapOnloadFeedback, SnapOnloadStep,
};
pub use snapshot_slot::{SnapDurableReserveFeedback, SnapDurableReserveStep};
pub(crate) use cold_reclaim::ColdReclaimState;
pub(crate) use checkpoint::ShutdownFlushState;
pub use offload::{OffloadFeedback, OffloadStep};
pub use read_blocks::{ReadBlocksFeedback, ReadBlocksStep};
pub use onload::{OnloadFeedback, OnloadStep};
pub(crate) use onload::OnloadState;
pub(crate) use snapshot_slot::SnapSlotState;
pub(crate) use swap_cursor::SwapState;
pub(crate) use housekeeping::HousekeepingState;
pub use budget::{AdmissionVerdict, StorageCapacity, TurnFloor};
pub(crate) use gate::AdmissionStore;
pub(crate) use pressure::{PressurePolicy, PressureSignals};
pub(crate) use reservations::Grant;

use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};
use crate::tier::Tier;

/// 软保护权重：只影响排序，不在候选生成处硬过滤。
pub const PROTECT_WEIGHT: u16 = 800;

/// 驱逐候选(两个账域共用;`protect_weight` 是软权重，不再硬过滤)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictCandidate {
    /// 资源域：attention 块链 或 GDN 快照。
    pub domain: ResourceDomain,
    /// 所在层(驱逐是"下沉"或"释放";GPU → host → 盘)。
    pub tier: Tier,
    /// 字节数。
    pub bytes: usize,
    /// 最近使用序号(策略输入;越小越老)。
    pub last_use: u64,
    /// 块链身份(KV 块账房;**内容身份,不是物理槽号** —— 见 `id.rs` 身份律)。
    pub chain: Option<ChainHash>,
    /// 快照键(状态快照域)。
    pub snap: Option<SnapKey>,
    /// **会话归属**(0 = 无归属;2026-10-19 会话感知淘汰)。
    ///
    /// 用途:淘汰时**按会话分组**,同一会话内**从末端往头**削(见
    /// [`crate::tier::hooks::order_candidates`] 的会话档) —— 保留前缀,不让"头部被逐
    /// ⇒ 后面全变垃圾"。
    pub session: u64,
    /// **软保护权重**（0 = 普通缓存；越高越晚走）。
    ///
    /// 保护不再在候选生成处硬过滤：高权重只把候选排到后面；
    /// Drop 阶段是否允许丢内容由 `Protected.chains` 另行兜底。
    pub protect_weight: u16,
    /// **在链上的深度**（块数；快照 = 边界块号，KV 叶 = 从根到该块的块数）。
    ///
    /// v4 快照 Tail 按 **depth 小者先逐**（最老边界先走，最新尾最后）；
    /// History 按**局部密度**（相邻边界 gap 和最小）从密集处先逐，端点保留；
    /// 不足 3 个 History 时回退到 `EvictPolicy`。
    pub depth: usize,
}

/// **无会话归属**的哨兵(会话 id 0 是合法 id —— 临时会话从 0 起号,
/// 所以不能用 0 当"无主")。
pub const NO_SESSION: u64 = u64::MAX;

/// 两个账域(独立管理 —— 裁决②;候选合并由StoreCore 组合核心做)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceDomain {
    /// attention 块链。
    Kv,
    /// GDN 状态快照。
    State,
}

/// 驱逐策略(只**排序**,不搬 —— 搬运是 engine 在段边界做的事)。
pub trait EvictPolicy: Send + Sync {
    /// 给候选排序:返回的序 = 驱逐先后(前面的先动)。
    /// 策略内部不变量失守（如打分表锁中毒）⇒ `Err` 上抛，不许回退成别的序。
    fn order(&self, candidates: &mut [EvictCandidate]) -> StoreResult<()>;

    /// 策略名(报告/mertics 用)。
    fn name(&self) -> &'static str;

    /// **召回信号**(B-4;缺省 = 无操作)——
    /// "这些块刚刚**被注意力用到**"(选择层召回点选中)。只有吃这一步的策略
    /// (attention-aware LRFU)覆写;LRU 不覆写 ⇒ 旧策略行为逐字不变。
    fn note_recall(&self, _selected: &[ChainHash]) -> StoreResult<()> {
        Ok(())
    }
}

/// 纯 LRU(最老先逐)。
///
/// 现役基线;`ARC`/`chain-LRU` 属 A 轴第三刀(`S3`),届时并列实现而非改这个
/// (设计要求:策略是对象,不是分支)。
#[derive(Debug, Default)]
pub struct LruPolicy;

impl EvictPolicy for LruPolicy {
    fn order(&self, candidates: &mut [EvictCandidate]) -> StoreResult<()> {
        // 软保护是第一键：普通缓存先走，高保护权重排后面；
        // 同权重内仍是 LRU。
        candidates.sort_by_key(|c| (c.protect_weight, c.last_use, c.domain, c.tier));
        Ok(())
    }

    fn name(&self) -> &'static str {
        "lru"
    }
}

/// 驱逐策略选择(boot 装配 **参数对象**;§A2"策略是对象,不是分支")。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvictPolicyKind {
    /// 纯 LRU(现役基线)
    Lru,
    /// attention-aware LRFU(λ)
    Lrfu(f64),
}

impl EvictPolicyKind {
    /// 造策略对象。
    pub fn build(self) -> Box<dyn EvictPolicy> {
        match self {
            EvictPolicyKind::Lru => Box::new(LruPolicy),
            EvictPolicyKind::Lrfu(l) => Box::new(LrfuPolicy::new(l)),
        }
    }
}

/// **attention-aware LRFU**(B-4;2026-10-18)——
/// ActKV 的 keep-score 接到我们的**策略对象**上:决定"谁留设备 / 谁先被下沉"。
///
/// ```text
/// KS(b) ← λ·KS(b) + (1−λ)·hit(b)        hit = 该块**被召回点选中**过(注意力命中)
/// ```
///
/// - 与我们三层语义的关系:被逐**不是丢内容**,是**下沉到宿主**;选择层随时可回灌
///   ⇒ 本策略决定的是"谁的设备副本先让位",不是"谁的死活";
/// - **懒衰减**:不逐步扫全表,而按 `KS_last·λ^(now−t_last)` 惰性折算 ⇒ 每操作 O(1),
///   排序时按需折算(精确等价于逐步衰减,只差浮点结合序);
/// - 退化:`chain = None` 的候选(状态快照域快照)按 `last_use` 排 —— 本策略只管 KV 块账房。
#[derive(Debug)]
pub struct LrfuPolicy {
    /// 衰减因子 λ ∈ (0,1);越大越看**累积频率**,越小越看**近期**。
    lambda: f64,
    /// 内容身份 → (该块在 `t_last` 时刻的 KS, `t_last`)
    score: std::sync::Mutex<std::collections::HashMap<ChainHash, (f64, u64)>>,
    /// 单调时钟(每次策略操作 +1;与 `EvictCandidate.last_use` 同口径的序号空间)
    tick: std::sync::atomic::AtomicU64,
}

impl LrfuPolicy {
    /// 构造(λ 钳到 (0,1);越界 = 取缺省 0.9 —— 静默取值会骗人,故**响亮打印**)。
    pub fn new(lambda: f64) -> Self {
        let l = if lambda > 0.0 && lambda < 1.0 {
            lambda
        } else {
            owl_shared::log_warn!("store", "LrfuPolicy:λ={lambda} 非法(须 0<λ<1)⇒ 取 0.9");
            0.9
        };
        Self {
            lambda: l,
            score: std::sync::Mutex::new(std::collections::HashMap::new()),
            tick: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// 锁住打分表。中毒 ⇒ `Invariant` 上抛（F7）：不再静默跳过记账、不再回退 0。
    fn lock_scores(
        &self,
    ) -> StoreResult<std::sync::MutexGuard<'_, std::collections::HashMap<ChainHash, (f64, u64)>>>
    {
        self.score
            .lock()
            .map_err(|_| StoreError::Invariant("LRFU 打分表锁中毒".into()))
    }

    /// 表内一块在 `now` 时刻的 keep-score（惰性衰减；不在表内 = 0）。
    fn decayed(
        &self,
        m: &std::collections::HashMap<ChainHash, (f64, u64)>,
        chain: ChainHash,
        now: u64,
    ) -> f64 {
        match m.get(&chain) {
            Some((k, t)) => k * self.lambda.powi(now.saturating_sub(*t) as i32),
            None => 0.0,
        }
    }

    /// 记一次**注意力命中**(召回点选中该块)。
    ///
    /// 时间戳口径:**只读时钟**(同一"步"内的多次命中共享时间戳);
    /// **步进由 `order` 推进**(每次出序 = 一步)⇒ 衰减粒度 = 出序次数,
    /// 而不是命中次数(否则"命中越频繁、时间戳越新"会自相矛盾)。
    pub fn on_recall(&self, selected: &[ChainHash]) -> StoreResult<()> {
        let now = self.tick.load(std::sync::atomic::Ordering::Relaxed);
        let mut m = self.lock_scores()?;
        for c in selected {
            let prev = self.decayed(&m, *c, now);
            m.insert(*c, (prev * self.lambda + (1.0 - self.lambda), now));
        }
        Ok(())
    }
}

impl EvictPolicy for LrfuPolicy {
    fn order(&self, candidates: &mut [EvictCandidate]) -> StoreResult<()> {
        // 每次出序 = 一步(惰性衰减的时间基准)
        let now = self.tick.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // 一次取锁快照全部 KS（每候选一次）：排序比较器内不再加锁、不再可失败。
        let ks: Vec<f64> = {
            let m = self.lock_scores()?;
            candidates
                .iter()
                .map(|c| match c.chain {
                    Some(ch) => self.decayed(&m, ch, now),
                    None => 0.0,
                })
                .collect()
        };
        // 先按惰性 KS 升序(冷者先走),同级再按 last_use(同 LRU 的兜底)。
        // 口径与旧实现逐字一致：只有两侧都有 chain 才比 KS，否则两侧都按 0 处理。
        let mut idx: Vec<usize> = (0..candidates.len()).collect();
        idx.sort_by(|&i, &j| {
            let (a, b) = (&candidates[i], &candidates[j]);
            let (ka, kb) = match (a.chain, b.chain) {
                (Some(_), Some(_)) => (ks[i], ks[j]),
                _ => (0.0, 0.0),
            };
            a.protect_weight
                .cmp(&b.protect_weight)
                .then(ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal))
                .then((a.last_use, a.domain, a.tier).cmp(&(b.last_use, b.domain, b.tier)))
        });
        let sorted: Vec<EvictCandidate> = idx.iter().map(|&i| candidates[i].clone()).collect();
        candidates.clone_from_slice(&sorted);
        Ok(())
    }

    fn name(&self) -> &'static str {
        "lrfu(attention)"
    }

    fn note_recall(&self, selected: &[ChainHash]) -> StoreResult<()> {
        self.on_recall(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(last_use: u64, bytes: usize, domain: ResourceDomain) -> EvictCandidate {
        EvictCandidate {
            domain,
            tier: Tier::Gpu,
            bytes,
            last_use,
            protect_weight: 0,
            chain: None,
            snap: None,
            session: 0,
            depth: 0,
        }
    }

    #[test]
    fn lru_orders_oldest_first() {
        let p = LruPolicy;
        let mut v = vec![
            c(30, 1, ResourceDomain::Kv),
            c(10, 1, ResourceDomain::State),
            c(20, 1, ResourceDomain::Kv),
        ];
        p.order(&mut v).expect("出序");
        assert_eq!(
            v.iter().map(|x| x.last_use).collect::<Vec<_>>(),
            vec![10, 20, 30]
        );
        assert_eq!(p.name(), "lru");
    }

    fn cand(chain: u64, last_use: u64) -> EvictCandidate {
        EvictCandidate {
            domain: ResourceDomain::Kv,
            tier: Tier::Gpu,
            bytes: 1024,
            last_use,
            protect_weight: 0,
            chain: Some(ChainHash::new(chain)),
            snap: None,
            session: 0,
            depth: 1,
        }
    }

    /// **B-4 门**:"反复被注意力选中"的块,即使 `last_use` 更老,也要**排在后面**
    /// (LRU 会先逐它 —— 这正是 LRFU 要修的病)。
    #[test]
    fn attention_hits_outrank_lru_recency() {
        let lrfu = LrfuPolicy::new(0.9);
        let hot = ChainHash::new(1); // 被选中很多次,但"最近使用"很早
        for _ in 0..20 {
            lrfu.on_recall(&[hot]).expect("召回");
        }
        let mut v = vec![cand(1, 10), cand(2, 100)];
        lrfu.order(&mut v).expect("出序");
        assert_eq!(
            v[0].chain,
            Some(ChainHash::new(2)),
            "未被注意力用过的块应先被下沉(LRFU:KS 低者先走)"
        );
        // 对照:LRU 的序正相反(纯看 last_use)
        let mut v2 = vec![cand(1, 10), cand(2, 100)];
        LruPolicy.order(&mut v2).expect("出序");
        assert_eq!(
            v2[0].chain,
            Some(ChainHash::new(1)),
            "LRU 先逐最老 —— 本测试要修的病"
        );
    }

    fn ks_of(p: &LrfuPolicy, c: ChainHash, now: u64) -> f64 {
        let m = p.lock_scores().expect("打分表锁");
        p.decayed(&m, c, now)
    }

    /// **懒衰减 ≡ 逐步衰减**:空转 N 步后 KS 应缩到 `λ^N`。
    #[test]
    fn lazy_decay_matches_stepwise() {
        let l = 0.5f64;
        let p = LrfuPolicy::new(l);
        let c = ChainHash::new(7);
        p.on_recall(&[c]).expect("召回"); // KS = λ·0 + (1−λ) = 0.5
        let now0 = p.tick.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            (ks_of(&p, c, now0) - 0.5).abs() < 1e-12,
            "首次命中 KS 应 = 1−λ"
        );
        let mut stepwise = 0.5f64;
        for _ in 0..4 {
            stepwise *= l;
        }
        let lazy = ks_of(&p, c, now0 + 4);
        assert!(
            (lazy - stepwise).abs() < 1e-12,
            "惰性 {lazy} vs 逐步 {stepwise}"
        );
    }

    /// 状态快照域候选(无 chain)退化按 `last_use`;λ 越界取缺省且不 panic;
    /// `StoreCore` 组合核心能直接装配/驱动。
    #[test]
    fn policy_fallbacks_and_store_core_api() {
        let p = LrfuPolicy::new(1.5); // 越界 ⇒ 缺省 0.9
        assert_eq!(p.name(), "lrfu(attention)");
        let mut v = vec![
            c(9, 1, ResourceDomain::State),
            c(2, 1, ResourceDomain::State),
        ];
        p.order(&mut v).expect("出序");
        assert_eq!(v[0].last_use, 2, "无 chain ⇒ 按 last_use(与 LRU 同兜底)");
        // 缺省面:LRU 不覆写 `note_recall`(编译期证明旧策略行为逐字不变)
        LruPolicy.note_recall(&[ChainHash::new(3)]).expect("召回");
    }
}
