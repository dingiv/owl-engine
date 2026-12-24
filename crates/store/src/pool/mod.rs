//! store 门面域：`Store` / `StoreCore` 与跨账域组合查询。
//!
//! 子域实现分别封装在 `session/`、`kv/`、`state/`、`disk/`、`admission/`、
//! `report/`、`select/`；本模块只定义组合根与跨域入口。

mod boot;
mod boot_plan;
mod facts;
mod leave_gap;
#[cfg(test)]
mod tests;

pub use boot_plan::{BootPoolFacts, BootPoolPlan, plan_boot_pool};
pub use facts::StoreFacts;
pub use leave_gap::{GapPageLayout, GapRestore, TextDelete};

pub(crate) use crate::policy::reservations::{Grant, ReservationId, ReservationKind};
pub(crate) use crate::policy::{
    AdmissionApplied, AdmissionStore, Protected, TurnRelease,
};
pub(crate) use crate::policy::budget::StorageCapacity;
pub(crate) use crate::tier::disk::{
    AdoptChainsReport, AdoptReport, DiskAttach, DiskEvictPlanOf, DiskStore, KvCheckpointPlan,
    SpillPlanOf,
};
pub(crate) use crate::utils::error::{StoreError, StoreResult};
pub(crate) use crate::tier::host::{HostBlock, HostSpillPlan, HostTier, SlotTable};
pub(crate) use crate::utils::id::{ChainHash, PrefixId, SnapKey};
pub(crate) use crate::kv::{
    Carrier, ChainHit, KvBlockConfig, KvBlockStats, KvBlockStore,
};
pub(crate) use crate::policy::EvictCandidate;
pub(crate) use crate::session::SessionStore;
pub(crate) use crate::kv::SwapKvPlan;
pub(crate) use crate::utils::report::DiskSessionUsage;
pub(crate) use crate::gdn::{
    SnapDurability, SnapEvictPreview, SnapKvPair, SnapshotStore, StateStore,
};
pub(crate) use crate::tier::Tier;
#[cfg(test)]
pub(crate) use crate::tier::AssetKind;
pub(crate) use owl_iface::contract::{ConnSlot, SwapPiece};

/// 召回语义(StoreCore 组合核心的核心产物;两个账域独立 ⇒ 命中可以只有一半)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallMode {
    /// 块链 + 状态快照都在 ⇒ **精确续跑**(位置不重排、状态直接还原)。
    Exact,
    /// 只有块链 ⇒ **上下文召回**(近似:复发状态沿原路,不重算历史)。
    ContextOnly,
    /// 都没有 ⇒ 冷启动(逐 token 重算)。
    Miss,
}

/// 召回命中面(层信息;组装与搬运在 engine 侧段边界执行)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecallHit {
    /// attention 块链所在层(`None` = 未命中)。
    pub kv_tier: Option<Tier>,
    /// GDN 快照所在层(`None` = 无状态快照域)。
    pub snap_tier: Option<Tier>,
    /// 命中块数(0 = 无 KV 块账房)。
    pub blocks: usize,
}

impl RecallHit {
    /// 未命中。
    pub fn miss() -> Self {
        Self { kv_tier: None, snap_tier: None, blocks: 0 }
    }

    /// 语义判定(唯一产地)。
    pub fn mode(&self) -> RecallMode {
        match (self.kv_tier, self.snap_tier) {
            (Some(_), Some(_)) => RecallMode::Exact,
            (Some(_), None) => RecallMode::ContextOnly,
            _ => RecallMode::Miss,
        }
    }

    /// 是否命中任意一个账域。
    pub fn hit(&self) -> bool {
        self.kv_tier.is_some()
    }
}

/// **store 组合核心**：KV 块账房 + 状态快照域 + 盘层 + 准入账的组合根。
///
/// 子域字段公开，调用方直接访问对应账域；跨账域语义留在本类型。
pub struct StoreCore {
    /// **快照布局规划器配置**（密度 / 尾窗 / 会话上限 / 分叉铁钉）。boot 注入。
    pub(crate) snap_plan: crate::gdn::plan::SnapPlanCfg,
    /// attention KV 块账房(账 + 宿主物理 + 搬运口 —— 唯一状态持有者)。
    pub kv_blocks: KvBlockStore,
    /// 状态快照域快照账房（GDN 行/快照 + 宿主 + 盘 + 布局）。
    pub snapshot: SnapshotStore,
    /// KV / 快照两个账域盘层账房。
    pub disk: DiskStore,
    /// **外部选择层索引字节事实**（KVMem 归 engine；Store 仅按字节事实入容量账/报告，
    /// 不拥有索引状态）。
    pub(crate) external_index_bytes: usize,
    /// 语义账（状态快照域快照/行 + 保留面/弹性面 + DeviceHandle 事件账）。
    pub(crate) ledger: crate::tier::SharedLedger,
    /// 准入策略 + 活跃账 + 票账 + 预算 + 驱逐策略。
    pub gate: AdmissionStore,
    /// **TP world**(2026-10-20):宿主层每条链/每条快照占 `world` 个平面
    /// (= 每 rank 半份)。单卡恒 1。
    pub(crate) world: usize,
}

/// 会话 + 块账房(组合叶;Engine 持有)。会话账与两套物理块链
/// (target 链 / MTP 草稿链)的变更永远两者同屋 —— 逐出/关闭/重置
/// 都是"账 + 链"复合操作,拆散在两处曾是泄漏温床。
///
/// **S3-2(2026-10-16)**:两本账(物理块引用账 + 前缀内容树)已自 engine
/// 迁入 `owl-store`(`KvStore` = 槽池 + 内容身份前缀树),engine 只留
/// 会话块表(`Vec<u32>`)与设备叶子 —— 裁决①的落点。设备叶子(池缓冲)
/// 仍归 `StatePool`;store 只发槽号与身份。
/// **S3b(2026-10-17)**:target 链升为 **`StoreCore` 组合核心**
/// (KV 块账房 + 状态账 + 预算 + 准入账；设计卷 §23.1)。`Store` 直接公开
/// `sessions` / `core` 子域；纯账域操作直接访问子域字段，`Store` 只保留
/// 会话 + 跨账域的复合语义。
pub struct Store {
    /// 会话账 + MTP 草稿链账房。
    pub(crate) sessions: SessionStore,
    /// 跨账域组合核心（KV 块账房、状态快照账房、盘层、准入账）。
    pub(crate) core: StoreCore,
    /// **分页池开关**（boot 定型；legacy 无块表 = false）。
    pub(crate) paged: bool,
    /// **存储保洁状态机 cursor**（Phase 3：尝试记录归 Store 内部）。
    pub(crate) housekeeping: crate::policy::HousekeepingState,
    /// **冷回收 / idle 尾段下沉 cursor**（Phase 3）。
    pub(crate) cold_reclaim: crate::policy::ColdReclaimState,
    /// **快照槽位选择 cursor**（Phase 3）。
    pub(crate) snap_slot: crate::policy::SnapSlotState,
    /// **跨批 swap 选择 cursor**（Phase 3）。
    pub(crate) swap_state: crate::policy::SwapState,
    /// **KV onload 重试 cursor**（Phase 3）。
    pub(crate) onload: crate::policy::OnloadState,
    /// **关停刷盘状态机 cursor**（Phase 3）。
    pub(crate) shutdown_flush: crate::policy::ShutdownFlushState,
    /// **KV 盘溢写重试 cursor**（Phase 3）。
    pub(crate) kv_disk_spill: crate::policy::KvDiskSpillState,
    /// **快照盘溢写重试 cursor**（Phase 3）。
    pub(crate) snap_disk_spill: crate::policy::SnapDiskSpillState,
    /// **内容身份复用开关**（`[store] prefix_cache`；boot 定型）。
    ///
    /// 唯一消费者 = `release_turn_table` 的草稿链归还判据：开着 ⇒ 空闲会话
    /// 可能被**内容身份**重新捡起（`match_idle_session`）⇒ 草稿链必须保留；
    /// 关着 ⇒ 会话永不复用（HTTP 无状态档）⇒ 临时会话的草稿链 turn 末即还
    /// （单链容量的 MTP 页池不容许死链堆积，见 §41.7）。
    pub(crate) prefix_reuse: bool,
}
