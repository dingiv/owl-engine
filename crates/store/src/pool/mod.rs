//! store 门面域：`Store` / `StoreCore` 与跨账域组合查询。
//!
//! 子域实现分别封装在 `session/`、`kv/`、`state/`、`disk/`、`admission/`、
//! `report/`、`select/`；本模块只定义组合根与跨域入口。

mod boot;
mod boot_plan;
mod facts;
mod leave_gap;
pub mod plan;
#[cfg(test)]
mod tests;

pub use boot_plan::{
    BootPoolFacts, BootPoolPlan, BootWorkspaceFacts, BootWorkspacePlan, index_cadence,
    plan_boot_pool, plan_boot_workspace,
};
pub use facts::StoreFacts;
pub use leave_gap::{GapPageLayout, GapRestore, TextDelete};
pub use plan::MemoryPlan;

pub(crate) use crate::policy::reservations::{Grant, ReservationId, ReservationKind};
pub(crate) use crate::policy::{
    AdmissionApplied, AdmissionGateVerdict, AdmissionPlan, AdmissionStore, Protected, TurnRelease,
};
pub(crate) use crate::policy::budget::{AdmissionVerdict, BudgetInputs, TurnFloor, VramBudget};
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
pub(crate) use crate::policy::{AdmissionPolicy, EvictCandidate};
pub(crate) use crate::session::SessionStore;
pub(crate) use crate::kv::SwapKvPlan;
pub(crate) use crate::utils::report::DiskSessionUsage;
pub(crate) use crate::gdn::{
    SnapDurability, SnapEvictPreview, SnapKvPair, SnapshotStore, StateStore,
};
pub(crate) use crate::tier::{AssetKind, Tier};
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
    /// **选择层检索索引**(B 轴:Mean-K 块级索引;host 驻留 —— 论文同款)。
    pub index: Option<crate::kvmem::MeanKIndex>,
    /// 语义账（状态快照域快照/行 + 保留面/弹性面 + DeviceHandle 事件账）。
    pub(crate) ledger: crate::tier::SharedLedger,
    /// 准入策略 + 活跃账 + 票账 + 预算 + 驱逐策略。
    pub gate: AdmissionStore,
    /// **TP world**(2026-10-20):宿主层每条链/每条快照占 `world` 个平面
    /// (= 每 rank 半份)。单卡恒 1。
    pub(crate) world: usize,
    /// **boot 显存计划**(V0;`attach_memory_plan` 注入,与预算入参交叉校验)。
    pub(crate) plan: Option<MemoryPlan>,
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
    /// **内容身份复用开关**（`[store] prefix_cache`；boot 定型）。
    ///
    /// 唯一消费者 = `release_turn_table` 的草稿链归还判据：开着 ⇒ 空闲会话
    /// 可能被**内容身份**重新捡起（`match_idle_session`）⇒ 草稿链必须保留；
    /// 关着 ⇒ 会话永不复用（HTTP 无状态档）⇒ 临时会话的草稿链 turn 末即还
    /// （单链容量的 MTP 页池不容许死链堆积，见 §41.7）。
    pub(crate) prefix_reuse: bool,
    /// **MoE 专家分布账**（None = 本档没有 paged 专家 / 尚未 `moe_init`）。
    ///
    /// 与 KV 池同一本账房的意义：换页要和 KV/快照抢同一张卡、同一份宿主预算，
    /// 分开记就答不出"换进来之后还装得下吗"。策略在 [`crate::moe`]。
    pub(crate) moe: Option<crate::moe::MoeResidency>,
    /// **MoE 换页审计账**（`[probes] moe_audit`；None = 未开）。
    pub(crate) moe_audit: Option<crate::moe::audit::MoeAudit>,
    /// **store 自持的 active/queued turn 快照状态**（engine 只报生命周期事实）。
    pub(crate) turn_gate: crate::session::turn_gate::TurnGateState,
    /// **准入几何**（boot 注入；floor/ctx/reserved/alloc 由 store 推导）。
    pub(crate) admission_geometry: Option<crate::policy::AdmissionGeometry>,
}
