//! 状态存储(三层:GPU 池 → host pinned → 磁盘)。
//!
//! 本 crate 只做账、身份与策略，不做设备 I/O。模块按领域分包：
//! `pool`（Store/StoreCore/状态池计划）、`gdn`（GDN 状态账与快照布局）、
//! `kv`（KV 块账房）、`kvmem`（选择层）、`tier`（层账/宿主/磁盘/级联）、
//! `policy`（策略/准入/预算）、`session`、`moe`，以及 `utils`（基础类型/报告）。

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

mod gdn;
mod kv;
mod kvmem;
mod moe;
mod policy;
mod pool;
mod session;
mod tier;
mod utils;

#[cfg(test)]
mod store_tests;

pub(crate) use policy::{AdmissionPlan, Grant, TurnRelease};
pub(crate) use gdn::{SnapOffloadBegin, SnapOnloadBegin, SnapRelease, TurnSnapRelease};
pub(crate) use pool::RecallHit;
pub(crate) use tier::disk::{
    AdoptChainsReport, AdoptReport, BootDiskTrimPlan, DiskAttach, DiskEvictPlanOf, KvCheckpointPlan,
};
pub(crate) use tier::host::HostReliefPlan;
pub(crate) use kv::{CacheUpdate, InPlan, KvStats};
pub(crate) use policy::{EvictCandidate, EvictPolicyKind, PressurePolicy, PressureSignals};
pub(crate) use session::{ColdSessionRank, TurnSnapLayout};
pub(crate) use policy::{AdmissionPolicy, QueuePolicy};
pub(crate) use pool::StoreCore;
pub(crate) use session::AgentSession;
/// 仅供 crate 内部/测试使用：不再从根导出给 engine。
pub(crate) use session::SessionPrefixHit;
pub(crate) use tier::TierBudget;
#[cfg(test)]
pub(crate) use gdn::SnapAdmitPolicy;
pub(crate) use gdn::SnapHolder;

#[cfg(test)]
pub(crate) use gdn::StateStore;
pub(crate) use kv::{CachePolicy, KvBlockConfig, KvBlockStore};
#[cfg(test)]
pub(crate) use kv::SkipWhy;
#[cfg(test)]
pub(crate) use policy::LruPolicy;
#[cfg(test)]
pub(crate) use tier::hooks::Room;


pub use gdn::{
    SnapAdmit, SnapAssetDrop, SnapDropOutcome, SnapDurability, SnapEvictPreview, SnapRole,
};
pub use gdn::SnapPlanCfg;
pub use kv::{
    is_host_placeholder, BlockClass, BlockTag, Carrier, ChainHit, HOST_PLACEHOLDER,
    KvBlockStats, PieceSpec, PoolLayout, ReadPlan, SwapKvPlan,
};
pub use kvmem::{MeanKCollector, MeanKIndex, QueryFace};
pub use policy::{
    AdmissionApplied, AdmissionGateVerdict, AdmissionVerdict, BudgetInputs, PoolFixedTerms,
    PoolTokenTerms, Protected, TurnFloor, NO_SESSION, pool_cap, pool_fixed_terms,
};
pub use pool::plan::{
    ComponentId, MemoryPlan, MemoryPlanBoot, auto_pool_tokens,
};
pub use pool::{GapPageLayout, GapRestore, Store, StoreFacts, TextDelete};
pub use session::{
    BankPlan, ImageGapCommit, ImgSpan, Pos3, SessionAssets, TurnLedgerCommit,
    TurnPrefixStartPlan, TurnSnapLayoutInput, WrittenPrefixCommit,
};
pub use tier::disk::{ChainIndex, DiskKey, DiskResident, DiskTier, SpillPlanOf};
pub use tier::hooks::{Applied, EvictOut, Need, NeedWhy, Sink, Verdict};
pub use tier::host::{HostBlock, SlotTable};
pub use tier::{
    AdmissionRecoveryStage, AssetKind, ColdReclaimOp, ColdReclaimStep, ColdSessionReclaimPlan,
    EventRow, Owner, SharedLedger, Tier, ledger_entry, shared_ledger_for_pools,
};
pub use utils::error::{StoreError, StoreResult};
pub use utils::id::{ChainHash, SnapKey};
pub use utils::report::StoreReport;
