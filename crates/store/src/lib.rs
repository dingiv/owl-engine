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
    SnapAdmit, SnapAdmitPolicy, SnapAssetDrop, SnapDropOutcome, SnapDurability, SnapEvictPreview,
    SnapHolder, SnapRole,
};
pub use gdn::SnapPlanCfg;
pub use kv::{
    is_host_placeholder, BlockClass, BlockTag, Carrier, ChainCursor, ChainHit, HOST_PLACEHOLDER,
    KvBlockStats, KvStore, PieceSpec, PoolLayout, ReadPlan, SwapKvPlan,
};
pub use kvmem::{MeanKCollector, MeanKEntry, MeanKIndex, QueryFace};
pub use moe::{MoeAuditSample, MoeGeom, MoeMove, MoeMoveKind};
pub use policy::{
    AdmissionApplied, AdmissionGateVerdict, AdmissionVerdict, BudgetInputs, PoolCapInputs,
    PoolFixedInputs, PoolFixedTerms, PoolTokenTerms, Protected, TurnFloor, NO_SESSION,
};
pub use pool::plan::{
    ComponentId, MemoryPlan, MemoryPlanBoot, PlanSource, PoolPlan,
};
pub use pool::{GapPageLayout, GapRestore, Store, StoreFacts, TextDelete};
pub use session::{
    BankPlan, ImageGapCommit, ImgSpan, Pos3, SessionAssets, SessionPrefixHit, TurnLedgerCommit,
    TurnPrefixStartPlan, TurnSnapLayoutInput, WrittenPrefixCommit,
};
pub use tier::disk::{ChainIndex, DiskKey, DiskResident, DiskTier, SpillPlanOf};
pub use tier::hooks::{Applied, EvictOut, Need, NeedWhy, Sink, Verdict};
pub use tier::host::{HostBlock, HostTier, SlotTable};
pub use tier::{
    AdmissionRecoveryStage, AssetKind, ColdReclaimOp, ColdReclaimStep, ColdSessionReclaimPlan,
    EventRow, LedgerBook, LedgerEntry, Owner, SharedLedger, Tier, TierBudget,
};
pub use utils::error::{StoreError, StoreResult};
pub use utils::id::{ChainHash, SnapKey};
pub use utils::report::StoreReport;
