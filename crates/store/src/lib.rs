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
pub(crate) use kv::{ChainHit, ReadPlan};
pub(crate) use tier::disk::{ChainIndex, DiskResident};
#[cfg(test)]
pub(crate) use kv::SkipWhy;
#[cfg(test)]
pub(crate) use policy::LruPolicy;
#[cfg(test)]
pub(crate) use tier::hooks::Room;


pub use gdn::{SnapAdmit, SnapAssetDrop, SnapDropOutcome, SnapDurability, SnapRole};
pub(crate) use gdn::SnapEvictPreview;
pub(crate) use gdn::SnapPlanCfg;
pub use kv::{
    is_host_placeholder, BlockClass, BlockTag, Carrier, HOST_PLACEHOLDER,
    KvBlockStats, PieceSpec, PoolLayout, SwapKvPlan,
};
pub use kvmem::{MeanKCollector, MeanKIndex, QueryFace};
pub use policy::{
    AdmissionTurnFacts, AdmissionVerdict, GenerationKind, HousekeepingStep, MtpChainFacts,
    MtpChainFeedback, MtpChainStep, Protected, StartChainFacts, StartChainFeedback,
    StartChainStep, StoreCapacity, TurnFloor, NO_SESSION, generation_target_for, reclaim_margin,
};
pub(crate) use policy::{lazy_pending_keep, prefix_hit_needs_cap};
pub(crate) use policy::{AdmissionApplied, BudgetInputs};
pub use pool::plan::{ComponentId, MemoryPlan, MemoryPlanBoot};
pub use pool::{
    BootPoolFacts, BootPoolPlan, BootWorkspaceFacts, index_cadence, plan_boot_pool,
    plan_boot_workspace,
};
pub use pool::{GapPageLayout, GapRestore, Store, StoreFacts, TextDelete};
pub use session::{
    BankPlan, ImageGapCommit, ImgSpan, Pos3, TurnLedgerCommit, TurnSnapLayoutInput,
    WrittenPrefixCommit,
};
pub(crate) use session::SessionAssets;
pub use tier::disk::{
    decode_chain_index, disk_resident, encode_chain_index, kv_disk_key_of_file, kv_index_stem,
    snap_disk_key_of_file,
};
pub use tier::hooks::{Applied, EvictOut, Need, NeedWhy, Sink, Verdict};
pub use tier::host::{HostBlock, SlotTable};
pub use tier::{
    AdmissionRecoveryStage, AssetKind, ColdReclaimOp, ColdReclaimStep, ColdSessionReclaimPlan,
    EventRow, SharedLedger, Tier, ledger_entry, shared_ledger_for_pools,
};
pub(crate) use tier::Owner;
pub use utils::error::{StoreError, StoreResult};
pub use utils::id::{ChainHash, SnapKey};
pub use utils::report::StoreReport;
