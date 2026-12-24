//! 状态存储(三层:GPU 池 → host pinned → 磁盘)。
//!
//! 本 crate 只做账、身份与策略，不做设备 I/O。模块按领域分包：
//! `pool`（Store/StoreCore/状态池计划）、`gdn`（GDN 状态账与快照布局）、
//! `kv`（KV 块账房）、`tier`（层账/宿主/磁盘/级联）、
//! `policy`（策略/准入/预算）、`session`，以及 `utils`（基础类型/报告）。

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

mod gdn;
mod kv;
mod policy;
mod pool;
mod session;
mod tier;
mod utils;

#[cfg(test)]
mod store_tests;

// ── 基础身份/错误/报告/Store 根入口 ──────────────────────────────────────
pub use pool::{Store, StoreFacts};
pub use policy::{StorageCapacity, NO_SESSION};
pub use tier::Tier;
pub use utils::error::{StoreError, StoreResult};
pub use utils::id::{ChainHash, SnapKey};
pub use utils::report::StoreReport;

pub(crate) use policy::AdmissionApplied;
pub(crate) use tier::disk::{DiskEvictPlanOf, KvCheckpointPlan};
pub(crate) use kv::{BlockOutPlan, InPlan};
pub(crate) use gdn::{SnapEvictPreview, SnapOffloadBegin, SnapOnloadBegin, SnapPlanCfg};
pub(crate) use tier::Owner;
pub(crate) use session::SessionAssets;
pub(crate) use policy::{Grant, TurnRelease};
pub(crate) use gdn::{SnapRelease, TurnSnapRelease};
pub(crate) use pool::RecallHit;
pub(crate) use tier::disk::{
    AdoptChainsReport, AdoptReport, BootDiskTrimPlan, DiskAttach,
};
pub(crate) use tier::host::HostReliefPlan;
pub(crate) use kv::{CacheUpdate, KvStats};
pub(crate) use policy::{EvictCandidate, EvictPolicyKind, PressurePolicy, PressureSignals};
pub(crate) use session::{ColdSessionRank, TurnSnapLayout};
pub(crate) use pool::StoreCore;
pub(crate) use session::AgentSession;
/// 仅供 crate 内部/测试使用：不再从根导出给 engine。
#[cfg(test)]
pub(crate) use tier::TierBudget;
#[cfg(test)]
pub(crate) use gdn::SnapAdmitPolicy;
pub(crate) use gdn::SnapHolder;

#[cfg(test)]
pub(crate) use gdn::StateStore;
pub(crate) use kv::{CachePolicy, KvBlockConfig, KvBlockStore};
pub(crate) use kv::ChainHit;
pub(crate) use tier::disk::{ChainIndex, DiskResident};
#[cfg(test)]
pub(crate) use kv::SkipWhy;
#[cfg(test)]
pub(crate) use policy::LruPolicy;
#[cfg(test)]
pub(crate) use tier::hooks::Room;

/// **engine 协议面**：生命周期 step/feedback、资产 DTO、层账与诊断输入。
///
/// 根只保留 `Store`/身份/错误/报告等稳定核心；这些与 engine 交互的类型
/// 统一从这里取，避免把 store 内部领域类型平铺到 crate 根。
pub mod protocol {
    pub use crate::gdn::{
        SnapAdmit, SnapAssetDrop, SnapDropOutcome, SnapDurability, SnapRole,
    };
    pub use crate::kv::{
        is_host_placeholder, BlockClass, BlockTag, Carrier, HOST_PLACEHOLDER, KvBlockStats, PieceSpec,
        PoolLayout, SwapKvPlan,
    };
    pub use crate::policy::{
        AdmissionVerdict, ColdReclaimFeedback, HousekeepingFeedback, HousekeepingStep,
        KvDiskEvictFeedback, KvDiskEvictStep, KvDiskFillFeedback, KvDiskFillStep,
        KvDiskSpillFeedback, KvDiskSpillStep, OffloadFeedback, OffloadStep, OnloadFeedback,
        OnloadStep, Protected, ReadBlocksFeedback, ReadBlocksStep, ShutdownFlushFeedback,
        ShutdownFlushItem, ShutdownFlushStep, SnapDiskEvictFeedback, SnapDiskEvictStep,
        SnapDiskFillFeedback, SnapDiskFillStep, SnapDiskSpillFeedback, SnapDiskSpillStep,
        SnapDurableReserveFeedback, SnapDurableReserveStep, SnapOffloadFeedback, SnapOffloadStep,
        SnapOnloadFeedback, SnapOnloadStep, TurnFloor,
    };
    pub use crate::pool::{
        plan_boot_pool, BootPoolFacts, BootPoolPlan, GapPageLayout, GapRestore, TextDelete,
    };
    pub use crate::session::{
        ActiveTurnAssetFacts, BankPlan, ImageGapCommit, ImgSpan, Pos3, QueuedTurnAssetFacts,
        TurnLedgerCommit, TurnSnapLayoutInput, WrittenPrefixCommit,
    };
    pub use crate::tier::disk::{
        decode_chain_index, disk_resident, encode_chain_index, kv_disk_key_of_file, kv_index_stem,
        snap_disk_key_of_file,
    };
    pub use crate::tier::hooks::{Applied, EvictOut, Need, NeedWhy, Sink, Verdict};
    pub use crate::tier::host::{HostBlock, SlotTable};
    pub use crate::tier::{
        ledger_entry, shared_ledger_for_pools, AssetKind, ColdReclaimOp, ColdReclaimStep,
        ColdSessionReclaimPlan, EventRow, SharedLedger,
    };
}

// crate 内部沿用 `crate::Type` 路径；对外仍只通过 `protocol` 暴露。
pub(crate) use protocol::*;
