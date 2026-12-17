//! 状态存储(三层:GPU 池 → host pinned → 磁盘)—— 立项卷
//! `docs/arch/store-状态存储-设计与迁移.md` 的代码落点。
//!
//! 本 crate **只做账、身份与策略**:东西在哪、这一步该看到什么、放不下时丢谁。
//! 不认模型层、不做前向、不持设备块句柄的所有权(所有权归 engine;见 `arch.md` 律②)。
//! **不做 I/O**:搬运/落盘以 `plan_*` 描述(`OutPlan`/`InPlan`/`SpillPlan`),
//! 由 `owl-engine::io` 执行,成功后回来 `commit_*`(2026-11-18 S1)。
//!
//! # API 形状（2026-11-18 用户裁决）
//!
//! - `plan_*`：纯 host 的**描述**，零状态变更；告诉 engine“要搬什么/腾多少/谁过期”。
//! - engine 执行真正的 I/O（`face.swap` / 文件读写）。
//! - `commit_*`：engine 把**实际完成的东西**报回来，store 只按实际结果改账。
//!
//! 没有 open/commit/abort 三态，没有事务对象，没有回滚日志。
//! store 只回答两件事：**现在账上是什么**、**下一步该怎么挪**。
//!
//! # 四个词(设计卷 §2.3 定义;本 crate 全程按此用词)
//!
//! - **会话(session)**:客户端身份 + 历史(块链/快照/索引);跨轮存在。
//! - **turn(轮次)**:一次提交(prefill → decode 到 stop)= 一个请求。
//! - **活跃 turn**:已提交且未终结的 turn —— **唯一占不可驱逐资源**的东西。
//! - **idle 会话**:turn 已终结、历史还在 —— **只占可驱逐资产**(快照 + 缓存块)。
//!
//! # 两个账域独立 + 一层关系(裁决②)
//!
//! attention 块链(内容可哈希、可共享)与 GDN 状态快照(不可哈希、一格一会话)
//! 的几何/共享性/复算代价结构性不同 ⇒ **两本账各自独立**(`kv` / `state`),
//! 由 `core` 按前缀身份关联,并判定召回语义(`Exact` / `ContextOnly`)。
//!
//! # 分界点(设计卷 §2.2):三条容量线 + 一条性能交叉线
//!
//! | 线 | 判据 | 越线后果 |
//! |---|---|---|
//! | ① 单请求 dense | `N·k ≤ V_avail` | 强制选择层(或拒/排队) |
//! | ② selection 常驻 | `W·k ≤ V_avail` 且 `N ≤ N_pos` | 触位置墙 ⇒ YaRN / 紧凑窗口 |
//! | ③ 多会话池 | `ΣN_i·k ≤ pool` 且 `活跃 turn ≤ gdn_slots` | A 轴驱逐序 |
//! | ④ 性能交叉 | `W < N ≤ N*` 两可 ⇒ 择优 | dense 保真 vs selection 省带宽 |
//!
//! # 两个用户旋钮(设计卷 §2.4)
//!
//! - boot:**`gdn_slots`**(最多几个 turn 同时在飞;硬天花板);
//! - per-turn:**`TurnFloor`**(直接显存地板 = KVMem 式损失的耐受度;
//!   `Strict` = 零耐受 ⇒ 禁选择层,不足即响亮拒)。

#![deny(clippy::unwrap_used)]
#![warn(missing_docs)]

mod boot_trim;
mod budget;
mod disk;
mod disk_index;
mod disk_ledger;
mod error;
mod facts;
mod hooks;
mod host;
mod id;
mod kv;
mod kv_block_store;
mod moe;
mod moe_audit;
mod plan;
mod policy;
mod pool_budget;
mod pressure;
mod reservations;
mod select;
mod session;
mod shared_budget;
mod snap_plan;
mod state;
mod store_core;
mod tier;

pub use boot_trim::{plan_boot_disk_trim, BootDiskGeometry, BootDiskTrimPlan, DiskResident};
pub use budget::{
    check_admission, Admission, AdmissionVerdict, BudgetInputs, TurnFloor, VramBudget,
};
pub use disk::{
    AdoptReport, DiskEntry, DiskEvictPlanOf, DiskKey, DiskStats, DiskTier, FillPlanOf, SpillPlanOf,
};
pub use disk_index::ChainIndex;
pub use disk_ledger::DiskLedger;
pub use error::{StoreError, StoreResult};
pub use facts::StoreFacts;
pub use hooks::{plan_capacity, Applied, EvictOut, Need, NeedWhy, Room, Sink, Verdict};
pub use host::{HostBlock, HostTier, SlotTable};
pub use id::{ChainHash, PrefixId, SnapKey, TOKENS_PER_BLOCK};
pub use kv::{
    hash_block, tail_hash, BlockTag, CacheUpdate, ChainCursor, KvDiag, KvStats, KvStore,
    MatchedBlock, PrefixMatch, TreeAccount,
};
pub use kv_block_store::CachePolicy;
pub use kv_block_store::{
    abort_offload, abort_onload, begin_offload, begin_offload_blocks, begin_onload,
    begin_read_blocks, commit_offload, commit_onload, is_host_placeholder, plan_offload,
    plan_offload_blocks, plan_onload, plan_read_blocks, reclaim_slot_table, recycle_read_plan,
    BlockClass, BlockOutPlan, Carrier, ChainCand, ChainHit, InPlan, KvBlockConfig, KvBlockOps,
    KvBlockStats, KvBlockStore, OutPlan, PieceSpec, PoolLayout, ReadPlan, SkipWhy,
    HOST_PLACEHOLDER,
};
pub use moe::MoeGeom;
pub use moe_audit::{MoeAuditSample, MoeMove, MoeMoveKind};
pub use plan::{
    auto_pool_tokens, CardPlan, ComponentId, MemComponent, MemoryPlan, PlanCheck, PlanPolicy,
    PlanSource, PoolPlan, TierPlan,
};
pub use policy::{
    AdmissionPolicy, EvictCandidate, EvictPolicy, EvictPolicyKind, LrfuPolicy, LruPolicy,
    QueuePolicy, ResourceDomain, NO_SESSION,
};
pub use pool_budget::{
    pool_cap_tokens, PoolCap, PoolCapInputs, PoolFixedInputs, PoolFixedTerms, PoolTokenTerms,
};
pub use pressure::{PressurePolicy, PressureSignals};
pub use reservations::{Grant, GrantReport, ReservationId, ReservationKind, ReservationLedger};
pub use select::{
    assemble_view, block_mass, coverage_curve, derope_halves_inplace, derope_pair, f16_to_f32_pub,
    f32_to_f16, score_blocks, select, select_recency, BlockSet, IndexStats, MeanKCollector,
    MeanKEntry, MeanKIndex, PosAction, PosFrame, QueryFace, ScoreMode, ScoreTuning, SelectBudget,
    ViewPlan,
};
pub use session::{
    block_tags, block_tags_pos, layout_multi_delete, AdmissionRequest, AdmissionStep,
    AdmissionRecoveryFacts, AdmissionRecoveryStage, AgentSession, BankPlan, ChainAdvance,
    ColdReclaimOp, ColdReclaimStep, ColdSessionRank, ColdSessionReclaimPlan, GapPageLayout,
    GapRestore, IdleSessionHit, IdleSessionLookup,
    ImageGapCommit, ImgSpan, Pos3, ProtectPromptFact, ProtectTurnFact, RequestDeletionFact,
    RequestPrefixFacts, RequestPrefixPlan, SessionAssets, SessionPrefixHit, SessionTable,
    SessionTailCleanup, Store, TextDelete, TurnLedgerCommit, TurnPrefixStartPlan, TurnSnapLayout,
    TurnSnapLayoutInput, WrittenPrefixCommit,
};
pub use shared_budget::{SharedTierBudget, SharedTierBudgetRef};
pub use snap_plan::{plan as plan_snap_layout, SnapPlan, SnapPlanCfg, SnapPlanInput};
pub use state::{
    SnapAdmit, SnapAdmitPolicy, SnapDurability, SnapHolder, SnapRole, SnapSkip, StateStore,
};
pub use store_core::{
    AdmissionApplied, AdmissionPlan, AdoptChainsReport, DiskAttach, DiskSessionUsage, EventBook,
    HostReliefPlan, KvCheckpointPlan, OpenLoan, Protected, RecallHit, RecallMode, SnapAssetDrop,
    SnapDropOutcome, SnapDropPlan, SnapEvictPreview, SnapOffloadBegin, SnapOnloadBegin, SnapRelease,
    StoreCore, StoreReport, SwapKvPlan, TurnRelease, TurnSnapRelease,
};
pub use tier::{
    book_lock, ledger_entry, shared_ledger, tier_budget_of, AssetKind, EventRow, LedgerBook,
    LedgerEntry, Loan, Owner, OwnerRow, SharedLedger, Tier, TierBudget, TierLedger, TierReport,
    TierRow,
};
