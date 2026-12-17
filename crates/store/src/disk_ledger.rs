//! 磁盘 I/O 编排所需的窄账本接口（`DiskLedger`）。
//!
//! engine 的 `disk_runtime` 只应该看到“盘层计划/记账 + 宿主搬运 + 快照层”
//! 这一小面，而不是整个 `Store`。`Store` 实现本 trait；engine 通过
//! `&mut impl DiskLedger` 调用。

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::disk::{DiskEvictPlanOf, FillPlanOf, SpillPlanOf};
use crate::host::HostBlock;
use crate::id::{ChainHash, SnapKey};
use crate::tier::Tier;
use crate::{Store, StoreResult};

/// 盘层 I/O 运行层的最小依赖面。
pub trait DiskLedger {
    /// KV 盘是否接线。
    fn disk_enabled(&self) -> bool;
    /// 快照盘是否可用。
    fn snap_disk_enabled(&self) -> bool;
    /// KV 盘活路径。
    fn disk_live_paths(&self) -> HashSet<PathBuf>;
    /// 快照盘活路径。
    fn snap_disk_live_paths(&self) -> HashSet<PathBuf>;

    /// KV 盘是否有该块。
    fn kv_disk_contains(&self, key: ChainHash) -> bool;
    /// KV 盘块字节。
    fn kv_disk_block_bytes(&self) -> Option<usize>;
    /// KV 盘预算。
    fn kv_disk_budget_bytes(&self) -> usize;
    /// KV 盘实占。
    fn disk_used_bytes(&self) -> usize;
    /// KV 盘根。
    fn kv_disk_root(&self) -> Option<&Path>;
    /// KV 盘写计划。
    fn kv_disk_plan_spill(&self, key: ChainHash) -> StoreResult<SpillPlanOf<ChainHash>>;
    /// KV 盘写记账。
    fn kv_disk_commit_spill(&mut self, plan: &SpillPlanOf<ChainHash>) -> StoreResult<()>;
    /// KV 盘读计划。
    fn kv_disk_plan_fill(&self, key: ChainHash) -> StoreResult<FillPlanOf<ChainHash>>;
    /// KV 盘读记账。
    fn kv_disk_commit_fill(&mut self, key: ChainHash) -> StoreResult<()>;
    /// KV 盘逐出计划（session 感知）。
    fn kv_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[ChainHash],
        active_sessions: &[u64],
    ) -> DiskEvictPlanOf<ChainHash>;
    /// KV 盘逐出记账。
    fn kv_disk_commit_evict(&mut self, keys: &[ChainHash]) -> usize;
    /// KV 盘触达。
    fn kv_disk_touch(&mut self, key: ChainHash) -> StoreResult<()>;

    /// 快照盘是否有该键。
    fn snap_disk_contains(&self, key: SnapKey) -> bool;
    /// 快照盘块字节。
    fn snap_disk_block_bytes(&self) -> Option<usize>;
    /// 快照盘预算。
    fn snap_disk_budget_bytes(&self) -> usize;
    /// 快照盘实占。
    fn snap_disk_used_bytes(&self) -> usize;
    /// 快照盘根。
    fn snap_disk_root(&self) -> Option<&Path>;
    /// 快照盘写计划。
    fn snap_disk_plan_spill(&self, key: SnapKey) -> StoreResult<SpillPlanOf<SnapKey>>;
    /// 快照盘写记账。
    fn snap_disk_commit_spill(&mut self, plan: &SpillPlanOf<SnapKey>) -> StoreResult<()>;
    /// 快照盘读计划。
    fn snap_disk_plan_fill(&self, key: SnapKey) -> StoreResult<FillPlanOf<SnapKey>>;
    /// 快照盘读记账。
    fn snap_disk_commit_fill(&mut self, key: SnapKey) -> StoreResult<()>;
    /// 快照盘逐出计划（session 感知）。
    fn snap_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[SnapKey],
        active_sessions: &[u64],
    ) -> StoreResult<DiskEvictPlanOf<SnapKey>>;
    /// 快照盘逐出计划（**严格排除**这些会话；不回落活跃面）。
    fn snap_disk_plan_evict_excluding_sessions(
        &self,
        need_bytes: usize,
        protect: &[SnapKey],
        exclude_sessions: &[u64],
    ) -> DiskEvictPlanOf<SnapKey>;
    /// 快照盘逐出记账。
    fn snap_disk_commit_evict(&mut self, keys: &[SnapKey]) -> StoreResult<usize>;
    /// 快照盘触达。
    fn snap_disk_touch(&mut self, key: SnapKey) -> StoreResult<()>;

    /// 宿主是否有该 KV。
    fn host_contains(&self, key: ChainHash) -> bool;
    /// 宿主 KV 只读内容。
    fn host_block(&self, key: ChainHash) -> Option<&HostBlock>;
    /// 取宿主 KV。
    fn host_take(&mut self, key: ChainHash) -> StoreResult<HostBlock>;
    /// 放回宿主 KV。
    fn host_put(&mut self, key: ChainHash, buf: HostBlock) -> StoreResult<()>;
    /// 批量回填前的宿主预占（保护整批链；不足 = 预检失败，不半落地）。
    fn host_stage_reserve(&mut self, slots: usize, protect: &[ChainHash]) -> StoreResult<usize>;
    /// 宿主落块（满时让位）。
    fn host_fill(&mut self, key: ChainHash, buf: HostBlock) -> StoreResult<()>;
    /// 宿主让位块数。
    fn host_relief_blocks(&self) -> u64;

    /// 快照宿主是否有该键。
    fn snap_host_contains(&self, key: SnapKey) -> bool;
    /// 取快照宿主内容。
    fn snap_host_take(&mut self, key: SnapKey) -> StoreResult<HostBlock>;
    /// 放回快照宿主内容。
    fn snap_host_put(&mut self, key: SnapKey, buf: HostBlock) -> StoreResult<()>;
    /// 改快照层账。
    fn set_snap_tier(&mut self, key: SnapKey, tier: Tier) -> StoreResult<()>;

    /// 带 tag 的链尾身份。
    fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Option<ChainHash>;
}

impl DiskLedger for Store {
    fn disk_enabled(&self) -> bool {
        self.core.disk.disk_enabled()
    }
    fn snap_disk_enabled(&self) -> bool {
        self.core.snap_disk_enabled()
    }
    fn disk_live_paths(&self) -> HashSet<PathBuf> {
        self.core.disk.disk_live_paths()
    }
    fn snap_disk_live_paths(&self) -> HashSet<PathBuf> {
        self.core.disk.snap_disk_live_paths()
    }
    fn kv_disk_contains(&self, key: ChainHash) -> bool {
        self.core.disk.kv_disk_contains(key)
    }
    fn kv_disk_block_bytes(&self) -> Option<usize> {
        self.core.disk.kv_disk_block_bytes()
    }
    fn kv_disk_budget_bytes(&self) -> usize {
        self.core.disk.kv_disk_budget_bytes()
    }
    fn disk_used_bytes(&self) -> usize {
        self.core.disk.disk_used_bytes()
    }
    fn kv_disk_root(&self) -> Option<&Path> {
        self.core.disk.kv_disk_root()
    }
    fn kv_disk_plan_spill(&self, key: ChainHash) -> StoreResult<SpillPlanOf<ChainHash>> {
        self.core.disk.kv_disk_plan_spill(key)
    }
    fn kv_disk_commit_spill(&mut self, plan: &SpillPlanOf<ChainHash>) -> StoreResult<()> {
        self.core.kv_disk_commit_spill(plan)
    }
    fn kv_disk_plan_fill(&self, key: ChainHash) -> StoreResult<FillPlanOf<ChainHash>> {
        self.core.disk.kv_disk_plan_fill(key)
    }
    fn kv_disk_commit_fill(&mut self, key: ChainHash) -> StoreResult<()> {
        self.core.kv_disk_commit_fill(key)
    }
    fn kv_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[ChainHash],
        active_sessions: &[u64],
    ) -> DiskEvictPlanOf<ChainHash> {
        self.core
            .kv_disk_plan_evict_sessions(need_bytes, protect, active_sessions)
    }
    fn kv_disk_commit_evict(&mut self, keys: &[ChainHash]) -> usize {
        self.core.kv_disk_commit_evict(keys)
    }
    fn kv_disk_touch(&mut self, key: ChainHash) -> StoreResult<()> {
        self.core.disk.kv_disk_touch(key)
    }

    fn snap_disk_contains(&self, key: SnapKey) -> bool {
        self.core.disk.snap_disk_contains(key)
    }
    fn snap_disk_block_bytes(&self) -> Option<usize> {
        self.core.snap_disk_block_bytes()
    }
    fn snap_disk_budget_bytes(&self) -> usize {
        self.core.disk.snap_disk_budget_bytes()
    }
    fn snap_disk_used_bytes(&self) -> usize {
        self.core.disk.snap_disk_used_bytes()
    }
    fn snap_disk_root(&self) -> Option<&Path> {
        self.core.disk.snap_disk_root()
    }
    fn snap_disk_plan_spill(&self, key: SnapKey) -> StoreResult<SpillPlanOf<SnapKey>> {
        self.core.snap_disk_plan_spill(key)
    }
    fn snap_disk_commit_spill(&mut self, plan: &SpillPlanOf<SnapKey>) -> StoreResult<()> {
        self.core.disk.snap_disk_commit_spill(plan)
    }
    fn snap_disk_plan_fill(&self, key: SnapKey) -> StoreResult<FillPlanOf<SnapKey>> {
        self.core.disk.snap_disk_plan_fill(key)
    }
    fn snap_disk_commit_fill(&mut self, key: SnapKey) -> StoreResult<()> {
        self.core.disk.snap_disk_commit_fill(key)
    }
    fn snap_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[SnapKey],
        active_sessions: &[u64],
    ) -> StoreResult<DiskEvictPlanOf<SnapKey>> {
        self.core
            .snap_disk_plan_evict_sessions(need_bytes, protect, active_sessions)
    }
    fn snap_disk_plan_evict_excluding_sessions(
        &self,
        need_bytes: usize,
        protect: &[SnapKey],
        exclude_sessions: &[u64],
    ) -> DiskEvictPlanOf<SnapKey> {
        self.core
            .snap_disk_plan_evict_excluding_sessions(need_bytes, protect, exclude_sessions)
    }
    fn snap_disk_commit_evict(&mut self, keys: &[SnapKey]) -> StoreResult<usize> {
        self.core.snap_disk_commit_evict(keys)
    }
    fn snap_disk_touch(&mut self, key: SnapKey) -> StoreResult<()> {
        self.core.disk.snap_disk_touch(key)
    }

    fn host_contains(&self, key: ChainHash) -> bool {
        self.core.kv_blocks.host_contains(key)
    }
    fn host_block(&self, key: ChainHash) -> Option<&HostBlock> {
        self.core.kv_blocks.host_block(key)
    }
    fn host_take(&mut self, key: ChainHash) -> StoreResult<HostBlock> {
        self.core.kv_blocks.host_take(key)
    }
    fn host_put(&mut self, key: ChainHash, buf: HostBlock) -> StoreResult<()> {
        self.core.kv_blocks.host_put(key, buf)
    }
    fn host_stage_reserve(&mut self, slots: usize, protect: &[ChainHash]) -> StoreResult<usize> {
        self.core.host_stage_reserve(slots, protect)
    }
    fn host_fill(&mut self, key: ChainHash, buf: HostBlock) -> StoreResult<()> {
        self.core.host_fill(key, buf)
    }
    fn host_relief_blocks(&self) -> u64 {
        self.core.kv_blocks.host_relief_blocks()
    }

    fn snap_host_contains(&self, key: SnapKey) -> bool {
        self.core.snapshot.host.contains(key)
    }
    fn snap_host_take(&mut self, key: SnapKey) -> StoreResult<HostBlock> {
        self.core.snapshot.host.take(key)
    }
    fn snap_host_put(&mut self, key: SnapKey, buf: HostBlock) -> StoreResult<()> {
        self.core.snap_host_put(key, buf)
    }
    fn set_snap_tier(&mut self, key: SnapKey, tier: Tier) -> StoreResult<()> {
        self.core.snapshot.state.set_tier(key, tier)
    }

    fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Option<ChainHash> {
        self.core
            .kv_blocks
            .tail_hash_tagged(tokens, full_blocks, tags)
    }
}
