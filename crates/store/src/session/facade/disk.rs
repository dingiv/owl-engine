use super::super::*;

impl Store {
    /// 磁盘腿是否接线。
    pub fn disk_enabled(&self) -> bool {
        self.rel.disk_enabled()
    }
    /// 快照盘重键落账。
    pub fn commit_rekey_snap_disk(
        &mut self,
        old: crate::SnapKey,
        new: crate::SnapKey,
    ) -> crate::StoreResult<()> {
        self.rel.commit_rekey_snap_disk(old, new)
    }

    /// 挂接磁盘层。
    pub fn attach_disk(
        &mut self,
        root: impl Into<std::path::PathBuf>,
    ) -> crate::StoreResult<crate::DiskAttach> {
        self.rel.attach_disk(root)
    }

    /// boot 采用盘内容。
    pub fn adopt_disk_boot(
        &mut self,
        kv: Vec<(crate::ChainHash, std::path::PathBuf, usize)>,
        snap: Vec<(crate::SnapKey, std::path::PathBuf, usize)>,
    ) -> (crate::AdoptReport, crate::AdoptReport) {
        self.rel.adopt_disk_boot(kv, snap)
    }

    /// 按索引重建盘链。
    pub fn adopt_disk_chains(
        &mut self,
        chains: &[crate::ChainIndex],
    ) -> crate::StoreResult<crate::AdoptChainsReport> {
        self.rel.adopt_disk_chains(chains)
    }

    /// **结算离树孤儿**（树条目已删、盘上还有副本）⇒ 盘层出账 + 待删路径。
    ///
    /// engine 在安全点（turn 收口 / 空转）调用；随后用
    /// [`Self::take_disk_unlinks`] 取走路径并交给自己的 `PendingUnlinks`。
    pub fn settle_disk_orphans(&mut self) -> crate::StoreResult<usize> {
        self.rel.settle_disk_orphans()
    }

    /// 取走「已出账、待删除」的盘文件路径。
    pub fn take_disk_unlinks(&mut self) -> Vec<std::path::PathBuf> {
        self.rel.take_disk_unlinks()
    }

    /// **快照布局规划器配置注入**（`[store.gdn]` 密度/尾窗/铁钉；boot 调一次）。
    pub fn set_snap_plan_cfg(&mut self, cfg: crate::snap_plan::SnapPlanCfg) {
        self.rel.set_snap_plan_cfg(cfg);
    }

    /// 当前布局规划器配置（报告/诊断）。
    pub fn snap_plan_cfg(&self) -> crate::snap_plan::SnapPlanCfg {
        self.rel.snap_plan_cfg()
    }

    /// 盘上是否有该 KV。
    pub fn kv_disk_contains(&self, key: crate::ChainHash) -> bool {
        self.rel.kv_disk_contains(key)
    }
    /// KV 盘写计划。
    pub fn kv_disk_plan_spill(
        &self,
        key: crate::ChainHash,
    ) -> crate::StoreResult<crate::SpillPlanOf<crate::ChainHash>> {
        self.rel.kv_disk_plan_spill(key)
    }

    /// 快照盘写计划。
    pub fn snap_disk_plan_spill(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SpillPlanOf<crate::SnapKey>> {
        self.rel.snap_disk_plan_spill(key)
    }

    /// 快照单块字节。
    pub fn snap_disk_block_bytes(&self) -> Option<usize> {
        self.rel.snap_disk_block_bytes()
    }

    /// KV 盘预算。
    pub fn kv_disk_budget_bytes(&self) -> usize {
        self.rel.kv_disk_budget_bytes()
    }

    /// **boot 缩容计划**（遍历/分叉停手/快照配对全在 store；engine 只删文件）。
    pub fn plan_boot_disk_trim(
        &self,
        indices: &[crate::disk_index::ChainIndex],
        index_stamps: &[u64],
        kv: &[crate::boot_trim::DiskResident<crate::ChainHash>],
        snaps: &[crate::boot_trim::DiskResident<crate::SnapKey>],
    ) -> crate::StoreResult<crate::boot_trim::BootDiskTrimPlan> {
        self.rel
            .plan_boot_disk_trim(indices, index_stamps, kv, snaps)
    }

    /// 盘上活路径。
    pub fn disk_live_paths(&self) -> std::collections::HashSet<std::path::PathBuf> {
        self.rel.disk_live_paths()
    }
    /// KV 盘读计划。
    pub fn kv_disk_plan_fill(
        &self,
        key: crate::ChainHash,
    ) -> crate::StoreResult<crate::FillPlanOf<crate::ChainHash>> {
        self.rel.kv_disk_plan_fill(key)
    }

    /// 快照盘读计划。
    pub fn snap_disk_plan_fill(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::FillPlanOf<crate::SnapKey>> {
        self.rel.snap_disk_plan_fill(key)
    }

    /// 盘上 KV 根。
    pub fn kv_disk_root(&self) -> Option<&std::path::Path> {
        self.rel.kv_disk_root()
    }

    /// 盘层实占字节。
    pub fn disk_used_bytes(&self) -> usize {
        self.rel.disk_used_bytes()
    }

    /// 快照盘路径。
    pub fn snap_disk_path_of(&self, key: crate::SnapKey) -> Option<&std::path::Path> {
        self.rel.snap_disk_path_of(key)
    }

    /// 盘上 KV 内容键。
    pub fn kv_disk_resident_keys(&self) -> Vec<crate::ChainHash> {
        self.rel.kv_disk_resident_keys()
    }

    /// 盘上 KV 路径。
    pub fn kv_disk_path_of(&self, key: crate::ChainHash) -> Option<&std::path::Path> {
        self.rel.kv_disk_path_of(key)
    }

    /// 盘上快照已用字节。
    pub fn snap_disk_used_bytes(&self) -> usize {
        self.rel.snap_disk_used_bytes()
    }

    /// 盘上快照预算。
    pub fn snap_disk_budget_bytes(&self) -> usize {
        self.rel.snap_disk_budget_bytes()
    }

    /// 快照盘根。
    pub fn snap_disk_root(&self) -> Option<&std::path::Path> {
        self.rel.snap_disk_root()
    }

    /// 快照盘活路径。
    pub fn snap_disk_live_paths(&self) -> std::collections::HashSet<std::path::PathBuf> {
        self.rel.snap_disk_live_paths()
    }
    /// KV 盘逐出计划。
    pub fn kv_disk_plan_evict_sessions(
        &self,
        need: usize,
        protect: &[crate::ChainHash],
        active: &[u64],
    ) -> crate::DiskEvictPlanOf<crate::ChainHash> {
        self.rel.kv_disk_plan_evict_sessions(need, protect, active)
    }

    /// 快照盘逐出计划。
    pub fn snap_disk_plan_evict_sessions(
        &self,
        need: usize,
        protect: &[crate::SnapKey],
        active: &[u64],
    ) -> crate::StoreResult<crate::DiskEvictPlanOf<crate::SnapKey>> {
        self.rel
            .snap_disk_plan_evict_sessions(need, protect, active)
    }

    /// 严格排除会话的快照盘逐出计划（关停 KV 写盘用；不回落活跃面）。
    pub fn snap_disk_plan_evict_excluding_sessions(
        &self,
        need: usize,
        protect: &[crate::SnapKey],
        exclude: &[u64],
    ) -> crate::DiskEvictPlanOf<crate::SnapKey> {
        self.rel
            .snap_disk_plan_evict_excluding_sessions(need, protect, exclude)
    }

    /// 盘上 KV 内容数。
    pub fn kv_disk_resident_count(&self) -> usize {
        self.rel.kv_disk_resident_count()
    }

    /// 盘上快照数。
    pub fn snap_disk_resident_count(&self) -> usize {
        self.rel.snap_disk_resident_count()
    }

    /// 盘上 KV 空闲块位。
    pub fn kv_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.rel.kv_disk_free_slots()
    }

    /// 盘上快照空闲位。
    pub fn snap_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.rel.snap_disk_free_slots()
    }

    /// 盘上快照是否存在。
    pub fn snap_disk_contains(&self, key: crate::SnapKey) -> bool {
        self.rel.snap_disk_contains(key)
    }

    /// 盘上快照是否启用。
    pub fn snap_disk_enabled(&self) -> bool {
        self.rel.snap_disk_enabled()
    }

    /// 盘上单块字节。
    pub fn kv_disk_block_bytes(&self) -> Option<usize> {
        self.rel.kv_disk_block_bytes()
    }
    /// 快照盘重键计划。
    pub fn plan_rekey_snap_disk(
        &self,
        old: crate::SnapKey,
        new: crate::SnapKey,
    ) -> crate::StoreResult<(std::path::PathBuf, std::path::PathBuf)> {
        self.rel.plan_rekey_snap_disk(old, new)
    }

    /// 提交 KV 盘写。
    pub fn kv_disk_commit_spill(
        &mut self,
        plan: &crate::SpillPlanOf<crate::ChainHash>,
    ) -> crate::StoreResult<()> {
        self.rel.kv_disk_commit_spill(plan)
    }

    /// 提交 KV 盘逐出。
    pub fn kv_disk_commit_evict(&mut self, keys: &[crate::ChainHash]) -> usize {
        self.rel.kv_disk_commit_evict(keys)
    }
    /// 提交快照盘写。
    pub fn snap_disk_commit_spill(
        &mut self,
        plan: &crate::SpillPlanOf<crate::SnapKey>,
    ) -> crate::StoreResult<()> {
        self.rel.snap_disk_commit_spill(plan)
    }

    /// 触达 KV 盘块。
    pub fn kv_disk_touch(&mut self, key: crate::ChainHash) -> crate::StoreResult<()> {
        self.rel.kv_disk_touch(key)
    }

    /// 提交 KV 盘读。
    pub fn kv_disk_commit_fill(&mut self, key: crate::ChainHash) -> crate::StoreResult<()> {
        self.rel.kv_disk_commit_fill(key)
    }

    /// 触达快照盘块。
    pub fn snap_disk_touch(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.rel.snap_disk_touch(key)
    }

    /// 提交快照盘读。
    pub fn snap_disk_commit_fill(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.rel.snap_disk_commit_fill(key)
    }

    /// 盘快照提交逐出。
    pub fn snap_disk_commit_evict(&mut self, keys: &[crate::SnapKey]) -> crate::StoreResult<usize> {
        self.rel.snap_disk_commit_evict(keys)
    }
}
