//! 盘层子结构（`DiskStore`）。
//!
//! 所有权：KV 盘层 + 快照盘层。两者共享同一份磁盘预算，但各自的
//! `DiskTier` 账独立；`StoreCore` 只做跨账域编排。

use super::DiskAttach;
use crate::tier::disk::{AdoptReport, DiskEvictPlanOf, DiskTier, FillPlanOf, SpillPlanOf};
use crate::utils::error::{StoreError, StoreResult};
use crate::utils::id::{ChainHash, SnapKey};
use crate::tier::shared_budget::SharedTierBudget;

/// KV / 快照两个账域的盘层账房。
pub struct DiskStore {
    /// KV 盘层（`None` = 未接线）。
    pub(crate) kv: Option<DiskTier<ChainHash>>,
    /// 快照盘层（`None` = 未接线）。
    pub(crate) snap: Option<DiskTier<SnapKey>>,
    /// **已出账、待 engine 删除**的盘文件（store 不做 I/O；engine 安全点取走）。
    ///
    /// 入队时机 = `StoreCore::settle_disk_orphans`（树条目已离树、盘上还有副本）
    /// 与盘层逐出。出队 = engine 的 `PendingUnlinks::enqueue`。
    unlinks: Vec<std::path::PathBuf>,
}

#[allow(dead_code)]
impl DiskStore {
    /// 空账（盘层由 `StoreCore::attach_disk` 注入）。
    pub(crate) fn new() -> Self {
        Self {
            kv: None,
            snap: None,
            unlinks: Vec::new(),
        }
    }

    /// KV 盘层是否有该链内容。
    /// 登记一条已出账的待删文件（幂等去重交给调用方）。
    pub(crate) fn push_unlink(&mut self, path: std::path::PathBuf) {
        self.unlinks.push(path);
    }

    /// 取走待删文件（engine 转交给 `PendingUnlinks`）。
    /// 取走待删盘文件。
    pub fn take_unlinks(&mut self) -> Vec<std::path::PathBuf> {
        std::mem::take(&mut self.unlinks)
    }

    /// KV 盘上是否有该块。
    pub fn kv_disk_contains(&self, key: ChainHash) -> bool {
        self.kv.as_ref().is_some_and(|d| d.contains(key))
    }

    /// KV 盘层单块字节。
    pub fn kv_disk_block_bytes(&self) -> Option<usize> {
        self.kv.as_ref().map(|d| d.block_bytes())
    }

    /// KV 盘层空闲槽。
    pub fn kv_disk_free_slots(&self) -> StoreResult<usize> {
        match self.kv.as_ref() {
            Some(d) => d.free_slots(),
            None => Ok(0),
        }
    }

    /// KV 盘层预算字节。
    pub fn kv_disk_budget_bytes(&self) -> usize {
        self.kv.as_ref().map_or(0, |d| d.budget_bytes())
    }

    /// KV 盘层根目录。
    pub fn kv_disk_root(&self) -> Option<&std::path::Path> {
        self.kv.as_ref().map(|d| d.root())
    }

    /// KV 盘层内容路径。
    pub fn kv_disk_path_of(&self, key: ChainHash) -> Option<&std::path::Path> {
        self.kv.as_ref().and_then(|d| d.path_of(key))
    }

    /// KV 盘层驻留条数。
    pub fn kv_disk_resident_count(&self) -> usize {
        self.kv.as_ref().map_or(0, |d| d.resident_count())
    }

    /// KV 盘层驻留键。
    pub fn kv_disk_resident_keys(&self) -> Vec<ChainHash> {
        self.kv
            .as_ref()
            .map(|d| d.resident_keys())
            .unwrap_or_default()
    }

    /// KV 溢写计划。
    pub fn kv_disk_plan_spill(&self, key: ChainHash) -> StoreResult<SpillPlanOf<ChainHash>> {
        self.kv
            .as_ref()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .plan_spill(key)
    }

    /// KV 溢写记账。
    pub fn kv_disk_commit_spill(&mut self, plan: &SpillPlanOf<ChainHash>) -> StoreResult<()> {
        self.kv
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .commit_spill(plan)
    }

    /// KV 溢写记账（按 key；engine 只报写定事实）。
    pub fn kv_disk_commit_spill_key(&mut self, key: ChainHash) -> StoreResult<()> {
        self.kv
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .commit_spill_key(key)
    }

    /// KV 回填计划。
    pub fn kv_disk_plan_fill(&self, key: ChainHash) -> StoreResult<FillPlanOf<ChainHash>> {
        self.kv
            .as_ref()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .plan_fill(key)
    }

    /// KV 回填记账。
    pub fn kv_disk_commit_fill(&mut self, key: ChainHash) -> StoreResult<()> {
        self.kv
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .commit_fill(key)
    }

    /// KV 盘逐出计划。
    pub fn kv_disk_plan_evict(
        &self,
        need_bytes: usize,
        protect: &[ChainHash],
    ) -> DiskEvictPlanOf<ChainHash> {
        self.kv
            .as_ref()
            .map(|d| d.plan_evict(need_bytes, protect))
            .unwrap_or_default()
    }

    /// KV 盘逐出记账。
    pub fn kv_disk_commit_evict(&mut self, keys: &[ChainHash]) -> usize {
        self.kv.as_mut().map_or(0, |d| d.commit_evict(keys))
    }

    /// KV 盘触达。
    pub fn kv_disk_touch(&mut self, key: ChainHash) -> StoreResult<()> {
        self.kv
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("KV 盘层未接线".into()))?
            .touch(key)
    }

    /// 快照盘层是否有该内容。
    pub fn snap_disk_contains(&self, key: SnapKey) -> bool {
        self.snap.as_ref().is_some_and(|d| d.contains(key))
    }

    /// 快照盘层预算字节。
    pub fn snap_disk_budget_bytes(&self) -> usize {
        self.snap.as_ref().map_or(0, |d| d.budget_bytes())
    }

    /// 快照盘层根目录。
    pub fn snap_disk_root(&self) -> Option<&std::path::Path> {
        self.snap.as_ref().map(|d| d.root())
    }

    /// 快照盘层内容路径。
    pub fn snap_disk_path_of(&self, key: SnapKey) -> Option<&std::path::Path> {
        self.snap.as_ref().and_then(|d| d.path_of(key))
    }

    /// 快照盘层驻留条数。
    pub fn snap_disk_resident_count(&self) -> usize {
        self.snap.as_ref().map_or(0, |d| d.resident_count())
    }

    /// 快照盘层驻留键。
    pub fn snap_disk_resident_keys(&self) -> Vec<SnapKey> {
        self.snap
            .as_ref()
            .map(|d| d.resident_keys())
            .unwrap_or_default()
    }

    /// 快照盘读计划。
    pub fn snap_disk_plan_fill(&self, key: SnapKey) -> StoreResult<FillPlanOf<SnapKey>> {
        self.snap
            .as_ref()
            .ok_or_else(|| StoreError::Invariant("状态快照域盘层未接线".into()))?
            .plan_fill(key)
    }

    /// 快照溢写记账。
    pub fn snap_disk_commit_spill(&mut self, plan: &SpillPlanOf<SnapKey>) -> StoreResult<()> {
        self.snap
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("状态快照域盘层未接线".into()))?
            .commit_spill(plan)
    }

    /// 快照溢写记账（按 key）。
    pub fn snap_disk_commit_spill_key(&mut self, key: SnapKey) -> StoreResult<()> {
        self.snap
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("状态快照域盘层未接线".into()))?
            .commit_spill_key(key)
    }

    /// 快照盘读记账。
    pub fn snap_disk_commit_fill(&mut self, key: SnapKey) -> StoreResult<()> {
        self.snap
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("状态快照域盘层未接线".into()))?
            .commit_fill(key)
    }

    /// 快照盘逐出计划。
    pub fn snap_disk_plan_evict(
        &self,
        need_bytes: usize,
        protect: &[SnapKey],
    ) -> DiskEvictPlanOf<SnapKey> {
        self.snap
            .as_ref()
            .map(|d| d.plan_evict(need_bytes, protect))
            .unwrap_or_default()
    }

    /// 快照盘触达。
    pub fn snap_disk_touch(&mut self, key: SnapKey) -> StoreResult<()> {
        self.snap
            .as_mut()
            .ok_or_else(|| StoreError::Invariant("状态快照域盘层未接线".into()))?
            .touch(key)
    }

    /// 快照盘活路径。
    pub fn snap_disk_live_paths(&self) -> std::collections::HashSet<std::path::PathBuf> {
        let mut out = std::collections::HashSet::new();
        if let Some(d) = self.snap.as_ref() {
            for k in d.resident_keys() {
                if let Some(p) = d.path_of(k) {
                    out.insert(p.to_path_buf());
                }
            }
        }
        out
    }

    /// 快照盘账上实占字节。
    pub fn snap_disk_used_bytes(&self) -> usize {
        self.snap.as_ref().map(|d| d.used_bytes()).unwrap_or(0)
    }

    /// KV 盘是否接线。
    pub fn disk_enabled(&self) -> bool {
        self.kv.as_ref().is_some_and(|d| !d.is_disabled())
    }

    /// KV 盘活路径。
    pub fn disk_live_paths(&self) -> std::collections::HashSet<std::path::PathBuf> {
        let mut out = std::collections::HashSet::new();
        if let Some(d) = self.kv.as_ref() {
            for k in d.resident_keys() {
                if let Some(p) = d.path_of(k) {
                    out.insert(p.to_path_buf());
                }
            }
        }
        out
    }

    /// KV 盘账上实占字节。
    pub fn disk_used_bytes(&self) -> usize {
        self.kv.as_ref().map(|d| d.used_bytes()).unwrap_or(0)
    }

    /// 接线两个账域盘层（共享总预算；目录已由调用方算好）。
    pub(crate) fn attach(
        &mut self,
        total_bytes: usize,
        kv_root: std::path::PathBuf,
        snap_root: std::path::PathBuf,
        kv_block_bytes: usize,
        snap_block_bytes: usize,
    ) -> StoreResult<DiskAttach> {
        if total_bytes == 0 {
            return Err(StoreError::Budget(
                "磁盘层配置为 0(先给 [store] disk_pool_size)".into(),
            ));
        }
        let shared = SharedTierBudget::new(total_bytes);
        let kv =
            DiskTier::<ChainHash>::new_shared(kv_root.clone(), kv_block_bytes, shared.clone())?;
        let snap =
            DiskTier::<SnapKey>::new_shared(snap_root.clone(), snap_block_bytes.max(1), shared)?;
        let attach = DiskAttach {
            kv_root,
            snap_root,
            kv_slots: kv.free_slots()?,
            snap_slots: if snap_block_bytes > 0 {
                snap.free_slots()?
            } else {
                0
            },
        };
        self.kv = Some(kv);
        self.snap = Some(snap);
        Ok(attach)
    }

    /// 启动扫描回填（按预算裁）。
    pub(crate) fn adopt(
        &mut self,
        kv: Vec<(ChainHash, std::path::PathBuf, usize)>,
        snap: Vec<(SnapKey, std::path::PathBuf, usize)>,
    ) -> (AdoptReport, AdoptReport) {
        let a = match self.kv.as_mut() {
            Some(d) => d.adopt(kv),
            None => AdoptReport::default(),
        };
        let b = match self.snap.as_mut() {
            Some(d) => d.adopt(snap),
            None => AdoptReport::default(),
        };
        (a, b)
    }

    /// boot 回填（不按预算裁，配额交给索引重建后的 reconcile）。
    pub(crate) fn adopt_boot(
        &mut self,
        kv: Vec<(ChainHash, std::path::PathBuf, usize)>,
        snap: Vec<(SnapKey, std::path::PathBuf, usize)>,
    ) -> (AdoptReport, AdoptReport) {
        let a = match self.kv.as_mut() {
            Some(d) => d.adopt_with(kv, false),
            None => AdoptReport::default(),
        };
        let b = match self.snap.as_mut() {
            Some(d) => d.adopt_with(snap, false),
            None => AdoptReport::default(),
        };
        (a, b)
    }

    /// 盘上快照条目（键 + 块字节）—— boot 重建状态账用。
    pub(crate) fn snap_resident_keys(&self) -> Vec<(SnapKey, usize)> {
        match self.snap.as_ref() {
            Some(d) => {
                let bytes = d.block_bytes();
                d.resident_keys().into_iter().map(|k| (k, bytes)).collect()
            }
            None => Vec::new(),
        }
    }
}
