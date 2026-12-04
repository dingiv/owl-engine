use super::super::*;

impl Store {
    /// 块/快照所在层。
    pub fn state_locate(&self, key: crate::SnapKey) -> Option<crate::Tier> {
        self.rel.state_locate(key)
    }

    /// 快照总字节。
    pub fn snap_bytes(&self) -> usize {
        self.rel.snap_bytes()
    }

    /// 状态腿统计。
    pub fn state_stats(&self) -> crate::state::StateStats {
        self.rel.state_stats()
    }

    /// 宿主快照空闲槽。
    pub fn snap_host_free_slots(&self) -> usize {
        self.rel.snap_host_free_slots()
    }

    /// 宿主快照预算。
    pub fn snap_host_budget(&self) -> usize {
        self.rel.snap_host_budget()
    }

    /// 宿主快照总槽。
    pub fn snap_host_total_slots(&self) -> usize {
        self.rel.snap_host_total_slots()
    }

    /// 快照单文件字节。
    pub fn snap_file_bytes(&self) -> usize {
        self.rel.snap_file_bytes()
    }

    /// 快照耐久性。
    pub fn snap_durability(&self, key: crate::SnapKey) -> Option<crate::SnapDurability> {
        self.rel.snap_durability(key)
    }

    /// 挂接快照布局。
    pub fn attach_snap_layout(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.rel.attach_snap_layout(layout)
    }
    /// 挂接 peer 快照布局。
    pub fn attach_snap_layout_peer(
        &mut self,
        layout: crate::PoolLayout,
    ) -> crate::StoreResult<u64> {
        self.rel.attach_snap_layout_peer(layout)
    }

    /// 快照淘汰候选。
    pub fn snap_evict_candidates(&self, protect: &[crate::SnapKey]) -> Vec<crate::EvictCandidate> {
        self.rel.snap_evict_candidates(protect)
    }
    /// 快照准入。
    pub fn admit_snap(
        &self,
        session: u64,
        key: crate::SnapKey,
        durability: crate::SnapDurability,
        policy: crate::state::SnapAdmitPolicy,
        protect: &[crate::SnapKey],
    ) -> crate::SnapAdmit {
        self.rel
            .admit_snap(session, key, durability, policy, protect)
    }

    /// 宿主快照是否存在。
    pub fn snap_host_contains(&self, key: crate::SnapKey) -> bool {
        self.rel.snap_host_contains(key)
    }

    /// 快照会话归属。
    pub fn snap_session_info(&self, key: crate::SnapKey) -> Option<(u64, usize)> {
        self.rel.snap_session_info(key)
    }

    /// 快照淘汰顺序。
    pub fn snap_victim_order(&self, protect: &[crate::SnapKey]) -> Vec<crate::SnapKey> {
        self.rel.snap_victim_order(protect)
    }

    /// 宿主快照空闲 buffer。
    pub fn snap_host_free_buffers(&self) -> usize {
        self.rel.snap_host_free_buffers()
    }

    /// GDN 行字节。
    pub fn row_bytes(&self) -> usize {
        self.rel.row_bytes()
    }

    /// **无状态模型**（纯 attention）：前缀复用边界不需要 GDN 快照。
    pub fn state_free(&self) -> bool {
        self.rel.state_free()
    }

    /// 宿主快照已用字节。
    pub fn snap_host_used(&self) -> usize {
        self.rel.snap_host_used()
    }

    /// 会话持久快照边界。
    pub fn session_persistent_snap_at(&self, session: u64) -> Option<(usize, crate::SnapKey)> {
        self.rel.session_persistent_snap_at(session)
    }

    /// 快照淘汰预览。
    pub fn snap_evict_preview(&self, limit: usize) -> Vec<crate::SnapEvictPreview> {
        self.rel.snap_evict_preview(limit)
    }

    /// GDN 行 owner。
    pub fn row_owner(&self, row: usize) -> Option<crate::Owner> {
        self.rel.row_owner(row)
    }

    /// 宿主快照已逐字节。
    pub fn snap_host_evicted_bytes(&self) -> u64 {
        self.rel.snap_host_evicted_bytes()
    }

    /// 宿主快照 hint 失败数。
    pub fn snap_host_hint_failures(&self) -> usize {
        self.rel.snap_host_hint_failures()
    }

    /// 重键快照。
    pub fn rekey_snap(&mut self, old: crate::SnapKey, new: crate::SnapKey) -> bool {
        self.rel.rekey_snap(old, new)
    }

    /// 重分类快照。
    pub fn reclassify_snap(&mut self, key: crate::SnapKey, role: crate::SnapRole) -> bool {
        self.rel.reclassify_snap(key, role)
    }

    /// 触达快照。
    pub fn touch_snap(&mut self, key: crate::SnapKey) {
        self.rel.touch_snap(key)
    }

    /// 取快照宿主内容。
    pub fn snap_host_take(&mut self, key: crate::SnapKey) -> crate::StoreResult<crate::HostBlock> {
        self.rel.snap_host_take(key)
    }
    /// 快照入账。
    pub fn register_snap_account(
        &mut self,
        key: crate::SnapKey,
        bytes: usize,
        tier: crate::Tier,
        durability: crate::SnapDurability,
    ) {
        self.rel.register_snap_account(key, bytes, tier, durability)
    }

    /// 预热宿主快照。
    pub fn prewarm_snap_host(&mut self, target: usize) -> crate::StoreResult<usize> {
        self.rel.prewarm_snap_host(target)
    }
    /// 规划快照下沉。
    pub fn plan_snap_offload(
        &mut self,
        key: crate::SnapKey,
        slot: u32,
    ) -> crate::StoreResult<(Vec<Vec<owl_iface::contract::SwapPiece>>, crate::SlotTable)> {
        self.rel.plan_snap_offload(key, slot)
    }

    /// 中止快照下沉。
    pub fn abort_snap_offload(&mut self, key: crate::SnapKey) {
        self.rel.abort_snap_offload(key)
    }
    /// 规划快照回灌。
    pub fn plan_snap_onload(
        &mut self,
        key: crate::SnapKey,
        slot: u32,
    ) -> crate::StoreResult<(Vec<Vec<owl_iface::contract::SwapPiece>>, crate::SlotTable)> {
        self.rel.plan_snap_onload(key, slot)
    }

    /// 中止快照回灌。
    pub fn abort_snap_onload(&mut self, key: crate::SnapKey) {
        self.rel.abort_snap_onload(key)
    }
    /// 提交快照回灌。
    pub fn commit_snap_onload(
        &mut self,
        key: crate::SnapKey,
        table: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.rel.commit_snap_onload(key, table)
    }

    /// 放回快照宿主内容。
    pub fn snap_host_put(
        &mut self,
        key: crate::SnapKey,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.rel.snap_host_put(key, buf)
    }

    /// 设置快照层。
    pub fn set_snap_tier(
        &mut self,
        key: crate::SnapKey,
        tier: crate::Tier,
    ) -> crate::StoreResult<()> {
        self.rel.set_snap_tier(key, tier)
    }

    /// 丢快照资产。
    pub fn drop_snap_asset(
        &mut self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapAssetDrop> {
        self.rel.drop_snap_asset(key)
    }

    /// 快照捕获入账。
    pub fn register_snap_captured(
        &mut self,
        key: crate::SnapKey,
        bytes: usize,
        durability: crate::SnapDurability,
        session: u64,
        depth: usize,
        role: crate::SnapRole,
    ) -> crate::StoreResult<(usize, Option<std::path::PathBuf>)> {
        self.rel
            .register_snap_captured(key, bytes, durability, session, depth, role)
    }

    /// 提交快照下沉。
    pub fn commit_snap_offload(
        &mut self,
        key: crate::SnapKey,
        table: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.rel.commit_snap_offload(key, table)
    }
}
