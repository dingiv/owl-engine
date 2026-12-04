use super::super::*;

impl Store {
    /// 宿主树账对账（幽灵 Host/Disk 条目清理）。
    pub fn reconcile_host_presence(&mut self) -> crate::StoreResult<usize> {
        self.rel.reconcile_host_presence()
    }

    /// 设备空闲槽。
    pub fn slots_free(&self) -> usize {
        self.rel.slots_free()
    }

    /// 设备总槽。
    pub fn slots_total(&self) -> usize {
        self.rel.slots_total()
    }

    /// 单槽字节（KV 设备/宿主块几何）。
    pub fn slot_bytes(&self) -> usize {
        self.rel.slot_bytes()
    }

    /// KV 腿报告。
    pub fn leg_stats(&self) -> crate::leg::LegStats {
        self.rel.leg_stats()
    }

    /// 链上全部块身份。
    pub fn chain_blocks(&self, tail: crate::ChainHash) -> Vec<crate::ChainHash> {
        self.rel.chain_blocks(tail)
    }

    /// 链尾最后 `max_blocks` 个设备块（Host 尾段票）。
    pub fn tail_device_blocks(
        &self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> Vec<crate::ChainHash> {
        self.rel.tail_device_blocks(tail, max_blocks)
    }
    /// 复用面裁剪（与准入/保洁同源）。
    pub fn reuse_face(
        &self,
        hit: &crate::ChainHit,
        recall: &crate::RecallHit,
        prompt_len: usize,
        page: usize,
    ) -> (usize, usize) {
        self.rel.reuse_face(hit, recall, prompt_len, page)
    }

    /// 共享账本单元。
    pub fn ledger_cell(&self) -> crate::tier::SharedLedger {
        self.rel.ledger_cell()
    }

    /// 世界大小（TP）。
    pub fn world(&self) -> usize {
        self.rel.world()
    }

    /// 宿主让位块数。
    pub fn host_relief_blocks(&self) -> u64 {
        self.rel.host_relief_blocks()
    }
    /// 容量计划（读）。
    pub fn plan_need(
        &self,
        need: crate::hooks::Need,
        protect: &crate::Protected,
    ) -> crate::StoreResult<crate::hooks::Verdict> {
        self.rel.plan_need(need, protect)
    }

    /// 宿主层是否开启。
    pub fn host_enabled(&self) -> bool {
        self.rel.host_enabled()
    }

    /// 活跃 turn 数。
    pub fn in_flight_turns(&self) -> usize {
        self.rel.in_flight_turns()
    }

    /// 链尾深度。
    pub fn depth_of(&self, chain: crate::ChainHash) -> usize {
        self.rel.depth_of(chain)
    }

    /// 链所属会话。
    pub fn session_of(&self, chain: crate::ChainHash) -> u64 {
        self.rel.session_of(chain)
    }

    /// 块载体。
    pub fn carrier_of(&self, chain: crate::ChainHash) -> crate::StoreResult<crate::Carrier> {
        self.rel.carrier_of(chain)
    }

    /// 挂接 peer 池布局。
    pub fn attach_pool_peer(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.rel.attach_pool_peer(layout)
    }

    /// 设驱逐策略。
    pub fn set_evict_policy(&mut self, p: Box<dyn crate::policy::EvictPolicy>) {
        self.rel.set_evict_policy(p)
    }

    /// 整枝塌缩开关。
    pub fn set_bulk_drop_when_tier_full(&mut self, on: bool) {
        self.rel.set_bulk_drop_when_tier_full(on)
    }
    /// 挂接选择层索引。
    pub fn attach_index(
        &mut self,
        dim: usize,
        layers: usize,
        kv_heads: usize,
    ) -> crate::StoreResult<()> {
        self.rel.attach_index(dim, layers, kv_heads)
    }

    /// 挂接内存计划。
    pub fn attach_memory_plan(&mut self, plan: crate::MemoryPlan) -> crate::StoreResult<()> {
        self.rel.attach_memory_plan(plan)
    }
    /// 预约临时额度。
    pub fn reserve_temp(
        &mut self,
        turn: u64,
        slots: usize,
        bytes: usize,
    ) -> crate::StoreResult<crate::Grant> {
        self.rel.reserve_temp(turn, slots, bytes)
    }

    /// 消费票额度。
    pub fn consume_capacity(
        &mut self,
        id: crate::ReservationId,
        slots: usize,
        bytes: usize,
    ) -> crate::StoreResult<()> {
        self.rel.consume_capacity(id, slots, bytes)
    }

    /// 无 tag 前缀匹配。
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.rel.match_prefix(tokens)
    }

    /// 借 GDN 行。
    pub fn borrow_row(&mut self, owner: crate::Owner) -> crate::StoreResult<usize> {
        self.rel.borrow_row(owner)
    }

    /// 宿主是否有该 KV。
    pub fn host_contains(&self, key: crate::ChainHash) -> bool {
        self.rel.host_contains(key)
    }

    /// 宿主只读内容。
    pub fn host_block(&self, key: crate::ChainHash) -> Option<&crate::HostBlock> {
        self.rel.host_block(key)
    }

    /// 内存计划。
    pub fn memory_plan(&self) -> Option<&crate::MemoryPlan> {
        self.rel.memory_plan()
    }

    /// 链尾身份。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<crate::ChainHash> {
        self.rel.tail_hash(tokens, full_blocks)
    }

    /// 驱逐策略名。
    pub fn evict_policy_name(&self) -> &'static str {
        self.rel.evict_policy_name()
    }

    /// 前缀树条目数。
    pub fn tree_len(&self) -> usize {
        self.rel.tree_len()
    }

    /// 前缀树容量。
    pub fn tree_cap(&self) -> usize {
        self.rel.tree_cap()
    }

    /// 宿主可用字节。
    pub fn host_available_bytes(&self) -> crate::StoreResult<usize> {
        self.rel.host_available_bytes()
    }

    /// 批量回填的宿主预占（整批链保护；见 `Rel::host_stage_reserve`）。
    pub fn host_stage_reserve(
        &mut self,
        slots: usize,
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<usize> {
        self.rel.host_stage_reserve(slots, protect)
    }

    /// 宿主空闲槽。
    pub fn host_free_slots(&self) -> crate::StoreResult<usize> {
        self.rel.host_free_slots()
    }

    /// **宿主满时优先溢写到磁盘的块**（engine 执行 host→disk，不在此丢内容）。
    pub fn host_spill_candidates(
        &self,
        protect: &[crate::ChainHash],
        limit: usize,
    ) -> Vec<crate::ChainHash> {
        self.rel.host_spill_candidates(protect, limit)
    }

    /// 宿主总槽。
    pub fn host_total_slots(&self) -> usize {
        self.rel.host_total_slots()
    }
    /// KV checkpoint 计划。
    pub fn plan_checkpoint_kv(
        &self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
        quota_bytes: usize,
    ) -> crate::StoreResult<Option<crate::KvCheckpointPlan>> {
        self.rel.plan_checkpoint_kv(tokens, tags, quota_bytes)
    }

    /// 槽引用数。
    pub fn slot_refs(&self, slot: u32) -> u32 {
        self.rel.slot_refs(slot)
    }

    /// 选择层索引。
    pub fn index(&self) -> Option<&crate::select::MeanKIndex> {
        self.rel.index()
    }

    /// KV 统计。
    pub fn kv_stats(&self) -> crate::kv::KvStats {
        self.rel.kv_stats()
    }

    /// 选择层索引字节。
    pub fn index_bytes(&self) -> usize {
        self.rel.index_bytes()
    }

    /// 可丢弃的尾部跨度。
    pub fn droppable_tail_span(&self, tail: crate::ChainHash) -> usize {
        self.rel.droppable_tail_span(tail)
    }
    /// 带 tag 的链尾身份。
    pub fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Option<crate::ChainHash> {
        self.rel.tail_hash_tagged(tokens, full_blocks, tags)
    }

    /// 准入 Grant 报告。
    pub fn report(&self) -> crate::StoreResult<crate::StoreReport> {
        self.rel.report()
    }

    /// 已预留槽。
    pub fn reserved_slots(&self) -> usize {
        self.rel.reserved_slots()
    }

    /// 记录召回。
    pub fn note_recall(&self, selected: &[crate::ChainHash]) -> crate::StoreResult<()> {
        self.rel.note_recall(selected)
    }

    /// 中止 KV 下沉。
    pub fn abort_offload(&mut self, blocks: &[(crate::ChainHash, u32)]) -> crate::StoreResult<()> {
        self.rel.abort_offload(blocks)
    }
    /// 从链尾裁块。
    pub fn prune_branch(
        &mut self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.rel.prune_branch(tail, max_blocks)
    }

    /// **整会话分支塌缩**（T4；同名链所有叶 → 分叉点 → 共享前缀）。
    pub fn prune_session(&mut self, session: u64, max_blocks: usize) -> crate::StoreResult<usize> {
        self.rel.prune_session(session, max_blocks)
    }

    /// **保留锚点前缀的整会话分支塌缩**（T4；`keep_blocks` = 快照锚点块深）。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.rel
            .prune_session_to_depth(session, keep_blocks, max_blocks)
    }

    /// 带 tag 前缀匹配。
    pub fn match_prefix_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.rel.match_prefix_tagged(tokens, tags)
    }

    /// 提交 KV 下沉。
    pub fn commit_offload(
        &mut self,
        blocks: &[(crate::ChainHash, u32)],
        table: crate::SlotTable,
    ) -> crate::StoreResult<usize> {
        self.rel.commit_offload(blocks, table)
    }

    /// 规划回灌。
    pub fn plan_onload(
        &mut self,
        chains: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::InPlan> {
        self.rel.plan_onload(chains)
    }

    /// 中止回灌。
    pub fn abort_onload(
        &mut self,
        chains: &[crate::ChainHash],
        slots: &[u32],
    ) -> crate::StoreResult<()> {
        self.rel.abort_onload(chains, slots)
    }

    /// 提交回灌。
    pub fn commit_onload(
        &mut self,
        chains: &[crate::ChainHash],
        slots: &[u32],
        table: crate::SlotTable,
    ) -> crate::StoreResult<Vec<u32>> {
        self.rel.commit_onload(chains, slots, table)
    }

    /// 槽引用加一。
    pub fn incref(&mut self, slot: u32) -> crate::StoreResult<()> {
        self.rel.incref(slot)
    }

    /// 规划逐块下沉。
    pub fn plan_kv_offload_blocks(
        &mut self,
        chains: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::BlockOutPlan> {
        self.rel.plan_kv_offload_blocks(chains)
    }

    /// 规划 A 设备 ↔ B 宿主 swap（store 出片；engine 执行临时宿主 DMA）。
    pub fn plan_swap_kv(
        &self,
        out: &[crate::ChainHash],
        incoming: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::SwapKvPlan> {
        self.rel.plan_swap_kv(out, incoming)
    }

    /// 提交 swap（槽保持 1 引用，不在 offload/onload 两边拆账）。
    pub fn commit_swap_kv(
        &mut self,
        out: &[(crate::ChainHash, u32)],
        incoming: &[crate::ChainHash],
        out_host: crate::SlotTable,
        in_host: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.rel.commit_swap_kv(out, incoming, out_host, in_host)
    }

    /// 带请求保护面的逐块下沉计划（宿主让位不得 drop 请求自身前缀）。
    pub fn plan_kv_offload_blocks_scoped(
        &mut self,
        chains: &[crate::ChainHash],
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::BlockOutPlan> {
        self.rel.plan_kv_offload_blocks_scoped(chains, protect)
    }

    /// 取宿主内容。
    pub fn host_take(&mut self, key: crate::ChainHash) -> crate::StoreResult<crate::HostBlock> {
        self.rel.host_take(key)
    }

    /// 放回宿主内容。
    pub fn host_put(
        &mut self,
        key: crate::ChainHash,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.rel.host_put(key, buf)
    }

    /// 宿主落块。
    pub fn host_fill(
        &mut self,
        key: crate::ChainHash,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.rel.host_fill(key, buf)
    }

    /// 预约回灌 Grant。
    pub fn reserve_load(&mut self, turn: u64, blocks: usize) -> crate::StoreResult<crate::Grant> {
        self.rel.reserve_load(turn, blocks)
    }

    /// 规划读块。
    pub fn plan_read_blocks(
        &mut self,
        chains: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::ReadPlan> {
        self.rel.plan_read_blocks(chains)
    }

    /// 回收读计划。
    pub fn recycle_read_plan(&mut self, table: crate::SlotTable) {
        self.rel.recycle_read_plan(table)
    }

    /// 链级下沉。
    pub fn plan_kv_offload(
        &mut self,
        tail: crate::ChainHash,
    ) -> crate::StoreResult<crate::OutPlan> {
        self.rel.plan_kv_offload(tail)
    }

    /// **登记一个活跃 turn**（测试旧路径；生产走 `commit_admission`）。
    ///
    /// 只接受 turn/地板/弹性余量三个语义值，不把 `Admission` 内部账
    /// 暴露给 engine。
    pub fn register_active_turn(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        elastic_bytes: usize,
    ) -> crate::StoreResult<()> {
        self.rel
            .register_active_turn(turn, floor_bytes, elastic_bytes)
    }

    /// 预约 GDN 行。
    pub fn reserve_row(&mut self, turn: u64) -> crate::StoreResult<crate::Grant> {
        self.rel.reserve_row(turn)
    }

    /// 增量链登记。
    pub fn register_chain_inc_tagged(
        &mut self,
        parent0: crate::ChainHash,
        blocks: &[(&[u32], u32)],
        tags: &[crate::BlockTag],
    ) -> crate::StoreResult<crate::CacheUpdate> {
        self.rel.register_chain_inc_tagged(parent0, blocks, tags)
    }

    /// 设置链 owner。
    pub fn set_chain_owner(&mut self, session: u64, chains: &[crate::ChainHash]) {
        self.rel.set_chain_owner(session, chains)
    }

    /// 选择层 flat 索引登记。
    pub fn index_register_flat(
        &mut self,
        block: crate::ChainHash,
        flat: Vec<u16>,
    ) -> crate::StoreResult<()> {
        self.rel.index_register_flat(block, flat)
    }

    /// 选择层索引登记。
    pub fn index_register(
        &mut self,
        block: crate::ChainHash,
        entries: Vec<crate::select::MeanKEntry>,
    ) -> crate::StoreResult<()> {
        self.rel.index_register(block, entries)
    }

    /// 槽引用减一。
    pub fn decref(&mut self, slot: u32) -> crate::StoreResult<()> {
        self.rel.decref(slot)
    }

    /// 收口孤儿 turn。
    pub fn finish_orphan_turns(
        &mut self,
        live: &[u64],
    ) -> crate::StoreResult<Vec<(u64, crate::TurnRelease)>> {
        self.rel.finish_orphan_turns(live)
    }

    /// 丢弃链身份。
    pub fn drop_chain(&mut self, chain: crate::ChainHash) -> crate::StoreResult<bool> {
        self.rel.drop_chain(chain)
    }
}
