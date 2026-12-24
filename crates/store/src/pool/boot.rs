//! pool 装配入口：`StoreCore::open` + `Store` 的装配/账本门面接口。

use crate::pool::*;

#[allow(dead_code)]
impl StoreCore {
    /// 装配(唯一入口:预算分解失败 = **拒绝启动**,A5.1)。
    ///
    /// `kv_cfg` = KV 块账房几何(含宿主层预算) —— 每 token KV 字节由它推
    /// (`block_bytes / block_tokens`),与 `inputs.kv_bytes_per_token`
    /// **交叉校验**(同一件事只有一个入口;矛盾 = 装配错,响亮拒)。
    pub fn open(
        inputs: BudgetInputs,
        policy: AdmissionPolicy,
        kv_cfg: KvBlockConfig,
        ledger: crate::tier::SharedLedger,
    ) -> StoreResult<Self> {
        Self::open_world(inputs, policy, kv_cfg, ledger, 1)
    }

    /// **TP 档装配**(`world = 2`):KV 块账房与状态快照域的宿主槽都按 `world` 个平面开
    /// (`ram_pool_size` 语义不变 = **两 rank 合计**;单链字节 = `world ×` 单页)。
    ///
    /// 搬运面契约:engine 对每个 rank 各发一条 `swap`(片偏移用
    /// [`crate::pieces_on_plane`]),槽台在两条命令之间**原箱传递** ⇒ 一次
    /// 借台/一次落账(预算与账目仍是一条链一份)。
    pub(crate) fn open_world(
        inputs: BudgetInputs,
        policy: AdmissionPolicy,
        kv_cfg: KvBlockConfig,
        ledger: crate::tier::SharedLedger,
        world: usize,
    ) -> StoreResult<Self> {
        if world == 0 {
            return Err(StoreError::Invariant(
                "StoreCore::open_world: world = 0".into(),
            ));
        }
        if kv_cfg.block_bytes == 0 || kv_cfg.block_tokens == 0 || kv_cfg.slots == 0 {
            return Err(StoreError::Budget(format!(
                "KV 块账房几何非法:slots={} block_tokens={} block_bytes={}",
                kv_cfg.slots, kv_cfg.block_tokens, kv_cfg.block_bytes
            )));
        }
        let per_token = kv_cfg.block_bytes / kv_cfg.block_tokens;
        if per_token != inputs.kv_bytes_per_token {
            return Err(StoreError::Budget(format!(
                "每 token KV 字节不一致:块账房几何算得 {per_token} ≠ 预算入参 {}(装配参数矛盾)",
                inputs.kv_bytes_per_token
            )));
        }
        if kv_cfg.block_tokens != inputs.page_tokens {
            return Err(StoreError::Budget(format!(
                "页宽不一致:块账房几何 block_tokens={} ≠ 预算入参 page_tokens={}\
                 (地板按页口径算、链增长也按页 —— 两把尺必须同一把)",
                kv_cfg.block_tokens, inputs.page_tokens
            )));
        }
        // host 预算只有一个总量(`inputs.host_bytes` = 整个 store 的中层预算),账房拿其中
        // 一段 ⇒ 账房那份不许超过总量(超了就是两套规范,不许静默对不上)。
        if kv_cfg.host_bytes > inputs.host_bytes {
            return Err(StoreError::Budget(format!(
                "KV 块账房 host 预算 {} > store host 总量 {}(中层分片不许超总账)",
                kv_cfg.host_bytes, inputs.host_bytes
            )));
        }
        let budget = VramBudget::decompose(inputs, policy.gdn_slots)?;
        // **账本预算交叉校验**(2026-10-19):账本由 boot 先造(DeviceHandle 要拿着它
        // 包住装载/捕获期的分配),这里**必须**与预算分解算出的三层预算**逐字相符** ——
        // 不符 = 两处算式漂了(响亮拒,不是静默采信任何一方)。
        {
            let want = budget.tier_budget();
            let got = crate::tier::book_lock(&ledger)?.tiers().budget();
            if got != want {
                return Err(StoreError::Budget(format!(
                    "账本预算与分解不符:账本 {got:?} ≠ 分解 {want:?}(boot 的算式与 `BudgetInputs` 漂了)"
                )));
            }
        }
        let state = StateStore::new(policy.gdn_slots, inputs.gdn_row_bytes);
        // **宿主 = 一层一个总池**（2026-11-18 用户裁决）：KV 与快照共享
        // `inputs.host_bytes`，不再从 `kv_cfg.host_bytes` 里预切状态快照域分片。
        // 两个账域各自保留驻留表/键空间，但物理预算记在同一本 `SharedTierBudget`。
        let host_budget = crate::tier::shared_budget::SharedTierBudget::new(inputs.host_bytes);
        Ok(Self {
            snap_plan: crate::gdn::plan::SnapPlanCfg::default(),
            kv_blocks: KvBlockStore::open_planes_shared(kv_cfg, world, host_budget.clone())?,
            index: None,
            snapshot: SnapshotStore::new(state, HostTier::new_shared(1, host_budget)?),
            disk: DiskStore::new(),
            ledger,
            gate: AdmissionStore::new(policy, budget),
            world,
            plan: None,
        })
    }

    /// **注入 boot 显存计划**(V0/V1):投影必须与 `StoreCore::open` 的预算入参逐字一致,
    /// 否则就是“plan 一套、准入另一套” —— 响亮拒,不静默采信任何一方。
    pub fn attach_memory_plan(&mut self, plan: MemoryPlan) -> StoreResult<()> {
        let projected = plan.to_budget_inputs()?;
        let opened = self.gate.budget.inputs();
        if projected != opened {
            return Err(StoreError::Invariant(format!(
                "MemoryPlan 投影与 StoreCore 预算入参不符:plan={projected:?} core={opened:?}"
            )));
        }
        self.plan = Some(plan);
        Ok(())
    }

    /// 本 store 的 boot 显存计划(未注入 = None)。
    pub fn memory_plan(&self) -> Option<&MemoryPlan> {
        self.plan.as_ref()
    }

    /// 宿主账房平面数(= TP world;1 = 单卡)。
    pub(crate) fn world(&self) -> usize {
        self.world
    }
}

impl Store {
    /// TP world（1 = 单卡；2 = 双 rank 镜像）。
    pub(crate) fn world(&self) -> usize {
        self.core.world()
    }

    /// 分页池是否启用（legacy 无块表 = false）。
    pub(crate) fn paged(&self) -> bool {
        self.paged
    }

    /// TP peer 平面布局（boot 一次）。
    pub fn attach_pool_peer(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.core.kv_blocks.attach_pool_peer(layout)
    }

    /// 驱逐策略 + 整枝塌缩（boot 一次；配置事实 → store 内建策略对象）。
    pub fn configure_eviction(
        &mut self,
        policy: owl_shared::config::EvictPolicyCfg,
        bulk_drop_when_tier_full: bool,
    ) {
        let kind = match policy {
            owl_shared::config::EvictPolicyCfg::Lru => crate::EvictPolicyKind::Lru,
            owl_shared::config::EvictPolicyCfg::Lrfu { lambda } => {
                crate::EvictPolicyKind::Lrfu(lambda as f64)
            }
        };
        self.core.gate.set_evict_policy(kind.build());
        self.core
            .gate
            .set_bulk_drop_when_tier_full(bulk_drop_when_tier_full);
    }

    /// 当前驱逐策略名（诊断/日志面）。
    pub fn eviction_policy_name(&self) -> &'static str {
        self.core.gate.evict_policy_name()
    }

    /// 选择层索引几何挂接（boot 一次）。
    pub fn attach_index(
        &mut self,
        dim: usize,
        layers: usize,
        kv_heads: usize,
    ) -> crate::StoreResult<()> {
        self.core.attach_index(dim, layers, kv_heads)
    }

    /// 选择层索引单块字节（未开 = None）。
    pub fn index_block_bytes(&self) -> Option<usize> {
        self.core.index.as_ref().map(|i| i.block_bytes())
    }

    /// 状态快照域设备布局（boot 一次）。
    pub fn attach_snap_layout(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout(layout)
    }

    /// 状态快照域设备布局（Layer Split 两段）。
    pub fn attach_snap_layout_staged(
        &mut self,
        layout: crate::PoolLayout,
        peer_slot_bytes: usize,
    ) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout_staged(layout, peer_slot_bytes)
    }

    /// TP peer 快照布局（boot 一次）。
    pub fn attach_snap_layout_peer(
        &mut self,
        layout: crate::PoolLayout,
    ) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout_peer(layout)
    }

    /// 快照两段字节（单段 = None）。
    pub fn snap_stage_bytes(&self) -> Option<(usize, usize)> {
        self.core.snapshot.stage_bytes()
    }

    /// 单条快照字节数。
    pub fn snap_bytes(&self) -> usize {
        self.core.snapshot.snap_bytes()
    }

    /// 状态快照域宿主层预算字节。
    pub fn snap_host_budget_bytes(&self) -> usize {
        self.core.snapshot.host.budget_bytes()
    }

    /// 快照密度/锚点规划配置（boot 一次）。
    pub fn set_snap_plan_cfg(&mut self, cfg: crate::SnapPlanCfg) {
        self.core.set_snap_plan_cfg(cfg);
    }

    /// 配置快照规划（公开入口：engine 只报 `[store.gdn]` 事实）。
    #[allow(clippy::too_many_arguments)]
    pub fn configure_snap_plan(
        &mut self,
        density_pages: usize,
        device_slots: usize,
        tail_keep: usize,
        session_cap: usize,
        session_device_cap: usize,
        pin_fork: bool,
    ) {
        self.set_snap_plan_cfg(crate::SnapPlanCfg {
            density_pages,
            device_slots,
            tail_keep,
            session_cap,
            session_device_cap,
            pin_fork,
        });
    }

    /// 接入磁盘层（返回两账域目录与容量）。
    pub fn attach_disk(
        &mut self,
        root: impl Into<std::path::PathBuf>,
    ) -> crate::StoreResult<crate::DiskAttach> {
        self.core.attach_disk(root)
    }

    /// boot 缩容计划（策略在 store；engine 只按名单删文件）。
    pub fn plan_boot_disk_trim(
        &self,
        indices: &[crate::ChainIndex],
        index_stamps: &[u64],
        kv: &[crate::DiskResident<crate::ChainHash>],
        snaps: &[crate::DiskResident<crate::SnapKey>],
    ) -> crate::StoreResult<crate::BootDiskTrimPlan> {
        self.core
            .plan_boot_disk_trim(indices, index_stamps, kv, snaps)
    }

    /// boot 回填盘上内容（KV + 快照）。
    pub fn adopt_disk_boot(
        &mut self,
        kv: Vec<(crate::ChainHash, std::path::PathBuf, usize)>,
        snap: Vec<(crate::SnapKey, std::path::PathBuf, usize)>,
    ) -> (crate::AdoptReport, crate::AdoptReport) {
        self.core.adopt_disk_boot(kv, snap)
    }

    /// 从盘上链索引重建内容树。
    pub fn adopt_disk_chains(
        &mut self,
        chains: &[crate::ChainIndex],
    ) -> crate::StoreResult<crate::AdoptChainsReport> {
        self.core.adopt_disk_chains(chains)
    }

    /// 快照层内容对账（Host 无内容 / Disk 无文件）。
    pub fn reconcile_snapshot_layers(
        &mut self,
        drop_unpaired: bool,
    ) -> crate::StoreResult<(usize, usize)> {
        let live = self.live_turn_snap_keys();
        self.core
            .reconcile_snapshot_layers_protected(drop_unpaired, &live)
    }

    /// 注入 boot 显存计划（与预算入参交叉校验）。
    pub fn attach_memory_plan(&mut self, plan: crate::MemoryPlan) -> crate::StoreResult<()> {
        self.core.attach_memory_plan(plan)
    }

    /// KV 盘层是否启用。
    pub(crate) fn disk_enabled(&self) -> bool {
        self.core.disk.disk_enabled()
    }

    /// 快照盘层是否启用。
    pub(crate) fn snap_disk_enabled(&self) -> bool {
        self.core.snap_disk_enabled()
    }

    /// KV 盘账实占字节。
    pub(crate) fn disk_used_bytes(&self) -> usize {
        self.core.disk.disk_used_bytes()
    }

    /// 快照盘账实占字节。
    pub(crate) fn snap_disk_used_bytes(&self) -> usize {
        self.core.disk.snap_disk_used_bytes()
    }

    /// 快照盘单条字节（未接线 = None）。
    pub(crate) fn snap_disk_block_bytes(&self) -> Option<usize> {
        self.core.snap_disk_block_bytes()
    }

    /// KV 盘单块字节（未接线 = None）。
    pub(crate) fn kv_disk_block_bytes(&self) -> Option<usize> {
        self.core.disk.kv_disk_block_bytes()
    }

    /// 树条目数。
    pub fn tree_len(&self) -> usize {
        self.core.kv_blocks.tree_len()
    }

    /// 树容量。
    pub fn tree_cap(&self) -> usize {
        self.core.kv_blocks.tree_cap()
    }

    /// 设备槽总数。
    pub(crate) fn slots_total(&self) -> usize {
        self.core.kv_blocks.slots_total()
    }

    /// 设备槽空闲数。
    pub(crate) fn slots_free(&self) -> usize {
        self.core.kv_blocks.slots_free()
    }

    /// KV 宿主层是否启用。
    pub(crate) fn kv_host_enabled(&self) -> bool {
        self.core.kv_blocks.host_enabled()
    }

    /// 容量计划（store 唯一产地；engine 只执行返回的票）。
    pub fn plan_need(
        &self,
        need: crate::Need,
        protect: &crate::Protected,
    ) -> crate::StoreResult<crate::Verdict> {
        self.core.plan_need(need, protect)
    }

    /// 某会话名下全部快照键（只读事实）。
    pub fn session_snap_keys(&self, session: u64) -> Vec<crate::SnapKey> {
        self.core.snapshot.state.session_snap_keys(session)
    }

    /// 某会话的持久快照锚点（状态账口径）。
    pub fn session_persistent_snap_at(&self, session: u64) -> Option<(usize, crate::SnapKey)> {
        self.core.session_persistent_snap_at(session)
    }

    /// 准入门控：会话守卫 / 槽位 / 退避（内存预算由 plan_admission 决定）。
    pub fn admission_gate_check(
        &self,
        session: u64,
        turn: u64,
        in_flight_turns: usize,
        n_slots: usize,
        now_ms: u64,
    ) -> AdmissionGateVerdict {
        self.core
            .gate
            .gate_decide(session, turn, in_flight_turns, n_slots, now_ms)
    }

    /// turn 真正起跑后登记会话守卫（幂等）。
    pub fn note_admission_started(&mut self, turn: u64, session: u64) {
        self.core.gate.note_admission_started(turn, session);
    }

    /// turn 终局归还会话守卫（幂等）。
    pub fn note_admission_finished(&mut self, turn: u64) {
        self.core.gate.note_admission_finished(turn);
    }

    /// 记录拒绝时刻（退避窗口用）。
    pub fn note_admission_rejected(&mut self, session: u64, now_ms: u64) {
        self.core.gate.note_admission_rejected(session, now_ms);
    }


    /// 准入落账（Grant + admission + GDN 行一次发放）。
    pub fn commit_admission(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        reserved_slots: usize,
        alloc_slots: usize,
    ) -> crate::StoreResult<crate::AdmissionApplied> {
        self.core
            .commit_admission(turn, floor_bytes, reserved_slots, alloc_slots)
    }

    /// turn 终局归还（Grant + 准入账 + GDN 行）。
    pub fn finish_turn(&mut self, turn: u64) -> crate::StoreResult<crate::TurnRelease> {
        self.core.finish_turn(turn)
    }

    /// 状态快照域是否无状态（纯 attention 模型）。
    pub fn state_free(&self) -> bool {
        self.core.state_free()
    }

    /// 前缀复用面裁剪（末块对齐 + 快照在场 + 载体校验）。
    pub(crate) fn reuse_face(
        &self,
        hit: &crate::ChainHit,
        recall: &crate::RecallHit,
        prompt_len: usize,
        page: usize,
    ) -> (usize, usize) {
        self.core.reuse_face(hit, recall, prompt_len, page)
    }

    /// 某 KV 边界对应的快照层账（None = 无快照）。
    pub fn snap_boundary_tier(&self, hash: crate::ChainHash) -> Option<crate::Tier> {
        self.core
            .snapshot
            .state
            .locate(crate::SnapKey::at_boundary(hash))
    }

    /// KV 块内容是否在宿主层。
    pub fn kv_host_contains(&self, hash: crate::ChainHash) -> bool {
        self.core.kv_blocks.host_contains(hash)
    }

    /// KV 块内容是否在盘层。
    pub fn kv_disk_contains(&self, hash: crate::ChainHash) -> bool {
        self.core.disk.kv_disk_contains(hash)
    }

    /// 快照内容是否在宿主层。
    pub(crate) fn snap_host_contains(&self, key: crate::SnapKey) -> bool {
        self.core.snapshot.host.contains(key)
    }

    /// 快照内容是否在盘层。
    pub(crate) fn snap_disk_contains(&self, key: crate::SnapKey) -> bool {
        self.core.disk.snap_disk_contains(key)
    }

    /// KV 块载体查询（Device(slot)/Host/Disk）。
    pub fn carrier_of(&self, hash: crate::ChainHash) -> crate::StoreResult<crate::Carrier> {
        self.core.carrier_of(hash)
    }

    /// 快照耐久性（None = 不在账）。
    pub(crate) fn snap_durability(&self, key: crate::SnapKey) -> Option<crate::SnapDurability> {
        self.core.snapshot.state.snap_durability(key)
    }

    /// 重分类快照并登记会话 holder（不在账/Transient = false）。
    pub fn reclassify_snap_for_session(
        &mut self,
        session: u64,
        key: crate::SnapKey,
        role: crate::SnapRole,
    ) -> bool {
        self.core
            .snapshot
            .state
            .reclassify_snap_for_session(session, key, role)
    }

    /// GDN 行当前归属（None = 未借出）。
    pub fn gdn_row_owner(&self, row: usize) -> Option<crate::tier::Owner> {
        self.core.snapshot.state.row_owner(row)
    }

    /// 放掉空闲会话草稿链（返回释放页数）。
    pub fn mtp_release_idle(
        &mut self,
        need_free: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> std::result::Result<usize, owl_iface::contract::ModelError> {
        self.sessions.mtp_release_idle(need_free, busy)
    }

    /// 保证会话草稿链覆盖 `cover` token（返回当前表）。
    pub fn ensure_mtp_for_len(
        &mut self,
        sid: u64,
        cover: usize,
    ) -> std::result::Result<Vec<u32>, owl_iface::contract::ModelError> {
        self.sessions.ensure_mtp_for_len(sid, cover)
    }
}

impl Store {
    /// 使用即触达（快照出序/淘汰的真源）。
    pub fn touch_snap(&mut self, key: crate::SnapKey) {
        self.core.snapshot.state.touch(key);
    }

    /// 为 turn 预留一张快照槽位票（turn 生命周期）。
    pub fn reserve_snap_for_turn(&mut self, turn: u64) -> crate::StoreResult<()> {
        self.core.reserve_snap_for_turn(turn)
    }



    /// 快照受害者出序（store 唯一策略）。
    pub fn snap_victim_order(
        &self,
        protect: &[crate::SnapKey],
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.core.snap_victim_order(protect)
    }

    /// 快照是否被任一 turn holder 持有。
    pub(crate) fn snap_has_any_turn_holder(&self, key: crate::SnapKey) -> bool {
        self.core.snapshot.state.snap_has_any_turn_holder(key)
    }

    /// 快照宿主层空槽数。
    pub(crate) fn snap_host_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.snapshot.host.free_slots()
    }

    /// 打开一批回灌票：Load + Temp 各一张并消费容量（turn 生命周期内归还）。
    pub fn open_load_grants(
        &mut self,
        turn: u64,
        slots: usize,
        bytes: usize,
    ) -> crate::StoreResult<()> {
        let load_grant = self.core.reserve_load(turn, slots)?;
        self.core
            .gate
            .consume_capacity(load_grant.id, slots, bytes)?;
        let temp_grant = self.core.gate.reserve_temp(turn, slots, bytes)?;
        self.core
            .gate
            .consume_capacity(temp_grant.id, slots, bytes)?;
        Ok(())
    }

    /// KV 块账房统计。
    pub fn kv_stats(&self) -> crate::KvStats {
        self.core.kv_blocks.kv_stats()
    }

    /// KV 盘账驻留块数。
    pub(crate) fn kv_disk_resident_count(&self) -> usize {
        self.core.disk.kv_disk_resident_count()
    }

    /// **一次 begin 完成回灌计划与资源预留**：占用宿主内容 + 分配设备槽 + 组片。
    ///
    /// 返回的 `InPlan` 已含本次要搬的 `chains/slots/pieces/table`，engine
    /// 直接交设备 swap；失败时 store 内部已回滚，不留半态。
    pub fn begin_onload(
        &mut self,
        chains: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::InPlan> {
        let plan = self.core.kv_blocks.plan_onload(chains)?;
        self.core.kv_blocks.begin_onload_plan(plan)
    }

    /// **回灌收口**：搬运成功带回合槽台落账；失败（`None`）由 store 内部回滚。
    pub fn finish_onload(
        &mut self,
        chains: &[crate::ChainHash],
        slots: &[u32],
        outcome: Option<crate::SlotTable>,
    ) -> crate::StoreResult<Vec<u32>> {
        match outcome {
            Some(table) => self.commit_onload(chains, slots, table),
            None => {
                self.abort_onload(chains, slots)?;
                Ok(Vec::new())
            }
        }
    }

    /// 回灌落账。
    pub(crate) fn commit_onload(
        &mut self,
        chains: &[crate::ChainHash],
        slots: &[u32],
        table: crate::SlotTable,
    ) -> crate::StoreResult<Vec<u32>> {
        self.core.kv_blocks.commit_onload(chains, slots, table)
    }

    /// 回灌回滚。
    pub(crate) fn abort_onload(
        &mut self,
        chains: &[crate::ChainHash],
        slots: &[u32],
    ) -> crate::StoreResult<()> {
        self.core.kv_blocks.abort_onload(chains, slots)
    }

    /// 宿主树账对账（清无内容幽灵条目）。
    pub fn reconcile_host_presence(&mut self) -> crate::StoreResult<usize> {
        self.core.reconcile_host_presence()
    }

    /// 会话 token 链 + 逐块指纹（盘索引/checkpoint 的输入；tags 由 store 算）。
    pub fn session_chain_for_index(
        &self,
        session: u64,
        page: usize,
    ) -> Option<(Vec<u32>, Vec<crate::BlockTag>)> {
        let s = self.sessions.get(session)?;
        let tags =
            crate::session::block_tags_pos(s.tokens.len(), page.max(1), &s.img_spans, &s.positions);
        Some((s.tokens.clone(), tags))
    }
}

impl Store {
    /// **快照只读视图**：一次返回 tier/durability/holder/层在场事实。
    pub fn snapshot_view(&self, key: crate::SnapKey) -> crate::gdn::SnapshotView {
        let state = &self.core.snapshot.state;
        let (session, depth) = state.snap_session(key).unwrap_or((0, 0));
        crate::gdn::SnapshotView {
            tier: state.locate(key),
            durability: state.snap_durability(key),
            holder_count: state.snap_holder_count(key).unwrap_or(0),
            has_any_turn_holder: state.snap_has_any_turn_holder(key),
            host_present: self.core.snapshot.host.contains(key),
            disk_present: self.core.disk.snap_disk_contains(key),
            session,
            depth,
            bytes: state.snap_bytes(key).unwrap_or(0),
        }
    }

    /// 快照当前层账（None = 不在账）。
    pub(crate) fn snap_locate(&self, key: crate::SnapKey) -> Option<crate::Tier> {
        self.core.snapshot.state.locate(key)
    }

    /// 快照是否还有其他 holder（crate 内部；engine 用下面两个语义口）。
    pub(crate) fn snap_has_other_holders(
        &self,
        key: crate::SnapKey,
        holder: crate::SnapHolder,
    ) -> bool {
        self.core.snapshot.state.snap_has_other_holders(key, holder)
    }

    /// 除该 turn 外，是否还有其他 holder。
    pub fn snap_has_other_turn_holders(&self, key: crate::SnapKey, turn: u64) -> bool {
        self.snap_has_other_holders(key, crate::SnapHolder::Turn(turn))
    }

    /// 除该会话外，是否还有其他 holder。
    pub fn snap_has_other_session_holders(&self, key: crate::SnapKey, session: u64) -> bool {
        self.snap_has_other_holders(key, crate::SnapHolder::Session(session))
    }

    /// 快照 holder 数。
    pub(crate) fn snap_holder_count(&self, key: crate::SnapKey) -> Option<usize> {
        self.core.snapshot.state.snap_holder_count(key)
    }

    /// **释放 turn 名下全部快照 holder**（A5 槽/账预检 + 幂等未知收口一次完成）。
    pub fn release_turn_snaps(
        &mut self,
        turn: u64,
        gpu_slot_keys: &[crate::SnapKey],
    ) -> crate::StoreResult<crate::TurnSnapRelease> {
        self.core.release_turn_snaps(turn, gpu_slot_keys)
    }

    /// 全部快照的层账列表。
    pub fn snapshot_tiers(&self) -> Vec<(crate::SnapKey, crate::Tier)> {
        self.core.snapshot.state.snapshot_tiers()
    }

    /// 快照孤儿（内容与层账不一致的条目；在飞 turn 的未发布边界不算孤儿）。
    pub fn snap_orphans(&self) -> Vec<(crate::SnapKey, crate::Tier)> {
        let live = self.live_turn_snap_keys();
        self.core
            .snap_orphans()
            .into_iter()
            .filter(|(key, _)| !live.contains(key))
            .collect()
    }

    /// 快照三层账不变量检查（空 = 干净；跳过在飞 turn 未发布的边界配对）。
    pub fn check_snapshot_invariants(&self) -> Vec<String> {
        let live = self.live_turn_snap_keys();
        self.core.check_snapshot_invariants_except(&live)
    }

    /// 给 turn 加快照 holder。
    pub fn pin_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<bool> {
        self.core.pin_snap_for_turn(turn, key)
    }

    /// 释放 turn 的快照 holder。
    pub fn release_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.core.release_snap_for_turn(turn, key)
    }

    /// 释放 session 的快照 holder。
    pub fn release_snap_for_session(
        &mut self,
        session: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.core.release_snap_for_session(session, key)
    }

    /// **快照丢弃（准入/替换用）**：计划、设备槽事实校验与强制重试一次收口。
    ///
    /// 调用方只报设备槽是否在场；是否因槽丢失而强制出账由 store 决定。
    /// `Ok(Missing)` = 账上已无此键（幂等）；`Ok(Dropped)` = 已出账。
    pub fn drop_snap_asset_for_admit(
        &mut self,
        key: crate::SnapKey,
        force: bool,
        dev_slot_present: bool,
    ) -> crate::StoreResult<crate::SnapDropOutcome> {
        let planned = if force {
            self.core.plan_drop_snap_forced(key)
        } else {
            self.core.plan_drop_snap(key)
        };
        let plan = match planned {
            Ok(p) => p,
            Err(crate::StoreError::Unknown(_)) => return Ok(crate::SnapDropOutcome::Missing),
            Err(e) => return Err(e),
        };
        if plan.tier == crate::Tier::Gpu && !dev_slot_present {
            let forced = match self.core.plan_drop_snap_forced(key) {
                Ok(p) => p,
                Err(crate::StoreError::Unknown(_)) => {
                    return Ok(crate::SnapDropOutcome::Missing);
                }
                Err(e) => return Err(e),
            };
            let drop = self.core.commit_drop_snap(&forced)?;
            return Ok(crate::SnapDropOutcome::Dropped {
                drop,
                slot_lost: true,
            });
        }
        let drop = self.core.commit_drop_snap(&plan)?;
        Ok(crate::SnapDropOutcome::Dropped {
            drop,
            slot_lost: false,
        })
    }

    /// 宿主可下沉的快照候选（按 store 策略排序）。
    pub fn snap_host_spill_candidates(
        &self,
        protect: &[crate::SnapKey],
        limit: usize,
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.core.snap_host_spill_candidates(protect, limit)
    }

    /// 宿主层累计逐出字节。
    pub fn snap_host_evicted_bytes(&self) -> u64 {
        self.core.snapshot.host.evicted_bytes()
    }

    /// 宿主层 hint 失败次数。
    pub fn snap_host_hint_failures(&self) -> usize {
        self.core.snapshot.host.hint_failures()
    }

    /// **一次 begin 完成快照下沉计划 + 宿主让位 + 宿主槽台预留**。
    ///
    /// 与旧 engine 编排序列等价，但策略循环收口在 store：
    /// 1. 先按快照角色/复用策略做宿主让位（有盘副本只降层，不丢内容）；
    /// 2. 若宿主槽仍满则继续让位重试；只有盘也放不下才由调用方走最后 Drop。
    pub fn begin_snap_offload(
        &mut self,
        key: crate::SnapKey,
        slot: u32,
    ) -> crate::StoreResult<crate::SnapOffloadBegin> {
        let pieces = self.core.plan_snap_offload(key, slot)?;
        for _ in 0..8 {
            let plan = self.core.plan_snap_host_reclaim(key)?;
            if plan.is_empty() {
                break;
            }
            let (kv, snap) = self.core.commit_host_relief(&plan)?;
            if kv == 0 && snap == 0 {
                break;
            }
            owl_shared::log_info!(
                "store",
                "快照下沉前宿主让位:KV {kv} 块 / 快照 {snap} 字节（target={key:?}）"
            );
        }
        for attempt in 0..8 {
            match self.core.begin_snap_offload() {
                Ok(table) => return Ok(crate::SnapOffloadBegin { pieces, table }),
                Err(crate::StoreError::Exhausted(why)) => {
                    let plan = self.core.plan_snap_host_reclaim(key)?;
                    if plan.is_empty() {
                        return Err(crate::StoreError::Exhausted(why));
                    }
                    let (kv, snap) = self.core.commit_host_relief(&plan)?;
                    if kv == 0 && snap == 0 {
                        return Err(crate::StoreError::Exhausted(why));
                    }
                    owl_shared::log_info!(
                        "store",
                        "快照下沉宿主仍满 ⇒ 让位 KV {kv} 块 / 快照 {snap} 字节后重试(target={key:?}, attempt={attempt})"
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Err(crate::StoreError::Exhausted(format!(
            "快照下沉宿主让位重试超限(target={key:?})"
        )))
    }

    /// **快照下沉收口**：成功带回合槽台落账；失败（`None`）由 store 回滚。
    pub fn finish_snap_offload(
        &mut self,
        key: crate::SnapKey,
        outcome: Option<crate::SlotTable>,
    ) -> crate::StoreResult<()> {
        match outcome {
            Some(table) => self.commit_snap_offload(key, table),
            None => {
                self.abort_snap_offload(key);
                Ok(())
            }
        }
    }

    /// 快照下沉回滚。
    pub(crate) fn abort_snap_offload(&mut self, key: crate::SnapKey) {
        self.core.abort_snap_offload(key);
    }

    /// 快照下沉落账。
    pub(crate) fn commit_snap_offload(
        &mut self,
        key: crate::SnapKey,
        table: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.core.commit_snap_offload(key, table)
    }

    /// **一次 begin 完成快照回灌计划 + 宿主内容取出**。
    pub fn begin_snap_onload(
        &mut self,
        key: crate::SnapKey,
        slot: u32,
    ) -> crate::StoreResult<crate::SnapOnloadBegin> {
        let pieces = self.core.plan_snap_onload(key, slot)?;
        let table = self.core.begin_snap_onload(key)?;
        Ok(crate::SnapOnloadBegin { pieces, table })
    }

    /// **快照回灌收口**：成功带回合槽台落账；失败（`None`）由 store 回滚。
    pub fn finish_snap_onload(
        &mut self,
        key: crate::SnapKey,
        outcome: Option<crate::SlotTable>,
    ) -> crate::StoreResult<()> {
        match outcome {
            Some(table) => self.commit_snap_onload(key, table),
            None => self.abort_snap_onload(key),
        }
    }

    /// 快照回灌回滚。
    pub(crate) fn abort_snap_onload(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.core.abort_snap_onload(key)
    }

    /// 快照回灌落账。
    pub(crate) fn commit_snap_onload(
        &mut self,
        key: crate::SnapKey,
        table: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.core.commit_snap_onload(key, table)
    }

    /// 快照密度/锚点规划配置。
    pub fn snap_plan_cfg(&self) -> crate::SnapPlanCfg {
        self.core.snap_plan_cfg()
    }

    /// 快照盘层逐出落账。
    pub fn snap_disk_commit_evict(&mut self, keys: &[crate::SnapKey]) -> crate::StoreResult<usize> {
        self.core.snap_disk_commit_evict(keys)
    }
}

impl Store {
    /// 单条快照字节数（宿主/盘预算口径）。
    pub(crate) fn snap_file_bytes(&self) -> usize {
        self.core.snap_file_bytes()
    }

    /// KV 盘预算字节。
    pub(crate) fn kv_disk_budget_bytes(&self) -> usize {
        self.core.disk.kv_disk_budget_bytes()
    }

    /// 快照盘预算字节。
    pub(crate) fn snap_disk_budget_bytes(&self) -> usize {
        self.core.disk.snap_disk_budget_bytes()
    }

    /// 盘上 KV 逐出计划（按会话维度）。
    pub fn kv_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[crate::ChainHash],
        protect_sessions: &[u64],
    ) -> crate::DiskEvictPlanOf<crate::ChainHash> {
        self.core
            .kv_disk_plan_evict_sessions(need_bytes, protect, protect_sessions)
    }

    /// 盘上 KV 逐出落账。
    pub fn kv_disk_commit_evict(&mut self, keys: &[crate::ChainHash]) -> usize {
        self.core.kv_disk_commit_evict(keys)
    }

    /// 盘上快照逐出计划（按会话维度）。
    pub fn snap_disk_plan_evict_sessions(
        &self,
        need_bytes: usize,
        protect: &[crate::SnapKey],
        active_sessions: &[u64],
    ) -> crate::StoreResult<crate::DiskEvictPlanOf<crate::SnapKey>> {
        self.core
            .snap_disk_plan_evict_sessions(need_bytes, protect, active_sessions)
    }

    /// KV checkpoint 计划（连续链 + 待复制源层）。
    pub fn plan_checkpoint_kv(
        &self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
        quota_bytes: usize,
    ) -> crate::StoreResult<Option<crate::KvCheckpointPlan>> {
        self.core.plan_checkpoint_kv(tokens, tags, quota_bytes)
    }

    /// **一次 begin 完成只读拷贝计划与宿主槽台预留**（checkpoint 用）。
    pub fn begin_read_blocks(
        &mut self,
        chains: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::ReadPlan> {
        let mut plan = self.core.kv_blocks.plan_read_blocks(chains)?;
        self.core.kv_blocks.begin_read_blocks_plan(&mut plan)?;
        Ok(plan)
    }

    /// 回收读回计划的宿主台。
    pub fn recycle_read_plan(&mut self, table: crate::SlotTable) {
        self.core.kv_blocks.recycle_read_plan(table);
    }

    /// KV 块所属会话（无主 = NO_SESSION）。
    pub fn block_session(&self, hash: crate::ChainHash) -> u64 {
        self.core.kv_blocks.session_of(hash)
    }

    /// 快照所属会话与深度（无主 = None）。
    pub(crate) fn snap_session(&self, key: crate::SnapKey) -> Option<(u64, usize)> {
        self.core.snapshot.state.snap_session(key)
    }
}

impl Store {
    /// KV 单槽字节。
    pub(crate) fn slot_bytes(&self) -> usize {
        self.core.kv_blocks.slot_bytes()
    }

    /// 宿主层 KV 空闲槽数。
    pub(crate) fn host_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.kv_blocks.host_free_slots()
    }

    /// 宿主满时的溢写计划（快照先、KV 后）。
    pub fn plan_host_spill(
        &self,
        need: usize,
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::pool::HostSpillPlan> {
        self.core.plan_host_spill(need, protect)
    }

    /// 取宿主块内容（用于 swap/回灌）。
    pub fn host_take(&mut self, hash: crate::ChainHash) -> crate::StoreResult<crate::HostBlock> {
        self.core.kv_blocks.host_take(hash)
    }

    /// 放回宿主块内容（失败回滚/回填）。
    pub fn host_put(
        &mut self,
        hash: crate::ChainHash,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.core.kv_blocks.host_put(hash, buf)
    }

    /// 设备 ↔ 宿主按块 swap 计划。
    pub fn plan_swap_kv(
        &self,
        out: &[crate::ChainHash],
        incoming: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::SwapKvPlan> {
        self.core.plan_swap_kv(out, incoming)
    }

    /// swap 落账。
    pub fn commit_swap(
        &mut self,
        out: &[(crate::ChainHash, u32)],
        incoming: &[crate::ChainHash],
        out_host: crate::SlotTable,
        in_host: crate::SlotTable,
    ) -> crate::StoreResult<()> {
        self.core
            .kv_blocks
            .commit_swap(out, incoming, out_host, in_host)
    }

    /// 链尾设备驻留块（从叶往根，最多 max_blocks）。
    pub fn tail_device_blocks(
        &self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> Vec<crate::ChainHash> {
        self.core.kv_blocks.tail_device_blocks(tail, max_blocks)
    }

    /// 链上全部块身份（root → tail）。
    pub fn chain_blocks(&self, tail: crate::ChainHash) -> Vec<crate::ChainHash> {
        self.core.kv_blocks.chain_blocks(tail)
    }

    /// **一次 begin 完成逐块下沉计划与宿主槽台预留**（宿主满时 store 内部先让位）。
    ///
    /// `protect` = 本请求实际要保留的链（与待沉链一并进入宿主让位保护面）。
    pub fn begin_kv_offload_blocks(
        &mut self,
        chains: &[crate::ChainHash],
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::kv::BlockOutPlan> {
        for attempt in 0..8 {
            let mut plan = self.core.plan_kv_offload_blocks_scoped(chains, protect)?;
            match self.core.begin_kv_offload_blocks(&mut plan) {
                Ok(()) => return Ok(plan),
                Err(crate::StoreError::Exhausted(why)) => {
                    let need = plan.blocks.len();
                    if need == 0 {
                        return Err(crate::StoreError::Exhausted(why));
                    }
                    let mut guarded = Vec::with_capacity(chains.len() + protect.len());
                    guarded.extend_from_slice(chains);
                    guarded.extend_from_slice(protect);
                    guarded.sort_unstable();
                    guarded.dedup();
                    let relief = self.core.plan_host_relief(need, &guarded)?;
                    if relief.is_empty() {
                        return Err(crate::StoreError::Exhausted(why));
                    }
                    let (kv, snap) = self.core.commit_host_relief(&relief)?;
                    if kv == 0 && snap == 0 {
                        return Err(crate::StoreError::Exhausted(why));
                    }
                    owl_shared::log_info!(
                        "store",
                        "宿主让位:offload 前先逐最冷 {kv} 块 KV / {snap} 字节快照(store 计划;需 {need} 槽, attempt={attempt})"
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Err(crate::StoreError::Exhausted(
            "逐块下沉宿主让位重试超限".into(),
        ))
    }

    /// **下沉收口**：成功带回合槽台落账；失败（`None`）由 store 删除假账并归还 staging。
    pub fn finish_offload(
        &mut self,
        blocks: &[(crate::ChainHash, u32)],
        outcome: Option<crate::SlotTable>,
    ) -> crate::StoreResult<usize> {
        match outcome {
            Some(table) => self.commit_offload(blocks, table),
            None => {
                self.abort_offload(blocks)?;
                Ok(0)
            }
        }
    }

    /// 逐块下沉回滚。
    pub(crate) fn abort_offload(
        &mut self,
        blocks: &[(crate::ChainHash, u32)],
    ) -> crate::StoreResult<()> {
        self.core.kv_blocks.abort_offload(blocks)
    }

    /// 逐块下沉落账。
    pub(crate) fn commit_offload(
        &mut self,
        blocks: &[(crate::ChainHash, u32)],
        table: crate::SlotTable,
    ) -> crate::StoreResult<usize> {
        self.core.kv_blocks.commit_offload(blocks, table)
    }

    /// 整会话分支塌缩（保留前缀）。
    pub fn prune_session_to_depth(
        &mut self,
        session: u64,
        keep_blocks: usize,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.core
            .kv_blocks
            .prune_session_to_depth(session, keep_blocks, max_blocks)
    }

    /// 整会话分支塌缩（不保留前缀）。
    pub fn prune_session(&mut self, session: u64, max_blocks: usize) -> crate::StoreResult<usize> {
        self.core.kv_blocks.prune_session(session, max_blocks)
    }

    /// 单链尾删。
    pub fn prune_branch(
        &mut self,
        tail: crate::ChainHash,
        max_blocks: usize,
    ) -> crate::StoreResult<usize> {
        self.core.kv_blocks.prune_branch(tail, max_blocks)
    }

    /// 宿主让位计数。
    pub fn host_relief_blocks(&self) -> u64 {
        self.core.kv_blocks.host_relief_blocks()
    }

    /// 离树盘孤儿结算。
    pub fn settle_disk_orphans(&mut self) -> crate::StoreResult<usize> {
        self.core.settle_disk_orphans()
    }

    /// 取出待删盘文件路径。
    pub fn take_disk_unlinks(&mut self) -> Vec<std::path::PathBuf> {
        self.core.disk.take_unlinks()
    }
}

impl Store {
    /// 会话账是否存在（只读；不泄漏会话账本体）。
    pub fn has_session(&self, id: u64) -> bool {
        self.sessions.get(id).is_some()
    }

    /// 只读会话账（store 内部用；不向外暴露 `AgentSession`）。
    pub(crate) fn session_opt(&self, id: u64) -> Option<&crate::AgentSession> {
        self.sessions.get(id)
    }

}

impl Store {
    /// 会话数。
    pub fn session_count(&self) -> usize {
        self.sessions.iter().count()
    }

    /// 快照换键（Device/Host 布局层账）。
    pub fn rekey_snap(&mut self, old: crate::SnapKey, new: crate::SnapKey) -> bool {
        self.core.snapshot.rekey_snap(old, new)
    }

    /// 快照换键可行性纯查询（不改账；含 Device/Host/Disk 源层与目标键占用检查）。
    ///
    /// `dev_slot_present` = engine 侧设备池槽是否确实有 `old`（设备句柄事实）。
    pub fn can_rekey_snap(
        &self,
        old: crate::SnapKey,
        new: crate::SnapKey,
        dev_slot_present: bool,
    ) -> bool {
        if self.snap_locate(new).is_some() || self.core.snapshot.state.snap_is_shared(old) {
            return false;
        }
        match self.snap_locate(old) {
            Some(crate::Tier::Gpu) => dev_slot_present,
            Some(crate::Tier::Host) => self.snap_host_contains(old),
            Some(crate::Tier::Disk) => self.snap_disk_contains(old),
            None => false,
        }
    }

    /// 纯前缀命中查询（不 touch LRU、不记计数器；plan 路径用）。
    pub fn lookup_prefix_tagged(
        &self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.core.lookup_prefix_tagged(tokens, tags)
    }

    /// 按 token 命中查询（带逐块图像/位置指纹）。
    pub fn match_prefix_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.core.match_prefix_tagged(tokens, tags)
    }

    /// 全量报告面。
    pub fn store_report(&self) -> crate::StoreResult<crate::StoreReport> {
        self.core.report()
    }

    /// 快照淘汰序预览（诊断面）。
    pub fn snap_evict_preview(
        &self,
        limit: usize,
    ) -> crate::StoreResult<Vec<crate::SnapEvictPreview>> {
        self.core.snap_evict_preview(limit)
    }

    /// 会话资产投影（诊断面）。
    pub fn session_assets(&self) -> Vec<crate::SessionAssets> {
        self.sessions.assets()
    }

    /// KV 块账房统计报告。
    pub fn kv_block_stats(&self) -> crate::KvBlockStats {
        self.core.kv_block_stats()
    }

    /// 账本单元（事件账/诊断面）。
    pub fn ledger_cell(&self) -> crate::tier::SharedLedger {
        self.core.ledger_cell()
    }

    /// 收口孤儿 turn（准入账有、活跃集无）。
    pub fn finish_orphan_turns(
        &mut self,
        live: &[u64],
    ) -> crate::StoreResult<Vec<(u64, crate::TurnRelease)>> {
        self.core.finish_orphan_turns(live)
    }

    /// 把已有快照提升为 Durable/Tail 角色。
    pub fn promote_snap_durable(&mut self, key: crate::SnapKey, role: crate::SnapRole) -> bool {
        self.core.snapshot.state.promote_snap_durable(key, role)
    }

    /// 快照准入（纯账规则；策略参数由 store 自己的 `SnapPlanCfg` 持有）。
    pub fn admit_snap(
        &self,
        session: u64,
        key: crate::SnapKey,
        durability: crate::SnapDurability,
        protect: &[crate::SnapKey],
    ) -> crate::SnapAdmit {
        let cfg = self.core.snap_plan;
        let policy = crate::gdn::SnapAdmitPolicy {
            session_cap: cfg.session_cap,
            session_device_cap: cfg.session_device_cap,
        };
        self.core
            .snapshot
            .state
            .admit_snap(session, key, durability, policy, protect)
    }

    /// **capture 路径准入**：带单会话上限死锁的 Durable 推进兜底
    /// （见 `admit_snap_for_capture`）。其他路径仍用纯账 `admit_snap`。
    pub fn admit_snap_for_capture(
        &self,
        session: u64,
        key: crate::SnapKey,
        durability: crate::SnapDurability,
        protect: &[crate::SnapKey],
    ) -> crate::SnapAdmit {
        let cfg = self.core.snap_plan;
        let policy = crate::gdn::SnapAdmitPolicy {
            session_cap: cfg.session_cap,
            session_device_cap: cfg.session_device_cap,
        };
        crate::gdn::admit_snap_for_capture(
            &self.core.snapshot.state,
            session,
            key,
            durability,
            policy,
            protect,
        )
    }

    /// 选择层索引几何（未注册 = None）。
    pub fn index_geometry(&self) -> Option<(usize, usize, usize)> {
        self.core.index.as_ref().map(|i| i.geometry())
    }

    /// 选择层索引是否已有该块。
    pub fn index_contains(&self, block: crate::ChainHash) -> bool {
        self.core.index.as_ref().is_some_and(|i| i.contains(block))
    }

    /// 登记扁平行索引。
    pub fn index_register_flat(
        &mut self,
        block: crate::ChainHash,
        flat: Vec<u16>,
    ) -> crate::StoreResult<()> {
        self.core.index_register_flat(block, flat)
    }

    /// 测试旧路径：登记一个活跃 turn。
    pub fn register_active_turn(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        elastic_bytes: usize,
    ) -> crate::StoreResult<()> {
        self.core
            .gate
            .register_active_turn(turn, floor_bytes, elastic_bytes)
    }

    /// 借 GDN 行给 turn（返回行号）。
    pub fn borrow_gdn_row(&mut self, turn: u64) -> crate::StoreResult<usize> {
        self.core
            .snapshot
            .state
            .borrow_row(crate::tier::Owner::Turn(turn))
    }

    /// 为 turn 预留 GDN 行票。
    pub fn reserve_row(&mut self, turn: u64) -> crate::StoreResult<crate::Grant> {
        self.core.reserve_row(turn)
    }

    /// 从缓存树丢弃一条链（返回是否真的丢了）。
    pub fn drop_chain(&mut self, chain: crate::ChainHash) -> crate::StoreResult<bool> {
        self.core.kv_blocks.drop_chain(chain)
    }

    /// 设备槽引用计数。
    pub fn slot_refs(&self, slot: u32) -> u32 {
        self.core.kv_blocks.slot_refs(slot)
    }

    /// 设备槽引用计数 -1。
    pub fn decref_slot(&mut self, slot: u32) -> crate::StoreResult<()> {
        self.core.kv_blocks.decref(slot)
    }

    /// 登记带增量的链（覆盖/诊断面）。
    pub(crate) fn register_chain_inc_tagged(
        &mut self,
        parent0: crate::ChainHash,
        blocks: &[(&[u32], u32)],
        tags: &[crate::kv::BlockTag],
    ) -> crate::StoreResult<crate::CacheUpdate> {
        self.core
            .kv_blocks
            .register_chain_inc_tagged(parent0, blocks, tags)
    }

    /// 设置链所属会话（盘恢复/诊断面）。
    pub fn set_owner(&mut self, session: u64, chains: &[crate::ChainHash]) {
        self.core.kv_blocks.set_owner(session, chains);
    }

    /// 提交会话草稿链表。
    pub fn commit_mtp_table(
        &mut self,
        sid: u64,
        table: Vec<u32>,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        self.sessions.commit_mtp_table(sid, table)
    }
}

impl Store {
    /// 召回信号（attention-aware 驱逐策略的 keep-score 输入）。
    pub fn note_recall(&self, selected: &[crate::ChainHash]) -> crate::StoreResult<()> {
        self.core.gate.note_recall(selected)
    }
}

impl Store {
    /// 选择层索引只读引用（未注册 = None；诊断/打分面用）。
    pub fn index_ref(&self) -> Option<&crate::MeanKIndex> {
        self.core.index.as_ref()
    }
}

impl Store {
    /// 会话表是否为空。
    pub fn sessions_is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// 登记一张快照（测试/诊断直入口）。
    pub fn register_snap(
        &mut self,
        key: crate::SnapKey,
        bytes: usize,
        tier: crate::Tier,
        durability: crate::SnapDurability,
    ) {
        self.core
            .snapshot
            .state
            .register_snap(key, bytes, tier, durability);
    }

    /// 快照状态账统计。
    pub fn snap_stats(&self) -> crate::gdn::StateStats {
        self.core.snapshot.state.stats()
    }

    /// 设备层 Durable 快照条数（Durable 捕获为 Transient 预留设备槽）。
    pub fn snap_gpu_durable_count(&self) -> usize {
        self.core
            .snapshot
            .state
            .snaps_in_tier_durability(crate::Tier::Gpu, crate::SnapDurability::Durable)
    }

    /// 快照淘汰候选（按保护面过滤）。
    pub fn snap_evict_candidates(&self, protect: &[crate::SnapKey]) -> Vec<crate::EvictCandidate> {
        self.core.snapshot.state.evict_candidates(protect)
    }

    /// 放快照内容进宿主层。
    pub fn snap_host_put(
        &mut self,
        key: crate::SnapKey,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.core.snap_host_put(key, buf)
    }

    /// 快照宿主层已用字节。
    pub fn snap_host_used_bytes(&self) -> usize {
        self.core.snapshot.host.used_bytes()
    }

    /// GDN 单行字节。
    pub fn snap_state_row_bytes(&self) -> usize {
        self.core.snapshot.state.row_bytes()
    }

    /// 借一行给指定 owner（测试/系统面）。
    pub fn borrow_row_owner(&mut self, owner: crate::Owner) -> crate::StoreResult<usize> {
        self.core.snapshot.state.borrow_row(owner)
    }

    /// boot 显存计划。
    pub fn memory_plan(&self) -> Option<&crate::MemoryPlan> {
        self.core.memory_plan()
    }

    /// 按 token 命中查询（无 tags 版本）。
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
    ) -> crate::StoreResult<(crate::ChainHit, crate::RecallHit)> {
        self.core.match_prefix(tokens)
    }

    /// 计算 tokens 的链尾内容身份。
    pub fn tail_hash(&self, tokens: &[u32], full_blocks: usize) -> Option<crate::ChainHash> {
        self.core.kv_blocks.tail_hash(tokens, full_blocks)
    }

    /// 块在链上的深度。
    pub fn depth_of(&self, chain: crate::ChainHash) -> usize {
        self.core.kv_blocks.depth_of(chain)
    }

    /// 快照盘层路径。
    pub fn snap_disk_path_of(&self, key: crate::SnapKey) -> Option<&std::path::Path> {
        self.core.disk.snap_disk_path_of(key)
    }

    /// KV 盘层空闲槽。
    pub fn kv_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.disk.kv_disk_free_slots()
    }

    /// 快照盘层空闲槽。
    pub fn snap_disk_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.snap_disk_free_slots()
    }

    /// 快照盘层驻留条数。
    pub(crate) fn snap_disk_resident_count(&self) -> usize {
        self.core.disk.snap_disk_resident_count()
    }

    /// 选择层索引占用字节。
    pub fn index_bytes(&self) -> usize {
        self.core.index_bytes()
    }
}

impl Store {
    /// KV 盘层清扫视图：`(根目录, 在账活路径)`。
    pub fn kv_disk_sweep_view(
        &self,
    ) -> Option<(std::path::PathBuf, std::collections::HashSet<std::path::PathBuf>)> {
        if !self.core.disk.disk_enabled() {
            return None;
        }
        let root = self.core.disk.kv_disk_root()?.to_path_buf();
        Some((root, self.core.disk.disk_live_paths()))
    }

    /// KV 盘写计划。
    pub fn kv_disk_plan_spill(
        &self,
        key: crate::ChainHash,
    ) -> crate::StoreResult<crate::tier::disk::SpillPlanOf<crate::ChainHash>> {
        self.core.disk.kv_disk_plan_spill(key)
    }

    /// KV 盘写记账。
    pub fn kv_disk_commit_spill(
        &mut self,
        plan: &crate::tier::disk::SpillPlanOf<crate::ChainHash>,
    ) -> crate::StoreResult<()> {
        self.core.disk.kv_disk_commit_spill(plan)
    }

    /// KV 盘写记账（按 key；engine 写定后上报）。
    pub fn kv_disk_commit_spill_key(&mut self, key: crate::ChainHash) -> crate::StoreResult<()> {
        self.core.disk.kv_disk_commit_spill_key(key)
    }

    /// KV 盘读计划。
    pub fn kv_disk_plan_fill(
        &self,
        key: crate::ChainHash,
    ) -> crate::StoreResult<crate::tier::disk::FillPlanOf<crate::ChainHash>> {
        self.core.disk.kv_disk_plan_fill(key)
    }

    /// KV 盘读记账。
    pub fn kv_disk_commit_fill(&mut self, key: crate::ChainHash) -> crate::StoreResult<()> {
        self.core.disk.kv_disk_commit_fill(key)
    }

    /// KV 盘触达。
    pub fn kv_disk_touch(&mut self, key: crate::ChainHash) -> crate::StoreResult<()> {
        self.core.disk.kv_disk_touch(key)
    }

    /// 快照盘写计划。
    pub fn snap_disk_plan_spill(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::tier::disk::SpillPlanOf<crate::SnapKey>> {
        self.core.snap_disk_plan_spill(key)
    }

    /// 快照盘写记账。
    pub fn snap_disk_commit_spill(
        &mut self,
        plan: &crate::tier::disk::SpillPlanOf<crate::SnapKey>,
    ) -> crate::StoreResult<()> {
        self.core.disk.snap_disk_commit_spill(plan)
    }

    /// 快照盘写记账（按 key）。
    pub fn snap_disk_commit_spill_key(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.core.disk.snap_disk_commit_spill_key(key)
    }

    /// 快照盘读计划。
    pub fn snap_disk_plan_fill(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::tier::disk::FillPlanOf<crate::SnapKey>> {
        self.core.disk.snap_disk_plan_fill(key)
    }

    /// 快照盘读记账。
    pub fn snap_disk_commit_fill(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.core.disk.snap_disk_commit_fill(key)
    }

    /// 快照盘触达。
    pub fn snap_disk_touch(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
        self.core.disk.snap_disk_touch(key)
    }

    /// 快照盘逐出计划（严格排除这些会话）。
    pub fn snap_disk_plan_evict_excluding_sessions(
        &self,
        need_bytes: usize,
        protect: &[crate::SnapKey],
        exclude_sessions: &[u64],
    ) -> crate::tier::disk::DiskEvictPlanOf<crate::SnapKey> {
        self.core
            .snap_disk_plan_evict_excluding_sessions(need_bytes, protect, exclude_sessions)
    }

    /// 宿主 KV 只读内容。
    pub fn host_block(&self, key: crate::ChainHash) -> Option<&crate::HostBlock> {
        self.core.kv_blocks.host_block(key)
    }

    /// 批量回填前的宿主预占。
    pub fn host_stage_reserve(
        &mut self,
        slots: usize,
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<usize> {
        self.core.host_stage_reserve(slots, protect)
    }

    /// 宿主落块（满时让位）。
    pub fn host_fill(
        &mut self,
        key: crate::ChainHash,
        buf: crate::HostBlock,
    ) -> crate::StoreResult<()> {
        self.core.host_fill(key, buf)
    }

    /// 取快照宿主内容。
    pub fn snap_host_take(&mut self, key: crate::SnapKey) -> crate::StoreResult<crate::HostBlock> {
        self.core.snapshot.host.take(key)
    }

    /// 改快照层账。
    pub fn set_snap_tier(&mut self, key: crate::SnapKey, tier: crate::Tier) -> crate::StoreResult<()> {
        self.core.snapshot.state.set_tier(key, tier)
    }

    /// 带 tag 的链尾身份。
    pub fn tail_hash_tagged(
        &self,
        tokens: &[u32],
        full_blocks: usize,
        tags: &[crate::BlockTag],
    ) -> Option<crate::ChainHash> {
        self.core
            .kv_blocks
            .tail_hash_tagged(tokens, full_blocks, tags)
    }
}
