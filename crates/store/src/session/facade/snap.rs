use super::super::*;

impl Store {
    /// **本会话的树形快照布局**（唯一产地：规则 + 账 + 容量）。
    ///
    /// 引擎只提供**本轮外部事实**：页宽、链尾、prefill 起点、消息边界候选。
    /// 其余全部从账本读：
    ///
    /// ```text
    /// 旧布局点 / 旧键   ← 会话账 msg_snaps / msg_snap_keys
    /// 分叉边界          ← 内容树（会话链尾 → children >= 2）
    /// 可用快照槽        ← 三层账（设备槽 + 宿主空槽 + 盘空槽）÷ 活跃会话数
    /// 尾锚点            ← 会话账 tail_at（本 turn 还没提交时由 tail_at 参数给）
    /// ```
    ///
    /// **规则全在这里**：无键残影剪枝、分叉可拍性、密度降级、锚点缺口统计。
    /// 引擎拿到计划只负责执行（拍/丢）并把结果 commit 回账。
    pub fn plan_snap_layout(
        &self,
        session: u64,
        page: usize,
        tail_at: usize,
        matched: usize,
        candidates: &[usize],
    ) -> crate::snap_plan::SnapPlan {
        self.plan_snap_layout_over(session, page, tail_at, matched, candidates, None)
    }

    /// 同 [`Self::plan_snap_layout`]，但把 `required_at` 当成硬恢复边界：
    /// 布局没选它时按 store 规则补入（History），超 cap 时由 store 选 victim。
    pub fn plan_snap_layout_with_required(
        &self,
        session: u64,
        page: usize,
        tail_at: usize,
        matched: usize,
        candidates: &[usize],
        required_at: usize,
    ) -> crate::snap_plan::SnapPlan {
        let mut layout = self.plan_snap_layout(session, page, tail_at, matched, candidates);
        if page == 0 || required_at == 0 || !required_at.is_multiple_of(page) {
            return layout;
        }
        if layout.points.binary_search(&required_at).is_err() {
            let pos = layout.points.partition_point(|p| *p < required_at);
            layout.points.insert(pos, required_at);
            layout.roles.insert(pos, crate::SnapRole::History);
        }
        let cap = self.rel.snap_plan_cfg().session_cap;
        if cap > 0 && layout.points.len() > cap {
            let victim = (0..layout.points.len())
                .find(|&i| {
                    layout.roles[i] == crate::SnapRole::History
                        && layout.points[i] != required_at
                })
                .or_else(|| {
                    (0..layout.points.len()).find(|&i| {
                        layout.roles[i] == crate::SnapRole::Tail
                            && layout.points[i] != required_at
                    })
                });
            if let Some(i) = victim {
                layout.points.remove(i);
                layout.roles.remove(i);
            }
        }
        layout
    }

    /// 同上，但允许传入**本轮执行副本**（turn 收口中途：会话账尚未提交，
    /// 本 turn 已拍的点只在引擎账上）。副本只作为事实输入，规则与容量仍在
    /// 本函数里算。
    pub fn plan_snap_layout_over(
        &self,
        session: u64,
        page: usize,
        tail_at: usize,
        matched: usize,
        candidates: &[usize],
        working: Option<(&[usize], &[Option<crate::SnapKey>])>,
    ) -> crate::snap_plan::SnapPlan {
        if page == 0 {
            return crate::snap_plan::SnapPlan::default();
        }
        let matched = matched / page * page;
        let tail_at = tail_at / page * page;
        // 执行副本 = 会话账（turn 中未提交的差额由 `matched` 界定：账里超出
        // 匹配前缀的点本轮也不会再经过，按"无键残影"同一规则处理）。
        let chain_tail = self.session_opt(session).map(|s| s.chain.tail());
        let (points, keys) = match working {
            Some((p, k)) => (p.to_vec(), k.to_vec()),
            None => match self.session_opt(session) {
                Some(s) => (s.msg_snaps.clone(), s.msg_snap_keys.clone()),
                None => (Vec::new(), Vec::new()),
            },
        };
        // 有键的边界（分叉可拍性 + 锚点缺口判据）。
        let mut have: Vec<usize> = points
            .iter()
            .copied()
            .zip(keys.iter().copied())
            .filter_map(|(at, k)| k.map(|_| at))
            .collect();
        have.retain(|at| *at > 0 && *at <= tail_at && at % page == 0);
        have.sort_unstable();
        have.dedup();
        // 候选 = 引擎给的（消息边界）+ 账里**带键**的旧点；无键旧点丢弃。
        let mut cands: Vec<usize> = candidates.to_vec();
        for (at, key) in points.iter().copied().zip(keys.iter().copied()) {
            if key.is_some() && at <= tail_at {
                cands.push(at);
            }
        }
        // 分叉边界（树是唯一产地）。
        let forks = chain_tail
            .map(|t| self.rel.fork_boundaries(t, page))
            .unwrap_or_default();
        // **容量预算**（账本口径，不由引擎给）：
        //
        // ```text
        // 共享池（宿主 + 盘）先扣掉 KV 工作集（各会话链长之和）——
        //  KV 是恢复面，快照是加速面：先给 KV 留够，剩下的才轮到快照。
        //  剩余 / 一条快照字节 = 共享池能放几张；再加设备侧专用槽。
        // 再按活跃会话数均分（每会话一份，避免 6 个会话各自按"整池"规划）。
        // ```
        //
        // 为什么必须扣 KV 工作集（2026-12-03 规模实测）：不扣的话 6 会话 ×
        // 40K 时每会话按整池规划 ⇒ 66 张快照（10 GiB）把 3.7 GiB 的 KV
        // 全挤出去，轮转命中从 99.8% 掉到 0。
        let cfg = self.rel.snap_plan_cfg();
        let kv_need_blocks: usize = self.sessions.iter().map(|s| s.chain.blocks()).sum();
        let kv_need_bytes = kv_need_blocks.saturating_mul(self.rel.slot_bytes());
        let snap_block = self.rel.snap_bytes().max(1);
        let shared_bytes = self
            .rel
            .host_budget_bytes()
            .saturating_add(self.rel.kv_disk_budget_bytes());
        let snap_room_bytes = shared_bytes.saturating_sub(kv_need_bytes);
        let shared_slots = snap_room_bytes / snap_block;
        let total_slots = cfg.device_slots.saturating_add(shared_slots);
        let sessions = self.sessions.len().max(1);
        let budget_slots = if total_slots == 0 {
            0
        } else {
            (total_slots / sessions).max(1)
        };
        self.rel.plan_snap_layout(&crate::snap_plan::SnapPlanInput {
            page,
            tail_at,
            matched,
            candidates: &cands,
            forks: &forks,
            have: &have,
            budget_slots,
        })
    }

    /// **一次 turn 的快照布局收口**（唯一产地：规则 + carry + 可留/可丢）。
    ///
    /// engine 只提供生命周期事实（执行副本、旧尾、复用锚点、保护面）；这里
    /// 完成：
    /// 1. `plan_snap_layout_over`（尾锚点/分叉/密度/预算）；
    /// 2. **复用锚点必留**（turn 起跑复用的边界快照；leave-gap 轮不按 offset
    ///    carry 旧键时，它必须靠这条规则活下来，否则下一轮同前缀会 cached=0）；
    /// 3. 旧键按 offset carry（`offset_carry` = 坐标是否可映射；leave-gap/
    ///    删图轮为 false）；
    /// 4. 旧尾/复用键补位（布局点存在但 carry 不到时补上）；
    /// 5. 逐键 `reclassify_snap_for_session`（角色/会话 holder 同步）；
    /// 6. 布局外 Durable 旧键 → `drop_keys`（过滤硬保护面 / 最新 Tail /
    ///    已不在账），engine 只负责按票释放设备槽。
    ///
    /// `offset_carry=false` 时**不出 drop 票**：坐标不可映射的轮次不在这里
    /// 做清账（避免把另一套坐标的键误删）。
    pub fn plan_turn_snap_layout(
        &mut self,
        session: u64,
        input: &TurnSnapLayoutInput<'_>,
    ) -> crate::StoreResult<TurnSnapLayout> {
        let page = input.page;
        if page == 0 {
            return Ok(TurnSnapLayout::default());
        }
        // 旧布局（用于 planner 的 have/候选、carry 与 excess 判定）：
        // turn 中 = 执行副本；submit = 会话账（按 `carry_until` 截断公共前缀）。
        let (old_points, old_keys) = match input.working {
            Some((p, k)) => (p.to_vec(), k.to_vec()),
            None => {
                let (mut p, mut k) = self
                    .session_opt(session)
                    .map(|s| (s.msg_snaps.clone(), s.msg_snap_keys.clone()))
                    .unwrap_or_default();
                if input.offset_carry && input.carry_until > 0 {
                    let keep = p.iter().take_while(|at| **at <= input.carry_until).count();
                    p.truncate(keep);
                    k.truncate(keep);
                }
                (p, k)
            }
        };
        let working = if input.working.is_some()
            || (input.offset_carry && input.carry_until > 0)
        {
            Some((old_points.as_slice(), old_keys.as_slice()))
        } else {
            None
        };
        let mut layout = self.plan_snap_layout_over(
            session,
            page,
            input.tail_at,
            input.matched,
            input.candidates,
            working,
        );
        // 规则：复用锚点必留（页对齐；不在布局则插入 Tail）。
        if let Some((at, _)) = input.reuse_anchor {
            let at = at / page * page;
            if at > 0 && layout.points.binary_search(&at).is_err() {
                let pos = layout.points.partition_point(|p| *p < at);
                layout.points.insert(pos, at);
                layout.roles.insert(pos, crate::SnapRole::Tail);
            }
        }
        // 键沿用：坐标可映射才按 offset carry。
        let mut keys = if input.offset_carry {
            crate::session::carry_msg_snap_keys(&old_points, &old_keys, &layout.points)
        } else {
            vec![None; layout.points.len()]
        };
        for (at, key) in input.old_tail.iter().chain(input.reuse_anchor.iter()) {
            if let Ok(i) = layout.points.binary_search(at) {
                if keys[i].is_none() {
                    keys[i] = Some(*key);
                }
            }
        }
        // 角色/会话 holder 同步（键已不在账 = 正常逐出，清掉残影）。
        let mut reclassified = 0usize;
        let mut reclass_miss = 0usize;
        for i in 0..keys.len() {
            let Some(key) = keys[i] else { continue };
            if self.reclassify_snap_for_session(session, key, layout.roles[i]) {
                reclassified += 1;
            } else {
                keys[i] = None;
                reclass_miss += 1;
            }
        }
        // 布局外 Durable 旧键：store 出票，engine 只执行释放。
        let mut drop_keys = Vec::new();
        if input.offset_carry {
            let keep: Vec<crate::SnapKey> = keys.iter().flatten().copied().collect();
            let latest_tail = self.latest_tail_snap();
            for key in self.snap_inventory_excess(session, &keep) {
                if input.protected.contains(&key) {
                    continue;
                }
                if latest_tail == Some(key) {
                    continue;
                }
                if self.state_locate(key).is_none() {
                    continue;
                }
                drop_keys.push(key);
            }
        }
        Ok(TurnSnapLayout {
            points: layout.points,
            roles: layout.roles,
            keys,
            drop_keys,
            reclassified,
            reclass_miss,
            degraded: layout.degraded,
            effective_density_pages: layout.effective_density_pages,
            missing_anchors: layout.missing_anchors,
        })
    }

    /// 块/快照所在层。
    pub fn state_locate(&self, key: crate::SnapKey) -> Option<crate::Tier> {
        self.rel.state_locate(key)
    }

    /// 快照总字节。
    pub fn snap_bytes(&self) -> usize {
        self.rel.snap_bytes()
    }

    /// **宿主满时的统一溢写计划**（快照先、KV 后；engine 只执行）。
    pub fn plan_host_spill(
        &self,
        need: usize,
        protect: &[crate::ChainHash],
    ) -> crate::StoreResult<crate::rel::HostSpillPlan> {
        self.rel.plan_host_spill(need, protect)
    }

    /// **快照 → 对应 KV 边界块载体**（配对查询；None = 快照不在账）。
    pub fn snap_kv_pair(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<Option<crate::rel::SnapKvPair>> {
        self.rel.snap_kv_pair(key)
    }

    /// **反向查询：某个 KV 块边界有没有 GDN 快照**。
    pub fn snap_for_kv(&self, chain: crate::ChainHash) -> Option<(crate::SnapKey, crate::Tier)> {
        self.rel.snap_for_kv(chain)
    }

    /// **快照三层账对账**（运行时；盘上内容补登记，Host/Disk 缺内容回退/出账）。
    pub fn reconcile_snapshot_layers(
        &mut self,
        drop_unpaired: bool,
    ) -> crate::StoreResult<(usize, usize)> {
        self.rel.reconcile_snapshot_layers(drop_unpaired)
    }

    /// **强制出账一条快照**（孤儿收口用；内容卸载归调用方按层做）。
    pub fn drop_snap_key(
        &mut self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::rel::SnapAssetDrop> {
        self.rel.drop_snap_asset(key)
    }

    /// **孤儿快照清单**（KV 边界已丢；见 `rel::Store::snap_orphans`）。
    pub fn snap_orphans(&self) -> Vec<(crate::SnapKey, crate::Tier)> {
        self.rel.snap_orphans()
    }

    /// **宿主满时优先落盘的快照候选**（最冷先走；engine 执行 host→disk）。
    pub fn snap_host_spill_candidates(
        &self,
        protect: &[crate::SnapKey],
        limit: usize,
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.rel.snap_host_spill_candidates(protect, limit)
    }

    /// 状态腿统计。
    pub fn state_stats(&self) -> crate::state::StateStats {
        self.rel.state_stats()
    }

    /// 宿主快照空闲槽。
    pub fn snap_host_free_slots(&self) -> crate::StoreResult<usize> {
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
    /// 两段（Layer Split）快照账：本段布局 + 对端段单条字节。
    pub fn attach_snap_layout_staged(
        &mut self,
        layout: crate::PoolLayout,
        peer_slot_bytes: usize,
    ) -> crate::StoreResult<u64> {
        self.rel.attach_snap_layout_staged(layout, peer_slot_bytes)
    }
    /// 两段快照的单条字节 `(首段, 末段)`（`None` = 单段/TP 档）。
    pub fn snap_stage_bytes(&self) -> Option<(usize, usize)> {
        self.rel.snap_stage_bytes()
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

    /// 快照 holder 数（A1 安全门）。
    pub fn snap_holder_count(&self, key: crate::SnapKey) -> Option<usize> {
        self.rel.snap_holder_count(key)
    }

    /// 除指定 holder 外是否还有别的引用（A1 安全门）。
    pub fn snap_has_other_holders(&self, key: crate::SnapKey, holder: crate::SnapHolder) -> bool {
        self.rel.snap_has_other_holders(key, holder)
    }

    /// 快照淘汰顺序。
    pub fn snap_victim_order(
        &self,
        protect: &[crate::SnapKey],
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.rel.snap_victim_order(protect)
    }

    /// 快照淘汰顺序（带活跃会话硬保护）。
    pub fn snap_victim_order_scoped(
        &self,
        protect: &[crate::SnapKey],
        active_sessions: &[u64],
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.rel.snap_victim_order_scoped(protect, active_sessions)
    }

    /// **唯一快照受害者选择入口**（store 算顺序/保护，engine 只执行）。
    pub fn select_snap_victim(
        &self,
        key: crate::SnapKey,
        protect: &[crate::SnapKey],
        active_sessions: &[u64],
    ) -> crate::StoreResult<Option<crate::SnapKey>> {
        self.rel.select_snap_victim(key, protect, active_sessions)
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
    pub fn snap_evict_preview(
        &self,
        limit: usize,
    ) -> crate::StoreResult<Vec<crate::SnapEvictPreview>> {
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

    /// **按布局对账本会话的快照库存**（纯账；返回待 engine 执行的释放清单）。
    ///
    /// 为什么要账本自己对账（2026-12-03 规模实测）：引擎只知道自己 `msg_snaps`
    /// 里那几把键；早先几轮拍下、后来被挤出布局的键仍在**账本**里挂着会话
    /// holder ⇒ 快照库存（27 张）与计划（每会话 3 张）对不上，KV 被这批
    /// "计划外资产"挤出。释放动作仍由 engine 执行（设备槽/盘文件）。
    ///
    /// 规则：
    /// - 会话 holder 持有的 `Durable` 快照，键不在 `keep` 里 ⇒ 释放 holder；
    ///   释放后无 holder 的由 engine 走 `release_snap_for_session` 整体出账；
    /// - `Transient` 不动（生成段回滚面，自限）；
    /// - 别的会话/共享 holder 持有的键不在此列（跨会话共享是合法资产）。
    pub fn snap_inventory_excess(
        &self,
        session: u64,
        keep: &[crate::SnapKey],
    ) -> Vec<crate::SnapKey> {
        let keep: std::collections::BTreeSet<crate::SnapKey> = keep.iter().copied().collect();
        self.rel
            .session_snap_keys(session)
            .into_iter()
            .filter(|k| !keep.contains(k))
            .filter(|k| self.rel.snap_durability(*k) == Some(crate::SnapDurability::Durable))
            .collect()
    }

    /// **中断锚点升级**（Transient → Durable；G7 唯一入口）。
    ///
    /// 页中途断开时最后一个完整页边界的状态已过去，不能重拍；但生成段
    /// 往往在那里留了一张 Transient 快照 —— 升级它，而不是丢掉这一整段。
    /// 返回 `false` = 键已不在账（无锚点可救）。
    pub fn promote_snap_durable(&mut self, key: crate::SnapKey, role: crate::SnapRole) -> bool {
        self.rel.promote_snap_durable(key, role)
    }

    /// 重分类并登记会话 holder（A1；carry/reconcile 单源）。
    pub fn reclassify_snap_for_session(
        &mut self,
        session: u64,
        key: crate::SnapKey,
        role: crate::SnapRole,
    ) -> bool {
        self.rel.reclassify_snap_for_session(session, key, role)
    }

    /// 触达快照。
    pub fn touch_snap(&mut self, key: crate::SnapKey) {
        self.rel.touch_snap(key)
    }

    /// 共享快照温度（B4）。
    pub fn snap_temperature(&self, key: crate::SnapKey) -> Option<u64> {
        self.rel.snap_temperature(key)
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
    pub fn abort_snap_onload(&mut self, key: crate::SnapKey) -> crate::StoreResult<()> {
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

    /// 丢快照资产（仅无主/单软 holder；共享/Turn pin 必须 release）。
    pub fn drop_snap_asset(
        &mut self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapAssetDrop> {
        self.rel.drop_snap_asset(key)
    }

    /// A5：制定无副作用 drop 计划。
    pub fn plan_drop_snap(&self, key: crate::SnapKey) -> crate::StoreResult<crate::SnapDropPlan> {
        self.rel.plan_drop_snap(key)
    }

    /// **强制 drop 计划**：设备槽挤兑时丢一张加速面快照腾位。
    pub fn plan_drop_snap_forced(
        &self,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapDropPlan> {
        self.rel.plan_drop_snap_forced(key)
    }

    /// A5：提交 drop 计划。
    pub fn commit_drop_snap(
        &mut self,
        plan: &crate::SnapDropPlan,
    ) -> crate::StoreResult<crate::SnapAssetDrop> {
        self.rel.commit_drop_snap(plan)
    }

    /// 释放一个 holder；最后一个 holder 释放时才真正丢内容。
    pub fn release_snap(
        &mut self,
        holder: crate::SnapHolder,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.rel.release_snap(holder, key)
    }

    /// 释放会话 holder 的糖。
    pub fn release_snap_for_session(
        &mut self,
        session: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.rel.release_snap_for_session(session, key)
    }

    /// 给 turn 加快照硬 pin。
    pub fn pin_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<bool> {
        self.rel.pin_snap_for_turn(turn, key)
    }

    /// 释放 turn 快照硬 pin。
    pub fn release_snap_for_turn(
        &mut self,
        turn: u64,
        key: crate::SnapKey,
    ) -> crate::StoreResult<crate::SnapRelease> {
        self.rel.release_snap_for_turn(turn, key)
    }

    /// 某 turn 当前持有的全部快照键。
    pub fn turn_snap_keys(&self, turn: u64) -> Vec<crate::SnapKey> {
        self.rel.turn_snap_keys(turn)
    }

    /// 是否被指定 turn 硬 pin。
    pub fn snap_has_turn_holder(&self, key: crate::SnapKey, turn: u64) -> bool {
        self.rel.snap_has_turn_holder(key, turn)
    }

    /// 是否被任意 turn 硬 pin。
    pub fn snap_has_any_turn_holder(&self, key: crate::SnapKey) -> bool {
        self.rel.snap_has_any_turn_holder(key)
    }

    /// A5：快照三层账对账。
    pub fn check_snapshot_invariants(&self) -> Vec<String> {
        self.rel.check_snapshot_invariants()
    }

    /// A5：全部快照键与层（engine 设备槽对账用）。
    pub fn snapshot_tiers(&self) -> Vec<(crate::SnapKey, crate::Tier)> {
        self.rel.snapshot_tiers()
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
        if self.sessions.get(session).is_none() {
            return Err(crate::StoreError::Unknown(format!(
                "会话 {session} 不在账，不能登记快照"
            )));
        }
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
