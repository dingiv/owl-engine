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
    ) -> crate::gdn::plan::SnapPlan {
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
    ) -> crate::gdn::plan::SnapPlan {
        let mut layout = self.plan_snap_layout(session, page, tail_at, matched, candidates);
        if page == 0 || required_at == 0 || !required_at.is_multiple_of(page) {
            return layout;
        }
        if layout.points.binary_search(&required_at).is_err() {
            let pos = layout.points.partition_point(|p| *p < required_at);
            layout.points.insert(pos, required_at);
            layout.roles.insert(pos, crate::SnapRole::History);
        }
        let cap = self.core.snap_plan_cfg().session_cap;
        if cap > 0 && layout.points.len() > cap {
            let victim = (0..layout.points.len())
                .find(|&i| {
                    layout.roles[i] == crate::SnapRole::History && layout.points[i] != required_at
                })
                .or_else(|| {
                    (0..layout.points.len()).find(|&i| {
                        layout.roles[i] == crate::SnapRole::Tail && layout.points[i] != required_at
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
    pub(crate) fn plan_snap_layout_over(
        &self,
        session: u64,
        page: usize,
        tail_at: usize,
        matched: usize,
        candidates: &[usize],
        working: Option<(&[usize], &[Option<crate::SnapKey>])>,
    ) -> crate::gdn::plan::SnapPlan {
        if page == 0 {
            return crate::gdn::plan::SnapPlan::default();
        }
        let matched = matched / page * page;
        let tail_at = tail_at / page * page;
        // 执行副本 = 会话账（turn 中未提交的差额由 `matched` 界定：账里超出
        // 匹配前缀的点本轮也不会再经过，按"无键残影"同一规则处理）。
        let chain_tail = self.sessions.get(session).map(|s| s.chain.tail());
        let (points, keys) = match working {
            Some((p, k)) => (p.to_vec(), k.to_vec()),
            None => match self.sessions.get(session) {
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
            .map(|t| self.core.kv_blocks.fork_boundaries(t, page))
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
        let cfg = self.core.snap_plan_cfg();
        let kv_need_blocks: usize = self.sessions.iter().map(|s| s.chain.blocks()).sum();
        let kv_need_bytes = kv_need_blocks.saturating_mul(self.core.kv_blocks.slot_bytes());
        let snap_block = self.core.snapshot.snap_bytes().max(1);
        let shared_bytes = self
            .core
            .kv_blocks
            .host_budget_bytes()
            .saturating_add(self.core.disk.kv_disk_budget_bytes());
        let snap_room_bytes = shared_bytes.saturating_sub(kv_need_bytes);
        let shared_slots = snap_room_bytes / snap_block;
        let total_slots = cfg.device_slots.saturating_add(shared_slots);
        let sessions = self.sessions.len().max(1);
        let budget_slots = if total_slots == 0 {
            0
        } else {
            (total_slots / sessions).max(1)
        };
        self.core
            .plan_snap_layout(&crate::gdn::plan::SnapPlanInput {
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
    /// 5. 逐键纯检查可重分类性（角色/会话 holder 的提交归 `commit_turn_snap_layout`）；
    /// 6. 布局外 Durable 旧键 → `drop_keys`（过滤硬保护面 / 最新 Tail /
    ///    已不在账），engine 只负责按票释放设备槽。
    ///
    /// `offset_carry=false` 时**不出 drop 票**：坐标不可映射的轮次不在这里
    /// 做清账（避免把另一套坐标的键误删）。
    pub(crate) fn plan_turn_snap_layout(
        &self,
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
                    .sessions
                    .get(session)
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
        let working = if input.working.is_some() || (input.offset_carry && input.carry_until > 0) {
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
        // 角色/会话 holder 可重分类性（纯查询；真正改账在 commit）。
        let mut reclassified = 0usize;
        let mut reclass_miss = 0usize;
        for slot in keys.iter_mut() {
            let Some(key) = *slot else { continue };
            if self.core.snapshot.state.snap_reclassifiable(key) {
                reclassified += 1;
            } else {
                *slot = None;
                reclass_miss += 1;
            }
        }
        // 布局外 Durable 旧键：store 出票，engine 只执行释放。
        let mut drop_keys = Vec::new();
        if input.offset_carry {
            let keep: Vec<crate::SnapKey> = keys.iter().flatten().copied().collect();
            let protected = self.protected_snaps_for_drop(session);
            let latest_tail = self.sessions.latest_tail_snap();
            for key in self.core.snapshot.snap_inventory_excess(session, &keep) {
                if protected.contains(&key) {
                    continue;
                }
                if latest_tail == Some(key) {
                    continue;
                }
                if self.core.snapshot.state.locate(key).is_none() {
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

    /// **活跃 turn 的快照布局重算**：从 store 自持的 active 布局读取执行副本，
    /// 算出目标布局与 drop 票。engine 只执行设备释放，随后调用
    /// `commit_active_turn_snap_layout` 把结果写回 store。
    pub fn reconcile_active_turn_snap_layout(
        &mut self,
        turn: u64,
        session: u64,
        page: usize,
        prompt_end: usize,
        matched: usize,
    ) -> crate::StoreResult<TurnSnapLayout> {
        let (old_points, old_keys, old_tail, reuse_anchor) = self
            .turn_gate
            .active
            .iter()
            .find(|a| a.turn == turn)
            .map(|a| {
                (
                    a.msg_snaps.clone(),
                    a.msg_snap_keys.clone(),
                    a.last_snap
                        .and_then(|key| a.last_snap_at.map(|at| (at, key))),
                    a.reuse_snap
                        .zip(a.reuse_snap_at)
                        .filter(|(_, at)| *at > 0)
                        .map(|(key, at)| (at, key)),
                )
            })
            .ok_or_else(|| {
                crate::StoreError::Invariant(format!(
                    "reconcile_active_turn_snap_layout: 活跃 turn {turn} 不在账"
                ))
            })?;
        let active_session = self
            .turn_gate
            .active
            .iter()
            .find(|a| a.turn == turn)
            .map(|a| a.session)
            .unwrap_or(0);
        if active_session != session {
            return Err(crate::StoreError::Invariant(format!(
                "reconcile_active_turn_snap_layout: turn {turn} 会话不符 active={active_session} 请求={session}"
            )));
        }
        let tail_at = old_tail
            .map(|(at, _)| at)
            .filter(|at| *at > prompt_end)
            .unwrap_or(prompt_end);
        self.apply_turn_snap_layout(
            session,
            &TurnSnapLayoutInput {
                page,
                tail_at,
                matched,
                candidates: &old_points,
                working: Some((&old_points, &old_keys)),
                old_tail,
                reuse_anchor,
                // turn 末的执行副本坐标就是本 turn 自己的坐标，可映射。
                offset_carry: true,
                carry_until: 0,
            },
        )
    }

    /// **提交快照布局**：把 `plan_turn_snap_layout` 选中的键重分类到会话
    /// holder/角色。`plan_*` 自身零副作用；engine 拿到计划后调用本方法改账。
    ///
    /// 校验三列等长；若计划后某键消失/变 Transient，会从 `layout.keys`
    /// 清掉并计入实际 miss（不留下“计划说在、账上无”的半态）。
    pub(crate) fn commit_turn_snap_layout(
        &mut self,
        session: u64,
        layout: &mut TurnSnapLayout,
    ) -> crate::StoreResult<()> {
        if layout.points.len() != layout.roles.len() || layout.points.len() != layout.keys.len() {
            return Err(crate::StoreError::Invariant(format!(
                "commit_turn_snap_layout: 三列不等长 points={} roles={} keys={}",
                layout.points.len(),
                layout.roles.len(),
                layout.keys.len()
            )));
        }
        let mut reclassified = 0usize;
        let mut reclass_miss = 0usize;
        for (i, slot) in layout.keys.iter_mut().enumerate() {
            let Some(key) = *slot else { continue };
            if self
                .core
                .snapshot
                .state
                .reclassify_snap_for_session(session, key, layout.roles[i])
            {
                reclassified += 1;
            } else {
                *slot = None;
                reclass_miss += 1;
            }
        }
        layout.reclassified = reclassified;
        layout.reclass_miss = reclass_miss;
        Ok(())
    }

    /// **一次应用 turn 快照布局**：plan + commit 收口成一个 Store 动词。
    ///
    /// engine 只提供生命周期事实，拿到的是已落账后的布局（角色/会话 holder
    /// 已重分类、残影键已从 `keys` 清掉），不再自己调 plan 再 commit。
    pub fn apply_turn_snap_layout(
        &mut self,
        session: u64,
        input: &TurnSnapLayoutInput<'_>,
    ) -> crate::StoreResult<TurnSnapLayout> {
        let mut layout = self.plan_turn_snap_layout(session, input)?;
        // **显式 session 被换内容（重绑）**：旧布局键不能作为 drop 票立刻物理丢弃
        // —— 旧内容仍在内容树里，其他请求按内容命中时仍需要旧分支的快照作为恢复点。
        // 这里只摘旧会话 holder（降为无主 History，交给淘汰策略），新布局随后重新
        // 登记；正常同会话续写（carry_until ≥ old_tail_at）仍按原 drop 票清理。
        let old_tail_at = self.sessions.get(session).and_then(|s| s.tail_at).unwrap_or(0);
        // 模板尾部（assistant 起手等）本来就会在下一轮文本扩展时变化：
        // 公共前缀比旧的页对齐尾点少几到十几 token 属正常续写，不是换内容。
        // 只有公共前缀离旧尾点超过一页，才算真正的 session 内容重绑。
        let content_rebind = input.working.is_none()
            && input.offset_carry
            && old_tail_at > 0
            && old_tail_at > input.carry_until.saturating_add(input.page.max(1));
        if content_rebind {
            layout.drop_keys.clear();
            self.core.snapshot.state.detach_session(session);
        }
        self.commit_turn_snap_layout(session, &mut layout)?;
        Ok(layout)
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
        self.core
            .register_snap_captured(key, bytes, durability, session, depth, role)
    }
}
