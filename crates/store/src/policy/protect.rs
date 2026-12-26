//! **保护面 / 会话淘汰排序的唯一产地**（2026-12-16 用户裁决）。
//!
//! engine 只报 turn / 请求事实；哪些 block/snapshot 被钉住、冷会话按什么
//! 顺序过期、过期锚点取哪张快照，全部由 store 在这里决定。
//!
//! **active/queued turn 运行态归 engine**：`protect_*` 接收只读的
//! [`crate::ActiveTurnAssetFacts`] / [`crate::QueuedTurnAssetFacts`] 事实，
//! 保护名单、排序与回收策略仍在 store 内决定。

use super::super::*;

impl Store {
    /// 保护面最终收口：排序/去重 + 只把实际在账的快照边界加入保护链。
    fn finalize_protect(
        &self,
        chains: &mut Vec<crate::ChainHash>,
        snaps: &mut Vec<crate::SnapKey>,
        active_sessions: &mut Vec<u64>,
    ) {
        snaps.sort_unstable();
        snaps.dedup();
        chains.extend(
            snaps
                .iter()
                .filter(|k| self.core.snapshot.state.locate(**k).is_some())
                .map(|k| k.boundary()),
        );
        chains.sort_unstable();
        chains.dedup();
        active_sessions.sort_unstable();
        active_sessions.dedup();
    }

    /// **准入保护钩子**：engine 只报请求事实；保护名单与规则在 store。
    pub fn protect_admission(
        &self,
        page: usize,
        prefix_cache: bool,
        turn: u64,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> crate::StoreResult<crate::Protected> {
        self.plan_protect(
            page,
            prefix_cache,
            (turn != 0).then_some(turn),
            Vec::new(),
            Vec::new(),
            false,
            0,
            None,
            active,
            queued,
        )
    }

    /// **保洁保护钩子**：engine 只报需求来源与 turn 事实；最近/空闲锚点与
    /// Idle 语义由 store 自己追加。
    pub fn protect_housekeeping(
        &self,
        page: usize,
        prefix_cache: bool,
        turn: Option<u64>,
        need_why: crate::tier::hooks::NeedWhy,
        extra_snaps: &[crate::SnapKey],
        snap_capacity: usize,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> crate::StoreResult<crate::Protected> {
        let use_prefix = need_why != crate::tier::hooks::NeedWhy::Idle;
        self.plan_protect(
            page,
            prefix_cache,
            if use_prefix { turn } else { None },
            Vec::new(),
            extra_snaps.to_vec(),
            true,
            snap_capacity,
            Some(need_why),
            active,
            queued,
        )
    }

    /// **启动/回灌面保护钩子**：只保护 busy 会话事实 + 显式额外链/快照。
    pub fn protect_busy(
        &self,
        extra_chains: &[crate::ChainHash],
        extra_snaps: &[crate::SnapKey],
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> crate::StoreResult<crate::Protected> {
        self.plan_protect(
            0,
            false,
            None,
            extra_chains.to_vec(),
            extra_snaps.to_vec(),
            false,
            0,
            None,
            active,
            queued,
        )
    }

    /// **受保护面**（KV 链块 + 快照键）：由 store 根据会话账与自持 turn 事实计算。
    #[allow(clippy::too_many_arguments)]
    fn plan_protect(
        &self,
        page: usize,
        prefix_cache: bool,
        queued_turn: Option<u64>,
        extra_chains: Vec<crate::ChainHash>,
        extra_snaps: Vec<crate::SnapKey>,
        latest_snaps: bool,
        idle_snap_capacity: usize,
        need_why: Option<crate::tier::hooks::NeedWhy>,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> crate::StoreResult<crate::Protected> {
        let mut chains: Vec<crate::ChainHash> = extra_chains;
        let mut snaps: Vec<crate::SnapKey> = extra_snaps;
        let mut active_sessions: Vec<u64> = Vec::new();

        // active turn：当前会话链 + 本 turn 自己的快照布局键/last/reuse。
        for f in active {
            active_sessions.push(f.session);
            if let Some(s) = self.sessions.get(f.session) {
                chains.extend(s.block_hashes.iter().copied());
            }
            snaps.extend(f.msg_snap_keys.iter().flatten().copied());
            snaps.extend(f.last_snap);
            snaps.extend(f.reuse_snap);
        }
        // queued turn：同样按各自当前布局键保护；另外它们都属于 busy 会话。
        for f in queued {
            active_sessions.push(f.session);
            if need_why == Some(crate::tier::hooks::NeedWhy::Idle) {
                if let Some(s) = self.sessions.get(f.session) {
                    chains.extend(s.block_hashes.iter().copied());
                }
            }
            snaps.extend(f.msg_snap_keys.iter().flatten().copied());
        }
        if need_why == Some(crate::tier::hooks::NeedWhy::Idle) {
            chains.extend(self.sessions.recent_session_chain());
        }

        // 当前请求的前缀匹配：store 自己查内容树/会话账（自持 queued 事实）。
        if prefix_cache && page > 0 {
            if let Some(q) = queued_turn.and_then(|turn| queued.iter().find(|q| q.turn == turn)) {
                if !q.prompt_ids.is_empty() {
                    if q.deletion_first_a.is_some() || !q.deletion_ranges.is_empty() {
                        // 删图轮只保护 leave-gap 真正会复用的旧页（前缀 + 幸存
                        // suffix）和恢复点快照；保护面在入队时预计算，运行时不再
                        // 读会话 tokens/positions。
                        if !q.protect_leave_gap_chains.is_empty() || q.protect_leave_gap_snap.is_some() {
                            chains.extend(q.protect_leave_gap_chains.iter().copied());
                            snaps.extend(q.protect_leave_gap_snap);
                        } else if let Some(s) = self.sessions.get(q.session) {
                            let n = s.block_hashes.len().min(q.session_common_tokens / page);
                            chains.extend(s.block_hashes[..n].iter().copied());
                        }
                    } else if q.positions_gap {
                        if let Some(s) = self.sessions.get(q.session) {
                            let n = s.block_hashes.len().min(q.session_common_tokens / page);
                            chains.extend(s.block_hashes[..n].iter().copied());
                        }
                    } else {
                        let (hit, recall) = self.core.lookup_prefix_tagged(&q.prompt_ids, &q.tags)?;
                        // 只保护**真正可复用的前缀面**（reuse_face 已按快照/载体裁剪）。
                        // 旧实现用 hit.matched_blocks：快照缺失/复用面被裁到 0 时仍把整条
                        // 命中链钉住，准入又按全量 prompt+max_new 预留 ⇒ 池被死锁成
                        // no_memory/hardware_capacity（195K Pi agent 现场）。
                        let (m, _) = self.core.reuse_face(
                            &hit,
                            &recall,
                            q.prompt_ids.len(),
                            page.max(1),
                        );
                        let n = m.min(hit.hashes.len());
                        chains.extend(hit.hashes[..n].iter().copied());
                    }
                }
            }
        }

        // housekeeping 面：最近 Tail/持久锚点 + 空闲会话持久锚点。
        if latest_snaps {
            snaps.extend(self.sessions.latest_tail_snap());
            snaps.extend(self.sessions.latest_persistent_snap());
        }
        if idle_snap_capacity > 0 {
            let cap = idle_snap_capacity.saturating_sub(1);
            if cap > 0 {
                let busy: std::collections::HashSet<u64> =
                    active_sessions.iter().copied().collect();
                snaps.extend(self.idle_persistent_snaps(&busy, cap));
            }
        }
        self.finalize_protect(&mut chains, &mut snaps, &mut active_sessions);
        Ok(crate::Protected {
            chains,
            snaps,
            active_sessions,
        })
    }

    /// 给已由 store 生成的保护面追加 housekeeping 锚点（最近 Tail/持久 +
    /// 空闲会话持久锚点）及其边界块；engine 不持块名单。
    pub fn augment_housekeeping_protect(
        &self,
        protect: &mut crate::Protected,
        extra_snaps: &[crate::SnapKey],
        snap_capacity: usize,
    ) -> crate::StoreResult<()> {
        let mut snaps = protect.snaps.clone();
        snaps.extend_from_slice(extra_snaps);
        snaps.extend(self.sessions.latest_tail_snap());
        snaps.extend(self.sessions.latest_persistent_snap());
        if snap_capacity > 0 {
            let cap = snap_capacity.saturating_sub(1);
            if cap > 0 {
                let busy: std::collections::HashSet<u64> =
                    protect.active_sessions.iter().copied().collect();
                snaps.extend(self.idle_persistent_snaps(&busy, cap));
            }
        }
        let mut chains = protect.chains.clone();
        self.finalize_protect(&mut chains, &mut snaps, &mut protect.active_sessions);
        protect.snaps = snaps;
        protect.chains = chains;
        Ok(())
    }

    /// 最近使用优先保留的空闲会话持久快照（tie 按 id）。
    fn idle_persistent_snaps(
        &self,
        busy: &std::collections::HashSet<u64>,
        cap: usize,
    ) -> Vec<crate::SnapKey> {
        let mut idle: Vec<(u64, u64, crate::SnapKey)> = self
            .sessions
            .iter()
            .filter(|s| !busy.contains(&s.id) && s.history_len > 0)
            .filter_map(|s| {
                self.core
                    .session_persistent_snap_at(s.id)
                    .map(|(_, k)| (s.id, s.last_use, k))
            })
            .collect();
        idle.sort_by_key(|(id, use_tick, _)| (std::cmp::Reverse(*use_tick), *id));
        idle.into_iter().take(cap).map(|(_, _, k)| k).collect()
    }

    /// **快照槽选受害者保护面**：本次操作相关键 + 活跃 turn 当前恢复点 +
    /// 按 LRU 留出 headroom 的空闲会话持久锚点。engine 只做槽映射/换页，
    /// 不再自己遍历 active turn 或排 idle 锚点。
    pub fn protect_snapshot_slot(
        &self,
        extra_snaps: &[crate::SnapKey],
        snap_capacity: usize,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> Vec<crate::SnapKey> {
        let mut protect = extra_snaps.to_vec();
        let state = &self.core.snapshot.state;
        // GPU 槽已锁死的张数 = 共享（多 holder，进不了淘汰序）+ 任一 Turn pin。
        // 旧算式只扣 `active_last`，漏掉共享快照；4 槽档下「2 活跃 Tail + 1 共享
        // 前缀 + 1 空闲尾快照」会把最后一张也保护掉 ⇒ 淘汰序为空 ⇒ 新 Tail/History
        // 捕获永久 Skip（实测两路 agent 多轮 cached_tokens 卡死在旧锚点）。
        for f in active {
            if let Some(key) = f.last_snap {
                if !protect.contains(&key) {
                    protect.push(key);
                }
            }
        }
        let locked_on_gpu = state.snap_locked_in_tier(Tier::Gpu);
        // 已占用的保护键按**实际在 GPU 的数量**扣除（含带 Turn holder 的活跃
        // last_snap）：旧式只数「无 Turn holder」的那部分，会把活跃图锚点
        // 和 idle 锚点叠加保护到超过设备槽数，结果新会话的 Tail/图前锚点
        // 永远拿不到槽 ⇒ 前缀缓存退化到 density 锚点（实测 TTFT 5-6s）。
        let protected_on_gpu = protect
            .iter()
            .filter(|k| state.locate(**k) == Some(Tier::Gpu))
            .count();
        let cap = snap_capacity.saturating_sub(1 + locked_on_gpu + protected_on_gpu);
        if cap > 0 {
            let busy: std::collections::HashSet<u64> = active
                .iter()
                .map(|f| f.session)
                .chain(queued.iter().map(|f| f.session))
                .collect();
            for key in self.idle_persistent_snaps(&busy, cap) {
                if !protect.contains(&key) {
                    protect.push(key);
                }
            }
        }
        protect
    }

    /// **快照槽硬保护键**：本次目标键 + 显式额外键 + 所有活跃 turn 当前恢复点。
    pub fn snapshot_slot_hard_snaps(
        &self,
        key: crate::SnapKey,
        extra_snaps: &[crate::SnapKey],
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
    ) -> Vec<crate::SnapKey> {
        let mut hard = vec![key];
        hard.extend_from_slice(extra_snaps);
        for f in active {
            if let Some(k) = f.last_snap {
                if !hard.contains(&k) {
                    hard.push(k);
                }
            }
        }
        hard
    }

    /// **过期锚点**（store 唯一判据：状态账 durable 与布局可复用 Tail 取较深者）。
    pub(crate) fn session_evict_anchor(&self, session: u64) -> Option<(usize, crate::SnapKey)> {
        let state = self.core.session_persistent_snap_at(session);
        let layout = self.sessions.latest_reusable_snap_at(session);
        match (state, layout) {
            (Some(a), Some(b)) => Some(if b.0 > a.0 { b } else { a }),
            (Some(a), None) => Some(a),
            (None, b) => b,
        }
    }

    /// **在飞 turn 仍依赖的快照键**（store 自持 turn 事实）。
    ///
    /// capture/restore 早于本 turn 的 KV 链发布：这些键的边界暂时不在树里
    /// 是正常中间态（设计 §3.4），不是配对失守的孤儿；对账/收口必须等
    /// turn 终局（`note_turn_finished` + Release）之后才允许强制作废。
    pub(crate) fn live_turn_snap_keys(
        &self,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
    ) -> std::collections::BTreeSet<crate::SnapKey> {
        let mut out = std::collections::BTreeSet::new();
        for f in active {
            out.extend(f.msg_snap_keys.iter().flatten().copied());
            out.extend(f.last_snap);
            out.extend(f.reuse_snap);
            out.extend(self.core.snapshot.state.turn_snap_keys(f.turn));
        }
        out
    }

    /// **其它在飞 turn 依赖的快照键**（store 自持 turn 事实）。
    pub fn protected_snaps_for_drop(
        &self,
        victim_session: u64,
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> std::collections::HashSet<crate::SnapKey> {
        let mut out = std::collections::HashSet::new();
        for f in active {
            if f.session == victim_session {
                continue;
            }
            out.extend(f.msg_snap_keys.iter().flatten().copied());
            out.extend(f.last_snap);
            out.extend(f.reuse_snap);
        }
        for f in queued {
            if f.session == victim_session {
                continue;
            }
            out.extend(f.msg_snap_keys.iter().flatten().copied());
        }
        out
    }

    /// **会话当前链尾内容身份**（store 用自有会话账 + 标签公式计算）。
    pub(crate) fn session_tail_hash(&self, session: u64, page: usize) -> Option<crate::ChainHash> {
        if page == 0 {
            return None;
        }
        let s = self.sessions.get(session)?;
        let full = s.history_len / page;
        if full == 0 {
            return None;
        }
        s.block_hashes.get(full - 1).copied()
    }

    /// **冷会话顺序/打分**（store 唯一产地）：返回按 store 分数排好的会话事实。
    pub(crate) fn rank_cold_sessions(
        &self,
        busy: &std::collections::HashSet<u64>,
        protect_session: Option<u64>,
        page: usize,
    ) -> Vec<ColdSessionRank> {
        let mut out: Vec<ColdSessionRank> =
            self.sessions
                .iter()
                .filter(|s| !busy.contains(&s.id) && protect_session != Some(s.id))
                .map(|s| {
                    let tail = if page > 0 && s.history_len / page > 0 {
                        self.session_tail_hash(s.id, page)
                    } else {
                        None
                    };
                    ColdSessionRank {
                        session: s.id,
                        last_use: s.last_use,
                        anchor: self.session_evict_anchor(s.id),
                        tokens_len: s.history_len,
                        snap_count: self.core.snapshot.state.session_snap_keys(s.id).len(),
                        has_device: s.block_hashes.iter().any(|h| {
                            matches!(self.core.carrier_of(*h), Ok(crate::Carrier::Device(_)))
                        }),
                        chain_blocks: s.block_hashes.len(),
                        tail,
                        device_span: tail
                            .map(|t| self.core.kv_blocks.droppable_tail_span(t))
                            .unwrap_or(0),
                    }
                })
                .collect();
        out.sort_by_key(|r| (r.last_use, r.session));
        out
    }

    /// **保护链展开**：把 busy 会话（active/queued）的当前链加入保护面。
    pub fn protected_chains_for_turns(
        &self,
        extra: &[crate::ChainHash],
        extra_sessions: &[u64],
        active: &[crate::session::ActiveTurnAssetFacts<'_>],
        queued: &[crate::session::QueuedTurnAssetFacts<'_>],
    ) -> Vec<crate::ChainHash> {
        let mut out = extra.to_vec();
        for sid in active
            .iter()
            .map(|f| f.session)
            .chain(queued.iter().map(|f| f.session))
            .chain(extra_sessions.iter().copied())
        {
            if let Some(s) = self.sessions.get(sid) {
                out.extend(s.block_hashes.iter().copied());
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}
