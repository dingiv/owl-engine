//! **保护面 / 会话淘汰排序的唯一产地**（2026-12-16 用户裁决）。
//!
//! engine 只报 turn / 请求事实；哪些 block/snapshot 被钉住、冷会话按什么
//! 顺序过期、过期锚点取哪张快照，全部由 store 在这里决定。

use super::super::*;
use super::{ProtectInput, ProtectPromptFact, ProtectTurnFact};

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

    /// **准入保护钩子**：engine 只报 turn/请求事实；保护名单与规则在 store。
    pub fn protect_admission(
        &self,
        page: usize,
        prefix_cache: bool,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        queued_prompt: Option<ProtectPromptFact<'_>>,
    ) -> crate::StoreResult<crate::Protected> {
        let input = ProtectInput {
            page,
            prefix_cache,
            active: active.to_vec(),
            queued: queued.to_vec(),
            queued_prompt,
            extra_chains: Vec::new(),
            extra_snaps: Vec::new(),
            latest_snaps: false,
            idle_snap_capacity: 0,
            need_why: None,
        };
        self.plan_protect(&input)
    }

    /// **保洁保护钩子**：engine 只报需求来源与 turn 事实；最近/空闲锚点与
    /// Idle 语义由 store 自己追加。
    #[allow(clippy::too_many_arguments)]
    pub fn protect_housekeeping(
        &self,
        page: usize,
        prefix_cache: bool,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        queued_prompt: Option<ProtectPromptFact<'_>>,
        need_why: crate::hooks::NeedWhy,
        extra_snaps: &[crate::SnapKey],
        snap_capacity: usize,
    ) -> crate::StoreResult<crate::Protected> {
        let use_prefix = need_why != crate::hooks::NeedWhy::Idle;
        let input = ProtectInput {
            page,
            prefix_cache,
            active: active.to_vec(),
            queued: queued.to_vec(),
            queued_prompt: if use_prefix { queued_prompt } else { None },
            extra_chains: Vec::new(),
            extra_snaps: extra_snaps.to_vec(),
            latest_snaps: true,
            idle_snap_capacity: snap_capacity,
            need_why: Some(need_why),
        };
        self.plan_protect(&input)
    }

    /// **启动/回灌面保护钩子**：只保护 busy 会话事实 + 显式额外链/快照。
    pub fn protect_busy(
        &self,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        extra_chains: &[crate::ChainHash],
        extra_snaps: &[crate::SnapKey],
    ) -> crate::StoreResult<crate::Protected> {
        let input = ProtectInput {
            page: 0,
            prefix_cache: false,
            active: active.to_vec(),
            queued: queued.to_vec(),
            queued_prompt: None,
            extra_chains: extra_chains.to_vec(),
            extra_snaps: extra_snaps.to_vec(),
            latest_snaps: false,
            idle_snap_capacity: 0,
            need_why: None,
        };
        self.plan_protect(&input)
    }

    /// **受保护面**（KV 链块 + 快照键）：由 store 根据会话账与 turn 事实计算。
    fn plan_protect(&self, input: &ProtectInput<'_>) -> crate::StoreResult<crate::Protected> {
        let mut chains: Vec<crate::ChainHash> = input.extra_chains.clone();
        let mut snaps: Vec<crate::SnapKey> = input.extra_snaps.clone();
        let mut active_sessions: Vec<u64> = Vec::new();

        // active turn：当前会话链 + 本 turn 自己的快照布局键/last/reuse。
        for f in &input.active {
            active_sessions.push(f.session);
            if let Some(s) = self.sessions.get(f.session) {
                chains.extend(s.block_hashes.iter().copied());
            }
            snaps.extend(f.msg_snap_keys.iter().flatten().copied());
            snaps.extend(f.last_snap);
            snaps.extend(f.reuse_snap);
        }
        // queued turn：同样按各自当前布局键保护；另外它们都属于 busy 会话。
        for f in &input.queued {
            active_sessions.push(f.session);
            if input.need_why == Some(crate::hooks::NeedWhy::Idle) {
                if let Some(s) = self.sessions.get(f.session) {
                    chains.extend(s.block_hashes.iter().copied());
                }
            }
            snaps.extend(f.msg_snap_keys.iter().flatten().copied());
            snaps.extend(f.last_snap);
            snaps.extend(f.reuse_snap);
        }
        if input.need_why == Some(crate::hooks::NeedWhy::Idle) {
            chains.extend(self.sessions.recent_session_chain());
        }

        // 当前请求的前缀匹配：store 自己查内容树/会话账。
        if input.prefix_cache && input.page > 0 {
            if let Some(q) = &input.queued_prompt {
                if !q.prompt_ids.is_empty() {
                    if q.deletion_first_a.is_some() || !q.deletion_ranges.is_empty() {
                        // 删图轮只保护 leave-gap 真正会复用的旧页（前缀 + 幸存
                        // suffix）和恢复点快照；不再整条旧链全保护——否则准入
                        // 把旧链与新链双算，长上下文必撞 hardware_capacity。
                        if let Some(plan) = self.leave_gap_reuse_plan(
                            q.session,
                            q.prompt_ids,
                            q.deletion_ranges,
                            input.page,
                        ) {
                            chains.extend(plan.hashes);
                            snaps.extend(plan.restore_snap);
                        } else if let Some(s) = self.sessions.get(q.session) {
                            // 无可用恢复点：只保护删点前的公共前缀（保守）。
                            let common = s
                                .tokens
                                .iter()
                                .zip(q.prompt_ids.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            let n = s.block_hashes.len().min(common / input.page);
                            chains.extend(s.block_hashes[..n].iter().copied());
                        }
                    } else if q.positions_gap {
                        if let Some(s) = self.sessions.get(q.session) {
                            let common = s
                                .tokens
                                .iter()
                                .zip(q.prompt_ids.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            let n = s.block_hashes.len().min(common / input.page);
                            chains.extend(s.block_hashes[..n].iter().copied());
                        }
                    } else {
                        let tags = crate::session::block_tags_pos(
                            q.prompt_ids.len(),
                            input.page,
                            q.img_spans,
                            q.positions,
                        );
                        let (hit, _) = self.core.lookup_prefix_tagged(q.prompt_ids, &tags)?;
                        let n = hit.matched_blocks.min(hit.hashes.len());
                        chains.extend(hit.hashes[..n].iter().copied());
                    }
                }
            }
        }

        // housekeeping 面：最近 Tail/持久锚点 + 空闲会话持久锚点。
        if input.latest_snaps {
            snaps.extend(self.sessions.latest_tail_snap());
            snaps.extend(self.sessions.latest_persistent_snap());
        }
        if input.idle_snap_capacity > 0 {
            let cap = input.idle_snap_capacity.saturating_sub(1);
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
            .filter(|s| !busy.contains(&s.id) && !s.tokens.is_empty())
            .filter_map(|s| {
                self.core
                    .session_persistent_snap_at(s.id)
                    .map(|(_, k)| (s.id, s.last_use, k))
            })
            .collect();
        idle.sort_by_key(|(id, use_tick, _)| (std::cmp::Reverse(*use_tick), *id));
        idle.into_iter().take(cap).map(|(_, _, k)| k).collect()
    }

    /// **过期锚点**（store 唯一判据：状态账 durable 与布局可复用 Tail 取较深者）。
    pub fn session_evict_anchor(&self, session: u64) -> Option<(usize, crate::SnapKey)> {
        let state = self.core.session_persistent_snap_at(session);
        let layout = self.sessions.latest_reusable_snap_at(session);
        match (state, layout) {
            (Some(a), Some(b)) => Some(if b.0 > a.0 { b } else { a }),
            (Some(a), None) => Some(a),
            (None, b) => b,
        }
    }

    /// **其它在飞 turn 依赖的快照键**（engine 只报 turn 布局事实）。
    pub fn protected_snaps_for_drop(
        &self,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        victim_session: u64,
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

    /// **会话前缀是否覆盖至少一页**（engine 只拿来问 store；判据由 store 定）。
    pub fn session_prefix_covers_page(
        &self,
        session: u64,
        prompt_ids: &[u32],
        page: usize,
    ) -> bool {
        if page == 0 {
            return false;
        }
        self.sessions.get(session).is_some_and(|s| {
            let common = s
                .tokens
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            common >= page
        })
    }

    /// **会话当前链尾内容身份**（store 用自有会话账 + 标签公式计算）。
    pub fn session_tail_hash(&self, session: u64, page: usize) -> Option<crate::ChainHash> {
        if page == 0 {
            return None;
        }
        let s = self.sessions.get(session)?;
        let full = s.tokens.len() / page;
        if full == 0 {
            return None;
        }
        let tags = crate::session::block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions);
        self.tail_hash_tagged(&s.tokens, full, &tags)
    }

    /// **冷会话顺序/打分**（store 唯一产地）：返回按 store 分数排好的会话事实。
    ///
    /// engine 只按此序执行，不再持有 `lru_victim_excluding` 或本地排序/筛选。
    pub fn rank_cold_sessions(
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
                    let tail = if page > 0 && s.tokens.len() / page > 0 {
                        self.session_tail_hash(s.id, page)
                    } else {
                        None
                    };
                    ColdSessionRank {
                        session: s.id,
                        last_use: s.last_use,
                        anchor: self.session_evict_anchor(s.id),
                        tokens_len: s.tokens.len(),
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
    /// engine 只传事实（额外链 + turn 列表），不再自己枚举会话 `block_hashes`。
    pub fn protected_chains_for_turns(
        &self,
        extra: &[crate::ChainHash],
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        extra_sessions: &[u64],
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
