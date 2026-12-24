//! **turn 起点前缀复用规划**（Phase 1.3：自 Store `session/ingress.rs` 迁回 engine）。
//!
//! 规划所需的内容/位置事实与运行态归 engine；Store 只提供存储资产查询与
//! 落账原语（内容树查询/复用面裁剪/前缀落账/链触达）。

use owl_iface::contract::{DeviceClient, ModelError};
use owl_store::{ChainHash, SnapKey, Tier};
use owl_store::protocol::{Pos3, ImgSpan};

use crate::engine::Engine;

/// 回缩臂（新 prompt 比会话账短）的模板尾部容差（token）。
pub(crate) const TRUNCATION_TAIL_TOLERANCE: usize = 16;

type Result<T> = std::result::Result<T, ModelError>;

/// 无键请求的会话身份解析结果。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdleSessionLookup {
    /// 命中的空闲会话（含命中方式）。
    pub(crate) hit: Option<IdleSessionHit>,
    /// 最长公共前缀候选，但其历史不是本 prompt 的逐 token 前缀（guard 失配）。
    pub(crate) guard_failed: Option<(u64, usize)>,
    /// 空闲会话数（诊断日志用）。
    pub(crate) idle_sessions: usize,
}

/// 命中的空闲会话。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdleSessionHit {
    pub(crate) session: u64,
    pub(crate) matched: usize,
    pub(crate) via_text_only: bool,
}

/// **turn 起点前缀查询回执**：命中候选 + 复用面裁剪 + 状态域事实同源一次返回。
pub(crate) struct TurnPrefixStartPlan {
    /// 命中块内容身份。
    pub(crate) hit_hashes: Vec<ChainHash>,
    /// 命中块载体槽（None = Host/Disk 待回灌）。
    pub(crate) hit_slots: Vec<Option<u32>>,
    /// 命中块数（== hit_hashes.len()）。
    pub(crate) matched_blocks: usize,
    /// 快照域召回层（None = 无状态域/无命中）。
    pub(crate) snap_tier: Option<Tier>,
    /// 本次是否走 gapped/session-local 语义。
    pub(crate) positioned: bool,
    /// `reuse_face` 裁剪后的块数（末块对齐 + 快照在场 + 载体校验）。
    pub(crate) reuse_blocks: usize,
    /// 状态域是否无状态（纯 attention 模型）。
    pub(crate) state_free: bool,
}

/// **turn 起点前缀复用计划**（engine 只执行回灌/落表）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurnLazySeed {
    pub(crate) sink_blocks: usize,
    pub(crate) recent_tokens: usize,
    pub(crate) cached_len: usize,
    pub(crate) blocks: Vec<ChainHash>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurnPrefixReusePlan {
    /// 可复用 token 数（页对齐）。
    pub(crate) cached_len: usize,
    /// 需要恢复的 GDN 快照键（无状态模型为 None）。
    pub(crate) restore_key: Option<SnapKey>,
    /// 起点待回灌的宿主/盘块（块表下标 + 内容身份）。
    pub(crate) pending_loads: Vec<(usize, ChainHash)>,
    /// 懒回灌视图种子（None = 全量回灌）。
    pub(crate) lazy: Option<TurnLazySeed>,
    /// 计划要求重置旧会话链（无复用/非 paged）。
    reset_session: bool,
    /// 计划要求写入的新会话前缀（实际采用后落账）。
    apply: Option<TurnPrefixApply>,
}

struct PrefixCandidate {
    hit_hashes: Vec<ChainHash>,
    hit_slots: Vec<Option<u32>>,
    matched_blocks: usize,
    snap_tier: Option<Tier>,
    positioned: bool,
    reuse_blocks: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TurnPrefixApply {
    m: usize,
    table: Vec<u32>,
    hashes: Vec<ChainHash>,
    tail: ChainHash,
}

/// 余量里的安全边（页；与命中面裁剪/懒沉门槛同一单源）。
pub(crate) const RECLAIM_SAFETY_PAGES: usize = 8;

/// **池回收余量（页）**：懒沉门槛与命中面裁剪必须同源。
pub(crate) fn reclaim_margin(chunk_pages: usize) -> usize {
    chunk_pages.max(1) + RECLAIM_SAFETY_PAGES
}

/// **前缀命中面是否需要按池余量裁剪**（纯函数，单源；Phase 1.3 随规划迁 engine）。
pub(crate) fn prefix_hit_needs_cap(
    lazy_stage: bool,
    m_raw: usize,
    max_hit: usize,
    prompt_pages: usize,
    cap: usize,
) -> bool {
    !lazy_stage && m_raw > max_hit && prompt_pages > cap
}

/// **懒回灌待回灌项的下标判据**（纯函数；单源）。
#[inline]
pub(crate) fn lazy_pending_keep(i: usize, m: usize, sink_blocks: usize, recent_lo: usize) -> bool {
    i < m && (i < sink_blocks || i >= recent_lo)
}

impl<D: DeviceClient> Engine<D> {
    /// 无键请求会话身份解析：完整前缀 + 历史 guard + 文本投影兜底。
    ///
    /// 身份匹配/guard 属 engine 请求前缀规划；Store 只提供会话资产视图
    /// （块身份/快照/图像边界等），不拥有匹配策略。
    pub(crate) fn resolve_idle_session(
        &self,
        prompt: &[u32],
        page: usize,
        busy: &std::collections::HashSet<u64>,
        prompt_boundaries: &std::collections::HashMap<u64, usize>,
        projected_text: Option<&[u32]>,
    ) -> IdleSessionLookup {
        let ids = self.session_runtime.ids();
        let idle_sessions = ids.iter().filter(|id| !busy.contains(id)).count();
        let min_tokens = page.max(1);
        let mut guard_failed = None;
        let mut best: Option<(u64, usize, u64, bool)> = None;
        for id in &ids {
            if busy.contains(id) {
                continue;
            }
            let Ok(view) = self.store.session_view(*id) else {
                continue;
            };
            let tokens = self.session_runtime.tokens(*id);
            let boundary = prompt_boundaries.get(id).copied().unwrap_or(0);
            let Some(ref_len) = prompt_visible_len(view.pads, tokens, boundary) else {
                continue;
            };
            let n = common_prefix_text(tokens, view.pads, prompt);
            let at_image = view
                .img_spans
                .iter()
                .any(|sp| sp.evict && sp.text_start <= n && n < sp.text_end);
            const LONG_IMAGE_PREFIX: usize = 32 * 1024;
            const LONG_IMAGE_COVERAGE_PCT: usize = 75;
            let shorter = ref_len.min(prompt.len());
            let long_image_continuation = n >= LONG_IMAGE_PREFIX
                && n.saturating_mul(100)
                    >= shorter.saturating_mul(LONG_IMAGE_COVERAGE_PCT)
                && view.img_spans.iter().any(|sp| sp.evict);
            let tail_tol = if prompt.len() < ref_len {
                TRUNCATION_TAIL_TOLERANCE
            } else {
                crate::session_state::MATCH_TAIL_TOLERANCE
            };
            if n < min_tokens || (n + tail_tol < shorter && !at_image && !long_image_continuation) {
                owl_shared::log_debug!(
                    "session",
                    "身份匹配否决: session={:#x} n={} ref_len={} prompt_len={} shorter={} tol={}{}",
                    id,
                    n,
                    ref_len,
                    prompt.len(),
                    shorter,
                    tail_tol,
                    if n < min_tokens { " (低于一页下限)" } else { "" }
                );
                continue;
            }
            let exact = n + tail_tol >= ref_len;
            let better = match best {
                None => true,
                Some((_, bn, bl, bexact)) => {
                    n > bn
                        || (n == bn && exact && !bexact)
                        || (n == bn && exact == bexact && view.last_use > bl)
                }
            };
            if better {
                best = Some((*id, n, view.last_use, exact));
            }
        }
        if let Some((id, matched, _, _)) = best {
            let boundary = prompt_boundaries.get(&id).copied().unwrap_or(0);
            let hist_ok = crate::session_state::guard_matches(
                self.session_runtime.tokens(id),
                prompt,
                boundary,
            );
            if hist_ok {
                return IdleSessionLookup {
                    hit: Some(IdleSessionHit {
                        session: id,
                        matched,
                        via_text_only: false,
                    }),
                    guard_failed: None,
                    idle_sessions,
                };
            }
            guard_failed = Some((id, matched));
        }
        let hit = projected_text
            .filter(|p| !p.is_empty())
            .and_then(|projected| {
                let mut best_text: Option<(u64, usize, u64)> = None;
                for id in &ids {
                    if busy.contains(id) {
                        continue;
                    }
                    let Ok(view) = self.store.session_view(*id) else {
                        continue;
                    };
                    if !view.img_spans.iter().any(|sp| sp.evict) {
                        continue;
                    }
                    let tokens = self.session_runtime.tokens(*id);
                    let boundary = prompt_boundaries.get(id).copied().unwrap_or(0);
                    let Some(old) = visible_prompt_without_images(
                        tokens,
                        boundary,
                        view.pads,
                        view.img_spans,
                    ) else {
                        continue;
                    };
                    if old.is_empty() {
                        continue;
                    }
                    let n = common_prefix_len(&old, projected);
                    if n < min_tokens
                        || n + crate::session_state::MATCH_TAIL_TOLERANCE
                            < old.len().min(projected.len())
                    {
                        continue;
                    }
                    let better = match best_text {
                        None => true,
                        Some((_, bn, bl)) => n > bn || (n == bn && view.last_use > bl),
                    };
                    if better {
                        best_text = Some((*id, n, view.last_use));
                    }
                }
                best_text.map(|(id, matched, _)| IdleSessionHit {
                    session: id,
                    matched,
                    via_text_only: true,
                })
            });
        IdleSessionLookup {
            hit,
            guard_failed,
            idle_sessions,
        }
    }

    /// **turn 前缀复用候选钩子**：engine 自有 tags/session_tags，Store 只做
    /// 会话资产内容命中查询。
    #[allow(clippy::too_many_arguments)]
    fn turn_prefix_candidate(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> Result<PrefixCandidate> {
        let page = page.max(1);
        let tags = crate::vision::block_tags_pos(prompt_ids.len(), page, img_spans, positions);
        let view = self
            .store
            .session_view(session)
            .map_err(|e| ModelError::Msg(format!("turn_prefix_candidate: {e}")))?;
        let local_chain = self.session_runtime.local_chain(session);
        let session_positions = self.session_runtime.positions(session);
        let session_tokens = self.session_runtime.tokens(session);
        let session_tags = if local_chain || positions_gap {
            crate::vision::block_tags_pos(session_tokens.len(), page, view.img_spans, session_positions)
        } else {
            Vec::new()
        };
        let candidate = self
            .store
            .session_prefix_peek(
                session,
                prompt_ids,
                session_tokens,
                &tags,
                &session_tags,
                positions,
                session_positions,
                positions_gap,
                local_chain,
                page,
                turn_id,
            )
            .map_err(ModelError::from)?;
        let (reuse_blocks, _reuse_dev_blocks) = self.store.reuse_face(
            &candidate.hit,
            &candidate.recall,
            prompt_ids.len(),
            page,
        );
        Ok(PrefixCandidate {
            hit_hashes: candidate.hit.hashes,
            hit_slots: candidate.hit.slots,
            matched_blocks: candidate.hit.matched_blocks,
            snap_tier: candidate.recall.snap_tier,
            positioned: candidate.positioned,
            reuse_blocks,
        })
    }

    /// **turn 起点前缀查询**：候选 + 复用面裁剪一次完成。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn match_turn_start_prefix(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> Result<TurnPrefixStartPlan> {
        let candidate = self.turn_prefix_candidate(
            session,
            turn_id,
            prompt_ids,
            img_spans,
            positions,
            positions_gap,
            page,
        )?;
        Ok(TurnPrefixStartPlan {
            hit_hashes: candidate.hit_hashes,
            hit_slots: candidate.hit_slots,
            matched_blocks: candidate.matched_blocks,
            snap_tier: candidate.snap_tier,
            positioned: candidate.positioned,
            reuse_blocks: candidate.reuse_blocks,
            state_free: self.store.state_free(),
        })
    }

    /// **turn 起点前缀复用**：命中面裁剪 + 懒回灌保留窗 + 前缀落账计划全在
    /// engine；Store 只提供存储资产查询。engine 按返回的 pending_loads 回灌。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_turn_prefix_reuse(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> Result<TurnPrefixReusePlan> {
        let page = page.max(1);
        let zero = TurnPrefixReusePlan {
            cached_len: 0,
            restore_key: None,
            pending_loads: Vec::new(),
            lazy: None,
            reset_session: false,
            apply: None,
        };
        let facts = self.store.store_facts()?;
        if !facts.paged {
            return Ok(TurnPrefixReusePlan {
                reset_session: true,
                ..zero
            });
        }
        let prefill_chunk = self.boot.cfg.prefill_chunk.max(1);
        let oversub = self.boot.cfg.knobs.kvmem_virtualization;
        let select_partial = self.boot.cfg.knobs.select_partial;
        let select_sink = self.boot.cfg.knobs.select_sink;
        let select_recent = self.boot.cfg.knobs.select_recent;
        let plan = self.match_turn_start_prefix(
            session,
            turn_id,
            prompt_ids,
            img_spans,
            positions,
            positions_gap,
            page,
        )?;
        let TurnPrefixStartPlan {
            hit_hashes: hashes,
            hit_slots,
            matched_blocks: matched_raw,
            snap_tier,
            positioned,
            reuse_blocks: m_raw,
            state_free,
        } = plan;
        let mut chain: Vec<u32> = Vec::with_capacity(hit_slots.len());
        let mut pending_loads: Vec<(usize, ChainHash)> = Vec::new();
        for (i, (slot, h)) in hit_slots.iter().zip(&hashes).enumerate() {
            match slot {
                Some(s) => chain.push(*s),
                None => {
                    chain.push(owl_store::protocol::HOST_PLACEHOLDER);
                    pending_loads.push((i, *h));
                }
            }
        }
        let cap = facts.slots_total.max(1);
        let reserve = reclaim_margin(prefill_chunk.div_ceil(page));
        let max_hit = cap.saturating_sub(reserve).max(1);
        let lazy_stage = oversub && select_partial;
        owl_shared::log_info!(
            "kvmem",
            "复用面:matched={matched_raw} m_raw={m_raw} 池cap={cap} 余量={reserve} max_hit={max_hit} lazy_stage={lazy_stage} state_free={state_free} 尾快照层={:?}",
            snap_tier
        );
        let prompt_pages = prompt_ids.len().div_ceil(page);
        let m = if prefix_hit_needs_cap(lazy_stage, m_raw, max_hit, prompt_pages, cap) {
            let mut m = max_hit;
            if !state_free {
                while m > 0 && self.store.snap_boundary_tier(hashes[m - 1]).is_none() {
                    m -= 1;
                }
            }
            owl_shared::log_warn!(
                "kvmem",
                "前缀命中面 {m_raw} 块 > 池可容 {max_hit}(池 {cap} 槽 − 新写/工作集 {reserve}) ⇒ 裁到 {m} 块({};自 {max_hit} 回退 {}),尾部重算",
                if state_free { "无状态模型，不需要快照边界" } else { "对齐全场快照" },
                max_hit.saturating_sub(m)
            );
            owl_shared::counter_inc!("kvmem.prefix.hit_capped");
            m
        } else {
            m_raw
        };
        if m == 0 {
            return Ok(TurnPrefixReusePlan {
                reset_session: true,
                ..zero
            });
        }
        if positioned {
            owl_shared::log_info!(
                "img-evict",
                "leave-gap 复用:session={session:#x} turn={turn_id} prompt={} matched={matched_raw} m={m} tail_snap={:?}",
                prompt_ids.len(),
                snap_tier
            );
        }
        let lazy = if lazy_stage && m * page > 3 * page {
            let sink_blocks = select_sink.min(m);
            let recent_tokens = (select_recent * page).max(1024).min(m * page);
            let recent_lo = (m * page).saturating_sub(recent_tokens) / page;
            let mut blocks = Vec::with_capacity(sink_blocks + m - recent_lo);
            blocks.extend_from_slice(&hashes[..sink_blocks]);
            blocks.extend_from_slice(&hashes[recent_lo..m]);
            Some(TurnLazySeed {
                sink_blocks,
                recent_tokens,
                cached_len: m * page,
                blocks,
            })
        } else {
            None
        };
        match lazy.as_ref() {
            Some(seed) => {
                let recent_lo = seed.cached_len.saturating_sub(seed.recent_tokens) / page;
                let before = pending_loads.len();
                pending_loads
                    .retain(|(i, _)| lazy_pending_keep(*i, m, seed.sink_blocks, recent_lo));
                if let Some((i, _)) = pending_loads.iter().find(|(i, _)| *i >= m) {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "懒回灌:待回灌下标 {i} ≥ 复用面 {m}(表长) —— 命中面清单与复用面口径分叉"
                        ),
                    });
                }
                let holes = m
                    - pending_loads.len()
                    - chain[..m]
                        .iter()
                        .filter(|s| **s != owl_store::protocol::HOST_PLACEHOLDER)
                        .count();
                owl_shared::log_info!(
                    "kvmem",
                    "懒回灌:复用面 {m} 块({} tok)= sink {} + recent {} tok ⇒ 回灌 {} 块(旧口径 {before})· 留洞 {holes} 块 (由视图选择 + reconcile 按需 stage-in)",
                    seed.cached_len,
                    seed.sink_blocks,
                    seed.recent_tokens,
                    pending_loads.len()
                );
                owl_shared::counter_inc!("kvmem.lazy_prefix.used");
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("kvmem.lazy_prefix.holes", holes as u64, file!(), line!())
                });
            }
            None => {
                pending_loads.retain(|(i, _)| *i < m);
            }
        }
        let tail = hashes[m - 1];
        let restore_key = if state_free {
            None
        } else {
            Some(SnapKey::at_boundary(tail))
        };
        Ok(TurnPrefixReusePlan {
            cached_len: m * page,
            restore_key,
            pending_loads,
            lazy,
            reset_session: false,
            apply: Some(TurnPrefixApply {
                m,
                table: chain,
                hashes,
                tail,
            }),
        })
    }

    /// **回报前缀复用计划的实际采用结果**：只在这里改会话资产账/链引用并返回
    /// 草稿链继承页数（0 = 未继承/已重置）。
    pub(crate) fn apply_turn_prefix_reuse(
        &mut self,
        session: u64,
        plan: &TurnPrefixReusePlan,
    ) -> Result<usize> {
        if let Some(apply) = &plan.apply {
            let inherited =
                self.store
                    .commit_session_prefix(session, apply.m, &apply.table, &apply.hashes, apply.tail)?;
            self.session_runtime.clear_tokens(session);
            let used = &apply.hashes[..apply.m];
            self.store.touch_chains(used);
            return Ok(inherited);
        } else if plan.reset_session {
            self.store.reset_session_for_rebuild(session)?;
            self.session_runtime.bump_position_epoch(session);
            self.session_runtime.clear_local_chain(session);
            self.session_runtime.set_max_pos(session, 0);
            self.session_runtime.set_prompt_boundary(session, 0);
            self.session_runtime.clear_tokens(session);
            self.session_runtime.clear_positions(session);
        }
        Ok(0)
    }
}

/// **请求进入前缀复用规划结果**（Phase 1.3：自 Store ingress 迁回 engine）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestPrefixPlan {
    /// 本会话 token 账与 prompt 的公共前缀 token 数。
    pub(crate) session_prefix: usize,
    /// 准入预算用的可复用 token 数。
    pub(crate) cached: usize,
    /// 其中设备已驻留的 token 数。
    pub(crate) resident_cached: usize,
    /// 内容树命中（提交面）。
    pub(crate) store_cached: usize,
    /// 内容树命中中设备已驻留的部分。
    pub(crate) store_cached_dev: usize,
    /// 删除轮下界。
    pub(crate) deletion_cached: usize,
    /// 删除/位置洞轮的会话自身链下界。
    pub(crate) session_local_cached: usize,
}

impl<D: DeviceClient> Engine<D> {
    fn session_asset_exists(&self, session: Option<u64>) -> bool {
        session.is_some_and(|id| self.store.session_view(id).is_ok())
    }

    fn session_common_tokens(session_tokens: &[u32], prompt_ids: &[u32]) -> usize {
        session_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// **请求进入前缀复用钩子**（唯一产地）：engine 提供运行态事实，Store
    /// 只回答内容身份/载体/复用面资产查询。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_request_prefix(
        &self,
        page: usize,
        prefix_cache: bool,
        session: Option<u64>,
        session_tokens: &[u32],
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        session_positions: &[Pos3],
        positions_gap: bool,
        has_deletion: bool,
        deletion_first_a: Option<usize>,
        deletion_ranges: &[owl_store::protocol::TextDelete],
        session_busy: bool,
        session_local_chain: bool,
    ) -> Result<RequestPrefixPlan> {
        let page = page.max(1);
        let prompt_len = prompt_ids.len();
        let paged = self.store.store_facts()?.paged;
        let session_prefix = if self.session_asset_exists(session) {
            Self::session_common_tokens(session_tokens, prompt_ids)
        } else {
            0
        };

        // ① 内容树命中（普通轮）：设备驻留量由 store 的 reuse_face 裁剪。
        let (store_cached, store_cached_dev) = if prefix_cache
            && paged
            && !has_deletion
            && !positions_gap
            && session_prefix > 0
        {
            let tags = crate::vision::block_tags_pos(prompt_len, page, img_spans, positions);
            let (hit, recall) = self.store.lookup_prefix_tagged(prompt_ids, &tags)?;
            let (m, dev) = self.store.reuse_face(&hit, &recall, prompt_len, page);
            let cap = session_prefix.min(prompt_len);
            (
                m.saturating_mul(page).min(cap),
                dev.saturating_mul(page).min(cap),
            )
        } else {
            (0, 0)
        };

        // ② 删除轮复用面：优先用与 engine leave-gap 计划同源的页映射。
        let mut deletion_resident = 0usize;
        let mut deletion_cached = 0usize;
        let mut leave_gap_hit = false;
        if has_deletion && !deletion_ranges.is_empty() {
            if let Some(sid) = session {
                if let Some(p) = self.store.plan_leave_gap_reuse(
                    sid,
                    session_tokens,
                    prompt_ids,
                    deletion_ranges,
                    page,
                    |k| self.snap_physically_present(k),
                ) {
                    deletion_resident = p.resident_cached;
                    deletion_cached = p.cached_tokens;
                    leave_gap_hit = true;
                }
            }
        }
        if has_deletion && !leave_gap_hit {
            deletion_cached = match deletion_first_a {
                Some(a) if a > 0 && a % page == 0 => {
                    let prefix_tags = session.and_then(|id| {
                        let view = self.store.session_view(id).ok()?;
                        (a <= session_tokens.len()
                            && a <= prompt_len
                            && session_tokens[..a] == prompt_ids[..a])
                            .then(|| {
                                (
                                    session_tokens[..a].to_vec(),
                                    crate::vision::block_tags_pos(
                                        a,
                                        page,
                                        view.img_spans,
                                        session_positions,
                                    ),
                                )
                            })
                    });
                    match prefix_tags {
                        Some((prefix, tags)) => {
                            let (hit, _) =
                                self.store.lookup_prefix_tagged(&prefix, &tags)?;
                            let resident = hit
                                .slots
                                .iter()
                                .take(hit.matched_blocks)
                                .filter(|slot| slot.is_some())
                                .count();
                            deletion_resident = resident.saturating_mul(page).min(a);
                            deletion_resident
                        }
                        None => 0,
                    }
                }
                _ => 0,
            };
        }

        // ③ 删除/位置洞轮的会话自身链下界。
        let mut session_local_resident = 0usize;
        let session_local_cached = if !session_busy
            && prefix_cache
            && paged
            && session_prefix > 0
            && (positions_gap || (has_deletion && !leave_gap_hit))
        {
            match session {
                Some(sid) => {
                    let tags = crate::vision::block_tags_pos(prompt_len, page, img_spans, positions);
                    let session_tags = self
                        .store
                        .session_view(sid)
                        .map(|s| {
                            crate::vision::block_tags_pos(
                                session_tokens.len(),
                                page,
                                s.img_spans,
                                session_positions,
                            )
                        })
                        .unwrap_or_default();
                    let local = self.store.session_prefix_peek(
                        sid,
                        prompt_ids,
                        session_tokens,
                        &tags,
                        &session_tags,
                        positions,
                        session_positions,
                        positions_gap,
                        session_local_chain,
                        page,
                        0,
                    )?;
                    let (m, dev) = self.store.reuse_face(
                        &local.hit,
                        &local.recall,
                        prompt_len,
                        page,
                    );
                    session_local_resident =
                        dev.saturating_mul(page).min(session_prefix).min(prompt_len);
                    m.saturating_mul(page).min(session_prefix)
                }
                None => 0,
            }
        } else {
            0
        };

        let cached = if session_busy {
            0
        } else {
            store_cached
                .max(deletion_cached)
                .max(session_local_cached)
                .min(prompt_len)
        };
        let resident_cached = if session_busy {
            0
        } else if has_deletion || positions_gap {
            deletion_resident
                .max(session_local_resident)
                .min(cached)
                .min(prompt_len)
        } else {
            store_cached_dev.min(prompt_len)
        };
        Ok(RequestPrefixPlan {
            session_prefix,
            cached,
            resident_cached,
            store_cached,
            store_cached_dev,
            deletion_cached,
            session_local_cached,
        })
    }

    /// **排队 turn 的命中刷新钩子**：与提交面同源，但按 scheduler 口径。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_queued_prefix(
        &self,
        page: usize,
        prefix_cache: bool,
        session: Option<u64>,
        session_tokens: &[u32],
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        has_deletion: bool,
        _deletion_first_a: Option<usize>,
        deletion_ranges: &[owl_store::protocol::TextDelete],
    ) -> Result<Option<RequestPrefixPlan>> {
        let paged = self.store.store_facts()?.paged;
        if !prefix_cache || !paged {
            return Ok(None);
        }
        let page = page.max(1);
        let prompt_len = prompt_ids.len();
        let session_prefix = if self.session_asset_exists(session) {
            Self::session_common_tokens(session_tokens, prompt_ids)
        } else {
            0
        };
        if has_deletion {
            let mut cached = 0usize;
            let mut resident_cached = 0usize;
            if let Some(sid) = session {
                if !deletion_ranges.is_empty() {
                    if let Some(p) = self.store.plan_leave_gap_reuse(
                        sid,
                        session_tokens,
                        prompt_ids,
                        deletion_ranges,
                        page,
                        |k| self.snap_physically_present(k),
                    ) {
                        cached = p.cached_tokens;
                        resident_cached = p.resident_cached;
                    }
                }
            }
            return Ok(Some(RequestPrefixPlan {
                session_prefix,
                cached: cached.min(prompt_len),
                resident_cached: resident_cached.min(cached).min(prompt_len),
                store_cached: 0,
                store_cached_dev: 0,
                deletion_cached: cached,
                session_local_cached: 0,
            }));
        }
        if positions_gap {
            let (blocks, resident_blocks) = session
                .and_then(|id| self.store.session_view(id).ok())
                .map(|s| {
                    let blocks = s.block_hashes.len().min(session_prefix / page);
                    let resident = s.block_hashes[..blocks]
                        .iter()
                        .filter(|h| {
                            matches!(
                                self.store.carrier_of(**h),
                                Ok(owl_store::protocol::Carrier::Device(_))
                            )
                        })
                        .count();
                    (blocks, resident)
                })
                .unwrap_or((0, 0));
            return Ok(Some(RequestPrefixPlan {
                session_prefix,
                cached: blocks.saturating_mul(page),
                resident_cached: resident_blocks.saturating_mul(page),
                store_cached: 0,
                store_cached_dev: 0,
                deletion_cached: 0,
                session_local_cached: 0,
            }));
        }
        if prompt_len == 0 {
            return Ok(Some(RequestPrefixPlan {
                session_prefix,
                ..RequestPrefixPlan::default()
            }));
        }
        let tags = crate::vision::block_tags_pos(prompt_len, page, img_spans, positions);
        let (hit, recall) = self.store.lookup_prefix_tagged(prompt_ids, &tags)?;
        let (m, dev) = self.store.reuse_face(&hit, &recall, prompt_len, page);
        let cached = m.saturating_mul(page).min(prompt_len);
        let resident_cached = dev.saturating_mul(page).min(prompt_len);
        Ok(Some(RequestPrefixPlan {
            session_prefix,
            cached,
            resident_cached,
            store_cached: cached,
            store_cached_dev: resident_cached,
            deletion_cached: 0,
            session_local_cached: 0,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_margin_is_single_source() {
        assert_eq!(reclaim_margin(64), 72);
        assert_eq!(reclaim_margin(0), 1 + RECLAIM_SAFETY_PAGES);
        const _: () = assert!(RECLAIM_SAFETY_PAGES <= 16);
    }

    #[test]
    fn prefix_hit_cap_is_single_source() {
        assert!(!prefix_hit_needs_cap(false, 1009, 984, 1010, 1024));
        assert!(prefix_hit_needs_cap(false, 2000, 984, 3000, 1024));
        assert!(!prefix_hit_needs_cap(true, 2000, 984, 3000, 1024));
        assert!(!prefix_hit_needs_cap(false, 900, 984, 1100, 1024));
    }

    #[test]
    fn lazy_pending_keep_clamps_both_sides() {
        let (m, sink, recent_lo) = (2094usize, 2usize, 2062usize);
        assert!(!lazy_pending_keep(m, m, sink, recent_lo));
        assert!(!lazy_pending_keep(m + 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(m - 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(0, m, sink, recent_lo));
        assert!(!lazy_pending_keep(sink, m, sink, recent_lo));
        assert!(!lazy_pending_keep(recent_lo - 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(recent_lo, m, sink, recent_lo));
        assert!((0..4).all(|i| lazy_pending_keep(i, 4, 2, 0)));
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn prompt_visible_len(
    pads: &[(usize, usize)],
    tokens: &[u32],
    prompt_boundary: usize,
) -> Option<usize> {
    if prompt_boundary == 0 || prompt_boundary > tokens.len() {
        return None;
    }
    let mut cursor = 0usize;
    let mut skip = 0usize;
    for &(lo, hi) in pads {
        if lo < cursor || hi <= lo || hi > prompt_boundary {
            return None;
        }
        skip += hi - lo;
        cursor = hi;
    }
    Some(prompt_boundary - skip)
}

fn visible_prompt_without_images(
    tokens: &[u32],
    prompt_boundary: usize,
    pads: &[(usize, usize)],
    spans: &[ImgSpan],
) -> Option<Vec<u32>> {
    if prompt_boundary == 0 || prompt_boundary > tokens.len() {
        return None;
    }
    let mut visible = Vec::with_capacity(prompt_boundary);
    let mut i = 0usize;
    let mut pad = 0usize;
    while i < prompt_boundary {
        while pad < pads.len() && pads[pad].0 <= i {
            let (lo, hi) = pads[pad];
            if lo != i || hi <= lo || hi > prompt_boundary {
                return None;
            }
            i = hi;
            pad += 1;
        }
        if i >= prompt_boundary {
            break;
        }
        visible.push(tokens[i]);
        i += 1;
    }
    let mut out = Vec::with_capacity(visible.len());
    let mut cursor = 0usize;
    for sp in spans {
        if sp.text_start < cursor || sp.text_start >= sp.text_end || sp.text_end > visible.len() {
            return None;
        }
        out.extend_from_slice(&visible[cursor..sp.text_start]);
        cursor = sp.text_end;
    }
    out.extend_from_slice(&visible[cursor..]);
    Some(out)
}

fn common_prefix_text(tokens: &[u32], pads: &[(usize, usize)], prompt: &[u32]) -> usize {
    let mut i = 0usize;
    let mut pad = 0usize;
    let mut n = 0usize;
    while i < tokens.len() && n < prompt.len() {
        while pad < pads.len() && pads[pad].0 <= i {
            let (lo, hi) = pads[pad];
            if lo != i || hi <= lo || hi > tokens.len() {
                return n;
            }
            i = hi;
            pad += 1;
        }
        if i >= tokens.len() || tokens[i] != prompt[n] {
            break;
        }
        i += 1;
        n += 1;
    }
    n
}
