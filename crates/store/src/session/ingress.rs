//! **请求进入（submit）前缀复用规划**：store 的唯一产地。
//!
//! engine 只提交本轮请求事实（prompt / 位置 / 图像段 / 删除事实 / 会话忙闲），
//! store 从自己的会话账与内容树算出：
//! - `session_prefix`：本会话 token 账与 prompt 的公共前缀；
//! - `cached`：准入预算用的可复用 token 数（内容树命中 / 删除轮下界 / 会话自身链）；
//! - `resident_cached`：其中**设备已驻留**的 token 数（Host/Disk 命中仍要占槽）。
//!
//! 规则全部在这里；engine 不再直接调 `match_prefix_tagged` / `reuse_face` /
//! `session_prefix_hit`，也不自行拼多路估值。

use super::super::*;
use super::{block_tags_pos, ImgSpan, Pos3};

/// 删除轮的请求事实（engine 的删除识别产物；store 不依赖 engine 的删除计划类型）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RequestDeletionFact {
    /// 第一段删除起点（padded 坐标；页对齐才算可估）。
    pub(crate) first_a: Option<usize>,
}

/// 请求进入前缀复用的事实输入（engine 只报事实，不决定估值口径）。
#[derive(Clone, Debug)]
pub(crate) struct RequestPrefixFacts<'a> {
    pub(crate) page: usize,
    pub(crate) prefix_cache: bool,
    pub(crate) session: Option<u64>,
    pub(crate) prompt_ids: &'a [u32],
    pub(crate) img_spans: &'a [ImgSpan],
    pub(crate) positions: &'a [Pos3],
    pub(crate) positions_gap: bool,
    pub(crate) deletion: Option<RequestDeletionFact>,
    pub(crate) deletion_ranges: &'a [TextDelete],
    pub(crate) session_busy: bool,
}

/// 请求进入前缀复用规划结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestPrefixPlan {
    /// 本会话 token 账与 prompt 的公共前缀 token 数。
    pub session_prefix: usize,
    /// 准入预算用的可复用 token 数。
    pub cached: usize,
    /// 其中设备已驻留的 token 数。
    pub resident_cached: usize,
    /// 内容树命中（提交面）。
    pub store_cached: usize,
    /// 内容树命中中设备已驻留的部分。
    pub store_cached_dev: usize,
    /// 删除轮下界。
    pub deletion_cached: usize,
    /// 删除/位置洞轮的会话自身链下界。
    pub session_local_cached: usize,
}

impl Store {
    /// **请求进入前缀复用钩子**（唯一产地）：engine 只提交事实，store 算估值。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_request_prefix(
        &self,
        page: usize,
        prefix_cache: bool,
        session: Option<u64>,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        has_deletion: bool,
        deletion_first_a: Option<usize>,
        deletion_ranges: &[TextDelete],
        session_busy: bool,
    ) -> std::result::Result<RequestPrefixPlan, owl_iface::contract::ModelError> {
        let facts = RequestPrefixFacts {
            page,
            prefix_cache,
            session,
            prompt_ids,
            img_spans,
            positions,
            positions_gap,
            deletion: has_deletion.then_some(RequestDeletionFact {
                first_a: deletion_first_a,
            }),
            deletion_ranges,
            session_busy,
        };
        self.plan_request_prefix_query(&facts)
    }

    fn plan_request_prefix_query(
        &self,
        facts: &RequestPrefixFacts<'_>,
    ) -> std::result::Result<RequestPrefixPlan, owl_iface::contract::ModelError> {
        let page = facts.page.max(1);
        let prompt_len = facts.prompt_ids.len();
        let session_prefix = facts
            .session
            .and_then(|id| self.sessions.get(id))
            .map(|s| {
                s.tokens
                    .iter()
                    .zip(facts.prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .unwrap_or(0);

        // ① 内容树命中（普通轮）：设备驻留量由 store 的 reuse_face 裁剪。
        let (store_cached, store_cached_dev) = if facts.prefix_cache
            && self.paged
            && facts.deletion.is_none()
            && !facts.positions_gap
            && session_prefix > 0
        {
            let tags = block_tags_pos(prompt_len, page, facts.img_spans, facts.positions);
            let (hit, recall) = self.core.lookup_prefix_tagged(facts.prompt_ids, &tags)?;
            let (m, dev) = self.core.reuse_face(&hit, &recall, prompt_len, page);
            let cap = session_prefix.min(prompt_len);
            (
                m.saturating_mul(page).min(cap),
                dev.saturating_mul(page).min(cap),
            )
        } else {
            (0, 0)
        };

        // ② 删除轮复用面：优先用与 engine `plan_image_leave_gap_multi` 同源的
        //    leave-gap 页映射（前缀 + 删点后幸存 suffix 一起算，设备驻留按真实
        //    carrier 计数）。只有映射不可用（计划非法/无恢复点）才退回下面的
        //    单段前缀下界。
        let mut deletion_resident = 0usize;
        let mut deletion_cached = 0usize;
        let mut leave_gap_hit = false;
        if facts.deletion.is_some() && !facts.deletion_ranges.is_empty() {
            if let Some(sid) = facts.session {
                if let Some(p) =
                    self.leave_gap_reuse_plan(sid, facts.prompt_ids, facts.deletion_ranges, page)
                {
                    deletion_resident = p.resident_cached;
                    deletion_cached = p.cached_tokens;
                    leave_gap_hit = true;
                }
            }
        }
        if facts.deletion.is_some() && !leave_gap_hit {
            // 保守回退：第一段删除之前的旧前缀（逐 token 相同）在内容树里
            // 的设备驻留块数。suffix 不计入（宁可多预留，不虚报 resident）。
            deletion_cached = match facts.deletion.and_then(|d| d.first_a) {
                Some(a) if a > 0 && a % page == 0 => {
                    let prefix_tags = facts
                        .session
                        .and_then(|id| self.sessions.get(id))
                        .filter(|s| {
                            a <= s.tokens.len()
                                && a <= prompt_len
                                && s.tokens[..a] == facts.prompt_ids[..a]
                        })
                        .map(|s| {
                            (
                                s.tokens[..a].to_vec(),
                                block_tags_pos(a, page, &s.img_spans, &s.positions),
                            )
                        });
                    match prefix_tags {
                        Some((prefix, tags)) => {
                            let (hit, _) = self.core.lookup_prefix_tagged(&prefix, &tags)?;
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

        // ③ 删除/位置洞轮的会话自身链下界（同会话 block_hashes + 载体）。
        let mut session_local_resident = 0usize;
        let session_local_cached = if !facts.session_busy
            && facts.prefix_cache
            && self.paged
            && session_prefix > 0
            && (facts.positions_gap || (facts.deletion.is_some() && !leave_gap_hit))
        {
            match facts.session {
                Some(sid) => {
                    let tags = block_tags_pos(prompt_len, page, facts.img_spans, facts.positions);
                    let session_tags = self
                        .sessions
                        .get(sid)
                        .map(|s| block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions))
                        .unwrap_or_default();
                    let local = self.session_prefix_peek(
                        sid,
                        facts.prompt_ids,
                        &tags,
                        &session_tags,
                        facts.positions,
                        facts.positions_gap,
                        page,
                        0,
                    )?;
                    let (m, dev) =
                        self.core
                            .reuse_face(&local.hit, &local.recall, prompt_len, page);
                    session_local_resident =
                        dev.saturating_mul(page).min(session_prefix).min(prompt_len);
                    m.saturating_mul(page).min(session_prefix)
                }
                None => 0,
            }
        } else {
            0
        };

        let cached = if facts.session_busy {
            0
        } else {
            store_cached
                .max(deletion_cached)
                .max(session_local_cached)
                .min(prompt_len)
        };
        // 删除/位置洞轮的驻留面取两条路径里真实绑着设备槽的块数：
        // 删点前内容树/会话链命中的 Device 块（`deletion_resident`）与
        // 会话自身链 reuse_face 的 Device 块（`session_local_resident`）。
        // 上界夹在 cached 内，保证准入不会把不可复用的块当成已驻留。
        let resident_cached = if facts.session_busy {
            0
        } else if facts.deletion.is_some() || facts.positions_gap {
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
}

/// 无键请求的会话身份解析结果（store 唯一产地）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleSessionLookup {
    /// 命中的空闲会话（含命中方式）。
    pub hit: Option<IdleSessionHit>,
    /// 最长公共前缀候选，但其历史不是本 prompt 的逐 token 前缀（guard 失配）。
    pub guard_failed: Option<(u64, usize)>,
    /// 空闲会话数（诊断日志用）。
    pub idle_sessions: usize,
}

/// 命中的空闲会话。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleSessionHit {
    /// 会话 id。
    pub session: u64,
    /// 公共前缀 token 数。
    pub matched: usize,
    /// true = 文本投影命中（图像内容变化时的身份兜底）。
    pub via_text_only: bool,
}

impl Store {
    /// **无键请求会话身份钩子**：先按完整 prompt 找空闲会话并做历史守卫
    /// （`guard`：候选历史必须是本 prompt 的逐 token 前缀），失败再按
    /// engine 提供的文本投影兜底。engine 只报 prompt/投影/忙闲事实。
    pub fn resolve_idle_session(
        &self,
        prompt: &[u32],
        page: usize,
        busy: &std::collections::HashSet<u64>,
        projected_text: Option<&[u32]>,
    ) -> IdleSessionLookup {
        let idle_sessions = self
            .sessions
            .iter()
            .filter(|s| !busy.contains(&s.id))
            .count();
        let mut guard_failed = None;
        if let Some((id, matched)) = self.sessions.match_prefix(prompt, page, busy) {
            let hist_ok = self
                .sessions
                .get(id)
                .map(|s| s.guard(prompt))
                .unwrap_or(false);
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
                self.sessions
                    .match_prefix_text_only(projected, page, busy)
                    .map(|(id, matched)| IdleSessionHit {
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
}

impl Store {
    /// **排队 turn 的命中刷新钩子**：与提交面同源，但按 scheduler 口径：
    /// - 删图轮不刷新（返回 `None`，由 start 路径单独决策）；
    /// - 位置洞轮用同会话 `block_hashes` 的设备载体数作下界（不走内容树）；
    /// - 普通轮按内容树命中 + `reuse_face` 裁剪。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_queued_prefix(
        &self,
        page: usize,
        prefix_cache: bool,
        session: Option<u64>,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        has_deletion: bool,
        deletion_first_a: Option<usize>,
        deletion_ranges: &[TextDelete],
    ) -> std::result::Result<Option<RequestPrefixPlan>, owl_iface::contract::ModelError> {
        let facts = RequestPrefixFacts {
            page,
            prefix_cache,
            session,
            prompt_ids,
            img_spans,
            positions,
            positions_gap,
            deletion: has_deletion.then_some(RequestDeletionFact {
                first_a: deletion_first_a,
            }),
            deletion_ranges,
            session_busy: false,
        };
        self.plan_queued_prefix_query(&facts)
    }

    fn plan_queued_prefix_query(
        &self,
        facts: &RequestPrefixFacts<'_>,
    ) -> std::result::Result<Option<RequestPrefixPlan>, owl_iface::contract::ModelError> {
        if !facts.prefix_cache || !self.paged {
            return Ok(None);
        }
        let page = facts.page.max(1);
        let prompt_len = facts.prompt_ids.len();
        let session_prefix = facts
            .session
            .and_then(|id| self.sessions.get(id))
            .map(|s| {
                s.tokens
                    .iter()
                    .zip(facts.prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .unwrap_or(0);
        // 删图轮：与提交面同一套 leave-gap 页映射重算（attn/保护面会随
        // 别会话驱逐改变设备驻留；队列里不能抱着提交时的旧估值不放）。
        if facts.deletion.is_some() {
            let mut cached = 0usize;
            let mut resident_cached = 0usize;
            if let Some(sid) = facts.session {
                if !facts.deletion_ranges.is_empty() {
                    if let Some(p) = self.leave_gap_reuse_plan(
                        sid,
                        facts.prompt_ids,
                        facts.deletion_ranges,
                        page,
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
        if facts.positions_gap {
            let (blocks, resident_blocks) = facts
                .session
                .and_then(|id| self.sessions.get(id))
                .map(|s| {
                    let blocks = s.block_hashes.len().min(session_prefix / page);
                    let resident = s.block_hashes[..blocks]
                        .iter()
                        .filter(|h| {
                            matches!(self.core.carrier_of(**h), Ok(crate::Carrier::Device(_)))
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
        let tags = block_tags_pos(prompt_len, page, facts.img_spans, facts.positions);
        let (hit, recall) = self.core.lookup_prefix_tagged(facts.prompt_ids, &tags)?;
        let (m, dev) = self.core.reuse_face(&hit, &recall, prompt_len, page);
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

/// **turn 起点前缀查询回执**：命中候选 + 复用面裁剪 + 状态域事实同源一次返回。
pub struct TurnPrefixStartPlan {
    /// 内容树 / session-local 合并后的块命中。
    pub hit: crate::ChainHit,
    /// 两个账域召回面（KV + 快照）。
    pub recall: crate::RecallHit,
    /// 本次是否走 gapped/session-local 语义。
    pub positioned: bool,
    /// `reuse_face` 裁剪后的块数（末块对齐 + 快照在场 + 载体校验）。
    pub reuse_blocks: usize,
    /// 其中设备驻留的块数。
    pub reuse_dev_blocks: usize,
    /// 状态域是否无状态（纯 attention 模型）。
    pub state_free: bool,
}

impl Store {
    /// **turn 起点前缀查询**：候选 + 复用面裁剪一次完成；engine 不再分别
    /// 调 `turn_prefix_candidate` 与 `reuse_face`。
    #[allow(clippy::too_many_arguments)]
    pub fn match_turn_start_prefix(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> std::result::Result<TurnPrefixStartPlan, owl_iface::contract::ModelError> {
        let candidate = self.turn_prefix_candidate(
            session,
            turn_id,
            prompt_ids,
            img_spans,
            positions,
            positions_gap,
            page,
        )?;
        let (reuse_blocks, reuse_dev_blocks) = self.core.reuse_face(
            &candidate.hit,
            &candidate.recall,
            prompt_ids.len(),
            page.max(1),
        );
        Ok(TurnPrefixStartPlan {
            hit: candidate.hit,
            recall: candidate.recall,
            positioned: candidate.positioned,
            reuse_blocks,
            reuse_dev_blocks,
            state_free: self.core.state_free(),
        })
    }

    /// **turn 前缀复用候选钩子**：engine 只给 prompt/位置/图像事实；
    /// store 自己算 tags/session_tags 并调用 `session_prefix_hit`。
    #[allow(clippy::too_many_arguments)] // 入口把参数事实与页宽显式传给 store
    pub(crate) fn turn_prefix_candidate(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> std::result::Result<crate::SessionPrefixHit, owl_iface::contract::ModelError> {
        let page = page.max(1);
        let tags = block_tags_pos(prompt_ids.len(), page, img_spans, positions);
        let session_tags =
            if self.sessions.get(session).is_some_and(|s| s.local_chain) || positions_gap {
                let s = self.sessions.get(session).ok_or_else(|| {
                    owl_iface::contract::ModelError::EngineInvariant {
                        what: format!("turn_prefix_candidate: 会话 {session} 不在账"),
                    }
                })?;
                block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions)
            } else {
                Vec::new()
            };
        self.session_prefix_peek(
            session,
            prompt_ids,
            &tags,
            &session_tags,
            positions,
            positions_gap,
            page,
            turn_id,
        )
    }
}

/// **turn 起点前缀复用计划**（store 唯一产地）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnLazySeed {
    /// 保底 sink 块数（链头，永不进视图洞）。
    pub sink_blocks: usize,
    /// 尾部连续留驻的 token 数（页对齐）。
    pub recent_tokens: usize,
    /// 复用面 token 数。
    pub cached_len: usize,
    /// 视图中驻留段的块身份（sink ++ recent 同序）。
    pub blocks: Vec<crate::ChainHash>,
}

/// **turn 起点前缀复用结果**（engine 只执行回灌/落表）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnPrefixReusePlan {
    /// 可复用 token 数（页对齐）。
    pub cached_len: usize,
    /// 需要恢复的 GDN 快照键（无状态模型为 None）。
    pub restore_key: Option<crate::SnapKey>,
    /// 起点待回灌的宿主/盘块（块表下标 + 内容身份）。
    pub pending_loads: Vec<(usize, crate::ChainHash)>,
    /// 懒回灌视图种子（None = 全量回灌）。
    pub lazy: Option<TurnLazySeed>,
    /// 计划要求重置旧会话链（无复用/非 paged）；由 engine 执行后回报。
    pub(crate) reset_session: bool,
    /// 计划要求写入的新会话前缀（由 engine 回报实际采用后落账）。
    pub(crate) apply: Option<TurnPrefixApply>,
}

/// 前缀复用计划的落账数据（临时计划载荷，不是事务句柄）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TurnPrefixApply {
    pub(crate) m: usize,
    pub(crate) table: Vec<u32>,
    pub(crate) hashes: Vec<crate::ChainHash>,
    pub(crate) tail: crate::ChainHash,
}

impl Store {
    /// **turn 起点前缀复用**：命中面裁剪 + 懒回灌保留窗 + 会话前缀落账全部
    /// 在 store 内完成；engine 只按返回的 pending_loads 做回灌。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_turn_prefix_reuse(
        &self,
        session: u64,
        turn_id: u64,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        page: usize,
    ) -> std::result::Result<TurnPrefixReusePlan, owl_iface::contract::ModelError> {
        let page = page.max(1);
        let zero = TurnPrefixReusePlan {
            cached_len: 0,
            restore_key: None,
            pending_loads: Vec::new(),
            lazy: None,
            reset_session: false,
            apply: None,
        };
        if !self.paged {
            return Ok(TurnPrefixReusePlan {
                reset_session: true,
                ..zero
            });
        }
        let geom = self
            .admission_geometry
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: "plan_turn_prefix_reuse: 准入几何未注入".into(),
            })?;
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
            hit,
            recall,
            positioned,
            reuse_blocks: m_raw,
            reuse_dev_blocks: _,
            state_free,
        } = plan;
        let (matched_raw, hashes) = (hit.matched_blocks, hit.hashes.clone());
        let mut chain: Vec<u32> = Vec::with_capacity(hit.slots.len());
        let mut pending_loads: Vec<(usize, crate::ChainHash)> = Vec::new();
        for (i, (slot, h)) in hit.slots.iter().zip(&hashes).enumerate() {
            match slot {
                Some(s) => chain.push(*s),
                None => {
                    chain.push(crate::HOST_PLACEHOLDER);
                    pending_loads.push((i, *h));
                }
            }
        }
        let cap = self.slots_total().max(1);
        let reserve = crate::reclaim_margin(geom.prefill_chunk.div_ceil(page));
        let max_hit = cap.saturating_sub(reserve).max(1);
        let lazy_stage = geom.oversub && geom.select_partial;
        owl_shared::log_info!(
            "kvmem",
            "复用面:matched={matched_raw} m_raw={m_raw} 池cap={cap} 余量={reserve} max_hit={max_hit} lazy_stage={lazy_stage} state_free={state_free} 尾快照层={:?}",
            recall.snap_tier
        );
        let prompt_pages = prompt_ids.len().div_ceil(page);
        let m = if crate::prefix_hit_needs_cap(
            lazy_stage,
            m_raw,
            max_hit,
            prompt_pages,
            cap,
        ) {
            let mut m = max_hit;
            if !state_free {
                while m > 0 && self.snap_boundary_tier(hashes[m - 1]).is_none() {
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
                recall.snap_tier
            );
        }
        let lazy = if lazy_stage && m * page > 3 * page {
            let sink_blocks = geom.select_sink.min(m);
            let recent_tokens = (geom.select_recent * page).max(1024).min(m * page);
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
                pending_loads.retain(|(i, _)| {
                    crate::lazy_pending_keep(*i, m, seed.sink_blocks, recent_lo)
                });
                if let Some((i, _)) = pending_loads.iter().find(|(i, _)| *i >= m) {
                    return Err(owl_iface::contract::ModelError::EngineInvariant {
                        what: format!(
                            "懒回灌:待回灌下标 {i} ≥ 复用面 {m}(表长) —— 命中面清单与复用面口径分叉"
                        ),
                    });
                }
                let holes = m
                    - pending_loads.len()
                    - chain[..m]
                        .iter()
                        .filter(|s| **s != crate::HOST_PLACEHOLDER)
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
            Some(crate::SnapKey::at_boundary(tail))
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

    /// **回报前缀复用计划的实际采用结果**：由 engine 在决定采用该计划后
    /// 调用；store 只在这里改会话账/链引用（纯计划阶段零状态变更）。
    pub fn apply_turn_prefix_reuse(
        &mut self,
        session: u64,
        plan: &TurnPrefixReusePlan,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        if let Some(apply) = &plan.apply {
            self.commit_session_prefix(session, apply.m, &apply.table, &apply.hashes, apply.tail)?;
            let used = &apply.hashes[..apply.m];
            self.core.kv_blocks.touch_chains(used);
        } else if plan.reset_session {
            self.reset_session_for_rebuild(session)?;
        }
        Ok(())
    }
}
