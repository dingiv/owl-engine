//! **turn 准入规划 / 容量事实 / spec 预算**（Phase 1.4：自 Store policy 迁回 engine）。

use owl_iface::contract::DeviceClient;
use owl_store::{StoreError, StoreFacts, StoreResult};
use owl_store::protocol::{AdmissionVerdict, ColdReclaimStep, Need, NeedWhy, Protected, TurnFloor};

use crate::admission_budget::{AdmissionUsage, check_admission};
use crate::engine::Engine;

/// 生成相位 spec 档位。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GenerationKind {
    None,
    Mtp,
    DFlash2,
}

pub(crate) fn generation_target_for(pos: usize, depth: usize, kind: GenerationKind) -> usize {
    if depth == 0 {
        return pos.saturating_add(1);
    }
    match kind {
        GenerationKind::DFlash2 => pos
            .saturating_add(depth.saturating_mul(2))
            .saturating_add(2),
        GenerationKind::Mtp => pos.saturating_add(depth.saturating_mul(2)),
        GenerationKind::None => pos.saturating_add(depth).saturating_add(1),
    }
}

pub(crate) fn chain_alloc_tokens(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
) -> usize {
    let last_pos = prompt_tokens.saturating_add(max_new).saturating_sub(1);
    generation_target_for(last_pos, depth, kind)
}

pub(crate) fn chain_alloc_slots(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
    page: usize,
) -> usize {
    chain_alloc_tokens(prompt_tokens, max_new, depth, kind)
        .div_ceil(page.max(1))
        .max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdmissionGeometry {
    pub(crate) max_batch: usize,
    pub(crate) workspace_tokens: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) oversub: bool,
    pub(crate) default_floor: TurnFloor,
    pub(crate) select_partial: bool,
    pub(crate) select_sink: usize,
    pub(crate) select_recent: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdmissionTurnFacts {
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) prompt_tokens: usize,
    pub(crate) resident_cached: usize,
    pub(crate) max_new: usize,
    pub(crate) floor_override: Option<TurnFloor>,
    pub(crate) spec_depth: usize,
    pub(crate) spec_kind: GenerationKind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StoreCapacity {
    pub(crate) n_slots: usize,
    pub(crate) n_mem: usize,
    pub(crate) n_eff: usize,
    pub(crate) used_pages: usize,
    pub(crate) usable_pages: usize,
    pub(crate) largest_running_pages: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AdmissionPlan {
    pub(crate) turn: u64,
    pub(crate) floor: TurnFloor,
    pub(crate) ctx_tokens: usize,
    pub(crate) verdict: AdmissionVerdict,
    pub(crate) reserved_slots: usize,
    pub(crate) alloc_slots: usize,
}

impl AdmissionPlan {
    pub(crate) fn is_admit(&self) -> bool {
        matches!(self.verdict, AdmissionVerdict::Admit { .. })
    }

    pub(crate) fn floor_bytes(&self) -> usize {
        match self.verdict {
            AdmissionVerdict::Admit { floor_bytes } => floor_bytes,
            AdmissionVerdict::EvictThen { floor_bytes, .. } => floor_bytes,
            AdmissionVerdict::Queue { .. } | AdmissionVerdict::Reject { .. } => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdmissionApplied {
    pub(crate) turn: u64,
    pub(crate) gdn_row: usize,
    pub(crate) floor_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AdmissionRecoveryStage {
    Done,
    EvictThen(Need),
    ColdReclaim,
    ForceRebuild,
    RejectHardware(String),
}

pub(crate) struct AdmissionStep {
    pub(crate) plan: AdmissionPlan,
    pub(crate) protect: Protected,
    pub(crate) stage: AdmissionRecoveryStage,
}

#[derive(Clone, Copy, Debug)]
struct AdmissionTerms {
    floor: TurnFloor,
    ctx_tokens: usize,
    reserved_slots: usize,
    alloc_slots: usize,
    cached_tokens: usize,
    page: usize,
    page_bytes: usize,
}

struct AdmissionDecision {
    plan: AdmissionPlan,
    protect: Protected,
}

fn apply_queue_policy(
    verdict: AdmissionVerdict,
    cfg: owl_shared::config::AdmissionOnFullCfg,
) -> AdmissionVerdict {
    match verdict {
        AdmissionVerdict::Reject { reason } => match cfg {
            owl_shared::config::AdmissionOnFullCfg::Reject => {
                AdmissionVerdict::Reject { reason }
            }
            owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms } => {
                AdmissionVerdict::Queue {
                    reason: format!("{reason}(排队 ≤{max_wait_ms}ms 等待释放)"),
                }
            }
        },
        other => other,
    }
}

impl<D: DeviceClient> Engine<D> {
    fn admission_geometry(&self) -> AdmissionGeometry {
        let k = &self.boot.cfg.knobs;
        AdmissionGeometry {
            max_batch: k.max_batch.max(1),
            workspace_tokens: k.workspace_per_req.max(1),
            prefill_chunk: self.boot.cfg.prefill_chunk.max(1),
            oversub: k.kvmem_virtualization,
            default_floor: k.dense_floor,
            select_partial: k.select_partial,
            select_sink: k.select_sink,
            select_recent: k.select_recent,
        }
    }

    fn admission_workspace_pages(&self, g: &AdmissionGeometry, page: usize) -> usize {
        g.workspace_tokens.div_ceil(page.max(1)).max(1)
    }

    fn admission_chunk_pages(&self, g: &AdmissionGeometry, page: usize) -> usize {
        g.prefill_chunk.div_ceil(page.max(1)).max(1)
    }

    fn admission_offload_pages(
        &self,
        facts: &AdmissionTurnFacts,
        g: &AdmissionGeometry,
        page: usize,
    ) -> usize {
        if !g.oversub {
            return 0;
        }
        let page = page.max(1);
        let total = facts.prompt_tokens.saturating_add(facts.max_new);
        let resident = self
            .admission_workspace_pages(g, page)
            .saturating_add(self.admission_chunk_pages(g, page))
            .saturating_mul(page);
        total.saturating_sub(resident).div_ceil(page)
    }

    fn derive_admission_terms(&self, facts: AdmissionTurnFacts) -> StoreResult<AdmissionTerms> {
        let g = self.admission_geometry();
        let page = self.device.page1().max(1);
        let page_bytes = self.store.store_facts()?.slot_bytes.max(1);
        let ws_pages = self.admission_workspace_pages(&g, page);
        let chunk_pages = self.admission_chunk_pages(&g, page);
        let cached_tokens = facts.resident_cached.min(facts.prompt_tokens);
        let ctx_tokens = facts
            .prompt_tokens
            .saturating_sub(cached_tokens)
            .saturating_add(facts.max_new.min(2048))
            .saturating_add(facts.spec_depth);
        let mut floor = facts.floor_override.unwrap_or(g.default_floor);
        let req_pages = floor.floor_pages(ctx_tokens, page);
        if !floor.is_strict() && req_pages > ws_pages {
            owl_shared::log_warn!(
                "admit",
                "per-turn 地板 {req_pages} 页 > 工作集 {ws_pages} 页 ⇒ 本次压到 {ws_pages} 页（不拒请求）"
            );
            floor = TurnFloor::Pages(ws_pages);
        }
        let reserved_slots = if g.oversub {
            ws_pages.saturating_add(chunk_pages).max(1)
        } else {
            facts
                .prompt_tokens
                .saturating_sub(cached_tokens)
                .saturating_add(facts.max_new)
                .div_ceil(page)
                .max(1)
        };
        let alloc_slots = chain_alloc_slots(
            facts.prompt_tokens,
            facts.max_new,
            facts.spec_depth,
            facts.spec_kind,
            page,
        )
        .max(reserved_slots)
        .max(1);
        Ok(AdmissionTerms {
            floor,
            ctx_tokens,
            reserved_slots,
            alloc_slots,
            cached_tokens,
            page,
            page_bytes,
        })
    }

    fn plan_admission_for_request(
        &self,
        facts: AdmissionTurnFacts,
        terms: &AdmissionTerms,
    ) -> StoreResult<AdmissionDecision> {
        let active = self.ingress.active_asset_facts();
        let queued = self.ingress.queued_asset_facts();
        let protect = self.store.protect_admission(
            terms.page,
            self.boot.cfg.knobs.prefix_cache,
            facts.turn,
            &active,
            &queued,
        )?;
        let facts_store = self.store.store_facts()?;
        let usage = AdmissionUsage {
            active_turns: facts_store.active_turns,
            reserved_bytes: facts_store.admission_reserved_bytes,
            session_held_bytes: facts_store.session_held_bytes,
            elastic_bytes: facts_store.elastic_bytes,
            cache_bytes: facts_store.cache_bytes,
        };
        let reserved_slots = terms.reserved_slots.max(1);
        let alloc_slots = terms.alloc_slots.max(reserved_slots).max(1);
        let inp = self.vram_budget.inputs();
        let floor_bytes = terms.floor.floor_bytes(
            terms.ctx_tokens,
            inp.page_tokens,
            inp.kv_bytes_per_token,
        );
        let base = check_admission(
            &self.vram_budget,
            &usage,
            terms.floor,
            terms.ctx_tokens,
            usage.evictable_bytes(),
        );
        let verdict = if matches!(
            &base,
            AdmissionVerdict::Reject { .. } | AdmissionVerdict::Queue { .. }
        ) {
            base
        } else {
            self.plan_admission_full_engine(
                terms.floor,
                terms.ctx_tokens,
                reserved_slots,
                floor_bytes,
                base,
                &protect,
                &facts_store,
                &usage,
            )?
        };
        let plan = AdmissionPlan {
            turn: facts.turn,
            floor: terms.floor,
            ctx_tokens: terms.ctx_tokens,
            verdict: apply_queue_policy(verdict, self.boot.cfg.knobs.admission_on_full),
            reserved_slots,
            alloc_slots,
        };
        Ok(AdmissionDecision { plan, protect })
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_admission_full_engine(
        &self,
        floor: TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
        floor_bytes: usize,
        base: AdmissionVerdict,
        protect: &Protected,
        facts: &StoreFacts,
        usage: &AdmissionUsage,
    ) -> StoreResult<AdmissionVerdict> {
        let inp = self.vram_budget.inputs();
        let slot_bytes = facts.slot_bytes.max(1);
        let need_bytes = reserved_slots.saturating_mul(slot_bytes);
        let grants_bytes = facts.reserved_pages.saturating_mul(slot_bytes);
        let committed = usage
            .reserved_bytes
            .max(grants_bytes)
            .saturating_add(usage.session_held_bytes)
            .saturating_add(usage.elastic_bytes)
            .saturating_add(usage.cache_bytes);
        let face = self.vram_budget.face_bytes();
        let total = committed.saturating_add(need_bytes);
        if total > face {
            let short = total - face;
            if usage.evictable_bytes() >= short {
                return self.executable_evict_then_engine(
                    floor_bytes,
                    short,
                    protect,
                    facts,
                    usage,
                );
            }
            return Ok(AdmissionVerdict::Reject {
                reason: format!(
                    "完整预算 {reserved_slots} 页(={need_bytes} 字节)放不下：\
                     已用 {committed}，判据面 {face}，欠 {short}；\
                     可驱逐面仅 {}（设备叶 {} / 整枝 {}）",
                    usage.evictable_bytes(),
                    facts.evictable_leaf_bytes,
                    facts.executable_bytes
                ),
            });
        }
        if !floor.is_strict() {
            let page = inp.page_tokens.max(1);
            let ctx_pages = ctx_tokens.div_ceil(page);
            let offload_pages = ctx_pages.saturating_sub(reserved_slots);
            if offload_pages > 0 {
                let host_pages = facts.host_total_slots.saturating_mul(facts.world);
                let disk_pages = facts.disk_free_pages;
                let room = host_pages.saturating_add(disk_pages);
                if offload_pages > room {
                    return Ok(AdmissionVerdict::Reject {
                        reason: format!(
                            "超卖档溢出 {offload_pages} 页 > 宿主/磁盘可落 {host_pages}+{disk_pages} 页\
                             （ctx {ctx_tokens} tok，驻留 {reserved_slots} 页）"
                        ),
                    });
                }
            }
        }
        match base {
            AdmissionVerdict::EvictThen {
                floor_bytes,
                need_bytes,
            } => self.executable_evict_then_engine(
                floor_bytes,
                need_bytes,
                protect,
                facts,
                usage,
            ),
            other => Ok(other),
        }
    }

    fn executable_evict_then_engine(
        &self,
        floor_bytes: usize,
        short: usize,
        protect: &Protected,
        facts: &StoreFacts,
        usage: &AdmissionUsage,
    ) -> StoreResult<AdmissionVerdict> {
        let slot_bytes = facts.slot_bytes.max(1);
        let pages = short.div_ceil(slot_bytes).max(1);
        let want = pages.saturating_add(facts.slots_free);
        let reclaim = self
            .store
            .plan_need(Need::kv(want, NeedWhy::Admit), protect)?;
        if reclaim.deny.is_none() && !reclaim.out.is_empty() {
            return Ok(AdmissionVerdict::EvictThen {
                floor_bytes,
                need_bytes: short,
            });
        }
        let why = reclaim
            .deny
            .unwrap_or_else(|| "回收单为空（无设备叶/整链候选）".into());
        Ok(AdmissionVerdict::Reject {
            reason: format!(
                "完整预算放不下且回收不可执行：欠 {short} 字节（{pages} 页），\
                 字节账可驱逐面 {}（设备叶 {} / 整枝 {}）但执行候选为空/不足：{why}",
                usage.evictable_bytes(),
                facts.evictable_leaf_bytes,
                facts.executable_bytes
            ),
        })
    }

    pub(crate) fn plan_turn_admission(
        &self,
        facts: AdmissionTurnFacts,
        evict_done: bool,
        cold_done: bool,
        rebuild_done: bool,
        now_ms: u64,
    ) -> StoreResult<Option<AdmissionStep>> {
        let g = self.admission_geometry();
        let facts_store = self.store.store_facts()?;
        let gdn_slots = self.boot.cfg.knobs.gdn_slots.max(1);
        let gate_slots = g.max_batch.min(gdn_slots).max(1);
        if !self
            .admission_gate
            .decide(
                facts.session,
                facts.turn,
                facts_store.in_flight_turns,
                gate_slots,
                now_ms,
            )
            .is_admit()
        {
            return Ok(None);
        }
        let terms = self.derive_admission_terms(facts)?;
        let decision = self.plan_admission_for_request(facts, &terms)?;
        let active_empty = self.ingress.active_len() == 0;
        let stage = self.plan_admission_recovery_stage(
            &decision.plan,
            evict_done,
            cold_done,
            rebuild_done,
            active_empty,
        )?;
        Ok(Some(AdmissionStep {
            plan: decision.plan,
            protect: decision.protect,
            stage,
        }))
    }

    pub(crate) fn report_turn_admission(
        &mut self,
        facts: AdmissionTurnFacts,
    ) -> StoreResult<AdmissionApplied> {
        let terms = self.derive_admission_terms(facts)?;
        let decision = self.plan_admission_for_request(facts, &terms)?;
        let plan = decision.plan;
        if !plan.is_admit() {
            let why = match &plan.verdict {
                AdmissionVerdict::Queue { reason } | AdmissionVerdict::Reject { reason } => {
                    reason.clone()
                }
                AdmissionVerdict::EvictThen { .. } => {
                    "准入计划在提交时仍为 EvictThen".into()
                }
                AdmissionVerdict::Admit { .. } => unreachable!("is_admit 已判"),
            };
            return Err(StoreError::Exhausted(why));
        }
        let applied = self.store.commit_admission(
            facts.turn,
            plan.floor_bytes(),
            plan.reserved_slots,
            plan.alloc_slots,
        )?;
        self.log_floor_grant(facts, &terms, applied.floor_bytes);
        Ok(AdmissionApplied {
            turn: applied.turn,
            gdn_row: applied.gdn_row,
            floor_bytes: applied.floor_bytes,
        })
    }

    fn log_floor_grant(
        &self,
        facts: AdmissionTurnFacts,
        terms: &AdmissionTerms,
        granted_bytes: usize,
    ) {
        let cached = terms.cached_tokens;
        let new_ctx = terms.ctx_tokens;
        let req_pages = terms.floor.floor_pages(new_ctx, terms.page);
        let got_pages = granted_bytes.div_ceil(terms.page_bytes.max(1));
        let ctx_tokens = terms.ctx_tokens.saturating_add(cached);
        let ctx_pages = ctx_tokens.div_ceil(terms.page.max(1));
        owl_shared::log_info!(
            "store",
            "准入：turn {} 地板请求 {req_pages} 页 / **实得 {got_pages} 页**\
             (={} KiB)‖ ctx {ctx_tokens} tok（复用 {cached} / 新增 {new_ctx}）\
             = {ctx_pages} 页 ‖ 档 {}",
            facts.turn,
            granted_bytes >> 10,
            if terms.floor.is_strict() { "Strict" } else { "耐受" }
        );
    }

    fn plan_admission_recovery_stage(
        &self,
        plan: &AdmissionPlan,
        evict_done: bool,
        cold_done: bool,
        rebuild_done: bool,
        active_empty: bool,
    ) -> StoreResult<AdmissionRecoveryStage> {
        if plan.is_admit() {
            return Ok(AdmissionRecoveryStage::Done);
        }
        let facts = self.store.store_facts()?;
        if !evict_done {
            if let AdmissionVerdict::EvictThen { need_bytes, .. } = plan.verdict {
                let slot_bytes = facts.slot_bytes.max(1);
                let want = need_bytes.div_ceil(slot_bytes).saturating_add(facts.slots_free);
                return Ok(AdmissionRecoveryStage::EvictThen(Need::kv(
                    want,
                    NeedWhy::Admit,
                )));
            }
        }
        if !cold_done {
            return Ok(AdmissionRecoveryStage::ColdReclaim);
        }
        if active_empty && !rebuild_done {
            return Ok(AdmissionRecoveryStage::ForceRebuild);
        }
        if active_empty {
            match &plan.verdict {
                AdmissionVerdict::Queue { reason } => {
                    return Ok(AdmissionRecoveryStage::RejectHardware(format!(
                        "硬件容量不足：单请求、已强制过期当前会话，仍装不下（{reason}）"
                    )));
                }
                AdmissionVerdict::EvictThen { need_bytes, .. } => {
                    return Ok(AdmissionRecoveryStage::RejectHardware(format!(
                        "硬件容量不足：单请求、已强制过期当前会话，仍装不下（回收后仍差 {need_bytes} 字节（执行计划已无候选））"
                    )));
                }
                _ => {}
            }
        }
        Ok(AdmissionRecoveryStage::Done)
    }

    pub(crate) fn admission_reclaim_step(
        &mut self,
        facts: AdmissionTurnFacts,
        feedback: owl_store::protocol::ColdReclaimFeedback,
    ) -> StoreResult<Option<ColdReclaimStep>> {
        let terms = self.derive_admission_terms(facts)?;
        let active_sessions = self.ingress.active_sessions();
        let queued_sessions = self.ingress.queued_sessions();
        Ok(self.store.cold_reclaim_step_admission(
            terms.floor,
            terms.ctx_tokens,
            terms.reserved_slots,
            facts.session,
            terms.page,
            &active_sessions,
            &queued_sessions,
            feedback,
        ))
    }

    pub(crate) fn capacity_snapshot(
        &self,
        rep: Option<AdmissionTurnFacts>,
    ) -> StoreResult<(StoreFacts, StoreCapacity)> {
        let g = self.admission_geometry();
        let s = self.store.store_facts()?;
        let page = self.device.page1().max(1);
        let reserve_pages = (s.slots_total / 64).min(8);
        let used_pages = s.reserved_pages;
        let usable = s.usable_pages(reserve_pages);
        let gdn_slots = self.boot.cfg.knobs.gdn_slots.max(1);
        let n_slots = g.max_batch.min(gdn_slots).max(1);
        let per_turn = match rep {
            Some(f) => self.derive_admission_terms(f)?.reserved_slots.max(1),
            None => 1,
        };
        let n_mem = if !g.oversub {
            usable / per_turn
        } else {
            let offload = rep
                .map(|f| self.admission_offload_pages(&f, &g, page))
                .unwrap_or(0)
                .max(1);
            let n_host = (s.host_free_pages.saturating_add(s.disk_free_pages)) / offload;
            (usable / per_turn).min(n_host)
        };
        Ok((
            s,
            StoreCapacity {
                n_slots,
                n_mem,
                n_eff: n_slots.min(n_mem),
                used_pages,
                usable_pages: usable,
                largest_running_pages: 0,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_spec_round_growth_upper_bounds() {
        let pos = 100usize;
        let d = 7usize;
        assert_eq!(generation_target_for(pos, 0, GenerationKind::DFlash2), pos + 1);
        assert_eq!(generation_target_for(pos, d, GenerationKind::None), pos + d + 1);
        assert_eq!(generation_target_for(pos, d, GenerationKind::Mtp), pos + 2 * d);
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::DFlash2),
            pos + 2 * d + 2
        );
    }

    #[test]
    fn queue_policy_is_applied_in_engine() {
        let reject = AdmissionVerdict::Reject { reason: "full".into() };
        assert!(matches!(
            apply_queue_policy(
                reject.clone(),
                owl_shared::config::AdmissionOnFullCfg::Reject
            ),
            AdmissionVerdict::Reject { .. }
        ));
        match apply_queue_policy(
            reject,
            owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms: 50 },
        ) {
            AdmissionVerdict::Queue { reason } => assert!(reason.contains("50ms"), "{reason}"),
            other => panic!("应转 Queue，得 {other:?}"),
        }
    }

    #[test]
    fn chain_alloc_covers_last_spec_round() {
        let (prompt, max_new, d, page) = (111_340usize, 16usize, 16usize, 32usize);
        let alloc = chain_alloc_slots(prompt, max_new, d, GenerationKind::DFlash2, page);
        assert_eq!(alloc, 3481);
        assert_eq!(chain_alloc_slots(31, 1, 0, GenerationKind::None, page), 1);
        assert_eq!(chain_alloc_slots(31, 1, 2, GenerationKind::DFlash2, page), 2);
    }
}
