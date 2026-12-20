//! **turn 准入规划**（store 唯一产地；2026-12-22 硬边界）。
//!
//! engine 只上报请求事实（prompt / 已驻留前缀 / 生成预算 / 投机档位 /
//! 可选地板覆写）与执行反馈；floor/ctx/reserved/alloc、门控槽位、容量快照
//! 与回收目标全部由 store 从自身几何/账本推导。

use super::super::*;
use super::spec_budget::{GenerationKind, chain_alloc_slots};
use super::budget::{AdmissionVerdict, TurnFloor};

/// boot 装配一次的准入几何（配置事实；策略/算式在 store）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionGeometry {
    /// 批位上限（`[runtime] max_batch`）。
    pub max_batch: usize,
    /// 每 turn 工作集 token 数（`[kvmem] workspace_per_req`）。
    pub workspace_tokens: usize,
    /// prefill chunk token 数。
    pub prefill_chunk: usize,
    /// 是否允许虚拟化超卖（`[kvmem]` 两扇门都开）。
    pub oversub: bool,
    /// 缺省准入地板（请求未覆写时使用）。
    pub default_floor: TurnFloor,
    /// 是否允许子集视图（懒回灌门之一）。
    pub select_partial: bool,
    /// 保底 sink 块数。
    pub select_sink: usize,
    /// 保底 recent 块数。
    pub select_recent: usize,
}

/// 一条待准入 turn 的请求事实（engine 只报事实，不算容量）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionTurnFacts {
    /// turn id。
    pub turn: u64,
    /// 会话 id。
    pub session: u64,
    /// prompt token 总数。
    pub prompt_tokens: usize,
    /// 设备已驻留的可复用前缀 token 数（Host/Disk 命中不算）。
    pub resident_cached: usize,
    /// 本 turn 的生成预算（token）。
    pub max_new: usize,
    /// 请求级地板覆写（None = geometry 缺省）。
    pub floor_override: Option<TurnFloor>,
    /// 投机 verify 深度（0 = 无投机）。
    pub spec_depth: usize,
    /// 投机档位（alloc 面增长上界）。
    pub spec_kind: GenerationKind,
}

/// store 对当前账面给出的容量快照（诊断/门用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreCapacity {
    /// 槽位上限 = `min(max_batch, gdn_slots)`。
    pub n_slots: usize,
    /// 当前事实下还能再进几个同尺寸 turn。
    pub n_mem: usize,
    /// 实际放行上限 = `min(n_slots, n_mem)`。
    pub n_eff: usize,
    /// 设备池已用页（含预留）。
    pub used_pages: usize,
    /// 设备池可支配页。
    pub usable_pages: usize,
    /// 在跑 turn 里最大的一份预留页（诊断）。
    pub largest_running_pages: usize,
}

/// **一次准入 step 的完整回执**：计划、保护面与下一步恢复阶段同源返回。
///
/// engine 只执行 `stage` 描述的动作并回报事实；重新问 store 得到下一步。
pub struct AdmissionStep {
    /// 当前账面下的准入 dry-run 计划。
    pub plan: crate::AdmissionPlan,
    /// 本次计划使用的保护面（执行 `EvictThen` 时必须原样复用）。
    pub protect: crate::Protected,
    /// store 判的下一步：Done / EvictThen / ColdReclaim / ForceRebuild / RejectHardware。
    pub stage: crate::AdmissionRecoveryStage,
}

struct AdmissionDecision {
    plan: crate::AdmissionPlan,
    protect: crate::Protected,
}

/// store 推导出的准入数值（只在本模块内使用）。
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

impl Store {
    /// **注入准入几何**（boot 一次；配置事实，策略算式在 store）。
    #[allow(clippy::too_many_arguments)]
    pub fn configure_admission_geometry(
        &mut self,
        max_batch: usize,
        workspace_tokens: usize,
        prefill_chunk: usize,
        oversub: bool,
        default_floor: TurnFloor,
        select_partial: bool,
        select_sink: usize,
        select_recent: usize,
    ) -> StoreResult<()> {
        if max_batch == 0 {
            return Err(StoreError::Invariant(
                "configure_admission_geometry: max_batch = 0".into(),
            ));
        }
        if workspace_tokens == 0 {
            return Err(StoreError::Invariant(
                "configure_admission_geometry: workspace_tokens = 0".into(),
            ));
        }
        if prefill_chunk == 0 {
            return Err(StoreError::Invariant(
                "configure_admission_geometry: prefill_chunk = 0".into(),
            ));
        }
        self.admission_geometry = Some(AdmissionGeometry {
            max_batch,
            workspace_tokens,
            prefill_chunk,
            oversub,
            default_floor,
            select_partial,
            select_sink,
            select_recent,
        });
        Ok(())
    }

    fn admission_geometry_required(&self) -> StoreResult<AdmissionGeometry> {
        self.admission_geometry.ok_or_else(|| {
            StoreError::Invariant(
                "准入几何未注入：boot 必须先调用 configure_admission_geometry".into(),
            )
        })
    }

    fn admission_geometry_for_capacity(&self) -> StoreResult<AdmissionGeometry> {
        self.admission_geometry_required()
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

    fn derive_admission_terms(
        &self,
        facts: AdmissionTurnFacts,
    ) -> StoreResult<AdmissionTerms> {
        let g = self.admission_geometry_required()?;
        let inp = self.core.gate.budget.inputs();
        let page = inp.page_tokens.max(1);
        let page_bytes = self.core.kv_blocks.slot_bytes().max(1);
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
        let protect = self.protect_admission(terms.page, self.prefix_reuse, facts.turn)?;
        let plan = self.core.plan_admission(
            facts.turn,
            terms.floor,
            terms.ctx_tokens,
            terms.reserved_slots,
            terms.alloc_slots,
            &protect,
        )?;
        Ok(AdmissionDecision { plan, protect })
    }

    /// **turn 准入决策**：门控 + 完整预算 dry-run + 恢复阶段同源一次返回。
    ///
    /// 返回 `Ok(None)` = 门控 Hold（会话守卫/槽位/退避）；否则返回计划与
    /// store 判的下一步恢复动作。engine 只执行动作并回报执行反馈。
    #[allow(clippy::too_many_arguments)] // 请求事实与恢复反馈按契约显式展开
    pub fn plan_turn_admission(
        &self,
        facts: AdmissionTurnFacts,
        evict_done: bool,
        cold_done: bool,
        rebuild_done: bool,
        now_ms: u64,
    ) -> StoreResult<Option<AdmissionStep>> {
        let g = self.admission_geometry_required()?;
        let gdn_slots = self.core.gate.budget.gdn_slots().max(1);
        let gate_slots = g.max_batch.min(gdn_slots).max(1);
        let in_flight = self.core.gate.in_flight_turns();
        if !self
            .core
            .gate
            .gate_decide(facts.session, facts.turn, in_flight, gate_slots, now_ms)
            .is_admit()
        {
            return Ok(None);
        }
        let terms = self.derive_admission_terms(facts)?;
        let decision = self.plan_admission_for_request(facts, &terms)?;
        let active_empty = self.turn_gate.active.is_empty();
        let stage = self.plan_admission_recovery_stage(
            &decision.plan,
            evict_done,
            cold_done,
            rebuild_done,
            active_empty,
        );
        Ok(Some(AdmissionStep {
            plan: decision.plan,
            protect: decision.protect,
            stage,
        }))
    }

    /// **回报 turn 准入计划已采用**：store 从同一份事实重算并内部落账。
    ///
    /// engine 只回报“计划已 Admit”；floor/reserved/alloc 与 Grant/行均由
    /// store 自己计算、自己落账，不再由 engine 传数值。
    pub fn report_turn_admission(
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
        let applied = self
            .core
            .commit_admission(facts.turn, plan.floor_bytes(), plan.reserved_slots, plan.alloc_slots)?;
        self.log_floor_grant(facts, &terms, applied.floor_bytes);
        Ok(applied)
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
            if terms.floor.is_strict() {
                "Strict"
            } else {
                "耐受"
            }
        );
    }

    /// **准入兜底回收一步**：由 store 从请求事实重算目标后给出回收动作。
    pub fn plan_turn_admission_reclaim_step(
        &self,
        facts: AdmissionTurnFacts,
        offload_tried: &[u64],
        reclaim_tried: &[u64],
    ) -> StoreResult<Option<ColdReclaimStep>> {
        let terms = self.derive_admission_terms(facts)?;
        Ok(self.plan_admission_reclaim_step(
            terms.floor,
            terms.ctx_tokens,
            terms.reserved_slots,
            facts.session,
            terms.page,
            offload_tried,
            reclaim_tried,
        ))
    }

    /// **容量快照**（诊断）：store 从自身几何与账本推导，engine 不再算。
    pub fn capacity_snapshot(
        &self,
        rep: Option<AdmissionTurnFacts>,
    ) -> StoreResult<(StoreFacts, StoreCapacity)> {
        let g = self.admission_geometry_for_capacity()?;
        let s = self.store_facts()?;
        let page = self.core.gate.budget.inputs().page_tokens.max(1);
        let reserve_pages = (self.core.kv_blocks.slots_total() / 64).min(8);
        let used_pages = s.reserved_pages;
        let usable = s.usable_pages(reserve_pages);
        let n_slots = g
            .max_batch
            .min(self.core.gate.budget.gdn_slots())
            .max(1);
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
            let n_host =
                (s.host_free_pages.saturating_add(s.disk_free_pages)) / offload;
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
