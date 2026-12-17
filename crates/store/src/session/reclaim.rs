//! **会话级回收策略**（store 唯一产地）。
//!
//! engine 只报执行反馈（哪些会话已尝试过 offload/reclaim）与 turn 事实；
//! 选哪个 victim、先 offload 还是先回收、锚点/Tail 的保留边界与要执行的
//! 原子操作序列全部由本模块决定。engine 只按 [`ColdReclaimStep`] 执行 I/O
//! 与落账，再把实际结果留在 store 账上。

use super::super::*;
use super::{ColdSessionRank, ProtectTurnFact};

/// 一次容量回收的下一步（store 出计划，engine 执行）。
#[derive(Clone, Debug)]
pub enum ColdReclaimStep {
    /// 先把空闲会话的 KV 尾段搬到宿主（有界 `max_blocks`，不丢内容）。
    OffloadIdleTail {
        /// victim 会话。
        session: u64,
        /// 最多搬多少块（调用时 store 算出的缺口）。
        max_blocks: usize,
        /// 请求自己待回灌的前缀链（迁出 victim 时不得删掉）。
        protect_chains: Vec<ChainHash>,
    },
    /// 回收会话资产：先尝试配对下沉（若 `try_offload`），失败/搬 0 后
    /// 顺序执行 `fallback` 中的原子操作。
    ReclaimSession(ColdSessionReclaimPlan),
}

/// 一个会话的回收计划。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdSessionReclaimPlan {
    /// victim 会话。
    pub session: u64,
    /// 是否先尝试 KV+快照配对下沉到宿主（内容保留）。
    pub try_offload: bool,
    /// 配对下沉失败/无进展时按序执行的原子操作。
    pub fallback: Vec<ColdReclaimOp>,
}

/// 回收原子操作（engine 只执行，不再判断取舍）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColdReclaimOp {
    /// 丢掉该会话在 `after_tokens` 之后的快照（`None` = 全部；过滤其它 turn 硬保护面）。
    DropSnaps {
        /// 保留边界 token；`None` = 不留。
        after_tokens: Option<usize>,
    },
    /// 从链尾截到 `keep_tokens`（`tail` = 截前链尾身份）。
    TruncateTail {
        /// 保留 token 数（页对齐）。
        keep_tokens: usize,
        /// 截前链尾内容身份。
        tail: Option<ChainHash>,
    },
    /// 把会话分支削到 `keep_blocks` 绝对块深。
    PruneToDepth {
        /// 绝对保留块深。
        keep_blocks: usize,
    },
    /// 保留会话账但清空旧链（零复用重建起点）。
    ResetForRebuild,
    /// 整会话树剪枝。
    PruneAll,
    /// 关会话（归还双链 + 释放快照归属）。
    Close,
    /// 尾删后的收尾：按当前会话账清超界快照；链已空则关会话。
    FinishTailReclaim,
}

/// 尾删收尾计划（store 算当前状态下的清账动作）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SessionTailCleanup {
    /// 要释放的会话快照键。
    pub drop_snaps: Vec<SnapKey>,
    /// 链已空 ⇒ 关会话。
    pub close: bool,
}

/// 准入恢复阶段的外部进度事实（engine 只报“执行过什么”，不决定下一步）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionRecoveryFacts {
    /// 已执行过 `EvictThen` 的容量回收。
    pub evict_done: bool,
    /// 已执行过冷会话/尾段回收计划。
    pub cold_done: bool,
    /// 已执行过单请求 ForceRebuild。
    pub rebuild_done: bool,
    /// 当前没有 active turn（单请求语义）。
    pub active_empty: bool,
}

/// store 对一次准入失败给出的下一步恢复动作（顺序政策唯一产地）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionRecoveryStage {
    /// 无需再恢复：按当前 AdmissionPlan 走 commit/queue/reject。
    Done,
    /// 先执行 store 判出的容量回收计划（Need 已按 store 槽宽换算）。
    EvictThen(crate::Need),
    /// 执行 idle 尾段/冷会话回收循环（engine 调 `plan_admission_reclaim_step`）。
    ColdReclaim,
    /// 单请求最后兜底：重建当前会话旧链。
    ForceRebuild,
    /// 单请求且无可恢复路径 ⇒ 当场硬件容量拒。
    RejectHardware(String),
}

impl Store {
    /// **准入恢复下一步**（唯一顺序产地）：`EvictThen` → 冷回收 →
    /// 单请求 ForceRebuild → 硬件容量拒；engine 只执行返回的阶段并回报事实。
    pub fn plan_admission_recovery_stage(
        &self,
        plan: &crate::AdmissionPlan,
        facts: AdmissionRecoveryFacts,
    ) -> AdmissionRecoveryStage {
        if plan.is_admit() {
            return AdmissionRecoveryStage::Done;
        }
        if !facts.evict_done {
            if let crate::budget::AdmissionVerdict::EvictThen { need_bytes, .. } = plan.verdict {
                let slot_bytes = self.core.kv_blocks.slot_bytes().max(1);
                let want = need_bytes
                    .div_ceil(slot_bytes)
                    .saturating_add(self.slots_free());
                return AdmissionRecoveryStage::EvictThen(crate::Need::kv(
                    want,
                    crate::hooks::NeedWhy::Admit,
                ));
            }
        }
        if !facts.cold_done {
            return AdmissionRecoveryStage::ColdReclaim;
        }
        if facts.active_empty && !facts.rebuild_done {
            return AdmissionRecoveryStage::ForceRebuild;
        }
        if facts.active_empty {
            match &plan.verdict {
                crate::budget::AdmissionVerdict::Queue { reason } => {
                    return AdmissionRecoveryStage::RejectHardware(format!(
                        "硬件容量不足：单请求、已强制过期当前会话，仍装不下（{reason}）"
                    ));
                }
                crate::budget::AdmissionVerdict::EvictThen { need_bytes, .. } => {
                    return AdmissionRecoveryStage::RejectHardware(format!(
                        "硬件容量不足：单请求、已强制过期当前会话，仍装不下（回收后仍差 {need_bytes} 字节（执行计划已无候选））"
                    ));
                }
                _ => {}
            }
        }
        AdmissionRecoveryStage::Done
    }

    /// **容量回收下一步**（store 唯一决策口）。
    ///
    /// 顺序：有宿主层时先把空闲会话的 KV 尾段下沉（有界、不丢内容）；
    /// 没有可下沉 victim 时按冷会话序给出一个会话回收计划（下沉失败才
    /// 落 fallback drop/trim）。`offload_tried` / `reclaim_tried` 是 engine
    /// 报回的执行反馈，只用于跳过本拍已尝试对象，不参与策略选择。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_cold_reclaim_step(
        &self,
        want_free: usize,
        protect_session: u64,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        offload_tried: &[u64],
        reclaim_tried: &[u64],
    ) -> Option<ColdReclaimStep> {
        self.plan_cold_reclaim_step_with_target(
            want_free,
            protect_session,
            active,
            queued,
            page,
            offload_tried,
            reclaim_tried,
        )
    }

    /// **只出 idle 尾段下沉一步**（上下文明确只要下沉、不要 drop 时用；
    /// 例如回灌前的有界腾位）。victim/块数/保护链仍由 store 决定。
    pub fn plan_idle_tail_offload_step(
        &self,
        want_free: usize,
        protect_session: u64,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        offload_tried: &[u64],
    ) -> Option<ColdReclaimStep> {
        if page == 0 || self.slots_free() >= want_free || !self.kv_host_enabled() {
            return None;
        }
        let mut busy: std::collections::HashSet<u64> = active
            .iter()
            .map(|f| f.session)
            .chain(queued.iter().map(|f| f.session))
            .collect();
        if protect_session != 0 {
            busy.insert(protect_session);
        }
        busy.extend(offload_tried.iter().copied());
        let protect_opt = (protect_session != 0).then_some(protect_session);
        let short = want_free.saturating_sub(self.slots_free());
        if short == 0 {
            return None;
        }
        let rank = self
            .rank_cold_sessions(&busy, protect_opt, page)
            .into_iter()
            .find(|r| r.has_device)?;
        let protect_chains = (protect_session != 0)
            .then(|| {
                self.sessions
                    .get(protect_session)
                    .map(|s| s.block_hashes.clone())
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        Some(ColdReclaimStep::OffloadIdleTail {
            session: rank.session,
            max_blocks: short,
            protect_chains,
        })
    }

    /// **准入兜底回收一步**：目标 = `max(floor_pages, reserved_slots)` 夹池总量；
    /// 由 store 决定先 idle 尾段下沉还是进入会话回收计划。
    #[allow(clippy::too_many_arguments)]
    pub fn plan_admission_reclaim_step(
        &self,
        floor: crate::TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
        protect_session: u64,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        offload_tried: &[u64],
        reclaim_tried: &[u64],
    ) -> Option<ColdReclaimStep> {
        let page = page.max(1);
        let floor_pages = floor.floor_pages(ctx_tokens, page);
        let budget_pages = reserved_slots.max(floor_pages).min(self.slots_total());
        self.plan_cold_reclaim_step_with_target(
            budget_pages,
            protect_session,
            active,
            queued,
            page,
            offload_tried,
            reclaim_tried,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_cold_reclaim_step_with_target(
        &self,
        want_free: usize,
        protect_session: u64,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        offload_tried: &[u64],
        reclaim_tried: &[u64],
    ) -> Option<ColdReclaimStep> {
        if page == 0 || self.slots_free() >= want_free {
            return None;
        }
        // ① 有界尾段下沉（仅宿主 KV 层启用时；快照/磁盘不在此格）。
        if let Some(step) = self.plan_idle_tail_offload_step(
            want_free,
            protect_session,
            active,
            queued,
            page,
            offload_tried,
        ) {
            return Some(step);
        }

        // ② 会话级回收计划（按 store 冷序找第一个确实有动作的 victim）。
        let mut busy: std::collections::HashSet<u64> = active
            .iter()
            .map(|f| f.session)
            .chain(queued.iter().map(|f| f.session))
            .collect();
        if protect_session != 0 {
            busy.insert(protect_session);
        }
        busy.extend(reclaim_tried.iter().copied());
        let protect_opt = (protect_session != 0).then_some(protect_session);
        let ranks = self.rank_cold_sessions(&busy, protect_opt, page);
        for rank in ranks {
            if let Some(plan) = self.plan_reclaim_for_rank(&rank, want_free, page) {
                return Some(ColdReclaimStep::ReclaimSession(plan));
            }
        }
        None
    }

    /// 单个 ranked 会话的原子回收计划；无可做动作 ⇒ `None`（调用方继续下一位）。
    fn plan_reclaim_for_rank(
        &self,
        rank: &ColdSessionRank,
        want_free: usize,
        page: usize,
    ) -> Option<ColdSessionReclaimPlan> {
        // 无任何设备驻留块的会话不在设备压力路径处理（与旧规则一致）。
        if !rank.has_device {
            return None;
        }
        let try_offload = self.kv_host_enabled() || self.snap_host_budget_bytes() > 0;
        let need = want_free.saturating_sub(self.slots_free());
        let mut fallback: Vec<ColdReclaimOp> = Vec::new();

        // 有持久锚点：只回收到锚点（不够则按缺口取更深边界）。
        if let Some((anchor_at, _)) = rank.anchor {
            let current_blocks = rank.tokens_len / page.max(1);
            let keep_blocks = current_blocks.saturating_sub(need);
            let keep_tokens = keep_blocks.saturating_mul(page.max(1));
            let at = anchor_at.min(keep_tokens);
            if at == 0 {
                fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
                fallback.push(ColdReclaimOp::ResetForRebuild);
                fallback.push(ColdReclaimOp::PruneAll);
                fallback.push(ColdReclaimOp::Close);
            } else {
                fallback.push(ColdReclaimOp::DropSnaps {
                    after_tokens: Some(at),
                });
                let kv_tokens = rank
                    .tail
                    .map(|t| self.chain_blocks(t).len())
                    .unwrap_or(0)
                    .saturating_mul(page.max(1));
                if kv_tokens > at {
                    fallback.push(ColdReclaimOp::TruncateTail {
                        keep_tokens: at,
                        tail: rank.tail,
                    });
                }
                fallback.push(ColdReclaimOp::PruneToDepth {
                    keep_blocks: at / page.max(1),
                });
            }
            return Some(ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback,
            });
        }

        // 无锚点：按链尾/链块/设备尾事实选择 ZeroReuse 或尾删。
        if rank.tail.is_none() {
            if rank.tokens_len == 0 {
                fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
                fallback.push(ColdReclaimOp::Close);
            } else {
                fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
                fallback.push(ColdReclaimOp::ResetForRebuild);
                fallback.push(ColdReclaimOp::PruneAll);
            }
            return Some(ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback,
            });
        }
        if rank.chain_blocks == 0 {
            if rank.tokens_len > 0 && rank.snap_count > 0 {
                // 有快照但链不可取 = 保留，不在这里动（旧规则跳过该 victim）。
                return None;
            }
            if rank.tokens_len > 0 {
                fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
                fallback.push(ColdReclaimOp::ResetForRebuild);
                fallback.push(ColdReclaimOp::PruneAll);
            } else {
                fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
                fallback.push(ColdReclaimOp::Close);
            }
            return Some(ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback,
            });
        }
        if rank.device_span == 0 {
            fallback.push(ColdReclaimOp::DropSnaps { after_tokens: None });
            fallback.push(ColdReclaimOp::ResetForRebuild);
            fallback.push(ColdReclaimOp::PruneAll);
            return Some(ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback,
            });
        }
        let drop_target = need.min(rank.device_span).max(1);
        let keep_blocks = rank.chain_blocks.saturating_sub(drop_target);
        let keep_tokens = keep_blocks.saturating_mul(page.max(1));
        fallback.push(ColdReclaimOp::TruncateTail {
            keep_tokens,
            tail: rank.tail,
        });
        fallback.push(ColdReclaimOp::FinishTailReclaim);
        Some(ColdSessionReclaimPlan {
            session: rank.session,
            try_offload,
            fallback,
        })
    }

    /// **快照域压力回收一笔**（store 选 victim）：挑一个「有快照且其任何
    /// 快照都不在硬保护面内」的最冷空闲会话，给出整会话回收计划。
    ///
    /// `protect_snaps` 必须来自准入/保洁已经算好的同一份保护面；engine
    /// 不再按保护名单手筛/挑 victim。
    pub fn plan_snap_reclaim_step(
        &self,
        protect_snaps: &[SnapKey],
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        tried: &[u64],
    ) -> Option<ColdSessionReclaimPlan> {
        if page == 0 {
            return None;
        }
        let mut busy: std::collections::HashSet<u64> = active
            .iter()
            .map(|f| f.session)
            .chain(queued.iter().map(|f| f.session))
            .collect();
        busy.extend(tried.iter().copied());
        for rank in self.rank_cold_sessions(&busy, None, page) {
            if rank.snap_count == 0 {
                continue;
            }
            let keys = self.session_snap_keys(rank.session);
            if keys.iter().any(|k| protect_snaps.contains(k)) {
                continue;
            }
            let try_offload = self.kv_host_enabled() || self.snap_host_budget_bytes() > 0;
            return Some(ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback: vec![
                    ColdReclaimOp::DropSnaps { after_tokens: None },
                    ColdReclaimOp::ResetForRebuild,
                    ColdReclaimOp::PruneAll,
                    ColdReclaimOp::Close,
                ],
            });
        }
        None
    }

    /// **强制重建当前会话旧链的计划**（准入最后兜底；store 出计划）。
    ///
    /// 只在会话无活跃 turn 时出票：先尝试配对下沉（保留内容）；失败/无进展
    /// 才丢快照 + 重置会话账 + 整会话剪枝（保留会话 id 供本轮 fresh 重建）。
    pub fn plan_force_rebuild_step(
        &self,
        session: u64,
        active: &[ProtectTurnFact],
        _queued: &[ProtectTurnFact],
    ) -> Option<ColdSessionReclaimPlan> {
        if session == 0 || active.iter().any(|f| f.session == session) {
            return None;
        }
        let try_offload = self.kv_host_enabled() || self.snap_host_budget_bytes() > 0;
        Some(ColdSessionReclaimPlan {
            session,
            try_offload,
            fallback: vec![
                ColdReclaimOp::DropSnaps { after_tokens: None },
                ColdReclaimOp::ResetForRebuild,
                ColdReclaimOp::PruneAll,
            ],
        })
    }

    /// **空闲会话配对协调一步**（store 策略）：只处理孤儿/失配资产，
    /// 不因普通 idle 压力裁掉可复用 KV。
    ///
    /// - 无持久快照/锚点=0：空会话且仍有快照 ⇒ 整对回收；
    /// - 有锚点且 KV 尾超出锚点：有活跃/排队 turn 时 defer（返回 None 跳过该
    ///   会话选下一位）；无 turn 时只尝试配对下沉（失败/0 不裁）；
    /// - 有快照但 KV 链已空且会话无 tokens ⇒ 整对回收。
    pub fn plan_idle_reconcile_step(
        &self,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
        page: usize,
        tried: &[u64],
    ) -> Option<ColdSessionReclaimPlan> {
        if page == 0 {
            return None;
        }
        let mut busy: std::collections::HashSet<u64> = active
            .iter()
            .map(|f| f.session)
            .chain(queued.iter().map(|f| f.session))
            .collect();
        busy.extend(tried.iter().copied());
        let live_turn = !active.is_empty() || !queued.is_empty();
        let try_offload = self.kv_host_enabled() || self.snap_host_budget_bytes() > 0;
        for rank in self.rank_cold_sessions(&busy, None, page) {
            let keys = self.session_snap_keys(rank.session);
            let has_tokens = self
                .sessions
                .get(rank.session)
                .is_some_and(|s| !s.tokens.is_empty());
            let kv_tokens = rank
                .tail
                .map(|t| self.chain_blocks(t).len())
                .unwrap_or(0)
                .saturating_mul(page);
            let whole_drop = || ColdSessionReclaimPlan {
                session: rank.session,
                try_offload,
                fallback: vec![
                    ColdReclaimOp::DropSnaps { after_tokens: None },
                    ColdReclaimOp::ResetForRebuild,
                    ColdReclaimOp::PruneAll,
                    ColdReclaimOp::Close,
                ],
            };
            match rank.anchor {
                None => {
                    if !has_tokens && !keys.is_empty() {
                        return Some(whole_drop());
                    }
                }
                Some((0, _)) => {
                    if !has_tokens && !keys.is_empty() {
                        return Some(whole_drop());
                    }
                }
                Some((at, _)) => {
                    if kv_tokens > at {
                        if live_turn {
                            continue;
                        }
                        return Some(ColdSessionReclaimPlan {
                            session: rank.session,
                            try_offload,
                            fallback: Vec::new(),
                        });
                    }
                    if kv_tokens == 0 && !keys.is_empty() && !has_tokens {
                        return Some(whole_drop());
                    }
                }
            }
        }
        None
    }

    /// **会话快照释放票**（纯净查询）：哪些键在当前会话账/保护面下应被释放。
    ///
    /// `after_tokens = None` ⇒ 全会话快照（过滤其它 turn 硬保护面）；
    /// `Some(keep)` ⇒ 只取偏移 `> keep` 的 msg/tail 快照。
    pub fn plan_session_snap_drop_keys(
        &self,
        session: u64,
        after_tokens: Option<usize>,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
    ) -> Vec<SnapKey> {
        let protect = self.protected_snaps_for_drop(active, queued, session);
        let mut keys: Vec<SnapKey> = Vec::new();
        match after_tokens {
            None => {
                for key in self.session_snap_keys(session) {
                    if !protect.contains(&key) && self.snap_locate(key).is_some() {
                        keys.push(key);
                    }
                }
            }
            Some(keep) => {
                if let Some(s) = self.sessions.get(session) {
                    for (at, key) in s.msg_snaps.iter().zip(s.msg_snap_keys.iter()) {
                        if *at > keep {
                            if let Some(k) = key {
                                if !protect.contains(k) && self.snap_locate(*k).is_some() {
                                    keys.push(*k);
                                }
                            }
                        }
                    }
                    if let (Some(at), Some(k)) = (s.tail_at, s.tail_snap) {
                        if at > keep && !protect.contains(&k) && self.snap_locate(k).is_some() {
                            keys.push(k);
                        }
                    }
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// **尾删收尾票**：按当前会话账算超界快照释放清单与是否关会话。
    pub fn plan_session_tail_cleanup(
        &self,
        session: u64,
        active: &[ProtectTurnFact],
        queued: &[ProtectTurnFact],
    ) -> SessionTailCleanup {
        let Some(s) = self.sessions.get(session) else {
            return SessionTailCleanup::default();
        };
        let close = s.tokens.is_empty();
        let after = (!close).then_some(s.tokens.len());
        SessionTailCleanup {
            drop_snaps: self.plan_session_snap_drop_keys(session, after, active, queued),
            close,
        }
    }
}
