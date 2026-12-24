//! **冷回收 / idle 尾段下沉状态机 cursor**（Phase 3：cursor 归 Store）。
//!
//! engine 只执行返回的物理计划并回传实际反馈；尝试记录在 Store 内部。

use crate::{ColdReclaimStep, TurnFloor};

/// 冷回收/尾段下沉执行反馈。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColdReclaimFeedback {
    /// 新一轮回收开始（清空 cursor）。
    #[default]
    Start,
    /// 已尝试对某会话做 idle 尾段下沉。
    OffloadDone {
        /// 会话 id。
        session: u64,
    },
    /// 已尝试回收某会话。
    ReclaimDone {
        /// 会话 id。
        session: u64,
    },
}

/// Store 自持的冷回收 cursor。
#[derive(Debug, Default)]
pub(crate) struct ColdReclaimState {
    offload_tried: Vec<u64>,
    reclaim_tried: Vec<u64>,
    idle_tail_tried: Vec<u64>,
    idle_reconcile_tried: Vec<u64>,
}

impl crate::Store {
    fn apply_cold_reclaim_feedback(&mut self, feedback: ColdReclaimFeedback) {
        match feedback {
            ColdReclaimFeedback::Start => {
                self.cold_reclaim.offload_tried.clear();
                self.cold_reclaim.reclaim_tried.clear();
            }
            ColdReclaimFeedback::OffloadDone { session } => {
                if !self.cold_reclaim.offload_tried.contains(&session) {
                    self.cold_reclaim.offload_tried.push(session);
                }
            }
            ColdReclaimFeedback::ReclaimDone { session } => {
                if !self.cold_reclaim.reclaim_tried.contains(&session) {
                    self.cold_reclaim.reclaim_tried.push(session);
                }
            }
        }
    }

    /// 绝对空闲页目标的冷回收下一步。
    #[allow(clippy::too_many_arguments)]
    pub fn cold_reclaim_step_absolute(
        &mut self,
        want_free: usize,
        protect_session: u64,
        page: usize,
        active_sessions: &[u64],
        queued_sessions: &[u64],
        feedback: ColdReclaimFeedback,
    ) -> Option<ColdReclaimStep> {
        self.apply_cold_reclaim_feedback(feedback);
        self.plan_cold_reclaim_step(
            want_free,
            protect_session,
            page,
            &self.cold_reclaim.offload_tried,
            &self.cold_reclaim.reclaim_tried,
            active_sessions,
            queued_sessions,
        )
    }

    /// 准入兜底目标的冷回收下一步。
    #[allow(clippy::too_many_arguments)]
    pub fn cold_reclaim_step_admission(
        &mut self,
        floor: TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
        protect_session: u64,
        page: usize,
        active_sessions: &[u64],
        queued_sessions: &[u64],
        feedback: ColdReclaimFeedback,
    ) -> Option<ColdReclaimStep> {
        self.apply_cold_reclaim_feedback(feedback);
        self.plan_admission_reclaim_step(
            floor,
            ctx_tokens,
            reserved_slots,
            protect_session,
            page,
            &self.cold_reclaim.offload_tried,
            &self.cold_reclaim.reclaim_tried,
            active_sessions,
            queued_sessions,
        )
    }

    /// idle 尾段下沉下一步（只下沉、不 drop）。
    #[allow(clippy::too_many_arguments)]
    pub fn idle_tail_offload_step(
        &mut self,
        want_free: usize,
        protect_session: u64,
        page: usize,
        active_sessions: &[u64],
        queued_sessions: &[u64],
        feedback: ColdReclaimFeedback,
    ) -> Option<ColdReclaimStep> {
        match feedback {
            ColdReclaimFeedback::Start => self.cold_reclaim.idle_tail_tried.clear(),
            ColdReclaimFeedback::OffloadDone { session } => {
                if !self.cold_reclaim.idle_tail_tried.contains(&session) {
                    self.cold_reclaim.idle_tail_tried.push(session);
                }
            }
            ColdReclaimFeedback::ReclaimDone { .. } => {}
        }
        self.plan_idle_tail_offload_step(
            want_free,
            protect_session,
            page,
            &self.cold_reclaim.idle_tail_tried,
            active_sessions,
            queued_sessions,
        )
    }
    /// idle 配对协调下一步（清理孤儿/失配资产）。
    #[allow(clippy::too_many_arguments)]
    pub fn idle_reconcile_step(
        &mut self,
        page: usize,
        active_sessions: &[u64],
        queued_sessions: &[u64],
        feedback: ColdReclaimFeedback,
    ) -> Option<crate::ColdSessionReclaimPlan> {
        match feedback {
            ColdReclaimFeedback::Start => self.cold_reclaim.idle_reconcile_tried.clear(),
            ColdReclaimFeedback::ReclaimDone { session } => {
                if !self.cold_reclaim.idle_reconcile_tried.contains(&session) {
                    self.cold_reclaim.idle_reconcile_tried.push(session);
                }
            }
            ColdReclaimFeedback::OffloadDone { .. } => {}
        }
        self.plan_idle_reconcile_step(
            page,
            &self.cold_reclaim.idle_reconcile_tried,
            active_sessions,
            queued_sessions,
        )
    }

}

