//! **存储保洁状态机**（Phase 3：cursor/尝试记录归 Store，engine 只执行物理动作并回报）。
//!
//! 这里不持 turn/session 运行态；active/queued 资产事实由 engine 传入。

use crate::session::{ActiveTurnAssetFacts, QueuedTurnAssetFacts};
use crate::{ColdSessionReclaimPlan, Need, Protected, StoreResult, Verdict};

/// 保洁下一步：engine 执行物理动作后回报 feedback。
#[derive(Clone, Debug)]
pub enum HousekeepingStep {
    /// 执行该容量计划（无更多恢复动作）。
    Apply(Verdict),
    /// 执行快照域会话回收计划。
    SnapReclaim(ColdSessionReclaimPlan),
    /// 先做 KV 冷会话回收。
    ColdEvict {
        /// 目标空闲槽数。
        want_free: usize,
        /// 不得回收的会话（0 = 无）。
        protect_session: u64,
    },
}

/// engine 执行完一步后的实际反馈。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HousekeepingFeedback {
    /// 新一轮保洁开始（清空 cursor）。
    #[default]
    Start,
    /// 已尝试回收该会话的快照（无论成功/失败）。
    SnapDone {
        /// 已尝试的会话 id。
        session: u64,
    },
    /// KV 冷回收步骤已执行。
    ColdDone,
}

/// Store 自持的保洁 cursor。
#[derive(Debug, Default)]
pub(crate) struct HousekeepingState {
    snap_tried: Vec<u64>,
    cold_done: bool,
}

impl crate::Store {
    /// 存储保洁下一步：Store 内部保存 `snap_tried/cold_done` cursor，
    /// engine 只执行返回动作并回传实际反馈。
    #[allow(clippy::too_many_arguments)]
    pub fn housekeeping_step(
        &mut self,
        need: Need,
        protect: &Protected,
        page: usize,
        active: &[ActiveTurnAssetFacts<'_>],
        queued: &[QueuedTurnAssetFacts<'_>],
        feedback: HousekeepingFeedback,
    ) -> StoreResult<HousekeepingStep> {
        match feedback {
            HousekeepingFeedback::Start => {
                self.housekeeping.snap_tried.clear();
                self.housekeeping.cold_done = false;
            }
            HousekeepingFeedback::SnapDone { session } => {
                if !self.housekeeping.snap_tried.contains(&session) {
                    self.housekeeping.snap_tried.push(session);
                }
            }
            HousekeepingFeedback::ColdDone => {
                self.housekeeping.cold_done = true;
            }
        }
        let verdict = self.plan_need(need, protect)?;
        if verdict.deny.is_some() {
            if need.snap_bytes() > 0 || need.host_snap_slots() > 0 {
                let active_sessions: Vec<u64> = active.iter().map(|f| f.session).collect();
                let queued_sessions: Vec<u64> = queued.iter().map(|f| f.session).collect();
                if let Some(plan) = self.plan_snap_reclaim_step(
                    protect,
                    page,
                    &self.housekeeping.snap_tried,
                    &active_sessions,
                    &queued_sessions,
                ) {
                    return Ok(HousekeepingStep::SnapReclaim(plan));
                }
            }
            if need.slots() > 0 && !self.housekeeping.cold_done {
                return Ok(HousekeepingStep::ColdEvict {
                    want_free: need.slots(),
                    protect_session: 0,
                });
            }
        }
        Ok(HousekeepingStep::Apply(verdict))
    }
}
