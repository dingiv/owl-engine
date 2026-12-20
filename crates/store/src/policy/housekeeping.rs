//! **池保洁恢复步骤**（store 唯一产地；2026-12-22 硬边界）。
//!
//! 容量计划判 deny 后，先快照会话回收、再 KV 冷会话回收、最后执行计划的
//! 顺序由 store 决定；engine 只执行返回动作并回报反馈。

use super::super::*;

/// 一次池保洁的下一步。
#[derive(Clone, Debug)]
pub enum HousekeepingStep {
    /// 执行该容量计划（无更多恢复动作）。
    Apply(crate::Verdict),
    /// 先执行快照域会话回收计划。
    SnapReclaim(crate::ColdSessionReclaimPlan),
    /// 先执行 KV 冷会话回收。
    ColdEvict {
        /// 目标空闲槽数。
        want_free: usize,
        /// 不得回收的会话（0 = 无）。
        protect_session: u64,
    },
}

impl Store {
    /// **池保洁恢复下一步**：store 重新计划容量并决定先做哪类回收；
    /// engine 只执行 `SnapReclaim` / `ColdEvict` 并回报反馈。
    pub fn plan_housekeeping_recovery(
        &self,
        need: crate::Need,
        protect: &crate::Protected,
        page: usize,
        snap_tried: &[u64],
        cold_done: bool,
    ) -> StoreResult<HousekeepingStep> {
        let verdict = self.plan_need(need, protect)?;
        if verdict.deny.is_some() {
            if need.snap_bytes() > 0 || need.host_snap_slots() > 0 {
                if let Some(plan) = self.plan_snap_reclaim_step(protect, page, snap_tried) {
                    return Ok(HousekeepingStep::SnapReclaim(plan));
                }
            }
            if need.slots() > 0 && !cold_done {
                return Ok(HousekeepingStep::ColdEvict {
                    want_free: need.slots(),
                    protect_session: 0,
                });
            }
        }
        Ok(HousekeepingStep::Apply(verdict))
    }
}
