//! **KV onload 生命周期 / 重试 cursor**（Phase 3：尝试次数与当前计划归 Store）。
//!
//! engine 只执行设备 swap 并回报实际槽台；Store 决定是否需要恢复重试、
//! 以及成功/失败回账。

use crate::{ChainHash, InPlan, SlotTable, StoreError, StoreResult};

/// KV onload 执行反馈。
pub enum OnloadFeedback {
    /// 开始一次回灌（清空重试 cursor）。
    Start,
    /// engine 已完成槽位恢复动作，继续尝试 onload 计划。
    RecoveryDone,
    /// 设备 swap 完成（`None` = 失败回滚）。
    SwapDone {
        /// 成功带回的宿主槽台。
        outcome: Option<SlotTable>,
    },
}

/// KV onload 下一步。
pub enum OnloadStep {
    /// 槽位不足，需要 engine 先做恢复动作后回报 `RecoveryDone`。
    Recover,
    /// 执行宿主 → 设备 swap。
    Copy {
        /// 回灌计划（含 chains/slots/pieces/table）。
        plan: InPlan,
    },
    /// 本次回灌已收口，返回实际落账槽表。
    Done {
        /// 实际落账的设备槽（失败回滚为空）。
        slots: Vec<u32>,
    },
}

/// Store 自持的 onload 状态。
#[derive(Debug, Default)]
pub(crate) struct OnloadState {
    attempts: usize,
    chains: Vec<ChainHash>,
    slots: Vec<u32>,
}

impl crate::Store {
    fn begin_onload_plan(&mut self, chains: &[ChainHash]) -> StoreResult<InPlan> {
        let plan = self.core.kv_blocks.plan_onload(chains)?;
        self.core.kv_blocks.begin_onload_plan(plan)
    }

    fn begin_onload_or_recovery(
        &mut self,
        chains: &[ChainHash],
    ) -> StoreResult<Option<InPlan>> {
        match self.begin_onload_plan(chains) {
            Ok(p) => {
                self.onload.attempts = 0;
                Ok(Some(p))
            }
            Err(StoreError::Exhausted(_)) if self.onload.attempts < 2 => {
                self.onload.attempts += 1;
                Ok(None)
            }
            Err(e) => {
                self.onload.attempts = 0;
                Err(e)
            }
        }
    }

    /// KV onload 一步：Start/RecoveryDone → Copy 或 Recover；SwapDone → Done。
    pub fn onload_step(
        &mut self,
        chains: &[ChainHash],
        feedback: OnloadFeedback,
    ) -> StoreResult<OnloadStep> {
        match feedback {
            OnloadFeedback::Start => {
                self.onload.attempts = 0;
                self.onload.chains.clear();
                self.onload.slots.clear();
            }
            OnloadFeedback::RecoveryDone => {}
            OnloadFeedback::SwapDone { outcome } => {
                let chains = std::mem::take(&mut self.onload.chains);
                let slots = std::mem::take(&mut self.onload.slots);
                self.onload.attempts = 0;
                return match outcome {
                    Some(table) => {
                        let got = self.core.kv_blocks.commit_onload(&chains, &slots, table)?;
                        Ok(OnloadStep::Done { slots: got })
                    }
                    None => {
                        self.core.kv_blocks.abort_onload(&chains, &slots)?;
                        Ok(OnloadStep::Done { slots: Vec::new() })
                    }
                };
            }
        }
        match self.begin_onload_or_recovery(chains)? {
            Some(plan) => {
                self.onload.chains = plan.chains.clone();
                self.onload.slots = plan.slots.clone();
                Ok(OnloadStep::Copy { plan })
            }
            None => Ok(OnloadStep::Recover),
        }
    }
}
