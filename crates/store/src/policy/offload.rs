//! **KV 逐块下沉生命周期入口**（Phase 3：begin+finish 收敛为 step/feedback）。
//!
//! engine 只执行设备 swap 并回报实际槽台；Store 负责宿主让位重试、落账/回滚。

use crate::{BlockOutPlan, ChainHash, SlotTable, StoreError, StoreResult};

/// KV 下沉执行反馈。
pub enum OffloadFeedback {
    /// 开始一次下沉：返回搬运计划（含宿主让位重试）。
    Start,
    /// 设备 swap 完成（`None` = 失败回滚）。
    SwapDone {
        /// 本次计划中的块列表（由 engine 的 pending 账带回）。
        blocks: Vec<(ChainHash, u32)>,
        /// 成功带回的宿主槽台。
        outcome: Option<SlotTable>,
    },
}

/// KV 下沉下一步。
pub enum OffloadStep {
    /// 执行设备 → 宿主 swap。
    Copy {
        /// 逐块下沉计划。
        plan: BlockOutPlan,
    },
    /// 本次下沉已收口。
    Done {
        /// 实际落账块数（失败回滚为 0）。
        n: usize,
    },
}

impl crate::Store {
    fn begin_kv_offload_blocks_inner(
        &mut self,
        chains: &[ChainHash],
        protect: &[ChainHash],
    ) -> StoreResult<BlockOutPlan> {
        for attempt in 0..8 {
            let mut plan = self.core.plan_kv_offload_blocks_scoped(chains, protect)?;
            match self.core.begin_kv_offload_blocks(&mut plan) {
                Ok(()) => return Ok(plan),
                Err(StoreError::Exhausted(why)) => {
                    let need = plan.blocks.len();
                    if need == 0 {
                        return Err(StoreError::Exhausted(why));
                    }
                    let mut guarded = Vec::with_capacity(chains.len() + protect.len());
                    guarded.extend_from_slice(chains);
                    guarded.extend_from_slice(protect);
                    guarded.sort_unstable();
                    guarded.dedup();
                    let relief = self.core.plan_host_relief(need, &guarded)?;
                    if relief.is_empty() {
                        return Err(StoreError::Exhausted(why));
                    }
                    let (kv, snap) = self.core.commit_host_relief(&relief)?;
                    if kv == 0 && snap == 0 {
                        return Err(StoreError::Exhausted(why));
                    }
                    owl_shared::log_info!(
                        "store",
                        "宿主让位:offload 前先逐最冷 {kv} 块 KV / {snap} 字节快照(store 计划;需 {need} 槽, attempt={attempt})"
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Err(StoreError::Exhausted(
            "逐块下沉宿主让位重试超限".into(),
        ))
    }

    /// KV 下沉一步（Start → Copy；SwapDone → 落账/回滚）。
    pub fn offload_step(
        &mut self,
        chains: &[ChainHash],
        protect: &[ChainHash],
        feedback: OffloadFeedback,
    ) -> StoreResult<OffloadStep> {
        match feedback {
            OffloadFeedback::Start => {
                let plan = self.begin_kv_offload_blocks_inner(chains, protect)?;
                Ok(OffloadStep::Copy { plan })
            }
            OffloadFeedback::SwapDone { blocks, outcome } => match outcome {
                Some(table) => {
                    let n = self.core.kv_blocks.commit_offload(&blocks, table)?;
                    Ok(OffloadStep::Done { n })
                }
                None => {
                    self.core.kv_blocks.abort_offload(&blocks)?;
                    Ok(OffloadStep::Done { n: 0 })
                }
            },
        }
    }
}
