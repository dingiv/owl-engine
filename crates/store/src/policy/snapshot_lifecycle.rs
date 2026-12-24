//! **快照下沉/回灌生命周期入口**（Phase 3：begin+finish 收敛为 step/feedback）。
//!
//! engine 只执行设备 swap 并回报实际槽台；Store 负责规划、宿主让位重试与
//! 成功/失败回账。

use crate::{SlotTable, SnapKey, SnapOffloadBegin, SnapOnloadBegin, StoreError, StoreResult};

/// 快照下沉执行反馈。
pub enum SnapOffloadFeedback {
    /// 开始一次下沉：返回搬运片与宿主槽台。
    Start,
    /// 设备 swap 完成（`None` = 失败回滚）。
    Done {
        /// 成功带回的宿主槽台。
        outcome: Option<SlotTable>,
    },
}

/// 快照下沉下一步。
pub enum SnapOffloadStep {
    /// 执行设备 → 宿主 swap。
    Copy {
        /// 搬运片 + 宿主槽台。
        begin: SnapOffloadBegin,
    },
    /// 本次下沉已收口。
    Done,
}

/// 快照回灌执行反馈。
pub enum SnapOnloadFeedback {
    /// 开始一次回灌：返回搬运片与宿主槽台。
    Start,
    /// 设备 swap 完成（`None` = 失败回滚）。
    Done {
        /// 成功带回的宿主槽台。
        outcome: Option<SlotTable>,
    },
}

/// 快照回灌下一步。
pub enum SnapOnloadStep {
    /// 执行宿主 → 设备 swap。
    Copy {
        /// 搬运片 + 宿主槽台。
        begin: SnapOnloadBegin,
    },
    /// 本次回灌已收口。
    Done,
}

impl crate::Store {
    fn snap_offload_begin_inner(
        &mut self,
        key: SnapKey,
        slot: u32,
    ) -> StoreResult<SnapOffloadBegin> {
        let pieces = self.core.plan_snap_offload(key, slot)?;
        for _ in 0..8 {
            let plan = self.core.plan_snap_host_reclaim(key)?;
            if plan.is_empty() {
                break;
            }
            let (kv, snap) = self.core.commit_host_relief(&plan)?;
            if kv == 0 && snap == 0 {
                break;
            }
            owl_shared::log_info!(
                "store",
                "快照下沉前宿主让位:KV {kv} 块 / 快照 {snap} 字节（target={key:?}）"
            );
        }
        for attempt in 0..8 {
            match self.core.begin_snap_offload() {
                Ok(table) => return Ok(SnapOffloadBegin { pieces, table }),
                Err(StoreError::Exhausted(why)) => {
                    let plan = self.core.plan_snap_host_reclaim(key)?;
                    if plan.is_empty() {
                        return Err(StoreError::Exhausted(why));
                    }
                    let (kv, snap) = self.core.commit_host_relief(&plan)?;
                    if kv == 0 && snap == 0 {
                        return Err(StoreError::Exhausted(why));
                    }
                    owl_shared::log_info!(
                        "store",
                        "快照下沉宿主仍满 ⇒ 让位 KV {kv} 块 / 快照 {snap} 字节后重试(target={key:?}, attempt={attempt})"
                    );
                }
                Err(e) => return Err(e),
            }
        }
        Err(StoreError::Exhausted(format!(
            "快照下沉宿主让位重试超限(target={key:?})"
        )))
    }

    /// 快照下沉一步（Start → Copy；Done → 落账/回滚）。
    pub fn snap_offload_step(
        &mut self,
        key: SnapKey,
        slot: u32,
        feedback: SnapOffloadFeedback,
    ) -> StoreResult<SnapOffloadStep> {
        match feedback {
            SnapOffloadFeedback::Start => {
                let begin = self.snap_offload_begin_inner(key, slot)?;
                Ok(SnapOffloadStep::Copy { begin })
            }
            SnapOffloadFeedback::Done { outcome } => {
                match outcome {
                    Some(table) => self.core.commit_snap_offload(key, table)?,
                    None => self.core.abort_snap_offload(key),
                }
                Ok(SnapOffloadStep::Done)
            }
        }
    }

    fn snap_onload_begin_inner(&mut self, key: SnapKey, slot: u32) -> StoreResult<SnapOnloadBegin> {
        let pieces = self.core.plan_snap_onload(key, slot)?;
        let table = self.core.begin_snap_onload(key)?;
        Ok(SnapOnloadBegin { pieces, table })
    }

    /// 快照回灌一步（Start → Copy；Done → 落账/回滚）。
    pub fn snap_onload_step(
        &mut self,
        key: SnapKey,
        slot: u32,
        feedback: SnapOnloadFeedback,
    ) -> StoreResult<SnapOnloadStep> {
        match feedback {
            SnapOnloadFeedback::Start => {
                let begin = self.snap_onload_begin_inner(key, slot)?;
                Ok(SnapOnloadStep::Copy { begin })
            }
            SnapOnloadFeedback::Done { outcome } => {
                match outcome {
                    Some(table) => self.core.commit_snap_onload(key, table)?,
                    None => self.core.abort_snap_onload(key)?,
                }
                Ok(SnapOnloadStep::Done)
            }
        }
    }
}
