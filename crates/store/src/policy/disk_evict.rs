//! **磁盘 KV/快照逐出生命周期入口**（Phase 3）。
//!
//! engine 只删文件并回报实际逐出 keys；Store 负责计划与出账。

use crate::{ChainHash, DiskEvictPlanOf, SnapKey, StoreResult};

/// KV 盘逐出反馈。
pub enum KvDiskEvictFeedback {
    /// 开始逐出：返回候选计划。
    Start,
    /// 文件删除完成，回报实际逐出的 key。
    DeleteDone {
        /// 已删除文件的 key。
        keys: Vec<ChainHash>,
    },
}

/// KV 盘逐出下一步。
pub enum KvDiskEvictStep {
    /// 按计划删除文件后回报 `DeleteDone`。
    Delete {
        /// 逐出候选计划。
        plan: DiskEvictPlanOf<ChainHash>,
    },
    /// 本次逐出已出账。
    Done {
        /// 实际释放字节。
        freed: usize,
    },
}

/// 快照盘逐出反馈。
pub enum SnapDiskEvictFeedback {
    /// 开始逐出：返回候选计划。
    Start,
    /// 文件删除完成，回报实际逐出的 key。
    DeleteDone {
        /// 已删除文件的 key。
        keys: Vec<SnapKey>,
    },
}

/// 快照盘逐出下一步。
pub enum SnapDiskEvictStep {
    /// 按计划删除文件后回报 `DeleteDone`。
    Delete {
        /// 逐出候选计划。
        plan: DiskEvictPlanOf<SnapKey>,
    },
    /// 本次逐出已出账。
    Done {
        /// 实际释放字节。
        freed: usize,
    },
}

impl crate::Store {
    /// KV 盘逐出一步。
    pub fn kv_disk_evict_step(
        &mut self,
        need_bytes: usize,
        protect: &[ChainHash],
        protect_sessions: &[u64],
        feedback: KvDiskEvictFeedback,
    ) -> StoreResult<KvDiskEvictStep> {
        match feedback {
            KvDiskEvictFeedback::Start => {
                let plan =
                    self.core
                        .kv_disk_plan_evict_sessions(need_bytes, protect, protect_sessions);
                Ok(KvDiskEvictStep::Delete { plan })
            }
            KvDiskEvictFeedback::DeleteDone { keys } => {
                let freed = self.core.kv_disk_commit_evict(&keys);
                Ok(KvDiskEvictStep::Done { freed })
            }
        }
    }

    /// 快照盘逐出一步（按会话维度）。
    pub fn snap_disk_evict_step(
        &mut self,
        need_bytes: usize,
        protect: &[SnapKey],
        active_sessions: &[u64],
        feedback: SnapDiskEvictFeedback,
    ) -> StoreResult<SnapDiskEvictStep> {
        match feedback {
            SnapDiskEvictFeedback::Start => {
                let plan =
                    self.core
                        .snap_disk_plan_evict_sessions(need_bytes, protect, active_sessions)?;
                Ok(SnapDiskEvictStep::Delete { plan })
            }
            SnapDiskEvictFeedback::DeleteDone { keys } => {
                let freed = self.core.snap_disk_commit_evict(&keys)?;
                Ok(SnapDiskEvictStep::Done { freed })
            }
        }
    }

    /// 快照盘逐出一步（排除指定会话）。
    pub fn snap_disk_evict_excluding_step(
        &mut self,
        need_bytes: usize,
        protect: &[SnapKey],
        exclude_sessions: &[u64],
        feedback: SnapDiskEvictFeedback,
    ) -> StoreResult<SnapDiskEvictStep> {
        match feedback {
            SnapDiskEvictFeedback::Start => {
                let plan = self
                    .core
                    .snap_disk_plan_evict_excluding_sessions(need_bytes, protect, exclude_sessions);
                Ok(SnapDiskEvictStep::Delete { plan })
            }
            SnapDiskEvictFeedback::DeleteDone { keys } => {
                let freed = self.core.snap_disk_commit_evict(&keys)?;
                Ok(SnapDiskEvictStep::Done { freed })
            }
        }
    }
}
