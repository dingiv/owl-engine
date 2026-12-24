//! **磁盘 KV/快照 spill/fill 生命周期入口**（Phase 3）。
//!
//! engine 只做文件读写/删除并回报成功/失败；Store 负责计划、重试 cursor
//! 与落账。

use crate::{ChainHash, DiskEvictPlanOf, SnapKey, StoreError, StoreResult};
use std::collections::HashSet;
use std::path::PathBuf;

/// KV 盘写反馈。
pub enum KvDiskSpillFeedback {
    /// 开始溢写：返回写盘目标。
    Start,
    /// 文件写入完成（`ok=false` 表示失败，不落账）。
    WriteDone {
        /// 写入是否成功。
        ok: bool,
    },
    /// 跨账域逐快照完成，回报实际逐出的快照 key。
    EvictDone {
        /// 已删除文件的快照 key。
        keys: Vec<SnapKey>,
    },
    /// 清未入账盘文件完成，回报清扫结果。
    SweepDone {
        /// 实际删除文件数。
        removed: usize,
        /// 仍未入账的剩余字节。
        remaining_bytes: u64,
    },
}

/// KV 盘写下一步。
pub enum KvDiskSpillStep {
    /// 执行写文件（先 tmp 后 rename）。
    Write {
        /// 中间文件路径。
        tmp: PathBuf,
        /// 最终文件路径。
        path: PathBuf,
    },
    /// 执行跨账域快照逐出（engine 删文件后回报 `EvictDone`）。
    DeleteSnap {
        /// 待逐出快照计划。
        plan: DiskEvictPlanOf<SnapKey>,
    },
    /// 清扫未入账文件（engine 清扫后回报 `SweepDone`）。
    Sweep {
        /// 盘根目录。
        root: PathBuf,
        /// 在账活路径。
        keep: HashSet<PathBuf>,
    },
    /// 本次溢写已收口（成功由 `WriteDone{ok:true}` 落账；或腾不出空间放弃）。
    Done,
}

/// KV 盘读反馈。
pub enum KvDiskFillFeedback {
    /// 开始回填：返回读盘目标。
    Start,
    /// 文件读取/宿主落位完成（`ok=false` 表示失败，不落账）。
    ReadDone {
        /// 读取/落位是否成功。
        ok: bool,
    },
}

/// KV 盘读下一步。
pub enum KvDiskFillStep {
    /// 执行读文件并落宿主。
    Read {
        /// 读取路径。
        path: PathBuf,
        /// 期望字节数。
        bytes: usize,
    },
    /// 本次回填已收口。
    Done,
}

/// 快照盘写反馈。
pub enum SnapDiskSpillFeedback {
    /// 开始溢写：返回写盘目标。
    Start,
    /// 文件写入完成（`ok=false` 表示失败，不落账）。
    WriteDone {
        /// 写入是否成功。
        ok: bool,
    },
    /// 账内快照逐出完成，回报实际逐出的快照 key。
    EvictDone {
        /// 已删除文件的快照 key。
        keys: Vec<SnapKey>,
    },
    /// 清未入账盘文件完成，回报清扫结果。
    SweepDone {
        /// 实际删除文件数。
        removed: usize,
        /// 仍未入账的剩余字节。
        remaining_bytes: u64,
    },
}

/// 快照盘写下一步。
pub enum SnapDiskSpillStep {
    /// 执行写文件。
    Write {
        /// 中间文件路径。
        tmp: PathBuf,
        /// 最终文件路径。
        path: PathBuf,
    },
    /// 执行账内快照逐出（engine 删文件后回报 `EvictDone`）。
    Delete {
        /// 待逐出快照计划。
        plan: DiskEvictPlanOf<SnapKey>,
    },
    /// 清扫未入账文件（engine 清扫后回报 `SweepDone`）。
    Sweep {
        /// 盘根目录。
        root: PathBuf,
        /// 在账活路径。
        keep: HashSet<PathBuf>,
    },
    /// 本次溢写已收口。
    Done,
}

/// 快照盘读反馈。
pub enum SnapDiskFillFeedback {
    /// 开始回填：返回读盘目标。
    Start,
    /// 文件读取/宿主落位完成（`ok=false` 表示失败，不落账）。
    ReadDone {
        /// 读取/落位是否成功。
        ok: bool,
    },
}

/// 快照盘读下一步。
pub enum SnapDiskFillStep {
    /// 执行读文件并落宿主。
    Read {
        /// 读取路径。
        path: PathBuf,
        /// 期望字节数。
        bytes: usize,
    },
    /// 本次回填已收口。
    Done,
}

#[derive(Default)]
pub(crate) struct KvDiskSpillState {
    key: Option<ChainHash>,
    retries: u8,
}

#[derive(Default)]
pub(crate) struct SnapDiskSpillState {
    key: Option<SnapKey>,
    retries: u8,
}

impl crate::Store {
    fn kv_disk_spill_clear(&mut self) {
        self.kv_disk_spill.key = None;
        self.kv_disk_spill.retries = 0;
    }

    fn snap_disk_spill_clear(&mut self) {
        self.snap_disk_spill.key = None;
        self.snap_disk_spill.retries = 0;
    }

    fn kv_disk_spill_sweep(&mut self) -> StoreResult<KvDiskSpillStep> {
        let (root, keep) = self.kv_disk_sweep_view().ok_or_else(|| {
            StoreError::Invariant("KV 溢写: disk_enabled 但根目录缺失".into())
        })?;
        Ok(KvDiskSpillStep::Sweep { root, keep })
    }

    fn snap_disk_spill_sweep(&mut self) -> StoreResult<SnapDiskSpillStep> {
        let (root, keep, _) = self.snap_disk_gc_view().ok_or_else(|| {
            StoreError::Invariant("快照溢写: snap_disk_enabled 但根目录缺失".into())
        })?;
        Ok(SnapDiskSpillStep::Sweep { root, keep })
    }

    fn kv_disk_spill_plan(
        &mut self,
        key: ChainHash,
        protect_sessions: &[u64],
    ) -> StoreResult<KvDiskSpillStep> {
        match self.core.disk.kv_disk_plan_spill(key) {
            Ok(p) => Ok(KvDiskSpillStep::Write {
                tmp: p.tmp,
                path: p.path,
            }),
            Err(StoreError::Exhausted(msg)) => {
                if self.kv_disk_spill.retries >= 2 {
                    owl_shared::log_warn!("store", "磁盘装不下:{msg}");
                    self.kv_disk_spill_clear();
                    return Ok(KvDiskSpillStep::Done);
                }
                self.kv_disk_spill.retries += 1;
                let facts = self.store_facts()?;
                let block = facts.kv_disk_block_bytes.ok_or_else(|| {
                    StoreError::Invariant("KV 溢写: disk_enabled 但块字节缺失".into())
                })?;
                let over = facts
                    .disk_used_bytes
                    .saturating_sub(facts.kv_disk_budget_bytes);
                let need = over.saturating_add(block);
                let plan = self
                    .core
                    .snap_disk_plan_evict_excluding_sessions(need, &[], protect_sessions);
                if !plan.victims.is_empty() {
                    Ok(KvDiskSpillStep::DeleteSnap { plan })
                } else {
                    self.kv_disk_spill_sweep()
                }
            }
            Err(e) => Err(e),
        }
    }

    fn snap_disk_spill_plan(
        &mut self,
        key: SnapKey,
        active_sessions: &[u64],
    ) -> StoreResult<SnapDiskSpillStep> {
        match self.core.snap_disk_plan_spill(key) {
            Ok(p) => Ok(SnapDiskSpillStep::Write {
                tmp: p.tmp,
                path: p.path,
            }),
            Err(StoreError::Exhausted(_)) => {
                if self.snap_disk_spill.retries >= 2 {
                    self.snap_disk_spill_clear();
                    return Ok(SnapDiskSpillStep::Done);
                }
                self.snap_disk_spill.retries += 1;
                let facts = self.store_facts()?;
                let block = facts.snap_disk_block_bytes.ok_or_else(|| {
                    StoreError::Invariant("快照溢写: snap_disk_enabled 但块字节缺失".into())
                })?;
                let over = facts
                    .snap_disk_used_bytes
                    .saturating_sub(facts.snap_disk_budget_bytes);
                let need = over.saturating_add(block);
                let plan = self.core.snap_disk_plan_evict_sessions(
                    need,
                    &[key],
                    active_sessions,
                )?;
                if !plan.victims.is_empty() {
                    Ok(SnapDiskSpillStep::Delete { plan })
                } else {
                    self.snap_disk_spill_sweep()
                }
            }
            Err(_) => {
                self.snap_disk_spill_clear();
                Ok(SnapDiskSpillStep::Done)
            }
        }
    }

    /// KV 盘写一步。
    pub fn kv_disk_spill_step(
        &mut self,
        key: ChainHash,
        protect_sessions: &[u64],
        feedback: KvDiskSpillFeedback,
    ) -> StoreResult<KvDiskSpillStep> {
        match feedback {
            KvDiskSpillFeedback::Start => {
                self.kv_disk_spill.key = Some(key);
                self.kv_disk_spill.retries = 0;
                self.kv_disk_spill_plan(key, protect_sessions)
            }
            KvDiskSpillFeedback::WriteDone { ok } => {
                if self.kv_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "kv_disk_spill WriteDone 会话不匹配".into(),
                    ));
                }
                if ok {
                    self.core.disk.kv_disk_commit_spill_key(key)?;
                }
                self.kv_disk_spill_clear();
                Ok(KvDiskSpillStep::Done)
            }
            KvDiskSpillFeedback::EvictDone { keys } => {
                if self.kv_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "kv_disk_spill EvictDone 会话不匹配".into(),
                    ));
                }
                let freed = self.core.snap_disk_commit_evict(&keys)?;
                if freed == 0 {
                    self.kv_disk_spill_sweep()
                } else {
                    self.kv_disk_spill_plan(key, protect_sessions)
                }
            }
            KvDiskSpillFeedback::SweepDone {
                removed,
                remaining_bytes,
            } => {
                if self.kv_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "kv_disk_spill SweepDone 会话不匹配".into(),
                    ));
                }
                if removed == 0 || remaining_bytes > 0 {
                    self.kv_disk_spill_clear();
                    Ok(KvDiskSpillStep::Done)
                } else {
                    self.kv_disk_spill_plan(key, protect_sessions)
                }
            }
        }
    }

    /// KV 盘读一步。
    pub fn kv_disk_fill_step(
        &mut self,
        key: ChainHash,
        feedback: KvDiskFillFeedback,
    ) -> StoreResult<KvDiskFillStep> {
        match feedback {
            KvDiskFillFeedback::Start => {
                let p = self.core.disk.kv_disk_plan_fill(key)?;
                Ok(KvDiskFillStep::Read {
                    path: p.path,
                    bytes: p.bytes,
                })
            }
            KvDiskFillFeedback::ReadDone { ok } => {
                if ok {
                    self.core.disk.kv_disk_commit_fill(key)?;
                }
                Ok(KvDiskFillStep::Done)
            }
        }
    }

    /// 快照盘写一步。
    pub fn snap_disk_spill_step(
        &mut self,
        key: SnapKey,
        active_sessions: &[u64],
        feedback: SnapDiskSpillFeedback,
    ) -> StoreResult<SnapDiskSpillStep> {
        match feedback {
            SnapDiskSpillFeedback::Start => {
                self.snap_disk_spill.key = Some(key);
                self.snap_disk_spill.retries = 0;
                self.snap_disk_spill_plan(key, active_sessions)
            }
            SnapDiskSpillFeedback::WriteDone { ok } => {
                if self.snap_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "snap_disk_spill WriteDone 会话不匹配".into(),
                    ));
                }
                if ok {
                    self.core.disk.snap_disk_commit_spill_key(key)?;
                }
                self.snap_disk_spill_clear();
                Ok(SnapDiskSpillStep::Done)
            }
            SnapDiskSpillFeedback::EvictDone { keys } => {
                if self.snap_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "snap_disk_spill EvictDone 会话不匹配".into(),
                    ));
                }
                let freed = self.core.snap_disk_commit_evict(&keys)?;
                if freed == 0 {
                    self.snap_disk_spill_sweep()
                } else {
                    let facts = self.store_facts()?;
                    let block = facts.snap_disk_block_bytes.unwrap_or(0);
                    let over = facts
                        .snap_disk_used_bytes
                        .saturating_sub(facts.snap_disk_budget_bytes);
                    let need = over.saturating_add(block);
                    if need > freed {
                        owl_shared::log_warn!(
                            "store",
                            "快照盘不足:拒绝逐 KV（KV 必须留盘用于重启恢复；差 {}B），本次快照留宿主",
                            need.saturating_sub(freed)
                        );
                    }
                    self.snap_disk_spill_plan(key, active_sessions)
                }
            }
            SnapDiskSpillFeedback::SweepDone {
                removed,
                remaining_bytes: _,
            } => {
                if self.snap_disk_spill.key != Some(key) {
                    return Err(StoreError::Invariant(
                        "snap_disk_spill SweepDone 会话不匹配".into(),
                    ));
                }
                if removed > 0 {
                    self.snap_disk_spill_plan(key, active_sessions)
                } else {
                    self.snap_disk_spill_clear();
                    Ok(SnapDiskSpillStep::Done)
                }
            }
        }
    }

    /// 快照盘读一步。
    pub fn snap_disk_fill_step(
        &mut self,
        key: SnapKey,
        feedback: SnapDiskFillFeedback,
    ) -> StoreResult<SnapDiskFillStep> {
        match feedback {
            SnapDiskFillFeedback::Start => {
                let p = self.core.disk.snap_disk_plan_fill(key)?;
                Ok(SnapDiskFillStep::Read {
                    path: p.path,
                    bytes: p.bytes,
                })
            }
            SnapDiskFillFeedback::ReadDone { ok } => {
                if ok {
                    self.core.disk.snap_disk_commit_fill(key)?;
                }
                Ok(SnapDiskFillStep::Done)
            }
        }
    }
}
