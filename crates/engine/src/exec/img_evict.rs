//! **前缀无感删除的盘层收尾**:快照重挂 / 旧身份丢弃。
//!
//! leave-gap 只摘页、保留幸存 position,不转 K;本模块只做 `SnapDiskOp` 的
//! 真实 I/O(决策在 `scheduler` 纯 host 面出票)。

use owl_iface::contract::{DeviceClient, ModelError};

use crate::scheduler::SnapDiskOp;

impl<D: DeviceClient> crate::running::RunningEngine<D> {
    /// **盘层快照的删除收尾**(重挂 / 丢弃旧身份;2026-10-23)。
    ///
    /// 时机纪律:必须在 `execute_begin` **最前**、任何快照恢复之前 ——
    /// 删后新链的恢复键可能就落在盘层,`snap_ensure_resident` 按**新键**
    /// 回灌,而盘上文件还叫旧名。
    ///
    /// 失败语义(响亮):重挂失败 = 账/盘不平 ⇒ 上抛(不静默当“重挂过了”);
    /// 丢弃失败由 [`crate::disk_io::remove_files`] 自报(文件不在也算腾出)。
    pub(crate) async fn execute_snap_disk_ops(
        &mut self,
        ops: &[SnapDiskOp],
    ) -> Result<(), ModelError> {
        if ops.is_empty() {
            return Ok(());
        }
        if !self.bank.parts().rel.snap_disk_enabled() {
            return Err(ModelError::EngineInvariant {
                what: format!("盘层快照收尾:未接盘层却有 {} 张票", ops.len()),
            });
        }
        let mut rekeyed = 0usize;
        for op in ops {
            match op {
                SnapDiskOp::Rekey { old, new } => {
                    // **幂等门（2026-11-24 现场）**：同一次 leave-gap 可能为
                    // “后缀边界恢复点”重复出同一张 old→new 票；第一张已把
                    // 盘文件与状态账换到 new 后，第二张再 plan 就撞
                    // `身份未登记:盘层重挂 ... 不在账`。old 已不在账但 new
                    // 已在账/已在盘 = 已落，跳过（不是丢票）。
                    let (old_state, new_state, disk_old, disk_new) = {
                        let rel = self.bank.parts().rel;
                        (
                            rel.state_locate(*old),
                            rel.state_locate(*new),
                            rel.snap_disk_contains(*old),
                            rel.snap_disk_contains(*new),
                        )
                    };
                    // 重复票：new 已经落账/落盘 ⇒ 幂等跳过。
                    if new_state.is_some() || disk_new {
                        owl_shared::log_warn!(
                            "img-evict",
                            "盘层重挂幂等跳过:{old:?} → {new:?} 的 new 已在账/盘(重复票)"
                        );
                        continue;
                    }
                    // **缺旧票**（2026-11-26 盘层幽灵防复发）：old 不在任何账
                    // 或盘上已无文件时，重挂无内容可搬；直接丢票并 WARN。
                    // 旧行为 `plan_rekey_snap_disk(...)?` 会让整个 turn 500；
                    // 快照只是缓存资产，缺一张不该杀请求。
                    if old_state.is_none() || !disk_old {
                        owl_shared::log_warn!(
                            "img-evict",
                            "盘层重挂丢票:{old:?} 不在状态账(或盘上无文件),{new:?} 也未落账；跳过该快照(不影响本轮文本)"
                        );
                        continue;
                    }
                    let (from, to) = self.bank.parts().rel.plan_rekey_snap_disk(*old, *new)?;
                    match crate::disk_io::rename_block(from, to).await {
                        Ok(()) => {
                            self.bank
                                .parts_mut()
                                .rel
                                .commit_rekey_snap_disk(*old, *new)?;
                            rekeyed += 1;
                        }
                        Err(e) => {
                            // 文件改名失败 ⇒ 账不动(旧键仍有效,只是新链身份缺条目)
                            owl_shared::log_warn!("img-evict", "盘层快照重挂失败:{e}");
                        }
                    }
                }
            }
        }
        owl_shared::log_info!("img-evict", "盘层快照收尾:重挂 {} 条", rekeyed);
        Ok(())
    }
}
