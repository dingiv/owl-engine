//! **宿主侧运行态**（2026-11-30 从严 `Engine` 收户）。
//!
//! 这三件都只描述“设备之外、跨调用存活”的短账，彼此都不需要读
//! 权重/图族：
//! - `pending_out`：分离式下沉命令已提交、回执未收；
//! - `disk`：store 已出账、待 unlink 的盘文件队列；
//! - `bt_owner`：共享持久块表当前属于哪个 turn。
//!
//! 它们原先直接摊在 `Engine` 上，exec/coverage/spec 各自改字段；
//! 现在字段私有，调用方只经本户的意图方法（`has_pending_out` /
//! `take_pending_out` / `flush_disk` / `owns_bt` …）。
//!
//! 边界：本户**不执行** swap、不碰 `Store` 账；真正的设备/文件动作仍由
//! engine 的跨域编排方法完成。宿主态只负责“在飞/待删/归属”的事实。

use std::path::PathBuf;

use owl_iface::contract::{ModelError, SwapWaiter};
use owl_store::ChainHash;

use crate::mem::disk_runtime::PendingUnlinks;
use crate::Result;

/// **在飞的下沉命令**(分离式换出)。
///
/// 为什么可以"发出去先不管":
/// - `plan_offload_blocks` 已把块票占住 ⇒ 在 commit 之前**没有任何路径能为
///   这些槽签发新 lease**(在飞槽不可复用的结构保证);
/// - 被沉的块**不在**选择集里 ⇒ 本 chunk 的视图与下一个 chunk 的 `past_view`
///   都不读它们(表已写占位符);
/// - `SlotTable` 单主零锁 ⇒ 同一时刻只允许一条 out 在飞(`drain` 后清)。
///
/// 本结构尚在 = 账尚未结 — 不许推迟到 turn 收口后(那吋池可能已在别处填满)。
/// `since` 给诊断面(在飞时长)。
pub(crate) struct PendingOut {
    /// 会话(表写回/恢复用)
    pub(crate) sid: u64,
    /// (表内下标, 身份, 原设备槽):drain **失败**时按它把表恢复成原槽
    pub(crate) blocks: Vec<(usize, ChainHash, u32)>,
    /// 每个 rank 一个回执句柄(单卡 ⇒ 1 个;分离式目前只开在单卡)
    pub(crate) waiters: Vec<SwapWaiter>,
    /// 提交时刻(诊断:在飞时长)
    pub(crate) since: std::time::Instant,
}

/// 宿主侧短账（在飞下沉 / 待删文件 / 持久块表归属）。
pub(crate) struct HostRuntime {
    pending_out: Option<PendingOut>,
    disk: PendingUnlinks,
    bt_owner: Option<u64>,
}

impl HostRuntime {
    pub(crate) fn new() -> Self {
        Self {
            pending_out: None,
            disk: PendingUnlinks::new(),
            bt_owner: None,
        }
    }

    /// 是否有已提交、回执未收的下沉命令。
    pub(crate) fn has_pending_out(&self) -> bool {
        self.pending_out.is_some()
    }

    /// 取走在飞下沉（`None` = 没有）。调用方负责 drain/回滚。
    pub(crate) fn take_pending_out(&mut self) -> Option<PendingOut> {
        self.pending_out.take()
    }

    /// 登记一条在飞下沉。**调用方必须先确认没有第二条**（SlotTable 单主）。
    pub(crate) fn set_pending_out(&mut self, pending: PendingOut) -> Result<()> {
        if self.pending_out.is_some() {
            return Err(ModelError::EngineInvariant {
                what: "宿主态:已有在飞下沉命令，拒绝登记第二条(SlotTable 单主)".into(),
            });
        }
        self.pending_out = Some(pending);
        Ok(())
    }

    /// 登记一条已出账、待删除的盘文件。
    pub(crate) fn enqueue_unlink(&mut self, path: PathBuf) {
        self.disk.enqueue(path);
    }

    /// 删除所有已出账盘文件；返回实际/视为删除数。
    pub(crate) async fn flush_disk(&mut self) -> usize {
        self.disk.flush().await
    }

    /// 磁盘运行层的可变借用（溢写/回填编排仍是无状态自由函数）。
    pub(crate) fn disk_mut(&mut self) -> &mut PendingUnlinks {
        &mut self.disk
    }

    /// 当前块表是否已属于 `turn`（W1 decode 换 turn 时据此决定重写）。
    pub(crate) fn owns_bt(&self, turn: u64) -> bool {
        self.bt_owner == Some(turn)
    }

    /// 记录共享持久块表的新归属（`None` = 本 turn 没写表）。
    pub(crate) fn set_bt_owner(&mut self, turn: Option<u64>) {
        self.bt_owner = turn;
    }
}

impl Default for HostRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pending(sid: u64) -> PendingOut {
        PendingOut {
            sid,
            blocks: Vec::new(),
            waiters: Vec::new(),
            since: std::time::Instant::now(),
        }
    }

    #[test]
    fn pending_out_is_single_flight() {
        let mut h = HostRuntime::new();
        assert!(!h.has_pending_out());
        h.set_pending_out(pending(7)).expect("首条下沉");
        assert!(h.has_pending_out());
        assert!(
            h.set_pending_out(pending(8)).is_err(),
            "第二条必须响亮拒绝（SlotTable 单主）"
        );
        assert_eq!(h.take_pending_out().map(|p| p.sid), Some(7));
        assert!(!h.has_pending_out());
    }

    #[test]
    fn bt_owner_tracks_turn_switch() {
        let mut h = HostRuntime::new();
        assert!(!h.owns_bt(1));
        h.set_bt_owner(Some(1));
        assert!(h.owns_bt(1));
        assert!(!h.owns_bt(2));
        h.set_bt_owner(None);
        assert!(!h.owns_bt(1), "未写表 = 任何 turn 都不拥有");
    }
}
