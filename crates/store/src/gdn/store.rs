//! 状态快照域快照子结构（`SnapshotStore`）。
//!
//! 所有权：`StateStore` + 快照宿主 + 快照盘层 + 快照布局都在这里。
//! `StoreCore` 只做跨账域编排；快照内部账不再散落在 `StoreCore` 的 6 个字段上。

use crate::tier::host::HostTier;
use crate::utils::id::SnapKey;
use crate::kv::PoolLayout;
use crate::gdn::{SnapDurability, StateStore};
use crate::tier::Tier;

/// 状态快照域快照账房。
pub struct SnapshotStore {
    /// GDN 行/快照语义账。
    pub state: StateStore,
    /// 快照宿主物理层。
    pub host: HostTier<SnapKey>,
    /// 本 rank 快照布局。
    pub(crate) layout: Option<PoolLayout>,
    /// peer 快照布局（TP）。
    pub(crate) layout_peer: Option<PoolLayout>,
    /// 一条快照的全量字节（布局注册后定谳）。
    ///
    /// **两段（Layer Split）** = 两段各自切片之和（见
    /// `StoreCore::attach_snap_layout_staged`）；`(首段, 末段)` 存一份供诊断/对账，
    /// 单段档为 `None`。
    pub(crate) bytes: usize,
    /// 两段各自的单条字节（`Some` ⇒ 流水线档；`None` ⇒ 单段/TP）。
    pub(crate) stage_slot_bytes: Option<(usize, usize)>,
}

impl SnapshotStore {
    /// 装配（`StoreCore::open_world` 调用一次；盘层/布局随后 attach）。
    pub(crate) fn new(state: StateStore, host: HostTier<SnapKey>) -> Self {
        Self {
            state,
            host,
            layout: None,
            layout_peer: None,
            bytes: 0,
            stage_slot_bytes: None,
        }
    }

    /// 快照重键（设备只动账；宿主连内容；盘不由本方法做）。
    pub fn rekey_snap(&mut self, old: SnapKey, new: SnapKey) -> bool {
        if self.state.locate(new).is_some() || self.state.snap_is_shared(old) {
            return false;
        }
        let r = match self.state.locate(old) {
            Some(Tier::Gpu) => self.state.rekey_snap(old, new),
            Some(Tier::Host) => {
                if self.host.rekey(old, new).is_err() {
                    return false;
                }
                self.state.rekey_snap(old, new)
            }
            Some(Tier::Disk) | None => false,
        };
        owl_shared::log_debug!(
            "snap-trace",
            "rekey {old:?} → {new:?} tier={:?} ok={r}",
            self.state.locate(new).or_else(|| self.state.locate(old))
        );
        r
    }

    /// 一条快照的单 rank 字节（布局注册后定谳）。
    pub fn snap_bytes(&self) -> usize {
        self.bytes
    }

    /// 两段快照的单条字节 `(首段, 末段)`（`None` = 单段/TP 档）。
    pub fn stage_bytes(&self) -> Option<(usize, usize)> {
        self.stage_slot_bytes
    }

    /// **按布局对账本会话的快照库存**（仅账；返回待 engine 释放清单）。
    pub(crate) fn snap_inventory_excess(&self, session: u64, keep: &[SnapKey]) -> Vec<SnapKey> {
        let keep: std::collections::BTreeSet<SnapKey> = keep.iter().copied().collect();
        self.state
            .session_snap_keys(session)
            .into_iter()
            .filter(|k| !keep.contains(k))
            .filter(|k| self.state.snap_durability(*k) == Some(SnapDurability::Durable))
            .collect()
    }
}
