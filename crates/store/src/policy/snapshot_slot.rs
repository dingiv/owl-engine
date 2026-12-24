//! **快照槽位选择 cursor**（Phase 3：保护面/排除集合归 Store 内部）。
//!
//! engine 只做 key→槽物理映射；遇到需要跳过/保护的受害者时回报 Store
//! 排除该候选，Store 在下一拍重新出序。

use crate::session::{ActiveTurnAssetFacts, QueuedTurnAssetFacts};
use crate::{SnapDurability, SnapKey, StoreResult};

/// Store 自持的快照槽位选择 cursor。
#[derive(Debug, Default)]
pub(crate) struct SnapSlotState {
    protect: Vec<SnapKey>,
    hard: Vec<SnapKey>,
    durable_key: Option<SnapKey>,
    durable_hard: Vec<SnapKey>,
    durable_excluded: Vec<SnapKey>,
    durable_attempts: usize,
}

/// Durable 捕获为 Transient 预留槽位的反馈。
pub enum SnapDurableReserveFeedback {
    /// 开始预留：计算保护面与候选序。
    Start,
    /// 候选在设备池没有实际槽（账/物理不一致），跳过并继续找。
    Skip {
        /// 被跳过的候选。
        victim: SnapKey,
    },
    /// 候选已完成下沉/逐出；`progress` 表示设备占用确实下降。
    Displaced {
        /// 已处理的候选。
        victim: SnapKey,
        /// 设备槽占用是否下降。
        progress: bool,
    },
}

/// Durable 捕获为 Transient 预留槽位的下一步。
pub enum SnapDurableReserveStep {
    /// 下沉/逐出该候选后回报 `Displaced`。
    Displace {
        /// 选中的旧 Durable 锚点。
        victim: SnapKey,
    },
    /// 本轮预留结束。
    Done,
}

impl crate::Store {
    /// 开始一次快照槽位选择：计算并保存当前保护面与硬保护面。
    pub fn snap_slot_cursor_init(
        &mut self,
        key: SnapKey,
        extra_snaps: &[SnapKey],
        snap_capacity: usize,
        active: &[ActiveTurnAssetFacts<'_>],
        queued: &[QueuedTurnAssetFacts<'_>],
    ) -> StoreResult<()> {
        let protect = self.protect_snapshot_slot(extra_snaps, snap_capacity, active, queued);
        let hard = self.snapshot_slot_hard_snaps(key, extra_snaps, active);
        self.snap_slot.protect = protect;
        self.snap_slot.hard = hard;
        Ok(())
    }

    /// 当前保护面下的受害者出序。
    pub fn snap_slot_cursor_order(&self) -> StoreResult<Vec<SnapKey>> {
        self.snap_victim_order(&self.snap_slot.protect)
    }

    /// 候选是否在保护面内。
    pub fn snap_slot_cursor_is_protected(&self, key: SnapKey) -> bool {
        self.snap_slot.protect.contains(&key)
    }

    /// 候选是否在硬保护面内。
    pub fn snap_slot_cursor_is_hard(&self, key: SnapKey) -> bool {
        self.snap_slot.hard.contains(&key)
    }

    /// 把候选加入保护面（跳过本拍、下一拍重新出序）。
    pub fn snap_slot_cursor_exclude(&mut self, key: SnapKey) {
        if !self.snap_slot.protect.contains(&key) {
            self.snap_slot.protect.push(key);
        }
    }

    /// Durable 捕获为 Transient 预留设备槽：选旧 Durable 锚点下沉/逐出。
    pub fn snap_durable_reserve_step(
        &mut self,
        key: SnapKey,
        extra_snaps: &[SnapKey],
        snap_capacity: usize,
        active: &[ActiveTurnAssetFacts<'_>],
        queued: &[QueuedTurnAssetFacts<'_>],
        feedback: SnapDurableReserveFeedback,
    ) -> StoreResult<SnapDurableReserveStep> {
        match feedback {
            SnapDurableReserveFeedback::Start => {
                let protect = self.protect_snapshot_slot(extra_snaps, snap_capacity, active, queued);
                let hard = self.snapshot_slot_hard_snaps(key, extra_snaps, active);
                self.snap_slot.protect = protect;
                self.snap_slot.hard = hard;
                self.snap_slot.durable_key = Some(key);
                self.snap_slot.durable_hard = self.snap_slot.hard.clone();
                self.snap_slot.durable_excluded.clear();
                self.snap_slot.durable_attempts = 0;
            }
            SnapDurableReserveFeedback::Skip { victim } => {
                if !self.snap_slot.durable_excluded.contains(&victim) {
                    self.snap_slot.durable_excluded.push(victim);
                }
            }
            SnapDurableReserveFeedback::Displaced { victim, progress } => {
                self.snap_slot.durable_attempts += 1;
                if !progress
                    || self.snap_slot.durable_attempts >= snap_capacity
                {
                    return Ok(SnapDurableReserveStep::Done);
                }
                if !self.snap_slot.durable_excluded.contains(&victim) {
                    self.snap_slot.durable_excluded.push(victim);
                }
            }
        }

        let limit = snap_capacity.saturating_sub(1);
        let durable_count = self
            .core
            .snapshot
            .state
            .snaps_in_tier_durability(crate::Tier::Gpu, SnapDurability::Durable);
        if durable_count < limit {
            return Ok(SnapDurableReserveStep::Done);
        }
        let Some(key) = self.snap_slot.durable_key else {
            return Ok(SnapDurableReserveStep::Done);
        };
        let order = self.snap_victim_order(&self.snap_slot.protect)?;
        let victim = order.into_iter().find(|v| {
            *v != key
                && !self.snap_slot.durable_hard.contains(v)
                && !self.snap_slot.durable_excluded.contains(v)
                && !self.snapshot_view(*v).has_any_turn_holder
                && self.snapshot_view(*v).durability == Some(SnapDurability::Durable)
        });
        match victim {
            Some(victim) => Ok(SnapDurableReserveStep::Displace { victim }),
            None => Ok(SnapDurableReserveStep::Done),
        }
    }
}
