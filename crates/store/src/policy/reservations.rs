//! **Grant / Reservation 账**(P0-4):store 是“谁被批准占多少设备槽”的唯一真源。
//!
//! 旧形态:
//!
//! ```text
//! sched_policy::Admission.admitted: turn → pages   // 影子账
//! engine ensure_for_len(table, target)              // 不看任何票据
//! ```
//!
//! 现在:
//!
//! ```text
//! Acquire::Capacity { reserve: Some(..) } → Grant
//! ensure_for_len(grant, table, target)    → 只消费 grant
//! Release                                 → 归还 grant
//! sched_policy::StoreFacts.reserved_pages → 本账的 total slots
//! ```
//!
//! 语义:
//! - `Grant.slots` = **准入面**批准总量(正常档 = 整条上下文;超卖档 = 工作集);
//! - `Grant.alloc_slots` = **分配面**可消费总量(超卖档 = 整条 ctx 块表上限);
//! - `remaining_slots` = 分配面里还没被 `ensure_for_len` 兑现的额度;
//! - `reserved_slots()` = Σ`Grant.slots`(总量),不是 remaining ——
//!   已兑现的槽已经变成活跃块,不能从“承诺面”里减掉;否则新 turn
//!   会把同一批容量再批一次。
//! - `consume` 只减 remaining;`refund` 只用于分配失败回滚;
//! - `release_turn` 幂等(无 grant = 返回空表)。

use std::collections::{BTreeMap, BTreeSet};

use crate::utils::error::{StoreError, StoreResult};
use crate::tier::Owner;

/// 预约身份(单调递增;turn 内可有多张票)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReservationId(pub u64);

impl ReservationId {
    /// 原始 id(报告/日志用)。
    pub fn get(self) -> u64 {
        self.0
    }
}

/// 票的用途。KV 准入只读 `ActiveFloor`；Load/Row/Snap/Temp 分维度记账。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReservationKind {
    /// 活跃 turn 的设备槽地板(准入时一次批准,`ensure_for_len` 逐页消费)。
    ActiveFloor,
    /// 前缀回灌(host → device)的临时槽。
    Load,
    /// GDN 行。
    Row,
    /// 状态快照。
    Snap,
    /// 临时工作区。
    Temp,
}

impl ReservationKind {
    /// 稳定标签(日志/报告)。
    pub fn label(self) -> &'static str {
        match self {
            Self::ActiveFloor => "active_floor",
            Self::Load => "load",
            Self::Row => "row",
            Self::Snap => "snap",
            Self::Temp => "temp",
        }
    }
}

/// 按用途汇总的票账（报告/`/debug/vram` 用；不参与准入判决）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrantReport {
    /// 用途标签。
    pub kind: &'static str,
    /// 在册票数。
    pub grants: usize,
    /// 准入面总槽。
    pub slots: usize,
    /// 准入面总字节。
    pub bytes: usize,
    /// 去重 turn 数。
    pub turns: usize,
}

/// 一张已批准的票。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grant {
    /// 票号。
    pub id: ReservationId,
    /// 归属 turn。
    pub turn: u64,
    /// 归属主体。
    pub owner: Owner,
    /// 用途。
    pub kind: ReservationKind,
    /// **准入面**批准总量(槽;超卖档 = 工作集，不是整条 ctx)。
    pub slots: usize,
    /// **准入面**批准总字节(`slots × slot_bytes`)。
    pub bytes: usize,
    /// **分配面**可消费总量(槽;超卖档 = 整条 ctx 的块表上限)。
    pub alloc_slots: usize,
    /// **分配面**可消费总字节。
    pub alloc_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    grant: Grant,
    remaining_slots: usize,
    remaining_bytes: usize,
}

/// 预约账(store 自持;`StoreCore` 的组合方法负责加锁/接线)。
#[derive(Debug, Default)]
pub struct ReservationLedger {
    next: u64,
    entries: BTreeMap<ReservationId, Entry>,
}

impl ReservationLedger {
    /// 空账。
    pub fn new() -> Self {
        Self::default()
    }

    /// 批准一张票。`slots = 0` = 调用方错配(响亮拒)。
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    pub fn grant(
        &mut self,
        turn: u64,
        owner: Owner,
        kind: ReservationKind,
        slots: usize,
        bytes: usize,
        alloc_slots: usize,
        alloc_bytes: usize,
    ) -> StoreResult<Grant> {
        if slots == 0 || alloc_slots == 0 {
            return Err(StoreError::Budget(
                "ReservationLedger::grant: slots/alloc_slots = 0(空票无意义)".into(),
            ));
        }
        if alloc_slots < slots || alloc_bytes < bytes {
            return Err(StoreError::Budget(format!(
                "ReservationLedger::grant: 分配面 {alloc_slots} 槽/{alloc_bytes}B                  小于准入面 {slots} 槽/{bytes}B"
            )));
        }
        let id = ReservationId(self.next);
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| StoreError::Invariant("ReservationId 溢出".into()))?;
        let grant = Grant {
            id,
            turn,
            owner,
            kind,
            slots,
            bytes,
            alloc_slots,
            alloc_bytes,
        };
        self.entries.insert(
            id,
            Entry {
                grant,
                remaining_slots: alloc_slots,
                remaining_bytes: alloc_bytes,
            },
        );
        Ok(grant)
    }

    /// 消费 `slots` 个槽(只减 remaining;总量保留给准入面)。
    pub fn consume(&mut self, id: ReservationId, slots: usize, bytes: usize) -> StoreResult<()> {
        let e = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| StoreError::Unknown(format!("grant {id:?} 不在账")))?;
        if e.remaining_slots < slots || e.remaining_bytes < bytes {
            // 诊断面必须**可行动**:光有 id 无法判断是“分配面算小了”还是
            // “同一张票被重复消费”(2026-10-28 排障时这两者代价差一个数量级)。
            let used_slots = e.grant.alloc_slots.saturating_sub(e.remaining_slots);
            let used_bytes = e.grant.alloc_bytes.saturating_sub(e.remaining_bytes);
            return Err(StoreError::Budget(format!(
                "grant {id:?} 额度不足:要 {slots} 槽/{bytes}B,剩 {} 槽/{}B\
                 (票:turn {} {:?};分配面 {} 槽/{}B,已消费 {used_slots} 槽/{used_bytes}B)",
                e.remaining_slots,
                e.remaining_bytes,
                e.grant.turn,
                e.grant.kind,
                e.grant.alloc_slots,
                e.grant.alloc_bytes
            )));
        }
        e.remaining_slots -= slots;
        e.remaining_bytes -= bytes;
        Ok(())
    }

    /// 回滚一次 `consume`(分配失败时;不得回滚超过 remaining + 已消费)。
    pub fn refund(&mut self, id: ReservationId, slots: usize, bytes: usize) -> StoreResult<()> {
        let e = self
            .entries
            .get_mut(&id)
            .ok_or_else(|| StoreError::Unknown(format!("grant {id:?} 不在账")))?;
        let new_slots = e
            .remaining_slots
            .checked_add(slots)
            .ok_or_else(|| StoreError::Invariant("grant refund 槽溢出".into()))?;
        let new_bytes = e
            .remaining_bytes
            .checked_add(bytes)
            .ok_or_else(|| StoreError::Invariant("grant refund 字节溢出".into()))?;
        if new_slots > e.grant.alloc_slots || new_bytes > e.grant.alloc_bytes {
            return Err(StoreError::Invariant(format!(
                "grant {id:?} 回滚越界:remaining {new_slots}/{new_bytes} > total {}/{}",
                e.grant.alloc_slots, e.grant.alloc_bytes
            )));
        }
        e.remaining_slots = new_slots;
        e.remaining_bytes = new_bytes;
        Ok(())
    }

    /// 归还一张票。
    #[allow(dead_code)]
    pub fn release(&mut self, id: ReservationId) -> StoreResult<Grant> {
        self.entries
            .remove(&id)
            .map(|e| e.grant)
            .ok_or_else(|| StoreError::Unknown(format!("grant {id:?} 不在账")))
    }

    /// 查某 turn 的指定用途票号（turn 内准入票按需消费）。
    pub(crate) fn find_turn_grant(
        &self,
        turn: u64,
        kind: ReservationKind,
    ) -> Option<ReservationId> {
        self.entries
            .iter()
            .find(|(_, e)| e.grant.turn == turn && e.grant.kind == kind)
            .map(|(id, _)| *id)
    }

    /// 归还一个 turn 的全部票(幂等;释放顺序按 id)。
    pub fn release_turn(&mut self, turn: u64) -> Vec<Grant> {
        let ids: Vec<ReservationId> = self
            .entries
            .iter()
            .filter(|(_, e)| e.grant.turn == turn)
            .map(|(id, _)| *id)
            .collect();
        ids.into_iter()
            .filter_map(|id| self.entries.remove(&id).map(|e| e.grant))
            .collect()
    }

    /// 查票(诊断)。
    #[cfg(test)]
    pub fn get(&self, id: ReservationId) -> Option<Grant> {
        self.entries.get(&id).map(|e| e.grant)
    }

    /// 剩余可消费槽。
    #[cfg(test)]
    pub fn remaining_slots(&self, id: ReservationId) -> Option<usize> {
        self.entries.get(&id).map(|e| e.remaining_slots)
    }

    /// 准入面:所有票的**批准总量**之和(已消费的槽变成活跃块,不能减)。
    #[cfg(test)]
    pub fn reserved_slots(&self) -> usize {
        self.entries.values().map(|e| e.grant.slots).sum()
    }

    /// 某一用途的批准总槽（KV 准入只读 `ActiveFloor`）。
    pub fn reserved_slots_of(&self, kind: ReservationKind) -> usize {
        self.entries
            .values()
            .filter(|e| e.grant.kind == kind)
            .map(|e| e.grant.slots)
            .sum()
    }

    /// 某一用途的批准总字节。
    pub fn reserved_bytes_of(&self, kind: ReservationKind) -> usize {
        self.entries
            .values()
            .filter(|e| e.grant.kind == kind)
            .map(|e| e.grant.bytes)
            .sum()
    }

    /// 按用途汇总（报告面；不改变任何账）。
    pub fn report(&self) -> Vec<GrantReport> {
        #[derive(Default)]
        struct Acc {
            grants: usize,
            slots: usize,
            bytes: usize,
            turns: BTreeSet<u64>,
        }
        let mut by_kind: BTreeMap<ReservationKind, Acc> = BTreeMap::new();
        for e in self.entries.values() {
            let a = by_kind.entry(e.grant.kind).or_default();
            a.grants += 1;
            a.slots += e.grant.slots;
            a.bytes += e.grant.bytes;
            a.turns.insert(e.grant.turn);
        }
        by_kind
            .into_iter()
            .map(|(kind, a)| GrantReport {
                kind: kind.label(),
                grants: a.grants,
                slots: a.slots,
                bytes: a.bytes,
                turns: a.turns.len(),
            })
            .collect()
    }

    /// 在册 turn 数(去重;槽位策略用)。
    pub fn in_flight_turns(&self) -> usize {
        self.entries
            .values()
            .map(|e| e.grant.turn)
            .collect::<BTreeSet<_>>()
            .len()
    }

    /// 在册票数。
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grant_consume_and_release_are_balanced() {
        let mut l = ReservationLedger::new();
        let g = l
            .grant(
                7,
                Owner::Turn(7),
                ReservationKind::ActiveFloor,
                10,
                10 << 20,
                10,
                10 << 20,
            )
            .expect("grant");
        assert_eq!(l.reserved_slots(), 10);
        assert_eq!(l.in_flight_turns(), 1);
        l.consume(g.id, 4, 4 << 20).expect("consume");
        assert_eq!(l.remaining_slots(g.id), Some(6));
        assert_eq!(l.reserved_slots(), 10, "总量不因消费而减少");
        l.release_turn(7);
        assert_eq!(l.reserved_slots(), 0);
        assert!(l.release_turn(7).is_empty(), "重复归还幂等");
    }

    #[test]
    fn over_consume_is_loud_and_does_not_mutate() {
        let mut l = ReservationLedger::new();
        let g = l
            .grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 2, 2, 2, 2)
            .expect("grant");
        let err = l.consume(g.id, 3, 3).expect_err("超额必须拒");
        assert!(matches!(err, StoreError::Budget(_)));
        assert_eq!(l.remaining_slots(g.id), Some(2), "失败不得部分扣账");
        l.consume(g.id, 2, 2).expect("刚好");
        assert_eq!(l.remaining_slots(g.id), Some(0));
    }

    #[test]
    fn refund_restores_only_up_to_total() {
        let mut l = ReservationLedger::new();
        let g = l
            .grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 2, 2, 2, 2)
            .expect("grant");
        l.consume(g.id, 1, 1).expect("consume");
        l.refund(g.id, 1, 1).expect("refund");
        let err = l.refund(g.id, 1, 1).expect_err("回滚越界必须拒");
        assert!(matches!(err, StoreError::Invariant(_)));
        assert_eq!(l.remaining_slots(g.id), Some(2));
    }

    #[test]
    fn multi_turn_count_is_deduplicated() {
        let mut l = ReservationLedger::new();
        l.grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 1, 1, 1, 1)
            .expect("a");
        l.grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 1, 1, 1, 1)
            .expect("b");
        l.grant(2, Owner::Turn(2), ReservationKind::ActiveFloor, 1, 1, 1, 1)
            .expect("c");
        assert_eq!(l.len(), 3);
        assert_eq!(l.in_flight_turns(), 2);
        assert_eq!(l.reserved_slots(), 3);
    }

    #[test]
    fn oversub_admission_and_allocation_faces_are_separate() {
        let mut l = ReservationLedger::new();
        let g = l
            .grant(
                1,
                Owner::Turn(1),
                ReservationKind::ActiveFloor,
                2,
                2 << 20,
                10,
                10 << 20,
            )
            .expect("grant");
        assert_eq!(l.reserved_slots(), 2, "准入面只看工作集");
        assert_eq!(l.remaining_slots(g.id), Some(10), "分配面可长到整条 ctx");
        l.consume(g.id, 8, 8 << 20).expect("消费 8 页");
        assert_eq!(l.reserved_slots(), 2, "消费不改变准入面");
        assert_eq!(l.remaining_slots(g.id), Some(2));
    }

    #[test]
    fn kinds_are_accounted_separately() {
        let mut l = ReservationLedger::new();
        l.grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 2, 2, 2, 2)
            .expect("floor");
        l.grant(1, Owner::Turn(1), ReservationKind::Row, 1, 1, 1, 1)
            .expect("row");
        l.grant(1, Owner::Turn(1), ReservationKind::Load, 3, 3, 3, 3)
            .expect("load");
        l.grant(1, Owner::Turn(1), ReservationKind::Snap, 1, 1, 1, 1)
            .expect("snap");
        l.grant(1, Owner::Turn(1), ReservationKind::Temp, 4, 4, 4, 4)
            .expect("temp");
        assert_eq!(l.reserved_slots(), 11, "全用途合计");
        assert_eq!(
            l.reserved_slots_of(ReservationKind::ActiveFloor),
            2,
            "KV 准入只看 ActiveFloor"
        );
        assert_eq!(l.reserved_slots_of(ReservationKind::Load), 3);
        assert_eq!(l.reserved_slots_of(ReservationKind::Row), 1);
        assert_eq!(l.reserved_slots_of(ReservationKind::Snap), 1);
        assert_eq!(l.reserved_slots_of(ReservationKind::Temp), 4);
        let report = l.report();
        assert_eq!(report.len(), 5, "每种用途一行:{report:?}");
        assert!(report.iter().any(|r| r.kind == "row" && r.slots == 1));
    }

    #[test]
    fn alloc_face_cannot_be_smaller_than_admission_face() {
        let mut l = ReservationLedger::new();
        assert!(matches!(
            l.grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 4, 4, 2, 2),
            Err(StoreError::Budget(_))
        ));
    }

    #[test]
    fn zero_slot_grant_is_rejected() {
        let mut l = ReservationLedger::new();
        assert!(matches!(
            l.grant(1, Owner::Turn(1), ReservationKind::ActiveFloor, 0, 0, 0, 0),
            Err(StoreError::Budget(_))
        ));
    }
}
