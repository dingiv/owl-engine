//! **准入门控状态机**（Phase 1.4：自 Store `policy/gate.rs` 迁回 engine）。
//!
//! 会话并发守卫 / 槽位 / 退避窗口都属于 turn 准入运行态，不是存储资产；
//! Store 只保留 `plan_admission` / `commit_admission` / `finish_turn` 的
//! 存储账决策。

use std::collections::{BTreeMap, BTreeSet};

/// 准入门控判决（会话守卫 / 槽位 / 退避）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdmissionGateVerdict {
    /// 通过门控，可继续问容量计划。
    Admit,
    /// 留队（同会话串行 / 槽位满 / 退避窗口内）。
    Hold,
}

impl AdmissionGateVerdict {
    /// 是否通过门控。
    pub(crate) fn is_admit(self) -> bool {
        matches!(self, Self::Admit)
    }
}

/// 准入门控状态（engine 自持；只报 turn 生命周期事实）。
#[derive(Debug, Default)]
pub(crate) struct AdmissionGate {
    /// 会话 → 在场 turn（同会话并发守卫；值 = turn id）。
    sess_turn: BTreeMap<u64, u64>,
    /// 退避表：会话 → 最近一次拒绝时刻（毫秒）。
    backoff: BTreeMap<u64, u64>,
    /// 已放行的 turn 集合（幂等；重复 Admit 不允许）。
    once: BTreeSet<u64>,
}

impl AdmissionGate {
    const BACKOFF_MS: u64 = 200;

    pub(crate) fn decide(
        &self,
        session: u64,
        turn: u64,
        in_flight_turns: usize,
        n_slots: usize,
        now_ms: u64,
    ) -> AdmissionGateVerdict {
        if let Some(t) = self.sess_turn.get(&session) {
            if *t != turn {
                return AdmissionGateVerdict::Hold;
            }
        }
        if in_flight_turns >= n_slots.max(1) {
            return AdmissionGateVerdict::Hold;
        }
        if let Some(ts) = self.backoff.get(&session) {
            if now_ms.saturating_sub(*ts) < Self::BACKOFF_MS {
                return AdmissionGateVerdict::Hold;
            }
        }
        AdmissionGateVerdict::Admit
    }

    pub(crate) fn note_started(&mut self, turn: u64, session: u64) {
        if self.once.insert(turn) {
            self.sess_turn.insert(session, turn);
        }
    }

    pub(crate) fn note_finished(&mut self, turn: u64) {
        self.once.remove(&turn);
        self.sess_turn.retain(|_, t| *t != turn);
    }

    pub(crate) fn note_rejected(&mut self, session: u64, now_ms: u64) {
        self.backoff.insert(session, now_ms);
    }

    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.once.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_checks_session_slots_backoff_and_idempotence() {
        let mut gate = AdmissionGate::default();
        assert_eq!(gate.decide(10, 1, 0, 2, 0), AdmissionGateVerdict::Admit);
        gate.note_started(1, 10);
        assert_eq!(gate.decide(10, 2, 1, 2, 0), AdmissionGateVerdict::Hold);
        assert_eq!(gate.decide(11, 3, 2, 2, 0), AdmissionGateVerdict::Hold);
        gate.note_finished(1);
        assert_eq!(gate.decide(11, 3, 0, 2, 0), AdmissionGateVerdict::Admit);
        gate.note_rejected(11, 1_000);
        assert_eq!(gate.decide(11, 4, 0, 2, 1_199), AdmissionGateVerdict::Hold);
        assert_eq!(gate.decide(11, 4, 0, 2, 1_200), AdmissionGateVerdict::Admit);
        let before = gate.in_flight();
        assert_eq!(gate.decide(11, 4, 0, 2, 1_199), AdmissionGateVerdict::Hold);
        assert_eq!(gate.in_flight(), before);
        gate.note_started(5, 12);
        gate.note_started(5, 12);
        assert_eq!(gate.in_flight(), 1);
        gate.note_finished(5);
        gate.note_finished(5);
        assert_eq!(gate.in_flight(), 0);
    }
}
