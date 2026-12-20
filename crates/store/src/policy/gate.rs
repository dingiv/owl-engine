//! 准入 / Grant / 预算子结构（`AdmissionStore`）。
//!
//! 所有权：准入策略、活跃 turn 账、ReservationLedger、预算、驱逐策略和
//! 整枝塌缩开关。`StoreCore` 只做跨账域编排与容量计划所需的几何查询。

use crate::policy::budget::{Admission, VramBudget};
use crate::utils::error::{StoreError, StoreResult};
use crate::policy::AdmissionPolicy;
use crate::policy::EvictPolicy;
use crate::policy::LruPolicy;
use crate::policy::reservations::{Grant, ReservationId, ReservationKind, ReservationLedger};
use std::collections::{BTreeMap, BTreeSet};

/// 准入门控判决（会话守卫 / 槽位 / 退避）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionGateVerdict {
    /// 通过门控，可继续问 store 的容量计划。
    Admit,
    /// 留队（同会话串行 / 槽位满 / 退避窗口内）。
    Hold,
}

impl AdmissionGateVerdict {
    /// 是否通过门控（engine 只需这一步，不必匹配内部枚举）。
    pub fn is_admit(self) -> bool {
        matches!(self, Self::Admit)
    }
}

/// 准入门控状态（engine 只报事实，状态与策略在 store）。
#[derive(Debug, Default)]
struct AdmissionGate {
    /// 会话 → 在场 turn（同会话并发守卫；值 = turn id）。
    sess_turn: BTreeMap<u64, u64>,
    /// 退避表：会话 → 最近一次拒绝时刻（毫秒）。
    backoff: BTreeMap<u64, u64>,
    /// 已放行的 turn 集合（幂等；重复 Admit 不允许）。
    once: BTreeSet<u64>,
}

#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
impl AdmissionGate {
    const BACKOFF_MS: u64 = 200;

    fn decide(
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

    fn note_started(&mut self, turn: u64, session: u64) {
        if self.once.insert(turn) {
            self.sess_turn.insert(session, turn);
        }
    }

    fn note_finished(&mut self, turn: u64) {
        self.once.remove(&turn);
        self.sess_turn.retain(|_, t| *t != turn);
    }

    fn note_rejected(&mut self, session: u64, now_ms: u64) {
        self.backoff.insert(session, now_ms);
    }

    fn in_flight(&self) -> usize {
        self.once.len()
    }
}

/// 准入状态机 + 票账 + 卡级预算。
pub struct AdmissionStore {
    /// 准入姿态（满时队列/拒绝等）。
    pub(crate) policy: AdmissionPolicy,
    /// 活跃 turn 在飞账。
    pub(crate) admission: Admission,
    /// Grant / Reservation 账。
    pub(crate) reservations: ReservationLedger,
    /// 卡级预算分解。
    pub(crate) budget: VramBudget,
    /// 驱逐策略。
    pub(crate) evict: Box<dyn EvictPolicy>,
    /// 整枝塌缩开关。
    pub(crate) bulk_drop_when_tier_full: bool,
    /// 准入门控状态（会话守卫 / 退避 / once）。
    gate: AdmissionGate,
}

impl AdmissionStore {
    /// 装配（boot 一次）。
    pub(crate) fn new(policy: AdmissionPolicy, budget: VramBudget) -> Self {
        Self {
            policy,
            admission: Admission::new(),
            reservations: ReservationLedger::new(),
            budget,
            evict: Box::new(LruPolicy),
            bulk_drop_when_tier_full: false,
            gate: AdmissionGate::default(),
        }
    }

    /// 准入门控：会话守卫 → 槽位 → 退避（内存预算仍由 plan_admission 决定）。
    pub fn gate_decide(
        &self,
        session: u64,
        turn: u64,
        in_flight_turns: usize,
        n_slots: usize,
        now_ms: u64,
    ) -> AdmissionGateVerdict {
        self.gate
            .decide(session, turn, in_flight_turns, n_slots, now_ms)
    }

    /// turn 真正起跑后登记会话守卫（幂等）。
    pub fn note_admission_started(&mut self, turn: u64, session: u64) {
        self.gate.note_started(turn, session);
    }

    /// turn 终局归还会话守卫（幂等）。
    pub fn note_admission_finished(&mut self, turn: u64) {
        self.gate.note_finished(turn);
    }

    /// 记录拒绝时刻（退避窗口用）。
    pub fn note_admission_rejected(&mut self, session: u64, now_ms: u64) {
        self.gate.note_rejected(session, now_ms);
    }

    /// 已放行 turn 数（诊断/测试）。
#[allow(dead_code)] // 低层/测试内部 API：公开面收窄后仅内部或诊断路径使用
    pub fn admission_in_flight(&self) -> usize {
        self.gate.in_flight()
    }

    /// 登记一个活跃 turn（测试旧路径）。
    pub fn register_active_turn(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        elastic_bytes: usize,
    ) -> StoreResult<()> {
        self.admission.admit(turn, floor_bytes, elastic_bytes)
    }

    /// 通用票。
    pub fn reserve_direct(
        &mut self,
        turn: u64,
        kind: ReservationKind,
        slots: usize,
        bytes: usize,
        alloc_slots: usize,
        alloc_bytes: usize,
    ) -> StoreResult<Grant> {
        if turn == 0 {
            return Err(StoreError::Invariant(
                "reserve_direct: turn = 0(票必须有 turn 归属)".into(),
            ));
        }
        self.reservations.grant(
            turn,
            crate::tier::Owner::Turn(turn),
            kind,
            slots,
            bytes,
            alloc_slots,
            alloc_bytes,
        )
    }

    /// 消费一张票的额度。
    pub fn consume_capacity(
        &mut self,
        id: ReservationId,
        slots: usize,
        bytes: usize,
    ) -> StoreResult<()> {
        self.reservations.consume(id, slots, bytes)
    }

    /// 归还一张票。
    #[allow(dead_code)]
    pub fn release_grant(&mut self, id: ReservationId) -> StoreResult<Grant> {
        self.reservations.release(id)
    }

    /// 归还一个 turn 的全部票。
    pub fn release_turn_grants(&mut self, turn: u64) -> Vec<Grant> {
        self.reservations.release_turn(turn)
    }

    /// 准入面已批准槽数。
    pub fn reserved_slots(&self) -> usize {
        self.reservations
            .reserved_slots_of(ReservationKind::ActiveFloor)
    }

    /// 准入面已批准字节。
    pub fn reserved_bytes(&self) -> usize {
        self.reservations
            .reserved_bytes_of(ReservationKind::ActiveFloor)
    }

    /// 在册 turn 数。
    pub fn in_flight_turns(&self) -> usize {
        self.reservations.in_flight_turns()
    }

    /// 可驱逐面字节（缓存 + 弹性）。
    pub fn evictable_bytes(&self) -> usize {
        self.admission.cache_bytes() + self.admission.elastic_bytes()
    }
    /// 换驱逐策略（策略对象可换，判据不散）。
    pub fn set_evict_policy(&mut self, p: Box<dyn EvictPolicy>) {
        self.evict = p;
    }

    /// 驱逐策略名。
    pub fn evict_policy_name(&self) -> &'static str {
        self.evict.name()
    }

    /// 召回信号转发。
    pub fn note_recall(&self, selected: &[crate::utils::id::ChainHash]) -> StoreResult<()> {
        self.evict.note_recall(selected)
    }

    /// 临时工作区票。
    pub fn reserve_temp(&mut self, turn: u64, slots: usize, bytes: usize) -> StoreResult<Grant> {
        self.reserve_direct(turn, ReservationKind::Temp, slots, bytes, slots, bytes)
    }

    /// 整枝塌缩开关。
    pub fn set_bulk_drop_when_tier_full(&mut self, on: bool) {
        self.bulk_drop_when_tier_full = on;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_checks_session_slots_backoff_and_idempotence() {
        let mut gate = AdmissionGate::default();
        // 首会话首 turn：放行；起跑后同会话第二 turn 必须 Hold。
        assert_eq!(gate.decide(10, 1, 0, 2, 0), AdmissionGateVerdict::Admit);
        gate.note_started(1, 10);
        assert_eq!(gate.decide(10, 2, 1, 2, 0), AdmissionGateVerdict::Hold);
        // 槽位满：新会话也 Hold。
        assert_eq!(gate.decide(11, 3, 2, 2, 0), AdmissionGateVerdict::Hold);
        // 终局释放后放行。
        gate.note_finished(1);
        assert_eq!(gate.decide(11, 3, 0, 2, 0), AdmissionGateVerdict::Admit);
        // 退避 200ms：窗口内 Hold，过期后放行。
        gate.note_rejected(11, 1_000);
        assert_eq!(gate.decide(11, 4, 0, 2, 1_199), AdmissionGateVerdict::Hold);
        assert_eq!(gate.decide(11, 4, 0, 2, 1_200), AdmissionGateVerdict::Admit);
        // gate.decide 只读：Hold 判决不改在跑者账。
        let before = gate.in_flight();
        assert_eq!(gate.decide(11, 4, 0, 2, 1_199), AdmissionGateVerdict::Hold);
        assert_eq!(gate.in_flight(), before);
        // note_started / note_finished 幂等。
        gate.note_started(5, 12);
        gate.note_started(5, 12);
        assert_eq!(gate.in_flight(), 1);
        gate.note_finished(5);
        gate.note_finished(5);
        assert_eq!(gate.in_flight(), 0);
    }
}
