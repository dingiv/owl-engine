//! 准入 / Grant / 预算子结构（`AdmissionStore`）。
//!
//! 所有权：准入策略、活跃 turn 账、ReservationLedger、预算、驱逐策略和
//! 整枝塌缩开关。`StoreCore` 只做跨账域编排与容量计划所需的几何查询。

use crate::budget::{Admission, VramBudget};
use crate::error::{StoreError, StoreResult};
use crate::policy::AdmissionPolicy;
use crate::policy::EvictPolicy;
use crate::policy::LruPolicy;
use crate::reservations::{Grant, ReservationId, ReservationKind, ReservationLedger};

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
        }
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
    pub fn note_recall(&self, selected: &[crate::id::ChainHash]) -> StoreResult<()> {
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
