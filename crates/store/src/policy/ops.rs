//! `StoreCore` 的准入占用 / Grant 账（engine 决策后 commit / 终局归还）。

use crate::pool::*;

// `StoreCore` 的准入 / Grant 账（2026-11-18 S2a 从 `core.rs` 拆出）。
//
// 只碰 store 自己的账：plan 是纯 dry-run，commit 按 engine 报回的实际值落账。
// 真正的 I/O 在 engine；这里没有 `DeviceClient`，也没有事务对象。



impl StoreCore {
    /// **提交准入状态**：engine 按 plan 做完后，把**实际值**报给 store。
    ///
    /// 这是独立的状态修改 API，不是事务：没有 open/commit/abort 三态，
    /// 也没有回滚日志。`plan` 不传进来；engine 只报实际批准的
    /// `floor_bytes / reserved_slots / alloc_slots`。
    ///
    /// 可失败前置（turn 重复、GDN 行耗尽/重复）都在第一次改账前检查；
    /// 调用方应只在 plan 为 `Admit` 后调用。
    pub fn commit_admission(
        &mut self,
        turn: u64,
        floor_bytes: usize,
        reserved_slots: usize,
        alloc_slots: usize,
    ) -> StoreResult<AdmissionApplied> {
        if turn == 0 {
            return Err(StoreError::Invariant(
                "commit_admission: turn = 0（缺少归属）".into(),
            ));
        }
        if self.gate.admission.has_active(turn) {
            return Err(StoreError::Invariant(format!(
                "commit_admission: turn {turn} 已在准入账"
            )));
        }
        // 行是唯一可能被“借空”的资源；先看，再改账。
        if self.snapshot.state.rows_free() == 0 {
            return Err(StoreError::Exhausted("GDN 行耗尽".into()));
        }
        let owner = crate::tier::Owner::Turn(turn);
        if self.snapshot.state.row_owners().any(|(_, o)| o == owner) {
            return Err(StoreError::Invariant(format!(
                "commit_admission: turn {turn} 已占一行"
            )));
        }
        // 先做会失败且会改账的 Grant；失败时尚未动 admission/行。
        let grant = self.reserve_capacity(
            turn,
            reserved_slots,
            alloc_slots,
            ReservationKind::ActiveFloor,
        )?;
        // 到这里前置已成立：准入登记、借行、行票都不会因资源不足失败。
        // `floor_bytes` 不是报告字段：它必须立刻进入准入账；
        // 否则同一拍内下一次 plan 会把刚提交的 turn 当成零地板。
        self.gate.admission.admit(turn, floor_bytes, 0)?;
        let gdn_row = self.snapshot.state.borrow_row(owner)?;
        let row_grant = self.reserve_row(turn)?;
        Ok(AdmissionApplied {
            turn,
            grant,
            gdn_row,
            row_grant,
            floor_bytes,
        })
    }
    /// **批准一张容量票**(准入后;store 账)。`slots` = 整条上下文/生成预算页面。
    pub(crate) fn reserve_capacity(
        &mut self,
        turn: u64,
        slots: usize,
        alloc_slots: usize,
        kind: ReservationKind,
    ) -> StoreResult<Grant> {
        let slot_bytes = self.kv_blocks.slot_bytes();
        let bytes = slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| StoreError::Budget("reserve_capacity: 字节溢出".into()))?;
        let alloc_bytes = alloc_slots
            .checked_mul(slot_bytes)
            .ok_or_else(|| StoreError::Budget("reserve_capacity: 分配面字节溢出".into()))?;
        self.gate
            .reserve_direct(turn, kind, slots, bytes, alloc_slots, alloc_bytes)
    }

    /// 为 active turn 预留一条快照槽并消费它的容量（核心组合口）。
    pub fn reserve_snap_for_turn(&mut self, turn: u64) -> StoreResult<()> {
        let grant = self.reserve_snap(turn)?;
        let bytes = self.snap_file_bytes();
        self.gate.consume_capacity(grant.id, 1, bytes)?;
        Ok(())
    }

    /// GDN 行票（1 行 = `row_bytes`；turn 生命周期）。
    pub fn reserve_row(&mut self, turn: u64) -> StoreResult<Grant> {
        let bytes = self.snapshot.state.row_bytes();
        self.gate
            .reserve_direct(turn, ReservationKind::Row, 1, bytes, 1, bytes)
    }

    /// 前缀回灌票（`blocks` 个 KV 槽；turn 生命周期）。
    pub(crate) fn reserve_load(&mut self, turn: u64, blocks: usize) -> StoreResult<Grant> {
        let bytes = blocks
            .checked_mul(self.kv_blocks.slot_bytes())
            .ok_or_else(|| StoreError::Budget("reserve_load: 字节溢出".into()))?;
        self.gate
            .reserve_direct(turn, ReservationKind::Load, blocks, bytes, blocks, bytes)
    }

    /// 快照设备槽票(1 条 = **一条快照的总字节** `snap_bytes × world`;
    /// 与下沉检查/宿主块/盘文件同一口径 —— TP 下按单 rank 记会少一半,
    /// 消费时立刻撞「额度不足 159MB vs 79MB」)。
    pub(crate) fn reserve_snap(&mut self, turn: u64) -> StoreResult<Grant> {
        let bytes = self.snap_file_bytes();
        self.gate
            .reserve_direct(turn, ReservationKind::Snap, 1, bytes, 1, bytes)
    }

    /// **turn 终局单一围栏**：把该 turn 在 store 里的**一切**一次归还 ——
    /// Grant（ReservationLedger）+ 准入账（Admission）+ GDN 行（StateStore）。
    ///
    /// 为什么必须原子成一处：三本账同源（turn 生命周期），拆成三个调用就必然
    /// 出现"还了票没还准入 / 还了准入没还行"的半态 —— 2026-11-06 真机 3080：
    /// `start_one` 在 `admit + borrow_row` 之后失败，三本账只还了票，
    /// 准入与行永久挂着 ⇒ 之后每个请求都撞"活跃 turn 天花板(1/1)"。
    ///
    /// 幂等：重复调用 = 全零报告。**调用方只该调这一个**，不要再分三步。
    pub fn finish_turn(&mut self, turn: u64) -> StoreResult<TurnRelease> {
        // 先做会失败的行归还：它 Err 时 grants/admission 尚未动，不留半态。
        let row = self
            .snapshot
            .state
            .release_row_of(crate::tier::Owner::Turn(turn))?;
        let grants = self.gate.release_turn_grants(turn).len();
        // 幂等仅限 Unknown；其它错误原样上抛，不能吞成 false。
        let admission = match self.gate.admission.release(turn) {
            Ok(_) => true,
            Err(StoreError::Unknown(_)) => false,
            Err(e) => return Err(e),
        };
        Ok(TurnRelease {
            admission,
            grants,
            row,
        })
    }

    /// **孤儿收口**：准入账里有、但不在 `live`（引擎当前活跃集）里的 turn。
    ///
    /// 这种条目只可能来自"start 半态"（`finish_turn` 没跑到）。引擎在
    /// `abandon` 拿不到归属 turn 时调它 —— 保证泄漏能自愈，而不是永久占天花板。
    pub fn finish_orphan_turns(&mut self, live: &[u64]) -> StoreResult<Vec<(u64, TurnRelease)>> {
        let orphans: Vec<u64> = self
            .gate
            .admission
            .active_ids()
            .filter(|id| !live.contains(id))
            .collect();
        let mut out = Vec::with_capacity(orphans.len());
        for id in orphans {
            out.push((id, self.finish_turn(id)?));
        }
        Ok(out)
    }

}

impl Store {
    /// 使用即触达（快照出序/淘汰的真源）。
    pub fn touch_snap(&mut self, key: crate::SnapKey) {
        self.core.snapshot.state.touch(key);
    }

    /// 为 turn 预留一张快照槽位票（turn 生命周期）。
    pub fn reserve_snap_for_turn(&mut self, turn: u64) -> crate::StoreResult<()> {
        self.core.reserve_snap_for_turn(turn)
    }



    /// 快照受害者出序（store 唯一策略）。
    pub fn snap_victim_order(
        &self,
        protect: &[crate::SnapKey],
    ) -> crate::StoreResult<Vec<crate::SnapKey>> {
        self.core.snap_victim_order(protect)
    }

    /// 快照宿主层空槽数。
    pub(crate) fn snap_host_free_slots(&self) -> crate::StoreResult<usize> {
        self.core.snapshot.host.free_slots()
    }

    /// 打开一批回灌票：Load + Temp 各一张并消费容量（turn 生命周期内归还）。
    pub fn open_load_grants(
        &mut self,
        turn: u64,
        slots: usize,
        bytes: usize,
    ) -> crate::StoreResult<()> {
        let load_grant = self.core.reserve_load(turn, slots)?;
        self.core
            .gate
            .consume_capacity(load_grant.id, slots, bytes)?;
        let temp_grant = self.core.gate.reserve_temp(turn, slots, bytes)?;
        self.core
            .gate
            .consume_capacity(temp_grant.id, slots, bytes)?;
        Ok(())
    }

    /// KV 块账房统计。
    pub fn kv_stats(&self) -> crate::KvStats {
        self.core.kv_blocks.kv_stats()
    }

    /// KV 盘账驻留块数。
    pub(crate) fn kv_disk_resident_count(&self) -> usize {
        self.core.disk.kv_disk_resident_count()
    }

    /// 宿主树账对账（清无内容幽灵条目）。
    pub fn reconcile_host_presence(&mut self) -> crate::StoreResult<usize> {
        self.core.reconcile_host_presence()
    }

}
