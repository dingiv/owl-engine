//! `StoreCore` 的容量计划入口（纯 host，零 I/O）。

use crate::pool::*;

impl StoreCore {
    /// **共享宿主层的可用字节**（唯一口径：预算余量 + 两个账域空转缓冲）。
    ///
    /// 为什么必须把空转加回来（2026-12-03 定谳）：`SharedTierBudget::used_bytes()`
    /// 按设计包含"空转缓冲"（已分配、可立即复用的 pinned 块）。若计划面只看
    /// `available_bytes()`，这些可复用缓冲就成了"既占预算又不可用"，宿主看起来
    /// 永远满 —— 实测 resident 950 MiB / 池 8 GiB 却报 `available = 4.3 MiB`，
    /// 于是把 KV 整链判给磁盘，下一轮再从盘读回（每轮 +55~227 ms TTFT）。
    ///
    /// 执行面 `HostTier::free_slots()` 早就把空转加回来了；计划面必须同源。
    pub fn host_spare_bytes(&self) -> StoreResult<usize> {
        match self.kv_blocks.shared_host_budget() {
            Some(b) => Ok(b
                .lock()
                .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                .available_bytes()
                .saturating_add(self.kv_blocks.host_free_bytes())
                .saturating_add(self.snapshot.host.free_bytes())),
            // 非共享档：两个账域各自一本账，等价于各自的 free_slots × 单块字节。
            None => Ok(self
                .kv_blocks
                .host_free_slots()?
                .saturating_mul(self.kv_blocks.host_slot_bytes())
                .saturating_add(
                    self.snapshot
                        .host
                        .free_slots()?
                        .saturating_mul(self.snap_file_bytes()),
                )),
        }
    }

    /// **唯一调度入口**(§30):给需求 ⇒ 两个账域统一的“谁走谁进/拒”。纯 host、零 I/O。
    ///
    /// 判据全在 [`crate::tier::hooks::plan_capacity`](唯一产地);本方法只做两件事:
    /// 算各层可容纳量与“盘层是否启用”、把 `StoreCore` 的两个账域账与策略对象递进去。
    /// engine 在**段边界**调本方法取单,自己发 `swap`/`drop`(§21 裁决)。
    pub fn plan_need(
        &self,
        need: crate::tier::hooks::Need,
        protect: &Protected,
    ) -> StoreResult<crate::tier::hooks::Verdict> {
        // **共享池的容量视图**（2026-11-18）：两个账域看到的是同一本余量。
        // `plan_capacity` 仍按“KV 槽 / 快照条”两个单位出票，所以这里按需求
        // 字节把总余量**保守切分**（份额之和 ≤ 总余量；不会双算）。
        let host_only = need.host_kv_slots > 0 || need.host_snap_slots > 0;
        let kv_slot = self.kv_blocks.host_slot_bytes().max(1);
        let snap_slot = self.snap_file_bytes().max(1);
        let kv_demand = need
            .host_kv_slots
            .saturating_mul(kv_slot)
            .saturating_add(if host_only {
                0
            } else {
                need.slots.saturating_mul(kv_slot)
            });
        let snap_demand = need
            .host_snap_slots
            .saturating_mul(snap_slot)
            .saturating_add(need.snap_bytes);
        // **两层「还剩多少」必须同源**（2026-12-03 定谳，别再用第二套口径）。
        //
        // `SharedTierBudget::used_bytes()` 按设计**含空转缓冲**（已分配、可复用
        // 的 pinned 块）。若计划面只用 `available_bytes()`，空转就成了"既占预算
        // 又不可用"，宿主看起来永远是满的 —— 实测：真实 resident 950 MiB / 池
        // 8 GiB，而计划面读到 `available = 4.3 MiB`，于是把 KV 整链判给磁盘，
        // 下一轮再从盘读回（每轮 +55~227 ms 的 TTFT，纯属账目自伤）。
        //
        // 执行面 `HostTier::free_slots()` 早已把空转加回来（`free.len() +
        // shared_free / block`）。计划面必须用同一式子：可用 = 预算余量 +
        // 两个账域空转缓冲。
        let (host_kv_slots, host_snap_slots) = {
            let spare = self.host_spare_bytes()?;
            let (kv_bytes, snap_bytes) = split_shared_bytes(spare, kv_demand, snap_demand);
            (kv_bytes / kv_slot, snap_bytes / snap_slot)
        };
        let disk_kv_block = self
            .disk
            .kv
            .as_ref()
            .map(|d| d.block_bytes())
            .unwrap_or(1)
            .max(1);
        let disk_snap_block = self
            .disk
            .snap
            .as_ref()
            .map(|d| d.block_bytes())
            .unwrap_or(1)
            .max(1);
        let disk_kv_demand = need
            .host_kv_slots
            .saturating_mul(disk_kv_block)
            .saturating_add(if host_only {
                0
            } else {
                need.slots.saturating_mul(disk_kv_block)
            });
        let disk_snap_demand = need
            .host_snap_slots
            .saturating_mul(disk_snap_block)
            .saturating_add(need.snap_bytes);
        let (disk_kv_slots, disk_snap_slots) = match self.disk.kv.as_ref() {
            Some(d) => {
                let free = match d.shared_budget() {
                    Some(b) => b
                        .lock()
                        .map_err(|_| StoreError::Invariant("共享层预算锁中毒".into()))?
                        .available_bytes(),
                    None => d.budget_bytes().saturating_sub(d.used_bytes()),
                };
                let (kv_bytes, snap_bytes) =
                    split_shared_bytes(free, disk_kv_demand, disk_snap_demand);
                (kv_bytes / disk_kv_block, snap_bytes / disk_snap_block)
            }
            None => (0, 0),
        };
        let room = crate::tier::hooks::Room {
            host_enabled: self.kv_blocks.host_enabled() || self.snapshot.host.budget_bytes() > 0,
            host_kv_slots,
            host_snap_slots,
            disk_kv_slots,
            disk_snap_slots,
            disk_enabled: self.disk.kv.is_some() || self.disk.snap.is_some(),
            bulk_drop_when_tier_full: self.gate.bulk_drop_when_tier_full,
        };
        crate::tier::hooks::plan_capacity_scoped(
            &self.kv_blocks,
            &self.snapshot.state,
            self.gate.evict.as_ref(),
            need,
            &protect.chains,
            &protect.snaps,
            &protect.active_sessions,
            room,
        )
    }
}

/// 按需求字节把共享余量切成两份（份额之和 ≤ `free`）。
///
/// 目的不是“公平”，而是**不超发**：`plan_capacity` 的两个账域槽位单位不同，
/// 若各自都拿总余量就会双算。需求为零的一侧拿 0；两侧都有需求时按字节比例。
fn split_shared_bytes(free: usize, a: usize, b: usize) -> (usize, usize) {
    if a == 0 && b == 0 {
        return (0, 0);
    }
    if a == 0 {
        return (0, free);
    }
    if b == 0 {
        return (free, 0);
    }
    let total = a as u128 + b as u128;
    let a_share = (free as u128 * a as u128 / total) as usize;
    (a_share.min(free), free - a_share.min(free))
}
