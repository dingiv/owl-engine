//! **驻留账务域**：池账同步、准入收口、压力信号与容量裁定输入。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
    /// **紧急池压力目标**（`PoolExhausted` 后；不是每拍）。
    ///
    /// 判据/水位/上限**全在 `owl_store::PressurePolicy`**（2026-11-16 裁决：
    /// 这些不是操作员旋钮）；这里只取现场数值并执行。状态腿在宿主有位时
    /// 带一条快照 —— 字节数只有 `Rel` 知道（`snap_bytes()`）。
    pub(crate) fn pressure_need(&self, signals: &PressureSignals) -> (usize, usize, usize, usize) {
        let p = owl_store::PressurePolicy::new();
        let slots = p.relief_pool_slots(signals.pool_total_pages, signals.pool_free_pages);
        // **硬预算兜底**：驱动 free 已低于 reserve 时，即使池水位看起来
        // 健康，也必须至少腾一条 GPU 快照；否则下一次 scratch 分配会
        // 继续撞 `vram-hard-budget`。快照优先于拒绝在飞请求。
        let hard_driver = signals.driver_below_reserve();
        let snap_gpu = self.bank.state_stats().snap_gpu.0;
        let want_snap = snap_gpu > 0 && (hard_driver || slots > 0 && signals.host_free_slots > 0);
        let snap_bytes = if want_snap {
            // Need 的口径 = 一条快照的**总字节**（TP2 两平面），不是单 rank。
            self.bank.snap_file_bytes()
        } else {
            0
        };
        let (host_kv, host_snap) = p.host_targets(signals);
        (slots, snap_bytes, host_kv, host_snap)
    }

    /// **池账同步**(S3b §23.2):把池实占按"活跃面 / 可动面"拆给准入账 ——
    /// 真源 = 块腿报告的设备驻留字节 + 活跃 turn 的块表(**按槽号去重**)。
    ///
    /// 恒等式(必须成立,否则判据就偏):
    /// `reserved(唯一活跃实占) + session_held + cache = 池实占`。
    /// 共享前缀出现在多个 turn 的块表里时,保留面只计一次。
    pub(crate) fn sync_pool_account(&mut self, ingress: &crate::running::Ingress) -> Result<()> {
        // 会话账/块表/准入账同屋（2026-11-15 下沉）：engine 只给活跃 turn
        // 的 `(turn, session)` 事实，slots/持有面/可动面全由 store 从自己的
        // 会话账与块腿报告推导。
        let active: Vec<(u64, u64)> = ingress
            .turns
            .actives()
            .map(|a| (a.id, a.session_id))
            .collect();
        self.bank.sync_pool_account(&active)?;
        Ok(())
    }

    /// **准入账收口**(S3b §23.2):turn 终了 ⇒ 还保留额 + 重算可动面。
    /// 账里没有该 turn(如已拒/已清)= 幂等(不报错也不铎）。
    pub(crate) fn close_admission(&mut self, ingress: &mut crate::running::Ingress, turn_id: u64) {
        if turn_id == 0 {
            return;
        }
        // 准入状态机归还预留(幂等;complete/abandon/腿终局全走这里)
        ingress.note_finished(turn_id);
        // **store 单一围栏**：Grant + 准入账 + GDN 行一次归还（幂等）。
        // 不在这里逐项手还 —— 三本账同源，拆开就必然有半态（2026-11-06 真机）。
        match self.bank.finish_turn(turn_id) {
            Ok(r) => {
                if r.admission || r.grants > 0 || r.row.is_some() {
                    owl_shared::log_debug!(
                        "store",
                        "turn {turn_id} 终局归还：准入={} Grant={} 行={:?}",
                        r.admission,
                        r.grants,
                        r.row
                    );
                }
            }
            Err(e) => {
                owl_shared::log_warn!("store", "turn {turn_id} 终局归还失败（继续收尾）：{e}")
            }
        }
        if let Err(e) = self.sync_pool_account(ingress) {
            owl_shared::log_warn!("store", "准入账同步失败：{e}");
        }
    }

    /// **生命周期收尾**（Phase 3）：H3 链登记/盘索引 + H6 表/引用归零 +
    /// GDN 行归还 + 归属下行 + N4 清点/force release/trim。
    /// **H3 链登记**（TurnEnd/Abort 都发）。
    ///
    /// **位置空洞会话的发布**（2026-11-13 修正）：链身份现在混入非紧凑
    /// position 签名（[`crate::img_evict::block_tags_pos`]）⇒ gapped 链与
    /// 紧凑链不会撞哈希，发布是安全的，也能让同会话跨 turn 继续复用。
    ///
    /// 位置账与 token 账必须等长；不齐 = 结构错，拒绝发布（宁可下轮重算，
    /// 不许把无位置签名/错位置的链写进共享树）。
    pub(crate) fn publish_turn_chain<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        boot: &crate::running::BootCtx,
        session: u64,
        turn: u64,
        kind: ReleaseKind,
    ) -> Result<()> {
        let Some(s) = self.bank.session_opt(session) else {
            return Ok(());
        };
        let len = (s.positions.len(), s.tokens.len(), s.block_table.len());
        let page = device.dev.pool.geom.page.max(1);
        let tags =
            crate::img_evict::block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions);
        let Some(up) = self.bank.publish_session_chain(session, &tags)? else {
            let (pos, tok, _) = len;
            owl_shared::log_warn!(
                "prefix",
                "链发布跳过：session={session:#x} turn={turn} 位置账 {pos} ≠ token {tok}（位置签名不可信）"
            );
            return Ok(());
        };
        if boot.cfg.knobs.probes.debug {
            owl_shared::log_debug!(
                "dbg prefix",
                "register_chain({kind:?}): 块表={} 新入={} 逐出={}",
                len.2,
                up.inserted.len(),
                up.evicted.len()
            );
        }
        Ok(())
    }

    /// **压力信号快照**（P1-3；纯 host 账，零 I/O）。
    pub(crate) fn pressure_signals<D: owl_iface::contract::DeviceClient>(
        &self,
        device: &crate::running::DeviceSet<D>,
        boot: &crate::running::BootCtx,
    ) -> owl_store::StoreResult<PressureSignals> {
        let mut driver_free = device.dev.graphs.dev_ctx_face().vram_snapshot().free;
        if let Some(p) = device.peer.as_ref() {
            driver_free = driver_free.min(p.graphs.dev_ctx_face().vram_snapshot().free);
        }
        Ok(PressureSignals {
            pool_free_pages: self.bank.slots_free(),
            pool_total_pages: self.bank.slots_total(),
            // 共享池：两腿看同一本余量，不能把 KV 槽与快照条相加（会双算）。
            host_free_slots: self.bank.host_free_slots()?,
            host_kv_enabled: self.bank.host_enabled(),
            host_snap_enabled: self.bank.snap_host_budget() > 0,
            host_kv_total_slots: self.bank.host_total_slots(),
            host_snap_total_slots: self.bank.snap_host_total_slots(),
            host_kv_free_slots: self.bank.host_free_slots()?,
            host_snap_free_slots: self.bank.snap_host_free_slots()?,
            disk_free_slots: self.bank.kv_disk_free_slots()? + self.bank.snap_disk_free_slots()?,
            disk_kv_free_slots: self.bank.kv_disk_free_slots()?,
            disk_snap_free_slots: self.bank.snap_disk_free_slots()?,
            driver_free_bytes: driver_free,
            reserve_bytes: boot
                .cfg
                .knobs
                .vram_activation_reserve
                .saturating_sub(owl_shared::config::POOL_GRAPH_WARMUP_RESERVE_MB)
                << 20,
        })
    }

    /// **store 事实**（唯一注入面；准入/夹紧/诊断共用）。
    ///
    /// 页账口径（单源，勿在别处另算）：
    /// - `free_pages` = 物理空闲 ∧ 未被预留承诺占用 = `min(slots_free, total − reserved)`；
    /// - `cache_pages` = **可回收缓存页**（设备面引用=1 的块；
    ///   `LegStats.movable_bytes` 是 store 的 §23.2「准入可动面真源」）−
    ///   已被上面 `free` 吃掉的部分（不许和 `free` 重叠，否则双算）；
    /// - `reserved_pages` = store 的 `ReservationLedger` 准入面（Grant 总量）；
    /// - `in_flight_turns` = store 的 Grant 在册 turn 数（槽位策略）。
    ///
    /// ⇒ `usable = free + cache − reserve ≤ total − reserved − reserve`：
    /// 物理可用、缓存可回收、未来承诺三者同时成立才放人。
    pub(crate) fn store_facts(&self) -> owl_store::StoreResult<crate::sched_policy::StoreFacts> {
        let leg = self.bank.leg_stats();
        // **P0-4**：页账唯一真源 = store 的 ReservationLedger（不再读 sched_policy
        // 的影子 admitted 账）。
        let reserved = self.bank.reserved_slots();
        let in_flight_turns = self.bank.in_flight_turns();
        let claimed_free = leg.slots_total.saturating_sub(reserved);
        let free_pages = leg.slots_free.min(claimed_free);
        let movable_pages = leg.movable_bytes.checked_div(leg.block_bytes).unwrap_or(0);
        let cache_pages = movable_pages.min(claimed_free.saturating_sub(free_pages));
        // **磁盘腿**（超卖档的第三层）：`DiskTier` 的块 = 一条链（单卡 = 一页，
        // TP 合并后 = world 页 —— 与宿主槽同粒度；`attach_disk` 按 `host_slot_bytes`
        // 开层）。配额接了就把它算进“能落哪儿”，否则宿主满 = 拒新（配了盘却
        // 不用 = 假容量，超卖档等于白配）。
        let disk_free_pages = match self.bank.kv_disk_block_bytes() {
            Some(blk) => {
                let per = blk / leg.block_bytes.max(1);
                self.bank.kv_disk_free_slots()?.saturating_mul(per)
            }
            None => 0,
        };
        Ok(crate::sched_policy::StoreFacts {
            free_pages,
            cache_pages,
            reserved_pages: reserved,
            in_flight_turns,
            // **宿主腿**（超卖档溢出面）：共享池余量按块字节折页。
            host_free_pages: self
                .bank
                .host_available_bytes()?
                .checked_div(leg.block_bytes)
                .unwrap_or(0),
            host_used_pages: leg.host_bytes.checked_div(leg.block_bytes).unwrap_or(0),
            disk_free_pages,
        })
    }
}
