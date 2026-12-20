//! Store 对外容量事实（engine 每拍读取，只读、零副作用）。
//!
//! `StoreFacts` 是 store 账本投影给调度器的唯一内存事实源；engine 不再
//! 拆 `kv_blocks` / `snapshot` / `disk` / `gate` 自行拼账。

use crate::utils::error::{StoreError, StoreResult};
use crate::tier::Tier;

/// **store 的账**（唯一内存事实源；引擎每拍注入，不许自己反推）
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreFacts {
    /// 设备池空闲页（`nb − 已占`）
    pub free_pages: usize,
    /// 设备池里"可回收的缓存页"（非活跃、非预留；可被驱逐/下沉）
    pub cache_pages: usize,
    /// 准入账已预留页（store 侧 `ReservationLedger` 的**准入面批准总量**）
    pub reserved_pages: usize,
    /// 在册 turn 数（store 侧 grant 的 turn 去重；槽位策略用）
    pub in_flight_turns: usize,
    /// 宿主层空闲页（超卖档的下沉腿；不超卖档 = 0 也无妨）
    pub host_free_pages: usize,
    /// 宿主层**已驻留**页（超卖档；只作**同前缀复用**的可用性判据）。
    ///
    /// 为什么需要:超卖档的"要下沉多少页"(`TurnFacts::offload_pages`)按
    /// **整条链 − 设备工作集**算；但前缀命中时这些块**已经在宿主持有同一份内容**
    /// (同前缀 ⇒ 同块身份)。只看 `host_free` 会把它们**双算** ⇒ 第二个 255k
    /// 追问被 `no_memory` 拒（2026-10-28 实测:首个 255k 请求成功、同文档追问 429）。
    pub host_used_pages: usize,
    /// 磁盘层空闲页（0 = 无磁盘腿）
    pub disk_free_pages: usize,
    /// 设备池空闲槽（物理真值；`free_pages` 另扣了准入承诺）。
    pub slots_free: usize,
    /// 设备池总槽数。
    pub slots_total: usize,
    /// 单 KV 块字节。
    pub slot_bytes: usize,
    /// TP world（1 = 单卡）。
    pub world: usize,
    /// 是否 paged 池。
    pub paged: bool,
    /// KV 盘层是否启用。
    pub disk_enabled: bool,
    /// 快照盘层是否启用。
    pub snap_disk_enabled: bool,
    /// KV 盘账已用字节。
    pub disk_used_bytes: usize,
    /// 快照盘账已用字节。
    pub snap_disk_used_bytes: usize,
    /// KV 盘块字节（未接盘 = None）。
    pub kv_disk_block_bytes: Option<usize>,
    /// 快照盘块字节（未接盘 = None）。
    pub snap_disk_block_bytes: Option<usize>,
    /// KV 盘预算字节。
    pub kv_disk_budget_bytes: usize,
    /// 快照盘预算字节。
    pub snap_disk_budget_bytes: usize,
    /// KV 盘驻留块数。
    pub kv_disk_resident_count: usize,
    /// 快照盘驻留条数。
    pub snap_disk_resident_count: usize,
    /// 单条快照字节。
    pub snap_file_bytes: usize,
    /// 快照宿主层空闲槽。
    pub snap_host_free_slots: usize,
    /// KV 宿主层空闲槽。
    pub host_free_slots: usize,
    /// KV 宿主层总槽。
    pub host_total_slots: usize,
}

impl StoreFacts {
    /// 设备侧"可支配页" = 空闲 + 可回收缓存 − 保留（饱和减）
    pub fn usable_pages(&self, reserve: usize) -> usize {
        (self.free_pages + self.cache_pages).saturating_sub(reserve)
    }
}

impl crate::Store {
    /// **store 事实**（唯一注入面；准入/夹紧/诊断共用）。
    ///
    /// 页账口径（单源，勿在别处另算）：
    /// - `free_pages` = 物理空闲 ∧ 未被预留承诺占用 = `min(slots_free, total − reserved)`；
    /// - `cache_pages` = **可回收缓存页**（设备面引用=1 的块；
    ///   `KvBlockStats.movable_bytes` 是 store 的 §23.2「准入可动面真源」）−
    ///   已被上面 `free` 吃掉的部分（不许和 `free` 重叠，否则双算）；
    /// - `reserved_pages` = store 的 `ReservationLedger` 准入面（Grant 总量）；
    /// - `in_flight_turns` = store 的 Grant 在册 turn 数（槽位策略）。
    ///
    /// ⇒ `usable = free + cache − reserve ≤ total − reserved − reserve`：
    /// 物理可用、缓存可回收、未来承诺三者同时成立才放人。
    pub fn store_facts(&self) -> StoreResult<StoreFacts> {
        let stats = self.core.kv_block_stats();
        let reserved = self.core.gate.reserved_slots();
        let in_flight_turns = self.core.gate.in_flight_turns();
        let claimed_free = stats.slots_total.saturating_sub(reserved);
        let free_pages = stats.slots_free.min(claimed_free);
        let movable_pages = stats
            .movable_bytes
            .checked_div(stats.block_bytes.max(1))
            .unwrap_or(0);
        let cache_pages = movable_pages.min(claimed_free.saturating_sub(free_pages));
        let disk_free_pages = match self.core.disk.kv_disk_block_bytes() {
            Some(blk) => {
                let per = blk / stats.block_bytes.max(1);
                self.core.disk.kv_disk_free_slots()?.saturating_mul(per)
            }
            None => 0,
        };
        Ok(StoreFacts {
            free_pages,
            cache_pages,
            reserved_pages: reserved,
            in_flight_turns,
            host_free_pages: self
                .core
                .kv_blocks
                .host_available_bytes()?
                .checked_div(stats.block_bytes.max(1))
                .unwrap_or(0),
            host_used_pages: stats
                .host_bytes
                .checked_div(stats.block_bytes.max(1))
                .unwrap_or(0),
            disk_free_pages,
            slots_free: stats.slots_free,
            slots_total: stats.slots_total,
            slot_bytes: stats.block_bytes,
            world: self.world(),
            paged: self.paged(),
            disk_enabled: self.disk_enabled(),
            snap_disk_enabled: self.snap_disk_enabled(),
            disk_used_bytes: self.disk_used_bytes(),
            snap_disk_used_bytes: self.snap_disk_used_bytes(),
            kv_disk_block_bytes: self.kv_disk_block_bytes(),
            snap_disk_block_bytes: self.snap_disk_block_bytes(),
            kv_disk_budget_bytes: self.kv_disk_budget_bytes(),
            snap_disk_budget_bytes: self.snap_disk_budget_bytes(),
            kv_disk_resident_count: self.kv_disk_resident_count(),
            snap_disk_resident_count: self.snap_disk_resident_count(),
            snap_file_bytes: self.snap_file_bytes(),
            snap_host_free_slots: self.snap_host_free_slots()?,
            host_free_slots: self.host_free_slots()?,
            host_total_slots: self.core.kv_blocks.host_total_slots(),
        })
    }

    /// **准入步的保洁需求**：queued turn 的 prompt 命中/复用面与当前块表
    /// 都从 store 账内算，engine 只报 prompt/图像/位置事实。
    pub fn step_admit_need(
        &mut self,
        page: usize,
        session: u64,
        prompt_ids: &[u32],
        img_spans: &[crate::ImgSpan],
        positions: &[crate::Pos3],
    ) -> StoreResult<crate::Need> {
        let page = page.max(1);
        let tags = crate::ImgSpan::block_tags_pos(prompt_ids.len(), page, img_spans, positions);
        let (hit, recall) = self.match_prefix_tagged(prompt_ids, &tags)?;
        let dev = self.reuse_face(&hit, &recall, prompt_ids.len(), page).1;
        let have = self
            .session_opt(session)
            .map(|s| s.block_table.len())
            .unwrap_or(0);
        let slots = prompt_ids
            .len()
            .div_ceil(page)
            .saturating_sub(dev.max(have));
        Ok(crate::Need::kv(slots, crate::NeedWhy::Admit))
    }

    /// **增长步的保洁需求**：逐 session 的目标 token 由 engine 算，缺口由
    /// store 按会话块表扣减。
    pub fn step_grow_need(
        &self,
        page: usize,
        targets: &[(u64, usize)],
    ) -> crate::Need {
        let page = page.max(1);
        let need: usize = targets
            .iter()
            .map(|(sid, target)| {
                let have = self
                    .session_opt(*sid)
                    .map(|s| s.block_table.len())
                    .unwrap_or(0);
                target.div_ceil(page).saturating_sub(have)
            })
            .sum();
        crate::Need::kv(need, crate::NeedWhy::Grow)
    }

    /// **按当前启用的账域裁剪需求**：宿主层未启用的域不产生无谓驱逐。
    pub fn normalize_need(&self, mut need: crate::Need) -> crate::Need {
        if !self.kv_host_enabled() {
            need = need.without_kv_slots();
        }
        if self.snap_host_budget_bytes() == 0 {
            need = need.without_snap_bytes();
        }
        need
    }

    /// **空转整理需求**：状态快照域目标由 store 按宿主配置与余位决定。
    pub fn idle_need(&self, slots: usize) -> StoreResult<crate::Need> {
        let snap_bytes = if self.snap_host_budget_bytes() > 0
            && self.snap_host_free_slots()? > 0
        {
            self.snap_file_bytes()
        } else {
            0
        };
        Ok(crate::Need::snap(
            slots,
            snap_bytes,
            crate::NeedWhy::Idle,
        ))
    }

    /// **现场压力信号**（纯 host 账，零 I/O）。
    ///
    /// `driver_free` / `reserve` 是引擎侧唯一的设备事实；store 其余余量
    /// 全部从自己的账本读出，不让 engine 逐个字段拼。
    fn pressure_signals(
        &self,
        driver_free_bytes: u64,
        reserve_bytes: u64,
    ) -> StoreResult<crate::PressureSignals> {
        Ok(crate::PressureSignals {
            pool_free_pages: self.core.kv_blocks.slots_free(),
            pool_total_pages: self.core.kv_blocks.slots_total(),
            host_free_slots: self.core.kv_blocks.host_free_slots()?,
            host_kv_enabled: self.core.kv_blocks.host_enabled(),
            host_snap_enabled: self.core.snapshot.host.budget_bytes() > 0,
            host_kv_total_slots: self.core.kv_blocks.host_total_slots(),
            host_snap_total_slots: self.core.snap_host_total_slots(),
            host_kv_free_slots: self.core.kv_blocks.host_free_slots()?,
            host_snap_free_slots: self.core.snapshot.host.free_slots()?,
            disk_free_slots: self.core.disk.kv_disk_free_slots()?
                + self.core.snap_disk_free_slots()?,
            disk_kv_free_slots: self.core.disk.kv_disk_free_slots()?,
            disk_snap_free_slots: self.core.snap_disk_free_slots()?,
            driver_free_bytes,
            reserve_bytes,
        })
    }

    /// **紧急池压力目标**（`PoolExhausted` 后；不是每拍）。
    ///
    /// 判据/水位/上限全在 [`crate::PressurePolicy`]；这里只从 store 自身
    /// 账本算目标，返回 `(KV 槽, 快照字节, 宿主 KV 槽, 宿主快照条)`。
    fn pressure_need(&self, signals: &crate::PressureSignals) -> (usize, usize, usize, usize) {
        let p = crate::PressurePolicy::new();
        let slots = p.relief_pool_slots(signals.pool_total_pages, signals.pool_free_pages);
        // **硬预算兜底**：驱动 free 已低于 reserve 时，即使池水位看起来
        // 健康，也必须至少腾一条 GPU 快照；否则下一次 scratch 分配会
        // 继续撞 `vram-hard-budget`。快照优先于拒绝在飞请求。
        let hard_driver = signals.driver_below_reserve();
        let snap_gpu = self.core.snapshot.state.stats().snap_gpu.0;
        let want_snap = snap_gpu > 0 && (hard_driver || slots > 0 && signals.host_free_slots > 0);
        let snap_bytes = if want_snap {
            // Need 的口径 = 一条快照的**总字节**（TP2 两平面），不是单 rank。
            self.core.snap_file_bytes()
        } else {
            0
        };
        let (host_kv, host_snap) = p.host_targets(signals);
        (slots, snap_bytes, host_kv, host_snap)
    }

    /// **紧急压力目标（engine 只报驱动事实）**：返回
    /// `(KV 槽, 快照字节, 宿主 KV 槽, 宿主快照条)`。
    pub fn pressure_relief_targets(
        &self,
        driver_free_bytes: u64,
        reserve_bytes: u64,
    ) -> StoreResult<(usize, usize, usize, usize)> {
        let signals = self.pressure_signals(driver_free_bytes, reserve_bytes)?;
        Ok(self.pressure_need(&signals))
    }

    /// 压力信号诊断摘要（engine 只用于告警日志）。
    pub fn pressure_summary(
        &self,
        driver_free_bytes: u64,
        reserve_bytes: u64,
    ) -> StoreResult<String> {
        Ok(self
            .pressure_signals(driver_free_bytes, reserve_bytes)?
            .summary())
    }

    /// **空转整理目标（engine 只报驱动事实与节拍）**。
    pub fn idle_targets_for(
        &self,
        driver_free_bytes: u64,
        reserve_bytes: u64,
        host_pressure_due: bool,
    ) -> StoreResult<Option<(usize, usize, usize)>> {
        let signals = self.pressure_signals(driver_free_bytes, reserve_bytes)?;
        Ok(self.idle_targets(&signals, host_pressure_due))
    }

    /// **状态快照域当前设备驻留张数**（诊断/生命周期用）。
    pub fn snap_device_entries(&self) -> usize {
        self.core.snapshot.state.stats().snap_gpu.0
    }

    /// 当前状态快照所在层（不存在 = `None`）。
    pub fn snap_tier(&self, key: crate::SnapKey) -> Option<Tier> {
        self.core.snapshot.state.locate(key)
    }

    /// **状态快照域淘汰序预览**/磁盘盘账辅助全部留在 store 内部；
    /// engine 只拿 store 的计划/结论，不再直接拆 `disk` / `state` 字段。
    ///
    /// 盘上快照超预算时的回收计划（仅账单；文件删除归 engine I/O）。
    /// `None` = 未超预算；`Some((超出的字节, 计划))` 中计划可能为空（无可逐条目）。
    pub fn snap_disk_trim_plan(
        &self,
    ) -> StoreResult<Option<(usize, crate::tier::disk::DiskEvictPlanOf<crate::SnapKey>)>> {
        let used = self.core.disk.snap_disk_used_bytes();
        let budget = self.core.disk.snap_disk_budget_bytes();
        if used <= budget {
            return Ok(None);
        }
        let over = used.saturating_sub(budget);
        let plan = self.core.snap_disk_plan_evict_sessions(over, &[], &[])?;
        Ok(Some((over, plan)))
    }

    /// **盘上快照重挂的幂等/缺票检查 + 计划**（返回 `None` = 本票跳过）。
    ///
    /// 判定（重复 new / 缺 old / 共享 holder）全部在 store 内部完成并留日志；
    /// engine 只负责对返回的 `(from, to)` 发文件 rename。
    pub fn prepare_snap_disk_rekey(
        &self,
        old: crate::SnapKey,
        new: crate::SnapKey,
    ) -> StoreResult<Option<(std::path::PathBuf, std::path::PathBuf)>> {
        let old_state = self.core.snapshot.state.locate(old);
        let new_state = self.core.snapshot.state.locate(new);
        let disk_old = self.core.disk.snap_disk_contains(old);
        let disk_new = self.core.disk.snap_disk_contains(new);
        if new_state.is_some() || disk_new {
            owl_shared::log_warn!(
                "img-evict",
                "盘层重挂幂等跳过:{old:?} → {new:?} 的 new 已在账/盘(重复票)"
            );
            return Ok(None);
        }
        if old_state.is_none() || !disk_old {
            owl_shared::log_warn!(
                "img-evict",
                "盘层重挂丢票:{old:?} 不在状态账(或盘上无文件),{new:?} 也未落账；跳过该快照(不影响本轮文本)"
            );
            return Ok(None);
        }
        match self.core.plan_rekey_snap_disk(old, new) {
            Ok(p) => Ok(Some(p)),
            Err(StoreError::Busy(_)) => {
                owl_shared::log_warn!("img-evict", "盘层重挂跳过共享键:{old:?} → {new:?}");
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// 盘层快照重挂落账（rename 成功后）。
    pub fn commit_snap_disk_rekey(
        &mut self,
        old: crate::SnapKey,
        new: crate::SnapKey,
    ) -> StoreResult<()> {
        self.core.commit_rekey_snap_disk(old, new)
    }

    /// 盘上快照死文件扫描上下文：`(root, 盘账活路径, 状态账快照数)`。
    /// 扫盘与删除是 engine I/O；账本视图由 store 给出。
    pub fn snap_disk_gc_view(
        &self,
    ) -> Option<(
        std::path::PathBuf,
        std::collections::HashSet<std::path::PathBuf>,
        usize,
    )> {
        if !self.core.snap_disk_enabled() {
            return None;
        }
        let root = self.core.disk.snap_disk_root()?.to_path_buf();
        let keep = self.core.disk.snap_disk_live_paths();
        let state_snaps = self.core.snapshot.state.stats().snaps;
        Some((root, keep, state_snaps))
    }

    /// **空转整理目标**（Idle 钩子）：`None` = 目标全零（不搬）。
    ///
    /// `host_pressure_due` 是 engine 的节拍事实；是否达到水位、单次配额与
    /// 是否该搬全由 store 判。返回 `(KV 槽, 宿主 KV 槽, 宿主快照条)`。
    fn idle_targets(
        &self,
        signals: &crate::PressureSignals,
        host_pressure_due: bool,
    ) -> Option<(usize, usize, usize)> {
        let p = crate::PressurePolicy::new();
        let slots = p.idle_pool_slots(signals.pool_total_pages, signals.pool_free_pages);
        let (mut host_kv, mut host_snap) = p.host_targets(signals);
        if (host_kv > 0 || host_snap > 0) && !host_pressure_due {
            host_kv = 0;
            host_snap = 0;
        }
        (slots > 0 || host_kv > 0 || host_snap > 0).then_some((slots, host_kv, host_snap))
    }

    /// 宿主压力节流间隔（store 策略常量；engine 只用来问 `Housekeeping`）。
    pub fn host_pressure_interval(&self) -> std::time::Duration {
        crate::PressurePolicy::new().host_interval()
    }

    /// **KV 三层账摘要**（纯读诊断；日志/对账用）。
    pub fn kv_ledger_brief(&self) -> String {
        let k = self.core.kv_blocks.kv_stats();
        format!(
            "free={} tree={} host={} disk={} evicted={}",
            k.slots_free,
            k.cached_blocks,
            k.host_blocks,
            self.core.disk.kv_disk_resident_count(),
            k.evicted
        )
    }

    /// **N4 未归还清单**（turn 终局按块清点 `Turn(t)` 名下仍开着的块）。
    ///
    /// 只报告不处置（处置在 engine 的 `drain_turn_stale`）；阈值/文案集中
    /// 在本方法，engine 只负责调用。
    pub fn report_unreturned(&self, turn: u64) -> StoreResult<()> {
        let cell = self.core.ledger_cell();
        let loans = crate::tier::book_lock(&cell)?
            .open_loans(|o| o == owl_iface::handle::Owner::Turn(turn));
        if loans.is_empty() {
            return Ok(());
        }
        let mut agg: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        for (_, l) in &loans {
            let e = agg.entry(l.name.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += l.bytes;
        }
        let total_kib: usize = agg.values().map(|(_, b)| *b).sum::<usize>() / 1024;
        let detail: Vec<String> = agg
            .iter()
            .map(|(n, (c, b))| format!("{n} ×{c} / {}B", b))
            .collect();
        let small = loans.len() <= 4 && total_kib <= 64;
        if small {
            owl_shared::log_debug!(
                "store",
                "N4 残块(兜底将清):turn {turn} {} 块 / {total_kib} KiB —— {}",
                loans.len(),
                detail.join(" ｜ ")
            );
            return Ok(());
        }
        owl_shared::log_warn!(
            "store",
            "N4 未归还清单:turn {turn} 名下仍有 {} 块 / {total_kib} KiB 开着 —— {}",
            loans.len(),
            detail.join(" ｜ ")
        );
        Ok(())
    }
}
