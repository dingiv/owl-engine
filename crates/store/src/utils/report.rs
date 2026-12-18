//! 报告面：两个账域 + 保留/弹性 + 事件账（只读）。
//!
//! DTO 与 `StoreCore` 报告实现同文件。

use crate::kv::{KvDiag, KvStats};
use crate::pool::plan::MemoryPlan;
use crate::gdn::StateStats;
use crate::tier::{AssetKind, TierReport};

/// 全量报告(设计卷 §2.4 报告面)。
#[derive(Clone, Debug, Default)]
pub struct StoreReport {
    /// 三层账明细。
    pub tiers: TierReport,
    /// attention 块账房统计。
    pub kv: KvStats,
    /// **槽引用 / 可下沉性诊断**(为何腾不出槽的判据面;`/debug/vram`)。
    pub kv_diag: KvDiag,
    /// 状态快照域统计。
    pub state: StateStats,
    /// 活跃 turn 数。
    pub active_turns: usize,
    /// 保留面字节(地板 + 行)。
    pub reserved_bytes: usize,
    /// **Grant 批准总量(槽)**(P0-4;准入面真源)。
    pub reserved_slots: usize,
    /// **Grant 在册 turn 数**(P0-4;槽位策略真源)。
    pub in_flight_turns: usize,
    /// 按用途汇总的票账（Load/Row/Snap/Temp 等；不参与准入）。
    pub grants: Vec<crate::policy::reservations::GrantReport>,
    /// 非 turn 归属的不可动面字节(idle 会话持着的历史;§23.2)。
    pub session_held_bytes: usize,
    /// 弹性面字节(可驱逐)。
    pub elastic_bytes: usize,
    /// 缓存面字节(可驱逐/可下沉)。
    pub cache_bytes: usize,
    /// 策略名(驱逐序)。
    pub policy: String,
    /// 宿主层驻留字节。
    pub host_resident_bytes: usize,
    /// 宿主层空转缓冲字节(真实 RAM;报告必须算上)。
    pub host_free_bytes: usize,
    /// **共享宿主预算已用字节**（KV + 快照两个账域合计；与 `平resident+free` 的差额
    /// = 未归还的预留/在飞借台 —— 2026-12-03 账目失守的判据面）。
    pub host_budget_used_bytes: usize,
    /// 共享宿主预算总量（0 = 未启用共享档）。
    pub host_budget_total_bytes: usize,
    /// 磁盘层(KV 块账房;`None` = 关层)。
    pub disk_kv: Option<crate::tier::disk::DiskStats>,
    /// 磁盘层(状态快照域;`None` = 关层)。
    pub disk_snap: Option<crate::tier::disk::DiskStats>,
    /// **磁盘层按会话归属**(KV 链 + 快照；`NO_SESSION` = 无主/孤儿)。
    pub disk_sessions: Vec<DiskSessionUsage>,
    /// **事件账**(DeviceHandle 钩子的出借登记;与账房自报互为校验 —— 两独立来源)。
    pub events: EventBook,
    /// **boot 显存计划**(V0;`None` = 旧装配/测试未注入)。
    pub plan: Option<MemoryPlan>,
}

/// **磁盘层的会话归属**(调度/淘汰的会话感知面；`NO_SESSION` = 无主/孤儿)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskSessionUsage {
    /// 会话 id（`NO_SESSION` = 无主/孤儿；会话 0 是合法 id）。
    pub session: u64,
    /// 该会话在盘上的 KV 块数。
    pub kv_blocks: usize,
    /// 该会话在盘上的 KV 字节。
    pub kv_bytes: usize,
    /// 该会话在盘上的快照条数。
    pub snap_entries: usize,
    /// 该会话在盘上的快照字节。
    pub snap_bytes: usize,
}

/// **事件账报告**(`LedgerBook` 的出借登记面投影)。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventBook {
    /// rank × owner × tier × kind 明细(字节降序)。
    pub rows: Vec<crate::tier::EventRow>,
    /// 在借条目数。
    pub entries: usize,
    /// 在借总字节。
    pub bytes: usize,
    /// 记账失败计数(非零 = 有事件没入账;**不许静默**)。
    pub hook_fail: u64,
    /// **片级换层跳过**计数(口径不支持:KV 池物理块 = 多层片,swap 逐片发 ⇒
    /// 事件账的层归属对该资产不适用,以账房自报为准)。**不是**失败。
    pub partial_moves: u64,
    /// **逐 rank 在借 id 集**(与块账房做全等门的原料)。
    pub ids: Vec<(u8, Vec<u64>)>,
    /// **lifecycle 在借清单**(turn/session 归属的逐条:id/点名/字节/类 ——
    /// N4/N5"本该归还却还没归还"的**逐块指纹**;系统常驻/缓存面不在列)。
    pub open_lifecycle: Vec<OpenLoan>,
}

/// 在借清单的一行(报告面投影;`Loan` + id)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenLoan {
    /// 设备块 id。
    pub id: u64,
    /// 分配点点名(哪一处要的)。
    pub name: String,
    /// 归属主体。
    pub owner: crate::tier::Owner,
    /// 资产类别。
    pub kind: AssetKind,
    /// 字节。
    pub bytes: usize,
    /// 设备序(TP 分卡)。
    pub rank: u8,
}

// ───────────────────────── 报告实现（StoreCore） ─────────────────────────

use crate::pool::*;

impl StoreCore {
    /// 报告(两个账域 + 保留/弹性面)。
    ///
    /// `tiers` 已拆成 **cells**(事件/语义互斥账)与 **views**(账房自报逻辑面)；
    /// 同 key 的账域行已扣除 cells，调用方不得再把两者相加。
    pub fn report(&self) -> StoreResult<StoreReport> {
        // **第 0.5 刀:账房自报 → owner 行(对账式记账)**
        //
        // 为什么先"对账"而不是"事件记账":引擎有几十处直接 poke 账域
        // (`bank.core.kv_blocks.*` / `bank.core.state.*`),事件记账要逐个接线(后续);
        // 而对账在**报告时刻**取账域的权威状态 ⇒ 零漏记风险(账房是唯一真源),
        // 已能回答"谁占着多少"与"逐轮是否爬坡"(泄漏判据)。
        // 事件式记账的收益 = 精确区分"仍被持有"vs"未归还",留作接线后的第二步。
        let mut tiers = crate::tier::book_lock(&self.ledger)?.tiers().report();
        let accounts = self.kv_block_accounting();
        // **cells / views 分家**：ledger 的 cells 是互斥账；账房自报是逻辑视图。
        // 同 key 的账域行先扣掉 cells（否则 `/debug/vram` 把同一字节算两遍）。
        let mut cell_map: std::collections::BTreeMap<(Tier, AssetKind), (usize, usize)> =
            std::collections::BTreeMap::new();
        for row in &tiers.cells {
            let e = cell_map.entry((row.tier, row.kind)).or_default();
            e.0 = e.0.saturating_add(row.bytes);
            e.1 += row.entries;
        }
        let mut views = Vec::new();
        for row in accounts.views {
            let (cell_bytes, cell_entries) = cell_map
                .get(&(row.tier, row.kind))
                .copied()
                .unwrap_or((0, 0));
            let bytes = row.bytes.saturating_sub(cell_bytes);
            let entries = row.entries.saturating_sub(cell_entries);
            if bytes > 0 {
                views.push(crate::tier::TierRow {
                    tier: row.tier,
                    kind: row.kind,
                    bytes,
                    entries,
                });
            }
        }
        tiers.views = views;
        tiers.gpu_views_bytes = tiers
            .views
            .iter()
            .filter(|r| r.tier == crate::tier::Tier::Gpu)
            .map(|r| r.bytes)
            .sum();
        // owner 维也只保留一份：ledger owner + 账域 owner 扣掉同 key 的 ledger 部分。
        let mut cell_owner_map: std::collections::BTreeMap<
            (crate::tier::Owner, Tier, AssetKind),
            (usize, usize),
        > = std::collections::BTreeMap::new();
        for o in &tiers.owners {
            let e = cell_owner_map.entry((o.owner, o.tier, o.kind)).or_default();
            e.0 = e.0.saturating_add(o.bytes);
            e.1 += o.entries;
        }
        for o in accounts.owners {
            let (cell_bytes, cell_entries) = cell_owner_map
                .get(&(o.owner, o.tier, o.kind))
                .copied()
                .unwrap_or((0, 0));
            let bytes = o.bytes.saturating_sub(cell_bytes);
            let entries = o.entries.saturating_sub(cell_entries);
            if bytes > 0 {
                tiers.owners.push(crate::tier::OwnerRow {
                    owner: o.owner,
                    tier: o.tier,
                    kind: o.kind,
                    bytes,
                    entries,
                });
            }
        }
        let mut owner_map: std::collections::BTreeMap<
            (crate::tier::Owner, Tier, AssetKind),
            (usize, usize),
        > = std::collections::BTreeMap::new();
        for o in tiers.owners.drain(..) {
            let e = owner_map.entry((o.owner, o.tier, o.kind)).or_default();
            e.0 = e.0.saturating_add(o.bytes);
            e.1 += o.entries;
        }
        tiers.owners = owner_map
            .into_iter()
            .map(
                |((owner, tier, kind), (bytes, entries))| crate::tier::OwnerRow {
                    owner,
                    tier,
                    kind,
                    bytes,
                    entries,
                },
            )
            .collect();
        tiers
            .owners
            .sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.owner.cmp(&b.owner)));
        // host/盘总账 = cells + views 的层和；GPU 只报 cells（views 在 Pool 内）。
        tiers.host_used = tiers
            .cells
            .iter()
            .chain(tiers.views.iter())
            .filter(|r| r.tier == crate::tier::Tier::Host)
            .map(|r| r.bytes)
            .sum();
        tiers.disk_used = tiers
            .cells
            .iter()
            .chain(tiers.views.iter())
            .filter(|r| r.tier == crate::tier::Tier::Disk)
            .map(|r| r.bytes)
            .sum();
        Ok(StoreReport {
            tiers,
            kv: {
                // 宿主账漂指纹合并(真源 = 宿主层;`KvStore` 看不到宿主 ⇒ 报告处补)。
                // **tier 真相**：`KvStore` 的 `host_blocks` 是 `slot=None` 二值计数，
                // 盘上-only 也在内；报告面必须从 DiskTier 扣掉，单独报 `disk_blocks`。
                let mut k = self.kv_blocks.kv_stats();
                let disk_entries = self
                    .disk
                    .kv
                    .as_ref()
                    .map(|d| d.resident_count())
                    .unwrap_or(0);
                k.disk_blocks = disk_entries;
                k.host_blocks = k.host_blocks.saturating_sub(disk_entries);
                k.host_duplicate_landings = self.kv_blocks.host_duplicate_landings();
                k.host_drop_missing = self.kv_blocks.host_drop_missing();
                k
            },
            kv_diag: self.kv_blocks.kv_diag(),
            state: self.snapshot.state.stats(),
            active_turns: self.gate.admission.active_turns(),
            reserved_bytes: self.gate.admission.reserved_bytes(),
            reserved_slots: self
                .gate
                .reservations
                .reserved_slots_of(ReservationKind::ActiveFloor),
            in_flight_turns: self.gate.reservations.in_flight_turns(),
            grants: self.gate.reservations.report(),
            session_held_bytes: self.gate.admission.session_held_bytes(),
            elastic_bytes: self.gate.admission.elastic_bytes(),
            cache_bytes: self.gate.admission.cache_bytes(),
            policy: self.gate.evict.name().to_string(),
            host_resident_bytes: self.kv_blocks.host_used_bytes(),
            host_free_bytes: self.kv_blocks.host_free_bytes(),
            host_budget_used_bytes: self
                .kv_blocks
                .shared_host_budget()
                .and_then(|b| b.lock().ok().map(|g| g.used_bytes()))
                .unwrap_or(0),
            host_budget_total_bytes: self
                .kv_blocks
                .shared_host_budget()
                .and_then(|b| b.lock().ok().map(|g| g.total_bytes()))
                .unwrap_or(0),
            disk_kv: self.disk.kv.as_ref().map(|d| d.stats()),
            disk_snap: self.disk.snap.as_ref().map(|d| d.stats()),
            disk_sessions: self.disk_session_usage(),
            plan: self.plan.clone(),
            events: {
                // 事件账(出借登记;与账房自报互为校验 —— 两个独立来源)
                let b = crate::tier::book_lock(&self.ledger)?;
                EventBook {
                    rows: b.open_rows(),
                    entries: b.open_count_rank(None),
                    bytes: b.open_total_bytes_rank(None),
                    hook_fail: b.hook_fail(),
                    partial_moves: b.partial_moves(),
                    ids: b.open_ids_by_rank(),
                    open_lifecycle: b
                        .open_loans(|o| o.is_lifecycle())
                        .into_iter()
                        .map(|(id, l)| OpenLoan {
                            id,
                            name: l.name,
                            owner: l.owner,
                            kind: l.kind,
                            bytes: l.bytes,
                            rank: l.rank,
                        })
                        .collect(),
                }
            },
        })
    }

    /// **账房自报 → owner 行**(第 0.5 刀;对账式记账的原料)。
    ///
    /// 归属规则(有意保守,不猜):
    /// - KV 块(设备/宿主)= `Cache`(跨会话共享,无单会话归属);
    /// - 快照(设备/宿主)= `Cache`(Durable 可下沉 / Transient 逐出即丢,都是缓存面);
    /// - GDN 行 = 借行时登记的 `Turn(t)`（P1-5；无归属兜底 `System`）。
    fn kv_block_accounting(&self) -> crate::tier::TierReport {
        let mut owners: Vec<crate::tier::OwnerRow> = Vec::new();
        let mut rows: Vec<crate::tier::TierRow> = Vec::new();
        let push = |owners: &mut Vec<crate::tier::OwnerRow>,
                    rows: &mut Vec<crate::tier::TierRow>,
                    owner: crate::tier::Owner,
                    tier: Tier,
                    kind: AssetKind,
                    bytes: usize,
                    entries: usize| {
            if bytes == 0 {
                return;
            }
            owners.push(crate::tier::OwnerRow {
                owner,
                tier,
                kind,
                bytes,
                entries,
            });
            rows.push(crate::tier::TierRow {
                tier,
                kind,
                bytes,
                entries,
            });
        };
        // ① KV 块账房:设备驻留(gpu_bytes)+ 宿主驻留(host_used_bytes)
        let kv = self.kv_blocks.kv_stats();
        let kv_dev_entries = kv.cached_blocks.saturating_sub(kv.host_blocks);
        push(
            &mut owners,
            &mut rows,
            crate::tier::Owner::Cache,
            Tier::Gpu,
            AssetKind::KvBlock,
            kv.gpu_bytes,
            kv_dev_entries,
        );
        {
            // 非设备面的 KV 块 = RAM 驻留(真源 = 宿主层账) + 磁盘驻留(DiskTier 账);
            // `kv.host_blocks`(tree 的 `slot = None` 计数)是两者之和 ⇒ 分开报,不重复计。
            let disk_entries = self
                .disk
                .kv
                .as_ref()
                .map(|d| d.resident_count())
                .unwrap_or(0);
            let disk_bytes = self.disk.kv.as_ref().map(|d| d.used_bytes()).unwrap_or(0);
            let host_entries = kv.host_blocks.saturating_sub(disk_entries);
            push(
                &mut owners,
                &mut rows,
                crate::tier::Owner::Cache,
                Tier::Host,
                AssetKind::KvBlock,
                self.kv_blocks.host_used_bytes(),
                host_entries,
            );
            push(
                &mut owners,
                &mut rows,
                crate::tier::Owner::Cache,
                Tier::Disk,
                AssetKind::KvBlock,
                disk_bytes,
                disk_entries,
            );
        }
        // ② 状态快照域:快照(设备/宿主)+ 行
        let st = self.snapshot.state.stats();
        push(
            &mut owners,
            &mut rows,
            crate::tier::Owner::Cache,
            Tier::Gpu,
            AssetKind::Snap,
            st.snap_gpu.1,
            st.snap_gpu.0,
        );
        push(
            &mut owners,
            &mut rows,
            crate::tier::Owner::Cache,
            Tier::Host,
            AssetKind::Snap,
            st.snap_host.1,
            st.snap_host.0,
        );
        // P1-5：GDN 行按借行 owner 分组；正常 = `Turn(t)`。
        let rows_in_use = st.rows_total.saturating_sub(st.rows_free);
        let mut row_groups: std::collections::BTreeMap<crate::tier::Owner, usize> =
            std::collections::BTreeMap::new();
        for (_row, owner) in self.snapshot.state.row_owners() {
            *row_groups.entry(owner).or_insert(0) += 1;
        }
        let mut owned_rows = 0usize;
        for (owner, n) in row_groups {
            owned_rows += n;
            push(
                &mut owners,
                &mut rows,
                owner,
                Tier::Gpu,
                AssetKind::Row,
                n * self.snapshot.state.row_bytes(),
                n,
            );
        }
        let unowned = rows_in_use.saturating_sub(owned_rows);
        if unowned > 0 {
            push(
                &mut owners,
                &mut rows,
                crate::tier::Owner::System,
                Tier::Gpu,
                AssetKind::Row,
                unowned * self.snapshot.state.row_bytes(),
                unowned,
            );
        }
        crate::tier::TierReport {
            views: rows,
            owners,
            ..Default::default()
        }
    }

    /// **账本单元**(boot 接线:DeviceHandle 的事件入口与 store 的 `StoreCore` 要**同一本**)
    pub fn ledger_cell(&self) -> crate::tier::SharedLedger {
        self.ledger.clone()
    }

    /// 账房报告告(KV 块账房的完整面:槽/缓存/宿主/搬运计数 —— 报告与对账口用)。
    ///
    /// **tier 真相**：`KvBlockStore` 只看到 `slot=None`，盘上-only 也会被报成
    /// Host；这里用 DiskTier 的驻留数校正，并单列 `disk_blocks`。
    pub fn kv_block_stats(&self) -> KvBlockStats {
        let mut st = self.kv_blocks.report();
        let disk_entries = self
            .disk
            .kv
            .as_ref()
            .map(|d| d.resident_count())
            .unwrap_or(0);
        st.disk_blocks = disk_entries;
        st.host_blocks = st.host_blocks.saturating_sub(disk_entries);
        st
    }
}
