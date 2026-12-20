//! 三层账:层枚举 / 层预算 / 层占用账(设计卷 §3.5)。
//!
//! **账目律**(A5.2 的状态面):任何"进了多少字节"都必须能对上"出去多少字节";
//! host/盘两层有**显式上限**(`TierBudget`)⇒ 越界 = 响亮拒(不许悄悄超发)。
//! GPU 层的总量约束不在这里 —— 那是 `budget.rs`(卡级预算分解)+ 保留额不变量的事。

use std::collections::BTreeMap;

pub(crate) mod disk;
pub(crate) mod hooks;
pub(crate) mod host;
mod reclaim;
pub(crate) mod shared_budget;

pub use reclaim::{
    AdmissionRecoveryStage, ColdReclaimOp, ColdReclaimStep, ColdSessionReclaimPlan,
};

use crate::utils::error::{StoreError, StoreResult};

/// 存储层(设计卷 §3.1:GPU 池 → host pinned → 磁盘)。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Tier {
    /// 设备显存(常驻池;保留面 + 弹性面都在这层)。
    Gpu,
    /// 宿主 pinned 内存(可配上限;0 = 关层)。
    Host,
    /// 磁盘(二期;0 = 关层)。
    Disk,
}

/// 资产类别 —— **保留面与可驱逐面必须分开记账**(设计卷 §2.4 保留额不变量)。
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AssetKind {
    /// attention 历史块(**可驱逐**缓存面)。
    KvBlock,
    /// 活跃 turn 的直接显存地板(`dense_floor`;保留面,**不可驱逐**)。
    Floor,
    /// 活跃 turn 的弹性余量(地板之上;可驱逐)。
    Elastic,
    /// GDN 状态快照(可驱逐;可下沉 host/盘)。
    Snap,
    /// 活跃 turn 占用的 GDN 行(不可驱逐;行数受 `gdn_slots` 约束)。
    Row,
    /// 会话元数据(索引/账目;µs 级,不参与驱逐)。
    Meta,
    /// **选择层检索索引**(B 轴:Mean-K;host 驻留,可驱逐/可下沉 —— 论文同款)。
    Index,
    /// **临时工作区**(chunk 激活面 / plan sync 缓冲 / eager 回退 / logits 中转;
    /// 2026-10-19 DeviceHandle 事件账引入 —— 生命周期挂 turn,N4 归还)。
    Temp,
    /// **权重与装载产物**(常驻;装载相位 —— 2026-10-19 用户裁决扩词表)。
    Weight,
    /// **图 slab 与图内自产块**(随图存活;捕获窗)。
    Graph,
    /// **池骨架**(KV/GDN/快照/草稿池的容器块;boot 期)。
    Pool,
    /// **未分类兜底**(尚未接线相位的分配;**可见** —— 字节数是迁移进度指标)。
    Unclassified,
}

impl From<owl_iface::handle::AssetClass> for AssetKind {
    /// iface 的中性类别 → store 的资产类别(单点映射;新增类别在此补一行)。
    fn from(c: owl_iface::handle::AssetClass) -> Self {
        use owl_iface::handle::AssetClass as A;
        match c {
            A::KvBlock => AssetKind::KvBlock,
            A::Floor => AssetKind::Floor,
            A::Elastic => AssetKind::Elastic,
            A::Snap => AssetKind::Snap,
            A::Row => AssetKind::Row,
            A::Meta => AssetKind::Meta,
            A::Index => AssetKind::Index,
            A::Temp => AssetKind::Temp,
            A::Weight => AssetKind::Weight,
            A::Graph => AssetKind::Graph,
            A::Pool => AssetKind::Pool,
            A::Unclassified => AssetKind::Unclassified,
        }
    }
}

impl AssetKind {
    /// 本类别是否属于**保留面**(驱逐面之外)。
    ///
    /// 常驻系统面(Weight/Graph/Pool)也是保留面 —— 它们不参与 store 的
    /// 驱逐/下沉决策(不是池的可回收块)。`Unclassified` **不声称**保留
    /// (分类未知就不许替决策面下结论;当前决策面根本不读本函数)。
    /// 保留面(地板/行/元数据/权重/图/池骨架 —— 不参与临时块复用)
    pub fn is_reserved(self) -> bool {
        matches!(
            self,
            AssetKind::Floor
                | AssetKind::Row
                | AssetKind::Meta
                | AssetKind::Weight
                | AssetKind::Graph
                | AssetKind::Pool
        )
    }
}

/// 各层上限(字节;GPU 层不用此值 —— 卡级约束在 `budget.rs`)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierBudget {
    /// host pinned 上限(0 = 关层;要求 C4「预算显式配置」)。
    pub host_bytes: usize,
    /// 磁盘配额(0 = 关层)。
    pub disk_bytes: usize,
}

impl TierBudget {
    /// 本层上限(字节;`None` = 本层不受此账约束,即 GPU)。
    pub fn cap(&self, tier: Tier) -> Option<usize> {
        match tier {
            Tier::Gpu => None,
            Tier::Host => Some(self.host_bytes),
            Tier::Disk => Some(self.disk_bytes),
        }
    }
}

impl TierBudget {
    /// **由池大小构造三层预算**（单位 MiB；对象入口）。
    pub fn from_pool_sizes(ram_pool_size: usize, disk_pool_size: usize) -> TierBudget {
        tier_budget_of(ram_pool_size, disk_pool_size)
    }

    /// 测试面便捷构造（生产统一走 `shared_ledger_for_pools`）。
    #[cfg(test)]
    pub fn into_shared_ledger(self) -> SharedLedger {
        shared_ledger(self)
    }

}

/// **中层预算的唯一算式**(2026-10-19):boot 造账(`Engine::on`)与准入预算入参
/// (`BudgetInputs.host_bytes`)必须**同源** —— 两处各算一遍必然漂,而漂了之后
/// `StoreCore::open` 的交叉校验会把启动拒掉(好过静默两把尺)。
///
/// 口径(2026-11-18 用户裁决):`ram_pool_size` / `disk_pool_size` 是**一层一个总池**，
/// KV 与 GDN 快照共享；不再有 `snap_host_mb` / `snap_disk_mb` 预切分片。
pub fn tier_budget_of(ram_pool_size: usize, disk_pool_size: usize) -> TierBudget {
    TierBudget {
        host_bytes: ram_pool_size << 20,
        disk_bytes: disk_pool_size << 20,
    }
}

/// 单层单类别的账目。
#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    bytes: usize,
    entries: usize,
}

/// **归属**(owner 维)—— **单一真源 = `owl-iface`**(契约面;store 只复用不另立,
/// 避免"两套接口"):`Turn(u64)` / `Session(u64)` / `Cache` / `System`。
pub use owl_iface::handle::Owner;

/// owner 维的一行(报告/端点原料)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnerRow {
    /// 归属主体。
    pub owner: Owner,
    /// 所在层。
    pub tier: Tier,
    /// 资产类别。
    pub kind: AssetKind,
    /// 占用字节。
    pub bytes: usize,
    /// 条目数。
    pub entries: usize,
}

/// **事件账的一行**(rank × owner × tier × kind 聚合;`/debug/vram` 的事件面)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventRow {
    /// 设备序(TP 分卡;单卡恒 0)。
    pub rank: u8,
    /// 归属主体。
    pub owner: Owner,
    /// 所在层(换层时跟着变)。
    pub tier: Tier,
    /// 资产类别。
    pub kind: AssetKind,
    /// 占用字节。
    pub bytes: usize,
    /// 条目数。
    pub entries: usize,
}

/// 三层占用账(可 dump、可断言)。
#[derive(Debug, Default)]
pub struct TierLedger {
    budget: TierBudget,
    cells: BTreeMap<(Tier, AssetKind), Cell>,
    /// owner 维明细(第 0 刀;与 `cells` **同源同步** —— 入账/出账两处一起改)。
    owners: BTreeMap<(Owner, Tier, AssetKind), Cell>,
}

#[allow(dead_code)] // 内部账本方法：外露面收窄后部分仅测试/诊断使用
impl TierLedger {
    /// 构造(唯一入口:预算随账走 —— 不设全局态)。
    pub fn new(budget: TierBudget) -> Self {
        Self {
            budget,
            cells: BTreeMap::new(),
            owners: BTreeMap::new(),
        }
    }

    /// 预算(供报告/断言)。
    pub fn budget(&self) -> TierBudget {
        self.budget
    }

    /// 入账(存量入口:归到 [`Owner::System`],随接线逐步排空)。
    /// **越界 = 响亮拒**(host/盘层);GPU 层不受此约束。
    pub fn add(&mut self, tier: Tier, kind: AssetKind, bytes: usize) -> StoreResult<()> {
        self.add_owned(Owner::System, tier, kind, bytes)
    }

    /// 出账(存量入口;与 [`Self::add`] 成对)。
    pub fn remove(&mut self, tier: Tier, kind: AssetKind, bytes: usize) -> StoreResult<()> {
        self.remove_owned(Owner::System, tier, kind, bytes)
    }

    /// **入账(带归属)**;越界 = 响亮拒(host/盘层);GPU 层不受此约束。
    pub fn add_owned(
        &mut self,
        owner: Owner,
        tier: Tier,
        kind: AssetKind,
        bytes: usize,
    ) -> StoreResult<()> {
        if let Some(cap) = self.budget.cap(tier) {
            let after = self.used(tier).saturating_add(bytes);
            if after > cap {
                return Err(StoreError::Exhausted(format!(
                    "{tier:?} 层越界:{after} > {cap} 字节(增加 {bytes})"
                )));
            }
        }
        let cell = self.cells.entry((tier, kind)).or_default();
        cell.bytes += bytes;
        cell.entries += 1;
        let ocell = self.owners.entry((owner, tier, kind)).or_default();
        ocell.bytes += bytes;
        ocell.entries += 1;
        Ok(())
    }

    /// **出账(带归属)**;必须与入账成对(不平衡 = 不变量违反,响亮拒)。
    /// 超发**逐 owner 判**:归到别的 owner 的字节不会替它平账。
    pub fn remove_owned(
        &mut self,
        owner: Owner,
        tier: Tier,
        kind: AssetKind,
        bytes: usize,
    ) -> StoreResult<()> {
        let cell = self
            .cells
            .get_mut(&(tier, kind))
            .ok_or_else(|| StoreError::Invariant(format!("{tier:?}/{kind:?} 无账可出")))?;
        if cell.bytes < bytes || cell.entries == 0 {
            return Err(StoreError::Invariant(format!(
                "{tier:?}/{kind:?} 出账超账:{} < {bytes}",
                cell.bytes
            )));
        }
        let ocell = self.owners.get_mut(&(owner, tier, kind)).ok_or_else(|| {
            StoreError::Invariant(format!(
                "{} 在 {tier:?}/{kind:?} 无账可出(归属不匹配 = 不变量违反)",
                owner.label()
            ))
        })?;
        if ocell.bytes < bytes || ocell.entries == 0 {
            return Err(StoreError::Invariant(format!(
                "{} 在 {tier:?}/{kind:?} 出账超账:{} < {bytes}",
                owner.label(),
                ocell.bytes
            )));
        }
        cell.bytes -= bytes;
        cell.entries -= 1;
        ocell.bytes -= bytes;
        ocell.entries -= 1;
        if cell.bytes == 0 && cell.entries == 0 {
            self.cells.remove(&(tier, kind));
        }
        if ocell.bytes == 0 && ocell.entries == 0 {
            self.owners.remove(&(owner, tier, kind));
        }
        Ok(())
    }

    /// **换层**(下沉/回加载;2026-10-19):只改 tier,**owner/kind/entries 不变** ——
    /// 账本律"下沉 ≠ 归还"的落点。源层无账 ⇒ 响亮拒(不静默造账)。
    pub fn move_owned(
        &mut self,
        owner: Owner,
        kind: AssetKind,
        from: Tier,
        to: Tier,
        bytes: usize,
    ) -> StoreResult<()> {
        if from == to {
            return Err(StoreError::Invariant(format!(
                "换层源=目的({from:?});调用方算错相位"
            )));
        }
        // 分类账与 owner 账必须同时在场；缺任一都是半态，先拒再改。
        if !self.cells.contains_key(&(from, kind)) {
            return Err(StoreError::Invariant(format!(
                "{from:?}/{kind:?} 无分类账可换(幽灵换层)"
            )));
        }
        let src = self.owners.get_mut(&(owner, from, kind)).ok_or_else(|| {
            StoreError::Invariant(format!(
                "{} 在 {from:?}/{kind:?} 无账可换(幽灵换层)",
                owner.label()
            ))
        })?;
        if src.bytes < bytes || src.entries == 0 {
            return Err(StoreError::Invariant(format!(
                "{} 换层超账:{from:?}/{kind:?} {} < {bytes}",
                owner.label(),
                src.bytes
            )));
        }
        src.bytes -= bytes;
        let src_entries = src.entries;
        src.entries -= 1;
        if src.bytes == 0 && src.entries == 0 {
            self.owners.remove(&(owner, from, kind));
        }
        // 分类账同步(entries 也搬 —— 一条资产换层,不该多出一条)
        if let Some(c) = self.cells.get_mut(&(from, kind)) {
            c.bytes = c.bytes.saturating_sub(bytes);
            c.entries = c.entries.saturating_sub(1);
            if c.bytes == 0 && c.entries == 0 {
                self.cells.remove(&(from, kind));
            }
        }
        let dst = self.owners.entry((owner, to, kind)).or_default();
        dst.bytes += bytes;
        dst.entries += src_entries;
        let c = self.cells.entry((to, kind)).or_default();
        c.bytes += bytes;
        c.entries += src_entries;
        Ok(())
    }

    /// **owner 维明细**(字节降序;`/debug/vram` 的原料)。
    /// 判据:同一 owner 的字节逐轮**单调爬坡** = 泄漏;持平 = 正常。
    pub fn detail(&self) -> Vec<OwnerRow> {
        let mut rows: Vec<OwnerRow> = self
            .owners
            .iter()
            .map(|((owner, tier, kind), c)| OwnerRow {
                owner: *owner,
                tier: *tier,
                kind: *kind,
                bytes: c.bytes,
                entries: c.entries,
            })
            .collect();
        rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.owner.cmp(&b.owner)));
        rows
    }

    /// 某 owner 的总占用(逐 owner 判据的便捷入口)。
    pub fn owner_bytes(&self, owner: Owner) -> usize {
        self.owners
            .iter()
            .filter(|((o, _, _), _)| *o == owner)
            .map(|(_, c)| c.bytes)
            .sum()
    }

    /// 某层总占用。
    pub fn used(&self, tier: Tier) -> usize {
        self.cells
            .iter()
            .filter(|((t, _), _)| *t == tier)
            .map(|(_, c)| c.bytes)
            .sum()
    }

    /// 某层某类占用。
    pub fn kind_bytes(&self, tier: Tier, kind: AssetKind) -> usize {
        self.cells.get(&(tier, kind)).map_or(0, |c| c.bytes)
    }

    /// 某层条目数。
    pub fn entries(&self, tier: Tier) -> usize {
        self.cells
            .iter()
            .filter(|((t, _), _)| *t == tier)
            .map(|(_, c)| c.entries)
            .sum()
    }

    /// 报告(设计卷 §2.4 报告面;第 0 刀起带 **owner 维**)。
    pub fn report(&self) -> TierReport {
        let mut rows = Vec::new();
        for ((tier, kind), cell) in &self.cells {
            rows.push(TierRow {
                tier: *tier,
                kind: *kind,
                bytes: cell.bytes,
                entries: cell.entries,
            });
        }
        TierReport {
            cells: rows,
            views: Vec::new(),
            owners: self.detail(),
            gpu_used: self.used(Tier::Gpu),
            gpu_views_bytes: 0,
            host_used: self.used(Tier::Host),
            disk_used: self.used(Tier::Disk),
            host_cap: self.budget.host_bytes,
            disk_cap: self.budget.disk_bytes,
        }
    }
}

/// 报告的一行。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierRow {
    /// 层。
    pub tier: Tier,
    /// 类别。
    pub kind: AssetKind,
    /// 占用字节。
    pub bytes: usize,
    /// 条目数。
    pub entries: usize,
}

/// 三层报告。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierReport {
    /// **互斥账行**(事件账 + store 语义账；可相加，GPU 和 = `gpu_used`)。
    pub cells: Vec<TierRow>,
    /// **账房自报视图行**(KV/快照等逻辑面；可能落在 Pool 预留块内部，
    /// 不可与 `cells` 相加；同 key 的 cells 已扣除)。
    pub views: Vec<TierRow>,
    /// **owner 维明细**(字节降序;第 0 刀 —— 泄漏判据面)。
    pub owners: Vec<OwnerRow>,
    /// GPU **互斥账**合计（不含账域视图）。
    pub gpu_used: usize,
    /// GPU **账域视图**合计（不可与 `gpu_used` 相加）。
    pub gpu_views_bytes: usize,
    /// host 总占用（cells + views）。
    pub host_used: usize,
    /// 盘总占用（cells + views）。
    pub disk_used: usize,
    /// host 上限(0 = 关层)。
    pub host_cap: usize,
    /// 盘上限(0 = 关层)。
    pub disk_cap: usize,
}

impl TierReport {
    /// 追加一条互斥账行（server/诊断测试构造用）。
    pub fn push_cell(&mut self, tier: Tier, kind: AssetKind, bytes: usize, entries: usize) {
        self.cells.push(TierRow {
            tier,
            kind,
            bytes,
            entries,
        });
    }

    /// 追加一条账域视图行（server/诊断测试构造用）。
    pub fn push_view(&mut self, tier: Tier, kind: AssetKind, bytes: usize, entries: usize) {
        self.views.push(TierRow {
            tier,
            kind,
            bytes,
            entries,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger(host: usize) -> TierLedger {
        TierLedger::new(TierBudget {
            host_bytes: host,
            disk_bytes: 0,
        })
    }

    #[test]
    fn add_remove_keeps_books_balanced() {
        let mut l = ledger(1 << 20);
        l.add(Tier::Gpu, AssetKind::Floor, 4096).expect("入账");
        l.add(Tier::Gpu, AssetKind::KvBlock, 8192).expect("入账");
        assert_eq!(l.used(Tier::Gpu), 4096 + 8192);
        assert_eq!(l.kind_bytes(Tier::Gpu, AssetKind::Floor), 4096);
        l.remove(Tier::Gpu, AssetKind::Floor, 4096).expect("出账");
        assert_eq!(l.kind_bytes(Tier::Gpu, AssetKind::Floor), 0);
        // 出到负 = 不变量违反(响亮)
        assert!(l.remove(Tier::Gpu, AssetKind::Floor, 1).is_err());
    }

    #[test]
    fn host_cap_is_enforced_loudly() {
        let mut l = ledger(1024);
        l.add(Tier::Host, AssetKind::KvBlock, 1024).expect("占满");
        let err = l
            .add(Tier::Host, AssetKind::Snap, 1)
            .expect_err("越界必须拒");
        assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");
    }

    #[test]
    fn gpu_tier_is_not_capped_here() {
        // GPU 总量约束归 budget.rs(卡级预算分解),账本层不设上限
        let mut l = TierLedger::new(TierBudget::default());
        l.add(Tier::Gpu, AssetKind::KvBlock, usize::MAX / 2)
            .expect("GPU 无账本上限");
    }

    /// **D2 回归**：账本锁中毒必须 `Invariant` 上抛，不许 `into_inner` 续用。
    #[test]
    fn book_lock_poison_is_loud() {
        let cell = shared_ledger(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        let poison = cell.clone();
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = book_lock(&poison).expect("首次加锁");
            panic!("故意中毒");
        }));
        assert!(cell.is_poisoned(), "前置：锁应已中毒");
        let err = match book_lock(&cell) {
            Ok(_) => panic!("中毒必须报错"),
            Err(e) => e,
        };
        assert!(matches!(err, crate::StoreError::Invariant(_)), "得 {err:?}");
    }

    /// **步 2 门 ①**:事件账与 store 账**同一本**(alloc→free 账平 + 登记清空)
    #[test]
    fn ledger_book_alloc_free_balances_same_book() {
        use owl_iface::handle::{AllocEvent, AllocLedger, AssetClass, FreeEvent, Owner as IfOwner};
        let cell = shared_ledger(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        let mut h = LedgerEntry { book: cell.clone() };
        h.on_alloc(&AllocEvent {
            id: 1,
            bytes: 4096,
            name: "kv.workspace".into(),
            class: AssetClass::Temp,
            owner: IfOwner::Turn(7),
            rank: 0,
        })
        .expect("账");
        {
            let b = book_lock(&cell).expect("账本锁");
            assert_eq!(b.open_count(), 1);
            assert_eq!(b.open_bytes(IfOwner::Turn(7)), 4096);
            assert_eq!(b.open_total_bytes(), 4096);
            // store 自己的账立刻看到(同一本)
            assert_eq!(b.tiers().kind_bytes(Tier::Gpu, AssetKind::Temp), 4096);
            assert_eq!(b.tiers().owner_bytes(IfOwner::Turn(7)), 4096);
            assert_eq!(b.open_rows().len(), 1, "出借明细(owner×kind)");
        }
        h.on_free(&FreeEvent { id: 1, bytes: 0 }).expect("账"); // 字节按登记扣
        let b = book_lock(&cell).expect("账本锁");
        assert_eq!(b.open_count(), 0);
        assert_eq!(b.tiers().kind_bytes(Tier::Gpu, AssetKind::Temp), 0);
        assert_eq!(b.open_total_bytes(), 0);
        assert_eq!(b.hook_fail(), 0);
    }

    /// **归属清点不得静默丢账**：出账失败时保留 loan，不把 id 交给调用方 free。
    #[test]
    fn drain_owner_keeps_loan_when_account_is_missing() {
        use owl_iface::handle::{AllocEvent, AssetClass, Owner as IfOwner};
        let cell = shared_ledger(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        let mut b = LedgerBook::new(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        b.on_alloc(&AllocEvent {
            id: 21,
            bytes: 4096,
            name: "chunk.ws".into(),
            class: AssetClass::Temp,
            owner: IfOwner::Turn(7),
            rank: 0,
        });
        // 人为制造“登记在、三层账不在”的坏账，模拟上游半态。
        b.tiers_mut()
            .remove_owned(IfOwner::Turn(7), Tier::Gpu, AssetKind::Temp, 4096)
            .expect("先摘三层账");
        let (ids, bytes) = b.drain_owner(IfOwner::Turn(7), None);
        assert!(ids.is_empty(), "出账失败不得交出 id");
        assert_eq!(bytes, 0);
        assert_eq!(b.open_count(), 1, "loan 必须保留可重试");
        assert_eq!(b.hook_fail(), 1, "失败必须计数");
        let _ = cell;
    }

    /// **步 2 门 ②**:双持 / 幽灵归还**响亮拒**(计数,不 panic、不静默)
    #[test]
    fn ledger_book_rejects_double_alloc_and_ghost_free() {
        use owl_iface::handle::{AllocEvent, AllocLedger, AssetClass, FreeEvent, Owner as IfOwner};
        let cell = shared_ledger(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        let mut h = LedgerEntry { book: cell.clone() };
        let ev = AllocEvent {
            id: 9,
            bytes: 128,
            name: "dup".into(),
            class: AssetClass::Elastic,
            owner: IfOwner::Session(1),
            rank: 0,
        };
        h.on_alloc(&ev).expect("账");
        h.on_alloc(&ev).expect("账"); // 双持
        {
            let b = book_lock(&cell).expect("账本锁");
            assert_eq!(b.hook_fail(), 1, "双持必须计数");
            assert_eq!(
                b.tiers().kind_bytes(Tier::Gpu, AssetKind::Elastic),
                128,
                "只入账一次"
            );
        }
        h.on_free(&FreeEvent { id: 999, bytes: 0 }).expect("账"); // 幽灵
        let b = book_lock(&cell).expect("账本锁");
        assert_eq!(b.hook_fail(), 2, "幽灵归还必须计数");
        assert_eq!(b.open_count(), 1, "合法那条仍在场");
    }

    /// **步 2 门 ③**(2026-10-19 修订):换层 = **不注销**(owner/entries 不变;
    /// tier 迁移);片级换层(片和 ≠ 登记)= **跳过 + 单独计数**(口径不支持,
    /// 不是 `hook_fail` —— 真机 4352 条噪声定谳)。
    #[test]
    fn ledger_book_move_keeps_owner_and_skips_piecewise() {
        use owl_iface::handle::{
            AllocEvent, AllocLedger, AssetClass, MoveDir, MoveEvent, Owner as IfOwner,
        };
        let cell = shared_ledger(TierBudget {
            host_bytes: 1 << 20,
            disk_bytes: 0,
        });
        let mut h = LedgerEntry { book: cell.clone() };
        h.on_alloc(&AllocEvent {
            id: 5,
            bytes: 8192,
            name: "snap.1".into(),
            class: AssetClass::Snap,
            owner: IfOwner::Cache,
            rank: 0,
        })
        .expect("账");
        h.on_move(&MoveEvent {
            id: 5,
            bytes: 8192,
            dir: MoveDir::Out,
        })
        .expect("账");
        {
            let b = book_lock(&cell).expect("账本锁");
            assert_eq!(
                b.tiers().kind_bytes(Tier::Gpu, AssetKind::Snap),
                0,
                "设备层已清"
            );
            assert_eq!(
                b.tiers().kind_bytes(Tier::Host, AssetKind::Snap),
                8192,
                "宿主层在位"
            );
            assert_eq!(
                b.tiers().owner_bytes(IfOwner::Cache),
                8192,
                "owner 不变(下沉≠归还)"
            );
            let rows = b.tiers().detail();
            assert_eq!(rows.len(), 1, "换层不多出一条:{rows:?}");
            assert_eq!(rows[0].entries, 1, "entries 跟着走");
            assert_eq!(b.open_rows()[0].tier, Tier::Host, "登记跟着换层");
            assert_eq!(b.hook_fail(), 0);
        }
        // 方向不符(Host 上再 Out)= 响亮拒
        h.on_move(&MoveEvent {
            id: 5,
            bytes: 8192,
            dir: MoveDir::Out,
        })
        .expect("账");
        assert_eq!(
            book_lock(&cell).expect("账本锁").hook_fail(),
            1,
            "方向不符必须计数"
        );
        // **片级换层**(片和 ≠ 登记整块)= 口径不支持 ⇒ **跳过 + 单独计数**
        // (不是记账失败:`hook_fail` 必须恒 0 —— 2026-10-19 真机 4352 条噪声的定谳)
        h.on_move(&MoveEvent {
            id: 5,
            bytes: 4096,
            dir: MoveDir::In,
        })
        .expect("账");
        let b = book_lock(&cell).expect("账本锁");
        assert_eq!(b.hook_fail(), 1, "部分换层不得计为记账失败");
        assert_eq!(b.partial_moves(), 1, "片级换层单独计数");
        assert_eq!(
            b.tiers().kind_bytes(Tier::Host, AssetKind::Snap),
            8192,
            "账未被部分搬运搅动"
        );
    }

    /// **步 3 门 ⑥**:词表映射**全单射**(12 类 iface ↔ 12 类 store;无遗漏)
    #[test]
    fn asset_class_maps_onto_asset_kind_injectively() {
        use owl_iface::handle::AssetClass as A;
        let all = [
            A::KvBlock,
            A::Floor,
            A::Elastic,
            A::Snap,
            A::Row,
            A::Meta,
            A::Index,
            A::Temp,
            A::Weight,
            A::Graph,
            A::Pool,
            A::Unclassified,
        ];
        let kinds: Vec<AssetKind> = all.iter().map(|c| AssetKind::from(*c)).collect();
        let mut uniq = kinds.clone();
        uniq.sort_by_key(|k| format!("{k:?}"));
        uniq.dedup();
        assert_eq!(
            uniq.len(),
            all.len(),
            "映射必须单射(两类别落同一 AssetKind = 记账混淆):{kinds:?}"
        );
        assert!(AssetKind::from(A::Weight).is_reserved(), "权重是常驻面");
        assert!(AssetKind::from(A::Pool).is_reserved(), "池骨架是常驻面");
        assert!(
            !AssetKind::from(A::Unclassified).is_reserved(),
            "未分类不声称保留"
        );
    }

    /// **第 0 刀:owner 维**(每字节唯一归属;出账逐 owner 判,不替他人平账)
    #[test]
    fn owner_dimension_balances_and_rejects_cross_owner_release() {
        let mut l = ledger(1 << 20);
        l.add_owned(Owner::Turn(7), Tier::Gpu, AssetKind::Elastic, 4096)
            .expect("turn 入账");
        l.add_owned(Owner::Cache, Tier::Gpu, AssetKind::KvBlock, 8192)
            .expect("cache 入账");
        // 存量入口落到 system(未接线桶)
        l.add(Tier::Gpu, AssetKind::Floor, 1024)
            .expect("system 入账");
        assert_eq!(l.owner_bytes(Owner::Turn(7)), 4096);
        assert_eq!(l.owner_bytes(Owner::Cache), 8192);
        assert_eq!(l.owner_bytes(Owner::System), 1024);
        // 逐 owner 明细(字节降序)
        let d = l.detail();
        assert_eq!(d[0].owner, Owner::Cache, "最大的排头:{d:?}");
        assert_eq!(d.iter().map(|r| r.bytes).sum::<usize>(), 4096 + 8192 + 1024);
        // 跨 owner 出账 = 不变量违反(响亮拒;不替别人平账)
        let e = l
            .remove_owned(Owner::Turn(7), Tier::Gpu, AssetKind::KvBlock, 1)
            .expect_err("跨 owner 必须拒");
        assert!(matches!(e, StoreError::Invariant(_)), "得 {e:?}");
        // 本 owner 超发也拒
        assert!(l
            .remove_owned(Owner::Turn(7), Tier::Gpu, AssetKind::Elastic, 8192)
            .is_err());
        // 正常出账:两个账(分类 + owner)同步归零
        l.remove_owned(Owner::Turn(7), Tier::Gpu, AssetKind::Elastic, 4096)
            .expect("出账");
        assert_eq!(l.owner_bytes(Owner::Turn(7)), 0);
        assert_eq!(l.kind_bytes(Tier::Gpu, AssetKind::Elastic), 0, "分类账同步");
        assert_eq!(l.used(Tier::Gpu), 8192 + 1024, "总量仍平");
        // report 带上 owner 维
        assert_eq!(l.report().owners.len(), 2);
    }
}

// ============================================================================
// §6 共享账本:`AllocLedger` 的 store 实现(DeviceHandle 钩子的落点)
// ============================================================================

/// **出借登记的一行**(事件账:`id` → 归属/类别/层/字节/点名)。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loan {
    /// 设备序(TP 两 rank 共用一本账时的分卡键;单卡恒 0)。
    pub rank: u8,
    /// 归属主体。
    pub owner: Owner,
    /// 资产类别(iface 中性类别的 store 映射)。
    pub kind: AssetKind,
    /// 当前所在层(换层时跟着变)。
    pub tier: Tier,
    /// 全量字节(登记值 —— 出账/换层都按它扣)。
    pub bytes: usize,
    /// 分配点点名(排障:哪一处要的这块;GPU 默认池复用**不改名** ——
    /// 名字 = 首生名)。
    pub name: String,
}

/// **共享账本单元** = 三层账(决策面)+ 出借登记(事件面)。
///
/// 为什么两件事同屋:它们必须**同时改**(一笔出借既进三层账,也进登记 ——
/// 出账时要按登记扣字节)。分两处就会分叉。
///
/// **store 依然零 I/O、零句柄**:它只被调用(`on_*` 改自己的账)。
pub struct LedgerBook {
    tiers: TierLedger,
    open: BTreeMap<u64, Loan>,
    hook_fail: u64,
    /// **片级换层跳过**计数(2026-10-19 真机:KV 池一个物理块 = 多层片,
    /// `swap` 逐片发 ⇒ "片和 ≠ 登记整块"是**常态口径**,不是记账失败)。
    /// 与 `hook_fail` 分开:后者必须恒为 0(真失败信号),本计数只说明
    /// "该资产的事件层账不适用(以账房自报为准)"。
    partial_moves: u64,
}

#[allow(dead_code)] // 内部账本方法：外露面收窄后部分仅测试/诊断使用
impl LedgerBook {
    /// 构造(唯一入口:预算随账走)。
    pub fn new(budget: TierBudget) -> Self {
        Self {
            tiers: TierLedger::new(budget),
            open: BTreeMap::new(),
            hook_fail: 0,
            partial_moves: 0,
        }
    }

    /// 三层账(决策/报告面)。
    pub fn tiers(&self) -> &TierLedger {
        &self.tiers
    }

    /// 三层账(可变;store 自查入口,如索引账域 `add_owned`)。
    pub(crate) fn tiers_mut(&mut self) -> &mut TierLedger {
        &mut self.tiers
    }

    /// 钩子失败计数(非零 = 有事件没入账;**不许静默**)。
    pub fn hook_fail(&self) -> u64 {
        self.hook_fail
    }

    /// 片级换层跳过计数(口径不支持;不是失败 —— 见字段注释)。
    pub fn partial_moves(&self) -> u64 {
        self.partial_moves
    }

    /// 当前出借条数(诊断面:与块账房/账房自报**互相校验**)。
    pub fn open_count(&self) -> usize {
        self.open.len()
    }

    /// 某 owner 的出借字节(诊断面)。
    pub fn open_bytes(&self, owner: Owner) -> usize {
        self.open
            .values()
            .filter(|l| l.owner == owner)
            .map(|l| l.bytes)
            .sum()
    }

    /// **按块名前缀统计在借字节**(实测草稿权重等固定项;名称词表由调用方给)。
    ///
    /// 只读当前 `open` 登记,不改变账;同一前缀命中多块按字节累加。
    pub fn open_bytes_by_prefixes(&self, prefixes: &[&str]) -> usize {
        self.open
            .values()
            .filter(|l| prefixes.iter().any(|p| l.name.starts_with(p)))
            .map(|l| l.bytes)
            .sum()
    }

    /// 出借总字节(与块账房全等门的左值)。
    pub fn open_total_bytes(&self) -> usize {
        self.open.values().map(|l| l.bytes).sum()
    }

    /// **出借明细**(按 rank × owner × tier × kind 聚合;字节降序 —— 事件账报告面)。
    pub fn open_rows(&self) -> Vec<EventRow> {
        let mut agg: BTreeMap<(u8, Owner, Tier, AssetKind), (usize, usize)> = BTreeMap::new();
        for l in self.open.values() {
            let e = agg
                .entry((l.rank, l.owner, l.tier, l.kind))
                .or_insert((0, 0));
            e.0 += l.bytes;
            e.1 += 1;
        }
        let mut rows: Vec<EventRow> = agg
            .into_iter()
            .map(|((rank, owner, tier, kind), (bytes, entries))| EventRow {
                rank,
                owner,
                tier,
                kind,
                bytes,
                entries,
            })
            .collect();
        rows.sort_by(|a, b| {
            b.bytes
                .cmp(&a.bytes)
                .then(a.rank.cmp(&b.rank))
                .then(a.owner.cmp(&b.owner))
        });
        rows
    }

    /// 出借块 id 集(与块账房做**全等门**用;`rank = None` = 全部)。
    pub fn open_ids(&self, rank: Option<u8>) -> Vec<u64> {
        self.open
            .iter()
            .filter(|(_, l)| rank.is_none_or(|r| l.rank == r))
            .map(|(id, _)| *id)
            .collect()
    }

    /// **该 id 是否有在借登记**(账本审计探针;`OWL_LEDGER_AUDIT`)。
    pub fn has_loan(&self, id: u64) -> bool {
        self.open.contains_key(&id)
    }

    /// **借出状态**(`Some(rank)`);`None` = 无登记。
    /// 消费点 = `DeviceHandle::free` 的归还前置校验(幽灵/双 free/跨 rank 三判据)。
    pub fn loan_state(&self, id: u64) -> Option<u8> {
        self.open.get(&id).map(|l| l.rank)
    }

    /// 在借块的点名(硬错误自解释)
    pub fn loan_name(&self, id: u64) -> Option<String> {
        self.open.get(&id).map(|l| l.name.clone())
    }

    /// **在借清单**(逐条带 **id 与点名**;N4"未归还清单"的原料)。
    ///
    /// `owner_filter`: `None` = 全部;`Some(f)` = 只留 `f(owner)` 为真的那些
    /// (报告面按需取 lifecycle 面 —— turn/session,即"本该在 N4/N5 归还"的那些)。
    /// 排序 = 点名 → owner → id(同名成组,便于"哪一处要的、要了几块")。
    pub(crate) fn open_loans(&self, owner_filter: impl Fn(Owner) -> bool) -> Vec<(u64, Loan)> {
        let mut out: Vec<(u64, Loan)> = self
            .open
            .iter()
            .filter(|(_, l)| owner_filter(l.owner))
            .map(|(id, l)| (*id, l.clone()))
            .collect();
        out.sort_by(|a, b| {
            a.1.name
                .cmp(&b.1.name)
                .then(a.1.owner.cmp(&b.1.owner))
                .then(a.0.cmp(&b.0))
        });
        out
    }

    /// **按归属强制结清**(N4 兜底释放的**唯一 store 钩子**;2026-10-20)。
    ///
    /// 语义:把 `owner` 名下**仍开着**的块整批结清 ——
    /// 1. 删出借登记(out of `open`)并**出三层账**(与 `on_free` 同式);
    /// 2. 返回 `(id 清单, 字节数)` 交调用方**真归还驱动**(结清口径 free:
    ///    账已结清 ⇒ 不再补 `FreeEvent`)。
    ///
    /// 为什么需要:**turn 收尾清点只报告不处置**时,任何漏 free 的调用点都会让
    /// 每 turn 掉一截显存(实测 27B 4k prefill ≈ 0.9 GiB 账内 + 更多账外,§78)。
    /// 这是"兜底",不是"代替调用点修 bug" —— 引擎侧仍会先 WARN 报名字。
    /// `rank` = **块的归属面**(哪张卡/哪个 server 的块表);`None` = 不分(只在单卡档用)。
    ///
    /// ⚠️ 必须分:两 rank 共用一本账(TP),`Turn(t)` 名下同时挂着两卡的块;
    /// 把 rank1 的 id 丢给 rank0 的 server ⇒ 那边块表里找不到 ⇒ **静默丢掉**
    /// (实测 `free: 576/1010 块归池(账目不平)`,漏掉的那 434 个就是 rank1 的)。
    /// **带例外集**的归属清点(2026-10-21 补)。
    ///
    /// `skip` = 调用方**仍然持有句柄**的块 id(跨相位存活的长命块)。
    /// 为什么必须有:段边界清"本 turn 残块"时,塔输出 `merged` 也是
    /// `Owner::Turn(t)` 名下 —— 它要活过整个 turn(逐 chunk 复用),
    /// 被当成残块清掉 = 下一 chunk 的 `image_scatter` 当场 `DeadBlock`
    /// (VLM 单图基线实测)。
    pub fn drain_owner_except(
        &mut self,
        owner: owl_iface::handle::Owner,
        rank: Option<u8>,
        skip: &[u64],
    ) -> (Vec<u64>, usize) {
        let ids: Vec<u64> = self
            .open
            .iter()
            .filter(|(id, l)| {
                l.owner == owner && rank.is_none_or(|r| l.rank == r) && !skip.contains(id)
            })
            .map(|(id, _)| *id)
            .collect();
        if ids.is_empty() {
            return (ids, 0);
        }
        let mut bytes = 0usize;
        let mut drained = Vec::with_capacity(ids.len());
        for id in &ids {
            let Some(l) = self.open.get(id).cloned() else {
                continue;
            };
            match self.tiers.remove_owned(l.owner, l.tier, l.kind, l.bytes) {
                Ok(()) => {
                    self.open.remove(id);
                    drained.push(*id);
                    bytes += l.bytes;
                }
                // 出账失败 = 账本自身不平；保留 loan 并响亮计数，
                // 不把 id 交给调用方真 free（否则登记/账目双失）。
                Err(e) => self.fail("归属清点出账失败", format!("id={id} {e}")),
            }
        }
        (drained, bytes)
    }

    /// 归属清点(无异例;等价 `drain_owner_except(.., &[])`)。
    pub fn drain_owner(
        &mut self,
        owner: owl_iface::handle::Owner,
        rank: Option<u8>,
    ) -> (Vec<u64>, usize) {
        self.drain_owner_except(owner, rank, &[])
    }

    /// **逐 rank 的出借 id 集**(与块账房做**全等门**的原料;按 rank 升序)。
    pub(crate) fn open_ids_by_rank(&self) -> Vec<(u8, Vec<u64>)> {
        let mut agg: BTreeMap<u8, Vec<u64>> = BTreeMap::new();
        for (id, l) in &self.open {
            agg.entry(l.rank).or_default().push(*id);
        }
        agg.into_iter().collect()
    }

    /// 某 rank 的出借字节(`None` = 全部)。
    pub(crate) fn open_total_bytes_rank(&self, rank: Option<u8>) -> usize {
        self.open
            .values()
            .filter(|l| rank.is_none_or(|r| l.rank == r))
            .map(|l| l.bytes)
            .sum()
    }

    /// 出借条目数(`None` = 全部)。
    pub fn open_count_rank(&self, rank: Option<u8>) -> usize {
        self.open
            .values()
            .filter(|l| rank.is_none_or(|r| l.rank == r))
            .count()
    }

    fn fail(&mut self, what: &str, detail: String) {
        self.hook_fail = self.hook_fail.saturating_add(1);
        // 限流:首条必打(带定位 detail),之后每 1024 条一条(带累计数)。
        // 2026-10-25 真机:快照 staging 缓冲复用会反复触发「Out from=Host」
        // ⇒ 单会话 3840 行刷屏,把真信号淹了。计数(hook_fail)不丢。
        let n = self.hook_fail;
        if n == 1 || n.is_multiple_of(1024) {
            eprintln!("[store.ledger] {what} 未入账:{detail}(累计 {n})");
        }
    }

    /// 出借(登记 + 入账)。失败**响亮计数**,不 panic、不静默。
    pub fn on_alloc(&mut self, ev: &owl_iface::handle::AllocEvent) {
        if self.open.contains_key(&ev.id) {
            self.fail(
                "双持(同 id 重复 alloc)",
                format!("id={} name={}", ev.id, ev.name),
            );
            return;
        }
        let kind = AssetKind::from(ev.class);
        // 分配发生在设备侧 ⇒ tier = Gpu(下沉/回加载另发 on_move)
        let res = self.tiers.add_owned(ev.owner, Tier::Gpu, kind, ev.bytes);
        match res {
            Ok(()) => {
                self.open.insert(
                    ev.id,
                    Loan {
                        rank: ev.rank,
                        owner: ev.owner,
                        kind,
                        tier: Tier::Gpu,
                        bytes: ev.bytes,
                        name: ev.name.clone(),
                    },
                );
            }
            Err(e) => self.fail("入账失败", format!("id={} {e}", ev.id)),
        }
    }

    /// 归还(注销 + 出账;字节按**登记**扣 —— 事件只带 id)。
    pub fn on_free(&mut self, ev: &owl_iface::handle::FreeEvent) {
        let Some(l) = self.open.get(&ev.id).cloned() else {
            self.fail("幽灵归还(未登记)", format!("id={}", ev.id));
            return;
        };
        // **先出账、后注销登记**：出账失败时保留 loan，调用方可重试；
        // 旧顺序先 remove 再出账，失败后既无登记也无账可查。
        let res = self.tiers.remove_owned(l.owner, l.tier, l.kind, l.bytes);
        if let Err(e) = res {
            self.fail("出账失败", format!("id={} {e}", ev.id));
            return;
        }
        self.open.remove(&ev.id);
    }

    /// 换层(**不注销**:owner/entries 不变;tier 迁移)。
    /// 部分搬运(片和 ≠ 登记整块字节)= **响亮拒**(不许把"沉了一半"记成"整块下沉")。
    pub fn on_move(&mut self, ev: &owl_iface::handle::MoveEvent) {
        use owl_iface::handle::MoveDir;
        let Some(l) = self.open.get(&ev.id).cloned() else {
            self.fail("幽灵换层(未登记)", format!("id={}", ev.id));
            return;
        };
        if ev.bytes != 0 && ev.bytes != l.bytes {
            // **片级换层 = 口径不支持,不是失败**(2026-10-19 真机定谳):
            // KV 池一个物理块 = 多层片(`kv.k.<层>` × 每页字节),`swap` 按片发
            // ⇒ 片和 < 登记整块是**常态**。事件账按整块记 ⇒ 该资产的层归属
            // **以账房自报为准**(`kv.host_blocks`);这里只计数(首条+每 1024 条一条日志)。
            // ⚠️ 真"半块搬运"(调用方切半)同样落这里 —— 判据是"片和 ≠ 登记",
            // 无法与常态区分;靠账房自报与事件账的对账面兜底(§13.4)。
            self.partial_moves = self.partial_moves.saturating_add(1);
            let n = self.partial_moves;
            if n == 1 || n.is_multiple_of(1024) {
                owl_shared::log_debug!(
                    "store.ledger",
                    "片级换层跳过(账按整块;账房自报层账为准,累计 {n}): id={} 片和={} 登记={} name={}",
                    ev.id,
                    ev.bytes,
                    l.bytes,
                    l.name
                );
            }
            return;
        }
        let to = match (ev.dir, l.tier) {
            (MoveDir::Out, Tier::Gpu) => Tier::Host,
            (MoveDir::In, Tier::Host) => Tier::Gpu,
            (d, t) => {
                self.fail(
                    "换层方向与所在层不符",
                    format!("id={} {d:?} from={t:?}", ev.id),
                );
                return;
            }
        };
        let res = self.tiers.move_owned(l.owner, l.kind, l.tier, to, l.bytes);
        if let Err(e) = res {
            self.fail("换层失败", format!("id={} {e}", ev.id));
            return;
        }
        if let Some(m) = self.open.get_mut(&ev.id) {
            m.tier = to;
        }
    }
}

/// **共享账本句柄**(单一真源:client 钩子与 store 自查**共看同一本**)。
///
/// 为什么 `Arc<Mutex>` 而不是 `Rc<RefCell>`(2026-10-19 用户裁决):`DeviceClient`
/// 的 `Send` 是硬约束,且 `/debug/blocks` 的 `face_clone()` 会把句柄真的送进
/// HTTP 线程 ⇒ `Rc` 在那条路径上是真的 UB。单线程热路径无争用锁 ≈ ns 级。
#[derive(Clone)]
pub struct SharedLedger(std::sync::Arc<std::sync::Mutex<LedgerBook>>);

impl SharedLedger {
    #[cfg(test)]
    pub fn is_poisoned(&self) -> bool {
        self.0.is_poisoned()
    }

    /// 两本句柄是否指向同一本账（TP 合流幂等检查）。
    pub fn ptr_eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }

    /// 按块名前缀统计在借字节（只读快照；供 boot 实测权重分项）。
    pub fn open_bytes_by_prefixes(&self, prefixes: &[&str]) -> crate::StoreResult<usize> {
        Ok(book_lock(self)?.open_bytes_by_prefixes(prefixes))
    }

    /// 指定 rank（None=全部）的在借条目数（TP 合流自证）。
    pub fn open_count_rank(&self, rank: Option<u8>) -> crate::StoreResult<usize> {
        Ok(book_lock(self)?.open_count_rank(rank))
    }

    /// 按 owner 清点并摘除在借登记，返回 `(ids, bytes)`（engine 执行真 free）。
    pub fn drain_owner_except(
        &self,
        owner: Owner,
        rank: Option<u8>,
        keep: &[u64],
    ) -> crate::StoreResult<(Vec<u64>, usize)> {
        let mut b = book_lock(self)?;
        Ok(b.drain_owner_except(owner, rank, keep))
    }
}

/// **建账**(boot 唯一入口;预算只能给一次 —— 池上限随账走)。
pub fn shared_ledger(budget: TierBudget) -> SharedLedger {
    SharedLedger(std::sync::Arc::new(std::sync::Mutex::new(LedgerBook::new(budget))))
}

/// **按 host/disk 池配置建共享账本**（engine 唯一入口；不暴露 `TierBudget`）。
pub fn shared_ledger_for_pools(ram_pool_size: usize, disk_pool_size: usize) -> SharedLedger {
    shared_ledger(tier_budget_of(ram_pool_size, disk_pool_size))
}

/// **加锁取账**:锁中毒 = 有 panic 发生在持账期间(设计上不应发生)。
///
/// 这是**账本数据**本身：中毒后不再 `into_inner()` 续用（那等于把可能半写的
/// 账当权威）。一律 `Invariant` 上抛，由调用方决定拒服务/收摊。
pub(crate) fn book_lock(
    cell: &SharedLedger,
) -> crate::StoreResult<std::sync::MutexGuard<'_, LedgerBook>> {
    cell.0
        .lock()
        .map_err(|_| crate::StoreError::Invariant("账本锁中毒(持账期间发生 panic)".into()))
}

/// **事件入口**(`DeviceHandle` 的账本面):薄转发到 [`LedgerBook`]。
///
/// 两层锁的分工:**外层**锁的是"事件入口对象"(iface 侧 `LedgerCell` 是
/// `Arc<Mutex<dyn AllocLedger>>`),**内层**锁的是账本本体(store 自查也要它)。
/// 两层都只在同步段里短暂持有,绝不跨 await;内层锁持有时不回调任何外部代码。
pub struct LedgerEntry {
    book: SharedLedger,
}

impl owl_iface::handle::AllocLedger for LedgerEntry {
    fn on_alloc(&mut self, ev: &owl_iface::handle::AllocEvent) -> Result<(), String> {
        book_lock(&self.book)
            .map_err(|e| e.to_string())?
            .on_alloc(ev);
        Ok(())
    }

    fn loan_state(&mut self, id: u64) -> Result<Option<u8>, String> {
        Ok(book_lock(&self.book)
            .map_err(|e| e.to_string())?
            .loan_state(id))
    }
    fn loan_name(&mut self, id: u64) -> Result<Option<String>, String> {
        Ok(book_lock(&self.book)
            .map_err(|e| e.to_string())?
            .loan_name(id))
    }
    fn validates(&self) -> bool {
        true
    }
    fn on_free(&mut self, ev: &owl_iface::handle::FreeEvent) -> Result<(), String> {
        book_lock(&self.book)
            .map_err(|e| e.to_string())?
            .on_free(ev);
        Ok(())
    }
    fn on_move(&mut self, ev: &owl_iface::handle::MoveEvent) -> Result<(), String> {
        book_lock(&self.book)
            .map_err(|e| e.to_string())?
            .on_move(ev);
        Ok(())
    }

    /// 账本身份令牌 = **书本体指针**(同一本 `SharedLedger` ⇒ 同一个值;
    /// `ledger_entry()` 每次新建的是"cell 包装",所以比 cell 指针没用 ——
    /// 必须往里看一层,这是 TP 幂等接管的唯一判据)。
    fn book_token(&self) -> usize {
        std::sync::Arc::as_ptr(&self.book.0) as usize
    }
}

/// **boot 接线**:账本单元 → `DeviceHandle` 的事件入口(`LedgerCell`)。
///
/// 用途:`DeviceHandle::new(client, Some(ledger_entry(&cell)))`,
/// 同时把 `cell` 交给 `StoreCore::open`(两边看**同一本账**)。
pub fn ledger_entry(cell: &SharedLedger) -> owl_iface::handle::LedgerCell {
    std::sync::Arc::new(std::sync::Mutex::new(LedgerEntry { book: cell.clone() }))
}
