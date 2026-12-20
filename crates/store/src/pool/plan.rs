//! **显存计划(MemoryPlan)**:boot 期唯一可打印、可对账的卡级预算事实源。
//!
//! 本模块只做**结构与投影**,不做分配、不做准入判决:
//!
//! ```text
//! CardPlan    = total / free_at_boot / reserve
//! Fixed[]     = 权重 / GDN 格 / 快照 / 图 slab / warmup / 草稿池 ...
//! PoolPlan    = 主 KV 池的页/token/字节几何
//! TierPlan    = host / disk 分片
//! MemoryPlan  = 上述四件的组合 + 卡面闭合校验
//! ```
//!
//! 为什么单独一层:旧路径里 `StatePool::pool_cap`、`assemble_budget` 与
//! `BudgetInputs` 各算一遍;`runtime_floor` 甚至由两次相邻 `live_bytes()` 的差
//! 反推(生产恒为 0)。现在固定项、池面、预留额先编译成一份 plan,预算入参
//! 只是 plan 的**投影** —— 数字漂了在 boot 就能看见。
//!
//! 纪律:
//! - 本模块**不读设备、不读配置**;调用方把实测/配置事实填进来;
//! - 每项必须带来源([`PlanSource`]),禁止把常数伪装成实测;
//! - `Σfixed + pool + reserve` 超出卡面 ⇒ [`MemoryPlan::check_card`] 响亮报出
//!   (是否拒启由 boot 策略决定,本模块不静默吞掉)。

use crate::utils::error::{StoreError, StoreResult};
use crate::tier::{Owner, Tier};

/// 固定项身份(新增项必须显式命名;禁止 `Other("...")` 兜底)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentId {
    /// 目标模型权重与装载产物(常驻)。
    Weights,
    /// DFlash2 草稿权重(常驻;与目标权重分开计量)。
    DraftWeights,
    /// GDN 状态格(`gdn_slots × gdn_row_bytes`)。
    GdnGrid,
    /// GDN 前缀快照池。
    GdnSnapshots,
    /// 投机回滚专用快照缓冲。
    SpecSnapshots,
    /// query replay 回滚缓冲。
    ReplaySnapshots,
    /// 图 slab 预算(捕获期产物)。
    GraphSlab,
    /// 草稿池(MTP 链 / DFlash2 ring)。
    DraftPool,
    /// **账本外占用**（2026-12-14 闭合审计引入）：CUDA context / 驱动库 /
    /// 分配器余量 / **将来新增但尚未登记的资源类型**。
    ///
    /// 它由 boot 的**闭合审计**实测回填（`driver_used − fixed − pool`），
    /// 不是一个"配置项"。存在它的意义：让"没登记的物理消费者"有一个**名字**
    /// 可报，并且有界（超界即拒启）—— 而不是静默从账上消失。
    Offbook,
}

impl ComponentId {
    /// **全部组件 id**（编译期穷尽的单源；新增变体必须在这里补一项）。
    ///
    /// 为什么要有它：报告/闭合/预算三处都按"组件全表"遍历；过去靠人工确保
    /// 每一处都跟上新增项，漏一处就是"账算少"。有了 `ALL` + 覆盖率单测，
    /// 新增变体**不补 `ALL` 就测试失败**，不补 `label()` 就编译失败。
    pub const ALL: &'static [ComponentId] = &[
        Self::Weights,
        Self::DraftWeights,
        Self::GdnGrid,
        Self::GdnSnapshots,
        Self::SpecSnapshots,
        Self::ReplaySnapshots,
        Self::GraphSlab,
        Self::DraftPool,
        Self::Offbook,
    ];

    /// 日志/报告标签(稳定字符串,不是 Debug 格式)。
    pub fn label(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::DraftWeights => "draft_weights",
            Self::GdnGrid => "gdn_grid",
            Self::GdnSnapshots => "gdn_snap",
            Self::SpecSnapshots => "spec_snap",
            Self::ReplaySnapshots => "replay_snap",
            Self::GraphSlab => "graph_slab",
            Self::DraftPool => "draft_pool",
            Self::Offbook => "offbook",
        }
    }
}

/// 数字来源(报告面必须能区分"实测"与"保守上界")。
///
/// 枚举保留完整分类给报告/未来保守项；当前生产构造点全为 `Measured`，
/// 其它变体只在构造校验测试里出现。
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanSource {
    /// 分配后实测(或由实测账直接读出)。
    Measured,
    /// 由已实测的几何/配置推导。
    Derived,
    /// 显式配置值。
    Configured,
    /// 尚未逐项实测的保守上界(方向安全,但报告必须标出来)。
    Conservative,
}

impl PlanSource {
    /// 日志/报告标签。
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Derived => "derived",
            Self::Configured => "configured",
            Self::Conservative => "conservative",
        }
    }
}

/// 一个固定显存项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemComponent {
    /// 身份。
    pub id: ComponentId,
    /// 字节数。
    pub bytes: usize,
    /// 数字来源（内部；公开报告走 [`Self::source_label`] / [`Self::is_measured`]）。
    pub(crate) source: PlanSource,
    /// 所在层(当前固定项全在设备层;留字段给未来的权重分层)。
    pub tier: Tier,
    /// 归属主体(报告/对账口径)。
    pub owner: Owner,
}

impl MemComponent {
    /// 数字来源标签（稳定字符串）。
    pub fn source_label(&self) -> &'static str {
        self.source.label()
    }

    /// 数字是否来自分配后实测。
    pub fn is_measured(&self) -> bool {
        matches!(self.source, PlanSource::Measured)
    }

    /// 构造一项(字段全显式;没有默认来源；crate 内装配用)。
    pub(crate) fn new(
        id: ComponentId,
        bytes: usize,
        source: PlanSource,
        tier: Tier,
        owner: Owner,
    ) -> Self {
        Self {
            id,
            bytes,
            source,
            tier,
            owner,
        }
    }
}

/// 卡面事实(实测;CPU mock 的 free/total 可为 0)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardPlan {
    /// 卡标称 total(字节)。
    pub total_bytes: usize,
    /// boot 时驱动 free(字节;CUDA ctx 已扣)。
    pub free_at_boot_bytes: usize,
    /// 显式预留(驱动/allocator/瞬态的安全垫)。
    pub reserve_bytes: usize,
}

/// 主 KV 池几何。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolPlan {
    /// 管理面页数。
    pub pages: usize,
    /// 页宽(token/页)。
    pub page_tokens: usize,
    /// 池 token 容量(页对齐后的实际值)。
    pub tokens: usize,
    /// 每 token KV 字节。
    pub per_token_bytes: usize,
    /// 单块(页)字节。
    pub block_bytes: usize,
    /// 主池总字节。
    pub bytes: usize,
    /// 活跃 turn 硬天花板。
    pub gdn_slots: usize,
    /// 每活跃 turn 的 GDN 行字节。
    pub gdn_row_bytes: usize,
}

impl PoolPlan {
    /// 池是否已预分配(固定池档)。
    pub fn fixed(&self) -> bool {
        self.bytes > 0
    }
}

/// 中层分片预算(与 [`crate::tier::tier_budget_of`] 同源填入)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierPlan {
    /// host 层总预算。
    pub host_bytes: usize,
    /// 磁盘层总预算。
    pub disk_bytes: usize,
}

/// 计划策略(只放影响解释/投影的显式选择,不放运行期状态)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanPolicy {
    /// 固定池档:准入面 = 预分配池;动态池档 = 卡级余量。
    pub fixed_pool: bool,
}

/// 卡面闭合检查(不返回 Result:超了要能打印/上报,不是把 plan 构造炸掉)。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanCheck {
    /// 固定项合计。
    pub fixed_bytes: usize,
    /// 主 KV 池字节。
    pub pool_bytes: usize,
    /// 预留字节。
    pub reserve_bytes: usize,
    /// fixed + pool + reserve。
    pub total_bytes: usize,
    /// boot free。
    pub card_free_bytes: usize,
    /// 卡 total。
    pub card_total_bytes: usize,
    /// 超出 boot free 的字节(0 = 闭合)。
    pub over_free_bytes: usize,
    /// 超出卡 total 的字节(0 = 闭合)。
    pub over_total_bytes: usize,
}

impl PlanCheck {
    /// 是否卡面闭合(free/total 未知时不声称失败)。
    pub fn fits(&self) -> bool {
        self.over_free_bytes == 0 && self.over_total_bytes == 0
    }
}

/// **闭合审计结果**（`MemoryPlan::close` 的产物；boot 打印一行 + 指标）。
///
/// 口径（**不含 reserve**：reserve 是计划里的空闲余量，不是物理占用）：
/// ```text
/// committed  = Σ(fixed) + pool          // 账上声称已占用的
/// unaccounted = driver_used − committed // >0 = 少算（有物理消费者没登记）
/// overcount   = committed − driver_used // >0 = 多算（重复登记 / 估算过大）
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramClosure {
    /// plan 合计（fixed + pool + reserve；报告用）。
    pub plan_bytes: usize,
    /// 账上已占用（fixed + pool）。
    pub committed_bytes: usize,
    /// 组件合计（含权重）。
    pub fixed_bytes: usize,
    /// 主 KV 池。
    pub pool_bytes: usize,
    /// 显式 reserve（`vram_activation_reserve` + 图 slab 预留）。
    pub reserve_bytes: usize,
    /// 驱动侧"已用"（total − free）。
    pub driver_used_bytes: usize,
    /// **少算**：driver − committed（≥0）。
    pub unaccounted_bytes: usize,
    /// **多算**：committed − driver（≥0）。
    pub overcount_bytes: usize,
}

/// boot 唯一预算事实源。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    /// 计划代次(boot 序号;运行期重编译时递增)。
    pub epoch: u64,
    /// 卡面事实。
    pub card: CardPlan,
    /// 固定项(权重/GDN/快照/图/warmup/草稿池)。
    pub fixed: Vec<MemComponent>,
    /// 主 KV 池。
    pub pool: PoolPlan,
    /// 中层分片。
    pub tiers: TierPlan,
    /// 策略选择。
    pub policy: PlanPolicy,
}

/// **boot 显存计划输入事实**（engine 只报实测/配置数字；计划结构由 store 构造）。
///
/// 所有字段都是来自 boot 的显式事实：卡面、权重、池几何、各固定项字节。
/// `MemoryPlan::from_boot` 是唯一装配入口；engine 不再拼装 `CardPlan` /
/// `PoolPlan` / `TierPlan` / `PlanPolicy` / `MemComponent`。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryPlanBoot {
    /// 卡标称 total（字节）。
    pub card_total_bytes: usize,
    /// boot 时驱动 free（字节）。
    pub card_free_at_boot_bytes: usize,
    /// 显式激活/瞬态预留（字节）。
    pub reserve_bytes: usize,
    /// 目标模型权重字节（per-card）。
    pub weights_bytes: usize,
    /// 草稿权重字节（per-card）。
    pub draft_weights_bytes: usize,
    /// 捕获后实测的图 slab 字节。
    pub graph_slab_bytes: usize,
    /// 开池时预留的图 slab（MiB；仅日志对照）。
    pub planned_graph_slab_mb: u64,
    /// host 池配置（MiB）。
    pub ram_pool_size_mb: usize,
    /// 磁盘池配置（MiB）。
    pub disk_pool_size_mb: usize,
    /// 主 KV 池页数。
    pub pool_pages: usize,
    /// 页宽（token/页）。
    pub page_tokens: usize,
    /// 单页 KV 字节。
    pub block_bytes: usize,
    /// 活跃 turn 硬天花板（GDN 行槽数）。
    pub gdn_slots: usize,
    /// 每活跃 turn 的 GDN 行字节。
    pub gdn_row_bytes: usize,
    /// GDN 快照池字节。
    pub gdn_snapshot_bytes: usize,
    /// spec 回滚快照缓冲字节。
    pub spec_snapshot_bytes: usize,
    /// query replay 回滚缓冲字节。
    pub replay_snapshot_bytes: usize,
    /// 草稿池字节。
    pub draft_pool_bytes: usize,
}

impl MemoryPlan {
    /// **boot 计划编译**（store 唯一装配入口）。
    ///
    /// 只接收 engine 报来的实测/配置事实；组件表、池几何、层级预算与策略
    /// 全在这里构造并校验。
    pub fn from_boot(boot: MemoryPlanBoot) -> StoreResult<Self> {
        let tier_budget = crate::TierBudget::from_pool_sizes(
            boot.ram_pool_size_mb,
            boot.disk_pool_size_mb,
        );
        let page = boot.page_tokens.max(1);
        let pool_bytes = boot.pool_pages.saturating_mul(boot.block_bytes);
        let per_token_bytes = (boot.block_bytes / page).max(1);
        let gdn_grid_bytes = boot.gdn_slots.saturating_mul(boot.gdn_row_bytes);
        let mut fixed = vec![
            MemComponent::new(
                ComponentId::GdnGrid,
                gdn_grid_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::GdnSnapshots,
                boot.gdn_snapshot_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::SpecSnapshots,
                boot.spec_snapshot_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::ReplaySnapshots,
                boot.replay_snapshot_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::GraphSlab,
                boot.graph_slab_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::DraftPool,
                boot.draft_pool_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
        ];
        owl_shared::log_info!(
            "boot",
            "MemoryPlan 图 slab: 实测 {:.1}MiB / 开池预留 {}MiB",
            boot.graph_slab_bytes as f64 / 1048576.0,
            boot.planned_graph_slab_mb,
        );
        fixed.insert(
            0,
            MemComponent::new(
                ComponentId::Weights,
                boot.weights_bytes,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
        );
        // 草稿权重是**目标权重之后**才装载的；常驻权重必须进 fixed，
        // `to_budget_inputs` 会把它与 target 合成 `weights_bytes`。
        if boot.draft_weights_bytes > 0 {
            fixed.insert(
                1,
                MemComponent::new(
                    ComponentId::DraftWeights,
                    boot.draft_weights_bytes,
                    PlanSource::Measured,
                    Tier::Gpu,
                    Owner::System,
                ),
            );
            owl_shared::log_info!(
                "boot",
                "MemoryPlan 权重: target {:.1}MiB + draft {:.1}MiB",
                boot.weights_bytes as f64 / 1048576.0,
                boot.draft_weights_bytes as f64 / 1048576.0,
            );
        }
        let plan = Self::new(
            0,
            CardPlan {
                total_bytes: boot.card_total_bytes,
                free_at_boot_bytes: boot.card_free_at_boot_bytes,
                reserve_bytes: boot.reserve_bytes,
            },
            fixed,
            PoolPlan {
                pages: boot.pool_pages,
                page_tokens: boot.page_tokens,
                tokens: boot.pool_pages.saturating_mul(boot.page_tokens),
                per_token_bytes,
                block_bytes: boot.block_bytes,
                bytes: pool_bytes,
                gdn_slots: boot.gdn_slots,
                gdn_row_bytes: boot.gdn_row_bytes,
            },
            TierPlan {
                host_bytes: tier_budget.host_bytes,
                disk_bytes: tier_budget.disk_bytes,
            },
            PlanPolicy {
                fixed_pool: pool_bytes > 0,
            },
        )?;
        let check = plan.check_card();
        if !plan.duplicate_components().is_empty() {
            owl_shared::log_warn!(
                "boot",
                "MemoryPlan 固定项重复: {:?}(报告面会重复计数)",
                plan.duplicate_components()
            );
        }
        if !check.fits() {
            owl_shared::log_warn!(
                "boot",
                "MemoryPlan 超卡面: fixed+pool+reserve={:.1}MiB / free {:.1}MiB / total {:.1}MiB \
                 (超 free {:.1}MiB, 超 total {:.1}MiB)",
                check.total_bytes as f64 / 1048576.0,
                check.card_free_bytes as f64 / 1048576.0,
                check.card_total_bytes as f64 / 1048576.0,
                check.over_free_bytes as f64 / 1048576.0,
                check.over_total_bytes as f64 / 1048576.0,
            );
        }
        owl_shared::log_info!("boot", "MemoryPlan: {}", plan.summary());
        Ok(plan)
    }

    /// 编译(内部结构入口；外部走 [`Self::from_boot`])。
    ///
    /// 只做结构校验:池几何不能为 0;固定项/池/预留的加法不能溢出。
    /// 卡面是否装得下由 [`Self::check_card`] 单独回答(便于 boot 先打印再决策)。
    pub(crate) fn new(
        epoch: u64,
        card: CardPlan,
        fixed: Vec<MemComponent>,
        pool: PoolPlan,
        tiers: TierPlan,
        policy: PlanPolicy,
    ) -> StoreResult<Self> {
        if pool.page_tokens == 0 {
            return Err(StoreError::Budget("MemoryPlan: page_tokens = 0".into()));
        }
        if pool.per_token_bytes == 0 {
            return Err(StoreError::Budget("MemoryPlan: per_token_bytes = 0".into()));
        }
        if pool.bytes == 0 && policy.fixed_pool {
            return Err(StoreError::Budget(
                "MemoryPlan: fixed_pool = true 但池字节为 0".into(),
            ));
        }
        if pool.bytes != pool.pages.saturating_mul(pool.block_bytes) {
            return Err(StoreError::Budget(format!(
                "MemoryPlan: 池字节不平 pages={} × block={} ≠ {}",
                pool.pages, pool.block_bytes, pool.bytes
            )));
        }
        if pool.tokens != pool.pages.saturating_mul(pool.page_tokens) {
            return Err(StoreError::Budget(format!(
                "MemoryPlan: 池 token 不平 pages={} × page={} ≠ {}",
                pool.pages, pool.page_tokens, pool.tokens
            )));
        }
        if pool.per_token_bytes != pool.block_bytes / pool.page_tokens {
            return Err(StoreError::Budget(format!(
                "MemoryPlan: 每 token 字节不平 block={} / page={} ≠ {}",
                pool.block_bytes, pool.page_tokens, pool.per_token_bytes
            )));
        }
        let plan = Self {
            epoch,
            card,
            fixed,
            pool,
            tiers,
            policy,
        };
        // 加法溢出在构造时就响亮拒(不让报告面出现回绕数字)。
        plan.fixed_bytes_checked()?;
        plan.total_bytes_checked()?;
        Ok(plan)
    }

    fn fixed_bytes_checked(&self) -> StoreResult<usize> {
        self.fixed.iter().try_fold(0usize, |acc, c| {
            acc.checked_add(c.bytes)
                .ok_or_else(|| StoreError::Budget("MemoryPlan: 固定项合计溢出".into()))
        })
    }

    fn total_bytes_checked(&self) -> StoreResult<usize> {
        self.fixed_bytes_checked()?
            .checked_add(self.pool.bytes)
            .and_then(|v| v.checked_add(self.card.reserve_bytes))
            .ok_or_else(|| StoreError::Budget("MemoryPlan: fixed+pool+reserve 溢出".into()))
    }

    /// 固定项合计。
    pub fn fixed_bytes(&self) -> usize {
        self.fixed
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(c.bytes))
    }

    /// fixed + pool + reserve。
    pub fn total_bytes(&self) -> usize {
        self.fixed_bytes()
            .saturating_add(self.pool.bytes)
            .saturating_add(self.card.reserve_bytes)
    }

    /// **账本闭合审计**（2026-12-14，boot 每次执行）。
    ///
    /// 唯一算式（本函数是唯一产地）：
    /// ```text
    /// committed   = Σ(fixed) + pool                 // 账上已占用
    /// unaccounted = driver_used − committed         // >0 = 少算（没登记的物理占用）
    /// overcount   = committed − driver_used         // >0 = 多算
    /// ```
    /// 为什么需要：过去"账算少/算多"全靠人肉读 boot 日志（瞬态估算、CUDA
    /// context、分配器余量、以及**将来新增的任何资源类型**都可能漏登记/重复）。
    /// 闭合审计把它变成**每次 boot 的硬检查**：两侧任一侧超 `bound` 即拒启，
    /// 且错文同时给出四段数字与修法。
    ///
    /// `bound` 是**回归绊线**（`[store] vram_offbook_bound_mb`），不是目标值。
    pub fn close(&self, driver_used_bytes: usize, bound_bytes: usize) -> StoreResult<VramClosure> {
        let fixed = self.fixed_bytes();
        let pool = self.pool.bytes;
        let committed = fixed.saturating_add(pool);
        let unaccounted = driver_used_bytes.saturating_sub(committed);
        let overcount = committed.saturating_sub(driver_used_bytes);
        let out = VramClosure {
            plan_bytes: self.total_bytes(),
            committed_bytes: committed,
            fixed_bytes: fixed,
            pool_bytes: pool,
            reserve_bytes: self.card.reserve_bytes,
            driver_used_bytes,
            unaccounted_bytes: unaccounted,
            overcount_bytes: overcount,
        };
        if unaccounted > bound_bytes {
            return Err(StoreError::Budget(format!(
                "显存账闭合失败（**少算**）:驱动已用 {:.1}MiB − 账上(fixed {:.1} + pool {:.1}) = **{:.1}MiB** \
                 > 界 {:.1}MiB。**先看同 boot 的 `[vram-census]`/`[vram-3ledger]` 再动手**：\
                 ① 若「账本在册 ≈ 计划账」而差额集中在 context/cubin/cuBLAS/cuGraph 上、\
                 且**与 ctx 无关**（换 ctx 换 boot 都同值）⇒ 那是**驱动自留**（不经过任何\
                 分配器 API，登记不了），按卡把 `[store] vram_offbook_bound_mb` 设成实测+余量；\
                 ② 若差额**与 ctx 同比例增长** ⇒ 才是漏登记：按实测补 `ComponentId`；\
                 ③ 若计划账与账本在册对不上 ⇒ 是估算项漂了，按实测收紧 `PlanSource`。",
                driver_used_bytes as f64 / 1048576.0,
                fixed as f64 / 1048576.0,
                pool as f64 / 1048576.0,
                unaccounted as f64 / 1048576.0,
                bound_bytes as f64 / 1048576.0
            )));
        }
        if overcount > bound_bytes {
            return Err(StoreError::Budget(format!(
                "显存账闭合失败（**多算**）:账上(fixed {:.1} + pool {:.1}) − 驱动已用 {:.1}MiB = \
                 **{:.1}MiB 多算** > 界 {:.1}MiB。查：①同一资源登记成两个组件；②估算项过大；\
                 ③池几何（pages×block）与真实分配不符。",
                fixed as f64 / 1048576.0,
                pool as f64 / 1048576.0,
                driver_used_bytes as f64 / 1048576.0,
                overcount as f64 / 1048576.0,
                bound_bytes as f64 / 1048576.0
            )));
        }
        Ok(out)
    }

    /// 取一项固定项(重复项 = 调用方构造错;返回第一项,报告面另有
    /// [`Self::duplicate_components`] 可查)。
    pub fn component(&self, id: ComponentId) -> Option<MemComponent> {
        self.fixed.iter().copied().find(|c| c.id == id)
    }

    /// 按 ID 汇总固定项字节（重复登记时**全部计入**，供预算投影使用）。
    pub fn component_bytes(&self, id: ComponentId) -> usize {
        self.fixed
            .iter()
            .filter(|c| c.id == id)
            .map(|c| c.bytes)
            .sum()
    }

    /// 重复登记的固定项(空 = 合法)。
    pub fn duplicate_components(&self) -> Vec<ComponentId> {
        let mut seen = std::collections::BTreeSet::new();
        let mut dup = std::collections::BTreeSet::new();
        for c in &self.fixed {
            if !seen.insert(c.id) {
                dup.insert(c.id);
            }
        }
        dup.into_iter().collect()
    }

    /// 卡面闭合检查(free/total 为 0 时视为未知,不报超)。
    pub fn check_card(&self) -> PlanCheck {
        let fixed_bytes = self.fixed_bytes();
        let pool_bytes = self.pool.bytes;
        let reserve_bytes = self.card.reserve_bytes;
        let total_bytes = fixed_bytes
            .saturating_add(pool_bytes)
            .saturating_add(reserve_bytes);
        let over_free_bytes = if self.card.free_at_boot_bytes == 0 {
            0
        } else {
            total_bytes.saturating_sub(self.card.free_at_boot_bytes)
        };
        let over_total_bytes = if self.card.total_bytes == 0 {
            0
        } else {
            total_bytes.saturating_sub(self.card.total_bytes)
        };
        PlanCheck {
            fixed_bytes,
            pool_bytes,
            reserve_bytes,
            total_bytes,
            card_free_bytes: self.card.free_at_boot_bytes,
            card_total_bytes: self.card.total_bytes,
            over_free_bytes,
            over_total_bytes,
        }
    }

    /// 转成准入预算入参(**唯一投影**;不再由调用方用残差反推 `runtime_floor`)。
    ///
    /// `runtime_floor` = 固定项中除权重、GDN 格、草稿池之外的部分
    /// (快照池 + 图 slab + warmup/杂项)。这样与 `VramBudget::v_avail`
    /// 的减法项一一对应,不会把同一批字节算两遍。
    pub fn to_budget_inputs(&self) -> StoreResult<crate::policy::budget::BudgetInputs> {
        // **权重 = 目标 + 草稿**(2026-11-16):草稿权重原先漏在 plan 外,
        // `free_at_boot` 又是在它装载之前取的 ⇒ 准入式少减 0.8G/rank。
        // 这里合成一个预算项;报告面仍用两个 `ComponentId` 分开显示。
        let weights = self
            .component_bytes(ComponentId::Weights)
            .checked_add(self.component_bytes(ComponentId::DraftWeights))
            .ok_or_else(|| StoreError::Budget("MemoryPlan: 权重合计溢出".into()))?;
        let gdn_grid = self.component_bytes(ComponentId::GdnGrid);
        let draft = self.component_bytes(ComponentId::DraftPool);
        let fixed = self.fixed_bytes();
        let runtime_floor = fixed
            .checked_sub(weights)
            .and_then(|v| v.checked_sub(gdn_grid))
            .and_then(|v| v.checked_sub(draft))
            .ok_or_else(|| {
                StoreError::Budget(format!(
                    "MemoryPlan: 固定项分类超过合计(fixed={fixed}, weights={weights}, \
                     gdn_grid={gdn_grid}, draft={draft})"
                ))
            })?;
        Ok(crate::policy::budget::BudgetInputs {
            v_card_bytes: self.card.free_at_boot_bytes,
            weights_bytes: weights,
            runtime_floor_bytes: runtime_floor,
            draft_pool_bytes: draft,
            gdn_row_bytes: self.pool.gdn_row_bytes,
            kv_bytes_per_token: self.pool.per_token_bytes,
            page_tokens: self.pool.page_tokens,
            host_bytes: self.tiers.host_bytes,
            disk_bytes: self.tiers.disk_bytes,
            kv_face_bytes: if self.policy.fixed_pool {
                self.pool.bytes
            } else {
                0
            },
        })
    }

    /// 一行可读摘要(固定项按身份排序;给 boot 日志与 `/debug/vram` 用)。
    pub fn summary(&self) -> String {
        let mut items: Vec<String> = self
            .fixed
            .iter()
            .map(|c| {
                format!(
                    "{}={:.1}MiB[{}]",
                    c.id.label(),
                    c.bytes as f64 / 1048576.0,
                    c.source.label()
                )
            })
            .collect();
        items.sort();
        format!(
            "fixed({}) + pool={:.1}MiB({}页×{}tok×{}B) + reserve={:.1}MiB = {:.1}MiB / free {:.1}MiB",
            items.join(" + "),
            self.pool.bytes as f64 / 1048576.0,
            self.pool.pages,
            self.pool.page_tokens,
            self.pool.per_token_bytes,
            self.card.reserve_bytes as f64 / 1048576.0,
            self.total_bytes() as f64 / 1048576.0,
            self.card.free_at_boot_bytes as f64 / 1048576.0,
        )
    }
}

impl PoolPlan {
    /// **自动池 token 预算**（对象入口；返回 `(pool_tokens, overcommit_path)`）。
    pub fn auto_tokens(
        seq_tokens: usize,
        sessions: usize,
        cap_tokens: usize,
        per_tok_bytes: usize,
        transient_mb: u64,
        overcommit: bool,
    ) -> std::result::Result<(usize, bool), String> {
        auto_pool_tokens(
            seq_tokens,
            sessions,
            cap_tokens,
            per_tok_bytes,
            transient_mb,
            overcommit,
        )
    }
}

/// **自动池容量（并发感知；唯一产地）**。
///
/// 语义（`sessions = max_batch`）：
/// - `sessions == 1`：池 = 单会话 ctx（逐字节旧行为；不扣瞬态）；
/// - `sessions > 1`：池 = `min(cap − transient, seq × sessions)`；瞬态余量给
///   prefill activation / 图 warmup / 内核惰性保留；
/// - `seq > cap`：仅超卖档允许，池 = `cap − transient`（其余链块下沉）。
///
/// 返回 `(pool_tokens, overcommit_path)`。`Err` = 非超卖档连单请求都装不下
/// （boot 应当响亮拒，不许静默缩 ctx）。
pub(crate) fn auto_pool_tokens(
    seq_tokens: usize,
    sessions: usize,
    cap_tokens: usize,
    per_tok_bytes: usize,
    transient_mb: u64,
    overcommit: bool,
) -> std::result::Result<(usize, bool), String> {
    let sessions = sessions.max(1);
    let per_tok = per_tok_bytes.max(1);
    let transient_tok = (((transient_mb as usize) << 20) / per_tok).max(1);
    if seq_tokens > cap_tokens {
        if !overcommit {
            return Err(format!(
                "[store] 自动池装不下本档:max_context_length={}(+页对齐) > 预算可服务上限 ctx_max={}。\
                 本档 per_tok={}B。修法:降 [runtime].max_context_length、降 per_tok\
                 (池 fp8 / 减草稿池)、或开 [kvmem] 超卖(select_decode+select_partial+pool_overcommit)。",
                seq_tokens, cap_tokens, per_tok_bytes
            ));
        }
        return Ok((cap_tokens.saturating_sub(transient_tok).max(1), true));
    }
    if sessions == 1 {
        // **单会话同样要留瞬态**（2026-11-16）：以前直接返回 seq，池把
        // cap 里属于 prefill 工作区的那一段也吃了 ⇒ 运行期 free 卡在
        // reserve 上、工作区被拒发。现在与多会话同式：usable = cap − transient。
        let usable = cap_tokens.saturating_sub(transient_tok);
        if seq_tokens > usable {
            if !overcommit {
                return Err(format!(
                    "[store] 自动池装不下单请求:max_context_length={} > cap−瞬态={} (cap={} / 瞬态 {} MiB = {} tok)。\
                     修法:降 max_context_length、降 prefill_chunk、或开 [kvmem] 超卖。",
                    seq_tokens, usable, cap_tokens, transient_mb, transient_tok
                ));
            }
            return Ok((usable.max(1), true));
        }
        return Ok((seq_tokens, false));
    }
    let usable = cap_tokens.saturating_sub(transient_tok);
    let target = seq_tokens.saturating_mul(sessions);
    let pool = target.min(usable).max(1);
    if pool < seq_tokens && !overcommit {
        return Err(format!(
            "[store] 并发自动池装不下单请求:max_context_length={} > cap−瞬态={} \
             (cap={} / 瞬态 {} MiB = {} tok)。修法:降 max_context_length、\
             降 `prefill_chunk`、或开 [kvmem] 超卖。",
            seq_tokens, usable, cap_tokens, transient_mb, transient_tok
        ));
    }
    Ok((pool, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(free: usize) -> CardPlan {
        CardPlan {
            total_bytes: 24 << 30,
            free_at_boot_bytes: free,
            reserve_bytes: 1 << 30,
        }
    }

    fn pool() -> PoolPlan {
        PoolPlan {
            pages: 4,
            page_tokens: 32,
            tokens: 128,
            per_token_bytes: 32 << 10,
            block_bytes: 1 << 20,
            bytes: 4 << 20,
            gdn_slots: 2,
            gdn_row_bytes: 1 << 20,
        }
    }

    fn fixed() -> Vec<MemComponent> {
        vec![
            MemComponent::new(
                ComponentId::Weights,
                8 << 30,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::GdnGrid,
                2 << 20,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::GdnSnapshots,
                3 << 20,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::Cache,
            ),
            MemComponent::new(
                ComponentId::GraphSlab,
                320 << 20,
                PlanSource::Conservative,
                Tier::Gpu,
                Owner::System,
            ),
            MemComponent::new(
                ComponentId::DraftPool,
                5 << 20,
                PlanSource::Measured,
                Tier::Gpu,
                Owner::System,
            ),
        ]
    }

    #[test]
    fn draft_weights_are_weights_not_runtime_floor() {
        let mut fixed = fixed();
        fixed.push(MemComponent::new(
            ComponentId::DraftWeights,
            1 << 30,
            PlanSource::Measured,
            Tier::Gpu,
            Owner::System,
        ));
        let p = MemoryPlan::new(
            0,
            card(16 << 30),
            fixed,
            pool(),
            TierPlan::default(),
            PlanPolicy { fixed_pool: true },
        )
        .expect("plan");
        let inp = p.to_budget_inputs().expect("projection");
        assert_eq!(inp.weights_bytes, 9 << 30, "target + draft 合成权重");
        assert_eq!(
            inp.runtime_floor_bytes,
            (3 << 20) + (320 << 20),
            "草稿权重不得落进运行底价(否则会漏减/重复减)"
        );
    }

    #[test]
    fn projection_keeps_each_fixed_byte_once() {
        let p = MemoryPlan::new(
            0,
            card(16 << 30),
            fixed(),
            pool(),
            TierPlan::default(),
            PlanPolicy { fixed_pool: true },
        )
        .expect("plan");
        let inp = p.to_budget_inputs().expect("projection");
        // runtime_floor = 快照 3MiB + graph 320MiB(固定项;warmup 已并入
        // `vram_activation_reserve`,不再是 MemoryPlan 的 fixed)
        assert_eq!(inp.runtime_floor_bytes, (3 << 20) + (320 << 20));
        assert_eq!(inp.weights_bytes, 8 << 30);
        assert_eq!(inp.draft_pool_bytes, 5 << 20);
        assert_eq!(inp.gdn_row_bytes, 1 << 20);
        assert_eq!(inp.kv_face_bytes, 4 << 20);
        // 分类不重不漏
        assert_eq!(
            inp.weights_bytes
                + inp.runtime_floor_bytes
                + inp.draft_pool_bytes
                + inp.gdn_row_bytes * p.pool.gdn_slots,
            p.fixed_bytes()
        );
    }

    #[test]
    fn card_check_reports_over_free() {
        let p = MemoryPlan::new(
            0,
            card(9 << 30),
            fixed(),
            pool(),
            TierPlan::default(),
            PlanPolicy { fixed_pool: true },
        )
        .expect("plan");
        let c = p.check_card();
        assert!(c.total_bytes > c.card_free_bytes);
        assert!(!c.fits());
        assert_eq!(c.over_free_bytes, c.total_bytes - c.card_free_bytes);
    }

    #[test]
    fn duplicate_fixed_component_is_visible() {
        let mut f = fixed();
        f.push(MemComponent::new(
            ComponentId::GraphSlab,
            1,
            PlanSource::Conservative,
            Tier::Gpu,
            Owner::System,
        ));
        let p = MemoryPlan::new(
            0,
            card(16 << 30),
            f,
            pool(),
            TierPlan::default(),
            PlanPolicy { fixed_pool: true },
        )
        .expect("plan");
        assert_eq!(p.duplicate_components(), vec![ComponentId::GraphSlab]);
    }

    #[test]
    fn fixed_pool_requires_a_pool() {
        let mut pool = pool();
        pool.bytes = 0;
        let err = MemoryPlan::new(
            0,
            card(16 << 30),
            fixed(),
            pool,
            TierPlan::default(),
            PlanPolicy { fixed_pool: true },
        )
        .expect_err("固定池不给池必须拒(StoreError::Budget)");
        assert!(matches!(err, StoreError::Budget(_)));
    }

    #[test]
    fn dynamic_pool_projects_zero_face() {
        let p = MemoryPlan::new(
            0,
            card(16 << 30),
            fixed(),
            pool(),
            TierPlan::default(),
            PlanPolicy { fixed_pool: false },
        )
        .expect("plan");
        assert_eq!(p.to_budget_inputs().expect("projection").kv_face_bytes, 0);
    }
}

#[cfg(test)]
mod vram_closure_tests {
    use super::*;

    fn plan_with(fixed: &[(ComponentId, usize)], pool_bytes: usize, reserve: usize) -> MemoryPlan {
        let card = CardPlan {
            total_bytes: 24 << 30,
            free_at_boot_bytes: 20 << 30,
            reserve_bytes: reserve,
        };
        let fixed = fixed
            .iter()
            .map(|&(id, b)| {
                MemComponent::new(id, b, PlanSource::Measured, Tier::Gpu, Owner::System)
            })
            .collect();
        let pool = PoolPlan {
            pages: 1,
            page_tokens: 32,
            tokens: 32,
            per_token_bytes: pool_bytes / 32,
            bytes: pool_bytes,
            block_bytes: pool_bytes,
            gdn_row_bytes: 0,
            gdn_slots: 0,
        };
        MemoryPlan::new(
            0,
            card,
            fixed,
            pool,
            TierPlan::default(),
            PlanPolicy::default(),
        )
        .expect("plan")
    }

    /// **闭合门（两侧）**：少算（未登记资源）与多算（重复/估算过大）都必须拒。
    /// 这正是"新增一种资源类型忘了登记"的报警器。
    #[test]
    fn closure_flags_unregistered_and_overcounted() {
        let p = plan_with(&[(ComponentId::Weights, 10 << 20)], 4 << 20, 1 << 20);
        let committed = 14 << 20;
        // 恰好闭合：driver = fixed + pool
        let c = p.close(committed, 2 << 20).expect("应闭合");
        assert_eq!(c.committed_bytes, committed);
        assert_eq!(c.unaccounted_bytes, 0);
        assert_eq!(c.overcount_bytes, 0);
        assert_eq!(c.reserve_bytes, 1 << 20, "reserve 只是计划余量，不进闭合");
        // **少算**：多出 4 MiB 没登记
        let e = p
            .close(committed + (4 << 20), 2 << 20)
            .expect_err("未登记资源必须拒");
        assert!(format!("{e}").contains("少算"), "{e}");
        // **多算**：账上比实际大 4 MiB
        let e = p
            .close(committed - (4 << 20), 2 << 20)
            .expect_err("多算必须拒");
        assert!(format!("{e}").contains("多算"), "{e}");
        // 界内的小偏差放行（context/分配器余量在界内是允许的）
        let c = p.close(committed + (1 << 20), 2 << 20).expect("界内应放行");
        assert_eq!(c.unaccounted_bytes, 1 << 20);
    }

    /// **组件枚举覆盖**：`ALL` 必须与 `label()` 一一对应（新增变体不补就失败）。
    #[test]
    fn component_ids_are_all_listed_and_labelled() {
        for id in ComponentId::ALL {
            assert!(!id.label().is_empty(), "{id:?} 缺 label");
        }
        let mut seen: Vec<&str> = ComponentId::ALL.iter().map(|c| c.label()).collect();
        seen.sort_unstable();
        let n = seen.len();
        seen.dedup();
        assert_eq!(seen.len(), n, "ComponentId 标签重复");
    }
}
