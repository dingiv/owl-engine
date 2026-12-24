//! pool 装配入口：`StoreCore::open` + `Store` 的装配/账本门面接口。

use crate::pool::*;

#[allow(dead_code)]
impl StoreCore {
    /// 装配(唯一入口:预算分解失败 = **拒绝启动**,A5.1)。
    ///
    /// `kv_cfg` = KV 块账房几何(含宿主层预算) —— 每 token KV 字节由它推
    /// (`block_bytes / block_tokens`),与 `inputs.kv_bytes_per_token`
    /// **交叉校验**(同一件事只有一个入口;矛盾 = 装配错,响亮拒)。
    pub fn open(
        inputs: StorageCapacity,
        gdn_slots: usize,
        kv_cfg: KvBlockConfig,
        ledger: crate::tier::SharedLedger,
    ) -> StoreResult<Self> {
        Self::open_world(inputs, gdn_slots, kv_cfg, ledger, 1)
    }

    /// **TP 档装配**(`world = 2`):KV 块账房与状态快照域的宿主槽都按 `world` 个平面开
    /// (`ram_pool_size` 语义不变 = **两 rank 合计**;单链字节 = `world ×` 单页)。
    ///
    /// 搬运面契约:engine 对每个 rank 各发一条 `swap`(片偏移用
    /// [`crate::pieces_on_plane`]),槽台在两条命令之间**原箱传递** ⇒ 一次
    /// 借台/一次落账(预算与账目仍是一条链一份)。
    pub(crate) fn open_world(
        inputs: StorageCapacity,
        gdn_slots: usize,
        kv_cfg: KvBlockConfig,
        ledger: crate::tier::SharedLedger,
        world: usize,
    ) -> StoreResult<Self> {
        if world == 0 {
            return Err(StoreError::Invariant(
                "StoreCore::open_world: world = 0".into(),
            ));
        }
        if kv_cfg.block_bytes == 0 || kv_cfg.block_tokens == 0 || kv_cfg.slots == 0 {
            return Err(StoreError::Budget(format!(
                "KV 块账房几何非法:slots={} block_tokens={} block_bytes={}",
                kv_cfg.slots, kv_cfg.block_tokens, kv_cfg.block_bytes
            )));
        }
        let per_token = kv_cfg.block_bytes / kv_cfg.block_tokens;
        if per_token != inputs.kv_bytes_per_token {
            return Err(StoreError::Budget(format!(
                "每 token KV 字节不一致:块账房几何算得 {per_token} ≠ 容量入参 {}(装配参数矛盾)",
                inputs.kv_bytes_per_token
            )));
        }
        if kv_cfg.block_tokens != inputs.page_tokens {
            return Err(StoreError::Budget(format!(
                "页宽不一致:块账房几何 block_tokens={} ≠ 容量入参 page_tokens={}\
                 (地板按页口径算、链增长也按页 —— 两把尺必须同一把)",
                kv_cfg.block_tokens, inputs.page_tokens
            )));
        }
        // host 预算只有一个总量(`inputs.host_bytes` = 整个 store 的中层预算),账房拿其中
        // 一段 ⇒ 账房那份不许超过总量(超了就是两套规范,不许静默对不上)。
        if kv_cfg.host_bytes > inputs.host_bytes {
            return Err(StoreError::Budget(format!(
                "KV 块账房 host 预算 {} > store host 总量 {}(中层分片不许超总账)",
                kv_cfg.host_bytes, inputs.host_bytes
            )));
        }
        // **账本预算交叉校验**：store 只校验存储层 host/disk 配额与账本一致；
        // 整卡预算分解与准入判据归 engine。
        {
            let want = crate::tier::TierBudget {
                host_bytes: inputs.host_bytes,
                disk_bytes: inputs.disk_bytes,
            };
            let got = crate::tier::book_lock(&ledger)?.tiers().budget();
            if got != want {
                return Err(StoreError::Budget(format!(
                    "账本预算与存储容量入参不符:账本 {got:?} ≠ 期望 {want:?}"
                )));
            }
        }
        let state = StateStore::new(gdn_slots, inputs.gdn_row_bytes);
        // **宿主 = 一层一个总池**（2026-11-18 用户裁决）：KV 与快照共享
        // `inputs.host_bytes`，不再从 `kv_cfg.host_bytes` 里预切状态快照域分片。
        // 两个账域各自保留驻留表/键空间，但物理预算记在同一本 `SharedTierBudget`。
        let host_budget = crate::tier::shared_budget::SharedTierBudget::new(inputs.host_bytes);
        Ok(Self {
            snap_plan: crate::gdn::plan::SnapPlanCfg::default(),
            kv_blocks: KvBlockStore::open_planes_shared(kv_cfg, world, host_budget.clone())?,
            external_index_bytes: 0,
            snapshot: SnapshotStore::new(state, HostTier::new_shared(1, host_budget)?),
            disk: DiskStore::new(),
            ledger,
            gate: AdmissionStore::new(),
            world,
        })
    }

    /// 宿主账房平面数(= TP world;1 = 单卡)。
    pub(crate) fn world(&self) -> usize {
        self.world
    }

    /// **外部选择层索引字节事实**：KVMem 索引归 engine；Store 只按实际总字节
    /// 更新 host/Index 容量账（幂等覆盖）。
    pub fn report_index_bytes(&mut self, bytes: usize) -> StoreResult<()> {
        let old = self.external_index_bytes;
        if old == bytes {
            return Ok(());
        }
        {
            let mut book = crate::tier::book_lock(&self.ledger)?;
            if old > 0 {
                book.tiers_mut().remove_owned(
                    crate::tier::Owner::Cache,
                    crate::Tier::Host,
                    crate::AssetKind::Index,
                    old,
                )?;
            }
            if bytes > 0 {
                book.tiers_mut().add_owned(
                    crate::tier::Owner::Cache,
                    crate::Tier::Host,
                    crate::AssetKind::Index,
                    bytes,
                )?;
            }
        }
        self.external_index_bytes = bytes;
        Ok(())
    }
}

impl Store {
    /// TP world（1 = 单卡；2 = 双 rank 镜像）。
    pub(crate) fn world(&self) -> usize {
        self.core.world()
    }

    /// 分页池是否启用（legacy 无块表 = false）。
    pub(crate) fn paged(&self) -> bool {
        self.paged
    }

    /// TP peer 平面布局（boot 一次）。
    pub fn attach_pool_peer(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.core.kv_blocks.attach_pool_peer(layout)
    }

    /// 驱逐策略 + 整枝塌缩（boot 一次；配置事实 → store 内建策略对象）。
    pub fn configure_eviction(
        &mut self,
        policy: owl_shared::config::EvictPolicyCfg,
        bulk_drop_when_tier_full: bool,
    ) {
        let kind = match policy {
            owl_shared::config::EvictPolicyCfg::Lru => crate::EvictPolicyKind::Lru,
            owl_shared::config::EvictPolicyCfg::Lrfu { lambda } => {
                crate::EvictPolicyKind::Lrfu(lambda as f64)
            }
        };
        self.core.gate.set_evict_policy(kind.build());
        self.core
            .gate
            .set_bulk_drop_when_tier_full(bulk_drop_when_tier_full);
    }

    /// 当前驱逐策略名（诊断/日志面）。
    pub fn eviction_policy_name(&self) -> &'static str {
        self.core.gate.evict_policy_name()
    }

    /// 状态快照域设备布局（boot 一次）。
    pub fn attach_snap_layout(&mut self, layout: crate::PoolLayout) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout(layout)
    }

    /// 状态快照域设备布局（Layer Split 两段）。
    pub fn attach_snap_layout_staged(
        &mut self,
        layout: crate::PoolLayout,
        peer_slot_bytes: usize,
    ) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout_staged(layout, peer_slot_bytes)
    }

    /// TP peer 快照布局（boot 一次）。
    pub fn attach_snap_layout_peer(
        &mut self,
        layout: crate::PoolLayout,
    ) -> crate::StoreResult<u64> {
        self.core.attach_snap_layout_peer(layout)
    }

    /// 快照两段字节（单段 = None）。
    pub fn snap_stage_bytes(&self) -> Option<(usize, usize)> {
        self.core.snapshot.stage_bytes()
    }

    /// 单条快照字节数。
    pub fn snap_bytes(&self) -> usize {
        self.core.snapshot.snap_bytes()
    }

    /// 状态快照域宿主层预算字节。
    pub fn snap_host_budget_bytes(&self) -> usize {
        self.core.snapshot.host.budget_bytes()
    }

    /// 快照密度/锚点规划配置（boot 一次）。
    pub(crate) fn set_snap_plan_cfg(&mut self, cfg: crate::SnapPlanCfg) {
        self.core.set_snap_plan_cfg(cfg);
    }

    /// 配置快照规划（公开入口：engine 只报 `[store.gdn]` 事实）。
    #[allow(clippy::too_many_arguments)]
    pub fn configure_snap_plan(
        &mut self,
        density_pages: usize,
        device_slots: usize,
        tail_keep: usize,
        session_cap: usize,
        session_device_cap: usize,
        pin_fork: bool,
    ) {
        self.set_snap_plan_cfg(crate::SnapPlanCfg {
            density_pages,
            device_slots,
            tail_keep,
            session_cap,
            session_device_cap,
            pin_fork,
        });
    }

    /// 接入磁盘层（返回两账域目录与容量）。
    pub fn attach_disk(
        &mut self,
        root: impl Into<std::path::PathBuf>,
    ) -> crate::StoreResult<crate::DiskAttach> {
        self.core.attach_disk(root)
    }

    /// boot 缩容计划（策略在 store；engine 只按名单删文件）。
    pub fn plan_boot_disk_trim(
        &self,
        indices: &[crate::ChainIndex],
        index_stamps: &[u64],
        kv: &[crate::DiskResident<crate::ChainHash>],
        snaps: &[crate::DiskResident<crate::SnapKey>],
    ) -> crate::StoreResult<crate::BootDiskTrimPlan> {
        self.core
            .plan_boot_disk_trim(indices, index_stamps, kv, snaps)
    }

    /// boot 回填盘上内容（KV + 快照）。
    pub fn adopt_disk_boot(
        &mut self,
        kv: Vec<(crate::ChainHash, std::path::PathBuf, usize)>,
        snap: Vec<(crate::SnapKey, std::path::PathBuf, usize)>,
    ) -> (crate::AdoptReport, crate::AdoptReport) {
        self.core.adopt_disk_boot(kv, snap)
    }

    /// 从盘上链索引重建内容树。
    pub fn adopt_disk_chains(
        &mut self,
        chains: &[crate::ChainIndex],
    ) -> crate::StoreResult<crate::AdoptChainsReport> {
        self.core.adopt_disk_chains(chains)
    }

    /// 快照层内容对账（Host 无内容 / Disk 无文件）。
    pub fn reconcile_snapshot_layers(
        &mut self,
        drop_unpaired: bool,
        active: &[crate::ActiveTurnAssetFacts<'_>],
    ) -> crate::StoreResult<(usize, usize)> {
        let live = self.live_turn_snap_keys(active);
        self.core
            .reconcile_snapshot_layers_protected(drop_unpaired, &live)
    }
}
