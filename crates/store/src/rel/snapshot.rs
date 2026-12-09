//! 状态腿快照子结构（`SnapshotStore`）。
//!
//! 所有权：`StateStore` + 快照宿主 + 快照盘层 + 快照布局都在这里。
//! `Rel` 只做跨腿编排；快照内部账不再散落在 `Rel` 的 6 个字段上。

use crate::error::StoreResult;
use crate::host::{HostBlock, HostTier};
use crate::id::SnapKey;
use crate::leg::PoolLayout;
use crate::policy::EvictCandidate;
use crate::state::{SnapDurability, StateStats, StateStore};
use crate::tier::Tier;

/// 状态腿快照账房。
pub struct SnapshotStore {
    /// GDN 行/快照语义账。
    pub(crate) state: StateStore,
    /// 快照宿主物理层。
    pub(crate) host: HostTier<SnapKey>,
    /// 本 rank 快照布局。
    pub(crate) layout: Option<PoolLayout>,
    /// peer 快照布局（TP）。
    pub(crate) layout_peer: Option<PoolLayout>,
    /// 一条快照的全量字节（布局注册后定谳）。
    ///
    /// **两段（Layer Split）** = 两段各自切片之和（见
    /// `Rel::attach_snap_layout_staged`）；`(首段, 末段)` 存一份供诊断/对账，
    /// 单段档为 `None`。
    pub(crate) bytes: usize,
    /// 两段各自的单条字节（`Some` ⇒ 流水线档；`None` ⇒ 单段/TP）。
    pub(crate) stage_slot_bytes: Option<(usize, usize)>,
}

impl SnapshotStore {
    /// 装配（`Rel::open_world` 调用一次；盘层/布局随后 attach）。
    pub(crate) fn new(state: StateStore, host: HostTier<SnapKey>) -> Self {
        Self {
            state,
            host,
            layout: None,
            layout_peer: None,
            bytes: 0,
            stage_slot_bytes: None,
        }
    }

    /// 快照当前所在层（None = 不在账）。
    pub fn state_locate(&self, key: SnapKey) -> Option<Tier> {
        self.state.locate(key)
    }

    /// 状态腿统计。
    pub fn state_stats(&self) -> StateStats {
        self.state.stats()
    }

    /// 快照的会话归属与边界深度。
    pub fn snap_session_info(&self, key: SnapKey) -> Option<(u64, usize)> {
        self.state.snap_session(key)
    }

    /// 某会话的全部快照键。
    pub fn session_snap_keys(&self, session: u64) -> Vec<SnapKey> {
        self.state.session_snap_keys(session)
    }

    /// 状态腿淘汰候选。
    pub fn snap_evict_candidates(&self, protect: &[SnapKey]) -> Vec<EvictCandidate> {
        self.state.evict_candidates(protect)
    }

    /// 快照持久性档。
    pub fn snap_durability(&self, key: SnapKey) -> Option<SnapDurability> {
        self.state.snap_durability(key)
    }

    /// 指定层快照条数与字节。
    pub fn snaps_in_tier(&self, tier: Tier) -> (usize, usize) {
        self.state.snaps_in_tier(tier)
    }

    /// 生成段快照条数。
    pub fn snaps_transient(&self) -> usize {
        self.state.snaps_transient()
    }

    /// GDN 行 owner。
    pub fn row_owner(&self, row: usize) -> Option<crate::tier::Owner> {
        self.state.row_owner(row)
    }

    /// GDN 单行字节。
    pub fn row_bytes(&self) -> usize {
        self.state.row_bytes()
    }

    /// 登记快照层账。
    pub fn register_snap_account(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
    ) {
        self.state.register_snap(key, bytes, tier, durability);
    }

    /// 登记带会话归属/深度的快照。
    pub fn register_snap_owned(
        &mut self,
        key: SnapKey,
        bytes: usize,
        tier: Tier,
        durability: SnapDurability,
        session: u64,
        depth: usize,
    ) {
        self.state
            .register_snap_owned(key, bytes, tier, durability, session, depth);
    }

    /// 触达快照。
    pub fn touch_snap(&mut self, key: SnapKey) {
        self.state.touch(key);
    }

    /// 改快照层账。
    pub fn set_snap_tier(&mut self, key: SnapKey, tier: Tier) -> StoreResult<()> {
        self.state.set_tier(key, tier)
    }

    /// 快照出账。
    pub fn drop_snap_account(&mut self, key: SnapKey) -> StoreResult<usize> {
        self.state.drop_snap(key)
    }

    /// 归还 GDN 行（可挂一条快照）。
    pub fn return_state_row(&mut self, row: usize, snap: Option<SnapKey>) -> StoreResult<()> {
        self.state.return_row(row, snap)
    }

    /// 宿主层是否有该快照。
    pub fn snap_host_contains(&self, key: SnapKey) -> bool {
        self.host.get(key).is_some()
    }

    /// 从宿主层取走快照。
    pub fn snap_host_take(&mut self, key: SnapKey) -> StoreResult<HostBlock> {
        self.host.take(key)
    }

    /// 快照重键（设备只动账；宿主连内容；盘不由本方法做）。
    pub fn rekey_snap(&mut self, old: SnapKey, new: SnapKey) -> bool {
        if self.state.locate(new).is_some() || self.state.snap_is_shared(old) {
            return false;
        }
        let r = match self.state.locate(old) {
            Some(Tier::Gpu) => self.state.rekey_snap(old, new),
            Some(Tier::Host) => {
                if self.host.rekey(old, new).is_err() {
                    return false;
                }
                self.state.rekey_snap(old, new)
            }
            Some(Tier::Disk) | None => false,
        };
        owl_shared::log_debug!(
            "snap-trace",
            "rekey {old:?} → {new:?} tier={:?} ok={r}",
            self.state.locate(new).or_else(|| self.state.locate(old))
        );
        r
    }

    // 盘层快照重挂计划。
    // 盘层快照重挂落账。
    // 盘层快照定向丢弃计划。
    // 盘层快照定向丢弃落账。
    // 整体丢弃一条快照资产。
    // 快照新拍进入设备层的落账口。

    /// 快照准入（纯账）。
    pub fn admit_snap(
        &self,
        session: u64,
        key: SnapKey,
        durability: SnapDurability,
        policy: crate::state::SnapAdmitPolicy,
        protect: &[SnapKey],
    ) -> crate::state::SnapAdmit {
        self.state
            .admit_snap(session, key, durability, policy, protect)
    }

    /// 只重分类快照角色。
    pub fn reclassify_snap(&mut self, key: SnapKey, role: crate::state::SnapRole) -> bool {
        self.state.reclassify_snap(key, role)
    }

    /// **中断锚点升级**（Transient → Durable；G7 唯一入口）。
    pub fn promote_snap_durable(&mut self, key: SnapKey, role: crate::state::SnapRole) -> bool {
        self.state.promote_snap_durable(key, role)
    }

    /// 重分类并登记会话 holder（A1）。
    pub fn reclassify_snap_for_session(
        &mut self,
        session: u64,
        key: SnapKey,
        role: crate::state::SnapRole,
    ) -> bool {
        self.state.reclassify_snap_for_session(session, key, role)
    }

    /// 快照 holder 数（A1 安全门）。
    pub fn snap_holder_count(&self, key: SnapKey) -> Option<usize> {
        self.state.snap_holder_count(key)
    }

    /// 除指定 holder 外是否还有别的引用。
    pub fn snap_has_other_holders(&self, key: SnapKey, holder: crate::state::SnapHolder) -> bool {
        self.state.snap_has_other_holders(key, holder)
    }

    /// 会话关闭：释放快照归属。
    pub fn detach_session_snaps(&mut self, session: u64) -> usize {
        self.state.detach_session(session)
    }

    /// 状态腿宿主预算。
    pub fn snap_host_budget(&self) -> usize {
        self.host.budget_bytes()
    }

    /// 状态腿宿主驻留字节。
    pub fn snap_host_used(&self) -> usize {
        self.host.used_bytes()
    }

    /// 宿主大页提示失败数。
    pub fn snap_host_hint_failures(&self) -> usize {
        self.host.hint_failures()
    }

    /// 宿主累计逐出字节。
    pub fn snap_host_evicted_bytes(&self) -> u64 {
        self.host.evicted_bytes()
    }

    /// 宿主还能装几条快照。
    pub fn snap_host_free_slots(&self) -> StoreResult<usize> {
        self.host.free_slots()
    }

    /// 状态腿**空转缓冲字节**（已占预算、可立即复用；与 KV 腿
    /// `host_free_bytes` 对称，计划面算可用量时必须加回来）。
    pub fn snap_host_free_bytes(&self) -> usize {
        self.host.free_bytes()
    }
}
