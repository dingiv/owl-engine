//! **驻留域**：会话/块账房 + 宿主短账 + 草稿 ring 标签账。
//!
//! 这一户拥有 `Store` / `HostRuntime` / `DraftRuntime`；淘汰、checkpoint、
//! 宿主 swap 等以“账 + 宿主态”为主语的方法落在这里。设备事实（池句柄、
//! 图族）由调用方显式传入，避免驻留域反向依赖执行域。

use super::*;
use crate::draft_ring::DraftRuntime;
use crate::host_runtime::HostRuntime;
use crate::session::Store;

mod account;
mod checkpoint;
mod eviction;
mod index;
mod snapshot;
mod transfer;
mod turn_release;
mod verdict;

/// 驻留域（拥有会话/块账房与宿主短账）。
pub struct Memory {
    pub(crate) bank: Store,
    pub(crate) host: HostRuntime,
    pub(crate) draft: DraftRuntime,
}

impl Memory {
    pub(crate) fn new(bank: Store, draft: DraftRuntime) -> Self {
        Self {
            bank,
            host: HostRuntime::new(),
            draft,
        }
    }
}

impl Memory {
    pub(crate) fn session(&self, id: u64) -> Result<&owl_store::AgentSession> {
        self.bank.session(id)
    }

    pub(crate) fn session_opt(&self, id: u64) -> Option<&owl_store::AgentSession> {
        self.bank.session_opt(id)
    }

    pub(crate) fn state_locate(&self, key: owl_store::SnapKey) -> Option<owl_store::Tier> {
        self.bank.snap_locate(key)
    }

    pub(crate) fn slots_free(&self) -> usize {
        self.bank.slots_free()
    }

    pub(crate) fn world(&self) -> usize {
        self.bank.world()
    }
    pub(crate) fn rekey_snap(&mut self, old: owl_store::SnapKey, new: owl_store::SnapKey) -> bool {
        self.bank.rekey_snap(old, new)
    }

    pub(crate) fn match_prefix_tagged(
        &mut self,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
    ) -> owl_store::StoreResult<(owl_store::ChainHit, owl_store::RecallHit)> {
        self.bank.match_prefix_tagged(tokens, tags)
    }

    pub(crate) fn ensure_for_len(
        &mut self,
        sid: u64,
        grant: owl_store::ReservationId,
        target: usize,
    ) -> Result<usize> {
        self.bank.ensure_for_len(sid, grant, target)
    }

    pub(crate) fn snap_file_bytes(&self) -> usize {
        self.bank.snap_file_bytes()
    }

    /// 现场压力信号：engine 只提供设备侧 `driver_free` 与 boot reserve，
    /// 其余池/宿主/盘余量由 store 自己从账本读出。
    pub(crate) fn pressure_signals<D: owl_iface::contract::DeviceClient>(
        &self,
        device: &crate::running::DeviceSet<D>,
        boot: &crate::running::BootCtx,
    ) -> owl_store::StoreResult<owl_store::PressureSignals> {
        let mut driver_free = device.dev.graphs.dev_ctx_face().vram_snapshot().free;
        if let Some(p) = device.peer.as_ref() {
            driver_free = driver_free.min(p.graphs.dev_ctx_face().vram_snapshot().free);
        }
        let reserve_bytes = boot
            .cfg
            .knobs
            .vram_activation_reserve
            .saturating_sub(owl_shared::config::POOL_GRAPH_WARMUP_RESERVE_MB)
            << 20;
        self.bank.pressure_signals(driver_free, reserve_bytes)
    }
}

impl Memory {
    /// 显式关会话(客户端声明不再续;账本清票,块链归还账房)
    pub fn close_session(&mut self, id: u64) -> Result<()> {
        // 快照归属由 `Store::close` 同屋收口（会话 id 可复用，
        // 旧归属不能串到新会话）。
        self.bank.close(id)
    }
    /// 会话账观测(已入 KV 的 token 数;None = 会话不存在)
    pub fn session_len(&self, id: u64) -> Option<usize> {
        self.bank.session_opt(id).map(|s| s.tokens.len())
    }
    /// **会话 token 账**(诊断/门面:prompt + 已生成,逐 token;S4 ⑤-K3 的 G8
    /// 判据面 —— 与 `gpu_spec_identity_gate` 同一条 token 级硬判)。`None` = 无此会话。
    pub fn session_token_ids(&self, sid: u64) -> Option<Vec<u32>> {
        self.bank.session_opt(sid).map(|s| s.tokens.clone())
    }

    /// **store 报告面**(设计卷 §2.4 / §13.4 对账口):三层 + 两个账域 +
    /// 保留/弹性/可动面。服务面 `/debug` 与准入门读这里(单一真源)。
    pub fn store_report(&self) -> owl_store::StoreResult<owl_store::StoreReport> {
        self.bank.store_report()
    }
    /// **状态快照域淘汰序预览**(诊断面;与容量调度同一份判据)。
    pub fn snap_evict_preview(
        &self,
        limit: usize,
    ) -> owl_store::StoreResult<Vec<owl_store::SnapEvictPreview>> {
        self.bank.snap_evict_preview(limit)
    }
    /// **L1 会话资产只读投影**(2026-11-12 三层架构):每会话 KV 前缀长度 /
    /// 尾锚点快照 / 消息边界。`/debug/vram` 的 `sessions` 面;零副作用。
    pub fn session_assets(&self) -> Vec<crate::SessionAssets> {
        self.bank.session_assets()
    }
    /// **KV 块账房报告**(槽/缓存/宿主/搬运计数 + 可动面;§13.4 对账口)。
    pub fn kv_block_stats(&self) -> owl_store::KvBlockStats {
        self.bank.kv_block_stats()
    }
}
