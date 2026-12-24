//! **Engine 的驻留/账务执行方法**（原 `Memory` 结构层已拆除）。
//!
//! 字段已直接摊回 `Engine`：`store` / `draft` / `pending_out` /
//! `pending_unlinks` / `bt_owner`。本模块只保留跨域的账务/搬运方法实现，
//! 不再有第二层 `Memory` 包装对象。

use super::*;
use owl_iface::contract::DeviceClient;

mod account;
mod checkpoint;
mod eviction;
mod index;
mod snapshot;
mod transfer;
mod turn_release;
mod verdict;

impl<D: DeviceClient> Engine<D> {

    /// 登记一条在飞下沉（原 HostRuntime 单例约束；失败保留原状态）。
    pub(crate) fn set_pending_out(&mut self, pending: crate::mem::PendingOut) -> Result<()> {
        if self.pending_out.is_some() {
            return Err(ModelError::EngineInvariant {
                what: "在飞下沉:已有第二条命令，拒绝登记(SlotTable 单主)".into(),
            });
        }
        self.pending_out = Some(pending);
        Ok(())
    }
    /// 压力策略的唯一设备事实：驱动 free 与 boot reserve。
    /// 其余池/宿主/盘余量与信号对象由 store 自己构造，engine 不再感知
    /// `PressureSignals` 类型。
    pub(crate) fn pressure_driver_facts(&self) -> (u64, u64) {
        let mut driver_free = self.device.dev.graphs.dev_ctx_face().vram_snapshot().free;
        if let Some(p) = self.device.peer.as_ref() {
            driver_free = driver_free.min(p.graphs.dev_ctx_face().vram_snapshot().free);
        }
        let reserve_bytes = self
            .boot
            .cfg
            .knobs
            .vram_activation_reserve
            .saturating_sub(owl_shared::config::POOL_GRAPH_WARMUP_RESERVE_MB)
            << 20;
        (driver_free, reserve_bytes)
    }

    /// 会话生命周期入口：创建/取回资产账，并在 engine 运行态登记。
    pub(crate) fn get_or_create_session(&mut self, id: Option<u64>) -> Result<u64> {
        let sid = self.store.get_or_create(id)?;
        self.session_runtime.ensure(sid, id.is_none());
        Ok(sid)
    }

    /// 显式关会话（客户端声明不再续；账本清票，块链归还账房）。
    pub fn close_session(&mut self, id: u64) -> Result<()> {
        self.store.close(id)?;
        self.session_runtime.remove(id);
        Ok(())
    }

    /// 会话账观测（已入 KV 的 token 数；None = 会话不存在）。
    pub fn session_len(&self, id: u64) -> Option<usize> {
        self.store
            .session_view(id)
            .ok()
            .map(|_| self.session_runtime.tokens(id).len())
    }

    /// 会话 token 账（诊断/门面：prompt + 已生成，逐 token）。
    pub fn session_token_ids(&self, sid: u64) -> Option<Vec<u32>> {
        self.store
            .session_view(sid)
            .ok()
            .map(|_| self.session_runtime.tokens(sid).to_vec())
    }

    /// store 报告面（三层 + 两个账域 + 保留/弹性/可动面）。
    pub fn store_report(&self) -> owl_store::StoreResult<owl_store::StoreReport> {
        self.store.store_report()
    }

    /// L1 会话资产只读投影（`/debug/vram` 的 sessions 面；零副作用）。
    pub fn session_assets(&self) -> Vec<crate::SessionAssets> {
        self.store
            .session_assets()
            .into_iter()
            .map(|a| crate::SessionAssets {
                id: a.id,
                history_len: a.history_len,
                tail_snap: a.tail_snap,
                tail_at: a.tail_at,
                msg_snaps: a.msg_snaps,
                msg_snap_roles: a.msg_snap_roles,
                msg_snap_keys: a.msg_snap_keys,
                local_chain: self.session_runtime.local_chain(a.id),
                last_use: a.last_use,
            })
            .collect()
    }

    /// KV 块账房报告（槽/缓存/宿主/搬运计数 + 可动面）。
    pub fn kv_block_stats(&self) -> owl_store::protocol::KvBlockStats {
        self.store.kv_block_stats()
    }
}
