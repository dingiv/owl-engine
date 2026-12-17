//! Engine 的 eviction 功能子模块（2026-11-30 自 running.rs 按功能拆分）。
//!
//! 方法仍以 `Engine` 的 impl 形式存在；状态归属见 `running/mod.rs`
//! 与 `spec/draft_ring.rs`、`mem/host_runtime.rs`。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **压力缓解口**（actor 在 `PoolExhausted` 后调）。
    ///
    /// 次序：**先还缓存**（GPU 默认池 trim —— 真还驱动），
    /// **先腾宿主**（`Maintain::HostPressure`：只出 Disk 票），
    /// **再做池内收缩**（`Maintain::Pressure`：KV 槽 + 状态腿目标）。
    /// 返回 `(GPU 池缓存回收字节, 目标腾出 KV 槽数, 目标腾出 KV 宿主块数, 目标腾出快照数)`；失败响亮上抛
    /// （调用方只记日志继续）。
    ///
    /// 为什么不再用“驱动 free < 1GiB”触发：固定池把块沉宿主**不增加驱动 free**，
    /// 却会制造每拍 churn。`pump` 不再跑 N6；只有真正 `PoolExhausted` 才收缩。
    pub async fn relieve_pressure(&mut self) -> Result<(usize, usize, usize, usize)> {
        let freed = {
            let f = self.device.dev.graphs.dev_ctx_face_mut();
            f.drain_temp_pool().await
        };
        if freed > 0 {
            owl_shared::log_warn!(
                "store",
                "压力缓解:GPU 池缓存回收 {:.1}MiB 后归还驱动({:.0}MiB free)",
                freed as f64 / 1048576.0,
                owl_shared::vram::free_bytes() as f64 / 1048576.0
            );
        }
        // 池缓存 pages 真还驱动（不增池槽，但能缓解驱动硬墙）
        let trimmed = self.device.trim_pools().await;
        let mut trim_bytes = 0u64;
        for (rank, r) in trimmed {
            match r {
                Ok(n) => trim_bytes += n,
                Err(e) => {
                    owl_shared::log_warn!("store", "压力缓解:池缓存回收失败(rank{rank}): {e}")
                }
            }
        }
        if trim_bytes > 0 {
            owl_shared::log_warn!(
                "store",
                "压力缓解:池缓存回收 {:.1} MiB",
                trim_bytes as f64 / 1048576.0
            );
        }
        let signals = self.memory.pressure_signals(&self.device, &self.boot)?;
        if signals.driver_below_reserve() {
            owl_shared::log_warn!(
                "store",
                "压力信号:驱动 free 已低于预留（{}）；先排空/回收，池收缩仍按池水位",
                signals.summary()
            );
        }
        let (slots, snap_bytes, host_kv, host_snap) = self.memory.bank.pressure_need(&signals);
        if host_kv > 0 || host_snap > 0 {
            // **先腾宿主**：宿主腿满时若先压池，轮一会把设备块继续往宿主塞。
            owl_shared::log_warn!(
                "store",
                "压力缓解目标:宿主 {host_kv} KV 块 + {host_snap} 快照 → 磁盘（跳过 GPU→Host）; {}",
                signals.summary()
            );
            self.store_hook(StoreHook::host_pressure(host_kv, host_snap))
                .await?;
            self.telemetry.hk.mark_host_pressure();
        }
        if slots > 0 || snap_bytes > 0 {
            owl_shared::log_warn!(
                "store",
                "压力缓解目标:KV {slots} 槽 / 状态腿 {:.1} MiB（低水位触发 → 高水位目标）; {}",
                snap_bytes as f64 / 1048576.0,
                signals.summary()
            );
            // 记录收缩前的自由页：`slots` 是"缺口到高水位",不是绝对目标。
            let free_before = self.memory.slots_free();
            self.store_hook(StoreHook::pressure_with_snap(slots, snap_bytes))
                .await?;
            // **第四级：整会话淘汰**（原始算法 §30/§32；2026-11-16）。
            // 逐块/逐快照收缩之后仍不够 ⇒ 从**最冷空闲会话**的末端向内丢掉
            // 它挂着的缓存独占块，并把它从会话表里关掉（快照归属降 Extra）。
            // 不动活跃/排队会话；被别家共用的前缀块引用不为 1 ⇒ `prune_branch`
            // 自然停手（内容不丢）。
            if slots > 0 {
                let want_free = free_before.saturating_add(slots);
                let (n, pages) = self
                    .memory
                    .evict_cold_sessions(&mut self.device, &self.ingress, want_free, 0)
                    .await;
                if n > 0 {
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:整会话淘汰 {n} 个（LRU 最冷）腾 {pages} 页（目标 {want_free}，现有 {}）",
                        self.memory.slots_free()
                    );
                }
            }
        }
        Ok((freed, slots, host_kv, host_snap))
    }
}

impl<D: DeviceClient> Engine<D> {}
