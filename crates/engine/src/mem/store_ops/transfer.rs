//! **搬迁域**：在飞下沉等宿主/设备之间的搬运收口。
//!
//! 这些方法直接落在 `impl<D> Engine<D>`；状态字段直接挂在 Engine 上。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **收口在飞的下沉**(2026-10-27)。
    ///
    /// 调用点必须落在"下一个 chunk 已入队、GPU 正在算"的窗口:这里 await 的
    /// 是 D2H + 宿主拷贝 + 首次 pinned 分配,实测 1.1 s/次 —— 让它与计算**并行**
    /// 才是收益来源(而不是把等待搬到别处)。
    ///
    /// 失败 = 整条失败(与同步路径同语义):`finish_offload(None)` 回滚块票 + 会话表
    /// 恢复成原槽 —— **不许留下"表说在宿主、实际在设备"的半态**。
    pub(crate) async fn drain_pending_out(&mut self) -> Result<()> {
        let Some(p) = self.pending_out.take() else {
            return Ok(());
        };
        // 在飞时长(诊断面):它应该 ≈ 一个 chunk 的计算时间(完全被盖住),
        // 而不是被白白串行掉。
        let inflight_ms = p.since.elapsed().as_secs_f64() * 1000.0;
        owl_shared::metrics::with_metrics_store(|m| {
            m.timer_record_tag(
                "select.rec.out_inflight",
                std::time::Duration::from_secs_f64(inflight_ms / 1000.0),
                file!(),
                line!(),
            );
        });
        let mut table: Option<owl_store::protocol::SlotTable> = None;
        for w in p.waiters {
            match w.await {
                Ok(conn) => table = Some(owl_store::protocol::SlotTable::reclaim(conn)?),
                Err(e) => {
                    let pairs: Vec<(owl_store::ChainHash, u32)> =
                        p.blocks.iter().map(|(_, h, s)| (*h, *s)).collect();
                    if let Err(ae) = self.store.offload_step(
                        &[],
                        &[],
                        owl_store::protocol::OffloadFeedback::SwapDone {
                            blocks: pairs.clone(),
                            outcome: None,
                        },
                    ) {
                        owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                    }
                    let patches: Vec<(usize, owl_store::ChainHash, u32)> =
                        p.blocks.iter().map(|(i, h, slot)| (*i, *h, *slot)).collect();
                    if let Err(pe) = self.store.patch_block_slots(p.sid, &patches) {
                        owl_shared::log_warn!(
                            "store",
                            "在飞下沉回滚:恢复会话块表失败(session={}): {pe}",
                            p.sid
                        );
                    }
                    return Err(owl_iface::contract::ModelError::Msg(format!(
                        "在飞下沉失败(已回滚 {} 块): {e}",
                        p.blocks.len()
                    )));
                }
            }
        }
        let Some(t) = table else { return Ok(()) };
        let pairs: Vec<(owl_store::ChainHash, u32)> =
            p.blocks.iter().map(|(_, h, s)| (*h, *s)).collect();
        let n = match self.store.offload_step(
            &[],
            &[],
            owl_store::protocol::OffloadFeedback::SwapDone {
                blocks: pairs,
                outcome: Some(t),
            },
        )? {
            owl_store::protocol::OffloadStep::Done { n } => n,
            _ => {
                return Err(owl_iface::contract::ModelError::EngineInvariant {
                    what: "offload_step(SwapDone) 未返回 Done".into(),
                });
            }
        };
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("select.rec.out_committed", n as u64, file!(), line!());
        });
        Ok(())
    }
}
