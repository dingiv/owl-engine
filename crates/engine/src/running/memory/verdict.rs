//! **裁定执行域**：把 store 的 `Verdict` 落成设备 swap / 纯 host 删除。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
    /// **决策单执行**(§21 裁决:**搬运由 engine 编排**;store 只出计划与记账)。
    ///
    /// 逐条:取计划(纯 host)→ **engine 自己发 `face.swap`** → 回执取台 → 记账。
    /// - `Busy`(判与搬之间状态变了)= **跳过该条**(不是错误);
    /// - 搬运失败 ⇒ `abort_*`(内容已随命令消失 ⇒ 条目删,不留假账)后上抛;
    /// - `Drop` 是纯 host(store 直接删条目),无需 face。
    pub(crate) async fn apply_verdict<D: owl_iface::contract::DeviceClient>(
        &mut self,
        ingress: &crate::running::Ingress,
        device: &mut crate::running::DeviceSet<D>,
        telemetry: &mut crate::running::Telemetry,
        verdict: &owl_store::Verdict,
    ) -> Result<owl_store::Applied> {
        let active_sessions = ingress.active_session_ids();
        use owl_store::Sink;
        let mut a = owl_store::Applied::default();
        // ① 换出/驱逐(**两腿同单**:KV 链/叶 + GDN 快照;§30)
        for item in &verdict.out {
            match item {
                owl_store::EvictOut::Kv { chain, sink, span } => match sink {
                    Sink::Host => {
                        let relief0 = self.bank.host_relief_blocks();
                        // **尾段 Host 票**（2026-11-29 §32.5）：计划面已把 span
                        // 封顶；执行面只执行设备尾段，不再用整链口。
                        let want = (*span).max(1);
                        let tail = self.bank.tail_device_blocks(*chain, want);
                        if tail.is_empty() {
                            a.skipped_busy += 1;
                            continue;
                        }
                        // 只执行这段设备尾；即使少于计划 want（部分已在宿主），
                        // 也**绝不**回退到整链口。
                        let plan = self
                            .bank
                            .plan_kv_offload_blocks(&tail)
                            .map(|p| (p.blocks, p.pieces, p.table));
                        let (blocks, pieces, table) = match plan {
                            Ok(p) => p,
                            Err(owl_store::StoreError::Busy(_)) => {
                                a.skipped_busy += 1;
                                continue;
                            }
                            Err(e) => return Err(e.into()),
                        };
                        // 宿主满时 `plan_kv_offload` 会**先逐最冷**再借台 ——
                        // 这不是错，但说明计划面没预见到(盘写失败/账漂);
                        // 如实上账，别让"计划曾经乐观"隐身。
                        let relief = self.bank.host_relief_blocks().saturating_sub(relief0);
                        if relief > 0 {
                            owl_shared::metrics::with_metrics_store(|m| {
                                m.counter_add("store.host.relief_blocks", relief, file!(), line!());
                            });
                            owl_shared::log_warn!(
                                "store",
                                "宿主让位:offload 前先逐最冷 {relief} 块(计划面未预见;链 {chain:?})"
                            );
                        }
                        let table = match device
                            .swap_all_ranks(
                                self.bank.world().max(1),
                                owl_iface::contract::SwapDir::Out,
                                &pieces,
                                table,
                            )
                            .await
                        {
                            Ok(t) => t,
                            Err(e) => {
                                self.bank.abort_offload(&blocks);
                                return Err(e);
                            }
                        };
                        a.offloaded += self.bank.commit_offload(&blocks, table)?;
                    }
                    // **整枝塌缩**:一张票可带 `span` 块(叶→根,到分叉点为止);
                    // 逐块校验引用(活跃面停),丢掉的块数如实记账。
                    Sink::Drop => match self.bank.prune_branch(*chain, (*span).max(1)) {
                        Ok(n) => a.dropped += n,
                        Err(owl_store::StoreError::Busy(_)) => a.skipped_busy += 1,
                        Err(e) => return Err(e.into()),
                    },
                    // **第三层(S6)**:宿主 → 磁盘(内容不丢)。
                    // 票是**链级**的(`chain` = 链尾,S6.1):整链里所有**在宿主**的块
                    // 逐块写盘 —— 只挪尾部会拆散链,重启重建不出从根连续的前缀。
                    Sink::Disk => {
                        // `span` = 从根起的前缀块数(HostPressure 可只搬一段;
                        // 普通整链票的 span = 链长)。盘上仍是 root 连续前缀。
                        let blocks = self.bank.chain_blocks(*chain);
                        let mut n = 0usize;
                        for b in blocks.into_iter().take((*span).max(1)) {
                            let rel = &mut self.bank;
                            if crate::mem::disk_runtime::spill_kv(rel, b, &active_sessions).await? {
                                n += 1;
                            }
                        }
                        if n > 0 {
                            a.spilled += n;
                        } else {
                            a.skipped_busy += 1;
                        }
                    }
                },
                owl_store::EvictOut::Snap { key, sink } => match sink {
                    Sink::Host => {
                        // 不在设备槽 = 判与搬之间已被移走/已在宿主 ⇒ 跳过(幂等)
                        let Some(slot) = device.dev.pool.snap_slot_of(*key) else {
                            a.skipped_busy += 1;
                            continue;
                        };
                        self.snap_offload(device, *key, slot).await?;
                        device.dev.pool.snap_clear_slot(slot);
                        if let Some(pr) = device.peer.as_mut() {
                            pr.pool.snap_clear_slot(slot);
                        }
                        a.snap_offloaded += 1;
                    }
                    Sink::Drop => {
                        let slot = device.dev.pool.snap_slot_of(*key);
                        match self.bank.drop_snap_asset(*key) {
                            Ok(dropped) => {
                                if let Some(path) = dropped.disk_path {
                                    self.host.enqueue_unlink(path);
                                }
                            }
                            // 已不在账 = 幂等成功(判与搬之间被别处出账)
                            Err(owl_store::StoreError::Unknown(_)) => {}
                            Err(e) => return Err(e.into()),
                        }
                        if let Some(slot) = slot {
                            device.dev.pool.snap_clear_slot(slot);
                            if let Some(pr) = device.peer.as_mut() {
                                pr.pool.snap_clear_slot(slot);
                            }
                        }
                        a.snap_dropped += 1;
                    }
                    // **第三层(S6)**:快照宿主 → 磁盘(Transient 不会走到这里 —— 判据已排除)
                    Sink::Disk => {
                        let rel = &mut self.bank;
                        if crate::mem::disk_runtime::spill_snap(
                            rel,
                            self.host.disk_mut(),
                            *key,
                            &active_sessions,
                        )
                        .await?
                        {
                            a.snap_spilled += 1;
                        } else {
                            a.skipped_busy += 1;
                        }
                    }
                },
            }
        }
        // ② 回灌(Verdict.in_:逐条一条命令;H4 的批量形态在 execute_begin)
        let t_stage = std::time::Instant::now();
        let mut moved_blocks = 0usize;
        let mut moved_bytes = 0usize;
        for chain in &verdict.in_ {
            let (cs, slots, pieces, table) = {
                match self.bank.plan_onload(std::slice::from_ref(chain)) {
                    Ok(p) => (p.chains, p.slots, p.pieces, p.table),
                    Err(e) => return Err(e.into()),
                }
            };
            let table = match device
                .swap_all_ranks(
                    self.bank.world().max(1),
                    owl_iface::contract::SwapDir::In,
                    &pieces,
                    table,
                )
                .await
            {
                Ok(t) => t,
                Err(e) => {
                    self.bank.abort_onload(&cs, &slots);
                    return Err(e);
                }
            };
            let _ = self.bank.commit_onload(&cs, &slots, table)?;
            moved_blocks += cs.len();
            moved_bytes += cs.len() * device.block_bytes();
            a.onloaded += 1;
        }
        telemetry.sel.note_stage_in(
            moved_blocks,
            moved_bytes,
            t_stage.elapsed().as_nanos() as u64,
            crate::select::StageSrc::Verdict,
        );
        Ok(a)
    }
}
