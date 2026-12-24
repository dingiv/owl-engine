//! **裁定执行域**：把 store 的 `Verdict` 落成设备 swap / 纯 host 删除。
//!
//! 这些方法直接落在 `impl<D> Engine<D>`；状态字段直接挂在 Engine 上。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **决策单执行**(§21 裁决:**搬运由 engine 编排**;store 只出计划与记账)。
    ///
    /// 逐条:取计划(纯 host)→ **engine 自己发 `face.swap`** → 回执取台 → 记账。
    /// - `Busy`(判与搬之间状态变了)= **跳过该条**(不是错误);
    /// - 搬运失败 ⇒ `abort_*`(内容已随命令消失 ⇒ 条目删,不留假账)后上抛;
    /// - `Drop` 是纯 host(store 直接删条目),无需 face。
    pub(crate) async fn apply_verdict(
        &mut self,
        verdict: &owl_store::protocol::Verdict,
    ) -> Result<owl_store::protocol::Applied> {
        let active_sessions = self.ingress.active_session_ids();
        use owl_store::protocol::Sink;
        let ledger0 = self.store.kv_ledger_brief();
        let mut a = owl_store::protocol::Applied::default();
        // ① 换出/驱逐(**两个账域同单**:KV 链/叶 + GDN 快照;§30)
        for item in &verdict.out {
            match item {
                owl_store::protocol::EvictOut::Kv { chain, sink, span } => match sink {
                    Sink::Host => {
                        let relief0 = self.store.host_relief_blocks();
                        // **尾段 Host 票**（2026-11-29 §32.5）：计划面已把 span
                        // 封顶；执行面只执行设备尾段，不再用整链口。
                        let want = (*span).max(1);
                        let tail = self.store.tail_device_blocks(*chain, want);
                        if tail.is_empty() {
                            a.skipped_busy += 1;
                            continue;
                        }
                        // 只执行这段设备尾；即使少于计划 want（部分已在宿主），
                        // 也**绝不**回退到整链口。
                        // 宿主满时先把冷宿主 KV 落盘（内容不丢），再下沉。
                        let _ = self.spill_host_kv_for_offload(want, &tail).await?;
                        let plan = self
                            .store
                            .offload_step(&tail, &[], owl_store::protocol::OffloadFeedback::Start)
                            .map(|step| match step {
                                owl_store::protocol::OffloadStep::Copy { plan } => {
                                    (plan.blocks, plan.pieces, plan.table)
                                }
                                owl_store::protocol::OffloadStep::Done { .. } => {
                                    (Vec::new(), Vec::new(), owl_store::protocol::SlotTable::new(Vec::new()))
                                }
                            });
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
                        let relief = self.store.host_relief_blocks().saturating_sub(relief0);
                        if relief > 0 {
                            owl_shared::metrics::with_metrics_store(|m| {
                                m.counter_add("store.host.relief_blocks", relief, file!(), line!());
                            });
                            owl_shared::log_warn!(
                                "store",
                                "宿主让位:offload 前先逐最冷 {relief} 块(计划面未预见;链 {chain:?})"
                            );
                        }
                        let table = match self.device
                            .swap_all_ranks(
                                self.store.store_facts()?.world.max(1),
                                owl_iface::contract::SwapDir::Out,
                                &pieces,
                                table,
                            )
                            .await
                        {
                            Ok(t) => t,
                            Err(e) => {
                                if let Err(ae) = self.store.offload_step(
                                    &[],
                                    &[],
                                    owl_store::protocol::OffloadFeedback::SwapDone {
                                        blocks,
                                        outcome: None,
                                    },
                                ) {
                                    owl_shared::log_error!(
                                        "store-rollback",
                                        "回滚再失败(原错误仍上抛):{ae}"
                                    );
                                }
                                return Err(e);
                            }
                        };
                        let n = match self.store.offload_step(
                            &[],
                            &[],
                            owl_store::protocol::OffloadFeedback::SwapDone {
                                blocks,
                                outcome: Some(table),
                            },
                        )? {
                            owl_store::protocol::OffloadStep::Done { n } => n,
                            _ => {
                                return Err(ModelError::EngineInvariant {
                                    what: "offload_step(SwapDone) 未返回 Done".into(),
                                });
                            }
                        };
                        a.offloaded += n;
                    }
                    // **整枝塌缩**:一张票可带 `span` 块(叶→根,到分叉点为止);
                    // 逐块校验引用(活跃面停),丢掉的块数如实记账。
                    Sink::Drop => match self.store.prune_branch(*chain, (*span).max(1)) {
                        Ok(n) => a.dropped += n,
                        Err(owl_store::StoreError::Busy(_)) => a.skipped_busy += 1,
                        // A6：同拍前一张票已把该链出账/计划后失效 ⇒ 跳过，
                        // 不把过期 Drop 票升级成整个 turn 的 500。
                        Err(owl_store::StoreError::Unknown(_)) => {
                            owl_shared::metrics::with_metrics_store(|m| {
                                m.counter_add("store.kv.drop.stale_ticket", 1, file!(), line!());
                            });
                            a.skipped_busy += 1;
                        }
                        Err(e) => return Err(e.into()),
                    },
                    // **第三层(S6)**:宿主 → 磁盘(内容不丢)。
                    // 票是**链级**的(`chain` = 链尾,S6.1):整链里所有**在宿主**的块
                    // 逐块写盘 —— 只挪尾部会拆散链,重启重建不出从根连续的前缀。
                    Sink::Disk => {
                        // `span` = 从根起的前缀块数(HostPressure 可只搬一段;
                        // 普通整链票的 span = 链长)。盘上仍是 root 连续前缀。
                        let blocks = self.store.chain_blocks(*chain);
                        let mut n = 0usize;
                        for b in blocks.into_iter().take((*span).max(1)) {
                            let bank = &mut self.store;
                            if crate::mem::spill_kv(bank, b, &active_sessions).await?
                            {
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
                owl_store::protocol::EvictOut::Snap { key, sink } => match sink {
                    Sink::Host => {
                        // 不在设备槽 = 判与搬之间已被移走/已在宿主 ⇒ 跳过(幂等)
                        let Some(slot) = self.device.dev.pool.snap_slot_of(*key) else {
                            a.skipped_busy += 1;
                            continue;
                        };
                        self.snap_offload(*key, slot).await?;
                        self.device.dev.pool.snap_clear_slot(slot);
                        if let Some(pr) = self.device.peer.as_mut() {
                            pr.pool.snap_clear_slot(slot);
                        }
                        a.snap_offloaded += 1;
                    }
                    Sink::Drop => {
                        // A5：plan 校验设备槽后再 commit；不先删 state。
                        self.drop_snap_asset_for_admit(*key, false)?;
                        a.snap_dropped += 1;
                    }
                    // **第三层(S6)**:快照宿主 → 磁盘(Transient 不会走到这里 —— 判据已排除)
                    Sink::Disk => {
                        let bank = &mut self.store;
                        let spilled = crate::mem::spill_snap(
                            bank,
                            &mut self.pending_unlinks,
                            *key,
                            &active_sessions,
                        )
                        .await?;
                        if spilled {
                            a.snap_spilled += 1;
                        } else if self.store.snapshot_view(*key).tier == Some(owl_store::Tier::Gpu) {
                            // 盘写不进去（配额到顶 / 账别）⇒ **加速面先让位**：
                            // 直接丢这一张，不允许“票搬不动”变成槽位死锁
                            // （2026-12-04 用户裁决：资源够就必须服务）。
                            self.drop_snap_asset_for_admit(*key, true)?;
                            a.snap_dropped += 1;
                            owl_shared::log_warn!(
                                "store",
                                "快照下沉盘失败 ⇒ 强制丢一张腾设备槽: {key:?}"
                            );
                        } else {
                            // 已在宿主/盘：只是设备镜像残留，清槽即可。
                            if let Some(slot) = self.device.dev.pool.snap_slot_of(*key) {
                                self.device.dev.pool.snap_clear_slot(slot);
                                if let Some(pr) = self.device.peer.as_mut() {
                                    pr.pool.snap_clear_slot(slot);
                                }
                                a.snap_spilled += 1;
                            } else {
                                a.skipped_busy += 1;
                            }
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
            let chain_slice = std::slice::from_ref(chain);
            let (cs, pieces, table) = {
                match self
                    .store
                    .onload_step(chain_slice, owl_store::protocol::OnloadFeedback::Start)?
                {
                    owl_store::protocol::OnloadStep::Copy { plan } => {
                        (plan.chains, plan.pieces, plan.table)
                    }
                    owl_store::protocol::OnloadStep::Recover => {
                        return Err(ModelError::Msg("verdict onload: 槽位不足需要恢复".into()));
                    }
                    owl_store::protocol::OnloadStep::Done { .. } => {
                        return Err(ModelError::EngineInvariant {
                            what: "onload_step(Start) 返回 Done".into(),
                        });
                    }
                }
            };
            let table = match self.device
                .swap_all_ranks(
                    self.store.store_facts()?.world.max(1),
                    owl_iface::contract::SwapDir::In,
                    &pieces,
                    table,
                )
                .await
            {
                Ok(t) => t,
                Err(e) => {
                    if let Err(ae) = self.store.onload_step(
                        chain_slice,
                        owl_store::protocol::OnloadFeedback::SwapDone { outcome: None },
                    ) {
                        owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                    }
                    return Err(e);
                }
            };
            let _ = self.store.onload_step(
                chain_slice,
                owl_store::protocol::OnloadFeedback::SwapDone {
                    outcome: Some(table),
                },
            )?;
            moved_blocks += cs.len();
            moved_bytes += cs.len() * self.device.block_bytes();
            a.onloaded += 1;
        }
        self.telemetry.sel.note_stage_in(
            moved_blocks,
            moved_bytes,
            t_stage.elapsed().as_nanos() as u64,
            crate::kvmem::StageSrc::Verdict,
        );
        // 三层账对账（2026-12-03）：驱逐/下沉后若留下“树说 Host/Disk、
        // 两边都没有”的幽灵，必须在回到调用方前摘掉；否则下一次召回
        // 才会在 `回灌前置` 整发 500。幂等、零内容搬运。
        let moved = a.offloaded
            + a.dropped
            + a.spilled
            + a.onloaded
            + a.snap_offloaded
            + a.snap_dropped
            + a.snap_spilled;
        if moved > 0 {
            owl_shared::log_debug!(
                "kv-move",
                "verdict out={} in={} off={} drop={} spill={} snap_off={} snap_drop={} snap_spill={} | {} -> {}",
                verdict.out.len(),
                verdict.in_.len(),
                a.offloaded,
                a.dropped,
                a.spilled,
                a.snap_offloaded,
                a.snap_dropped,
                a.snap_spilled,
                ledger0,
                self.store.kv_ledger_brief()
            );
        }
        let active = self.ingress.active_asset_facts();
        match self.store.reconcile_snapshot_layers(false, &active) {
            Ok((snap_repaired, snap_fixed)) if snap_repaired + snap_fixed > 0 => {
                owl_shared::log_warn!(
                    "store",
                    "驱逐后快照配对对账:补登记 {snap_repaired} / 改层或出账 {snap_fixed}"
                );
            }
            Ok(_) => {}
            Err(e) => owl_shared::log_warn!("store", "驱逐后快照配对对账失败(继续): {e}"),
        }
        let ghosts = self.store.reconcile_host_presence()?;
        if ghosts > 0 {
            owl_shared::log_warn!(
                "store",
                "驱逐后对账:摘掉 {ghosts} 个无 Host/Disk 内容的树幽灵"
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.ledger.ghost_dropped",
                    ghosts as u64,
                    file!(),
                    line!(),
                );
            });
        }
        // **离树孤儿的盘文件收尾**（2026-12-03）：树条目删了、盘上还有副本
        // ⇒ 盘层出账 + 把路径交给 `PendingUnlinks`（engine 在下一个安全点删）。
        // 不结算的话，80 块盘内容会永远挂在 `by_session: null` 上占预算。
        self.settle_disk_orphans()?;
        Ok(a)
    }

    /// 结算离树孤儿并把待删路径转交宿主运行层（store 不做 I/O）。
    pub(crate) fn settle_disk_orphans(&mut self) -> Result<()> {
        let n = self.store.settle_disk_orphans()?;
        if n == 0 {
            return Ok(());
        }
        let paths = self.store.take_disk_unlinks();
        for p in paths {
            self.pending_unlinks.enqueue(p);
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.disk.orphan_unlink", n as u64, file!(), line!());
        });
        owl_shared::log_debug!(
            "store",
            "离树孤儿结算:{n} 块（盘层已出账，文件交 engine 删除）"
        );
        Ok(())
    }
}
