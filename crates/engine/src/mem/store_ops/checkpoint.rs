//! **KV checkpoint 域**：主动复制已算好的 KV 到盘层（不改变驻留账）。
//!
//! 这些方法直接落在 `impl<D> Engine<D>`；状态字段直接挂在 Engine 上。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **KV 主动 checkpoint（S6.2）**：把活跃会话已算出的 KV 块**复制**一份到盘层。
    ///
    /// 与旧路径（`spill_kv_to_disk`）的区别只有**驱动条件**：
    /// - 旧 = 宿主压力票 ⇒ 宿主够大时永不落盘 ⇒ 重启后索引在、内容不在（召回=0）；
    /// - 本 = **定期主动**（磁盘层启用后按 [`CheckpointPolicy`] 自动）。
    ///
    /// 三条纪律：
    /// 1. **复制语义**：设备块走只读 D2H（`plan_read_blocks`）后归还缓冲、不解绑；
    ///    宿主块只 clone 字节 —— 运行期驻留与账**一律不动**；
    /// 2. **只写连续前缀**：boot 的 `adopt_disk_chains` 以"内容在场"截断到连续前缀，
    ///    所以遇到"既不在设备也不在宿主"的洞（未算/已丢）立即停，**绝不跳块**；
    /// 3. **配额小步**：一次最多写 `quota_bytes`（按块向下取整），中断即停 ——
    ///    已写部分仍是合法前缀，多轮小步自然铺满整链。
    pub(crate) async fn checkpoint_session_kv(
        &mut self,
        tokens: &[u32],
        tags: &[owl_store::protocol::BlockTag],
        quota_bytes: usize,
        protect_sessions: &[u64],
    ) -> Result<CheckpointStats> {
        let mut out = CheckpointStats::default();
        if quota_bytes == 0 || !self.store.store_facts()?.disk_enabled {
            return Ok(out);
        }
        // **索引与内容成对**（幂等补写；空转拍内容写盘时索引可能还没落）。
        {
            if let Err(e) = crate::mem::write_chain_index(
                &mut self.store,
                tokens,
                tags,
                self.device.dev.pool.geom.page,
            )
            .await
            {
                owl_shared::log_warn!("store", "checkpoint 侧索引补写失败(内容仍写):{e}");
            }
        }
        // **身份来源 = tokens**（store 侧统一重算）：盘上内容的键必须与
        // `ChainIndex` 同源；store 同时负责跳过盘上已有前缀、按真实 carrier
        // 分出 D2H / host clone，并在盘上-only 处截断（不再由 engine 拿
        // `KvStore` 的二值 `locate` 猜层）。
        let Some(plan) = self.store.plan_checkpoint_kv(tokens, tags, quota_bytes)? else {
            return Ok(out);
        };
        let blk = plan.block_bytes;
        let mut spill = crate::mem::SpillStats::default();
        // ④ 宿主副本：clone 字节写盘（缓冲不动 = 复制语义）
        {
            crate::mem::spill_host_blocks(
                &mut self.store,
                &plan.host,
                protect_sessions,
                &mut spill,
            )
            .await?;
        }
        // ⑤ 设备块：批量只读 D2H → 交给 disk_runtime 逐槽写盘 → 归还缓冲
        if !plan.dev.is_empty() {
            let (chains, pieces, table) = match self
                .store
                .read_blocks_step(&plan.dev, owl_store::protocol::ReadBlocksFeedback::Start)?
            {
                owl_store::protocol::ReadBlocksStep::Copy {
                    chains,
                    pieces,
                    table,
                } => (chains, pieces, table),
                owl_store::protocol::ReadBlocksStep::Done => (
                    Vec::new(),
                    Vec::new(),
                    owl_store::protocol::SlotTable::new(Vec::new()),
                ),
            };
            if !chains.is_empty() {
                let t = self
                    .device
                    .swap_all_ranks(
                        self.store.store_facts()?.world.max(1),
                        owl_iface::contract::SwapDir::Out,
                        &pieces,
                        table,
                    )
                    .await?;
                {
                    crate::mem::spill_device_table(
                        &mut self.store,
                        &chains,
                        &t,
                        blk,
                        protect_sessions,
                        &mut spill,
                    )
                    .await?;
                }
                let _ = self.store.read_blocks_step(
                    &[],
                    owl_store::protocol::ReadBlocksFeedback::Done { table: t },
                )?;
            }
        }
        out.dev_blocks = spill.dev_blocks;
        out.host_blocks = spill.host_blocks;
        let wrote = out.dev_blocks + out.host_blocks;
        out.bytes = wrote * blk;
        // ⑥ **尾部边界快照必须一起落盘**（否则召回等于 0）。
        //
        // 为什么：`reuse_face` 要求复用面的**尾边界有 GDN 快照**（混合模型的
        // 状态不能只靠 KV 块重建）；快照不在盘上 ⇒ `state.locate == None` ⇒
        // m 一路裁到 0 ⇒ `plan_fresh`（**实测：只 checkpoint KV 时，重启后
        // `cache=0/4753`，全量重算 2.4 s**）。
        //
        // 语义上快照用**搬家**（设备/宿主 → 盘），不是复制：一份 148 MiB，
        // 复制会白吃宿主；丢掉的快照是可重建的锚点（复用点变近，不是错值），
        // 下次命中由 `fill_snap_from_disk` 回填。
        // **窗口内所有 Durable 锚点都落盘**(2026-11-01 P1 收尾)。
        //
        // 旧实现只落**链尾那一张** ⇒ `reuse_face` 从命中面尾部往回找快照时,
        // 只有尾边界可用/或者干脆没有(实测 `m_raw=1398/3072`,尾快照层=None);
        // 复用面被削到 1/3。这里按"已写进盘的块前缀"逐个边界落盘,
        // 盘不够就停(配额由共享磁盘总池管,谁先到顶谁截断)。
        // 部分写失败时只能保证 `already + 实际写成功` 的前缀；完整成功才
        // 用 store 计划的全链（含之前已在盘上的前缀）。
        let planned = plan.dev.len() + plan.host.len();
        let prefix_end = if wrote == planned {
            plan.chain.len()
        } else {
            (plan.already_on_disk + wrote).min(plan.chain.len())
        };
        out.snap_disk = self
            .checkpoint_prefix_snaps(&plan.chain[..prefix_end], protect_sessions)
            .await?;
        Ok(out)
    }

    /// **turn 收口的 checkpoint 调度**（门 + 节拍 + 日志/指标）。
    // 结构性豁免：参数就是 maybe_checkpoint_kv 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn maybe_checkpoint_kv(
        &mut self,
        sid: u64,
        tokens: &[u32],
        tags: &[owl_store::protocol::BlockTag],
    ) -> Result<()> {
        let policy = self.boot.cfg.knobs.checkpoint_policy;
        // 策略是内部维护：没有配置开关；磁盘层没接线或测试显式关路径才跳过。
        if policy.step_bytes == 0 || !self.store.store_facts()?.disk_enabled {
            return Ok(());
        }
        if !policy.min_gap.is_zero() && !self.telemetry.hk.kv_checkpoint_due(policy.min_gap) {
            return Ok(());
        }
        self.telemetry.hk.mark_kv_checkpoint();
        let t0 = std::time::Instant::now();
        let protect_sessions = self.ingress.active_session_ids();
        let st = self
            .checkpoint_session_kv(tokens, tags, policy.step_bytes, &protect_sessions)
            .await?;
        if st.blocks() > 0 || st.snap_disk {
            owl_shared::log_info!(
                "store",
                "KV checkpoint:session={sid:#x} 写 {} 块 / {} MiB(设备 {} · 宿主 {})· 锚点快照 {} in {:?}",
                st.blocks(),
                st.bytes >> 20,
                st.dev_blocks,
                st.host_blocks,
                if st.snap_disk { "已落盘" } else { "无(该链尚无 Durable 锚点)" },
                t0.elapsed()
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.disk.checkpoint.blocks",
                    st.blocks() as u64,
                    file!(),
                    line!(),
                );
                m.counter_add(
                    "store.disk.checkpoint.bytes",
                    st.bytes as u64,
                    file!(),
                    line!(),
                );
                if st.snap_disk {
                    m.counter_add("store.disk.checkpoint.snap", 1, file!(), line!());
                }
            });
        }
        Ok(())
    }

    /// **关停刷盘的磁盘腾位**（session 感知；2026-12-02）。
    ///
    /// 盘池是 KV + GDN 快照共享总账。旧行为在关停时只允许“逐快照”，旧 KV
    /// 一旦把盘占满，新会话的 KV 就一块也写不进去；且不区分会话，等于把
    /// 最老的历史和刚算完的前缀当成同一优先级。
    ///
    /// 这里只逐**未入选**的会话：`protect_sessions` = active + 已成功刷盘的
    /// 会话；`protect_chain` = 当前会话整链（防 session 归属缺失的块）。
    /// 先 KV 后快照，腾够 `need_bytes` 即停；不会动入选会话的配对资产。
    async fn evict_disk_for_shutdown(
        &mut self,
        protect_sessions: &[u64],
        protect_chain: &[owl_store::ChainHash],
        protect_snaps: &[owl_store::SnapKey],
        need_bytes: usize,
    ) -> Result<usize> {
        if need_bytes == 0 {
            return Ok(0);
        }
        let protect_sessions: Vec<u64> = protect_sessions.to_vec();

        // KV 先走：盘上 KV 是跨重启恢复的主内容，但**未入选**的旧会话
        // 只是历史；保护面与淘汰计划由 Store 统一出，engine 只删文件。
        let kv_plan = match self.store.kv_disk_evict_step(
            need_bytes,
            protect_chain,
            &protect_sessions,
            owl_store::protocol::KvDiskEvictFeedback::Start,
        )? {
            owl_store::protocol::KvDiskEvictStep::Delete { plan } => plan,
            owl_store::protocol::KvDiskEvictStep::Done { .. } => {
                return Err(ModelError::EngineInvariant {
                    what: "kv_disk_evict_step(Start) 返回 Done".into(),
                });
            }
        };
        let mut freed = 0usize;
        if !kv_plan.victims.is_empty() {
            let kv_keys: Vec<owl_store::ChainHash> =
                kv_plan.victims.iter().map(|(k, _)| *k).collect();
            let kv_paths: Vec<std::path::PathBuf> =
                kv_plan.victims.into_iter().map(|(_, p)| p).collect();
            let removed = crate::mem::remove_files(kv_paths).await;
            freed = match self.store.kv_disk_evict_step(
                0,
                &[],
                &[],
                owl_store::protocol::KvDiskEvictFeedback::DeleteDone {
                    keys: kv_keys.clone(),
                },
            )? {
                owl_store::protocol::KvDiskEvictStep::Done { freed } => freed,
                _ => {
                    return Err(ModelError::EngineInvariant {
                        what: "kv_disk_evict_step(DeleteDone) 未返回 Done".into(),
                    });
                }
            };
            owl_shared::log_info!(
                "store",
                "关停腾盘:逐 {} 个旧 KV 文件 / 出账 {} MiB（删成功 {}）",
                kv_keys.len(),
                freed >> 20,
                removed
            );
        }

        // KV 不够再逐**未入选**快照。快照是可重算加速面；入选会话的
        // 快照与其 KV 同生共死，绝不能在这里单边删。
        if freed < need_bytes {
            let snap_plan = match self.store.snap_disk_evict_excluding_step(
                need_bytes - freed,
                protect_snaps,
                &protect_sessions,
                owl_store::protocol::SnapDiskEvictFeedback::Start,
            )? {
                owl_store::protocol::SnapDiskEvictStep::Delete { plan } => plan,
                owl_store::protocol::SnapDiskEvictStep::Done { .. } => {
                    return Err(ModelError::EngineInvariant {
                        what: "snap_disk_evict_excluding_step(Start) 返回 Done".into(),
                    });
                }
            };
            if !snap_plan.victims.is_empty() {
                let snap_keys: Vec<owl_store::SnapKey> =
                    snap_plan.victims.iter().map(|(k, _)| *k).collect();
                let snap_paths: Vec<std::path::PathBuf> =
                    snap_plan.victims.into_iter().map(|(_, p)| p).collect();
                let removed = crate::mem::remove_files(snap_paths).await;
                let n = match self.store.snap_disk_evict_excluding_step(
                    0,
                    &[],
                    &[],
                    owl_store::protocol::SnapDiskEvictFeedback::DeleteDone {
                        keys: snap_keys.clone(),
                    },
                )? {
                    owl_store::protocol::SnapDiskEvictStep::Done { freed } => freed,
                    _ => {
                        return Err(ModelError::EngineInvariant {
                            what: "snap_disk_evict_excluding_step(DeleteDone) 未返回 Done"
                                .into(),
                        });
                    }
                };
                freed = freed.saturating_add(n);
                owl_shared::log_info!(
                    "store",
                    "关停腾盘:逐 {} 张旧快照 / 出账 {} MiB（删成功 {}）",
                    snap_keys.len(),
                    n >> 20,
                    removed
                );
            }
        }
        Ok(freed)
    }

    /// **优雅关停刷盘**（2026-11-27 用户裁决）：把当前所有会话已算出的 KV
    /// **全量**复制到磁盘层，而不是等空闲 checkpoint 的 64 MiB/5s 小步。
    ///
    /// 为什么需要：常规 checkpoint 是节流的小步复制，长会话 210k 需 ~4.5 min
    /// 才铺满；进程收到 SIGTERM 时若直接收摊，GPU/宿主里的 KV 会随进程消失，
    /// 下次只能冷 prefill（实测 150s）。关停路径没有下一拍，必须一次把
    /// 仍驻留的连续前缀写盘。
    ///
    /// **取舍（2026-12-02）**：先按最近触达会话排序；单会话先算
    /// “KV + 未落盘 Durable 快照”所需字节，盘不够时只逐**未入选**会话的
    /// 旧 KV/快照；整条装不下时**取能配对的最长连续前缀**，连一块都
    /// 放不下才整段跳过（它的 GPU/宿主内容随进程退出）。这样盘上是可复用
    /// 的 KV+GDN 对，而不是“旧盘 KV 不动、新会话一块写不进”。
    pub(crate) async fn flush_kv_on_shutdown(&mut self) -> Result<()> {
        if !self.store.store_facts()?.disk_enabled {
            return Ok(());
        }
        let ledger0 = self.store.kv_ledger_brief();
        owl_shared::log_debug!(
            "kv-move",
            "shutdown-flush begin sessions={} disk_kv={} disk_snap={} | {}",
            self.session_runtime.len(),
            self.store.store_facts()?.disk_used_bytes,
            self.store.store_facts()?.snap_disk_used_bytes,
            ledger0
        );
        let page = self.device.dev.pool.geom.page.max(1);
        // 先快照出 (id, tokens, tags, last_use)，避免跨 await 持会话借用。
        // **活跃 turn 的 prompt 前缀不在 `sessions.tokens` 里**（tokens 要
        // turn 收口才提交）⇒ 关停在 prefill 中途时必须从 `ActiveTurn.fed`
        // 取已算前缀，否则会像 2026-11-27 实测那样“0 会话 / 0 块”。
        let mut items: Vec<owl_store::protocol::ShutdownFlushItem> = Vec::new();
        // GDN 快照开启时，KV 只能刷到“最后一个持久快照边界”；没有快照
        // 的 KV 是不可复用的垃圾（2026-11-27 8G 实测 KV 7.8G 只换回 4k）。
        let snap_gate = self.device.snap_capacity() > 0;
        for a in self.ingress.active_slice() {
            let mut fed = a.fed.min(a.prompt_ids.len());
            if snap_gate {
                fed = fed.min(
                    self.ingress
                        .active_last_snap(a.id)
                        .map(|(at, _)| at)
                        .unwrap_or(0),
                );
            }
            if fed == 0 {
                continue;
            }
            let tags = crate::vision::block_tags_pos(fed, page, &a.img_spans, &a.positions);
            items.push(owl_store::protocol::ShutdownFlushItem {
                session: a.session_id,
                tokens: a.prompt_ids[..fed].to_vec(),
                tags,
                last_use: u64::MAX, // 活跃 turn 最先刷
            });
        }
        let active_ids: std::collections::HashSet<u64> = self
            .ingress
            .active_slice()
            .iter()
            .map(|a| a.session_id)
            .collect();
        for sid in self.session_runtime.ids() {
            if active_ids.contains(&sid) {
                continue;
            }
            let Ok(view) = self.store.session_view(sid) else {
                continue;
            };
            let tokens = self.session_runtime.tokens(sid);
            if tokens.is_empty() {
                continue;
            }
            // 每个会话用自己的最后一个持久快照，而不是“最新会话”的。
            let limit = if snap_gate {
                view.msg_snaps
                    .iter()
                    .zip(view.msg_snap_keys.iter())
                    .rev()
                    .find_map(|(at, key)| key.map(|_| *at))
                    .or(view.tail_at)
                    .unwrap_or(0)
            } else {
                tokens.len()
            };
            let limit = limit.min(tokens.len());
            let spans = view.img_spans;
            let positions = self.session_runtime.positions(sid);
            let tags = crate::vision::block_tags_pos(
                limit,
                page,
                spans,
                &positions[..limit.min(positions.len())],
            );
            let last_use = view.last_use;
            items.push(owl_store::protocol::ShutdownFlushItem {
                session: sid,
                tokens: tokens[..limit].to_vec(),
                tags,
                last_use,
            });
        }
        let disk_budget = self
            .store
            .store_facts()?.kv_disk_budget_bytes
            .max(self.store.store_facts()?.snap_disk_budget_bytes)
            .max(1);
        let initial_protect = self.ingress.active_session_ids();
        let t0 = std::time::Instant::now();
        let mut total_blocks = 0usize;
        let mut total_bytes = 0usize;
        let mut first_err: Option<ModelError> = None;
        let n = items.len();
        let mut feedback = owl_store::protocol::ShutdownFlushFeedback::Start;
        loop {
            let step = self.store.shutdown_flush_step(
                &items,
                disk_budget,
                snap_gate,
                &initial_protect,
                feedback,
            )?;
            match step {
                owl_store::protocol::ShutdownFlushStep::Done => break,
                owl_store::protocol::ShutdownFlushStep::Failed { error, .. } => {
                    if first_err.is_none() {
                        first_err = Some(error.into());
                    }
                    feedback = owl_store::protocol::ShutdownFlushFeedback::Continue;
                }
                owl_store::protocol::ShutdownFlushStep::Evict {
                    session,
                    need_bytes,
                    protect_sessions,
                    protect_chain,
                    protect_snaps,
                } => {
                    match self
                        .evict_disk_for_shutdown(
                            &protect_sessions,
                            &protect_chain,
                            &protect_snaps,
                            need_bytes,
                        )
                        .await
                    {
                        Ok(freed) => {
                            feedback = owl_store::protocol::ShutdownFlushFeedback::EvictDone {
                                session,
                                freed,
                            };
                        }
                        Err(e) => {
                            owl_shared::log_warn!(
                                "store",
                                "优雅关停腾盘失败(session={session:#x}，跳过): {e}"
                            );
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            feedback = owl_store::protocol::ShutdownFlushFeedback::EvictAborted { session };
                        }
                    }
                }
                owl_store::protocol::ShutdownFlushStep::Checkpoint {
                    session,
                    item_index,
                    quota_bytes,
                    protect_sessions,
                } => {
                    let item = &items[item_index];
                    match self
                        .checkpoint_session_kv(
                            &item.tokens,
                            &item.tags,
                            quota_bytes,
                            &protect_sessions,
                        )
                        .await
                    {
                        Ok(st) => {
                            total_blocks += st.blocks();
                            total_bytes += st.bytes;
                            if st.blocks() > 0 {
                                owl_shared::log_info!(
                                    "store",
                                    "优雅关停刷盘:session={session:#x} 写 {} 块 / {} MiB（设备 {} · 宿主 {}）",
                                    st.blocks(),
                                    st.bytes >> 20,
                                    st.dev_blocks,
                                    st.host_blocks
                                );
                                owl_shared::log_debug!(
                                    "kv-move",
                                    "shutdown-flush session={session:#x} blocks={} dev={} host={} disk_kv={} disk_snap={}",
                                    st.blocks(),
                                    st.dev_blocks,
                                    st.host_blocks,
                                    self.store.store_facts()?.disk_used_bytes,
                                    self.store.store_facts()?.snap_disk_used_bytes
                                );
                            }
                            feedback = owl_store::protocol::ShutdownFlushFeedback::CheckpointDone {
                                session,
                            };
                        }
                        Err(e) => {
                            owl_shared::log_warn!(
                                "store",
                                "优雅关停刷盘失败(session={session:#x}，继续其它会话): {e}"
                            );
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            feedback =
                                owl_store::protocol::ShutdownFlushFeedback::CheckpointAborted { session };
                        }
                    }
                }
            }
        }
        self.pending_unlinks.flush().await;
        owl_shared::log_info!(
            "store",
            "优雅关停刷盘完成:{} 会话 / {} 块 / {} MiB in {:?}",
            n,
            total_blocks,
            total_bytes >> 20,
            t0.elapsed()
        );
        owl_shared::log_debug!(
            "kv-move",
            "shutdown-flush end sessions={} blocks={} bytes={} disk_kv={} disk_snap={} | {} -> {}",
            n,
            total_blocks,
            total_bytes,
            self.store.store_facts()?.disk_used_bytes,
            self.store.store_facts()?.snap_disk_used_bytes,
            ledger0,
            self.store.kv_ledger_brief()
        );
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// **把已 checkpoint 前缀里的所有 Durable 锚点落盘**(2026-11-01)。
    ///
    /// 为什么不能只落尾:`reuse_face` 要求复用面的**尾边界有快照**,
    /// 而它从命中面尾部往回走到最近一个在场锚点 —— 只有尾锚点时复用面
    /// 会被削到口径之外(实测 3072 → 1398 块)。逐边界落盘 ⇒ 每个
    /// 页对齐的锚点都能当复用点。
    ///
    /// 顺序:自尾向头(近端优先,盘配额先给最近用得上的);
    /// 配额到顶即停(`spill_snap_to_disk` 返回 false),不静默扩容。
    pub(crate) async fn checkpoint_prefix_snaps(
        &mut self,
        prefix: &[owl_store::ChainHash],
        protect_sessions: &[u64],
    ) -> Result<bool> {
        use owl_store::protocol::SnapDurability;
        use owl_store::Tier;
        if !self.store.store_facts()?.snap_disk_enabled {
            return Ok(false);
        }
        let mut any = false;
        for h in prefix.iter().rev() {
            let key = owl_store::SnapKey::at_boundary(*h);
            if self.store.snapshot_view(key).durability != Some(SnapDurability::Durable) {
                continue;
            }
            let moved = match self.store.snapshot_view(key).tier {
                Some(Tier::Disk) => true, // 已在盘(=可当复用点)
                Some(Tier::Host) => {
                    let bank = &mut self.store;
                    crate::mem::spill_snap(bank, &mut self.pending_unlinks, key, protect_sessions)
                        .await?
                }
                Some(Tier::Gpu) => {
                    let Some(slot) = self.device.dev.pool.snap_slot_of(key) else {
                        continue;
                    };
                    self.snap_offload(key, slot).await?;
                    self.device.dev.pool.snap_clear_slot(slot);
                    if let Some(pr) = self.device.peer.as_mut() {
                        pr.pool.snap_clear_slot(slot);
                    }
                    let bank = &mut self.store;
                    crate::mem::spill_snap(bank, &mut self.pending_unlinks, key, protect_sessions)
                        .await?
                }
                None => continue, // 已被取代/逐出
            };
            if moved {
                any = true;
            } else {
                // 配额到顶(或该张已不 Durable)⇒ 近端已尽力,停
                owl_shared::log_info!(
                    "store",
                    "锚点落盘在边界 {:?} 停(盘配额到顶,前缀里其余锚点下次再落)",
                    h
                );
                break;
            }
        }
        Ok(any)
    }
}
