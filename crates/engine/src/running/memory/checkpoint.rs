//! **KV checkpoint 域**：主动复制已算好的 KV 到盘层（不改变驻留账）。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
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
    pub(crate) async fn checkpoint_session_kv<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
        quota_bytes: usize,
    ) -> Result<CheckpointStats> {
        let active_sessions = ingress.active_session_ids();
        let mut out = CheckpointStats::default();
        if quota_bytes == 0 || !self.bank.disk_enabled() {
            return Ok(out);
        }
        // **索引与内容成对**（幂等补写；空转拍内容写盘时索引可能还没落）。
        {
            if let Err(e) = crate::mem::disk_runtime::write_chain_index(
                &mut self.bank,
                tokens,
                tags,
                device.dev.pool.geom.page,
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
        let Some(plan) = self.bank.plan_checkpoint_kv(tokens, tags, quota_bytes)? else {
            return Ok(out);
        };
        let blk = plan.block_bytes;
        let mut spill = crate::mem::disk_runtime::SpillStats::default();
        // ④ 宿主副本：clone 字节写盘（缓冲不动 = 复制语义）
        {
            crate::mem::disk_runtime::spill_host_blocks(
                &mut self.bank,
                &plan.host,
                &active_sessions,
                &mut spill,
            )
            .await?;
        }
        // ⑤ 设备块：批量只读 D2H → 交给 disk_runtime 逐槽写盘 → 归还缓冲
        if !plan.dev.is_empty() {
            let owl_store::ReadPlan {
                chains,
                pieces,
                table,
                ..
            } = self.bank.plan_read_blocks(&plan.dev)?;
            if !chains.is_empty() {
                let t = device
                    .swap_all_ranks(
                        self.bank.world().max(1),
                        owl_iface::contract::SwapDir::Out,
                        &pieces,
                        table,
                    )
                    .await?;
                {
                    crate::mem::disk_runtime::spill_device_table(
                        &mut self.bank,
                        &chains,
                        &t,
                        blk,
                        &active_sessions,
                        &mut spill,
                    )
                    .await?;
                }
                self.bank.recycle_read_plan(t);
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
            .checkpoint_prefix_snaps(device, ingress, &plan.chain[..prefix_end])
            .await?;
        Ok(out)
    }

    /// **turn 收口的 checkpoint 调度**（门 + 节拍 + 日志/指标）。
    // 结构性豁免：参数就是 maybe_checkpoint_kv 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn maybe_checkpoint_kv<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        boot: &crate::running::BootCtx,
        hk: &mut crate::housekeeping::Housekeeping,
        sid: u64,
        tokens: &[u32],
        tags: &[owl_store::BlockTag],
    ) -> Result<()> {
        let policy = boot.cfg.knobs.checkpoint_policy;
        // 策略是内部维护：没有配置开关；磁盘层没接线或测试显式关路径才跳过。
        if policy.step_bytes == 0 || !self.bank.disk_enabled() {
            return Ok(());
        }
        if !policy.min_gap.is_zero() && !hk.kv_checkpoint_due(policy.min_gap) {
            return Ok(());
        }
        hk.mark_kv_checkpoint();
        let t0 = std::time::Instant::now();
        let st = self
            .checkpoint_session_kv(device, ingress, tokens, tags, policy.step_bytes)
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

    /// **优雅关停刷盘**（2026-11-27 用户裁决）：把当前所有会话已算出的 KV
    /// **全量**复制到磁盘层，而不是等空闲 checkpoint 的 64 MiB/5s 小步。
    ///
    /// 为什么需要：常规 checkpoint 是节流的小步复制，长会话 210k 需 ~4.5 min
    /// 才铺满；进程收到 SIGTERM 时若直接收摊，GPU/宿主里的 KV 会随进程消失，
    /// 下次只能冷 prefill（实测 150s）。关停路径没有下一拍，必须一次把
    /// 仍驻留的连续前缀写盘。
    ///
    /// 次序 = 最近触达会话优先（盘配额只够一部分时，先保最可能被续写的）；
    /// 单会话 quota 给整个磁盘池，`spill_*` 自己按真实余量截断。
    /// 失败不阻止退出，但逐会话 WARN 并最终把首个错误上抛（不静默）。
    pub(crate) async fn flush_kv_on_shutdown<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        boot: &crate::running::BootCtx,
    ) -> Result<()> {
        if !self.bank.disk_enabled() {
            return Ok(());
        }
        let page = device.dev.pool.geom.page.max(1);
        // 先快照出 (id, tokens, tags, last_use)，避免跨 await 持会话借用。
        // **活跃 turn 的 prompt 前缀不在 `sessions.tokens` 里**（tokens 要
        // turn 收口才提交）⇒ 关停在 prefill 中途时必须从 `ActiveTurn.fed`
        // 取已算前缀，否则会像 2026-11-27 实测那样“0 会话 / 0 块”。
        let mut items: Vec<(u64, Vec<u32>, Vec<owl_store::BlockTag>, u64)> = Vec::new();
        // GDN 快照开启时，KV 只能刷到“最后一个持久快照边界”；没有快照
        // 的 KV 是不可复用的垃圾（2026-11-27 8G 实测 KV 7.8G 只换回 4k）。
        let snap_gate = device.snap_capacity() > 0;
        for a in ingress.active_slice() {
            let mut fed = a.fed.min(a.prompt_ids.len());
            if snap_gate {
                fed = fed.min(a.last_snap_at.unwrap_or(0));
            }
            if fed == 0 {
                continue;
            }
            let tags = crate::img_evict::block_tags_pos(fed, page, &a.img_spans, &a.positions);
            items.push((
                a.session_id,
                a.prompt_ids[..fed].to_vec(),
                tags,
                u64::MAX, // 活跃 turn 最先刷
            ));
        }
        let active_ids: std::collections::HashSet<u64> = ingress
            .active_slice()
            .iter()
            .map(|a| a.session_id)
            .collect();
        items.extend(
            self.bank
                .sessions_iter()
                .filter(|s| !s.tokens.is_empty() && !active_ids.contains(&s.id))
                .map(|s| {
                    // 每个会话用自己的最后一个持久快照，而不是“最新会话”的。
                    let limit = if snap_gate {
                        s.msg_snaps
                            .iter()
                            .zip(s.msg_snap_keys.iter())
                            .rev()
                            .find_map(|(at, key)| key.map(|_| *at))
                            .or(s.tail_at)
                            .unwrap_or(0)
                    } else {
                        s.tokens.len()
                    };
                    let limit = limit.min(s.tokens.len());
                    let tags = crate::img_evict::block_tags_pos(
                        limit,
                        page,
                        &s.img_spans,
                        &s.positions[..limit.min(s.positions.len())],
                    );
                    (s.id, s.tokens[..limit].to_vec(), tags, s.last_use)
                }),
        );
        items.sort_by_key(|it| std::cmp::Reverse(it.3));
        let quota = boot.cfg.knobs.disk_pool_size.saturating_mul(1 << 20).max(1);
        let t0 = std::time::Instant::now();
        let mut total_blocks = 0usize;
        let mut total_bytes = 0usize;
        let mut first_err: Option<ModelError> = None;
        let n = items.len();
        for (sid, tokens, tags, _) in items {
            match self
                .checkpoint_session_kv(device, ingress, &tokens, &tags, quota)
                .await
            {
                Ok(st) => {
                    total_blocks += st.blocks();
                    total_bytes += st.bytes;
                    if st.blocks() > 0 {
                        owl_shared::log_info!(
                            "store",
                            "优雅关停刷盘:session={sid:#x} 写 {} 块 / {} MiB（设备 {} · 宿主 {}）",
                            st.blocks(),
                            st.bytes >> 20,
                            st.dev_blocks,
                            st.host_blocks
                        );
                    }
                }
                Err(e) => {
                    owl_shared::log_warn!(
                        "store",
                        "优雅关停刷盘失败(session={sid:#x}，继续其它会话): {e}"
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        self.host.flush_disk().await;
        owl_shared::log_info!(
            "store",
            "优雅关停刷盘完成:{} 会话 / {} 块 / {} MiB in {:?}",
            n,
            total_blocks,
            total_bytes >> 20,
            t0.elapsed()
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
    pub(crate) async fn checkpoint_prefix_snaps<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        prefix: &[owl_store::ChainHash],
    ) -> Result<bool> {
        use owl_store::state::SnapDurability;
        let active_sessions = ingress.active_session_ids();
        use owl_store::Tier;
        if !self.bank.snap_disk_enabled() {
            return Ok(false);
        }
        let mut any = false;
        for h in prefix.iter().rev() {
            let key = owl_store::SnapKey::at_boundary(*h);
            if self.bank.snap_durability(key) != Some(SnapDurability::Durable) {
                continue;
            }
            let moved = match self.bank.state_locate(key) {
                Some(Tier::Disk) => true, // 已在盘(=可当复用点)
                Some(Tier::Host) => {
                    let rel = &mut self.bank;
                    crate::mem::disk_runtime::spill_snap(
                        rel,
                        self.host.disk_mut(),
                        key,
                        &active_sessions,
                    )
                    .await?
                }
                Some(Tier::Gpu) => {
                    let Some(slot) = device.dev.pool.snap_slot_of(key) else {
                        continue;
                    };
                    self.snap_offload(device, key, slot).await?;
                    device.dev.pool.snap_clear_slot(slot);
                    if let Some(pr) = device.peer.as_mut() {
                        pr.pool.snap_clear_slot(slot);
                    }
                    let rel = &mut self.bank;
                    crate::mem::disk_runtime::spill_snap(
                        rel,
                        self.host.disk_mut(),
                        key,
                        &active_sessions,
                    )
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
