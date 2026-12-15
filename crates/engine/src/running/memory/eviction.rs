//! **淘汰域**：冷会话 / 锚点 / 排队会话 / 尾删；只出账与搬宿主。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

/// 跨批 swap 的一批：Out 已完成、In 待发（或反之）。
struct SwapBatch {
    plan: owl_store::SwapKvPlan,
    /// A 的临时宿主内容（Out 的目标）。
    out_table: owl_store::SlotTable,
    /// B 的原宿主缓冲（In 的来源）。
    in_table: owl_store::SlotTable,
}

impl Memory {
    /// **KV 三层账摘要**（DEBUG 日志用；纯读，不搬内容）。
    pub(super) fn kv_ledger_brief(&self) -> String {
        let k = self.bank.kv_stats();
        format!(
            "free={} tree={} host={} disk={} evicted={}",
            k.slots_free,
            k.cached_blocks,
            k.host_blocks,
            self.bank.kv_disk_resident_count(),
            k.evicted
        )
    }
    /// **过期锚点：状态账 durable 与布局可复用 Tail 取较深者**。
    ///
    /// 只看状态账会漏掉尚未进布局的 155k Tail（`Transient` 被过滤）；
    /// 只看布局的 `persistent_snap_at` 又会被旧 msg_snap 一票否决。
    /// 过期必须保留**最新的可复用边界**，否则 KV 尾会被误裁。
    fn session_evict_anchor(&self, session_id: u64) -> Option<(usize, owl_store::SnapKey)> {
        let state = self.bank.session_persistent_snap_at(session_id);
        let layout = self.bank.latest_reusable_snap_at(session_id);
        match (state, layout) {
            (Some(a), Some(b)) => Some(if b.0 > a.0 { b } else { a }),
            (Some(a), None) => Some(a),
            (None, b) => b,
        }
    }

    /// **准入兜底：淘汰最冷空闲会话**（2026-11-22 用户裁决）。
    ///
    /// 单请求只要 `ctx < max_context_length`，就不能因为 idle 会话的
    /// `session_held` 历史被拒；先按 LRU 关掉最冷空闲会话并逐掉其缓存独占块
    /// （内容真丢），把设备页还给池，再让调用方重判。活跃/排队会话不参与。
    ///
    /// 返回 `true` = 确实淘汰了会话（调用方必须重新 `rel.check`）。
    /// **宿主满时先把冷宿主 KV 溢写到磁盘，再给设备→宿主腾位。**
    ///
    /// 旧路径在 `plan_kv_offload_blocks` 的 `Exhausted` 兜底里直接
    /// `host_relieve` → `drop_cached`：磁盘明明还有空间，却把冷 KV 真丢，
    /// 下一轮只能重算（3×200k 现场 A/F 掉到 49%–53%）。
    /// 本函数只做“候选 → 盘”的 engine I/O；store 仍只出候选账。
    ///
    /// 返回实际落盘块数；盘满/候选耗尽时返回已成功的数量，剩余仍由
    /// `host_relieve` 的响亮兜底处理（不静默）。
    pub(super) async fn spill_host_kv_for_offload(
        &mut self,
        ingress: &crate::running::Ingress,
        need: usize,
        protect: &[owl_store::ChainHash],
    ) -> Result<usize> {
        if !self.bank.disk_enabled() {
            return Ok(0);
        }
        let free0 = self.bank.host_free_slots()?;
        if free0 >= need {
            return Ok(0);
        }
        let ledger0 = self.kv_ledger_brief();
        let active_sessions = ingress.active_session_ids();

        // 统一计划由 store 出（快照先、KV 后；engine 只执行 I/O）。
        let plan = self.bank.plan_host_spill(need, protect)?;

        // ① 先把“宿主里的冷快照”落到盘：一条快照 = ~147 个宿主槽。
        let mut snap_spilled = 0usize;
        for key in plan.snaps {
            if self.bank.host_free_slots()? >= need {
                break;
            }
            let (bank, host) = (&mut self.bank, &mut self.host);
            match crate::mem::disk_runtime::spill_snap(bank, host.disk_mut(), key, &active_sessions)
                .await
            {
                Ok(true) => snap_spilled += 1,
                Ok(false) => continue,
                Err(e) => return Err(e),
            }
        }
        if snap_spilled > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.host.snap_spill_before_drop",
                    snap_spilled as u64,
                    file!(),
                    line!(),
                );
            });
        }

        // ② 再落 KV 宿主副本（store 已按保护面过滤；溢写不丢内容）。
        let free1 = self.bank.host_free_slots()?;
        let mut kv_spilled = 0usize;
        if free1 < need {
            for chain in plan.chains {
                if self.bank.host_free_slots()? >= need {
                    break;
                }
                let rel = &mut self.bank;
                match crate::mem::disk_runtime::spill_kv(rel, chain, &active_sessions).await {
                    Ok(true) => kv_spilled += 1,
                    // 不在宿主 / 盘满腾不出：候选按冷序，后续同样无位，停止。
                    Ok(false) => break,
                    Err(e) => return Err(e),
                }
            }
        }

        let spilled = snap_spilled + kv_spilled;
        if spilled > 0 {
            owl_shared::log_debug!(
                "kv-move",
                "host-spill-before-offload need={need} free0={free0} snap={snap_spilled} kv={kv_spilled} | {} -> {}",
                ledger0,
                self.kv_ledger_brief()
            );
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.host.spill_before_drop",
                    spilled as u64,
                    file!(),
                    line!(),
                );
            });
            owl_shared::log_info!(
                "store",
                "宿主满:先落盘 {snap_spilled} 快照 + {kv_spilled} KV 块再下沉（需 {need} 槽，原空闲 {free0}）"
            );
        }
        Ok(spilled)
    }

    /// **A 设备 ↔ B 宿主按批 swap**：不 drop B，也不整链搬 A。
    ///
    /// 经典临时区：每批取 B 的宿主块、额外临时宿主块装 A；
    /// 先 D2H A→temp，再 H2D B→A 槽，最后 store 原子换绑。
    /// 槽引用数保持 1；host 的 B 缓冲换给 A。
    async fn swap_pending_host_prefix<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        out_candidates: &[owl_store::ChainHash],
        protect: &[owl_store::ChainHash],
        limit: Option<usize>,
    ) -> Result<usize> {
        const SWAP_BATCH_BLOCKS: usize = 16;
        let target = limit.unwrap_or(usize::MAX);
        let mut skip_out: std::collections::HashSet<owl_store::ChainHash> =
            std::collections::HashSet::new();
        let mut swapped = 0usize;

        // 第一批只做 Out；随后 In(k) 与 Out(k+1) 并行。
        let Some(mut prev) = self.prepare_swap_batch(
            out_candidates,
            protect,
            &skip_out,
            target.min(SWAP_BATCH_BLOCKS),
        )?
        else {
            return Ok(0);
        };
        for (h, _) in &prev.plan.out {
            skip_out.insert(*h);
        }
        self.run_swap_out(device, &mut prev).await?;
        swapped += prev.plan.out.len();

        loop {
            if swapped >= target {
                break;
            }
            let remaining = (target - swapped).min(SWAP_BATCH_BLOCKS);
            let Some(mut next) =
                self.prepare_swap_batch(out_candidates, protect, &skip_out, remaining)?
            else {
                break;
            };
            for (h, _) in &next.plan.out {
                skip_out.insert(*h);
            }
            // In(prev) 与 Out(next) 在同一 rank 上并行；rank 间顺序执行。
            self.run_swap_pair(device, &mut next, &mut prev).await?;
            swapped += prev.plan.out.len();
            Self::commit_swap_batch(&mut self.bank, prev)?;
            self.sync_pool_account(ingress)?;
            prev = next;
        }

        self.run_swap_in(device, &mut prev).await?;
        swapped += prev.plan.out.len();
        Self::commit_swap_batch(&mut self.bank, prev)?;
        self.sync_pool_account(ingress)?;
        if swapped > 0 {
            owl_shared::log_info!(
                "store",
                "swap:{swapped} 块 A 设备↔host / B host↔设备（跨批流水每批 ≤16，槽引用保持 1）"
            );
        }
        Ok(swapped)
    }

    fn prepare_swap_batch(
        &mut self,
        out_candidates: &[owl_store::ChainHash],
        protect: &[owl_store::ChainHash],
        skip_out: &std::collections::HashSet<owl_store::ChainHash>,
        limit: usize,
    ) -> Result<Option<SwapBatch>> {
        let out: Vec<owl_store::ChainHash> = out_candidates
            .iter()
            .copied()
            .filter(|h| {
                !skip_out.contains(h)
                    && matches!(self.bank.carrier_of(*h), Ok(owl_store::Carrier::Device(_)))
            })
            .collect();
        let incoming: Vec<owl_store::ChainHash> = protect
            .iter()
            .copied()
            .filter(|h| self.bank.host_contains(*h))
            .collect();
        let n = out.len().min(incoming.len()).min(limit);
        if n == 0 {
            return Ok(None);
        }
        let plan = self.bank.plan_swap_kv(&out[..n], &incoming[..n])?;
        let n = plan.out.len();
        if n == 0 {
            return Ok(None);
        }
        let mut b_bufs = Vec::with_capacity(n);
        for (hash, _) in &plan.incoming {
            match self.bank.host_take(*hash) {
                Ok(buf) => b_bufs.push(buf),
                Err(e) => {
                    for (h, buf) in plan.incoming.iter().take(b_bufs.len()).zip(b_bufs) {
                        if let Err(pe) = self.bank.host_put(h.0, buf) {
                            owl_shared::log_error!("store", "swap 回滚 B 宿主失败: {pe}");
                        }
                    }
                    return Err(ModelError::Msg(format!("swap 取 B 宿主块失败: {e}")));
                }
            }
        }
        let scratch: Vec<owl_store::HostBlock> = (0..n)
            .map(|_| owl_store::HostBlock::zeroed(self.bank.slot_bytes()))
            .collect();
        Ok(Some(SwapBatch {
            plan,
            out_table: owl_store::SlotTable::new(scratch),
            in_table: owl_store::SlotTable::new(b_bufs),
        }))
    }

    async fn run_swap_out<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        batch: &mut SwapBatch,
    ) -> Result<()> {
        let table = std::mem::replace(&mut batch.out_table, owl_store::SlotTable::new(Vec::new()));
        batch.out_table = device
            .swap_all_ranks(
                self.bank.world().max(1),
                owl_iface::contract::SwapDir::Out,
                &batch.plan.out_pieces,
                table,
            )
            .await?;
        Ok(())
    }

    async fn run_swap_in<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        batch: &mut SwapBatch,
    ) -> Result<()> {
        let table = std::mem::replace(&mut batch.in_table, owl_store::SlotTable::new(Vec::new()));
        batch.in_table = device
            .swap_all_ranks(
                self.bank.world().max(1),
                owl_iface::contract::SwapDir::In,
                &batch.plan.in_pieces,
                table,
            )
            .await?;
        Ok(())
    }

    /// 同一 rank 上同时发 In(prev) / Out(next)，不同批的槽互不相交。
    async fn run_swap_pair<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        next: &mut SwapBatch,
        prev: &mut SwapBatch,
    ) -> Result<()> {
        let world = self.bank.world().max(1);
        if !device.supports_swap_begin() {
            // CPU/mock 面没有分离式 swap：回退顺序 Out 再 In，语义不变。
            let out_table =
                std::mem::replace(&mut next.out_table, owl_store::SlotTable::new(Vec::new()));
            next.out_table = device
                .swap_all_ranks(
                    world,
                    owl_iface::contract::SwapDir::Out,
                    &next.plan.out_pieces,
                    out_table,
                )
                .await?;
            let in_table =
                std::mem::replace(&mut prev.in_table, owl_store::SlotTable::new(Vec::new()));
            prev.in_table = device
                .swap_all_ranks(
                    world,
                    owl_iface::contract::SwapDir::In,
                    &prev.plan.in_pieces,
                    in_table,
                )
                .await?;
            return Ok(());
        }
        let mut out_table =
            std::mem::replace(&mut next.out_table, owl_store::SlotTable::new(Vec::new()));
        let mut in_table =
            std::mem::replace(&mut prev.in_table, owl_store::SlotTable::new(Vec::new()));
        for rank in 0..world {
            let wo = device.swap_rank_begin(
                rank,
                owl_iface::contract::SwapDir::Out,
                &next.plan.out_pieces[rank],
                out_table,
            )?;
            let wi = device.swap_rank_begin(
                rank,
                owl_iface::contract::SwapDir::In,
                &prev.plan.in_pieces[rank],
                in_table,
            )?;
            let (ro, ri) = tokio::join!(wo, wi);
            out_table = owl_store::reclaim_slot_table(ro?)?;
            in_table = owl_store::reclaim_slot_table(ri?)?;
        }
        next.out_table = out_table;
        prev.in_table = in_table;
        Ok(())
    }

    fn commit_swap_batch(bank: &mut owl_store::Store, batch: SwapBatch) -> Result<()> {
        let incoming: Vec<owl_store::ChainHash> =
            batch.plan.incoming.iter().map(|(h, _)| *h).collect();
        bank.commit_swap_kv(&batch.plan.out, &incoming, batch.out_table, batch.in_table)?;
        Ok(())
    }

    /// **idle 会话整链前缀下沉宿主**（ABA 242K 的 B 准入前置）。
    ///
    /// 与 `evict_cold_sessions` 的区别：这里**不丢内容**，只把
    /// `s.block_hashes` 对应的设备块搬到宿主，释放设备槽给 B；会话账、
    /// block_hashes、GDN 快照都保留。A3 的 `plan_prefix_reuse` 会用
    /// Host 占位 + `pending_loads` 回灌。
    pub(crate) async fn offload_idle_session_prefix<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
        max_blocks: Option<usize>,
        protect: &[owl_store::ChainHash],
    ) -> Result<usize> {
        let ledger0 = self.kv_ledger_brief();
        let hashes: Vec<owl_store::ChainHash> = match self.bank.session_opt(session_id) {
            Some(s) if !s.block_hashes.is_empty() => s.block_hashes.clone(),
            _ => return Ok(0),
        };
        if max_blocks.is_some() {
            // 配对律：先卸快照侧，再卸 KV 尾；只卸 KV 会让尾快照成孤儿。
            self.offload_session_snaps(device, session_id).await?;
        }
        // **从链尾精确卸载**：调用方只要 `max_blocks` 就只搬尾部这么多；
        // None = 整链（旧入口）。前缀/头部保留，下一次仍可从根连续复用。
        let hashes = match max_blocks {
            Some(n) if n < hashes.len() => {
                let tail = *hashes.last().expect("hashes 非空");
                let mut tail_blocks = self.bank.tail_device_blocks(tail, n);
                tail_blocks.reverse();
                if tail_blocks.is_empty() {
                    return Ok(0);
                }
                tail_blocks
            }
            _ => hashes,
        };
        // 活跃会话的链永远进保护面：即使这次是搬 idle 会话，宿主让位/
        // swap 兜底也不能反手把正在服务的会话块踢掉。
        let mut protect_eff: Vec<owl_store::ChainHash> = protect.to_vec();
        for sid in ingress
            .active_session_ids()
            .into_iter()
            .chain(ingress.queued_session_ids())
        {
            if let Some(s) = self.bank.session_opt(sid) {
                protect_eff.extend(s.block_hashes.iter().copied());
            }
        }
        protect_eff.sort_unstable();
        protect_eff.dedup();
        let protect = protect_eff.as_slice();
        // 宿主满时先落盘，别让 plan 的 Exhausted 兜底把冷 KV 直接 drop。
        let _ = self
            .spill_host_kv_for_offload(ingress, hashes.len(), &hashes)
            .await?;
        let plan = match self.bank.plan_kv_offload_blocks_scoped(&hashes, protect) {
            Ok(p) => p,
            Err(owl_store::StoreError::Exhausted(why)) => {
                // **swap 语义**：宿主只剩请求 B 的前缀时，不能 drop B。
                // A 设备 ↔ B 宿主按批换绑；engine 用临时宿主块破环。
                let n = self
                    .swap_pending_host_prefix(device, ingress, &hashes, protect, max_blocks)
                    .await?;
                if n > 0 {
                    self.sync_pool_account(ingress)?;
                    owl_shared::log_warn!(
                        "store",
                        "idle offload 改为 swap:session={session_id:#x} 换出 {} 块 / 换入请求前缀 {} 块（{why}）",
                        n,
                        n
                    );
                    return Ok(n);
                }
                return Err(ModelError::Msg(format!(
                    "idle offload 计划失败(session {session_id:#x}): {why}"
                )));
            }
            Err(e) => {
                return Err(ModelError::Msg(format!(
                    "idle offload 计划失败(session {session_id:#x}): {e}"
                )));
            }
        };
        if plan.blocks.is_empty() {
            return Ok(0);
        }
        let plan_blocks = plan.blocks.len();
        let (blocks, pieces, table) = (plan.blocks, plan.pieces, plan.table);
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
                if let Err(ae) = self.bank.abort_offload(&blocks) {
                    owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                }
                return Err(e);
            }
        };
        let n = self.bank.commit_offload(&blocks, table)?;
        self.sync_pool_account(ingress)?;
        // 下沉后对账：树上 slot=None 的条目必须真有 Host 或 Disk 内容。
        // 清理幽灵，避免下一次召回才炸在 `回灌前置`。
        let ghosts = self.bank.reconcile_host_presence()?;
        if ghosts > 0 {
            owl_shared::log_warn!(
                "store",
                "idle offload 后对账:摘掉 {ghosts} 个无 Host/Disk 内容的树幽灵"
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
        owl_shared::log_info!(
            "store",
            "idle offload:session={session_id:#x} 搬 {} 块到宿主 / 腾 {} 页（保留 block_hashes + 快照）",
            n,
            self.bank.slots_free()
        );
        owl_shared::log_debug!(
            "kv-move",
            "idle-offload session={session_id:#x} plan_blocks={} committed={} | {} -> {}",
            plan_blocks,
            n,
            ledger0,
            self.kv_ledger_brief()
        );
        Ok(n)
    }

    /// **会话过期的唯一入口**（engine 其它模块只能调这里）。
    ///
    /// `scope` 决定保留边界；内部先做 KV+GDN 配对卸载，失败才成对 drop。
    /// 返回 `(dropped_units, freed_pages)`；`Whole` 的 dropped 记 1 个会话。
    pub(crate) async fn expire_session<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
        scope: crate::running::ExpireScope,
    ) -> Result<(usize, usize)> {
        match scope {
            crate::running::ExpireScope::Whole => {
                let free_before = self.bank.slots_free();
                // Whole = 整个 session：先配对卸载；搬不走才成对 drop。
                // 不能复用 `evict_session_pair` 的“保留锚点前缀”语义，
                // 否则 Whole 过期会留下半截会话。
                match self
                    .offload_session_assets(device, ingress, session_id)
                    .await
                {
                    Ok(n) if n > 0 => {
                        return Ok((0, self.bank.slots_free().saturating_sub(free_before)));
                    }
                    Ok(_) => {}
                    Err(e) => owl_shared::log_warn!(
                        "store",
                        "整会话配对卸载失败(session={session_id:#x})，回退成对 drop: {e}"
                    ),
                }
                self.drop_session_snapshots(device, ingress, session_id)
                    .await?;
                let _ = self
                    .evict_queued_session_cache(device, ingress, session_id)
                    .await?;
                self.close_session(session_id)?;
                self.sync_pool_account(ingress)?;
                Ok((1, self.bank.slots_free().saturating_sub(free_before)))
            }
            crate::running::ExpireScope::Above { keep_tokens } => {
                if keep_tokens == 0 {
                    let free_before = self.bank.slots_free();
                    self.evict_session_pair(device, ingress, session_id).await?;
                    return Ok((1, self.bank.slots_free().saturating_sub(free_before)));
                }
                self.evict_session_above_anchor(device, ingress, session_id, keep_tokens)
                    .await
            }
            crate::running::ExpireScope::ZeroReuse => {
                let free_before = self.bank.slots_free();
                let evicted = self
                    .evict_queued_session_cache(device, ingress, session_id)
                    .await?;
                Ok((
                    usize::from(evicted),
                    self.bank.slots_free().saturating_sub(free_before),
                ))
            }
        }
    }

    /// **快照侧配对卸载**：GPU → Host；Host/Disk 视为已卸载。
    ///
    /// `Transient` 按定义丢弃（生成段边界，不可下沉）；Durable 失败则上抛，
    /// 由调用方回退为成对 drop，绝不只卸 KV 一边。
    async fn offload_session_snaps<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        session_id: u64,
    ) -> Result<()> {
        let keys = self.bank.session_snap_keys(session_id);
        for key in keys {
            match self.bank.state_locate(key) {
                Some(owl_store::Tier::Gpu) => {
                    if self.bank.snap_durability(key) == Some(owl_store::SnapDurability::Transient)
                    {
                        self.release_snap_for_session(device, session_id, key)?;
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.transient_idle_drop", 1, file!(), line!());
                        });
                        continue;
                    }
                    let slot = device.dev.pool.snap_slot_of(key).ok_or_else(|| {
                        ModelError::Msg(format!(
                            "配对卸载:快照 {key:?} 在设备层但池内无槽(账/槽不平)"
                        ))
                    })?;
                    self.snap_offload(device, key, slot).await.map_err(|e| {
                        ModelError::Msg(format!(
                            "配对卸载:快照 {key:?} 下沉失败(session={session_id:#x}): {e}"
                        ))
                    })?;
                    device.dev.pool.snap_clear_slot(slot);
                    if let Some(pr) = device.peer.as_mut() {
                        pr.pool.snap_clear_slot(slot);
                    }
                }
                Some(owl_store::Tier::Host) | Some(owl_store::Tier::Disk) => {}
                None => {
                    return Err(ModelError::Msg(format!(
                        "配对卸载:快照 {key:?} 不在账/已丢(session={session_id:#x})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// **配对卸载**：先把该会话的 GDN 快照全部搬到 Host，再把 KV 前缀搬到
    /// Host；两边都成功才算“过期前置卸载”完成。
    ///
    /// 调用者只能在 `Ok(n>0)` 后跳过 drop；任何 Err（Transient 快照不可
    /// 下沉、宿主满、swap 失败）都表示**不能只卸一边**，回退为“KV+快照
    /// 一起 drop”。这正是 2026-12-01 用户裁决的配对律。
    async fn offload_session_assets<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
    ) -> Result<usize> {
        self.offload_session_snaps(device, session_id).await?;
        // 2) KV 侧：整条会话前缀 → Host；保留 block_hashes 以便召回。
        self.offload_idle_session_prefix(device, ingress, session_id, None, &[])
            .await
            .map_err(|e| {
                ModelError::Msg(format!(
                    "配对卸载:KV 前缀下沉失败(session={session_id:#x}): {e}"
                ))
            })
    }

    /// **其它活跃/排队 turn 正在依赖的快照键**（2026-12-02）。
    ///
    /// 快照是内容身份，可能被多个会话共享；一个 idle 会话被淘汰时，不能
    /// 顺手把另一个活跃 turn 的 `last_snap`（恢复点）或排队 turn 的布局键
    /// 逐掉。否则下一次 `snap_onload`/`set_tier` 必撞
    /// `身份未登记:快照 SnapKey(...)`，整个 turn 被弃置。
    pub(crate) fn protected_snaps_for_drop(
        &self,
        ingress: &crate::running::Ingress,
        victim_session: u64,
    ) -> std::collections::HashSet<owl_store::SnapKey> {
        let mut out = std::collections::HashSet::new();
        for a in ingress.active_slice() {
            if a.session_id == victim_session {
                continue;
            }
            out.extend(a.msg_snap_keys.iter().flatten().copied());
            out.extend(a.last_snap);
        }
        for sid in ingress.queued_session_ids() {
            if sid == victim_session {
                continue;
            }
            if let Some(s) = self.bank.session_opt(sid) {
                out.extend(s.msg_snap_keys.iter().flatten().copied());
                out.extend(s.tail_snap);
            }
        }
        out
    }

    /// 丢掉一个会话中 offset > keep_tokens 的 GDN 快照（尾删 KV 后配对清理）。
    pub(crate) async fn drop_session_snapshots_after<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
        keep_tokens: usize,
    ) -> Result<()> {
        let protect = self.protected_snaps_for_drop(ingress, session_id);
        let mut keys: Vec<owl_store::SnapKey> = Vec::new();
        if let Some(s) = self.bank.session_opt(session_id) {
            for (at, key) in s.msg_snaps.iter().zip(s.msg_snap_keys.iter()) {
                if *at > keep_tokens {
                    if let Some(k) = key {
                        keys.push(*k);
                    }
                }
            }
            if let (Some(at), Some(k)) = (s.tail_at, s.tail_snap) {
                if at > keep_tokens {
                    keys.push(k);
                }
            }
        }
        for key in keys {
            if protect.contains(&key) {
                continue;
            }
            if self.bank.state_locate(key).is_none() {
                // 布局键可能已被前一次下沉/替换出账；幂等跳过，不能
                // 因“已经不在账”把整个 KV 尾回收卡死。
                continue;
            }
            self.release_snap_for_session(device, session_id, key)?;
        }
        Ok(())
    }

    /// 丢掉一个会话的全部 GDN 快照（配对清理的 GDN 半边）。
    pub(crate) async fn drop_session_snapshots<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
    ) -> Result<()> {
        let protect = self.protected_snaps_for_drop(ingress, session_id);
        for key in self.bank.session_snap_keys(session_id) {
            if protect.contains(&key) {
                continue;
            }
            if self.bank.state_locate(key).is_none() {
                continue;
            }
            self.release_snap_for_session(device, session_id, key)?;
        }
        Ok(())
    }

    /// 会话当前链尾的内容身份（压力淘汰用；`None` = 不足一整块/不在树上）。
    pub(crate) fn session_tail_hash<D: owl_iface::contract::DeviceClient>(
        &self,
        device: &crate::running::DeviceSet<D>,
        id: u64,
    ) -> Option<owl_store::ChainHash> {
        let s = self.bank.session_opt(id)?;
        let page = device.dev.pool.geom.page.max(1);
        let full = s.tokens.len() / page;
        if full == 0 {
            return None;
        }
        let tags =
            crate::img_evict::block_tags_pos(s.tokens.len(), page, &s.img_spans, &s.positions);
        self.bank.tail_hash_tagged(&s.tokens, full, &tags)
    }

    /// **H5 空转整理节拍**（Idle pump 计数；每 N 拍问一次）。
    ///
    /// **要不要整理由 store 回答**（2026-11-16 裁决，`runtime.idle_compact`
    /// 键已删）：低水位才触发、补到高水位；余量健康时目标恒 0 ⇒ 空转不做
    /// 任何搬运。这里只负责"到点了吗 + 把目标交给执行臂"。
    pub(crate) fn idle_tick<D: owl_iface::contract::DeviceClient>(
        &mut self,
        hk: &mut crate::housekeeping::Housekeeping,
        device: &crate::running::DeviceSet<D>,
        boot: &crate::running::BootCtx,
    ) -> owl_store::StoreResult<Option<(usize, usize, usize)>> {
        if !hk.note_idle_pump() {
            return Ok(None);
        }
        let p = owl_store::PressurePolicy::new();
        let signals = self.pressure_signals(device, boot)?;
        let slots = p.idle_pool_slots(signals.pool_total_pages, signals.pool_free_pages);
        let (mut host_kv, mut host_snap) = p.host_targets(&signals);
        if host_kv > 0 || host_snap > 0 {
            if hk.host_pressure_due(p.host_interval()) {
                hk.mark_host_pressure();
            } else {
                host_kv = 0;
                host_snap = 0;
            }
        }
        Ok((slots > 0 || host_kv > 0 || host_snap > 0).then_some((slots, host_kv, host_snap)))
    }

    /// **保留快照锚点，只回收锚点之后的 KV 尾巴/分支**（T4）。
    ///
    /// 有持久快照的 idle 会话不能整链清：`[0, at)` 的 KV + `at` 边界快照
    /// 是一份可复用的精确前缀。这里只做：
    ///
    /// 1. 丢掉 `at` 之后的 GDN 快照；
    /// 2. 从会话自己的 tail 向锚点裁（`truncate_session_tail`，最多到 `at`）；
    /// 3. 用 `prune_session_to_depth` 把同一会话的**其他分支**也削到 `at`；
    /// 4. 落账并返回 `(实丢块数, 腾出设备页数)`。
    ///
    /// `at == 0` 或没有持久快照 = 调用方走整对淘汰。
    async fn evict_session_above_anchor<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
        at: usize,
    ) -> Result<(usize, usize)> {
        if at == 0 {
            return Ok((0, 0));
        }
        // **先卸载，后 drop**（2026-12-01 用户裁决）：先把该会话设备前缀
        // 搬到 host/disk；只要搬动成功，链和 GDN 快照都保留，绝不在这里
        // 直接 truncate。只有 host/disk 都无路可走时才回退旧 drop 路径。
        let free_before_offload = self.bank.slots_free();
        match self
            .offload_session_assets(device, ingress, session_id)
            .await
        {
            Ok(n) if n > 0 => {
                let freed = self.bank.slots_free().saturating_sub(free_before_offload);
                owl_shared::log_info!(
                    "store",
                    "过期前置卸载:session={session_id:#x} 搬 {n} 块到宿主/盘，腾 {freed} 页；保留 KV+快照，不 drop"
                );
                return Ok((0, freed));
            }
            Ok(_) => {}
            Err(e) => {
                owl_shared::log_warn!(
                    "store",
                    "过期前置卸载失败(session={session_id:#x})，回退 drop: {e}"
                );
            }
        }
        let page = device.dev.pool.geom.page.max(1);
        if !at.is_multiple_of(page) {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "evict_session_above_anchor: session={session_id:#x} 锚点 {at} 非页对齐(page={page})"
                ),
            });
        }
        let free_before = self.bank.slots_free();
        self.drop_session_snapshots_after(device, ingress, session_id, at)
            .await?;
        let tail = self.session_tail_hash(device, session_id);
        let kv_tokens = tail
            .map(|t| self.bank.chain_blocks(t).len() * page)
            .unwrap_or(0);
        let mut dropped = 0usize;
        if kv_tokens > at {
            dropped += self
                .bank
                .truncate_session_tail(session_id, at, page, tail)?;
        }
        // 同一会话可能有多条叶；自己的 tail 只覆盖一条，其他分支也要
        // 削到锚点深度。`keep_blocks` 是绝对块深，`prune_branch` 遇共享/
        // 活跃引用会自然停手，不会越过锚点。
        dropped += self
            .bank
            .prune_session_to_depth(session_id, at / page, usize::MAX)?;
        self.sync_pool_account(ingress)?;
        let freed = self.bank.slots_free().saturating_sub(free_before);
        Ok((dropped, freed))
    }

    /// **淘汰排队会话的旧前缀**（零复用补丁；2026-11-27 210k 死锁）。
    ///
    /// 与 [`Self::evict_cold_sessions_for_admission`] 的区别：那边把“排队 turn
    /// 的会话”一律当 busy 排除；但同一 session id 可能已经被客户端换成了一条
    /// **完全不复用旧前缀**的新 prompt（首图内容变 ⇒ `cached=0`）。此时旧链
    /// 对本次请求没有价值，继续保护它只会让准入永远凑不够槽。
    ///
    /// 只在该会话没有活跃 turn 时调用；调用方必须确认新 prompt 与旧会话的
    /// 公共前缀不足一页（`cached_tokens` 是提交时估值，可能为 0 但实际仍有
    /// 8k 盘上前缀；按 token 公共前缀复核，避免误丢可复用面）。
    async fn evict_queued_session_cache<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
    ) -> Result<bool> {
        if ingress
            .turns
            .active
            .iter()
            .any(|a| a.session_id == session_id)
        {
            return Ok(false);
        }
        // **本次 queued prompt 真正命中的会话前缀必须在保护面**（2026-12-03）。
        // 旧路径只按“叫 ZeroReuse”就清当前会话；但准入算不出/低估 cached 时，
        // 会把明明可复用的 49k 前缀当成零复用整链丢掉。这里按 token 公共
        // 前缀复核：≥ 一页就拒绝 zero-reuse，让上层走其它淘汰/排队路径。
        let page = device.dev.pool.geom.page.max(1);
        if let Some(t) = ingress
            .turns
            .queue
            .iter()
            .find(|t| t.session_id == session_id)
        {
            if let Some(s) = self.bank.session_opt(session_id) {
                let common = s
                    .tokens
                    .iter()
                    .zip(t.prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common >= page {
                    owl_shared::log_warn!(
                        "store",
                        "拒绝 zero-reuse:session={session_id:#x} 与新 prompt 公共前缀 {common} tok ≥ 一页({page})"
                    );
                    return Ok(false);
                }
            }
        }
        // 零复用只是“对本次 prompt 不复用”，不代表资产该丢；先尝试配对
        // 下沉。成功则两边都留在 Host，失败才进入成对清理。
        match self
            .offload_session_assets(device, ingress, session_id)
            .await
        {
            Ok(n) if n > 0 => return Ok(false),
            Ok(_) => {}
            Err(e) => {
                owl_shared::log_warn!(
                    "store",
                    "zero-reuse 配对下沉失败(session={session_id:#x})，回退成对清理: {e}"
                );
            }
        }
        // KV 要清 ⇒ 该会话的 GDN 快照也一起清（配对律：快照单独留下没有 KV
        // 可组合 = 不可复用垃圾）。
        for key in self.bank.session_snap_keys(session_id) {
            self.release_snap_for_session(device, session_id, key)?;
        }
        let free_before = self.bank.slots_free();
        // **保留会话账本身**：只清旧历史/链游标（start 仍按同一 session id
        // 走 `plan_fresh` 的 rebase；直接 close 会让 start 报“会话账缺失”）。
        self.bank.reset_session_for_rebuild(session_id)?;
        // **整会话所有分支**（T4）：只看 `session_tail_hash` 会停在分叉点，
        // 共享设备前缀永远不变叶 —— 真机 = “淘汰 1 个会话，腾 0 页”。
        let dropped = self.bank.prune_session(session_id, usize::MAX)?;
        self.sync_pool_account(ingress)?;
        let freed = self.bank.slots_free().saturating_sub(free_before);
        owl_shared::log_warn!(
            "store",
            "准入兜底：排队会话 {session_id:#x} 新请求零复用 ⇒ 淘汰旧前缀 {dropped} 块 / 腾 {freed} 页（free {free_before}→{}）",
            self.bank.slots_free()
        );
        Ok(true)
    }

    /// **成对淘汰一个会话的 KV + GDN 快照**（2026-11-27 用户裁决）。
    ///
    /// 为什么必须成对：KV 单独存在、GDN 快照全死 = 不可复用垃圾；
    /// 快照单独存在、KV 全死同理。快照空间不足时优先整对丢掉冷会话，
    /// 一次腾出设备槽 + 快照槽 + 宿主/盘字节，而不是只逐快照把别人的 KV
    /// 变成垃圾。
    async fn evict_session_pair<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
    ) -> Result<()> {
        if ingress
            .turns
            .active
            .iter()
            .any(|a| a.session_id == session_id)
        {
            return Ok(());
        }
        let keys = self.bank.session_snap_keys(session_id);
        // **配对卸载优先**：KV + GDN 都能搬才保留；不能搬就一起 drop。
        match self
            .offload_session_assets(device, ingress, session_id)
            .await
        {
            Ok(n) if n > 0 => {
                owl_shared::log_info!(
                    "store",
                    "配对过期前置卸载:session={session_id:#x} KV+快照已下沉，跳过 drop"
                );
                return Ok(());
            }
            Ok(_) => {}
            Err(e) => {
                owl_shared::log_warn!(
                    "store",
                    "配对过期前置卸载失败(session={session_id:#x})，回退成对 drop: {e}"
                );
            }
        }
        // **部分配对淘汰**（2026-11-27 用户裁决）：有持久快照边界时只丢
        // `at` 之后的快照与 KV 尾，保留 [0, at) 的可复用前缀 + 锚点；
        // 不再“一有压力就整会话全丢”。只有 at == 0 / KV 已空才整对清。
        let persistent = self.session_evict_anchor(session_id);
        let current_len = self
            .bank
            .session_opt(session_id)
            .map(|s| s.tokens.len())
            .unwrap_or(0);
        if let Some((at, _)) = persistent {
            // `at == current_len` = 锚点就在链尾，锚点之上没有可保留的尾；
            // 卸载失败时只能成对 drop，不能拿“保留前缀”当借口不腾页。
            if at > 0 && at < current_len {
                let (dropped, freed) = self
                    .evict_session_above_anchor(device, ingress, session_id, at)
                    .await?;
                owl_shared::log_info!(
                    "store",
                    "配对淘汰(锚点):session={session_id:#x} 保留 {at} tok / 锚点，丢 {dropped} 块 KV 尾+分支 / 腾 {freed} 页 / 界外快照 {} 张",
                    keys.len()
                );
                return Ok(());
            }
        }
        self.drop_session_snapshots(device, ingress, session_id)
            .await?;
        // KV 侧整条清空；整会话过期必须连会话账一起关，不能留下
        // tokens=0 的壳（后续 LRU 会反复选中它，且快照归属会漂）。
        let _ = self
            .evict_queued_session_cache(device, ingress, session_id)
            .await?;
        self.close_session(session_id)?;
        self.sync_pool_account(ingress)?;
        if !keys.is_empty() {
            owl_shared::log_info!(
                "store",
                "配对淘汰:session={session_id:#x} 丢 {} 张 GDN 快照 + KV 前缀",
                keys.len()
            );
        }
        Ok(())
    }

    /// **配对协调器：清理空闲会话的孤儿资产**（2026-11-27 用户裁决）。
    ///
    /// 所有淘汰路径（快照替换、TTFT 保槽、宿主/盘压力、turn 收口）落账后
    /// 调这里，保证：
    /// - **无持久快照但有 KV 的会话：保留 KV**（文本会话的 Transient Tail
    ///   仍可复用；不能把 session tokens 清成 0）；
    /// - KV 已空的会话 ⇒ 剩余快照全丢；
    /// - 有快照但 KV 尾超出最后快照 ⇒ 从链尾裁到快照边界。
    ///   活跃/排队会话不参与。
    pub(crate) async fn reconcile_idle_session_pairs<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
    ) -> Result<()> {
        if device.snap_capacity() == 0 {
            return Ok(());
        }
        let page = device.dev.pool.geom.page.max(1);
        let busy: std::collections::HashSet<u64> = ingress
            .turns
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(ingress.queued_session_ids())
            .collect();
        // **有活跃/排队 turn 时，配对协调器只做“元数据清理”，不搬 idle 前缀。**
        //
        // 2026-12-01 双 3080 现场：24k 缓存命中的 decode 被同一拍里
        // `idle offload`（把另一条 120k idle 会话 1.8GB 搬到宿主）压到
        // 58.8 t/s，而冷 prefill 同上下文 106 t/s；offload/onload 与
        // decode 共用 PCIe。idle 前缀下沉本应发生在空转拍；有活跃 turn 时
        // 只保留账目/孤儿清理，容量腾位由准入路径显式决定。
        let live_turn =
            !ingress.turns.active.is_empty() || ingress.queued_session_ids().next().is_some();
        let ids: Vec<u64> = self
            .bank
            .sessions_iter()
            .map(|s| s.id)
            .filter(|id| !busy.contains(id))
            .collect();
        for sid in ids {
            let keys = self.bank.session_snap_keys(sid);
            // **状态账优先**（2026-11-27 ABA）：布局键会丢 Tail/History，
            // 但状态账里的持久快照仍能与 KV 组合。只看 `msg_snap_keys`
            // 会在 B 进场时把 A 判成“无快照”并整对淘汰。
            let snap = self.session_evict_anchor(sid);
            let tail = self.session_tail_hash(device, sid);
            let kv_tokens = tail
                .map(|t| self.bank.chain_blocks(t).len() * page)
                .unwrap_or(0);
            match snap {
                // **无持久快照 ≠ 无复用价值**（2026-11-28 ABA 242K 现场）：
                // 文本会话只有 Transient Tail 快照时，旧实现会把 KV 整对丢掉，
                // 连 session tokens 也清成 0；B 的失败准入随后把 A 变成无主
                // cache。KV 仍可按内容/会话链复用，保留它，只在 KV 已空时
                // 清孤儿快照。
                None => {
                    let has_tokens = self
                        .bank
                        .session_opt(sid)
                        .is_some_and(|s| !s.tokens.is_empty());
                    if !has_tokens && !keys.is_empty() {
                        self.evict_session_pair(device, ingress, sid).await?;
                    }
                }
                Some((0, _)) => {
                    let has_tokens = self
                        .bank
                        .session_opt(sid)
                        .is_some_and(|s| !s.tokens.is_empty());
                    if !has_tokens && !keys.is_empty() {
                        self.evict_session_pair(device, ingress, sid).await?;
                    }
                }
                Some((at, _)) => {
                    if kv_tokens > at {
                        if live_turn {
                            owl_shared::metrics::with_metrics_store(|m| {
                                m.counter_add("store.reconcile.defer_active", 1, file!(), line!());
                            });
                            continue;
                        }
                        match self.offload_session_assets(device, ingress, sid).await {
                            Ok(n) if n > 0 => continue,
                            Ok(_) => {}
                            Err(e) => {
                                // **空闲整理不得因 Transient Tail 不可下沉就
                                // 截 KV**：一截就把 66k 之后的 13k 后缀丢给
                                // 下一轮重算（3080 图像滑窗 TTFT 10s 现场）。
                                // 保留 KV+快照；真正的容量压力由 expire_session
                                // 的成对过期路径处理。
                                owl_shared::log_warn!(
                                    "store",
                                    "idle 配对卸载失败(session={sid:#x})，保留 KV 尾不裁: {e}"
                                );
                                continue;
                            }
                        }
                    } else if kv_tokens == 0 && !keys.is_empty() {
                        // 有 tokens 但链尾取不到（位置洞/链重建中）≠ 空会话；
                        // 整对淘汰会把 A 的 242K 历史清成 0。
                        let has_tokens = self
                            .bank
                            .session_opt(sid)
                            .is_some_and(|s| !s.tokens.is_empty());
                        if !has_tokens {
                            self.evict_session_pair(device, ingress, sid).await?;
                        }
                    }
                }
            }
        }
        self.sync_pool_account(ingress)?;
        Ok(())
    }

    /// **准入兜底：按完整预算腾位，不只看地板。**
    ///
    /// 旧实现只拿 `floor.floor_pages(new_ctx_tokens)` 当目标。地板只含
    /// `prompt + min(max_new, 2048)`；而准入实际校验 `ctx + max_new` 的
    /// **完整预算**。两者之间正好夹着“地板已够、完整预算仍短”的区间：
    /// 此时 `want_free <= free` 直接早退 ⇒ idle 会话一次也不淘汰 ⇒
    /// `no_memory`（2026-11-29 150K 现场：欠 319 页，floor 却已放得下）。
    ///
    /// 现在目标 = `max(floor_pages, reserved_slots)`，即本次 turn 真正要
    /// 预留的总页数；仍取绝对空闲页（不是 free + need，避免把池整空）。
    /// **按精确缺口从 idle 会话尾部卸载 KV**（2026-12-03）。
    ///
    /// 只搬 `want_free - free` 这么多尾部块；不整会话 close、不整链 prune。
    /// 调用方负责后续 `sync_pool_account`。返回实际搬运块数。
    pub(crate) async fn offload_idle_tails_until<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        want_free: usize,
        protect_session: u64,
    ) -> Result<usize> {
        let mut busy: std::collections::HashSet<u64> = ingress
            .turns
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(ingress.queued_session_ids())
            .collect();
        if protect_session != 0 {
            busy.insert(protect_session);
        }
        // 请求自己的 host/disk 前缀是待回灌资产：victim 下沉时让位
        // 只能动它之外的块。
        let protect_chains = self
            .bank
            .session_opt(protect_session)
            .map(|s| s.block_hashes.clone())
            .unwrap_or_default();
        let mut moved = 0usize;
        loop {
            let free = self.bank.slots_free();
            if free >= want_free {
                break;
            }
            let short = want_free.saturating_sub(free);
            let Some(victim) = self.bank.lru_victim_excluding(&busy) else {
                break;
            };
            busy.insert(victim);
            let n = self
                .offload_idle_session_prefix(device, ingress, victim, Some(short), &protect_chains)
                .await?;
            moved += n;
        }
        Ok(moved)
    }

    pub(crate) async fn evict_cold_sessions_for_admission<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        floor: owl_store::TurnFloor,
        new_ctx_tokens: usize,
        reserved_slots: usize,
        protect_session: u64,
    ) -> Result<bool> {
        let page = device.dev.pool.geom.page.max(1);
        let floor_pages = floor.floor_pages(new_ctx_tokens, page);
        let free = self.bank.slots_free();
        let total = self.bank.slots_total();
        let budget_pages = reserved_slots.max(floor_pages);
        let want_free = budget_pages.min(total);
        // 2026-11-27：不能再用 `session_held == 0` 提前返回。turn 收口后
        // `session_held` 会归零，但 KV 仍在 **cache 面**（可驱逐）；池满时
        // 新请求会一直 EvictThen。这里直接按 session LRU 尾删 cache。
        if want_free <= free {
            return Ok(false);
        }
        // **先下沉 idle 前缀，再考虑淘汰**：A 的 242K 链仍可复用，
        // 直接 close 会把 A3 变成冷灌。offload 失败才退回旧淘汰臂。
        {
            let mut busy: std::collections::HashSet<u64> = ingress
                .turns
                .active
                .iter()
                .map(|a| a.session_id)
                .chain(ingress.queued_session_ids())
                .collect();
            // **请求者自己的会话不能被自己腾位回收**：删除轮/位置洞轮的
            // cached 估值可能偏低，若把它当 idle LRU victim，正好把待复用
            // 前缀整链丢掉 ⇒ 下一轮 cold prefill。
            if protect_session != 0 {
                busy.insert(protect_session);
            }
            let protect_chains = self
                .bank
                .session_opt(protect_session)
                .map(|s| s.block_hashes.clone())
                .unwrap_or_default();
            loop {
                let short = want_free.saturating_sub(self.bank.slots_free());
                if short == 0 {
                    return Ok(false);
                }
                let Some(victim) = self.bank.lru_victim_excluding(&busy) else {
                    break;
                };
                busy.insert(victim);
                match self
                    .offload_idle_session_prefix(
                        device,
                        ingress,
                        victim,
                        Some(short),
                        &protect_chains,
                    )
                    .await
                {
                    Ok(n) if n > 0 => {
                        self.sync_pool_account(ingress)?;
                        if self.bank.slots_free() >= want_free {
                            owl_shared::log_warn!(
                                "store",
                                "准入兜底:idle 尾段下沉 session={victim:#x} 搬 {} 页（free {free}→{}）",
                                n,
                                self.bank.slots_free()
                            );
                            return Ok(true);
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        owl_shared::log_warn!(
                            "store",
                            "idle 尾段下沉失败(session={victim:#x},继续): {e}"
                        );
                    }
                }
            }
        }
        let (n, pages) = self
            .evict_cold_sessions(device, ingress, want_free, protect_session)
            .await;
        if n == 0 {
            return Ok(false);
        }
        self.sync_pool_account(ingress)?;
        owl_shared::log_warn!(
            "store",
            "准入兜底：淘汰最冷空闲会话 {n} 个 / 腾 {pages} 页\
             （地板 {floor_pages} 页 / 完整预算 {budget_pages} 页，free {free}→{}）",
            self.bank.slots_free()
        );
        Ok(true)
    }

    /// **整会话淘汰到自由页目标**（原始算法 §30/§32；2026-11-16）。
    ///
    /// 次序（每淘汰一个会话）：
    /// 1. 先取**链尾身份**（关账后会话账里就取不到了）；
    /// 2. `close_session` —— 还双链引用 + 快照归属降 `Extra`（内容仍在树上）；
    /// 3. `prune_branch(tail, 整链块数)` —— **从叶向内**逐掉引用为 1 的
    ///    缓存独占块（别的会话还在用的共享前缀引用 > 1，自动停住）。
    ///
    /// 返回 `(会话数, 腾出的池页数)`。活跃/排队会话不参与；淘汰失败只
    /// WARN 并拉黑该候选（不静默、不死循环 —— 压力路径不能把 turn 拖死）。
    ///
    /// **2026-11-27 用户裁决**：LRU 只作用于 **session**；选中冷会话后，
    /// 块必须**从链尾向内**删，保留从根开始的连续前缀（下一轮仍可复用）。
    /// 只有目标 >= 整条链时才 close 整个会话；不允许从链头开始删（那会把
    /// 后半段全变成不可复用垃圾）。
    pub(crate) async fn evict_cold_sessions<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        want_free: usize,
        protect_session: u64,
    ) -> (usize, usize) {
        let mut busy: std::collections::HashSet<u64> = ingress
            .turns
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(ingress.queued_session_ids())
            .collect();
        if protect_session != 0 {
            busy.insert(protect_session);
        }
        let page = device.dev.pool.geom.page.max(1);
        let free0 = self.bank.slots_free();
        let mut evicted = 0usize;
        while self.bank.slots_free() < want_free {
            let Some(victim) = self.bank.lru_victim_excluding(&busy) else {
                break; // 只剩忙会话 ⇒ 压力只能由后续 turn 自行消化
            };
            busy.insert(victim);
            // **先配对卸载，后任何 drop**：KV + GDN 都能搬走就保留资产，
            // 不在这里裁尾；搬不动才进入下面的旧 drop 臂。
            match self.offload_session_assets(device, ingress, victim).await {
                Ok(n) if n > 0 => {
                    if self.bank.slots_free() >= want_free {
                        break;
                    }
                    continue;
                }
                Ok(_) => {}
                Err(e) => {
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:配对卸载失败(session={victim:#x})，回退锚点/Tail drop: {e}"
                    );
                }
            }
            // **已经在 Host/Disk 的整条前缀不是“可 drop 的缓存”**。
            // `offload_idle_session_prefix` 对全在宿主/盘的会话返回 0；
            // 旧路径把 0 当失败，继续走 `expire_session`，把树里的 234 块
            // 整段清掉（B2 回灌现场）。这里先看会话是否还有设备块：
            // 没有 ⇒ 跳过该 victim，保留内容，换下一个。
            let has_device = self
                .bank
                .session_opt(victim)
                .map(|s| {
                    s.block_hashes.iter().any(|h| {
                        matches!(self.bank.carrier_of(*h), Ok(owl_store::Carrier::Device(_)))
                    })
                })
                .unwrap_or(false);
            if !has_device {
                owl_shared::log_debug!(
                    "kv-move",
                    "evict-cold skip session={victim:#x}: 无设备块（前缀已在 Host/Disk）"
                );
                continue;
            }
            // **有持久快照的 idle 会话**：只回收到锚点，保留 [0, at) +
            // 锚点快照；锚点之后的多叶分支交给 `prune_session_to_depth`。
            // 旧实现见 `device_span == 0` 直接跳过，或在设备尾上盲删 KV
            // 越过锚点，都会让“有快照”变成“不可腾”。
            if let Some((at, _)) = self.session_evict_anchor(victim) {
                let free_before = self.bank.slots_free();
                let current_len = self
                    .bank
                    .session_opt(victim)
                    .map(|s| s.tokens.len())
                    .unwrap_or(0);
                // 卸载失败时必须真的还设备页：锚点若在链尾，就以本次
                // 缺口反推 keep_tokens（而不是拿“锚点在尾”当不腾页的
                // 借口）。卸载成功时前面已经 return，不会走到这里。
                let page = device.dev.pool.geom.page.max(1);
                let need = want_free.saturating_sub(self.bank.slots_free());
                let current_blocks = current_len / page;
                let keep_blocks = current_blocks.saturating_sub(need);
                let keep_tokens = keep_blocks.saturating_mul(page);
                let at = at.min(keep_tokens);
                let scope = if at == 0 {
                    crate::running::ExpireScope::Whole
                } else {
                    crate::running::ExpireScope::Above { keep_tokens: at }
                };
                let res = self
                    .expire_session(device, ingress, victim, scope)
                    .await
                    .map(|_| ());
                if let Err(e) = res {
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:锚点会话 {victim:#x} 回收失败（继续下一个）：{e}"
                    );
                    continue;
                }
                if let Err(e) = self.sync_pool_account(ingress) {
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:锚点会话 {victim:#x} 落账失败（继续下一个）：{e}"
                    );
                    continue;
                }
                let freed = self.bank.slots_free().saturating_sub(free_before);
                if freed > 0 {
                    evicted += 1;
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:有锚点 idle 会话 {victim:#x} 锚点={} tok ⇒ 回收尾/分支，腾 {freed} 页（free {}）",
                        at,
                        self.bank.slots_free()
                    );
                }
                continue;
            }
            let Some(tail) = self.session_tail_hash(device, victim) else {
                // **无链尾不等于空会话**（2026-11-28 ABA 242K 现场）：
                // 会话账仍有 tokens/历史，但旧实现直接 close ⇒ session 被清成
                // history=0，KV 留在 cache 且无 owner；随后准入仍失败，A 的
                // 内容身份也丢了。空会话才 close；非空且无持久快照 ⇒
                // **先解引用再 prune**（T2：块表引用不释放，树节点永远 refs>1）。
                let empty = self
                    .bank
                    .session_opt(victim)
                    .is_none_or(|s| s.tokens.is_empty());
                if empty {
                    let _ = self.drop_session_snapshots(device, ingress, victim).await;
                    if let Err(e) = self.close_session(victim) {
                        owl_shared::log_warn!(
                            "session",
                            "压力缓解:关空会话 {victim:#x} 失败（继续下一个）：{e}"
                        );
                    }
                    evicted += 1;
                    continue;
                }
                match self
                    .expire_session(
                        device,
                        ingress,
                        victim,
                        crate::running::ExpireScope::ZeroReuse,
                    )
                    .await
                    .map(|(evicted, _)| evicted > 0)
                {
                    Ok(true) => {
                        evicted += 1;
                        owl_shared::log_warn!(
                            "store",
                            "压力缓解:无链尾 idle 会话 {victim:#x} ⇒ 解引用+prune（free {}）",
                            self.bank.slots_free()
                        );
                        continue;
                    }
                    Ok(false) => continue,
                    Err(e) => {
                        owl_shared::log_warn!(
                            "store",
                            "压力缓解:idle 会话 {victim:#x} 解引用失败（继续）：{e}"
                        );
                        continue;
                    }
                }
            };
            let span = self.bank.chain_blocks(tail).len();
            if span == 0 {
                let has_tokens = self
                    .bank
                    .session_opt(victim)
                    .is_some_and(|s| !s.tokens.is_empty());
                if has_tokens {
                    if !self.bank.session_snap_keys(victim).is_empty() {
                        continue;
                    }
                    match self
                        .expire_session(
                            device,
                            ingress,
                            victim,
                            crate::running::ExpireScope::ZeroReuse,
                        )
                        .await
                        .map(|(evicted, _)| evicted > 0)
                    {
                        Ok(true) => {
                            evicted += 1;
                            owl_shared::log_warn!(
                                "store",
                                "压力缓解:断链 idle 会话 {victim:#x} ⇒ 解引用+prune（free {}）",
                                self.bank.slots_free()
                            );
                        }
                        Ok(false) => {}
                        Err(e) => owl_shared::log_warn!(
                            "store",
                            "压力缓解:idle 会话 {victim:#x} 解引用失败（继续）：{e}"
                        ),
                    }
                    continue;
                }
                let _ = self.drop_session_snapshots(device, ingress, victim).await;
                let _ = self.close_session(victim);
                evicted += 1;
                continue;
            }
            // **只削设备尾**（2026-11-27 用户裁决）：目标是腾设备槽；宿主块
            // 尾删不增加 `slots_free`，只会白丢可复用前缀（3×200K 实测：
            // A 的 6220 块在宿主，尾删 6219 后 free 仍 3987→3987）。
            // 链尾是宿主块 ⇒ 本会话对“设备槽目标”无贡献，跳过。
            let device_span = self.bank.droppable_tail_span(tail);
            if device_span == 0 {
                // **无快照 idle 会话的冷尾不可削**（2026-11-29 真机 no_memory）：
                // 旧 149K 会话仍占设备块，但尾块 refs>1/在宿主 ⇒ 常规尾删
                // 0 页。它没有持久快照可复用，压力下按“零复用旧前缀”整链
                // reset+prune；不碰 active/queued（busy 已排除）。
                match self
                    .expire_session(
                        device,
                        ingress,
                        victim,
                        crate::running::ExpireScope::ZeroReuse,
                    )
                    .await
                    .map(|(evicted, _)| evicted > 0)
                {
                    Ok(true) => {
                        evicted += 1;
                        owl_shared::log_warn!(
                            "store",
                            "压力缓解:无快照 idle 会话 {victim:#x} 尾不可削 ⇒ 整链回收（free {}）",
                            self.bank.slots_free()
                        );
                        continue;
                    }
                    Ok(false) => continue,
                    Err(e) => {
                        owl_shared::log_warn!(
                            "store",
                            "压力缓解:idle 会话 {victim:#x} 整链回收失败（继续）：{e}"
                        );
                        continue;
                    }
                }
            }
            let need = want_free.saturating_sub(self.bank.slots_free());
            let drop_target = need.min(device_span).max(1);
            let keep_blocks = span.saturating_sub(drop_target);
            let keep_tokens = keep_blocks.saturating_mul(page);
            let dropped =
                match self
                    .bank
                    .truncate_session_tail(victim, keep_tokens, page, Some(tail))
                {
                    Ok(n) => n,
                    Err(e) => {
                        owl_shared::log_warn!(
                            "store",
                            "压力缓解:会话 {victim:#x} 尾删失败（继续）：{e}"
                        );
                        continue;
                    }
                };
            if dropped == 0 {
                continue;
            }
            evicted += 1;
            if dropped >= span {
                // 整条链都删空 ⇒ 整对回收（KV + GDN 快照），不留无主快照。
                if let Err(e) = self.drop_session_snapshots(device, ingress, victim).await {
                    owl_shared::log_warn!(
                        "session",
                        "压力缓解:尾删后清快照 {victim:#x} 失败（继续）：{e}"
                    );
                }
                if let Err(e) = self.close_session(victim) {
                    owl_shared::log_warn!(
                        "session",
                        "压力缓解:尾删后关会话 {victim:#x} 失败（继续）：{e}"
                    );
                }
            } else {
                let keep_blocks = span - dropped;
                let keep_tokens = keep_blocks.saturating_mul(page);
                if let Err(e) = self
                    .drop_session_snapshots_after(device, ingress, victim, keep_tokens)
                    .await
                {
                    owl_shared::log_warn!(
                        "session",
                        "压力缓解:会话 {victim:#x} 尾删后清超界快照失败（继续）：{e}"
                    );
                }
                // 会话账已由 `truncate_session_tail` 与树一起落账；
                // 这里只清超界快照。
            }
            owl_shared::log_info!(
                "store",
                "压力缓解:会话 {victim:#x} 尾删 {dropped}/{span} 块（保留前缀 {} 块，free {}→{}）",
                span.saturating_sub(dropped),
                free0,
                self.bank.slots_free()
            );
        }
        (evicted, self.bank.slots_free().saturating_sub(free0))
    }
}
