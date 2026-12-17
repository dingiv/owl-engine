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

/// 回收循环的目标口径（engine 只报目标类型/参数，策略在 store）。
#[derive(Clone, Copy)]
enum ReclaimGoal {
    /// 直接给绝对空闲页目标（压力/启动等调用方）。
    Absolute(usize),
    /// 准入兜底：目标由 store 按 floor / ctx / reserved 计算。
    Admission {
        floor: owl_store::TurnFloor,
        ctx_tokens: usize,
        reserved_slots: usize,
    },
}

impl Memory {
    /// **逐块下沉计划 + 宿主满时的让位**：store 出纯计划；Exhausted 时
    /// 向 store 要 `plan_host_relief` 并提交实际让位，再重试计划。
    /// engine 不选 victim、不算让位次序。
    pub(crate) fn plan_kv_offload_blocks_with_relief(
        &mut self,
        chains: &[owl_store::ChainHash],
        protect: &[owl_store::ChainHash],
    ) -> owl_store::StoreResult<owl_store::BlockOutPlan> {
        let mut last_err: Option<owl_store::StoreError> = None;
        for _ in 0..8 {
            match self.bank.plan_kv_offload_blocks_scoped(chains, protect) {
                Ok(mut p) => {
                    self.bank.begin_kv_offload_blocks_plan(&mut p)?;
                    return Ok(p);
                }
                Err(owl_store::StoreError::Exhausted(why)) => {
                    let mut guarded = Vec::with_capacity(chains.len() + protect.len());
                    guarded.extend_from_slice(chains);
                    guarded.extend_from_slice(protect);
                    guarded.sort_unstable();
                    guarded.dedup();
                    let plan = self.bank.plan_host_relief(chains.len(), &guarded)?;
                    if plan.is_empty() {
                        return Err(owl_store::StoreError::Exhausted(why));
                    }
                    let (kv, snap) = self.bank.commit_host_relief(&plan)?;
                    if kv == 0 && snap == 0 {
                        return Err(owl_store::StoreError::Exhausted(why));
                    }
                    owl_shared::log_info!(
                        "store",
                        "宿主让位:offload 前先逐最冷 {kv} 块 KV / {snap} 字节快照(store 计划;需 {} 槽)",
                        chains.len()
                    );
                    last_err = Some(owl_store::StoreError::Exhausted(why));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            owl_store::StoreError::Exhausted("宿主让位重试超限".into())
        }))
    }

    /// **准入兜底：淘汰最冷空闲会话**（2026-11-22 用户裁决）。
    ///
    /// 单请求只要 `ctx < max_context_length`，就不能因为 idle 会话的
    /// `session_held` 历史被拒；先按 LRU 关掉最冷空闲会话并逐掉其缓存独占块
    /// （内容真丢），把设备页还给池，再让调用方重判。活跃/排队会话不参与。
    ///
    /// 返回 `true` = 确实淘汰了会话（调用方必须重新 `bank.check`）。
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
        let ledger0 = self.bank.kv_ledger_brief();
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
                let bank = &mut self.bank;
                match crate::mem::disk_runtime::spill_kv(bank, chain, &active_sessions).await {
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
                self.bank.kv_ledger_brief()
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
            .filter(|h| self.bank.kv_host_contains(*h))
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
        bank.commit_swap(&batch.plan.out, &incoming, batch.out_table, batch.in_table)?;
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
        let ledger0 = self.bank.kv_ledger_brief();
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
        // 保护链由 store 按当前 turn 事实生成；engine 不枚举/固定 block。
        let (active_facts, queued_facts) = ingress.protect_turn_facts_for_store();
        let protect_eff =
            self.bank
                .protected_chains_for_turns(protect, &active_facts, &queued_facts, &[]);
        let protect = protect_eff.as_slice();
        // 宿主满时先落盘，别让 plan 的 Exhausted 兜底把冷 KV 直接 drop。
        let _ = self
            .spill_host_kv_for_offload(ingress, hashes.len(), &hashes)
            .await?;
        let plan = match self.plan_kv_offload_blocks_with_relief(&hashes, protect) {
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
            self.bank.kv_ledger_brief()
        );
        Ok(n)
    }

    /// **强制重建会话旧链**（准入最后兜底；保留会话账）：执行 store 计划，
    /// 清旧链/快照并重置为 fresh 起点。
    pub(crate) async fn force_rebuild_session<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        session_id: u64,
    ) -> Result<(usize, usize)> {
        let page = device.dev.pool.geom.page.max(1);
        let (active, queued) = ingress.protect_turn_facts_for_store();
        let Some(plan) = self
            .bank
            .plan_force_rebuild_step(session_id, &active, &queued)
        else {
            return Ok((0, 0));
        };
        let free_before = self.bank.slots_free();
        let changed = self
            .execute_cold_reclaim_plan(
                device,
                ingress,
                &plan,
                &active,
                &queued,
                page,
            )
            .await?;
        Ok((
            usize::from(changed),
            self.bank.slots_free().saturating_sub(free_before),
        ))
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
            match self.bank.snap_locate(key) {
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
        let signals = self.pressure_signals(device, boot)?;
        let host_due = hk.host_pressure_due(self.bank.host_pressure_interval());
        let targets = self.bank.idle_targets(&signals, host_due);
        if let Some((_, host_kv, host_snap)) = targets {
            if host_kv > 0 || host_snap > 0 {
                hk.mark_host_pressure();
            }
        }
        Ok(targets)
    }

    /// **配对协调器：清理空闲会话的孤儿资产**（engine 只执行 store 计划）。
    pub(crate) async fn reconcile_idle_session_pairs<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
    ) -> Result<()> {
        if device.snap_capacity() == 0 {
            return Ok(());
        }
        let page = device.dev.pool.geom.page.max(1);
        let (active, queued) = ingress.protect_turn_facts_for_store();
        let mut tried: Vec<u64> = Vec::new();
        loop {
            let Some(plan) = self
                .bank
                .plan_idle_reconcile_step(&active, &queued, page, &tried)
            else {
                break;
            };
            tried.push(plan.session);
            match self
                .execute_cold_reclaim_plan(device, ingress, &plan, &active, &queued, page)
                .await
            {
                Ok(_) => {}
                Err(e) => {
                    owl_shared::log_warn!(
                        "store",
                        "idle 配对协调会话 {:#x} 失败（继续下一位）：{e}",
                        plan.session
                    );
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
        let page = device.dev.pool.geom.page.max(1);
        let (active, queued) = ingress.protect_turn_facts_for_store();
        let mut tried: Vec<u64> = Vec::new();
        let mut moved = 0usize;
        loop {
            let Some(owl_store::ColdReclaimStep::OffloadIdleTail {
                session,
                max_blocks,
                protect_chains,
            }) = self.bank.plan_idle_tail_offload_step(
                want_free,
                protect_session,
                &active,
                &queued,
                page,
                &tried,
            )
            else {
                break;
            };
            tried.push(session);
            match self
                .offload_idle_session_prefix(
                    device,
                    ingress,
                    session,
                    Some(max_blocks),
                    &protect_chains,
                )
                .await
            {
                Ok(n) => moved += n,
                Err(e) => owl_shared::log_warn!(
                    "store",
                    "idle 尾段下沉失败(session={session:#x},继续下一位): {e}"
                ),
            }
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
        let (evicted, pages, changed) = self
            .run_cold_reclaim(
                device,
                ingress,
                ReclaimGoal::Admission {
                    floor,
                    ctx_tokens: new_ctx_tokens,
                    reserved_slots,
                },
                protect_session,
            )
            .await;
        if changed {
            self.sync_pool_account(ingress)?;
            owl_shared::log_warn!(
                "store",
                "准入兜底：store 回收计划执行 {evicted} 个会话 / 变更释放 {pages} 页（free→{}）",
                self.bank.slots_free()
            );
        }
        Ok(changed)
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
        let (evicted, freed, _) = self
            .run_cold_reclaim(
                device,
                ingress,
                ReclaimGoal::Absolute(want_free),
                protect_session,
            )
            .await;
        (evicted, freed)
    }

    /// **store 出计划、engine 执行的统一回收循环**。
    async fn run_cold_reclaim<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        goal: ReclaimGoal,
        protect_session: u64,
    ) -> (usize, usize, bool) {
        let page = device.dev.pool.geom.page.max(1);
        let free0 = self.bank.slots_free();
        let mut evicted = 0usize;
        let mut changed = false;
        let (active, queued) = ingress.protect_turn_facts_for_store();
        let mut offload_tried: Vec<u64> = Vec::new();
        let mut reclaim_tried: Vec<u64> = Vec::new();
        loop {
            let step = match goal {
                ReclaimGoal::Absolute(want_free) => self.bank.plan_cold_reclaim_step(
                    want_free,
                    protect_session,
                    &active,
                    &queued,
                    page,
                    &offload_tried,
                    &reclaim_tried,
                ),
                ReclaimGoal::Admission {
                    floor,
                    ctx_tokens,
                    reserved_slots,
                } => self.bank.plan_admission_reclaim_step(
                    floor,
                    ctx_tokens,
                    reserved_slots,
                    protect_session,
                    &active,
                    &queued,
                    page,
                    &offload_tried,
                    &reclaim_tried,
                ),
            };
            let Some(step) = step else { break };
            match step {
                owl_store::ColdReclaimStep::OffloadIdleTail {
                    session,
                    max_blocks,
                    protect_chains,
                } => {
                    offload_tried.push(session);
                    match self
                        .offload_idle_session_prefix(
                            device,
                            ingress,
                            session,
                            Some(max_blocks),
                            &protect_chains,
                        )
                        .await
                    {
                        Ok(n) => {
                            if n > 0 {
                                changed = true;
                                owl_shared::log_debug!(
                                    "store",
                                    "压力缓解:idle 尾段下沉 session={session:#x} {n} 块（free {}→{}）",
                                    free0,
                                    self.bank.slots_free()
                                );
                            }
                        }
                        Err(e) => owl_shared::log_warn!(
                            "store",
                            "压力缓解:idle 尾段下沉失败（继续下一位；session={session:#x}）: {e}"
                        ),
                    }
                }
                owl_store::ColdReclaimStep::ReclaimSession(plan) => {
                    reclaim_tried.push(plan.session);
                    let before = self.bank.slots_free();
                    match self
                        .execute_cold_reclaim_plan(device, ingress, &plan, &active, &queued, page)
                        .await
                    {
                        Ok(true) => {
                            evicted += 1;
                            changed = true;
                            let freed = self.bank.slots_free().saturating_sub(before);
                            if freed > 0 {
                                owl_shared::log_info!(
                                    "store",
                                    "压力缓解:回收会话 {:#x} 腾 {freed} 页（free {}→{}）",
                                    plan.session,
                                    before,
                                    self.bank.slots_free()
                                );
                            }
                        }
                        Ok(false) => {}
                        Err(e) => owl_shared::log_warn!(
                            "store",
                            "压力缓解:会话 {:#x} 回收失败（继续下一位）：{e}",
                            plan.session
                        ),
                    }
                }
            }
        }
        (evicted, self.bank.slots_free().saturating_sub(free0), changed)
    }

    /// **执行 store 给出的会话回收计划**：只做 I/O/落账，不做取舍。
    pub(crate) async fn execute_cold_reclaim_plan<D: owl_iface::contract::DeviceClient>(
        &mut self,
        device: &mut crate::running::DeviceSet<D>,
        ingress: &crate::running::Ingress,
        plan: &owl_store::ColdSessionReclaimPlan,
        active: &[owl_store::ProtectTurnFact],
        queued: &[owl_store::ProtectTurnFact],
        page: usize,
    ) -> Result<bool> {
        let sid = plan.session;
        if plan.try_offload {
            match self.offload_session_assets(device, ingress, sid).await {
                Ok(n) if n > 0 => return Ok(true),
                Ok(_) => {}
                Err(e) => {
                    owl_shared::log_warn!(
                        "store",
                        "压力缓解:配对卸载失败(session={sid:#x})，回退 store 回收计划: {e}"
                    );
                }
            }
        }
        let mut changed = false;
        for op in &plan.fallback {
            match op {
                owl_store::ColdReclaimOp::DropSnaps { after_tokens } => {
                    let keys =
                        self.bank
                            .plan_session_snap_drop_keys(sid, *after_tokens, active, queued);
                    for key in keys {
                        self.release_snap_for_session(device, sid, key)?;
                        changed = true;
                    }
                }
                owl_store::ColdReclaimOp::TruncateTail {
                    keep_tokens,
                    tail,
                } => {
                    let dropped =
                        self.bank
                            .truncate_session_tail(sid, *keep_tokens, page, *tail)?;
                    if dropped > 0 {
                        changed = true;
                    }
                }
                owl_store::ColdReclaimOp::PruneToDepth { keep_blocks } => {
                    self.bank
                        .prune_session_to_depth(sid, *keep_blocks, usize::MAX)?;
                    changed = true;
                }
                owl_store::ColdReclaimOp::ResetForRebuild => {
                    self.bank.reset_session_for_rebuild(sid)?;
                    changed = true;
                }
                owl_store::ColdReclaimOp::PruneAll => {
                    self.bank.prune_session(sid, usize::MAX)?;
                    changed = true;
                }
                owl_store::ColdReclaimOp::Close => {
                    self.close_session(sid)?;
                    changed = true;
                }
                owl_store::ColdReclaimOp::FinishTailReclaim => {
                    let cleanup = self.bank.plan_session_tail_cleanup(sid, active, queued);
                    for key in cleanup.drop_snaps {
                        self.release_snap_for_session(device, sid, key)?;
                        changed = true;
                    }
                    if cleanup.close {
                        self.close_session(sid)?;
                        changed = true;
                    }
                }
            }
        }
        Ok(changed)
    }

}
