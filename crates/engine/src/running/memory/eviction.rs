//! **淘汰域**：冷会话 / 锚点 / 排队会话 / 尾删；只出账与搬宿主。
//!
//! 方法以 `impl Memory` 分散在子模块；状态仍由父模块的 `Memory` 独占。

use super::*;

impl Memory {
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
    ) -> Result<usize> {
        let hashes: Vec<owl_store::ChainHash> = match self.bank.session_opt(session_id) {
            Some(s) if !s.block_hashes.is_empty() => s.block_hashes.clone(),
            _ => return Ok(0),
        };
        let plan = self.bank.plan_kv_offload_blocks(&hashes).map_err(|e| {
            ModelError::Msg(format!(
                "idle offload 计划失败(session {session_id:#x}): {e}"
            ))
        })?;
        if plan.blocks.is_empty() {
            return Ok(0);
        }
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
                self.bank.abort_offload(&blocks);
                return Err(e);
            }
        };
        let n = self.bank.commit_offload(&blocks, table)?;
        self.sync_pool_account(ingress)?;
        owl_shared::log_info!(
            "store",
            "idle offload:session={session_id:#x} 搬 {} 块到宿主 / 腾 {} 页（保留 block_hashes + 快照）",
            n,
            self.bank.slots_free()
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
        // 1) 快照侧：GPU → Host；已在 Host/Disk 的视为已卸载。
        let keys = self.bank.session_snap_keys(session_id);
        for key in keys {
            match self.bank.state_locate(key) {
                Some(owl_store::Tier::Gpu) => {
                    // **Transient 快照不可下沉是定义，不是失败**：它是生成段
                    // 边界，链一推进就被取代。空闲整理若因此保留整条 KV 尾，
                    // 单请求准入会被自己的旧链卡死并误报 no_memory
                    // （2026-12-01 3080 现场：106k 会话 idle 卸载反复失败）。
                    // 这里显式丢掉 Transient（它本来就没有复用价值），再继续
                    // 卸 KV 前缀；Durable 快照仍按配对律必须成功。
                    if self.bank.snap_durability(key) == Some(owl_store::SnapDurability::Transient)
                    {
                        self.drop_snap_asset_for_admit(device, key)?;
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
        // 2) KV 侧：整条会话前缀 → Host；保留 block_hashes 以便召回。
        self.offload_idle_session_prefix(device, ingress, session_id)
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
            self.drop_snap_asset_for_admit(device, key)?;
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
            self.drop_snap_asset_for_admit(device, key)?;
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
    ) -> Option<(usize, usize, usize)> {
        if !hk.note_idle_pump() {
            return None;
        }
        let p = owl_store::PressurePolicy::new();
        let signals = self.pressure_signals(device, boot);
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
        (slots > 0 || host_kv > 0 || host_snap > 0).then_some((slots, host_kv, host_snap))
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
            self.drop_snap_asset_for_admit(device, key)?;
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
            if let Some(victim) = self.bank.lru_victim_excluding(&busy) {
                match self
                    .offload_idle_session_prefix(device, ingress, victim)
                    .await
                {
                    Ok(n) if n > 0 => {
                        self.sync_pool_account(ingress)?;
                        if self.bank.slots_free() >= want_free {
                            owl_shared::log_warn!(
                                "store",
                                "准入兜底:idle 前缀下沉 session={victim:#x} 腾 {} 页（free {free}→{}）",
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
                            "idle offload 失败(session={victim:#x},继续淘汰臂): {e}"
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
