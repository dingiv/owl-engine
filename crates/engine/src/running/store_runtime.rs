//! **Store 运行域**：StoreHook 分派 + 容量/快照/回灌编排。
//!
//! 这里刻意不是 `Memory` 的方法：`store_hook` 与 `pool_housekeeping` 存在
//! 互相调用，必须由同一个中介对象持有全部运行引用，才能避免“Engine 上
//! 两个方法互相回调”的环。状态仍归 Memory / DeviceSet / Ingress / Telemetry，
//! 本对象只持短生命周期借用。

use super::*;

pub(crate) struct StoreRuntime<'a, D: DeviceClient> {
    pub(crate) boot: &'a BootCtx,
    pub(crate) ingress: &'a mut Ingress,
    pub(crate) memory: &'a mut Memory,
    pub(crate) device: &'a mut DeviceSet<D>,
    pub(crate) telemetry: &'a mut Telemetry,
    #[cfg(test)]
    pub(crate) fault_drop_capture_victim: &'a mut bool,
}

impl<'a, D: DeviceClient> StoreRuntime<'a, D> {
    /// **store 唯一入口**（会话生命周期按 session 收敛）。
    ///
    /// 纪律：engine **生产位置**不直接调 `plan_need` / `plan_onload` / `snap_*`；
    /// 先构造 [`StoreHook`]，由本函数统一走 `plan → apply` 与记账。
    /// 会话召回/过期只有一个入口：
    /// - `Recall`（KV 链 + GDN 快照同 session 一起回灌）；
    /// - `Release` / `Maintain` 负责生命周期与压力整理；
    /// - `Acquire::Capacity` 只做容量保洁；`Acquire::State::Slot` 只做 capture 选槽。
    pub(crate) async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome> {
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add(&format!("store.hook.{}", hook.label()), 1, file!(), line!());
        });
        match hook {
            StoreHook::Acquire(a) => self.store_acquire(a).await,
            StoreHook::Release(r) => self.store_release(r).await,
            StoreHook::Maintain(m) => self.store_maintain(m).await,
            StoreHook::Recall(r) => self.recall_session(r).await,
        }
    }

    async fn store_acquire(&mut self, acquire: Acquire) -> Result<StoreOutcome> {
        match acquire {
            Acquire::Capacity { need, protect } => {
                match need.why {
                    owl_store::NeedWhy::Admit | owl_store::NeedWhy::Grow => {}
                    other => {
                        return Err(ModelError::EngineInvariant {
                            what: format!(
                                "store_hook: Acquire::Capacity 只接 Admit/Grow，收到 {other:?}"
                            ),
                        });
                    }
                }
                let applied = self
                    .pool_housekeeping_scoped(need, &[], true, protect)
                    .await?;
                Ok(StoreOutcome {
                    applied,
                    ..StoreOutcome::default()
                })
            }
            Acquire::State(StateAcquire::Slot { key }) => {
                // capture 路径：快照按统一优先级入队，不按活跃会话点名保护。
                let slot = self.store_state_slot(key, &[], false, false).await?;
                Ok(StoreOutcome {
                    state_slot: slot,
                    ..StoreOutcome::default()
                })
            }
        }
    }

    /// **状态腿就位**（原 H7 三段直呼）：Gpu 直接命中；Host/Disk 先找槽再回灌。
    /// 返回的槽号经 `StoreOutcome.state_slot` 交给调用方。
    async fn store_state_resident(&mut self, key: owl_store::SnapKey) -> Result<StoreOutcome> {
        let slot = match self.memory.state_locate(key) {
            Some(owl_store::Tier::Gpu) => {
                let slot = self.snap_device_slot(key)?;
                // 使用即触达(store 出序的真源)
                self.memory.bank.touch_snap(key);
                slot
            }
            Some(owl_store::Tier::Host) => {
                let slot = self
                    .store_state_slot(key, &[key], true, true)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.memory.snap_onload(self.device, key, slot).await?;
                slot
            }
            Some(owl_store::Tier::Disk) => {
                // **S6**:盘 → 宿主 → 设备(两跳);读回后层账回 Host,再走 Host 分支
                let rel = &mut self.memory.bank;
                crate::mem::disk_runtime::fill_snap(rel, key).await?;
                let slot = self
                    .store_state_slot(key, &[key], true, true)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.memory.snap_onload(self.device, key, slot).await?;
                slot
            }
            None => return Err(ModelError::Msg(format!("快照 {key:?} 不在账(已被逐出)"))),
        };
        Ok(StoreOutcome {
            state_slot: Some(slot),
            ..StoreOutcome::default()
        })
    }

    /// **设备层快照槽 + TP peer 镜像校验**（2026-12-03）。
    ///
    /// 快照内容由 `swap_all_ranks` 同时写到两个 rank，索引也必须同刻对齐。
    /// 真机出现过 dev 有槽、peer 漏记 ⇒ `begin_dev` 在 peer 上以
    /// “快照不在设备槽”整发 500。这里在召回入口做**显式对账**：
    /// - peer 缺索引：补记同槽（内容镜像写入，索引漏记）；
    /// - peer 索引指向别的槽：账已分叉，响亮拒（不猜）。
    fn snap_device_slot(&mut self, key: owl_store::SnapKey) -> Result<u32> {
        let slot = self.device.dev.pool.snap_slot_of(key).ok_or_else(|| {
            ModelError::Msg(format!("快照 {key:?} 账在设备层但池里找不到槽(账目不平)"))
        })?;
        if let Some(pr) = self.device.peer.as_mut() {
            match pr.pool.snap_slot_of(key) {
                Some(peer_slot) if peer_slot == slot => {}
                Some(peer_slot) => {
                    return Err(ModelError::Msg(format!(
                        "快照 {key:?} 设备槽分叉:rank0={slot} peer={peer_slot}(先对账)"
                    )));
                }
                None => {
                    pr.pool.snap_place(slot, key);
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("store.snap.peer_slot_repaired", 1, file!(), line!());
                    });
                    owl_shared::log_warn!(
                        "store",
                        "快照 {key:?} peer 槽索引缺失，已按 rank0 槽 {slot} 补齐(内容由双 rank swap 写入)"
                    );
                }
            }
        }
        Ok(slot)
    }

    /// **快照槽选择**（原 `spec::snap_ensure_slot`）：池满时先问 store 的
    /// 同一张容量票（`plan_capacity`），把“谁走、去宿主还是磁盘”的判据
    /// 收回收敛点；池只做 key→槽物理映射。
    ///
    /// 为什么要循环：设备快照不能直连磁盘（层级律要求 GPU → Host → Disk）。
    /// 宿主满时第一张票可能只把**宿主里的冷快照**挪到盘（腾宿主位），
    /// 设备槽要下一拍才空出来；因此最多重试 3 次（搬盘 → 设备下沉 → 取槽）。
    pub(crate) async fn store_state_slot(
        &mut self,
        key: owl_store::SnapKey,
        extra_snaps: &[owl_store::SnapKey],
        allow_supersede: bool,
        // **TTFT 红线**（2026-12-21 实测）：「capture 新快照」绝不允许在 prefill
        // 关键路径上做「旧快照 159MiB D2H 下沉宿主」—— `srv.swap.out.put` 在冷
        // 宿主块上是 3~6 秒（页错误），把 TTFT 从 0.17s 拉到 6.2s。capture 是
        // 加速面：腾不出槽就**直接丢一张旧快照**（零 I/O）或跳过本次捕获。
        // restore 路径（要恢复的快照必须落槽）仍允许下沉。
        allow_offload: bool,
    ) -> Result<Option<u32>> {
        use crate::state::SnapSlotPick;
        let active = self.ingress.active_turn().ok();
        let session_id = active
            .map(|a| a.session_id)
            .unwrap_or(owl_store::policy::NO_SESSION);
        let (turn_id, active_last_snap) = active.map(|a| (a.id, a.last_snap)).unwrap_or((0, None));
        let mut active_sessions = self.ingress.active_session_ids();
        active_sessions.extend(self.ingress.queued_session_ids());
        if session_id != owl_store::policy::NO_SESSION {
            active_sessions.push(session_id);
        }
        active_sessions.sort_unstable();
        active_sessions.dedup();
        // **Snap 票**：快照设备槽也进同一本 ReservationLedger（turn 生命周期）。
        // 无活跃 turn（测试/纯 store 路径）⇒ 不发；正常 capture/restore 都有 turn。
        if let Ok(act) = self.ingress.active_turn() {
            self.memory.bank.reserve_snap_for_turn(act.id)?;
        }
        // 只保护**本次操作正在载入的 key**（不是活跃会话的特权）：
        // 其余快照全部进入统一优先级队列。
        let mut protect = extra_snaps.to_vec();
        for key in [
            self.memory.bank.latest_tail_snap(),
            self.memory.bank.latest_persistent_snap(),
        ]
        .into_iter()
        .flatten()
        .chain(
            self.ingress
                .idle_session_snap_anchors(self.memory, self.device),
        ) {
            if !protect.contains(&key) {
                protect.push(key);
            }
        }
        // A3：所有 active turn 的 last_snap 都是硬恢复点。
        for a in self.ingress.active_slice() {
            if let Some(key) = a.last_snap {
                if !protect.contains(&key) {
                    protect.push(key);
                }
            }
        }
        // **活跃会话的整套快照都是硬面**：不只 last_snap。旧实现只保一张，
        // 同会话的 msg/tail 锚点会被当冷快照踢掉，下一轮复用面直接归零。
        let mut active_snap_keys: Vec<owl_store::SnapKey> = Vec::new();
        for sid in &active_sessions {
            if let Some(sess) = self.memory.bank.session_opt(*sid) {
                active_snap_keys.extend(sess.msg_snap_keys.iter().flatten().copied());
                active_snap_keys.extend(sess.tail_snap);
            }
        }
        for a in self.ingress.active_slice() {
            active_snap_keys.extend(a.last_snap);
        }
        active_snap_keys.sort_unstable();
        active_snap_keys.dedup();
        for k in &active_snap_keys {
            if !protect.contains(k) {
                protect.push(*k);
            }
        }
        // **硬面**（绝不丢）：本次要恢复的键 + 活跃 turn/session 的全部快照。
        let mut hard: Vec<owl_store::SnapKey> = vec![key];
        hard.extend_from_slice(extra_snaps);
        hard.extend_from_slice(&active_snap_keys);
        // 遍历全部槽位（而不是固定 3 次）：每个候选只试一次，被硬面或
        // 失败钉住的进入 `protect`，下一次 `snap_victim_order` 自然会跳过它。
        let cap = self.device.snap_capacity().max(1);
        for _ in 0..cap.saturating_mul(2).saturating_add(4) {
            // **唯一 API**:受害者由 store 的 `select_snap_victim` 决定
            // （活跃会话/保护键在 store 内硬排除，顺序也只有 store 一套）；
            // engine 只做 key→槽物理映射，不再本地排序或 LRU 兜底。
            let next_victim =
                self.memory.bank.select_snap_victim(key, &protect, &active_sessions)?;
            let order: Vec<owl_store::SnapKey> = next_victim.into_iter().collect();
            let Some(pick) = self.device.dev.pool.snap_pick_slot(key, &order) else {
                return Ok(None);
            };
            match pick {
                SnapSlotPick::Hit(slot) | SnapSlotPick::Free(slot) => return Ok(Some(slot)),
                SnapSlotPick::Victim(_, victim) => {
                    #[cfg(test)]
                    if *self.fault_drop_capture_victim {
                        *self.fault_drop_capture_victim = false;
                        if let Err(e) =
                            self.memory
                                .drop_snap_asset_for_admit(self.device, victim, false)
                        {
                            owl_shared::log_warn!("test", "故障注入:删 capture victim 失败: {e}");
                        }
                    }
                    // **硬面**：本次恢复键 / 活跃 turn 的恢复点 —— 换下一个候选。
                    if hard.contains(&victim) {
                        if !protect.contains(&victim) {
                            protect.push(victim);
                        }
                        continue;
                    }
                    // A3：池内 LRU 兜底可能越过 store 序，先看 Turn 硬 pin。
                    let pinned = self.memory.bank.snap_has_any_turn_holder(victim);
                    if pinned {
                        let current_last = turn_id != 0 && active_last_snap == Some(victim);
                        if allow_supersede && current_last && victim != key {
                            self.memory
                                .release_snap_for_turn(self.device, turn_id, victim)?;
                        } else {
                            // 旧 turn 的 pin：capture 路径跳过；restore 路径换候选。
                            owl_shared::log_debug!(
                                "store",
                                "快照槽满:跳过 Turn pin {victim:?}（{key:?}）"
                            );
                            if !allow_supersede {
                                return Ok(None);
                            }
                            if !protect.contains(&victim) {
                                protect.push(victim);
                            }
                            continue;
                        }
                    }
                    // 池内 LRU 兜底可能越过 store 序；保护面是最后一道闸。
                    if protect.contains(&victim) {
                        // **单并发 / 一槽语义（2026-11-30）**：新 Tail 是下一轮
                        // follow-up 的唯一复用点；Tail capture/restore 允许回收
                        // 旧 Tail / 消息锚点（先保内容下沉，失败才丢）。
                        let superseded =
                            allow_supersede && victim != key && !extra_snaps.contains(&victim);
                        if superseded {
                            owl_shared::log_warn!(
                                "store",
                                "快照槽满:Tail 捕获回收保护面 {victim:?}（{key:?}）"
                            );
                            let used0 = self.device.snap_used();
                            self.memory
                                .displace_snap_for_admit(self.device, session_id, victim)
                                .await?;
                            self.memory
                                .reconcile_idle_session_pairs(self.device, self.ingress)
                                .await?;
                            if self.device.snap_used() < used0 {
                                continue;
                            }
                            // 无进展 ⇒ 落到下面的强制丢弃（不再空转）。
                        } else {
                            owl_shared::log_debug!(
                                "store",
                                "快照槽满:跳过非 Tail 捕获 {key:?}（保护面 {victim:?}）"
                            );
                            return Ok(None);
                        }
                    }
                    // **P0-2**:不再走“只搬 host、失败就 drop”的旁路；
                    // 用状态腿的同一张票（snap_bytes = 一条快照）。
                    let used0 = self.device.snap_used();
                    let snap_bytes = self.memory.snap_file_bytes();
                    if snap_bytes > 0 && allow_offload {
                        let applied = self
                            .pool_housekeeping(
                                owl_store::Need {
                                    slots: 0,
                                    snap_bytes,
                                    host_kv_slots: 0,
                                    host_snap_slots: 0,
                                    why: owl_store::NeedWhy::Grow,
                                },
                                extra_snaps,
                                true,
                            )
                            .await?;
                        let progress =
                            applied.snap_offloaded + applied.snap_spilled + applied.snap_dropped;
                        if progress > 0 && self.device.snap_used() < used0 {
                            continue;
                        }
                    }

                    // **先保内容，再丢**（2026-11-27 ABA 修复）：Durable 快照
                    // 先尝试下沉宿主；失败才真丢。capture 路径不做（见 `allow_offload`）。
                    if allow_offload {
                        self.memory
                            .displace_snap_for_admit(self.device, session_id, victim)
                            .await?;
                        self.memory
                            .reconcile_idle_session_pairs(self.device, self.ingress)
                            .await?;
                        if self.device.snap_used() < used0 {
                            continue;
                        }
                    }

                    // **强制腾位**（2026-12-04 用户裁决）：单请求资源够就必须
                    // 服务 —— 加速面搬不动（盘配额到顶 / 软 holder 释放无进展）
                    // 时丢这张旧快照，绝不让"槽位挤兑"变成 500。
                    match self
                        .memory
                        .drop_snap_asset_for_admit(self.device, victim, true)
                    {
                        Ok(()) => {
                            owl_shared::log_warn!(
                                "store",
                                "快照槽挤兑 ⇒ 强制丢弃旧快照 {victim:?}（为恢复 {key:?} 腾位）"
                            );
                        }
                        Err(e) => {
                            owl_shared::log_warn!(
                                "store",
                                "快照槽挤兑 ⇒ 强制丢弃 {victim:?} 失败(换候选): {e}"
                            );
                            if !protect.contains(&victim) {
                                protect.push(victim);
                            }
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    async fn store_release(&mut self, release: Release) -> Result<StoreOutcome> {
        let turn = release.turn;
        // ── H3：链登记（两种终局都发）────────────────────────────
        // **Abort 也发**(2026-11-03):客户端中断时 KV 里已经有 `[0, fed)`
        // 的真内容,它的内容身份必须进树 —— 否则下一个同前缀请求按内容
        // 寻址命中 0 ⇒ 整段重算(真机实测 5850 tok 白算 2.39 s)。
        // 账源由 `exec/turn_end.rs::ledger_written` 在调本钩子前写好
        // (中断路径已把"已写入"写回会话账)。
        // 盘索引/空转拍仍只给 TurnEnd:中断路径要便宜。
        if release.publish && self.device.paged() {
            self.memory.publish_turn_chain(
                self.device,
                self.boot,
                release.session,
                turn,
                release.kind,
            )?;
        }
        // ── H3b：盘索引 / 空转拍（只给正常收尾）─────────────────
        if release.kind == ReleaseKind::TurnEnd {
            // **S6.1：盘上链索引**（内容可能还没溢写 ⇒ boot 按内容截断）。
            // 会话账此刻仍在（turn 终局不再抹账）。
            if self.device.paged() && self.memory.bank.disk_enabled() {
                let toks = self
                    .memory
                    .bank
                    .session_opt(release.session)
                    .map(|s| s.tokens.clone())
                    .unwrap_or_default();
                if !toks.is_empty() {
                    let tags = self
                        .memory
                        .bank
                        .session_opt(release.session)
                        .map(|s| {
                            crate::img_evict::block_tags_pos(
                                s.tokens.len(),
                                self.device.page1(),
                                &s.img_spans,
                                &s.positions,
                            )
                        })
                        .unwrap_or_default();
                    crate::mem::disk_runtime::write_chain_index(
                        &mut self.memory.bank,
                        &toks,
                        &tags,
                        self.device.page(),
                    )
                    .await?;
                }
                // **S6.2 主动落盘**:turn 收口只**登记**(2026-11-01 收尾)——
                // 真正落盘挪到空转拍。理由:一次配额写 2400 MiB 是 5 s 量级,
                // 挂在收口上直接变成 agent 的尾延迟;而空转拍没有人在等回包。
                // 会话 tokens 在空转拍仍可取(会话未出表),不影响链取址。
                let tags = self
                    .memory
                    .bank
                    .session_opt(release.session)
                    .map(|s| {
                        crate::img_evict::block_tags_pos(
                            s.tokens.len(),
                            self.device.page1(),
                            &s.img_spans,
                            &s.positions,
                        )
                    })
                    .unwrap_or_default();
                self.telemetry
                    .hk
                    .arm_kv_checkpoint(release.session, toks, tags);
            }
            // **索引暂存排空**：正常 prefill 的末边界已清空；这里兜底
            // abort/短轮 —— 必须在 `release_turn_table` 之前采，物理页还在。
            if self.boot.cfg.knobs.index_probe {
                let n_pending = self.telemetry.sel.pending_index_len();
                let pending = self.telemetry.sel.take_index_pending();
                if !pending.is_empty() {
                    owl_shared::log_debug!("idx", "turn 收口排空索引暂存:{n_pending} 块");
                    self.memory
                        .collect_index_for_blocks(self.device, self.telemetry, self.boot, &pending)
                        .await?;
                }
            }
        }

        // ── H6：表/引用归零（会话账留着；只还设备表） ----------------------
        {
            let r = self.memory.release_turn_table(release.session);
            match (release.kind, r) {
                (_, Ok(())) => {}
                // 正常收尾：表释放失败 = turn 失败（当前 complete 语义）
                (ReleaseKind::TurnEnd, Err(e)) => return Err(e),
                // 弃置：只 WARN，不能让一次表释放失败挡住后面的 GDN/N4 收尾
                (ReleaseKind::Abort, Err(e)) => {
                    owl_shared::log_warn!("session", "弃置 turn 释放设备表失败: {e}");
                }
            }
        }

        // ── DFlash2 pending tap：正常终局补 encode，中断路径丢弃 ──────
        // 必须先于 N4：短轮（首 token 后立刻完成）的 concat 根块此时仍挂在
        // Turn(t) 名下；drain 会 encode 并释放根块。正常终局不能 discard：
        // 前缀缓存下一轮会命中这段 token，草稿 KV 缺写无法再补。
        let pending = match release.kind {
            ReleaseKind::TurnEnd => self.device.drain_pending_dflash_all().await,
            ReleaseKind::Abort => self.device.discard_pending_dflash_all().await,
        };
        if let Err(e) = pending {
            owl_shared::log_warn!("dflash", "turn {turn} 收尾:pending tap 处理失败: {e}");
        }

        // ── 归属下行（会话恒活 ⇒ Session(s)） ----------------------------
        self.device.set_ctx_after_turn(release.session);

        // ── N4：池清点 + 未归还清单 + 兜底释放 + trim ---------------------
        // **先交还 eager 档的瞬态输出**(2026-10-28):那批块是 plan 自己持有的
        // 句柄(要到下一步开头才回收);若让 N4 兼底释放先跑(它会把借出登记
        // 删掉并真 free),下一 turn 头部就会对同一批 id 双 free —— 实测
        // `幽灵归还 —— 账上无 id 的在借登记`,第二次请求必失败(与量化方案
        // 无关;F16 档同形)。捕获档里这个调用是 no-op(输出槽由图持有)。
        if let Err(e) = self.device.dev.graphs.release_eager_outputs().await {
            owl_shared::log_warn!("store", "turn {turn} 交还 eager 输出失败(继续收尾): {e}");
        }
        if let Some(peer) = self.device.peer.as_mut() {
            if let Err(e) = peer.graphs.release_eager_outputs().await {
                owl_shared::log_warn!(
                    "store",
                    "turn {turn} peer 交还 eager 输出失败(继续收尾): {e}"
                );
            }
        }
        // **先抽干解释器块池**（2026-12-15 定谳）：池 `give_back` 入池的块在 store
        // 块账上仍算 `Turn(t)` 在借，而下面的 N4 兜底按归属清扫会把它们**真 free**
        // ⇒ 池的空闲表留下已死 id（下一 turn/下一 chunk 取出来写 = `DeadBlock` 或
        // 静默脏数据）。池的生命周期只由池自己决定：先真 free，再清点/清扫。
        if let Err(e) = self.device.dev.drain_interp_pool().await {
            owl_shared::log_warn!("store", "turn {turn} 收尾:抽干解释器块池失败: {e}");
        }
        if let Some(peer) = self.device.peer.as_mut() {
            if let Err(e) = peer.drain_interp_pool().await {
                owl_shared::log_warn!("store", "turn {turn} 收尾:抽干 peer 解释器块池失败: {e}");
            }
        }
        self.memory.n4_report_unreturned(turn)?;
        let force = self
            .memory
            .n4_force_release(self.ingress, self.device, turn)
            .await;
        match (release.kind, force) {
            (_, Ok(())) => {}
            (ReleaseKind::TurnEnd, Err(e)) => return Err(e),
            (ReleaseKind::Abort, Err(e)) => {
                owl_shared::log_warn!("store", "N4/Release(Abort) 失败(继续收尾): {e}");
                return Ok(StoreOutcome::default());
            }
        }
        // **池缓存回收**（2026-10-20 §23.9）：`RELEASE_THRESHOLD=∞` ⇒ turn 内
        // 的峰值缓存**永不**还 OS（peer 侧实测 3.3 GiB 长期挂着，长 prefill
        // 因此提前撞 `vram-hard-budget`）。turn 收尾清一次：块账不变，
        // 只把"已 free 的缓存页"还给驱动。
        let freed = self.device.trim_pools().await;
        // 让**紧随其后的 Idle 出口**再清一次：turn 收尾路径里还有一批
        // 大额临时块是在 TurnEnd 之后才 free 的（实测 peer 3.0 GiB）。
        self.telemetry.hk.expire_trim();
        for (rank, r) in freed {
            match r {
                Ok(0) => {}
                Ok(n) => owl_shared::log_info!(
                    "store",
                    "池缓存回收:turn {turn} rank{rank} 释放 {:.1} MiB(已 free 的池页还给驱动)",
                    n as f64 / 1048576.0
                ),
                // 收尾路径的可失败调用：如实 WARN（不静默；也不升级为 turn 失败 ——
                // 显存多占一点不影响正确性，下一 turn 的压力旁路还会再试）
                Err(e) => {
                    owl_shared::log_warn!("store", "池缓存回收失败(turn {turn} rank{rank}): {e}")
                }
            }
        }
        // **宿主快照块回补**：turn 已收尾，这里没有首 token 在等；每次只补
        // 两块，避免把 1.2 GiB 的落页成本一次塞进尾延迟。
        if release.kind == ReleaseKind::TurnEnd {}
        Ok(StoreOutcome::default())
    }

    /// **后场维护**：Idle 的状态腿目标由宿主余位补；Pressure 只带显式 snap_bytes。
    async fn store_maintain(&mut self, maintain: Maintain) -> Result<StoreOutcome> {
        // Idle 面没有客户端在等，把宿主落页成本前置到这里。
        if matches!(maintain, Maintain::Idle(_)) {
            // 空转拍对账：树账说 Host/Disk、实际都没有的幽灵条目先清掉，
            // 避免下一次 `drop_host_*` 继续按“宿主副本缺失”告警。
            match self.memory.bank.reconcile_host_presence() {
                Ok(0) => {}
                Ok(n) => owl_shared::log_info!(
                    "store",
                    "宿主树账对账:清掉 {n} 个无 Host/Disk 内容的幽灵条目"
                ),
                Err(e) => owl_shared::log_warn!("store", "宿主树账对账失败(继续): {e}"),
            }
            match self.memory.bank.reconcile_snapshot_layers(true) {
                Ok((repaired, fixed)) if repaired + fixed > 0 => owl_shared::log_info!(
                    "store",
                    "快照三层账对账:补登记 {repaired} 条 / 改层或出账 {fixed} 条"
                ),
                Ok(_) => {}
                Err(e) => owl_shared::log_warn!("store", "快照三层账对账失败(继续): {e}"),
            }
            // **离树孤儿结算**：空转拍是安全点 —— 盘上还留着已离树块的副本，
            // 出账并把文件交给待删队列（下一次溢写/关停时真正 unlink）。
            if let Err(e) = self.memory.settle_disk_orphans() {
                owl_shared::log_warn!("store", "离树孤儿结算失败(继续): {e}");
            }
            let removed = self.memory.host.flush_disk().await;
            if removed > 0 {
                owl_shared::log_debug!(
                    "store",
                    "待删盘文件清理:{removed} 个（离树孤儿 / 盘层逐出）"
                );
            }
        }
        let need = match maintain {
            Maintain::Idle(slots) => {
                // 状态腿目标 = 一条快照（宿主有位才要；宿主关/满时给 0，
                // 不产生永远凑不够的 deny）。
                //
                // **TTFT 红线（2026-12-21）**：这条目标会让 engine 在单线程泵里
                // 做 159 MiB device→host 拷贝。实测 `srv.swap.out.put`
                // p50=5.0s / p99=12.4s（pageable 冷页缺页）⇒ 下一请求 TTFT
                // +5~12s。修在**分配侧**：`HostBlock::zeroed` 现在立刻用
                // `MADV_POPULATE_WRITE` 落实页（159 MiB 9 ms），拷贝回归
                // memcpy 速度；不牺牲 Idle 下沉这项设计能力。
                let snap_bytes = if self.memory.bank.snap_host_free_slots()? > 0 {
                    self.memory.snap_file_bytes()
                } else {
                    0
                };
                owl_store::Need {
                    slots,
                    snap_bytes,
                    host_kv_slots: 0,
                    host_snap_slots: 0,
                    why: owl_store::NeedWhy::Idle,
                }
            }
            Maintain::Pressure { slots, snap_bytes } => owl_store::Need {
                slots,
                snap_bytes,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: owl_store::NeedWhy::Pressure,
            },
            Maintain::HostPressure {
                kv_slots,
                snap_slots,
            } => owl_store::Need::host(kv_slots, snap_slots),
        };
        let applied = self.pool_housekeeping(need, &[], true).await?;
        Ok(StoreOutcome {
            applied,
            ..StoreOutcome::default()
        })
    }
}

impl<'a, D: DeviceClient> StoreRuntime<'a, D> {
    /// **会话召回唯一入口**：KV 链 + GDN 快照按同一 session 一起就位。
    ///
    /// 先快照后 KV：任一快照不可用 ⇒ 整个召回显式失败，不把 KV 单独拉进
    /// 设备形成“KV 有、GDN 无”的半截资产。
    async fn recall_session(
        &mut self,
        req: crate::mem::store_hook::RecallRequest,
    ) -> Result<StoreOutcome> {
        let mut state_slot = None;
        if let Some(key) = req.snap {
            state_slot = self.store_state_resident(key).await?.state_slot;
        }
        let mut loaded_blocks = 0usize;
        if !req.blocks.is_empty() {
            let out = self
                .store_load(LoadRequest {
                    session: req.session,
                    turn: req.turn,
                    blocks: req.blocks,
                })
                .await?;
            loaded_blocks = out.loaded_blocks;
        }
        Ok(StoreOutcome {
            loaded_blocks,
            state_slot,
            ..StoreOutcome::default()
        })
    }

    /// **前缀命中回灌**（原 H4 双旁路）：槽不足先问 store，再一条命令搬 N 块，
    /// 最后把新槽写回会话块表。
    async fn store_load(&mut self, req: LoadRequest) -> Result<StoreOutcome> {
        if req.blocks.is_empty() {
            return Ok(StoreOutcome::default());
        }
        let t_stage = std::time::Instant::now();
        let ledger0 = {
            let k = self.memory.bank.kv_stats();
            format!(
                "free={} tree={} host={} disk={} evicted={}",
                k.slots_free,
                k.cached_blocks,
                k.host_blocks,
                self.memory.bank.kv_disk_resident_count(),
                k.evicted
            )
        };
        let chains: Vec<owl_store::ChainHash> =
            req.blocks.iter().map(|(_, chain)| *chain).collect();
        // 盘上的块先读回宿主(盘 → 设备要两跳;判据与账都在 store)
        //
        // **分相计时**(2026-11-01 P1 回灌提速):整链回灌的天花板在哪一段 ——
        // 盘→宿主(读+拷贝) / plan / swap(主机→设备) / commit。每次 ≥64 块打一行,
        // 千块级回灌的调优全靠这三个数。
        // **窗口式回灌**(2026-11-01 P1 提速):整链一次性回灌时,
        // ① 盘→宿主是每块一次线程跳(0.96 GB/s)、② pinned staging 一次
        // `cudaHostAlloc` 要 2 GiB 级(~1.3 s/rank)、③ peak 宿主/显存都顶满。
        // 切成窗口后:staging 只有 `W × block_bytes`,第一次分配后**池内复用**,
        // 读盘走批量口,三笔一起降。W 取 1024 块(≈512 MiB/rank 档)。
        // 死代码豁免(2026-11-02 clippy 清理):盘→宿主回灌的分段宽度档位;批量并行读上线后
        // 由 `disk_io::read_blocks` 内部定窗,这里留作对照/回归的显式口径。
        #[allow(dead_code)]
        const LOAD_WINDOW_BLOCKS: usize = 1024;
        let need_slots = chains.len();
        let block_bytes = self.device.block_bytes();
        let load_bytes = need_slots
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Msg("Load Grant: 字节溢出".into()))?;
        // **Load / Temp 票**（同一本 ReservationLedger）：
        // - Load = 回灌块占用的设备槽；consume 标记已兑现；
        // - Temp = 本次回灌的周转额度；turn 收尾统一归还。
        // 两者都不进 ActiveFloor 的 KV 准入面（`Rel::reserved_slots` 按 kind 过滤）。
        let load_grant = self.memory.bank.reserve_load(req.turn, need_slots)?;
        self.memory
            .bank
            .consume_capacity(load_grant.id, need_slots, load_bytes)?;
        let temp_grant = self
            .memory
            .bank
            .reserve_temp(req.turn, need_slots, load_bytes)?;
        self.memory
            .bank
            .consume_capacity(temp_grant.id, need_slots, load_bytes)?;
        let mut applied = owl_store::Applied::default();
        // 设备槽先腾够：`Need.slots` 是需求，`plan_capacity` 会按当前 free 折算缺口。
        if self.memory.slots_free() < need_slots {
            // **本批待回灌链必须进保护面**：腾设备槽时若按默认“可启动队列”
            // 保护面，计划会把本批宿主块挑成 victim（Host/Disk/Drop），
            // 随后的 `plan_onload` 必撞 `身份未登记:块 … 不在宿主层`。
            let mut active_sessions = self.ingress.active_session_ids();
            active_sessions.extend(self.ingress.queued_session_ids());
            active_sessions.sort_unstable();
            active_sessions.dedup();
            let protect = owl_store::Protected {
                chains: chains.clone(),
                snaps: Vec::new(),
                active_sessions,
            };
            applied = self
                .pool_housekeeping_scoped(
                    owl_store::Need::kv(need_slots, owl_store::NeedWhy::Grow),
                    &[],
                    true,
                    Some(protect),
                )
                .await?;
        }
        // **腾位之后再回填**（2026-11-30 盘层现场）：`pool_housekeeping` 可能
        // 把本批块降级到 Disk/Host；先回填再腾位会让 `plan_onload` 读到已
        // 被搬走的宿主块。这里在设备槽腾够后重新把盘上/被降级的块拉回宿主。
        let t_fill = std::time::Instant::now();
        let filled =
            crate::mem::disk_runtime::fill_kv_window(&mut self.memory.bank, &chains).await?;
        if filled == 0 {
            // 全在宿主/设备 ⇒ 走老口(它还会 touch 盘副本,保持 LRU 语义)
            crate::mem::disk_runtime::ensure_host_resident(&mut self.memory.bank, &chains).await?;
        }
        let d_fill = t_fill.elapsed();
        // **回灌前置硬校验**（不把 store 的 Unknown 当控制流）：
        // 盘→宿主/腾位之后，本批每个身份都必须真的在宿主层；否则宁可
        // 在这里带块名失败，也不让 `plan_onload` 在半途留下不完整账。
        if let Some(missing) = chains.iter().find(|c| !self.memory.bank.host_contains(**c)) {
            return Err(ModelError::Msg(format!(
                "回灌前置:块 {missing:?} 不在宿主层（本批 {} 块；腾位/回填后仍缺失）",
                chains.len()
            )));
        }
        let t_plan = std::time::Instant::now();
        let (cs, new_slots, pieces, table) = {
            let mut plan = None;
            for attempt in 0..3 {
                match self.memory.bank.plan_onload(&chains) {
                    Ok(p) => {
                        plan = Some((p.chains, p.slots, p.pieces, p.table));
                        break;
                    }
                    Err(owl_store::StoreError::Exhausted(_)) if attempt < 2 => {
                        // 计划后、真正分配前被同拍并发 turn 吃掉了槽：
                        // 先按精确缺口从 idle 尾部卸载，再走 store 的普通腾位，
                        // 然后重试。只搬差多少，不整会话 close。
                        let _ = self
                            .memory
                            .offload_idle_tails_until(
                                self.device,
                                self.ingress,
                                chains.len(),
                                req.session,
                            )
                            .await?;
                        self.memory.sync_pool_account(self.ingress)?;
                        let mut active_sessions = self.ingress.active_session_ids();
                        active_sessions.extend(self.ingress.queued_session_ids());
                        active_sessions.sort_unstable();
                        active_sessions.dedup();
                        let protect = owl_store::Protected {
                            chains: chains.clone(),
                            snaps: Vec::new(),
                            active_sessions,
                        };
                        self.pool_housekeeping_scoped(
                            owl_store::Need::kv(chains.len(), owl_store::NeedWhy::Grow),
                            &[],
                            false,
                            Some(protect),
                        )
                        .await?;
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            plan.ok_or_else(|| ModelError::EngineInvariant {
                what: format!("回灌计划槽不足:批 {} 块，二次腾位后仍无槽", chains.len()),
            })?
        };
        let d_plan = t_plan.elapsed();
        let t_swap = std::time::Instant::now();
        let table = match self
            .device
            .swap_all_ranks(
                self.memory.world().max(1),
                owl_iface::contract::SwapDir::In,
                &pieces,
                table,
            )
            .await
        {
            Ok(t) => t,
            Err(e) => {
                if let Err(ae) = self.memory.bank.abort_onload(&cs, &new_slots) {
                    owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                }
                return Err(e);
            }
        };
        let slots = self.memory.bank.commit_onload(&cs, &new_slots, table)?;
        let d_swap = t_swap.elapsed();
        let loaded_blocks = cs.len();
        let moved_bytes = loaded_blocks * self.device.block_bytes();
        if loaded_blocks >= 64 {
            let gbs = |b: usize, d: std::time::Duration| {
                if d.as_secs_f64() > 0.0 {
                    b as f64 / d.as_secs_f64() / 1e9
                } else {
                    0.0
                }
            };
            owl_shared::log_info!(
                "store",
                "回灌 {loaded_blocks} 块 / {:.0} MiB:盘→宿主 {:.0} ms({:.2} GB/s) · \
                 plan {:.0} ms · 宿主→设备 {:.0} ms({:.2} GB/s) · 合计 {:.0} ms",
                moved_bytes as f64 / 1048576.0,
                d_fill.as_secs_f64() * 1e3,
                gbs(moved_bytes, d_fill),
                d_plan.as_secs_f64() * 1e3,
                d_swap.as_secs_f64() * 1e3,
                gbs(moved_bytes, d_swap),
                (d_fill + d_plan + d_swap).as_secs_f64() * 1e3
            );
        }
        owl_shared::log_debug!(
            "kv-move",
            "recall session={:#x} turn={} pending={} loaded={} | {} -> free={} tree={} host={} disk={}",
            req.session,
            req.turn,
            chains.len(),
            loaded_blocks,
            ledger0,
            self.memory.bank.slots_free(),
            self.memory.bank.kv_stats().cached_blocks,
            self.memory.bank.kv_stats().host_blocks,
            self.memory.bank.kv_disk_resident_count()
        );
        let patches: Vec<(usize, u32)> = req
            .blocks
            .iter()
            .zip(&slots)
            .map(|((idx, _), slot)| (*idx, *slot))
            .collect();
        self.memory.bank.patch_block_slots(req.session, &patches)?;
        self.telemetry.sel.note_stage_in(
            loaded_blocks,
            moved_bytes,
            t_stage.elapsed().as_nanos() as u64,
            crate::select::StageSrc::Prefill,
        );
        Ok(StoreOutcome {
            applied,
            loaded_blocks,
            ..StoreOutcome::default()
        })
    }
}

impl<'a, D: DeviceClient> StoreRuntime<'a, D> {
    fn pool(&mut self) -> super::PoolRuntime<'_, D> {
        super::PoolRuntime {
            boot: self.boot,
            ingress: &mut *self.ingress,
            memory: &mut *self.memory,
            device: &mut *self.device,
            telemetry: &mut *self.telemetry,
        }
    }

    async fn pool_housekeeping(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
    ) -> Result<owl_store::Applied> {
        self.pool()
            .pool_housekeeping(need, extra_snaps, reconcile_pairs)
            .await
    }

    async fn pool_housekeeping_scoped(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
        protect: Option<owl_store::Protected>,
    ) -> Result<owl_store::Applied> {
        self.pool()
            .pool_housekeeping_scoped(need, extra_snaps, reconcile_pairs, protect)
            .await
    }
}

impl<D: DeviceClient> Engine<D> {
    /// Store 唯一入口（Engine 只做构造，分派在 `StoreRuntime`）。
    ///
    /// **账本自愈的唯一收口点**（2026-12-21）：store 是账本 + 策略状态机，
    /// **不会自己动**，全靠上层维护；而“上层记得调对账”是不可靠的约定 ——
    /// 旧实现只有 turn 收尾/中断两处调 `audit_snapshot_invariants`，其余写入
    /// 路径（capture / 归还 / 准入 / 保洁）根本没对过账 ⇒ 脏账永久留存：
    /// 现场一次 boot 同一个 WARN 打了 384 次、最多一次 119 项，孤儿快照
    /// 把设备槽吃满。现在改成**每次写账之后都对一次账**（失败路径也对账，
    /// 半态最容易出现在那里），调用方不再需要“自觉”。
    pub(crate) async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome> {
        // **只在 Release（turn 收尾/中断）后对账**：那时本 turn 的 KV 链已发布
        // ⇒ 才允许把“带 holder 的孤儿”当场作废（设计 §3.4 的时序约束：
        // capture 早于树发布，Acquire/Maintain 期间不能判死）。Release 是
        // 所有 turn 的唯一终局口 ⇒ 这条对账不可能被哪个调用方忘掉。
        let release_after = matches!(hook, StoreHook::Release(_));
        let out = StoreRuntime {
            boot: &self.boot,
            ingress: &mut self.ingress,
            memory: &mut self.memory,
            device: &mut self.device,
            telemetry: &mut self.telemetry,
            #[cfg(test)]
            fault_drop_capture_victim: &mut self.fault_drop_capture_victim,
        }
        .store_hook(hook)
        .await;
        // 写账成不成功都要对账：`drop_snap_asset_for_admit`/`finish_snap_drop`
        // 失败时会留下“账在设备层、槽已释放”这种半态，只会由对账收口。
        if release_after {
            self.memory
                .audit_snapshot_invariants(&mut self.device, true);
        }
        out
    }

    /// 快照选槽（capture 侧；`None` = 槽满且非 Tail，调用方应跳过本次检查点）。
    pub(crate) async fn try_snap_ensure_slot(
        &mut self,
        key: owl_store::SnapKey,
        allow_supersede: bool,
    ) -> Result<Option<u32>> {
        StoreRuntime {
            boot: &self.boot,
            ingress: &mut self.ingress,
            memory: &mut self.memory,
            device: &mut self.device,
            telemetry: &mut self.telemetry,
            #[cfg(test)]
            fault_drop_capture_victim: &mut self.fault_drop_capture_victim,
        }
        .store_state_slot(key, &[], allow_supersede, false)
        .await
    }

    /// 同 [`Self::pool_housekeeping`]，但带显式保护面（启动依赖）。
    pub(crate) async fn pool_housekeeping_scoped(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
        protect: Option<owl_store::Protected>,
    ) -> Result<owl_store::Applied> {
        PoolRuntime {
            boot: &self.boot,
            ingress: &mut self.ingress,
            memory: &mut self.memory,
            device: &mut self.device,
            telemetry: &mut self.telemetry,
        }
        .pool_housekeeping_scoped(need, extra_snaps, reconcile_pairs, protect)
        .await
    }
}
