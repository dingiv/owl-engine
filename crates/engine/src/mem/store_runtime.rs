//! **Store 运行域**：StoreHook 分派 + 容量/快照/回灌编排。
//!
//! 把 `store_hook` 与容量 / 快照 / 回灌编排装进短生命周期运行域，避免借用环；
//! 状态全部直接属于 Engine 字段（store/draft/pending_*/device/ingress/telemetry）。

use super::*;
use owl_store::ChainHash;

pub(crate) struct StoreRuntime<'a, D: DeviceClient> {
    pub(crate) engine: &'a mut Engine<D>,
}

/// 回灌写回块表时的**目标身份** = 会话当前链身份（不是宿主内容旧身份）。
///
/// leave-gap 删除后 `block_hashes` 从删点起重算，宿主里幸存页内容仍挂在
/// 旧链 hash 下；`blocks` 的 hash 用于取内容，patch 校验必须用目标链 hash，
/// 否则删除起点页从宿主回灌会被 `patch_block_slots` 判身份不符（2026-12-19
/// 真实会话 turn14 致命退服）。
fn load_patch_hashes(
    session_hashes: &[ChainHash],
    blocks: &[(usize, ChainHash)],
) -> Result<Vec<ChainHash>> {
    blocks
        .iter()
        .map(|(idx, _)| {
            session_hashes.get(*idx).copied().ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: format!(
                        "store_load: 回灌下标 {idx} 越界（会话链身份长 {}）",
                        session_hashes.len()
                    ),
                }
            })
        })
        .collect()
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
            Acquire::Capacity {
                need,
                protect,
                reconcile_pairs,
            } => {
                match need.why() {
                    owl_store::protocol::NeedWhy::Admit | owl_store::protocol::NeedWhy::Grow => {}
                    other => {
                        return Err(ModelError::EngineInvariant {
                            what: format!(
                                "store_hook: Acquire::Capacity 只接 Admit/Grow，收到 {other:?}"
                            ),
                        });
                    }
                }
                let applied = self
                    .pool()
                    .pool_housekeeping_scoped(need, &[], reconcile_pairs, protect)
                    .await?;
                Ok(StoreOutcome {
                    applied,
                    ..StoreOutcome::default()
                })
            }
            Acquire::State(StateAcquire::Slot {
                key,
                allow_supersede,
                capture,
            }) => {
                // capture/restore 共用唯一选槽入口；保护面与优先级都在 store_state_slot。
                let slot = self
                    .store_state_slot(key, &[], allow_supersede, capture)
                    .await?;
                Ok(StoreOutcome {
                    state_slot: slot,
                    ..StoreOutcome::default()
                })
            }
        }
    }

    /// **状态快照域就位**（原 H7 三段直呼）：Gpu 直接命中；Host/Disk 先找槽再回灌。
    /// 返回的槽号经 `StoreOutcome.state_slot` 交给调用方。
    async fn store_state_resident(&mut self, key: owl_store::SnapKey) -> Result<StoreOutcome> {
        let slot = match self.engine.store.snapshot_view(key).tier {
            Some(owl_store::Tier::Gpu) => {
                let slot = self.snap_device_slot(key)?;
                // 使用即触达(store 出序的真源)
                self.engine.store.touch_snap(key);
                slot
            }
            Some(owl_store::Tier::Host) => {
                let slot = self
                    .store_state_slot(key, &[key], true, None)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.engine.snap_onload(key, slot).await?;
                slot
            }
            Some(owl_store::Tier::Disk) => {
                // **S6**:盘 → 宿主 → 设备(两跳);读回后层账回 Host,再走 Host 分支
                let bank = &mut self.engine.store;
                crate::mem::fill_snap(bank, key).await?;
                let slot = self
                    .store_state_slot(key, &[key], true, None)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.engine.snap_onload(key, slot).await?;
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
        let slot = self
            .engine
            .device
            .dev
            .pool
            .snap_slot_of(key)
            .ok_or_else(|| {
                ModelError::Msg(format!("快照 {key:?} 账在设备层但池里找不到槽(账目不平)"))
            })?;
        if let Some(pr) = self.engine.device.peer.as_mut() {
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
        // `Some` = capture 及本次拍摄的耐久档；`None` = restore/就位。
        // 捕获策略：Transient 捕获绝不 offload/drop Durable（优先替换旧瞬态，
        // 无位则跳过）；Durable 捕获为 Transient 预留 1 个设备槽。
        capture: Option<owl_store::protocol::SnapDurability>,
    ) -> Result<Option<u32>> {
        use crate::mem::SnapSlotPick;
        use owl_store::protocol::SnapDurability;
        let active = self.engine.ingress.active_turn().ok();
        let session_id = active
            .map(|a| a.session_id)
            .unwrap_or(owl_store::NO_SESSION);
        let turn_id = active.map(|a| a.id).unwrap_or(0);
        let mut active_last_snap = if turn_id != 0 {
            self.engine
                .ingress
                .active_last_snap(turn_id)
                .map(|(_, key)| key)
        } else {
            None
        };
        // **Snap 票**：快照设备槽也进同一本 ReservationLedger（turn 生命周期）。
        // 无活跃 turn（测试/纯 store 路径）⇒ 不发；正常 capture/restore 都有 turn。
        if let Ok(act) = self.engine.ingress.active_turn() {
            self.engine.store.reserve_snap_for_turn(act.id)?;
        }
        // **Transient 捕获只替换自己的旧瞬态**：生成段逐页边界只保留最新
        // 一张（rollback/Tail 复用面），旧 active_last 先清账并零 I/O 释放，
        // 不占/不挤 Durable 槽。
        if capture == Some(SnapDurability::Transient) {
            if let Some(old) = active_last_snap {
                if old != key
                    && self.engine.store.snapshot_view(old).durability == Some(SnapDurability::Transient)
                {
                    if turn_id != 0 {
                        self.engine.ingress.clear_active_last_snap(turn_id);
                    }
                    let used0 = self.engine.device.snap_used();
                    match self.engine.drop_snap_asset_for_admit(old, true) {
                        Ok(()) => {
                            if self.engine.device.snap_used() < used0 {
                                active_last_snap = None;
                                owl_shared::metrics::with_metrics_store(|m| {
                                    m.counter_add(
                                        "store.snap.transient_replaced",
                                        1,
                                        file!(),
                                        line!(),
                                    );
                                });
                            }
                        }
                        Err(e) => {
                            owl_shared::log_warn!(
                                "snap",
                                "Transient 捕获替换旧瞬态 {old:?} 失败: {e}"
                            );
                        }
                    }
                }
            }
        }
        let cap = self.engine.device.snap_capacity().max(1);
        // **Durable 捕获为 Transient 预留 1 个设备槽**：4 槽档若被 Durable
        // 占满，生成段逐页 Transient 捕获只能跳过/丢尾锚点。先把未受保护
        // 的旧 Durable 锚点下沉 Host（保内容），再取新槽；仅活跃 turn 生效。
        if capture == Some(SnapDurability::Durable) && turn_id != 0 && cap >= 2 {
            let mut feedback = owl_store::protocol::SnapDurableReserveFeedback::Start;
            loop {
                let step = {
                    let active = self.engine.ingress.active_asset_facts();
                    let queued = self.engine.ingress.queued_asset_facts();
                    self.engine.store.snap_durable_reserve_step(
                        key,
                        extra_snaps,
                        cap,
                        &active,
                        &queued,
                        feedback,
                    )?
                };
                let victim = match step {
                    owl_store::protocol::SnapDurableReserveStep::Done => break,
                    owl_store::protocol::SnapDurableReserveStep::Displace { victim } => victim,
                };
                if self.engine.device.dev.pool.snap_slot_of(victim).is_none() {
                    feedback = owl_store::protocol::SnapDurableReserveFeedback::Skip { victim };
                    continue;
                }
                let used0 = self.engine.device.snap_used();
                owl_shared::log_debug!(
                    "snap",
                    "Durable 捕获预留 Transient 槽: 下沉旧锚点 {victim:?}（{key:?}）"
                );
                self.engine.displace_snap_for_admit(session_id, victim).await?;
                self.engine.reconcile_idle_session_pairs().await?;
                feedback = owl_store::protocol::SnapDurableReserveFeedback::Displaced {
                    victim,
                    progress: self.engine.device.snap_used() < used0,
                };
            }
        }
        // 只保护**本次操作正在载入的 key + 活跃 turn 的当前恢复点 +
        // 按 LRU 选出的空闲会话持久锚点**；其余快照进入统一优先级队列。
        // 保护面由 store 唯一产出：本次相关键 + 活跃 turn 恢复点 +
        // 按 LRU 留 headroom 的空闲会话持久锚点。
        // 保护面/硬面 cursor 由 Store 自持；engine 只查询与回报排除候选。
        {
            let active = self.engine.ingress.active_asset_facts();
            let queued = self.engine.ingress.queued_asset_facts();
            self.engine.store.snap_slot_cursor_init(
                key,
                extra_snaps,
                self.engine.device.snap_capacity(),
                &active,
                &queued,
            )?;
        }
        for _ in 0..cap.saturating_mul(2).saturating_add(4) {
            // **唯一 API**：受害者出序由 store 的快照专用策略决定
            //（Transient → History 均匀/稀疏 → Tail 老边界先 → Fork）；
            // engine 只做 key→槽物理映射，不再本地排序或 LRU 兜底。
            let order = self.engine.store.snap_slot_cursor_order()?;
            let Some(pick) = self.engine.device.dev.pool.snap_pick_slot(key, &order) else {
                owl_shared::log_debug!(
                    "snap",
                    "snap_pick_slot=None key={key:?} cap={cap} used={} keys={:?} order={:?} protect={:?} hard={:?}",
                    self.engine.device.snap_used(),
                    self.engine.device.dev.pool.snap_keys(),
                    order,
                    self.engine.store.snap_slot_cursor_is_protected(key),
                    self.engine.store.snap_slot_cursor_is_hard(key),
                );
                return Ok(None);
            };
            match pick {
                SnapSlotPick::Hit(slot) | SnapSlotPick::Free(slot) => return Ok(Some(slot)),
                SnapSlotPick::Victim(_, victim) => {
                    #[cfg(test)]
                    if self.engine.fault_drop_capture_victim {
                        self.engine.fault_drop_capture_victim = false;
                        if let Err(e) = self.engine.drop_snap_asset_for_admit(victim, false) {
                            owl_shared::log_warn!("test", "故障注入:删 capture victim 失败: {e}");
                        }
                    }
                    let victim_durability = self.engine.store.snapshot_view(victim).durability;
                    // **Transient 捕获绝不碰 Durable**：只接受 Transient
                    // 受害者（旧瞬态已在上方替换；其余受保护/他 turn 跳过），
                    // 否则把候选钉出保护面继续找；找不到就跳过本次捕获。
                    if capture == Some(SnapDurability::Transient)
                        && victim_durability != Some(SnapDurability::Transient)
                    {
                        self.engine.store.snap_slot_cursor_exclude(victim);
                        continue;
                    }
                    // **硬面**：本次恢复键 / 活跃 turn 的恢复点 —— 换下一个候选。
                    if self.engine.store.snap_slot_cursor_is_hard(victim) {
                        self.engine.store.snap_slot_cursor_exclude(victim);
                        continue;
                    }
                    // A3：池内 LRU 兜底可能越过 store 序，先看 Turn 硬 pin。
                    let pinned = self.engine.store.snapshot_view(victim).has_any_turn_holder;
                    if pinned {
                        let current_last = turn_id != 0 && active_last_snap == Some(victim);
                        if allow_supersede && current_last && victim != key {
                            self.engine.release_snap_for_turn(turn_id, victim)?;
                        } else {
                            // 旧 turn 的 pin：capture 路径跳过；restore 路径换候选。
                            owl_shared::log_debug!(
                                "store",
                                "快照槽满:跳过 Turn pin {victim:?}（{key:?}）"
                            );
                            if !allow_supersede {
                                return Ok(None);
                            }
                            self.engine.store.snap_slot_cursor_exclude(victim);
                            continue;
                        }
                    }
                    // 池内 LRU 兜底可能越过 store 序；保护面是最后一道闸。
                    if self.engine.store.snap_slot_cursor_is_protected(victim) {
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
                            let used0 = self.engine.device.snap_used();
                            self.engine
                                .displace_snap_for_admit(session_id, victim)
                                .await?;
                            self.engine.reconcile_idle_session_pairs().await?;
                            if self.engine.device.snap_used() < used0 {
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
                    let used0 = self.engine.device.snap_used();
                    // **restore 专属压力保洁**：capture 走单槽精确处理，不做整池
                    // housekeeping（否则会在请求路径上搬无关 Durable 快照）。
                    let snap_bytes = self.engine.store.store_facts()?.snap_file_bytes;
                    if capture.is_none() && snap_bytes > 0 {
                        let applied = self
                            .pool()
                            .pool_housekeeping(
                                owl_store::protocol::Need::snap(
                                    0,
                                    snap_bytes,
                                    owl_store::protocol::NeedWhy::Grow,
                                ),
                                extra_snaps,
                                true,
                            )
                            .await?;
                        let progress =
                            applied.snap_offloaded + applied.snap_spilled + applied.snap_dropped;
                        if progress > 0 && self.engine.device.snap_used() < used0 {
                            continue;
                        }
                    }

                    match victim_durability {
                        // Transient：逐出即丢（零 I/O），绝不下沉。
                        Some(SnapDurability::Transient) => {
                            match self.engine.drop_snap_asset_for_admit(victim, true) {
                                Ok(()) if self.engine.device.snap_used() < used0 => continue,
                                Ok(()) => {
                                    self.engine.store.snap_slot_cursor_exclude(victim);
                                    continue;
                                }
                                Err(e) => {
                                    owl_shared::log_warn!(
                                        "store",
                                        "Transient 快照 {victim:?} 零 I/O 丢弃失败(换候选): {e}"
                                    );
                                    self.engine.store.snap_slot_cursor_exclude(victim);
                                    continue;
                                }
                            }
                        }
                        // Durable：先保内容下沉宿主（可回灌），失败才回退真丢。
                        Some(SnapDurability::Durable) => {
                            self.engine
                                .displace_snap_for_admit(session_id, victim)
                                .await?;
                            self.engine.reconcile_idle_session_pairs().await?;
                            if self.engine.device.snap_used() < used0 {
                                continue;
                            }
                        }
                        None => {}
                    }

                    // **强制腾位**（2026-12-04 用户裁决）：单请求资源够就必须
                    // 服务 —— 加速面搬不动（盘配额到顶 / 软 holder 释放无进展）
                    // 时丢这张旧快照，绝不让"槽位挤兑"变成 500。
                    match self.engine.drop_snap_asset_for_admit(victim, true) {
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
                            self.engine.store.snap_slot_cursor_exclude(victim);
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
        // 账源由 `mem/store_ops/turn_release.rs::ledger_written` 在调本钩子前写好
        // (中断路径已把"已写入"写回会话账)。
        // 盘索引/空转拍仍只给 TurnEnd:中断路径要便宜。
        let t_publish = std::time::Instant::now();
        if release.publish && self.engine.device.paged() {
            let page = self.engine.device.dev.pool.geom.page.max(1);
            let publish_positions = self.engine.session_runtime.positions(release.session);
            let publish_tokens = self.engine.session_runtime.tokens(release.session);
            let publish_tags = {
                let Ok(view) = self.engine.store.session_view(release.session) else {
                    owl_shared::log_warn!(
                        "prefix",
                        "链发布跳过：session={:#x} 会话资产账缺失",
                        release.session
                    );
                    return Ok(StoreOutcome::default());
                };
                if publish_positions.len() != publish_tokens.len() {
                    owl_shared::log_warn!(
                        "prefix",
                        "链发布跳过：session={:#x} 位置账与 token 账不齐（位置签名不可信）",
                        release.session
                    );
                    return Ok(StoreOutcome::default());
                }
                crate::vision::block_tags_pos(
                    publish_tokens.len(),
                    page,
                    view.img_spans,
                    publish_positions,
                )
            };
            match self
                .engine
                .store
                .publish_session_chain(release.session, publish_tokens, &publish_tags)
            {
                Ok(Some(up)) => {
                    if self.engine.boot.cfg.knobs.probes.debug {
                        owl_shared::log_debug!(
                            "dbg prefix",
                            "register_chain({:?}): 新入={} 逐出={}",
                            release.kind,
                            up.inserted.len(),
                            up.evicted.len()
                        );
                    }
                }
                Ok(None) => {
                    owl_shared::log_warn!(
                        "prefix",
                        "链发布跳过：session={:#x} turn={turn} 位置账与 token 账不齐（位置签名不可信）",
                        release.session
                    );
                }
                Err(e) => return Err(e),
            }
        }
        crate::utils::mrec("store.release.publish", t_publish.elapsed());
        // ── H3b：盘索引 / 空转拍（只给正常收尾）─────────────────
        let t_disk = std::time::Instant::now();
        if release.kind == ReleaseKind::TurnEnd {
            // **S6.1：盘上链索引**（内容可能还没溢写 ⇒ boot 按内容截断）。
            // 会话账此刻仍在（turn 终局不再抹账）。
            if self.engine.device.paged() && self.engine.store.store_facts()?.disk_enabled {
                let (toks, tags) = self
                    .engine
                    .store
                    .session_view(release.session)
                    .map(|s| {
                        let page = self.engine.device.page1().max(1);
                        let positions = self.engine.session_runtime.positions(release.session);
                        let tokens = self.engine.session_runtime.tokens(release.session);
                        let tags = crate::vision::block_tags_pos(
                            tokens.len(),
                            page,
                            s.img_spans,
                            positions,
                        );
                        (tokens.to_vec(), tags)
                    })
                    .unwrap_or_default();
                if !toks.is_empty() {
                    crate::mem::write_chain_index(
                        &mut self.engine.store,
                        &toks,
                        &tags,
                        self.engine.device.page(),
                    )
                    .await?;
                }
                // **S6.2 主动落盘**:turn 收口只**登记**(2026-11-01 收尾)——
                // 真正落盘挪到空转拍。理由:一次配额写 2400 MiB 是 5 s 量级,
                // 挂在收口上直接变成 agent 的尾延迟;而空转拍没有人在等回包。
                // 会话 tokens 在空转拍仍可取(会话未出表),不影响链取址。
                self.engine
                    .telemetry
                    .hk
                    .arm_kv_checkpoint(release.session, toks, tags);
            }
            // **索引暂存排空**：正常 prefill 的末边界已清空；这里兜底
            // abort/短轮 —— 必须在 `release_turn_table` 之前采，物理页还在。
            if self.engine.boot.cfg.knobs.index_probe {
                let n_pending = self.engine.telemetry.sel.pending_index_len();
                let pending = self.engine.telemetry.sel.take_index_pending();
                if !pending.is_empty() {
                    owl_shared::log_debug!("idx", "turn 收口排空索引暂存:{n_pending} 块");
                    self.engine.collect_index_for_blocks(&pending).await?;
                }
            }
        }
        crate::utils::mrec("store.release.disk", t_disk.elapsed());

        // ── H6：表/引用归零（会话账留着；只还设备表） ----------------------
        let t_table = std::time::Instant::now();
        {
            let ephemeral = self.engine.session_runtime.is_ephemeral(release.session);
            self.engine
                .session_runtime
                .clear_local_chain(release.session);
            let r = self.engine.store.release_turn_table(release.session, ephemeral);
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
        crate::utils::mrec("store.release.table", t_table.elapsed());

        // ── DFlash2 pending tap：正常终局补 encode，中断路径丢弃 ──────
        let t_dflash = std::time::Instant::now();
        // 必须先于 N4：短轮（首 token 后立刻完成）的 concat 根块此时仍挂在
        // Turn(t) 名下；drain 会 encode 并释放根块。正常终局不能 discard：
        // 前缀缓存下一轮会命中这段 token，草稿 KV 缺写无法再补。
        let pending = match release.kind {
            ReleaseKind::TurnEnd => self.engine.device.drain_pending_dflash_all().await,
            ReleaseKind::Abort => self.engine.device.discard_pending_dflash_all().await,
        };
        if let Err(e) = pending {
            owl_shared::log_warn!("dflash", "turn {turn} 收尾:pending tap 处理失败: {e}");
        }
        crate::utils::mrec("store.release.dflash", t_dflash.elapsed());

        // ── 归属下行（会话恒活 ⇒ Session(s)） ----------------------------
        self.engine.device.set_ctx_after_turn(release.session);

        // ── N4：池清点 + 未归还清单 + 兜底释放 + trim ---------------------
        let t_eager = std::time::Instant::now();
        // **先交还 eager 档的瞬态输出**(2026-10-28):那批块是 plan 自己持有的
        // 句柄(要到下一步开头才回收);若让 N4 兼底释放先跑(它会把借出登记
        // 删掉并真 free),下一 turn 头部就会对同一批 id 双 free —— 实测
        // `幽灵归还 —— 账上无 id 的在借登记`,第二次请求必失败(与量化方案
        // 无关;F16 档同形)。捕获档里这个调用是 no-op(输出槽由图持有)。
        if let Err(e) = self.engine.device.dev.graphs.release_eager_outputs().await {
            owl_shared::log_warn!("store", "turn {turn} 交还 eager 输出失败(继续收尾): {e}");
        }
        if let Some(peer) = self.engine.device.peer.as_mut() {
            if let Err(e) = peer.graphs.release_eager_outputs().await {
                owl_shared::log_warn!(
                    "store",
                    "turn {turn} peer 交还 eager 输出失败(继续收尾): {e}"
                );
            }
        }
        crate::utils::mrec("store.release.eager", t_eager.elapsed());
        // **先抽干解释器块池**（2026-12-15 定谳）：池 `give_back` 入池的块在 store
        let t_interp = std::time::Instant::now();
        // 块账上仍算 `Turn(t)` 在借，而下面的 N4 兜底按归属清扫会把它们**真 free**
        // ⇒ 池的空闲表留下已死 id（下一 turn/下一 chunk 取出来写 = `DeadBlock` 或
        // 静默脏数据）。池的生命周期只由池自己决定：先真 free，再清点/清扫。
        if let Err(e) = self.engine.device.dev.drain_interp_pool().await {
            owl_shared::log_warn!("store", "turn {turn} 收尾:抽干解释器块池失败: {e}");
        }
        if let Some(peer) = self.engine.device.peer.as_mut() {
            if let Err(e) = peer.drain_interp_pool().await {
                owl_shared::log_warn!("store", "turn {turn} 收尾:抽干 peer 解释器块池失败: {e}");
            }
        }
        crate::utils::mrec("store.release.interp", t_interp.elapsed());
        let t_n4 = std::time::Instant::now();
        self.engine.store.report_unreturned(turn)?;
        let force = self.engine.n4_force_release(turn).await;
        match (release.kind, force) {
            (_, Ok(())) => {}
            (ReleaseKind::TurnEnd, Err(e)) => return Err(e),
            (ReleaseKind::Abort, Err(e)) => {
                owl_shared::log_warn!("store", "N4/Release(Abort) 失败(继续收尾): {e}");
                return Ok(StoreOutcome::default());
            }
        }
        crate::utils::mrec("store.release.n4", t_n4.elapsed());
        // **池缓存回收延后到 Idle 出口**（2026-12-22 实测）：`cuMemPoolTrimTo(0)`
        // 在 turn 收尾关键路径上要 ~5ms（`store.release.trim` p50 5.03ms）。
        // 紧随其后的 Idle 分支本来就会再清一次（`expire_trim` 强制到点），
        // 所以这里只作废节拍、让 Idle 一次收干净：终态事件先回客户端，
        // 清池落在其后。块账不变，只是把"已 free 的缓存页"还给驱动。
        self.engine.telemetry.hk.expire_trim();

        Ok(StoreOutcome::default())
    }

    /// **后场维护**：Idle 的状态快照域目标由宿主余位补；Pressure 只带显式 snap_bytes。
    async fn store_maintain(&mut self, maintain: Maintain) -> Result<StoreOutcome> {
        // Idle 面没有客户端在等，把宿主落页成本前置到这里。
        if matches!(maintain, Maintain::Idle(_)) {
            // 空转拍对账：树账说 Host/Disk、实际都没有的幽灵条目先清掉，
            // 避免下一次 `drop_host_*` 继续按“宿主副本缺失”告警。
            match self.engine.store.reconcile_host_presence() {
                Ok(0) => {}
                Ok(n) => owl_shared::log_info!(
                    "store",
                    "宿主树账对账:清掉 {n} 个无 Host/Disk 内容的幽灵条目"
                ),
                Err(e) => owl_shared::log_warn!("store", "宿主树账对账失败(继续): {e}"),
            }
            let active = self.engine.ingress.active_asset_facts();
            match self.engine.store.reconcile_snapshot_layers(true, &active) {
                Ok((repaired, fixed)) if repaired + fixed > 0 => owl_shared::log_info!(
                    "store",
                    "快照三层账对账:补登记 {repaired} 条 / 改层或出账 {fixed} 条"
                ),
                Ok(_) => {}
                Err(e) => owl_shared::log_warn!("store", "快照三层账对账失败(继续): {e}"),
            }
            // **离树孤儿结算**：空转拍是安全点 —— 盘上还留着已离树块的副本，
            // 出账并把文件交给待删队列（下一次溢写/关停时真正 unlink）。
            if let Err(e) = self.engine.settle_disk_orphans() {
                owl_shared::log_warn!("store", "离树孤儿结算失败(继续): {e}");
            }
            let removed = self.engine.pending_unlinks.flush().await;
            if removed > 0 {
                owl_shared::log_debug!(
                    "store",
                    "待删盘文件清理:{removed} 个（离树孤儿 / 盘层逐出）"
                );
            }
        }
        let need = match maintain {
            Maintain::Idle(slots) => {
                // 状态快照域目标（宿主有位才给一条；关/满给 0）由 store 决定。
                // **TTFT 红线（2026-12-21）**：该目标会触发 159 MiB D2H；
                // `HostBlock::zeroed` 已立即 `MADV_POPULATE_WRITE` 落实页，
                // 拷贝回归 memcpy 速度，不牺牲 Idle 下沉这项设计能力。
                self.engine.store.idle_need(slots)?
            }
            Maintain::Pressure { slots, snap_bytes } => {
                owl_store::protocol::Need::snap(slots, snap_bytes, owl_store::protocol::NeedWhy::Pressure)
            }
            Maintain::HostPressure {
                kv_slots,
                snap_slots,
            } => owl_store::protocol::Need::host(kv_slots, snap_slots),
        };
        let applied = self.pool().pool_housekeeping(need, &[], true).await?;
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
    async fn recall_session(&mut self, req: crate::mem::RecallRequest) -> Result<StoreOutcome> {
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
        // **回灌目标身份 = 会话当前链身份，不一定是内容载体身份**。
        // leave-gap 删除后会话 `block_hashes` 从删点起重算成新链身份，而宿主
        // 里的幸存页内容仍挂在旧链身份下（`req.blocks` 的 hash 用于从宿主
        // 取内容）；`finish_onload` 只搬内容/登记旧载体。写回块表时必须按
        // **新链身份**校验（`s.block_hashes[idx]`），否则删除起点页从宿主回灌
        // 会被 store 的 `patch_block_slots` 判「身份不符」而致命退服。
        let patch_hashes: Vec<owl_store::ChainHash> = {
            let view = self.engine.store.session_view(req.session)?;
            load_patch_hashes(view.block_hashes, &req.blocks)?
        };
        let t_stage = std::time::Instant::now();
        let ledger0 = {
            let k = self.engine.store.kv_stats();
            format!(
                "free={} tree={} host={} disk={} evicted={}",
                k.slots_free,
                k.cached_blocks,
                k.host_blocks,
                self.engine.store.store_facts()?.kv_disk_resident_count,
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
        let need_slots = chains.len();
        let block_bytes = self.engine.device.block_bytes();
        let load_bytes = need_slots
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Msg("Load Grant: 字节溢出".into()))?;
        // **Load / Temp 票**（同一本 ReservationLedger）：
        // - Load = 回灌块占用的设备槽；consume 标记已兑现；
        // - Temp = 本次回灌的周转额度；turn 收尾统一归还。
        // 两者都不进 ActiveFloor 的 KV 准入面（`StoreCore::reserved_slots` 按 kind 过滤）。
        self.engine
            .store
            .open_load_grants(req.turn, need_slots, load_bytes)?;
        let mut applied = owl_store::protocol::Applied::default();
        // 设备槽先腾够：`Need.slots` 是需求，`plan_capacity` 会按当前 free 折算缺口。
        if self.engine.store.store_facts()?.slots_free < need_slots {
            // **本批待回灌链必须进保护面**：腾设备槽时若按默认“可启动队列”
            // 保护面，计划会把本批宿主块挑成 victim（Host/Disk/Drop），
            // 随后的 `plan_onload` 必撞 `身份未登记:块 … 不在宿主层`。
            let active = self.engine.ingress.active_asset_facts();
            let queued = self.engine.ingress.queued_asset_facts();
            let protect = self.engine.store.protect_busy(&chains, &[], &active, &queued)?;
            applied = self
                .pool()
                .pool_housekeeping_scoped(
                    owl_store::protocol::Need::kv(need_slots, owl_store::protocol::NeedWhy::Grow),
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
        let filled = crate::mem::fill_kv_window(&mut self.engine.store, &chains).await?;
        if filled == 0 {
            // 全在宿主/设备 ⇒ 走老口(它还会 touch 盘副本,保持 LRU 语义)
            crate::mem::ensure_host_resident(&mut self.engine.store, &chains).await?;
        }
        let d_fill = t_fill.elapsed();
        // **回灌前置硬校验**（不把 store 的 Unknown 当控制流）：
        // 盘→宿主/腾位之后，本批每个身份都必须真的在宿主层；否则宁可
        // 在这里带块名失败，也不让 `plan_onload` 在半途留下不完整账。
        if let Some(missing) = chains
            .iter()
            .find(|c| !self.engine.store.kv_host_contains(**c))
        {
            return Err(ModelError::Msg(format!(
                "回灌前置:块 {missing:?} 不在宿主层（本批 {} 块；腾位/回填后仍缺失）",
                chains.len()
            )));
        }
        let t_plan = std::time::Instant::now();
        let (cs, pieces, table) = {
            let mut feedback = owl_store::protocol::OnloadFeedback::Start;
            loop {
                match self.engine.store.onload_step(&chains, feedback)? {
                    owl_store::protocol::OnloadStep::Copy { plan } => {
                        break (plan.chains, plan.pieces, plan.table);
                    }
                    owl_store::protocol::OnloadStep::Recover => {
                        // 计划/预留槽被同拍并发 turn 吃掉：先按精确缺口从 idle
                        // 尾部卸载，再走 store 的普通腾位，然后重试。只搬差多少。
                        let _ = self
                            .engine
                            .offload_idle_tails_until(chains.len(), req.session)
                            .await?;
                        self.engine.sync_pool_account()?;
                        let active = self.engine.ingress.active_asset_facts();
                        let queued = self.engine.ingress.queued_asset_facts();
                        let protect =
                            self.engine.store.protect_busy(&chains, &[], &active, &queued)?;
                        self.pool()
                            .pool_housekeeping_scoped(
                                owl_store::protocol::Need::kv(chains.len(), owl_store::protocol::NeedWhy::Grow),
                                &[],
                                false,
                                Some(protect),
                            )
                            .await?;
                        feedback = owl_store::protocol::OnloadFeedback::RecoveryDone;
                    }
                    owl_store::protocol::OnloadStep::Done { .. } => {
                        return Err(ModelError::EngineInvariant {
                            what: "onload_step(Start) 返回 Done".into(),
                        });
                    }
                }
            }
        };
        let d_plan = t_plan.elapsed();
        let t_swap = std::time::Instant::now();
        let table = match self
            .engine
            .device
            .swap_all_ranks(
                self.engine.store.store_facts()?.world.max(1),
                owl_iface::contract::SwapDir::In,
                &pieces,
                table,
            )
            .await
        {
            Ok(t) => t,
            Err(e) => {
                if let Err(ae) = self.engine.store.onload_step(
                    &chains,
                    owl_store::protocol::OnloadFeedback::SwapDone { outcome: None },
                ) {
                    owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                }
                return Err(e);
            }
        };
        let slots = match self.engine.store.onload_step(
            &chains,
            owl_store::protocol::OnloadFeedback::SwapDone {
                outcome: Some(table),
            },
        )? {
            owl_store::protocol::OnloadStep::Done { slots } => slots,
            _ => {
                return Err(ModelError::EngineInvariant {
                    what: "onload_step(SwapDone) 未返回 Done".into(),
                });
            }
        };
        let d_swap = t_swap.elapsed();
        let loaded_blocks = cs.len();
        let moved_bytes = loaded_blocks * self.engine.device.block_bytes();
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
            self.engine.store.store_facts()?.slots_free,
            self.engine.store.kv_stats().cached_blocks,
            self.engine.store.kv_stats().host_blocks,
            self.engine.store.store_facts()?.kv_disk_resident_count
        );
        let patches: Vec<(usize, owl_store::ChainHash, u32)> = req
            .blocks
            .iter()
            .zip(&patch_hashes)
            .zip(&slots)
            .map(|(((idx, _), hash), slot)| (*idx, *hash, *slot))
            .collect();
        self.engine.store.patch_block_slots(req.session, &patches)?;
        self.engine.telemetry.sel.note_stage_in(
            loaded_blocks,
            moved_bytes,
            t_stage.elapsed().as_nanos() as u64,
            crate::kvmem::StageSrc::Prefill,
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
            engine: &mut *self.engine,
        }
    }
}

impl<D: DeviceClient> Engine<D> {
    /// Store 唯一入口（Engine 只做构造，分派在 `StoreRuntime`）。
    ///
    /// **账本自愈的唯一收口点**（2026-12-21）：store 是账本 + 策略状态机，
    /// **不会自己动**，全靠上层维护；而“上层记得调对账”是不可靠的约定 ——
    /// 旧实现只有 turn 收尾/中断两处调 `audit_snapshot_invariants`，其余写入
    /// 路径（capture / 归还 / 准入 / 保洁）根本没对过账 ⇒ 脏账永久留存。
    /// 现在统一收口到 `Release` 之后对账（链已发布，允许作废带 holder 的孤儿；
    /// capture/restore 期间在飞 turn 的快照由 store 的在飞保护面跳过）。
    pub(crate) async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome> {
        // **只在 Release（turn 收尾/中断）后对账**：那时本 turn 的 KV 链已发布
        // ⇒ 才允许把“带 holder 的孤儿”当场作废（设计 §3.4 的时序约束：
        // capture 早于树发布，Acquire/Maintain 期间不能判死）。Release 是
        // 所有 turn 的唯一终局口 ⇒ 这条对账不可能被哪个调用方忘掉。
        let release_after = matches!(hook, StoreHook::Release(_));
        let out = StoreRuntime { engine: self }.store_hook(hook).await;
        // 写账成不成功都要对账：`drop_snap_asset_for_admit`/`finish_snap_drop`
        // 失败时会留下“账在设备层、槽已释放”这种半态，只会由对账收口。
        if release_after {
            self.audit_snapshot_invariants(true);
        }
        out
    }

    /// 快照选槽（capture 侧；`None` = 槽满且非 Tail，调用方应跳过本次检查点）。
    pub(crate) async fn try_snap_ensure_slot(
        &mut self,
        key: owl_store::SnapKey,
        allow_supersede: bool,
        capture: Option<owl_store::protocol::SnapDurability>,
    ) -> Result<Option<u32>> {
        let out = self
            .store_hook(StoreHook::state_slot(key, allow_supersede, capture))
            .await?;
        Ok(out.state_slot)
    }
}

#[cfg(test)]
mod load_patch_hash_tests {
    use super::*;

    /// 删除后幸存页：内容旧身份（取宿主）≠ 会话当前新身份（写块表校验）。
    #[test]
    fn patch_hashes_follow_current_session_identity_not_host_content() {
        let old = ChainHash::new(0x6447);
        let new = ChainHash::new(0x4852);
        let hashes = load_patch_hashes(&[new], &[(0, old)]).expect("目标身份");
        assert_eq!(hashes, vec![new], "patch 必须用会话当前链身份");
        assert_ne!(hashes[0], old, "不得拿宿主内容旧身份回写块表");
    }

    /// 下标越界必须在 IO 前响亮拒，不许截断/猜测。
    #[test]
    fn patch_hashes_reject_out_of_range_index() {
        let err = load_patch_hashes(&[ChainHash::new(1)], &[(9, ChainHash::new(2))])
            .expect_err("越界必须拒");
        assert!(
            format!("{err}").contains("越界"),
            "错误须点名下界: {err}"
        );
    }
}
