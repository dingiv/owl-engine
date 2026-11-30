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
}

impl<'a, D: DeviceClient> StoreRuntime<'a, D> {
    /// **store 唯一入口**（三语义钩子；2026-10-25 Phase 1）。
    ///
    /// 纪律：engine **生产位置**不直接调 `plan_need` / `plan_onload` / `snap_*`；
    /// 先构造 [`StoreHook`]，由本函数统一走 `plan → apply` 与记账。
    /// 旧 `Node` 四变体已删除，调用点收敛为：
    /// - `Acquire::Capacity`（准入/增长）→ `pool_housekeeping`；
    /// - `Acquire::Load`（前缀回灌）→ `store_load`；
    /// - `Acquire::State`（选槽/就位）→ `store_state_slot` / `store_state_resident`；
    /// - `Release::{TurnEnd,Abort}` → `store_release`（H3/H6/N4）；
    /// - `Maintain::{Idle,Pressure,HostPressure}` → `store_maintain`。
    pub(crate) async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome> {
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add(&format!("store.hook.{}", hook.label()), 1, file!(), line!());
        });
        match hook {
            StoreHook::Acquire(a) => self.store_acquire(a).await,
            StoreHook::Release(r) => self.store_release(r).await,
            StoreHook::Maintain(m) => self.store_maintain(m).await,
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
            Acquire::Load(req) => self.store_load(req).await,
            Acquire::State(StateAcquire::Resident { key }) => self.store_state_resident(key).await,
            Acquire::State(StateAcquire::Slot { key }) => {
                // capture 路径：快照按统一优先级入队，不按活跃会话点名保护。
                let slot = self.store_state_slot(key, &[], false).await?;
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
                let slot = self.device.dev.pool.snap_slot_of(key).ok_or_else(|| {
                    ModelError::Msg(format!("快照 {key:?} 账在设备层但池里找不到槽(账目不平)"))
                })?;
                // 使用即触达(store 出序的真源)
                self.memory.bank.touch_snap(key);
                slot
            }
            Some(owl_store::Tier::Host) => {
                let slot = self
                    .store_state_slot(key, &[key], true)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.memory.snap_onload(&mut self.device, key, slot).await?;
                slot
            }
            Some(owl_store::Tier::Disk) => {
                // **S6**:盘 → 宿主 → 设备(两跳);读回后层账回 Host,再走 Host 分支
                let rel = &mut self.memory.bank;
                crate::mem::disk_runtime::fill_snap(rel, key).await?;
                let slot = self
                    .store_state_slot(key, &[key], true)
                    .await?
                    .ok_or_else(|| ModelError::Msg(format!("快照槽选择拒绝: {key:?}")))?;
                self.memory.snap_onload(&mut self.device, key, slot).await?;
                slot
            }
            None => return Err(ModelError::Msg(format!("快照 {key:?} 不在账(已被逐出)"))),
        };
        Ok(StoreOutcome {
            state_slot: Some(slot),
            ..StoreOutcome::default()
        })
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
    ) -> Result<Option<u32>> {
        use crate::state::SnapSlotPick;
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
                .idle_session_snap_anchors(&self.memory, &self.device),
        ) {
            if !protect.contains(&key) {
                protect.push(key);
            }
        }
        for _ in 0..3 {
            // **判据 = store(唯一产地;§30.6-②)**:出序(事实档 + EvictPolicy)从
            // `Rel::snap_victim_order` 拿;池只做 key→槽映射。
            let order = self.memory.bank.snap_victim_order(&protect);
            let pick = self
                .device
                .dev
                .pool
                .snap_pick_slot(key, &order)
                .ok_or_else(|| {
                    ModelError::Msg(
                        "GDN 快照池为空(snap_device_slots = 0):调用方应跳过 capture".into(),
                    )
                })?;
            match pick {
                SnapSlotPick::Hit(slot) | SnapSlotPick::Free(slot) => return Ok(Some(slot)),
                SnapSlotPick::Victim(slot, victim) => {
                    // 池内 LRU 兜底可能越过 store 序；保护面是最后一道闸。
                    if protect.contains(&victim) {
                        // **单并发 / 一槽语义（2026-11-30）**：新 Tail 是下一轮
                        // follow-up 的唯一复用点；Tail capture/restore 允许回收
                        // 旧 Tail / 消息锚点（先保内容下沉，失败才丢）。
                        // History 检查点抢不到槽就 skip，不顶掉当前 Tail，也不 500。
                        let superseded = allow_supersede
                            && victim != key
                            && !extra_snaps.contains(&victim);
                        if superseded {
                            owl_shared::log_warn!(
                                "store",
                                "快照槽满:Tail 捕获回收保护面 {victim:?}（{key:?}）"
                            );
                            self.memory
                                .displace_snap_for_admit(&mut self.device, victim)
                                .await?;
                            self.memory
                                .reconcile_idle_session_pairs(&mut self.device, &self.ingress)?;
                            continue;
                        }
                        owl_shared::log_debug!(
                            "store",
                            "快照槽满:跳过非 Tail 捕获 {key:?}（保护面 {victim:?}）"
                        );
                        return Ok(None);
                    }
                    // **P0-2**:不再走“只搬 host、失败就 drop”的旁路；
                    // 用状态腿的同一张票（snap_bytes = 一条快照），
                    // host 满时会出 Disk 票，盘层因此可达。
                    let snap_bytes = self.memory.snap_file_bytes();
                    // **TTFT 硬门保护（2026-11-18 现场）**：prefill 且首 token
                    // 预算很紧时，宿主快照下沉可能在新分配/首次触碰宿主大块上
                    // 偶发数秒停顿（实测 `prefill.bnd` 5.8s / `srv.swap.out.put`
                    // 5.8s ⇒ turn 76 首 token 超时）。此时直接丢**设备上的**最冷
                    // 快照：它还没进宿主，宿主里的旧复用面不受影响；当前新快照
                    // 照常拿槽。decode/宽松 prefill 仍走正常 host/disk 票。
                    //
                    // **2026-11-25 热块优先**：boot/idle 已预热的宿主块在 free
                    // list 里，`acquire` 不会再分配/缺页；这时可以安全走正常
                    // 下沉，不必丢缓存。只有“热块也用完了”才回退直接丢弃。
                    let hot_host = self.memory.bank.snap_host_free_buffers() > 0;
                    let tight_prefill = self
                        .ingress
                        .turns
                        .active()
                        .map(|a| {
                            a.first_token_ms.is_none()
                                && a.ttft_budget_ms
                                    <= crate::ttft_gate::PREFILL_SNAP_OFFLOAD_GUARD_MS
                        })
                        .unwrap_or(false);
                    // 盘层不是豁免条件：首 token 前同步写盘/回灌会把
                    // 80MB×2 的冷分配/缺页直接塞进 TTFT。
                    if tight_prefill && !hot_host {
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.prefill_drop", 1, file!(), line!());
                        });
                        owl_shared::log_warn!(
                            "store",
                            "TTFT 保护:prefill 首 token 预算 ≤{}ms,快照槽满且无预热宿主块 ⇒ 直接丢设备最冷 {victim:?}(不落宿主;当前 capture 继续)",
                            crate::ttft_gate::PREFILL_SNAP_OFFLOAD_GUARD_MS
                        );
                        let dropped = self.memory.bank.drop_snap_asset(victim)?;
                        if let Some(path) = dropped.disk_path {
                            self.memory.host.enqueue_unlink(path);
                        }
                        self.device.dev.pool.snap_clear_slot(slot);
                        if let Some(pr) = self.device.peer.as_mut() {
                            pr.pool.snap_clear_slot(slot);
                        }
                        self.memory
                            .reconcile_idle_session_pairs(&mut self.device, &self.ingress)?;
                        return Ok(Some(slot));
                    }
                    if snap_bytes > 0 {
                        let t_off = std::time::Instant::now();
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
                        if tight_prefill {
                            let dt = t_off.elapsed();
                            owl_shared::metrics::with_metrics_store(|m| {
                                m.timer_record("store.snap.prefill_offload", dt, file!(), line!());
                            });
                            if dt >= std::time::Duration::from_millis(500) {
                                owl_shared::log_warn!(
                                    "store",
                                    "prefill 快照下沉耗时 {}ms(victim={victim:?};热宿主块仍偏慢)",
                                    dt.as_millis()
                                );
                            }
                        }
                        let progress =
                            applied.snap_offloaded + applied.snap_spilled + applied.snap_dropped;
                        if progress > 0 {
                            continue;
                        }
                    }

                    // **最后兜底：先保内容，再丢**（2026-11-27 ABA 修复）。
                    // `pool_housekeeping` 无票可出时，旧实现直接丢最冷快照；
                    // B 进场会因此把 A 的 tail 快照逐掉，A 的 KV 即使还在也
                    // 不可复用。Durable 快照先尝试下沉宿主，失败才真丢。
                    self.memory
                        .displace_snap_for_admit(&mut self.device, victim)
                        .await?;
                    self.memory
                        .reconcile_idle_session_pairs(&mut self.device, &self.ingress)?;
                    continue;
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
                &mut self.device,
                &self.boot,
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
                        .collect_index_for_blocks(
                            &mut self.device,
                            &mut self.telemetry,
                            &self.boot,
                            &pending,
                        )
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
        self.memory.n4_report_unreturned(turn);
        let force = self
            .memory
            .n4_force_release(&self.ingress, &mut self.device, turn)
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
        if release.kind == ReleaseKind::TurnEnd {
            self.memory
                .prewarm_snap_host_step(self.boot.cfg.knobs.snap_host_prewarm, 2);
        }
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
            self.memory
                .prewarm_snap_host(self.boot.cfg.knobs.snap_host_prewarm);
        }
        let need = match maintain {
            Maintain::Idle(slots) => {
                // 状态腿目标 = 一条快照（宿主有位才要；宿主关/满时给 0，
                // 不产生永远凑不够的 deny）
                let snap_bytes = if self.memory.bank.snap_host_free_slots() > 0 {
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
    /// **前缀命中回灌**（原 H4 双旁路）：槽不足先问 store，再一条命令搬 N 块，
    /// 最后把新槽写回会话块表。
    async fn store_load(&mut self, req: LoadRequest) -> Result<StoreOutcome> {
        if req.blocks.is_empty() {
            return Ok(StoreOutcome::default());
        }
        let t_stage = std::time::Instant::now();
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
            let protect = owl_store::Protected {
                chains: chains.clone(),
                snaps: Vec::new(),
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
            let p = self.memory.bank.plan_onload(&chains)?;
            (p.chains, p.slots, p.pieces, p.table)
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
                self.memory.bank.abort_onload(&cs, &new_slots);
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
    pub(crate) async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome> {
        StoreRuntime {
            boot: &self.boot,
            ingress: &mut self.ingress,
            memory: &mut self.memory,
            device: &mut self.device,
            telemetry: &mut self.telemetry,
        }
        .store_hook(hook)
        .await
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
        }
        .store_state_slot(key, &[], allow_supersede)
        .await
    }

    /// 池腾位直达口（调度起点用；Engine 仍只做构造）。
    pub(crate) async fn pool_housekeeping(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
    ) -> Result<owl_store::Applied> {
        PoolRuntime {
            boot: &self.boot,
            ingress: &mut self.ingress,
            memory: &mut self.memory,
            device: &mut self.device,
            telemetry: &mut self.telemetry,
        }
        .pool_housekeeping(need, extra_snaps, reconcile_pairs)
        .await
    }
}
