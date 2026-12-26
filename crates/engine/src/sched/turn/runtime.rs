//! **turn 终局域**：abandon / cancel / complete 的状态收口。
//!
//! 方法直接挂 `Engine`；快照/Store 走 Engine 上已有的方法。

use super::*;

/// 归还一个 rank 的 VLM turn 输出（merged 根 + 作用域竞技场）。
///
/// `VlmPrepared` 没有 Drop：merged 是 turn 域块，必须由 turn 终局显式还；
/// 否则短轮（首 token 后立刻完成）会把 27MiB 级图块留到 N4。
async fn free_vlm_prepared<D: DeviceClient>(
    dev: &mut crate::engine::RankDev<D>,
    prep: Option<crate::vision::VlmPrepared>,
) -> Result<()> {
    let Some(prep) = prep else { return Ok(()) };
    let Some((root, arena, _leaf)) = prep.merged else {
        return Ok(());
    };
    let mut ids = arena;
    ids.push(root.id);
    dev.graphs.session.face_mut().free(&ids).await
}

/// 弃置 turn 时**是否发布已写入前缀**(`Release(Abort)` 的 H3 载荷选择)。
///
/// 两种弃置的账面可信度不同:
/// - 客户端中断(断流/取消):KV `[0, fed)` 是**算完的真内容** ⇒ 发布;
/// - 引擎错误:账面不可信 ⇒ 不发布(turn 账不可信，但**会话保留**)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AbandonPublish {
    /// 把**已写入**的前缀写回会话账并交给 `Release(Abort)` 登记链身份。
    WrittenPrefix,
    /// 只释放资源,不动会话账。
    Skip,
}

impl<D: DeviceClient> crate::engine::Engine<D> {
    pub(crate) async fn abandon(&mut self, err: String) -> TurnEvent {
        // **归属只从显式选择器取**（`schedule` 为本步选中的单 turn）；
        // 无选择器时才退回“活跃首”（批动作失败 = 整批失败，弃行首让泵
        // 继续 —— B5.1 的既有妥协）。⚠️ 启动失败**不得**走这里：那种 turn
        // 从没进过 `active`，猜中谁都错（见 `schedule` 的 `start_one` 失败臂）。
        let exec = self.ingress.executing();
        let turn_id = exec.or_else(|| self.ingress.first_active_id()).unwrap_or(0);
        if exec.is_none() && !self.ingress.active_is_empty() {
            owl_shared::log_warn!(
                "sched",
                "abandon 无执行选择器（批动作/循环头错误）⇒ 按活跃首弃置 turn {turn_id}"
            );
        }
        // B5.1:只弃**本步执行 turn**(批步错 = 该行失败;其余活跃行留场,
        // 由服务面继续泵 —— 全清会把无辜会话连坐)。执行选择器缺省 = 活跃首
        // (批动作失败时未选定)。
        if let Some(act) = self.ingress.take_exec() {
            // 引擎错误：账面不可信 ⇒ **不发布**已写入前缀（会话保留，前缀守卫失配自会回退全量）
            self.abandon_active(act, turn_id, AbandonPublish::Skip)
                .await;
        }
        // 准入账同步(S3b §23.2):turn 生死 = 保留额生死
        self.close_admission(turn_id);
        // **孤儿收口恒开**（不只 `turn_id == 0`）：准入账里有、活跃集里没有的
        // 条目只可能来自启动半态，收掉它是幂等且安全的（在册 turn 不被动）；
        // 恒开 = 任何没被本函数归属到的半态都能自愈，而不是等下一次巧合同形。
        let live: Vec<u64> = self.ingress.active_slice().iter().map(|a| a.id).collect();
        match self.store.finish_orphan_turns(&live) {
            Ok(reps) if !reps.is_empty() => {
                for (t, r) in reps {
                    owl_shared::log_warn!(
                        "store",
                        "孤儿 turn {t} 已收口（准入={} Grant={} 行={:?}）",
                        r.admission,
                        r.grants,
                        r.row
                    );
                }
                if let Err(e) = self.sync_pool_account() {
                    owl_shared::log_warn!("store", "孤儿收口后账同步失败：{e}");
                }
            }
            Ok(_) => {}
            Err(e) => owl_shared::log_warn!("store", "孤儿 turn 收口失败：{e}"),
        }
        TurnEvent::Failed {
            turn: turn_id,
            err: err.into(),
        }
    }

    /// **按 turn 精确终结**(B5.1 服务面契约:合批档下"取消"必须指名 turn,
    /// 否则会误杀同批的别家会话)。
    ///
    /// - 活跃:走与 `abandon` 同一条清理(块链归还/还 GDN 行/N4 节点),只弃该行;
    /// - **排队中**:只出队 + 准入账收口 + 丢弃该 turn 的残留事件(不碰设备);
    /// - 不在账:`None`(调用方如实处理 —— 竞态下 turn 可能刚自然终了)。
    pub(crate) async fn cancel_turn(&mut self, turn: u64) -> Option<TurnEvent> {
        self.cancel_turn_reason(turn, "客户端取消").await
    }

    /// 同 [`Self::cancel_turn`]，但终态文案可归因（首 token 门 = "TTFT 超时"）。
    pub(crate) async fn cancel_turn_reason(
        &mut self,
        turn: u64,
        reason: &str,
    ) -> Option<TurnEvent> {
        // 残留事件先清(否则服务面会在 Failed 之后还收到该 turn 的 Token 帧)
        self.ingress.retain_events(|e| match e {
            TurnEvent::Prefill { turn: t, .. }
            | TurnEvent::Token { turn: t, .. }
            | TurnEvent::Completed { turn: t, .. }
            | TurnEvent::Failed { turn: t, .. } => *t != turn,
            TurnEvent::Idle => true,
        });
        // **中断在 prefill 中段 ⇒ 先把"已算完的边界"钉成快照**(2026-11-03)。
        // 必须在 `take_active` **之前**:补拍要用活跃 turn 的 GDN 行与位置。
        if self.ingress.active_of(turn).is_some() {
            if let Err(e) = self.capture_abort_snap(turn).await {
                // 补拍失败不挡收摊(它只是"让已算完的前缀可复用"的加速面);
                // 但必须响亮 —— 否则下一轮会静默变成全量重算。
                owl_shared::log_warn!("snap", "中断补拍失败(turn {turn};下一轮可能全量重算): {e}");
            }
        }
        if let Some(act) = self.ingress.take_active(turn) {
            // 客户端中断（断流/取消）：**已写入**的 KV 是真内容 ⇒ 发布链身份，
            // 否则下一个同前缀请求内容寻址命中 0 ⇒ 整段重算（见 `ledger_written`）
            self.abandon_active(act, turn, AbandonPublish::WrittenPrefix)
                .await;
            self.close_admission(turn);
            return Some(TurnEvent::Failed {
                turn,
                err: format!("{reason}(活跃 turn)").into(),
            });
        }
        if self.ingress.queued_turn(turn).is_some() {
            if let Some(t) = self.ingress.take_queued_turn(turn) {
                // 排队 turn 未占设备资源(块链/GDN 行都在起 turn 时借)⇒ 只清账。
                // **会话保留**：它是 submit 时按内容身份建的持久账（F-18 的
                // "临时会话漏焚"已随 ephemeral 概念一起退休 —— 2026-11-16）。
                self.drop_queued_turn(&t);
                return Some(TurnEvent::Failed {
                    turn,
                    err: format!("{reason}(排队中)").into(),
                });
            }
        }
        None
    }

    /// **按会话终结**(服务面 `EngineReq::Abort` 的语义面):该会话的活跃 turn
    /// 优先,其次排队首;都没有 = `None`。
    ///
    /// 为什么按会话而不是按"执行 turn":合批档下活跃集有 B 个 turn,
    /// `take_exec()` 只认本步执行者 —— 客户端 A 断流时可能杀掉 B 的 turn。
    /// 服务面已按会话串行(每会话至多一个 turn 在场)⇒ 该会话的 turn 唯一。
    #[allow(dead_code)] // 仅 crate 内测试门调用（生产取消按 turn 精确指名）
    pub(crate) async fn cancel_session(&mut self, session: u64) -> Option<TurnEvent> {
        let turn = self
            .ingress
            .active_id_for_session(session)
            .or_else(|| self.ingress.queued_id_for_session(session))?;
        self.cancel_turn(turn).await
    }

    pub(crate) async fn abandon_active(
        &mut self,
        mut act: crate::sched::turn::ActiveTurn,
        turn_id: u64,
        publish: AbandonPublish,
    ) {
        debug_assert_eq!(act.id, turn_id, "abandon_active: turn id 与 act 不同源");
        // **弃置乒乓载荷（M4 步②）**：中断可能停在 stage0 入队之后的任意位置 ——
        // 管道里的 4 条流已经没有末段消费者（块随 `Release(Abort)` 归还），
        // 必须就地丢掉并告警；否则下一次 prefill 会撞「载荷身份不匹配」而报错。
        self.drop_pp_pipe("turn 中断");
        // **丢弃未 drain 的 DFlash tap 根块**（2026-11-13）：中断可能发生在
        // 首 token 之前，encode 还没补跑；根块不能随 turn 账被静默吊住。
        if let Err(e) = self.device.discard_pending_dflash_all().await {
            owl_shared::log_warn!("dflash", "turn 中断:丢弃 pending tap 失败(继续收尾): {e}");
        }
        // VLM merged 同属 turn 域；中断也要在 N4 前逐 rank 归还。
        if let Err(e) = free_vlm_prepared(&mut self.device.dev, act.vlm.take()).await {
            owl_shared::log_warn!("vlm", "turn {} 中断:归还 merged 失败: {e}", act.id);
        }
        if let Some(peer) = self.device.peer.as_mut() {
            if let Err(e) = free_vlm_prepared(peer, act.vlm_peer.take()).await {
                owl_shared::log_warn!("vlm", "turn {} 中断:归还 peer merged 失败: {e}", act.id);
            }
        }
        // 墙钟 EWMA（`Retry-After` 估算用；所有终局路径同源）
        self.ingress
            .note_turn_ms(crate::utils::now_ms().saturating_sub(act.started_ms));
        // **中断落账**(必须在 `Release(Abort)` 之前:链登记读会话账,且
        // 设备表此刻还没归还 —— 树要在这个窗口里加引用,内容才沉得住)
        if publish == AbandonPublish::WrittenPrefix {
            if let Err(e) = self.ledger_written(&act) {
                owl_shared::log_warn!("prefix", "中断落账失败(跳过链发布): {e}");
            }
        }
        // A3：中断/弃置也释放本 turn 的 Turn pin；publish 已写入的
        // 前缀仍由 session holder 保住，未发布的内容随 pin 释放回收。
        if let Err(e) = self.release_turn_snaps(act.id) {
            owl_shared::log_warn!("snap", "turn {} 中断:释放快照 pin 失败: {e}", act.id);
        }
        // ⚠️ **不在这里对账**（2026-12-21 现场：TTFT 从 0.2s 涨到 11~20s）：
        // 本 turn 的 KV 链要到紧随其后的 `StoreHook::Release(...)` 才发布，
        // 此刻它自己的新快照边界还不在树里 ⇒ 对账会把它们判成孤儿**强制作废**
        // （`force_held=true`）。而 GDN 档的前缀复用必须落在“有快照的边界”上
        // （`reuse_face` 会从命中边界往回退到最近有快照的块），快照被清
        // ⇒ `cached_tokens` 塌到 1 页 ⇒ 每轮整段重算：实测 cached=32/0%、
        // prefill 25k~40k tok、TTFT 11~20s。唯一收口点是 `Engine::store_hook`
        // 的 Release 分支（链已发布之后）。
        // **VLM turn 域 merged 根块显式归还**：它跨 chunk 存活（
        // `drain_turn_stale` keep），但 turn 结束必须自己还；否则 N4 每张图
        // 都会告警 2 块（vlm.merged.copy/peer）。缓存块 Owner::Cache 不动。
        self.device.free_vlm_merged(&act).await;
        // **草稿账作废**(§10.18):弃置路径可能停在任意一拍,ring 内容不可信。
        self.draft_ring.invalidate(act.gdn_slot);
        // 草稿账随 act(TurnSpecState)销毁(生命周期收口)。
        // H6 / GDN 行 / 归属下行 / N4 全部由 `Release(Abort)` 统一执行；
        // 弃置路径失败只 WARN，不掩盖原始错误。
        if let Err(e) = self
            .store_hook(crate::mem::StoreHook::abort(
                act.id,
                act.session_id,
                act.gdn_slot,
                publish == AbandonPublish::WrittenPrefix,
            ))
            .await
        {
            owl_shared::log_warn!("store", "Release(Abort) 失败(继续收尾): {e}");
        }
    }

    /// **中断点补一张 Tail 快照**（v4：prefill 与 generation 都覆盖）。
    ///
    /// 判据：
    /// - `fed > 0`，且至少有一个完整页（快照 key 只能挂页边界）；
    /// - 前缀缓存与快照池都在场（否则快照没有消费者）；
    /// - 取 `floor(fed/page)*page` = 最后完整页边界；generation 中断同样适用。
    async fn capture_abort_snap(&mut self, turn: u64) -> Result<()> {
        let Some(act) = self.ingress.active_of(turn) else {
            return Ok(());
        };
        let (sid, fed, prompt_len) = (act.session_id, act.fed, act.prompt_ids.len());
        let page = self.device.page1();
        let at = self
            .store
            .session_chain_blocks(sid)
            .map(|blocks| blocks * page)
            .unwrap_or(0);
        if at == 0 {
            return Ok(());
        }
        if !self.boot.cfg.knobs.prefix_cache || self.device.snap_capacity() == 0 {
            return Ok(());
        }
        // 链游标必须和当前 GDN 态同一边界才能补拍；否则 `capture_snap_at_cursor`
        // 只会拒绝，先在这里跳过，避免把无效 offset 塞进布局。
        // 若链边界恰好是刚拍过的生成段快照，只需**升级保护**，不重拍。
        //
        // **G7（2026-12-03）**：页中途断开时 `at < fed`，`at` 处的 GDN 态已
        // 过去 ⇒ 不能重拍；但生成段在 `at` 处往往已有一张 `Transient` 快照
        // （decode 逐页边界拍的）。把**它**升成 Durable 资产 —— 否则旧行为
        // 只调 reconcile，而 reclassify 对 Transient 恒拒，“保护已有边界”
        // 实际什么也没保（abort_promote 空转）。
        //
        // `at == fed` 也走同一条快路径：那里已有持久快照就是同一边界的
        // 同内容，不必再拷一次 159 MiB。
        let promoted = self
            .ingress
            .active_last_snap(turn)
            .filter(|(at_last, _)| *at_last == at)
            .map(|(_, key)| key)
            .is_some_and(|key| {
                self.store
                    .promote_snap_durable(key, owl_store::protocol::SnapRole::Tail)
            });
        if promoted {
            self.add_active_snap_point(at)?;
            self.reconcile_active_snap_layout().await?;
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.capture.abort_promote", 1, file!(), line!());
            });
            owl_shared::log_debug!(
                "snap",
                "中断补拍改为升级已有边界:session={sid:#x} 链边界 {at}（fed={fed}）⇒ Durable/Tail"
            );
            return Ok(());
        }
        if at != fed {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.capture.abort_skip", 1, file!(), line!());
            });
            owl_shared::log_debug!(
                "snap",
                "中断补拍跳过:session={sid:#x} 链边界 {at} ≠ fed {fed}（无可用快照可升）"
            );
            return Ok(());
        }
        self.add_active_snap_point(at)?;
        let captured = self
            .capture_snap_at_cursor(
                sid,
                owl_store::protocol::SnapDurability::Durable,
                owl_store::protocol::SnapRole::Tail,
            )
            .await?;
        self.reconcile_active_snap_layout().await?;
        if captured {
            let tag = if fed >= prompt_len {
                "snap.capture.abort_generation"
            } else {
                "snap.capture.abort_prefill"
            };
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(tag, 1, file!(), line!());
            });
        }
        Ok(())
    }

    pub(crate) async fn complete(
        &mut self,
        reason: crate::sched::turn::FinishReason,
    ) -> Result<TurnEvent> {
        let t_complete = std::time::Instant::now();
        // **乒乓载荷底线（M4 步②）**：末块走同步 flush ⇒ 正常收尾时管道必空；
        // 非空 = fed 与管道账脱节（结构不变量失守）⇒ 丢弃并告警（真错误由上层呈现）。
        self.drop_pp_pipe("turn 收尾");
        // **Turn 末 Tail 尾锚点（v4）**：生成段最后一页边界默认是
        // Transient（最先淘汰）；这里把该 offset 纳入布局并升级为 Tail。
        // 只改角色，不 pin：空间不足时 Tail 仍可被逐出。
        if self.boot.cfg.knobs.prefix_cache && self.device.snap_capacity() > 0 {
            if let Ok(act) = self.ingress.active_turn() {
                let sid = act.session_id;
                let page = self.device.page1();
                let at = self
                    .store
                    .session_chain_blocks(sid)
                    .map(|blocks| blocks * page)
                    .unwrap_or(0);
                // **EOS/stop 后 fed 会领先 total（out 不含 EOS；spec 轮还会把接受段之后
                // 的 token 写进 fed）**（2026-12-19 定谳）：链游标若已跨过实际输出尾部，
                // 把该边界塞进布局会被 commit_turn_ledger 判「布局点 > 前缀上限」。
                // 先按实际账 total=prompt+out 挡住；有效轮内边界快照在 execute_spec_round
                // 里同样按有效发射前缀裁剪（见 `spec.bnd.skip_stop`）。
                let total = act.prompt_ids.len().saturating_add(act.out.len());
                if at > total {
                    owl_shared::log_debug!(
                        "snap",
                        "turn 末快照跳过:session={sid:#x} 链边界 {at} > total {total}（fed={}）",
                        act.fed
                    );
                } else {
                // 同 abort：链游标落后于 fed 时没有同边界的 GDN 态可拍。
                // 旧代码仍会把 at 塞进布局并 reconcile，既无快照又可能淘汰
                // 已有合法 Tail；这里只保护**确实存在**的最近生成段边界。
                // **G7 同款修复（2026-12-03）**：`at < fed` 时 `at` 处往往已有
                // 一张 Transient 生成段快照 —— 必须**升级**它，否则旧路径
                // 的 reconcile 对 Transient 恒拒，尾锚点实际没被保护。
                let last_snap = self.ingress.active_last_snap(act.id);
                let promoted = last_snap
                    .filter(|(at_last, _)| *at_last == at)
                    .map(|(_, key)| key)
                    .is_some_and(|key| {
                        self.store
                            .promote_snap_durable(key, owl_store::protocol::SnapRole::Tail)
                    });
                owl_shared::log_debug!(
                    "snap",
                    "turn 末: session={sid:#x} at={at} fed={} prompt_end={} cached_start={} last_snap_at={:?} promoted={promoted}",
                    act.fed,
                    act.prompt_ids.len() / page * page,
                    act.cached_start,
                    last_snap.map(|(at_last, _)| at_last)
                );
                if promoted && at != act.fed {
                    if let Err(e) = self.add_active_snap_point(at) {
                        owl_shared::log_warn!("snap", "turn 末布局点追加失败: {e}");
                    } else if let Err(e) = self.reconcile_active_snap_layout().await {
                        owl_shared::log_warn!("snap", "turn 末布局压缩失败: {e}");
                    } else {
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("snap.capture.complete_promote", 1, file!(), line!());
                        });
                    }
                } else if at > 0 && at == act.fed {
                    if let Err(e) = self.add_active_snap_point(at) {
                        owl_shared::log_warn!("snap", "turn 末布局点追加失败: {e}");
                    } else {
                        match self
                            .capture_snap_at_cursor(
                                sid,
                                owl_store::protocol::SnapDurability::Durable,
                                owl_store::protocol::SnapRole::Tail,
                            )
                            .await
                        {
                            Ok(true) => {
                                owl_shared::metrics::with_metrics_store(|m| {
                                    m.counter_add("snap.capture.complete", 1, file!(), line!());
                                });
                            }
                            Ok(false) => {}
                            Err(e) => owl_shared::log_warn!(
                                "snap",
                                "turn 末 Tail 尾锚点补拍失败(继续收口): {e}"
                            ),
                        }
                        if let Err(e) = self.reconcile_active_snap_layout().await {
                            owl_shared::log_warn!("snap", "turn 末布局压缩失败: {e}");
                        }
                    }
                } else if at > 0 {
                    owl_shared::metrics::with_metrics_store(|m| {
                        m.counter_add("snap.capture.complete_skip", 1, file!(), line!());
                    });
                    owl_shared::log_debug!(
                        "snap",
                        "turn 末 Tail 补拍跳过:session={sid:#x} 链边界 {at} ≠ fed {}",
                        act.fed
                    );
                }
                }
            }
        }
        let d_tail = t_complete.elapsed();
        crate::utils::mrec("turn.complete.tail", d_tail);
        let t_mid = std::time::Instant::now();
        let mut act = self
            .ingress
            .take_exec()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "turn_end:无活跃 turn".into(),
            })?;
        // **单 turn 诊断账**:在 take_exec 之后、任何收口动作之前取快照。
        // `started_ms` = start_one 起跑;首 token 时间由 `sample_and_emit` 写。
        let now = crate::utils::now_ms();
        let first_token_ms = act.first_token_ms.unwrap_or(now);
        let prompt_tokens = act.prompt_ids.len();
        let cached_tokens = act.cached_start.min(prompt_tokens);
        let stats = crate::sched::turn::TurnStats {
            prefill_ms: first_token_ms.saturating_sub(act.started_ms),
            decode_ms: now.saturating_sub(first_token_ms),
            prompt_tokens,
            cached_tokens,
            prefill_tokens: prompt_tokens.saturating_sub(cached_tokens),
            decode_tokens: if act.first_token_ms.is_some() {
                act.out.len().saturating_sub(1)
            } else {
                0
            },
            spec_rounds: act.spec.spec_rounds,
            spec_accepted: act.spec.spec_accepted,
            spec_emitted: act.spec.spec_emitted,
        };
        // 取证(B6.3 后泄漏案):每 turn 设备余量打点(free 账由 cuda 侧 dtoh
        // 收割刷新;泄漏 = 线性下降)
        owl_shared::log_debug!(
            "vram-trace",
            "turn end: free={:.0}MiB out={} rope_gap={}",
            owl_shared::vram::free_bytes() as f64 / 1024.0 / 1024.0,
            act.out.len(),
            act.rope_gap
        );
        // spec 轮机器状态随 act(TurnSpecState)销毁 —— 跨 turn 残留
        // 结构性消失(2026-10-10 生命周期收口;原手动 spec_drafts_host 清)
        // 会话账落地(S1 收口):KV 此刻 = prompt 全量 + 生成段;GDN 状态
        // 跨 turn 连续。快照布局/尾锚点由 store 从自持 active turn_gate 读取，
        // 落账后再摘 gate（失败也不能把 gate 留在账上）。
        let ledger = self.store.commit_turn_ledger(
            act.session_id,
            owl_store::protocol::TurnLedgerCommit {
                prompt_ids: &act.prompt_ids,
                out: &act.out,
                positions: &act.positions,
                msg_snaps: &act.msg_snaps,
                msg_snap_roles: &act.msg_snap_roles,
                msg_snap_keys: &act.msg_snap_keys,
                last_snap: act.last_snap_at.zip(act.last_snap),
                img_spans: act.img_spans.clone(),
                img_pads: act.img_pads.clone(),
            },
        );
        ledger?;
        let d_ledger = t_mid.elapsed();
        crate::utils::mrec("turn.complete.ledger", d_ledger);
        let mut committed_tokens = Vec::with_capacity(act.prompt_ids.len() + act.out.len());
        committed_tokens.extend_from_slice(&act.prompt_ids);
        committed_tokens.extend_from_slice(&act.out);
        self.session_runtime
            .set_tokens(act.session_id, committed_tokens);
        let max_pos = crate::session_state::max_pos_of(&act.positions);
        self.session_runtime.set_max_pos(act.session_id, max_pos);
        self.session_runtime
            .set_positions(act.session_id, act.positions.clone());
        self.session_runtime
            .set_prompt_boundary(act.session_id, act.prompt_ids.len());
        // A3：会话账已收口，释放本 turn 的快照硬 pin（最后一个 holder 才清内容）。
        let t_rel_snaps = std::time::Instant::now();
        self.release_turn_snaps(act.id)?;
        let d_rel_snaps = t_rel_snaps.elapsed();
        let t_pre_hook = std::time::Instant::now();
        // ⚠️ **不在这里对账**（2026-12-21 现场：TTFT 从 0.2s 涨到 11~20s）：
        // 本 turn 的 KV 链要到紧随其后的 `StoreHook::Release(...)` 才发布，
        // 此刻它自己的新快照边界还不在树里 ⇒ 对账会把它们判成孤儿**强制作废**
        // （`force_held=true`）。而 GDN 档的前缀复用必须落在“有快照的边界”上
        // （`reuse_face` 会从命中边界往回退到最近有快照的块），快照被清
        // ⇒ `cached_tokens` 塌到 1 页 ⇒ 每轮整段重算：实测 cached=32/0%、
        // prefill 25k~40k tok、TTFT 11~20s。唯一收口点是 `Engine::store_hook`
        // 的 Release 分支（链已发布之后）。
        // 链登记 / 盘索引 / 表释放 / GDN 行 / 归属下行 / N4 全部由
        // `StoreHook::Release(TurnEnd)` 统一执行（Phase 3）。
        // VLM merged 是 turn 域块（无 Drop）；必须在 N4 前逐 rank 归还。
        // 失败只 WARN：N4 仍能按 Turn(t) 兜底，但不掩盖。
        if let Err(e) = free_vlm_prepared(&mut self.device.dev, act.vlm.take()).await {
            owl_shared::log_warn!("vlm", "turn {} 收尾:归还 merged 失败: {e}", act.id);
        }
        if let Some(peer) = self.device.peer.as_mut() {
            if let Err(e) = free_vlm_prepared(peer, act.vlm_peer.take()).await {
                owl_shared::log_warn!("vlm", "turn {} 收尾:归还 peer merged 失败: {e}", act.id);
            }
        }
        // **收口顺序**：先跑 Release 钩子（块链/行/N4），再无条件走准入围栏，
        // 最后才把钩子错误上抛 —— `store_hook(...)?` 直接早退会跳过收口，
        // 一次收尾失败就会把 turn 永久留在准入账里（2026-11-06 真机）。
        // **草稿 ring 内容标签**（§10.18）：本 turn 连续覆盖到 `min(ok_upto, fed)`，
        // 边界键 = 最新那张页边界快照（下次前缀命中若恢复的正是它 ⇒ 可沿用）。
        // 必须在 `Release` 之前落（行归还后 `gen` 语义就属于别的 turn 了）。
        let ring_slots = self.device.dev.pool.draft_ring_slots();
        // 草稿账是**文本影子序列**：图片/pad 不进入；`out` 全是文本。
        let draft_fed = act.draft_text_ids.len() + act.out.len();
        let (lo, upto) = self.device.dev.draft_cover.cover();
        self.draft_ring.seal(
            act.gdn_slot,
            &act.draft_text_ids,
            &act.out,
            lo,
            upto,
            draft_fed,
            ring_slots,
        );
        // **VLM merged 根块显式归还**（先于 Release/N4；缓存块不动）。
        self.device.free_vlm_merged(&act).await;
        let d_pre_hook = t_pre_hook.elapsed();
        let t_hook = std::time::Instant::now();
        let released = self
            .store_hook(crate::mem::StoreHook::turn_end(
                act.id,
                act.session_id,
                act.gdn_slot,
            ))
            .await;
        let d_store_hook = t_hook.elapsed();
        // 准入账同步(S3b §23.2):turn 生死 = 保留额生死
        let t_admit = std::time::Instant::now();
        self.close_admission(act.id);
        let d_admit = t_admit.elapsed();
        released?;
        crate::utils::mrec("turn.complete.release", t_mid.elapsed().saturating_sub(d_ledger));
        // turn 末专家缓存诊断探针（只读、无文件 I/O）；失败不改 turn 结果。
        let t_diag = std::time::Instant::now();
        if self.device.dev.boot.probes.expert_cache_diag {
            if let Err(e) = self.device.dev.boot.model.log_expert_cache_diag() {
                owl_shared::log_warn!("paged", "turn {} 专家缓存诊断失败: {e}", act.id);
            }
        }
        let d_diag = t_diag.elapsed();
        // **MoE 换页审计**（`[probes] moe_audit`；2026-12-11）：只读、零 D2H ——
        // 内核把"本步 miss 数"与"专家路由行数"写在 host-mapped `stat` 块里，
        // 这里连同 store 的专家账一起打一行，供人审计"换页是否合理"。
        // **双闸**：编译期 feature + 运行期 `[probes] moe_audit`。
        // 不编进去 ⇒ 这段在发布二进制里**不存在**（零分支、零符号）。
        // 语句级 `#[cfg]`（不是 `cfg!()`）：不编审计时这段**不进类型检查**，
        // 也不会引用被 cfg 掉的 `audit_moe_turn`（`cfg!` 是运行期常量，会报错）。
        #[cfg(feature = "moe-audit")]
        if self.device.dev.boot.probes.moe_audit {
            self.audit_moe_turn(act.id);
        }
        // P1: turn 边界 decayed-LFU 重平衡（Qwen4 paged + 显式 adaptive 才生效）。
        // 失败只 WARN：turn 已收口，旧槽表仍自洽；下一 turn 继续用旧表。
        let t_adapt = std::time::Instant::now();
        let model = std::sync::Arc::clone(&self.device.dev.boot.model);
        if let Some(q4) = model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
        {
            let env = self.device.dev.env();
            let tp = self.device.dev.boot.tp.clone();
            let face = self.device.dev.graphs.session.face_mut();
            let swaps = match q4.rebalance_expert_cache(face, env, tp.as_ref()).await {
                Ok(n) => n,
                Err(e) => {
                    owl_shared::log_warn!("paged", "turn {} adaptive 重平衡失败: {e}", act.id);
                    0
                }
            };
            if swaps > 0 {
                // **审计口径必须说清**：重平衡搬的页不是 plan 核做的 ⇒ 不进换页事件环。
                // 不静默：换了几个槽就要看见（否则对不上"事件环里没有这一笔"的疑问）。
                owl_shared::log_info!(
                    "paged",
                    "turn {} adaptive 重平衡: {swaps} 次换槽（host 侧配对搬页；不在内核换页事件环里）",
                    act.id
                );
            }
        }
        let d_adapt = t_adapt.elapsed();
        crate::utils::mrec("turn.complete.adapt", d_adapt);
        owl_shared::log_info!(
            "ttft",
            "turn {} end: tail={:?} total_setup_release={:?}",
            act.id,
            d_tail,
            t_complete.elapsed()
        );
        // **B-3d**:选择层视图态随 turn 收口(视图是 turn 域资源 —— 下一 turn
        // 的召回点重新产出;不清 = 用旧视图读新会话的块,静默错值)
        self.telemetry.sel.clear_view();
        let t_text = std::time::Instant::now();
        let mut text = self.boot.tok.decode_keep_special(&act.out);
        // stop 串命中(AGT-06):终了文本较交付给客户端的输出多了一截停止串 ⇒
        // 截回命中位置(char 边界安全,不命中则原样)
        if let Some(n) = act.trim_text_to {
            let n = crate::utils::floor_boundary(&text, n);
            text.truncate(n);
        }
        let d_text = t_text.elapsed();
        let d_total = t_complete.elapsed();
        crate::utils::mrec("turn.complete.text", d_text);
        crate::utils::mrec("turn.complete.total", d_total);
        owl_shared::log_debug!(
            "turn-prof",
            "turn={} total={:.3}ms tail={:.3} ledger={:.3} rel_snaps={:.3} pre_hook={:.3} store_hook={:.3} admit={:.3} diag={:.3} adapt={:.3} text={:.3}",
            act.id,
            d_total.as_secs_f64() * 1e3,
            d_tail.as_secs_f64() * 1e3,
            d_ledger.as_secs_f64() * 1e3,
            d_rel_snaps.as_secs_f64() * 1e3,
            d_pre_hook.as_secs_f64() * 1e3,
            d_store_hook.as_secs_f64() * 1e3,
            d_admit.as_secs_f64() * 1e3,
            d_diag.as_secs_f64() * 1e3,
            d_adapt.as_secs_f64() * 1e3,
            d_text.as_secs_f64() * 1e3,
        );
        Ok(TurnEvent::Completed {
            turn: act.id,
            text,
            finish: reason,
            stats,
        })
    }
}

impl<D: owl_iface::contract::DeviceClient> crate::engine::Engine<D> {
    /// **每轮自适应打点**（`[store.moe] adapt_every > 0`；2026-12-19）。
    ///
    /// 在**每个 decode/verify 轮结束之后**调用一次（`pump.rs` 的 SpecRound 尾）；
    /// 真正的节奏闸在模型侧（`AdaptiveState::rounds_since`），这里只做一次
    /// downcast + await。失败只 WARN：轮已落地，旧槽表仍自洽。
    ///
    /// 为什么在轮内做（而不是只在 turn 末）：128 token 的 turn = 128 轮，
    /// turn 末一拍等于“128 轮才学一次”—— 实测命中率不动（台账 §23.3）；
    /// Strata 缺省每 4 轮一拍（覆盖率 15~65% 档改成每 2 轮）。
    pub(crate) async fn moe_adapt_round(&mut self) {
        let t_adapt = std::time::Instant::now();
        let model = std::sync::Arc::clone(&self.device.dev.boot.model);
        if let Some(q4) = model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
        {
            let env = self.device.dev.env();
            let tp = self.device.dev.boot.tp.clone();
            let face = self.device.dev.graphs.session.face_mut();
            match q4.rebalance_expert_cache(face, env, tp.as_ref()).await {
                Ok(0) => {}
                Ok(n) => owl_shared::log_info!(
                    "paged",
                    "adaptive 轮内重排: {n} 次换槽（host 侧配对搬页；不在内核换页事件环里）"
                ),
                Err(e) => {
                    owl_shared::log_warn!("paged", "轮内 adaptive 重平衡失败（继续用旧槽）: {e}")
                }
            }
        }
        crate::utils::mrec("engine.adapt", t_adapt.elapsed());
    }

    /// **MoE 换页审计行**（`[probes] moe_audit`；只读、零 D2H）。
    ///
    /// 数据源 = 内核已写在 host-mapped `stat` 块里的三样东西：
    /// `stat[0]` = 最近一步的 miss 数；`stat[16+x]` = 专家 x 的累计路由行数；
    /// 块尾 = **换页事件环**（`(step, in, out, out_lastuse, kind)`，见
    /// `PagedStat::evict_records`）。再加 store 的专家账（显存/host 各几个），
    /// 回答四个审计问题：
    /// ① 这一 turn 换了多少（Σ miss）；② 每次驱逐顶掉了谁、顶得对不对（事件环）；
    /// ③ 谁最热（路由行数）；④ 账与设备态是否一致（显存专家数 vs Σ K）。
    ///
    /// **engine 只搬原始字**：去重（按累计条数）、冷热对账、分类统计全在
    /// `engine::mem::moe::audit`（审计账）—— engine 不在这里做任何判断。
    #[cfg(feature = "moe-audit")]
    fn audit_moe_turn(&mut self, turn: u64) {
        // 两个"跳过"都**出声**（WARN）：审计不生效时必须能立刻分辨是
        // ①模型类型不是 Qwen4Model（downcast 未命中）还是 ②本档没有 paged 运行时。
        // 静默 return 会让"没打出审计行"变成又一个要人猜的谜。
        let Some(q4) = self
            .device
            .dev
            .boot
            .model
            .as_any()
            .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
        else {
            owl_shared::log_warn!(
                "moe-audit",
                "turn {turn}: 模型类型不是 Qwen4Model ⇒ 审计跳过（downcast 未命中）"
            );
            return;
        };
        let Some(rt) = q4.paged_runtime_ref() else {
            owl_shared::log_warn!("moe-audit", "turn {turn}: 无 paged 运行时 ⇒ 审计跳过");
            return;
        };
        // 逐层把 host-mapped `stat` 里的已观测事实喂给 store 的审计账
        // （零 D2H、零副作用；审计逻辑与判定都在 `engine::mem::moe::audit`）。
        use owl_models::layers::qwen4::moe::paged::MoeEvictKind;
        for (layer, l) in rt.layers.iter().enumerate() {
            let stat = &l.state.stat;
            // 事件环里 kind 的字面值 → 审计账的种类；未知值保留原字（账里计异常）。
            let evict_ring: Vec<(u32, u32, u32, u32, u32)> = stat
                .evict_records()
                .into_iter()
                .map(|r| {
                    let kind = match r.kind {
                        MoeEvictKind::FreeSlot => 0,
                        MoeEvictKind::Lru => 1,
                        MoeEvictKind::Wave => 2,
                        MoeEvictKind::Unknown(w) => w,
                    };
                    (r.step, r.in_expert, r.out_expert, r.out_lastuse, kind)
                })
                .collect();
            self.moe_audit_record(
                turn,
                0,
                layer,
                stat.miss_words().first().copied().unwrap_or(0),
                stat.hotspots(),
                stat.evict_total(),
                &evict_ring,
            );
        }
        if let Some(rep) = self.moe_audit_report() {
            owl_shared::log_info!("moe-audit", "turn {turn}: {rep}");
        }
        if let Some(hot) = self.moe_audit_hot(5) {
            owl_shared::log_info!("moe-audit", "turn {turn}: {hot}");
        }
        for line in self.moe_audit_recent(3) {
            owl_shared::log_info!("moe-audit", "turn {turn}: 换页 {line}");
        }
    }
}
