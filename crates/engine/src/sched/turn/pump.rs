//! Engine 的 pump 循环 方法（impl 块）。
//!
//! 状态直接属于 `Engine` 字段，见 `parallel/state.rs`。

use super::*;

impl<D: DeviceClient> Engine<D> {
    pub async fn pump(&mut self) -> Result<TurnEvent> {
        // store 已出账的死文件在这里统一 unlink（尤其在 submit/schedule 里
        // 经 `drop_snap_asset_for_admit` 登记、但当时不能做 I/O 的路径）。
        self.pending_unlinks.flush().await;
        // **DFlash2 草稿 KV 延迟 encode**（2026-11-26）：首 token 的 Token
        // 事件已在上一拍返回；本拍调度前补跑。空队列是零开销 no-op。
        // **prefill 未完成前不 drain**：多 chunk prefill 里挂起的 tap 根块
        // 若在下一 chunk 前补 encode，会把草稿模型整段计算重新塞回首 token
        // 之前的 GPU 队列（实测 1k 文本 ≈ +0.35s，小尾块被拖成 0.6s）。
        // 留到末 chunk 产出首 token 后的下一次 pump 再统一补，TTFT 不含它。
        let prefill_in_progress = self
            .ingress
            .active()
            .ok()
            .is_some_and(|a| a.fed < a.prompt_ids.len());
        let same_live_prefill = prefill_in_progress
            && self
                .ingress
                .active()
                .ok()
                .is_some_and(|a| self.prefill_live_sync_turn == Some(a.id));
        if !same_live_prefill {
            self.sync_pending_prefill_live().await?;
        }
        if !prefill_in_progress {
            let t_dflash = std::time::Instant::now();
            self.device.dev.drain_pending_dflash().await?;
            if let Some(p) = self.device.peer.as_mut() {
                p.drain_pending_dflash().await?;
            }
            let d_dflash = t_dflash.elapsed();
            if !d_dflash.is_zero() {
                crate::utils::mrec("dflash.drain", d_dflash);
            }
        }
        // E5-M2:spec 轮多 token 事件队列优先排空(schedule 前 —— 事件序
        // 不可与下一轮调度交织)
        if let Some(ev) = self.ingress.pop_event() {
            return Ok(ev);
        }
        let prof = self.boot.cfg.knobs.probes.step_profile;
        // P2.2 侦察(2026-10-19):pump 内分段墙钟(pop-events / 头 / sched / exec / 尾)
        let t_ph0 = prof.then(std::time::Instant::now);
        // metrics 框架接线(2026-10-01 合并示范):schedule 分相计时入
        // owl_shared 全局 store(debug 展开/release 零开销);prof 时查询
        // 打印。其余 STEP_PROFILE 打点保留原样(gl-prof/srv-timing 工具链
        // 依赖其输出格式,逐点收编挂账)。
        // **§14 钩子(段边界)**:需求驱动保洁(§12.4)—— 给 store 一个**真需求**
        // (本步要长的槽数,与 `schedule` 同一份算式),它答"谁走谁进"。
        //  · 有活跃/待准入 ⇒ H1(H1 准入)/ H2(增长),need = 真 delta;
        //  · 空转 ⇒ **零需求,不搬**(§12.4 废弃了"总槽/2"这类固定水位:
        //    预搬是显式策略,不是默认行为)。
        // 保洁**先于** `schedule` 里的 `ensure_for_len`；Phase 2 起后者只纯分配，
        // 不再有同步驱逐。`ops.ensure_evicted` 是回归 canary（应恒 0）。
        // P0.3 定谳(2026-10-19):**循环头**耗时(需求驱动保洁:need/gate/housekeeping)
        // —— 它是"步墙钟 − 设备 − fill/launch − 采样"的缺口候选(此前未打点)。
        // 恒开（P0.3 定谳：纳秒级打点；`prof` 只控制下面的分相打印）——
        // 不用 `(prof || true)` 那种让人误以为有条件的形式。
        let t_loophead = Some(std::time::Instant::now());
        // 无活跃且队列空 ⇒ store 返回 None（零需求，不搬）。
        // Idle 整理由下方 H5 `idle_tick` / Maintain::{Idle,HostPressure} 负责。
        if let Some(need) = self.step_need()? {
            self.store_hook(StoreHook::capacity(need)).await?;
        }
        let loophead_ms = t_loophead
            .map(|t| t.elapsed().as_secs_f64() * 1e3)
            .unwrap_or(0.0);
        let t_lh1 = prof.then(std::time::Instant::now); // 循环头之后
        owl_shared::timer_start!("engine.pump.schedule");
        let t_sched = Some(std::time::Instant::now());
        let out = self.schedule().await?;
        let t_sc1 = prof.then(std::time::Instant::now); // schedule 之后
        if let Some(ts) = t_sched {
            let d = ts.elapsed();
            if let Some((n, avg_ms, last_ms)) = self.telemetry.hk.note_sched(d) {
                owl_shared::log_info!(
                    "sched",
                    "n={} avg={:.2}ms last={:.2}ms loophead={:.3}ms",
                    n,
                    avg_ms,
                    last_ms,
                    loophead_ms
                );
            }
        }
        owl_shared::timer_end!("engine.pump.schedule");
        if prof {
            // ⚠️ **降频**(P2.2 立案;2026-10-19):原**每步**查一次 metrics ⇒
            // 实测 **1.63ms/步**（"探针观测即污染"—— 它把 `step_profile` 档的
            // 读数整体抬高 ~8%,还让"循环外 1.55ms"成为 **探针假象**:分段打点
            // 显示 `sched→exec` 1.63ms、而 schedule 本身 ≈0 ⇒ 靶就是这一句）。
            // 改成每 64 步一次(泵循环探针面足够;静态计数零结构改动)。
            static PUMP_METRIC_TICK: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            if PUMP_METRIC_TICK
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                .is_multiple_of(64)
            {
                owl_shared::metrics::query_metrics(
                    &owl_shared::metrics::MetricsFilter::new().tag_prefix("engine.pump."),
                );
            }
        }
        match out {
            SchedulerOutput::Idle => {
                // **空转整理**(H5;`runtime.idle_compact` 缺省 **false**)。
                // false = 只做下方池缓存回收，**不预搬**；true = 每 N 拍按低水位
                // 触发、补到高水位（决策仍全在 store；无活跃 turn ⇒ 只动缓存面）。
                // **池缓存回收(空转出口;§23.9)**:server 的泵循环 `Idle` 即断,
                // `Maintain::Idle`(显式 compact 时才每 16 拍)到不了 ⇒ 在这里按时间节流清一次。
                // `RELEASE_THRESHOLD=∞` 下 turn 收尾后 free 的 GB 级临时块
                // 不主动还驱动就永远占着(实测 peer 侧 3.0 GiB)。
                let due = self.telemetry.hk.trim_due();
                if due {
                    self.telemetry.hk.mark_trim();
                    // 先排空再清:异步 free 要等流上事件落地才进池的"空闲页"表
                    for (rank, r) in [
                        (0u8, self.device.dev.graphs.session.face_mut().sync().await),
                        match self.device.peer.as_mut() {
                            Some(p) => (1u8, p.graphs.session.face_mut().sync().await),
                            None => (1u8, Ok(())),
                        },
                    ] {
                        if let Err(e) = r {
                            owl_shared::log_warn!("store", "空转排空失败(rank{rank}): {e}");
                        }
                    }
                    let t_trim = std::time::Instant::now();
                    let freed = self.device.trim_pools().await;
                    crate::utils::mrec("engine.idle.trim", t_trim.elapsed());
                    let total: u64 = freed.iter().filter_map(|(_, r)| r.as_ref().ok()).sum();
                    if total > 0 {
                        owl_shared::log_info!(
                            "store",
                            "空转池缓存回收 {:.1} MiB(逐 rank: {:?})",
                            total as f64 / 1048576.0,
                            freed
                                .iter()
                                .map(|(r, x)| (*r, x.as_ref().map(|n| n >> 20).unwrap_or(0)))
                                .collect::<Vec<_>>()
                        );
                    }
                    for (rank, r) in freed {
                        if let Err(e) = r {
                            owl_shared::log_warn!("store", "空转池缓存回收失败(rank{rank}): {e}");
                        }
                    }
                }
                // 盘上未入账死文件（旧 bug/崩溃残留）在 Idle 拍清点；只扫
                // 快照根，不动 KV 根（KV 有索引重建语义）。
                if self.telemetry.hk.disk_sweep_due() {
                    self.telemetry.hk.mark_disk_sweep();
                    if let Err(e) = self.enforce_snap_disk_budget().await {
                        owl_shared::log_warn!("store", "盘超预算回收失败: {e}");
                    }
                    if let Err(e) = self.sweep_snap_disk_orphans().await {
                        owl_shared::log_warn!("store", "盘死文件清点失败: {e}");
                    }
                }
                if let Some((slots, host_kv, host_snap)) =
                    self.idle_tick()?
                {
                    if host_kv > 0 || host_snap > 0 {
                        self.store_hook(StoreHook::host_pressure(host_kv, host_snap))
                            .await?;
                    }
                    if slots > 0 {
                        self.store_hook(StoreHook::idle(slots)).await?;
                    }
                }
                // **待落盘的 KV checkpoint**(2026-11-01 收尾):空转拍执行,
                // 一拍一个(不排队)。失败只 WARN —— 落盘是尽力而为,
                // 不许把空转打断(下一拍还有机会,内部 `CheckpointPolicy.min_gap` 另管节拍)。
                if let Some((sid, toks, tags)) = self.telemetry.hk.take_kv_checkpoint() {
                    if let Err(e) = self
                        .maybe_checkpoint_kv(sid,
                            &toks,
                            &tags,
                        )
                        .await
                    {
                        owl_shared::log_warn!(
                            "store",
                            "空转 checkpoint 失败(session={sid:#x}): {e}"
                        );
                    }
                }
                // 准入拒(S3b §23.4)等 host 侧即时终态:先回吐再报 Idle ——
                // 否则 Idle 会让服务面的泵循环在此断开,被拒 turn 的事件
                // 要等下一次提交才发得出去。
                if let Some(ev) = self.ingress.pop_event() {
                    Ok(ev)
                } else {
                    Ok(TurnEvent::Idle)
                }
            }
            SchedulerOutput::Step { begin, action } => {
                // 上一次非末 prefill 若为同一 turn 跳过了末尾同步，只有
                // “同 turn 的下一 prefill chunk”可以继续同流重叠；任何
                // begin / 其他 turn / decode / spec 动作先补同步。
                let live_continue = begin.is_none()
                    && self.prefill_live_sync_turn.is_some()
                    && matches!(action, StepAction::Prefill { .. })
                    && self
                        .ingress
                        .active()
                        .ok()
                        .is_some_and(|a| Some(a.id) == self.prefill_live_sync_turn);
                if !live_continue {
                    self.sync_pending_prefill_live().await?;
                }
                if let Some(b) = begin {
                    self.execute_begin(b).await?;
                }
                match action {
                    StepAction::Prefill {
                        chunk_ids,
                        base,
                        is_last,
                    } => {
                        if owl_shared::env_reader::flag("OWL_QWEN4_NANPROBE") {
                            owl_shared::log_debug!(
                                "nanprobe",
                                "dispatch Prefill t={} base={base} last={is_last}",
                                chunk_ids.len()
                            );
                        }
                        // 性能面:相位定相 + 包络 span(perf-framework.md §四)。
                        // 引擎 actor = current_thread 运行时 ⇒ 单线程栈配对安全;
                        // 解释器节点钩子按 env.phase 打 tag,两者同源。
                        let saved = self.device.dev.phase();
                        self.device.set_phase(owl_models::env::EvalPhase::Prefill);
                        owl_shared::timer_start!("engine.phase.prefill");
                        let r = self.execute_prefill(chunk_ids, base, is_last).await;
                        owl_shared::timer_end!("engine.phase.prefill");
                        self.device.set_phase(saved);
                        r
                    }
                    StepAction::Decode {
                        token,
                        pos,
                        kv_slot,
                        gdn_slot,
                        grew,
                    } => {
                        if owl_shared::env_reader::flag("OWL_QWEN4_NANPROBE") {
                            owl_shared::log_debug!(
                                "nanprobe",
                                "dispatch Decode token={token} pos={pos} slot={kv_slot}"
                            );
                        }
                        let saved = self.device.dev.phase();
                        self.device.set_phase(owl_models::env::EvalPhase::Decode);
                        owl_shared::timer_start!("engine.phase.decode");
                        let t_ex0 = t_ph0.map(|_| std::time::Instant::now());
                        let r = self
                            .execute_decode(token, pos, kv_slot, gdn_slot, grew)
                            .await;
                        if let (Some(p0), Some(ex0)) = (t_ph0, t_ex0) {
                            let head = ex0.duration_since(p0);
                            let exec = ex0.elapsed();
                            let lh = t_lh1.map(|t| t.duration_since(p0)).unwrap_or_default();
                            let sc = t_sc1
                                .map(|t| t.duration_since(t_lh1.unwrap_or(t)))
                                .unwrap_or_default();
                            let tail_head =
                                t_sc1.map(|t| ex0.duration_since(t)).unwrap_or_default();
                            owl_shared::log_info!(
                                "pump-phases",
                                "head={head:?} [entry→lh={lh:?} lh→sched={sc:?} sched→exec={tail_head:?}] exec={exec:?}"
                            );
                        }
                        owl_shared::timer_end!("engine.phase.decode");
                        self.device.set_phase(saved);
                        // **纯 decode 也要打自适应拍**：此前只给 SpecRound 打，
                        // depth=0 档只在 turn 末学一次（4 turns 仅 2 次，hit 29.8%）。
                        // 节奏闸仍在模型侧（adapt_every）；关档/样本不足返回 Ok(0)。
                        if r.is_ok() {
                            self.moe_adapt_round().await;
                        }
                        r
                    }
                    StepAction::BatchDecode { rows } => {
                        let saved = self.device.dev.phase();
                        self.device.set_phase(owl_models::env::EvalPhase::Decode);
                        owl_shared::timer_start!("engine.phase.batch");
                        let n = rows.len();
                        let r = self.execute_batch_decode(rows).await;
                        owl_shared::timer_end!("engine.phase.batch");
                        self.device.set_phase(saved);
                        if let Ok(ev) = &r {
                            owl_shared::log_debug!("batch", "批步完成 n={n} first={ev:?}");
                            self.moe_adapt_round().await;
                        }
                        r
                    }
                    StepAction::BatchSpec { rows } => {
                        let saved = self.device.dev.phase();
                        self.device.set_phase(owl_models::env::EvalPhase::Spec);
                        owl_shared::timer_start!("engine.phase.spec.batch");
                        let r = self.execute_batch_spec_round(rows).await;
                        owl_shared::timer_end!("engine.phase.spec.batch");
                        self.device.set_phase(saved);
                        r
                    }
                    StepAction::SpecRound {
                        token,
                        pos,
                        kv_slots,
                        gdn_slot,
                        grew,
                        depth,
                    } => {
                        let saved = self.device.dev.phase();
                        self.device.set_phase(owl_models::env::EvalPhase::Spec);
                        owl_shared::timer_start!("engine.phase.spec");
                        let r = self
                            .execute_spec_round(token, pos, kv_slots, gdn_slot, grew, depth, None)
                            .await;
                        owl_shared::timer_end!("engine.phase.spec");
                        self.device.set_phase(saved);
                        // **轮内自适应打点**（`[store.moe] adapt_every > 0`）：
                        // 每轮结束（设备已 sync）打一拍，节奏闸在模型侧。
                        // 关闭档（adapt_every=0 / adaptive=false）在模型侧立刻返回。
                        if r.is_ok() {
                            self.moe_adapt_round().await;
                        }
                        r
                    }
                }
            }
        }
    }

    /// 把推迟的 prefill 末尾整流补上（两 rank；幂等 no-op）。
    pub(crate) async fn sync_pending_prefill_live(&mut self) -> Result<()> {
        if self.prefill_live_sync_turn.take().is_none() {
            return Ok(());
        }
        if !self.device.is_pipeline() {
            self.device.dev.graphs.session.face_mut().sync().await?;
            if let Some(p) = self.device.peer.as_mut() {
                p.graphs.session.face_mut().sync().await?;
            }
        }
        Ok(())
    }

    /// 便捷入口:提交一个 turn 并泵到其完成,返回全文
    /// (多 turn 并发场景用 submit + pump 手动驱动)
    pub async fn generate(&mut self, prompt: impl Into<String>, max_new: usize) -> Result<String> {
        let id: u64 = self.submit(prompt, max_new)?;
        loop {
            match self.pump().await? {
                TurnEvent::Completed { turn, text, .. } if turn == id => return Ok(text),
                TurnEvent::Idle => {
                    return Err(ModelError::Msg(format!("generate: turn {id} 队列丢失")));
                }
                _ => {}
            }
        }
    }
}
