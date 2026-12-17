//! **池腾位运行域**：容量计划/驱逐执行。
//!
//! 单向依赖：`PoolRuntime -> Memory -> Store`。它**不**依赖 `StoreRuntime`，
//! 也不回调 `store_hook`；容量计划的落地走 `Memory::apply_verdict`。

use super::*;

pub(crate) struct PoolRuntime<'a, D: DeviceClient> {
    pub(crate) boot: &'a BootCtx,
    pub(crate) ingress: &'a mut Ingress,
    pub(crate) memory: &'a mut Memory,
    pub(crate) device: &'a mut DeviceSet<D>,
    pub(crate) telemetry: &'a mut Telemetry,
}

impl<'a, D: DeviceClient> PoolRuntime<'a, D> {
    /// **池压力保洁**(§14 钩子 H1/H2;段边界调用)—— store 的插入语义:
    /// "给你一个需求,谁该离开、谁该进来?" 本函数只负责**问**与**搬**,
    /// 判定内容全在 store([`StoreCore::plan_need`](owl_store::StoreCore::plan_need),唯一产地)。
    ///
    /// §12.4 口径:**需求驱动** —— `need` 由 [`Self::step_need`] 与 `schedule()`
    /// 的同一份算式给出;零需求不搬。宿主两个账域都关 = 直接返回(无下沉面;
    /// 与接线前行为一致)。
    /// 判定单里的 `deny` = **"即使搬空也不够"的真容量不足预警** ⇒ 响亮 WARN,
    /// 但 `out` 里能搬的照搬(下沉不丢内容);纯分配不足会在
    /// `ensure_for_len` 处响亮拒（Phase 2 后不再有同步驱逐）。
    // 唯一调用者 = `store_hook`（Acquire::Capacity / Load / Maintain）。
    // Phase 3 后 spec `snap_*` / H3/H6 均已收口；仅剩 coverage 诊断直呼。
    pub(crate) async fn pool_housekeeping(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
    ) -> Result<owl_store::Applied> {
        self.pool_housekeeping_scoped(need, extra_snaps, reconcile_pairs, None)
            .await
    }

    /// 同 [`Self::pool_housekeeping`]，但允许调用方传入**与准入 dry-run
    /// 完全同一份**保护面。准入路径必须用它：否则 dry-run 用请求作用域
    /// 保护面、执行臂用另一份保护面，`EvictThen` 仍会“承诺能搬、实际 0 票”。
    pub(crate) async fn pool_housekeeping_scoped(
        &mut self,
        need: owl_store::Need,
        extra_snaps: &[owl_store::SnapKey],
        reconcile_pairs: bool,
        protect_override: Option<owl_store::Protected>,
    ) -> Result<owl_store::Applied> {
        // 两个账域各自"宿主关 ⇒ 该账域目标清零"(旧行为:宿主关 = 不换出,**也不做无谓驱逐**;
        // 两个账域独立,不能因为状态快照域开就顺手把 KV 面 Drop 掉)
        let mut need = need;
        if !self.memory.bank.kv_host_enabled() {
            need.slots = 0;
        }
        if self.memory.bank.snap_host_budget_bytes() == 0 {
            need.snap_bytes = 0;
        }
        if need.is_zero() {
            return Ok(owl_store::Applied::default());
        }
        // 保护面由 store 计算（engine 只报 turn/请求事实）。
        let turn = self
            .ingress
            .startable_queue_idx()
            .and_then(|i| self.ingress.queued(i))
            .map(|t| t.id)
            .unwrap_or(0);
        let page = self.device.page1();
        let prefix_cache = self.boot.cfg.knobs.prefix_cache;
        let snap_capacity = self.device.snap_capacity();
        let protect = match protect_override {
            Some(mut p) => {
                self.memory.bank.augment_housekeeping_protect(
                    &mut p,
                    extra_snaps,
                    snap_capacity,
                )?;
                p
            }
            None => self.ingress.housekeeping_protect(
                &mut self.memory.bank,
                page,
                prefix_cache,
                if matches!(need.why, owl_store::NeedWhy::Idle) {
                    None
                } else {
                    Some(turn)
                },
                need.why,
                extra_snaps,
                snap_capacity,
            )?,
        };
        let mut verdict = self.memory.bank.plan_need(need, &protect)?;
        // **快照空间不足 ⇒ store 出会话级回收计划，engine 只执行**：
        // 选 victim/成对下沉优先/drop 后账全部由 store 决定；每次落账后重 plan。
        if verdict.deny.is_some() && (need.snap_bytes > 0 || need.host_snap_slots > 0) {
            let (active, queued) = self.ingress.protect_turn_facts_for_store();
            let mut tried: Vec<u64> = Vec::new();
            while verdict.deny.is_some() {
                let Some(plan) = self.memory.bank.plan_snap_reclaim_step(
                    &protect.snaps,
                    &active,
                    &queued,
                    page,
                    &tried,
                ) else {
                    break;
                };
                tried.push(plan.session);
                match self
                    .memory
                    .execute_cold_reclaim_plan(
                        self.device,
                        self.ingress,
                        &plan,
                        &active,
                        &queued,
                        page,
                    )
                    .await
                {
                    Ok(true) => {
                        self.memory.sync_pool_account(self.ingress)?;
                    }
                    Ok(false) => {}
                    Err(e) => owl_shared::log_warn!(
                        "store",
                        "快照压力回收会话 {:#x} 失败（继续）：{e}",
                        plan.session
                    ),
                }
                verdict = self.memory.bank.plan_need(need, &protect)?;
            }
        }
        // **KV 设备槽不足 ⇒ 先回收 idle 会话前缀**（2026-12-02 单请求现场）：
        //
        // `plan_need` 只能搬 refs==1 的缓存面；idle 会话的历史块 refs>1
        // （会话账 + 缓存树双持）⇒ 明明有 7305 块在设备上，可搬面只有 6 槽。
        // 准入路径的冷会话淘汰只在 `plan_admission` 之后跑，而 pump 的
        // `step_need` / `ensure_start_chain` 会先撞这条 deny；这里补同一只
        // 手：按 LRU 把**非 active/queued** 的 idle 会话成对下沉/回收，再重 plan。
        //
        // 只动 idle 会话：active/queued 的块是在飞工作集，绝不在这里抢；
        // 当前排队 turn 自己的会话也在 `busy` 里（由 admission 的最后兜底处理）。
        if verdict.deny.is_some() && need.slots > 0 {
            let free_before = self.memory.bank.slots_free();
            let (n, freed) = self
                .memory
                .evict_cold_sessions(self.device, self.ingress, need.slots, 0)
                .await;
            if n > 0 {
                owl_shared::log_warn!(
                    "store",
                    "钩子:KV 不足 ⇒ 淘汰 {n} 个 idle 会话 / 腾 {freed} 页\
                     （free {free_before}→{}，目标 {} 槽）",
                    self.memory.bank.slots_free(),
                    need.slots
                );
                verdict = self.memory.bank.plan_need(need, &protect)?;
            }
        }
        if verdict.is_noop() {
            return Ok(owl_store::Applied::default());
        }
        let (n_out, n_in) = (verdict.out.len(), verdict.in_.len());
        // **可观测性（2026-11-29 真机定谳）**：只在真有票时打 info。
        // 这行必须能回答“为什么 96 页的缺口会搬 4690 页”：
        // need / 保护链数 / 每张票的 span / 是否有 deny。
        let out_span: usize = verdict.out.iter().map(|e| e.kv_span()).sum();
        // **逐 sink 明细**（2026-12-03）：`out=N out_span=M` 无法回答“这 M 块里
        // 有多少真丢（Drop）、多少只是搬家（Host/Disk）”。现场就吃过这个亏：
        // `out=3 out_span=2503` 看着像搬家，实际是两条链被 Drop。
        let mut sinks = [0usize; 4];
        for e in &verdict.out {
            let i = match e.sink() {
                owl_store::Sink::Host => 0,
                owl_store::Sink::Disk => 1,
                owl_store::Sink::Drop => 2,
            };
            sinks[i] += 1;
        }
        let (n_host, n_disk, n_drop) = (sinks[0], sinks[1], sinks[2]);
        let span_of = |want: owl_store::Sink| -> usize {
            verdict
                .out
                .iter()
                .filter(|e| e.sink() == want)
                .map(|e| e.kv_span())
                .sum()
        };
        if n_out > 0 || verdict.deny.is_some() {
            owl_shared::log_info!(
                "store",
                "腾位计划: why={:?} need_slots={} snap_bytes={} protect_chains={} protect_snaps={} in={} out={} out_span={} host={}({}) disk={}({}) drop={}({}) deny={:?}",
                need.why,
                need.slots,
                need.snap_bytes,
                protect.chains.len(),
                protect.snaps.len(),
                n_in,
                n_out,
                out_span,
                n_host,
                span_of(owl_store::Sink::Host),
                n_disk,
                span_of(owl_store::Sink::Disk),
                n_drop,
                span_of(owl_store::Sink::Drop),
                verdict.deny
            );
            // **逐票明细**（最多 4 张；`out=3 out_span=2503` 看不出谁在 Drop，
            // 2026-12-03 现场就因此误判成"两条链在搬家"）。
            let mut detail = String::new();
            for e in verdict.out.iter().take(4) {
                if !detail.is_empty() {
                    detail.push_str(" | ");
                }
                match e.chain() {
                    Some(c) => {
                        detail.push_str(&format!("{:?} {:?} span={}", c, e.sink(), e.kv_span()))
                    }
                    None => detail.push_str(&format!("snap {:?}", e.sink())),
                }
            }
            if verdict.out.len() > 4 {
                detail.push_str(&format!(" | …+{}", verdict.out.len() - 4));
            }
            owl_shared::log_info!("store", "  逐票: {detail}");
            // 一张 Host 票的 span 远大于缺口 = 整链下沉放大（历史 TTFT 元凶）。
            let relief = need.slots.max(need.host_kv_slots).max(1);
            if out_span > relief.saturating_mul(4) && out_span >= 128 {
                owl_shared::log_warn!(
                    "store",
                    "整链下沉放大: need={} out_span={} protect_chains={}（应只逐尾块/保护复用前缀）",
                    relief,
                    out_span,
                    protect.chains.len()
                );
            }
        }
        if let Some(why) = &verdict.deny {
            // **按账域分级**（2026-12-21 用户裁决）：只有 **KV** 凑不够才是
            // “真容量不足”；**状态快照域（GDN 快照）凑不够 = 加速面降级** ——
            // 快照内容可重算（2026-12-04 裁决：加速面不许拒绝服务），
            // 低水位→高水位这种软目标凑不满是正常结局，不是“容量不足”。
            // 旧实现两句同款 WARN，现场直接把一次 38K 单请求看成“空间不足”
            // （实测那拍 KV 需求 0 槽 / 自由 5691 页，缺的只是 151.9MiB 快照压力目标）。
            //
            // **日志限流**(2026-10-19；压力节点每拍都跑 ⇒ 不限流必刷屏)：
            // 首条 + 每 64 条打一次，带累计数；计数本身逐次入 metrics，不丢。
            let kv_short = need.slots > 0 || need.host_kv_slots > 0;
            let n = self.telemetry.hk.note_degrade();
            if kv_short {
                if n == 1 || n.is_multiple_of(64) {
                    owl_shared::log_warn!(
                        "store",
                        "钩子:需求凑不够(真容量不足预警,累计 {n} 次):{why}"
                    );
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.degrade", 1, file!(), line!());
                });
            } else {
                if n == 1 || n.is_multiple_of(64) {
                    owl_shared::log_info!(
                        "store",
                        "快照压力降级(加速面可重算;KV 未缺，累计 {n} 次):{why}"
                    );
                }
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("store.snap.degrade", 1, file!(), line!());
                });
            }
        }
        let applied = self
            .memory
            .apply_verdict(self.ingress, self.device, self.telemetry, &verdict)
            .await?;
        if reconcile_pairs {
            self.memory
                .reconcile_idle_session_pairs(self.device, self.ingress)
                .await?;
        }
        owl_shared::log_debug!(
            "store",
            "钩子({:?}) 判 out={n_out} in={n_in} ⇒ 搬:KV 下沉 {} 驱逐 {} 溢盘 {} 回灌 {} / 快照 下沉 {} 溢盘 {} 丢 {} / 跳过 {}",
            need.why,
            applied.offloaded,
            applied.dropped,
            applied.spilled,
            applied.onloaded,
            applied.snap_offloaded,
            applied.snap_spilled,
            applied.snap_dropped,
            applied.skipped_busy
        );
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.hook.out", applied.offloaded as u64, file!(), line!());
            m.counter_add("store.hook.drop", applied.dropped as u64, file!(), line!());
            m.counter_add("store.hook.in", applied.onloaded as u64, file!(), line!());
            m.counter_add(
                "store.hook.snap.out",
                applied.snap_offloaded as u64,
                file!(),
                line!(),
            );
            m.counter_add(
                "store.hook.snap.drop",
                applied.snap_dropped as u64,
                file!(),
                line!(),
            );
            m.counter_add("store.hook.spill", applied.spilled as u64, file!(), line!());
            m.counter_add(
                "store.hook.snap.spill",
                applied.snap_spilled as u64,
                file!(),
                line!(),
            );
            m.counter_add(
                "store.hook.busy",
                applied.skipped_busy as u64,
                file!(),
                line!(),
            );
        });
        Ok(applied)
    }
}
