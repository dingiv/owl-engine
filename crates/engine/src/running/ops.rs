//! Engine 的 ops 功能子模块（2026-11-30 自 running.rs 按功能拆分）。
//!
//! 方法仍以 `Engine` 的 impl 形式存在；状态归属见 `running/mod.rs`
//! 与 `spec/draft_ring.rs`、`mem/host_runtime.rs`。

use super::*;
use crate::scheduler::{prefill_align_page, prefill_step_chunk_msg};

impl<D: DeviceClient> Engine<D> {
    /// **本步的设备槽需求**(§12.4 需求驱动保洁的**真源**)。
    ///
    /// 口径 = 与 `schedule()` 里 `ensure_for_len` 的 target **同一份算式**
    /// (块长走 [`crate::scheduler::Engine::prefill_step_chunk`] 单源):
    /// - 队列里有待准入 turn ⇒ 目标 = 该 prompt 全长(准入那一刻就要覆盖);
    /// - 活跃 turn 在 prefill ⇒ 目标 = `fed + chunk`;
    /// - 活跃 turn 在 decode ⇒ 目标 = `pos + 本档 spec 轮总增长上界`
    ///   (裸 decode / MTP / DFlash2 的差别见 [`Self::generation_target`];
    ///   **上界是安全方向**:多算只是多腾几个槽(内容不丢),少算会在
    ///   纯分配 `ensure_for_len` 处响亮拒);
    /// - 无活跃且队列空 ⇒ **零需求**(§12.4:不用固定水位预搬;
    ///   预搬是显式策略,留给将来 预热/B 轴)。
    ///
    /// 返回的是"**还要长多少槽**"(已扣当前表长),不是总量。
    ///
    /// 准入分支要查一次命中面(纯 host、与 `schedule` 同一条匹配路):
    /// Δ_j = `ceil(N_j/page) − 设备已驻留的命中块数`(§12.1)—— **host 命中的
    /// 块不算省槽**(回灌时照样占槽,少算就是回灌 Exhausted)。
    // H1(Admit) 与 H2(Grow) 共用一个 Need；现行分工（2026-11-27 单入口）：
    // - `scheduler::plan_admission_start` = 地板/工作集 + store
    //   `plan_admission →（EvictThen 先下沉）→ commit_admission` 的唯一判决；
    // - `scheduler::Admission::decide_slots` = 槽位/同会话/退避；
    // - 本函数只给 pump 循环头的**保洁需求**（内容搬多少），不再做第二套准入。
    //
    // **Phase 2**:生成相位的目标必须覆盖**本 pump 内 spec 轮的 propose**,
    // 不能只算 verify 的 `pos+depth+1`;否则 ⑦ 轮末 propose 的 `ensure_for_len`
    // 会在纯分配处撞墙。
    pub(super) fn step_need(&mut self) -> Result<owl_store::Need> {
        use owl_store::NeedWhy;
        let page = self.device.page1();
        let slots_for = |tokens: usize| tokens.div_ceil(page);
        // ① 待准入(队列 front)**且无活跃**:准入即要覆盖整个 prompt。
        // (有活跃时它只是排队 —— 准入判决留给 scheduler，不许把
        //  “别人的 prompt”算成当前批的保洁缺口。)
        if self.ingress.active_is_empty() {
            if let Some(t) = self.ingress.queue_front() {
                let (sid, plen) = (t.session_id, t.prompt_ids.len());
                let dev = {
                    let tags = crate::img_evict::block_tags_pos(
                        t.prompt_ids.len(),
                        page,
                        &t.img_spans,
                        &t.positions,
                    );
                    let (hit, recall) = self.memory.match_prefix_tagged(&t.prompt_ids, &tags)?;
                    self.memory.bank.reuse_face(&hit, &recall, plen, page).1
                };
                let have = self
                    .memory
                    .bank
                    .session_opt(sid)
                    .map(|s| s.block_table.len())
                    .unwrap_or(0);
                // `dev`（复用面里在设备的块）与 `have`（会话当前表）可能指向
                // **同一批前缀**：直接相减会双重扣减（2026-11-06 真机：need=0
                // ⇒ 一拍不腾位 ⇒ ensure 撞墙）。取两者上限（安全下界；精确缺口
                // 由 `start_one_planned → ensure_start_chain` 在 plan 之后补算）。
                return Ok(owl_store::Need::kv(
                    slots_for(plen).saturating_sub(dev.max(have)),
                    NeedWhy::Admit,
                ));
            }
            return Ok(owl_store::Need::kv(0, NeedWhy::Idle));
        }
        // ② 活跃集:**逐 turn 求和**(B5.1 —— 批内每行都会长块链;只算
        // 首 turn 会少腾槽 ⇒ 批步中途 Exhausted 把整批打掉)
        let mut need = 0usize;
        for act in self.ingress.actives() {
            let target = match prefill_step_chunk_msg(
                act.fed,
                act.prompt_ids.len(),
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                prefill_align_page(self.boot.cfg.knobs.prefix_cache, self.device.page()),
                &act.msg_snaps,
                &act.evict_snaps,
                crate::engine::SNAP_MSG_MIN_SPAN,
            ) {
                Some(chunk) => act.fed + chunk,
                None => self.device.generation_target(act.fed), // 生成相位(act.fed = pos)
            };
            let have = self
                .memory
                .bank
                .session_opt(act.session_id)
                .map(|s| s.block_table.len())
                .unwrap_or(0);
            need += slots_for(target).saturating_sub(have);
        }
        Ok(owl_store::Need::kv(need, NeedWhy::Grow))
    }

    /// **实得地板回吐**(设计卷 §2.4 的"报告面"):一行说清
    /// **请求页 / 实得页 / 上下文页**——实得 < 请求 = 有耐受档的合法压缩
    /// (差额推给三层),但**必须看得见**(不许静默)。
        // 结构性豁免：参数就是 log_floor_grant 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn log_floor_grant(
        &self,
        turn_id: u64,
        floor: owl_store::TurnFloor,
        ctx_tokens: usize,
        cached_tokens: usize,
        page: usize,
        page_bytes: usize,
        granted_bytes: usize,
    ) {
        let new_ctx = ctx_tokens.saturating_sub(cached_tokens);
        let req_pages = floor.floor_pages(new_ctx, page);
        let got_pages = granted_bytes.div_ceil(page_bytes.max(1));
        let ctx_pages = ctx_tokens.div_ceil(page.max(1));
        owl_shared::log_info!(
            "store",
            "准入：turn {turn_id} 地板请求 {req_pages} 页 / **实得 {got_pages} 页**\
             (={} KiB)‖ ctx {ctx_tokens} tok（复用 {cached_tokens} / 新增 {new_ctx}）\
             = {ctx_pages} 页 ‖ 档 {}",
            granted_bytes >> 10,
            if floor.is_strict() {
                "Strict"
            } else {
                "耐受"
            }
        );
    }

    /// **拒一个待准入 turn**(§23.4):出队 + 临时会话焚毁 + `Failed` 事件入队。
    ///
    /// 不掉 `ensure_for_len` 的 `Exhausted` —— 拒的文案不带 "超预算" 字样:
    /// 那是"prompt + max_tokens > max_context_length"的专用标记(服务面据此归一化成
    /// `context_length_exceeded` 触发客户端自动 compact);池墙拒是另一类,
    /// 客户端该做的是降并发/重试。
    pub(crate) fn reject_queued_turn(
        &mut self,
        turn_id: u64,
        // 码是静态词表（与调度判决 `Reason::code()` 同一套）；调用点全是字面量
        code: &'static str,
        why: String,
        retry_after_ms: Option<u64>,
    ) -> Result<()> {
        let Some(pos) = self
            .ingress
            .turns
            .queue
            .iter()
            .position(|t| t.id == turn_id)
        else {
            return Ok(()); // 已被别处取走(幂等)
        };
        let Some(t) = self.ingress.take_queued(pos) else {
            return Ok(()); // 竞态下已被别处取走（幂等）
        };
        self.memory.drop_queued_turn(&mut self.ingress, &t);
        owl_shared::log_warn!("store", "{why}（turn {turn_id}）");
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.admit.reject", 1, file!(), line!());
        });
        // 服务面按 `admission:<code>` 翻 429 + Retry-After；缺这个前缀会
        // 落进普通 500/SSE 错误路径，agent 客户端看起来就像“请求卡死”。
        self.ingress
            .turns
            .pending_events
            .push_back(TurnEvent::Failed {
                turn: turn_id,
                err: crate::turn::TurnError::rejected(crate::turn::AdmissionReject::new(
                    code,
                    retry_after_ms,
                    why,
                )),
            });
        self.memory.sync_pool_account(&self.ingress)?;
        Ok(())
    }
}
