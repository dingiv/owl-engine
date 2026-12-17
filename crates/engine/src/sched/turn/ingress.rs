//! **请求入口域**：排队 / 活跃 / 准入账 / turn id / 事件队列。
//!
//! 这一户拥有 `TurnLedger`。提交、排队观察、准入保护等以 turn 为主语的
//! 方法都落在这里；需要会话/设备事实时由调用方显式传入，不反向抓 `Engine`。

// FIXME: 不允许像这么搞啊！你必须要显示的导入所有你要要的啊。
use super::*;

impl TurnLedger {
    /// 提交后的 prompt token 数(turn 尚在队列/活跃期内有效;usage 真账
    /// 单源 —— 服务层在 submit 后即刻取用,终了后 turn 已焚,返回 None)
    pub fn turn_prompt_len(&self, turn: u64) -> Option<usize> {
        self
            .queued(turn)
            .map(|t| t.prompt_ids.len())
            .or_else(|| self.active_of(turn).map(|a| a.prompt_ids.len()))
    }
    /// **最近一次终了 turn 的 prompt token 数**(无卡门/诊断用:turn 终了后
    /// `turn_prompt_len` 已查不到,而测试要按"prompt 是否 32 对齐"做校准)。
    pub fn last_turn_prompt_len(&self) -> Option<usize> {
        self.last_prompt_len
    }
    /// 单 turn 的**实际生成预算**（submit 夹紧后的值；`Accepted` 如实带出）。
    /// 排队/活跃两侧都查；不存在 = `None`。
    pub fn turn_max_new(&self, turn: u64) -> Option<usize> {
        self
            .queue
            .iter()
            .find(|t| t.id == turn)
            .map(|t| t.spec.max_new)
            .or_else(|| {
                self
                    .active
                    .iter()
                    .find(|a| a.id == turn)
                    .map(|a| a.max_new)
            })
    }
    /// 拒绝分桶快照（会话, 码, 次数；按次数降序，最多 `limit` 条）
    // 结构性豁免(2026-11-02 clippy 清理):排序键是复合比较(多字段/方向混合),抽 key 会丢掉可读性
    #[allow(clippy::unnecessary_sort_by)]
    pub fn reject_snapshot(&self, limit: usize) -> Vec<(u64, String, u64)> {
        let mut v: Vec<(u64, String, u64)> = self
            .reject_stats
            .iter()
            .map(|((s, c), n)| (*s, c.clone(), *n))
            .collect();
        v.sort_by(|a, b| b.2.cmp(&a.2));
        v.truncate(limit);
        v
    }
    /// 排队时长直方图（`<50ms / <200ms / <1s / <5s / ≥5s`）
    pub fn wait_hist(&self) -> [u64; 5] {
        self.wait_hist
    }
    /// 排队快照（`/debug/vram → batch.queued`；最多 16 条，按等待降序）
    // 结构性豁免(2026-11-02 clippy 清理):排序键是复合比较(多字段/方向混合),抽 key 会丢掉可读性
    #[allow(clippy::unnecessary_sort_by)]
    pub fn queued_snapshot(&self, limit: usize) -> Vec<(u64, u64, u64)> {
        let now = now_ms();
        let mut v: Vec<(u64, u64, u64)> = self
            .queue
            .iter()
            .map(|t| (t.id, t.session_id, now.saturating_sub(t.submitted_ms)))
            .collect();
        v.sort_by(|a, b| b.2.cmp(&a.2));
        v.truncate(limit);
        v
    }
    /// 队列长度(待跑 turn 数;服务面诊断/准入门读)。
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }
    /// **准入排队中的候选 turn**（F-19）：`Some(id)` 表示泵循环不应因
    /// `Idle` 断流 —— `admission_on_full = Queue` 的重判与超时都靠下一次
    /// `pump`，没有外部事件时必须由服务面定时重试。
    pub fn admission_pending(&self) -> Option<u64> {
        let (id, _) = self.admit_wait?;
        let cand = self.startable_queue_idx()?;
        (self.queue[cand].id == id).then_some(id)
    }
    /// 本会话的 turn 集（**活跃在前，其后按排队序**）。
    ///
    /// 用途（P4）：同会话现在可以"活跃 1 条 + 排队 N 条"，而断流取消可能只带
    /// session（客户端在 `Accepted` 之前就断了）。调用方据此挑**接收方已关**的
    /// 那一条，而不是盲取消活跃 turn（否则会误杀上一条请求）。
    pub fn session_turns(&self, session: u64) -> Vec<u64> {
        self
            .active
            .iter()
            .filter(|a| a.session_id == session)
            .map(|a| a.id)
            .chain(
                self
                    .queue
                    .iter()
                    .filter(|t| t.session_id == session)
                    .map(|t| t.id),
            )
            .collect()
    }
    /// **本拍可起跑的候选** = 队列里第一个"会话无活跃 turn"的排队项。
    ///
    /// 2026-11-16 P4：同会话串行的**唯一判据**。同会话后继 turn 排在队里等
    /// 前一个终了（`Reason::SessionBusy` 因此只在 `sched_policy` 单测里作为
    /// 不变量出现）；不同会话按 FIFO，不插队。
    ///
    /// 为什么"按位置取第一个"就够：同一会话的多个排队 turn 里，最靠前的那个
    /// 总是先被选中（前面的位置优先），所以不存在"后一个抢跑"。
    pub(crate) fn startable_queue_idx(&self) -> Option<usize> {
        self.queue.iter().position(|t| {
            !self
                .active
                .iter()
                .any(|a| a.session_id == t.session_id)
        })
    }
    /// **活跃 session 集合**（盘层 session 感知淘汰输入；纯 host）。
    pub(crate) fn active_session_ids(&self) -> Vec<u64> {
        self.actives().map(|a| a.session_id).collect()
    }
    pub fn active_len(&self) -> usize {
        self.active.len()
    }
    /// 提交时**前缀命中量**(usage `cached_tokens` 真源;AGT-12):
    /// 会话守卫命中 ⇒ = 会话已缓存 token 数;未命中/无会话 ⇒ 0。
    /// **真值**:`prompt_tokens - cached_tokens` = 本 turn 实际 prefill 量。
    pub fn turn_cached_len(&self, turn: u64) -> Option<usize> {
        self.queued(turn).map(|t| t.cached)
    }
    /// 活跃 turn 起始前缀命中量(AGT-12 真源;`turn` 不匹配 = None)
    pub fn active_cached_len(&self, turn: u64) -> Option<usize> {
        self.active_of(turn).map(|a| a.cached_start)
    }
    /// 当前活跃 turn id(actor 侧"该发缓存纠正帧了吗"判据)
    pub fn active_turn_id(&self) -> Option<u64> {
        // B5.1:多活跃时给“本步执行 turn”;批动作(未选)= 活跃首
        self
            .executing
            .or_else(|| self.active.first().map(|a| a.id))
    }
    /// **全部在册 turn**（活跃在前、排队在后；断流扫描用）。
    ///
    /// 旧服务面只查 `active_turn_id()`（执行 turn / 活跃首）⇒ 多活跃档里
    /// 第二个/排队中的 turn 断流后不会被发现，资源一直挂到自然结束。
    pub(crate) fn live_turn_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self
            .active
            .iter()
            .map(|a| a.id)
            .chain(self.queue.iter().map(|t| t.id))
    }
    // ── **门用控制面**（仅供 `tests/` 在同一 boot 内逐臂切档；生产不调）──
    //
    // 为什么要有：fold/合批的恒等门必须"唯一变量"——同一 boot、同一权重，
    // 只切 fold 路径/合批开关，逐 token 比。编译期常量做不到单 boot A/B。
    /// 当前活跃 turn 的容量票（P0-4；exec 子模块的块表增长入口用）。
    pub(crate) fn grant_of_session(&self, session: u64) -> Result<owl_store::ReservationId> {
        self
            .active
            .iter()
            .find(|a| a.session_id == session)
            .map(|a| a.grant)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("会话 {session:#x} 无活跃 turn 的 Grant"),
            })
    }
}

impl TurnLedger {
    /// 取本 turn 已喂入 KV 的 token 段 `[lo, hi)`(= `prompt_ids ++ out`)。
    /// 越过已喂面 = **结构性拒**(快照边界不得越过 KV 真实内容 —— 静默截断
    /// 会让快照身份与实际内容脱节)。
    /// 本 turn 的 token 链区间 `[lo, hi)`(快照边界段来源;`coverage.rs` 回算
    /// 块身份同用 —— 链身份必须与索引登记同源)。
    pub(crate) fn tokens_upto(&self, lo: usize, hi: usize) -> Result<Vec<u32>> {
        self.tokens_upto_with(lo, hi, &[])
    }
    /// 同上,但 `hi` 越过 `act.out` 尾时由 `tail` 补(spec 轮内边界快照专用:
    /// 本轮已提交的 token 还在 `toks` 里,尚未进 `out`)。越界 = 响亮拒。
    pub(crate) fn tokens_upto_with(&self, lo: usize, hi: usize, tail: &[u32]) -> Result<Vec<u32>> {
        let act = self.active().map_err(|_| {
            ModelError::Msg("无活跃 turn:快照边界必须落在本 turn 的 token 链上".into())
        })?;
        let plen = act.prompt_ids.len();
        let mut seg = Vec::with_capacity(hi.saturating_sub(lo));
        for i in lo..hi {
            if i < plen {
                seg.push(act.prompt_ids[i]);
            } else {
                let j = i - plen;
                // `out` 在先,`tail` 接在 `out` 尾之后(单源位置:不乱猜)
                let t = match act.out.get(j) {
                    Some(t) => Some(*t),
                    None => j
                        .checked_sub(act.out.len())
                        .and_then(|k| tail.get(k))
                        .copied(),
                };
                match t {
                    Some(t) => seg.push(t),
                    None => {
                        return Err(ModelError::Msg(format!(
                            "快照边界越界:token {i} 未喂(plen={plen} out={} tail={})",
                            act.out.len(),
                            tail.len()
                        )))
                    }
                }
            }
        }
        Ok(seg)
    }
}

impl TurnLedger {
    /// 把当前游标的最后完整页加入活跃 turn 的布局点（幂等）。
    ///
    /// Tail/History 布局按 token offset 计算；turn 结束/中断时生成段末尾
    /// 可能尚未出现在 submit 的候选里，必须先把 `at` 纳入再拍 Tail。
    pub(crate) fn add_active_snap_point(&mut self, at: usize) -> Result<()> {
        if at == 0 {
            return Ok(());
        }
        let act = self.active_mut()?;
        if let Err(pos) = act.msg_snaps.binary_search(&at) {
            act.msg_snaps.insert(pos, at);
            act.msg_snap_roles.insert(pos, owl_store::SnapRole::Tail);
            act.msg_snap_keys.insert(pos, None);
        }
        Ok(())
    }
}

impl TurnLedger {
    /// prefill 边界的快照角色：prompt 末页 / 消息边界按布局角色；
    /// 可删图锚点与普通 chunk 边界都落 History。
    ///
    /// **可删图锚点（`evict_snaps`）恒落 `History`**（2026-11-13）：它们是
    /// 删除发生时的恢复面，但**不是长期资产** —— 不进 `msg_snap_keys` /
    /// `tail_snap` / `Protected`；槽位/宿主/盘紧张时与其它 History 一样先走。
    pub(crate) fn prefill_snap_role(&self, fed: usize) -> owl_store::SnapRole {
        let Ok(act) = self.active() else {
            return owl_store::SnapRole::History;
        };
        if fed >= act.prompt_ids.len() {
            return owl_store::SnapRole::Tail;
        }
        // 布局角色优先：消息边界点可能同时是可删图锚点，但它在
        // msg_snaps 里被标成 Tail/History，不能按图锚点降成 History。
        if let Ok(i) = act.msg_snaps.binary_search(&fed) {
            return act
                .msg_snap_roles
                .get(i)
                .copied()
                .unwrap_or(owl_store::SnapRole::History);
        }
        if act.evict_snaps.binary_search(&fed).is_ok() {
            return owl_store::SnapRole::History;
        }
        owl_store::SnapRole::History
    }
}

impl TurnLedger {
    /// 活跃 turn 数(B5.1 多活跃;服务面灌流测量读 —— 并发是否真进引擎)。
    /// **空闲会话的最新持久快照锚点**（跨会话保护面；ABA/多会话压力）。
    ///
    /// 只保护每个**无活跃/排队 turn**会话的最后一个 Durable 快照：允许
    /// 逐 History，但不许把别人的尾锚点逐空。否则 B/C 进场后 A 的 KV
    /// 单独留在宿主/盘上也不可组合，回到 A 只能冷灌。
    pub(crate) fn idle_session_snap_anchors<D: owl_iface::contract::DeviceClient>(
        &self,
        store: &Store,
        device: &crate::engine::DeviceSet<D>,
    ) -> Vec<owl_store::SnapKey> {
        use std::collections::HashSet;
        let busy: HashSet<u64> = self
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(self.queue.iter().map(|t| t.session_id))
            .collect();
        // 给活跃 turn 的旧尾/本次捕获**留出至少一个设备槽**：若把 4 槽全
        // 划给 idle 锚点，新会话/新尾的 capture 会因无受害者可选而被静默跳过，
        // 下一轮追问自然 cached=0（8135 多会话现场：短会话抢跑后长会话只剩旧点）。
        let active_last = self
            .active
            .iter()
            .filter(|a| a.last_snap.is_some())
            .count();
        let cap = device
            .snap_capacity()
            .saturating_sub(1 + active_last);
        if cap == 0 {
            return Vec::new();
        }
        // **LRU 最近优先**：会话表是 HashMap，旧实现 `.take(cap)` 取到的是
        // 随机几条会话；多会话轮转时正在追问的那条会话锚点会被漏保护，
        // 随后被别的会话 capture 挤掉（fetch 不回来 ⇒ 整段重算）。
        let mut idle: Vec<(u64, u64, owl_store::SnapKey)> = store
            .iter_sessions()
            .filter(|s| !busy.contains(&s.id) && !s.tokens.is_empty())
            .filter_map(|s| {
                store
                    .session_persistent_snap_at(s.id)
                    .map(|(_, k)| (s.id, s.last_use, k))
            })
            .collect();
        idle.sort_by_key(|(id, last_use, _)| (std::cmp::Reverse(*last_use), *id));
        idle.truncate(cap);
        idle.into_iter().map(|(_, _, k)| k).collect()
    }
}

impl TurnLedger {
    /// 收集 turn 账的**事实**（布局键/锚点）；不枚举保护 block。
    fn protect_turn_facts(
        &self,
    ) -> (
        Vec<owl_store::ProtectTurnFact>, // FIXME: 你这里为什么要使用这个类型 ProtectTurnFact？你暴露是不是？你想想，是不是暴露了过多的东东西到这个engine模块啊？你engine模块是不是僭越了？
        Vec<owl_store::ProtectTurnFact>,
    ) {
        let active = self
            .active
            .iter()
            .map(|a| owl_store::ProtectTurnFact {
                session: a.session_id,
                msg_snap_keys: a.msg_snap_keys.clone(),
                last_snap: a.last_snap,
                reuse_snap: a.reuse_snap,
            })
            .collect();
        let queued = self
            .queue
            .iter()
            .map(|t| owl_store::ProtectTurnFact {
                session: t.session_id,
                msg_snap_keys: t.msg_snap_keys.clone(),
                last_snap: None,
                reuse_snap: None,
            })
            .collect();
        (active, queued)
    }

    /// 当前排队 turn 的前缀匹配事实（只报原始 prompt/位置/图像账；
    /// 块指纹与保护名单由 store 算）。
    pub(crate) fn queued_prompt_fact(&self, turn: u64) -> Option<owl_store::ProtectPromptFact<'_>> {
        let t = self.queue.iter().find(|t| t.id == turn)?;
        if t.prompt_ids.is_empty() {
            return None;
        }
        Some(owl_store::ProtectPromptFact {
            session: t.session_id,
            prompt_ids: &t.prompt_ids,
            img_spans: &t.img_spans,
            positions: &t.positions,
            positions_gap: t.positions_gap,
            deletion_first_a: t.deletion.as_ref().and_then(|d| d.first()).map(|f| f.a),
            deletion_ranges: t
                .deletion
                .as_ref()
                .map(|d| d.ranges.as_slice())
                .unwrap_or(&[]),
        })
    }

    /// **准入/保洁的请求作用域保护面**：engine 只报事实，保护 block/snapshot
    /// 名单由 store 的准入保护钩子决定。
    ///
    /// 生产路径已改走 `Store::plan_admission_for_request`（保护面 + 准入
    /// dry-run 同源一次算完）；本方法保留给引擎内测试直接验证保护面。
    #[cfg(test)]
    pub(crate) fn admission_protect(
        &self,
        bank: &mut owl_store::Store,
        page: usize,
        prefix_cache: bool,
        turn: u64,
    ) -> Result<owl_store::Protected> {
        let (active, queued) = self.protect_turn_facts();
        let queued_prompt = self.queued_prompt_fact(turn);
        Ok(bank.protect_admission(page, prefix_cache, &active, &queued, queued_prompt)?)
    }

    /// **保洁面保护**（pool_housekeeping）：store 算保护名单，并自行追加
    /// 最近/空闲锚点；engine 不 pin block。
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub(crate) fn housekeeping_protect(
        &self,
        bank: &mut owl_store::Store,
        page: usize,
        prefix_cache: bool,
        turn: Option<u64>,
        need_why: owl_store::NeedWhy,
        extra_snaps: &[owl_store::SnapKey],
        snap_capacity: usize,
    ) -> Result<owl_store::Protected> {
        let (active, queued) = self.protect_turn_facts();
        let queued_prompt = turn.and_then(|id| self.queued_prompt_fact(id));
        Ok(bank.protect_housekeeping(
            page,
            prefix_cache,
            &active,
            &queued,
            queued_prompt,
            need_why,
            extra_snaps,
            snap_capacity,
        )?)
    }

    /// **只保护当前 busy 会话事实 + 显式额外链/快照**（turn 启动/回灌面）。
    pub(crate) fn busy_protect(
        &self,
        bank: &mut owl_store::Store,
        extra_chains: &[owl_store::ChainHash],
        extra_snaps: &[owl_store::SnapKey],
    ) -> Result<owl_store::Protected> {
        let (active, queued) = self.protect_turn_facts();
        Ok(bank.protect_busy(&active, &queued, extra_chains, extra_snaps)?)
    }

    /// 给 store 提供 turn 事实（用于 `protected_snaps_for_drop`）。
    pub(crate) fn protect_turn_facts_for_store(
        &self,
    ) -> (
        Vec<owl_store::ProtectTurnFact>,
        Vec<owl_store::ProtectTurnFact>,
    ) {
        self.protect_turn_facts()
    }
}

impl TurnLedger {
    pub(crate) fn active_is_empty(&self) -> bool {
        self.active.is_empty()
    }

    pub(crate) fn active_slice(&self) -> &[crate::sched::turn::ActiveTurn] {
        &self.active
    }

    pub(crate) fn active_turn(&self) -> Result<&crate::sched::turn::ActiveTurn> {
        self.active()
    }

    pub(crate) fn active_turn_mut(&mut self) -> Result<&mut crate::sched::turn::ActiveTurn> {
        self.active_mut()
    }

    pub(crate) fn active_id(&self, idx: usize) -> Option<u64> {
        self.active.get(idx).map(|a| a.id)
    }

    pub(crate) fn queued_at(&self, idx: usize) -> Option<&crate::sched::turn::Turn> {
        self.queue.get(idx)
    }

    pub(crate) fn take_queued(&mut self, idx: usize) -> Option<crate::sched::turn::Turn> {
        self.queue.remove(idx)
    }

    pub(crate) fn admit_wait(&self) -> Option<(u64, std::time::Instant)> {
        self.admit_wait
    }

    pub(crate) fn set_admit_wait(&mut self, turn: u64) {
        self.admit_wait = Some((turn, std::time::Instant::now()));
    }

    pub(crate) fn clear_admit_wait(&mut self) {
        self.admit_wait = None;
    }
    pub(crate) fn note_finished(&mut self, turn: u64) {
        self.admission.note_finished(turn);
    }

    pub(crate) fn note_rejected(
        &mut self,
        session: u64,
        now_ms: u64,
        reason: crate::sched::Reason,
    ) {
        self.admission.note_rejected(session, now_ms, reason);
    }

    pub(crate) fn note_started(&mut self, facts: &crate::sched::TurnFacts) {
        self.admission.note_started(facts);
    }

    pub(crate) fn push_event(&mut self, event: crate::sched::turn::TurnEvent) {
        self.pending_events.push_back(event);
    }

    pub(crate) fn pick_decode_turn(
        &mut self,
        facts: &[crate::sched::TurnFacts],
    ) -> Option<u64> {
        self.phase.pick_decode_turn(facts)
    }

    pub(crate) fn decide_slots(
        &mut self,
        limits: &crate::sched::Limits,
        store: &owl_store::StoreFacts,
        head: &crate::sched::TurnFacts,
        now_ms: u64,
    ) -> crate::sched::Verdict {
        self
            .admission
            .decide_slots(limits, store, head, now_ms)
    }
}

impl TurnLedger {
    pub(crate) fn executing(&self) -> Option<u64> {
        self.executing
    }

    pub(crate) fn first_active_id(&self) -> Option<u64> {
        self.active.first().map(|a| a.id)
    }

    pub(crate) fn queued_turn(&self, turn: u64) -> Option<&crate::sched::turn::Turn> {
        self.queue.iter().find(|t| t.id == turn)
    }

    pub(crate) fn take_queued_turn(&mut self, turn: u64) -> Option<crate::sched::turn::Turn> {
        let pos = self.queue.iter().position(|t| t.id == turn)?;
        self.queue.remove(pos)
    }

    pub(crate) fn retain_events(&mut self, mut f: impl FnMut(&crate::sched::turn::TurnEvent) -> bool) {
        self.pending_events.retain(|e| f(e));
    }

    pub(crate) fn active_id_for_session(&self, session: u64) -> Option<u64> {
        self
            .active
            .iter()
            .find(|a| a.session_id == session)
            .map(|a| a.id)
    }

    pub(crate) fn queued_id_for_session(&self, session: u64) -> Option<u64> {
        self
            .queue
            .iter()
            .find(|t| t.session_id == session)
            .map(|t| t.id)
    }
}

impl TurnLedger {
    pub(crate) fn queued_has_session(&self, session: u64) -> bool {
        self.queue.iter().any(|t| t.session_id == session)
    }

    pub(crate) fn busy_session_ids(&self) -> std::collections::HashSet<u64> {
        self
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(self.queue.iter().map(|t| t.session_id))
            .collect()
    }

    pub(crate) fn enqueue(&mut self, turn: crate::sched::turn::Turn) {
        self.queue.push_back(turn);
    }

    pub(crate) fn queue_front(&self) -> Option<&crate::sched::turn::Turn> {
        self.queue.front()
    }

    pub(crate) fn pop_event(&mut self) -> Option<crate::sched::turn::TurnEvent> {
        self.pending_events.pop_front()
    }

    pub(crate) fn take_events(&mut self) -> std::collections::VecDeque<crate::sched::turn::TurnEvent> {
        std::mem::take(&mut self.pending_events)
    }

    pub(crate) fn restore_events(
        &mut self,
        events: std::collections::VecDeque<crate::sched::turn::TurnEvent>,
    ) {
        self.pending_events = events;
    }
}

impl TurnLedger {
    pub(crate) fn queued_mut(&mut self, idx: usize) -> Option<&mut crate::sched::turn::Turn> {
        self.queue.get_mut(idx)
    }

    pub(crate) fn push_active(&mut self, act: crate::sched::turn::ActiveTurn) {
        self.active.push(act);
    }

    pub(crate) fn active_gdn_slot(&self) -> Option<usize> {
        self.active().ok().map(|a| a.gdn_slot)
    }

    pub(crate) fn active_fed(&self) -> Option<usize> {
        self.active().ok().map(|a| a.fed)
    }

    pub(crate) fn admission_capacity(
        &self,
        limits: &crate::sched::Limits,
        store: &owl_store::StoreFacts,
        facts: &crate::sched::TurnFacts,
    ) -> crate::sched::Capacity {
        self.admission.capacity(limits, store, &[], facts)
    }

    pub(crate) fn queued_session_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.queue.iter().map(|t| t.session_id)
    }
}

impl Default for TurnLedger {
    fn default() -> Self {
        Self::new()
    }
}
