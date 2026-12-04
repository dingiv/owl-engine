//! **请求入口域**：排队 / 活跃 / 准入账 / turn id / 事件队列。
//!
//! 这一户拥有 `TurnLedger`。提交、排队观察、准入保护等以 turn 为主语的
//! 方法都落在这里；需要会话/设备事实时由调用方显式传入，不反向抓 `Engine`。

use super::*;
use crate::turn::TurnLedger;

/// 请求入口域（拥有 turn 生命周期账）。
pub struct Ingress {
    pub(crate) turns: TurnLedger,
}

#[allow(dead_code)] // 字段私有化迁移期的受控访问器（下一步由 exec/sched 消费）
impl Ingress {
    /// crate 内受控读（外部只用本户公开方法）。
    pub(crate) fn turns(&self) -> &TurnLedger {
        &self.turns
    }

    /// crate 内受控写。
    pub(crate) fn turns_mut(&mut self) -> &mut TurnLedger {
        &mut self.turns
    }

    pub(crate) fn new() -> Self {
        Self {
            turns: TurnLedger::new(),
        }
    }
}

impl Default for Ingress {
    fn default() -> Self {
        Self::new()
    }
}

impl Ingress {
    /// 提交后的 prompt token 数(turn 尚在队列/活跃期内有效;usage 真账
    /// 单源 —— 服务层在 submit 后即刻取用,终了后 turn 已焚,返回 None)
    pub fn turn_prompt_len(&self, turn: u64) -> Option<usize> {
        self.turns
            .queued(turn)
            .map(|t| t.prompt_ids.len())
            .or_else(|| self.turns.active_of(turn).map(|a| a.prompt_ids.len()))
    }
    /// **最近一次终了 turn 的 prompt token 数**(无卡门/诊断用:turn 终了后
    /// `turn_prompt_len` 已查不到,而测试要按"prompt 是否 32 对齐"做校准)。
    pub fn last_turn_prompt_len(&self) -> Option<usize> {
        self.turns.last_prompt_len
    }
    /// 单 turn 的**实际生成预算**（submit 夹紧后的值；`Accepted` 如实带出）。
    /// 排队/活跃两侧都查；不存在 = `None`。
    pub fn turn_max_new(&self, turn: u64) -> Option<usize> {
        self.turns
            .queue
            .iter()
            .find(|t| t.id == turn)
            .map(|t| t.spec.max_new)
            .or_else(|| {
                self.turns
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
            .turns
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
        self.turns.wait_hist
    }
    /// 排队快照（`/debug/vram → batch.queued`；最多 16 条，按等待降序）
    // 结构性豁免(2026-11-02 clippy 清理):排序键是复合比较(多字段/方向混合),抽 key 会丢掉可读性
    #[allow(clippy::unnecessary_sort_by)]
    pub fn queued_snapshot(&self, limit: usize) -> Vec<(u64, u64, u64)> {
        let now = now_ms();
        let mut v: Vec<(u64, u64, u64)> = self
            .turns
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
        self.turns.queue.len()
    }
    /// **准入排队中的候选 turn**（F-19）：`Some(id)` 表示泵循环不应因
    /// `Idle` 断流 —— `admission_on_full = Queue` 的重判与超时都靠下一次
    /// `pump`，没有外部事件时必须由服务面定时重试。
    pub fn admission_pending(&self) -> Option<u64> {
        let (id, _) = self.turns.admit_wait?;
        let cand = self.startable_queue_idx()?;
        (self.turns.queue[cand].id == id).then_some(id)
    }
    /// 本会话的 turn 集（**活跃在前，其后按排队序**）。
    ///
    /// 用途（P4）：同会话现在可以"活跃 1 条 + 排队 N 条"，而断流取消可能只带
    /// session（客户端在 `Accepted` 之前就断了）。调用方据此挑**接收方已关**的
    /// 那一条，而不是盲取消活跃 turn（否则会误杀上一条请求）。
    pub fn session_turns(&self, session: u64) -> Vec<u64> {
        self.turns
            .active
            .iter()
            .filter(|a| a.session_id == session)
            .map(|a| a.id)
            .chain(
                self.turns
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
        self.turns.queue.iter().position(|t| {
            !self
                .turns
                .active
                .iter()
                .any(|a| a.session_id == t.session_id)
        })
    }
    /// **活跃 session 集合**（盘层 session 感知淘汰输入；纯 host）。
    pub(super) fn active_session_ids(&self) -> Vec<u64> {
        self.turns.actives().map(|a| a.session_id).collect()
    }
    pub fn active_len(&self) -> usize {
        self.turns.active.len()
    }
    /// **首 token 超期清单**（服务面泵循环每拍调用；纯 host 账，零设备）。
    ///
    /// 预算在起跑时按新增 token 定（`crate::ttft_gate`）；到点仍无首 token
    /// ⇒ 调用方打日志并 `cancel_turn_reason(..., "TTFT 超时")`。
    pub(crate) fn ttft_expired(&self, now_ms: u64) -> Vec<crate::turn::TtftExpired> {
        self.turns.ttft_expired(now_ms)
    }
    /// **标记 TTFT WARN 已发出**（`warn` 档去重；纯账）。
    pub(crate) fn mark_ttft_warned(&mut self, turn: u64) -> bool {
        self.turns.mark_ttft_warned(turn)
    }
    /// 提交时**前缀命中量**(usage `cached_tokens` 真源;AGT-12):
    /// 会话守卫命中 ⇒ = 会话已缓存 token 数;未命中/无会话 ⇒ 0。
    /// **真值**:`prompt_tokens - cached_tokens` = 本 turn 实际 prefill 量。
    pub fn turn_cached_len(&self, turn: u64) -> Option<usize> {
        self.turns.queued(turn).map(|t| t.cached)
    }
    /// 活跃 turn 起始前缀命中量(AGT-12 真源;`turn` 不匹配 = None)
    pub fn active_cached_len(&self, turn: u64) -> Option<usize> {
        self.turns.active_of(turn).map(|a| a.cached_start)
    }
    /// 当前活跃 turn id(actor 侧"该发缓存纠正帧了吗"判据)
    pub fn active_turn_id(&self) -> Option<u64> {
        // B5.1:多活跃时给“本步执行 turn”;批动作(未选)= 活跃首
        self.turns
            .executing
            .or_else(|| self.turns.active.first().map(|a| a.id))
    }
    /// **全部在册 turn**（活跃在前、排队在后；断流扫描用）。
    ///
    /// 旧服务面只查 `active_turn_id()`（执行 turn / 活跃首）⇒ 多活跃档里
    /// 第二个/排队中的 turn 断流后不会被发现，资源一直挂到自然结束。
    pub(crate) fn live_turn_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.turns
            .active
            .iter()
            .map(|a| a.id)
            .chain(self.turns.queue.iter().map(|t| t.id))
    }
    /// 提交 turn(临时会话:每 turn 独立,终了即焚;行为同 M0.5)。
    /// 预算:prompt + 生成 ≤ max_context_length_tokens(= KV 槽位);超出先收缩生成
    /// (见 [`budget_clamp`]),只剩 < 1k 才拒。
    /// turn 域 spec 状态(turn 生命周期;仅活跃 turn 可触 —— 轮执行期
    /// active 恒在;turn 外触碰 = 调用序错误)
    /// 活跃 turn 的 spec 状态(**显式 Result**;见 [`TurnLedger::tspec`])。
    pub(crate) fn tspec(&mut self) -> Result<&mut TurnSpecState> {
        self.turns.tspec()
    }
    /// 只读版(同上)。
    pub(crate) fn tspec_ref(&self) -> Result<&TurnSpecState> {
        self.turns.tspec_ref()
    }

    // ── **门用控制面**（仅供 `tests/` 在同一 boot 内逐臂切档；生产不调）──
    //
    // 为什么要有：fold/合批的恒等门必须"唯一变量"——同一 boot、同一权重，
    // 只切 fold 路径/合批开关，逐 token 比。编译期常量做不到单 boot A/B。
    /// 当前活跃 turn 的容量票（P0-4；exec 子模块的块表增长入口用）。
    pub(crate) fn grant_of_session(&self, session: u64) -> Result<owl_store::ReservationId> {
        self.turns
            .active
            .iter()
            .find(|a| a.session_id == session)
            .map(|a| a.grant)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("会话 {session:#x} 无活跃 turn 的 Grant"),
            })
    }
}

impl Ingress {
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
        let act = self.turns.active().map_err(|_| {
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

impl Ingress {
    /// 把当前游标的最后完整页加入活跃 turn 的布局点（幂等）。
    ///
    /// Tail/History 布局按 token offset 计算；turn 结束/中断时生成段末尾
    /// 可能尚未出现在 submit 的候选里，必须先把 `at` 纳入再拍 Tail。
    pub(crate) fn add_active_snap_point(&mut self, at: usize) -> Result<()> {
        if at == 0 {
            return Ok(());
        }
        let act = self.turns.active_mut()?;
        if let Err(pos) = act.msg_snaps.binary_search(&at) {
            act.msg_snaps.insert(pos, at);
            act.msg_snap_roles.insert(pos, owl_store::SnapRole::Tail);
            act.msg_snap_keys.insert(pos, None);
        }
        Ok(())
    }
}

impl Ingress {
    /// prefill 边界的快照角色：prompt 末页 / 消息边界按布局角色；
    /// 可删图锚点与普通 chunk 边界都落 History。
    ///
    /// **可删图锚点（`evict_snaps`）恒落 `History`**（2026-11-13）：它们是
    /// 删除发生时的恢复面，但**不是长期资产** —— 不进 `msg_snap_keys` /
    /// `tail_snap` / `Protected`；槽位/宿主/盘紧张时与其它 History 一样先走。
    pub(crate) fn prefill_snap_role(&self, fed: usize) -> owl_store::SnapRole {
        let Ok(act) = self.turns.active() else {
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

impl Ingress {
    /// 活跃 turn 数(B5.1 多活跃;服务面灌流测量读 —— 并发是否真进引擎)。
    /// **空闲会话的最新持久快照锚点**（跨会话保护面；ABA/多会话压力）。
    ///
    /// 只保护每个**无活跃/排队 turn**会话的最后一个 Durable 快照：允许
    /// 逐 History，但不许把别人的尾锚点逐空。否则 B/C 进场后 A 的 KV
    /// 单独留在宿主/盘上也不可组合，回到 A 只能冷灌。
    pub(crate) fn idle_session_snap_anchors<D: owl_iface::contract::DeviceClient>(
        &self,
        memory: &crate::running::Memory,
        device: &crate::running::DeviceSet<D>,
    ) -> Vec<owl_store::SnapKey> {
        use std::collections::HashSet;
        let busy: HashSet<u64> = self
            .turns
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(self.turns.queue.iter().map(|t| t.session_id))
            .collect();
        let cap = device.snap_capacity().saturating_sub(1);
        if cap == 0 {
            return Vec::new(); // 只剩一个槽时保护锚点 = 无法 capture
        }
        memory
            .bank
            .sessions_iter()
            .filter(|s| !busy.contains(&s.id) && !s.tokens.is_empty())
            .filter_map(|s| memory.bank.session_persistent_snap_at(s.id).map(|(_, k)| k))
            .take(cap)
            .collect()
    }
}

impl Ingress {
    /// **准入/保洁的请求作用域保护面**（2026-11-28 结构修复）。
    ///
    /// 旧实现把 `latest_block_hashes()`（最近会话的**整条** KV 链）塞进
    /// `Protected.chains`：单会话场景里，排队请求正在申请空间，却把
    /// 自己上一轮的整条旧链钉成不可回收 ⇒ `evictable_bytes` 说能腾、
    /// `plan_need` 说 0 票，准入自锁。
    ///
    /// 新口径只保护两类真实资产：
    /// 1. 活跃 turn 的会话链（其块引用 > 1，本来也不可动；显式列出便于报告）；
    /// 2. **本次 queued turn 实际命中的复用前缀**（`match_prefix_tagged` 的
    ///    matched blocks），不是 `cached` 估值，也不是整条历史。
    ///
    /// 旧链中未被本次请求命中的尾部 = stale tail，允许 `plan_need` 回收。
    /// 删除/位置洞轮跳过命中计算（坐标系不同），保护面只留活跃链。
    pub(crate) fn admission_protect<D: owl_iface::contract::DeviceClient>(
        &mut self,
        memory: &mut crate::running::Memory,
        device: &crate::running::DeviceSet<D>,
        boot: &crate::running::BootCtx,
        turn: u64,
    ) -> Result<owl_store::Protected> {
        let mut chains: Vec<owl_store::ChainHash> = Vec::new();
        let mut snaps: Vec<owl_store::SnapKey> = Vec::new();
        for a in &self.turns.active {
            if let Some(s) = memory.bank.session_opt(a.session_id) {
                chains.extend(s.block_hashes.iter().copied());
                // **活跃会话的 GDN 锚点也必须在保护面**：只保护 KV 链不够。
                // 准入/保洁腾快照槽时若把活跃会话的最后一个可复用快照逐掉，
                // 下一轮 `reuse_face` 只能从很早的 History 边界复用（现场：
                // 170k 会话只剩 645 块，149k token 重算）。快照与 KV 是同一
                // 份前缀资产，必须成对保护。
                snaps.extend(s.msg_snap_keys.iter().flatten().copied());
                snaps.extend(s.tail_snap);
            }
            // A3：active turn 的 last_snap 是硬恢复点；即使会话布局尚未
            // 回填，也不能在准入腾位时被当冷缓存。
            snaps.extend(a.last_snap);
        }
        if boot.cfg.knobs.prefix_cache && device.dev.pool.geom.paged {
            if let Some(t) = self.turns.queue.iter().find(|t| t.id == turn) {
                if !t.prompt_ids.is_empty() {
                    let page = device.dev.pool.geom.page.max(1);
                    // **排队 turn 自己的会话锚点**：`idle_session_snap_anchors`
                    // 明确排除 busy（active/queued）会话，旧实现这里只回
                    // `snaps: Vec::new()` ⇒ 本请求自己的尾锚点在准入腾位时
                    // 反而最先被逐。保护面必须含本会话全部现有布局键 +
                    // tail_snap；KV 链与 GDN 边界同生共死。
                    if let Some(s) = memory.bank.session_opt(t.session_id) {
                        snaps.extend(s.msg_snap_keys.iter().flatten().copied());
                        snaps.extend(s.tail_snap);
                    }
                    if let Some(first) = t.deletion.as_ref().and_then(|d| d.first()) {
                        // **删图轮也要保护复用前缀**（2026-11-29 真机定谳）：
                        // leave-gap 的坐标系与旧 padded 链不同，旧实现直接跳过
                        // 命中计算 ⇒ queued turn 的 150K 前缀不在 protect_chains
                        // ⇒ store 为腾 96 页把整条 150K 链当一张 Host 票下沉，
                        // 下一拍再整链 swap-in（TTFT 6s 级）。
                        //
                        // 保护“第一段删除之前”的旧前缀：删除检测已保证逐 token
                        // 相同；幸存后缀只占少数页，下一拍按普通 tail 驱逐即可。
                        let a = first.a;
                        if a > 0 && a.is_multiple_of(page) {
                            // 先克隆命中前缀再调 `match_prefix_tagged`：后者要
                            // `memory.bank`，不能与 `session_opt` 的借用重叠。
                            let prefix = memory
                                .bank
                                .session_opt(t.session_id)
                                .filter(|s| {
                                    a <= s.tokens.len()
                                        && a <= t.prompt_ids.len()
                                        && s.tokens[..a] == t.prompt_ids[..a]
                                })
                                .map(|s| {
                                    (
                                        s.tokens[..a].to_vec(),
                                        crate::img_evict::block_tags_pos(
                                            a,
                                            page,
                                            &s.img_spans,
                                            &s.positions,
                                        ),
                                    )
                                });
                            if let Some((tokens, tags)) = prefix {
                                let (hit, _) = memory.bank.match_prefix_tagged(&tokens, &tags)?;
                                let n = hit.matched_blocks.min(hit.hashes.len());
                                chains.extend(hit.hashes[..n].iter().copied());
                            }
                        }
                    } else if t.positions_gap {
                        // gapped 续写：共享树指纹是旧坐标，按同会话
                        // `block_hashes` 的公共前缀保护（与 start 的
                        // session-local fallback 同一份边界）。
                        let common = memory
                            .bank
                            .session_opt(t.session_id)
                            .map(|s| {
                                s.tokens
                                    .iter()
                                    .zip(t.prompt_ids.iter())
                                    .take_while(|(a, b)| a == b)
                                    .count()
                            })
                            .unwrap_or(0);
                        let n = memory
                            .bank
                            .session_opt(t.session_id)
                            .map(|s| s.block_hashes.len())
                            .unwrap_or(0)
                            .min(common / page);
                        if let Some(s) = memory.bank.session_opt(t.session_id) {
                            chains.extend(s.block_hashes[..n].iter().copied());
                        }
                    } else {
                        let tags = crate::img_evict::block_tags_pos(
                            t.prompt_ids.len(),
                            page,
                            &t.img_spans,
                            &t.positions,
                        );
                        let (hit, _) = memory.bank.match_prefix_tagged(&t.prompt_ids, &tags)?;
                        let n = hit.matched_blocks.min(hit.hashes.len());
                        chains.extend(hit.hashes[..n].iter().copied());
                    }
                }
            }
        }
        snaps.sort_unstable();
        snaps.dedup();
        Ok(owl_store::Protected { chains, snaps })
    }
}

impl Ingress {
    pub(crate) fn active_is_empty(&self) -> bool {
        self.turns.active.is_empty()
    }

    pub(crate) fn active_slice(&self) -> &[crate::turn::ActiveTurn] {
        &self.turns.active
    }

    pub(crate) fn active_turn(&self) -> Result<&crate::turn::ActiveTurn> {
        self.turns.active()
    }

    pub(crate) fn active_turn_mut(&mut self) -> Result<&mut crate::turn::ActiveTurn> {
        self.turns.active_mut()
    }

    pub(crate) fn active_spec_mut(&mut self) -> Result<&mut crate::turn::TurnSpecState> {
        Ok(&mut self.turns.active_mut()?.spec)
    }

    pub(crate) fn active_id(&self, idx: usize) -> Option<u64> {
        self.turns.active.get(idx).map(|a| a.id)
    }

    pub(crate) fn queued(&self, idx: usize) -> Option<&crate::turn::Turn> {
        self.turns.queue.get(idx)
    }

    pub(crate) fn take_queued(&mut self, idx: usize) -> Option<crate::turn::Turn> {
        self.turns.queue.remove(idx)
    }

    pub(crate) fn admit_wait(&self) -> Option<(u64, std::time::Instant)> {
        self.turns.admit_wait
    }

    pub(crate) fn set_admit_wait(&mut self, turn: u64) {
        self.turns.admit_wait = Some((turn, std::time::Instant::now()));
    }

    pub(crate) fn clear_admit_wait(&mut self) {
        self.turns.admit_wait = None;
    }
    pub(crate) fn note_finished(&mut self, turn: u64) {
        self.turns.admission.note_finished(turn);
    }

    pub(crate) fn note_rejected(
        &mut self,
        session: u64,
        now_ms: u64,
        reason: crate::sched_policy::Reason,
    ) {
        self.turns.admission.note_rejected(session, now_ms, reason);
    }

    pub(crate) fn note_started(&mut self, facts: &crate::sched_policy::TurnFacts) {
        self.turns.admission.note_started(facts);
    }

    pub(crate) fn note_reject(&mut self, session: u64, code: &'static str) {
        self.turns.note_reject(session, code);
    }

    pub(crate) fn eta_ms(&self, max_batch: usize, queue_len: usize) -> u64 {
        self.turns.eta_ms(max_batch, queue_len)
    }

    pub(crate) fn push_event(&mut self, event: crate::turn::TurnEvent) {
        self.turns.pending_events.push_back(event);
    }

    pub(crate) fn select(&mut self, id: Option<u64>) {
        self.turns.select(id);
    }

    pub(crate) fn pick_decode_turn(
        &mut self,
        facts: &[crate::sched_policy::TurnFacts],
    ) -> Option<u64> {
        self.turns.phase.pick_decode_turn(facts)
    }

    pub(crate) fn decide_slots(
        &mut self,
        limits: &crate::sched_policy::Limits,
        store: &crate::sched_policy::StoreFacts,
        head: &crate::sched_policy::TurnFacts,
        now_ms: u64,
    ) -> crate::sched_policy::Verdict {
        self.turns
            .admission
            .decide_slots(limits, store, head, now_ms)
    }
}

impl Ingress {
    pub(crate) fn executing(&self) -> Option<u64> {
        self.turns.executing
    }

    pub(crate) fn first_active_id(&self) -> Option<u64> {
        self.turns.active.first().map(|a| a.id)
    }

    pub(crate) fn take_exec(&mut self) -> Option<crate::turn::ActiveTurn> {
        self.turns.take_exec()
    }

    pub(crate) fn active_of(&self, turn: u64) -> Option<&crate::turn::ActiveTurn> {
        self.turns.active_of(turn)
    }

    pub(crate) fn take_active(&mut self, turn: u64) -> Option<crate::turn::ActiveTurn> {
        self.turns.take_active(turn)
    }

    pub(crate) fn queued_turn(&self, turn: u64) -> Option<&crate::turn::Turn> {
        self.turns.queue.iter().find(|t| t.id == turn)
    }

    pub(crate) fn take_queued_turn(&mut self, turn: u64) -> Option<crate::turn::Turn> {
        let pos = self.turns.queue.iter().position(|t| t.id == turn)?;
        self.turns.queue.remove(pos)
    }

    pub(crate) fn retain_events(&mut self, mut f: impl FnMut(&crate::turn::TurnEvent) -> bool) {
        self.turns.pending_events.retain(|e| f(e));
    }

    pub(crate) fn note_turn_ms(&mut self, ms: u64) {
        self.turns.note_turn_ms(ms);
    }

    pub(crate) fn active_id_for_session(&self, session: u64) -> Option<u64> {
        self.turns
            .active
            .iter()
            .find(|a| a.session_id == session)
            .map(|a| a.id)
    }

    pub(crate) fn queued_id_for_session(&self, session: u64) -> Option<u64> {
        self.turns
            .queue
            .iter()
            .find(|t| t.session_id == session)
            .map(|t| t.id)
    }
}

impl Ingress {
    pub(crate) fn active_by_id(&self, turn: u64) -> Option<&crate::turn::ActiveTurn> {
        self.turns.active_by_id(turn)
    }

    pub(crate) fn queued_has_session(&self, session: u64) -> bool {
        self.turns.queue.iter().any(|t| t.session_id == session)
    }

    pub(crate) fn busy_session_ids(&self) -> std::collections::HashSet<u64> {
        self.turns
            .active
            .iter()
            .map(|a| a.session_id)
            .chain(self.turns.queue.iter().map(|t| t.session_id))
            .collect()
    }

    pub(crate) fn alloc_id(&mut self) -> u64 {
        self.turns.alloc_id()
    }

    pub(crate) fn enqueue(&mut self, turn: crate::turn::Turn) {
        self.turns.queue.push_back(turn);
    }

    pub(crate) fn queue_front(&self) -> Option<&crate::turn::Turn> {
        self.turns.queue.front()
    }

    pub(crate) fn pop_event(&mut self) -> Option<crate::turn::TurnEvent> {
        self.turns.pending_events.pop_front()
    }

    pub(crate) fn take_events(&mut self) -> std::collections::VecDeque<crate::turn::TurnEvent> {
        std::mem::take(&mut self.turns.pending_events)
    }

    pub(crate) fn restore_events(
        &mut self,
        events: std::collections::VecDeque<crate::turn::TurnEvent>,
    ) {
        self.turns.pending_events = events;
    }
}

impl Ingress {
    pub(crate) fn actives(&self) -> impl Iterator<Item = &crate::turn::ActiveTurn> {
        self.turns.actives()
    }

    pub(crate) fn queued_mut(&mut self, idx: usize) -> Option<&mut crate::turn::Turn> {
        self.turns.queue.get_mut(idx)
    }

    pub(crate) fn push_active(&mut self, act: crate::turn::ActiveTurn) {
        self.turns.active.push(act);
    }

    pub(crate) fn active_gdn_slot(&self) -> Option<usize> {
        self.turns.active().ok().map(|a| a.gdn_slot)
    }

    pub(crate) fn active_fed(&self) -> Option<usize> {
        self.turns.active().ok().map(|a| a.fed)
    }

    pub(crate) fn invalidate_spec_snaps_except(&mut self, keep: u64) -> usize {
        self.turns.invalidate_spec_snaps_except(keep)
    }

    pub(crate) fn admission_capacity(
        &self,
        limits: &crate::sched_policy::Limits,
        store: &crate::sched_policy::StoreFacts,
        facts: &crate::sched_policy::TurnFacts,
    ) -> crate::sched_policy::Capacity {
        self.turns.admission.capacity(limits, store, &[], facts)
    }

    pub(crate) fn queued_session_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.turns.queue.iter().map(|t| t.session_id)
    }
}
