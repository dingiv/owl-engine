//! 会话注册表与会话资产投影。
//!
//! 从 `session.rs` 拆出：`SessionTable` 只负责会话身份、LRU/内容匹配；
//! 不持有 Store，也不做跨腿生命周期编排。公开路径保持不变。

use super::{AgentSession, Result};

/// **L1 快照键沿用**(纯;2026-11-12 二刀)。
///
/// 按 token offset 对齐上一轮的 `msg_snaps` / `msg_snap_keys`:纯 append
/// (前缀守卫生效)时位置一一对应;新出现的边界 = `None`(等本 turn 拍)。
/// old 位置不在 new 里(截短/回撤)= 丢弃;old 键已被逐出 = `None`。
pub fn carry_msg_snap_keys(
    old_points: &[usize],
    old_keys: &[Option<crate::SnapKey>],
    new_points: &[usize],
) -> Vec<Option<crate::SnapKey>> {
    let mut out = vec![None; new_points.len()];
    for (i, at) in new_points.iter().enumerate() {
        if let Ok(j) = old_points.binary_search(at) {
            out[i] = old_keys.get(j).copied().flatten();
        }
    }
    out
}

/// **L1 会话资产只读投影**(2026-11-12 三层架构)。
///
/// 只回答"这个会话拥有哪些资产":历史长度、尾锚点快照、消息边界;
/// 不暴露物理槽号 / tier —— 那些属于 L2/L3。
#[derive(Clone, Debug)]
pub struct SessionAssets {
    /// 会话 id。
    pub id: u64,
    /// 会话历史长度(token；`tokens.len()` 的唯一投影)。
    pub history_len: usize,
    /// 本会话的尾锚点快照(L1 资产;`None` = 无/已逐出)。
    pub tail_snap: Option<crate::SnapKey>,
    /// 尾锚点 offset（页对齐 token）。
    pub tail_at: Option<usize>,
    /// 持久快照布局点（Tail + History；页对齐 token offset；升序）。
    pub msg_snaps: Vec<usize>,
    /// 与 `msg_snaps` 同序的角色。
    pub msg_snap_roles: Vec<crate::SnapRole>,
    /// 与 `msg_snaps` 同序的快照键（`None` = 未拍/已逐出）
    pub msg_snap_keys: Vec<Option<crate::SnapKey>>,
    /// 是否为 leave-gap 后的本地链（仅 turn 内）
    pub local_chain: bool,
    /// LRU 触达时钟(越小越老；仅淘汰顺序用)。
    pub last_use: u64,
}

/// **内容身份匹配的尾部容差**（token）。
///
/// 客户端把新消息接在会话账后面时，BPE 会在**接缝**处重新合并（会话账末尾
/// 1~3 个 token 的编号可能变）⇒ "短方被完整覆盖"允许末尾这么多对不上。
///
/// **不能大**：容差就是"认错对话"的窗口 —— 容差 ≥ chat 模板前缀长度时，
/// 无关对话只靠模板前缀就能匹配上（2026-11-16 真机故障形态：每个请求都
/// 命中 MRU 会话，`cached_tokens` 报一个假 32）。
pub const MATCH_TAIL_TOLERANCE: usize = 4;

/// **回缩（严格前缀）臂的尾部容差**（2026-12-03）。
///
/// 场景：会话账是 `system + user(a1 + a2) + 生成段`，新请求是 `system + user(a1)`
/// —— 内容是真前缀，但**模板尾巴**不同：账里 a1 后面接 `\n\n + a2`，新请求
/// 后面直接接 `<|im_end|>` + assistant 起手。公共前缀因此停在 a1 末尾，
/// 与"较短一方"差的是这几枚模板 token（实测 9~14 个，取决于客户端有没有在
/// 内容后再塞指令）。
///
/// 判据只对 `prompt.len() < ref_len`（**真·变短**）生效：
/// - 扩展臂（等长/变长）不许放宽 —— 那是"换尾分叉"，放宽就会认错对话；
/// - 上限必须小：容差就是"认错对话"的窗口（见 [`MATCH_TAIL_TOLERANCE`] 注）。
///   16 足以覆盖模板收尾（`\n<|im_end|><|im_start|>assistant\n` + think 空块），
///   又远小于任何有区分度的用户内容。
pub const TRUNCATION_TAIL_TOLERANCE: usize = 16;

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// 会话注册表(E2b 多会话:会话 × 块链 × GDN 格绑定;池容量策略在
/// 引擎侧账房)
#[derive(Default, Debug)]
pub struct SessionTable {
    sessions: std::collections::HashMap<u64, AgentSession>,
    next_id: u64,
    /// E5:LRU 触达时钟(get_or_create 递增;会话账 last_use)
    tick: u64,
}

impl SessionTable {
    /// **会话账查询**(显式 `Result`;2026-10-17 裁决:账缺失**不 panic**)。
    pub fn session(&self, id: u64) -> Result<&AgentSession> {
        self.sessions
            .get(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// **空闲期的最近会话 KV pin**（只给 `Maintain::Idle`，不进准入）。
    ///
    /// 与准入保护面严格分开：准入用 `admission_protect(turn)` 的**实际复用
    /// 前缀**，这里用最近会话的整条当前链，目的只是让 Idle housekeeping
    /// 不要把刚用完的 200k 前缀下沉/搬盘；下一轮 admission 仍可按零复用
    /// 回收 stale tail，不会自锁。
    pub fn recent_session_chain(&self) -> Vec<crate::ChainHash> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .map(|s| s.block_hashes.clone())
            .unwrap_or_default()
    }

    /// **最近会话的尾锚点快照**（保护面；2026-11-27 244k 重启只命中 4k 的根因）。
    ///
    /// GDN 快照是独立算法；Tail 不是 pin，压力下会被逐。关停/空闲维护必须
    /// 把当前会话的尾锚点列为保护，否则 KV 全在盘上也没有可组合的 GDN 边界。
    pub fn latest_tail_snap(&self) -> Option<crate::SnapKey> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.tail_snap)
    }

    /// **最近会话最后一个持久布局快照**（Tail/History 中最新一个非空键）。
    ///
    /// `tail_snap` 可能是生成段 `Transient`（不可落盘）；真正能支撑重启
    /// 召回的是 `msg_snap_keys` 里最后一个 Durable 边界。保护/刷盘都要用它。
    pub fn latest_persistent_snap(&self) -> Option<crate::SnapKey> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.msg_snap_keys.iter().rev().find_map(|k| *k))
    }

    /// **最近会话最后一个持久快照的 (token offset, key)**。
    ///
    /// 关停刷盘用：KV 只能刷到这张快照的边界；超出部分的 KV 没有 GDN
    /// 状态可组合，刷了也是不可复用的垃圾。
    pub fn latest_persistent_snap_at(&self) -> Option<(usize, crate::SnapKey)> {
        self.sessions
            .values()
            .max_by_key(|s| s.last_use)
            .and_then(|s| s.persistent_snap_at())
    }

    /// 指定会话的最后一个持久快照 `(token offset, key)`。
    pub fn persistent_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.get(&id)?.persistent_snap_at()
    }

    /// 指定会话的最后一个**可复用**快照 `(token offset, key)`（过期锚点用）。
    pub fn latest_reusable_snap_at(&self, id: u64) -> Option<(usize, crate::SnapKey)> {
        self.sessions.get(&id)?.latest_reusable_snap_at()
    }

    /// 同上(可变)。
    pub fn session_mut(&mut self, id: u64) -> Result<&mut AgentSession> {
        self.sessions
            .get_mut(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// 把会话从账中取出（所有权转移；用于"销毁旧账 → 新建替换"路径）。
    /// 取出后调用方必须在所有成功/失败路径把新账 `put` 回来。
    pub fn take(&mut self, id: u64) -> Result<AgentSession> {
        self.sessions
            .remove(&id)
            .ok_or_else(|| owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账缺失(会话 {id} 不在账)"),
            })
    }

    /// 把新账放回表中（`take` 的配对口；重复 id = 结构错，响亮拒绝）。
    pub fn put(&mut self, session: AgentSession) -> Result<()> {
        let id = session.id;
        if self.sessions.insert(id, session).is_some() {
            return Err(owl_iface::contract::ModelError::EngineInvariant {
                what: format!("会话账重复插入(会话 {id} 已在账)"),
            });
        }
        self.next_id = self.next_id.max(id.saturating_add(1));
        Ok(())
    }

    /// 新表(空账；首次 `submit` 隐式建会话)。
    pub fn new() -> Self {
        Self::default()
    }

    /// 取或建(首次 submit 隐式建会话;session_id = 0 起步)。
    ///
    /// **S2b(§28)**:会话**不再占 GDN 行**(行 = 活跃 turn 的资源,随 turn 借还)
    /// ⇒ 建会话不再有"格耗尽"这条路,也不再需要"LRU 逐出会话"来腾格。
    /// 能挂多少会话只受**缓存面 + 宿主预算**约束(§2.3 的目标形态)。
    pub fn get_or_create(&mut self, id: Option<u64>) -> Result<(u64, &mut AgentSession)> {
        // **临时会话**（`id == None` = 客户端没给会话 id ⇒ 不会有下一轮）：
        // turn 收尾要连草稿链一起还（草稿链不可按内容复用，留着只会把
        // 单链容量的 MTP 页池吃干）。显式 id 的会话照旧跨 turn 保留。
        let ephemeral = id.is_none();
        let id = id.unwrap_or_else(|| {
            let id = self.next_id;
            self.next_id += 1;
            id
        });
        self.tick += 1;
        let tick = self.tick;
        // 已存在会话直接复用(不占新格;last_use 触达 = LRU 新鲜度);
        // 不存在则新建。两路同一条收口，无需二次查表。
        let next = self.next_id;
        let s = self
            .sessions
            .entry(id)
            .or_insert_with(|| {
                let mut fresh = AgentSession::new(id, 0);
                fresh.ephemeral = ephemeral;
                fresh
            });
        s.last_use = tick;
        self.next_id = next.max(id + 1);
        Ok((id, s))
    }

    /// **会话身份 = 内容身份**:在**空闲**会话里找与 `prompt` 最长公共前缀的
    /// 一条(原始算法 §32;2026-11-16)。
    ///
    /// - **完整覆盖**：公共前缀必须盖住 `min(会话可见长, prompt 长)` ——
    ///   同一条对话的续写（会话账 ⊑ prompt）或客户端截短重发（prompt ⊑ 会话账）
    ///   都满足；只在**模板前缀**上撞车的无关对话盖不住 ⇒ 不算。
    ///   ⚠️ 这条 2026-11-16 真机定谳：只按"≥ 一页"判会让所有请求都匹配到
    ///   MRU 会话（chat 模板的 `<|im_start|>system…` 本身就超过一页），
    ///   于是每轮都把别人的账 rebase 掉（`cached_tokens` 假命中 32）。
    /// - `min_tokens` = 命中下限(实参 = 一页):更短的对话没有区分度;
    /// - 平手取 `last_use` 最大(MRU):同前缀的两条会话里,刚用过的那条才是
    ///   客户端正在续写的那条;
    /// - `busy` = 活跃/排队会话:它们的账是"未来态"(尾部正在写),不参与匹配
    ///   —— 匹配到它们会让 P4 的同会话串行把两个不相干的请求串成一串。
    ///
    /// 返回 `(会话 id, 命中可见 token 数)`;`None` = 没有会话够格(调用方新建)。
    /// 匹配是**只读**的(不 touch `last_use`):"命中"只有引擎确认要续写时才成立。
    pub fn match_prefix(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        if prompt.is_empty() {
            return None;
        }
        // (id, 命中长度, last_use, 是否精确覆盖)
        let mut best: Option<(u64, usize, u64, bool)> = None;
        for s in self.sessions.values() {
            if busy.contains(&s.id) {
                continue;
            }
            // 上界剪枝:(tokens 的可见长 ≤ tokens.len(),故它只是**上界**)
            // 连上界都赢不过现最佳就不必扫。取 `<` 而非 `<=`:平手仍可能
            // 靠 MRU 胜出。
            if let Some((_, bn, _, _)) = best {
                if s.tokens.len().min(prompt.len()) < bn {
                    continue;
                }
            }
            // 参考长 = **上一轮 prompt 段**（不含生成段）。账不可信（未收口/
            // pad 坏）⇒ 该会话退出身份匹配，不猜一个数字。
            let Some(ref_len) = s.prompt_visible_len() else {
                continue;
            };
            let n = s.common_prefix_text(prompt);
            // 短的一方必须被完整覆盖（接缝处允许 `MATCH_TAIL_TOLERANCE`）。
            //
            // **图像尾部例外**（2026-12-01）：GUI agent 每轮换截图时，图像内容
            // 在中间改变 ⇒ 公共前缀停在图像段起点，旧账的 prompt 段无法被完整
            // 覆盖。此时仍应认作同一条对话：前缀文本相同，图像差异由
            // `image_pad_law` / 块身份处理；否则每轮都新建会话，丢掉图片尾部
            // KV，64K 上下文会多 prefill 6–11k token。
            let at_image = s
                .img_spans
                .iter()
                .any(|sp| sp.evict && sp.text_start <= n && n < sp.text_end);
            // **长前缀 + 可删图**：真实 GUI agent 的图像位置会随上一轮
            // leave-gap/页对齐移动，`n` 未必精确落在旧 `text_start` 内；
            // 只要公共前缀覆盖较短一方的 ≥75% 且旧账有可删图，仍认作同一
            // 条对话。短前缀不走这条，避免系统提示撞车。
            //
            // 85% 太高：GUI agent 滑窗删**最老一张**时，公共前缀会停在第一张
            // 图的位置（3080 实测 66k/81k = 81.5%）⇒ 新建 session、整个后缀
            // 不复用。75% 覆盖该形状，同时仍要求旧账有 evict 图 + ≥32k 前缀。
            const LONG_IMAGE_PREFIX: usize = 32 * 1024;
            const LONG_IMAGE_COVERAGE_PCT: usize = 75;
            let shorter = ref_len.min(prompt.len());
            let long_image_continuation = n >= LONG_IMAGE_PREFIX
                && n.saturating_mul(100) >= shorter.saturating_mul(LONG_IMAGE_COVERAGE_PCT)
                && s.img_spans.iter().any(|sp| sp.evict);
            // **回缩臂**：新 prompt 比会话账短 ⇒ 允许模板尾巴这几枚 token 不齐
            // （2026-12-03：`A = a1+a2` 之后来 `A' = a1` 时，旧判据差 9 token 判不成
            // 同一会话 ⇒ 每个形状都新建会话，GDN 行与快照成倍膨胀）。
            let tail_tol = if prompt.len() < ref_len {
                TRUNCATION_TAIL_TOLERANCE
            } else {
                MATCH_TAIL_TOLERANCE
            };
            if n < min_tokens || (n + tail_tol < shorter && !at_image && !long_image_continuation) {
                owl_shared::log_debug!(
                    "session",
                    "身份匹配否决: session={:#x} n={} ref_len={} prompt_len={} shorter={} tol={}{}",
                    s.id,
                    n,
                    ref_len,
                    prompt.len(),
                    shorter,
                    tail_tol,
                    if n < min_tokens {
                        " (低于一页下限)"
                    } else {
                        ""
                    }
                );
                continue;
            }
            // **同长命中时「精确覆盖」优先于「容差覆盖」**（2026-12-03）：
            // 回缩臂放宽到 `TRUNCATION_TAIL_TOLERANCE` 之后，"只共享系统提示
            // 的另一条长会话"也可能凑出同样的 n；真正被完整覆盖的那条才是
            // 这条对话。仍同长再按 MRU。
            let exact = n + tail_tol >= ref_len;
            let better = match best {
                None => true,
                Some((_, bn, bl, bexact)) => {
                    n > bn
                        || (n == bn && exact && !bexact)
                        || (n == bn && exact == bexact && s.last_use > bl)
                }
            };
            if better {
                best = Some((s.id, n, s.last_use, exact));
            }
        }
        best.map(|(id, n, _, _)| (id, n))
    }

    /// **图像内容变化时的会话身份**（2026-12-01）。
    ///
    /// 与 [`Self::match_prefix`] 同律，但比较的是**去掉图像段后的文本投影**：
    /// - 老账必须有可删图像（否则不属于本路径）；
    /// - 新 prompt 的投影由调用方给（已去掉图像占位）；
    /// - 仍要求投影公共前缀**完整覆盖较短一方**，避免只靠系统提示撞车。
    ///
    /// 返回 `(会话 id, 文本投影公共前缀)`。
    pub fn match_prefix_text_only(
        &self,
        prompt: &[u32],
        min_tokens: usize,
        busy: &std::collections::HashSet<u64>,
    ) -> Option<(u64, usize)> {
        if prompt.is_empty() {
            return None;
        }
        let mut best: Option<(u64, usize, u64)> = None;
        for s in self.sessions.values() {
            if busy.contains(&s.id) || !s.img_spans.iter().any(|sp| sp.evict) {
                continue;
            }
            let Some(old) = s.visible_prompt_without_images() else {
                continue;
            };
            if old.is_empty() {
                continue;
            }
            let n = common_prefix_len(&old, prompt);
            if n < min_tokens || n + MATCH_TAIL_TOLERANCE < old.len().min(prompt.len()) {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, bn, bl)) => n > bn || (n == bn && s.last_use > bl),
            };
            if better {
                best = Some((s.id, n, s.last_use));
            }
        }
        best.map(|(id, n, _)| (id, n))
    }

    /// E5:LRU 逐出候选(最老触达;调用方保证无活跃 turn ——
    /// actor 纪律:submit 与 pump 不相交)。None = 表空
    pub fn lru_victim(&self) -> Option<u64> {
        self.sessions
            .values()
            .min_by_key(|s| s.last_use)
            .map(|s| s.id)
    }

    /// 会话数（会话表上限的判据；F-22）。
    /// 会话数（会话表上限的判据；F-22）。
    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    /// 会话表是否为空。
    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }

    /// **LRU 淘汰候选（排除忙碌会话）**：`busy` 至少包含活跃/排队 turn 的
    /// 会话 id；空闲会话才可被淘汰（设备表在 turn 收口已归还，淘汰只丢
    /// host token 历史 ⇒ 下轮全量重算，正确性不变）。
    pub fn lru_victim_excluding(&self, busy: &std::collections::HashSet<u64>) -> Option<u64> {
        self.sessions
            .values()
            .filter(|s| !busy.contains(&s.id))
            .min_by_key(|s| s.last_use)
            .map(|s| s.id)
    }

    /// 按 id 查会话账(不存在 = `None`；带错误的入口是
    /// [`Self::session`]/[`Self::session_mut`])。
    pub fn get(&self, id: u64) -> Option<&AgentSession> {
        self.sessions.get(&id)
    }

    /// 按 id 查会话账(可变;不存在 = `None`)。
    pub fn get_mut(&mut self, id: u64) -> Option<&mut AgentSession> {
        self.sessions.get_mut(&id)
    }

    /// 全部会话(只读;会话资产投影 / 诊断)。
    pub fn iter(&self) -> impl Iterator<Item = &AgentSession> {
        self.sessions.values()
    }

    /// **L1 资产只读投影**(`/debug/vram` 的 `sessions` 面;按会话 id 升序)。
    pub fn assets(&self) -> Vec<SessionAssets> {
        let mut out: Vec<SessionAssets> = self
            .sessions
            .values()
            .map(|s| SessionAssets {
                id: s.id,
                history_len: s.tokens.len(),
                tail_snap: s.tail_snap,
                tail_at: s.tail_at,
                msg_snaps: s.msg_snaps.clone(),
                msg_snap_roles: s.msg_snap_roles.clone(),
                msg_snap_keys: s.msg_snap_keys.clone(),
                local_chain: s.local_chain,
                last_use: s.last_use,
            })
            .collect();
        out.sort_by_key(|s| s.id);
        out
    }

    /// 会话结束(客户端显式关闭;KV 区域归还 —— M0.5 单槽 = 账本清理)
    pub fn close(&mut self, id: u64) -> Result<()> {
        self.sessions
            .remove(&id)
            .map(|_| ())
            .ok_or_else(|| owl_iface::contract::ModelError::Msg(format!("session {id} 不存在")))?;
        Ok(())
    }
}

#[cfg(test)]
mod truncation_tests {
    use super::*;

    fn session(tokens: Vec<u32>) -> AgentSession {
        let mut s = AgentSession::new(1, 0);
        s.tokens = tokens;
        s.prompt_boundary = s.tokens.len();
        s
    }

    /// **回缩**：`A = a1 + a2` 之后来 `A' = a1`（模板尾巴差 9 token）必须认作同一会话。
    ///
    /// 2026-12-03 现场：a1 是 11.6k token 的真前缀，只差 `<|im_end|>`/assistant
    /// 起手那 9 枚 ⇒ 旧容差 4 判失败 ⇒ 每换一次形状就新建会话。
    #[test]
    fn truncation_matches_same_session_across_template_tail() {
        let a1: Vec<u32> = (1000..1500).collect();
        let mut full = a1.clone();
        full.extend(2000..2500); // a2
        let mut t = SessionTable::default();
        t.sessions.insert(1, session(full.clone()));

        // 新 prompt = a1 + 模板尾巴（9 枚不同的 token）
        let mut shrink = a1.clone();
        shrink.extend(9000..9009);
        let hit = t.match_prefix(&shrink, 32, &Default::default());
        assert_eq!(hit.map(|(_, n)| n), Some(a1.len()), "回缩必须认作同一会话");

        // 对照：内容里换掉尾部 40 token（真分叉）⇒ 不许认
        let mut diverge = a1.clone();
        diverge.truncate(a1.len() - 40);
        diverge.extend(7000..7049);
        assert!(
            t.match_prefix(&diverge, 32, &Default::default()).is_none(),
            "内容真分叉不得被模板容差放过"
        );
    }

    /// **扩展臂不放宽**：等长换尾（a1+a2 → a1+a3）仍按 4 token 容差判，不许认错。
    #[test]
    fn extension_arm_keeps_strict_tolerance() {
        let a1: Vec<u32> = (1000..1500).collect();
        let mut full = a1.clone();
        full.extend(2000..2500);
        let mut t = SessionTable::default();
        t.sessions.insert(1, session(full));

        let mut other_tail = a1.clone();
        other_tail.extend(3000..3500); // a3：等长换尾
        assert!(
            t.match_prefix(&other_tail, 32, &Default::default())
                .is_none(),
            "换尾分叉不是同一会话"
        );
    }
}
