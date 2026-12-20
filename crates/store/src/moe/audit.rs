//! **MoE 换页的审计账**（2026-12-11）。
//!
//! 为什么在 store：决策跑在 GPU 内核里（性能最优，别搬），但"它为什么这么换、
//! 换得对不对"必须能被人看见。**看见**这件事属于账房 —— 和专家分布账
//! （[`crate::moe::MoeResidency`]）同屋：一个记"现在谁在哪"，一个记"它怎么动的"。
//!
//! 边界：
//! - **零 I/O、零设备**：只吃调用方喂进来的已观测事实（内核写在 host-mapped
//!   `stat` 块里的 miss 数、路由行数、换页事件环），不做任何 D2H、不碰 `DeviceClient`；
//! - **不改决策**：审计只记录 + 判定，绝不影响下一次换页；
//! - **有界**：环形缓冲 + 计数器，跑多久都不会涨内存。
//!
//! 能回答的：
//! - 每层累计换入次数、换页节奏（哪些 turn 在动）、单步尖峰；
//! - **每次驱逐顶掉了谁**（内核事件环：`(step, in, out, out_lastuse, kind)`），
//!   以及"顶掉的是否比来者更热"（拿热度直方图对账 —— 这是**策略提示**，不是错）；
//! - 环被覆盖掉多少条（轨迹缺口显式记账，不当成"没发生"）；
//! - 账 vs 设备态是否自洽（显存专家数 == 槽占用）。
//!
//! 明确答不了的：`out_lastuse` 只能证明"被顶者不是本步用过的"，**不能**证明
//! 它是全槽最冷 —— 那是内核 LRU 的现场比较，host 只看到被选中的那个值。
//!
//! ## 数据流（一句话）
//!
//! `owl_moe_paged_plan_f32`（GPU，串行落户）→ host-mapped `stat` 块
//! → engine `audit_moe_turn`（turn 末，零 D2H）→ 本模块 `record`
//! → `summary` / `verdict` / `hottest` / `recent_moves_text`（打一行）。

use std::collections::VecDeque;

use crate::moe::{MoeCensus, MoeGeom};

/// 换页事件的种类（与内核 `kind` 字一一对应；未知字单独一档，**不静默归并**）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeMoveKind {
    /// 空闲槽改嫁：旧主本步未被路由（内核 kind=0）。
    FreeSlot,
    /// 单波 LRU 选的受害槽（内核 kind=1）。
    Lru,
    /// 多波覆盖的受害槽（内核 kind=2）。
    Wave,
    /// 内核写了本账不认识的字（两侧布局脱钩的唯一信号）。
    Unknown(u32),
}

impl MoeMoveKind {
    pub(crate) fn from_word(word: u32) -> Self {
        match word {
            0 => Self::FreeSlot,
            1 => Self::Lru,
            2 => Self::Wave,
            other => Self::Unknown(other),
        }
    }
}

/// 一次换页（内核事件环解出来的一条）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeMove {
    /// 内核步号。
    pub step: u32,
    /// 换入的专家号。
    pub in_expert: u32,
    /// 被顶掉的专家号。
    pub out_expert: u32,
    /// 被顶掉专家的最近使用步号（内核现场快照）。
    pub out_lastuse: u32,
    /// 换页种类（空闲槽改嫁 / LRU / 多波覆盖 / 未知）。
    pub kind: MoeMoveKind,
}

/// 一次采样（一个 turn 末的某层）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeAuditSample {
    /// turn 序号。
    pub turn: u64,
    /// turn 内步号。
    pub step: u64,
    /// 层号。
    pub layer: usize,
    /// 本步本层换入的专家数（内核 `stat[0]`；最近一次 plan 发射的快照）。
    pub miss: u32,
    /// 本层累计路由行数（长度 = 本地 E）。**空 = 本档没有 plan 核**
    /// （K=E 全驻留档，见 `attach_paged` 的 boot 警告）。
    pub hot: Vec<u32>,
    /// 内核事件环**累计**条数（单调；0 = 环未启用或从未发生换页）。
    /// 采样是快照、环是累积态 ⇒ 去重靠这个单调数。
    pub evict_total: u32,
    /// 环内记录（最老 → 最新；最多 = 环容量）。
    pub evict_ring: Vec<MoeMove>,
}

impl MoeAuditSample {
    /// 最小样本（只有 miss；无热度、无换页事件）—— 测试 / 非 paged 观测面用。
    #[cfg(test)]
    pub fn miss_only(turn: u64, step: u64, layer: usize, miss: u32) -> Self {
        Self {
            turn,
            step,
            layer,
            miss,
            hot: Vec::new(),
            evict_total: 0,
            evict_ring: Vec::new(),
        }
    }
}

/// 环形缓冲里的一条采样记录（**冻结**了 top_hot 的截断长度）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeAuditEvent {
    /// **单调序号**（1 起）。环形账本被覆盖时序号**不重置** ⇒ 读的人能看出
    /// "手上这批不是全部"（首条 seq ≠ 1 或丢的计数 > 0），不会把缺口当"没发生"。
    pub seq: u64,
    pub turn: u64,
    pub step: u64,
    pub layer: usize,
    pub miss: u32,
    /// 本层最热的几个 `(expert, 累计路由行数)`（降序，已截断）。
    pub top_hot: Vec<(u32, u32)>,
}

/// 换页事件环里的一条（供 `recent_moves_text` 打轨迹）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeMoveEvent {
    pub seq: u64,
    pub turn: u64,
    pub layer: usize,
    pub mv: MoeMove,
    /// 来者 / 被顶者在采样时的累计路由行数（**近似对账**：全 turn 累积值）。
    pub hot_in: u32,
    pub hot_out: u32,
}

/// 审计判定（**账 vs 观测**）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeAuditVerdict {
    /// 账里"在显存"的专家数。
    pub ledger_device: usize,
    /// 观测到的槽占用（各层 `slots_used` 之和）。
    pub ledger_slots_used: usize,
    /// 账是否自洽（在显存专家数 == 槽占用；不相等 = 有槽被重复认领/漏记）。
    pub ledger_consistent: bool,
    /// 采样里出现过的越界专家号（> E−1）次数。
    pub out_of_range: usize,
    /// 换页事件的异常条数（未知 `kind` / 形状不配对）。>0 必须查。
    pub malformed: usize,
    /// 热度直方图是否有内容（false ⇒ 本档 plan 核不下发，不追热度）。
    pub hotspots_seen: bool,
}

/// **MoE 换页审计账**（store 侧唯一产地）。
#[derive(Clone, Debug)]
pub struct MoeAudit {
    geom: MoeGeom,
    /// 环形缓冲（容量固定；满了丢最老的）。
    ring: VecDeque<MoeAuditEvent>,
    cap: usize,
    /// 每层累计换入次数（不受环形缓冲淘汰影响）。
    per_layer_miss: Vec<u64>,
    /// 累计采样次数 / 累计换入次数。
    samples: u64,
    total_miss: u64,
    /// 发生过换入的采样次数（"哪几步在动"的粗粒度）。
    moving_samples: u64,
    out_of_range: u64,
    /// **形状不配对的样本**（热度长度 ≠ E / 层号越界已单独计）：响亮计数。
    malformed: u64,
    /// 每层见过的最大单步换入数（尖峰，审计"一次换太多"）。
    peak_miss: Vec<u32>,
    /// 每层最近一次采样的热度直方图（跨层取最热用；空 = 该层没有热度）。
    hot_last: Vec<Vec<u32>>,
    /// 下一条事件的序号（1 起，**永不复用**）。
    next_seq: u64,
    /// **被环形覆盖掉的条数**（过期策略的显式账；>0 表示轨迹有缺口）。
    dropped: u64,

    // ── 换页事件（内核环 → 本账）──────────────────────────────────────
    /// 每层上次入账时的**累计条数**（环是累积态，按它去重；倒退 = 重新 boot）。
    evict_seen: Vec<u32>,
    /// 累计入账的换页事件数。
    moves: u64,
    /// 按种类：`[FreeSlot, Lru, Wave]`。
    moves_by_kind: [u64; 3],
    /// 未知 `kind` 字条数（内核/host 布局脱钩）。
    moves_unknown: u64,
    /// **没入账的条数**（一个采样里新事件 > 环容量 ⇒ 被覆盖掉的那些）。
    moves_unseen: u64,
    /// 累计条数倒退次数（重新 boot / 状态重置的显式痕迹）。
    evict_resets: u64,
    /// 顶掉的专家比来者更热（累计路由行数）的次数 —— **策略提示**。
    moves_hotter: u64,
    /// 换页事件环形缓冲（轨迹；与采样环同容量）。
    move_ring: VecDeque<MoeMoveEvent>,
    move_cap: usize,
    move_seq: u64,
    /// 被换页事件环覆盖掉的条数。
    move_dropped: u64,
}

impl MoeAudit {
    /// 装配（`cap` = 环形缓冲条数；0 会被抬到 1）。
    pub fn new(geom: MoeGeom, cap: usize) -> Self {
        Self {
            geom,
            ring: VecDeque::new(),
            cap: cap.max(1),
            per_layer_miss: vec![0; geom.layers],
            samples: 0,
            total_miss: 0,
            moving_samples: 0,
            out_of_range: 0,
            malformed: 0,
            peak_miss: vec![0; geom.layers],
            hot_last: vec![Vec::new(); geom.layers],
            next_seq: 1,
            dropped: 0,
            evict_seen: vec![0; geom.layers],
            moves: 0,
            moves_by_kind: [0; 3],
            moves_unknown: 0,
            moves_unseen: 0,
            evict_resets: 0,
            moves_hotter: 0,
            move_ring: VecDeque::new(),
            move_cap: cap.max(1),
            move_seq: 1,
            move_dropped: 0,
        }
    }

    /// 喂一次采样（层号越界 / 热度形状不配对 / 专家号越界**不静默吞**：
    /// 计数并丢弃该条）。
    pub fn record(&mut self, s: MoeAuditSample) {
        if s.layer >= self.geom.layers {
            self.out_of_range += 1;
            return;
        }
        // 形状必须与几何一致（空 = 本档没有热度面，合法）。
        if !s.hot.is_empty() && s.hot.len() != self.geom.experts {
            self.malformed += 1;
            return;
        }
        // 事件环不可能比累计条数还长（内核"先写记录、后涨游标" ⇒ 读到的条数 ≤ total）。
        // 超出 = 采样/内核两侧布局脱钩，响亮计异常，不静默按前缀截断。
        if s.evict_ring.len() as u64 > s.evict_total as u64 {
            self.malformed += 1;
            return;
        }
        // top_hot 由审计自己从热度直方图取（engine 只搬原始字）。
        let top_hot: Vec<(u32, u32)> = if s.hot.is_empty() {
            Vec::new()
        } else {
            let mut v: Vec<(u32, u32)> = s
                .hot
                .iter()
                .enumerate()
                .filter(|(_, rows)| **rows > 0)
                .map(|(x, rows)| (x as u32, *rows))
                .collect();
            v.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));
            v.truncate(5);
            v
        };
        // 越界专家号：只可能是内核/环写坏（histogram 的下标天然在界内）。
        if top_hot
            .iter()
            .any(|(e, _)| *e as usize >= self.geom.experts)
        {
            self.out_of_range += 1;
            return;
        }
        // 热度面每层留最新一份（全 0 也要留：它证明"本 turn 一点热度都没观测到"）。
        if !s.hot.is_empty() {
            self.hot_last[s.layer] = s.hot.clone();
        }

        self.samples += 1;
        self.total_miss += s.miss as u64;
        self.per_layer_miss[s.layer] += s.miss as u64;
        if s.miss > 0 {
            self.moving_samples += 1;
        }
        self.peak_miss[s.layer] = self.peak_miss[s.layer].max(s.miss);

        // ── 换页事件：按累计条数去重（环是累积态，采样是 turn 末快照）──
        self.absorb_moves(s.turn, s.layer, &s.hot, s.evict_total, &s.evict_ring);

        if self.ring.len() == self.cap {
            // **过期策略**：最老的条目让位给新条目（环形账本），并显式记账 ——
            // 丢了多少条是审计的一部分：轨迹有缺口时不许静默当成"没发生"。
            self.ring.pop_front();
            self.dropped += 1;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        self.ring.push_back(MoeAuditEvent {
            seq,
            turn: s.turn,
            step: s.step,
            layer: s.layer,
            miss: s.miss,
            top_hot,
        });
    }

    /// 内核事件环 → 本账。**只收新事件**（`total` 单调递增；倒退 = 重新 boot，
    /// 显式记一次 reset 而不是把旧事件重复入账）。
    fn absorb_moves(&mut self, turn: u64, layer: usize, hot: &[u32], total: u32, ring: &[MoeMove]) {
        let seen = self.evict_seen[layer];
        let reset = total < seen;
        if reset {
            self.evict_resets += 1;
        }
        let fresh = if reset { total } else { total - seen } as usize;
        let take = fresh.min(ring.len());
        // 缺口：一个采样里新事件比环能装的多（prefill 一次搬几百个）⇒ 显式计数。
        self.moves_unseen += (fresh - take) as u64;
        for mv in &ring[ring.len() - take..] {
            if (mv.in_expert as usize) >= self.geom.experts
                || (mv.out_expert as usize) >= self.geom.experts
            {
                self.out_of_range += 1;
                continue;
            }
            self.moves += 1;
            match mv.kind {
                MoeMoveKind::FreeSlot => self.moves_by_kind[0] += 1,
                MoeMoveKind::Lru => self.moves_by_kind[1] += 1,
                MoeMoveKind::Wave => self.moves_by_kind[2] += 1,
                MoeMoveKind::Unknown(_) => self.moves_unknown += 1,
            }
            let hot_in = hot.get(mv.in_expert as usize).copied().unwrap_or(0);
            let hot_out = hot.get(mv.out_expert as usize).copied().unwrap_or(0);
            if hot_out > hot_in {
                self.moves_hotter += 1;
            }
            if self.move_ring.len() == self.move_cap {
                self.move_ring.pop_front();
                self.move_dropped += 1;
            }
            let seq = self.move_seq;
            self.move_seq += 1;
            self.move_ring.push_back(MoeMoveEvent {
                seq,
                turn,
                layer,
                mv: *mv,
                hot_in,
                hot_out,
            });
        }
        self.evict_seen[layer] = total;
    }

    /// **判定**：把观测与专家账对齐（不改任何账）。
    pub fn verdict(&self, census: &MoeCensus) -> MoeAuditVerdict {
        MoeAuditVerdict {
            ledger_device: census.device_experts,
            ledger_slots_used: census.slots_used,
            ledger_consistent: census.device_experts == census.slots_used,
            out_of_range: self.out_of_range as usize,
            malformed: (self.malformed + self.moves_unknown) as usize,
            hotspots_seen: self.hot_last.iter().any(|h| h.iter().any(|r| *r > 0)),
        }
    }

    /// 一行摘要（boot/turn 日志用；**不逐事件**，避免刷屏）。
    pub fn summary(&self) -> String {
        let mut worst: Vec<(u64, usize)> = self
            .per_layer_miss
            .iter()
            .enumerate()
            .map(|(l, &n)| (n, l))
            .collect();
        worst.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
        let top: Vec<String> = worst
            .iter()
            .take(3)
            .filter(|(n, _)| *n > 0)
            .map(|(n, l)| format!("层{l}:{n}次"))
            .collect();
        let mut s = format!(
            "采样 {} 次（每 turn 每层一条）· **末步**换入合计 {} · 末步有换入的采样 {}/{} · 末步换入最多: {} · 越界采样 {} · 环内 {} 条（已过期覆盖 {} 条）",
            self.samples,
            self.total_miss,
            self.moving_samples,
            self.samples,
            if top.is_empty() { "（无）".to_string() } else { top.join(" ") },
            self.out_of_range,
            self.ring.len(),
            self.dropped,
        );
        s.push_str(&format!(
            " ‖ 换页事件（累计）{}（空闲槽 {} / LRU {} / 多波 {}）· 顶掉更热的 {} 次 · 事件环内 {} 条（覆盖丢 {} 条）",
            self.moves,
            self.moves_by_kind[0],
            self.moves_by_kind[1],
            self.moves_by_kind[2],
            self.moves_hotter,
            self.move_ring.len(),
            self.move_dropped,
        ));
        if self.moves_unseen > 0 {
            s.push_str(&format!(
                " · 未入账（一个采样内新事件超环容量）{} 条",
                self.moves_unseen
            ));
        }
        if self.moves_unknown > 0 {
            s.push_str(&format!(
                " · **未知换页种类 {} 条**（内核/host 环布局脱钩）",
                self.moves_unknown
            ));
        }
        if self.evict_resets > 0 {
            s.push_str(&format!(
                " · 累计条数回退 {} 次（重新 boot？）",
                self.evict_resets
            ));
        }
        if self.malformed > 0 {
            s.push_str(&format!(" · **形状不配对样本 {} 次**", self.malformed));
        }
        s
    }

    /// 最近 `n` 条**有换入的**采样（粗粒度：哪几步在动）。
    #[cfg(test)]
    pub fn recent_moves(&self, n: usize) -> Vec<&MoeAuditEvent> {
        self.ring
            .iter()
            .rev()
            .filter(|e| e.miss > 0)
            .take(n)
            .collect()
    }

    /// **最热 `n` 个专家**（跨层，按累计路由行数降序）：`(层, 专家, 行数)`。
    ///
    /// 空 = 本档没有热度面（K=E 全驻留档：plan 核不下发，boot 期已警告）。
    pub fn hottest(&self, n: usize) -> Vec<(usize, u32, u32)> {
        let mut v: Vec<(usize, u32, u32)> = self
            .hot_last
            .iter()
            .enumerate()
            .flat_map(|(l, h)| {
                h.iter()
                    .enumerate()
                    .filter(|(_, r)| **r > 0)
                    .map(move |(x, r)| (l, x as u32, *r))
            })
            .collect();
        v.sort_unstable_by_key(|b| std::cmp::Reverse(b.2));
        v.truncate(n);
        v
    }

    /// **最热专家一行**（无热度时**显式说出原因**，不留空白让人猜）。
    pub fn hottest_text(&self, n: usize) -> String {
        let hot = self.hottest(n);
        if hot.is_empty() {
            return "最热专家: （无 —— 本档没有 plan 核，K=E 全驻留不发换页，见 boot [paged] 警告）"
                .to_string();
        }
        let body: Vec<String> = hot
            .iter()
            .map(|(l, e, r)| format!("层{l}/e{e}×{r}"))
            .collect();
        format!("最热专家(累计路由行数): {}", body.join(" "))
    }

    /// 最近 `n` 条换页事件（审计"它怎么动的"）。一条一行。
    pub fn recent_moves_text(&self, n: usize) -> Vec<String> {
        self.move_ring
            .iter()
            .rev()
            .take(n)
            .map(|m| {
                let kind = match m.mv.kind {
                    MoeMoveKind::FreeSlot => "空闲槽改嫁",
                    MoeMoveKind::Lru => "单波 LRU",
                    MoeMoveKind::Wave => "多波覆盖",
                    MoeMoveKind::Unknown(w) => return format!(
                        "turn{} 层{} · **未知换页种类 kind={w}**（step {}，e{} ← e{}）",
                        m.turn, m.layer, m.mv.step, m.mv.in_expert, m.mv.out_expert
                    ),
                };
                let flag = if m.hot_out > m.hot_in {
                    "〔比来者更热〕"
                } else {
                    ""
                };
                format!(
                    "turn{} 层{} · step {} · 换入 e{}（累计 {} 行）← 顶出 e{}（累计 {} 行, 末次 step {}）· {}{}",
                    m.turn,
                    m.layer,
                    m.mv.step,
                    m.mv.in_expert,
                    m.hot_in,
                    m.mv.out_expert,
                    m.hot_out,
                    m.mv.out_lastuse,
                    kind,
                    flag
                )
            })
            .collect()
    }

    /// 每层累计换入次数（诊断面）。
    #[cfg(test)]
    pub fn per_layer(&self) -> &[u64] {
        &self.per_layer_miss
    }

    /// 每层单步换入峰值（"一次换太多"的判据）。
    #[cfg(test)]
    pub fn peak(&self) -> &[u32] {
        &self.peak_miss
    }

    /// 累计入账的换页事件数。
    #[cfg(test)]
    pub fn moves(&self) -> u64 {
        self.moves
    }

    /// 按种类的事件数：`[空闲槽改嫁, 单波 LRU, 多波覆盖]`。
    #[cfg(test)]
    pub fn moves_by_kind(&self) -> [u64; 3] {
        self.moves_by_kind
    }

    /// 顶掉的专家比来者更热的次数（策略提示）。
    #[cfg(test)]
    pub fn moves_hotter(&self) -> u64 {
        self.moves_hotter
    }

    /// 未知 `kind` 字条数（布局脱钩）。
    #[cfg(test)]
    pub fn moves_unknown(&self) -> u64 {
        self.moves_unknown
    }

    /// 没入账的换页事件条数（超环容量被覆盖）。
    #[cfg(test)]
    pub fn moves_unseen(&self) -> u64 {
        self.moves_unseen
    }

    /// 累计条数倒退次数（重新 boot 的痕迹）。
    #[cfg(test)]
    pub fn evict_resets(&self) -> u64 {
        self.evict_resets
    }

    /// 被环形覆盖掉的采样条数（0 = 手上这批就是全部轨迹）。
    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// 被换页事件环覆盖掉的条数。
    #[cfg(test)]
    pub fn move_dropped(&self) -> u64 {
        self.move_dropped
    }

    /// 采样环容量（条）。
    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom() -> MoeGeom {
        MoeGeom {
            layers: 2,
            experts: 8,
            slots: 2,
            expert_bytes: 1,
        }
    }

    /// 环形缓冲有界：写 5 条、cap=3 ⇒ 只留最后 3 条，但累计计数不漏。
    #[test]
    fn ring_is_bounded_but_counters_persist() {
        let mut a = MoeAudit::new(geom(), 3);
        for i in 0..5u64 {
            a.record(MoeAuditSample::miss_only(1, i, (i % 2) as usize, 1));
        }
        assert_eq!(a.ring.len(), 3, "环必须被 cap 住");
        assert_eq!(a.samples, 5);
        assert_eq!(a.total_miss, 5, "累计换入数不受淘汰影响");
        assert_eq!(a.per_layer(), &[3, 2]);
        assert_eq!(a.recent_moves(10).len(), 3);
    }

    /// **环形账本的过期策略**：满了覆盖最老、序号不重置、丢多少条显式记账。
    ///
    /// 判据：① 环内始终 ≤ cap；② `dropped == 写入 − cap`；③ 留下的序号连续
    /// 且**不是从 1 开始**（= 看得出被覆盖过）；④ `recent_moves` 拿到的是最新的。
    #[test]
    fn ring_ledger_expires_oldest_and_counts_loss() {
        let mut a = MoeAudit::new(geom(), 4);
        for i in 0..10u64 {
            a.record(MoeAuditSample::miss_only(i, i, 0, 1));
        }
        assert_eq!(a.capacity(), 4);
        assert_eq!(a.ring.len(), 4, "环内不超过容量");
        assert_eq!(a.dropped(), 6, "10 条写进 4 格 ⇒ 覆盖 6 条");
        let seqs: Vec<u64> = a.ring.iter().map(|e| e.seq).collect();
        assert_eq!(
            seqs,
            vec![7, 8, 9, 10],
            "留下的是最新 4 条，序号连续且从 7 起"
        );
        let last = a.recent_moves(1)[0];
        assert_eq!(last.turn, 9, "最近一条必须是最新的");
        assert!(a.summary().contains("已过期覆盖 6 条"));
    }

    /// 判定：账自洽（显存专家数 == 槽占用）；不一致要报出来。
    #[test]
    fn verdict_flags_inconsistent_ledger() {
        let mut a = MoeAudit::new(geom(), 8);
        a.record(MoeAuditSample::miss_only(0, 0, 0, 2));
        let ok = MoeCensus {
            device_experts: 4,
            host_experts: 12,
            slots_used: 4,
            slots_total: 4,
            ..MoeCensus::default()
        };
        assert!(a.verdict(&ok).ledger_consistent);
        let bad = MoeCensus {
            device_experts: 4,
            slots_used: 3,
            ..ok
        };
        assert!(!a.verdict(&bad).ledger_consistent, "账不自洽必须报");
    }

    /// 越界层号：计数并丢弃，不污染账。
    #[test]
    fn out_of_range_is_counted_not_absorbed() {
        let mut a = MoeAudit::new(geom(), 4);
        a.record(MoeAuditSample::miss_only(0, 0, 9, 1));
        assert_eq!(a.out_of_range, 1);
        assert_eq!(a.samples, 0, "坏样本不入账");
        assert!(a.summary().contains("越界采样 1"));
    }

    /// 热度形状与几何不配对：显式计 malformed 并丢弃（不许按短表算 top）。
    #[test]
    fn malformed_hot_shape_is_rejected() {
        let mut a = MoeAudit::new(geom(), 4);
        let mut s = MoeAuditSample::miss_only(0, 0, 0, 0);
        s.hot = vec![1, 2, 3];
        a.record(s);
        assert_eq!(a.malformed, 1);
        assert_eq!(a.samples, 0);
        assert!(a.summary().contains("形状不配对样本 1"));
        assert_eq!(a.verdict(&MoeCensus::default()).malformed, 1);
    }

    /// 事件环比累计条数还长（采样/内核布局脱钩）：显式计异常，不静默截断。
    #[test]
    fn ring_longer_than_total_is_malformed() {
        let mut a = MoeAudit::new(geom(), 8);
        let mut s = MoeAuditSample::miss_only(1, 0, 0, 0);
        s.hot = vec![0; 8];
        s.evict_total = 1;
        s.evict_ring = vec![
            MoeMove {
                step: 1,
                in_expert: 1,
                out_expert: 2,
                out_lastuse: 0,
                kind: MoeMoveKind::Lru,
            },
            MoeMove {
                step: 2,
                in_expert: 1,
                out_expert: 2,
                out_lastuse: 0,
                kind: MoeMoveKind::Lru,
            },
        ];
        a.record(s);
        assert_eq!(a.malformed, 1);
        assert_eq!(a.moves(), 0, "不一致的采样整条丢弃");
        assert_eq!(a.samples, 0);
    }

    /// 峰值：单步换入尖峰要留痕（审计"一次换太多"）。
    #[test]
    fn peak_tracks_worst_step_per_layer() {
        let mut a = MoeAudit::new(geom(), 8);
        for miss in [1u32, 5, 3] {
            a.record(MoeAuditSample::miss_only(0, 0, 1, miss));
        }
        assert_eq!(a.peak()[1], 5);
        assert_eq!(a.peak()[0], 0);
    }

    /// **换页事件去重**：内核环是累积态 ⇒ 第二个采样只入账新增的那一条，
    /// 且 top 热度由审计自己从直方图取。
    #[test]
    fn evict_ring_is_deduped_by_monotonic_total() {
        let mut a = MoeAudit::new(geom(), 8);
        let mut hot = vec![0u32; 8];
        hot[3] = 40;
        hot[5] = 7;
        let mv = |step, inx, out, last| MoeMove {
            step,
            in_expert: inx,
            out_expert: out,
            out_lastuse: last,
            kind: MoeMoveKind::Lru,
        };
        let mut s = MoeAuditSample::miss_only(1, 0, 0, 1);
        s.hot = hot.clone();
        s.evict_total = 1;
        s.evict_ring = vec![mv(11, 5, 3, 9)];
        a.record(s);
        assert_eq!(a.moves(), 1);
        assert_eq!(a.moves_by_kind(), [0, 1, 0]);
        assert_eq!(
            a.moves_hotter(),
            1,
            "顶掉 e3(40 行) 换入 e5(7 行) ⇒ 顶了更热的"
        );
        assert_eq!(
            a.ring.back().expect("record 成功后环非空").top_hot,
            vec![(3, 40), (5, 7)],
            "top_hot 由审计从直方图取（降序）"
        );
        assert_eq!(a.hottest(1), vec![(0, 3, 40)]);
        let line = &a.recent_moves_text(1)[0];
        assert!(line.contains("比来者更热"), "轨迹行要标出策略提示: {line}");

        // 同一份累积环再采一次（total 不变）⇒ 不重复入账。
        let mut s2 = MoeAuditSample::miss_only(2, 0, 0, 0);
        s2.hot = hot;
        s2.evict_total = 1;
        s2.evict_ring = vec![mv(11, 5, 3, 9)];
        a.record(s2);
        assert_eq!(a.moves(), 1, "累积态环按 total 去重");

        // total 涨到 2（环里两条）⇒ 只入账新的那条（第二条）。
        let mut s3 = MoeAuditSample::miss_only(3, 0, 0, 0);
        s3.hot = vec![0; 8];
        s3.evict_total = 2;
        s3.evict_ring = vec![mv(11, 5, 3, 9), mv(12, 6, 4, 10)];
        a.record(s3);
        assert_eq!(a.moves(), 2);
        assert_eq!(a.moves_by_kind(), [0, 2, 0]);
        assert_eq!(a.move_dropped(), 0);
    }

    /// 一个采样内新事件超环容量：**显式记缺口**，不当成"没发生"。
    #[test]
    fn moves_beyond_ring_capacity_are_counted_not_lost_silently() {
        let mut a = MoeAudit::new(geom(), 8);
        let mv = |i: u32| MoeMove {
            step: i,
            in_expert: i % 8,
            out_expert: (i + 1) % 8,
            out_lastuse: 0,
            kind: MoeMoveKind::Wave,
        };
        let mut s = MoeAuditSample::miss_only(1, 0, 0, 0);
        s.hot = vec![0; 8];
        s.evict_total = 100;
        s.evict_ring = vec![mv(1), mv(2), mv(3)];
        a.record(s);
        assert_eq!(a.moves(), 3);
        assert_eq!(
            a.moves_unseen(),
            97,
            "100 条事件只到手 3 条 ⇒ 缺口 97 显式记账"
        );
        assert!(a.summary().contains("未入账"));
    }

    /// 未知 kind 字：入账但计异常（布局脱钩的唯一信号）。
    #[test]
    fn unknown_move_kind_is_flagged() {
        let mut a = MoeAudit::new(geom(), 8);
        let mut s = MoeAuditSample::miss_only(1, 0, 0, 0);
        s.hot = vec![0; 8];
        s.evict_total = 1;
        s.evict_ring = vec![MoeMove {
            step: 1,
            in_expert: 1,
            out_expert: 2,
            out_lastuse: 0,
            kind: MoeMoveKind::Unknown(9),
        }];
        a.record(s);
        assert_eq!(a.moves(), 1);
        assert_eq!(a.moves_unknown(), 1);
        assert!(a.summary().contains("未知换页种类 1 条"));
        assert_eq!(a.verdict(&MoeCensus::default()).malformed, 1);
    }

    /// 累计条数倒退（重新 boot）：记 reset，不当成重复事件。
    #[test]
    fn evict_total_regression_is_a_reset_not_duplicates() {
        let mut a = MoeAudit::new(geom(), 8);
        let mut s = MoeAuditSample::miss_only(1, 0, 0, 0);
        s.hot = vec![0; 8];
        s.evict_total = 5;
        s.evict_ring = vec![MoeMove {
            step: 1,
            in_expert: 1,
            out_expert: 2,
            out_lastuse: 0,
            kind: MoeMoveKind::Lru,
        }];
        a.record(s.clone());
        assert_eq!(a.moves(), 1, "5 条事件只到手 1 条（环容量不足）");
        assert_eq!(a.moves_unseen(), 4);
        let mut s2 = MoeAuditSample::miss_only(2, 0, 0, 0);
        s2.hot = vec![0; 8];
        s2.evict_total = 1; // 重新 boot：条数归 1
        s2.evict_ring = vec![MoeMove {
            step: 1,
            in_expert: 3,
            out_expert: 4,
            out_lastuse: 0,
            kind: MoeMoveKind::Lru,
        }];
        a.record(s2);
        assert_eq!(a.evict_resets(), 1);
        assert_eq!(a.moves(), 2, "reset 后那条按新事件入账");
        assert!(a.summary().contains("累计条数回退 1 次"));
    }

    /// 没有热度面（K=E 全驻留档）：最热行必须**说出原因**，不是空白。
    #[test]
    fn hottest_text_explains_absence() {
        let mut a = MoeAudit::new(geom(), 4);
        a.record(MoeAuditSample::miss_only(0, 0, 0, 0));
        assert!(!a.verdict(&MoeCensus::default()).hotspots_seen);
        assert!(a.hottest_text(3).contains("K=E 全驻留"));
    }
}
