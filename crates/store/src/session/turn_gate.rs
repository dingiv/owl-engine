//! **store 自持的 active/queued turn 快照状态**。
//!
//! engine 只上报 turn 生命周期事实（入队/起跑/更新/终局）；保护面、准入与
//! 淘汰策略在 store 内直接读取这份账，不再由 engine 组装 `ProtectTurnFact`
//! / `ProtectPromptFact` 之类的 store 内部类型。

use crate::{BlockTag, SnapKey};

use super::{ImgSpan, Pos3, Store, TextDelete};

/// 一个活跃 turn 的快照保护事实（store 自持）。
#[derive(Clone, Debug, Default)]
pub(crate) struct GateActiveTurn {
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) msg_snap_keys: Vec<Option<SnapKey>>,
    pub(crate) last_snap: Option<SnapKey>,
    pub(crate) reuse_snap: Option<SnapKey>,
}

/// 一个排队 turn 的请求/布局事实（store 自持）。
#[derive(Clone, Debug)]
pub(crate) struct GateQueuedTurn {
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) prompt_ids: Vec<u32>,
    /// 按页折叠后的块内容指纹（由 store 在入口计算并持有）。
    pub(crate) tags: Vec<BlockTag>,
    pub(crate) positions_gap: bool,
    pub(crate) deletion_first_a: Option<usize>,
    pub(crate) deletion_ranges: Vec<TextDelete>,
    pub(crate) msg_snap_keys: Vec<Option<SnapKey>>,
}

/// active/queued turn 的 store 侧账。
#[derive(Clone, Debug, Default)]
pub(crate) struct TurnGateState {
    pub(crate) active: Vec<GateActiveTurn>,
    pub(crate) queued: Vec<GateQueuedTurn>,
}

impl Store {
    /// **turn 入队事实**：登记请求前缀/布局/删除事实，供后续准入与保护面使用。
    #[allow(clippy::too_many_arguments)]
    pub fn note_turn_queued(
        &mut self,
        turn: u64,
        session: u64,
        page: usize,
        prompt_ids: &[u32],
        img_spans: &[ImgSpan],
        positions: &[Pos3],
        positions_gap: bool,
        deletion_first_a: Option<usize>,
        deletion_ranges: &[TextDelete],
        msg_snap_keys: &[Option<SnapKey>],
    ) {
        let page = page.max(1);
        let tags = ImgSpan::block_tags_pos(prompt_ids.len(), page, img_spans, positions);
        let entry = GateQueuedTurn {
            turn,
            session,
            prompt_ids: prompt_ids.to_vec(),
            tags,
            positions_gap,
            deletion_first_a,
            deletion_ranges: deletion_ranges.to_vec(),
            msg_snap_keys: msg_snap_keys.to_vec(),
        };
        if let Some(slot) = self.turn_gate.queued.iter_mut().find(|q| q.turn == turn) {
            *slot = entry;
        } else {
            self.turn_gate.queued.push(entry);
        }
    }

    /// **turn 出队**：排队结束（起跑/取消/拒绝）时移除请求事实。
    pub fn note_turn_dequeued(&mut self, turn: u64) {
        self.turn_gate.queued.retain(|q| q.turn != turn);
    }

    /// **turn 起跑/状态更新**：写入最新 active 快照保护事实（同时清队列副本）。
    pub fn note_turn_active(
        &mut self,
        turn: u64,
        session: u64,
        msg_snap_keys: &[Option<SnapKey>],
        last_snap: Option<SnapKey>,
        reuse_snap: Option<SnapKey>,
    ) {
        self.turn_gate.queued.retain(|q| q.turn != turn);
        let entry = GateActiveTurn {
            turn,
            session,
            msg_snap_keys: msg_snap_keys.to_vec(),
            last_snap,
            reuse_snap,
        };
        if let Some(slot) = self.turn_gate.active.iter_mut().find(|a| a.turn == turn) {
            *slot = entry;
        } else {
            self.turn_gate.active.push(entry);
        }
    }

    /// **turn 终局**：移除 active/queued 账（幂等）。
    pub fn note_turn_finished(&mut self, turn: u64) {
        self.turn_gate.active.retain(|a| a.turn != turn);
        self.turn_gate.queued.retain(|q| q.turn != turn);
    }
}
