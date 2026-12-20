//! **store 自持的 active/queued turn 快照状态**。
//!
//! engine 只上报 turn 生命周期事实（入队/起跑/更新/终局）；保护面、准入与
//! 淘汰策略在 store 内直接读取这份账，不再由 engine 组装 `ProtectTurnFact`
//! / `ProtectPromptFact` 之类的 store 内部类型。
//!
//! engine 不再持有 `msg_snaps / msg_snap_roles / msg_snap_keys` 或
//! `last_snap / reuse_snap` 的可变镜像；所有读写都经过本模块的 Store 动词，
//! 由 store 校验三列同序、升序与边界后再落账。

use crate::{BlockTag, SnapKey, SnapRole, StoreError, StoreResult};

use super::{ImgSpan, Pos3, Store, TextDelete};
#[cfg(test)]
use super::TurnSnapLayout;

/// 一个活跃 turn 的布局/保护事实（store 自持）。
#[derive(Clone, Debug, Default)]
pub(crate) struct GateActiveTurn {
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) msg_snaps: Vec<usize>,
    pub(crate) msg_snap_roles: Vec<SnapRole>,
    pub(crate) msg_snap_keys: Vec<Option<SnapKey>>,
    pub(crate) last_snap: Option<SnapKey>,
    pub(crate) last_snap_at: Option<usize>,
    pub(crate) reuse_snap: Option<SnapKey>,
    pub(crate) reuse_snap_at: Option<usize>,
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
    pub(crate) msg_snaps: Vec<usize>,
    pub(crate) msg_snap_roles: Vec<SnapRole>,
    pub(crate) msg_snap_keys: Vec<Option<SnapKey>>,
}

/// active/queued turn 的 store 侧账。
#[derive(Clone, Debug, Default)]
pub(crate) struct TurnGateState {
    pub(crate) active: Vec<GateActiveTurn>,
    pub(crate) queued: Vec<GateQueuedTurn>,
}

/// 布局三列校验：同序等长、升序非降、点不越界。
fn check_snap_layout(
    what: &str,
    turn: u64,
    session: u64,
    max_at: usize,
    points: &[usize],
    roles: &[SnapRole],
    keys: &[Option<SnapKey>],
) -> StoreResult<()> {
    if points.len() != roles.len() || points.len() != keys.len() {
        return Err(StoreError::Invariant(format!(
            "{what}: turn={turn} session={session} 快照布局三列不等长 points={} roles={} keys={}",
            points.len(),
            roles.len(),
            keys.len()
        )));
    }
    let mut prev = 0usize;
    for (i, &at) in points.iter().enumerate() {
        if at > max_at {
            return Err(StoreError::Invariant(format!(
                "{what}: turn={turn} session={session} 布局点[{i}]={at} 超出上限 {max_at}"
            )));
        }
        if i > 0 && at < prev {
            return Err(StoreError::Invariant(format!(
                "{what}: turn={turn} session={session} 布局点非升序 i={i} at={at} prev={prev}"
            )));
        }
        prev = at;
    }
    Ok(())
}

impl Store {
    fn active_turn_mut(&mut self, turn: u64, what: &str) -> StoreResult<&mut GateActiveTurn> {
        self.turn_gate
            .active
            .iter_mut()
            .find(|a| a.turn == turn)
            .ok_or_else(|| StoreError::Invariant(format!("{what}: 活跃 turn {turn} 不在账")))
    }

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
        msg_snaps: &[usize],
        msg_snap_roles: &[SnapRole],
        msg_snap_keys: &[Option<SnapKey>],
    ) -> StoreResult<()> {
        check_snap_layout(
            "note_turn_queued",
            turn,
            session,
            prompt_ids.len(),
            msg_snaps,
            msg_snap_roles,
            msg_snap_keys,
        )?;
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
            msg_snaps: msg_snaps.to_vec(),
            msg_snap_roles: msg_snap_roles.to_vec(),
            msg_snap_keys: msg_snap_keys.to_vec(),
        };
        if let Some(slot) = self.turn_gate.queued.iter_mut().find(|q| q.turn == turn) {
            *slot = entry;
        } else {
            self.turn_gate.queued.push(entry);
        }
        Ok(())
    }

    /// **turn 起跑**：排队事实转活跃账（布局从 queued 迁入，不丢执行副本）。
    ///
    /// `restore_snap` 是起跑复用边界；同时记为 `last_snap` 与 `reuse_snap`，
    /// 后续 capture 只更新 `last_snap`，`reuse_snap` 固定为本 turn 启动锚点。
    pub fn note_turn_active(
        &mut self,
        turn: u64,
        session: u64,
        restore_snap: Option<SnapKey>,
        restore_at: usize,
    ) -> StoreResult<()> {
        let Some(pos) = self.turn_gate.queued.iter().position(|q| q.turn == turn) else {
            return Err(StoreError::Invariant(format!(
                "note_turn_active: turn={turn} session={session} 无排队事实"
            )));
        };
        if self.turn_gate.queued[pos].session != session {
            return Err(StoreError::Invariant(format!(
                "note_turn_active: turn={turn} 会话不符 queued={} active={session}",
                self.turn_gate.queued[pos].session
            )));
        }
        let queued = self.turn_gate.queued.remove(pos);
        let entry = GateActiveTurn {
            turn,
            session,
            msg_snaps: queued.msg_snaps,
            msg_snap_roles: queued.msg_snap_roles,
            msg_snap_keys: queued.msg_snap_keys,
            last_snap: restore_snap,
            last_snap_at: restore_snap.map(|_| restore_at),
            reuse_snap: restore_snap,
            reuse_snap_at: restore_snap.map(|_| restore_at),
        };
        if let Some(slot) = self.turn_gate.active.iter_mut().find(|a| a.turn == turn) {
            *slot = entry;
        } else {
            self.turn_gate.active.push(entry);
        }
        Ok(())
    }

    /// **turn 终局**：移除 active/queued 账（幂等）。
    pub fn note_turn_finished(&mut self, turn: u64) {
        self.turn_gate.active.retain(|a| a.turn != turn);
        self.turn_gate.queued.retain(|q| q.turn != turn);
    }

    /// 排队 turn 的布局点（只读；供 prefill 起点/删除重映射查询）。
    pub fn queued_turn_snap_points(&self, turn: u64) -> Option<&[usize]> {
        self.turn_gate
            .queued
            .iter()
            .find(|q| q.turn == turn)
            .map(|q| q.msg_snaps.as_slice())
    }

    /// 活跃 turn 的布局点（只读）。
    pub fn active_turn_snap_points(&self, turn: u64) -> Option<&[usize]> {
        self.turn_gate
            .active
            .iter()
            .find(|a| a.turn == turn)
            .map(|a| a.msg_snaps.as_slice())
    }

    /// 活跃 turn 在某布局点的角色（非布局点 = `None`）。
    pub fn active_turn_snap_role(&self, turn: u64, at: usize) -> Option<SnapRole> {
        let a = self.turn_gate.active.iter().find(|a| a.turn == turn)?;
        let i = a.msg_snaps.binary_search(&at).ok()?;
        a.msg_snap_roles.get(i).copied()
    }

    /// 活跃 turn 的完整布局副本（turn 收口/中断落账用）。
    #[cfg(test)]
    pub(crate) fn active_turn_snap_layout(&self, turn: u64) -> Option<TurnSnapLayout> {
        let a = self.turn_gate.active.iter().find(|a| a.turn == turn)?;
        Some(TurnSnapLayout {
            points: a.msg_snaps.clone(),
            roles: a.msg_snap_roles.clone(),
            keys: a.msg_snap_keys.clone(),
            ..TurnSnapLayout::default()
        })
    }

    /// 活跃 turn 最新边界快照 `(at, key)`（只在两者都在时返回）。
    pub fn active_turn_last_snap(&self, turn: u64) -> Option<(usize, SnapKey)> {
        let a = self.turn_gate.active.iter().find(|a| a.turn == turn)?;
        a.last_snap
            .and_then(|key| a.last_snap_at.map(|at| (at, key)))
    }

    /// 活跃 turn 起跑复用锚点 `(at, key)`（`at == 0` 不构成锚点）。
    #[cfg(test)]
    pub(crate) fn active_turn_reuse_anchor(&self, turn: u64) -> Option<(usize, SnapKey)> {
        let a = self.turn_gate.active.iter().find(|a| a.turn == turn)?;
        a.reuse_snap
            .zip(a.reuse_snap_at)
            .filter(|(_, at)| *at > 0)
            .map(|(key, at)| (at, key))
    }

    /// **给活跃 turn 追加布局点**（幂等；Tail/None）。
    pub fn note_turn_active_snap_point(&mut self, turn: u64, at: usize) -> StoreResult<()> {
        if at == 0 {
            return Ok(());
        }
        let a = self.active_turn_mut(turn, "note_turn_active_snap_point")?;
        if let Err(pos) = a.msg_snaps.binary_search(&at) {
            a.msg_snaps.insert(pos, at);
            a.msg_snap_roles.insert(pos, SnapRole::Tail);
            a.msg_snap_keys.insert(pos, None);
        }
        Ok(())
    }

    /// **回填活跃 turn 布局点的快照键**（非布局点忽略；与旧 L1 回填同律）。
    pub fn note_turn_active_snap_key(
        &mut self,
        turn: u64,
        at: usize,
        key: SnapKey,
    ) -> StoreResult<()> {
        let a = self.active_turn_mut(turn, "note_turn_active_snap_key")?;
        if let Ok(i) = a.msg_snaps.binary_search(&at) {
            a.msg_snap_keys[i] = Some(key);
        }
        Ok(())
    }

    /// **更新活跃 turn 最新边界快照**（capture 成功后调用）。
    pub fn note_turn_active_last_snap(
        &mut self,
        turn: u64,
        key: SnapKey,
        at: usize,
    ) -> StoreResult<()> {
        let a = self.active_turn_mut(turn, "note_turn_active_last_snap")?;
        a.last_snap = Some(key);
        a.last_snap_at = Some(at);
        Ok(())
    }

    /// **清空活跃 turn 最新边界快照**（Transient 捕获替换旧瞬态前调用）。
    ///
    /// 旧瞬态即将被零 I/O 丢弃；先清账可保证即使随后 capture 失败，也不会
    /// 留下指向已删键的 `last_snap`。
    pub fn clear_turn_active_last_snap(&mut self, turn: u64) -> StoreResult<()> {
        let a = self.active_turn_mut(turn, "clear_turn_active_last_snap")?;
        a.last_snap = None;
        a.last_snap_at = None;
        Ok(())
    }

    /// **落账重算后的活跃布局**（reconcile 收口；校验后整套替换）。
    pub fn commit_active_turn_snap_layout(
        &mut self,
        turn: u64,
        points: &[usize],
        roles: &[SnapRole],
        keys: &[Option<SnapKey>],
        last_snap: Option<SnapKey>,
        last_snap_at: Option<usize>,
    ) -> StoreResult<()> {
        let session = self
            .turn_gate
            .active
            .iter()
            .find(|a| a.turn == turn)
            .map(|a| a.session)
            .ok_or_else(|| {
                StoreError::Invariant(format!(
                    "commit_active_turn_snap_layout: 活跃 turn {turn} 不在账"
                ))
            })?;
        check_snap_layout(
            "commit_active_turn_snap_layout",
            turn,
            session,
            usize::MAX,
            points,
            roles,
            keys,
        )?;
        let a = self.active_turn_mut(turn, "commit_active_turn_snap_layout")?;
        a.msg_snaps = points.to_vec();
        a.msg_snap_roles = roles.to_vec();
        a.msg_snap_keys = keys.to_vec();
        a.last_snap = last_snap;
        a.last_snap_at = last_snap_at;
        Ok(())
    }

    /// 校验排队 turn 的布局替换（`commit_image_gap` 写账前调用）。
    pub(crate) fn check_queued_turn_snap_layout(
        &self,
        turn: u64,
        sid: u64,
        points: &[usize],
        roles: &[SnapRole],
        keys: &[Option<SnapKey>],
    ) -> StoreResult<()> {
        let q = self
            .turn_gate
            .queued
            .iter()
            .find(|q| q.turn == turn)
            .ok_or_else(|| {
                StoreError::Invariant(format!(
                    "leave-gap 布局写回: 排队 turn {turn} 不在账"
                ))
            })?;
        if q.session != sid {
            return Err(StoreError::Invariant(format!(
                "leave-gap 布局写回: turn {turn} 会话不符 queued={} 请求={sid}",
                q.session
            )));
        }
        check_snap_layout(
            "leave-gap 布局写回",
            turn,
            sid,
            q.prompt_ids.len(),
            points,
            roles,
            keys,
        )
    }

    /// 提交排队 turn 的布局替换（已通过 `check_queued_turn_snap_layout` 校验）。
    pub(crate) fn commit_queued_turn_snap_layout(
        &mut self,
        turn: u64,
        points: &[usize],
        roles: &[SnapRole],
        keys: &[Option<SnapKey>],
    ) {
        if let Some(q) = self.turn_gate.queued.iter_mut().find(|q| q.turn == turn) {
            q.msg_snaps = points.to_vec();
            q.msg_snap_roles = roles.to_vec();
            q.msg_snap_keys = keys.to_vec();
        }
    }
}
