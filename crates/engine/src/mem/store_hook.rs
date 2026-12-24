//! Store 钩子契约：**Acquire / Release / Maintain / Recall** 四个语义钩子。
//!
//! **会话召回只有一个入口**：`Recall`（KV 链 + GDN 快照按同一 session
//! 一起回灌）。旧的 `Acquire::Load` / `State::Resident` 双入口已删除。
//!
//! 本模块只放**请求与回执类型**；执行臂是
//! [`Engine::store_hook`](crate::engine::Engine::store_hook)（在
//! `mem/store_runtime.rs`）。
//!
//! # 契约范围
//!
//! 已收口：
//! - `Acquire::Capacity`：准入/增长（原 `Node::Need`）；
//! - `Acquire::State::Slot`：快照选槽（capture 侧）；
//! - `Recall`：会话召回唯一入口（KV + GDN 快照一起回灌）；
//! - `Release::{TurnEnd,Abort}`：H3 链登记/盘索引 + H6 表释放 +
//!   GDN 行归还 + 归属下行 + N4 清点/force release/trim；
//! - `Maintain::{Idle,Pressure,HostPressure}`：空转、池压力与宿主压力整理；
//! - **Phase 2**：`ensure_for_len` 改为纯分配；生成相位的 `Acquire(Grow)`
//!   按 `step_need::generation_target` 覆盖 verify + 轮末 propose
//!   （DFlash2 `pos+2d+2` / MTP `pos+2d`）。MTP 块账房 cache=Off/无宿主，
//!   本来就不产生同步驱逐。
//! - **Phase 4**：`FixedAfter` 补 spec/replay 快照；删除 pump N6，
//!   `Maintain::Pressure` 只在 `PoolExhausted` 后按池自由槽收缩；
//!   metrics label 已钉住。
//!
//! coverage 的 `plan_*` 是显式 diag-only。
//!
//! # 纪律
//!
//! engine 生产位置不得直接调 `plan_need` / `plan_onload` / `snap_*`；
//! 只能经 `store_hook`。`Acquire::Capacity` 的 kind 由 `Need.why` 表达
//! （`Admit` / `Grow`），不另设一个可能和 `Need` 漂移的冗余枚举。
//!
//! **P0-4（2026-11-18 收口）**：Grant 不再由 `Capacity` 钩子发放；
//! 准入走 `StoreCore::plan_admission → commit_admission`，增长复用 `ActiveTurn.grant`。
//! `Capacity` 只做保洁/腾位，不碰票。

use owl_store::{ChainHash, SnapKey};
use owl_store::protocol::{Applied, Need, Protected, SnapDurability};

/// 顶层三钩子。
#[derive(Clone, Debug)]
pub(crate) enum StoreHook {
    /// 前场：需要设备资源或回灌。
    Acquire(Acquire),
    /// 生命周期：turn 结束 / 弃置，资产从 Active 转 Cache/Free。
    Release(Release),
    /// 后场：空转/压力下的分层维护，给的是目标量而不是缺口。
    Maintain(Maintain),
    /// **会话召回唯一入口**：同一 session 的 KV 链 + GDN 快照一起回灌。
    Recall(RecallRequest),
}

/// 前场需求 + 回灌。
#[derive(Clone, Debug)]
pub(crate) enum Acquire {
    /// 准入 / 增长：`need.why` 必须是 `Admit` / `Grow`。
    ///
    Capacity {
        /// 本次腾位/增长需求。
        need: Need,
        /// 与准入 dry-run 同一份保护面（`None` = 执行臂按队列头重算）。
        protect: Option<Protected>,
        /// 是否允许本次腾位做 idle-session 配对对账。
        ///
        /// 启动中间态（Grant 已提交、块表尚未落位）必须为 false；正常腾位为 true。
        reconcile_pairs: bool,
    },
    /// 状态快照域：选槽或就位。
    State(StateAcquire),
}

/// 状态快照域前场请求。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateAcquire {
    /// 为一次拍摄/回灌选设备槽（必要时下沉/丢弃最冷快照）。
    Slot {
        /// 快照内容身份。
        key: SnapKey,
        /// 是否允许替换当前 turn 的旧 last_snap（仅 capture 路径为 true）。
        allow_supersede: bool,
        /// `Some` = capture 及本次拍摄的耐久档；`None` = restore/就位。
        /// capture 必须按档位选受害者：Transient 捕获绝不下沉/丢弃 Durable。
        capture: Option<SnapDurability>,
    },
}

/// 一次前缀回灌请求（原 `BeginPlan.pending_loads` 的执行面）。
#[derive(Clone, Debug)]
pub(crate) struct LoadRequest {
    /// 会话 id：回灌后把新槽写回它的 `block_table`。
    pub(crate) session: u64,
    /// 发起回灌的活跃 turn（Load/Temp 票归属）。
    pub(crate) turn: u64,
    /// `(块表下标, 内容身份)`；顺序与 `BeginPlan.pending_loads` 一致。
    pub(crate) blocks: Vec<(usize, ChainHash)>,
}

/// **会话召回请求**（唯一入口）。KV 与 GDN 必须按同一 session 一起召回。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecallRequest {
    pub(crate) session: u64,
    pub(crate) turn: u64,
    /// 本次要恢复的 GDN 快照；None = 不恢复快照。
    pub(crate) snap: Option<SnapKey>,
    /// 本次要回灌的 KV 块（下标 + 内容身份）。
    pub(crate) blocks: Vec<(usize, ChainHash)>,
}

/// 生命周期钩子。
///
/// Phase 3 起承接 H3（链登记/盘索引）、H6（表/引用归零）、GDN 行归还、
/// 归属下行与 N4（清点/未归还/force release/trim）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Release {
    pub(crate) kind: ReleaseKind,
    /// **是否发布已写入前缀的链身份**(H3 的前提)。
    ///
    /// - `TurnEnd` 恒 `true`;
    /// - `Abort` 分两种(见 [`ReleaseKind::Abort`]):客户端中断 `true`
    ///   (会话账已由 `mem/store_ops/turn_release.rs::ledger_written` 写成"已写入"),
    ///   引擎错误 `false`(账面不可信 —— 发布错内容 = 静默错值)。
    pub(crate) publish: bool,
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) gdn_slot: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReleaseKind {
    /// 正常 turn 收尾：发布链 + 写盘索引。
    TurnEnd,
    /// 弃置 / 取消：同样做 H6/N4；链发布与盘索引看 [`Release::publish`]。
    Abort,
}

/// 后场维护钩子。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Maintain {
    /// 空转整理（冷面下沉/清池）；状态快照域目标由钩子按宿主余位补。
    Idle(usize),
    /// 紧急池压力（`PoolExhausted` 后的收缩）；`slots` 是目标腾出量，
    /// `snap_bytes` 显式给出（0 = 不动状态快照域）。
    Pressure {
        /// 目标腾出的 KV 槽数（不是缺口）。
        slots: usize,
        /// 目标腾出的状态快照域设备字节。
        snap_bytes: usize,
    },
    /// **宿主压力**：只把宿主冷面挪到磁盘；不产生 GPU→Host 票。
    HostPressure {
        /// KV 宿主前缀块数目标。
        kv_slots: usize,
        /// 快照宿主条数目标。
        snap_slots: usize,
    },
}

/// 钩子回执：调用方只消费“实际发生了什么”，不反推计划。
#[derive(Clone, Debug, Default)]
pub(crate) struct StoreOutcome {
    /// 容量执行臂的实际搬运/驱逐计数。
    pub(crate) applied: Applied,
    /// 本次 `Load` 实际回灌的块数（其它钩子为 0）。
    pub(crate) loaded_blocks: usize,
    /// 本次 `State` 就位后的设备槽（其它钩子为 None）。
    pub(crate) state_slot: Option<u32>,
}

impl StoreHook {
    pub(crate) fn capacity(need: Need) -> Self {
        Self::Acquire(Acquire::Capacity {
            need,
            protect: None,
            reconcile_pairs: true,
        })
    }

    /// 准入用：保护面由 dry-run 生成，执行臂不得重算成另一份。
    pub(crate) fn capacity_scoped(need: Need, protect: Protected) -> Self {
        Self::Acquire(Acquire::Capacity {
            need,
            protect: Some(protect),
            reconcile_pairs: true,
        })
    }

    /// 启动中间态的容量腾位：禁止 idle-session 配对对账。
    pub(crate) fn capacity_scoped_no_reconcile(need: Need, protect: Protected) -> Self {
        Self::Acquire(Acquire::Capacity {
            need,
            protect: Some(protect),
            reconcile_pairs: false,
        })
    }

    pub(crate) fn recall_session(
        session: u64,
        turn: u64,
        snap: Option<SnapKey>,
        blocks: Vec<(usize, ChainHash)>,
    ) -> Self {
        Self::Recall(RecallRequest {
            session,
            turn,
            snap,
            blocks,
        })
    }

    pub(crate) fn state_slot(
        key: SnapKey,
        allow_supersede: bool,
        capture: Option<SnapDurability>,
    ) -> Self {
        Self::Acquire(Acquire::State(StateAcquire::Slot {
            key,
            allow_supersede,
            capture,
        }))
    }

    pub(crate) fn turn_end(turn: u64, session: u64, gdn_slot: usize) -> Self {
        Self::Release(Release {
            kind: ReleaseKind::TurnEnd,
            publish: true,
            turn,
            session,
            gdn_slot,
        })
    }

    /// 弃置。`publish` = 会话账是否已被本 turn 的"已写入前缀"覆盖
    /// (客户端中断 = true;引擎错误 = false)。
    pub(crate) fn abort(turn: u64, session: u64, gdn_slot: usize, publish: bool) -> Self {
        Self::Release(Release {
            kind: ReleaseKind::Abort,
            publish,
            turn,
            session,
            gdn_slot,
        })
    }

    pub(crate) fn idle(slots: usize) -> Self {
        Self::Maintain(Maintain::Idle(slots))
    }

    pub(crate) fn pressure_with_snap(slots: usize, snap_bytes: usize) -> Self {
        Self::Maintain(Maintain::Pressure { slots, snap_bytes })
    }

    pub(crate) fn host_pressure(kv_slots: usize, snap_slots: usize) -> Self {
        Self::Maintain(Maintain::HostPressure {
            kv_slots,
            snap_slots,
        })
    }

    /// 指标标签（`store.hook.<label>`）。
    ///
    /// `Capacity` 的非法 `why` 由执行臂响亮拒；这里给 `invalid` 只是让
    /// 计数先落账，不把错误吞成正常标签。
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Acquire(Acquire::Capacity { need, .. }) => match need.why() {
                owl_store::protocol::NeedWhy::Admit => "acquire.admit",
                owl_store::protocol::NeedWhy::Grow => "acquire.grow",
                _ => "acquire.invalid",
            },
            Self::Acquire(Acquire::State(StateAcquire::Slot { .. })) => "acquire.state.slot",
            Self::Release(Release {
                kind: ReleaseKind::TurnEnd,
                ..
            }) => "release.turn_end",
            Self::Release(Release {
                kind: ReleaseKind::Abort,
                ..
            }) => "release.abort",
            Self::Maintain(Maintain::Idle(_)) => "maintain.idle",
            Self::Maintain(Maintain::Pressure { .. }) => "maintain.pressure",
            Self::Maintain(Maintain::HostPressure { .. }) => "maintain.host_pressure",
            Self::Recall(_) => "session.recall",
        }
    }
}

#[cfg(test)]
mod label_tests {
    use super::*;
    use owl_store::protocol::NeedWhy;

    /// 指标名是外部观测契约；改名 = 看板断链，故用纯单测钉住。
    #[test]
    fn labels_are_stable() {
        assert_eq!(
            StoreHook::capacity(Need::kv(1, NeedWhy::Admit)).label(),
            "acquire.admit"
        );
        assert_eq!(
            StoreHook::capacity(Need::kv(1, NeedWhy::Grow)).label(),
            "acquire.grow"
        );
        let key = SnapKey::at_boundary(ChainHash::new(0xA1));
        assert_eq!(
            StoreHook::state_slot(key, true, None).label(),
            "acquire.state.slot"
        );
        assert_eq!(
            StoreHook::recall_session(1, 2, None, vec![]).label(),
            "session.recall"
        );
        assert_eq!(StoreHook::turn_end(1, 2, 0).label(), "release.turn_end");
        assert_eq!(StoreHook::abort(1, 2, 0, true).label(), "release.abort");
        assert_eq!(StoreHook::idle(1).label(), "maintain.idle");
        assert_eq!(
            StoreHook::pressure_with_snap(1, 2).label(),
            "maintain.pressure"
        );
        assert_eq!(
            StoreHook::host_pressure(1, 1).label(),
            "maintain.host_pressure"
        );
    }
}
