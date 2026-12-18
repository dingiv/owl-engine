//! 准入 DTO（计划/回执/保护面/归还报告）。

use crate::policy::budget::{AdmissionVerdict, TurnFloor};
use crate::policy::reservations::Grant;
use crate::utils::id::{ChainHash, SnapKey};

/// **准入计划（dry-run）**：只读 Store 状态算出的“如果现在放行，会占多少 / 会得到什么判决”。
///
/// 判据分两段：
/// 1. `StoreCore::check(floor, ctx)`：per-turn 地板 / 腾位；
/// 2. `reserved_slots` 的**完整预算**（非超卖 = ctx + max_new；超卖 = 工作集）
///    以及超卖溢出是否真有宿主/磁盘可落。
///
/// 纪律（2026-11-18 用户裁决）：
/// - [`StoreCore::plan_admission`] **零状态变更**，可任意次调用；
/// - 计划结果为 `Admit` 时，engine 才可调 [`StoreCore::commit_admission`]；
/// - `EvictThen` / `Queue` / `Reject` 都不是可提交态：先执行搬迁/排队/拒绝；
/// - `commit` 只收**实际完成值**（floor/槽数），是独立的状态修改 API；
///   没有 open/commit/abort 三态，也没有回滚日志。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionPlan {
    /// 待准入 turn。
    pub turn: u64,
    /// 本 turn 的显存地板口径。
    pub floor: TurnFloor,
    /// 本 turn 的上下文 token 数（含生成长度；调用方已按 cached 前缀扣除）。
    pub ctx_tokens: usize,
    /// dry-run 判决（`Admit` 才可 commit）。
    pub verdict: AdmissionVerdict,
    /// 准入面批准槽数（超卖档 = 工作集）。
    pub reserved_slots: usize,
    /// 分配面可消费槽数（超卖档 = 整条 ctx 的块表上限）。
    pub alloc_slots: usize,
}

impl AdmissionPlan {
    /// 是否可直接提交。
    pub fn is_admit(&self) -> bool {
        matches!(self.verdict, AdmissionVerdict::Admit { .. })
    }

    /// 准入面授予的地板字节（非 `Admit` 为 0）。
    pub fn floor_bytes(&self) -> usize {
        match self.verdict {
            AdmissionVerdict::Admit { floor_bytes } => floor_bytes,
            AdmissionVerdict::EvictThen { floor_bytes, .. } => floor_bytes,
            AdmissionVerdict::Queue { .. } | AdmissionVerdict::Reject { .. } => 0,
        }
    }
}

/// **准入提交的结果**：只报告落账后的账，不是事务句柄。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionApplied {
    /// 本次提交的 turn id（engine 收口/失败路径直接回报，不再读 Grant 内部）。
    pub turn: u64,
    /// 准入面 Grant（ActiveFloor；`ensure_for_len` 消费它）。
    pub grant: Grant,
    /// 已借出的 GDN 行号（`Owner::Turn(turn)`）。
    pub gdn_row: usize,
    /// GDN 行票（Row；turn 生命周期）。
    pub row_grant: Grant,
    /// 本 turn 的显存地板字节（报告面）。
    pub floor_bytes: usize,
}

/// 保护面(活跃 turn 的地板/行 + 显式点名)—— 软权重；Host/Disk 可降级，
/// Drop 阶段才按内容底线截断（§32.5）。
#[derive(Clone, Debug, Default)]
pub struct Protected {
    /// 活跃 turn 的 attention 链(其块不可逐)。
    pub(crate) chains: Vec<ChainHash>,
    /// 活跃 turn 的快照键(点名保住)。
    pub(crate) snaps: Vec<SnapKey>,
    /// 正在活跃/排队的会话 id（调用方事实）。
    ///
    /// **不得在淘汰层按会话 id 整包硬排除**：同一会话里本次请求命中的前缀
    /// 由 `chains` 逐块保护，前缀后的旧尾仍必须可下沉/过期；否则单会话
    /// 请求会被自己的旧链锁死。`active_sessions` 只用于排序（同权重时活跃
    /// 会话排在空闲会话之后），不能整包过滤；能否过期只由块级 `chains`
    /// 与槽引用决定。
    pub(crate) active_sessions: Vec<u64>,
}

impl Protected {
    /// 受保护的 KV 链身份。
    pub fn chains(&self) -> &[ChainHash] {
        &self.chains
    }

    /// 受保护的快照键。
    pub fn snaps(&self) -> &[SnapKey] {
        &self.snaps
    }

    /// 活跃/排队会话 id（仅排序语义；不得整包豁免）。
    pub fn active_sessions(&self) -> &[u64] {
        &self.active_sessions
    }
}

/// **turn 终局归还报告**（[`StoreCore::finish_turn`] 的返回值；诊断/日志用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnRelease {
    /// 准入账里确实有该 turn 并被移除。
    pub admission: bool,
    /// 归还的 Grant 张数。
    pub grants: usize,
    /// 归还的 GDN 行（`None` = 该 turn 无在借行）。
    pub row: Option<usize>,
}
