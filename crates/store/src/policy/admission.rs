//! 准入 DTO（计划/回执/保护面/归还报告）。

use crate::policy::reservations::Grant;
use crate::utils::id::{ChainHash, SnapKey};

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
