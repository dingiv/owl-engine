//! **turn 资产归属事实**（只读 DTO；turn 运行态本体归 engine）。
//!
//! Store 的保护面 / 回收策略只读取这些事实，不再持有 active/queued turn
//! 的快照布局、删除区间或保护预计算状态。

use crate::{BlockTag, ChainHash, SnapKey, TextDelete};

/// 一个活跃 turn 的资产归属事实。
#[derive(Clone, Copy, Debug)]
pub struct ActiveTurnAssetFacts<'a> {
    /// turn id。
    pub turn: u64,
    /// 归属会话 id。
    pub session: u64,
    /// 活跃布局的键列（与布局点同序；`None` = 未拍/已逐出）。
    pub msg_snap_keys: &'a [Option<SnapKey>],
    /// 本 turn 最新边界快照。
    pub last_snap: Option<SnapKey>,
    /// 本 turn 起跑复用锚点快照。
    pub reuse_snap: Option<SnapKey>,
}

/// 一个排队 turn 的资产归属事实。
#[derive(Clone, Copy, Debug)]
pub struct QueuedTurnAssetFacts<'a> {
    /// turn id。
    pub turn: u64,
    /// 归属会话 id。
    pub session: u64,
    /// 本轮完整 prompt（保护面前缀查询用）。
    pub prompt_ids: &'a [u32],
    /// 与当前会话 token 账的公共前缀 token 数（保护面用）。
    pub session_common_tokens: usize,
    /// 删图轮保护面预计算：leave-gap 真正会复用的旧链身份。
    pub protect_leave_gap_chains: &'a [ChainHash],
    /// 删图轮保护面预计算：GDN 恢复点快照。
    pub protect_leave_gap_snap: Option<SnapKey>,
    /// 按页折叠后的块内容指纹。
    pub tags: &'a [BlockTag],
    /// 本轮位置账是否含洞。
    pub positions_gap: bool,
    /// 第一段删除起点（padded 坐标；页对齐才算可估）。
    pub deletion_first_a: Option<usize>,
    /// 删除区间（客户端文本坐标）。
    pub deletion_ranges: &'a [TextDelete],
    /// 排队布局的键列（与布局点同序）。
    pub msg_snap_keys: &'a [Option<SnapKey>],
}
