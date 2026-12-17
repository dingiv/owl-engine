//! **在飞下沉命令载体**（原 HostRuntime 已拆平：字段直接挂 `Engine`）。

use owl_iface::contract::SwapWaiter;
use owl_store::ChainHash;


/// **在飞的下沉命令**(分离式换出)。
///
/// 为什么可以"发出去先不管":
/// - `plan_offload_blocks` 已把块票占住 ⇒ 在 commit 之前**没有任何路径能为
///   这些槽签发新 lease**(在飞槽不可复用的结构保证);
/// - 被沉的块**不在**选择集里 ⇒ 本 chunk 的视图与下一个 chunk 的 `past_view`
///   都不读它们(表已写占位符);
/// - `SlotTable` 单主零锁 ⇒ 同一时刻只允许一条 out 在飞(`drain` 后清)。
///
/// 本结构尚在 = 账尚未结 — 不许推迟到 turn 收口后(那吋池可能已在别处填满)。
/// `since` 给诊断面(在飞时长)。
pub(crate) struct PendingOut {
    /// 会话(表写回/恢复用)
    pub(crate) sid: u64,
    /// (表内下标, 身份, 原设备槽):drain **失败**时按它把表恢复成原槽
    pub(crate) blocks: Vec<(usize, ChainHash, u32)>,
    /// 每个 rank 一个回执句柄(单卡 ⇒ 1 个;分离式目前只开在单卡)
    pub(crate) waiters: Vec<SwapWaiter>,
    /// 提交时刻(诊断:在飞时长)
    pub(crate) since: std::time::Instant,
}

