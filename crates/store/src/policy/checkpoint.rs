//! **KV checkpoint 关停前缀拟合**（Phase 3：盘池/快照边界策略留在 Store）。
//!
//! engine 只报 tokens/tags 与盘预算；Store 计算可写连续前缀、所需配对快照
//! 字节与最后一个 Durable 边界校验。

use crate::pool::Store;
use crate::{
    BlockTag, ChainHash, KvCheckpointPlan, SnapDurability, SnapKey, StoreError, StoreResult, Tier,
};

/// 一次 checkpoint 前缀拟合结果。
#[derive(Clone, Debug)]
enum CheckpointFit {
    /// 可写前缀计划。
    Ready {
        /// Store 给出的 checkpoint 计划。
        plan: KvCheckpointPlan,
        /// 本次允许写入的连续前缀块数。
        take: usize,
        /// 本次 KV 写入字节。
        kv_bytes: usize,
        /// 配对快照所需字节。
        snap_bytes: usize,
    },
    /// 整链已在盘（仍需把链放进保护面）。
    AlreadyOnDisk {
        /// 整链身份。
        chain: Vec<ChainHash>,
    },
    /// 本会话无法写入（reason 为空 = 静默跳过）。
    Skip {
        /// 跳过原因（给日志）。
        reason: Option<String>,
    },
}

impl crate::Store {
    fn checkpoint_snap_bytes_needed(&self, prefix: &[ChainHash]) -> StoreResult<usize> {
        if !self.snap_disk_enabled() {
            return Ok(0);
        }
        let n = prefix
            .iter()
            .filter(|h| {
                let key = SnapKey::at_boundary(**h);
                self.snapshot_view(key).durability == Some(SnapDurability::Durable)
                    && self.snapshot_view(key).tier != Some(Tier::Disk)
            })
            .count();
        Ok(n.saturating_mul(self.snap_file_bytes()))
    }

    fn checkpoint_chain_hashes(
        &self,
        tokens: &[u32],
        tags: &[BlockTag],
        page: usize,
    ) -> Vec<ChainHash> {
        let page = page.max(1);
        let full = tokens.len() / page;
        let mut parent = ChainHash::new(0);
        let mut chain = Vec::with_capacity(full);
        for (i, block) in tokens.chunks(page).take(full).enumerate() {
            parent = ChainHash::hash_block(parent, block, tags.get(i).copied().unwrap_or(0));
            chain.push(parent);
        }
        chain
    }

    /// 关停刷盘：为一条会话的 tokens/tags 选择能放进 `disk_budget` 的连续前缀，
    /// 并校验其覆盖最后一个 Durable 快照边界。
    fn plan_checkpoint_kv_fit(
        &self,
        tokens: &[u32],
        tags: &[BlockTag],
        disk_budget: usize,
    ) -> StoreResult<CheckpointFit> {
        let page = self.core.kv_blocks.block_tokens().max(1);
        let Some(plan) = self.plan_checkpoint_kv(tokens, tags, usize::MAX)? else {
            let chain = self.checkpoint_chain_hashes(tokens, tags, page);
            return Ok(CheckpointFit::AlreadyOnDisk { chain });
        };
        let kv_blocks = plan.dev.len() + plan.host.len();
        if kv_blocks == 0 {
            return Ok(CheckpointFit::Skip { reason: None });
        }
        let mut take = kv_blocks.min((disk_budget / plan.block_bytes).max(1));
        let mut kv_bytes;
        let mut snap_bytes;
        loop {
            let end = (plan.already_on_disk + take).min(plan.chain.len());
            snap_bytes = self.checkpoint_snap_bytes_needed(&plan.chain[..end])?;
            kv_bytes = take.saturating_mul(plan.block_bytes);
            if kv_bytes.saturating_add(snap_bytes) <= disk_budget || take == 0 {
                break;
            }
            take -= 1;
        }
        if take == 0 {
            return Ok(CheckpointFit::Skip {
                reason: Some(format!(
                    "连一块 KV + 配对快照都装不下（盘池 {} MiB）",
                    disk_budget >> 20
                )),
            });
        }
        if self.snap_disk_enabled() {
            let last_durable = plan
                .chain
                .iter()
                .enumerate()
                .rev()
                .find(|(_, h)| {
                    self.snapshot_view(SnapKey::at_boundary(**h)).durability
                        == Some(SnapDurability::Durable)
                })
                .map(|(i, _)| i + 1)
                .unwrap_or(0);
            if last_durable == 0 || plan.already_on_disk.saturating_add(take) < last_durable {
                return Ok(CheckpointFit::Skip {
                    reason: Some(format!(
                        "可写前缀 {} 块未覆盖最后一个 Durable 快照边界 {} 块（不写无 GDN 的 KV）",
                        plan.already_on_disk.saturating_add(take),
                        last_durable
                    )),
                });
            }
        }
        Ok(CheckpointFit::Ready {
            plan,
            take,
            kv_bytes,
            snap_bytes,
        })
    }
}

/// 关停刷盘的一条会话输入（engine 运行态事实；Store 只用于本次规划）。
pub struct ShutdownFlushItem {
    /// 会话 id。
    pub session: u64,
    /// 已算出的 prompt tokens 前缀。
    pub tokens: Vec<u32>,
    /// 与 tokens 对齐的块标签。
    pub tags: Vec<BlockTag>,
    /// 最近触达时间（降序优先）。
    pub last_use: u64,
}

/// 关停刷盘状态机反馈。
pub enum ShutdownFlushFeedback {
    /// 开始一轮关停刷盘。
    Start,
    /// 磁盘腾位完成，回报实际释放字节。
    EvictDone {
        /// 当前会话。
        session: u64,
        /// 实际释放字节。
        freed: usize,
    },
    /// 磁盘腾位失败/中止（engine 已记录错误）。
    EvictAborted {
        /// 当前会话。
        session: u64,
    },
    /// 当前会话 checkpoint 成功。
    CheckpointDone {
        /// 当前会话。
        session: u64,
    },
    /// 当前会话 checkpoint 失败（engine 已记录错误）。
    CheckpointAborted {
        /// 当前会话。
        session: u64,
    },
    /// 仅推进到下一会话（例如拟合规划失败后）。
    Continue,
}

/// 关停刷盘状态机下一步。
pub enum ShutdownFlushStep {
    /// 需要 engine 先腾盘；带当前保护面与所需字节。
    Evict {
        /// 当前会话。
        session: u64,
        /// 还需释放的磁盘字节。
        need_bytes: usize,
        /// 受保护会话（含当前会话）。
        protect_sessions: Vec<u64>,
        /// 受保护链。
        protect_chain: Vec<ChainHash>,
        /// 受保护快照。
        protect_snaps: Vec<SnapKey>,
    },
    /// 可以执行 checkpoint；engine 用 `items[item_index]` 的 tokens/tags。
    Checkpoint {
        /// 当前会话。
        session: u64,
        /// 输入项下标。
        item_index: usize,
        /// 本次 checkpoint 配额字节。
        quota_bytes: usize,
        /// 受保护会话（含当前会话）。
        protect_sessions: Vec<u64>,
    },
    /// 规划当前会话失败；engine 记录错误后回报 `Continue`。
    Failed {
        /// 当前会话。
        session: u64,
        /// Store 错误。
        error: StoreError,
    },
    /// 所有会话处理完成。
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShutdownFlushPhase {
    NeedEvict,
    CheckpointReady,
}

struct ShutdownFlushCurrent {
    session: u64,
    item_index: usize,
    plan: KvCheckpointPlan,
    kv_bytes: usize,
    phase: ShutdownFlushPhase,
    shortfall: usize,
}

#[derive(Default)]
pub(crate) struct ShutdownFlushState {
    order: Vec<usize>,
    next: usize,
    protect_sessions: Vec<u64>,
    protected_chains: Vec<Vec<ChainHash>>,
    current: Option<ShutdownFlushCurrent>,
}

impl crate::Store {
    fn shutdown_flush_pop_session(&mut self, session: u64) {
        let ps = &mut self.shutdown_flush.protect_sessions;
        if ps.last().copied() == Some(session) {
            ps.pop();
        } else if let Some(pos) = ps.iter().rposition(|s| *s == session) {
            ps.remove(pos);
        }
    }

    fn shutdown_flush_checkpoint_step(
        &self,
        current: &ShutdownFlushCurrent,
    ) -> ShutdownFlushStep {
        ShutdownFlushStep::Checkpoint {
            session: current.session,
            item_index: current.item_index,
            quota_bytes: current.kv_bytes.max(current.plan.block_bytes),
            protect_sessions: self.shutdown_flush.protect_sessions.clone(),
        }
    }

    fn shutdown_flush_advance(
        &mut self,
        items: &[ShutdownFlushItem],
        disk_budget: usize,
        snap_gate: bool,
    ) -> StoreResult<ShutdownFlushStep> {
        loop {
            if self.shutdown_flush.next >= self.shutdown_flush.order.len() {
                return Ok(ShutdownFlushStep::Done);
            }
            let item_index = self.shutdown_flush.order[self.shutdown_flush.next];
            self.shutdown_flush.next += 1;
            let item = &items[item_index];
            let sid = item.session;
            // 设备有 GDN 快照但快照盘层没接线：KV 单独落盘不可复用
            // （`reuse_face` 要求尾边界有状态快照），不制造假持久化。
            if snap_gate && !self.snap_disk_enabled() {
                owl_shared::log_warn!(
                    "store",
                    "优雅关停跳过 session={sid:#x}: 设备有 GDN 快照但快照盘层未接线（KV 不能单独持久化）"
                );
                continue;
            }
            // 当前会话先入保护面：腾盘只为它让路，不允许反过来逐它。
            self.shutdown_flush.protect_sessions.push(sid);
            let fit = match self.plan_checkpoint_kv_fit(&item.tokens, &item.tags, disk_budget) {
                Ok(fit) => fit,
                Err(error) => {
                    self.shutdown_flush_pop_session(sid);
                    return Ok(ShutdownFlushStep::Failed {
                        session: sid,
                        error,
                    });
                }
            };
            let (plan, take, kv_bytes, snap_bytes) = match fit {
                CheckpointFit::Ready {
                    plan,
                    take,
                    kv_bytes,
                    snap_bytes,
                } => (plan, take, kv_bytes, snap_bytes),
                CheckpointFit::AlreadyOnDisk { chain } => {
                    // 整链已在盘 ⇒ 没有新块要写，但它仍是“已入选”的资产；
                    // 不放进保护面就会被后面的更老会话逐掉。
                    if !chain.is_empty() {
                        self.shutdown_flush.protected_chains.push(chain);
                    } else {
                        self.shutdown_flush_pop_session(sid);
                    }
                    continue;
                }
                CheckpointFit::Skip { reason } => {
                    if let Some(reason) = reason {
                        owl_shared::log_warn!(
                            "store",
                            "优雅关停跳过 session={sid:#x}: {reason}"
                        );
                    }
                    self.shutdown_flush_pop_session(sid);
                    continue;
                }
            };
            let kv_blocks = plan.dev.len() + plan.host.len();
            if take < kv_blocks {
                owl_shared::log_warn!(
                    "store",
                    "优雅关停裁剪 session={sid:#x}: {}/{} 块（盘池 {} MiB；保留最长可配对前缀）",
                    take,
                    kv_blocks,
                    disk_budget >> 20
                );
            }
            let need = kv_bytes.saturating_add(snap_bytes);
            let used = self
                .store_facts()?
                .disk_used_bytes
                .saturating_add(self.store_facts()?.snap_disk_used_bytes);
            let free = disk_budget.saturating_sub(used);
            let shortfall = need.saturating_sub(free);
            let mut protect_chain: Vec<ChainHash> = self
                .shutdown_flush
                .protected_chains
                .iter()
                .flatten()
                .copied()
                .collect();
            protect_chain.extend(plan.chain.iter().copied());
            let mut protect_snaps: Vec<SnapKey> = self
                .shutdown_flush
                .protected_chains
                .iter()
                .flatten()
                .map(|h| SnapKey::at_boundary(*h))
                .collect();
            protect_snaps.extend(
                plan.chain
                    .iter()
                    .map(|h| SnapKey::at_boundary(*h)),
            );
            let current = ShutdownFlushCurrent {
                session: sid,
                item_index,
                plan,
                kv_bytes,
                phase: if shortfall > 0 {
                    ShutdownFlushPhase::NeedEvict
                } else {
                    ShutdownFlushPhase::CheckpointReady
                },
                shortfall,
            };
            if shortfall > 0 {
                let step = ShutdownFlushStep::Evict {
                    session: sid,
                    need_bytes: shortfall,
                    protect_sessions: self.shutdown_flush.protect_sessions.clone(),
                    protect_chain,
                    protect_snaps,
                };
                self.shutdown_flush.current = Some(current);
                return Ok(step);
            }
            let step = self.shutdown_flush_checkpoint_step(&current);
            self.shutdown_flush.current = Some(current);
            return Ok(step);
        }
    }

    /// 关停刷盘状态机：会话选择、保护面、腾盘判定与 checkpoint 前缀拟合
    /// 全部由 Store 自持；engine 只执行返回的物理动作并回报结果。
    pub fn shutdown_flush_step(
        &mut self,
        items: &[ShutdownFlushItem],
        disk_budget: usize,
        snap_gate: bool,
        active_sessions: &[u64],
        feedback: ShutdownFlushFeedback,
    ) -> StoreResult<ShutdownFlushStep> {
        match feedback {
            ShutdownFlushFeedback::Start => {
                self.shutdown_flush.order = (0..items.len()).collect();
                self.shutdown_flush
                    .order
                    .sort_by_key(|i| std::cmp::Reverse(items[*i].last_use));
                self.shutdown_flush.next = 0;
                self.shutdown_flush.protect_sessions = active_sessions.to_vec();
                self.shutdown_flush.protected_chains.clear();
                self.shutdown_flush.current = None;
            }
            ShutdownFlushFeedback::EvictDone { session, freed } => {
                let current = self.shutdown_flush.current.as_mut().ok_or_else(|| {
                    StoreError::Invariant("shutdown_flush EvictDone 无当前会话".into())
                })?;
                if current.session != session
                    || current.phase != ShutdownFlushPhase::NeedEvict
                {
                    return Err(StoreError::Invariant(format!(
                        "shutdown_flush EvictDone 相位不匹配: session={session:#x}"
                    )));
                }
                if freed >= current.shortfall {
                    current.phase = ShutdownFlushPhase::CheckpointReady;
                    let current = self.shutdown_flush.current.as_ref().expect("已检查 current");
                    return Ok(self.shutdown_flush_checkpoint_step(current));
                }
                let short = current.shortfall.saturating_sub(freed);
                owl_shared::log_warn!(
                    "store",
                    "优雅关停跳过 session={session:#x}: 腾盘后仍短 {} MiB（腾 {} MiB < 需 {} MiB）",
                    short >> 20,
                    freed >> 20,
                    current.shortfall >> 20
                );
                self.shutdown_flush_pop_session(session);
                self.shutdown_flush.current = None;
            }
            ShutdownFlushFeedback::EvictAborted { session } => {
                let current = self.shutdown_flush.current.as_ref().ok_or_else(|| {
                    StoreError::Invariant("shutdown_flush EvictAborted 无当前会话".into())
                })?;
                if current.session != session
                    || current.phase != ShutdownFlushPhase::NeedEvict
                {
                    return Err(StoreError::Invariant(format!(
                        "shutdown_flush EvictAborted 相位不匹配: session={session:#x}"
                    )));
                }
                self.shutdown_flush_pop_session(session);
                self.shutdown_flush.current = None;
            }
            ShutdownFlushFeedback::CheckpointDone { session } => {
                let current = self.shutdown_flush.current.as_ref().ok_or_else(|| {
                    StoreError::Invariant("shutdown_flush CheckpointDone 无当前会话".into())
                })?;
                if current.session != session
                    || current.phase != ShutdownFlushPhase::CheckpointReady
                {
                    return Err(StoreError::Invariant(format!(
                        "shutdown_flush CheckpointDone 相位不匹配: session={session:#x}"
                    )));
                }
                let chain = current.plan.chain.clone();
                self.shutdown_flush.protected_chains.push(chain);
                self.shutdown_flush.current = None;
            }
            ShutdownFlushFeedback::CheckpointAborted { session } => {
                let current = self.shutdown_flush.current.as_ref().ok_or_else(|| {
                    StoreError::Invariant("shutdown_flush CheckpointAborted 无当前会话".into())
                })?;
                if current.session != session
                    || current.phase != ShutdownFlushPhase::CheckpointReady
                {
                    return Err(StoreError::Invariant(format!(
                        "shutdown_flush CheckpointAborted 相位不匹配: session={session:#x}"
                    )));
                }
                self.shutdown_flush_pop_session(session);
                self.shutdown_flush.current = None;
            }
            ShutdownFlushFeedback::Continue => {
                if self.shutdown_flush.current.is_some() {
                    return Err(StoreError::Invariant(
                        "shutdown_flush Continue 时仍有当前会话".into(),
                    ));
                }
            }
        }
        self.shutdown_flush_advance(items, disk_budget, snap_gate)
    }
}

impl Store {
    /// 单条快照字节数（宿主/盘预算口径）。
    pub(crate) fn snap_file_bytes(&self) -> usize {
        self.core.snap_file_bytes()
    }

    /// KV 盘预算字节。
    pub(crate) fn kv_disk_budget_bytes(&self) -> usize {
        self.core.disk.kv_disk_budget_bytes()
    }

    /// 快照盘预算字节。
    pub(crate) fn snap_disk_budget_bytes(&self) -> usize {
        self.core.disk.snap_disk_budget_bytes()
    }

    /// KV checkpoint 计划（连续链 + 待复制源层）。
    pub fn plan_checkpoint_kv(
        &self,
        tokens: &[u32],
        tags: &[crate::BlockTag],
        quota_bytes: usize,
    ) -> crate::StoreResult<Option<crate::KvCheckpointPlan>> {
        self.core.plan_checkpoint_kv(tokens, tags, quota_bytes)
    }

    /// KV 块所属会话（无主 = NO_SESSION）。
    pub fn block_session(&self, hash: crate::ChainHash) -> u64 {
        self.core.kv_blocks.session_of(hash)
    }

}
