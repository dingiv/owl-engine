//! **turn 起点块链 / MTP 草稿链规划**（store 唯一产地；2026-12-22 硬边界）。
//!
//! 这里的 `plan_*` **零状态变更**：只返回下一步动作与保护面。engine 执行
//! 动作后把实际结果回报给 `apply_*` / 反馈；store 只在实际结果到达时改账。

use super::super::*;

/// turn 起点块链规划事实（engine 只报请求/计划结果，不算缺口）。
#[derive(Clone, Debug)]
pub struct StartChainFacts {
    /// turn id。
    pub turn: u64,
    /// 会话 id。
    pub session: u64,
    /// 本 turn 起点目标 token 数（prompt 或首个 chunk）。
    pub target: usize,
    /// 待恢复的 GDN 快照键（起点保护面）。
    pub restore_key: Option<SnapKey>,
    /// 待回灌链内容身份（起点保护面）。
    pub pending_chains: Vec<ChainHash>,
    /// 本 turn 复用面 token 数（0 = 零复用，允许强制释放旧链）。
    pub cached_len: usize,
}

/// 分配失败后的下一类动作（engine 只执行，不决定策略）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartChainAllocFailure {
    /// 再腾一次位后重试分配。
    RetryEvict,
    /// 转入冷会话回收。
    ColdEvict,
    /// 直接拒绝（冷回收后仍失败）。
    Reject,
}

/// engine 回报的起点执行反馈（只报已执行/实际结果）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartChainFeedback {
    /// 首次进入规划。
    Initial,
    /// 已执行首次 `EvictGrow`。
    EvictedFirst,
    /// 已执行二次 `EvictGrow`。
    EvictedRetry,
    /// 已执行 `ColdEvict`。
    ColdEvicted,
    /// 分配已成功（store 已收到实际分配结果）。
    Allocated,
    /// 分配失败（带实际错误文本，由 store 决定下一步）。
    AllocFailed {
        /// 失败后 store 要求的动作类型。
        next: StartChainAllocFailure,
        /// 实际分配错误（日志/拒绝文案）。
        error: String,
    },
}

/// store 判出的下一步起点动作。
#[derive(Clone, Debug)]
pub enum StartChainStep {
    /// 起点就绪；`reserve_mtp` 表示是否还需草稿链预留。
    Ready {
        /// 是否需要继续做 MTP 草稿链预留（原逻辑：free_need=0 时早退跳过）。
        reserve_mtp: bool,
    },
    /// 先执行起点腾位（KV 下沉/驱逐/溢盘），保护面由 store 给出。
    EvictGrow {
        /// 需要的空闲槽数（绝对需求，`plan_capacity` 会自行减当前 free）。
        need: usize,
        /// 起点依赖保护面（restore 快照 + pending 回灌链）。
        protect: Protected,
        /// 执行完本次腾位后应回报的反馈。
        next: StartChainFeedback,
    },
    /// 执行块表分配（engine 调 `apply_start_chain_alloc` 回报实际结果）。
    Allocate {
        /// 分配失败时应回报的失败类别。
        on_fail: StartChainAllocFailure,
    },
    /// 执行冷会话回收（目标空闲槽、保护当前会话）。
    ColdEvict {
        /// 目标空闲槽数。
        want_free: usize,
        /// 不得回收的当前会话。
        protect_session: u64,
        /// 零复用时先重置旧会话链（由 engine 执行并回报）。
        reset_session: bool,
    },
    /// 响亮拒绝（容量不足）。
    Reject(String),
}

fn start_chain_protect(
    store: &Store,
    facts: &StartChainFacts,
) -> std::result::Result<Protected, owl_iface::contract::ModelError> {
    let snaps: Vec<SnapKey> = facts.restore_key.into_iter().collect();
    Ok(store.protect_busy(&facts.pending_chains, &snaps)?)
}

impl Store {
    /// **起点块链下一步（纯计划）**：store 只读账算缺口/保护面并给出动作；
    /// 不分配、不重置、不改账。engine 执行后回报反馈再问下一步。
    pub fn plan_start_chain(
        &self,
        facts: &StartChainFacts,
        feedback: StartChainFeedback,
    ) -> std::result::Result<StartChainStep, owl_iface::contract::ModelError> {
        let page = self.core.kv_blocks.block_tokens().max(1);
        let table_len = self.session_block_table(facts.session)?.len();
        let hashes_len = self.session_block_hashes(facts.session)?.len();
        let target_pages = facts.target.div_ceil(page);
        let delta = target_pages.saturating_sub(table_len);
        let restore_need = facts.pending_chains.len();
        let free_need = delta.saturating_add(restore_need);
        let free = self.slots_free();
        owl_shared::log_debug!(
            "kv-move",
            "ensure-start turn={} session={:#x} target={} table={table_len} hashes={hashes_len} delta={delta} restore={restore_need} need={free_need} free={free}",
            facts.turn,
            facts.session,
            facts.target,
        );
        let restore_reject = |this: &Self| -> StartChainStep {
            StartChainStep::Reject(format!(
                "turn {} 起点回灌槽不足：待回灌 {restore_need} 槽，腾位/分配后仅剩 {}",
                facts.turn,
                this.slots_free()
            ))
        };
        match feedback {
            StartChainFeedback::Initial => {
                if free_need == 0 {
                    return Ok(StartChainStep::Ready { reserve_mtp: false });
                }
                if free < free_need {
                    let shortage = free_need - free;
                    owl_shared::log_info!(
                        "store",
                        "turn {} 起点缺口 {shortage} 槽（需 {free_need}=新增长 {delta}+待回灌 {restore_need} / 空闲 {free}）⇒ 先腾位",
                        facts.turn
                    );
                    return Ok(StartChainStep::EvictGrow {
                        need: free_need,
                        protect: start_chain_protect(self, facts)?,
                        next: StartChainFeedback::EvictedFirst,
                    });
                }
                Ok(StartChainStep::Allocate {
                    on_fail: StartChainAllocFailure::RetryEvict,
                })
            }
            StartChainFeedback::EvictedFirst => {
                if self.slots_free() < free_need {
                    return Ok(StartChainStep::Reject(format!(
                        "turn {} 起点容量不足：需 {free_need} 空闲槽（新增长 {delta} + 待回灌 {restore_need}），腾位后仅 {}（并发在飞占满；请缩小上下文或等候前序 turn）",
                        facts.turn,
                        self.slots_free()
                    )));
                }
                Ok(StartChainStep::Allocate {
                    on_fail: StartChainAllocFailure::RetryEvict,
                })
            }
            StartChainFeedback::EvictedRetry => Ok(StartChainStep::Allocate {
                on_fail: StartChainAllocFailure::ColdEvict,
            }),
            StartChainFeedback::ColdEvicted => Ok(StartChainStep::Allocate {
                on_fail: StartChainAllocFailure::Reject,
            }),
            StartChainFeedback::Allocated => {
                if self.slots_free() >= restore_need {
                    Ok(StartChainStep::Ready { reserve_mtp: true })
                } else {
                    Ok(restore_reject(self))
                }
            }
            StartChainFeedback::AllocFailed { next, error } => match next {
                StartChainAllocFailure::RetryEvict => {
                    owl_shared::log_warn!(
                        "store",
                        "turn {} 起点分配失败(尝试二次腾位后重试): {error}",
                        facts.turn
                    );
                    Ok(StartChainStep::EvictGrow {
                        need: free_need,
                        protect: start_chain_protect(self, facts)?,
                        next: StartChainFeedback::EvictedRetry,
                    })
                }
                StartChainAllocFailure::ColdEvict => {
                    let need_blocks = target_pages;
                    let total = self.slots_total();
                    if need_blocks > total {
                        return Ok(StartChainStep::Reject(format!(
                            "容量不足：本请求需 {need_blocks} 块 > 池总量 {total} 块（ctx {} tok / 页 {page}）—— 缩小上下文或扩容",
                            facts.target
                        )));
                    }
                    owl_shared::log_warn!(
                        "store",
                        "turn {} 起点分配二次失败 ⇒ 转入冷会话回收（原错: {error}）",
                        facts.turn
                    );
                    Ok(StartChainStep::ColdEvict {
                        want_free: need_blocks,
                        protect_session: facts.session,
                        reset_session: facts.cached_len == 0,
                    })
                }
                StartChainAllocFailure::Reject => Ok(StartChainStep::Reject(format!(
                    "turn {} 起点分配在冷回收后仍失败: {error}",
                    facts.turn
                ))),
            },
        }
    }

    /// **回报起点块表分配结果**：这是实际分配动作（独立 API，不是事务）；
    /// 成功时 store 改块表，失败返回错误由 engine 回报给 `plan_start_chain`。
    pub fn apply_start_chain_alloc(
        &mut self,
        facts: &StartChainFacts,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        self.ensure_for_len(facts.session, facts.turn, facts.target)?;
        Ok(())
    }

    /// **回报起点旧链重置**（零复用分配失败后的实际动作）。
    pub fn apply_start_chain_reset(
        &mut self,
        session: u64,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        self.reset_session_for_rebuild(session)?;
        Ok(())
    }
}

/// **MTP 草稿链预留事实**（engine 只报目标与投机档位事实）。
#[derive(Clone, Copy, Debug)]
pub struct MtpChainFacts {
    /// turn id（日志/归属）。
    pub turn: u64,
    /// 会话 id。
    pub session: u64,
    /// 起点目标 token 数。
    pub target: usize,
    /// 投机深度。
    pub spec_depth: usize,
    /// 是否 Qwen4 MTP 档。
    pub qwen4_mtp: bool,
    /// 是否 ring 映射（ring 档不领页）。
    pub mtp_ring: bool,
}

/// MTP 草稿链分配失败后的下一类动作。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpChainAllocFailure {
    /// 首次失败 ⇒ 冷会话回收后重试。
    Initial,
    /// 冷回收后失败 ⇒ 直接拒绝。
    Cold,
}

/// MTP 草稿链预留执行反馈。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MtpChainFeedback {
    /// 首次进入规划。
    Initial,
    /// 已执行空闲会话草稿链释放。
    ReleasedIdle,
    /// 已执行冷会话回收。
    ColdEvicted,
    /// 分配已成功（store 已收到实际结果）。
    Allocated,
    /// 分配失败（带实际错误文本）。
    AllocFailed {
        /// 失败后 store 要求的动作类型。
        stage: MtpChainAllocFailure,
        /// 实际分配错误。
        error: String,
    },
}

/// MTP 草稿链预留下一步。
#[derive(Clone, Debug)]
pub enum MtpChainStep {
    /// 已预留完成（或本档不需要预留）。
    Ready,
    /// 先释放空闲会话的草稿链（纯动作，engine 调 `apply_mtp_release_idle`）。
    ReleaseIdle {
        /// 目标空闲页数。
        need_pages: usize,
    },
    /// 执行草稿链分配（engine 调 `apply_mtp_chain_alloc` 回报实际结果）。
    Allocate {
        /// 覆盖 token 数。
        cover: usize,
        /// 失败后应回报的类别。
        on_fail: MtpChainAllocFailure,
    },
    /// 池不足 ⇒ 先回收冷会话（会连带归还草稿链），再重试。
    ColdEvict {
        /// 目标空闲槽数。
        want_free: usize,
        /// 当前会话不得回收。
        protect_session: u64,
    },
    /// 腾位后仍不足 ⇒ 响亮拒绝。
    Reject(String),
}

impl Store {
    /// **MTP 草稿链预留（纯计划）**：覆盖量/所需页/下一步动作全部由 store
    /// 只读算出；不释放、不分配、不改账。
    pub fn plan_mtp_chain_reserve(
        &self,
        facts: MtpChainFacts,
        feedback: MtpChainFeedback,
    ) -> std::result::Result<MtpChainStep, owl_iface::contract::ModelError> {
        if !facts.qwen4_mtp || facts.mtp_ring || facts.spec_depth == 0 {
            return Ok(MtpChainStep::Ready);
        }
        let page = self.core.kv_blocks.block_tokens().max(1);
        let cover = facts
            .target
            .saturating_add(facts.spec_depth)
            .saturating_add(page);
        let need_pages = cover.div_ceil(page);
        match feedback {
            MtpChainFeedback::Initial => Ok(MtpChainStep::ReleaseIdle { need_pages }),
            MtpChainFeedback::ReleasedIdle => Ok(MtpChainStep::Allocate {
                cover,
                on_fail: MtpChainAllocFailure::Initial,
            }),
            MtpChainFeedback::ColdEvicted => Ok(MtpChainStep::Allocate {
                cover,
                on_fail: MtpChainAllocFailure::Cold,
            }),
            MtpChainFeedback::Allocated => Ok(MtpChainStep::Ready),
            MtpChainFeedback::AllocFailed { stage, error } => match stage {
                MtpChainAllocFailure::Initial => Ok(MtpChainStep::ColdEvict {
                    want_free: need_pages,
                    protect_session: facts.session,
                }),
                MtpChainAllocFailure::Cold => Ok(MtpChainStep::Reject(format!(
                    "容量不足：草稿链需 {need_pages} 页（cover {cover} tok / 页 {page}）但池腾位后仍不足 —— {error}。缩小 max_context_length，或让客户端复用会话 id（临时会话每 turn 都新建草稿链）"
                ))),
            },
        }
    }

    /// **回报 MTP 空闲链释放动作**：store 从自持 turn 账算 busy 集并执行
    /// 空闲草稿链释放（独立动作，不是事务）。
    pub fn apply_mtp_release_idle(
        &mut self,
        facts: MtpChainFacts,
        need_pages: usize,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        let busy: std::collections::HashSet<u64> = self
            .turn_gate
            .active
            .iter()
            .map(|a| a.session)
            .chain(self.turn_gate.queued.iter().map(|q| q.session))
            .chain(std::iter::once(facts.session))
            .collect();
        if let Err(e) = self.mtp_release_idle(need_pages, &busy) {
            owl_shared::log_warn!("store", "草稿链腾位失败（继续）：{e}");
        }
        Ok(())
    }

    /// **回报 MTP 草稿链分配结果**：成功时 store 改草稿链表，失败返回错误
    /// 由 engine 回报给 `plan_mtp_chain_reserve`。
    pub fn apply_mtp_chain_alloc(
        &mut self,
        session: u64,
        cover: usize,
    ) -> std::result::Result<(), owl_iface::contract::ModelError> {
        self.ensure_mtp_for_len(session, cover)?;
        Ok(())
    }
}
