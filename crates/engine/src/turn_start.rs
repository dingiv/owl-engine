//! **turn 起点块链 / MTP 草稿链规划**（Phase 1.4：自 Store `policy/start_chain.rs` 迁回 engine）。
//!
//! 这里只做运行态规划：保护面/容量事实由 Store 公开查询给出；物理腾位/分配
//! 仍由 engine 执行后回报，Store 只在收到实际结果时改资产账。

use owl_iface::contract::{DeviceClient, ModelError};
use owl_store::{ChainHash, SnapKey};
use owl_store::protocol::{Protected};

use crate::engine::Engine;

type Result<T> = std::result::Result<T, ModelError>;

#[derive(Clone, Debug)]
pub(crate) struct StartChainFacts {
    pub(crate) turn: u64,
    pub(crate) session: u64,
    pub(crate) target: usize,
    pub(crate) restore_key: Option<SnapKey>,
    pub(crate) pending_chains: Vec<ChainHash>,
    pub(crate) cached_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartChainAllocFailure {
    RetryEvict,
    ColdEvict,
    Reject,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StartChainFeedback {
    Initial,
    EvictedFirst,
    EvictedRetry,
    ColdEvicted,
    Allocated,
    AllocFailed { next: StartChainAllocFailure, error: String },
}

#[derive(Clone, Debug)]
pub(crate) enum StartChainStep {
    Ready { reserve_mtp: bool },
    EvictGrow { need: usize, protect: Protected, next: StartChainFeedback },
    Allocate { on_fail: StartChainAllocFailure },
    ColdEvict { want_free: usize, protect_session: u64, reset_session: bool },
    Reject(String),
}

fn start_chain_protect<D: DeviceClient>(
    engine: &Engine<D>,
    facts: &StartChainFacts,
) -> Result<Protected> {
    let snaps: Vec<SnapKey> = facts.restore_key.into_iter().collect();
    let active = engine.ingress.active_asset_facts();
    let queued = engine.ingress.queued_asset_facts();
    Ok(engine
        .store
        .protect_busy(&facts.pending_chains, &snaps, &active, &queued)?)
}

impl<D: DeviceClient> Engine<D> {
    pub(crate) fn plan_start_chain(
        &self,
        facts: &StartChainFacts,
        feedback: StartChainFeedback,
    ) -> Result<StartChainStep> {
        let page = self.device.page1().max(1);
        let view = self.store.session_view(facts.session).map_err(ModelError::from)?;
        let table_len = view.block_table.len();
        let hashes_len = view.block_hashes.len();
        let target_pages = facts.target.div_ceil(page);
        let delta = target_pages.saturating_sub(table_len);
        let restore_need = facts.pending_chains.len();
        let free_need = delta.saturating_add(restore_need);
        let free = self.store.store_facts()?.slots_free;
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
                this.store.store_facts().map(|f| f.slots_free).unwrap_or(0)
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
                Ok(StartChainStep::Allocate { on_fail: StartChainAllocFailure::RetryEvict })
            }
            StartChainFeedback::EvictedFirst => {
                let free = self.store.store_facts()?.slots_free;
                if free < free_need {
                    return Ok(StartChainStep::Reject(format!(
                        "turn {} 起点容量不足：需 {free_need} 空闲槽（新增长 {delta} + 待回灌 {restore_need}），腾位后仅 {free}（并发在飞占满；请缩小上下文或等候前序 turn）",
                        facts.turn
                    )));
                }
                Ok(StartChainStep::Allocate { on_fail: StartChainAllocFailure::RetryEvict })
            }
            StartChainFeedback::EvictedRetry => Ok(StartChainStep::Allocate {
                on_fail: StartChainAllocFailure::ColdEvict,
            }),
            StartChainFeedback::ColdEvicted => Ok(StartChainStep::Allocate {
                on_fail: StartChainAllocFailure::Reject,
            }),
            StartChainFeedback::Allocated => {
                let free = self.store.store_facts()?.slots_free;
                if free >= restore_need {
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
                    let total = self.store.store_facts()?.slots_total;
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

    pub(crate) fn apply_start_chain_alloc(&mut self, facts: &StartChainFacts) -> Result<()> {
        self.store
            .ensure_for_len(facts.session, facts.turn, facts.target)?;
        Ok(())
    }

    pub(crate) fn apply_start_chain_reset(&mut self, session: u64) -> Result<()> {
        self.store.reset_session_for_rebuild(session)?;
        self.session_runtime.bump_position_epoch(session);
        self.session_runtime.clear_local_chain(session);
        self.session_runtime.set_max_pos(session, 0);
        self.session_runtime.set_prompt_boundary(session, 0);
        self.session_runtime.clear_tokens(session);
        self.session_runtime.clear_positions(session);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MtpChainFacts {
    pub(crate) session: u64,
    pub(crate) target: usize,
    pub(crate) spec_depth: usize,
    pub(crate) builtin_mtp: bool,
    pub(crate) mtp_ring: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MtpChainAllocFailure {
    Initial,
    Cold,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum MtpChainFeedback {
    Initial,
    ReleasedIdle,
    ColdEvicted,
    Allocated,
    AllocFailed { stage: MtpChainAllocFailure, error: String },
}

#[derive(Clone, Debug)]
pub(crate) enum MtpChainStep {
    Ready,
    ReleaseIdle { need_pages: usize },
    Allocate { cover: usize, on_fail: MtpChainAllocFailure },
    ColdEvict { want_free: usize, protect_session: u64 },
    Reject(String),
}

impl<D: DeviceClient> Engine<D> {
    pub(crate) fn plan_mtp_chain_reserve(
        &self,
        facts: MtpChainFacts,
        feedback: MtpChainFeedback,
    ) -> Result<MtpChainStep> {
        if !facts.builtin_mtp || facts.mtp_ring || facts.spec_depth == 0 {
            return Ok(MtpChainStep::Ready);
        }
        let page = self.device.page1().max(1);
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

    pub(crate) fn apply_mtp_release_idle(
        &mut self,
        facts: MtpChainFacts,
        need_pages: usize,
    ) -> Result<()> {
        let mut busy = self.ingress.busy_session_ids();
        busy.insert(facts.session);
        match self.store.mtp_release_idle(need_pages, &busy) {
            Ok((_freed, victims)) => {
                for sid in victims {
                    self.session_runtime.clear_mtp_inherited(sid);
                }
                Ok(())
            }
            Err(e) => {
                owl_shared::log_warn!("store", "草稿链腾位失败（继续）：{e}");
                Ok(())
            }
        }
    }

    pub(crate) fn apply_mtp_chain_alloc(
        &mut self,
        session: u64,
        cover: usize,
    ) -> Result<()> {
        self.store.ensure_mtp_for_len(session, cover)?;
        Ok(())
    }
}
