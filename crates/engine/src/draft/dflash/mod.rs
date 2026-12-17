//! **族①：DFlash2 独立草稿塔**（W4A16 噪声块 + 码本选择器 + 环窗口 + taps）。
//!
//! M3（2026-12-14）从 `exec/draft{,.rs}` 整族搬入：
//!
//! ```text
//! mod.rs      ← 族类型出口 + `Drafter` 实现（本文件）
//! encode.rs   ← tap 根块延迟队列 + prefill 的草稿 KV 编码 + `PendingPropose`
//! propose.rs  ← eager propose / 单图 round（发射-收割）/ lookup / 切档编码
//! round.rs    ← 切档 propose 的收割面（`dflash_select_merged`）+ 走格自检
//! ```
//!
//! 与链式自回归族（逐 token 草）的**结构差别**（别抄错）：
//! * 草稿不是自回归链，而是**一次性噪声块**：一轮 encode 出 `W` 行 KV，
//!   再对 7 个位置各出一组候选，最后由**码本选择器**（`dflash_select` 图）走格；
//! * 图是**每 ring 一张**（`graphs.dflash(ring)`），taps 由 verify 的输出槽在
//!   轮首拷进 propose 的输入槽（`stage_propose_taps`）；
//! * 两段式：`*_launch` 只发图，`*_harvest` 在 fold/emit 的 host 段之后收。

use owl_iface::contract::DeviceClient;
use owl_models::layers::dflash2::DFlash2Draft;

use crate::draft::{AcceptOut, DraftOut, DraftPhase, DraftPlan, Drafter, RoundSpec};
use crate::running::Engine;
use crate::spec_runtime::SpecMode;
use crate::Result;

pub(crate) mod encode;
pub(crate) mod propose;
pub(crate) mod round;

pub(crate) use encode::PendingPropose;

impl Drafter for DFlash2Draft {
    fn family(&self) -> SpecMode {
        SpecMode::DFlash2
    }

    /// 计划：草稿块恒产 `self.depth()` 行（调用方按本轮 depth 截断）；
    /// 相位只区分"有没有本轮 verify 块"（首轮 vs 轮末）。
    fn plan(&self, spec: &RoundSpec<'_>) -> Result<DraftPlan> {
        if spec.block.is_empty() {
            return Ok(DraftPlan {
                phase: DraftPhase::First,
                depth: spec.depth,
                rows: 1,
                anchor: spec.token,
                pos: spec.pos,
                block: Vec::new(),
            });
        }
        Ok(DraftPlan {
            phase: DraftPhase::Round,
            depth: spec.depth,
            rows: spec.block.len(),
            anchor: spec.token,
            pos: spec.pos,
            block: spec.block.to_vec(),
        })
    }

    /// **两段式的发射半**（图态）：先把 tap 拷进 propose 输入槽、发图，返回现场。
    ///
    /// 首轮（没有 verify 块）不发射图（`acquire_drafts` 走 eager 的 `propose`）；
    /// 图缺席（捕获降级）返回 `None` ⇒ ⑦ 里走一段式的 eager `propose`。
    async fn launch<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<Option<crate::draft::DraftPending>> {
        if plan.phase != DraftPhase::Round {
            return Ok(None);
        }
        // 图态判据 = 本 turn 的 ring 图在不在（族自己的事实，骨架不再持 `dflash_graph_ok`）
        let gdn_slot = eng.ingress.active_turn()?.gdn_slot;
        if eng.device.dev.graphs.dflash_for(gdn_slot).is_none() {
            return Ok(None);
        }
        // 合批轮：taps/行组由批路径预先 stage（`stage_batch_all`），这里不再搬
        if !spec.batch {
            eng.stage_propose_taps(gdn_slot, plan.depth).await?;
        }
        let m = plan.block_m()?;
        let p = eng
            .dflash_propose_launch(m, plan.pos, spec.draft_pos, plan.anchor)
            .await?;
        Ok(Some(crate::draft::DraftPending::new(p)))
    }

    /// **两段式的收割半**：suffix 强命中时跳过 `sel` 的 D2H（省一次同步），
    /// 否则读 propose 图的 `sel`。
    async fn harvest<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        pending: crate::draft::DraftPending,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        let p: PendingPropose = pending.downcast()?;
        let lookup = eng.lookup_for_tail(spec.block)?;
        // **suffix 接管**（二选一档）：命中就整块铺满本 depth 位草稿，**不读 `sel`**；
        // propose 图照常跑完（草稿 KV 链由它的 enc 段物化），下一轮
        // `stage_propose_taps` 覆写输入槽前按 `propose_unharvested` 标记先同步。
        if let Some(d) = eng.suffix_takeover_drafts(lookup.as_ref(), plan.depth) {
            eng.device.dev.spec_rt.mark_propose_unharvested();
            crate::exec::mcnt("spec.lookup.takeover", 1);
            crate::exec::mcnt("spec.lookup.takeover_acc", plan.block_m()? as u64);
            if let Some(l) = lookup.as_ref() {
                crate::exec::mcnt("spec.lookup.takeover_match", l.match_len as u64);
            }
            return Ok(DraftOut { tokens: d });
        }
        let d = eng.dflash_propose_harvest(p, lookup.as_ref()).await?;
        Ok(DraftOut { tokens: d })
    }

    /// **一段式**：首轮（吃 prompt 尾巴）与"图缺席"的轮末（encode + 噪声块 propose）。
    async fn propose<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        let lookup = eng.lookup_for_tail(spec.block)?;
        let tokens = match plan.phase {
            DraftPhase::First => {
                // 首轮：历史 = prompt；锚 = 当步 token；恒产 7 枚 → 截到本轮 depth
                let mut d = eng
                    .dflash_propose(plan.anchor, plan.pos, spec.draft_pos, lookup.as_ref())
                    .await?;
                d.truncate(plan.depth);
                d
            }
            DraftPhase::Round => {
                let m = plan.block_m()?;
                let gdn_slot = eng.ingress.active_turn()?.gdn_slot;
                if eng.device.dev.graphs.dflash_for(gdn_slot).is_some() {
                    // 图态但没走两段式（例如 tail 轮）：一段式 = 发射 + 立刻收割
                    eng.dflash_graph_round(
                        m,
                        plan.pos,
                        spec.draft_pos,
                        plan.anchor,
                        lookup.as_ref(),
                    )
                    .await?
                } else {
                    // eager：先把本轮 verify 的 taps 编进草稿 KV，再对 bonus 位出草稿
                    let taps = round::taps_of_verify(eng, plan.depth)?;
                    eng.dflash_encode(self, &taps, m, spec.draft_pos).await?;
                    let fp = plan.pos + m + 1;
                    let draft_fp = spec.draft_pos + m + 1;
                    let d = eng
                        .dflash_propose(plan.anchor, fp, draft_fp, lookup.as_ref())
                        .await?;
                    if (eng.boot.probes.dflash_probe || eng.boot.probes.draft_trace)
                        && eng.device.dev.spec_rt.rounds() < 3
                    {
                        let toks_txt = eng.boot.tok.decode(&d);
                        owl_shared::log_debug!(
                            "dflash-probe",
                            "pos={fp} bonus={} drafts={d:?} txt={toks_txt:?}",
                            plan.anchor
                        );
                    }
                    d
                }
            }
        };
        Ok(DraftOut { tokens })
    }

    /// **没有族内收尾**：环窗口滚动在 encode/图侧完成（M4 的 `DraftPlan` 收口后
    /// 才可能需要"接受后滚环"这一步）。
    async fn on_accept<D: DeviceClient>(
        &self,
        _eng: &mut Engine<D>,
        _acc: &AcceptOut,
    ) -> Result<()> {
        Ok(())
    }
}
