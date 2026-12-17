//! **族②：27B 的 nextn 头（`MtpPredictor`）的草稿面**。
//!
//! 从 `exec/draft/round.rs` 整族搬入（M2，2026-12-14 分道）。本目录只放这一族：
//!
//! ```text
//! mod.rs      ← 族句柄（`MtpPredictor` 本身）+ `Drafter` 实现（本文件）
//! propose.rs  ← 三个入口：首轮 eager / 轮末 eager / 轮末图桶
//! chain.rs    ← 链页表（`mtp_blocks`+ring）；Qwen4 内建 MTP 也用它（同一条池）
//! prefill.rs  ← prefill 期的链 extend（把提示词灌进草稿 KV）
//! ```
//!
//! 结构（与 Qwen4 内建 MTP 的差别）：
//!
//! ```text
//! 27B MTP : (h, emb) → fc(concat) → 1 层 Transformer → lm_head
//! ```
//!
//! 三条入口的事实差别（`propose()` 内按 `has_propose(depth)` 选）：
//!
//! | 入口 | 消费点 | 产出 |
//! |---|---|---|
//! | `propose_first`（eager） | 首轮 `acquire_drafts` | host 草稿表（喂 `spec_drafts_host`） |
//! | `propose_round`（eager） | 轮末 ⑦（图桶缺席） | 设备块 + 当场 D2H |
//! | `propose_graph_step`（图桶 m） | 轮末 ⑦（图桶在场） | host 草稿表 |
//!
//! ⚠️ 图桶（`graphs.propose`）**只有本族会捕获**（`plan_propose_family` 以
//! `mtp_arc()` 为门）⇒ `has_propose(depth)` 就是"本族图态"的判据，不跨族。
//!
//! 回滚/压缩组：本族**没有**帧内回滚账（链步写未来位置靠下一轮 extend 覆写），
//! `on_accept` 是空实现。

use owl_iface::contract::DeviceClient;
use owl_models::layers::qwen35::mtp::MtpPredictor;

use crate::spec::{AcceptOut, DraftOut, DraftPhase, DraftPlan, Drafter, RoundSpec};
use crate::engine::Engine;
use crate::spec::SpecMode;
use crate::Result;

mod chain;
mod prefill;
mod propose;
mod ring;
mod window;

impl Drafter for MtpPredictor {
    fn family(&self) -> SpecMode {
        SpecMode::Mtp
    }

    /// 计划 = 纯换算（与 Qwen4-MTP 同形：首轮 1 行草稿步、轮末 = 块宽 `m+1`）。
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

    async fn propose<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        let tokens = match plan.phase {
            DraftPhase::First => {
                eng.propose_first(self, plan.anchor, plan.pos, plan.depth)
                    .await?
            }
            DraftPhase::Round => {
                let m = plan.block_m()?;
                if eng.device.dev.graphs.has_propose(plan.depth) {
                    // 图桶：装填输入槽 → 一次回放 → 读 drafts 输出槽（族内全包）
                    eng.propose_graph_step(m, &plan.block, plan.pos, plan.depth)
                        .await?
                } else {
                    // eager：块 + 当场 D2H（块即焚；与搬家前调用点同序）
                    let hidden = spec.hidden.ok_or_else(|| {
                        owl_iface::contract::ModelError::EngineInvariant {
                            what: "27B MTP 轮末: 缺 verify hidden 块（eager 路要吃行 0..m）".into(),
                        }
                    })?;
                    let nd = eng
                        .propose_round(self, hidden, m, &plan.block, plan.pos, plan.depth)
                        .await?;
                    let mut buf = vec![0u8; 4 * plan.depth];
                    {
                        let face = eng.device.dev.graphs.session.face_mut();
                        face.dtoh(&nd, &mut buf).await?;
                        face.free(&[nd.id]).await?;
                    }
                    buf.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                        .collect()
                }
            }
        };
        Ok(DraftOut { tokens })
    }

    /// **没有族内收尾**：链步把 KV 写到"未来位置"，下一轮 extend 的首行覆写它
    /// （`depth≥2` 的部分接受回滚是 W6 的另一刀）。
    async fn on_accept<D: DeviceClient>(
        &self,
        _eng: &mut Engine<D>,
        _acc: &AcceptOut,
    ) -> Result<()> {
        Ok(())
    }
}

pub(crate) use chain::{chain_bt, table_for_session};
pub(crate) use prefill::{needs_extend, present};

pub(crate) use ring::*;
pub(crate) use window::*;
