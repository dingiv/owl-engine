//! **Qwen4-MTP 的两个消费点**（首轮 / 轮末）；入口经 `Drafter::propose` 进来。
//!
//! 本文件只放"轮骨架怎么吃草稿步"的编排；计算体（一步草稿）在 `forward.rs`，
//! 图档在 `graph.rs`。

use owl_iface::contract::{Bytes, DeviceClient, ModelError};
use owl_models::TensorOps;

use super::forward::{qwen4_draft_io, DraftStep, Qwen4DraftIo};
use super::{pad_drafts, BuiltinMtpDrafter, BUILTIN_MTP_CHAIN_SKIP};
use crate::Result;

/// **链步的压缩组门**（W6 落地前的临时替代；首轮链步与轮末链步**共用这一份**）。
///
/// 链行若正好是某个压缩组的末位，`prepare_compress` 会把这一组（含链行的脏 K）
/// 写死 ⇒ `BUILTIN_MTP_CHAIN_SKIP = true` 档必须跳过该步；门关（现役）时照写并记
/// `spec.qwen4mtp.chain.dirty`（可观测的污染率）。
///
/// 为什么要收成一处（2026-12-14 评审）：同一判据原来在两个消费点各写一份
/// （连 `mcnt` 都一行不差），W6 一旦动它就要改两处 —— 典型的"改甲漏乙"面。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ChainGate {
    /// 照写（本行不在压缩组末位）
    Write,
    /// 照写，但这一组会被脏 K 封口（计数用）
    WriteDirty,
    /// 跳过本步（`BUILTIN_MTP_CHAIN_SKIP` 档的组末位）
    Skip,
}

/// **草稿链的设备侧接力**（2026-12-15）：`true` = 链步之间只走 4 B D2D（token 不进
/// host、不等排水），一轮只在**轮末读一次**；`false` = 老路（每步 `graph_step`
/// 一次 D2H 同步 + host 映射）。
///
/// 判据（41:00，d2/d3 同 build，512/128 temp0 随机池）：
/// - `spec.qwen4mtp.read` p50 = **0.637 ms/步**（= 等本步排水），步间完全串行；
/// - d2 一轮两步 ⇒ propose 2.03 ms = 1.28 GPU + 0.75 串行等待；
/// - d3 三步 ⇒ propose 2.87 ms，而 AL 只有 +1.6%（m 直方图 p1 0.69 / p2 0.35 /
///   p3 0.13）⇒ 深度轴本身不赚，但它把每步的等待成本摊到了台面上。
const CHAIN_D2D: bool = true;

fn chain_gate(io: &Qwen4DraftIo, chain_pos: usize) -> ChainGate {
    chain_gate_with(io.qcfg.compress, chain_pos, BUILTIN_MTP_CHAIN_SKIP)
}

/// 纯函数形态（单测锛）：`compress` 来自草稿 QSA 几何、`skip` = 编译期开关。
fn chain_gate_with(compress: usize, chain_pos: usize, skip: bool) -> ChainGate {
    let compress = compress.max(1);
    if !(chain_pos + 1).is_multiple_of(compress) {
        return ChainGate::Write;
    }
    if skip {
        ChainGate::Skip
    } else {
        ChainGate::WriteDirty
    }
}

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// **首轮草稿**（turn 内还没有 verify 产物）：吃 prefill 末 chunk 的
    /// `mtp_h` **末行**（= `h@(pos-1)`），配对 anchor（= `x@pos`）@ 位置 `pos`
    /// ⇒ 写 1 行草稿 KV 并出第一枚草稿（llama.cpp 的 `pending_h` catch-up）。
    pub(crate) async fn builtin_mtp_propose_first(
        &mut self,
        d: &BuiltinMtpDrafter,
        anchor: u32,
        pos: usize,
    ) -> Result<Vec<u32>> {
        let seed = self.ingress.tspec()?.spec_seed_hidden.take();
        let Some(seed) = seed else {
            // 没有 prefill 末 chunk 的 h（例如整段被前缀缓存命中）⇒ 显式降级
            crate::utils::mcnt("spec.qwen4mtp.first.noseed", 1);
            owl_shared::log_warn!(
                "spec-round",
                "Qwen4 MTP 首轮：缺 prefill `mtp_h` 种子 ⇒ 本轮草稿退化 = anchor 重复"
            );
            return Ok(vec![anchor]);
        };
        let out = self.builtin_mtp_first_step(d, &seed, anchor, pos).await;
        // 种子块是 prefill 的根（归我们还）
        let face = self.device.spec_dev_mut().graphs.session.face_mut();
        face.free(&[seed.id]).await?;
        out
    }

    async fn builtin_mtp_first_step(
        &mut self,
        d: &BuiltinMtpDrafter,
        seed: &Bytes,
        anchor: u32,
        pos: usize,
    ) -> Result<Vec<u32>> {
        let (q4, mtp) = d.parts()?;
        if self.device.peer.is_some() && !self.device.is_pipeline() {
            return Err(ModelError::Msg(
                "Qwen4 MTP: 只接单卡（TP 档的草稿分片未施工）".into(),
            ));
        }
        let mut io = qwen4_draft_io(&self.device.spec_dev().pool, d)?.ok_or_else(|| {
            ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮: 草稿池缺席".into(),
            }
        })?;
        io.bt = crate::spec::chain_bt(self, pos + 1)?;
        // 种子的末行 = h@(pos-1)
        let rows = seed.len / io.cols.max(1);
        if rows == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮: 种子块为空".into(),
            });
        }
        let h = TensorOps::of_block(seed.id, io.dtype, vec![rows, io.cols])
            .slice_view((rows - 1) * io.cols, vec![1, io.cols]);
        let env = self.device.spec_rt().draft_env;
        let rope = self.device.spec_dev().boot.rope.clone();
        let tp = self.device.spec_dev().boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
            head_rows: self.device.spec_dev().spec_rt.mtp_head_rows,
            env,
            rope: &rope,
            tp: tp.as_ref(),
        };
        let rows_cols = io.cols;
        let depth = self.device.spec_rt().depth;
        let mut res: Option<Bytes>;
        let graph_ok = self
            .device
            .spec_dev_mut()
            .graphs
            .builtin_mtp_step_mut(1)
            .is_some();
        let mut drafts = if graph_ok {
            // 图档：种子整块 D2D 拷进 `h` 槽（源偏移 = 末行）
            let (tok, r) = self
                .builtin_mtp_graph_step(&io, seed, (rows - 1) * rows_cols * 2, &[anchor], pos)
                .await?;
            res = Some(r);
            tok
        } else {
            let (tok, r) = self.builtin_mtp_steps(&st, &io, &h, &[anchor], pos).await?;
            res = Some(r);
            tok
        };
        // 链步（depth>1）：位置 pos+1, pos+2, …；压缩组门 = 族内唯一判据
        for j in 1..depth {
            let chain_pos = pos + j;
            match chain_gate(&io, chain_pos) {
                ChainGate::Skip => {
                    crate::utils::mcnt("spec.qwen4mtp.chain.skip", 1);
                    break;
                }
                ChainGate::WriteDirty => {
                    // 门关：照写 ⇒ 这一组会带草稿 K 封口（可观测的污染率）
                    crate::utils::mcnt("spec.qwen4mtp.chain.dirty", 1);
                }
                ChainGate::Write => {}
            }
            let tk = *drafts.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮链步: 缺上一步草稿".into(),
            })?;
            let prev = res.take().ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮链步: 缺 h 接力块".into(),
            })?;
            let prev_rows = prev.len / io.cols.max(1);
            let (tok, next) = if graph_ok {
                let (t, r) = self
                    .builtin_mtp_graph_step(
                        &io,
                        &prev,
                        (prev_rows - 1) * io.cols * 2,
                        &[tk],
                        chain_pos,
                    )
                    .await?;
                (t, r)
            } else {
                let hv = TensorOps::of_block(prev.id, io.dtype, vec![prev_rows, io.cols])
                    .slice_view((prev_rows - 1) * io.cols, vec![1, io.cols]);
                let (t, r) = self
                    .builtin_mtp_steps(&st, &io, &hv, &[tk], chain_pos)
                    .await?;
                // eager 的接力根块要还（图档的 res_hc 是图槽）
                let face = self.device.spec_dev_mut().graphs.session.face_mut();
                face.free(&[prev.id]).await?;
                (t, r)
            };
            res = Some(next);
            drafts.extend(tok);
        }
        // 图档的 res_hc 是图输出槽（不 free）；eager 的接力根块要还
        if let Some(r) = res {
            if !graph_ok {
                let face = self.device.spec_dev_mut().graphs.session.face_mut();
                face.free(&[r.id]).await?;
            }
        }
        pad_drafts(&mut drafts, depth)?;
        crate::utils::mcnt("spec.qwen4mtp.first.real", 1);
        Ok(drafts)
    }

    /// **轮末草稿**：extend 步（T = m+1）+（depth>1 的链步）。
    ///
    /// 输入 `toks` = `[d1..dm, bonus]`（本轮接受块 + bonus，长度 = m+1），
    /// 种子 `h` 取 verify 图输出槽 `mtp_h` 的**行 0..m**（= 已接受前缀的位置）。
    pub(crate) async fn builtin_mtp_propose_round(
        &mut self,
        d: &BuiltinMtpDrafter,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
        short: bool,
    ) -> Result<Vec<u32>> {
        if depth == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP: depth = 0".into(),
            });
        }
        // depth=2 起有链步。**链步的 rollback 用"不跨压缩组"避掉**（见下方门）：
        // 链步只写 1 行到"未来位置"，那一行的 KV 会被下一轮 extend 的首行覆写；
        // 唯一不可逆的副作用是**压缩组**（`prepare_compress` 完成组即写死）——
        // 链行恰好是某组末位时这一组会拿脏数据 ⇒ 这种轮**跳过链步**（少一枚草稿，
        // 但每轮的 KV/压缩面逐位干净，不需要快照回滚）。
        if depth > crate::mem::BUILTIN_MTP_MAX_DEPTH {
            return Err(ModelError::Msg(format!(
                "Qwen4 MTP: depth={depth} 超过上限 {}（一条压缩组 = 4 步链；                 深度空间见 `state::BUILTIN_MTP_MAX_DEPTH`）",
                crate::mem::BUILTIN_MTP_MAX_DEPTH
            )));
        }
        if toks.len() != m + 1 {
            return Err(ModelError::EngineInvariant {
                what: format!("Qwen4 MTP: toks {} ≠ m+1 {}", toks.len(), m + 1),
            });
        }
        let (q4, mtp) = d.parts()?;
        if self.device.peer.is_some() && !self.device.is_pipeline() {
            return Err(ModelError::Msg(
                "Qwen4 MTP: 只接单卡（TP 档的草稿分片未施工）".into(),
            ));
        }
        let ts_io = std::time::Instant::now();
        let mut io = qwen4_draft_io(&self.device.spec_dev().pool, d)?.ok_or_else(|| {
            ModelError::EngineInvariant {
                what: "Qwen4 MTP: 草稿池缺席（spec.draft 不是 mtp？）".into(),
            }
        })?;
        // 种子 h：verify 图输出槽（图态才有；eager 降级档 = 明确拒绝，不猜）
        // **投机面（M5-b）**：`mtp_h` 出口在**末段**的 verify 图上（首段图只有
        // `h{i}` + `r{i}`）⇒ 必须走 `spec_dev()`。
        let hb = self
            .device
            .spec_dev()
            .graphs
            .verify_slot(depth, 0)
            .and_then(|g| g.output_block("mtp_h"))
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "Qwen4 MTP: verify 图(depth={depth}) 没有 mtp_h 输出槽\
                     （图未捕获 / 非 Qwen4 MTP 档？）"
                ),
            })?;
        // 位置账：extend 行 = (pos+1)..=(pos+m+1)；链步从 pos+m+2 起
        let base = pos + 1;
        let fp = base + m;
        let last_pos = fp + depth.saturating_sub(1);
        io.bt = crate::spec::chain_bt(self, last_pos + 1)?;
        crate::utils::mrec("spec.qwen4mtp.io", ts_io.elapsed());
        let h_view = TensorOps::of_block(hb.id, io.dtype, vec![m + 1, io.cols]);
        let env = self.device.spec_rt().draft_env;
        let rope = self.device.spec_dev().boot.rope.clone();
        let tp = self.device.spec_dev().boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
            head_rows: self.device.spec_dev().spec_rt.mtp_head_rows,
            env,
            rope: &rope,
            tp: tp.as_ref(),
        };
        // ① extend：m+1 行（**图档优先**；depth=1 ⇒ res_hc 不需要）
        //
        // **相分探针（M5-c）**：propose 的两段（extend / 链步）各自是"发射 + 一次
        // D2H"，而 `spec.propose` 是它们的和 —— 只有分开计才知道是一段慢还是链步多。
        let t_ext = std::time::Instant::now();
        let graph_ok = self
            .device
            .spec_dev_mut()
            .graphs
            .builtin_mtp_step_mut(m + 1)
            .is_some();
        // ⚠️ 图档的 `res_hc` 是**图输出槽**（持久块）：链步直接拿它的末行做 h
        // （D2D），不做任何 host 往返；eager 路则用刚 eval 出来的根块（要 free）。
        let mut graph_res: Option<Bytes> = None;
        // **设备侧接力档**：extend 只发射不收割（草稿在轮末统一读）
        // **面归属**（M5-b 遗漏，2026-12-16 修）：草稿图/接力缓冲在**末段**
        // （`spec_dev()`）。写 `dev` 的后果实测 = PP 档接力档**静默失效** ⇒ 退回
        // 「每步一次 D2H」：`spec.qwen4mtp.read` 3 次/轮 × 0.8 ms = 2.4 ms，
        // 而接力档只该有**轮末一次**。
        let d2d = graph_ok
            && CHAIN_D2D
            && self
                .device
                .spec_dev_mut()
                .graphs
                .builtin_mtp_step_mut(1)
                .is_some()
            && self.device.spec_dev().graphs.qwen4_draft_out().is_some();
        let (mut drafts, mut carry) = if d2d {
            self.builtin_mtp_graph_launch(&io, &hb, 0, toks, base).await?;
            graph_res = Some(self.builtin_mtp_res_block(m + 1)?);
            (Vec::new(), None)
        } else if graph_ok {
            let (tok, res) = self.builtin_mtp_graph_step(&io, &hb, 0, toks, base).await?;
            graph_res = Some(res);
            (tok, None)
        } else {
            let (d, c) = self.builtin_mtp_steps(&st, &io, &h_view, toks, base).await?;
            (d, Some(c))
        };
        if d2d {
            // extend 的草稿接力出去：→ t=1 的 `tok_ext`（第一步的输入）+ 接力缓冲第 0 格。
            // 若 t=1 图缺席/缓冲缺席，`d2d` 已在上面被降级。
            self.builtin_mtp_chain_hop(m + 1, 1, 0).await?;
        }
        crate::utils::mrec("spec.qwen4mtp.extend", t_ext.elapsed());
        // ② 链步：各 1 行，吃上一步 res_hc 的末行。
        let t_chain = std::time::Instant::now();
        // `short`（A3）⇒ 链步归零：下一轮的草稿由 suffix 整块接（见 `mod.rs` 的
        // `PROPOSE_SHORT`；预测错只丢一轮 AL，正确性不变）。
        let chain_steps = if short { 0 } else { depth.saturating_sub(1) };
        let mut done = 0usize; // 真正跑过的链步（压缩组门会 break）
        for step in 1..=chain_steps {
            done = step;
            // eager 路的接力根块（图档路 = `graph_res`，是图槽）
            let h = match (carry.as_ref(), graph_res.as_ref()) {
                (Some(c), _) => {
                    let rows = c.len / io.cols.max(1);
                    TensorOps::of_block(c.id, io.dtype, vec![rows, io.cols])
                        .slice_view((rows - 1) * io.cols, vec![1, io.cols])
                }
                (None, Some(g)) => {
                    let rows = g.len / io.cols.max(1);
                    TensorOps::of_block(g.id, io.dtype, vec![rows, io.cols])
                        .slice_view((rows - 1) * io.cols, vec![1, io.cols])
                }
                (None, None) => {
                    return Err(ModelError::EngineInvariant {
                        what: "Qwen4 MTP: 链步缺 h 接力块".into(),
                    })
                }
            };
            // 接力档的 token 不在 host（上一步的 `tok` 已被 hop 拷进 tok_ext 槽）
            let tk = if d2d {
                0
            } else {
                *drafts.last().ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 MTP: 链步缺上一步草稿".into(),
                })?
            };
            let chain_pos = fp + step;
            // **压缩组门**（W6 的替代；判据见 `chain_gate`，与首轮链步同源）
            match chain_gate(&io, chain_pos) {
                ChainGate::Skip => {
                    crate::utils::mcnt("spec.qwen4mtp.chain.skip", 1);
                    break;
                }
                ChainGate::WriteDirty => {
                    crate::utils::mcnt("spec.qwen4mtp.chain.dirty", 1);
                }
                ChainGate::Write => {}
            }
            let Some(gres) = graph_res.as_ref() else {
                // 图档缺席（eager 路）：照旧吃 eval 出来的根块
                let (tok, next) = self.builtin_mtp_steps(&st, &io, &h, &[tk], chain_pos).await?;
                if let Some(old) = carry.take() {
                    let face = self.device.spec_dev_mut().graphs.session.face_mut();
                    face.free(&[old.id]).await?;
                }
                carry = Some(next);
                drafts.extend(tok);
                continue;
            };
            if self
                .device
                .spec_dev_mut()
                .graphs
                .builtin_mtp_step_mut(1)
                .is_none()
            {
                return Err(ModelError::EngineInvariant {
                    what: "Qwen4 MTP: 链步需要 t=1 图（缺）".into(),
                });
            }
            // 上一步 res_hc 的**末行**（D2D 进 t=1 图的 h 槽）
            let prev_rows = gres.len / io.cols.max(1);
            let off = (prev_rows - 1) * io.cols * 2;
            let prev = gres.clone();
            if d2d {
                // 只发射（tok_ext 由上一跳的 hop 写好）→ 立刻把本步 tok 接力出去
                self.builtin_mtp_graph_launch_t(&io, &prev, off, 1, None, chain_pos)
                    .await?;
                self.builtin_mtp_chain_hop(1, 1, step).await?;
                graph_res = Some(self.builtin_mtp_res_block(1)?);
                continue;
            }
            let (tok, next) = self
                .builtin_mtp_graph_step(&io, &prev, off, &[tk], chain_pos)
                .await?;
            graph_res = Some(next);
            drafts.extend(tok);
        }
        crate::utils::mrec("spec.qwen4mtp.chain", t_chain.elapsed());
        // **接力档的轮末收割**：一次 D2H 拿回本轮全部草稿（F32 承载的 token id）。
        if d2d && !drafts.is_empty() {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 接力档: 草稿应在轮末统一读（中途不该有人 extend）".into(),
            });
        }
        if d2d {
            let n = 1 + if short { 0 } else { done.min(chain_steps) };
            drafts = self.builtin_mtp_read_drafts(n).await?;
            // 接力档不走 `graph_read`，把"待收割"标记清干净（历史路径靠它判状态）
            self.device.spec_dev_mut().spec_rt.builtin_mtp_pending = 0;
        }
        // eager 路的接力根块没人消费（图档的 `res_hc` 是图槽，不 free）
        if let Some(old) = carry {
            let face = self.device.spec_dev_mut().graphs.session.face_mut();
            face.free(&[old.id]).await?;
        }
        pad_drafts(&mut drafts, depth)?;
        crate::utils::mcnt("spec.qwen4mtp.rounds", 1);
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::{chain_gate_with, ChainGate};

    /// 压缩组门：组末位才触发（`(pos+1) % compress == 0`）。
    #[test]
    fn chain_gate_marks_group_tail_only() {
        // compress = 4 ⇒ 位置 3、7、11 是组末位
        for pos in 0..12usize {
            let want_tail = (pos + 1) % 4 == 0;
            assert_eq!(
                chain_gate_with(4, pos, false) == ChainGate::WriteDirty,
                want_tail,
                "pos={pos}"
            );
        }
    }

    /// 门开 = 组末位跳过；门关（现役）= 照写但记脏。
    #[test]
    fn chain_gate_skip_vs_dirty() {
        assert_eq!(chain_gate_with(4, 3, true), ChainGate::Skip);
        assert_eq!(chain_gate_with(4, 3, false), ChainGate::WriteDirty);
        // 非组末位两档一致（跳过只发生在组末位）
        assert_eq!(chain_gate_with(4, 4, true), ChainGate::Write);
        assert_eq!(chain_gate_with(4, 4, false), ChainGate::Write);
    }

    /// compress = 0 = 几何失守：按 1 处理（绝不做 `% 0`）。
    #[test]
    fn chain_gate_tolerates_zero_compress() {
        assert_eq!(chain_gate_with(0, 0, false), ChainGate::WriteDirty);
        assert_eq!(chain_gate_with(0, 0, true), ChainGate::Skip);
    }
}
