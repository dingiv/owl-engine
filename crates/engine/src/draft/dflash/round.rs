//! **DFlash2 的选择面**：`dflash_select_merged`（切档 propose 的收割）+ 走格自检。
//!
//! M3（2026-12-14）从 `exec/draft/round.rs` 搬入；共享的 `verify_forward` 留在
//! `exec/spec/verify.rs`（两族共用的 eager verify，不属任何族）。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};

use crate::spec_runtime::DraftHead as _;

use crate::exec::lookup::LookupProposal;
use crate::exec::{mcnt, mrec};
use crate::Result;

/// **本轮 verify 的 taps**（DFlash 的 propose 输入；每 tap 一个输出槽）。
///
/// 图态由轮骨架在轮首 `stage_propose_taps` 拷进 propose 图；**eager 路**在这里
/// 现取（搬家前是调用点内联的同一段，错误文案逐字保留）。
pub(crate) fn taps_of_verify<D: DeviceClient>(
    eng: &crate::running::Engine<D>,
    depth: usize,
) -> Result<Vec<Bytes>> {
    (0..eng.device.dev.spec_rt.tap_count())
        .map(|i| {
            eng.device
                .dev
                .graphs
                .verify_slot(depth, 0)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("dflash 模式要求 verify 图(taps 输出; depth={depth})"),
                })?
                .output_block(&format!("tap{i}"))
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("tap{i} 输出槽缺席(草稿档位不一致)"),
                })
        })
        .collect()
}

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **切档 propose 的收割面**（P1.1 × P2.1,2026-10-19；刀3 2026-10-26 下沉）
    ///
    /// 图（每 rank，半表）已出两槽：`topk`（`[7,16]` 值区 ‖ 索引区）与
    /// `sel_proj`（`[7,rank]`）。收割 = ① 两半候选合并成全表 top-16；
    /// ② **rank0** 跑 selector（全表域；码本全量）→ drafts。
    ///
    /// 为什么正确:全局 top-16 ⊆ 两半各自 top-16 的并集（截断性质）。
    /// 为什么 rank0:读数面单点；peer 的图输出照旧丢弃。
    ///
    /// **刀3**:①②整体下沉到 `dflash_select` 图（两半合并核 + selector），
    /// 本 rank 的 `topk`/`sel_proj` 直接吃 propose 图的输出块（零回读）。
    /// 唯一必须主机参与的只剩 peer 候选:两 rank 的图**并发发射**，谁都不能
    /// 读对方本轮产物 ⇒ 一次 dtoh 既取数据也当同步点。
    /// 图缺席（未切档/捕获降级/单卡）⇒ 回落原 host 合并 + eager select。
    pub(crate) async fn dflash_select_merged(
        &mut self,
        bonus: u32,
        sampler_on: bool,
        q_cfg: crate::sampler::SamplerCfg,
        q_seed: u64,
        base_pos: usize,
        lookup: Option<&LookupProposal>,
    ) -> Result<Vec<u32>> {
        use owl_models::layers::dflash2::TOP_K;
        let rows = self.device.dev.spec_rt.depth();
        // **走格策略**（`[probes] dflash_walk`;AL 消融量具）：conditional = 设备核原律
        // （零回归）；其余两臂 = 收割面 host 用同一张分数表重走格，需要图的
        // `mcand` 槽（合并后的 值‖id 两半）。
        let walk = self.device.dev.spec_rt.walk();
        let k = TOP_K;
        let half = self.device.dev.boot.model.logits_vocab();
        // 收割图也按草稿 ring 分族（propose 图的输出块/草稿池叶都绑 ring）。
        let ring = self.ingress.active_turn()?.gdn_slot;
        let t_r1 = std::time::Instant::now();
        // ① peer 同槽（候选；半表域）。这一次 dtoh = **peer 图完成同步点**
        //    （本 rank 的图不必单独等:收割图与它同流,回放天然有序）
        let peer = {
            let p = self
                .device
                .peer
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "切档 propose 缺 peer".into(),
                })?;
            let pg1 = p
                .graphs
                .dflash_mut(ring)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("peer dflash_graph 缺席(ring={ring})"),
                })?;
            let t = pg1.read_output_f32("topk").await?;
            if t.len() != 2 * rows * k {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "peer 切档 propose topk 槽尺寸不符:{} ≠ {}",
                        t.len(),
                        2 * rows * k
                    ),
                });
            }
            t
        };
        mrec("spec.propose.sel.read1", t_r1.elapsed());
        // **草稿 logits 的有限性判据**（2026-11-27）：此前 NaN 只会在 host 走格
        // （sampling 档的 `DraftQ`）或显式自检里以"selector 输出坏"报出，而且
        // **设备 argmax 会静默吞掉 NaN**（比较恒假 ⇒ 落 cand[0]）产出垃圾草稿。
        // 这里在最早的、带 ring/pos 语境的位置判：draft 侧的 topk 值/候选若
        // 非有限，真因在上游 draft 前向（tap/KV），不是 selector。
        let peer_bad = peer.iter().filter(|v| !v.is_finite()).count();
        if peer_bad > 0 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "draft 收割输入非有限: ring={ring} rows={rows} 非有限 {peer_bad}/{} 个                      ⇒ 草稿前向/tap 坏（不是 selector）；pos≈{}",
                    peer.len(),
                    self.ingress.active_fed().unwrap_or(0)
                ),
            });
        }

        // ② **图内收割**（刀3）:合并核 + selector 全在设备侧
        if self.device.dev.graphs.dflash_select_for(ring).is_some() {
            let anchor = [bonus as f32];
            let t_step = std::time::Instant::now();
            {
                let pg = self
                    .device
                    .dev
                    .graphs
                    .dflash_select_mut(ring)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: format!("select 图并发态自毁(ring={ring})"),
                    })?;
                pg.step(&[("peercand", &peer), ("anchor", &anchor)]).await?;
            }
            mrec("spec.propose.sel.step", t_step.elapsed());
            let t_read = std::time::Instant::now();
            let pg = self
                .device
                .dev
                .graphs
                .dflash_select_mut(ring)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("select 图并发态自毁(ring={ring})"),
                })?;
            let sel = pg.read_output_f32("sel").await?;
            mrec("spec.propose.sel.read", t_read.elapsed());
            if sel.len() < rows {
                return Err(ModelError::EngineInvariant {
                    what: format!("select 图输出槽长 {} < rows {rows}", sel.len()),
                });
            }
            owl_shared::log_debug!(
                "dflash-probe",
                "切档 propose 收割(图):两半 {} + {} → 全表 {rows} 行 top-{k}",
                half,
                half
            );
            let dev_drafts: Vec<u32> = sel[..rows].iter().map(|&v| v as u32).collect();
            // **走格消融臂**（`dflash_walk != conditional`）本来就多读一次边际表
            // ⇒ 顺手落名次统计面
            // （`spec.cand.{r0,r4,r8,r16,miss}`；条件档不读表,零回归）。
            if walk == owl_shared::config::DflashWalk::Conditional {
                // **生产臂 + 采样档**：把同一张表变成“真实 q”（2026-11-03 校准）。
                //
                // 设备 `sel` 是 argmax（q = point mass）⇒ 拒绝采样的每步接受
                // 概率退化为 `p(argmax)`（实测 = 名次直方图的 r0：创作 0.34 /
                // 数学 0.755）。这里用图已算出的 `scores`/`mcand` 在 host 建 q
                // 并按请求温度抽签，接受即拿到 `Σ min(p,q)`；精确性不变
                // （q 可为任意分布，拒绝采样负责修正）。greedy 档不进场。
                if !sampler_on || !self.device.dev.spec_rt.q_host() {
                    return Ok(dev_drafts);
                }
                if sel.len() < rows * (k * k + 1) {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "select 图 sel 槽长 {} 装不下 scores（需 rows·(k²+1)={}）",
                            sel.len(),
                            rows * (k * k + 1)
                        ),
                    });
                }
                let mcand = pg.read_output_f32("mcand").await?;
                if mcand.len() != 2 * rows * k {
                    return Err(ModelError::EngineInvariant {
                        what: format!("select 图 mcand 槽长 {} ≠ 2·{}·{}", mcand.len(), rows, k),
                    });
                }
                let scores = &sel[rows..rows + rows * k * k];
                let (vals, cands_f) = (&mcand[..rows * k], &mcand[rows * k..]);
                let cands: Vec<u32> = cands_f.iter().map(|&v| v as u32).collect();
                let (alpha, floor) = (
                    self.device.dev.spec_rt.q_alpha(),
                    self.device.dev.spec_rt.q_floor(),
                );
                let mut q = crate::exec::proposal_q::DraftQ::from_scores(
                    crate::exec::proposal_q::QInput {
                        scores,
                        cand: &cands,
                        depth: rows,
                        unary: Some(vals),
                        walk,
                        cfg: &q_cfg,
                        seed: q_seed,
                        base_pos,
                        alpha,
                        floor,
                    },
                )?;
                mcnt("spec.q.trunc", q.truncated_steps() as u64);
                mcnt("spec.q.drop_ppm", (q.dropped_mass() * 1e6) as u64);
                // lookup 是 host 侧确定性改写 ⇒ q 退化为该步 one-hot（与单卡档同律）
                let before = q.drafts().to_vec();
                self.apply_lookup(q.drafts_mut(), lookup);
                let after = q.drafts().to_vec();
                for (i, (&a, &b)) in before.iter().zip(after.iter()).enumerate() {
                    if a != b {
                        q.force_one_hot(i, b);
                    }
                }
                let d = q.drafts().to_vec();
                self.ingress.tspec()?.spec_q_host = Some(q);
                return Ok(d);
            }
            // 消融臂：读合并候选 + 逐位置边际（两次读数同流，第二读近零成本），
            // 然后用**同一张分数表**在 host 侧按 `walk` 重走格。
            if sel.len() < rows * (k * k + 1) {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "select 图 sel 槽长 {} 装不下 scores（需 rows·(k²+1)={}）",
                        sel.len(),
                        rows * (k * k + 1)
                    ),
                });
            }
            let mcand = pg.read_output_f32("mcand").await?;
            if mcand.len() != 2 * rows * k {
                return Err(ModelError::EngineInvariant {
                    what: format!("select 图 mcand 槽长 {} ≠ 2·{}·{}", mcand.len(), rows, k),
                });
            }
            let scores = &sel[rows..rows + rows * k * k];
            let (vals, cands_f) = (&mcand[..rows * k], &mcand[rows * k..]);
            // 设备槽是 f32 承载的 id（契约 5：词表 id < 2²⁴ 精确）
            let cands: Vec<u32> = cands_f.iter().map(|&v| v as u32).collect();
            // 名次探针的原料（本轮边际表；`exec/spec.rs` 在 accept 后记账）
            {
                let t = self.ingress.tspec()?;
                t.probe_vals = vals.to_vec();
                t.probe_cand = cands.clone();
            }
            self.note_walk_consistency(scores, vals, &cands, &dev_drafts, rows)?;
            return crate::exec::proposal_q::walk_tokens(scores, vals, &cands, rows, walk);
        }

        // ---- 兜底:host 合并 + eager select（图缺席时的原路,语义逐字不变）----
        let t_r0 = std::time::Instant::now();
        // rank0 两槽（`topk` dtoh、`sel_proj` 留设备块）
        let (v0, c0, proj_blk) = {
            let pg = self.device.dev.graphs.dflash_mut(ring).ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: format!("dflash_graph 缺席(ring={ring};档位不一致)"),
                }
            })?;
            let t = pg.read_output_f32("topk").await?;
            let p = pg
                .output_block("sel_proj")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "切档 propose sel_proj 输出槽缺席(先 step)".into(),
                })?;
            if t.len() != 2 * rows * k {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "切档 propose topk 槽尺寸不符:{} ≠ {}",
                        t.len(),
                        2 * rows * k
                    ),
                });
            }
            (t[..rows * k].to_vec(), t[rows * k..].to_vec(), p)
        };
        mrec("spec.propose.sel.read0", t_r0.elapsed());
        let t_merge = std::time::Instant::now();
        let (v1, c1) = (peer[..rows * k].to_vec(), peer[rows * k..].to_vec());
        let (mv, mc) = crate::running::merge_topk_two_halves(&v0, &c0, &v1, &c1, rows, k, half)?;
        mrec("spec.propose.sel.merge", t_merge.elapsed());
        let t_eval = std::time::Instant::now();
        // rank0 select（eager;全表域 —— 候选已合并、码本全量）
        let d2 = self
            .device
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|x| x.dflash2_arc())
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "切档 propose 收割:草稿器缺席/非 DFlash2".into(),
            })?;
        let rank = d2.selector_rank();
        if mv.len() != rows * k || mc.len() != rows * k || proj_blk.len != rows * rank {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "切档 propose 槽形状不符:vals {} / ids {} / proj {}(期望 {}×{}/{})",
                    mv.len(),
                    mc.len(),
                    proj_blk.len,
                    rows,
                    k,
                    rows * rank
                ),
            });
        }
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let cand_v: Vec<f32> = mc.iter().map(|&i| i as f32).collect();
        let cand_t = owl_models::TensorOps::from_host(Dtype::F32, vec![rows, k], &f32b(&cand_v));
        let vals_t = owl_models::TensorOps::from_host(Dtype::F32, vec![rows, k], &f32b(&mv));
        // proj = 图输出块的**只读**叶子（dtype/形状取自槽事实面，零往返）
        let proj_t = owl_models::TensorOps::of_block(proj_blk.id, proj_blk.dtype, vec![rows, rank]);
        let anchor_t =
            owl_models::TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[bonus as f32]));
        let (drafts, scores_t) = d2
            .selector()
            .select_from_candidates(&cand_t, &vals_t, &proj_t, &anchor_t, rows);
        let t_prep = t_eval.elapsed();
        let face = self.device.dev.graphs.session.face_mut();
        let (b, arena) = owl_models::interpreters::eval_ops_scoped_env(
            drafts.step(),
            face,
            self.device.dev.spec_rt.draft_env(),
            self.device.dev.boot.tp.as_ref(),
        )
        .await?;
        let t_launch = t_eval.elapsed();
        let mut buf = vec![0u8; 4 * rows];
        let face = self.device.dev.graphs.session.face_mut();
        face.dtoh(&b, &mut buf).await?;
        face.free(&[b.id]).await?;
        face.free(&arena).await?;
        mrec("spec.propose.sel.prep", t_prep);
        mrec("spec.propose.sel.launch", t_launch - t_prep);
        owl_shared::log_debug!(
            "dflash-probe",
            "切档 propose 收割(eager 兜底):候选合并 {}+{} → 全表 {rows} 行 top-{k}",
            half,
            half
        );
        mrec("spec.propose.sel.eval", t_eval.elapsed());
        let dev_drafts: Vec<u32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect();
        // 消融臂：scores 也取回（cold path 的第二次 eval+dtoh；生产档不会到这里）
        if walk != owl_shared::config::DflashWalk::Conditional {
            let t = self.ingress.tspec()?;
            t.probe_vals = mv.clone();
            t.probe_cand = mc.clone();
        }
        if walk != owl_shared::config::DflashWalk::Conditional {
            let face = self.device.dev.graphs.session.face_mut();
            let (sb, sarena) = owl_models::interpreters::eval_ops_scoped_env(
                scores_t.step(),
                face,
                self.device.dev.spec_rt.draft_env(),
                self.device.dev.boot.tp.as_ref(),
            )
            .await?;
            let mut sbuf = vec![0u8; 4 * rows * k * k];
            let face = self.device.dev.graphs.session.face_mut();
            face.dtoh(&sb, &mut sbuf).await?;
            face.free(&[sb.id]).await?;
            face.free(&sarena).await?;
            let scores: Vec<f32> = sbuf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            self.note_walk_consistency(&scores, &mv, &mc, &dev_drafts, rows)?;
            return crate::exec::proposal_q::walk_tokens(&scores, &mv, &mc, rows, walk);
        }
        Ok(dev_drafts)
    }

    /// **走格一致性自检**（消融臂）：host `Conditional` 走格必须逐位等于设备 `sel`。
    ///
    /// 消融臂之间只能差"读哪一行"一项；条件臂先对不上设备 ⇒ 那组 AL 不可归因。
    /// 每轮都查（rows×16 次比较，µs 级）；不一致只告警一次 + 计数器（防刷屏）。
    pub(crate) fn note_walk_consistency(
        &mut self,
        scores: &[f32],
        vals: &[f32],
        cand: &[u32],
        dev_drafts: &[u32],
        rows: usize,
    ) -> Result<()> {
        let ok =
            crate::exec::proposal_q::walk_matches_device(scores, vals, cand, dev_drafts, rows)?;
        mcnt("spec.walk.check", 1);
        if !ok {
            mcnt("spec.walk.mismatch", 1);
            if !self.device.dev.spec_rt.walk_warned() {
                owl_shared::log_warn!(
                    "spec",
                    "[probes] dflash_walk 消融臂自检失败：host 条件走格 ≠ 设备 sel 槽\
                     （分数表/候选域不同源）⇒ 本臂 AL 不可归因，先查 select 图 mcand 槽"
                );
                self.device.dev.spec_rt.mark_walk_warned();
            }
        }
        Ok(())
    }
}
