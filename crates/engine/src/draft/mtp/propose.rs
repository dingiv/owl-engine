//! **27B MTP 的三个草稿入口**（首轮 / 轮末 eager / 轮末图桶）。
//!
//! 从 `exec/draft/round.rs` 整族搬入（M2）。本文件只放编排；`Drafter` 实现与
//! 相位判据在 `mod.rs`。搬家的唯一改动：族的显式下探消失（入口直接收
//! `&MtpPredictor`）、首轮把草稿**返回**而不是写 `spec_drafts_host` 侧信道。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::layers::qwen35::mtp::MtpPredictor;
use owl_models::module::KvBuffers;
use owl_models::TensorOps;

use super::chain::{chain_bt, table_for_session};
use crate::exec::mtp_window::{MtpWindowCfg, MtpWindowPlan};
use crate::exec::{mcnt, mrec};
use crate::Result;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// 首轮 propose(E5-M2b;m=0 特例):pair (h_{pos-1}, emb(anchor)) @
    /// 位置 pos-1 = M1 propose 本尊;seed hidden = prefill 末块 harvest。
    /// 产出 k 枚草稿（host；轮骨架写 `spec_drafts_host`）。
    pub(crate) async fn propose_first(
        &mut self,
        mtp: &MtpPredictor,
        anchor: u32,
        pos: usize,
        depth: usize,
    ) -> Result<Vec<u32>> {
        let seed = self
            .ingress
            .tspec()?
            .spec_seed_hidden
            .take()
            .ok_or_else(|| {
                owl_models::ModelError::Msg(
                    "spec seed 缺失(prefill 末块 harvest 未落;mtp 模式要求)".into(),
                )
            })?;
        // mtp 链表:覆盖 pos-1(extend 行)+ pos..pos+depth-2(链步)
        let bt = chain_bt(self, pos + depth - 1)?;
        let (kc, vc) =
            self.device
                .dev
                .pool
                .mtp_kv_leaf()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
                })?;
        let page = self.device.page();
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let requested = self.device.dev.spec_rt.mtp_window();
        let attn_v2 = self.device.dev.pool.attn_v2_scratch();
        let windowed = requested.active() && attn_v2.is_some();
        let cfg = if windowed {
            requested
        } else {
            MtpWindowCfg::default()
        };
        let plan = MtpWindowPlan::new(&bt, page, cfg)?;
        // 步 i:位置 pos-1+i,kv_len = 每步可见长度(含自身)
        let mut kvs = Vec::new();
        let mut pos_ts = Vec::new();
        for i in 0..depth {
            let p = pos - 1 + i;
            let view = plan.row(p)?;
            let bt_step = TensorOps::from_host(
                Dtype::F32,
                vec![1, view.blocks.len()],
                &f32b(&view.blocks.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            );
            kvs.push(KvBuffers {
                k_cache: kc.clone(),
                v_cache: vc.clone(),
                slots: TensorOps::from_host(
                    Dtype::F32,
                    vec![1],
                    &f32b(&[(bt[p / page] * page as u32 + (p % page) as u32) as f32]),
                ),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[view.visible as f32])),
                block_tables: bt_step,

                int8: None,
            });
            pos_ts.push(TensorOps::from_host(
                Dtype::F32,
                vec![1],
                &f32b(&[p as f32]),
            ));
        }
        let anchor_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[anchor as f32]));
        let seed_view =
            TensorOps::of_block(seed.id, self.device.dtype(), vec![1, self.device.hidden()]);
        let drafts = {
            let env = self.device.dev.spec_rt.draft_env();
            let vocab = self.device.dev.boot.model.vocab_size();
            let rope = self.device.dev.boot.rope.clone();
            // 链步 decode 读核跟池布局:kNH 池必须走 v2(否则落 v1 classic
            // ↠ 布局错位、草稿全垃圾;2026-10-13 布局守卫捕获)
            mtp.propose(
                &anchor_t,
                &seed_view,
                depth,
                self.device.dev.boot.model.embed(),
                &rope,
                &kvs,
                &pos_ts,
                vocab,
                env,
                attn_v2,
            )
        };
        let (b, arena) = {
            let face = self.device.dev.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_scoped_env(
                drafts.step(),
                face,
                self.device.dev.spec_rt.draft_env(),
                self.device.dev.boot.tp.as_ref(),
            )
            .await?
        };
        let mut buf = vec![0u8; 4 * depth];
        {
            let face = self.device.dev.graphs.session.face_mut();
            face.free(&arena).await?;
            face.free(&[seed.id]).await?; // seed 块已消费,归还
            face.dtoh(&b, &mut buf).await?;
            face.free(&[b.id]).await?;
        }
        Ok(buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
    }

    /// 轮末 propose(E5-M2b;§9.2):extend 行 = (h_{F+i}, emb(t_{F+i+1}))
    /// @ F..F+m(hiddens = verify hidden 块行 0..m 前缀视图,tokens =
    /// [d1..dm, bonus])+ 链步 @ F'..F'+k-2 → 下轮草稿块。
    pub(crate) async fn propose_round(
        &mut self,
        mtp: &MtpPredictor,
        hidden: &Bytes,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
    ) -> Result<Bytes> {
        // mtp 链表覆盖:extend F..F+m + 链 F'..F'+depth-2(F' = F+m+1)
        let fp = pos + m + 1;
        // 链步最远位 = fp+depth-2 → 链表需覆盖 token 数 fp+depth-1
        let bt = chain_bt(self, fp + depth - 1)?;
        let (kc, vc) =
            self.device
                .dev
                .pool
                .mtp_kv_leaf()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
                })?;
        let page = self.device.page();
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let requested = self.device.dev.spec_rt.mtp_window();
        let extend_v2 = self
            .device
            .dev
            .pool
            .verify_attn_v2_scratch()
            .and_then(|s| s.prefix(m + 1));
        let attn_v2 = self.device.dev.pool.attn_v2_scratch();
        // boot 已对 window>0 拒缺 v2；这里仍保留显式 full fallback（例如
        // scratch prefix 越界），绝不让 window 表配 full lens。
        let windowed = requested.active() && extend_v2.is_some() && attn_v2.is_some();
        let cfg = if windowed {
            requested
        } else {
            MtpWindowCfg::default()
        };
        let plan = MtpWindowPlan::new(&bt, page, cfg)?;
        let ext_views = plan.rows(pos, m + 1)?;
        if cfg.active() {
            let full_rows = ext_views
                .iter()
                .filter(|v| v.blocks.len() >= bt.len())
                .count();
            if full_rows == ext_views.len() {
                mcnt("spec.mtp.window.full", 1);
            } else {
                mcnt("spec.mtp.window.rounds", 1);
            }
            mcnt(
                "spec.mtp.window.visible_tokens",
                ext_views.iter().map(|v| v.visible as u64).sum(),
            );
        }
        let bt_t = TensorOps::from_host(
            Dtype::F32,
            vec![1, bt.len()],
            &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
        );
        let slot_at = |p: usize| -> f32 { (bt[p / page] * page as u32 + (p % page) as u32) as f32 };
        // extend 批行建表([M+1])
        let slots_x: Vec<f32> = (0..=m).map(|i| slot_at(pos + i)).collect();
        let lens_x: Vec<f32> = ext_views.iter().map(|v| v.visible as f32).collect();
        let pos_x: Vec<f32> = (0..=m).map(|i| (pos + i) as f32).collect();
        let extend_kv = KvBuffers {
            k_cache: kc.clone(),
            v_cache: vc.clone(),
            slots: TensorOps::from_host(Dtype::F32, vec![m + 1], &f32b(&slots_x)),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![m + 1], &f32b(&lens_x)),
            block_tables: bt_t.clone(),

            int8: None,
        };
        let tokens_t = TensorOps::from_host(
            Dtype::F32,
            vec![m + 1],
            &f32b(&toks.iter().map(|&v| v as f32).collect::<Vec<_>>()),
        );
        let hiddens = TensorOps::of_block(
            hidden.id,
            self.device.dtype(),
            vec![m + 1, self.device.hidden()],
        );
        let extend_pos = TensorOps::from_host(Dtype::F32, vec![m + 1], &f32b(&pos_x));
        let extend_slots = TensorOps::from_host(Dtype::F32, vec![m + 1], &f32b(&slots_x));
        let extend_lens = TensorOps::from_host(Dtype::F32, vec![m + 1], &f32b(&lens_x));
        // 链步建表(k-1 步 @ F'..F'+depth-2)
        let mut chain = Vec::new();
        for j in 1..depth {
            let p = fp + j - 1;
            let view = plan.row(p)?;
            let bt_step = TensorOps::from_host(
                Dtype::F32,
                vec![1, view.blocks.len()],
                &f32b(&view.blocks.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            );
            let kv = KvBuffers {
                k_cache: kc.clone(),
                v_cache: vc.clone(),
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot_at(p)])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[view.visible as f32])),
                block_tables: bt_step,

                int8: None,
            };
            let pt = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[p as f32]));
            chain.push((pt, kv));
        }
        let chain_refs: Vec<(&TensorOps, &KvBuffers)> = chain.iter().map(|(p, k)| (p, k)).collect();
        // MTP extend 页表:每行一条读视图(短 ctx/关闭时 = 完整链表);
        // 行宽固定为池页数,余页补零。
        let nb = self.device.pool_nb();
        let mut bt8_f = vec![0f32; (m + 1) * nb];
        for (r, view) in ext_views.iter().enumerate() {
            for (i, &b) in view.blocks.iter().take(nb).enumerate() {
                bt8_f[r * nb + i] = b as f32;
            }
        }
        let bt8_t = TensorOps::from_host(Dtype::F32, vec![m + 1, nb], &f32b(&bt8_f));
        let ts_build = std::time::Instant::now();
        // cu(E5-M5:eager 路自建合法;图态走 propose_graph_step 的输入槽)
        let cu_t = TensorOps::from_host(
            Dtype::F32,
            vec![2],
            &[0.0f32, (pos + m + 1) as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let drafts = {
            let env = self.device.dev.spec_rt.draft_env();
            let vocab = self.device.dev.boot.model.vocab_size();
            let rope = self.device.dev.boot.rope.clone();
            mtp.propose_ext(
                &tokens_t,
                &hiddens,
                &extend_pos,
                &extend_kv,
                &extend_slots,
                &extend_lens,
                &cu_t,
                &chain_refs,
                self.device.dev.boot.model.embed(),
                &rope,
                vocab,
                env,
                attn_v2,
                extend_v2,
                Some(&bt8_t),
            )
        };
        mrec("spec.propose.build", ts_build.elapsed());
        let ts_eval = std::time::Instant::now();
        let (b, arena) = {
            let face = self.device.dev.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_scoped_env(
                drafts.step(),
                face,
                self.device.dev.spec_rt.draft_env(),
                self.device.dev.boot.tp.as_ref(),
            )
            .await?
        };
        mrec("spec.propose.eval", ts_eval.elapsed());
        {
            let face = self.device.dev.graphs.session.face_mut();
            face.free(&arena).await?;
        }
        Ok(b)
    }

    // prefill extend(E5-M5;sglang _append_target_hidden_to_draft_kv
    // 同语义):chunk 的 (h_p, emb(t_{p+1})) 对 @ 位置 p 写 mtp KV,
    // 草稿链看得见提示词。行数 = t_rows(= T-1;末行配对归下一 chunk /
    // propose_first)。eager from_host 表(每 chunk 一次;非图)。

    /// propose 图步(E5-M5;桶 m):装填 extend/链表 + bt_mtp 持久槽
    /// 重写 → 单 graph_launch → drafts dtoh(host 账)。
    // 结构性豁免(2026-11-02 clippy 清理):
    //   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
    #[allow(clippy::type_complexity)]
    pub(crate) async fn propose_graph_step(
        &mut self,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
    ) -> Result<Vec<u32>> {
        let page = self.device.page();
        let bt = {
            let sid = self.ingress.active_turn()?.session_id;
            table_for_session(
                &mut self.memory.bank,
                self.device.dev.spec_rt.mtp_ring(),
                page,
                sid,
                pos + m + depth,
            )?
        };
        {
            let ts_w = std::time::Instant::now();
            let face = self.device.dev.graphs.session.face_mut();
            self.device.dev.pool.write_bt_mtp(face, &bt).await?;
            mrec("spec.propose.btwt", ts_w.elapsed());
        }
        let fp = pos + m + 1;
        let slot_at = |p: usize| (bt[p / page] * page as u32 + (p % page) as u32) as f32;
        let cfg = self.device.dev.spec_rt.mtp_window();
        let plan = MtpWindowPlan::new(&bt, page, cfg)?;
        let ext_views = plan.rows(pos, m + 1)?;
        if cfg.active() {
            let full_rows = ext_views
                .iter()
                .filter(|v| v.blocks.len() >= bt.len())
                .count();
            if full_rows == ext_views.len() {
                mcnt("spec.mtp.window.full", 1);
            } else {
                mcnt("spec.mtp.window.rounds", 1);
            }
            mcnt(
                "spec.mtp.window.visible_tokens",
                ext_views.iter().map(|v| v.visible as u64).sum(),
            );
        }
        let tok_f: Vec<f32> = toks.iter().map(|&v| v as f32).collect();
        let pos_f: Vec<f32> = (pos..pos + m + 1).map(|p| p as f32).collect();
        let slots_f: Vec<f32> = (pos..pos + m + 1).map(slot_at).collect();
        let lens_f: Vec<f32> = ext_views.iter().map(|v| v.visible as f32).collect();
        // 图槽容量 = (m+1) × 池页数(固定);会话链表只覆盖当前所需页,
        // 必须补零到全宽。window 视图只改读表,lens 用压缩可见长度。
        let nb = self.device.pool_nb();
        let mut bt8_f = vec![0f32; (m + 1) * nb];
        for (r, view) in ext_views.iter().enumerate() {
            for (i, &b) in view.blocks.iter().take(nb).enumerate() {
                bt8_f[r * nb + i] = b as f32;
            }
        }
        let mut ins: Vec<(&str, &[f32])> = vec![
            ("tok_ext", tok_f.as_slice()),
            ("pos_ext", pos_f.as_slice()),
            ("slots_ext", slots_f.as_slice()),
            ("lens_ext", lens_f.as_slice()),
            ("v2_bt8", bt8_f.as_slice()),
        ];
        let mut chain_bufs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = Vec::new();
        for j in 1..depth {
            let p = fp + j - 1;
            let view = plan.row(p)?;
            let mut bt_f = vec![0f32; nb];
            for (i, &b) in view.blocks.iter().take(nb).enumerate() {
                bt_f[i] = b as f32;
            }
            chain_bufs.push((
                vec![p as f32],
                vec![slot_at(p)],
                vec![view.visible as f32],
                bt_f,
            ));
        }
        let names: Vec<String> = (0..chain_bufs.len())
            .flat_map(|j| {
                [
                    format!("c{j}_pos"),
                    format!("c{j}_slots"),
                    format!("c{j}_lens"),
                    format!("c{j}_bt"),
                ]
            })
            .collect();
        for (j, (a, b, c, d)) in chain_bufs.iter().enumerate() {
            ins.push((names[j * 4].as_str(), a.as_slice()));
            ins.push((names[j * 4 + 1].as_str(), b.as_slice()));
            ins.push((names[j * 4 + 2].as_str(), c.as_slice()));
            ins.push((names[j * 4 + 3].as_str(), d.as_slice()));
        }
        let pg = self.device.dev.graphs.propose_mut(depth, m)?;
        let t1 = std::time::Instant::now();
        pg.step(&ins).await?;
        let t_step = t1.elapsed();
        let d = pg.read_output_f32("drafts").await?;
        mrec("spec.propose.step", t_step);
        mrec("spec.propose.read", t1.elapsed() - t_step);
        Ok(d.iter().map(|&v| v as u32).collect())
    }
}
