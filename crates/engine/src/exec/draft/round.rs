//! 草稿轮：首轮 / 后续轮 / 图步 / 选择 / verify。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// 首轮 propose(E5-M2b;m=0 特例):pair (h_{pos-1}, emb(anchor)) @
    /// 位置 pos-1 = M1 propose 本尊;seed hidden = prefill 末块 harvest。
    /// 产出 k 草稿块持久(spec_drafts)。
    #[allow(clippy::match_single_binding)] // `?` 后的 MTP 头是唯一分支；保留 match 与 propose_ext 同构
    pub(in crate::exec) async fn propose_first(
        &mut self,
        anchor: u32,
        pos: usize,
        depth: usize,
    ) -> Result<()> {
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
        // **[probes] draft_trace**：把 prefill 交下来的 seed hidden（MTP 首发的唯一
        // 外源）做一次字节哈希 —— 它是「同一请求两次跑出不同草稿」的第一顺位嫌疑：
        // 若哈希就不同，则问题在 prefill 产出，而不在任何草稿/图机制里。
        if self.boot.probes.draft_trace {
            let mut buf = vec![0u8; seed.len.min(1 << 20)];
            let r = {
                let face = self.device.dev.graphs.session.face_mut();
                face.dtoh(&seed, &mut buf).await
            };
            if let Err(e) = r {
                owl_shared::log_info!("spec-diag", "seed dump ERR {e}");
            } else {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for byte in &buf {
                    h ^= *byte as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
                owl_shared::log_info!("spec-diag", "seed pos={pos} len={} hash={h:016x}", seed.len);
            }
        }
        // mtp 链表:覆盖 pos-1(extend 行)+ pos..pos+depth-2(链步)
        let bt = self.mtp_chain_bt(pos + depth - 1)?;
        // **Qwen4 自带 MTP**：一条链步全在模型里（QSA 表现建），引擎只给
        // 草稿 KV/cache + 种子 h。
        let qwen4_mtp = self
            .device
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|d| match d {
                crate::spec_runtime::Drafter::Qwen4Mtp(m) => Some(std::sync::Arc::clone(m)),
                _ => None,
            });
        if let Some(q4) = qwen4_mtp {
            let model = q4
                .as_any()
                .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4Mtp drafter 不是 Qwen4Model".into(),
                })?;
            let (kc, vc) =
                self.device
                    .dev
                    .pool
                    .mtp_kv_leaf()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
                    })?;
            let cache = self.device.dev.pool.mtp_qsa_cache().ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: "Qwen4 MTP 草稿 QSA cache 缺席".into(),
                }
            })?;
            let gmax =
                self.device
                    .dev
                    .pool
                    .mtp_qsa_gmax()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "Qwen4 MTP 草稿 QSA gmax 缺席".into(),
                    })?;
            let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
            let bt_t = TensorOps::from_host(
                Dtype::F32,
                vec![1, bt.len()],
                &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            );
            let kv = KvBuffers {
                k_cache: kc.clone(),
                v_cache: vc.clone(),
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                block_tables: bt_t,
                int8: None,
            };
            let draft = owl_models::layers::qwen4_mtp::MtpDraftCache {
                kv: &kv,
                cache: &cache,
                blocks: &bt,
                gmax,
            };
            let anchor_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[anchor as f32]));
            let hc_w = self.device.hidden() * self.device.dev.boot.model.mtp_hc();
            let seed_view = TensorOps::of_block(seed.id, self.device.dtype(), vec![1, hc_w]);
            let env = self.device.dev.spec_rt.draft_env();
            let rope = self.device.dev.boot.rope.clone();
            let drafts =
                model.mtp_propose_ext(&anchor_t, &seed_view, pos - 1, depth, &draft, &rope, env)?;
            let (b, arena) = {
                let face = self.device.dev.graphs.session.face_mut();
                owl_models::interpreters::eval_ops_scoped_env(
                    drafts.step(),
                    face,
                    env,
                    self.device.dev.boot.tp.as_ref(),
                )
                .await?
            };
            {
                let face = self.device.dev.graphs.session.face_mut();
                face.free(&arena).await?;
                face.free(&[seed.id]).await?;
                let mut buf = vec![0u8; 4 * depth];
                face.dtoh(&b, &mut buf).await?;
                face.free(&[b.id]).await?;
                self.ingress.tspec()?.spec_drafts_host = Some(
                    buf.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                        .collect(),
                );
            }
            return Ok(());
        }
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
            match self
                .device
                .dev
                .spec_rt
                .drafter
                .as_ref()
                .and_then(|d| d.as_mtp())
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "propose_first 需要 MTP 草稿头(DFlash2 走 dflash_propose)".into(),
                })? {
                mtp => mtp.propose(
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
                ),
            }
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
        {
            let face = self.device.dev.graphs.session.face_mut();
            face.free(&arena).await?;
            face.free(&[seed.id]).await?; // seed 块已消费,归还
            let mut buf = vec![0u8; 4 * depth];
            face.dtoh(&b, &mut buf).await?;
            face.free(&[b.id]).await?;
            self.ingress.tspec()?.spec_drafts_host = Some(
                buf.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                    .collect(),
            );
        }
        Ok(())
    }

    /// 轮末 propose(E5-M2b;§9.2):extend 行 = (h_{F+i}, emb(t_{F+i+1}))
    /// @ F..F+m(hiddens = verify hidden 块行 0..m 前缀视图,tokens =
    /// [d1..dm, bonus])+ 链步 @ F'..F'+k-2 → 下轮草稿块。
    #[allow(clippy::match_single_binding)] // `?` 后的 MTP 头是唯一分支；保留 match 与首轮同构
    pub(in crate::exec) async fn propose_round(
        &mut self,
        hidden: &owl_iface::contract::Bytes,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
    ) -> Result<owl_iface::contract::Bytes> {
        // mtp 链表覆盖:extend F..F+m + 链 F'..F'+depth-2(F' = F+m+1)
        let fp = pos + m + 1;
        // 链步最远位 = fp+depth-2 → 链表需覆盖 token 数 fp+depth-1
        let bt = self.mtp_chain_bt(fp + depth - 1)?;
        // **Qwen4 自带 MTP**：extend(m+1 行) + 链步全在模型里（QSA 表现建）。
        let qwen4_mtp = self
            .device
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|d| match d {
                crate::spec_runtime::Drafter::Qwen4Mtp(m) => Some(std::sync::Arc::clone(m)),
                _ => None,
            });
        if let Some(q4) = qwen4_mtp {
            let model = q4
                .as_any()
                .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4Mtp drafter 不是 Qwen4Model".into(),
                })?;
            let (kc, vc) =
                self.device
                    .dev
                    .pool
                    .mtp_kv_leaf()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
                    })?;
            let cache = self.device.dev.pool.mtp_qsa_cache().ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: "Qwen4 MTP 草稿 QSA cache 缺席".into(),
                }
            })?;
            let gmax =
                self.device
                    .dev
                    .pool
                    .mtp_qsa_gmax()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "Qwen4 MTP 草稿 QSA gmax 缺席".into(),
                    })?;
            let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
            let bt_t = TensorOps::from_host(
                Dtype::F32,
                vec![1, bt.len()],
                &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            );
            let kv = KvBuffers {
                k_cache: kc.clone(),
                v_cache: vc.clone(),
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                block_tables: bt_t,
                int8: None,
            };
            let draft = owl_models::layers::qwen4_mtp::MtpDraftCache {
                kv: &kv,
                cache: &cache,
                blocks: &bt,
                gmax,
            };
            let tokens_t = TensorOps::from_host(
                Dtype::F32,
                vec![m + 1],
                &f32b(&toks.iter().map(|&v| v as f32).collect::<Vec<_>>()),
            );
            let hc_w = self.device.hidden() * self.device.dev.boot.model.mtp_hc();
            let hiddens = TensorOps::of_block(hidden.id, self.device.dtype(), vec![m + 1, hc_w]);
            let env = self.device.dev.spec_rt.draft_env();
            let rope = self.device.dev.boot.rope.clone();
            let drafts =
                model.mtp_propose_ext(&tokens_t, &hiddens, pos, depth, &draft, &rope, env)?;
            let (b, arena) = {
                let face = self.device.dev.graphs.session.face_mut();
                owl_models::interpreters::eval_ops_scoped_env(
                    drafts.step(),
                    face,
                    env,
                    self.device.dev.boot.tp.as_ref(),
                )
                .await?
            };
            {
                let face = self.device.dev.graphs.session.face_mut();
                face.free(&arena).await?;
            }
            return Ok(b);
        }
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
            match self
                .device
                .dev
                .spec_rt
                .drafter
                .as_ref()
                .and_then(|d| d.as_mtp())
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "propose_ext 需要 MTP 草稿头(DFlash2 走 dflash_propose)".into(),
                })? {
                mtp => mtp.propose_ext(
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
                ),
            }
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
    pub(in crate::exec) async fn propose_graph_step(
        &mut self,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
    ) -> Result<Vec<u32>> {
        if self.device.dev.spec_rt.is_qwen4_mtp() {
            return self.qwen4_propose_graph_step(m, toks, pos, depth).await;
        }
        let page = self.device.page();
        let bt = {
            let sid = self.ingress.active_turn()?.session_id;
            mtp_table_for_session(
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

    /// **Qwen4 MTP 的 propose 图步**（施工单 §18.3；m = 本轮已接受行数）。
    ///
    /// 每轮只做：建 QSA 小表（表面积 O(行数)）→ 填槽 → **1 次 graph_launch**
    /// → 1 次 D2H。图族 = `DepthGraphs::propose[m]`（capture 见
    /// `graph_fleet::plan_propose_family_qwen4`），extend + `depth-1` 链步 +
    /// 子集 lm_head/argmax 全在一张图里。
    async fn qwen4_propose_graph_step(
        &mut self,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
    ) -> Result<Vec<u32>> {
        use owl_models::layers::qwen4_qsa::step::{QsaStepArrays, StepWidths};
        let page = self.device.page();
        let nb = self.device.pool_nb();
        let m1 = m + 1;
        let fp = pos + m1;
        // 链覆盖 pos-1 .. pos+m+depth-1（与 eager `mtp_chain_bt(fp+depth-1)` 同源）
        let bt = self.mtp_chain_bt(fp + depth - 1)?;
        let cfg =
            self.device
                .dev
                .pool
                .qsa_page_cfg()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 propose 图步：QSA 页几何缺席（池未按 QSA 建）".into(),
                })?;
        let slot_at = |p: usize| (bt[p / page] * page as u32 + (p % page) as u32) as f32;
        let mut bufs: Vec<(String, Vec<f32>)> = Vec::with_capacity(20 + 14 * depth);
        bufs.push(("tok_ext".into(), toks.iter().map(|&v| v as f32).collect()));
        bufs.push((
            "pos_ext".into(),
            (pos..pos + m1).map(|p| p as f32).collect(),
        ));
        bufs.push(("slots_ext".into(), (pos..pos + m1).map(slot_at).collect()));
        bufs.push((
            "lens_ext".into(),
            (0..m1).map(|i| (pos + i + 1) as f32).collect(),
        ));
        let ext = QsaStepArrays::build(
            cfg,
            &[pos + m1],
            &[0, m1],
            &[&bt],
            StepWidths::graph(m1, nb),
        )?;
        push_q4_table_slots(&mut bufs, "qsa_", &ext);
        for j in 0..depth - 1 {
            let p = fp + j;
            bufs.push((format!("c{j}_pos"), vec![p as f32]));
            bufs.push((format!("c{j}_slots"), vec![slot_at(p)]));
            bufs.push((format!("c{j}_lens"), vec![(p + 1) as f32]));
            let a = QsaStepArrays::build(cfg, &[p + 1], &[0, 1], &[&bt], StepWidths::graph(1, nb))?;
            push_q4_table_slots(&mut bufs, &format!("c{j}_"), &a);
        }
        let ins: Vec<(&str, &[f32])> = bufs
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        let pg = self.device.dev.graphs.propose_mut(depth, m)?;
        let t1 = std::time::Instant::now();
        pg.step(&ins).await?;
        let t_step = t1.elapsed();
        let d = pg.read_output_f32("drafts").await?;
        mrec("spec.propose.step", t_step);
        mrec("spec.propose.read", t1.elapsed() - t_step);
        if self.boot.probes.draft_trace {
            owl_shared::log_info!("spec-diag", "mtp propose pos={pos} m={m} fp={fp} d={d:?}");
        }
        Ok(d.iter().map(|&v| v as u32).collect())
    }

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
    pub(in crate::exec) async fn dflash_select_merged(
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
                let mut q = super::proposal_q::DraftQ::from_scores(super::proposal_q::QInput {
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
                })?;
                super::mcnt("spec.q.trunc", q.truncated_steps() as u64);
                super::mcnt("spec.q.drop_ppm", (q.dropped_mass() * 1e6) as u64);
                // lookup 是 host 侧确定性改写 ⇒ q 退化为该步 one-hot（与单卡档同律）
                let before = q.drafts().to_vec();
                self.apply_dflash_lookup(q.drafts_mut(), lookup);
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
            return super::proposal_q::walk_tokens(scores, vals, &cands, rows, walk);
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
            return super::proposal_q::walk_tokens(&scores, &mv, &mc, rows, walk);
        }
        Ok(dev_drafts)
    }

    /// **走格一致性自检**（消融臂）：host `Conditional` 走格必须逐位等于设备 `sel`。
    ///
    /// 消融臂之间只能差"读哪一行"一项；条件臂先对不上设备 ⇒ 那组 AL 不可归因。
    /// 每轮都查（rows×16 次比较，µs 级）；不一致只告警一次 + 计数器（防刷屏）。
    pub(in crate::exec) fn note_walk_consistency(
        &mut self,
        scores: &[f32],
        vals: &[f32],
        cand: &[u32],
        dev_drafts: &[u32],
        rows: usize,
    ) -> Result<()> {
        let ok = super::proposal_q::walk_matches_device(scores, vals, cand, dev_drafts, rows)?;
        super::mcnt("spec.walk.check", 1);
        if !ok {
            super::mcnt("spec.walk.mismatch", 1);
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

    /// mtp 链表 ensure(E5-M2b;propose eager 路径用 from_host 表,非持久
    /// bt 块 —— 图不烘焙 mtp 链)。返回 host 块链副本。
    pub(in crate::exec) fn mtp_chain_bt(&mut self, cover: usize) -> Result<Vec<u32>> {
        let sid = self.ingress.active_turn()?.session_id;
        mtp_table_for_session(
            &mut self.memory.bank,
            self.device.dev.spec_rt.mtp_ring(),
            self.device.page(),
            sid,
            cover,
        )
    }

    /// verify 块前向(E5-M2b):prefill 通道 T = 块长(base = F,FI 表四件套
    /// 同款)。双树求值:树一 = last_hidden(根块存活返回 —— extend 同迭代
    /// 消费);树二 = lm_head → 逐行 argmax → 行栈(引用树一根)。返回
    /// (各行 argmax = 各位置贪心提名,hidden 块 [t, hidden];调用方在
    /// extend 后显式 free)。
    /// **eager verify(回滚/重放路)** —— 双 rank 镜像(P2.1-c):设备半在
    /// [`crate::engine::RankDev::verify_forward_dev`];单卡档 = 原路(零分支)。
    /// `pos_delta` = VLM m-RoPE 偏移(只加 rope pos;KV slots/lens 用 `base`)。
    pub(in crate::exec) async fn verify_forward(
        &mut self,
        block: &[u32],
        base: usize,
        gdn_slot: usize,
        want_logits: bool,
        pos_delta: i64,
    ) -> Result<(Vec<u32>, owl_iface::contract::Bytes, Option<Vec<f32>>)> {
        let bt_chain = {
            let act = self.ingress.active_turn()?;
            let s = self
                .memory
                .bank
                .session_opt(act.session_id)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("verify_forward: 会话 {:#x} 不在账", act.session_id),
                })?;
            s.block_table.clone()
        };
        // P1.1 词表切:切档 ⇒ 两 rank 都读半表行(rank0 host 拼接);
        // 未切档 = 调用方原值(peer 那份 D2H 不付)。
        // 实效判据 = 本 rank logits 宽 < 全量(不读意图位;在借用之前取)。
        let head_split = self.device.head_split_active();
        let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
        let want_logits = want_logits || head_split;
        let half_vocab = dev.boot.model.logits_vocab();
        let out = match peer {
            None => {
                dev.verify_forward_dev(block, base, gdn_slot, want_logits, &bt_chain, pos_delta)
                    .await?
            }
            Some(p) => {
                // 两半都校验(纪律:`join2` 等另一半到底,吞错 = 挂住)
                let bt_p = bt_chain.clone();
                let peer_fut = async move {
                    let r = p
                        .verify_forward_dev(block, base, gdn_slot, want_logits, &bt_p, pos_delta)
                        .await;
                    if let Err(ref e) = r {
                        owl_shared::log_error!("spec-mirror", "peer verify_forward 失败: {e}");
                    }
                    r
                };
                let (r0, r1) = crate::exec::join2(
                    dev.verify_forward_dev(
                        block,
                        base,
                        gdn_slot,
                        want_logits,
                        &bt_chain,
                        pos_delta,
                    ),
                    peer_fut,
                )
                .await;
                let (_, _, lg1) = r1?;
                let (ids0, hid0, lg0) = r0?;
                if head_split {
                    // 半表行 → 全表行(rank0 低半 ++ rank1 高半),再按全表重算
                    // 每行 argmax —— 设备 ids 在切档下是**局部** index,不可用。
                    let (a, b) = match (lg0, lg1) {
                        (Some(a), Some(b)) => (a, b),
                        _ => {
                            return Err(owl_iface::contract::ModelError::EngineInvariant {
                                what: "词表切 verify_forward:半表行缺席(镜像/读面不一致)".into(),
                            })
                        }
                    };
                    let full = crate::running::concat_head_rows(&a, &b, half_vocab)?;
                    let v = dev.boot.model.vocab_size();
                    if full.len() < block.len() * v {
                        return Err(owl_iface::contract::ModelError::EngineInvariant {
                            what: format!(
                                "词表切 verify_forward:全表行尺寸不符 {} < {}×{}",
                                full.len(),
                                block.len(),
                                v
                            ),
                        });
                    }
                    let ids: Vec<u32> = (0..block.len())
                        .map(|r| {
                            full[r * v..(r + 1) * v]
                                .iter()
                                .enumerate()
                                .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| {
                                    if x > a.1 {
                                        (i, x)
                                    } else {
                                        a
                                    }
                                })
                                .0 as u32
                        })
                        .collect();
                    (ids, hid0, Some(full))
                } else {
                    (ids0, hid0, lg0)
                }
            }
        };
        Ok(out)
    }

    // ====================================================================
    // 取证探针(P1.5:仪表从 execute_decode 抽出;全部 probes 门控,
    // 正常路径零开销。TS 探针在声明层,见 model.rs last_hidden)
    // ====================================================================
}

/// **把一份 QSA 小表写进 propose 图槽**（前缀区分 extend `qsa_` / 链步 `c{j}_`）。
///
/// 命名契约与 `graph_fleet::q4_propose_pins` 一一对应；u32 表按位型承载
/// （`f32::from_bits`，与 verify 的 `qsa_*` 槽同律）。
fn push_q4_table_slots(
    bufs: &mut Vec<(String, Vec<f32>)>,
    prefix: &str,
    a: &owl_models::layers::qwen4_qsa::step::QsaStepArrays,
) {
    let n = |s: &str| format!("{prefix}{s}");
    bufs.push((n("t2r"), a.token_to_req.clone()));
    bufs.push((n("lpos"), a.logical_pos.clone()));
    bufs.push((n("vis"), a.visible.clone()));
    bufs.push((n("wseq"), a.work_seq.clone()));
    bufs.push((n("wgroup"), a.work_group.clone()));
    bufs.push((n("wslot"), a.work_slot.clone()));
    bufs.push((n("wpos"), a.work_pos.clone()));
    bufs.push((n("base"), a.seq_base.clone()));
    bufs.push((n("qstart"), a.query_start.clone()));
    bufs.push((n("bt_u32"), a.block_table_u32.clone()));
    bufs.push((n("bt_f32"), a.block_table_f32.clone()));
}
