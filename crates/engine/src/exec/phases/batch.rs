//! 批 decode 执行半。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **跨会话合批 decode**(B5.1 M1;spec off / 单卡 / 无视图)。
    ///
    /// 语义:一次 `model_decode(T=B)` 前向 —— 每行一个会话的一步
    /// (KV 槽窗 `slots[]/kv_lens[]` + 页链 `bt[T,nb]` + GDN 行 `slots[b]`),
    /// 然后**逐行**采样/事件。判据入口在调度面(`StepAction::BatchDecode`),
    /// 本函数无决策权;任一行终局走既有 `sample_and_emit`(EOS/stop/预算)。
    ///
    /// 当前 = **eager 臂**(图族 M1b 另立):`eval_ops_env` 整模单树求值。
    pub(crate) async fn execute_batch_decode(
        &mut self,
        rows: Vec<crate::scheduler::RowSpec>,
    ) -> Result<TurnEvent> {
        debug_assert!(rows.len() >= 2, "BatchDecode 至少两行");
        self.telemetry.hk.note_batch_step();
        let t_rows = rows.len();
        owl_shared::step_gate!("engine.batch").await;
        let t_step = std::time::Instant::now();

        // **PLE × 合批 decode**：每行的 n-gram 上下文要取该会话的历史 token，
        // 合批行不带这份历史（turn 域只有单活跃）；且 conv 状态按槽推进，
        // 拒绝/回滚未做 ⇒ 本档显式拒，Qwen4 先单并发。
        if self.device.dev.ple.is_some() && t_rows > 1 {
            return Err(ModelError::EngineInvariant {
                what: format!("PLE 合批 decode（{t_rows} 行）未接：Qwen4 档先 max_concurrency=1"),
            });
        }
        // ── ① 页表:每行 = 会话真链(整表重写;T×nb×4B 极小)──
        let mut tables: Vec<Vec<u32>> = Vec::with_capacity(t_rows);
        for r in &rows {
            tables.push(self.memory.session(r.session_id)?.block_table.clone());
        }
        {
            let face = self.device.dev.graphs.session.face_mut();
            self.device.dev.pool.write_bt_batch(face, &tables).await?;
        }
        // TP2: 页表是两 rank 各一份设备副本（槽号相同）；只写 rank0 会让
        // peer 的批注意力读到上一步的旧表 ⇒ 输出分歧。批路必须同写。
        if let Some(p) = self.device.peer.as_mut() {
            let face = p.graphs.session.face_mut();
            p.pool.write_bt_batch(face, &tables).await?;
        }

        // ── ② 行槽([T];图臂按 max_batch 定形,真行数 = rows.len())──
        let t_pad = self.boot.cfg.knobs.max_batch.max(2);
        if t_rows > t_pad {
            return Err(ModelError::EngineInvariant {
                what: format!("合批行数 {t_rows} > 图定形 {t_pad}(调度面越界)"),
            });
        }
        // 假行 padding:token/pos/kv_len = 0;k slots/gdn slots = -1
        // (K0/GDN 核按负槽跳写;v2 注意力按 kv_len=0 早退)⇒ 不碰真状态。
        let mut ids_v = vec![0f32; t_pad];
        let mut pos = vec![0f32; t_pad];
        let mut slots_v = vec![-1f32; t_pad];
        let mut lens_v = vec![0f32; t_pad];
        let mut gslot_v = vec![-1f32; t_pad];
        for (i, r) in rows.iter().enumerate() {
            ids_v[i] = r.token as f32;
            pos[i] = r.pos as f32;
            slots_v[i] = r.kv_slot as f32;
            lens_v[i] = r.kv_len as f32;
            gslot_v[i] = r.gdn_slot as f32;
        }
        let need_logits = rows.iter().any(|r| {
            self.ingress
                .turns
                .active_by_id(r.turn)
                .map(|a| a.sampler_on)
                .unwrap_or(false)
        });

        // ── ③ 图臂优先(捕获成功时);否则 eager 整模单树 ──
        let (logits_all, tok_dev): (Option<Vec<f32>>, Option<Vec<f32>>) =
            if self.device.dev.graphs.batch.is_some() {
                let refs: [(&str, &[f32]); 5] = [
                    ("frontier", &ids_v),
                    ("pos", &pos),
                    ("kv_len", &lens_v),
                    ("kv_slot", &slots_v),
                    ("gdn_slot", &gslot_v),
                ];
                let g0 = self.device.dev.graphs.batch.as_mut().ok_or_else(|| {
                    ModelError::EngineInvariant {
                        what: "合批图缺席(判据漂移)".into(),
                    }
                })?;
                match self.device.peer.as_mut() {
                    // 单卡：原路。
                    None => {
                        g0.step(&refs).await?;
                    }
                    // TP2：两 rank 的批图必须**同时**推进（图内含 allreduce；
                    // 只跑 rank0 会等 peer 的 AR 信号）。读数只取主 rank。
                    Some(p) => {
                        let g1 =
                            p.graphs
                                .batch
                                .as_mut()
                                .ok_or_else(|| ModelError::EngineInvariant {
                                    what: "TP 合批：peer 批图缺席(调度门失守)".into(),
                                })?;
                        let (r0, r1) = crate::exec::join2(g0.step(&refs), g1.step(&refs)).await;
                        r1?;
                        r0?;
                    }
                }
                let tok = g0.read_output_f32("token").await?;
                let logits = if need_logits {
                    Some(g0.read_output_f32("logits").await?)
                } else {
                    None
                };
                (logits, Some(tok))
            } else {
                // eager 臂(只喂真行;不 pad)
                let ids = TensorOps::from_host(Dtype::F32, vec![t_rows], &f32b(&ids_v[..t_rows]));
                let pos_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&pos[..t_rows]));
                let slots_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&slots_v[..t_rows]));
                let lens_t =
                    TensorOps::from_host(Dtype::F32, vec![1, t_rows], &f32b(&lens_v[..t_rows]));
                let gslot_t =
                    TensorOps::from_host(Dtype::F32, vec![t_rows], &f32b(&gslot_v[..t_rows]));
                let bt8 = self.device.dev.pool.bt_batch_leaf().ok_or_else(|| {
                    ModelError::EngineInvariant {
                        what: "合批页表块未分配(max_batch 档位不一致)".into(),
                    }
                })?;
                let scratch = self
                    .device
                    .dev
                    .pool
                    .batch_attn_v2_scratch()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "合批注意力 scratch 未分配(max_batch 档位不一致)".into(),
                    })?;
                let kvs_step: Vec<KvBuffers> = self
                    .device
                    .dev
                    .pool
                    .kv_caches()
                    .iter()
                    .enumerate()
                    .map(|(i, (k, v))| KvBuffers {
                        k_cache: k.clone(),
                        v_cache: v.clone(),
                        slots: slots_t.clone(),
                        kv_lens: lens_t.clone(),
                        block_tables: bt8.clone(),
                        int8: self.device.dev.pool.kv_int8_planes(i),
                    })
                    .collect();
                let gdns_step: Vec<GdnBuffers> = self
                    .device
                    .dev
                    .pool
                    .gdn_caches()
                    .iter()
                    .map(|g| GdnBuffers {
                        conv_q: g.conv_q.clone(),
                        conv_k: g.conv_k.clone(),
                        conv_v: g.conv_v.clone(),
                        rec: g.rec.clone(),
                        slots: gslot_t.clone(),
                    })
                    .collect();
                let mut ctx = ForwardCtx::model_decode(
                    t_rows,
                    &pos_t,
                    &kvs_step,
                    &self.device.dev.boot.rope,
                    &gdns_step,
                );
                ctx.env = self.device.dev.env();
                ctx.attn_v2 = Some(scratch);
                ctx.v2_bt8 = Some(&bt8);
                // ── QSA（Qwen4）：合批 decode 的 paged metadata ──
                // 每行一个请求：seq_len = 该行 kv_len（含 prefix），query=[0,1..]。
                let qsa_step = match (
                    self.device.dev.pool.qsa_page_cfg(),
                    self.device.dev.pool.qsa_gmax(),
                ) {
                    (Some(qcfg), Some(gmax)) => {
                        let seq_lens: Vec<usize> = rows.iter().map(|r| r.kv_len).collect();
                        let query_start: Vec<usize> = (0..=t_rows).collect();
                        // **页表按池宽补**（2026-12-17 首 token 漂移案）：stride 会被
                        // 内核当池页上界门（`phys >= max_pages`）⇒ 链短时会丢合法页。
                        let nb = self.device.dev.pool.geom.nb;
                        let padded: Vec<Vec<u32>> = tables
                            .iter()
                            .take(t_rows)
                            .map(|v| crate::exec::qsa::pad_bt_to_pool(v.as_slice(), nb))
                            .collect::<Result<_>>()?;
                        let blocks: Vec<&[u32]> =
                            padded.iter().map(|v| v.as_slice()).collect();
                        Some(crate::exec::qsa::QsaStep::build(
                            qcfg,
                            &seq_lens,
                            &query_start,
                            &blocks,
                            gmax,
                        )?)
                    }
                    _ => None,
                };
                let qsa_kvs = if qsa_step.is_some() {
                    self.device.dev.pool.qsa_layer_caches()
                } else {
                    None
                };
                if let Some(kv) = qsa_kvs.as_deref() {
                    ctx.qsa_kvs = Some(kv);
                }
                let qsa_tables = qsa_step.as_ref().map(|q| q.tables());
                if let Some(qt) = qsa_tables.as_ref() {
                    ctx.qsa_tables = Some(qt);
                }
                let logits = self.device.dev.boot.model.forward(&ids, &ctx);
                let env = self.device.dev.env();
                let out = {
                    let face = self.device.dev.graphs.session.face_mut();
                    owl_models::interpreters::eval_ops_env(&logits, face, env, None).await?
                };
                let vocab = self.device.dev.boot.model.logits_vocab();
                let dt = logits.dtype();
                let esz = dt.size_bytes();
                let mut buf = vec![0u8; t_rows * vocab * esz];
                {
                    let face = self.device.dev.graphs.session.face_mut();
                    face.dtoh(&out, &mut buf).await?;
                }
                let v: Vec<f32> = match dt {
                    Dtype::F16 => buf
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    Dtype::F32 => buf
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    other => {
                        return Err(ModelError::Msg(format!(
                            "合批 decode:logits dtype {other:?} 无 host 解码面"
                        )))
                    }
                };
                (Some(v), None)
            };
        let vocab = self.device.dev.boot.model.logits_vocab();
        mrec("batch.step", t_step.elapsed());

        // ── ④ 逐行:推进账 → 采样 → 事件 ──
        let mut evs: Vec<TurnEvent> = Vec::with_capacity(t_rows);
        for (i, r) in rows.iter().enumerate() {
            self.ingress.select(Some(r.turn));
            // 行账推进(与单行 execute_decode 同序:先 fed,再边界快照,再采样)
            self.ingress.active_turn_mut()?.fed += 1;
            let fed = self.ingress.active_turn()?.fed;
            let prompt_len = self.ingress.active_turn()?.prompt_ids.len();
            let page = self.device.page();
            if self.device.paged() && page > 0 && fed.is_multiple_of(page) {
                let first = crate::exec::phases::first_generation_boundary(fed, prompt_len, page);
                let (durability, role) = if first {
                    (
                        owl_store::SnapDurability::Durable,
                        owl_store::SnapRole::Tail,
                    )
                } else {
                    (
                        owl_store::SnapDurability::Transient,
                        owl_store::SnapRole::History,
                    )
                };
                self.capture_gdn_snap_tail(r.session_id, fed, &[], durability, true, true, role)
                    .await?;
            }
            // 逐行采样(采样档 = per-turn cfg/seed/惩罚历史;贪心 = host argmax)
            let (sampler_on, eff_sampler, seed, turn_id, step, history) = {
                let act = self.ingress.active_turn()?;
                let turn_id = act.id;
                let step = act.out.len() as u64;
                let seed = act
                    .seed
                    .unwrap_or_else(|| turn_id.wrapping_mul(0x9E3779B97F4A7C15));
                let tail = act.prompt_ids.len().saturating_sub(64);
                let history: Vec<u32> = act.prompt_ids[tail..]
                    .iter()
                    .chain(act.out.iter())
                    .copied()
                    .collect();
                (act.sampler_on, act.sampler, seed, turn_id, step, history)
            };
            let nt = if sampler_on {
                let all = logits_all
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "合批采样档缺 logits 回读(判据漂移)".into(),
                    })?;
                let mut row_logits = all[i * vocab..(i + 1) * vocab].to_vec();
                let mut rng = seed ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
                crate::sampler::sample(&mut row_logits, &eff_sampler, &mut rng, &history)
            } else if let Some(tok) = tok_dev.as_ref() {
                // 图臂:设备逐行 argmax(零额外 D2H 面)
                tok[i] as u32
            } else {
                let all = logits_all
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "合批贪心档缺 logits(判据漂移)".into(),
                    })?;
                all[i * vocab..(i + 1) * vocab]
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (j, &v)| {
                        if v > a.1 {
                            (j, v)
                        } else {
                            a
                        }
                    })
                    .0 as u32
            };
            owl_shared::log_debug!(
                "batch",
                "行{i} t{turn_id} pos={} slot={} gdn={} ⇒ {nt}",
                r.pos,
                r.kv_slot,
                r.gdn_slot
            );
            evs.push(self.sample_and_emit(nt).await?);
        }
        self.ingress.select(None);
        // 事件:首个本步返回,其余入队(每 turn 内序由 push 顺序保持)
        let first = evs.remove(0);
        for e in evs {
            self.ingress.push_event(e);
        }
        Ok(first)
    }

    // ====================================================================
    // E5-M2:投机轮(哑草稿版;草稿 = 3 × anchor 重复)
    // 轮不变量:轮首 GDN = state@F-1(F = fed = anchor 位;anchor KV 未写
    // —— 由本轮行 0 补写),快照 = state@F-1。部分接受 → restore(不变量
    // 保持,pending 延续);全接受 → 状态直落 state@F+k = 下轮不变量。
    // ====================================================================
}
