//! 草稿器面(DFlash2 单图 encode+propose / eager / MTP 链 / verify 前向)
use super::lookup::{fuse_lookup, suffix_lookup, LookupCfg, LookupProposal};
use super::mtp_ring::MtpRingPlan;
use super::mtp_window::{MtpWindowCfg, MtpWindowPlan};
use super::*;
use crate::session::Store;
use crate::spec_runtime::DraftHead as _;
use owl_models::ModelError;

mod propose;
mod round;

/// **两段式 propose 的现场**（发射 → 收割之间携带的最小事实集）。
///
/// 全是 `Copy` 标量：跨 `fold`/边界快照的 await 也不持任何借用。
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingPropose {
    /// 本轮 bonus（= 下一轮 anchor + lookup 融合的锚）
    bonus: u32,
    /// depth（非切档路的 `sel` 前缀长度）
    depth: usize,
    /// 采样档（决定是否读 scores/topk 建 q）
    sampler_on: bool,
    q_cfg: crate::sampler::SamplerCfg,
    q_seed: u64,
    /// 下一轮的 fed 位（= pos + m + 1）
    fp: usize,
}

/// MTP 链页表:线性档向 `leg_mtp` 领页;T5 ring 档只生成固定容量映射表。
///
/// `ring.table(pages)` 的值是**物理环页号**；调用方仍按绝对位置
/// `bt[p/page] * page + p%page` 取 slot，所以写核/读核不需要第二套
/// 地址语义。ring 档不再调用 `ensure_for_len`，也不向 leg_mtp 归还。
fn mtp_table_for_session(
    bank: &mut crate::session::Store,
    ring: Option<MtpRingPlan>,
    page: usize,
    sid: u64,
    cover: usize,
) -> Result<Vec<u32>> {
    if let Some(ring) = ring {
        let pages = cover.div_ceil(page.max(1));
        let table = ring.table(pages);
        bank.commit_mtp_table(sid, table.clone())?;
        Ok(table)
    } else {
        // MTP 腿 cache=Off ⇒ 纯分配；长度由 generation_target 配对覆盖。
        bank.ensure_mtp_for_len(sid, cover)
    }
}

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **DFlash2 encode 的延迟上限**（token；2026-11-13）。
    ///
    /// tap 根块 = `(n_tp+1) * t * hidden * 2B`（27B / 5 taps ≈ 67MiB / 1.3k tok）。
    /// 4096 覆盖单图/短 append 的全部 chunk；长冷 prefill 只挂起前 4k，
    /// 后面的 chunk 仍即时 encode（首 token 前的一小段尾巴不会把根块攒爆）。
    const PENDING_DFLASH_MAX_TOKENS: usize = 4096;

    /// 挂起一条 DFlash2 tap 根块（true = 已挂起，调用方**不要 free 根块**）。
    // 结构性豁免：参数就是 defer_dflash_encode 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn defer_dflash_encode(
        &mut self,
        root: owl_models::contract::Bytes,
        t: usize,
        n_tp: usize,
        d_model: usize,
        dtype: owl_models::Dtype,
        base: usize,
        ring: usize,
    ) -> bool {
        if n_tp == 0 || t == 0 {
            return false;
        }
        if self.pending_dflash_tokens + t > Self::PENDING_DFLASH_MAX_TOKENS {
            return false;
        }
        self.pending_dflash_tokens += t;
        self.pending_dflash.push(crate::engine::PendingDflash {
            root,
            t,
            n_tp,
            d_model,
            dtype,
            base,
            ring,
        });
        true
    }

    /// 丢弃尚未 drain 的 tap 根块（turn 中断/错误路径；不 encode）。
    pub(crate) async fn discard_pending_dflash(&mut self) -> Result<()> {
        let pending = std::mem::take(&mut self.pending_dflash);
        self.pending_dflash_tokens = 0;
        let ids: Vec<u64> = pending.iter().map(|p| p.root.id).collect();
        if !ids.is_empty() {
            self.graphs.session.face_mut().free(&ids).await?;
        }
        Ok(())
    }

    /// **首 token 之后**统一补 encode（草稿 KV 只服务后续 spec propose）。
    ///
    /// 必须在 `sample_and_emit` **之后**调用：首 token 已经投递，encode
    /// 不再计入 TTFT。失败 = 上抛（spec 下一轮会缺草稿 KV，不能静默）。
    pub(crate) async fn drain_pending_dflash(&mut self) -> Result<()> {
        let pending = std::mem::take(&mut self.pending_dflash);
        self.pending_dflash_tokens = 0;
        let mut first_err: Option<ModelError> = None;
        for p in pending {
            let root = TensorOps::of_block(p.root.id, p.dtype, vec![(p.n_tp + 1) * p.t, p.d_model]);
            let tap_views: Vec<TensorOps> = (0..p.n_tp)
                .map(|i| root.slice_view((i + 1) * p.t * p.d_model, vec![p.t, p.d_model]))
                .collect();
            let root_id = p.root.id;
            let enc = self
                .prefill_dflash_encode(
                    crate::running::StepProbes::default(),
                    &tap_views,
                    p.base,
                    p.ring,
                )
                .await;
            // 根块在 encode 之后才可回收；encode 失败也必须尝试回收，
            // 且不能因为一个 root 失败就跳过后面所有 root。
            let free = self.graphs.session.face_mut().free(&[root_id]).await;
            if first_err.is_none() {
                if let Err(e) = enc {
                    first_err = Some(e);
                } else if let Err(e) = free {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// **按文本 run 编码一个 prefill chunk 的草稿 KV**（2026-11-29）。
    ///
    /// `root` = concat(hidden, taps) 父块，行布局 `[n_tp·t + t, d_model]`；
    /// 每个 run 只切出自己的 tap 行（连续行，无需 gather），写到
    /// `run.text_base` 的**紧凑文本 position**。图片/pad 行不进入草稿 ring。
    /// 纯文本档 `runs = [(0,t,base)]`，与旧路径逐字节同路。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn encode_dflash_chunk(
        &mut self,
        root: &owl_iface::contract::Bytes,
        chunk_t: usize,
        n_tp: usize,
        d_model: usize,
        dtype: owl_models::Dtype,
        runs: &[crate::exec::draft_text::DraftTextRun],
        ring: usize,
        probes: crate::running::StepProbes,
    ) -> Result<()> {
        if runs.is_empty() || n_tp == 0 {
            return Ok(());
        }
        for run in runs {
            let rows = run.row1 - run.row0;
            if rows == 0 {
                continue;
            }
            let tap_views: Vec<TensorOps> = (0..n_tp)
                .map(|i| {
                    TensorOps::of_block(root.id, dtype, vec![n_tp * chunk_t + chunk_t, d_model])
                        .slice_view(
                            ((i + 1) * chunk_t + run.row0) * d_model,
                            vec![rows, d_model],
                        )
                })
                .collect();
            self.prefill_dflash_encode(probes, &tap_views, run.text_base, ring)
                .await?;
        }
        Ok(())
    }

    pub(crate) async fn prefill_dflash_encode(
        &mut self,
        probes: crate::running::StepProbes,
        tap_views: &[TensorOps],
        base: usize,
        ring: usize,
    ) -> Result<()> {
        let d2 = self
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|x| x.dflash2_arc())
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "prefill_dflash_encode 需要 DFlash2 草稿头".into(),
            })?;
        let rope = self
            .spec_rt
            .draft_rope
            .as_ref()
            .expect("draft rope")
            .clone();
        let t = tap_views[0].shape()[0];
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(&(0..t).map(|i| (base + i) as f32).collect::<Vec<_>>()),
        );
        // 草稿池 ring 寻址(2026-10-22):slot = 逻辑位 % ring_slots;NC 核
        // 前缀读同样按 ring 映射(窗口 2048 + 自块)。bt 物理槽仅首 session
        // 重合 —— slot≥1 案修,2026-10-10。
        let _page = self.pool.geom.page;
        // **encode 覆盖面探针**(2026-11-25)：纯 host 计数，不碰设备。
        // 目的：确认每个 ring 到底被写入了多少 token 的草稿 KV。
        if probes.draft_trace {
            owl_shared::log_info!("spec-diag", "draft encode ring={ring} base={base} t={t}");
        }
        // **覆盖账**（§10.18）：prefill / 降级同步都走这条。只扩**相邻**的写区间
        // —— 降级档同步 8 步一跳，跳出来的洞不许被当成"已写"。TP 两 rank 同参
        // ⇒ 幂等；读方只读 rank0 那份。
        self.draft_cover.extend(base, t);
        let leaves = self.pool.dflash_kv_leaves(ring).expect("dflash 池");
        let bt = self.pool.bt_leaf_flat();
        // **逐层表必须共享 Htod**（2026-11-13）：DFlash2 的 5 层 encode 用
        // 同一份 `slots`/`kv_lens`（只依赖 base/t，不依赖层），旧实现把
        // `from_host` 放在 `leaves.iter().map` 里 ⇒ 每层一次 Htod ack
        // （实测 82 tok 图场景 50 个 `interp.host.node.unk.htod`、~450ms）。
        // 提到循环外 = 2 条 Htod 服务全部层；值逐字节不变。
        let slots_host: Vec<f32> = (0..t)
            .map(|i| self.pool.draft_dflash_encode_slot(base, i))
            .collect();
        let slots_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&slots_host));
        let lens_host: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
        let lens_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&lens_host));
        let kvs: Vec<KvBuffers> = leaves
            .iter()
            .map(|(k, v)| KvBuffers {
                k_cache: k.clone(),
                v_cache: v.clone(),
                slots: slots_t.clone(),
                kv_lens: lens_t.clone(),
                block_tables: bt.clone(),

                int8: None,
            })
            .collect();
        let ctx = ForwardCtx::minimal(t);
        let memory = d2.project_memory(tap_views, &ctx);
        let roots = d2.encode_kv(&memory, &pos_t, &kvs, &rope, &ctx);
        {
            let face = self.graphs.session.face_mut();
            let refs: Vec<&TensorOps> = roots.iter().collect();
            // 副作用根口径(同 encode 主路:末位出参是契约 4 占位,没人读)
            owl_models::interpreters::eval_ops_side_effect_env(
                &refs,
                face,
                self.spec_rt.draft_env(),
                self.boot.tp.as_ref(),
            )
            .await?;
        }
        // 探针:首回合 memory 落盘(python 重算 fc 对拍;真块 dtoh 合法。
        // taps 由调用方从 concat 父块整块落盘 —— 切片视图 dtoh 整父块契约)
        if probes.dflash_probe && !self.spec_rt.mem_dumped() {
            self.spec_rt.mark_mem_dumped();
            let face = self.graphs.session.face_mut();
            let refs: Vec<&TensorOps> = std::iter::once(&memory).collect();
            let outs = owl_models::interpreters::eval_ops_multi(&refs, face, self.boot.tp.as_ref())
                .await?;
            let n: usize = memory.shape().iter().product();
            let mut buf = vec![0u8; n * 2];
            face.dtoh(&outs[0], &mut buf).await?;
            if let Err(e) = owl_shared::file_loader::write(
                crate::probe_dump::probe_path("owl_dflash_mem.bin"),
                &buf,
            ) {
                owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
            }
            owl_shared::log_debug!("dflash-probe", "memory 落盘 /tmp/owl_dflash_mem.bin t={t}");
        }
        Ok(())
    }

    pub(crate) async fn prefill_extend(
        &mut self,
        bank: &mut Store,
        sid: u64,
        hid: &Bytes,
        hid_width: usize,
        t_rows: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<()> {
        let t_all = std::time::Instant::now();
        // DFlash2 早退(无链式 extend;草稿 KV 走 prefill_dflash_encode)
        // —— 门必须先于 blocks_mtp 预留(mtp 账房非 mtp 模式 = 0 块)
        if !self
            .spec_rt
            .drafter
            .as_ref()
            .map(|d| d.is_chain_mtp())
            .unwrap_or(false)
        {
            return Ok(());
        }
        let d = self.pool.geom.dims;
        let page = self.pool.geom.page;
        let bt = mtp_table_for_session(bank, self.spec_rt.mtp_ring(), page, sid, base + t_rows)?;
        let (kc, vc) = self
            .pool
            .mtp_kv_leaf()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "MTP KV 池句柄缺席(draft 档位不一致)".into(),
            })?;
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let tokens: Vec<u32> = ids[1..=t_rows].to_vec();
        let tok_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &tokens
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let hid_view = TensorOps::of_block(hid.id, d.dtype, vec![t_rows, hid_width]);
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(&(base..base + t_rows).map(|p| p as f32).collect::<Vec<_>>()),
        );
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(
                &(base..base + t_rows)
                    .map(|p| (bt[p / page] * page as u32 + (p % page) as u32) as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let lens_t = TensorOps::from_host(
            Dtype::F32,
            vec![t_rows],
            &f32b(
                &((base + 1)..=base + t_rows)
                    .map(|p| p as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let cu_t = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t_rows as f32]));
        let kv = owl_models::module::KvBuffers {
            k_cache: kc.clone(),
            v_cache: vc.clone(),
            slots: slots_t.clone(),
            kv_lens: lens_t.clone(),
            block_tables: TensorOps::from_host(
                Dtype::F32,
                vec![1, bt.len()],
                &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
            ),

            int8: None,
        };
        mrec("spec.extend.pre", t_all.elapsed());
        // **Qwen4 自带 MTP**：QSA paged 路径（表由模型现建）。
        let qwen4_mtp = self.spec_rt.drafter.as_ref().and_then(|d| match d {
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
            let cache = self
                .pool
                .mtp_qsa_cache()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 MTP 草稿 QSA cache 缺席（PoolPlan.mtp_qsa 未开）".into(),
                })?;
            let gmax = self
                .pool
                .mtp_qsa_gmax()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 MTP 草稿 QSA gmax 缺席".into(),
                })?;
            let draft = owl_models::layers::qwen4_mtp::MtpDraftCache {
                kv: &kv,
                cache: &cache,
                blocks: &bt,
                gmax,
            };
            let env = self.spec_rt.draft_env();
            let emb = self.boot.model.embed().embed(&tok_t, t_rows);
            let out = model.mtp_draft_step(&hid_view, &emb, base, &draft, &self.boot.rope, env)?;
            let ts_eval = std::time::Instant::now();
            let (blk, arena) = {
                let face = self.graphs.session.face_mut();
                owl_models::interpreters::eval_ops_scoped_env(
                    out.h.step(),
                    face,
                    env,
                    self.boot.tp.as_ref(),
                )
                .await?
            };
            let face = self.graphs.session.face_mut();
            face.free(&arena).await?;
            face.free(&[blk.id]).await?;
            mrec("spec.extend.eval", ts_eval.elapsed());
            mrec("spec.extend", t_all.elapsed());
            return Ok(());
        }
        let ts_eval = std::time::Instant::now();
        let Some(mtp) = self.spec_rt.drafter.as_ref().and_then(|d| d.as_mtp()) else {
            return Ok(()); // DFlash2 无链式 extend(草稿 KV 走 dflash_encode)
        };
        // MTP 链池是 F16；主 env 生产是 fp8，必须显式用草稿 env
        // （否则 K0 写核选 fp8 变体，槽 2 的 F16 cache 当场 dtype 拒绝）。
        let env = self.spec_rt.draft_env();
        let root = mtp.extend_block(
            &tok_t,
            &hid_view,
            &pos_t,
            &kv,
            &slots_t,
            &lens_t,
            &cu_t,
            self.boot.model.embed(),
            &self.boot.rope,
            env,
        );
        // 原为 `_b`(弃值)—— 那正是漏点的形状:根块没人读也没人还
        let (b, arena) = {
            let face = self.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_scoped_env(
                root.step(),
                face,
                env,
                self.boot.tp.as_ref(),
            )
            .await?
        };
        mrec("spec.extend.eval", ts_eval.elapsed());
        mrec("spec.extend", t_all.elapsed());
        {
            let face = self.graphs.session.face_mut();
            // **根块一并无条件归还**:本路只在图外扩展草稿池槽,根的值**无人读**
            // (只借它触发执行)—— 单根 scoped 的 root 不在 `arena` 候选里,
            // 不显式还就是每轮一条的漏(turn 列爬坡的第二条指纹)。
            let mut ids = arena;
            ids.push(b.id);
            face.free(&ids).await?;
        }
        Ok(())
    }

    // ====================================================================
    // 取证探针(P1.5:仪表从 execute_decode 抽出;全部 probes 门控,
    // 正常路径零开销。TS 探针在声明层,见 model.rs last_hidden)
    // ====================================================================
}
