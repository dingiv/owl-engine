//! **DFlash2 的 encode 面**（tap 根块延迟队列 + prefill encode）+ 两段式 propose 的
//! `PendingPropose` 现场。
//!
//! 这里只放"把 prefill 的 hidden 编码进草稿 KV"和"两段式现场"两件事；
//! propose 单图/选择器在 `propose.rs` / `round.rs`。

use crate::utils::f32b;
use owl_iface::contract::{DeviceClient, Dtype, ModelError};
use owl_models::module::KvBuffers;
use owl_models::TensorOps;

use owl_models::module::ForwardCtx;

use crate::spec::DraftHead as _;
use crate::Result;

/// 是否落在 prompt 尾部、可以延迟到首 token 之后再 encode 的区间。
///
/// **只能延迟尾部**：DFlash ring 按逻辑位置取模寻址（约 2048 滑动窗口 +
/// 自块 + 输出预留）。长冷 prefill 若先挂起开头 4k、后面 chunk 立即 encode，
/// 等首 token 后再 drain 开头 4k 会把已经写好的近期 ring 槽覆盖成旧位置，
/// 而 `draft_cover` 仍会把两段合并成连续区间。延迟尾部则 drain 只写最新
/// 位置，顺序与 ring 复用语义都正确；总挂起量仍受 4096 上限约束。
fn in_defer_tail(base: usize, prompt_len: usize, limit: usize) -> bool {
    base >= prompt_len.saturating_sub(limit)
}

/// **两段式 propose 的现场**（发射 → 收割之间携带的最小事实集）。
///
/// 全是 `Copy` 标量：跨 `fold`/边界快照的 await 也不持任何借用。
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingPropose {
    /// 本轮 bonus（= 下一轮 anchor + lookup 融合的锚）
    pub(crate) bonus: u32,
    /// depth（非切档路的 `sel` 前缀长度）
    pub(crate) depth: usize,
    /// 采样档（决定是否读 scores/topk 建 q）
    pub(crate) sampler_on: bool,
    pub(crate) q_cfg: crate::sampling::SamplerCfg,
    pub(crate) q_seed: u64,
    /// 下一轮的 fed 位（= pos + m + 1）
    pub(crate) fp: usize,
}
impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **DFlash2 encode 的延迟上限**（token；2026-11-13）。
    ///
    /// tap 根块 = `(n_tp+1) * t * hidden * 2B`（27B / 5 taps ≈ 67MiB / 1.3k tok）。
    /// 4096 覆盖单图/短 append 的全部 chunk；长冷 prefill 只挂起**尾部** 4k，
    /// 其余 chunk 即时 encode（首 token 前不会把根块攒爆；尾部 drain 不回写旧槽）。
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
        runs: &[crate::spec::DraftTextRun],
        ring: usize,
        base: usize,
        prompt_len: usize,
    ) -> bool {
        if n_tp == 0 || t == 0 || runs.is_empty() {
            return false;
        }
        // 只允许延迟 prompt 尾部的 chunk：早段 immediate encode 之后不得
        // 再回头写旧 ring 槽（见 `in_defer_tail`）。
        if !in_defer_tail(base, prompt_len, Self::PENDING_DFLASH_MAX_TOKENS) {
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
            runs: runs.to_vec(),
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
            let root_id = p.root.id;
            let mut enc: Result<()> = Ok(());
            for run in &p.runs {
                let rows = run.row1.saturating_sub(run.row0);
                if rows == 0 {
                    continue;
                }
                let root = TensorOps::of_block(
                    p.root.id,
                    p.dtype,
                    vec![(p.n_tp + 1) * p.t, p.d_model],
                );
                let tap_views: Vec<TensorOps> = (0..p.n_tp)
                    .map(|i| {
                        root.slice_view(
                            ((i + 1) * p.t + run.row0) * p.d_model,
                            vec![rows, p.d_model],
                        )
                    })
                    .collect();
                if let Err(e) = self
                    .prefill_dflash_encode(
                        crate::engine::StepProbes::default(),
                        &tap_views,
                        run.text_base,
                        p.ring,
                    )
                    .await
                {
                    enc = Err(e);
                    break;
                }
            }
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
        runs: &[crate::spec::DraftTextRun],
        ring: usize,
        probes: crate::engine::StepProbes,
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
        probes: crate::engine::StepProbes,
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
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "draft encode: DFlash2 draft_rope 未装配".into(),
            })?
            .clone();
        let t = tap_views[0].shape()[0];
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
        let leaves =
            self.pool
                .dflash_kv_leaves(ring)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("draft encode: dflash 池缺 ring {ring}"),
                })?;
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
                self.spec_rt.draft_env,
                self.boot.tp.as_ref(),
            )
            .await?;
        }
        // 探针:首回合 memory 落盘(python 重算 fc 对拍;真块 dtoh 合法。
        // taps 由调用方从 concat 父块整块落盘 —— 切片视图 dtoh 整父块契约)
        if probes.dflash_probe && !self.spec_rt.mem_dumped {
            self.spec_rt.mem_dumped = true;
            let face = self.graphs.session.face_mut();
            let refs: Vec<&TensorOps> = std::iter::once(&memory).collect();
            let outs = owl_models::interpreters::eval_ops_multi(&refs, face, self.boot.tp.as_ref())
                .await?;
            let n: usize = memory.shape().iter().product();
            let mut buf = vec![0u8; n * 2];
            face.dtoh(&outs[0], &mut buf).await?;
            if let Err(e) = owl_shared::file_loader::write(
                crate::debug::probe_path("owl_dflash_mem.bin"),
                &buf,
            ) {
                owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
            }
            owl_shared::log_debug!("dflash-probe", "memory 落盘 /tmp/owl_dflash_mem.bin t={t}");
        }
        Ok(())
    }

    // ====================================================================
    // 取证探针(P1.5:仪表从 execute_decode 抽出;全部 probes 门控,
    // 正常路径零开销。TS 探针在声明层,见 model.rs last_hidden)
    // ====================================================================
}

#[cfg(test)]
mod tests {
    use super::in_defer_tail;

    /// 长冷 prefill 的尾部延迟必须保持「先 immediate、后 deferred」，
    /// 不允许出现 deferred 之后又 immediate（否则首 token 后 drain 会用
    /// 旧位置覆盖近期 ring 槽）。同时挂起总量不得越过 4096 上限。
    #[test]
    fn defer_only_tail_and_never_out_of_order() {
        const LIMIT: usize = 4096;
        for prompt_len in [1usize, 4095, 4096, 4097, 8_000, 29_000, 100_000, 145_000] {
            let mut seen_deferred = false;
            let mut deferred = 0usize;
            let mut base = 0usize;
            while base < prompt_len {
                let t = (prompt_len - base).min(1024);
                if in_defer_tail(base, prompt_len, LIMIT) {
                    seen_deferred = true;
                    deferred += t;
                } else {
                    assert!(
                        !seen_deferred,
                        "prompt={prompt_len} base={base} immediate after deferred"
                    );
                }
                base += t;
            }
            assert!(
                deferred <= LIMIT,
                "prompt={prompt_len} deferred={deferred} > {LIMIT}"
            );
            assert!(seen_deferred, "prompt={prompt_len} 尾部应可延迟");
        }
        // 典型 145k 冷前缀：前段必须 immediate，尾部才允许延迟。
        assert!(!in_defer_tail(0, 145_000, LIMIT));
        assert!(!in_defer_tail(4096, 145_000, LIMIT));
        assert!(in_defer_tail(145_000 - LIMIT, 145_000, LIMIT));
        // 长前缀缓存命中后只剩尾部新增：整段可延迟。
        assert!(in_defer_tail(140_904, 145_000, LIMIT));
    }
}
