//! 驻留面调和 / GPU KV 打分 / 页哈希探针。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块。

use super::*;
use owl_store::Store;

fn can_defer_out<D: DeviceClient>(
    store: &Store,
    device: &crate::engine::DeviceSet<D>,
    rank_groups: usize,
) -> bool {
    let single_world = match store.store_facts() {
        Ok(f) => f.world.max(1) == 1,
        Err(_) => false,
    };
    single_world
        && rank_groups == 1
        && device.dev.graphs.session.face_ref().supports_swap_begin()
}

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// **B-3e-2 第 2 项:召回点的驻留面调和**(下沉被踢出的 / 回灌选中的)。
    ///
    /// 顺序**先沉后升**:沉的块释放设备槽,升的块正好用这些槽(池不变大)。
    /// 记账一律走 store 的 plan/commit(引擎只编排):批面 = 一次 swap 搬多块。
    pub(crate) async fn reconcile_residency(
        &mut self,
        sid: u64,
        cands: &[owl_store::ChainHash],
        keep: &[owl_store::ChainHash],
        n_blocks: usize,
    ) -> Result<(usize, usize)> {
        use owl_store::ChainHash;
        // ① 分拣:表项 + 身份 + 归属(设备槽 / 占位)
        let mut table: Vec<u32> = self
            .store
            .session_view(sid)
            .map(|s| s.block_table.to_vec())
            .unwrap_or_default();
        table.truncate(n_blocks);
        let mut sink: Vec<(usize, ChainHash, u32)> = Vec::new();
        let mut need: Vec<(usize, ChainHash)> = Vec::new();
        for (i, h) in cands.iter().enumerate().take(n_blocks) {
            let Some(slot) = table.get(i).copied() else {
                continue;
            };
            let kept = keep.iter().any(|k| k == h);
            if slot == crate::sched::PENDING_LOAD_PLACEHOLDER {
                if kept {
                    need.push((i, *h));
                }
            } else if !kept {
                sink.push((i, *h, slot));
            }
        }
        // ── **懒沉**(2026-10-20):池仍有余量 ⇒ 本轮**不沉**,整链常驻 ──
        //
        // 为什么:KVMem 的"每边界只留工作集"在**短 ctx**(整链装得下池)是纯开销
        // —— 每边界下沉 ~16-20 块 + 下一边界再 stage 回来(两次 swap 同步 +
        // 两次 PCIe),而 prefill 的 attention 读放大远小于 17.7 GB 权重读。
        // 判据 = 空闲槽够"下一 chunk + 工作集"的余量;池将满(长 ctx)时自动回
        // 到逐块下沉。语义不变:视图仍只读选中块(懒沉只是**少腾**设备槽)。
        //
        // ⚠️ **2026-10-27 修正**:原式把 `workspace_per_req` 也扣进余量 ——
        // 但工作集块**本来就是要常驻的**(它们是视图读的那批),不该再从"新
        // 写入的余量"里扣第二遍。多扣 256 页(= 8k tok)直接把**密集区间**
        // 从 47.7k 压到 37.4k:实测同一任务 40.4k 正常 / 36.7k 崩(而 36.7k <
        // 37.4k,说明边界附近由选中覆盖率随机性主导),44k 更是必然掉进稀疏。
        // 现在余量 = 本 chunk 写入 + 小量安全边。
        let page = self.device.page1();
        // **余量单源**（`sched_policy::reclaim_margin`）：与命中面裁剪同一份算式
        // —— 两处各算一套就是 2026-10-27 立案的 P1-2（同一个"池还剩多少能用"
        // 得到两个答案）。
        let margin = crate::session_plan::reclaim_margin(self.boot.cfg.prefill_chunk.div_ceil(page));
        if !sink.is_empty() && self.store.store_facts()?.slots_free >= margin + need.len() {
            self.telemetry.sel.note_lazy_keep(sink.len());
            owl_shared::log_debug!(
                "cov-probe",
                "懒沉:池余 {} 槽 ≥ 余量 {margin} ⇒ 本轮 {} 块保持常驻",
                self.store.store_facts()?.slots_free,
                sink.len()
            );
            sink.clear();
        }
        // ①′ **可沉性前置**:store 的宿主层按**缓存树条目**键控 ⇒ 只有
        // "树 + 会话双持"(refs == 2)的块才能:decref(→1 = 缓存独占)→ 下沉。
        // 本轮刚写、**还没进缓存树**的块(refs == 1)若 decref 会直接变自由槽
        // (实测踩:"槽 2 是自由槽,不能加引用")⇒ 这类块**本轮不可沉**,记数上报。
        // (链注册在 turn 收口;要让"本轮内的块也能沉"需增量注册 —— 第 2b 项,见 §8.19)
        let mut sinkable: Vec<(usize, owl_store::ChainHash, u32)> = Vec::new();
        let mut not_in_tree = 0usize;
        for (i, h, slot) in sink.drain(..) {
            if self.store.slot_refs(slot) == 2 {
                sinkable.push((i, h, slot));
            } else {
                not_in_tree += 1;
            }
        }
        self.telemetry.sel.note_not_cacheable(not_in_tree);
        if not_in_tree > 0 {
            owl_shared::log_info!(
                "cov-probe",
                "部分驻留:{not_in_tree} 块本轮未入缓存树 ⇒ 不可下沉(增量注册见 §8.19)"
            );
        }
        // **A1 取证**(2026-10-19):池被"本轮新写、结构性不可沉"的页填满
        // ⇒ 下一 chunk 的 `ensure_for_len` 必 `Exhausted`。这里把三条数打出来:
        // 可沉 / 待回灌 / 不可沉,以及**候选块的 refs 分布**(1=仅会话持,
        // 2=树+会话双持=可沉)。
        let sink = sinkable;
        let n_sink = sink.len();
        let n_need = need.len();
        if n_sink + n_need == 0 {
            return Ok((0, 0));
        }
        // ② 放开会话引用(只对双持块:decref 后 refs == 1 = 缓存独占)
        for (_, _, slot) in &sink {
            if let Err(e) = self.store.decref_slot(*slot) {
                owl_shared::log_warn!("cov-probe", "下沉前 decref 槽 {slot} 失败:{e}(跳过该块)");
            }
        }
        // ③ 下沉(批:一次 swap 搬 N 块)
        if n_sink > 0 {
            let hashes: Vec<ChainHash> = sink.iter().map(|(_, h, _)| *h).collect();
            let t_plan = std::time::Instant::now();
            let (blocks, pieces, tbl) = {
                // diag-only(store-hook): 选择层诊断直接取搬运计划，不走生产
                // StoreHook；生产路径只经 pump/store_hook。
                let p = match self
                    .store
                    .offload_step(&hashes, &[], owl_store::protocol::OffloadFeedback::Start)?
                {
                    owl_store::protocol::OffloadStep::Copy { plan } => plan,
                    owl_store::protocol::OffloadStep::Done { .. } => {
                        return Err(ModelError::EngineInvariant {
                            what: "offload_step(Start) 返回 Done".into(),
                        });
                    }
                };
                if !p.skipped.is_empty() {
                    owl_shared::log_warn!(
                        "cov-probe",
                        "逐块下沉票跳过 {} 块(原因见账;LiveRefs = 会话仍持)",
                        p.skipped.len()
                    );
                }
                (p.blocks, p.pieces, p.table)
            };
            rec_phase("select.rec.out_plan", t_plan);
            if !blocks.is_empty() {
                rec_count("select.rec.out_blocks", blocks.len() as u64);
                // **分离式下沉**(2026-10-27):命令发出去就返回,回执留在
                // `pending_out` —— 由下一个 chunk 入队后的 `drain_pending_out`
                // 在 GPU 计算期间收口。表**立即**写占位符:视图不读这些块,
                // 而 `past_view_of` 靠它认洞(晚写 = 下一 chunk 退回 dense 注意力,
                // 64k 上每 chunk 多 ~1s,得不偿失)。
                let t_swap = std::time::Instant::now();
                if can_defer_out(&self.store, &self.device, pieces.len()) {
                    let waiter = match self.device.swap_out_begin(&pieces, tbl) {
                        Ok(w) => w,
                        Err(e) => {
                            if let Err(ae) = self.store.offload_step(
                                &[],
                                &[],
                                owl_store::protocol::OffloadFeedback::SwapDone {
                                    blocks: blocks.clone(),
                                    outcome: None,
                                },
                            ) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "回滚再失败(原错误仍上抛):{ae}"
                                );
                            }
                            return Err(owl_iface::contract::ModelError::Msg(format!(
                                "分离式下沉提交失败: {e}"
                            )));
                        }
                    };
                    // 表写占位(只对真入了计划的块;被 plan 跳过的保留原槽)。
                    // ⚠️ `PendingOut.blocks` 也只能收**真沉了的**那些:commit 会把
                    // 块票结清并释放设备槽 —— 把 plan 跳过的块一并 commit = 误
                    // 释放仍在用的槽(实测:1492 槽档跑到"槽池耗尽")。
                    let slot_of: std::collections::HashMap<ChainHash, u32> =
                        blocks.iter().copied().collect();
                    let mut sunk: Vec<(usize, ChainHash, u32)> = Vec::with_capacity(sink.len());
                    for (i, h, old) in &sink {
                        match slot_of.get(h) {
                            Some(slot) => {
                                table[*i] = crate::sched::PENDING_LOAD_PLACEHOLDER;
                                sunk.push((*i, *h, *slot));
                            }
                            None => {
                                let _ = old;
                            }
                        }
                    }
                    self.store
                        .commit_block_table_prefix(sid, &table[..n_blocks])?;
                    self.set_pending_out(crate::mem::PendingOut {
                        sid,
                        blocks: sunk,
                        waiters: vec![waiter],
                        since: std::time::Instant::now(),
                    })?;
                    rec_phase("select.rec.out_begin", t_swap);
                } else {
                    // 后端/world 不支持 ⇒ 同步路径(语义不变)
                    let t = match self
                        .device
                        .swap_all_ranks(
                            self.store.store_facts()?.world.max(1),
                            owl_iface::contract::SwapDir::Out,
                            &pieces,
                            tbl,
                        )
                        .await
                    {
                        Ok(t) => t,
                        Err(e) => {
                            if let Err(ae) = self.store.offload_step(
                                &[],
                                &[],
                                owl_store::protocol::OffloadFeedback::SwapDone {
                                    blocks: blocks.clone(),
                                    outcome: None,
                                },
                            ) {
                                owl_shared::log_error!(
                                    "store-rollback",
                                    "回滚再失败(原错误仍上抛):{ae}"
                                );
                            }
                            return Err(e);
                        }
                    };
                    rec_phase("select.rec.out_swap", t_swap);
                    let t_commit = std::time::Instant::now();
                    let n = match self.store.offload_step(
                        &[],
                        &[],
                        owl_store::protocol::OffloadFeedback::SwapDone {
                            blocks: blocks.clone(),
                            outcome: Some(t),
                        },
                    )? {
                        owl_store::protocol::OffloadStep::Done { n } => n,
                        _ => {
                            return Err(ModelError::EngineInvariant {
                                what: "offload_step(SwapDone) 未返回 Done".into(),
                            });
                        }
                    };
                    rec_phase("select.rec.out_commit", t_commit);
                    let sunk_set: std::collections::HashSet<ChainHash> =
                        blocks.iter().map(|(h, _)| *h).collect();
                    for (i, h, _) in &sink {
                        if sunk_set.contains(h) {
                            table[*i] = crate::sched::PENDING_LOAD_PLACEHOLDER;
                        }
                    }
                    self.store
                        .commit_block_table_prefix(sid, &table[..n_blocks])?;
                    let _ = n;
                }
            }
        }
        // ④ 回灌选中的宿主块(批)
        let mut staged = 0usize;
        if n_need > 0 {
            // **槽依赖**:回灌要用的槽可能正好是本轮刚提交、还没落地的下沉槽
            // (`plan_onload` 拿不到在飞槽 ⇒ Exhausted)。这里**先收口**在飞下沉:
            // 正确性优先 —— 否则整个 turn 会在 `ensure_for_len` 上响亮失败。
            // 分开发生(只有 in 没有 out 的边界)仍走重叠路。
            if self.pending_out.is_some() {
                rec_count("select.rec.drain_for_in", 1);
                self.drain_pending_out().await?;
            }
            let hashes: Vec<ChainHash> = need.iter().map(|(_, h)| *h).collect();
            // **S6**:盘上的块先读回宿主(与 phases.rs 同一口)
            let t_host = std::time::Instant::now();
            let bank = &mut self.store;
            let _ = crate::mem::ensure_host_resident(bank, &hashes).await?;
            rec_phase("select.rec.in_host", t_host);
            let t_plan = std::time::Instant::now();
            let (pieces, tbl) = {
                // diag-only(store-hook): 同上；仅诊断/选择层探针。
                let p = match self
                    .store
                    .onload_step(&hashes, owl_store::protocol::OnloadFeedback::Start)?
                {
                    owl_store::protocol::OnloadStep::Copy { plan } => plan,
                    owl_store::protocol::OnloadStep::Recover => {
                        return Err(ModelError::Msg(
                            "coverage recall: onload 槽位不足需要恢复".into(),
                        ));
                    }
                    owl_store::protocol::OnloadStep::Done { .. } => {
                        return Err(ModelError::EngineInvariant {
                            what: "onload_step(Start) 返回 Done".into(),
                        });
                    }
                };
                (p.pieces, p.table)
            };
            rec_phase("select.rec.in_plan", t_plan);
            rec_count("select.rec.in_blocks", need.len() as u64);
            let t_swap = std::time::Instant::now();
            let tbl = match self
                .device
                .swap_all_ranks(
                    self.store.store_facts()?.world.max(1),
                    owl_iface::contract::SwapDir::In,
                    &pieces,
                    tbl,
                )
                .await
            {
                Ok(t) => t,
                Err(e) => {
                    if let Err(ae) = self.store.onload_step(
                        &hashes,
                        owl_store::protocol::OnloadFeedback::SwapDone { outcome: None },
                    ) {
                        owl_shared::log_error!("store-rollback", "回滚再失败(原错误仍上抛):{ae}");
                    }
                    return Err(e);
                }
            };
            rec_phase("select.rec.in_swap", t_swap);
            let t_commit = std::time::Instant::now();
            let got = match self.store.onload_step(
                &hashes,
                owl_store::protocol::OnloadFeedback::SwapDone {
                    outcome: Some(tbl),
                },
            )? {
                owl_store::protocol::OnloadStep::Done { slots } => slots,
                _ => {
                    return Err(ModelError::EngineInvariant {
                        what: "onload_step(SwapDone) 未返回 Done".into(),
                    });
                }
            };
            rec_phase("select.rec.in_commit", t_commit);
            staged = got.len();
            // 槽写回表(同序:need 与 cs 同序)
            for ((i, _), slot) in need.iter().zip(&got) {
                table[*i] = *slot;
            }
            self.store
                .commit_block_table_prefix(sid, &table[..n_blocks])?;
        }
        Ok((n_sink, staged))
    }

    /// **GPU page-softmax 召回打分**(参照实现 `page_softmax_scores` 的设备版;
    /// 2026-10-28)。
    ///
    /// 语义 = `owl_store::score_blocks(ScoreMode::SoftmaxMean)`：
    ///
    /// ```text
    /// out[b] = (1/(L·hq)) · Σ_t Σ_h softmax_b( q̃[t,h]·mk[b,g(h)]·scale )
    /// ```
    ///
    /// 为什么必须上设备：softmax 非线性 ⇒ token/GQA 头**不可折叠** ⇒ host 侧
    /// 代价 `W×L×hq×nb×hd`（72k/2240 块 ≈ 4.4 s/边界，实测）。设备三段
    /// （`owl_kvscore_{logits,maxsum,acc}`）在同几何下 **≈11 ms/边界**
    /// （含对拍门 `page_softmax_parity`，逐块相对误差 3.6e-6）。
    ///
    /// 口径：q̃ 与 mean-K 都按**显式 FP16 操作数边界**上卡（参照实现同款），
    /// 点积在核内 f32 累加。
    pub(crate) async fn kvscore_softmax_gpu(
        dev: &mut crate::engine::RankDev<D>,
        index: &crate::kvmem::MeanKIndex,
        face: &crate::kvmem::QueryFace,
        cands: &[owl_store::ChainHash],
        gqa: &[u16],
    ) -> Result<Vec<f32>> {
        use owl_iface::contract::{Arg, Dtype, KernelSource, LaunchMsg};
        let (layers, hq, dim) = face.geometry();
        let kv_heads = index.kv_heads();
        let w = face.len();
        let nb = cands.len();
        if w == 0 || nb == 0 || dim == 0 || hq == 0 || layers == 0 || kv_heads == 0 {
            return Ok(vec![0.0f32; nb]);
        }
        if gqa.len() != hq {
            return Err(ModelError::Msg(format!(
                "GPU 打分:GQA 映射长 {} ≠ 查询头 {hq}",
                gqa.len()
            )));
        }
        let scale = 1.0f32 / (dim as f32).sqrt();
        let face_dev = dev.graphs.session.face_mut();

        // ① 设备缓冲（q/mk 逐层复用 ⇒ 一次分配、16 次 in-place 上传）
        let q_bytes: Vec<u8> = vec![0u8; w * hq * dim * 2];
        let q_b = face_dev
            .htod_async(Dtype::F16, &vec![w * hq * dim], &q_bytes, "kvscore.q")
            .await?;
        let mk_bytes: Vec<u8> = vec![0u8; nb * kv_heads * dim * 2];
        let mk_b = face_dev
            .htod_async(
                Dtype::F16,
                &vec![nb * kv_heads * dim],
                &mk_bytes,
                "kvscore.mk",
            )
            .await?;
        let gqa_u32: Vec<u32> = gqa.iter().map(|g| *g as u32).collect();
        let mut gqa_bytes = Vec::with_capacity(gqa_u32.len() * 4);
        for v in &gqa_u32 {
            gqa_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let gqa_b = face_dev
            .htod_async(Dtype::U32, &vec![gqa_u32.len()], &gqa_bytes, "kvscore.gqa")
            .await?;
        let z_b = face_dev
            .alloc_uninit(Dtype::F16, w * hq * nb, "kvscore.z")
            .await?;
        let ms_b = face_dev
            .alloc_uninit(Dtype::F32, w * hq * 2, "kvscore.ms")
            .await?;
        let out_bytes = vec![0u8; nb * 4];
        let out_b = face_dev
            .htod_async(Dtype::F32, &vec![nb], &out_bytes, "kvscore.out")
            .await?;

        let run: Result<()> = async {
            for l in 0..layers {
                // q̃ 第 l 层打包 `[w, hq, dim]`（f16）
                let mut qb = Vec::with_capacity(w * hq * dim * 2);
                for row in face.token_rows() {
                    for h in 0..hq {
                        let off = (l * hq + h) * dim;
                        for d in 0..dim {
                            qb.extend_from_slice(
                                &half::f16::from_f32(row[off + d]).to_bits().to_le_bytes(),
                            );
                        }
                    }
                }
                // mean-K 第 l 层打包 `[nb, hkv, dim]`（f16；未登记块补零）
                let mut mb = Vec::with_capacity(nb * kv_heads * dim * 2);
                for b in cands {
                    for g in 0..kv_heads {
                        match index.entry_at(*b, l, g) {
                            Some(row) => {
                                for v in row {
                                    mb.extend_from_slice(&v.to_le_bytes());
                                }
                            }
                            None => mb.extend_from_slice(&vec![0u8; dim * 2]),
                        }
                    }
                }
                // 逐层 **就地** 改写 q/mk（`htod_batch` = pinned + upload，同流保序）
                dev.graphs
                    .session
                    .face_mut()
                    .htod_batch(&[(&q_b, 0, &qb), (&mk_b, 0, &mb)])
                    .await?;
                let (w_i, hq_i, hkv_i, hd_i, nb_i) =
                    (w as i32, hq as i32, kv_heads as i32, dim as i32, nb as i32);
                let layers_i = layers as i32;
                // ① logits（块瓦片 × kv 头）
                let mut msg = LaunchMsg {
                    kernel: KernelSource {
                        name: "owl_kvscore_logits_f16".to_string(),
                        source: owl_models::kernel::source("owl_kvscore_logits_f16").to_string(),
                    },
                    args: vec![
                        Arg::block(q_b.id, Dtype::F16, 2),
                        Arg::block(mk_b.id, Dtype::F16, 2),
                        Arg::block(gqa_b.id, Dtype::U32, 1),
                        Arg::I32(w_i),
                        Arg::I32(hq_i),
                        Arg::I32(hkv_i),
                        Arg::I32(hd_i),
                        Arg::I32(nb_i),
                        Arg::F32(scale),
                        Arg::block(z_b.id, Dtype::F16, 2),
                    ],
                    grid: (nb.div_ceil(32) as u32, kv_heads as u32, 1),
                    block: (256, 1, 1),
                    shared_mem: (32 * dim * 2) as u32,
                    out_elems: w * hq * nb,
                };
                let got = dev.graphs.session.face_mut().launch(msg).await?;
                if got.id != z_b.id {
                    return Err(ModelError::Msg("kvscore:logits 回执块不符".into()));
                }
                // ② 逐 (t,h) max/Σexp
                msg = LaunchMsg {
                    kernel: KernelSource {
                        name: "owl_kvscore_maxsum".to_string(),
                        source: owl_models::kernel::source("owl_kvscore_maxsum").to_string(),
                    },
                    args: vec![
                        Arg::block(z_b.id, Dtype::F16, 2),
                        Arg::I32(w_i),
                        Arg::I32(hq_i),
                        Arg::I32(nb_i),
                        Arg::block(ms_b.id, Dtype::F32, 2),
                    ],
                    grid: (w as u32, hq as u32, 1),
                    block: (256, 1, 1),
                    shared_mem: 0,
                    out_elems: w * hq * 2,
                };
                let got = dev.graphs.session.face_mut().launch(msg).await?;
                if got.id != ms_b.id {
                    return Err(ModelError::Msg("kvscore:maxsum 回执块不符".into()));
                }
                // ③ 逐块累加（t 分片 ⇒ 原子合并）
                msg = LaunchMsg {
                    kernel: KernelSource {
                        name: "owl_kvscore_acc".to_string(),
                        source: owl_models::kernel::source("owl_kvscore_acc").to_string(),
                    },
                    args: vec![
                        Arg::block(z_b.id, Dtype::F16, 2),
                        Arg::block(ms_b.id, Dtype::F32, 2),
                        Arg::I32(w_i),
                        Arg::I32(hq_i),
                        Arg::I32(nb_i),
                        Arg::I32(layers_i),
                        Arg::block(out_b.id, Dtype::F32, 2),
                    ],
                    grid: (nb.div_ceil(32) as u32, 8, 1),
                    block: (128, 1, 1),
                    shared_mem: 0,
                    out_elems: nb,
                };
                let got = dev.graphs.session.face_mut().launch(msg).await?;
                if got.id != out_b.id {
                    return Err(ModelError::Msg("kvscore:acc 回执块不符".into()));
                }
            }
            Ok(())
        }
        .await;

        let mut bytes = vec![0u8; nb * 4];
        let dtoh = dev.graphs.session.face_mut().dtoh(&out_b, &mut bytes).await;
        let free = dev
            .graphs
            .session
            .face_mut()
            .free(&[q_b.id, mk_b.id, gqa_b.id, z_b.id, ms_b.id, out_b.id])
            .await;
        run?;
        dtoh?;
        free?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// **调试探针**:读一页 K(第一层)的字节哈希(视图页内容校验)。
    ///
    /// 只在 `probes.dflash_probe` 的末边界调用;不参与生产路径。
    pub(crate) async fn probe_view_page_hash(&mut self, page_id: usize, tag: &str) -> Result<u64> {
        let d = &self.device.dev.pool.geom.dims;
        let page = self.device.page1();
        // INT8 的 K/V 都是 1B/elem（V 是 token-major int8）；
        // 沿用 f16 的 2B 会把页偏移算成两倍 ⇒ 探针取页直接越界。
        let esize = if self.device.is_fp8() || self.device.is_int8() {
            1
        } else {
            d.dtype.size_bytes()
        };
        let n = d.hkv * d.hd * esize * page;
        let caches = self.device.dev.pool.kv_caches();
        let face = self.device.dev.graphs.session.face_mut();
        let scratch = face
            .alloc(
                owl_iface::contract::Dtype::U32,
                n / 4,
                &format!("probe.view_page.{tag}"),
            )
            .await?;
        let mut h: u64 = 0xcbf29ce484222325;
        for (k, v) in caches {
            for leaf in [k, v] {
                let pool_id = match leaf.op() {
                    owl_models::ops::Op::Block { id } => *id,
                    _ => continue,
                };
                let src = owl_iface::contract::Bytes::new(
                    pool_id,
                    n / 4,
                    owl_iface::contract::Dtype::U32,
                    0,
                );
                face.copy_block_at(&src, page_id * n, &scratch, 0, n)
                    .await?;
                let mut buf = vec![0u8; n];
                face.dtoh(&scratch, &mut buf).await?;
                for b in buf {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
        }
        if let Err(e) = face.free(&[scratch.id]).await {
            owl_shared::log_warn!("executor", "释放临时 scratch 失败（继续收尾）: {e}");
        }
        Ok(h)
    }

    /// **① 池内 post-RoPE K(与可选 V)回读**(S6b;采样档才调)。
    ///
    /// 一条 `dtoh_batch` 读完所有 (层, 页):原实现每 (层,页) 一次同步往返
    /// (27B/8192 tok = 4096 次/边界 ⇒ 20s+);宿主占位块直接跳过(部分驻留)。
    ///
    /// 返回 `(k_post, v_post)`,布局 = `[层][token × head × dim]`(V 仅方案对照档)。
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn read_pool_kv(
        &mut self,
        layers: usize,
        hkv: usize,
        hd: usize,
        page: usize,
        ctx_tokens: usize,
        n_blocks: usize,
        bt: &[u32],
        want_scheme: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let mut k_post: Vec<Vec<f32>> = vec![vec![0.0f32; ctx_tokens * hkv * hd]; layers];
        let t_mass = std::time::Instant::now();
        // 格式/行解码走 `KvPageCodec` 多态；K 与 V 的布局差异封在 codec 内。
        let codec = crate::sched::KvPageFormat::of_pool(self.device.kv_dtype()).codec();
        let k_scale_elems = codec.k_scale_elems(page, hkv);
        let v_scale_elems = codec.v_scale_elems(page, hkv);
        let k_scale_bytes = k_scale_elems * std::mem::size_of::<u16>();
        let v_scale_bytes = v_scale_elems * std::mem::size_of::<u16>();
        let page_bytes = codec.page_bytes(page, hkv, hd);
        let mut v_post: Vec<Vec<f32>> = if want_scheme {
            vec![vec![0.0f32; ctx_tokens * hkv * hd]; layers]
        } else {
            Vec::new()
        };
        let host_skipped = bt
            .iter()
            .take(n_blocks)
            .filter(|p| owl_store::protocol::is_host_placeholder(**p))
            .count();
        let mut pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> = Vec::new();
        let mut scale_pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> = Vec::new();
        for kv in self.device.dev.pool.kvs().iter().take(layers) {
            for phys in bt.iter().take(n_blocks) {
                if owl_store::protocol::is_host_placeholder(*phys) {
                    continue;
                }
                let off = (*phys as usize) * page_bytes;
                pieces.push((&kv.k_cache.0, off, page_bytes));
                if want_scheme {
                    pieces.push((&kv.v_cache.0, off, page_bytes));
                }
                if k_scale_bytes > 0 {
                    let Some(int8) = kv.int8.as_ref() else {
                        return Err(owl_iface::contract::ModelError::Msg(
                            "覆盖率回读:INT8 池缺 K scale 平面".into(),
                        ));
                    };
                    let soff = (*phys as usize) * k_scale_bytes;
                    scale_pieces.push((&int8.k_scale.0, soff, k_scale_bytes));
                    if want_scheme {
                        let Some(int8) = kv.int8.as_ref() else {
                            return Err(owl_iface::contract::ModelError::Msg(
                                "覆盖率回读:INT8 池缺 V scale 平面".into(),
                            ));
                        };
                        let soff = (*phys as usize) * v_scale_bytes;
                        scale_pieces.push((&int8.v_scale.0, soff, v_scale_bytes));
                    }
                }
            }
        }
        let all = {
            let face = self.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&pieces).await?
        };
        let scale_all = if scale_pieces.is_empty() {
            Vec::new()
        } else {
            let face = self.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&scale_pieces).await?
        };
        let scale_f32: Vec<f32> = scale_all
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let mut cursor = 0usize;
        let mut scale_cursor = 0usize;
        for (li, _kv) in self.device.dev.pool.kvs().iter().enumerate().take(layers) {
            let dst = &mut k_post[li];
            let mut vdst = if want_scheme {
                v_post.get_mut(li)
            } else {
                None
            };
            for (lb, phys) in bt.iter().take(n_blocks).enumerate() {
                if owl_store::protocol::is_host_placeholder(*phys) {
                    continue;
                }
                let _ = lb;
                let kbuf = &all[cursor..cursor + page_bytes];
                cursor += page_bytes;
                let vbuf = if want_scheme {
                    let b = &all[cursor..cursor + page_bytes];
                    cursor += page_bytes;
                    Some(b)
                } else {
                    None
                };
                let (ks, vs) = if want_scheme {
                    let k = &scale_f32[scale_cursor..scale_cursor + k_scale_elems];
                    scale_cursor += k_scale_elems;
                    let v = &scale_f32[scale_cursor..scale_cursor + v_scale_elems];
                    scale_cursor += v_scale_elems;
                    (k, v)
                } else {
                    let k = &scale_f32[scale_cursor..scale_cursor + k_scale_elems];
                    scale_cursor += k_scale_elems;
                    (k, &[][..])
                };
                let scale = crate::sched::KvRowScale { k: ks, v: vs };
                let mut krow = vec![0.0f32; hd];
                let mut vrow = vec![0.0f32; hd];
                for p in 0..page {
                    let tok = lb * page + p;
                    for h in 0..hkv {
                        let off = (tok * hkv + h) * hd;
                        codec.k_row(kbuf, &scale, p, h, hkv, hd, &mut krow)?;
                        dst[off..off + hd].copy_from_slice(&krow);
                        if let (Some(v), Some(vb)) = (vdst.as_deref_mut(), vbuf) {
                            codec.v_row(vb, &scale, p, h, hkv, hd, &mut vrow)?;
                            v[off..off + hd].copy_from_slice(&vrow);
                        }
                    }
                }
            }
        }
        if host_skipped > 0 {
            owl_shared::log_info!(
                "cov-probe",
                "覆盖率读数口径:{host_skipped}/{n_blocks} 块在宿主(部分驻留)⇒ 真实质量/方案对照只覆盖设备驻留子集"
            );
        }
        self.telemetry
            .sel
            .note_mass(t_mass.elapsed().as_secs_f64() * 1000.0);

        Ok((k_post, v_post))
    }
}
