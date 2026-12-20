//! 双 turn 合批 spec（批 verify + stage）。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块 `exec::spec`。

#![allow(clippy::needless_range_loop)] // 页/维度序循环：下标同时是坐标，zip 会藏住对应关系
use super::*;

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// **多路 target verify**（M2）：一次 T=W·(depth+1) 前向（W = `preps.len()`，
    /// 必须等于一张已捕获的批宽）。
    ///
    /// 输入：各路 prepare 后的 block/pos/GDN 行；页表按行平铺。
    /// 图 = `spec_batch_verify`（v2 seq 臂；无 FI/XQA），输出留在图输出槽，
    /// 由 `stage_batch_turn` 逐 turn 拷回单 verify 图后走既有 finish。
    pub(crate) async fn verify_round_batch(
        &mut self,
        preps: &[&SpecPrepared],
        depth: usize,
    ) -> Result<std::time::Duration> {
        let width = preps.len();
        if width < 1 || self.device.dev.graphs.spec_batch_verify(width).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!("batch spec 宽度 {width} 无图（调度门应拦住）"),
            });
        }
        let rows_per = depth + 1;
        let total_rows = rows_per * preps.len();
        let page = self.device.page1();
        let nb = self.device.pool_nb();
        // **FI 面**(M2b):批图若带 FI 四件套槽,本轮必须写**逐序列**表
        // (`q_cu`/`indptr`/`last_len`/`indices`)+ 由引擎刷当轮真表。
        // 槽看**图**(拓扑事实),不看旋钮。
        // 门 = **槽在场** ∧ **臂在场**(与单 turn `fi_slots_on` 同律:槽恒在,
        // 但 v2 臂下 FI 面没人消费 —— 刷表/tables 都属白付)。
        let fi_on = self.boot.cfg.knobs.env.attn.verify_arm.uses_fi()
            && self
                .device
                .dev
                .graphs
                .spec_batch_verify(width)
                .map(|g| g.has_input("fi_q_cu"))
                .unwrap_or(false);
        let fi_q_cu: Vec<f32>;
        let mut fi_indptr: Vec<f32> = Vec::new();
        let mut fi_pages_cum: Vec<f32> = Vec::new();
        let mut fi_last_len: Vec<f32> = Vec::new();
        let mut fi_indices: Vec<f32> = Vec::new();
        // 逐序列 (rows, ctx tokens) —— plan 规格的唯一来源
        let mut fi_seqs: Vec<(usize, usize)> = Vec::with_capacity(preps.len());
        let mut ids = Vec::with_capacity(total_rows);
        let mut pos = Vec::with_capacity(total_rows);
        let mut slots = Vec::with_capacity(total_rows);
        let mut lens = Vec::with_capacity(total_rows);
        let mut gdn_slot = Vec::with_capacity(preps.len());
        let mut gdn_cu = Vec::with_capacity(preps.len() + 1);
        let mut bt8 = Vec::with_capacity(total_rows * nb);
        gdn_cu.push(0.0);
        for (i, p) in preps.iter().copied().enumerate() {
            let gdn_slot_for_row = p.gdn_slot;
            if p.block.len() != rows_per {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "batch spec block 长 {} != depth+1 {}",
                        p.block.len(),
                        rows_per
                    ),
                });
            }
            let chain = self.store.session_view(p.sid)?.block_table.to_vec();
            let need = (p.pos + rows_per).div_ceil(page).max(1);
            if chain.len() < need {
                return Err(ModelError::Msg(format!(
                    "batch spec 页链 {} 页 < 本块需要 {need} 页（pos={} rows={rows_per}）",
                    chain.len(),
                    p.pos
                )));
            }
            if chain[..need].contains(&crate::sched::PENDING_LOAD_PLACEHOLDER) {
                return Err(ModelError::Msg(
                    "batch spec 不支持宿主占位页链（视图档/缓存命中回落单 turn）".into(),
                ));
            }
            for i in 0..rows_per {
                let at = p.pos + i;
                ids.push(p.block[i] as f32);
                pos.push((p.pos as i64 + p.rope_delta + i as i64) as f32);
                slots.push((chain[at / page] * page as u32 + (at % page) as u32) as f32);
                lens.push((at + 1) as f32);
            }
            // 每行一条会话页链（与单 verify 的 bt8 同布局）
            for _ in 0..rows_per {
                for j in 0..nb {
                    bt8.push(chain.get(j).copied().unwrap_or(0) as f32);
                }
            }
            if fi_on {
                // FI:页链**拼接**(`indices[indptr[b-1]..]` 是本序列的链),
                // 与单 verify 的 `fi_indices`/`fi_indptr` 同口径 —— 只是逐序列
                // 追加,而不是整链覆盖。
                if fi_indices.len() + need > nb {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "批 verify FI 页表容量不足:已用 {} + 本路 {need} > 池 {nb}",
                            fi_indices.len()
                        ),
                    });
                }
                let ctx_i = p.pos + rows_per;
                for j in 0..need {
                    fi_indices.push(f32::from_bits(chain[j]));
                }
                // 末页有效 token 数(核按 `(nb_i-1)·page + last_len_i` 算 kv_len)
                let ll = ctx_i - (need - 1) * page;
                fi_last_len.push(f32::from_bits(ll as u32));
                fi_pages_cum.push(f32::from_bits(fi_indices.len() as u32));
                fi_seqs.push((rows_per, ctx_i));
            }
            gdn_slot.push(gdn_slot_for_row as f32);
            // cu_seqlens 是**前缀和**：第 i 路终点 = (i+1)·rows_per。
            // 旧实现用 `gdn_cu.len() * rows_per`，两路时得到 [0,16,24]
            // （首路吞掉两路、次路越界），是 M2 第二路 target 漂移的根因。
            gdn_cu.push(((i + 1) * rows_per) as f32);
        }
        debug_assert_eq!(gdn_cu.first().copied(), Some(0.0));
        debug_assert_eq!(gdn_cu.last().copied(), Some(total_rows as f32));
        let mut ins: Vec<(&str, &[f32])> = vec![
            ("ids", &ids),
            ("pos", &pos),
            ("kv_slots", &slots),
            ("kv_lens", &lens),
            ("gdn_slot", &gdn_slot),
            ("gdn_cu", &gdn_cu),
            ("bt8", &bt8),
        ];
        // **W=1 的批 verify 图消费设备端全局惩罚槽**（2026-12-18）：与单 turn
        // verify 同源；W>1 图上层已把 `use_cand` 关掉（槽 init 中性即可）。
        let (pen_scalars_v, pen_rep_bits_v, pen_out_bits_v, pen_out_counts_v, pen_drafts_v) =
            if width == 1
                && self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify(1)
                    .is_some_and(|g| g.has_input("pen_scalars"))
            {
                let vocab_full = self.device.dev.boot.model.vocab_size();
                let (active, vals) = {
                    let act = self.ingress.active_turn_mut()?;
                    let active = act.sampler_on && act.sampler.has_penalties();
                    if active {
                        let vals = act.spec.penalty.build_slots(
                            act.sampler_on,
                            &act.sampler,
                            &act.prompt_ids,
                            &act.out,
                            vocab_full,
                        );
                        (
                            true,
                            (
                                vals.scalars,
                                vals.rep_bits.unwrap_or_default(),
                                vals.out_bits.unwrap_or_default(),
                                vals.out_counts.unwrap_or_default(),
                            ),
                        )
                    } else {
                        (false, (vec![1.0, 0.0, 0.0], Vec::new(), Vec::new(), Vec::new()))
                    }
                };
                let drafts = if active {
                    let slot_len = self
                        .device
                        .dev
                        .graphs
                        .spec_batch_verify(1)
                        .and_then(|g| g.input_len("pen_drafts"))
                        .unwrap_or(0);
                    let mut v = vec![0.0f32; slot_len];
                    for (i, &t) in preps[0].block.iter().skip(1).take(slot_len).enumerate() {
                        v[i] = f32::from_bits(t);
                    }
                    v
                } else {
                    Vec::new()
                };
                (vals.0, vals.1, vals.2, vals.3, drafts)
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
        if !pen_scalars_v.is_empty() {
            ins.push(("pen_scalars", pen_scalars_v.as_slice()));
            if !pen_rep_bits_v.is_empty() {
                ins.push(("pen_rep_bits", pen_rep_bits_v.as_slice()));
            }
            if !pen_out_bits_v.is_empty() {
                ins.push(("pen_out_bits", pen_out_bits_v.as_slice()));
            }
            if !pen_out_counts_v.is_empty() {
                ins.push(("pen_out_counts", pen_out_counts_v.as_slice()));
            }
            if !pen_drafts_v.is_empty() {
                ins.push(("pen_drafts", pen_drafts_v.as_slice()));
            }
        }
        let fi_spec = if fi_on {
            // 页表尾部补 0 到池宽(`fi_indices` 槽恒为 `nb` 项;kv_len 限界不读尾巴)
            fi_indices.resize(nb, 0.0);
            let mut q_cu = Vec::with_capacity(preps.len() + 1);
            q_cu.push(0.0);
            for (i, &(rows, _)) in fi_seqs.iter().enumerate() {
                q_cu.push(((i + 1) * rows) as f32);
            }
            fi_indptr.push(0.0);
            fi_indptr.extend_from_slice(&fi_pages_cum);
            debug_assert_eq!(*q_cu.last().unwrap() as usize, total_rows);
            fi_q_cu = q_cu;
            ins.push(("fi_q_cu", &fi_q_cu));
            ins.push(("fi_indices", &fi_indices));
            ins.push(("fi_indptr", &fi_indptr));
            ins.push(("fi_last_len", &fi_last_len));
            // 与 verify 单图同律:有滑窗层 ⇒ 滑窗 class 的表
            let wl = if self.device.dev.pool.kv_has_swa() && self.device.dev.pool.swa_window() > 0 {
                self.device.dev.pool.swa_window() as i32 - 1
            } else {
                -1
            };
            Some(self.device.dev.pool.fi_plan_spec_batch(&fi_seqs, wl)?)
        } else {
            None
        };
        let t_v = std::time::Instant::now();
        let t_fi = std::time::Instant::now();
        // **FI 表刷新先于入队**(与单 turn `verify_dev` 同律与同序):两 rank 各自
        // 刷自己的图账本,必须 `join2` 并发(单边先行 = 对端 AR 撞自旋)。
        if let Some(spec) = fi_spec {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match peer {
                None => dev.batch_verify_plan_sync(spec, width).await?,
                Some(p) => {
                    let (r0, r1) = crate::utils::join2(
                        dev.batch_verify_plan_sync(spec, width),
                        p.batch_verify_plan_sync(spec, width),
                    )
                    .await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::utils::mrec(&format!("spec.batch.verify.fi.w{width}"), t_fi.elapsed());
        let t_step = std::time::Instant::now();
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match peer {
                None => {
                    dev.graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "spec batch verify 图缺席（调度门失守）".into(),
                        })?
                        .step(&ins)
                        .await?;
                }
                Some(p) => {
                    let g0 = dev.graphs.spec_batch_verify_mut(width).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: "spec batch verify 图缺席（rank0）".into(),
                        }
                    })?;
                    let g1 = p.graphs.spec_batch_verify_mut(width).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: "spec batch verify 图缺席（rank1）".into(),
                        }
                    })?;
                    let (r0, r1) = crate::utils::join2(g0.step(&ins), g1.step(&ins)).await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::utils::mrec(
            &format!("spec.batch.verify.step.w{width}"),
            t_step.elapsed(),
        );
        let t_sync = std::time::Instant::now();
        // 图输出 → 后续 D2D 拷贝：先排干本相位，避免跨 face 竞争。
        //
        // ★ **两 rank 必须并发排干（2026-11-26 定谳）**：旧实现是「rank0 sync
        // → 等回执 → rank1 sync」的**单边先行**形态。TP 档下 rank0 的排干会
        // 卡在批图的 allreduce 上（等对端参与），而 rank1 的排干还没发出 ——
        // 与 `mirror2` 头部注明的纪律（"单边先行会让对端 AR 撞自旋超时"）同源。
        // 实测：`probes.m2_diag_verify`（读两 rank hid，天然把两边拉齐）单独
        // 打开即可让 TP2 合批文本恢复连贯；仅本 rank 的 D2H 哨兵无效。
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match peer {
                None => {
                    dev.graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "spec batch verify 图自毁".into(),
                        })?
                        .face_mut()
                        .sync()
                        .await?;
                }
                Some(p) => {
                    let g0 = dev.graphs.spec_batch_verify_mut(width).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: "spec batch verify 图自毁(rank0)".into(),
                        }
                    })?;
                    let g1 = p.graphs.spec_batch_verify_mut(width).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: "spec batch verify 图自毁(rank1)".into(),
                        }
                    })?;
                    let (r0, r1) =
                        crate::utils::join2(g0.face_mut().sync(), g1.face_mut().sync()).await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::utils::mrec(
            &format!("spec.batch.verify.sync.w{width}"),
            t_sync.elapsed(),
        );
        mrec("spec.verify.batch", t_v.elapsed());
        Ok(t_v.elapsed())
    }

    /// **批 verify → 逐路单 verify 图槽（一次搬完两路）**，返回逐路 `SpecVerify`。
    ///
    /// 合并的理由（2026-11-27 实测）：单路 stage 实测 1.7ms，其中字节数只占零头
    /// （hid+5 taps+128 记录 ≈ 1.5MB），大头是**每条 `copy_batch` 之后的跨 face
    /// 排干**（旧实现每路 2 次 sync × 2 rank = 4 次，两路 8 次全串行）。两路合并 ⇒
    /// 每 rank 一条 `copy_batch`、一次 session 排干、一次逐 ring 的 verify 面排干
    /// （两 rank 用 `join2` 并发），`tok` 槽也只读一次。
    ///
    /// **不搬 `logits`（贪心档）**：8 行 × 词表 = 2.4MB/路 的 D2D 纯属白搬 ——
    /// 贪心档的 id 由批图 `tok` 槽（16 行 argmax）给出；采样档（且不走候选面）
    /// 才需要完整分布，这时才把 `logits` 列进搬运表。
    pub(crate) async fn stage_batch_all(
        &mut self,
        preps: &[&SpecPrepared],
        depth: usize,
        elapsed: std::time::Duration,
    ) -> Result<Vec<SpecVerify>> {
        let rows_per = depth + 1;
        let width = preps.len();
        let total_rows = rows_per * width;
        let n_records = self.device.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
        // **记录不搬**（2026-11-27）：直折图把记录槽直接绑在**同宽**批图 `r{i}` 上，
        // fold 用 `cu=[turn·rows_per, …]` 折本 turn 那一段 ⇒ 每轮省数百条 D2D。
        // 直折图缺席时退回"搬记录 + 本 ring fold 图"（旧路，正确性等价）。
        let direct_rec = self.device.dev.graphs.has_fold_batch(width);
        // **批路径不再需要 verify_ring**（S3）：DFlash2 的 tap 走 propose
        // 输入槽、records 走 `fold_batch`（直折）、logits/cand 直读批图；
        // 只有 MTP 的 propose 还读 `hid`（它按 depth 绑 verify 图）。
        let is_dflash2 = self.device.dev.spec_rt.mode == crate::spec::SpecMode::DFlash2;
        let mut names: Vec<String> = if is_dflash2 {
            Vec::new()
        } else {
            vec!["hid".into()]
        };
        if !direct_rec {
            for i in 0..n_records {
                names.push(format!("r{i}"));
            }
        }
        let want_logits: Vec<bool> = preps.iter().map(|p| p.sampler_on && !p.use_cand).collect();
        // 是否仍需要 slot-0 verify 面（只有 MTP 的 hid 拷贝；DFlash2 为 false）。
        let need_vg = !names.is_empty() || !direct_rec;
        // **按 rank 建搬运表**：块 id 嵌 ledger（rank 维），跨 rank 复用会
        // `[copyb-dst-arg] 跨账本块`。dst = 本 ring 自己的 verify 图输出槽
        //（slot 0 = `verify`，其余 = `verify_ring`）⇒ 天然隔离，无需结果缓冲。
        let build = |graphs: &crate::graph::GraphFleet<D>| -> Result<Vec<_>> {
            let bg =
                graphs
                    .spec_batch_verify(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "batch verify 图缺席(stage)".into(),
                    })?;
            let mut copies = Vec::new();
            for (ti, p) in preps.iter().enumerate() {
                let vg = if need_vg {
                    Some(graphs.verify_slot(depth, 0).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: "单 verify 图缺席(stage)".to_string(),
                        }
                    })?)
                } else {
                    None
                };
                let row_names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                for name in row_names {
                    let Some(vg) = vg else { continue };
                    let (Some(src), Some(dst)) = (bg.output_block(name), vg.output_block(name))
                    else {
                        continue;
                    };
                    // **行组布局契约**（S2）：区间由声明面给出，禁止手推
                    // `ti·rows·row_bytes`（cand 块主序会跨块）。
                    let src_ranges =
                        bg.output_row_ranges(name, ti * rows_per, rows_per, total_rows)?;
                    let dst_ranges = vg.output_row_ranges(name, 0, rows_per, rows_per)?;
                    if src_ranges.len() != dst_ranges.len() {
                        return Err(ModelError::EngineInvariant {
                            what: format!(
                                "batch verify 输出 {name} 布局不一致:src {} 段 / dst {} 段",
                                src_ranges.len(),
                                dst_ranges.len()
                            ),
                        });
                    }
                    for ((so, sl), (do_, dl)) in src_ranges.iter().zip(dst_ranges.iter()) {
                        if sl != dl {
                            return Err(ModelError::EngineInvariant {
                                what: format!(
                                    "batch verify 输出 {name} 段长不一致:src {sl} / dst {dl}"
                                ),
                            });
                        }
                        copies.push((
                            owl_iface::contract::Bytes::new(src.id, 0, Dtype::F32, 1),
                            *so,
                            owl_iface::contract::Bytes::new(dst.id, 0, Dtype::F32, 1),
                            *do_,
                            *sl,
                        ));
                    }
                }
                // **S3**：tap 直接进本 ring propose 图的**输入槽**（不再经
                // verify_ring 中转）。批图 tap 是 Rows 布局 ⇒ 行组一段连续字节。
                if let Some(dg) = graphs.dflash_for(p.gdn_slot) {
                    for i in 0..5 {
                        let name = format!("tap{i}");
                        let (Some(src), Some(dst)) =
                            (bg.output_block(&name), dg.input_block(&name))
                        else {
                            continue;
                        };
                        let esz = bg.output_dtype(&name).unwrap_or(Dtype::F16).size_bytes();
                        let ranges =
                            bg.output_row_ranges(&name, ti * rows_per, rows_per, total_rows)?;
                        let total_bytes: usize = ranges.iter().map(|r| r.1).sum();
                        let want_bytes = dg.input_len(&name).unwrap_or(0) * esz;
                        if total_bytes != want_bytes {
                            return Err(ModelError::EngineInvariant {
                                what: format!(
                                    "propose 输入槽 {name} 尺寸不符:{total_bytes}B ≠ {want_bytes}B"
                                ),
                            });
                        }
                        let mut doff = 0usize;
                        for (so, sl) in ranges {
                            copies.push((
                                owl_iface::contract::Bytes::new(src.id, 0, Dtype::F32, 1),
                                so,
                                owl_iface::contract::Bytes::new(dst.id, 0, Dtype::F32, 1),
                                doff,
                                sl,
                            ));
                            doff += sl;
                        }
                    }
                }
            }
            Ok(copies)
        };
        let t_build = std::time::Instant::now();
        let c0 = build(&self.device.dev.graphs)?;
        let c1 = match self.device.peer.as_mut() {
            Some(p) => Some(build(&p.graphs)?),
            None => None,
        };
        let d_build = t_build.elapsed();
        let t_copy = std::time::Instant::now();
        // S3 清理：per-ring verify 图已删；只有 MTP 的 hid 拷贝需要排干 slot-0
        // verify 面（DFlash2 的 tap 目标已是 propose 输入槽，propose 前有全局排干）。
        let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
        match peer {
            None => {
                dev.graphs.session.face_mut().copy_batch(&c0).await?;
                dev.graphs.session.face_mut().sync().await?;
                if need_vg {
                    if let Some(vg) = dev.graphs.verify_slot_mut(depth, 0) {
                        vg.face_mut().sync().await?;
                    }
                }
            }
            Some(p) => {
                let c1 = c1.unwrap_or_default();
                let (r0, r1) = crate::utils::join2(
                    async {
                        dev.graphs.session.face_mut().copy_batch(&c0).await?;
                        dev.graphs.session.face_mut().sync().await?;
                        if need_vg {
                            if let Some(vg) = dev.graphs.verify_slot_mut(depth, 0) {
                                vg.face_mut().sync().await?;
                            }
                        }
                        Ok::<(), ModelError>(())
                    },
                    async {
                        p.graphs.session.face_mut().copy_batch(&c1).await?;
                        p.graphs.session.face_mut().sync().await?;
                        if need_vg {
                            if let Some(vg) = p.graphs.verify_slot_mut(depth, 0) {
                                vg.face_mut().sync().await?;
                            }
                        }
                        Ok::<(), ModelError>(())
                    },
                )
                .await;
                r1?;
                r0?;
            }
        }
        let d_copy = t_copy.elapsed();
        let head_split = self.device.head_split_active();
        let half_vocab = self.device.dev.boot.model.logits_vocab();
        // **贪心 ids 才需要 `tok`/`tokv`**（2026-11-28）：采样档（候选/整行）
        // 的接受走 p/q 抽样，`ids` 完全没人读 ⇒ 跳过 D2H（DFlash2 默认采样，
        // 每轮省 2–3 次同步读）。混合批里只要有一路贪心才读。
        let need_ids = preps.iter().any(|p| !p.sampler_on);
        let t_tok = std::time::Instant::now();
        // ── 贪心档：批图 `tok` 槽（W·rows 行 argmax）一次读完，逐路切片 ──
        let toks = if !head_split && need_ids {
            self.device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 图缺席(stage tok)".into(),
                })?
                .read_output_f32("tok")
                .await?
        } else {
            Vec::new()
        };
        let d_tok = t_tok.elapsed();
        // **词表切档（`tp_vocab_split`）的批收割**（2026-11-27）：批图与单
        // verify 图都只出**本 rank 半表** ⇒ 贪心读批图 `tokv`（max,idx）两 rank
        // 逐行合并；采样读两 rank 的 `logits` 逐行拼接（`concat_head_rows`）；
        // 候选读两 rank 的 `cand` 合并（peer 索引 + half）。未切档 = 原路
        // （零额外读，`tok`/`logits`/`cand` 都是全表）。
        let tokv_pair = if head_split && need_ids {
            let a = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 图缺席(stage tokv)".into(),
                })?
                .read_output_f32("tokv")
                .await?;
            let p = self
                .device
                .peer
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "词表切档批 verify 缺 peer（tokv 合并无对端）".into(),
                })?;
            let b = p
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "peer batch verify 图缺席(stage tokv)".into(),
                })?
                .read_output_f32("tokv")
                .await?;
            Some((a, b))
        } else {
            None
        };
        // **候选直读**（2026-11-27）：`cand` 布局 = `[值块 total_rows·K ‖ 索引块
        // total_rows·K]`（`topk32_of_logits` 的 merge 输出），**不是**行主序
        // ⇒ 不能按 `ti·rows_per·row_bytes` 连续搬运。这里直读批图一次，
        // 逐 turn 用 `cand_row_block` 切两个行块（值块 + 索引块）。
        let want_cand = preps.iter().any(|p| p.use_cand);
        let cand_pair = if want_cand {
            let a = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 图缺席(stage cand)".into(),
                })?
                .read_output_f32("cand")
                .await?;
            let b = if head_split {
                let p = self
                    .device
                    .peer
                    .as_mut()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "词表切档批 verify 缺 peer（cand 合并无对端）".into(),
                    })?;
                Some(
                    p.graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "peer batch verify 图缺席(stage cand)".into(),
                        })?
                        .read_output_f32("cand")
                        .await?,
                )
            } else {
                None
            };
            Some((a, b))
        } else {
            None
        };
        // **整行 logits 直读**（S3）：采样档（`want_logits`，未走候选）不再把
        // 批图 logits 拷进 verify_ring，而是**读一次批图全量**、逐 turn 按行组
        // 切片（`Rows` 布局）。词表切档时两 rank 各自半表，切片后逐行拼接。
        let want_logits_any = want_logits.iter().any(|&b| b);
        let logits_pair = if want_logits_any {
            let a = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 图缺席(stage logits)".into(),
                })?
                .read_output_f32("logits")
                .await?;
            let b = if head_split {
                let p = self
                    .device
                    .peer
                    .as_mut()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "词表切档批 verify 缺 peer（logits 拼接无对端）".into(),
                    })?;
                Some(
                    p.graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "peer batch verify 图缺席(stage logits)".into(),
                        })?
                        .read_output_f32("logits")
                        .await?,
                )
            } else {
                None
            };
            Some((a, b))
        } else {
            None
        };
        // 每 turn 从候选全量里切出**本行组**的两个块（值 ‖ 索引），拼成
        // `[2·rows_per·K]` 供 `parse_local_cands`/`merge_sample_cands` 消费。
        let t_asm = std::time::Instant::now();
        let vocab = self.device.dev.boot.model.vocab_size();
        let mut out = Vec::with_capacity(preps.len());
        // 采样档的整行分布（每路一份，逐路取用）
        let mut pending_logits: Option<Vec<f32>> = None;
        for (ti, p) in preps.iter().enumerate() {
            let _ring = p.gdn_slot;
            let lo = ti * rows_per;
            let ids: Vec<u32> = if p.sampler_on && want_logits[ti] {
                // 采样档：整行分布**从批图行组直读**（S3；不再拷 verify_ring）。
                let (a_all, b_all) =
                    logits_pair
                        .as_ref()
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "batch verify logits 未回读（want_logits 门/槽不一致）".into(),
                        })?;
                let v = half_vocab.max(1);
                let lo = ti * rows_per * v;
                let hi = lo + rows_per * v;
                if a_all.len() < hi {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "batch verify logits 槽 {} < 行区间 [{lo}, {hi})",
                            a_all.len()
                        ),
                    });
                }
                let logits = if head_split {
                    let b_all = b_all.as_ref().ok_or_else(|| ModelError::EngineInvariant {
                        what: "词表切档批 verify 缺 peer logits".into(),
                    })?;
                    if b_all.len() < hi {
                        return Err(ModelError::EngineInvariant {
                            what: format!(
                                "peer batch verify logits 槽 {} < 行区间 [{lo}, {hi})",
                                b_all.len()
                            ),
                        });
                    }
                    crate::sampling::concat_head_rows(&a_all[lo..hi], &b_all[lo..hi], v)?
                } else {
                    a_all[lo..hi].to_vec()
                };
                if logits.len() < rows_per * vocab {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "batch verify logits 槽 {} < {}×{}",
                            logits.len(),
                            rows_per,
                            vocab
                        ),
                    });
                }
                pending_logits = Some(logits);
                // 采样档不需要 ids（接受走 p/q 抽样）⇒ 不再做 8×词表 argmax。
                Vec::new()
            } else if p.sampler_on {
                // 候选式采样（use_cand）：ids 无人消费。
                Vec::new()
            } else if let Some((a, b)) = &tokv_pair {
                // 词表切档贪心：批图 `tokv` 两 rank 逐行比 (max, idx)，peer 索引
                // 是半表域 ⇒ 全局 id = 局部 id + half。
                let merged = dist_argmax_merge(a, b, half_vocab)?;
                if merged.len() < lo + rows_per {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "batch verify tokv 槽 {} < 行区间 [{lo}, {})",
                            merged.len(),
                            lo + rows_per
                        ),
                    });
                }
                merged[lo..lo + rows_per]
                    .iter()
                    .map(|x| *x as u32)
                    .collect()
            } else {
                if toks.len() < lo + rows_per {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "batch verify tok 槽 {} < 行区间 [{lo}, {})",
                            toks.len(),
                            lo + rows_per
                        ),
                    });
                }
                toks[lo..lo + rows_per].iter().map(|x| *x as u32).collect()
            };
            let cand_rows = if p.use_cand {
                // 直读批图候选（不搬）：切本行组的**值块 + 索引块**。
                let (all, peer_all) =
                    cand_pair
                        .as_ref()
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "batch verify cand 未回读（use_cand 门/槽不一致）".into(),
                        })?;
                let cv = cand_row_block(all, ti, rows_per, total_rows)?;
                if head_split {
                    let pv = cand_row_block(
                        peer_all
                            .as_deref()
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: "词表切档批 verify 缺 peer cand".into(),
                            })?,
                        ti,
                        rows_per,
                        total_rows,
                    )?;
                    Some(crate::sampling::merge_sample_cands(
                        &cv, &pv, rows_per, half_vocab,
                    )?)
                } else {
                    Some(crate::sampling::parse_local_cands(&cv))
                }
            } else {
                None
            };
            // **全局惩罚已在设备候选核内施加**（2026-12-18）：W=1 批 verify 图
            // 逐轮写自己的惩罚槽（行 r 吃 pen_drafts[..r]）；W>1 + 惩罚时上层
            // 已把 `use_cand` 关掉走整行 logits host 采样。这里不再做 host 补偿
            // （旧 rep_hist 补偿会把设备已罚过的候选再罚一次）。
            let cand_rows = cand_rows;
            // S3 清理：per-ring verify 图已删。批路径的 hid 取批图（DFlash2 不用；
            // MTP 已由调度门排除在批路径外），records 只走直折（`fold_batch`）。
            let bg = self
                .device
                .dev
                .graphs
                .spec_batch_verify(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("batch verify 图缺席(stage, width={width})"),
                })?;
            let hidden = bg
                .output_block("hid")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 输出槽 hid 缺席(stage)".into(),
                })?;
            let mut records = Vec::with_capacity(n_records);
            if direct_rec {
                // 直折档：records 只作"记录齐"的事实位（fold 图自己绑了这批块，
                // 逐行视图由 `cu` 选段）；块取自**批图**，与 fold 图烘的指针同源。
                for i in 0..n_records {
                    records.push(bg.output_block(&format!("r{i}")).ok_or_else(|| {
                        ModelError::EngineInvariant {
                            what: format!("batch verify 图输出槽 r{i} 缺席(stage)"),
                        }
                    })?);
                }
            } else {
                // S3 清理后没有 per-ring verify 记录可回退（旧路已删）⇒ 响亮拒，
                // 由上层降级到单 turn（调度门会因 `has_fold_batch` 缺失避免走到这里）。
                return Err(ModelError::EngineInvariant {
                    what: format!("批路径缺 fold_batch(width={width})，无记录直折面"),
                });
            }
            out.push(SpecVerify {
                ids,
                hidden,
                records,
                hidden_owned: false,
                row_logits: pending_logits.take(),
                cand_rows,
                elapsed,
            });
        }
        if self.boot.probes.step_profile {
            owl_shared::log_info!(
                "stage-prof",
                "build={d_build:?} copy+sync={d_copy:?} tok={d_tok:?} asm={:?} n_copies={}",
                t_asm.elapsed(),
                c0.len()
            );
        }
        Ok(out)
    }

    /// **双 turn spec 轮**（M2）：准备两路 → 一次 batch verify → 逐 turn finish。
    pub(crate) async fn execute_batch_spec_round(
        &mut self,
        rows: Vec<crate::sched::SpecRow>,
    ) -> Result<TurnEvent> {
        let width = rows.len();
        if width < 1 || self.device.dev.graphs.spec_batch_verify(width).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!("execute_batch_spec_round: 宽度 {width} 无图（调度门应拦住）"),
            });
        }
        if rows.iter().any(|r| r.depth != rows[0].depth) {
            return Err(ModelError::EngineInvariant {
                what: "execute_batch_spec_round: 批内 depth 不一致".into(),
            });
        }
        // **合批轮事实计数**（门用：证明"确实合批了"，否则恒等门是空的）
        mcnt("spec.batch.round", 1);
        mcnt(&format!("spec.batch.round.w{width}"), 1);
        let depth = rows[0].depth;
        let t_begin = std::time::Instant::now();
        // 分段计时(轻量;宿主时钟,不读任何设备数据)
        let mut preps: Vec<(u64, SpecPrepared)> = Vec::with_capacity(width);
        let t_prep0 = std::time::Instant::now();
        for r in rows.iter() {
            self.ingress.select(Some(r.turn));
            // ★ **逐路必拍快照**（2026-11-26 定谳；2026-11-27 槽位化后语义更硬）：
            // 快照缓冲按 `gdn_slot` 一槽一份，两路不互相覆盖；但 `spec_snap_valid`
            // 是**每 turn 的上轮残留标记**，本轮的成对 verify 仍必须从本轮的
            // 轮首态起算 ⇒ 每次 prep 前显式作废，强制重拍。
            self.ingress.tspec()?.spec_snap_valid = false;
            let mut p = self
                .prepare_spec_round(r.token, r.pos, r.gdn_slot, r.grew, r.depth, width)
                .await?;
            p.batch = true;
            p.turn_idx = Some(preps.len());
            p.batch_w = Some(width);
            preps.push((r.turn, p));
        }
        let t_prep = t_prep0.elapsed();
        crate::utils::mrec("spec.batch.prep", t_prep);
        let prep_refs: Vec<&SpecPrepared> = preps.iter().map(|(_, p)| p).collect();
        // ── M2 取证（轮前）：两路页链/槽位/重叠面 ──
        // 目的：把「第二路 target 归零」的嫌疑面拆成 (a) 逻辑槽错链、(b) 物理页互踩。
        // 只在 `probes.draft_trace` 开时打，生产零成本。
        if self.boot.probes.draft_trace {
            // **批图身份取证**(2026-11-25)：batch verify 图必须按 rows=2·depth1 捕获。
            // 若 hid/tap0 声明元素数只等于 depth1·hidden ⇒ 拿到的其实是单 turn 图
            // （第二次序列的行永远不会被计算 ⇒ 行组 1 读到 slab 垃圾/NaN）。
            {
                let g = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(identity)".into(),
                    })?;
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 graph id_hid={:?} id_tap0={:?} rows_expect={} hidden={}",
                    g.output_elems("hid"),
                    g.output_elems("tap0"),
                    depth + 1,
                    self.device.hidden()
                );
            }
            let page = self.device.page1();
            let rows_per = depth + 1;
            let mut chains: Vec<(usize, usize, u64, Vec<u32>)> = Vec::new();
            for (_, p) in preps.iter() {
                let chain = self.store.session_view(p.sid)?.block_table.to_vec();
                chains.push((p.pos, p.gdn_slot, p.sid, chain));
            }
            for (i, (pos, gslot, sid, chain)) in chains.iter().enumerate() {
                let need = (*pos + rows_per).div_ceil(page).max(1);
                let s0 = chain
                    .get(*pos / page)
                    .map(|b| *b * page as u32 + (*pos % page) as u32);
                let sl = chain
                    .get((*pos + rows_per - 1) / page)
                    .map(|b| *b * page as u32 + ((*pos + rows_per - 1) % page) as u32);
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 chain turn#{i} sid={sid} slot={gslot} pos={pos} rows={rows_per} \
                     page={page} chain_len={} need={need} last_page={:?} slot0={s0:?} slotL={sl:?} \
                     tail_pages={:?}",
                    chain.len(),
                    chain.get(need.saturating_sub(1)),
                    &chain[chain.len().saturating_sub(3)..]
                );
            }
            if chains.len() == 2 {
                let a: std::collections::HashSet<u32> = chains[0].3.iter().copied().collect();
                let shared = chains[1].3.iter().filter(|p| a.contains(p)).count();
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 chain overlap turns=2 shared_pages={shared} lens=({},{})",
                    chains[0].3.len(),
                    chains[1].3.len()
                );
            }
        }
        let t_v = self.verify_round_batch(&prep_refs, depth).await?;
        crate::utils::mrec(&format!("spec.batch.verify.w{width}"), t_v);
        // ★ **批图 vs 单 turn 同输入对拍（2026-11-26，确定性判据）**：
        // 对 turn0 用**单 turn verify** 重算一遍（同 block/pos/slot/页表），
        // 与批图行组 0 的 argmax 逐位比较。
        // - 相同 ⇒ 批图计算正确，AL=1.0 的病灶在 stage/fold/草稿侧；
        // - 不同 ⇒ 批图第二行组（或整图的行布局）算错。
        // 代价 = 一次单 verify（~25ms/轮），只在 `m2_diag_rows` 打开时付。
        if self.boot.probes.m2_diag_rows {
            if let Some((turn0, p0)) = preps.first() {
                // ★ **先回到本 turn 的正确起点**：批 verify 已把 GDN 池推到
                // `pos+rows`，而 solo 要复现"从 pos 起算"。不恢复就比 ⇒ 起点不同
                // ⇒ 假差异（本轮踩过：那 15~30% 大半是这么来的）。
                // 快照按 `gdn_slot` 存 ⇒ 直接恢复本 turn 的那份，无需批槽中转
                //（solo 起点恢复后，`execute_spec_round` 开头还会再 restore 一次，安全）。
                // **verify-split**：主池在 verify 后仍是 state@pos ⇒ 无需恢复
                //（恢复反而是把 verify 的输出（在 spec 缓冲里）灌回主池 = 错值）。
                if !self.spec_verify_split(depth) {
                    let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                    crate::utils::mirror2!(dev, peer,
                        d => d.pool.restore_spec_snap(d.graphs.session.face_mut(), p0.gdn_slot),
                        p => p.pool.restore_spec_snap(p.graphs.session.face_mut(), p0.gdn_slot))?;
                }
                // 再取批图行组 0 的 tap0（solo verify 会覆盖单图槽，但不动批图）
                let batch_tap = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 solo-compare: 批图缺席(tap)".into(),
                    })?
                    .read_output_f32("tap0")
                    .await?;
                let (solo_ids, _, _, _, _, _, _, _) = self
                    .verify_round(
                        &p0.block,
                        p0.pos,
                        p0.gdn_slot,
                        true,
                        p0.rope_delta,
                        &p0.xqa_pt_v,
                        p0.sid,
                        depth,
                        false,
                    )
                    .await?;
                // `tp_vocab_split` 时本 rank 的 logits 只含半表；诊断读槽必须用
                // **本 rank 头宽**，否则 W1/W2 都会按全词表切越界（probe panic）。
                let vocab = self.device.dev.boot.model.logits_vocab();
                let lg = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 solo-compare: 批图缺席".into(),
                    })?
                    .read_output_f32("logits")
                    .await?;
                let rows_per = depth + 1;
                let batch0: Vec<u32> = (0..rows_per)
                    .map(|r| {
                        lg[r * vocab..(r + 1) * vocab]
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
                let same = solo_ids.len() == batch0.len()
                    && solo_ids.iter().zip(batch0.iter()).all(|(a, b)| a == b);
                // **tap 数值对拍**（比 argmax 更硬）：单图 tap0 vs 批图行组 0。
                // 逐行报 max|diff| 与相对量级 —— 若相对误差 ~1e-3 级 ⇒ 只是数值
                // 噪声（argmax 翻转无害）；若 ~1e-1 以上 ⇒ 批图残差真被污染。
                let solo_tap = self
                    .device
                    .dev
                    .graphs
                    .verify_mut(depth)?
                    .read_output_f32("tap0")
                    .await?;
                let per_b = batch_tap.len() / (2 * rows_per);
                let per_s = solo_tap.len() / rows_per;
                let mut rel: Vec<String> = Vec::new();
                for r in 0..rows_per.min(4) {
                    let mut maxd = 0f32;
                    let mut maxa = 0f32;
                    for e in 0..per_b.min(per_s) {
                        let a = solo_tap[r * per_s + e];
                        let b = batch_tap[r * per_b + e];
                        maxd = maxd.max((a - b).abs());
                        maxa = maxa.max(a.abs());
                    }
                    let relv = if maxa > 0.0 { maxd / maxa } else { maxd };
                    rel.push(format!("{relv:.5}"));
                }
                // **行布局假设**：若图内部是 token-major（两路交替 = seq 维在外），
                // 则 seq0 的第 r 行在批图的 `2r` 行；当前输入按 seq-major 填。
                // 两种取法各算一遍相对误差，谁小谁就是真相。
                let mut rel_il: Vec<String> = Vec::new();
                for r in 0..rows_per.min(4) {
                    let mut maxd = 0f32;
                    let mut maxa = 0f32;
                    for e in 0..per_b.min(per_s) {
                        let a = solo_tap[r * per_s + e];
                        let b = batch_tap[(2 * r) * per_b + e];
                        maxd = maxd.max((a - b).abs());
                        maxa = maxa.max(a.abs());
                    }
                    let relv = if maxa > 0.0 { maxd / maxa } else { maxd };
                    rel_il.push(format!("{relv:.5}"));
                }
                // **批图内部自检**：输入已复制（见 verify_round_batch 的诊断分支），
                // 两行组应逐元素相同。>1e-3 ⇒ 批图内部有跨序列干扰。
                {
                    let mut rs: Vec<String> = Vec::new();
                    for r in 0..rows_per.min(4) {
                        let mut maxd = 0f32;
                        let mut maxa = 0f32;
                        for e in 0..per_b.min(512) {
                            let a = batch_tap[r * per_b + e];
                            let b = batch_tap[(rows_per + r) * per_b + e];
                            maxd = maxd.max((a - b).abs());
                            maxa = maxa.max(a.abs());
                        }
                        let relv = if maxa > 0.0 { maxd / maxa } else { maxd };
                        rs.push(format!("{relv:.6}"));
                    }
                    owl_shared::log_info!(
                        "spec-diag",
                        "M2 selfcheck(dup-input) tap0 groups0-vs-1 rel=[{}]",
                        rs.join(",")
                    );
                }
                // **`tok` 槽对拍（2026-11-26）**：accept 用的是图内 `tok`（逐行 argmax 核），
                // 而上面所有对照都用 `logits` 的 host argmax —— 两者若不一致，
                // "verify 全对、输出却错"就解释得通（发射的 token 来自 accept 的 ids）。
                {
                    let bg = self
                        .device
                        .dev
                        .graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "M2 diag: 批图缺席(tok)".into(),
                        })?;
                    let tok = bg.read_output_f32("tok").await?;
                    let host0: Vec<u32> = (0..rows_per)
                        .map(|r| {
                            lg[r * vocab..(r + 1) * vocab]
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
                    owl_shared::log_info!(
                        "spec-diag",
                        "M2 tok-slot turn={turn0} slot={} tok={:?} host_argmax_g0={host0:?} tok_len={}",
                        p0.gdn_slot,
                        &tok[..tok.len().min(2 * rows_per)],
                        tok.len()
                    );
                }
                // **行组 1 的对拍**：同一轮再对 turn1 跑一次单 verify。
                // 若两组都差 ⇒ 批图整体偏；只有组 1 差 ⇒ 第二序列表述问题。
                let (rel1, same1) = if let Some((_t1, p1)) = preps.get(1) {
                    // ★ **与行组 0 同律：先恢复到本 turn 的轮首态**（2026-11-26）。
                    // 不恢复就比 = 拿"批 verify 已推进过的 GDN 态"当 solo 起点 ⇒
                    // 假差异（上一会话在行组 0 上踩过同款坑）。此处以前漏了，导致
                    // `solo-compare-row1` 的 tap_rel 0.2~0.4 不可信。
                    if !self.spec_verify_split(depth) {
                        let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                        crate::utils::mirror2!(dev, peer,
                            d => d.pool.restore_spec_snap(d.graphs.session.face_mut(), p1.gdn_slot),
                            p => p.pool.restore_spec_snap(p.graphs.session.face_mut(), p1.gdn_slot))?;
                    }
                    let (solo1, _, _, _, _, _, _, _) = self
                        .verify_round(
                            &p1.block,
                            p1.pos,
                            p1.gdn_slot,
                            true,
                            p1.rope_delta,
                            &p1.xqa_pt_v,
                            p1.sid,
                            depth,
                            false,
                        )
                        .await?;
                    let solo_tap1 = self
                        .device
                        .dev
                        .graphs
                        .verify_mut(depth)?
                        .read_output_f32("tap0")
                        .await?;
                    let mut rl: Vec<String> = Vec::new();
                    for r in 0..rows_per.min(4) {
                        let mut maxd = 0f32;
                        let mut maxa = 0f32;
                        for e in 0..per_b.min(per_s) {
                            let a = solo_tap1[r * per_s + e];
                            let b = batch_tap[(rows_per + r) * per_b + e];
                            maxd = maxd.max((a - b).abs());
                            maxa = maxa.max(a.abs());
                        }
                        let relv = if maxa > 0.0 { maxd / maxa } else { maxd };
                        rl.push(format!("{relv:.5}"));
                    }
                    // logits argmax 也一并比
                    let lg1 = self
                        .device
                        .dev
                        .graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "M2 solo-compare: 批图缺席(logits1)".into(),
                        })?
                        .read_output_f32("logits")
                        .await?;
                    let vocab1 = self.device.dev.boot.model.logits_vocab();
                    let batch1: Vec<u32> = (0..rows_per)
                        .map(|r| {
                            let rr = rows_per + r;
                            lg1[rr * vocab1..(rr + 1) * vocab1]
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
                    let sm = solo1.len() == batch1.len()
                        && solo1.iter().zip(batch1.iter()).all(|(a, b)| a == b);
                    owl_shared::log_info!(
                        "spec-diag",
                        "M2 solo-compare-row1 turn={} pos={} same={sm} tap_rel=[{}] solo={solo1:?} batch={batch1:?}",
                        p1.gdn_slot,
                        p1.pos,
                        rl.join(",")
                    );
                    (rl.join(","), sm)
                } else {
                    ("".to_string(), false)
                };
                let _ = (rel1, same1);
                let hidden = self.device.hidden();
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 solo-compare turn={turn0} pos={} same={same} tap_rel=[{}] tap_rel_interleaved=[{}] lens=(b{},s{},expect b{},s{}) solo={solo_ids:?} batch={batch0:?}",
                    p0.pos,
                    rel.join(","),
                    rel_il.join(","),
                    batch_tap.len(),
                    solo_tap.len(),
                    2 * rows_per * hidden,
                    rows_per * hidden
                );
            }
        }
        // **M2 合批轮设备取证**：只归 `m2_diag_rows`（这一批 `read_output_f32`
        // 才是「开 draft_trace 就正常」的嫌疑源）；`draft_trace` 只管宿主侧打印。
        if self.boot.probes.m2_diag_rows {
            // 临时 M2 取证：batch 图原始输出 vs stage 后单图输出。
            // `tp_vocab_split` 下本 rank logits 只含半表，必须用本 rank 头宽。
            let vocab = self.device.dev.boot.model.logits_vocab();
            let lg = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "M2 diag: batch verify 图缺席".into(),
                })?
                .read_output_f32("logits")
                .await?;
            let tap = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "M2 diag: batch verify 图缺席(tap)".into(),
                })?
                .read_output_f32("tap0")
                .await?;
            let per = tap.len() / (2 * (depth + 1));
            // **行组自检（2026-11-26）**：两路 prompt 相同（同一批 seed，仅页链/slot
            // 不同）⇒ 行组 0 与行组 1 的 tap/hid 应逐元素近似相等。差大 ⇒ 第二行组错，
            // 不需要外部参考值即可判定（比量级比更硬）。
            if let Ok(hb) = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "M2 diag: batch verify 图缺席(selfcheck)".into(),
                })
                .map(|g| g.output_elems("hid").unwrap_or(0))
            {
                let _ = hb;
            }
            {
                let perh = {
                    let g = self
                        .device
                        .dev
                        .graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "M2 diag: batch verify 图缺席(selfcheck hid)".into(),
                        })?;
                    let n = g.output_elems("hid").unwrap_or(0);
                    n / (2 * (depth + 1))
                };
                let hb = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(selfcheck hid2)".into(),
                    })?
                    .read_output_f32("hid")
                    .await?;
                let cmp = |v: &[f32], per: usize| -> (f32, f32) {
                    let mut maxd = 0f32;
                    let mut maxa = 0f32;
                    for r in 0..(depth + 1) {
                        for e in 0..per.min(4096) {
                            let a = v[r * per + e];
                            let b = v[(depth + 1 + r) * per + e];
                            maxd = maxd.max((a - b).abs());
                            maxa = maxa.max(a.abs());
                        }
                    }
                    (maxd, maxa)
                };
                let (d_tap, a_tap) = cmp(&tap, per);
                let (d_hid, a_hid) = if perh > 0 && hb.len() >= 2 * (depth + 1) * perh {
                    cmp(&hb, perh)
                } else {
                    (f32::NAN, f32::NAN)
                };
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 selfcheck rows0-vs-1 tap0 maxdiff={d_tap:.5} |a|max={a_tap:.3} · hid maxdiff={d_hid:.5} |a|max={a_hid:.3}"
                );
            }
            // **逐行 tap 量级**(2026-11-25):判定第二行组的加性污染是「整组均匀」
            // 还是「随行号累积」——前者 = 每序列一次的注入,后者 = 扫描累加。
            // **hid 逐行量级**（对照 taps）：logits 正常而 taps 异常时，
            // 若 hid 也正常 ⇒ 模型前向无罪，病在 tap 输出槽/行偏移。
            {
                let hb = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(hid rows)".into(),
                    })?
                    .read_output_f32("hid")
                    .await?;
                let perh = hb.len() / (2 * (depth + 1));
                let mut rows_sum: Vec<String> = Vec::new();
                for r in 0..(2 * (depth + 1)) {
                    let s0 = r * perh;
                    if s0 + perh > hb.len() {
                        break;
                    }
                    let v: f32 = hb[s0..s0 + 64.min(perh)].iter().map(|x| x.abs()).sum();
                    rows_sum.push(format!("{v:.0}"));
                }
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 rows hid n={} sums=[{}]",
                    rows_sum.len(),
                    rows_sum.join(",")
                );
            }
            // **tap 槽取值身份面**：逐行打印前 4 个元素，用于判定第二行组是
            // 「别的张量（别名）」还是「别的行（偏移）」。
            for name in [
                "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "tap0", "hid",
            ] {
                let v = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(head)".into(),
                    })?
                    .read_output_f32(name)
                    .await?;
                let pr = v.len() / (2 * (depth + 1));
                let mut rs: Vec<String> = Vec::new();
                for r in 0..(2 * (depth + 1)) {
                    let s0 = r * pr;
                    if s0 + pr > v.len() {
                        break;
                    }
                    let acc: f32 = v[s0..s0 + 64.min(pr)].iter().map(|x| x.abs()).sum();
                    rs.push(format!("{acc:.0}"));
                }
                owl_shared::log_info!("spec-diag", "M2 grp {name} per_row=[{}]", rs.join(","));
            }
            for ti in 0..5usize {
                let tp = self
                    .device
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(tap rows)".into(),
                    })?
                    .read_output_f32(&format!("tap{ti}"))
                    .await?;
                let perr = tp.len() / (2 * (depth + 1));
                let mut rows_sum: Vec<String> = Vec::new();
                for r in 0..(2 * (depth + 1)) {
                    let s0 = r * perr;
                    if s0 + perr > tp.len() {
                        break;
                    }
                    let v: f32 = tp[s0..s0 + 64.min(perr)].iter().map(|x| x.abs()).sum();
                    rows_sum.push(format!("{v:.0}"));
                }
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 rows tap{ti} n={} sums=[{}]",
                    rows_sum.len(),
                    rows_sum.join(",")
                );
            }
            let _ = per;
            let r0 = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "M2 diag: batch verify 图缺席(r0)".into(),
                })?
                .read_output_f32("r0")
                .await?;
            let rper = r0.len() / (2 * (depth + 1));
            for t in 0..preps.len() {
                let rbase = t * (depth + 1);
                let rrow = &r0[rbase * rper..(rbase + 1) * rper];
                let rsum = rrow.iter().take(64).map(|x| x.abs()).sum::<f32>();
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 r0 turn={} head={:?} sum={:.3}",
                    preps[t].0,
                    &rrow[..4.min(rrow.len())],
                    rsum
                );
                let base = t * (depth + 1);
                let row = &tap[base * per..(base + 1) * per];
                let row_b = &tap[(base + 1) * per..(base + 2) * per];
                let sum = |r: &[f32]| r.iter().take(64).map(|x| x.abs()).sum::<f32>();
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 tap0 turn={} row0_head={:?} row1_head={:?} sum0={:.3} sum1={:.3}",
                    preps[t].0,
                    &row[..4.min(row.len())],
                    &row_b[..4.min(row_b.len())],
                    sum(row),
                    sum(row_b)
                );
                let ids: Vec<u32> = (0..depth + 1)
                    .map(|r| {
                        let row = &lg[(base + r) * vocab..(base + r + 1) * vocab];
                        row.iter()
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
                // 数值面：NaN/Inf 计数 + 极值 + |x| 均值。
                // `ids` 全 0 有两种完全不同的成因：
                //   · 行内非有限（NaN 比较恒 false ⇒ argmax 落 0）→ 状态/权重污染；
                //   · 行内恒等/全 0（无有效写入）→ 槽面/拷贝/图 MISS。
                let mut nan_rows = Vec::with_capacity(depth + 1);
                let mut rng_rows = Vec::with_capacity(depth + 1);
                for r in 0..depth + 1 {
                    let row = &lg[(base + r) * vocab..(base + r + 1) * vocab];
                    let nonfinite = row.iter().filter(|x| !x.is_finite()).count();
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    let mut acc = 0f64;
                    for &x in row.iter().filter(|x| x.is_finite()) {
                        mn = mn.min(x);
                        mx = mx.max(x);
                        acc += x.abs() as f64;
                    }
                    let fin = row.iter().filter(|x| x.is_finite()).count().max(1);
                    nan_rows.push(nonfinite);
                    rng_rows.push((mn, mx, (acc / fin as f64) as f32));
                }
                let (turn, p) = &preps[t];
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 batch raw turn={turn} slot={} pos={} sid={} block0={} rope_d={} vlm_d={} ids={ids:?}",
                    p.gdn_slot,
                    p.pos,
                    p.sid,
                    p.block.first().copied().unwrap_or(u32::MAX),
                    p.rope_delta,
                    p.vlm_delta
                );
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 batch vals turn={turn} nonfinite={nan_rows:?} minmax_absmean={rng_rows:?}"
                );
            }
        }
        // ── **批 verify 数值防呆门**（2026-11-25）──
        //
        // 实测缺陷：第二行组（rows ∈ [depth1, 2·depth1)）的 hidden 残差带一份
        // 额外加性向量 ⇒ 未归一化的 DFlash2 taps 量级失衡（tap0 实测 30×），
        // draft `project_memory` 直接崩 ⇒ drafts 全错 ⇒ AL 静默掉到 1.00。
        // 而 target logits 被 final RMSNorm 掩盖，看不出来。
        //
        // 这里在两路 stage 之前用**同一批内自比**做判据（不需要外部基准）：
        // 两行组的 tap0 量级比越界 ⇒ 宽松拒本轮合批，改走单 turn。
        // 阈值 4.0：同模型同 prompt 的双流正常档实测比 ≈ 1（见 2026-11-25 台账）；
        // 缺陷档 ≈ 20~30×。
        let t_gate0 = std::time::Instant::now();
        const TAP_IMBALANCE_MAX: f32 = 4.0;
        // false ⇒ **本轮放弃 batch verify**,两路各自跑单 turn verify（M1.5 语义）：
        // 正确性优先，代价 ≈ 1.9× verify 时间；缺陷期等价旧形态，绝不静默降 AL。
        let mut batch_verify_ok = true;
        // 防呆门节流：首轮 + 每 4 轮抽检（缺陷是结构性的，不需逐轮付 0.28ms D2H）。
        // 单路（W=1）无「多行组失衡」可言 ⇒ 门整个跳过（0 成本）。
        let gate_due = if width < 2 {
            false
        } else {
            let t = {
                let rt = &mut self.device.dev.spec_rt;
                rt.batch_gate_tick = rt.batch_gate_tick.wrapping_add(1);
                rt.batch_gate_tick
            };
            t <= 1 || t.is_multiple_of(4)
        };
        if gate_due {
            let depth1 = depth + 1;
            // **只读每行前 64 个元素**（判据只看量级；整块 327KB 回读是纯浪费，
            // 实测该门 0.43ms/轮）。`rows` = 2·depth1（两行组）。
            let (tap, row_elems) = self
                .device
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "批 verify 防呆门: batch verify 图缺席".into(),
                })?
                .read_output_f32_rows_head("tap0", width * (depth + 1), 64)
                .await?;
            if row_elems < 64 {
                return Err(ModelError::EngineInvariant {
                    what: format!("批 verify 防呆门: tap0 行宽 {row_elems} < 64"),
                });
            }
            if tap.len() < width * depth1 * 64 {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "批 verify 防呆门: tap0 元素数 {} 不足以覆盖 {width} 行组",
                        tap.len()
                    ),
                });
            }
            let per = tap.len() / (width * depth1);
            let mag = |base: usize| -> f32 {
                (0..depth1)
                    .map(|r| {
                        let s0 = (base + r) * per;
                        tap[s0..s0 + 64].iter().map(|x| x.abs()).sum::<f32>()
                    })
                    .sum::<f32>()
                    / depth1 as f32
            };
            // 量级失衡判据：**任意两路**比值越界都算（旧版只看 turn0/turn1）。
            let mags: Vec<f32> = (0..width).map(|t| mag(t * depth1)).collect();
            let (mn, mx) = mags
                .iter()
                .fold((f32::INFINITY, 0f32), |(a, b), &x| (a.min(x), b.max(x)));
            let (m0, m1) = (mags.first().copied().unwrap_or(0.0), mn);
            let ratio = if mn > 0.0 { mx / mn } else { f32::INFINITY };
            if !(ratio.is_finite() && ratio <= TAP_IMBALANCE_MAX) {
                owl_shared::log_error!(
                    "spec-batch",
                    "批 verify 多行组 taps 量级失衡(turn0={m0:.2} min={m1:.2} ratio={ratio:.2} > {TAP_IMBALANCE_MAX}) ⇒ 拒本轮合批（疑似行组残差污染，见 2026-11-25 台账）"
                );
                batch_verify_ok = false;
                self.device.dev.spec_rt.batch_verify_disabled = true;
            }
        }
        let t_gate = t_gate0.elapsed();
        if gate_due {
            crate::utils::mrec("spec.batch.gate", t_gate);
        }
        // ── stage：**两路一次搬完**（每 rank 一条 copy_batch + 一次排干）──
        // 旧形态是"stage0 → exec0 → stage1 → exec1"，每路各自 4 次跨 face 排干、
        // 全串行 ⇒ 3.4ms/轮。两路合并后只剩一次搬运 + 一次排干（两 rank 并发）。
        let t_stage0 = std::time::Instant::now();
        let mut staged = if batch_verify_ok {
            let refs: Vec<&SpecPrepared> = preps.iter().map(|(_, p)| p).collect();
            self.stage_batch_all(&refs, depth, t_v).await?
        } else {
            Vec::new()
        };
        let t_stage = t_stage0.elapsed();
        // batch_verify_ok=false ⇒ p.verify 留 None ⇒ execute_spec_round 自跑
        // 单 turn verify（快照仍走 p.snap_slot 的批槽，fold 语义不变）。
        crate::utils::mrec("spec.batch.stage", t_stage);
        let t_exec0 = std::time::Instant::now();
        // 逐 turn finish（顺序与行组布局同序：turn t 的输出槽段 = t·rows_per）
        let mut first_q: std::collections::VecDeque<TurnEvent> = std::collections::VecDeque::new();
        let mut finished: Vec<(u64, Option<u32>)> = Vec::with_capacity(width);
        for (turn, mut p) in preps.into_iter() {
            self.ingress.select(Some(turn));
            if batch_verify_ok {
                let v = staged.remove(0);
                if self.boot.probes.draft_trace {
                    owl_shared::log_info!(
                        "spec-diag",
                        "M2 staged turn={turn} slot={} pos={} ids={:?}",
                        p.gdn_slot,
                        p.pos,
                        v.ids
                    );
                }
                p.verify = Some(v);
            }
            let (tok, pos, gdn, d) = (p.token, p.pos, p.gdn_slot, p.depth);
            let ev = self
                .execute_spec_round(
                    tok,
                    pos,
                    [0u32; owl_shared::config::SPEC_VERIFY_ROWS_MAX + 1],
                    gdn,
                    false,
                    d,
                    Some(p),
                )
                .await?;
            if first_q.is_empty() {
                first_q.push_back(ev);
                first_q.append(&mut self.ingress.take_events());
            } else {
                first_q.push_back(ev);
            }
            if self.boot.probes.draft_trace {
                let last = self
                    .ingress
                    .active_by_id(turn)
                    .and_then(|a| a.out.last().copied());
                finished.push((turn, last));
            }
        }
        if self.boot.probes.draft_trace {
            owl_shared::log_info!("spec-diag", "M2 after finish last_out={finished:?}");
        }
        let mut rest = self.ingress.take_events();
        first_q.append(&mut rest);
        self.ingress.restore_events(first_q);
        let t_exec = t_exec0.elapsed();
        crate::utils::mrec("spec.batch.finish_all", t_exec);
        crate::utils::mrec(&format!("spec.batch.finish.w{width}"), t_exec);
        crate::utils::mrec("spec.batch.round_ms", t_begin.elapsed());
        crate::utils::mrec(&format!("spec.batch.round_ms.w{width}"), t_begin.elapsed());
        if self.boot.probes.step_profile {
            // 轻量归因(不读设备):prep / verify / gate / stage(两路) / exec(两路 fold+propose)
            owl_shared::log_info!(
                "spec-batch",
                "批轮 W={width} 总={:?} prep={:?} verify={t_v:?} gate={:?} stage={:?} exec={:?}",
                t_begin.elapsed(),
                t_prep,
                t_gate,
                t_stage,
                t_exec
            );
        }
        self.ingress
            .pending_events
            .pop_front()
            .ok_or_else(|| ModelError::Msg("batch spec 轮零事件".into()))
    }
}
