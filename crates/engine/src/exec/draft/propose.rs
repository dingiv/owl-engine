//! DFlash2 草稿：propose 图 / 编码 / lookup。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// DFlash2 propose 单图一轮(E5-DF4):输入槽装填(tokens/anchor/
    /// enc_pos/enc_slots/prop_pos/prop_slots/kv_len)→ replay → drafts
    /// 回读(select 缓冲前 7)。bt 覆盖自保同 eager 路(ensure + write_bt
    /// 同步律);图不消费 bt(草稿池 slots 直写),但槽号换算需要块链。
    /// **⑦ 的两段式（一）：发射**。
    ///
    /// 2026-11-03 立案（P1-④ 无猜测版）：propose 图只依赖 ①verify 的 taps
    /// ②本轮 anchor ③m —— 与 ⑥ 的 GDN 折叠/边界快照**互不相干**
    /// （草稿池 vs 主池、taps 是图输出槽）。把发射挪到 fold **之前** ⇒
    /// fold 的 host 侧入队与快照拷贝（实测 1.28 + 0.82 ms）与 propose 的
    /// GPU 工作重叠；收割（读两半候选 + select）推迟到 fold 之后。
    ///
    /// **为什么不需要猜测锚点**：本函数不重排"谁依赖谁"，只重排"发射次序"
    /// —— anchor（`bonus`）与 m 在 accept 之后就已确定，猜 m 的乐观路
    /// （vLLM `next_num_draft_tokens` 同构）在这台机器上期望值为负
    /// （数学档 `P(m=m_prev) ≈ 0.19`，猜错要重发整图 4.8 ms）。
    /// **发射前必须有这一道全局排干**（`Command::Sync` 排四条流）。它是**载荷**，
    /// 不是测量：verify / fold 跑在各自的 face，propose 图在第三个 face，跨 face
    /// 无隐式顺序 ⇒ 没有它就读到旧 taps / 旧草稿池状态（实测单流 `al` 3.59 → 1.27、
    /// `deg` 140/255）。
    ///
    /// 2026-11-26 试过"合批轮免掉这道"（理由：`verify_round_batch` + `stage_batch_all`
    /// 已各排干一次）：批轮 37.0 → 35.9ms、双流 173.6 → 171.2 —— **都在噪声内**，
    /// 不值得为 1ms 冒跨 face 顺序的险，故**两路一律保留**。
    ///
    /// 顺带撤掉了 prof 档原来的"排水 + 发射后两次 sync"三拆：它把上一轮残余算进
    /// propose，还让"提前发射与 fold 重叠"失效（prof 档因此比生产档慢）。现只计时
    /// 不排水 ⇒ prof 档 ≡ 生产档，`spec.propose.launch`/`.harvest` 分开记账。
    pub(in crate::exec) async fn dflash_propose_launch(
        &mut self,
        m: usize,
        target_pos: usize,
        draft_pos: usize,
        bonus: u32,
    ) -> Result<PendingPropose> {
        let t = std::time::Instant::now();
        {
            let face = self.device.dev.graphs.session.face_mut();
            face.sync().await?;
        }
        let r = self
            .dflash_graph_round_launch(m, target_pos, draft_pos, bonus)
            .await;
        let d = t.elapsed();
        crate::exec::mrec("spec.propose.launch", d);
        if self.boot.probes.step_profile {
            owl_shared::log_info!(
                "propose-prof",
                "launch target_pos={target_pos} draft_pos={draft_pos} m={m} ={d:?}"
            );
        }
        r
    }

    /// **S3：把本 ring 单 verify 图的 taps 拷进 propose 图的输入槽**
    /// （单 turn 兜底；批轮由 `stage_batch_all` 直接把批图行组拷进去）。
    ///
    /// `dflash_propose_launch` 开头有全局排干 ⇒ 这里的 D2D 与 propose 的回放
    /// 同流有序，不需要额外的 host 同步。
    pub(in crate::exec) async fn stage_propose_taps(
        &mut self,
        ring: usize,
        depth: usize,
    ) -> Result<()> {
        if self.device.dev.spec_rt.mode() != crate::spec_runtime::SpecMode::DFlash2 {
            return Ok(());
        }
        // **上一轮 propose 未被收割**（suffix 接管档，§21 步 1）：本函数马上要
        // 覆写 propose 图的输入槽，而图跑在另一个 face ⇒ 跨 face 无隐式顺序。
        // 先等它跑完（此时 verify 已收割，等待几乎为 0）。
        if self.device.dev.spec_rt.take_propose_unharvested() {
            let face = self.device.dev.graphs.session.face_mut();
            face.sync().await?;
        }
        let Some(dg) = self.device.dev.graphs.dflash_for(ring) else {
            return Ok(());
        };
        let Some(vg) = self.device.dev.graphs.verify_slot(depth, 0) else {
            return Ok(());
        };
        let rows = depth + 1;
        let mut copies = Vec::new();
        for i in 0..5 {
            let name = format!("tap{i}");
            let (Some(src), Some(dst)) = (vg.output_block(&name), dg.input_block(&name)) else {
                continue;
            };
            let ranges = vg.output_row_ranges(&name, 0, rows, rows)?;
            let mut doff = 0usize;
            for (so, sl) in ranges {
                copies.push((
                    owl_iface::contract::Bytes::new(src.id, 0, owl_iface::contract::Dtype::F32, 1),
                    so,
                    owl_iface::contract::Bytes::new(dst.id, 0, owl_iface::contract::Dtype::F32, 1),
                    doff,
                    sl,
                ));
                doff += sl;
            }
        }
        if copies.is_empty() {
            return Ok(());
        }
        self.device
            .dev
            .graphs
            .session
            .face_mut()
            .copy_batch(&copies)
            .await
    }

    /// **⑦ 的两段式（二）：收割**（读两半候选 → select → lookup 融合）。
    pub(in crate::exec) async fn dflash_propose_harvest(
        &mut self,
        p: PendingPropose,
        lookup: Option<&LookupProposal>,
    ) -> Result<Vec<u32>> {
        let t = std::time::Instant::now();
        let r = self.dflash_graph_round_harvest(p, lookup).await;
        let d = t.elapsed();
        crate::exec::mrec("spec.propose.harvest", d);
        if self.boot.probes.step_profile {
            owl_shared::log_info!(
                "propose-prof",
                "harvest ={d:?} drafts={}",
                r.as_ref().map(|v| v.len()).unwrap_or(0)
            );
        }
        r
    }

    pub(in crate::exec) async fn dflash_graph_round(
        &mut self,
        m: usize,
        target_pos: usize,
        draft_pos: usize,
        bonus: u32,
        lookup: Option<&LookupProposal>,
    ) -> Result<Vec<u32>> {
        let p = self
            .dflash_graph_round_launch(m, target_pos, draft_pos, bonus)
            .await?;
        self.dflash_graph_round_harvest(p, lookup).await
    }

    pub(in crate::exec) async fn dflash_graph_round_launch(
        &mut self,
        m: usize,
        target_pos: usize,
        draft_pos: usize,
        bonus: u32,
    ) -> Result<PendingPropose> {
        let t_build = std::time::Instant::now();
        let target_fp = target_pos + m + 1;
        let fp = draft_pos + m + 1;
        let depth = self.device.dev.spec_rt.depth();
        let block = depth + 1;
        // 本 turn 的草稿 ring（并发档 = GDN 行号；每 ring 一张 propose 图）。
        let ring = self.ingress.active_turn()?.gdn_slot;
        // **覆盖账**（§10.18）：图档的 encode 烘在图里（`plan_dflash` 的
        // encode+propose 单图），宿主侧没有独立发射点 ⇒ 在这里按同一口径记
        // `[draft_pos, draft_pos+m+1)`（`m+2` 那几行是噪声块自槽的残写，下轮幂等覆盖）。
        self.device.dev.draft_cover.extend(draft_pos, m + 1);
        if self.boot.probes.draft_trace {
            owl_shared::log_info!(
                "spec-diag",
                "propose launch turn={} ring={ring} target_pos={target_pos} draft_pos={draft_pos} m={m} anchor={bonus}",
                self.ingress.active_turn()?.id
            );
        }
        self.ingress.tspec()?.spec_q_host = None;
        // **propose 输入 tap 数值面探针**(2026-11-25)：batch 与单 turn 同点取数，
        // 用于判定「后加入者」的草稿 memory 源是否量级异常（target 被 final norm 掩盖）。
        if self.boot.probes.draft_trace {
            // 探针也取**本 ring** 的 taps（否则读的是别的 turn 的量级，误导归因）
            if let Some(vg) = self.device.dev.graphs.verify_slot(depth, 0) {
                let mut acc: Vec<String> = Vec::new();
                // 先取 5 个字节句柄（释放 `vg` 的不可变借用），再逐个读。
                let handles: Vec<Option<owl_iface::contract::Bytes>> = (0..5)
                    .map(|ti| vg.output_block(&format!("tap{ti}")))
                    .collect();
                for b in handles.into_iter().flatten() {
                    let n = 64usize;
                    let esz = b.dtype.size_bytes();
                    let mut buf = vec![0u8; n * esz];
                    let bb = owl_iface::contract::Bytes::new(b.id, n, b.dtype, 1);
                    let face = self.device.dev.graphs.session.face_mut();
                    face.dtoh(&bb, &mut buf).await?;
                    let f16 = |h: u16| -> f32 {
                        let sg = (h >> 15) & 1;
                        let e = (h >> 10) & 0x1f;
                        let m = h & 0x3ff;
                        let v = if e == 0 {
                            (m as f32) * (2.0f32).powi(-24)
                        } else if e == 31 {
                            f32::NAN
                        } else {
                            (1.0 + m as f32 / 1024.0) * (2.0f32).powi(e as i32 - 15)
                        };
                        if sg == 1 {
                            -v
                        } else {
                            v
                        }
                    };
                    let sum: f32 = if esz == 2 {
                        buf.chunks_exact(2)
                            .map(|c| f16(u16::from_le_bytes([c[0], c[1]])).abs())
                            .sum()
                    } else {
                        f32::NAN
                    };
                    let head: Vec<f32> = if esz == 2 {
                        buf.chunks_exact(2)
                            .take(3)
                            .map(|c| f16(u16::from_le_bytes([c[0], c[1]])))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let _ = (&head, esz);
                    acc.push(format!("?={sum:.1}"));
                }
                owl_shared::log_info!(
                    "spec-diag",
                    "propose taps turn={} ring={ring} target_pos={target_pos} draft_pos={draft_pos} {}",
                    self.ingress.active_turn()?.id,
                    acc.join(" ")
                );
            }
        }
        let sampler_on = self.ingress.active_turn()?.sampler_on;
        // q 走**请求的采样变换**(C2):top-k/top-p 与 p 同源,免得抽出必被拒的草稿
        let (q_cfg, q_seed) = if sampler_on {
            let act = self.ingress.active_turn()?;
            (
                act.sampler,
                act.seed
                    .unwrap_or_else(|| act.id.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            )
        } else {
            (crate::sampler::SamplerCfg::default(), 0)
        };
        let _page = self.device.page();
        let (sid, grew) = {
            let act = self.ingress.active_turn()?;
            let (sid, grant) = (act.session_id, act.grant);
            let before = self.memory.session(sid)?.block_table.len();
            // **P0-4**：消费本 turn 的准入 Grant。
            let len = self
                .memory
                .bank
                .ensure_for_len(sid, grant, target_fp + block)?;
            (sid, len != before)
        };
        if grew {
            self.write_bt(sid).await?;
        }
        // 草稿池寻址一律经 StatePool 权威(slot≥1 案配套;分派点零推槽)
        // ring(2026-10-22):逻辑位 % ring_slots;captured Copy ⇒ 不借 self
        let ring_slots = self.device.dev.pool.draft_ring_slots();
        let slot_at = |p: usize| {
            if ring_slots == 0 {
                p as f32
            } else {
                (p % ring_slots) as f32
            }
        };
        let _f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        // mask token 走 spec 运行态(单源:GGUF 草稿未导出该 KV ⇒ 家族兜底值已入账)
        let mask = self.device.dev.spec_rt.mask_token() as f32;
        let tokens_f: Vec<f32> = (0..block)
            .map(|i| if i == 0 { bonus as f32 } else { mask })
            .collect();
        let enc_pos: Vec<f32> = (0..block).map(|i| (draft_pos + i) as f32).collect();
        let enc_slots: Vec<f32> = (0..block).map(|i| slot_at(draft_pos + i)).collect();
        // 逐行可见长(含自身;eager dflash_encode 同式 —— AL 劣化案修复)
        let enc_kv_lens: Vec<f32> = (0..block).map(|i| (draft_pos + i + 1) as f32).collect();
        let prop_pos: Vec<f32> = (0..block).map(|i| (fp + i) as f32).collect();
        let prop_slots: Vec<f32> = (0..block).map(|i| slot_at(fp + i)).collect();
        // propose 噪声块逐行可见长(eager dflash_propose 同式 fp+1+i)
        let prop_kv_lens: Vec<f32> = (0..block).map(|i| (fp + 1 + i) as f32).collect();
        let kv_len = vec![(fp + block) as f32];
        let anchor = vec![bonus as f32];
        // 档位门(实际图在下面按需再借;此处只判在场,故不持绑定)
        if self.device.dev.graphs.dflash_for(ring).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!("dflash_graph 缺席(ring={ring};档位不一致)"),
            });
        }
        // 归因口径（2026-11-26 修）：原先本函数在 prof 档下**先排水一次、发射后再
        // 排水两次**（"drain/first/pure"三拆）。那套**改变了时序** —— 把上一轮残余
        // 算进 propose，且让"提前发射、与 fold 重叠"的设计失效（prof 档因此不代表
        // 生产档）。现只计时不排水：屏障由调用方按需给（`barrier` 形参），本函数的
        // 耗时拆成 `spec.propose.launch`（host 入队）/ `.harvest`（等 GPU + 读回）。
        // ★ **双 rank 镜像**(P2.1-c,2026-10-19):草稿 propose **捕获图里烘焙着 AR**
        // ⇒ 两 rank 必须各自回放(否则 AR 失步)。单卡档 = 原路(零分支)。
        // 读数(`drafts`)只由主 rank 消费;两半都校验。
        let ins: [(&str, &[f32]); 9] = [
            ("tokens", tokens_f.as_slice()),
            ("anchor", anchor.as_slice()),
            ("enc_pos", enc_pos.as_slice()),
            ("enc_slots", enc_slots.as_slice()),
            ("enc_kv_lens", enc_kv_lens.as_slice()),
            ("prop_pos", prop_pos.as_slice()),
            ("prop_slots", prop_slots.as_slice()),
            ("prop_kv_lens", prop_kv_lens.as_slice()),
            ("kv_len", kv_len.as_slice()),
        ];
        mrec("spec.propose.build", t_build.elapsed());
        let t_launch = std::time::Instant::now();
        {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match peer {
                None => {
                    dev.graphs
                        .dflash_mut(ring)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: format!("dflash_graph 缺席(ring={ring};档位不一致)"),
                        })?
                        .step(&ins)
                        .await?;
                }
                Some(p) => {
                    let g0 =
                        dev.graphs
                            .dflash_mut(ring)
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: format!("dflash_graph 缺席(ring={ring};档位不一致)"),
                            })?;
                    let g1 =
                        p.graphs
                            .dflash_mut(ring)
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: format!("peer dflash_graph 缺席(ring={ring})"),
                            })?;
                    let (r0, r1) = crate::exec::join2(g0.step(&ins), g1.step(&ins)).await;
                    r1?;
                    r0?;
                }
            }
        }
        mrec("spec.propose.launch", t_launch.elapsed());
        Ok(PendingPropose {
            bonus,
            depth,
            sampler_on,
            q_cfg,
            q_seed,
            fp,
        })
    }

    pub(in crate::exec) async fn dflash_graph_round_harvest(
        &mut self,
        p: PendingPropose,
        lookup: Option<&LookupProposal>,
    ) -> Result<Vec<u32>> {
        let PendingPropose {
            bonus,
            depth,
            sampler_on,
            q_cfg,
            q_seed,
            fp,
        } = p;
        let t_sel = std::time::Instant::now();
        // ★ **切档收割面**（P1.1 × P2.1,2026-10-19）:图本档只出半表候选
        // （`drafts` 槽不写）⇒ 走"读两 rank 候选 → host 合并 → rank0 select"。
        if self.device.head_split_active() {
            let d = self
                .dflash_select_merged(bonus, sampler_on, q_cfg, q_seed, fp, lookup)
                .await?;
            mrec("spec.propose.sel", t_sel.elapsed());
            if self.boot.probes.dflash_probe || self.boot.probes.draft_trace {
                owl_shared::log_debug!("dflash-probe", "anchor={bonus} drafts={d:?}");
            }
            return Ok(d);
        }
        let ring = self.ingress.active_turn()?.gdn_slot;
        let pg =
            self.device
                .dev
                .graphs
                .dflash_mut(ring)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("dflash_graph 缺席(ring={ring};档位不一致)"),
                })?;
        let t_read_sel = std::time::Instant::now();
        let sel = pg.read_output_f32("sel").await?;
        crate::exec::mrec("spec.propose.read_sel", t_read_sel.elapsed());
        let out = &sel[..depth];
        if self.boot.probes.draft_trace {
            owl_shared::log_info!(
                "spec-diag",
                "propose graph harvest turn={} ring={ring} fp={fp} anchor={bonus} drafts={:?}",
                self.ingress.active_turn()?.id,
                &out[..depth.min(out.len())]
            );
        }
        // proposal_q（采样档）：`sel` 后段是 scores；`topk_all` 是选择器
        // 候选（值区‖索引区）。两槽都由 dflash 图同轮产出。
        let q_slots = if self.device.dev.spec_rt.q_host()
            && sampler_on
            && pg.has_output("sel")
            && pg.has_output("topk_all")
        {
            let t_topk = std::time::Instant::now();
            let topk = pg.read_output_f32("topk_all").await?;
            crate::exec::mrec("spec.propose.read_topk", t_topk.elapsed());
            Some((sel[depth..depth + depth * 16 * 16].to_vec(), topk))
        } else {
            None
        };
        if let Some((scores, topk)) = q_slots {
            let cand_u: Vec<u32> = topk[depth * 16..2 * depth * 16]
                .iter()
                .map(|&v| v as u32)
                .collect();
            // C3 一次性口径提示:请求关掉截断 ⇒ spec 的 p 仍是 top-32 候选口径
            if !self.device.dev.spec_rt.q_cfg_warned()
                && q_cfg.topk >= super::proposal_q::CAND
                && q_cfg.topp >= 1.0
            {
                owl_shared::log_warn!(
                    "spec",
                    "请求关掉采样截断(top_k={} top_p={})⇒ spec 的目标分布仍按 top-32 \
                     候选口径成形,与裸 decode 的整词表口径不同(只影响极端尾部质量)",
                    q_cfg.topk,
                    q_cfg.topp
                );
                self.device.dev.spec_rt.mark_q_cfg_warned();
            }
            let mut q = super::proposal_q::DraftQ::from_scores(super::proposal_q::QInput {
                scores: &scores,
                cand: &cand_u,
                depth,
                // 逐位置边际 = `topk_all` 值半区（`walk = unary` 时被读）
                unary: Some(&topk[..depth * 16]),
                walk: self.device.dev.spec_rt.walk(),
                cfg: &q_cfg,
                seed: q_seed,
                base_pos: fp,
                alpha: self.device.dev.spec_rt.q_alpha(),
                floor: self.device.dev.spec_rt.q_floor(),
            })?;
            // C3 观测面:请求截断草稿支撑的程度(>0 正常;持续很大 = 草稿头分布很平)
            super::mcnt("spec.q.trunc", q.truncated_steps() as u64);
            super::mcnt("spec.q.drop_ppm", (q.dropped_mass() * 1e6) as u64);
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
        let mut drafts: Vec<u32> = out.iter().map(|&v| v as u32).collect();
        self.apply_dflash_lookup(&mut drafts, lookup);
        self.ingress.tspec()?.spec_q_host = None;
        Ok(drafts)
    }

    /// DFlash2 lookup 融合(草稿头;depth 截断)。仅 `lookup` 开启时由调用方传入。
    pub(in crate::exec) fn apply_dflash_lookup(
        &self,
        drafts: &mut [u32],
        lookup: Option<&LookupProposal>,
    ) {
        let Some(p) = lookup else { return };
        let k = self.device.dev.spec_rt.depth().min(drafts.len());
        if k == 0 {
            return;
        }
        if fuse_lookup(
            &mut drafts[..k],
            p,
            LookupCfg::from_runtime(&self.device.dev.spec_rt),
        ) {
            mcnt("spec.lookup.hit", 1);
        }
    }

    /// **suffix 接管草稿头**（§21 步 1；二选一档）：`lookup_skip_propose` 开启
    /// 且后缀**强匹配**（`match_len >= nstrong`）⇒ 直接返回铺满 `depth` 位的
    /// 宿主侧草稿，调用方不再收割 DFlash2（省 `read_sel` 的 D2H 等待）。
    ///
    /// **propose 图仍照常发射**：草稿 KV 链由它的 `enc` 段逐轮物化，跳过发射
    /// 会给后续 propose 的窗口写出洞（`dflash_graph_round_launch` 的 enc 机制）。
    /// 未命中/未开档 = None ⇒ 旧路（含既有融合）。
    pub(in crate::exec) fn suffix_takeover_drafts(
        &self,
        lookup: Option<&LookupProposal>,
        depth: usize,
    ) -> Option<Vec<u32>> {
        if !self.device.dev.spec_rt.lookup_skip_propose {
            return None;
        }
        let p = lookup?;
        let cfg = LookupCfg::from_runtime(&self.device.dev.spec_rt);
        p.is_strong(cfg).then(|| p.full_drafts(depth))
    }

    /// 当前请求的 token 历史 = `prompt_ids + out`(out 末位 = 当前 token) + 本轮 verify 块 `tail`(首轮空;轮末 = `toks` = ids[0..=m],末位 bonus)。
    /// 只在 `[spec] lookup = true` 且 DFlash2 档调用。
    pub(in crate::exec) fn dflash_lookup_for_tail(
        &self,
        tail: &[u32],
    ) -> Result<Option<LookupProposal>> {
        if !self.device.dev.spec_rt.lookup {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let act = self.ingress.active_turn()?;
        // lookup 也只吃文本影子序列：图片占位不参与 n-gram。
        let mut hist = Vec::with_capacity(act.draft_text_ids.len() + act.out.len() + tail.len());
        hist.extend_from_slice(&act.draft_text_ids);
        hist.extend_from_slice(&act.out);
        hist.extend_from_slice(tail);
        let k = self.device.dev.spec_rt.depth();
        let cfg = LookupCfg::from_runtime(&self.device.dev.spec_rt);
        mcnt("spec.lookup.rounds", 1);
        let p = suffix_lookup(&hist, k, cfg);
        if let Some(p) = &p {
            mcnt("spec.lookup.match", p.match_len as u64);
        }
        mrec("spec.lookup", t0.elapsed());
        Ok(p)
    }

    /// DFlash2 propose(E5-DF3):噪声块 [anchor, MASK×7] @ pos..pos+7,
    /// 草稿 KV 窗口 [0, pos+8)(前缀 pos 行已物化 + 自块 8 行直读)。
    /// 返回 (草稿 host 表, 观测面块)。首轮(pos = fed)与轮末同式。
    pub(in crate::exec) async fn dflash_propose(
        &mut self,
        anchor: u32,
        target_pos: usize,
        draft_pos: usize,
        lookup: Option<&LookupProposal>,
    ) -> Result<Vec<u32>> {
        let d2 = self
            .device
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|d| d.dflash2_arc())
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "dflash_propose 需要 DFlash2 草稿头(装配不一致)".into(),
            })?;
        let rope = self
            .device
            .dev
            .spec_rt
            .draft_rope
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "draft rope 缺席(草稿档位不一致)".into(),
            })?
            .clone();
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        self.ingress.tspec()?.spec_q_host = None;
        let depth = d2.depth();
        let block = d2.block();
        // 噪声块 token/位置表(W = K+1 行)
        let mut toks = vec![anchor as f32];
        toks.resize(block, self.device.dev.spec_rt.mask_token() as f32);
        let toks_t = TensorOps::from_host(Dtype::F32, vec![block], &f32b(&toks));
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![block],
            &f32b(
                &(0..block)
                    .map(|i| (draft_pos + i) as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        let anchor_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[anchor as f32]));
        // 草稿 KV 叶子;自块槽表 = **物理槽 pos..pos+8**(sglang
        // assign_extend_cache_locs [prefix_len, prefix_len+block_size) 同位;
        // 曾误填 0..8 —— 每轮把位置 0..7 的 memory 前缀 KV 磨成噪声块
        // 残写,永久污染窗口头部 → AL=0 案真凶,2026-10-08 定谳)
        // 每会话一份草稿 ring（并发档；ring = 本 turn 的 GDN 行号）。
        let ring = self.ingress.active_turn()?.gdn_slot;
        let leaves = self.device.dev.pool.dflash_kv_leaves(ring).ok_or_else(|| {
            ModelError::EngineInvariant {
                what: "dflash KV 池句柄缺席(档位/池几何不一致)".into(),
            }
        })?;
        let bt = self.device.dev.pool.bt_leaf_flat();
        let (_bt_chain, _) = {
            let act = self.ingress.active_turn()?;
            let s = self.memory.session(act.session_id)?;
            // GDN 行 = turn 域资源(§28)
            (s.block_table.clone(), act.gdn_slot)
        };
        let page = self.device.page();
        // 块表覆盖自保(⑦ propose 跑在 fp = pos+m+1 = 下轮 fed 位,先于
        // 下轮 scheduler 的 ensure_for_len —— 跨页时 bt 未长,曾于 pos+8
        // 越 page 界 panic)。**grew → write_bt 同步律**:块表增长必须
        // 伴设备侧重写,否则 scheduler 下轮 grew=false 跳过 write_bt,
        // 烘焙块表停代(gate9 文本分歧 / gate10 空轮两案真凶)
        let (sid, grew) = {
            let act = self.ingress.active_turn()?;
            let (sid, grant) = (act.session_id, act.grant);
            let before = self.memory.session(sid)?.block_table.len();
            // **P0-4**：消费本 turn 的准入 Grant。
            let len = self
                .memory
                .bank
                .ensure_for_len(sid, grant, target_pos + block)?;
            (sid, len != before)
        };
        if grew {
            self.write_bt(sid).await?;
        }
        let (bt_chain, _) = {
            let act = self.ingress.active_turn()?;
            let s = self.memory.session(act.session_id)?;
            // GDN 行 = turn 域资源(§28)
            (s.block_table.clone(), act.gdn_slot)
        };
        if self.boot.probes.dflash_probe {
            owl_shared::log_debug!(
                "dflash-probe",
                "propose target_pos={target_pos} draft_pos={draft_pos} bt_len={} page={page}",
                bt_chain.len()
            );
        }
        // 噪声块自槽(经寻址权威;线性逻辑位)
        let self_slots: Vec<f32> = (0..block)
            .map(|i| self.device.dev.pool.draft_dflash_self_slot(draft_pos, i))
            .collect();
        let kvs: Vec<KvBuffers> = leaves
            .iter()
            .map(|(k, v)| KvBuffers {
                k_cache: k.clone(),
                v_cache: v.clone(),
                slots: TensorOps::from_host(Dtype::F32, vec![block], &f32b(&self_slots)),
                kv_lens: TensorOps::from_host(
                    Dtype::F32,
                    vec![block],
                    &f32b(
                        &(0..block)
                            .map(|i| (draft_pos + 1 + i) as f32)
                            .collect::<Vec<_>>(),
                    ),
                ),
                block_tables: bt.clone(),

                int8: None,
            })
            .collect();
        let mut ctx = ForwardCtx::minimal(block);
        // 草稿算子环境:几何 = **草稿自己**(hd=128 / GQA 比),其余随引擎 env
        ctx.env = self.device.dev.spec_rt.draft_env();
        let mut probe_roots: Vec<TensorOps> = Vec::new();
        let probe_on = self.boot.probes.dflash_probe;
        let kv_len_t =
            TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[(draft_pos + block) as f32]));
        let (hidden, drafts, _scores, logits, _cand, _topk) = d2.propose_block(
            &toks_t,
            &pos_t,
            &anchor_t,
            &kvs,
            &rope,
            self.device.dev.boot.model.embed(),
            &kv_len_t,
            &ctx,
            if probe_on {
                Some(&mut probe_roots)
            } else {
                None
            },
        );
        // ★ **peer 侧草稿树(按 peer 自己的块重建)**(P2.1-c,2026-10-19)
        //
        // 为什么不能复用 rank0 的树:ops 树里挂的是**设备块句柄**(embed 权重 /
        // 草稿池叶子 / 块表)—— rank0 的块在 peer 账本里**不存在** ⇒ peer 求值当场拒
        // (`owl_embed_f16: 槽 0 的块不在本账本`);而 `join2` 会等 rank0 到底 ⇒
        // 现场表现 = "挂住"(错被掩住 —— 纪律:可失败返回值不许丢)。
        // host 输入(tokens/pos/slots/kv_lens/bt_chain)两 rank 同值 ⇒ 只换块。
        let peer_tree = |p: &mut crate::engine::RankDev<D>| -> Result<owl_models::TensorOps> {
            let leaves_p =
                p.pool
                    .dflash_kv_leaves(ring)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "peer 草稿 KV 池句柄缺席".into(),
                    })?;
            let bt_p = p.pool.bt_leaf_flat();
            let kvs_p: Vec<KvBuffers> = leaves_p
                .iter()
                .map(|(k, v)| KvBuffers {
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![block], &f32b(&self_slots)),
                    kv_lens: TensorOps::from_host(
                        Dtype::F32,
                        vec![block],
                        &f32b(
                            &(0..block)
                                .map(|i| (draft_pos + 1 + i) as f32)
                                .collect::<Vec<_>>(),
                        ),
                    ),
                    block_tables: bt_p.clone(),

                    int8: None,
                })
                .collect();
            // ⚠️ 用 **peer 自己的 drafter / rope**(每 rank 各一份实例、各一套设备块;
            // 用 rank0 的 `d2`/`rope` 建树 ⇒ 权重块不在 peer 账本 ⇒ 当场拒)
            let d2_p = match p.spec_rt.drafter.as_ref().and_then(|d| d.dflash2_arc()) {
                Some(d) => d,
                None => {
                    return Err(ModelError::EngineInvariant {
                        what: "peer 草稿器缺席/非 DFlash2(镜像装配不一致)".into(),
                    })
                }
            };
            let rope_p =
                p.spec_rt
                    .draft_rope
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "peer 草稿 rope 缺席".into(),
                    })?;
            let (_, d_p, _, _, _, _) = d2_p.propose_block(
                &toks_t,
                &pos_t,
                &anchor_t,
                &kvs_p,
                rope_p,
                p.boot.model.embed(),
                &kv_len_t,
                &ctx,
                None,
            );
            Ok(d_p)
        };
        // 探针:首个 propose 的 hidden + 全部探针根落盘(python 逐阶段对拍;
        // **逐根独立 eval** —— multi 后段会把早根块回收复用,dtoh 读到陈旧
        // 块(root0 曾读出 1e6 级垃圾假象);单链重执行确定性,值可信)
        if self.boot.probes.dflash_probe && !self.device.dev.spec_rt.hid_dumped() {
            self.device.dev.spec_rt.mark_hid_dumped();
            for (i, r) in probe_roots.iter().enumerate() {
                let face = self.device.dev.graphs.session.face_mut();
                let b = owl_models::interpreters::eval_ops(r.step(), face).await?;
                let n: usize = r.shape().iter().product();
                let mut blk = vec![0u8; n * 2];
                face.dtoh(&b, &mut blk).await?;
                if let Err(e) = owl_shared::file_loader::write(
                    crate::probe_dump::probe_path(&format!("owl_p{i}.bin")),
                    &blk,
                ) {
                    owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
                }
            }
            let face = self.device.dev.graphs.session.face_mut();
            let b = owl_models::interpreters::eval_ops(hidden.step(), face).await?;
            let n: usize = hidden.shape().iter().product();
            let mut hbuf = vec![0u8; n * 2];
            face.dtoh(&b, &mut hbuf).await?;
            if let Err(e) = owl_shared::file_loader::write(
                crate::probe_dump::probe_path("owl_dflash_hid.bin"),
                &hbuf,
            ) {
                owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
            }
            let mut m = Vec::new();
            m.extend_from_slice(&(draft_pos as u32).to_le_bytes());
            m.extend_from_slice(&anchor.to_le_bytes());
            if let Err(e) = owl_shared::file_loader::write(
                crate::probe_dump::probe_path("owl_dflash_meta.bin"),
                &m,
            ) {
                owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
            }
            owl_shared::log_debug!(
                "dflash-probe",
                "{} probe roots + hidden 落盘(逐根独立 eval)target_pos={target_pos} draft_pos={draft_pos} anchor={anchor}",
                probe_roots.len()
            );
        }
        // 探针:logits 前 4 值 f16(NaN 定位;OWL_DFLASH_PROBE)
        let logits_probe = if self.boot.probes.dflash_probe {
            Some(logits.clone())
        } else {
            None
        };
        let (b, arena) = {
            let env0 = self.device.dev.spec_rt.draft_env();
            let tp0 = self.device.dev.boot.tp.clone();
            // peer 树必须在借 face 之前建(`peer_tree` 要 `&mut p` 读池/模型)
            let peer_t = match self.device.peer.as_mut() {
                Some(p) => Some(peer_tree(p)?),
                None => None,
            };
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match (peer, peer_t) {
                (None, _) => {
                    let face = dev.graphs.session.face_mut();
                    owl_models::interpreters::eval_ops_scoped_env(
                        drafts.step(),
                        face,
                        env0,
                        tp0.as_ref(),
                    )
                    .await?
                }
                (Some(p), Some(pt)) => {
                    // ★ **双 rank 镜像**(P2.1-c):草稿体里有 RowParallel 的 allreduce
                    // ⇒ 两 rank 必须同跑(否则 AR 失步)。单卡档 = 原路。
                    // 读数只取主 rank(确定性 ⇒ 两 rank 同值);**两半都校验**。
                    let env1 = p.spec_rt.draft_env();
                    let tp1 = p.boot.tp.clone();
                    let (f0, f1) = (dev.graphs.session.face_mut(), p.graphs.session.face_mut());
                    let peer_fut = async move {
                        let r = owl_models::interpreters::eval_ops_scoped_env(
                            pt.step(),
                            f1,
                            env1,
                            tp1.as_ref(),
                        )
                        .await;
                        if let Err(ref e) = r {
                            // **响亮**:peer 的错不许静默(join2 会等 rank0 到底 ⇒
                            // 不主动打就永远看不见;现场第一版就是"挂"的样子)
                            owl_shared::log_error!("spec-mirror", "peer 草稿 eval 失败: {e}");
                        }
                        r
                    };
                    let (r0, r1) = crate::exec::join2(
                        owl_models::interpreters::eval_ops_scoped_env(
                            drafts.step(),
                            f0,
                            env0,
                            tp0.as_ref(),
                        ),
                        peer_fut,
                    )
                    .await;
                    // **peer 的根与 arena 也要还**（N8）：两 rank 共用一本账，
                    // peer eval 的 `(root, candidates)` 若只 `r1?` 丢弃，就会
                    // 在 rank1 的 face 上留下整套草稿层残块（首轮 eager propose
                    // 每个 turn 一组，N4 清单里的 marlin×5/conv/embed/norm 就是它）。
                    let (b1, arena1) = r1?;
                    {
                        let face = p.graphs.session.face_mut();
                        let mut ids = arena1;
                        ids.push(b1.id);
                        ids.sort_unstable();
                        ids.dedup();
                        if !ids.is_empty() {
                            face.free(&ids).await?;
                        }
                    }
                    r0?
                }
                (Some(_), None) => {
                    return Err(ModelError::EngineInvariant {
                        what: "peer 束在场但草稿树缺席(镜像装配不一致)".into(),
                    });
                }
            }
        };
        if let Some(lp) = logits_probe {
            // 单遍 multi(共享 memo;独立 eval 重执行副作用层 = 原地
            // fused_add 累加 = 探针自污染 —— testkit 重放语义警告同源)
            let mut roots: Vec<TensorOps> = probe_roots.clone();
            roots.push(lp);
            let refs: Vec<&TensorOps> = roots.iter().collect();
            let outs = {
                let face = self.device.dev.graphs.session.face_mut();
                owl_models::interpreters::eval_ops_multi_env(
                    &refs,
                    face,
                    self.device.dev.spec_rt.draft_env(),
                    self.device.dev.boot.tp.as_ref(),
                )
                .await?
            };
            for (i, pr) in probe_roots.iter().enumerate() {
                let n: usize = pr.shape().iter().product();
                let mut pbuf = vec![0u8; n * 2];
                {
                    let face = self.device.dev.graphs.session.face_mut();
                    face.dtoh(&outs[i], &mut pbuf).await?;
                }
                // 探针根 dtype 随草稿(bf16 后同 2B,解析面分派)
                let parse2: fn([u8; 2]) -> f32 = if pr.dtype() == Dtype::BF16 {
                    |c| half::bf16::from_le_bytes(c).to_f32()
                } else {
                    |c| half::f16::from_le_bytes(c).to_f32()
                };
                let s: f32 = pbuf
                    .chunks_exact(2)
                    .take(512)
                    .map(|c| {
                        let v = parse2([c[0], c[1]]);
                        if v.is_nan() {
                            f32::NAN
                        } else {
                            v.abs()
                        }
                    })
                    .sum();
                let head: Vec<f32> = pbuf[..16]
                    .chunks_exact(2)
                    .map(|c| parse2([c[0], c[1]]))
                    .collect();
                owl_shared::log_debug!(
                    "dflash-probe",
                    "root{i} ({}) |x|前512和 = {s} head={head:?}",
                    pr.shape()
                        .iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join("x")
                );
            }
            let lb = outs.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "draft:logits root 缺席".into(),
            })?;
            let mut lbuf = vec![0u8; 7 * 248320 * 2];
            {
                let face = self.device.dev.graphs.session.face_mut();
                face.dtoh(lb, &mut lbuf).await?;
            }
            let lvals: Vec<f32> = lbuf[..16]
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            owl_shared::log_debug!("dflash-probe", "logits[0..4]={lvals:?}");
            // 槽 0 候选 vs 发出草稿(选择器诊断:topk 面若合理而 toks 离谱
            // = 码本项支配 walk;topk 已离谱 = hidden 坏)
            {
                let row0: Vec<(f32, usize)> = lbuf[..248320]
                    .chunks_exact(2)
                    .enumerate()
                    .map(|(i, c)| (half::f16::from_le_bytes([c[0], c[1]]).to_f32(), i))
                    .collect();
                let mut top: Vec<(f32, usize)> = row0.into_iter().collect();
                // 诊断面**不许 panic**:全非有限/空 logits(实测 NaN 步)时
                // `select_nth_unstable_by(7)` 会越界崩引擎 —— 先按实际长度夹紧。
                if !top.is_empty() {
                    let k = top.len().saturating_sub(1).min(7);
                    top.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }
                top.truncate(8);
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                owl_shared::log_debug!("dflash-probe", "slot0 lm_head top8 = {:?}", top);
            }
        }
        let mut out = {
            let face = self.device.dev.graphs.session.face_mut();
            // drafts 根 = select 单缓冲的 SliceView —— dtoh 回读整父块
            // [S·(K·K+1) f32],取前 S 个(dflash2.rs select 同坑,测试侧同修)
            let mut buf = vec![0u8; depth * (16 * 16 + 1) * 4];
            face.dtoh(&b, &mut buf).await?;
            // 根块 = drafts 的 **select 单缓冲**(`b` 是它的 SliceView)——
            // harvest 完就是 turn 域死块:必须与 arena 一起还,否则每轮漏一条
            // (`/debug/vram` 的 `turn:N` 列逐轮爬坡;2026-10-19 发射账取证:
            //  alloc→select→dtoh 三条之后既无 free 也不在 arena 候选里)。
            let mut ids = arena;
            ids.push(b.id);
            face.free(&ids).await?;
            buf.chunks_exact(4)
                .take(depth) // 父块 = select 单缓冲(SliceView dtoh 回整块);草稿仅前 K
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect::<Vec<_>>()
        };
        // eager 草稿路的 q：不在这里二次求值选择器树 —— 该树含 RowParallel
        // AR，单边重跑会与 peer 失步挂住（2026-10-23 实测）。首轮/无图档
        // 走旧的「目标抽样 == draft」等价式；图档在 `dflash_graph_round`
        // 用同图输出的 scores/topk 建 q。
        self.apply_dflash_lookup(&mut out, lookup);
        self.ingress.tspec()?.spec_q_host = None;
        if self.boot.probes.dflash_probe || self.boot.probes.draft_trace {
            owl_shared::log_debug!(
                "dflash-probe",
                "target_pos={target_pos} draft_pos={draft_pos} anchor={anchor} drafts={out:?}"
            );
            owl_shared::log_info!(
                "spec-diag",
                "propose eager turn={} ring={} target_pos={target_pos} draft_pos={draft_pos} anchor={anchor} drafts={out:?}",
                self.ingress.active_turn()?.id,
                self.ingress.active_turn()?.gdn_slot
            );
        }
        Ok(out)
    }

    /// DFlash2 encode(E5-DF2;sglang _append_target_hidden 同语义):
    /// verify 块行 [0..=m+1](taps 前缀视图)→ memory → 5 层 kv-only 写
    /// 草稿池 @ pos..pos+m+2。**含 bonus 行**(行 m+1)—— 噪声块前缀须
    /// 覆盖至下一空位,bonus 行不编 = 前缀未初始化读 = NaN 塌缩
    /// (sglang 靠上轮噪声行 0 残写覆盖同槽;owl 显式编,语义同)。
    /// 下轮重编行 0 幂等(同 token 同位确定性同值)。
    pub(in crate::exec) async fn dflash_encode(
        &mut self,
        d2: &std::sync::Arc<owl_models::layers::dflash2::DFlash2Draft>,
        taps: &[owl_iface::contract::Bytes],
        m: usize,
        draft_pos: usize,
    ) -> Result<()> {
        // 行数 = verify 块全行 W(运行时 K+1;taps 块仅 W 行,m=K 时
        // m+2=K+2 越界读 —— 多编行下轮被自块写/重编覆盖,幂等安全)
        let rows = (m + 2).min(d2.block());
        // 覆盖账只记**已验实**的行：`m+1` = 接受段 + bonus；`m+2` 之后是噪声块
        // 自槽的残写（下轮幂等覆盖），不能算"已覆盖"。读方只读 rank0 那份。
        self.device.dev.draft_cover.extend(draft_pos, m + 1);
        let rope = self
            .device
            .dev
            .spec_rt
            .draft_rope
            .as_ref()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "draft rope 缺席(草稿档位不一致)".into(),
            })?
            .clone();
        let dtype = self.device.dtype();
        let views: Vec<TensorOps> = taps
            .iter()
            .map(|b| TensorOps::of_block(b.id, dtype, vec![rows, d2.hidden()]))
            .collect();
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![rows],
            &f32b(
                &(0..rows)
                    .map(|i| (draft_pos + i) as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        // 编码槽表 = 文本紧凑位置(draft_pos..draft_pos+rows)
        let _page = self.device.page();
        let ring = self.ingress.active_turn()?.gdn_slot;
        let leaves = self.device.dev.pool.dflash_kv_leaves(ring).ok_or_else(|| {
            ModelError::EngineInvariant {
                what: "dflash KV 池句柄缺席(档位/池几何不一致)".into(),
            }
        })?;
        let bt = self.device.dev.pool.bt_leaf_flat();
        let kvs: Vec<KvBuffers> = leaves
            .iter()
            .map(|(k, v)| KvBuffers {
                k_cache: k.clone(),
                v_cache: v.clone(),
                slots: TensorOps::from_host(
                    Dtype::F32,
                    vec![rows],
                    &f32b(
                        &(0..rows)
                            .map(|i| self.device.dev.pool.draft_dflash_encode_slot(draft_pos, i))
                            .collect::<Vec<_>>(),
                    ),
                ),
                kv_lens: TensorOps::from_host(
                    Dtype::F32,
                    vec![rows],
                    &f32b(
                        &(0..rows)
                            .map(|i| (draft_pos + i + 1) as f32)
                            .collect::<Vec<_>>(),
                    ),
                ),
                block_tables: bt.clone(),

                int8: None,
            })
            .collect();
        let ctx = ForwardCtx::minimal(rows);
        let memory = d2.project_memory(&views, &ctx);
        // 三段 bisect(E5-DF3 同日十一):①memory 独立 eval ②multi 根=[memory]
        // ③encode multi → 各自读回行 0 |max|/池非零计,定位“in-multi 零、
        // standalone 有限”的分裂点(OWL_DFLASH_PROBE)
        let probe = self.boot.probes.dflash_probe;
        if probe {
            let b1 = {
                let face = self.device.dev.graphs.session.face_mut();
                owl_models::interpreters::eval_ops(memory.step(), face).await?
            };
            {
                let mut vb = vec![0u8; rows * 5120 * 2];
                let face = self.device.dev.graphs.session.face_mut();
                face.dtoh(&b1, &mut vb).await?;
                let mx = vb[..5120 * 2]
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32().abs())
                    .fold(0f32, f32::max);
                let nz = vb[..5120 * 2]
                    .chunks_exact(2)
                    .filter(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32() != 0.0)
                    .count();
                owl_shared::log_debug!(
                    "enc-bisect",
                    "①eval_ops(memory) 独立: 行0 非零={nz}/5120 |max|={mx:.4}"
                );
            }
            let refs1 = vec![&memory];
            let o1 = {
                let face = self.device.dev.graphs.session.face_mut();
                owl_models::interpreters::eval_ops_multi(
                    &refs1,
                    face,
                    self.device.dev.boot.tp.as_ref(),
                )
                .await?
            };
            {
                let mut vb = vec![0u8; rows * 5120 * 2];
                let face = self.device.dev.graphs.session.face_mut();
                face.dtoh(&o1[0], &mut vb).await?;
                let mx = vb[..5120 * 2]
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32().abs())
                    .fold(0f32, f32::max);
                let nz = vb[..5120 * 2]
                    .chunks_exact(2)
                    .filter(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32() != 0.0)
                    .count();
                owl_shared::log_debug!(
                    "enc-bisect",
                    "②multi 根=[memory]: 行0 非零={nz}/5120 |max|={mx:.4}"
                );
            }
        }
        let roots = d2.encode_kv(&memory, &pos_t, &kvs, &rope, &ctx);
        {
            let face = self.device.dev.graphs.session.face_mut();
            let refs: Vec<&TensorOps> = roots.iter().collect();
            // 副作用根口径:encode 的末位出参 = 契约 4 占位(核就地写池),没人读 ⇒ 收尾一并归还
            owl_models::interpreters::eval_ops_side_effect_env(
                &refs,
                face,
                self.device.dev.spec_rt.draft_env(),
                self.device.dev.boot.tp.as_ref(),
            )
            .await?;
        }
        if probe {
            let (k0, _) = &leaves[0];
            let kn: usize = k0.shape().iter().product();
            let mut kb = vec![0u8; kn * 2];
            {
                let face = self.device.dev.graphs.session.face_mut();
                let b = owl_models::interpreters::eval_ops(k0.step(), face).await?;
                face.dtoh(&b, &mut kb).await?;
            }
            let nz = kb
                .chunks_exact(2)
                .filter(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32() != 0.0)
                .count();
            owl_shared::log_debug!("enc-bisect", "③encode 后 K 池非零={nz}/{}", kn);
        }
        Ok(())
    }
}
