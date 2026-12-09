//! prefill chunk 执行半。

use super::*;

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **P3：SWA 前缀窗口回灌**。
    ///
    /// 前缀命中只保证 full 层 KV 可复用；SWA 环里是**上一轮 prompt 的尾**。
    /// 若新 prompt 从较早位置分叉，环尾不再等于本 prompt 的最近窗口。
    /// 这里在首个主 prefill chunk 之前，把 `[cached_start - window, cached_start)`
    /// 重算一遍：全层 K/V 写入同一会话链（full 层值确定、可覆盖），SWA 层
    /// 因而得到正确的最近窗口；不推进 `fed` / 不改会话账。
    ///
    /// 限制：`select_partial` 的视图链带洞，当前不走此路（响亮告警，见调用点）。
    async fn swa_prefix_warmup(
        &mut self,
        sid: u64,
        bt_chain: &[u32],
        cached_start: usize,
        gdn_slot: usize,
    ) -> Result<()> {
        let window = self.device.dev.pool.swa_window();
        if window == 0 || cached_start == 0 {
            return Ok(());
        }
        let warm_len = cached_start.min(window);
        let warm_start = cached_start - warm_len;
        let (ids, positions, prompt_ids) = {
            let act = self.ingress.active_turn()?;
            (
                act.prompt_ids[warm_start..cached_start].to_vec(),
                act.positions.clone(),
                act.prompt_ids.clone(),
            )
        };
        let mut host0 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            bank: None,
            sel: None,
            past_view: None,
            q_needed: false,
            vlm: None,
            draft_runs: &[],
            draft_compact: true,
            hc_in: None,
            hc_out: None,
        };
        let mut host1 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            bank: None,
            sel: None,
            past_view: None,
            q_needed: false,
            vlm: None,
            draft_runs: &[],
            draft_compact: true,
            hc_in: None,
            hc_out: None,
        };
        let t = std::time::Instant::now();
        let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
        match peer {
            None => {
                dev.prefill_chunk_enqueue(&mut host0, &ids, warm_start, false)
                    .await?;
            }
            Some(p) => {
                let (r0, r1) = crate::exec::join2(
                    dev.prefill_chunk_enqueue(&mut host0, &ids, warm_start, false),
                    p.prefill_chunk_enqueue(&mut host1, &ids, warm_start, false),
                )
                .await;
                r0?;
                r1?;
            }
        }
        mrec("prefill.swa_warm", t.elapsed());
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add(
                "kvmem.swa_recompute_tokens",
                warm_len as u64,
                file!(),
                line!(),
            )
        });
        owl_shared::log_info!(
            "swa-p3",
            "前缀窗口回灌: cached={cached_start} warm=[{warm_start},{cached_start}) t={warm_len} window={window}"
        );
        Ok(())
    }

    /// prefill chunk 执行(设备侧;块已在决策面切好)
    ///
    /// # FIXME(性能,**未做**;2026-12-04 归因后标记)
    ///
    /// **chunk 之间的 host 窗口与 GPU 计算没有重叠**。实测(Spark W4A8,
    /// 9394 tok / 11 chunk / 墙钟 639 ms / GPU ~490 ms):
    ///
    /// ```text
    /// 每 chunk 13.6 ms host（`prefill.chunk`），其中：
    ///   ~4 ms  Htod（ids/pos/lens/swa）      ← 不依赖页分配，**可重叠**
    ///   ~2 ms  write_select_view / fi_tables ← **依赖本 chunk 的页分配**，不可提前
    ///   ~7 ms  发射（4096 个段的构建 + 各 op 的 host 时间）← 需双 scratch 才能重叠
    /// ⇒ 乐观可吃回 70 ms（≈10% prefill），不是全部 110 ms。
    /// ```
    ///
    /// 两个硬约束（改之前先读 `prefill_chunk.rs` 的 `ChunkInputs::build`）：
    ///
    /// 1. `slots`/`bt`/FI 表是**页分配的产物**，chunk N 执行到一半才定
    ///    ⇒ chunk N+1 的 host 准备只能重叠 ids/pos/lens/swa 那一半；
    /// 2. `ChunkInputs` 的叶子是**池缓冲视图（地址固定）** ⇒ 双缓冲要另开
    ///    一套 scratch，而 `PoolPlan` 的 scratch 账是 boot 期算死的（262k 档紧）。
    ///
    /// 若要动手：做成 `[kernel] prefill_pipeline` 门控（默认关），先只覆盖
    /// 第 1 类（Htod 提前上传到**下一个 chunk 自己的**目标块），再评估第 3 类。
    /// 注意这是**共享 prefill 主路径**（Qwen3.8-27B / 262k 一并受影响）。
    pub(crate) async fn execute_prefill(
        &mut self,
        chunk_ids: Vec<u32>,
        base: usize,
        is_last: bool,
    ) -> Result<TurnEvent> {
        let t_slice = std::time::Instant::now();
        let (turn_id, sid) = {
            let act = self.ingress.active_turn()?;
            (act.id, act.session_id)
        };
        // **段边界提前释放(2026-10-20;客户端咽喉 + 提前收回)**:
        // 上一 chunk 的 `Turn(t)` 残块(arena 没盖住的,27B TP 实测 ≈94 MB/chunk,
        // 且只在 peer)在**本 chunk 分配之前**结清 —— 不留到 turn 收尾,
        // 否则长 prefill 会把 12 GB 余量一路吃穿(`vram-hard-budget`)。
        // `base == 0` 不动(turn 起点还有长命块要活过整轮)。
        if base > 0 {
            let (n, bytes) = self
                .memory
                .drain_turn_stale(&self.ingress, &mut self.device, turn_id, "prefill_boundary")
                .await?;
            if n > 0 {
                owl_shared::log_debug!(
                    "store",
                    "段边界提前释放:turn {turn_id} base={base} {n} 块 / {} KiB(上一 chunk 残块)",
                    bytes / 1024
                );
            }
        }
        // ── **VLM 首块备料**(2026-10-20 视觉接线 V2)──
        // 塔只在 prefill 首步跑;`Vlm::prepare` 建 host 表 + 塔图根,这里
        // **eval 成 turn 域设备叶**(merged),之后每个 chunk 只切表/注入。
        let need_vlm = {
            let act = self.ingress.active_turn()?;
            act.vlm.is_none() && !act.images.is_empty()
        };
        let t_vlm = std::time::Instant::now();
        if need_vlm {
            let (ids, images, positions, cached_start) = {
                let act = self.ingress.active_turn()?;
                (
                    act.prompt_ids.clone(),
                    act.images.clone(),
                    act.positions.clone(),
                    act.cached_start,
                )
            };
            // **TP2:两 rank 各备一份**(host 表同源;merged 各 rank 设备块)。
            // 缓存同样每 rank 一份:塔无 AR,但块 id/设备面各归各的。
            //
            // **2026-11-26 并发**：旧实现 rank0 await 完再 rank1，VLM
            // tower+combine 在 70k 带图 append 上实测 ~539ms；两 rank 的塔
            // 无数据依赖（各自缓存/设备块），必须 join2 重叠。prefill 的
            // `join2` 已是并发形态，VLM 这一半是漏网。
            let dbg = self.boot.probes.debug;
            // 视觉塔是否 TP：TP 档两 rank 必须**同时**跑塔（层内 allreduce
            // 需要双方参与）；非 TP 档保留 peer 权威塔 + 广播的延迟最优路径。
            let vision_tp = self
                .device
                .dev
                .boot
                .vlm
                .as_ref()
                .map(|v| v.tower().tp_world())
                .unwrap_or(1)
                > 1;
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            let [cache0, cache1] = &mut self.device.vlm_cache;
            let (prep0, prep1) = match peer {
                None => (
                    prepare_vlm_rank(
                        dev,
                        cache0,
                        &ids,
                        &images,
                        &positions,
                        cached_start,
                        dbg,
                        self.boot.cfg.knobs.vision_graph,
                    )
                    .await?,
                    None,
                ),
                Some(p) if vision_tp => {
                    // **TP 塔**：两 rank 各自跑本分片，层内 AR 要求锁步。
                    // 不能先 await rank0 再 await rank1（rank0 的 AR 会等不到
                    // rank1 入队，撞 5s 自旋超时）。
                    let (r0, r1) = crate::exec::join2(
                        prepare_vlm_rank(
                            dev,
                            cache0,
                            &ids,
                            &images,
                            &positions,
                            cached_start,
                            dbg,
                            self.boot.cfg.knobs.vision_graph,
                        ),
                        prepare_vlm_rank(
                            p,
                            cache1,
                            &ids,
                            &images,
                            &positions,
                            cached_start,
                            dbg,
                            self.boot.cfg.knobs.vision_graph,
                        ),
                    )
                    .await;
                    (r0?, Some(r1?))
                }
                Some(p) => {
                    // **peer 权威塔**：rank1 tower 实测更快（83 vs 192ms），
                    // 且 rank0 是关键路径。peer 备料后 D2H→H2D 广播 merged；
                    // rank0 不再跑塔/不再维护图像缓存。
                    let peer_prep = prepare_vlm_rank(
                        p,
                        cache1,
                        &ids,
                        &images,
                        &positions,
                        cached_start,
                        dbg,
                        self.boot.cfg.knobs.vision_graph,
                    )
                    .await?;
                    let dev_prep = broadcast_vlm_from_peer(dev, p, &peer_prep).await?;
                    (dev_prep, Some(peer_prep))
                }
            };
            let act = self.ingress.active_turn_mut()?;
            act.vlm = Some(prep0);
            act.vlm_peer = prep1;
        }
        // **VLM 备料分相**(2026-10-31 长上下文立案;2026-11-26 改为每 turn):
        // 塔有内容缓存，但 `inputs_with_positions` / merged 拼接仍是
        // O(prompt) 工作，且随图片窗口每轮重做。旧门 `base==0` 只在冷
        // prefill 记账，热追加 turn 的 VLM 成本完全不可见 ⇒ 现在只要本轮
        // 真的备过 VLM 就记一条（无图 turn 的 elapsed≈0，不污染样本）。
        if need_vlm {
            mrec("pf.vlm", t_vlm.elapsed());
        }
        // 调试门:prefill 块粒度(见 owl_shared::stepgate;`--step-gate` 控制)
        owl_shared::step_gate!("engine.prefill").await;
        // **锁①后半:块表按 chunk 增量长**(只在虚拟化档;2026-10-19)。
        //
        // 原行为:turn 起点一次性把块表按**整个 prompt** 长到位
        // (`scheduler.rs` 的 `ensure_for_len(prompt_len)`)—— 池 ≥ ctx 时从不暴露,
        // 但池 < ctx 时那一步就要一次性拿到几千页的槽 ⇒ **必 `Exhausted`**。
        // 虚拟化档改成"**用到哪长到哪**":本 chunk 要写的 `[base, base+t)` 落在
        // 哪几页就把表长到那几页,每步只增量 `chunk/page` 页;
        // 腾位由召回点的驻留调和(A/B 两轴)负责 —— 也正是超卖成立的方式。
        //
        // 幂等(`ensure_for_len` 只增不减)⇒ 非虚拟化档也调不坏(但为不改旧行为,
        // 只在本档执行)。
        if self.boot.cfg.knobs.kvmem_virtualization {
            let need = base + chunk_ids.len();
            // **槽预留前按需收口**(2026-10-27):在飞的下沉块票还占着设备槽,
            // `ensure_for_len` 拿不到足够的槽就会响亮失败。只要池里的自由槽
            // 够本 chunk 用,就把收口留到 **enqueue 之后**(GPU 已开算 —— 真正的
            // 重叠);不够才在这里等。不用一刀切同步:实测 64k 只触发 1~2 次。
            if self.memory.host.has_pending_out() {
                let page = self.device.page1();
                let grow = chunk_ids.len().div_ceil(page).max(1);
                if self.memory.leg_stats().slots_free < grow {
                    owl_shared::counter_inc!("select.rec.drain_for_slots");
                    self.memory.drain_pending_out().await?;
                }
            }
            let grant = self.ingress.grant_of_session(sid)?;
            // **P0-4**：消费本 turn 的准入 Grant（sessions+rel 的复合口在 Store）。
            self.memory.ensure_for_len(sid, grant, need)?;
        }
        // ── 主机侧事实(唯一取值点;两 rank 共用)────────────────────────
        let (bt_chain, gdn_slot, cached_start) = {
            let act = self.ingress.active_turn()?;
            let s = self.memory.session(act.session_id)?;
            (s.block_table.clone(), act.gdn_slot, act.cached_start)
        };
        // **P3：前缀命中后的 SWA 窗口回灌**（首 chunk 之前一次）。
        // 只有 SWA 模型、命中面非零、且本 chunk 正是命中面起点时需要。
        if base == cached_start && cached_start > 0 && self.device.dev.pool.kv_has_swa() {
            if self.telemetry.sel.has_view() {
                owl_shared::log_warn!(
                    "swa-p3",
                    "前缀命中 + 选择层视图：SWA 窗口回灌暂不支持（视图链带洞）⇒ 本轮回退为 full 层复用；请勿把该分支当完整 SWA 前缀语义"
                );
            } else {
                self.swa_prefix_warmup(sid, &bt_chain, cached_start, gdn_slot)
                    .await?;
            }
        }
        // PLE 的 n-gram 跨块上下文源。**克隆**（与 `positions` 同口径）：
        // 本函数后面要多次 `&mut self`，借 `ingress` 的切片活不到那里。
        let prompt_ids: Vec<u32> = self.ingress.active_turn()?.prompt_ids.clone();
        // **KVMem 最终 query replay**:末 chunk 前拍 GDN 快照。最终召回
        // 之后要回到这里，用新视图重跑本 chunk，否则末 token 的 hidden
        // 仍是旧视图算出的（选中块进不了当前 query）。
        let replay_armed = is_last && base > 0 && self.boot.cfg.knobs.query_replay;
        if replay_armed {
            let (pool, graphs) = (&mut self.device.dev.pool, &mut self.device.dev.graphs);
            pool.capture_replay_snap(graphs.session.face_mut(), gdn_slot)
                .await?;
        }
        // 部分驻留档的"过去"子集页链(host 面算好;两 rank 同值)
        let past_view = self.past_view_of(base, chunk_ids.len())?;
        let (vlm0, vlm1) = {
            let act = self.ingress.active_turn()?;
            (act.vlm.as_ref(), act.vlm_peer.as_ref())
        };
        let positions = self.ingress.active_turn()?.positions.clone();
        // **DFlash2 文本影子**：本 chunk 只把文本 run 的 taps 编进草稿 ring。
        let (draft_runs, draft_compact) = {
            let act = self.ingress.active_turn()?;
            (
                crate::exec::draft_text::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
                act.draft_text_ids.len() != act.prompt_ids.len(),
            )
        };
        // **廉价边界省 Q**：只有完整召回/诊断边界才需要 query 面。
        // 与 `coverage_analyze` 同一份调度算式（末边界预测 + recall_every）——
        // 不能在两处各写一个数。
        let q_needed = if self.boot.cfg.knobs.select_decode || self.boot.cfg.knobs.coverage_probe {
            let new_fed = base + chunk_ids.len();
            // **本步执行 turn**（`executing`）—— 多活跃时不能取 `active.first()`：
            // 轮转选中的可能是 #2，用别家 prompt 长度/快照点会切错块。
            let (prompt_len, msg_snaps, evict_snaps) = {
                let act = self.ingress.active_turn()?;
                (
                    act.prompt_ids.len(),
                    act.msg_snaps.clone(),
                    act.evict_snaps.clone(),
                )
            };
            let next_end = crate::scheduler::prefill_step_chunk_msg(
                new_fed,
                prompt_len,
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                crate::scheduler::prefill_align_page(
                    self.boot.cfg.knobs.prefix_cache,
                    self.device.page(),
                ),
                msg_snaps.as_slice(),
                evict_snaps.as_slice(),
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .map(|n| new_fed + n)
            .unwrap_or(new_fed);
            let last_boundary = next_end == new_fed || !next_end.is_multiple_of(self.device.page());
            self.boot.cfg.knobs.coverage_probe
                || last_boundary
                // `coverage_analyze` 先 `note_boundary()` 再取模；这里预判要
                // 用**下一个**边界序号，否则 k>1 时会在完整召回边界漏采 Q。
                || (self.telemetry.sel.boundaries() + 1).is_multiple_of(self.boot.cfg.knobs.recall_every.max(1))
        } else {
            false
        };
        let mut host0 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain: &bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            bank: Some(&mut self.memory.bank),
            sel: Some(&mut self.telemetry.sel),
            past_view: past_view.clone(),
            q_needed,
            vlm: vlm0,
            draft_runs: &draft_runs,
            draft_compact,
            hc_in: None,
            hc_out: None,
        };
        let mut host1 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid,
            bt_chain: &bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            bank: None, // peer:镜像路不给账房(草稿臂在本路响亮拒)
            sel: None,  // peer:诊断账只在主 rank
            past_view,
            q_needed,
            vlm: vlm1,
            draft_runs: &draft_runs,
            draft_compact,
            hc_in: None,
            hc_out: None,
        };
        // ── ① 两 rank **并发**入队半(同一份设备侧代码,各自 rank 束)──────
        // ⚠️ 必须并发:单边先行 ⇒ 对端 AR 自旋 5s 超时 + 游标永久失步
        // (2026-10-17 G8 定谳;host 在入队半里存在设备等待点,串行必死)
        let boot_seq = host0.boot_seq;
        let t_enq_wall = std::time::Instant::now();
        let tail0 = {
            if self.device.is_pipeline() {
                // **PP（2026-12-13 M2）**：首段（dev）先算 → 4 条流经 pinned
                // host → 末段（peer）续算。tail（末行 logits/token）只在末段。
                let hidden = self.device.dev.pool.geom.dims.hidden;
                let t = chunk_ids.len();
                let crate::running::DeviceSet { dev, peer, link, .. } = &mut self.device;
                let last = peer.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill: PP 档缺末段（peer）".into(),
                })?;
                let link = link.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill: PP 档缺 StageLink".into(),
                })?;
                let streams = link.streams();
                // **M4 度量（2026-12-16）**：串行两段的成本拆分 = stage0 / handoff / stage1。
                // 它是"乒乓能赚多少"的分母；判据：prefill 提升 ≥10% 才保留乒乓（§5 M4）。
                let mut hc_blocks: Vec<owl_iface::contract::Bytes> = Vec::new();
                host0.hc_out = Some(&mut hc_blocks);
                let t_s0 = std::time::Instant::now();
                dev.prefill_chunk_enqueue(&mut host0, &chunk_ids, base, is_last)
                    .await?;
                host0.hc_out = None;
                mrec("pp.pf.stage0", t_s0.elapsed());
                let t_link = std::time::Instant::now();
                let mut hs: Vec<TensorOps> = Vec::with_capacity(streams);
                for b in hc_blocks.iter() {
                    link.send(dev.graphs.session.face_mut(), b, t).await?;
                    let bytes = link.payload_bytes(t)?;
                    hs.push(TensorOps::from_host(
                        owl_models::contract::Dtype::F16,
                        vec![t, hidden],
                        bytes,
                    ));
                }
                mrec("pp.pf.handoff", t_link.elapsed());
                host1.hc_in = Some(hs.as_slice());
                let t_s1 = std::time::Instant::now();
                let tail = last
                    .prefill_chunk_enqueue(&mut host1, &chunk_ids, base, is_last)
                    .await?;
                host1.hc_in = None;
                mrec("pp.pf.stage1", t_s1.elapsed());
                tail
            } else {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            match peer {
                None => {
                    dev.prefill_chunk_enqueue(&mut host0, &chunk_ids, base, is_last)
                        .await?
                }
                Some(p) => {
                    let (r0, r1) = join2(
                        dev.prefill_chunk_enqueue(&mut host0, &chunk_ids, base, is_last),
                        p.prefill_chunk_enqueue(&mut host1, &chunk_ids, base, is_last),
                    )
                    .await;
                    let tail0 = r0?;
                    let tail1 = r1?;
                    // peer 归块(不读 —— 读数只在主 rank)
                    if let Some(t1) = tail1 {
                        let _ = p.prefill_harvest(t1, false).await?;
                    }
                    tail0
                }
            }
            }
        };
        let enq_wall = t_enq_wall.elapsed();
        mrec("prefill.enq.wall", enq_wall);
        // **在飞下沉收口**(2026-10-27):本 chunk 已入队 ⇒ GPU 已在算。
        // 这里 await 的回执包含 D2H + 宿主拷贝 + 首次 pinned 分配(64k 实测
        // **1.1 s/次**),它与本 chunk 的计算**无数据依赖** —— 让 host 等待和
        // GPU 计算并行,而不是把等待串到下一个边界前。
        //
        // 放 harvest **之前**是关键:harvest 会等 GPU 跑完,那就没有窗口了。
        self.memory.drain_pending_out().await?;
        // 主 rank 收割(**两 rank 都已入队之后**才读;borrow 已释放)
        let t_harv_wall = std::time::Instant::now();
        let mut last_row = self
            .device
            .harvest_prefill(&self.boot, &mut self.ingress, tail0, boot_seq)
            .await?;
        mrec("prefill.harv.wall", t_harv_wall.elapsed());
        let t_bnd = std::time::Instant::now();
        // E2c:块边界跨越 → GDN 快照拍摄(快照身份 = 边界块**内容身份**;
        // 物理块号会被回收复用,不可作键)
        let new_fed = base + chunk_ids.len();
        if self.device.paged() && new_fed.is_multiple_of(self.device.page()) {
            // **末边界预测**(纯 host;必须在拍快照**之前**算 —— 节奏化要用它):
            // 与 `coverage_analyze` 同一份调度算式(接口单源)。
            let (prompt_len, msg_snaps, evict_snaps, img_end_snap) = {
                let act = self.ingress.active_turn()?;
                (
                    act.prompt_ids.len(),
                    act.msg_snaps.clone(),
                    act.evict_snaps.clone(),
                    act.img_spans.iter().any(|sp| sp.end == new_fed),
                )
            };
            let next_end = crate::scheduler::prefill_step_chunk_msg(
                new_fed,
                prompt_len,
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                crate::scheduler::prefill_align_page(
                    self.boot.cfg.knobs.prefix_cache,
                    self.device.page(),
                ),
                msg_snaps.as_slice(),
                evict_snaps.as_slice(),
                crate::engine::SNAP_MSG_MIN_SPAN,
            )
            .map(|n| new_fed + n)
            .unwrap_or(new_fed);
            let last_boundary = next_end == new_fed || !next_end.is_multiple_of(self.device.page());
            let msg_snap = msg_snaps.binary_search(&new_fed).is_ok();
            // **独立 prefill 边界序号**（2026-11-25）：快照/索引节奏不能借用
            // `sel.boundaries()` —— 后者只在 coverage/select 开启时推进，3080
            // 现役档会永远为 0，周期快照从不拍，100K 中途前缀只能退到 32。
            self.telemetry.sel.note_prefill_boundary();
            let prefill_bnd = self.telemetry.sel.prefill_boundaries();
            // **可删图锚点**（2026-11-13）：必须无条件拍 —— 删除发生时它是
            // “图前前缀”唯一的 GDN 恢复面（尾快照会落在被删页上被安全拒绝）。
            let evict_snap = evict_snaps.binary_search(&new_fed).is_ok();
            // GDN 快照**节奏化**(2026-10-20):末边界 + 每 `SNAP_EVERY` 个 chunk 一个锚点。
            // 冷 prefill 每边界都拍 = 槽满后每拍一次 DtoH(159 MB ≈ 31 ms);
            // 复用只需要**末边界**(append 场景)与稀疏锚点(分叉场景)。
            // **按边界序号**数锚点,不按 token 位置整除(2026-10-27 定谳):
            // 首块常被页对齐/消息边界切成 32 之类 ⇒ 步长虽然是 chunk,但**起点
            // 不是 chunk 的整数倍** ⇒ `new_fed % (chunk × N)` 永不为 0,
            // 整条锚点节奏失效。实测 48k(边界 = 32, 2080, 4128, …)只拍了
            // 「首块 + 末边界」两张 ⇒ `reuse_face` 只能退到 1 块,
            // **前缀缓存复用率 ≈ 0(等价全量重算)**。
            // 修法与 `index_every` 同源(那里早就用边界序号了,教训同源)。
            // **锚点间距自适应（2026-12-03）**：`SNAP_EVERY` 是"每 N 个 chunk"，
            // 而 chunk 是吞吐旋钮（512/1024/2048）⇒ 复用粒度被它偷偷绑死：
            // chunk=2048 时锚点间隔 = 8192 tok，于是
            //   · 4K 级 prompt 在末边界之前**一张锚点都没有** ⇒ 回缩/分叉请求
            //     命中面直接裁到 0（现场 `A=a1+a2` → `A'=a1` cached=0）；
            //   · 20K 级 prompt 只能退到 8192。
            // 正确口径是"**槽够密就密拍**"：本次 prefill 的 chunk 数 ÷ 快照设备
            // 槽数 = 能覆盖全程的最小间距；超过 `SNAP_EVERY` 才回落到它
            // （长上下文维持原来的 4×chunk，不额外加 DtoH 成本）。
            // **密度计划优先（2026-12-03）**：`submit` 已按
            // `snap_density_pages` 把等间距点写进 `msg_snaps`（与 tail/fork
            // 锚点同一份计划），prefill 只要在那些边界上拍就行 ——
            // 再按 `anchor_every` 额外拍会产生**布局外的快照**（占会话资产
            // 却不被选中复用，白白挤掉别的锚点）。
            // 密度关闭（`snap_density_pages = 0`）时才回到旧的节奏臂。
            let chunk = self.boot.cfg.prefill_chunk.max(1);
            let snap_slots = self.boot.cfg.knobs.snap_device_slots.max(1);
            let total_chunks = prompt_len.div_ceil(chunk).max(1);
            let every = crate::exec::phases::anchor_every(total_chunks, snap_slots);
            let cadence =
                self.boot.cfg.knobs.snap_density_pages == 0 && prefill_bnd.is_multiple_of(every);
            let snap_keep = last_boundary || cadence || msg_snap || evict_snap || img_end_snap;
            // **索引采集节奏**：与 `coverage_analyze` 的完整召回同拍 ——
            // 廉价边界只攒身份/页号，不触发 D2H；下次完整召回前一次补齐。
            // `coverage_probe` 诊断档要求每边界都有索引 ⇒ 全采。
            let index_every = self.boot.cfg.knobs.index_cadence();
            let index_now = self.boot.cfg.knobs.coverage_probe
                || last_boundary
                || img_end_snap
                || prefill_bnd.is_multiple_of(index_every);
            // GDN 快照拍摄(**唯一入口** `capture_gdn_snap`:链推进 + 增量登记 +
            // 索引采集 + 快照;内部已 TP 感知 —— peer 在场时两 rank 各拍各自的池,
            // store 的 state 账仍单份)。
            self.capture_gdn_snap(sid, new_fed, snap_keep, index_now)
                .await?;
            // ── B 轴选择层(生产面 + 可选诊断面)──
            // 必须**晚于**边界事件:索引/快照刚登记完,候选块才齐(§8.4)。
            // 两扇门:`select_decode`(生产)= 打分/选择/视图/调和;
            // `coverage_probe`(诊断)= 额外算真实质量与覆盖率读数。
            if self.boot.cfg.knobs.coverage_probe || self.boot.cfg.knobs.select_decode {
                // 末边界/下一边界预测已在**拍快照之前**算好(`last_boundary`)
                self.coverage_analyze(sid, new_fed, last_boundary).await?;
            }
        }
        // ── **KVMem 最终 query replay**(P0;2026-10-23)──────────────
        //
        // 论文 §5.2:最终 recall/视图装配后，在**新视图**上重跑 current
        // query，再 decode。这里 current query = 末个 prefill chunk。
        // GDN 已回到 chunk 起点；KV 槽/链不动（重跑只覆盖同位置 K/V）。
        if replay_armed && is_last {
            if self.device.peer.as_mut().is_some() {
                return Err(ModelError::Msg(
                    "query_replay:当前只支持单卡(TP replay 另立刀)".into(),
                ));
            }
            {
                let (pool, graphs) = (&mut self.device.dev.pool, &mut self.device.dev.graphs);
                pool.restore_replay_snap(graphs.session.face_mut(), gdn_slot)
                    .await?;
            }
            let replay_bt = self.memory.session(sid)?.block_table.clone();
            let replay_past = self.past_view_of(base, chunk_ids.len())?;
            let (replay_runs, replay_compact) = {
                let act = self.ingress.active_turn()?;
                (
                    crate::exec::draft_text::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
                    act.draft_text_ids.len() != act.prompt_ids.len(),
                )
            };
            let mut replay_knobs = self.boot.cfg.knobs.clone();
            replay_knobs.select_decode = false;
            replay_knobs.coverage_probe = false;
            let vlm_replay = self.ingress.active_turn()?.vlm.as_ref();
            let positions_replay = self.ingress.active_turn()?.positions.clone();
            let tail = {
                let mut host = ChunkHost {
                    boot_seq: self.boot.seq,
                    probes: self.boot.probes,
                    knobs: &replay_knobs,
                    sid,
                    bt_chain: &replay_bt,
                    prompt_ids: &prompt_ids,
                    positions: &positions_replay,
                    gdn_slot,
                    bank: None,
                    sel: None,
                    past_view: replay_past,
                    q_needed: false,
                    vlm: vlm_replay,
                    draft_runs: &replay_runs,
                    draft_compact: replay_compact,
                    hc_in: None,
                    hc_out: None,
                };
                self.device
                    .dev
                    .prefill_chunk_enqueue(&mut host, &chunk_ids, base, true)
                    .await?
            };
            let replay_row = self
                .device
                .harvest_prefill(&self.boot, &mut self.ingress, tail, boot_seq)
                .await?;
            if replay_row.is_some() {
                last_row = replay_row;
            }
            owl_shared::log_info!(
                "kvmem-replay",
                "query replay:ctx={} base={} t={} view={} 页(新视图上重跑末 chunk)",
                new_fed,
                base,
                chunk_ids.len(),
                self.telemetry
                    .sel
                    .view()
                    .map(|v| v.pages.len())
                    .unwrap_or(0)
            );
        }
        if is_last && self.boot.probes.dflash_probe {
            let p = self.telemetry.sel.prof();
            owl_shared::log_info!(
                "kvmem-prof",
                "boundaries={} full={} cheap={} | index={:.1} qface={:.1} mass={:.1} score={:.1} paper={:.1} select={:.1} view={:.1} reconcile={:.1} | total={:.1}ms",
                p.boundaries,
                p.recall_full,
                p.recall_cheap,
                p.index_ms,
                p.q_face_ms,
                p.mass_ms,
                p.score_ms,
                p.paper_ms,
                p.select_ms,
                p.view_ms,
                p.reconcile_ms,
                p.total_ms
            );
            owl_shared::log_info!(
                "kvmem-prof",
                "qface 拆：toh={:.1} dec={:.1} free={:.1} derope={:.1} mass={:.1}",
                p.q_toh_ms,
                p.q_dec_ms - p.q_free_ms,
                p.q_free_ms,
                p.q_derope_ms,
                p.q_mass_ms
            );
        }
        // **边界事件计时 → metrics**(2026-10-18 T1):前向已有 `prefill.chunk`
        // (prefill_chunk.rs 内部记),这里补“边界那一半”(快照 + 召回/打分/调和)
        // ⇒ “每 chunk 随 ctx 变慢”在 `/debug/perf` 里直接分两半,不再靠打印。
        mrec("prefill.bnd", t_bnd.elapsed());
        // **边界后的兜底收口**:上面的重叠点是"下个 chunk 入队后",但**末个 chunk**
        // 没有下一个 chunk —— 留在飞的下沉就是槽泄漏(池会在 decode 阶段凭空少一半)。
        // 重复调是幂等 no-op(已收口就立即返回)。
        self.memory.drain_pending_out().await?;
        // **逐 chunk 显存轨迹**(`OWL_VRAM_DBG=1`;262k 冲刺的取证面):
        // live/free 测在**边界之后** —— 判“中间件是否归还”。计时已改走 metrics。
        self.ingress.active_turn_mut()?.fed += chunk_ids.len();
        // **多会话边界屏障（2026-11-24）**：prefill 的非末 chunk 以前不入队回读，
        // GPU 可能仍在跑；调度切到另一 turn 的 decode/verify 时会重用共享
        // scratch / graph 输入槽（session 图 / FI int_ws），造成两个 active turn
        // 的 greedy 结果分叉。prefill 是低频段（chunk=1024），在边界对两个 rank
        // 做一次显式同步，代价 ≪ 一 chunk 的计算。末 chunk 本来就要读 logits
        //（天然同步），这里只覆盖 `!is_last` 的返回路径。
        if !is_last {
            self.device.dev.graphs.session.face_mut().sync().await?;
            if let Some(p) = self.device.peer.as_mut() {
                p.graphs.session.face_mut().sync().await?;
            }
            // 块落定,无文本产出 —— 不谎报 Idle
            let act = self.ingress.active_turn()?;
            if self.boot.probes.step_profile {
                owl_shared::log_info!(
                    "prefill-prof",
                    "turn={turn_id} base={base} t={} last=false wall={:?}",
                    chunk_ids.len(),
                    t_slice.elapsed()
                );
            }
            return Ok(TurnEvent::Prefill {
                turn: turn_id,
                fed: act.fed,
                total: act.prompt_ids.len(),
            });
        }
        // 末块:末行采样(eos / 预算 / Token)
        let ev = self
            .sample_and_emit(last_row.ok_or_else(|| ModelError::EngineInvariant {
                what: "末块缺 logits(采样面与声明不一致)".into(),
            })?)
            .await?;
        if self.boot.probes.step_profile {
            owl_shared::log_info!(
                "prefill-prof",
                "turn={turn_id} base={base} t={} last=true wall={:?}",
                chunk_ids.len(),
                t_slice.elapsed()
            );
        }
        // **首 token 先返回**（2026-11-26）：DFlash2 草稿 KV encode 只服务
        // 后续 spec propose；旧实现虽然注释说“首 token 已投递”，实际在
        // `execute_prefill` 返回前 drain，服务面要等 encode 完才收到 Token
        // （56-token append 实测白吃 21–26ms）。现在改到下一次 `pump` 的
        // 调度前 drain：Token 事件先出队，TTFT 不再含草稿 encode。
        Ok(ev)
    }
}
