//! prefill chunk 执行半。



mod chunk;
pub(crate) use chunk::*;
use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::interpreters::eval_ops_scoped_env;
use owl_models::layers::qwen35::gdn::GdnBuffers;
use owl_models::module::{FiPrefillCtx, ForwardCtx, KvBuffers};
use owl_models::TensorOps;

use crate::sched::turn::TurnEvent;
use crate::utils::{
    join2, mrec,
};
use crate::debug as nanprobe;
use crate::sched::turn::{broadcast_vlm_from_peer, prepare_vlm_rank};

type Result<T> = std::result::Result<T, ModelError>;

impl<D: DeviceClient> crate::engine::Engine<D> {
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
            mtp_inherited_pages: self.session_runtime.mtp_inherited(sid),
            bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            reset_qsa_carry: true,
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
            mtp_inherited_pages: self.session_runtime.mtp_inherited(sid),
            bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot,
            reset_qsa_carry: true,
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
                let (r0, r1) = crate::utils::join2(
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

    /// **prefill 的「边界那一半」**（唯一产地；M4 步②抽出，2026-12-16）。
    ///
    /// 覆盖：末边界预测 → 快照/索引节奏 → `capture_gdn_snap` → 选择层分析。
    /// 调用者负责 `new_fed` = **已入队**的 chunk 末端。
    ///
    /// 为什么抽成方法（而不是在乒乓档里再写一份）：乒乓档必须让「上一 chunk
    /// 的边界事件」发生在 **本 chunk 的 stage0 入队之前** —— 否则设备侧快照
    /// 的 D2H 按流序排在本 chunk 的核之后，拍到的就是 chunk c 之后的状态。
    /// 同一段逻辑出现两份 = 迟早两份对不上（`coverage_analyze` 与
    /// `q_needed` 已经因为「两处各写一个算式」踩过）。
    async fn prefill_boundary(&mut self, sid: u64, new_fed: usize) -> Result<()> {
        let t_bnd = std::time::Instant::now();
        // E2c:块边界跨越 → GDN 快照拍摄(快照身份 = 边界块**内容身份**;
        // 物理块号会被回收复用,不可作键)
        if self.device.paged() && new_fed.is_multiple_of(self.device.page()) {
            // **末边界预测**(纯 host;必须在拍快照**之前**算 —— 节奏化要用它):
            // 与 `coverage_analyze` 同一份调度算式(接口单源)。
            let (prompt_len, msg_snaps, evict_snaps, img_end_snap) = {
                let act = self.ingress.active_turn()?;
                let msg_snaps = self
                    .ingress
                    .active_snap_points(act.id)
                    .map(|s| s.to_vec())
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: format!("活跃 turn {} 的快照布局不在 engine 账", act.id),
                    })?;
                (
                    act.prompt_ids.len(),
                    msg_snaps,
                    act.evict_snaps.clone(),
                    act.img_spans.iter().any(|sp| sp.end == new_fed),
                )
            };
            let next_end = crate::sched::prefill_step_chunk_msg(
                new_fed,
                prompt_len,
                self.boot.cfg.prefill_chunk,
                crate::engine::PREFILL_TAIL_MERGE,
                crate::sched::prefill_align_page(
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
            let every = crate::sched::turn::anchor_every(total_chunks, snap_slots);
            let cadence =
                self.boot.cfg.knobs.snap_density_pages == 0 && prefill_bnd.is_multiple_of(every);
            let snap_keep = last_boundary || cadence || msg_snap || evict_snap || img_end_snap;
            // **索引采集节奏**：与 `coverage_analyze` 的完整召回同拍 ——
            // 廉价边界只攒身份/页号，不触发 D2H；下次完整召回前一次补齐。
            // `coverage_probe` 诊断档要求每边界都有索引 ⇒ 全采。
            let index_every = crate::kvmem::index_cadence(self.boot.cfg.knobs.recall_every);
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
        // **边界事件计时 → metrics**(2026-10-18 T1):前向已有 `prefill.chunk`
        // (prefill_chunk.rs 内部记),这里补“边界那一半”(快照 + 召回/打分/调和)
        // ⇒ “每 chunk 随 ctx 变慢”在 `/debug/perf` 里直接分两半,不再靠打印。
        mrec("prefill.bnd", t_bnd.elapsed());
        Ok(())
    }

    /// **`q_needed` 判据**（唯一产地；M4 步②抽出）。
    ///
    /// 廉价边界省 Q：只有完整召回/诊断边界才需要 query 面。与
    /// `coverage_analyze` 同一份调度算式（末边界预测 + recall_every）——
    /// 乒乓档要为**上一 chunk** 重算同一个数，两处各写一遍必然漂。
    fn prefill_q_needed(&self, new_fed: usize) -> Result<bool> {
        if !(self.boot.cfg.knobs.select_decode || self.boot.cfg.knobs.coverage_probe) {
            return Ok(false);
        }
        // **本步执行 turn**（`executing`）—— 多活跃时不能取 `active.first()`：
        // 轮转选中的可能是 #2，用别家 prompt 长度/快照点会切错块。
        let (prompt_len, msg_snaps, evict_snaps) = {
            let act = self.ingress.active_turn()?;
            let msg_snaps = self
                .ingress
                .active_snap_points(act.id)
                .map(|s| s.to_vec())
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("活跃 turn {} 的快照布局不在 engine 账", act.id),
                })?;
            (
                act.prompt_ids.len(),
                msg_snaps,
                act.evict_snaps.clone(),
            )
        };
        let next_end = crate::sched::prefill_step_chunk_msg(
            new_fed,
            prompt_len,
            self.boot.cfg.prefill_chunk,
            crate::engine::PREFILL_TAIL_MERGE,
            crate::sched::prefill_align_page(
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
        Ok(self.boot.cfg.knobs.coverage_probe
            || last_boundary
            // `coverage_analyze` 先 `note_boundary()` 再取模；这里预判要
            // 用**下一个**边界序号，否则 k>1 时会在完整召回边界漏采 Q。
            || (self.telemetry.sel.boundaries() + 1)
                .is_multiple_of(self.boot.cfg.knobs.recall_every.max(1)))
    }

    /// **段边界提前释放**（M4 步②抽出：乒乓档必须把它挪到管道消费之后）。
    ///
    /// 上一 chunk 的 `Turn(t)` 残块（arena 没盖住的，27B TP 实测 ≈94 MB/chunk，
    /// 且只在 peer）在本 chunk 分配之前结清 —— 不留到 turn 收尾，否则长
    /// prefill 会把 12 GB 余量一路吃穿（`vram-hard-budget`）。
    ///
    /// **安全前提**：`free` 只发驱动 free（不等设备），所以它必须发生在
    /// 「上一 chunk 的输入块已无人读」之后。串行档由 chunk 尾的整流同步保证；
    /// 乒乓档由 `htod_borrowed` 在 server 侧对 COMPUTE 的整流保证。
    async fn drain_prefill_stale(
        &mut self,
        turn: u64,
        base: usize,
        tag: &'static str,
        only: Option<u8>,
        keep_extra: &[u64],
    ) -> Result<()> {
        // **解释器块池的缓存块是豁免集**（2026-12-15 定谳）：池 `give_back` 入池
        // 的块在 store 块账上仍是 `Turn(t)` 在借（入池不发 free）⇒ 若被本清扫当
        // “上一 chunk 残块”清掉，池的空闲表就留下**已死 id**，下一 chunk 从池里
        // 取出来写 = `DeadBlock`（首请求 500）或静默脏数据。池的生命周期只由池
        // 自己（`drain_interp_pool`）决定。
        let mut keep: Vec<u64> = keep_extra.to_vec();
        // 两个 rank 的池缓存都进豁免集（清扫内部按 rank 过滤，多余的 id 无害）
        keep.extend(self.device.dev.interp_pool_cached());
        if let Some(peer) = self.device.peer.as_ref() {
            keep.extend(peer.interp_pool_cached());
        }
        let (n, bytes) = self
            .drain_turn_stale(turn, tag, only, &keep)
            .await?;
        if n > 0 {
            owl_shared::log_debug!(
                "store",
                "段边界提前释放:turn {turn} base={base} {n} 块 / {} KiB(上一 chunk 残块)",
                bytes / 1024
            );
        }
        Ok(())
    }

    /// **PP 入队相（两级乒乓）**（M4 步②；2026-12-16）。
    ///
    /// 串行档每 chunk 是 `stage0(c) → handoff(D2H，等首段算完) → stage1(c)`，
    /// 三段各自等设备 ⇒ 两卡「零并行」（nsys：同忙 **0.0 ms**）。
    ///
    /// 一级乒乓（只把末段入队延后一拍、D2H 留在产出拍）**不付钱**：设备确实
    /// 重叠了（同忙 0→51 ms），但 host 在那一拍阻塞在 D2H 上等首段算完
    /// （≈92 ms）⇒ `prefill.enq.wall` 204.0 vs 串行 204.6（噪声内）。
    ///
    /// 所以这里两级都延后一拍（`pp_ready` = 已读回待入队的末段，
    /// `pp_inflight` = 还在设备上的首段出口）：
    ///
    /// ```text
    /// call c: [stage1(c−2) 入队] → [边界(c−2)] → [D2H hs(c−1)] → [stage0(c) 入队]
    ///          ^^^^^^^^^^^^^^^^^^ 93 ms host               ^^ 等待≈0（首段(c−1) 的
    ///                                                          92 ms 设备时间已被上面
    ///                                                          的 93 ms host 盖住）
    /// ```
    ///
    /// 于是每 chunk 墙钟 ≈ 两段 host 入队之和（≈131 ms），串行档的
    /// 「首段设备时间」那一桶（≈70–92 ms）不再出现在关键路径上。
    ///
    /// 四条硬纪律（改之前先读施工单 §M4）：
    /// 1. 边界(c−2) 必须早于 stage0(c) 入队（设备侧快照按流序拍，否则拍到 c 之后）；
    /// 2. 载荷身份不匹配 = 上一 turn 被弃置 ⇒ 响亮处置（见 `pp_ident`）；
    /// 3. 末块**不延后**：把两级里剩下的全冲干净再出 tail，采样面只认它；
    /// 4. 残块回收必须**分 rank、在对的时机**（见 `drain_prefill_stale` 调用点）。
    async fn prefill_pp(
        &mut self,
        chunk: PpChunk<'_>,
        chunk_ids: &[u32],
    ) -> Result<Option<crate::sched::PrefillTail>> {
        let t = chunk_ids.len();
        let id = (chunk.turn, chunk.sid, chunk.gdn_slot);
        let reset_qsa_carry = self.ingress.active_turn()?.cached_start == chunk.base;
        // **P2P 档（2026-12-16）**：host 不碰载荷、也不等设备 —— 次序由设备侧
        // 游标（`owl_ho_publish/wait`）钉住 ⇒ 单级即可（两级档是 host bounce 的补丁）。
        // **默认关**（2026-12-16 实测）：P2P 档跑通且逐位，但末段入队里多出
        // ≈56 ms/chunk（single-level 把等待露出来了，见施工单 §M4-D2D 的
        // "待劈开的 144 ms"）。在拿到 ≤ 两级档（112 ms）之前不让它当缺省 ——
        // 打开 = 把下面这个常量改 true（一行，供货给下一次实验）。
        const PP_P2P_DEFAULT: bool = true;
        if PP_P2P_DEFAULT && self.device.pp_p2p.is_some() {
            return self.prefill_pp_p2p(chunk, chunk_ids).await;
        }
        // **两级只在"干净吞吐档"开**（2026-12-16 实测定谳）：两级把边界事件
        // 推到 stage0(c) 之后两拍，而 `capture_gdn_snap` 的 D2H 是**按秩流序**
        // 拍的 —— 首段此时已经排了 stage0(c−1)，快照/索引会取到**晚一拍**的
        // 状态（`pp_snapshot_two_phase` 实测：复用轮答非所问）。有快照/选择层
        // 在场时退回一级（边界在 stage0(c) 之前 ⇒ 流序正确），代价 = 不赚
        // （= 串行档），但**不许静默错值**。
        //
        // 两级要覆盖快照档，需要把 `capture_gdn_snap` 拆成"首段半 / 末段半"
        // 分别在对的时刻拍（施工单 §M4 后续项），不是调参能解决的。
        let deep = !(self.boot.cfg.knobs.prefix_cache
            || self.boot.cfg.knobs.select_decode
            || self.boot.cfg.knobs.coverage_probe);
        // ① 上上 chunk 的末段（ready 槽）：入队 + 它的边界事件。
        if let Some(p) = self.device.pp_ready.take() {
            if self.pp_ident((p.turn, p.sid, p.gdn_slot), id, chunk.base, "ready")? {
                // 在这之前 peer 的上一拍（c−3 的末段）早已收尾 —— 但 host 只能
                // 靠整流来证明；整流一次（稳态开销≈0），再回收 peer 的残块。
                if let Some(peer) = self.device.peer.as_mut() {
                    peer.graphs.session.face_mut().sync().await?;
                }
                self.drain_prefill_stale(chunk.turn, chunk.base, "prefill_pp_peer", Some(1), &[])
                    .await?;
                let _ = self.pp_flush_stage1(&p, false).await?;
                self.prefill_boundary(p.sid, p.base + p.t).await?;
            }
        }
        // ② 上一 chunk 的首段出口（inflight 槽）：**现在**才 D2H —— 它前面垫着
        //    上面那一整段 host 工作（≈93 ms），首段设备时间已被盖住 ⇒ 等待≈0。
        if let Some(inf) = self.device.pp_inflight.take() {
            if self.pp_ident(
                (inf.turn, inf.sid, inf.gdn_slot),
                id,
                chunk.base,
                "inflight",
            )? {
                let hs = self.pp_read_hs(&inf.blocks, inf.t).await?;
                // D2H 已排空 COMPUTE(= 首段全算完) ⇒ 此刻回收首段残块才安全。
                self.drain_prefill_stale(chunk.turn, chunk.base, "prefill_pp_first", Some(0), &[])
                    .await?;
                self.device.pp_ready = Some(crate::engine::PpPipe {
                    hs,
                    t: inf.t,
                    chunk_ids: inf.chunk_ids,
                    base: inf.base,
                    turn: inf.turn,
                    sid: inf.sid,
                    gdn_slot: inf.gdn_slot,
                    slot: 0,
                    seq: 0,
                });
            }
        }
        // ③ 本 chunk 的首段（出口 = 4 条流；head 不在这一段 ⇒ 不该有 tail）。
        let mut hc_blocks: Vec<owl_iface::contract::Bytes> = Vec::new();
        {
            let vlm = self.ingress.active_turn()?.vlm.as_ref();
            let mut host0 = ChunkHost {
                boot_seq: self.boot.seq,
                probes: self.boot.probes,
                knobs: &self.boot.cfg.knobs,
                sid: chunk.sid,
                mtp_inherited_pages: self.session_runtime.mtp_inherited(chunk.sid),
                bt_chain: chunk.bt_chain,
                prompt_ids: chunk.prompt_ids,
                positions: chunk.positions,
                gdn_slot: chunk.gdn_slot,
                reset_qsa_carry,
                bank: Some(&mut self.store),
                sel: Some(&mut self.telemetry.sel),
                past_view: chunk.past_view.clone(),
                q_needed: chunk.q_needed,
                vlm,
                draft_runs: chunk.draft_runs,
                draft_compact: chunk.draft_compact,
                hc_in: None,
                hc_out: Some(&mut hc_blocks),
            };
            let t_s0 = std::time::Instant::now();
            let dev = &mut self.device.dev;
            let tail0 = dev
                .prefill_chunk_enqueue(&mut host0, chunk_ids, chunk.base, chunk.is_last)
                .await?;
            mrec("pp.pf.stage0", t_s0.elapsed());
            if tail0.is_some() {
                return Err(ModelError::EngineInvariant {
                    what: "prefill 乒乓:首段(无 head)不该产出 tail(采样面与段声明不一致)".into(),
                });
            }
        }
        // ④ 非末块：出口的落地方式取决于 `deep`。
        //    - 两级：块**留在设备上**，下一拍才读（等待被下一拍的 host 工作盖住）；
        //    - 一级（快照/选择层在场）：现在就读 —— 慢但流序正确。
        if !chunk.is_last {
            if deep {
                self.device.pp_inflight = Some(crate::engine::PpInflight {
                    blocks: hc_blocks,
                    t,
                    chunk_ids: chunk_ids.to_vec(),
                    base: chunk.base,
                    turn: chunk.turn,
                    sid: chunk.sid,
                    gdn_slot: chunk.gdn_slot,
                });
            } else {
                let hs = self.pp_read_hs(&hc_blocks, t).await?;
                self.device.pp_ready = Some(crate::engine::PpPipe {
                    hs,
                    t,
                    chunk_ids: chunk_ids.to_vec(),
                    base: chunk.base,
                    turn: chunk.turn,
                    sid: chunk.sid,
                    gdn_slot: chunk.gdn_slot,
                    slot: 0,
                    seq: 0,
                });
            }
            return Ok(None);
        }
        // ⑤ 末块：把 ready 槽里那个（= 上一 chunk）冲掉（末段入队 + 它的边界），
        //    再读本 chunk 的出口、入队真正的末段拿 tail。
        if let Some(p) = self.device.pp_ready.take() {
            if self.pp_ident((p.turn, p.sid, p.gdn_slot), id, chunk.base, "ready-tail")? {
                let _ = self.pp_flush_stage1(&p, false).await?;
                self.prefill_boundary(p.sid, p.base + p.t).await?;
            }
        }
        let hs = self.pp_read_hs(&hc_blocks, t).await?;
        let vlm = self.ingress.active_turn()?.vlm_peer.as_ref();
        let mut host1 = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid: chunk.sid,
            mtp_inherited_pages: self.session_runtime.mtp_inherited(chunk.sid),
            bt_chain: chunk.bt_chain,
            prompt_ids: chunk.prompt_ids,
            positions: chunk.positions,
            gdn_slot: chunk.gdn_slot,
            reset_qsa_carry,
            bank: Some(&mut self.store), // 末段账房（M5，同上）
            sel: None,                         // peer:诊断账只在主 rank
            past_view: chunk.past_view.clone(),
            q_needed: chunk.q_needed,
            vlm,
            draft_runs: chunk.draft_runs,
            draft_compact: chunk.draft_compact,
            hc_in: Some(hs.as_slice()),
            hc_out: None,
        };
        let t_s1 = std::time::Instant::now();
        let last = self
            .device
            .peer
            .as_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "prefill: PP 档缺末段（peer）".into(),
            })?;
        let tail = last
            .prefill_chunk_enqueue(&mut host1, chunk_ids, chunk.base, true)
            .await?;
        mrec("pp.pf.stage1", t_s1.elapsed());
        Ok(tail)
    }

    /// **PP 入队相（P2P 单级；2026-12-16）**。
    ///
    /// ```text
    /// 首段: [wait release(slot, seq−2)] → stage0(c) → 4 条流抄进自己的槽 → publish ready(seq)
    /// 末段: [wait ready(slot, seq)] → stage1(c)（hc_in = 别名叶，**核直接读对端显存**）
    ///        → publish release(slot, seq)
    /// 末块: 同上，多一步 harvest 出 tail
    /// ```
    ///
    /// 与两级档的差别：**没有 host 等待点**（`dtoh_at` 那 70 ms 消失了），所以
    /// 不需要 `pp_inflight`/`pp_ready`，也不需要每 chunk 的整流。
    async fn prefill_pp_p2p(
        &mut self,
        chunk: PpChunk<'_>,
        chunk_ids: &[u32],
    ) -> Result<Option<crate::sched::PrefillTail>> {
        let t = chunk_ids.len();
        let hidden = self.device.hidden();
        let id = (chunk.turn, chunk.sid, chunk.gdn_slot);
        let reset_qsa_carry = self.ingress.active_turn()?.cached_start == chunk.base;
        let (seq, slot, cap_rows, flag_timeout) = {
            let p = self
                .device
                .pp_p2p
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill_pp_p2p: pp_p2p 资产不在场".into(),
                })?;
            p.seq = p.seq.wrapping_add(1).max(1);
            let seq = p.seq;
            (seq, (seq as usize - 1) % 4, p.cap_rows, 5_000_000_000u64)
        };
        let hc = self.p2p().ready_own[slot].len();
        // ① **先冲队首**（一拍滞后的那个 chunk）：它的 release 必须在本 chunk
        //    的 `wait release(slot, seq−4)` 之前发出去，否则自旋等到 5 s 超时。
        // **末块也要冲**：末块的槽要等的是 chunk c−2 的 release，那一发正是本次
        // 队首要冲的（少了这一步 = 自旋 5 s 超时，实测 avg 882 就是它）。
        //
        // **顺序定谳（2026-12-16 实测）**：试过把它挪到首段**之后**（让首段设备
        // 先开跑），结果**更慢** 82.5 → 92.4 ms/chunk（每 chunk `call` 多 7~10 ms）——
        // 稳态下"等末段背压"这段时间里主机本来也无事可做，而首段设备想跑也跑不动
        // （它一拍的输入要在末段之后才产出）⇒ 保持「先冲末段，再发首段」。
        if self.device.pp_pending.len() >= 2 {
            let _t_ff = std::time::Instant::now();
            let _ = self.pp_p2p_flush_front(id, false).await?;
            mrec("pp.p2p.flushfront", _t_ff.elapsed());
        }
        if t > cap_rows {
            return Err(ModelError::EngineInvariant {
                what: format!("prefill 乒乓: chunk {t} 行 > 槽 {cap_rows} 行"),
            });
        }
        // ① 覆盖本槽前，等它的上一位消费者（chunk c−2）读完
        // **4 槽**：槽的复用间隔 = 4 个 chunk，远超两拍滞后 ⇒ 稳态下这一等
        // 早已满足（2 槽时它会把首段钉在"等末段 c−2 跑完"上，实测 +60 ms）。
        if seq > 4 {
            let msg = owl_kernels::client::handoff::wait_msg(
                &self.p2p().rel_alias,
                slot,
                seq - 4,
                &self.p2p().err_first,
                flag_timeout,
            )
            .map_err(|e| ModelError::Msg(format!("pp p2p: wait_msg: {e}")))?;
            let _t_wr = std::time::Instant::now();
            self.device
                .dev
                .graphs
                .session
                .face_mut()
                .launch(msg)
                .await?;
            mrec("pp.p2p.waitrel", _t_wr.elapsed());
        }
        // ② 首段：入队（出口 = 4 条流）
        let mut hc_blocks: Vec<owl_iface::contract::Bytes> = Vec::new();
        {
            let vlm = self.ingress.active_turn()?.vlm.as_ref();
            let mut host0 = ChunkHost {
                boot_seq: self.boot.seq,
                probes: self.boot.probes,
                knobs: &self.boot.cfg.knobs,
                sid: chunk.sid,
                mtp_inherited_pages: self.session_runtime.mtp_inherited(chunk.sid),
                bt_chain: chunk.bt_chain,
                prompt_ids: chunk.prompt_ids,
                positions: chunk.positions,
                gdn_slot: chunk.gdn_slot,
                reset_qsa_carry,
                bank: Some(&mut self.store),
                sel: Some(&mut self.telemetry.sel),
                past_view: chunk.past_view.clone(),
                q_needed: chunk.q_needed,
                vlm,
                draft_runs: chunk.draft_runs,
                draft_compact: chunk.draft_compact,
                hc_in: None,
                hc_out: Some(&mut hc_blocks),
            };
            let t_s0 = std::time::Instant::now();
            let dev = &mut self.device.dev;
            let tail0 = dev
                .prefill_chunk_enqueue(&mut host0, chunk_ids, chunk.base, chunk.is_last)
                .await?;
            mrec("pp.pf.stage0", t_s0.elapsed());
            if tail0.is_some() {
                return Err(ModelError::EngineInvariant {
                    what: "prefill 乒乓:首段(无 head)不该产出 tail".into(),
                });
            }
        }
        if hc_blocks.len() != hc {
            return Err(ModelError::EngineInvariant {
                what: format!("prefill 乒乓:流数 {} ≠ hc {hc}", hc_blocks.len()),
            });
        }
        // ③ 首段：把出口抄进**自己的**槽（本卡 D2D，≈305 GB/s）→ publish ready
        let nbytes = t * hidden * 2;
        let _t_cp = std::time::Instant::now();
        {
            let dsts: Vec<_> = self.p2p().ready_own[slot].clone();
            let flags = self.p2p().ready_flags_own.clone();
            let copies: Vec<(
                owl_iface::contract::Bytes,
                usize,
                owl_iface::contract::Bytes,
                usize,
                usize,
            )> = hc_blocks
                .iter()
                .enumerate()
                .map(|(s, b)| (b.clone(), 0usize, dsts[s].clone(), 0usize, nbytes))
                .collect();
            let msg = owl_kernels::client::handoff::publish_msg(&flags, slot, seq)
                .map_err(|e| ModelError::Msg(format!("pp p2p: publish_msg: {e}")))?;
            let face = self.device.dev.graphs.session.face_mut();
            // **先把排着的发射冲给服务端**（`flush` 本身**非阻塞** —— `Batch` 的
            // ack 也挂账）⇒ 信道 FIFO 保证「首段全部 launch 在本拍搬运之前」。
            // 不冲的话，`submit` 型命令会**越过**尚未提交的攒批 ⇒ 顺序错。
            face.flush().await?;
            // **搬运不等回执**（2026-12-16）：服务端单派发线程正在执行首段的整批
            // launch，任何 `submit` 的 ack 都要排在它后面 —— 实测这一等 = 50.9 ms
            // （chunk 墙钟的一半）。搬运本身与数据同流 FIFO，publish 紧随其后也
            // 同流 ⇒ 末段的 `wait ready` 自旋才是真正的同步点。
            let _t1 = std::time::Instant::now();
            face.copy_batch_queued(&copies).await?;
            mrec("pp.p2p.copies", _t1.elapsed());
            // **publish 也走攒批**（`launch().await` 会等 ack，而服务端此刻正忙着
            // 执行首段那一整批 launch —— 实测把 50 ms 从 copy 原封不动搬到 puvlish）。
            let _t2 = std::time::Instant::now();
            face.queue(owl_iface::command::Command::Launch { msg })?;
            face.flush().await?;
            mrec("pp.p2p.publish", _t2.elapsed());
        }
        // ④ 建**别名叶**（本 chunk 行数），交给滞后队列
        let leaves: Vec<owl_models::TensorOps> = {
            let cap = self.p2p().cap_rows;
            let hid = hidden;
            let _ = (cap, hid);
            (0..hc)
                .map(|s| {
                    owl_models::TensorOps::of_block(
                        self.p2p().ready_alias[slot][s].id,
                        owl_models::contract::Dtype::F16,
                        vec![t, hidden],
                    )
                })
                .collect::<Vec<_>>()
        };
        self.device.pp_pending.push_back(crate::engine::PpPipe {
            hs: leaves,
            t,
            chunk_ids: chunk_ids.to_vec(),
            base: chunk.base,
            turn: chunk.turn,
            sid: chunk.sid,
            gdn_slot: chunk.gdn_slot,
            slot,
            seq,
        });
        // ⑤ 末块：把队列冲干净（最后一个出 tail）；否则**两拍滞后**地冲队首 ——
        //    到那时首段早已 publish 且算完，末段入队里的整流同步不会等自旋。
        if chunk.is_last {
            // **诊断**：把两个 err 块 D2H 回来（超时会被 wait 置 1）—— 定位
            // "哪一侧的哪个 seq 等不到"，是这一刀唯一还缺的事实。
            for (face, tag) in [(true, "first"), (false, "last")] {
                let blk = {
                    let p = self.p2p();
                    if face {
                        p.err_first.clone()
                    } else {
                        p.err_last.clone()
                    }
                };
                let mut v = [0u8; 4];
                let r = if face {
                    self.device
                        .dev
                        .graphs
                        .session
                        .face_mut()
                        .dtoh_at(&blk, 0, &mut v)
                        .await
                } else {
                    self.device
                        .peer
                        .as_mut()
                        .map(|p| p.graphs.session.face_mut())
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "缺末段".into(),
                        })?
                        .dtoh_at(&blk, 0, &mut v)
                        .await
                };
                if r.is_ok() && u32::from_le_bytes(v) != 0 {
                    owl_shared::log_warn!("pp", "乒乓超时: {tag} 侧 err={}", u32::from_le_bytes(v));
                }
            }
            let mut tail = None;
            while !self.device.pp_pending.is_empty() {
                let last_one = self.device.pp_pending.len() == 1;
                let got = self.pp_p2p_flush_front(id, last_one).await?;
                if last_one {
                    tail = got;
                }
            }
            return Ok(tail);
        }
        Ok(None)
    }

    /// **冲队首**（P2P 档：`wait ready` → stage1（别名叶）→ `publish release`）。
    ///
    /// 调用时机由队列长度定（`> 2` 才冲）⇒ **两拍滞后**：冲的这个 chunk 的
    /// `publish` 已经在一整拍 host 工作之前发出，等到此刻自旋早已满足。
    async fn pp_p2p_flush_front(
        &mut self,
        id: (u64, u64, usize),
        is_last: bool,
    ) -> Result<Option<crate::sched::PrefillTail>> {
        let prev =
            self.device
                .pp_pending
                .pop_front()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill_pp_p2p: 滞后队列空（不应发生）".into(),
                })?;
        if (prev.turn, prev.sid, prev.gdn_slot) != id {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "prefill 乒乓(队列):身份不匹配(队列 turn={} sid={:#x} 本 chunk turn={} sid={:#x})",
                    prev.turn, prev.sid, id.0, id.1
                ),
            });
        }
        let timeout = 5_000_000_000u64;
        {
            let p = self.p2p();
            let msg = owl_kernels::client::handoff::wait_msg(
                &p.ready_flags_alias,
                prev.slot,
                prev.seq,
                &p.err_last,
                timeout,
            )
            .map_err(|e| ModelError::Msg(format!("pp p2p: wait_msg: {e}")))?;
            let _t_wrdy = std::time::Instant::now();
            self.device
                .peer
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill: PP 档缺末段（peer）".into(),
                })?
                .graphs
                .session
                .face_mut()
                .launch(msg)
                .await?;
            mrec("pp.p2p.waitready", _t_wrdy.elapsed());
        }
        let tail = self.pp_flush_stage1(&prev, is_last).await?;
        {
            let p = self.p2p();
            let msg = owl_kernels::client::handoff::publish_msg(&p.rel_own, prev.slot, prev.seq)
                .map_err(|e| ModelError::Msg(format!("pp p2p: publish_msg: {e}")))?;
            self.device
                .peer
                .as_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill: PP 档缺末段（peer）".into(),
                })?
                .graphs
                .session
                .face_mut()
                .launch(msg)
                .await?;
        }
        Ok(tail)
    }

    /// P2P 资产的只读访问（调用点已确认在场）。
    fn p2p(&self) -> &crate::engine::PpP2p {
        self.device
            .pp_p2p
            .as_ref()
            .expect("p2p(): 调用点已检查 pp_p2p 在场")
    }

    /// **管道载荷的身份校验**（M4 步②）。
    ///
    /// 返回 `true` = 同一 turn 的相邻 chunk，可以消费；`false` = 已弃置（丢弃）；
    /// `Err` = 会话账与管道脱节（响亮拒：静默丢会让末段缺一整 chunk 的 KV）。
    ///
    /// 判据：`base == 0` 说明这是新一轮的**首个 chunk** ⇒ 上一轮没走到末块
    /// （中断/错误），块已随 `Release(Abort)` 归还 ⇒ 载荷无消费者，丢弃并告警。
    /// `base > 0` 还换身份 = 真错。
    fn pp_ident(
        &self,
        got: (u64, u64, usize),
        want: (u64, u64, usize),
        base: usize,
        slot: &str,
    ) -> Result<bool> {
        if got == want {
            return Ok(true);
        }
        if base == 0 {
            owl_shared::counter_inc!("pp.pipe.abandoned");
            owl_shared::log_warn!(
                "pp",
                "乒乓[{slot}]载荷弃置:上一 turn={} sid={:#x} gdn={} 未走到末块(中断/错误),本 turn={}",
                got.0,
                got.1,
                got.2,
                want.0
            );
            return Ok(false);
        }
        Err(ModelError::EngineInvariant {
            what: format!(
                "prefill 乒乓[{slot}]:载荷身份不匹配(管道 turn={} sid={:#x} gdn={}  vs  本 chunk turn={} sid={:#x} gdn={} base={base})",
                got.0, got.1, got.2, want.0, want.1, want.2
            ),
        })
    }

    /// **上一 chunk 的末段入队**（M4 步②；载荷 = `PpPipe`）。
    ///
    /// 用 host 面事实重建 `ChunkHost`（`past_view`/`q_needed`/`draft_runs` 都
    /// 是 `(base, t)` 的函数 ⇒ 重算得到同一份值；不能把上一 chunk 的
    /// `ChunkHost` 存起来，它借了 `&mut` 账房/遥测）。
    async fn pp_flush_stage1(
        &mut self,
        prev: &crate::engine::PpPipe,
        is_last: bool,
    ) -> Result<Option<crate::sched::PrefillTail>> {
        let reset_qsa_carry = self.ingress.active_turn()?.cached_start == prev.base;
        let bt_chain = self.store.session_view(prev.sid)?.block_table.to_vec();
        let past_view = self.past_view_of(prev.base, prev.t)?;
        let q_needed = self.prefill_q_needed(prev.base + prev.t)?;
        let (prompt_ids, positions, draft_runs, draft_compact, vlm) = {
            let act = self.ingress.active_turn()?;
            (
                act.prompt_ids.clone(),
                act.positions.clone(),
                crate::spec::runs(&act.draft_text_prefix, prev.base, prev.t)?,
                act.draft_text_ids.len() != act.prompt_ids.len(),
                act.vlm_peer.as_ref(),
            )
        };
        let mut host = ChunkHost {
            boot_seq: self.boot.seq,
            probes: self.boot.probes,
            knobs: &self.boot.cfg.knobs,
            sid: prev.sid,
            mtp_inherited_pages: self.session_runtime.mtp_inherited(prev.sid),
            bt_chain: &bt_chain,
            prompt_ids: &prompt_ids,
            positions: &positions,
            gdn_slot: prev.gdn_slot,
            reset_qsa_carry,
            bank: Some(&mut self.store), // 末段账房（M5：MTP 草稿走 paged 专家，需 store 账）
            sel: None,
            past_view,
            q_needed,
            vlm,
            draft_runs: &draft_runs,
            draft_compact,
            hc_in: Some(prev.hs.as_slice()),
            hc_out: None,
        };
        let last = self
            .device
            .peer
            .as_mut()
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "prefill: PP 档缺末段（peer）".into(),
            })?;
        let t_s1 = std::time::Instant::now();
        let tail = last
            .prefill_chunk_enqueue(&mut host, &prev.chunk_ids, prev.base, is_last)
            .await?;
        mrec("pp.pf.stage1", t_s1.elapsed());
        if !is_last && tail.is_some() {
            return Err(ModelError::EngineInvariant {
                what: "prefill 乒乓:非末块不该产出 tail(声明与采样面不一致)".into(),
            });
        }
        Ok(tail)
    }

    /// **首段出口 → host**（4 条流；M4 步②）。
    ///
    /// `send` 是"排空设备 + D2H"（真正的等待点），所以 `pp.pf.handoff`
    /// 这个桶记的是**首段设备时间**，不是 8 MiB 的搬运时间（实测 ≈0.5 ms）。
    async fn pp_read_hs(
        &mut self,
        blocks: &[owl_iface::contract::Bytes],
        t: usize,
    ) -> Result<Vec<owl_models::TensorOps>> {
        let hidden = self.device.hidden();
        let t_link = std::time::Instant::now();
        let crate::engine::DeviceSet { dev, link, .. } = &mut self.device;
        let link = link.as_mut().ok_or_else(|| ModelError::EngineInvariant {
            what: "prefill: PP 档缺 StageLink".into(),
        })?;
        let mut hs = Vec::with_capacity(blocks.len());
        for b in blocks {
            link.send(dev.graphs.session.face_mut(), b, t).await?;
            hs.push(owl_models::TensorOps::from_host(
                owl_models::contract::Dtype::F16,
                vec![t, hidden],
                link.payload_bytes(t)?,
            ));
        }
        mrec("pp.pf.handoff", t_link.elapsed());
        Ok(hs)
    }

    /// **弃置乒乓载荷**（turn 终局；M4 步②）。
    ///
    /// 末块正常走完时管道本来就空；非空 = 本 turn 在 prefill 中途被弃置
    /// （中断/错误）⇒ 载荷失去消费者（块随 `Release(Abort)` 归还）。
    /// 这里显式丢弃并**告警 + 计数**（不静默：否则“为何每轮少一 chunk”无从查起）。
    pub(crate) fn drop_pp_pipe(&mut self, why: &'static str) {
        let ready = self.device.pp_ready.take();
        let inflight = self.device.pp_inflight.take();
        self.device.pp_pending.clear();
        let (turn, sid, base, t) = match (ready.as_ref(), inflight.as_ref()) {
            (Some(p), _) => (Some(p.turn), p.sid, p.base, p.t),
            (None, Some(p)) => (Some(p.turn), p.sid, p.base, p.t),
            (None, None) => return,
        };
        if let Some(turn) = turn {
            owl_shared::counter_inc!("pp.pipe.dropped");
            owl_shared::log_warn!(
                "pp",
                "{why}:丢弃未消费的乒乓载荷 turn={turn} sid={sid:#x} base={base} t={t}(ready={} inflight={})",
                ready.is_some(),
                inflight.is_some()
            );
        }
    }

    /// prefill chunk 执行(设备侧;块已在决策面切好)
    ///
    /// # NOTE(性能优化备选，未接线；2026-12-04 归因后归档)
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
        //
        // **PP 乒乓档（M4 步②）不在这里做**:那一段的"上一 chunk"还压着
        // 末段未入队(载荷在管道里),设备可能仍在跑 ⇒ 回收点必须挪到
        // 管道消费之后(`prefill_pp` 里),否则会砍掉仍在读的输入块。
        if base > 0 && !self.device.is_pipeline() {
            self.drain_prefill_stale(turn_id, base, "prefill_boundary", None, &[])
                .await?;
        }
        // ── **VLM 首块备料**(2026-10-20 视觉接线 V2)──
        // 塔只在 prefill 首步跑;`Vlm::prepare` 建 host 表 + 塔图根,这里
        // **eval 成 turn 域设备叶**(merged),之后每个 chunk 只切表/注入。
        let need_vlm = {
            let act = self.ingress.active_turn()?;
            act.vlm.is_none() && !(act.images.is_empty() && act.videos.is_empty())
        };
        let t_vlm = std::time::Instant::now();
        if need_vlm {
            let (ids, images, videos, positions, cached_start) = {
                let act = self.ingress.active_turn()?;
                (
                    act.prompt_ids.clone(),
                    act.images.clone(),
                    act.videos.clone(),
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
            let vision_graph = self.boot.cfg.knobs.vision_graph;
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
            // 视觉塔是**可重试的纯前向**：`prepare_vlm_rank` 失败时它的临时张量
            // 已随栈回退释放（只是还缓在 CUDA 默认池里，驱动 free 不会自动涨）。
            // 先 `relieve_pressure`（排空/trim 池缓存 + 必要时宿主/快照/冷会话收缩）
            // 再重来，别把一个已经能装下的请求直接回报 `PoolExhausted`。
            // 只在视觉塔阶段重试：它不推进 turn 的 fed/KV/GDN 状态，重试安全。
            let mut vlm_tries = 0usize;
            let (prep0, prep1) = loop {
                let attempt: Result<_> = async {
                    let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                    let [cache0, cache1] = &mut self.device.vlm_cache;
                    Ok(match peer {
                        None => (
                            prepare_vlm_rank(
                                dev,
                                cache0,
                                &ids,
                                &images,
                                &videos,
                                &positions,
                                cached_start,
                                dbg,
                                vision_graph,
                            )
                            .await?,
                            None,
                        ),
                        Some(p) if vision_tp => {
                            // **TP 塔**：两 rank 各自跑本分片，层内 AR 要求锁步。
                            // 不能先 await rank0 再 await rank1（rank0 的 AR 会等不到
                            // rank1 入队，撞 5s 自旋超时）。
                            let (r0, r1) = crate::utils::join2(
                                prepare_vlm_rank(
                                    dev,
                                    cache0,
                                    &ids,
                                    &images,
                                    &videos,
                                    &positions,
                                    cached_start,
                                    dbg,
                                    vision_graph,
                                ),
                                prepare_vlm_rank(
                                    p,
                                    cache1,
                                    &ids,
                                    &images,
                                    &videos,
                                    &positions,
                                    cached_start,
                                    dbg,
                                    vision_graph,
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
                                &videos,
                                &positions,
                                cached_start,
                                dbg,
                                vision_graph,
                            )
                            .await?;
                            let dev_prep = broadcast_vlm_from_peer(dev, p, &peer_prep).await?;
                            (dev_prep, Some(peer_prep))
                        }
                    })
                }
                .await;
                match attempt {
                    Ok(v) => break v,
                    Err(e)
                        if matches!(e, ModelError::PoolExhausted { .. }) && vlm_tries < 2 =>
                    {
                        vlm_tries += 1;
                        owl_shared::log_warn!(
                            "vlm",
                            "视觉塔前向显存不足({e}) ⇒ 回收显存池/收缩缓存后重试 {}/2",
                            vlm_tries
                        );
                        self.relieve_pressure().await?;
                    }
                    Err(e) => return Err(e),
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
            if self.pending_out.is_some() {
                let page = self.device.page1();
                let grow = chunk_ids.len().div_ceil(page).max(1);
                if self.store.kv_block_stats().slots_free < grow {
                    owl_shared::counter_inc!("select.rec.drain_for_slots");
                    self.drain_pending_out().await?;
                }
            }
            let turn_id = self
                .ingress
                .active_id_for_session(sid)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("prefill: 会话 {sid:#x} 无活跃 turn（ensure_for_len）"),
                })?;
            // **P0-4**：消费本 turn 的准入 Grant（store 按 turn 解析）。
            self.store.ensure_for_len(sid, turn_id, need)?;
        }
        // ── 主机侧事实(唯一取值点;两 rank 共用)────────────────────────
        let (bt_chain, gdn_slot, cached_start) = {
            let act = self.ingress.active_turn()?;
            (
                self.store.session_view(act.session_id)?.block_table.to_vec(),
                act.gdn_slot,
                act.cached_start,
            )
        };
        let reset_qsa_carry = base == cached_start;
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
                crate::spec::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
                act.draft_text_ids.len() != act.prompt_ids.len(),
            )
        };
        // **廉价边界省 Q**（单源 = `prefill_q_needed`：乒乓档要为上一 chunk 重算同一个数）。
        let q_needed = self.prefill_q_needed(base + chunk_ids.len())?;
        // ── ① 入队半 ──────────────────────────────────────────────────
        let boot_seq = self.boot.seq;
        let t_enq_wall = std::time::Instant::now();
        let tail0 = if self.device.is_pipeline() {
            // **PP 乒乓（M4 步②）**：`prefill_pp` 负责「上一 chunk 末段 → 边界 →
            // 本 chunk 首段 → 4 条流」。它自建 `ChunkHost`（乒乓档的末段入队
            // 发生在**下一次**调用，本 chunk 的 host 不能跨调用存活）。
            let chunk = PpChunk {
                turn: turn_id,
                sid,
                base,
                is_last,
                gdn_slot,
                bt_chain: &bt_chain,
                prompt_ids: &prompt_ids,
                positions: &positions,
                past_view,
                q_needed,
                draft_runs: &draft_runs,
                draft_compact,
            };
            self.prefill_pp(chunk, &chunk_ids).await?
        } else {
            let mut host0 = ChunkHost {
                boot_seq,
                probes: self.boot.probes,
                knobs: &self.boot.cfg.knobs,
                sid,
                mtp_inherited_pages: self.session_runtime.mtp_inherited(sid),
                bt_chain: &bt_chain,
                prompt_ids: &prompt_ids,
                positions: &positions,
                gdn_slot,
                reset_qsa_carry,
                bank: Some(&mut self.store),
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
                boot_seq,
                probes: self.boot.probes,
                knobs: &self.boot.cfg.knobs,
                sid,
                mtp_inherited_pages: self.session_runtime.mtp_inherited(sid),
                bt_chain: &bt_chain,
                prompt_ids: &prompt_ids,
                positions: &positions,
                gdn_slot,
                reset_qsa_carry,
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
            // ── **两 rank 并发**入队半(同一份设备侧代码,各自 rank 束)──────
            // ⚠️ 必须并发:单边先行 ⇒ 对端 AR 自旋 5s 超时 + 游标永久失步
            // (2026-10-17 G8 定谳;host 在入队半里存在设备等待点,串行必死)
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
        };
        let enq_wall = t_enq_wall.elapsed();
        mrec("prefill.enq.wall", enq_wall);
        // **在飞下沉收口**(2026-10-27):本 chunk 已入队 ⇒ GPU 已在算。
        // 这里 await 的回执包含 D2H + 宿主拷贝 + 首次 pinned 分配(64k 实测
        // **1.1 s/次**),它与本 chunk 的计算**无数据依赖** —— 让 host 等待和
        // GPU 计算并行,而不是把等待串到下一个边界前。
        //
        // 放 harvest **之前**是关键:harvest 会等 GPU 跑完,那就没有窗口了。
        self.drain_pending_out().await?;
        // 主 rank 收割(**两 rank 都已入队之后**才读;borrow 已释放)
        let t_harv_wall = std::time::Instant::now();
        let mut last_row = self
            .device
            .harvest_prefill(&self.boot, &mut self.ingress, tail0, boot_seq)
            .await?;
        mrec("prefill.harv.wall", t_harv_wall.elapsed());
        // E2c:块边界跨越 → GDN 快照拍摄（唯一产地 = `prefill_boundary`：
        // 乒乓档里同一份代码也要为**上一 chunk** 服务，不能再写第二份）。
        //
        // **PP 乒乓档的边界滞后一拍**（M4 步②）：末段还没入队时就在首段侧拍快照
        // 会拍到“末段还没写 KV”的半成品 ⇒ 非末块这里**不拍**，下一拍由
        // `prefill_pp` 在末段入队之后补（顺序 = c−2 → c−1 → …，单调不掷）。
        let new_fed = base + chunk_ids.len();
        if is_last || !self.device.is_pipeline() {
            self.prefill_boundary(sid, new_fed).await?;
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
            let replay_bt = self.store.session_view(sid)?.block_table.to_vec();
            let replay_past = self.past_view_of(base, chunk_ids.len())?;
            let (replay_runs, replay_compact) = {
                let act = self.ingress.active_turn()?;
                (
                    crate::spec::runs(&act.draft_text_prefix, base, chunk_ids.len())?,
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
                    mtp_inherited_pages: self.session_runtime.mtp_inherited(sid),
                    bt_chain: &replay_bt,
                    prompt_ids: &prompt_ids,
                    positions: &positions_replay,
                    gdn_slot,
                    reset_qsa_carry,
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
        // **边界后的兜底收口**:上面的重叠点是"下个 chunk 入队后",但**末个 chunk**
        // 没有下一个 chunk —— 留在飞的下沉就是槽泄漏(池会在 decode 阶段凭空少一半)。
        // 重复调是幂等 no-op(已收口就立即返回)。
        self.drain_pending_out().await?;
        // **逐 chunk 显存轨迹**(`OWL_VRAM_DBG=1`;262k 冲刺的取证面):
        // live/free 测在**边界之后** —— 判“中间件是否归还”。计时已改走 metrics。
        self.ingress.active_turn_mut()?.fed += chunk_ids.len();
        // **多会话边界屏障（2026-11-24）**：prefill 的非末 chunk 以前不入队回读，
        // GPU 可能仍在跑；调度切到另一 turn 的 decode/verify 时会重用共享
        // scratch / graph 输入槽（session 图 / FI int_ws），造成两个 active turn
        // 的 greedy 结果分叉。prefill 是低频段（chunk=1024），在边界对两个 rank
        // 做一次显式同步，代价 ≪ 一 chunk 的计算。末 chunk 本来就要读 logits
        //（天然同步），这里只覆盖 `!is_last` 的返回路径。
        //
        // **PP 乒乓档（M4 步④）不走这两条**：PP v1 的硬边界是
        // `max_concurrency = 1`（多活跃被 boot 期响亮拒）⇒ 下一个动作必是
        // 本 turn 的下一 chunk，它对持久表的覆写与前一 chunk 的读**同流有序**，
        // 而跨 chunk 活着的持久表（FI 四件 + GDN 序列表）已由步①的 A/B 双缓冲
        // 隔离。留着这两条 = 把刚叠起来的设备并行重新钉死（实测同忙 46→0 ms）。
        if !is_last {
            if !self.device.is_pipeline() {
                // 独占档（唯一活跃且无排队）下一动作必是本 turn 的下一
                // prefill chunk：持久 FI/GDN 表已 A/B 双缓冲，小表 arena/
                // 输入段写入与消费都在 COMPUTE 同流 FIFO ⇒ 跳过边界同步，
                // 让下一 chunk 的 host 备料/向量塔与当前 GPU 计算重叠。
                // 任何非本 turn 下一 prefill 的动作由 pump 先补同步。
                if self.ingress.active_len() == 1 && self.ingress.queue_len() == 0 {
                    self.prefill_live_sync_turn = Some(turn_id);
                } else {
                    self.prefill_live_sync_turn = None;
                    self.device.dev.graphs.session.face_mut().sync().await?;
                    if let Some(p) = self.device.peer.as_mut() {
                        p.graphs.session.face_mut().sync().await?;
                    }
                }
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
        self.prefill_live_sync_turn = None;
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

/// **PP 入队相的输入**（M4 步②；全部 host 面事实）。
///
/// 为什么单独成结构：乒乓档把末段入队推迟到**下一次** `execute_prefill`，
/// 那时本 chunk 的 `ChunkHost` 已经散场 —— 这些字段是重建它所需的全部。
struct PpChunk<'a> {
    turn: u64,
    sid: u64,
    base: usize,
    is_last: bool,
    gdn_slot: usize,
    bt_chain: &'a [u32],
    prompt_ids: &'a [u32],
    positions: &'a [[i32; 3]],
    past_view: Option<(Vec<u32>, usize)>,
    q_needed: bool,
    draft_runs: &'a [crate::spec::DraftTextRun],
    draft_compact: bool,
}
