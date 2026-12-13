//! decode 单步执行半（输入束 + 执行）。

use super::*;

///
/// 为什么成对象：槽值是**逐槽条件装填**的（xqa / fi / sel 三族各看
/// "图里有没有这个槽"），旧形把 50 行摊在 `execute_decode` 中段，任何
/// 新面（比如下一个 XQA 槽）都要在那个 400 行函数里找位置。现在：
/// 装填归 `decode_step_inputs`，执行函数只拿 `refs()` 去入队。
pub(crate) struct DecodeStepInputs {
    slots: Vec<(&'static str, Vec<f32>)>,
}

impl DecodeStepInputs {
    /// 入队引用面（`graph.step` 吃 `&[(&str, &[f32])]`）。
    pub(in crate::exec) fn refs(&self) -> Vec<(&str, &[f32])> {
        self.slots.iter().map(|(n, v)| (*n, v.as_slice())).collect()
    }
}

impl<D: DeviceClient> crate::running::Engine<D> {
    /// decode 单步执行(设备侧;host 派生量由决策面备齐)
    /// 装填本步的输入束（判据 = **槽在场**，不看宿主旋钮：槽属于图）。
    async fn decode_step_inputs(
        &mut self,
        sid: u64,
        token: u32,
        pos: usize,
        pos_rope: usize,
        kv_slot: u32,
        gdn_slot: usize,
    ) -> Result<DecodeStepInputs> {
        let mut step_slots: Vec<(&str, Vec<f32>)> = vec![
            ("frontier", vec![token as f32]),
            ("pos", vec![pos_rope as f32]),
            ("kv_len", vec![(pos + 1) as f32]),
            ("kv_slot", vec![kv_slot as f32]),
            ("gdn_slot", vec![gdn_slot as f32]),
        ];
        if self.device.dev.graphs.session.has_input("kv_slot_swa") {
            let limit = self.device.dev.pool.swa_slot_limit().max(1);
            // 环槽按**逻辑 token 位置**写；`kv_slot` 是全量池物理槽,
            // 带 store 块号基址,不能拿来取模（P2b 根因）。
            step_slots.push(("kv_slot_swa", vec![(pos % limit) as f32]));
        }
        // **设备端重复惩罚(2026-10-26)**:固定 256 的 committed history +
        // rep_penalty 都走图输入槽。`rep_penalty<=1` 时写全哨兵 + 1.0,核内
        // 整段跳过 ⇒ 旧路径零行为/零成本变化;槽只在候选词表切档时存在。
        if self.device.dev.graphs.session.has_input("rep_hist") {
            let (hist_bits, rep) = {
                let act = self.ingress.active_turn()?;
                let rep = if act.sampler_on {
                    act.sampler.rep_penalty
                } else {
                    1.0
                };
                let hist = if rep > 1.0 {
                    crate::sampler::penalty_history(&act.prompt_ids, &act.out)
                } else {
                    vec![crate::sampler::REP_HISTORY_SENTINEL; crate::sampler::REP_HISTORY_WINDOW]
                };
                (
                    hist.into_iter().map(f32::from_bits).collect::<Vec<_>>(),
                    rep,
                )
            };
            step_slots.push(("rep_hist", hist_bits));
            step_slots.push(("rep_penalty", vec![rep]));
        }
        if self.device.dev.graphs.session.has_input("xqa_seq") {
            step_slots.push(("xqa_seq", vec![f32::from_bits((pos + 1) as u32)]));
            let n = self
                .device
                .dev
                .graphs
                .session
                .input_len("xqa_sem")
                .unwrap_or(0);
            step_slots.push(("xqa_sem", vec![0.0; n]));
            // XQA 页表 = 本会话真页链(不喂 = 图里恒等链 = 读到别家 KV;§7.6)
            if self.device.dev.graphs.session.has_input("xqa_pt") {
                step_slots.push(("xqa_pt", self.xqa_pt_of(sid)));
            }
        }
        // **PLE（Qwen4）**：emb 查表写进图槽（槽是持久块 ⇒ 捕获安全），
        // 槽位号走常规 f32 装填。判据 = 槽在场（与 qsa/xqa 同律）。
        if self.device.dev.graphs.session.has_input("ple_emb") {
            let block = self
                .device
                .dev
                .graphs
                .session
                .input_block("ple_emb")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "PLE: 图声明了 ple_emb 槽却取不到块".into(),
                })?;
            // n-gram 上下文 = 本 token 之前 `context_len` 个 token（跨 turn 用
            // EOS 填充）。取 turn 的 prompt + 已生成 out 的**逻辑序号** `pos`。
            let (context, need) = {
                let act = self.ingress.active_turn()?;
                let plen = act.prompt_ids.len();
                let hist = |i: usize| -> Option<u32> {
                    if i < plen {
                        act.prompt_ids.get(i).copied()
                    } else {
                        act.out.get(i - plen).copied()
                    }
                };
                let need = self
                    .device
                    .dev
                    .ple
                    .as_ref()
                    .map(|p| p.context_len())
                    .unwrap_or(0);
                let mut ctx_ids = Vec::with_capacity(need);
                for back in (1..=need).rev() {
                    ctx_ids.push(if pos >= back {
                        hist(pos - back).ok_or_else(|| ModelError::EngineInvariant {
                            what: format!("PLE: 历史缺 token（pos={pos} back={back}）"),
                        })?
                    } else {
                        // 序列起点：vLLM 的 context 初始化 = eos
                        self.device
                            .dev
                            .ple
                            .as_ref()
                            .map(|p| p.cfg().eos_token_id)
                            .unwrap_or(0)
                    });
                }
                (ctx_ids, need)
            };
            let rt = self
                .device
                .dev
                .ple
                .as_ref()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "PLE: 图槽在场但引擎没有 PLE 运行时（装载面不一致）".into(),
                })?;
            {
                let face = self.device.dev.graphs.session.face_mut();
                rt.emb_into(face, &[token], &context, &block, 1).await?;
            }
            let _ = need;
            step_slots.push(("ple_slots", vec![gdn_slot as f32]));
        }
        // **QSA（Qwen4）步表**：decode 图里的表槽逐个写（T=1，W 固定 1 槽）。
        // 判据 = 槽在场（与 xqa/fi 同律：槽属于图，不看宿主旋钮）。
        if self.device.dev.graphs.session.has_input("qsa_t2r") {
            let (Some(gmax), Some(qcfg)) = (
                self.device.dev.pool.qsa_gmax(),
                self.device.dev.pool.qsa_page_cfg(),
            ) else {
                return Err(ModelError::EngineInvariant {
                    what: "QSA 图槽在场但池未附加 QSA cache（boot 顺序错）".into(),
                });
            };
            let nb = self.device.pool_nb();
            let bt = self.memory.session(sid)?.block_table.clone();
            let need = (pos + 1).div_ceil(qcfg.tokens_per_block);
            if bt.len() > nb {
                return Err(ModelError::EngineInvariant {
                    what: format!("QSA decode: 会话块链 {} 页 > 池 {nb} 页", bt.len()),
                });
            }
            if bt.len() < need {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "QSA decode: 块链 {} 页 < 本步需要 {need} 页（pos={pos}）",
                        bt.len()
                    ),
                });
            }
            if let Some(i) = bt[..need]
                .iter()
                .position(|b| owl_store::is_host_placeholder(*b))
            {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "QSA decode: 块链第 {i} 页是宿主占位符（部分驻留视图与 QSA 不兼容）"
                    ),
                });
            }
            let mut flat: Vec<f32> = vec![0.0; nb];
            for (i, &b) in bt.iter().enumerate() {
                flat[i] = b as f32;
            }
            let meta = owl_models::layers::qwen4::qsa::paged::build_metadata(
                qcfg,
                &[pos + 1],
                &[0, 1],
                &flat,
                nb,
            )
            .map_err(|e| ModelError::EngineInvariant {
                what: format!("QSA decode meta: {e}"),
            })?;
            // W 槽固定 1：无完成 group ⇒ work_slot = PAD（核首行即跳）
            let pad = f32::from_bits(u32::MAX);
            let (wseq, wgroup, wslot, wpos) = match meta.k_work.first() {
                Some(k) => (
                    f32::from_bits(k.seq),
                    f32::from_bits(k.group),
                    f32::from_bits(k.slot),
                    (k.group * qcfg.compress as u32) as f32,
                ),
                None => (0.0, 0.0, pad, 0.0),
            };
            step_slots.push(("qsa_t2r", vec![f32::from_bits(meta.token_to_req[0])]));
            step_slots.push(("qsa_lpos", vec![f32::from_bits(meta.logical_positions[0])]));
            step_slots.push(("qsa_vis", vec![f32::from_bits(meta.visible_groups[0])]));
            step_slots.push(("qsa_wseq", vec![wseq]));
            step_slots.push(("qsa_wgroup", vec![wgroup]));
            step_slots.push(("qsa_wslot", vec![wslot]));
            step_slots.push(("qsa_wpos", vec![wpos]));
            step_slots.push(("qsa_base", vec![f32::from_bits(meta.seq_base[0])]));
            step_slots.push(("qsa_qstart", vec![0.0, f32::from_bits(meta.query_start[1])]));
            step_slots.push((
                "qsa_bt_u32",
                flat.iter().map(|&b| f32::from_bits(b as u32)).collect(),
            ));
            step_slots.push(("qsa_bt_f32", flat.clone()));
            let _ = gmax;
        }
        // **FI 图内臂每步 ingress**:**表四件套**(位型过线)。图里 `ctx_total`
        // 是**烘死的上界**(调度表形状),当步真值靠**表**(下面 `flashinfer_fi_plan_sync` 刷)。
        // ⚠️ 判据 = **槽在场**(与 xqa_seq 同款纪律):槽属于**图**;曾按"宿主标量
        // cell 在不在"判 ⇒ 单图档四件套一条不写 ⇒ 核读陈旧页表 ⇒ 输出 64 个空
        // token(2026-10-18 实测踩过)。
        if self.device.dev.graphs.session.has_input("fi_q_cu") {
            let ctx_total = pos + 1;
            // 四件套:真值(与承载无关 —— 图内/窗外都读同一批槽)
            let page = self.device.page();
            let bt_chain = {
                let s = self.memory.session(sid)?;
                s.block_table.clone()
            };
            // ⚠️ **响亮拒(2026-10-19 审查)**:`.min(bt_chain.len())` 只防"链过长",
            // 链过短时 `nb_used < ceil(ctx/page)` ⇒ `fi_last_len > page`(结构非法)
            // ⇒ 核越界读页链。与 prefill 侧 `fi_tables` 同型,一并改成结构化 Err。
            let need = ctx_total.div_ceil(page.max(1)).max(1);
            if bt_chain.len() < need {
                return Err(ModelError::Msg(format!(
            "decode FI 表失守:块链 {} 页 < 本步需要 {need} 页(pos={pos} page={page} ctx={ctx_total})",
            bt_chain.len()
        )));
            }
            let nb_used = need;
            let mut idx = vec![0f32; self.device.pool_nb()];
            for (i, b) in bt_chain.iter().take(nb_used).enumerate() {
                idx[i] = f32::from_bits(*b);
            }
            step_slots.push(("fi_q_cu", vec![0.0, f32::from_bits(1)]));
            step_slots.push(("fi_indices", idx));
            step_slots.push(("fi_indptr", vec![0.0, f32::from_bits(nb_used as u32)]));
            step_slots.push((
                "fi_last_len",
                vec![f32::from_bits((ctx_total - (nb_used - 1) * page) as u32)],
            ));
        }
        // **B-3d 选择层视图**:`select_decode` 档 ⇒ 页表与上下文长走视图输入槽
        // (视图 = 选中页 ++ 新生成尾部;无视图态 ⇒ 写全量链,与不开时等价)
        if self.device.dev.graphs.session.has_input("sel_pt") {
            let (pt, len) = self.select_view_step(sid, pos);
            // **页表不变量守卫**(2026-10-21,合并自 feat/gguf 08790fa):视图页表只要有一项是
            // ① 宿主占位符(`u32::MAX` 位型)② ≥ 池页数 —— 核就会把编号当字节偏移去读,
            // 轻则错页、重则 CUDA 700(而且**污染整个上下文**,之后每个 turn 都炸)。
            // 这一条把"静默越界"改成**结构化拒发**:弃置本 turn、点名页号与 pos,不发核。
            {
                let page = self.device.page1();
                let nb = self.device.pool_nb();
                let need = len.div_ceil(page).max(1);
                // 表项是**页号的 f32 值**(`page as f32`);唯一例外 = 占位符走
                // `f32::from_bits(u32::MAX)`(= NaN)。判据按**值**比,别按位型比
                // (按 `to_bits()` 比会把页号 1 的位型 0x3F800000 当越界,误伤正常步)。
                let bad = pt
                    .iter()
                    .take(need)
                    .copied()
                    .position(|v| v.is_nan() || v < 0.0 || v.fract() != 0.0 || v >= nb as f32);
                if let Some(i) = bad {
                    let raw = pt[i].to_bits();
                    return Err(ModelError::Msg(format!(
                "decode 视图页表失守:第 {i}/{need} 项 = {raw}(pos={pos} len={len} page={page} nb={nb})                     ⇒ 拒发(占位符/越界页号会被核当字节偏移读 = CUDA 700 上下文毒化)"
            )));
                }
            }
            step_slots.push(("sel_pt", pt));
            step_slots.push(("sel_len", vec![len as f32]));
        }
        Ok(DecodeStepInputs { slots: step_slots })
    }

    pub(crate) async fn execute_decode(
        &mut self,
        token: u32,
        pos: usize,
        kv_slot: u32,
        gdn_slot: usize,
        grew: bool,
    ) -> Result<TurnEvent> {
        let sid = self.ingress.active_turn()?.session_id;
        // **leave-gap 位置**:rope 位置 = 本 turn 的位置账(绝对),不再由
        // `token 下标 + VLM delta` 推导;KV 长度/槽仍按 token 数。
        // `next_rope_pos` 是**下一枚**生成 token 的位置;本步喂的
        // `token` 是上一枚已发射 token ⇒ 其位置 = next − 1。
        let pos_rope = usize::try_from(self.ingress.active_turn()?.next_rope_pos.saturating_sub(1))
            .map_err(|_| {
                ModelError::Msg(format!(
                    "decode: 绝对 rope 位置为负(token pos={pos}, next_rope_pos={})",
                    self.ingress
                        .turns
                        .active()
                        .map(|a| a.next_rope_pos)
                        .unwrap_or(-1)
                ))
            })?;
        // 草稿文本影子序列的紧凑 position（图片已剔除）。
        let draft_pos = self.ingress.active_turn()?.draft_text_pos();
        // 调试门:decode 步粒度
        owl_shared::step_gate!("engine.decode").await;
        let prof = self.boot.probes.step_profile;
        let t0 = prof.then(std::time::Instant::now);
        let t_step = std::time::Instant::now();
        // E2b:块链跨页增长 → 重写持久块表(图烘焙 bt 指针)。
        // **B-3e-2**:视图在场时**不写**(本步页表走 `sel_pt` 输入槽;而链上可能有
        // 洞 = 占位符,写进设备块表就是把 u32::MAX 当页号 —— 守卫会响亮拒且白跑)。
        // 设备半(每 rank 各自写)在 `decode_dev` 里;这里只算出表内容。
        // **共享持久块表必须属于本 turn**（2026-11-28 并发正确性）：
        // `begin_dev`（另一 turn 起跑）或上一 W1 decode 可能刚写过别的会话链；
        // W1 decode 的图读的是持久 `bt_leaf` ⇒ 换 turn 时即使本步跨页未长，
        // 也要把本 turn 的表重写一遍。同 turn 连续步且未跨页 = 零额外写。
        let decode_turn = self.ingress.active_turn()?.id;
        let bt_write =
            !self.telemetry.sel.has_view() && (grew || !self.memory.host.owns_bt(decode_turn));
        let grow_bt = if bt_write {
            let s = self
                .memory
                .session_opt(sid)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("decode: 会话 {sid:#x} 不在账"),
                })?;
            Some(s.block_table.clone())
        } else {
            None
        };
        // XQA 裸 decode 臂(2026-10-13 ②):`xqa_seq` = kv_len 的 **u32 位型**
        // (核按 `const uint32_t*` 读;`(pos+1) as f32` 会拿到浮点位型);
        // `xqa_sem` 每轮清零(KV-split 归约计数 —— 参考实现 `sem.zero_()`)。
        // 两槽只在 `decode_xqa` 开时存在于图中(否则 `step` 会报未声明槽)。
        // 图上各输入槽的当步值 → 输入束对象（S6j；见 `DecodeStepInputs`）
        let si = self
            .decode_step_inputs(sid, token, pos, pos_rope, kv_slot, gdn_slot)
            .await?;
        let step_refs: Vec<(&str, &[f32])> = si.refs();
        // ⚙ KV 页字节差分(OWL_KV_DUMP=<pos>,一次):写前/写后各 d2h 一页 ⇒
        // **写者的足迹**直接给出块内元素序(页面连续 vs 8B 小块 strided),
        // 不需要任何参考值(见 docs §11.11「写者 A/B」)。
        let kv_dump_at = self.boot.probes.kv_dump_at;
        if kv_dump_at == Some(pos) {
            self.device
                .dump_kv_page(&self.memory, sid, kv_slot, "before")
                .await?;
        }
        // 设备半(两 rank **并发**):块表重写(跨页)+ FI plan 表同步 + 会话图入队
        // —— **零同步**(并发理由同 prefill:单边先行 ⇒ 对端 AR 5s 自旋超时)
        //
        // **FI plan 表同步**(W3;`[dispatch] fi_plan_bake` 档):图内 FI 核的回放
        // **不经过宿主处理器** ⇒ 表(`int_ws`)必须由图外每步显式刷新;否则它读到的
        // 是别的写者(如逐算子 eager 的 prefill 分块)留下的表,而 split 档的表
        // 必须与**当步真 ctx** 对应(实测症状:输出 64 个空 token)。
        // 条件 = 档位在场 + 本图确实带 FI 输入槽(臂身份自证,不猜)。
        let fi_bake = self.boot.cfg.knobs.fi_plan_bake;
        // **诊断面**（`[probes] layer_fnv`，默认关）：跨 turn 对比逐层状态，定位首个分歧层。
        if self.boot.probes.layer_fnv {
            let act = self.ingress.active_turn()?;
            if act.out.len() == 1 {
                let tag = format!("T{}", act.id);
                self.device
                    .probe_layer_fnv_all(&self.memory, sid, kv_slot, gdn_slot, &tag)
                    .await?;
            }
        }
        if self.device.is_pipeline() {
            // **PP（2026-12-13 M2）**：顺序两段 + 段间 hand-off。
            // `dev` = 首段（PLE 查表/step 输入表都在这一面），`peer` = 末段
            // （head/采样/输出）；读面三个自适口已经把输出路由到 peer。
            let t_tl = std::time::Instant::now();
            mrec_at("pp.tl.dec.s0.enq", &t_tl);
            let crate::running::DeviceSet { dev, peer, link, .. } = &mut self.device;
            let last = peer.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                what: "decode: PP 档缺末段（peer）".into(),
            })?;
            let link = link.as_mut().ok_or_else(|| ModelError::EngineInvariant {
                what: "decode: PP 档缺 StageLink".into(),
            })?;
            // ① 首段（dev）
            //
            // **相分探针（2026-12-16 M5-c）**：PP 的 decode 步是串行链（首段 → h 搬运 →
            // 末段），`decode.step` 一刀看不出谁在付钱。三段分开计：`pp.dec.s0` 是首段
            // 入队（含 FI/bt 表），`pp.dec.ho.{d,h}` 是 D2H（会等首段图跑完）/H2D，
            // `pp.dec.s1` 是末段入队。
            let t_s0 = std::time::Instant::now();
            dev.decode_dev(&step_refs, grow_bt.as_deref(), fi_bake, pos, sid, prof)
                .await?;
            mrec("pp.dec.s0", t_s0.elapsed());
            mrec_at("pp.tl.dec.s0.done", &t_tl);
            // ② 段间：dev 图输出 h{i} → pinned host → peer 图输入叶
            //
            // ⚠️ **必须逐流「send→recv」**：`StageLink` 的中转缓冲只有**一份**
            // （单条流）。先发完全部 send 再 recv = 后一条 send 覆盖前一条 ⇒
            // 四个输入叶全拿到最后一条流（h3）。2026-12-13 M2 的 decode 分叉
            // 根因就在此（prefill 无羔：那边每次 send 后立刻 `from_host` 拷贝）。
            let streams = link.streams();
            let t_ho = std::time::Instant::now();
            let mut t_ho_d = std::time::Duration::ZERO;
            let mut t_ho_h = std::time::Duration::ZERO;
            let mut dsts: Vec<Bytes> = Vec::with_capacity(streams);
            {
                // **两条命令搬完 4 条流**（A2，2026-12-16；与 verify 同款）。
                let mut srcs: Vec<Bytes> = Vec::with_capacity(streams);
                for i in 0..streams {
                    let name = format!("h{i}");
                    srcs.push(
                        dev.graphs
                            .session
                            .output_block(&name)
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: format!("decode: 首段图无输出槽 {name}"),
                            })?,
                    );
                }
                let t_d = std::time::Instant::now();
                link.send_all(dev.graphs.session.face_mut(), &srcs, 1).await?;
                t_ho_d += t_d.elapsed();
                mrec_at("pp.tl.dec.card0.done", &t_tl);
                for i in 0..streams {
                    let name = format!("h{i}");
                    dsts.push(
                        last.graphs
                            .session
                            .input_block(&name)
                            .ok_or_else(|| ModelError::EngineInvariant {
                                what: format!("decode: 末段图无输入槽 {name}"),
                            })?,
                    );
                }
                let t_h = std::time::Instant::now();
                link.recv_all(last.graphs.session.face_mut(), &dsts, 1).await?;
                t_ho_h += t_h.elapsed();
            }
            // **诊断面**（`[probes] layer_fnv`，默认关）：段间 h = 首段末层输出，
            // 跨轮对比定位首个分歧层。批量档下改成搬完之后逐流回读（只读不写叶）。
            if self.boot.probes.layer_fnv {
                let act = self.ingress.active_turn()?;
                if act.out.len() == 1 {
                    for (i, dst) in dsts.iter().enumerate() {
                        let mut buf = vec![0u8; link.cols() * 2];
                        last.graphs
                            .session
                            .face_mut()
                            .dtoh_at(dst, 0, &mut buf)
                            .await?;
                        let p = crate::probe_dump::probe_path_in(
                            "kdbg",
                            &format!("h{}-T{}.bin", i, act.id),
                        )
                        .map_err(|e| ModelError::Msg(format!("probe 目录: {e}")))?;
                        std::fs::write(&p, &buf)
                            .map_err(|e| ModelError::Msg(format!("probe 落盘 {p}: {e}")))?;
                    }
                }
            }
            // ③ 末段：图上只有它自己声明的 f32 槽（PLE/qsa 表在首段，不喂它）
            let refs_last: Vec<(&str, &[f32])> = step_refs
                .iter()
                .filter(|(n, _)| last.graphs.session.has_input(n))
                .map(|(n, v)| (*n, *v))
                .collect();
            let t_s1 = std::time::Instant::now();
            last.decode_dev(&refs_last, grow_bt.as_deref(), fi_bake, pos, sid, prof)
                .await?;
            mrec("pp.dec.s1", t_s1.elapsed());
            mrec_at("pp.tl.dec.s1.enq", &t_tl);
            mrec("pp.dec.ho", t_ho.elapsed());
            mrec("pp.dec.ho.d", t_ho_d);
            mrec("pp.dec.ho.h", t_ho_h);
        } else {
            let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.decode_dev(&step_refs, grow_bt.as_deref(), fi_bake, pos, sid, prof),
                p => p.decode_dev(&step_refs, grow_bt.as_deref(), fi_bake, pos, sid, prof))?;
        }
        if bt_write {
            self.memory.host.set_bt_owner(Some(decode_turn));
        }
        if kv_dump_at == Some(pos) {
            self.device
                .dump_kv_page(&self.memory, sid, kv_slot, "after")
                .await?;
        }
        if prof {
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} fill+launch={:?} wall={}",
                t0.unwrap().elapsed(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
                    % 100000
            );
        }
        if prof {
            let total = t0.unwrap().elapsed();
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} step-total={total:?} wall2={}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_millis()
                    % 100000
            );
        }
        self.ingress.active_turn_mut()?.fed += 1;
        // E2c:decode 跨页边界 → 快照拍摄(同流保序,先拍再采样)
        //
        // **档 = Transient**(2026-10-19):生成段边界链一往前就被取代 ⇒ 逐出即丢,
        // 不下沉宿主(下沉一条 159 MiB ≈ 50 ms;生成段每 32 tok 就出一条 ——
        // 旧档(可沉)曾把 prefill 检查点顶出去并制造 PCIe 尖刺,见 §9.1(3))。
        // 链头那条永远最新 ⇒ 永远在设备(LRU)⇒ 复用面无损。
        {
            let (sid, fed, prompt_len, page) = {
                let act = self.ingress.active_turn()?;
                (
                    act.session_id,
                    act.fed,
                    act.prompt_ids.len(),
                    self.device.page(),
                )
            };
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
                self.capture_gdn_snap_tail(sid, fed, &[], durability, true, true, role)
                    .await?;
            }
        }
        // D1 取证:GDN 状态格画像(OWL_GDN_DUMP;前 6 步,首末层 conv_v/rec)
        if self.boot.probes.gdn_dump {
            let step = self.ingress.active_turn()?.out.len() as u64;
            self.device.probe_gdn_dump(gdn_slot, step).await?;
        }
        // E3 设备采样:4B token 回读(旧 = 600KB logits dtoh + host argmax)。
        // OWL_HOST_ARGMAX=1 = 对照开关(host argmax 校准设备采样数值)。
        // S3-b 采样(v1 host 侧,sampler.rs):默认开 —— greedy 在
        // instruct 模型上嚌进复读吸引子(2026-10-01 27B 实测);cost =
        // 每步 logits dtoh(~1MB);device 采样核留 E4 靶面。
        let t_dtoh = prof.then(std::time::Instant::now);
        // 采样开/关(AGT-06):**请求带采样参数则以请求为准**
        // (`temperature=0` = 本 turn 贪心);未带 = 引擎 knobs(flavor 语义)。
        // 旧行为不变(GDN 恒等门类测试不带请求参数)。
        let eff_sampler = self.ingress.active_turn()?.sampler;
        let sampler_on = self.ingress.active_turn()?.sampler_on;
        // 采样 RNG 基元(两条采样路共用):turn/sec + 步数定序
        let (turn_id, step) = {
            let act = self.ingress.active_turn()?;
            (act.id, act.out.len() as u64)
        };
        let seed_base = self
            .ingress
            .turns
            .active()?
            .seed
            .unwrap_or_else(|| turn_id.wrapping_mul(0x9E3779B97F4A7C15));
        // **候选采样门**(2026-10-26;2026-10-31 扩到单卡):采样 + **槽在场**
        // + topk 有界 ⇒ 只读 64×2 float,不回读整行 logits。
        // 判据必须是**槽在场**(图捕获时点的事实),不能靠"采样开关"推 ——
        // greedy flavor 下请求级 temp>0 也会 `sampler_on`,但那时图里没 cand 槽
        // (2026-10-31 实测:去掉 `head_split` 门后这里曾直接抛
        // `图无 cand 槽(判据漂移)` 把引擎打死)。槽不在 = 回退整行 logits。
        let use_cand = sampler_on
            && eff_sampler.topk > 0
            && eff_sampler.topk <= 32
            && self.device.has_output("cand");
        let nt = if sampler_on && use_cand {
            let cs = self.device.read_session_cands().await?.ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: "候选采样:图无 cand 槽(判据漂移)".into(),
                }
            })?;
            // **`[probes] logit_dump`**:候选路也算得出现全表(诊断面多付一次
            // D2H;槽不在 = `read_full_logits` 自己响亮错,不静默缺行)
            if !self.device.dev.logit_dump.off() {
                let lg = self.device.read_full_logits("logits").await?;
                let (top, scan) = crate::perf::logit_dump::LogitDump::topk_f32(&lg);
                self.device.dev.logit_dump.record(
                    "decode",
                    self.boot.seq,
                    turn_id as i64,
                    step as i64,
                    -1,
                    &top,
                    scan,
                )?;
            }
            let mut rng = seed_base ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
            crate::sampler::sample_from_candidates(&cs[0], &eff_sampler, &mut rng)
        } else if sampler_on {
            // P1.1:词表切档 ⇒ 两 rank 半表 host 拼接后的**全表**(未切档逐字节等价)
            let mut logits = self.device.read_full_logits("logits").await?;
            // **`[probes] logit_dump`**:id 级 top-K(在 `sample()` 修改分布**之前**)
            if !self.device.dev.logit_dump.off() {
                let (top, scan) = crate::perf::logit_dump::LogitDump::topk_f32(&logits);
                self.device.dev.logit_dump.record(
                    "decode",
                    self.boot.seq,
                    turn_id as i64,
                    step as i64,
                    -1,
                    &top,
                    scan,
                )?;
            }
            // 诊断:分布形状(绝对尺度 / top1-top2 gap / 候选词面)——
            // 复读病理定位的仪表盘(OWL_DEBUG 门控,前 16 步)
            // 诊断:KV 池回读(取证图内 K0 写是否落盘)—— 槽 2 = prompt
            // (eager prefill 写);槽 pos = 本步 K0(图内写)。
            // 回读偏移走**布局单源**(`env::knhd_offset`;P6-A 后单布局,
            // 原 classic x 交错分支已删)。头 0 / 维 0..8。
            // B6.3:fp8 池字节域同序(1B/elem,e4m3);A/B 池对拍仪表
            // (f16 boot 半值 vs fp8 boot 字节,host RNE 桥对)
            if self.boot.probes.debug && step < 16 {
                let fp8 = self.device.is_fp8();
                let esz = if fp8 { 1usize } else { 2usize };
                let kv0 = &self.device.dev.pool.kvs()[0].k_cache;
                let mut whole = vec![0u8; kv0.1 * esz];
                let face = self.device.dev.graphs.session.face_mut();
                face.dtoh(&kv0.0, &mut whole).await?;
                let (hkv, hd) = (
                    self.device.dev.pool.geom.dims.hkv,
                    self.device.dev.pool.geom.dims.hd,
                );
                let _page = self.device.page();
                let k_off = |slot: usize, d: usize| -> usize {
                    owl_models::env::knhd_offset(slot, 0, d, hkv, hd)
                };
                let probe = |slot: usize| -> Option<usize> {
                    let win = if fp8 { 8usize } else { 16usize };
                    let base = k_off(slot, 0) * esz;
                    // 守卫:回读面只覆盖 `whole.len()`;长 ctx 下槽号可以远超
                    // 该面(2026-10-24 实测 pos=40352 > 面 25600 槽 ⇒ 越界 panic)。
                    // 诊断面**只报告取不到**,绝不掀翻引擎。
                    if base + win > whole.len() {
                        return None;
                    }
                    if fp8 {
                        Some(whole[base..base + 8].iter().filter(|&&b| b != 0).count())
                    } else {
                        Some(
                            whole[base..base + 16]
                                .chunks_exact(2)
                                .filter(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32() != 0.0)
                                .count(),
                        )
                    }
                };
                let pos_now = pos;
                owl_shared::log_debug!(
                    "kv-dump", "fp8={fp8} pos={pos_now} 槽2非零={:?} 槽{pos_now}非零={:?} 槽{}非零={:?}(回读面 {}B)",
                    probe(2),
                    probe(pos_now),
                    pos_now.saturating_sub(1),
                    probe(pos_now.saturating_sub(1)),
                    whole.len()
                );
                // 取证:当前槽 k 值(f16 半值 / fp8 原始字节,头 0,维 0..8)
                let base_now = k_off(pos_now, 0) * esz;
                let win_now = if fp8 { 8usize } else { 16usize };
                if base_now + win_now > whole.len() {
                    owl_shared::log_debug!(
                        "kv-hex",
                        "槽{pos_now} 越出回读面(base={base_now} win={win_now} 面={}B)⇒ 跳过",
                        whole.len()
                    );
                } else if fp8 {
                    let hex: String = whole[base_now..base_now + 8]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    owl_shared::log_debug!("kv-hex", "fp8 槽{pos_now} k[0..8] = {hex}");
                } else {
                    let hex: String = whole[base_now..base_now + 16]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                    owl_shared::log_debug!("kv-hex", "槽{pos_now} k[0..8] = {hex}");
                }
            }
            if self.boot.probes.debug && step < 16 {
                let mut top: Vec<(f32, u32)> = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v.is_finite())
                    .map(|(i, &v)| (v, i as u32))
                    .collect();
                // 诊断面**不许 panic**:全非有限/空 logits(实测 NaN 步)时
                // `select_nth_unstable_by(7)` 会越界崩引擎 —— 先按实际长度夹紧。
                if !top.is_empty() {
                    let k = top.len().saturating_sub(1).min(7);
                    top.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                }
                top.truncate(8);
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                let pretty: Vec<String> = top
                    .iter()
                    .map(|(v, i)| {
                        format!(
                            "{:.2}:'{}'",
                            v,
                            self.boot.tok.decode(&[*i]).replace('\n', "\\n")
                        )
                    })
                    .collect();
                owl_shared::log_debug!("logits-dump", "t{turn_id} s{step}: {}", pretty.join(" | "));
            }
            let mut rng = seed_base ^ step.wrapping_mul(0xBF58476D1CE4E5B9);
            // 惩罚集 = prompt 尾(64)+ 已生成(反循环;llama.cpp 同语义)
            let history: Vec<u32> = {
                let act = self.ingress.active_turn()?;
                let tail = act.prompt_ids.len().saturating_sub(64);
                act.prompt_ids[tail..]
                    .iter()
                    .chain(act.out.iter())
                    .copied()
                    .collect()
            };
            let t_sample = prof.then(std::time::Instant::now);
            let nt = crate::sampler::sample(&mut logits, &eff_sampler, &mut rng, &history);
            if prof {
                owl_shared::log_info!(
                    "step-prof",
                    "pos={pos} host-sample={:?} wall3={}",
                    t_sample.unwrap().elapsed(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis()
                        % 100000
                );
            }
            if self.boot.probes.debug {
                owl_shared::log_debug!(
                    "sample-dump",
                    "t{turn_id} s{step}: sampled={nt} hist={} pen={}",
                    history.len(),
                    eff_sampler.rep_penalty
                );
            }
            nt
        } else if self.device.dev.env().diag.host_argmax {
            // P1.1:全表出口(半表档 = 拼接后)
            let logits = self.device.read_full_logits("logits").await?;
            logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                    if v > a.1 {
                        (i, v)
                    } else {
                        a
                    }
                })
                .0 as u32
        } else {
            // **`[probes] logit_dump`**(greedy 路;id 级,与下面 piece 探针独立，
            // 不受 16 步限制;关档时连全表 D2H 都不付)
            if !self.device.dev.logit_dump.off() {
                let lg = self.device.read_full_logits("logits").await?;
                let (top, scan) = crate::perf::logit_dump::LogitDump::topk_f32(&lg);
                self.device.dev.logit_dump.record(
                    "decode",
                    self.boot.seq,
                    turn_id as i64,
                    step as i64,
                    -1,
                    &top,
                    scan,
                )?;
            }
            // D1 取证:greedy 路径 logits 形状仪表(OWL_DEBUG;前 16 步,与
            // 采样分支同格式 —— 基线/融合 A/B 对比用)
            if self.boot.probes.debug {
                let (turn_id, step) = {
                    let act = self.ingress.active_turn()?;
                    (act.id, act.out.len() as u64)
                };
                if step < 16 {
                    // P1.1:诊断面也读全表(半表档拼接;未切档等价)
                    let logits = self.device.read_full_logits("logits").await?;
                    let mut top: Vec<(f32, u32)> = logits
                        .iter()
                        .enumerate()
                        .filter(|(_, &v)| v.is_finite())
                        .map(|(i, &v)| (v, i as u32))
                        .collect();
                    // 诊断面**不许 panic**:全非有限/空 logits(实测 NaN 步)时
                    // `select_nth_unstable_by(7)` 会越界崩引擎 —— 先按实际长度夹紧。
                    if !top.is_empty() {
                        let k = top.len().saturating_sub(1).min(7);
                        top.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
                    }
                    top.truncate(8);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let pretty: Vec<String> = top
                        .iter()
                        .map(|(v, i)| {
                            format!(
                                "{:.2}:'{}'",
                                v,
                                self.boot.tok.decode(&[*i]).replace('\n', "\\n")
                            )
                        })
                        .collect();
                    owl_shared::log_debug!(
                        "logits-dump",
                        "t{turn_id} s{step}: {}",
                        pretty.join(" | ")
                    );
                }
            }
            // P1.1:词表切档的**设备 token 是半表局部 argmax**(图内 stride = 本 rank
            // logits 宽)⇒ 不能直接用。greedy 档改走"全表拼接 + host argmax"
            // (详案定的第一步形态;8B 分布式 argmax 是后续优化)。
            // 未切档 = 原路(`token` 槽 4B D2H;逐字节等价)。
            if self.device.head_split_active() {
                let logits = self.device.read_full_logits("logits").await?;
                logits
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                        if v > a.1 {
                            (i, v)
                        } else {
                            a
                        }
                    })
                    .0 as u32
            } else {
                // **PP**：token 在末段（`read_output_f32` 自适路由）。
                let tok_f = self
                    .device
                    .read_output_f32("token")
                    .await?
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "decode: 会话图无 token 输出（末段未 step？）".into(),
                    })?;
                tok_f[0] as u32
            }
        };
        if prof {
            owl_shared::log_info!(
                "step-prof",
                "pos={pos} token-dtoh={:?}",
                t_dtoh.unwrap().elapsed()
            );
        }
        mrec("decode.step", t_step.elapsed());
        // P2.2 侦察(2026-10-19):execute_decode 主体(321→此) vs 步间隔 ⇒ 定位
        // "循环尾"是在函数内(321 前的准备/637 后的收尾)还是在 actor/pump 间隙。
        if prof {
            owl_shared::log_info!("step-prof", "pos={pos} exec-main={:?}", t_step.elapsed());
        }
        // B4 降级期草稿同步(§6.24 方案 A):decode 图 taps → 1 行 encode。
        // 毒化带 ≤8 token 即被覆写,探测重入零损;成本 ≈ 0.5ms/tok(2%)
        // 2026-10-17:**播种裸步**走同一臂(两者同构:都要同步草稿池 + 计时进分母)
        let degraded = self.ingress.tspec_ref()?.spec_degraded;
        let seeding = self.ingress.tspec_ref()?.bare_seed_step;
        // **降级期同步的节流**（2026-11-03 实测：`decode.sync` 1.83 ms/步，
        // 占裸步 18.9 ms 的 **10%** —— 注释里写的"0.5 ms(2%)"是旧口径）。
        // 同步只为"下一次探测能拿到新鲜的草稿上下文"，而探测每
        // `probe_every`（8→32）步才一次 ⇒ **每 8 步同步一次 + 探测前最后一步
        // 必同步**（洞 ≤7 行，在"毒化带 ≤8 token"的既有容忍内）。
        // 播种步（只 2 步）不节流：它们本身就是分母采样。
        let sync_due = if seeding || !degraded {
            true
        } else {
            let a = self.ingress.tspec_ref()?;
            crate::exec::degraded_sync_due(a.spec_steps_degraded, a.spec_probe_every)
        };
        if (degraded || seeding) && sync_due && self.device.dev.spec_rt.tap_count() > 0 {
            // 降级步分相(2026-10-12 探针完善):sync encode 单独计时 ——
            // 9.3 t/s 案的 80ms/步嫌疑犯,一屏定谳
            let t_syn = std::time::Instant::now();
            let dtype = self.device.dtype();
            let hidden = self.device.hidden();
            let taps: Vec<TensorOps> = (0..self.device.dev.spec_rt.tap_count())
                .filter_map(|i| {
                    self.device
                        .dev
                        .graphs
                        .session
                        .output_block(&format!("tap{i}"))
                })
                .map(|b| TensorOps::of_block(b.id, dtype, vec![1, hidden]))
                .collect();
            if taps.len() == self.device.dev.spec_rt.tap_count() {
                let ring = self.ingress.active_turn()?.gdn_slot;
                self.device
                    .dev
                    .prefill_dflash_encode(self.boot.probes, &taps, draft_pos, ring)
                    .await?;
            }
            mrec("decode.sync", t_syn.elapsed());
            // 滚动裸步成本 ewma(动态盈亏线分母;α=0.15)
            {
                let bc = t_step.elapsed().as_secs_f32() * 1000.0;
                let spec = self.ingress.tspec()?;
                let was_unmeasured = spec.bare_cost_ewma_ms <= 0.0;
                spec.bare_cost_ewma_ms = if was_unmeasured {
                    bc
                } else {
                    spec.bare_cost_ewma_ms * 0.85 + bc * 0.15
                };
                // 采样时的 ctx(换档失效判据;见 SpecDegrade.bare_cost_ctx)
                spec.bare_cost_ctx = pos;
                if was_unmeasured {
                    owl_shared::log_info!("spec-seed", "分母已播种:裸步成本 = {bc:.1}ms(pos={pos})⇒ 盈亏线改用实测比(原兜底常量 2.5)"
                    );
                }
            }
            if seeding {
                mrec("decode.step.seed", t_step.elapsed());
            }
            self.ingress.tspec()?.bare_seed_step = false;
        }
        // **降级步进计数器必须每一步自增**（2026-11-12 修）：
        // 同步节流只看它，但推进不能藏在同步分支里 —— 否则第一次同步后
        // 计数恒为 1，`probe_every` 永远到不了，降级态再也不探测/恢复。
        if degraded {
            let t = self.ingress.tspec()?;
            t.spec_steps_degraded = t.spec_steps_degraded.saturating_add(1);
            t.spec_degraded_steps = t.spec_degraded_steps.saturating_add(1);
            mrec("decode.step.deg", t_step.elapsed());
        }
        // P2.2 侦察(2026-10-19):`sample_and_emit` = tokenizer 解码差分 + stop 检查
        // + 事件构造 —— "函数外 1.55ms" 的主嫌疑(它在 exec-main 打点之后)。
        let t_emit = prof.then(std::time::Instant::now);
        let ev = self.sample_and_emit(nt).await?;
        if let Some(t) = t_emit {
            owl_shared::log_info!("step-prof", "pos={pos} sample-and-emit={:?}", t.elapsed());
        }
        Ok(ev)
    }
}
