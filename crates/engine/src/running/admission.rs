//! Engine 的 admission 功能子模块（2026-11-30 自 running.rs 按功能拆分）。
//!
//! 方法仍以 `Engine` 的 impl 形式存在；状态归属见 `running/mod.rs`
//! 与 `spec/draft_ring.rs`、`mem/host_runtime.rs`。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// 同 [`Self::submit_session_ex`],但携带 per-turn 可选项(采样参数/停止串/种子;
    /// AGT-06)。`ignore_eos` 在 `opts` 内。
    ///
    /// 只保留**旧错误面**(`ModelError`);需要结构化准入拒绝的服务面请用
    /// [`Self::submit_session_checked`](后者是本函数的实现体)。
    pub fn submit_session_opts(
        &mut self,
        session: impl Into<Option<u64>>,
        prompt: impl Into<String>,
        max_new: usize,
        opts: crate::turn::TurnOpts,
    ) -> Result<(u64, u64)> {
        self.submit_session_checked(session, prompt, max_new, opts)
            .map_err(SubmitError::into_model_error)
    }

    /// **提交（结构化拒绝版）**：准入拒绝以 [`SubmitError::Rejected`] 返回，
    /// 其余错误原样包在 [`SubmitError::Engine`] 里。
    ///
    /// 服务面（`service::pump::accept`）用这个：HTTP 语义（429 + `Retry-After`）
    /// 由结构化字段决定，不再解析错误串（2026-11-16 P3）。
    pub fn submit_session_checked(
        &mut self,
        session: impl Into<Option<u64>>,
        prompt: impl Into<String>,
        max_new: usize,
        opts: crate::turn::TurnOpts,
    ) -> std::result::Result<(u64, u64), SubmitError> {
        let session = session.into();
        let prompt = prompt.into();
        // **VLM 输入门**(2026-10-20 视觉接线 V5;2026-10-23 多图):
        // 单请求可带多图(按内容序),但图像 × 合批仍拒;图像 × 投机已接
        // (verify 的 rope pos 加 m-RoPE delta,slots/lens 用真实位置)。
        // 邻接多图的 m-RoPE 由 `MropeCfg::rope_index` 按 grid 顺序分段。
        if !opts.images.is_empty() {
            if self.device.dev.boot.vlm.is_none() {
                return Err(SubmitError::Engine(ModelError::Msg(
                    "submit: 请求带图,但本档 [vision] enabled != true(引擎无视觉塔)".into(),
                )));
            }
            // 图像 × 并发：**允许提交**；批调度门会排除带图的活跃 turn
            // （图像走单 turn 路径，文本轮仍可批）。旧实现提交边界硬拒 =
            // 27B 档一开并发就丢视觉，agent 截图请求直接 400。
            // **可删标记必须有人接**(前缀无感删除;2026-10-23):客户端打了
            // `owl_evict` 而引擎档没开 = 静默失约(用户以为删了不重算,
            // 实际每轮全量重灌)⇒ 提交边界**响亮拒**,不静默忽略。
            if !self.boot.cfg.knobs.image_evict && opts.images.iter().any(|i| i.evict) {
                return Err(SubmitError::Engine(ModelError::Msg(
                    "submit: 图像带 evict(可删)标记,但本档 [vision] image_evict = false\
                         —— 要么把档位打开,要么去掉标记(不许静默忽略)"
                        .into(),
                )));
            }
        }
        let raw_ids = {
            // 诊断开关(knobs.raw_completion):裸续写,绕过 chat 模板 ——
            // 模型健康度鉴别(模板态病 vs 权重病)的 A/B 臂
            // §三十二:含 im_start = 上层已渲染完整 chat 模板(OpenAI 多轮
            // 面),跳过单轮 chat_wrap(整段历史塞单 user 消息 = 多轮崩根因)
            // **协议档**（Qwen4）：单轮原始 prompt 走分段编码（脚手架段识别
            // 控制符、数据段绝不）；已渲染模板/裸续写仍走旧面。
            let protocol_ready = self.boot.tok.protocol().is_some()
                && !self.boot.cfg.knobs.raw_completion
                && !self.boot.tok.is_chat_rendered(&prompt);
            let wrapped =
                if self.boot.cfg.knobs.raw_completion || self.boot.tok.is_chat_rendered(&prompt) {
                    prompt.clone()
                } else {
                    self.boot.tok.chat_wrap(&prompt)
                };
            // 诊断:最终 prompt 落盘([probes] prompt_dump;§三十六 多轮"无记忆"
            // 幻觉定位面 —— dump 渲染+wrap 后送模型的完整 prompt 字节)
            if self.boot.probes.prompt_dump {
                let ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    // 系统时钟回拨兜底 → 0(非失败路径;仅用于 dump 文件名)
                    .map(|d| d.as_millis())
                    .unwrap_or(0);
                let path = crate::probe_dump::probe_path(&format!("owl-prompt-{ms}.txt"));
                match std::fs::write(&path, &wrapped) {
                    Ok(_) => owl_shared::log_debug!("prompt-dump", "{path} ({}B)", wrapped.len()),
                    Err(e) => owl_shared::log_debug!("prompt-dump", "落盘失败 {e}"),
                }
            }
            // **73k prompt 前缀复用**（2026-11-26）：GUI agent 每轮重发全量
            // 历史，公共前缀通常 >69k；只 encode 新增后缀。debug 档全量对拍。
            if protocol_ready {
                // 思考档 = **配置缺省**（`chat_template.toml` 的 `reasoning_effort`
                // 经 server 组装层回填 `knobs.reasoning_effort`；2026-12-18 收 env）。
                // 这里只服务"引擎自己渲染协议"的单轮路径：多轮 chat 面由服务端
                // 先渲染模板，请求里的 `reasoning_effort` 覆盖配置缺省。
                let effort = self
                    .boot
                    .cfg
                    .knobs
                    .reasoning_effort
                    .unwrap_or(owl_models::protocol::ReasoningEffort::High);
                self.boot
                    .tok
                    .try_encode_chat(
                        &prompt,
                        &owl_models::protocol::ChatOpts {
                            add_generation_prompt: true,
                            reasoning_effort: effort,
                        },
                    )
                    .map_err(|e| {
                        SubmitError::Engine(ModelError::Msg(format!("tokenize(协议): {e}")))
                    })?
            } else {
                self.boot
                    .tok
                    .try_encode_prefix_cached(&wrapped, self.boot.probes.debug)
                    .map_err(|e| SubmitError::Engine(ModelError::Msg(format!("tokenize: {e}"))))?
            }
        };
        // **会话身份 = 内容身份**（原始算法 §32；2026-11-16）：
        // - 显式 `session` 键 = **粘性提示**（保留兼容；客户端声明它是哪条对话）；
        // - 无键 ⇒ 用 prompt 原文在**空闲**会话里找最长公共前缀（≥ 一页）——
        //   "同一条历史对话的续写"由内容本身认定，不再靠客户端身份。
        //
        // 位置：必须在 tokenize 之后（匹配要 token 原文）、在 `image_pad_law`
        // 之前（删除检测/pad 律要先知道是哪条会话的账）。
        let session = match session {
            Some(id) => Some(id),
            None => self.match_idle_session(&raw_ids),
        };
        // **前缀无感删除的页对齐 pad 律**(2026-10-23):只对**带标记**的图像段
        // 做(且只在 `[vision] image_evict` 开时)—— 未标记/未开档 = 逐字节旧行为。
        // 产出的 `spans` 随 turn 走到收口,写回会话账(下一轮删除识别的唯一输入)。
        let (prompt_ids, img_spans, img_pads, deletion) =
            self.image_pad_law(session, raw_ids, &opts.images)?;
        // **视频占位律**（2026-12-15）：`<|video_pad|>` 的游程长度必须 = 各段
        // 视频网格的合并 token 数（`grid_t·(gh/merge)·(gw/merge)`，按内容序）。
        // 少/多 = 拒（错位进模型 = 静默错值；`rope_index` 虽也会报，但那时已是 500）。
        self.video_pad_law(&prompt_ids, &opts.videos)?;
        if prompt_ids.is_empty() {
            return Err(SubmitError::Engine(ModelError::Msg(
                "submit: 空 prompt".into(),
            )));
        }
        let (positions, positions_gap) =
            self.prompt_positions(session, &prompt_ids, &img_spans, deletion.as_ref())?;
        // **可删图前的硬快照点**（2026-11-13）：截图在 prompt 尾部时，预填充末
        // 快照的键落在被删页上 ⇒ 删除发生时幸存页没有任何边界快照，只能退回
        // fresh。锚点 = **每张可删图段起点**（同游程也各拍）；预填充必须在这些
        // 边界**强制切块**才能拍出 GDN 态（见 `prefill_step_chunk_msg` 的
        // `hard_snaps`）。旧图的锚点键是内容身份，前缀命中时不会重拍。
        // 2026-11-16 键退休 = **恒开**（门 = 消费者存在）。
        // **合并 prelude+image**（2026-11-26 实测）：旧逻辑把新图起点
        // （prelude 后）作为 hard_snap，强切出 64 tok 小 chunk；小 chunk 的
        // host 固定税 ~137ms 是 TTFT 大头。去掉后 append 只切 960+24 两块。
        // 删除识别/leave-gap 仍走 `img_spans`；10 轮滑窗连续删图 cache 98.7%+，
        // 页边界快照已足够（删除时回退前一页快照，代价 <1 个 chunk）。
        // 2026-11-30：3 图滑窗的“删 3 补 3”需要**图前最后一个幸存页**的
        // GDN 锚点；只有 prompt/page 边界快照时，删 3 会因为没有恢复点退回
        // fresh。这里恢复每张可删图起点的 hard-snap（只影响带标记图）。
        let evict_snaps =
            crate::img_evict::evict_snap_points(&img_spans, prompt_ids.len(), self.device.page1());
        // 准入地板(S3b §23.5 / A7-bis 接线 2026-10-19):
        //
        // 非 Strict 地板 = "允许选择层按需物化" ⇒ **必须有执行面**才收:
        // 判据 = 引擎的**虚拟化两扇门**(`select_decode` + `select_partial`,
        // 唯一产地 `kvmem_virtualization`)。没开就响亮拒(接受=静默降级)。
        // 开着的档位:地板进 `scheduler::plan_admission_start`(准入唯一判决 +
        // 实得地板回吐),页数上限在同一处按**本档工作集**再校一遍。
        if let Some(f) = opts.dense_floor {
            if !f.is_strict() && !self.boot.cfg.knobs.kvmem_virtualization {
                return Err(SubmitError::Engine(ModelError::Msg(
                    "submit: per-turn 非 Strict 地板需要**虚拟化两扇门**\
                     ([kvmem].select_decode = true **且** select_partial = true)——\
                     地板语义只有选择层在场才能兜住(设计卷 §2.4/§23.5);\
                     两者任一为假 = 响亮拒,不静默降级"
                        .into(),
                )));
            }
        }
        // 历史守卫只做**诊断/旧键降级**：历史长度唯一真源 = tokens.len()；
        // 真正可复用面由 store 内容树回答，不能把历史长度当设备驻留长度。
        if let Some((id, false)) = session.and_then(|id| {
            self.memory
                .bank
                .session_opt(id)
                .map(|s| (id, s.guard(&prompt_ids)))
        }) {
            // **守卫失配取证**(`[probes] debug`;§4.3):报首个分叉的**位置 +
            // 两侧 id 窗口**。渲染对称律的判据就是这一行:分叉在
            // "assistant 轮边界" = 渲染/切分不对称;分叉在别处 = 客户端回填不同。
            if self.boot.probes.debug {
                if let Some(s) = self.memory.session_opt(id) {
                    match s.first_divergence(&prompt_ids) {
                        Some(i) => {
                            let lo = i;
                            let hi_old = (i + 8).min(s.tokens.len());
                            let hi_new = (i + 8).min(prompt_ids.len());
                            let (a, b) = (&s.tokens[lo..hi_old], &prompt_ids[lo..hi_new]);
                            owl_shared::log_debug!(
                                "prefix",
                                "历史失配 session={id} history_len={} 首个分叉 idx={i} \
                                 旧(已入 KV)={a:?} ⇒ {:?} ‖ 新(本轮)={b:?} ⇒ {:?}",
                                s.tokens.len(),
                                self.boot.tok.decode(a),
                                self.boot.tok.decode(b)
                            );
                        }
                        None => owl_shared::log_debug!(
                            "prefix",
                            "历史失配 session={id} history_len={} 但前缀全同\
                             (长度不足?prompt={})",
                            s.tokens.len(),
                            prompt_ids.len()
                        ),
                    }
                }
            }
        }
        // 历史命中量**不直接当驻留量**；下面的 store_cached 才是准入依据。
        let cached_hit = 0usize;
        // 会话账只是“历史提示”；真正的可复用面由 store 的内容树/层账回答。
        // 表在 turn 末已释放，但 store 仍可能命中 host/disk；
        // 用空表把命中面归零，会让 admission 按全量 ctx 腾位，反而把刚释放
        // 的缓存整链下沉到 host，下一拍再整链 swap-in（TTFT 异常）。
        let page = self.device.page1();
        // **只信本会话的 token 账**：store 的内容树是跨会话的，直接拿
        // `match_prefix` 当 admission 的 cached_hit 会把别的会话（或
        // leave-gap 的另一套位置）算成本轮已驻留，导致少腾槽/复用错链。
        // 先取本会话 tokens 与本轮 prompt 的公共前缀，再用 store 命中面封顶。
        let session_prefix = session
            .and_then(|id| self.memory.session_opt(id))
            .map(|s| {
                s.tokens
                    .iter()
                    .zip(prompt_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .unwrap_or(0);
        let store_cached = if self.boot.cfg.knobs.prefix_cache
            && self.device.paged()
            && deletion.is_none()
            && !positions_gap
            && session_prefix > 0
        {
            let tags =
                crate::img_evict::block_tags_pos(prompt_ids.len(), page, &img_spans, &positions);
            let (hit, recall) = self.memory.match_prefix_tagged(&prompt_ids, &tags)?;
            let (m, _dev) = self
                .memory
                .bank
                .reuse_face(&hit, &recall, prompt_ids.len(), page);
            m.saturating_mul(page)
                .min(session_prefix)
                .min(prompt_ids.len())
        } else {
            0
        };
        // **删除轮的复用面下界**（2026-11-15 真机定谳）：
        //
        // leave-gap 的复用决策在 `schedule` 之后才落地；submit 侧的守卫
        // （`s.guard(&prompt_ids)`）对“旧 padded 序列 + 新 gapped 序列”必然
        // 失配，`store_cached` 也因 `deletion.is_some()/positions_gap` 被跳过
        // ⇒ `cached_hit=0` ⇒ **admission 按全量 ctx 预留**。真机签名（30k
        // 会话、每轮删一张旧截图）：正常轮 1036 页，删图轮 **1952 页 / 复用 0**
        // （多留 ~1GB），资源充足时也会逼出无谓的腾位/下沉。
        //
        // 这里只取**第一段删除之前**的旧前缀（删除检测已保证逐 token 相同），
        // 用它在内容树里的**设备驻留块数**作下界：真正的复用面（含后缀页 +
        // 快照恢复）只会 ≥ 它，所以 admission 不会少留；日志/usage 也不再
        // 把删图轮报成 0。
        let deletion_cached = match deletion.as_ref() {
            Some(plan) => match plan.first() {
                Some(first) => {
                    let a = first.a;
                    if a == 0 || !a.is_multiple_of(page) {
                        0
                    } else {
                        let old_len = session
                            .and_then(|id| self.memory.session_opt(id))
                            .map(|s| s.tokens.len())
                            .unwrap_or(0);
                        let prefix_tags = session
                            .and_then(|id| self.memory.session_opt(id))
                            .filter(|s| {
                                a <= s.tokens.len()
                                    && a <= prompt_ids.len()
                                    && s.tokens[..a] == prompt_ids[..a]
                            })
                            .map(|s| {
                                (
                                    s.tokens[..a].to_vec(),
                                    crate::img_evict::block_tags_pos(
                                        a,
                                        page,
                                        &s.img_spans,
                                        &s.positions,
                                    ),
                                )
                            });
                        match prefix_tags {
                            Some((prefix, tags)) => {
                                let (hit, _) = self.memory.match_prefix_tagged(&prefix, &tags)?;
                                let resident = hit
                                    .slots
                                    .iter()
                                    .take(hit.matched_blocks)
                                    .filter(|slot| slot.is_some())
                                    .count();
                                // 删除点之前的驻留下界 + 删除点之后的幸存段估算。
                                // 后者是 leave-gap 真正可复用的主体；只报前半段会让
                                // admission 把 30k+ 的幸存前缀当成“新增”并逐到 host。
                                let deleted = plan
                                    .ranges
                                    .iter()
                                    .map(|r| r.b.saturating_sub(r.a))
                                    .sum::<usize>();
                                let surviving =
                                    old_len.saturating_sub(deleted).min(prompt_ids.len());
                                resident.saturating_mul(page).min(a).max(surviving)
                            }
                            None => 0,
                        }
                    }
                }
                None => 0,
            },
            None => 0,
        };
        // **同会话串行排队期（P4）**：本会话已有活跃/排队 turn ⇒ 会话仍在写，
        // 此刻的账（tokens / 内容树）是"未来态"——命中估计不可作预算依据。
        // 记 0（保守 = 按全量预留）；真正的命中量在起跑定相后由 `CachedTokens`
        // 帧校正（AGT-12），正确性不依赖这个估值。
        let session_busy = session.is_some_and(|id| {
            self.ingress
                .active_slice()
                .iter()
                .any(|a| a.session_id == id)
                || self.ingress.queued_has_session(id)
        });
        // **删除/位置洞轮的会话自身驻留下界**（2026-11-30）：
        // `store_cached` 在 `deletion.is_some() || positions_gap` 时被跳过，
        // 而 `deletion_cached` 只覆盖“识别到删除”的形态。GUI agent 的
        // 2/3 图滑窗如果检测没命中，admission 会按全量 ctx 预留，随后把
        // **唯一 idle 会话**当 LRU 腾位对象 —— 正好丢掉待复用的前缀。
        // 这里从会话自己的 `block_hashes + carrier` 取一段连续驻留下界；
        // 它不替代真正的 leave-gap 判定，只保证 admission 不低报。
        let session_local_cached = if !session_busy
            && self.boot.cfg.knobs.prefix_cache
            && self.device.paged()
            && session_prefix > 0
            && (positions_gap || deletion.is_some())
        {
            match session {
                Some(sid) => {
                    let tags = crate::img_evict::block_tags_pos(
                        prompt_ids.len(),
                        page,
                        &img_spans,
                        &positions,
                    );
                    let session_tags = self
                        .memory
                        .session_opt(sid)
                        .map(|s| {
                            crate::img_evict::block_tags_pos(
                                s.tokens.len(),
                                page,
                                &s.img_spans,
                                &s.positions,
                            )
                        })
                        .unwrap_or_default();
                    let local = self.memory.bank.session_prefix_hit(
                        sid,
                        &prompt_ids,
                        &tags,
                        &session_tags,
                        &positions,
                        positions_gap,
                        page,
                        0,
                    )?;
                    // 命中块还要过 `reuse_face` 的“边界有快照”裁剪；
                    // 只报 matched_blocks 会把“无恢复点”的轮次高估。
                    let (m, _dev) = self.memory.bank.reuse_face(
                        &local.hit,
                        &local.recall,
                        prompt_ids.len(),
                        page,
                    );
                    m.saturating_mul(page).min(session_prefix)
                }
                None => 0,
            }
        } else {
            0
        };
        let cached_hit = if session_busy {
            // 保守初值：准入前 `sched::refresh_queued_cached_hit` 会按共享
            // 前缀树重算（在飞 prefill 已发布时，同前缀请求不再按全量预留）。
            0
        } else {
            cached_hit
                .max(store_cached)
                .max(deletion_cached)
                .max(session_local_cached)
                .min(prompt_ids.len())
        };
        // 预算(会话感知):base = max(prompt, cached,命中增量段时前缀仍占槽)
        // 不足 ⇒ **先收缩生成长度**(不是直接拒):agent 客户端(pi)每轮重发
        // 系统提示 + 工具 schema + 历史,工作区 `AGENTS.md`+skills 一注入
        // prompt 就 26k+,而它按 `models.json.maxTokens` 要 8192 ⇒ 旧行为
        // 直接 400(实测:工作区里一句"1+1=?"都发不出去)。收缩后仍能跑,
        // `finish_reason=length` 由客户端自行续写/压缩。
        let base = prompt_ids.len().max(cached_hit);
        let max_new = match budget_clamp(base, max_new, self.boot.cfg.max_context_length_tokens) {
            Ok(m) => {
                if m != max_new {
                    owl_shared::log_warn!(
                        "chat",
                        "预算收缩: prompt {} + 生成 {} > max_context_length {} ⇒ 生成长度收缩到 {} tokens",
                        prompt_ids.len(),
                        max_new,
                        self.boot.cfg.max_context_length_tokens,
                        m
                    );
                }
                m
            }
            Err(_) => {
                // 连 [_MIN_GEN_TOKENS] 都放不下 ⇒ 真溢出:客户端该压缩上下文。
                // 报文保留"超预算"字样(server 面据此归一化为 context-overflow
                // 语义,客户端才会自动 compact;见 apps/server/src/openai.rs)
                return Err(SubmitError::Engine(ModelError::Msg(format!(
                    "submit: prompt {} + 生成 {} 超预算 {}",
                    prompt_ids.len(),
                    max_new,
                    self.boot.cfg.max_context_length_tokens
                ))));
            }
        };
        // **生成预算 = 上下文 + 本请求的输出上限**（2026-11-17 裁决 A）。
        //
        // 预留口径 = 这轮**实际可能生成的长度**：`max_new`（请求值，先被
        // `max_generation_length` 与上下文窗口 `max_context_length − prompt` 夹过）。
        //
        // 为什么不再预留整档 cap（2026-11-16 旧口径）：客户端只要 13k 时，
        // 多留到 32k 的那 19k 永远不可能被本 turn 兑现；而 `prompt + cap`
        // 在近窗时正好 = 整窗 ⇒ 触发 `reserve_pages` 安全边 ⇒ 235k/241k
        // 这类 "prompt + 请求值明明装得下" 的请求被永久 `no_memory`。
        // 在跑 turn 仍按自己的 `max_new` 全额预留，新人挤不动它。
        let window_left = self
            .boot
            .cfg
            .max_context_length_tokens
            .saturating_sub(prompt_ids.len());
        if window_left == 0 {
            return Err(SubmitError::Engine(ModelError::Msg(format!(
                "submit: prompt {} 已占满上下文窗口（max_context_length {}）—— 连 1 token 的输出预算都没有",
                prompt_ids.len(),
                self.boot.cfg.max_context_length_tokens
            ))));
        }
        let max_new = max_new
            .min(self.boot.cfg.knobs.max_generation_length)
            .min(window_left);
        let reserve_new = max_new;
        // **v4 快照布局（Tail + History）**：候选 = 消息边界 + prompt 末页；
        // 前缀命中时并入本会话已拍的布局点；由 `plan_snap_layout` 统一决定
        // 保留集合与 Tail/History 角色。
        let snap_on = self.boot.cfg.knobs.prefix_cache
            && self.device.paged()
            && self.device.snap_capacity() > 0;
        let mut candidates = if snap_on {
            crate::msg_boundary::message_snap_points(&prompt_ids, &self.boot.msg_open_ids, page)
        } else {
            Vec::new()
        };
        if snap_on {
            let prompt_end = prompt_ids.len() / page * page;
            if prompt_end > 0 {
                candidates.push(prompt_end);
                // 布局候选：前一页若在预填充时拍过快照，一并纳入映射；
                // 预填充是否拍由 scheduler 的页对齐/有界小尾巴决定。
                if prompt_end > page {
                    candidates.push(prompt_end - page);
                }
            }
        }
        // 会话**一律持久**（2026-11-16 原始算法 §32）：无论显式键还是内容身份，
        // turn 终局只还设备表，不焚会话（idle 会话的快照/前缀账是下一轮命中的
        // 依据，焚掉等于内容身份失效）。
        let session_id = self.memory.bank.get_or_create(session)?;
        // 删除轮（图像 leave-gap）的旧 padded 坐标不能按 offset 直接沿用：
        // 旧快照键要留给 scheduler 重挂到新链，绝不能在 submit 这里删掉。
        let snap_reconcile = snap_on && !session_busy && deletion.is_none() && !positions_gap;
        let mut old_points: Vec<usize> = Vec::new();
        let mut old_keys: Vec<Option<owl_store::SnapKey>> = Vec::new();
        let mut old_tail: Option<(usize, owl_store::SnapKey)> = None;
        let mut carry_points: Vec<usize> = Vec::new();
        let mut carry_keys: Vec<Option<owl_store::SnapKey>> = Vec::new();
        let mut carry_tail: Option<(usize, owl_store::SnapKey)> = None;
        // 同会话排队中：上一 turn 还没收口，此刻的会话账是“未来态”，不能拿它
        // 做布局/删键。等上一 turn 收口后，本 turn 自己的 prefill 仍会按候选拍点。
        if snap_reconcile {
            if let Some(sess) = self.memory.session_opt(session_id) {
                old_points.extend(sess.msg_snaps.iter().copied());
                old_keys.extend(sess.msg_snap_keys.iter().copied());
                old_tail = sess.tail_at.zip(sess.tail_snap);
                if session_prefix > 0 {
                    // 只沿用**当前 prompt 公共前缀**内的旧布局点：生成段回填
                    // 可能因 BPE 接缝不同而在 tail 前失配，不能只按 prompt 长度带键。
                    // 注意：判据是 token 公共前缀，**不是 KV 命中量** ——
                    // 快照可独立驻留宿主/盘，KV 全被逐出也不清空快照资产（设计 §3.8）。
                    // 只沿用**公共前缀内**的旧布局点（键的取舍/残影剪枝是
                    // store 的规则，见 `Store::plan_snap_layout`）。
                    for (&at, key) in old_points.iter().zip(old_keys.iter().copied()) {
                        if at <= session_prefix {
                            candidates.push(at);
                            carry_points.push(at);
                            carry_keys.push(key);
                        }
                    }
                    if let Some((at, key)) = old_tail {
                        if at <= session_prefix {
                            candidates.push(at);
                            carry_tail = Some((at, key));
                        }
                    }
                }
            }
        }
        // **树形布局（账本唯一产地）**：分叉边界、残影剪枝、密度降级、
        // 锚点缺口全在 `Store::plan_snap_layout` 里算；这里只给外部事实。
        let prompt_end = prompt_ids.len() / page * page;
        let matched_at = cached_hit / page * page;
        let layout = self.memory.bank.plan_snap_layout(
            session_id,
            page,
            prompt_end,
            matched_at,
            &candidates,
        );
        if layout.degraded {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.snap.density_degraded", 1, file!(), line!());
            });
            owl_shared::log_debug!(
                "snap",
                "密度降级: 间距 {} → {} 页（cap={}）",
                self.boot.cfg.knobs.snap_density_pages,
                layout.effective_density_pages,
                self.boot.cfg.knobs.snap_session_cap
            );
        }
        let msg_snaps = layout.points;
        let msg_snap_roles = layout.roles;
        let mut msg_snap_keys: Vec<Option<owl_store::SnapKey>> = vec![None; msg_snaps.len()];
        if snap_reconcile && session_prefix > 0 {
            msg_snap_keys =
                crate::serve::session::carry_msg_snap_keys(&carry_points, &carry_keys, &msg_snaps);
            // 尾锚点可能不在 `msg_snaps`（旧账只记 key），按 offset 补一次。
            if let Some((at, key)) = carry_tail {
                if let Ok(i) = msg_snaps.binary_search(&at) {
                    if msg_snap_keys[i].is_none() {
                        msg_snap_keys[i] = Some(key);
                    }
                }
            }
        }
        debug_assert_eq!(
            msg_snap_keys.len(),
            msg_snap_roles.len(),
            "L1 keys/roles 必须同序等长"
        );
        // 同键重分类（不搬内容）；键已不在账 = 正常逐出，清掉 L1 残影。
        let mut reclassified = 0usize;
        let mut reclass_miss = 0usize;
        for i in 0..msg_snap_keys.len() {
            let Some(key) = msg_snap_keys[i] else {
                continue;
            };
            let role = msg_snap_roles[i];
            if self
                .memory
                .bank
                .reclassify_snap_for_session(session_id, key, role)
            {
                reclassified += 1;
            } else {
                msg_snap_keys[i] = None;
                reclass_miss += 1;
            }
        }
        // 删除不在新布局里的旧持久点（同会话排队中不动上一 turn 的账）。
        let mut evicted = 0usize;
        if snap_reconcile {
            let keep: std::collections::BTreeSet<owl_store::SnapKey> =
                msg_snap_keys.iter().flatten().copied().collect();
            let mut drop_keys: std::collections::BTreeSet<owl_store::SnapKey> =
                std::collections::BTreeSet::new();
            for key in old_keys.iter().flatten().copied() {
                if !keep.contains(&key) {
                    drop_keys.insert(key);
                }
            }
            if let Some((_, key)) = old_tail {
                if !keep.contains(&key) {
                    drop_keys.insert(key);
                }
            }
            let protected = self
                .memory
                .protected_snaps_for_drop(&self.ingress, session_id);
            for key in drop_keys {
                if protected.contains(&key) {
                    // 该键仍被另一个活跃/排队 turn 当恢复点/布局键使用；
                    // 不能在本会话布局重算时顺手逐掉（2026-12-02 SnapKey 现场）。
                    continue;
                }
                if self.memory.state_locate(key).is_none() {
                    continue;
                }
                // **单并发:submit 不提前 drop 旧 Tail**（2026-11-30）。
                // `tail_keep=1` 下新布局会把旧 Tail 挤出集合，但下一轮
                // `reuse_face` 正要复用它；旧 Tail 留给新 Tail 捕获时的
                // “Tail 优先”路径自然取代。
                if self.memory.bank.latest_tail_snap() == Some(key) {
                    continue;
                }
                // **旧布局点必须在这里出账**（2026-12-01 复测回归）：
                // 665207d3 曾把这里改成 `let _ = key; continue;`，理由是
                // “KV 仍可能复用，单独删快照会留下 KV 有/GDN 无”。但
                // `reconcile_idle_session_pairs` 只裁 `> anchor`，不会清
                // 布局外的旧键；结果 `StateStore.session_live` 被这些**不在
                // 新布局里的旧键**长期占满，`admit_snap` 每次新 Tail 捕获
                // 都只能 Replace 当前布局里的 History/Tail，最终把
                // `msg_snap_keys` 逐空（现场 30 个布局点只剩 2 个）。
                //
                // 正确取舍：旧布局点已经不在“尾 N + 均匀 History”的集合里，
                // 其 KV 即使还在也不再是当前布局的复用边界；保留它只会让
                // 新布局的快照被挤掉。这里恢复出账；KV 侧仍按正常缓存策略
                // 回收，不再由“快照出账”隐式决定。
                self.memory
                    .release_snap_for_session(&mut self.device, session_id, key)
                    .map_err(SubmitError::Engine)?;
                evicted += 1;
            }
        }
        if reclassified > 0 || reclass_miss > 0 || evicted > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("snap.reclassify", reclassified as u64, file!(), line!());
                m.counter_add(
                    "snap.reclassify.miss",
                    reclass_miss as u64,
                    file!(),
                    line!(),
                );
                m.counter_add("snap.layout.recomputed", 1, file!(), line!());
                m.counter_add("snap.history.evicted", evicted as u64, file!(), line!());
            });
        }
        let id = self.ingress.alloc_id();
        self.ingress.enqueue(Turn {
            id,
            session_id,
            spec: TurnSpec {
                prompt,
                max_new,
                ignore_eos: opts.ignore_eos,
            },
            reserve_new,
            prompt_ids,
            msg_snaps,
            msg_snap_roles,
            msg_snap_keys,
            evict_snaps,
            img_spans,
            img_pads,
            positions,
            positions_gap,
            deletion,
            opts,
            cached: cached_hit,
            submitted_ms: now_ms(),
        });

        Ok((session_id, id))
    }

    /// **无键请求的会话解析**（内容身份；原始算法 §32；2026-11-16）。
    ///
    /// 活跃/排队会话不参与匹配：它们的账是"未来态"（尾部正在写）。
    /// 匹配下限 = 一页：短于它的公共前缀没有区分度（所有 agent 会话都共享
    /// 同一段系统提示）。
    fn match_idle_session(&self, prompt: &[u32]) -> Option<u64> {
        if !self.boot.cfg.knobs.prefix_cache {
            return None;
        }
        let page = self.device.page1();
        let busy = self.ingress.busy_session_ids();
        let hit = self.memory.bank.match_session_prefix(prompt, page, &busy);
        if hit.is_none() {
            owl_shared::log_debug!(
                "session",
                "内容身份无命中: prompt={} tok / 空闲会话 {} 个（逐条否决见上）",
                prompt.len(),
                self.memory
                    .bank
                    .session_assets()
                    .iter()
                    .filter(|s| !busy.contains(&s.id))
                    .count()
            );
        }
        if let Some((id, matched)) = hit {
            // **前缀命中 ≠ 同一对话**（2026-12-17 定谳：跨客户端串状态）
            //
            // 无键请求按"最长公共前缀"猜会话。两条**不同**对话共享长头
            // （同一个 chat 模板 / 同一段 system 提示 / 同一批工具声明）时，
            // 这里会把本 turn 绑到**别人的会话**上 —— 连带它的 GDN 行、快照、
            // 草稿链（spec draft ring）一起被复用 ⇒ 输出里出现另一个客户端的
            // 文本。现场：pi 会话（system=编码助手）被绑到 gear agent 的会话
            // （system 含 gear 身份），模型于是答"我是 gear-bilibili-daily"。
            //
            // 判据：候选会话的 history 必须是本 prompt 的**逐 token 前缀**
            // （`guard`）。失配 ⇒ 拒绝绑会话（当新会话处理），KV 块级复用仍由
            // store 的内容树按块身份各自决定，不受影响。
            let hist_ok = self
                .memory
                .session_opt(id)
                .map(|s| s.guard(prompt))
                .unwrap_or(false);
            if hist_ok {
                owl_shared::log_debug!(
                    "session",
                    "内容身份命中：session={id:#x} 公共前缀 {matched} tok（无键请求）"
                );
                return Some(id);
            }
            owl_shared::log_warn!(
                "session",
                "内容身份候选 session={id:#x}（公共前缀 {matched} tok）与本 prompt 历史失配 \
                 ⇒ 不绑该会话（防跨客户端串 GDN/草稿链/快照）"
            );
        }
        // **图像内容变化时的身份兜底**（2026-12-01）：GUI agent 每轮换截图，
        // 图像前的文本相同、图像后的文本因占位符相同而“看起来也相同”，
        // 真正的分叉落在图像后的模板/工具文本 ⇒ 严格 token 前缀匹配失败，
        // 每轮新建会话，图片无感删除永远拿不到上一轮 spans。
        //
        // 投影 = 去掉图像项（含 vision_start/end）后的文本骨架。同一对话的
        // 文本骨架在“换图/删最老图”下不变；仍要求完整覆盖较短一方，避免只靠
        // 系统提示撞车。图像 KV 的正确性由块身份里的 `img_tag` 守住。
        let ranges = self.prompt_image_ranges(prompt);
        let projected = strip_ranges(prompt, &ranges);
        if projected.is_empty() {
            return None;
        }
        let hit = self
            .memory
            .bank
            .match_session_prefix_text_only(&projected, page, &busy);
        if let Some((id, matched)) = hit {
            owl_shared::log_info!(
                "session",
                "图像化身份命中：session={id:#x} 文本投影公共前缀 {matched} tok（无键请求）"
            );
        }
        hit.map(|(id, _)| id)
    }

    /// prompt 里每个图像项的完整 token 区间（含可选 vision_start/end）。
    fn prompt_image_ranges(&self, prompt: &[u32]) -> Vec<(usize, usize)> {
        let Some(vlm) = self.device.dev.boot.vlm.as_ref() else {
            return Vec::new();
        };
        let one = |text: &str| -> Option<u32> {
            self.boot
                .tok
                .try_encode(text)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0])
        };
        crate::img_evict::image_text_ranges(
            prompt,
            vlm.cfg().image_token,
            one("<|vision_start|>"),
            one("<|vision_end|>"),
        )
    }
}

/// 去掉若干升序、互不重叠的 token 区间；区间越界/乱序 = 空。
fn strip_ranges(prompt: &[u32], ranges: &[(usize, usize)]) -> Vec<u32> {
    let mut out = Vec::with_capacity(prompt.len());
    let mut cursor = 0usize;
    for &(lo, hi) in ranges {
        if lo < cursor || lo >= hi || hi > prompt.len() {
            return Vec::new();
        }
        out.extend_from_slice(&prompt[cursor..lo]);
        cursor = hi;
    }
    out.extend_from_slice(&prompt[cursor..]);
    out
}
