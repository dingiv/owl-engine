//! Engine 的 请求门面 方法（impl 块）。
//!
//! 状态直接属于 `Engine` 字段，见 `parallel/state.rs`。

use super::*;

impl<D: DeviceClient> Engine<D> {
    /// **tokenize 出口**(G5③:服务面 `POST /tokenize`):纯 CPU,不落 turn、
    /// 不碰池/图。`chat_wrap = true` = 先套家族单轮包装(与裸文本提交同一律,
    /// 见 [`owl_models::tokenizer::Tokenizer::chat_wrap`]);否则纯文本编码。
    /// 编码失败**显式上抛**(不用会吞错误的 `encode` —— 空序列 ≡ “文本是空的”)。
    /// 本档 prefill 块长（测试排版用；与调度器同一份配置）。
    #[cfg(any(test, feature = "e2e"))]
    pub(crate) fn cfg_prefill_chunk(&self) -> usize {
        self.boot.cfg.prefill_chunk
    }

    pub fn tokenize(
        &self,
        text: &str,
        chat_wrap: bool,
    ) -> std::result::Result<TokenizeReply, String> {
        let tokens = if chat_wrap {
            self.boot.tok.try_encode(&self.boot.tok.chat_wrap(text))?
        } else {
            self.boot.tok.try_encode(text)?
        };
        Ok(TokenizeReply {
            tokens,
            max_context_length_tokens: self.boot.cfg.max_context_length_tokens,
        })
    }

    pub fn submit(&mut self, prompt: impl Into<String>, max_new: usize) -> Result<u64> {
        self.submit_session(None, prompt, max_new).map(|(_, t)| t)
    }

    /// 会话化提交(S0):`session = None` 自动开临时会话;`Some(id)` =
    /// 连续会话 —— prompt 语义为**全量重发**(历史 + 新消息,客户端保证
    /// 前缀一致):`tokens` 只做历史守卫/诊断；实际可复用面由 store 内容树
    /// 回答，失配回退全量重算(S1,正确性优先)。
    /// 返回 (session_id, turn_id)。
    pub fn submit_session(
        &mut self,
        session: impl Into<Option<u64>>,
        prompt: impl Into<String>,
        max_new: usize,
    ) -> Result<(u64, u64)> {
        self.submit_session_ex(session, prompt, max_new, false)
    }

    /// 同 [`Self::submit_session`],多一个 `ignore_eos`(OpenAI 兼容扩展;
    /// true = 忽略 EOS 跑满 `max_new` —— 测速口径用)
    pub fn submit_session_ex(
        &mut self,
        session: impl Into<Option<u64>>,
        prompt: impl Into<String>,
        max_new: usize,
        ignore_eos: bool,
    ) -> Result<(u64, u64)> {
        self.submit_session_opts(
            session,
            prompt,
            max_new,
            crate::sched::turn::TurnOpts {
                ignore_eos,
                ..Default::default()
            },
        )
    }

    /// **本轮 prompt 的逐 token 绝对位置账**(单一产地)。
    ///
    /// - 会话已有位置账:删除段 `[a,b)` 的幸存后缀保留旧 position,新尾巴
    ///   从 `max_pos+1` 追加;普通追加同样保留旧前缀;
    /// - 首轮 / 无位置账:从 0 起紧凑重算。
    ///
    /// 返回 `(positions, positions_gap)`;`positions_gap=true` 表示位置已
    /// 离开紧凑坐标,调用方须禁用跨会话内容缓存。
    pub(crate) fn prompt_positions(
        &self,
        session: Option<u64>,
        prompt_ids: &[u32],
        spans: &[crate::vision::ImgSpan],
        deletion: Option<&crate::vision::DeletionPlan>,
    ) -> Result<(Vec<crate::vision::Pos3>, bool)> {
        let Some(vlm) = self.device.dev.boot.vlm.as_ref() else {
            // 纯文本档:位置 = 标量下标(逐字节旧行为)。
            return Ok((
                (0..prompt_ids.len()).map(|i| [i as i32; 3]).collect(),
                false,
            ));
        };
        let image_token = vlm.cfg().image_token;
        let mrope = &vlm.cfg().mrope;
        if let Some(sid) = session {
            let s_positions = self.session_runtime.positions(sid);
            let s_tokens = self.session_runtime.tokens(sid);
            if self.store.session_view(sid).is_ok() {
                if !s_positions.is_empty() && s_positions.len() == s_tokens.len() {
                    // **只有与新 prompt 有传承关系时才沿用旧位置账**：
                    // 纯换分支（公共前缀为 0）若仍从旧 `max_pos+1` 起算，
                    // 会把上一条链的位置洞带进一条毫不相干的新链。删除计划
                    // 例外：它本身就是按旧序列的幸存段构造的，必须沿用旧位。
                    let common = s_tokens
                        .iter()
                        .zip(prompt_ids.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if common == 0 && deletion.is_none() {
                        owl_shared::log_debug!(
                            "img-evict",
                            "位置账:session={sid:#x} 新 prompt 与旧链无公共前缀 ⇒ 紧凑重算（不继承旧洞）"
                        );
                    } else {
                        let (pos, _max, gap) = match deletion {
                            Some(plan) if plan.ranges.len() > 1 => {
                                crate::vision::positions_after_deletes(
                                    &s_tokens,
                                    &s_positions,
                                    prompt_ids,
                                    spans,
                                    plan,
                                    image_token,
                                    mrope,
                                )
                            }
                            Some(plan) => crate::vision::positions_after_splice(
                                &s_tokens,
                                &s_positions,
                                prompt_ids,
                                spans,
                                plan.first(),
                                image_token,
                                mrope,
                            ),
                            None => crate::vision::positions_after_splice(
                                &s_tokens,
                                &s_positions,
                                prompt_ids,
                                spans,
                                None,
                                image_token,
                                mrope,
                            ),
                        }
                        .map_err(ModelError::Msg)?;
                        // 位置洞由本次 splice/deletes 的返回值和 turn 账携带，
                        // 不再在会话上保留额外状态位。
                        owl_shared::log_debug!(
                            "img-evict",
                            "位置账:session={sid:#x} old={} new={} deletion={} gap={} max_pos={}",
                            s_tokens.len(),
                            prompt_ids.len(),
                            deletion.is_some(),
                            gap,
                            self.session_runtime.max_pos(sid)
                        );
                        return Ok((pos, gap));
                    }
                }
            }
        }
        let (pos, _) = crate::vision::compact_positions(prompt_ids, spans, image_token, mrope)
            .map_err(ModelError::Msg)?;
        Ok((pos, false))
    }

    /// **页对齐 pad 词**(单源;`unpad` 按区间剥 ⇒ 内容对客户端不可见)。
    ///
    /// 只要"恰 1 token",顺序 = **模型最不敏感者优先**:`。`(正常标点)→ ` ` → `\n`。
    /// 依据(27B/TP2,keep=99 规整多图历史):`\n` 从第 3 张**标记**图起就让回答开头
    /// 吐 `< >`;换成 ` ` 后阈值推到 ≥7 张(见设计卷 §5duodecies)。与旋转/删除无关。
    pub(crate) fn image_pad_token(&self) -> Option<u32> {
        // 显式配置优先(boot 门已验"恰 1 token");空串 = 自动挑。
        let conf = self.boot.cfg.knobs.image_evict_pad.as_str();
        if !conf.is_empty() {
            return self
                .boot
                .tok
                .try_encode(conf)
                .ok()
                .filter(|v| v.len() == 1)
                .map(|v| v[0]);
        }
        for cand in ["。", " ", "\n"] {
            if let Ok(v) = self.boot.tok.try_encode(cand) {
                if v.len() == 1 {
                    return Some(v[0]);
                }
            }
        }
        None
    }

    /// **页对齐 pad 律 + 删除重建**(前缀无感删除;2026-10-23)。
    ///
    /// 三件事(纯 host、零设备 IO):
    /// 1. 若会话账里有上轮的图像段:把 `tokens` 剥掉 pad 得到"客户端可见序列",
    ///    在**文本坐标**里识别"这一轮正好删了一段已标记图像";
    /// 2. 命中 ⇒ **重建**:`old[..a]`(含旧 pad 块)++ 客户端删点之后的文本
    ///    —— 删点之前逐字节不变是**构造性保证**(纯 diff 做不到,见模块头注);
    /// 3. 对整条序列跑 pad 律(继承旧 pad 区间,幂等)。
    ///
    /// 未开档 ⇒ 只记 spans(网格/诊断用),**一个 pad 都不加**(逐字节旧行为)。
    /// 返回 `(ids, spans, pads, deletion)`;`deletion` 交给调度面做取链/拼接。
    // 结构性豁免(2026-11-02 clippy 清理):类型面 = 派发/表项签名;起别名会藏住"这一串到底是什么"
    #[allow(clippy::type_complexity)]
    /// 单 token 是否为**可见空白**（特殊 token 解码为空 ⇒ false）。
    ///
    /// 只给删除边界复原用：`decode(&[t])` 为空串的 token 可能是任何特殊标记
    /// （`<|im_end|>` 等），绝不能当成“可省略的空白”。
    fn token_is_visible_whitespace(&self, t: u32) -> bool {
        let s = self.boot.tok.decode(&[t]);
        !s.is_empty() && s.trim().is_empty()
    }

    /// **视频占位律**：`<|video_pad|>` 游程长度 = 视频网格展开数（逐段按内容序）。
    ///
    /// 与 [`Self::image_pad_law`] 的分工：图像那条还要处理可删 pad（页对齐/删除
    /// 识别）；视频段目前**不支持删除**，所以这里只有一个职责 —— **对齐校验**。
    /// 口径与 `rope_index` 的消费面逐数一致：`grid_t·(gh/merge)·(gw/merge)`。
    pub(super) fn video_pad_law(
        &self,
        ids: &[u32],
        videos: &[crate::sched::turn::TurnVideo],
    ) -> Result<()> {
        let Some(vlm) = self.device.dev.boot.vlm.as_ref() else {
            return if videos.is_empty() {
                Ok(())
            } else {
                Err(ModelError::Msg(
                    "video_pad_law: 请求带视频但本 rank 无视觉档(提交门应已拒)".into(),
                ))
            };
        };
        let Some(vtok) = vlm.cfg().video_token else {
            return if videos.is_empty() {
                Ok(())
            } else {
                Err(ModelError::Msg(
                    "video_pad_law: 本检查点没有 `<|video_pad|>` 词表项".into(),
                ))
            };
        };
        let merge = vlm.cfg().vision.merge;
        let mut runs: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < ids.len() {
            if ids[i] != vtok {
                i += 1;
                continue;
            }
            let st = i;
            while i < ids.len() && ids[i] == vtok {
                i += 1;
            }
            runs.push(i - st);
        }
        if runs.len() != videos.len() {
            return Err(ModelError::Msg(format!(
                "视频占位律:prompt 里 <|video_pad|> 游程 {} ≠ 视频 {} 段",
                runs.len(),
                videos.len()
            )));
        }
        for (k, (run, v)) in runs.iter().zip(videos).enumerate() {
            let (gt, gh, gw) = v.video.grid;
            if merge == 0 || !gh.is_multiple_of(merge) || !gw.is_multiple_of(merge) {
                return Err(ModelError::Msg(format!(
                    "视频占位律:第 {k} 段网格 {gt}/{gh}/{gw} 不是 merge={merge} 的整数倍"
                )));
            }
            let want = gt * (gh / merge) * (gw / merge);
            if *run != want {
                return Err(ModelError::Msg(format!(
                    "视频占位律:第 {k} 段 <|video_pad|> 展开 {run} ≠ 网格要求 {want}(grid {gt}/{gh}/{gw})"
                )));
            }
        }
        Ok(())
    }

    // 结构性豁免：返回 ids/spans/pads/deletion 四列账，拆结构体只会多一层装箱。
    #[allow(clippy::type_complexity)]
    pub(super) fn image_pad_law(
        &self,
        session: Option<u64>,
        ids: Vec<u32>,
        images: &[crate::sched::turn::TurnImage],
    ) -> Result<(
        Vec<u32>,
        Vec<crate::vision::ImgSpan>,
        Vec<(usize, usize)>,
        Option<crate::vision::DeletionPlan>,
    )> {
        // 本轮**一张图都没有**也要往下走:删掉历史里**最后一张**图时,新 prompt
        // 就是纯文本 —— 吸收路径仍必须能识别(否则"删最后一张"永远重算)。
        let Some(vlm) = self.device.dev.boot.vlm.as_ref() else {
            return if images.is_empty() {
                Ok((ids, Vec::new(), Vec::new(), None))
            } else {
                Err(ModelError::Msg(
                    "image_pad_law: 请求带图但本 rank 无视觉档(提交门应已拒)".into(),
                ))
            };
        };
        let image_token = vlm.cfg().image_token;
        let grids: Vec<owl_models::layers::vision::GridThw> =
            images.iter().map(|i| i.image.grid).collect();
        let marks: Vec<bool> = images.iter().map(|i| i.evict).collect();
        if images.is_empty() && !self.boot.cfg.knobs.image_evict {
            return Ok((ids, Vec::new(), Vec::new(), None));
        }
        // 图像内容指纹只算一次：删除识别用它消歧相邻同 token 图像，
        // ②/③ 再把它盖到 spans 上（旧实现到 ③ 才逐图重算）。
        let new_tags: Vec<u64> = images
            .iter()
            .map(|i| crate::vision::VlmImageKey::of(&i.image).content_tag())
            .collect();
        let page = if self.boot.cfg.knobs.image_evict {
            self.device.page()
        } else {
            0
        };
        let one = |text: &str| -> Option<u32> {
            match self.boot.tok.try_encode(text) {
                Ok(v) if v.len() == 1 => Some(v[0]),
                _ => None,
            }
        };
        let (vs, ve, pad) = if page == 0 {
            (None, None, 0u32)
        } else {
            // **pad 词** = [`Self::image_pad_token`] 单源(恰 1 token、模型最不敏感者)。
            let pad = self.image_pad_token().ok_or_else(|| {
                ModelError::Msg(
                    "image_pad_law: 找不到\"恰 1 token\"的 pad 词(页对齐 pad 律要求)".into(),
                )
            })?;
            (one("<|vision_start|>"), one("<|vision_end|>"), pad)
        };

        // ── ① 删除识别 + 重建(只在"档位开 + 会话账里有上轮图像段") ──
        let mut deletion: Option<crate::vision::DeletionPlan> = None;
        let mut input = ids;
        let mut inherited: Vec<(usize, usize)> = Vec::new();
        if page > 0 {
            if let Some(sid) = session {
                if let Ok(view) = self.store.session_view(sid) {
                    let (s_tokens, s_img_spans, s_pads) = (
                        self.session_runtime.tokens(sid),
                        view.img_spans,
                        view.pads,
                    );
                    if !s_tokens.is_empty() && !s_img_spans.is_empty() {
                        let old_text =
                            crate::vision::unpad(&s_tokens, &s_pads).map_err(ModelError::Msg)?;
                        // **模板 trim 边界复原**（2026-11-15）：Qwen 快照模板对
                        // user content 做 `|trim`，删图后“图片前最后一段文本”的
                        // `\n` 会被剪掉（服务端补的边界 token 只在内部 part 幸存）。
                        // 若 raw 与旧文本的唯一差异是**删点前的尾部空白**，把旧
                        // 前缀的空白插回 raw —— 后续识别/重建/位置账全部走原路径。
                        let restored = crate::vision::restore_trimmed_prefix(
                            &old_text,
                            &mut input,
                            &s_img_spans,
                            |t| self.token_is_visible_whitespace(t),
                        );
                        if let Some(k) = restored {
                            owl_shared::log_debug!(
                                "img-evict",
                                "模板 trim 边界复原:session={sid:#x} 补回 {k} 个空白 token(old={} raw={})",
                                old_text.len(),
                                input.len()
                            );
                        }
                        // 旧账 tag=0（升级前拍的 spans）没有内容指纹，退回
                        // 只能整游程识别的旧口；新账一律走带指纹的精确口。
                        let tags_ready = s_img_spans.iter().all(|sp| sp.img_tag != 0);
                        let mut detect = if tags_ready {
                            crate::vision::detect_text_delete_tagged(
                                &old_text,
                                &input,
                                &s_img_spans,
                                &new_tags,
                            )
                        } else {
                            crate::vision::detect_text_delete(&old_text, &input, &s_img_spans)
                        };
                        // **删点前少一个空白**（模板 |trim 在“删图后消息仍有图”
                        // 的轮次会吃掉图前换行）：只从旧前缀回填空白，直到删除
                        // 识别真正命中；不做非空白猜测。
                        if detect.is_none() {
                            let n = old_text.len().min(input.len());
                            let c = old_text
                                .iter()
                                .zip(input.iter())
                                .take_while(|(a, b)| a == b)
                                .count();
                            if c > 0 && c < n {
                                for k in 1..=8usize {
                                    if c + k > old_text.len()
                                        || !old_text[c..c + k]
                                            .iter()
                                            .all(|&t| self.token_is_visible_whitespace(t))
                                    {
                                        break;
                                    }
                                    let mut cand = Vec::with_capacity(input.len() + k);
                                    cand.extend_from_slice(&input[..c]);
                                    cand.extend_from_slice(&old_text[c..c + k]);
                                    cand.extend_from_slice(&input[c..]);
                                    let hit = if tags_ready {
                                        crate::vision::detect_text_delete_tagged(
                                            &old_text,
                                            &cand,
                                            &s_img_spans,
                                            &new_tags,
                                        )
                                    } else {
                                        crate::vision::detect_text_delete(
                                            &old_text,
                                            &cand,
                                            &s_img_spans,
                                        )
                                    };
                                    if let Some(hit) = hit {
                                        input = cand;
                                        detect = Some(hit);
                                        owl_shared::log_info!(
                                            "img-evict",
                                            "删点前空白回填:session={sid:#x} 补 {k} tok(old={} raw={})",
                                            old_text.len(),
                                            input.len()
                                        );
                                        break;
                                    }
                                }
                            }
                        }
                        // 单段没命中且旧图全部被换掉时，再试“多段全删”：
                        // 旧图可能分散在多个 tool result，新图追加在尾部。
                        let multi = if detect.is_none() {
                            let tagged = if tags_ready {
                                crate::vision::detect_all_images_deleted_tagged(
                                    &old_text,
                                    &input,
                                    &s_img_spans,
                                    &new_tags,
                                )
                                .or_else(|| {
                                    // GUI agent 的 3 图滑窗：删 1/删 2 时旧图是
                                    // 新图的**后缀**；多段全删仍走上一条。
                                    crate::vision::detect_sliding_images_deleted_tagged(
                                        &old_text,
                                        &input,
                                        &s_img_spans,
                                        &new_tags,
                                    )
                                })
                            } else {
                                None
                            };
                            // 旧账 `img_tag=0`（升级前/指纹未就绪）时，带 tag
                            // 的滑窗识别会直接跳过；用幸存文本对齐兜底，否则
                            // 真实 GUI agent 的“删最老一张 + 尾部加新图”会
                            // 退化成新会话/全量 tail 重算。
                            tagged.or_else(|| {
                                crate::vision::detect_sliding_images_deleted(
                                    &old_text,
                                    &input,
                                    &s_img_spans,
                                )
                            })
                        } else {
                            None
                        };
                        owl_shared::log_debug!(
                            "img-evict",
                            "detect: session={sid:#x} old={} raw={} spans={:?} ⇒ {}",
                            old_text.len(),
                            input.len(),
                            s_img_spans
                                .iter()
                                .map(|x| (x.start, x.end, x.text_start, x.text_end, x.evict))
                                .collect::<Vec<_>>(),
                            detect
                                .map(|h| format!(
                                    "hit text=[{},{})=padded[{},{})",
                                    h.text_a, h.text_b, h.a, h.b
                                ))
                                .unwrap_or_else(|| "none".to_string())
                        );
                        if detect.is_none() && multi.is_none() {
                            let n = old_text.len().min(input.len());
                            let first_diff = (0..n).find(|&i| old_text[i] != input[i]);
                            if let Some(i) = first_diff {
                                let lo = i.saturating_sub(24);
                                let hi = (i + 40).min(n);
                                // 删点边界诊断：逐 token id + 单 token 文本。BPE 在
                                // “文本→图片/结束标记”处的合并差异只有这里看得见。
                                let w = i.saturating_sub(3)..(i + 4).min(n);
                                owl_shared::log_debug!(
                                    "img-evict",
                                    "first_diff={i} old_win={:?} raw_win={:?}",
                                    self.boot.tok.decode(&old_text[lo..hi]),
                                    self.boot.tok.decode(&input[lo..hi])
                                );
                                owl_shared::log_debug!(
                                    "img-evict",
                                    "first_diff={i} old_ids={:?} raw_ids={:?} old_tok={:?} raw_tok={:?}",
                                    &old_text[w.clone()],
                                    &input[w.clone()],
                                    old_text[w.clone()]
                                        .iter()
                                        .map(|t| self.boot.tok.decode(&[*t]))
                                        .collect::<Vec<_>>(),
                                    input[w].iter()
                                        .map(|t| self.boot.tok.decode(&[*t]))
                                        .collect::<Vec<_>>()
                                );
                            }
                            for sp in s_img_spans.iter().filter(|x| x.evict) {
                                let ta = sp.text_start;
                                let tb = sp.text_end;
                                let pre = ta <= old_text.len()
                                    && ta <= input.len()
                                    && old_text[..ta] == input[..ta];
                                let k = if tb <= old_text.len() && ta <= input.len() {
                                    old_text[tb..]
                                        .iter()
                                        .zip(&input[ta..])
                                        .take_while(|(x, y)| x == y)
                                        .count()
                                } else {
                                    0
                                };
                                let old_after: Vec<u32> = old_text
                                    .get(tb..tb.saturating_add(12))
                                    .unwrap_or(&[])
                                    .to_vec();
                                let raw_after: Vec<u32> =
                                    input.get(ta..ta.saturating_add(12)).unwrap_or(&[]).to_vec();
                                owl_shared::log_debug!(
                                    "img-evict",
                                    "detect miss: span text=[{ta},{tb}) padded=[{},{}) pre={pre} k={k} old_after={:?} raw_after={:?}",
                                    sp.start,
                                    sp.end,
                                    self.boot.tok.decode(&old_after),
                                    self.boot.tok.decode(&raw_after)
                                );
                            }
                        }
                        if detect.is_none() && multi.is_none() {
                            // **沿用上一轮 padded 前缀**(2026-10-26)。
                            //
                            // leave-gap 删除后,删除段前面的 `pad_before` 块
                            // 仍在前缀里、并且已经进了 KV;但对应图像已经不在。
                            // 下一轮若从裸文本重算 pad,这个"孤儿 pad 块"不会
                            // 被重新插入 ⇒ 前缀在删点前的 pad 块处分叉,缓存
                            // 退到删点之前(实测 turn36→37)。
                            //
                            // 客户端追加/只改尾部时,`old_text` 与 `input` 有
                            // 长公共前缀。把这段公共前缀映射成 padded 切点
                            // (吞掉切点后的 pad),再接客户端新尾部 ⇒ 历史 pad
                            // 全部保留,新尾部照常走 pad 律。
                            //
                            // 切点落在图像内部 / 客户端缩短历史 = 不做(交回
                            // 裸文本重算),避免把半个图像拼进来。
                            let common = old_text
                                .iter()
                                .zip(&input)
                                .take_while(|(a, b)| a == b)
                                .count();
                            let cuts_image = s_img_spans
                                .iter()
                                .any(|sp| sp.text_start < common && common < sp.text_end);
                            if common > 0 && input.len() > common && !cuts_image {
                                let p = crate::vision::padded_prefix_for_raw(
                                    &s_tokens, &s_pads, common,
                                )
                                .map_err(ModelError::Msg)?;
                                let mut merged = s_tokens[..p].to_vec();
                                merged.extend_from_slice(&input[common..]);
                                // 拼接后图像游程数必须与当前请求的 marks 对齐;
                                // 不齐 = 切点切进了图像/账不平 ⇒ 放弃复用,走裸文本重算,
                                // 不许把半个图拼进来后让下游 silent 错位。
                                let mut runs = 0usize;
                                let mut prev = false;
                                for &t in &merged {
                                    let cur = t == image_token;
                                    if cur && !prev {
                                        runs += 1;
                                    }
                                    prev = cur;
                                }
                                if runs == marks.len() {
                                    input = merged;
                                    inherited =
                                        s_pads.iter().copied().filter(|(_, hi)| *hi <= p).collect();
                                    owl_shared::log_debug!(
                                        "img-evict",
                                        "沿用 padded 前缀:session={sid:#x} common={common} padded_cut={p} old={} new={} pads={}",
                                        s_tokens.len(),
                                        input.len(),
                                        inherited.len()
                                    );
                                }
                            }
                        }
                        if let Some(hit) = detect {
                            let imgs = s_img_spans.len();
                            let marked = s_img_spans.iter().filter(|x| x.evict).count();
                            owl_shared::log_info!(
                                "img-evict",
                                "删除识别: session={sid:#x} old={} raw={} images={imgs}(marked={marked}) \
                                 ⇒ 删 text=[{},{}), padded=[{},{}), {} tok/{} 页",
                                old_text.len(),
                                input.len(),
                                hit.text_a,
                                hit.text_b,
                                hit.a,
                                hit.b,
                                hit.b - hit.a,
                                (hit.b - hit.a).checked_div(page).unwrap_or(0)
                            );
                            let rebuilt =
                                crate::vision::rebuild_after_delete(&s_tokens, &input, &hit)
                                    .map_err(ModelError::Msg)?;
                            // 只继承**删点之前**的 pad 块(删点之后由本轮的 pad 律重算)
                            inherited = s_pads
                                .iter()
                                .copied()
                                .filter(|(_, hi)| *hi <= hit.a)
                                .collect();
                            if hit.a % page != 0 {
                                owl_shared::log_warn!(
                                    "img-evict",
                                    "识别命中但删点 {} 不落页边界(页 {})⇒ 不吸收",
                                    hit.a,
                                    page
                                );
                            } else {
                                input = rebuilt;
                                deletion =
                                    Some(crate::vision::DeletionPlan { ranges: vec![hit] });
                            }
                        } else if let Some(plan) = multi {
                            let marked = s_img_spans.iter().filter(|x| x.evict).count();
                            let all_page_aligned = plan
                                .ranges
                                .iter()
                                .all(|r| r.a % page == 0 && r.b % page == 0);
                            if !all_page_aligned {
                                owl_shared::log_warn!(
                                    "img-evict",
                                    "多段删除识别命中但存在非页边界区间 ⇒ 不吸收"
                                );
                            } else {
                                // 多段删除必须保留旧 **padded** 幸存序列（含删点
                                // 前/段间的 orphan pad）；客户端 raw 是 unpadded，
                                // 只接到幸存文本的共同前缀之后。否则 pad 块会在
                                // 删点处与客户端 raw 分叉，整段缓存只能到图片前。
                                let mut survivors = Vec::with_capacity(s_tokens.len());
                                let mut cursor = 0usize;
                                for r in &plan.ranges {
                                    survivors.extend_from_slice(&s_tokens[cursor..r.a]);
                                    cursor = r.b;
                                }
                                survivors.extend_from_slice(&s_tokens[cursor..]);
                                // 旧 pad 里落在删除区间内的丢掉；区间外的 orphan pad
                                // 按删页数左移，继续作为 inherited 搬进新序列。
                                let mut surv_pads = Vec::new();
                                for (lo, hi) in s_pads {
                                    let mut shift = 0usize;
                                    let mut inside = false;
                                    for r in &plan.ranges {
                                        if *lo < r.b && *hi > r.a {
                                            inside = true;
                                            break;
                                        }
                                        if r.b <= *lo {
                                            shift += r.b - r.a;
                                        }
                                    }
                                    if !inside {
                                        surv_pads.push((lo - shift, hi - shift));
                                    }
                                }
                                let mut surv_text = Vec::with_capacity(old_text.len());
                                let mut tcur = 0usize;
                                for r in &plan.ranges {
                                    surv_text.extend_from_slice(&old_text[tcur..r.text_a]);
                                    tcur = r.text_b;
                                }
                                surv_text.extend_from_slice(&old_text[tcur..]);
                                let common = surv_text
                                    .iter()
                                    .zip(&input)
                                    .take_while(|(a, b)| a == b)
                                    .count();
                                if common > 0 {
                                    let cut = crate::vision::padded_prefix_for_raw(
                                        &survivors, &surv_pads, common,
                                    )
                                    .map_err(ModelError::Msg)?;
                                    let mut merged = survivors[..cut].to_vec();
                                    merged.extend_from_slice(&input[common..]);
                                    input = merged;
                                    inherited = surv_pads
                                        .into_iter()
                                        .filter(|(_, hi)| *hi <= cut)
                                        .collect();
                                    let n_ranges = plan.ranges.len();
                                    let n_deleted = plan
                                        .ranges
                                        .iter()
                                        .map(|r| r.text_b - r.text_a)
                                        .sum::<usize>();
                                    deletion = Some(plan);
                                    owl_shared::log_info!(
                                        "img-evict",
                                        "多段删除识别: session={sid:#x} old={} raw={} images={}(marked={}) ⇒ 删 {} 段 / {} tok；保留旧 padded 前缀 {} tok + 新尾巴",
                                        old_text.len(),
                                        input.len(),
                                        s_img_spans.len(),
                                        marked,
                                        n_ranges,
                                        n_deleted,
                                        cut
                                    );
                                } else {
                                    owl_shared::log_warn!(
                                        "img-evict",
                                        "多段删除识别命中但幸存文本无公共前缀 ⇒ 不吸收"
                                    );
                                }
                            }
                        }
                    } else {
                        owl_shared::log_debug!(
                            "img-evict",
                            "detect skipped: session={sid:#x} tokens={} spans={}",
                            s_tokens.len(),
                            s_img_spans.len()
                        );
                    }
                } else {
                    owl_shared::log_debug!("img-evict", "detect skipped: session={sid:#x} 不在表");
                }
            } else {
                owl_shared::log_debug!("img-evict", "detect skipped: 无 session(新建会话)");
            }
        }

        // ── ② pad 律(幂等;继承旧 pad 区间) ──
        let seq = crate::vision::pad_image_spans(
            &input,
            &marks,
            &grids,
            image_token,
            vs,
            ve,
            page,
            pad,
            &inherited,
        )
        .map_err(ModelError::Msg)?;
        // ── ③ **图像内容指纹盖章**(2026-11-03 定谳的陈旧图像 KV):
        // token 流里图像只是字面相同的占位符 ⇒ 块身份必须另带图像内容指纹,
        // 否则"同文本 + 换截图"会整条命中上一条请求的 KV(模型对着旧图答)。
        // 指纹 = 预处理后 pixel_values 的逐位哈希(`VlmImageKey`),与塔输出
        // 缓存同源 ⇒ 同图同值、异图必异。
        let mut spans = seq.spans;
        if spans.len() != images.len() {
            return Err(ModelError::Msg(format!(
                "图像指纹盖章:段 {} ≠ 图 {}(账不平;宁可拒也不错位)",
                spans.len(),
                images.len()
            )));
        }
        for (sp, tag) in spans.iter_mut().zip(&new_tags) {
            sp.img_tag = *tag;
        }
        Ok((seq.ids, spans, seq.pads, deletion))
    }
}
