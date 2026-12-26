//! 采样 / 事件发射半。

use super::*;

impl<D: DeviceClient> crate::engine::Engine<D> {
    /// 采样 + 事件产出(Greedy;E3 设备 argmax,token id 直入)。
    /// eos 命中或预算尽 → Completed;否则 Token(delta = 解码文本增量)。
    pub(crate) async fn sample_and_emit(&mut self, nt: u32) -> Result<TurnEvent> {
        let turn_id = self.ingress.active_turn()?.id;
        let control = self.boot.tok.is_special_token(nt);
        {
            // 崩坏排查打点:首 token / EOS 事实(decode 与 spec 两路汇合)
            let bs = self.boot.seq;
            let first = self
                .ingress
                .active()
                .map(|a| a.out.is_empty())
                .unwrap_or(false);
            if first {
                mfact(bs, "emit.first", nt as u64);
            }
            if self.boot.tok.is_eos(nt) {
                mfact(bs, "emit.eos", nt as u64);
            }
        }
        // ignore_eos(OpenAI 兼容;测速口径):EOS 只记账不终止
        let ignore_eos = self
            .ingress
            .active()
            .map(|a| a.ignore_eos)
            .unwrap_or(false);
        if self.boot.tok.is_eos(nt) && !ignore_eos {
            let t_done = std::time::Instant::now();
            let ev = self.complete(crate::sched::turn::FinishReason::Stop).await?;
            crate::utils::mrec("spec.emit.complete", t_done.elapsed());
            return Ok(ev);
        }
        let (budget_done, repeat_stop) = {
            let act = self.ingress.active_turn_mut()?;
            if act.first_token_ms.is_none() {
                act.first_token_ms = Some(crate::utils::now_ms());
            }
            act.out.push(nt);
            // 生成 token 的位置 = `next_rope_pos`(连续,不产生新洞);leave-gap
            // 下它与 token 下标不同。
            act.positions.push([act.next_rope_pos; 3]);
            act.next_rope_pos = act.next_rope_pos.saturating_add(1);
            // `decoded` 由全量重解差分维护(delta 本步统一从 `emitted` 切片取,
            // 以便 stop 尾缓冲能回吐);返回值丢弃是有意的
            let _appended = decode_delta(&self.boot.tok, &act.out, &mut act.decoded);
            (act.out.len() >= act.max_new, act.repeat_stop)
        };
        // ── stop 串(AGT-06;OpenAI `stop`)──
        // ① 命中:输出截断于停止串起点(prompt 里也不能多一个字节),
        //    本 turn 以 `Stop` 终止;
        // ② 未命中:**尾缓冲上界** —— 发出的文本不得含任一停止串的真前缀
        //    (否则半截停止串已流给客户端,命中时收不回来)。
        // 空 stop 列表 = 零额外开销(`safe_end` 直接返回全长)。
        let (delta, stop_hit) = {
            let act = self.ingress.active_turn_mut()?;
            let hit = if act.stop.is_empty() {
                None
            } else {
                act.stop
                    .iter()
                    .filter_map(|s| act.decoded.find(s.as_str()).map(|p| (p, s.clone())))
                    .min_by_key(|(p, _)| *p)
            };
            let start = floor_boundary(&act.decoded, act.emitted);
            let end = match &hit {
                Some((p, _)) => floor_boundary(&act.decoded, *p).max(start),
                None => safe_end(&act.decoded, &act.stop).max(start),
            };
            let out = act.decoded[start..end].to_string();
            act.emitted = end;
            if let Some((p, _)) = &hit {
                // 终了文本也要截断(Completed.text 不含停止串)
                act.trim_text_to = Some(*p);
            }
            (out, hit)
        };
        if let Some((_, s)) = stop_hit {
            // 事件序 = Token(若有回吐) → Completed(Stop);与预算尽同构
            owl_shared::log_debug!("engine", "turn {turn_id} 命中 stop 串 {:?},输出截断", s);
            let done_ev = self.complete(crate::sched::turn::FinishReason::Stop).await?;
            if delta.is_empty() {
                return Ok(done_ev);
            }
            self.ingress.push_event(done_ev);
            return Ok(TurnEvent::Token {
                turn: turn_id,
                delta,
                control,
            });
        }
        if budget_done || repeat_stop {
            // 末 token 也要作为 Token 事件发出 —— 否则 (a) usage.completion
            // 少 1(服务端按 Token 事件计数),(b) 流式丢末段文本(2026-10-13
            // 修:实测 max_tokens=64 时 usage 报 63)。事件序 = Token →
            // Completed(pending 队列先出,见 running::pump)
            let t_done = std::time::Instant::now();
            let done_ev = self.complete(crate::sched::turn::FinishReason::Length).await?;
            crate::utils::mrec("spec.emit.complete", t_done.elapsed());
            self.ingress.push_event(done_ev);
            return Ok(TurnEvent::Token {
                turn: turn_id,
                delta,
                control,
            });
        }
        Ok(TurnEvent::Token {
            turn: turn_id,
            delta,
            control,
        })
    }
}

impl<D: DeviceClient> crate::engine::RankDev<D> {}
