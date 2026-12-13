//! 单轮 spec 执行（准备 + execute_spec_round）。
//!
//! 方法挂在 `Engine`；私有辅助仍在父模块 `exec::spec`。

use super::*;
use crate::draft::{Drafter, RoundSpec};

// ⚠️ M4 起，"A3 短族"的开关不在本文件：判据与铺面全在族内
// （`draft/qwen4_mtp/mod.rs::PROPOSE_SHORT` + `draft/qwen4_mtp/propose.rs`），
// 运行期旋钮 = `spec.lookup_skip_propose`。旧常量（已删）留在这里会变成
// 第二个“看起来是开关、实际无人读”的口子（2026-12-14 评审）。

impl<D: DeviceClient> crate::running::Engine<D> {
    /// spec 轮准备半：快照、草稿、verify 块与采样账；不做 target verify。
    pub(in crate::exec) async fn prepare_spec_round(
        &mut self,
        token: u32,
        pos: usize,
        gdn_slot: usize,
        grew: bool,
        depth: usize,
    ) -> Result<SpecPrepared> {
        // **长窗口**（2026-12-14 并入）：后缀够长时本轮 verify 走顶档
        // （`spec.depth_max`；中间档不捕）。提案在 acquire_drafts 复用。
        let (depth, _win_prop) = self.plan_round_window(depth)?;
        // 容量面按**峰值**判：块表轮首按 `depth_peak` 预留 ⇒ 允许 depth 高于标称档。
        let peak = self.device.spec_rt().depth_peak();
        if depth == 0 || depth > peak {
            return Err(ModelError::Msg(format!(
                "spec round depth={depth} 越界（peak={peak}）"
            )));
        }
        let sid = self.ingress.active_turn()?.session_id;
        let draft_pos = self.ingress.active_turn()?.draft_text_pos();
        if grew {
            let ts_bt = std::time::Instant::now();
            self.write_bt(sid).await?;
            mrec("spec.bt", ts_bt.elapsed());
        }
        let prof = self.boot.probes.step_profile;
        let t0 = prof.then(std::time::Instant::now);
        let t_round = std::time::Instant::now();

        // **VLM m-RoPE delta**(V5):图像提示经塔后,文本主干的 rope 位置
        // 相对真实 token 位置有常量偏移;verify 行必须与 decode 同式
        // (`pos_rope = pos + delta`),但 KV slots/lens 仍用真实位置。
        let (vlm_delta, rope_delta) = {
            let act = self.ingress.active_turn()?;
            let vlm_delta = act.vlm.as_ref().map(|v| v.ins.delta).unwrap_or(0);
            // **leave-gap**:verify/replay 的 rope 位置用绝对位置账;
            // block[0] = 上一枚已发射 token ⇒ 其位置 = next_rope_pos − 1。
            // draft 仍沿用草稿池的既有 delta（其正确性只影响 AL，不影响
            // target greedy 恒等）。
            let rope_delta = i64::from(act.next_rope_pos.saturating_sub(1)) - pos as i64;
            (vlm_delta, rope_delta)
        };
        owl_shared::log_debug!(
            "spec-round",
            "轮开始 token={token} pos={pos} depth={depth} vlm_delta={vlm_delta} rope_delta={rope_delta}"
        );

        // ① 快照(轮首;恢复后仍有效 → 只在失效时拍)
        //
        // **verify-split**（2026-11-27）：verify 图已改「读主池、写 spec 状态
        // 缓冲」⇒ 主池在 verify 后仍是 state@pos，fold 原地重放即可 ⇒
        // **不再需要轮首 capture**（省 19MiB/槽 D2D + 其宿主 enqueue）。
        let t_snap = if self.spec_verify_split(depth) {
            std::time::Duration::ZERO
        } else {
            self.ensure_spec_snap(gdn_slot).await?
        };

        // ② 草稿到位(host 账;轮末 propose 图/eager dtoh 产出。首轮 =
        // prefill seed propose(eager);Dumb = anchor 重复)
        let (drafts, t_drafts) = self.acquire_drafts(token, pos, draft_pos, depth).await?;
        // proposal q 与草稿同轮产出；lookup 改写后 reconcile 成 one-hot。
        let mut proposal_q = self.ingress.tspec()?.spec_q_host.take();
        if let Some(q) = proposal_q.as_mut() {
            let _ = q.reconcile(&drafts);
            mcnt("spec.q.round", 1);
        } else {
            mcnt("spec.q.none", 1);
        }
        // **预算只裁提交面，不裁 verify 图的 target 形状**（2026-10-25 P0 修）：
        // proposal 与 verify 图恒为 W=K+1 行；预算不足时只接受/提交前 P+1 行。
        // 旧实现把 `live+1` 传给 `verify_round`，同时改掉 FI plan/GDN 行数，
        // 但 CUDA graph 是按 K+1 行捕获的 ⇒ T<K+1 的尾批复用满宽图，
        // FI 尾部 CTA 等待永不到来的信号（GPU 100% 自旋）。
        // 这里只算 `live` 作为提交上限；verify 仍跑满 `block.len()`，
        // 未接受的行由既有 fold/回滚路径丢弃。
        let live = {
            let act = self.ingress.active_turn()?;
            let rem = act.max_new.saturating_sub(act.out.len());
            live_depth_for_budget(depth, rem)
        };
        if live < depth {
            mcnt("spec.tail.cap", 1);
        }

        // ③ verify 块 [anchor, d1..dk] @ pos..pos+depth:图态(一次 replay
        // + fold 记录)或 eager fallback(旧 verify_forward)。fold 记录
        // = 每层 6 件(conv q|k|v 打包行 + 递推五件)。
        //
        // **块深度 = 图深度（唯一真源）**：verify 图按 `depth+1` 行捕获，块必须
        // 恰好 `depth+1` 行（否则 `verify.rs` 的响亮拒会触发）。草稿面任何来源
        //（stored / 短族 / suffix / 预算尾）都归一到这里：短了用末位补、长了截。
        // 这是 A3 短族（只产 1 枚真草稿）的安全网 —— 它铺面由调用点负责，
        // 但万一漏掉（新来源接入），这里仍然不许把错形状送给图。
        let mut drafts = drafts;
        // **草稿 id 必须落在词表域内**（2026-12-14 定谳）：verify 图会把块里
        // 每行都送进 embedding 前向，任何越界 id（历史现场：链步跳过时补的
        // `u32::MAX` 哨兵）都会让 `embed` 越界读 ⇒ 首请求 `ILLEGAL_ADDRESS`。
        // 这里统一去毒：非法位用末位合法草稿（缺则 anchor）重填，并响亮计数。
        {
            let vocab = self.device.spec_dev().boot.model.logits_vocab();
            let fill = drafts
                .iter()
                .copied()
                .filter(|&t| (t as usize) < vocab)
                .last()
                .unwrap_or(token);
            let mut bad = false;
            for d in drafts.iter_mut() {
                if *d as usize >= vocab {
                    *d = fill;
                    bad = true;
                }
            }
            if bad {
                mcnt("spec.draft.invalid", 1);
            }
        }
        if drafts.len() != depth {
            mcnt("spec.draft.len_fix", 1);
            let fill = drafts.last().copied().unwrap_or(token);
            drafts.resize(depth, fill);
            drafts.truncate(depth);
        }
        // **q 必须与最终 drafts 同源（2026-12-17 定谳的 bug）**：
        // 上面两处归一（越界 id 重填 / 长度补齐·截断）发生在 `reconcile` **之后**，
        // 草稿被改而 proposal_q 没跟着改 ⇒ 稀疏接受路径 `q_of` 读到 0 ⇒
        // `spec rejection(稀疏): 第 i 步 draft=… 的 q=0 非正/非有限`，请求被弃置。
        // 现场复现：采样档 + lookup 接管（重复 YAML / tool_call 模板）时必中。
        // 这里按**最终**草稿再 reconcile 一次（幂等：只覆盖有差异的步，退化成 one-hot）。
        if let Some(q) = proposal_q.as_mut() {
            let hit = q.reconcile(&drafts);
            if hit > 0 {
                mcnt("spec.q.renorm", hit as u64);
            }
            // **q 支撑自愈**（2026-12-20 定谳的第二个同源缺口）：`reconcile` 只能
            // 覆盖"草稿变了"的步；**草稿没变但 q 表里没有它**（或该步 one-hot 指向
            // 别的 token）它看不见 ⇒ 稀疏拒绝采样第一步就撞 `q=0`，整 turn 被弃置
            // （现场：27B/TP2/词表切分 + DFlash2 d6 + 采样档，判题 prompt 必中）。
            //
            // 处置按**本仓已确立的语义**：该步草稿不是选择器分布产出的
            // （lookup / 长度补齐 / 越界重填 / 陈旧 q）⇒ q 退化为该 token 的
            // one-hot（与 `force_one_hot` 的注释逐字同律：确定性改写没有"质量"）。
            // 这样 q 仍是**合法提议分布**且支撑 = 实际草稿 ⇒ 拒绝采样精确性不变；
            // 同时不再有"账对不上就整轮弃置"的悬崖。
            if q.depth() != drafts.len() {
                // 步数都对不上 ⇒ 这份 q 不是本轮的（陈旧/别的档），直接丢
                mcnt("spec.q.drop_stale", 1);
                owl_shared::log_warn!(
                    "spec",
                    "proposal_q 步数 {} ≠ 本轮草稿 {} ⇒ 丢弃（本轮走无 q 路径;精确性不变）",
                    q.depth(),
                    drafts.len()
                );
                proposal_q = None;
            } else if let Some((bad, q_depth, sup)) = q.first_unsupported() {
                let mut repaired = 0usize;
                for (i, &d) in drafts.iter().enumerate() {
                    if q.q_of(i, d) <= 0.0 {
                        q.force_one_hot(i, d);
                        repaired += 1;
                        if repaired == 1 {
                            // 首次点名（含全部事实），后续只计数
                            owl_shared::log_warn!(
                                "spec",
                                "proposal_q 与草稿不同源:第 {bad} 步 q=0（q步数={q_depth} 本轮{}步 该步支撑={sup}）\
                                 ⇒ 该步退化为 one-hot（确定性改写语义）；本轮共修 {repaired} 步",
                                drafts.len()
                            );
                        }
                    }
                }
                mcnt("spec.q.onehot_repair", repaired as u64);
            }
        }
        let block: Vec<u32> = std::iter::once(token)
            .chain(drafts.iter().copied())
            .collect();
        // verify 行数 = anchor + 草稿(depth+1;与图的 depth1 桶同宽)
        let rows_n = block.len();
        // A11:采样接受开关 + 采样参数 + 惩罚历史(必须在借 verify_graph 前取好)
        let (sampler_on, sampler_cfg) = {
            let act = self.ingress.active_turn()?;
            (act.sampler_on, act.sampler)
        };
        // **候选采样门**(2026-10-26;2026-10-31 扩到单卡):采样档 + **槽在场**
        // + topk 有界。判据 = 图事实（verify 图是否声明 `cand`）—— greedy flavor
        // 下请求级 temp>0 也会 `sampler_on`，但那时图里没 cand 槽、也没有
        // `rep_hist`，用"采样开关"推就会在步进期抛
        // `图无 cand 槽/未声明输入槽 rep_hist`（2026-10-31 实测踩过）。
        // 槽不在 ⇒ 回退整行 logits（旧行为，正确性不变）。
        let use_cand = sampler_on
            && sampler_cfg.topk > 0
            && sampler_cfg.topk <= 32
            && self
                .device
                .spec_dev()
                .graphs
                .verify_slot(depth, 0)
                .is_some_and(|g| g.has_output("cand"));
        let hist: Vec<u32> = {
            let act = self.ingress.active_turn()?;
            let tail = act.prompt_ids.len().saturating_sub(SPEC_HIST_KEEP);
            act.prompt_ids[tail..]
                .iter()
                .chain(act.out.iter())
                .copied()
                .collect()
        };
        // 设备端惩罚集（与单 turn `verify_dev` 写 `rep_hist` 的口径**同一函数**）。
        let rep_hist = if sampler_on && sampler_cfg.rep_penalty > 1.0 {
            let act = self.ingress.active_turn()?;
            crate::sampler::penalty_history(&act.prompt_ids, &act.out)
        } else {
            Vec::new()
        };
        let seed_base = {
            let act = self.ingress.active_turn()?;
            act.seed
                .unwrap_or_else(|| act.id.wrapping_mul(0x9E3779B97F4A7C15))
        };
        // XQA 页表:在借 self.device.dev.graphs.verify 之前算好(自 sessions 取真块链)
        let xqa_pt_v = self.xqa_pt_of(sid);

        Ok(SpecPrepared {
            token,
            pos,
            draft_pos,
            depth,
            gdn_slot,
            sid,
            vlm_delta,
            rope_delta,
            t0,
            t_round,
            t_snap,
            t_drafts,
            drafts,
            proposal_q,
            live,
            block,
            rows_n,
            sampler_on,
            sampler_cfg,
            use_cand,
            hist,
            rep_hist,
            seed_base,
            xqa_pt_v,
            verify: None,
            batch: false,
            turn_idx: None,
            batch_w: None,
        })
    }

    /// 投机轮执行(E5-M2b;施工方案 §9.2):快照 → 草稿到位 → verify
    /// (depth+1 行 prefill 通道,返回 ids + hidden 块)→ greedy 接受 →
    /// (restore+重放)→ **extend+propose(同迭代,零跨轮 hidden 持久)**
    /// → 提交发射。发射 m+1 token(接受 drafts + bonus),事件入
    /// pending_events 队列(pump 逐个出)。
    // 结构性豁免：参数就是 execute_spec_round 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute_spec_round(
        &mut self,
        token: u32,
        pos: usize,
        _kv_slots: [u32; owl_shared::config::SPEC_VERIFY_ROWS_MAX + 1],
        gdn_slot: usize,
        grew: bool,
        depth: usize,
        prepared: Option<SpecPrepared>,
    ) -> Result<TurnEvent> {
        // **M5-b（2026-12-16）**：PP 档的投机轮已接线 —— 首段 verify（ids→4 条流 + 本段
        // fold 记录）→ 段间 h 流 → 末段 verify（head/接受/`mtp_h`）→ 双段各折自己的 m 行
        // → 末段 propose。每个面缺失都会在各自的位置**响亮拒**（不静默降级），
        // 所以这里不再设总门（旧的总门已随接线落地删除）。
        let p = match prepared {
            Some(p) => p,
            None => {
                self.prepare_spec_round(token, pos, gdn_slot, grew, depth)
                    .await?
            }
        };
        let SpecPrepared {
            token,
            pos,
            draft_pos,
            depth,
            gdn_slot,
            sid,
            vlm_delta: _,
            rope_delta,
            t0,
            t_round,
            t_snap,
            t_drafts,
            drafts,
            proposal_q,
            live,
            block,
            rows_n,
            sampler_on,
            sampler_cfg,
            use_cand,
            mut hist,
            rep_hist: _,
            seed_base,
            xqa_pt_v,
            verify,
            batch,
            turn_idx,
            batch_w,
        } = p;
        let degrade_on = degrade_accounting_on(batch_w);
        let prof = self.boot.probes.step_profile;
        let mut t_rollback = std::time::Duration::ZERO;
        let mut t_propose = t_drafts;
        // ★ **快照天然按槽位（2026-11-27）**：`DraftBank.spec_snap` 以 `gdn_slot`
        // 索引 ⇒ 本 turn 的 prep 拍的那份就是自己的那份，finish 前**不需要**任何
        // "批槽 ↔ 槽 ring" 往返搬运（旧 M2 的 store/load 两级 D2D 已删）。
        let (ids, hidden, records, hidden_owned, row_logits, cand_rows, accept, t_v) =
            if let Some(v) = verify {
                (
                    v.ids,
                    v.hidden,
                    v.records,
                    v.hidden_owned,
                    v.row_logits,
                    v.cand_rows,
                    None,
                    v.elapsed,
                )
            } else {
                self.verify_round(
                    &block, pos, gdn_slot, sampler_on, rope_delta, &xqa_pt_v, sid, depth, use_cand,
                )
                .await?
            };
        let t_verify = t_v;
        // `t0` 只在 `prof` 档存在（`prof.then(Instant::now)`）—— 两者同源，
        // 这里用 `if let` 而不是 `unwrap`（判据显式，不给 panic 留口）。
        if let Some(t0) = t0 {
            if prof {
                owl_shared::log_info!("spec-prof", "pos={pos} verify={:?}", t0.elapsed());
            }
        }
        // **相位归因**（2026-11-27 P2）：accept（采样/AL/降档账）与 finish 总耗
        // 进 metrics（纯宿主时钟；/debug/metrics 读均值）。`batch` 分档，避免
        // 单流与合批混在一起。
        let t_finish0 = std::time::Instant::now();
        let t_acc0 = std::time::Instant::now();
        // **M2 的单流路径不需要任何镜像**：slot 0 的 fold 绑的就是 `verify`
        // 本体（见 `verify_slot(_, 0)`）。此前那套 `copy_verify_slot_to_ring` 权宜已删。

        // ④ 接受(A11):采样档 = **抽-比式**;贪心档 = 原式(argmax 比对)
        // 原实现只有贪心接受 ⇒ spec 臂完全不采样 ⇒ 请求温度/top_p/seed
        // 在 spec 开时失效 = 事实贪心(27B instruct 复读吸引子;A7/A8 根因)。
        let (m, emitted, bonus) = if sampler_on {
            if let Some(cs) = cand_rows.as_ref() {
                // **候选式采样**(2026-10-26):只在 ≤64 个候选上做 temperature →
                // top-k → softmax → top-p → 抽样;RNG/历史语义与 logits 路逐字同。
                if cs.len() < live + 1 {
                    return Err(ModelError::EngineInvariant {
                        what: format!("分布式采样行数不足:{} < {}", cs.len(), live + 1),
                    });
                }
                // 每行目标分布(稀疏):候选值走**与整行同一套**变换,
                // 只是不施加重复惩罚(设备端 top-K 核已在选候选前施加过)。
                let p_rows: Vec<Vec<(u32, f32)>> = cs[..=live]
                    .iter()
                    .map(|row| crate::sampler::distribution_of_cands(row, &sampler_cfg))
                    .collect();
                let (m, emitted, bonus) = match proposal_q.as_ref() {
                    // **拒绝采样**(2026-10-31 合流):q 路径需要的是
                    // "目标分布"本身,而稀疏 p 的支撑 ⊆ top-20 ⊆ 设备 top-32
                    // ⇒ 候选行足以给出逐项相同的 p,不再强制回读整行 logits
                    // (单卡采样此前因此实实在在地多付 ~10ms/轮)。
                    Some(q) => {
                        let (m, emitted, bonus) = super::proposal_q::accept_rejection_sparse(
                            &p_rows,
                            &drafts[..live],
                            live,
                            q,
                            &mut hist,
                            seed_base,
                            pos,
                        )?;
                        if m < live {
                            mcnt("spec.reject", 1);
                        }
                        (m, emitted, bonus)
                    }
                    // 无 q 路径(MTP/Dumb):旧「目标抽样 == draft」等价式。
                    //
                    // 罚历史**只吃已提交 token**(2026-11-03 定谳):先把 live+1 行
                    // 全抽出来(每行都看**轮前**同一个 `hist`,不被前面几行的抽样
                    // 污染),再判接受长度,最后按 emitted 入账。
                    None => {
                        let mut s: Vec<u32> = Vec::with_capacity(live + 1);
                        for (i, prow) in p_rows.iter().enumerate().take(live + 1) {
                            let mut rng =
                                seed_base ^ ((pos + i) as u64).wrapping_mul(0xBF58476D1CE4E5B9);
                            s.push(crate::sampler::sample_sparse(prow, &mut rng));
                        }
                        let (m, emitted) = super::sample_accept(&drafts[..live], &s);
                        super::hist_commit(&mut hist, &emitted);
                        let bonus = emitted.last().copied().unwrap_or(0);
                        (m, emitted, bonus)
                    }
                };
                dump_q_calibration(
                    &self.device.spec_rt().q_dump,
                    pos,
                    live,
                    m,
                    proposal_q.as_ref(),
                    &p_rows,
                )?;
                (m, emitted, bonus)
            } else {
                let Some(lg) = row_logits.as_ref() else {
                    return Err(ModelError::Msg(
                        "spec 采样接受需要 per-row logits(verify 路未出 logits 槽)".into(),
                    ));
                };
                let vocab = self.device.spec_dev().boot.model.vocab_size();
                if lg.len() < rows_n * vocab {
                    return Err(ModelError::Msg(format!(
                        "spec logits 槽尺寸不符:得 {} < {}×{}",
                        lg.len(),
                        rows_n,
                        vocab
                    )));
                }
                // **响亮告警（2026-12-14）**：图是按 `[sampling] mode=greedy` 捕获的
                // ⇒ 没有 `cand` 候选槽，于是采样请求退回**整行 logits 路**（每轮
                // D2H 4 MB + 全程 reshape）。实测代价 +2.4 ms/轮（verify 10.75→12.95、
                // accept 0.002→1.44）。这不是错误值，只是**静默变慢** —— 生产采样档
                // 应把 `[sampling] mode = "sampling"` 写进 profile（图会多捕 cand 槽，
                // 只贵 0.2 ms/轮）。只吼一次，避免刷屏。
                {
                    use std::sync::atomic::{AtomicBool, Ordering};
                    static ONCE: AtomicBool = AtomicBool::new(true);
                    if ONCE.swap(false, Ordering::Relaxed) {
                        owl_shared::log_warn!(
                            "spec",
                            "请求带采样(temp/top_p)但本档图按 greedy 捕获(无 cand 槽) ⇒ \
                             本轮起走整行 logits 路，每轮约 +2.4ms。\
                             修法 = profile 写 `[sampling] mode = \"sampling\"` \
                             （cand 槽只贵 0.2ms/轮）"
                        );
                    }
                }
                if let Some(q) = proposal_q.as_ref() {
                    // NInfer 路线：min(1,p/q) 接受；拒绝时从 max(p-q,0) 抽 correction。
                    let (m, emitted, bonus) = super::proposal_q::accept_rejection(
                        lg,
                        vocab,
                        live + 1,
                        &drafts[..live],
                        live,
                        q,
                        &sampler_cfg,
                        &mut hist,
                        seed_base,
                        pos,
                    )?;
                    if m < live {
                        mcnt("spec.reject", 1);
                    }
                    (m, emitted, bonus)
                } else {
                    // 无 q 路径（MTP/Dumb）：旧「目标抽样 == draft」等价式。
                    //
                    // 罚历史两处都收口(2026-11-03):①每行抽样都看**轮前**同一个
                    // `hist`(旧实现边抽边 push ⇒ 第 i 行看到前 i-1 行的抽样,口径错);
                    // ②只把已提交的 `emitted` 入账(旧实现把 live+1 个全入账)。
                    let mut s: Vec<u32> = Vec::with_capacity(live + 1);
                    let mut scratch: Vec<f32> = Vec::with_capacity(vocab);
                    for i in 0..=live {
                        scratch.clear();
                        scratch.extend_from_slice(&lg[i * vocab..(i + 1) * vocab]);
                        // RNG:与裸 decode 同构(位置定序 ⇒ 可复现;不用轮内计数,
                        // 免得降级态换路后抽点错位)
                        let mut rng =
                            seed_base ^ ((pos + i) as u64).wrapping_mul(0xBF58476D1CE4E5B9);
                        s.push(crate::sampler::sample(
                            &mut scratch,
                            &sampler_cfg,
                            &mut rng,
                            &hist,
                        ));
                    }
                    let (m, emitted) = super::sample_accept(&drafts[..live], &s);
                    super::hist_commit(&mut hist, &emitted);
                    let bonus = emitted.last().copied().unwrap_or(0);
                    (m, emitted, bonus)
                }
            } // 候选式采样 / logits 老路
        } else if let Some(a) = accept.as_ref() {
            // **设备端 accept**：verify 图内的 `spec_accept_greedy` 已算好
            // m/bonus/emitted（单流 greedy 档）。host 只按 32B 解码，不再
            // 逐行比较 ids —— 这是整轮进一张图的接缝。
            let m_dev = a.first().copied().unwrap_or(0.0) as usize;
            // 尾轮 live < depth：verify 图本轮按满宽比较，设备 m 可能越过预算。
            // 这种情况下退回 host 比较（只影响最后一轮，不改变正常路径）。
            let (m, bonus, emitted) = if m_dev > live {
                let m = (0..live).take_while(|&i| drafts[i] == ids[i]).count();
                (m, ids[m], ids[..=m].to_vec())
            } else {
                let bonus = a.get(1).copied().unwrap_or(0.0) as u32;
                let emitted: Vec<u32> = a[2..2 + m_dev + 1].iter().map(|&v| v as u32).collect();
                (m_dev, bonus, emitted)
            };
            if self.boot.probes.step_profile {
                owl_shared::log_info!(
                    "spec-accept",
                    "pos={pos} batch={} slot={gdn_slot} live={live} m={m} device=true drafts={:?} emitted={:?}",
                    batch,
                    &drafts[..live.min(drafts.len())],
                    &emitted
                );
            }
            (m, emitted, bonus)
        } else {
            // **argmax/greedy 路**:只比 target live 前 P 个 draft（eager fallback）
            let m = (0..live).take_while(|&i| drafts[i] == ids[i]).count();
            // **接受账原样打印（`step_profile` 门控；实测该开关不掩蔽乱码）**：
            // 用于判定"草稿本身错"还是"接受比较错位"。只在采样/贪心主路。
            if self.boot.probes.step_profile {
                owl_shared::log_info!(
                    "spec-accept",
                    "pos={pos} batch={} slot={gdn_slot} live={live} m={m} drafts={:?} ids={:?}",
                    batch,
                    &drafts[..live.min(drafts.len())],
                    // 打印**完整前 live 行**：用来判定 drafts 与 ids 是否**整体错位**
                    // （m=0 时旧写法只给 1 个元素，看不出错位模式）
                    &ids[..live.min(ids.len())]
                );
            }
            (m, ids[..=m].to_vec(), ids[m])
        };
        // **AL 计数提到分支外**(2026-10-19 修):两条路(采样/argmax)都要记 ——
        // 旧形只挂在采样路 ⇒ `mode = "greedy"` 档的 AL **在仪表上恒为 1.00**
        // (实测:greedy 跑 22 轮出 64 tok = 真 AL≈2.9,而计数器读 0 ⇒ 判读被带偏;
        //  引擎行为无错,错的是仪表)。语义 = 每轮接受数;降级态机读的是
        // `spec.recent_*`(与本计数无关,不受影响)。
        mcnt("spec.sample.rounds", 1);
        mcnt("spec.sample.accepted", m as u64);
        // **边际名次探针**（只在走格消融臂记账；2026-11-03 S0 第二量具）：
        //
        // 目标在第 0 个草稿位选中的 token（`emitted[0]`；m=0 时它就是 bonus =
        // 目标自己的抽样）在草稿**边际候选表**里的名次。
        // 量的是"扇宽 W 的第一层能捞回多少"：AL_star(W) ≈ 1 + P(rank < W)。
        // 名次在表外 = `spec.cand.rank_miss`（该 token 根本不在 top-16）。
        if self.device.spec_rt().walk() != owl_shared::config::DflashWalk::Conditional {
            let (picked, row) = {
                let t = self.ingress.tspec()?;
                (
                    emitted.first().copied(),
                    t.probe_cand
                        .get(..super::proposal_q::CAND)
                        .map(|r| r.to_vec()),
                )
            };
            if let (Some(tok), Some(row)) = (picked, row) {
                mcnt("spec.cand.rounds", 1);
                // 有界 tag 集（`/debug/metrics` 有行数上限；逐名次拆开会挤掉
                // `spec.verify` 等生产行）⇒ 只留四条累计曲线。
                match row.iter().position(|&c| c == tok) {
                    Some(r) => {
                        mcnt("spec.cand.r0", (r < 1) as u64);
                        mcnt("spec.cand.r4", (r < 4) as u64);
                        mcnt("spec.cand.r8", (r < 8) as u64);
                        mcnt("spec.cand.r16", 1);
                    }
                    None => mcnt("spec.cand.miss", 1),
                }
            }
        }
        // 自适应 depth 的 active 事实（tag 有界：d3/d7；/debug/metrics 直读）
        mcnt(&format!("spec.depth.d{depth}"), 1);
        // **AL/成本降档门（T1b）**：滚动 tokens/round 低于阈值 ⇒ 只降不升。
        // 静态 ctx 阈值在 DOCS 29.7k 会误选 d7；这个门用真实接受账补上。
        if self.device.spec_rt().adaptive() {
            // ── **P1-⑤ 双向深度阶梯**(2026-11-03)──
            //
            // 旧实现"只降不升"+ 位置门:一次误判吃到 turn 末;而 verify 占一轮
            // 76% 的实测下,低收益段留在深档是纯浪费、复制粘贴段留在浅档是纯亏。
            // 判据全落在**接受账**上(down = AL 够不着;up = 浅档吃满饱和),
            // 与 vLLM 的 copy 检测同族但不需要额外的 lookup 信号。
            let (min_depth, down_line) = (
                self.device.spec_rt().depth_min(),
                self.device.spec_rt().adaptive_min_tpr,
            );
            let t = self.ingress.tspec()?;
            t.adaptive_rounds = t.adaptive_rounds.saturating_add(1);
            t.adaptive_tokens = t.adaptive_tokens.saturating_add((m + 1) as u32);
            if t.adaptive_downshift && m >= min_depth {
                // 浅档饱和轮（只做 trace/日志的诊断量，**不再当升档门**：
                // 2026-12-14 实测 prose 上只有 14~18% ⇒ 门不可达）
                t.adaptive_full_rounds = t.adaptive_full_rounds.saturating_add(1);
            }
            let (rd, tk, fu) = (t.adaptive_rounds, t.adaptive_tokens, t.adaptive_full_rounds);
            let (down0, lw, fw, act) = depth_ladder_step(
                t.adaptive_downshift,
                min_depth,
                rd,
                tk,
                down_line,
                t.adaptive_low_windows,
                t.adaptive_full_windows,
            );
            t.adaptive_low_windows = lw;
            t.adaptive_full_windows = fw;
            t.adaptive_downshift = down0;
            // **判定轨迹（`[probes] ladder_trace`）**：把 step 的全部输入与结论
            // 原样打出来。为什么需要它：只看 `spec.ladder.down` 计数器只能知道
            // "切了一次"，分不清①零行（`adaptive()` 为假 = 没接通）②有行但状态
            // 永不回暅（升档条件不可达 = 机制不对）。
            if self.boot.probes.ladder_trace {
                owl_shared::log_info!(
                    "spec-ladder",
                    "trace pos={pos} run_d={depth} m={m} down={} win={rd}轮/{tk}tok sat={fu} al={:.2} full_ratio={:.2} low_win={} full_win={} act={:?} ms={:.2}",
                    t.adaptive_downshift,
                    tk as f32 / rd.max(1) as f32,
                    fu as f32 / rd.max(1) as f32,
                    lw,
                    fw,
                    act,
                    t_round.elapsed().as_secs_f32() * 1000.0,
                );
            }
            if act == LadderAct::Moved {
                // 切档后重开观察窗(新旧档的 AL 不可比)
                t.adaptive_rounds = 0;
                t.adaptive_tokens = 0;
                t.adaptive_full_rounds = 0;
                let to_min = down0;
                mcnt(
                    if to_min {
                        "spec.ladder.down"
                    } else {
                        "spec.ladder.up"
                    },
                    1,
                );
                owl_shared::log_info!(
                    "spec-ladder",
                    // ⚠️ 两臂都要用**真实档**：`depth` 是本轮 active，`min_depth` 是浅档，
                    // 升档目标 = **配置档**（`spec_rt.depth()`，不是 active —— 2026-12-14
                    // 实测抓到过 "2 → 2" 的假日志）。
                    "pos={pos} 深度阶梯:{} → {}(窗 {rd} 轮 / {tk} tok / 饱和 {fu} 轮 / AL {:.2};线 {down_line:.2})",
                    depth,
                    if to_min {
                        min_depth
                    } else {
                        self.device.dev.spec_rt.depth()
                    },
                    tk as f32 / rd.max(1) as f32,
                );
            } else if rd >= SPEC_ADAPTIVE_WARMUP_ROUNDS {
                // 本窗不切 ⇒ 重开窗(累计平均会拖到几十轮才看见尾部衰减)
                t.adaptive_rounds = 0;
                t.adaptive_tokens = 0;
                t.adaptive_full_rounds = 0;
            }
        }
        // B4 自适应降级态机(§6.24;草稿塔族专属 —— 同步机制走它的 encode)
        // 2026-10-12 深夜重放 + 滚动 AL 窗口:连击 streak 会被"偶发 m=1"
        // 破解(随机域 AL≈1.1 时 9.3 t/s 案),窗口均值 < 盈亏线即降级
        // **相位细分（2026-12-12 拆账）**：accept 本体（采样/接受判定）到此为止
        mrec("spec.acc.acc", t_acc0.elapsed());
        let t_book0 = std::time::Instant::now();
        let degraded_now;
        if degrade_on
            && self.device.spec_rt().tap_count() > 0
            && self.boot.probes.degrade_after > 0
        {
            let (degrade_after, probe_every0) =
                (self.boot.probes.degrade_after, self.boot.probes.probe_every);
            // **探测轮取证**(2026-11-03 立案):本轮进降级态 ⇒ 这一轮就是“反悔探测”。
            // 若探测长期 m=0 而普通轮 AL 正常 ⇒ 探测路径本身坏了(草稿面/位置面)。
            let was_probe = self.ingress.tspec_ref()?.spec_degraded;
            // 轮成本口径的引擎级保鲜值（借用 `tspec()` 前取出，见下）
            let last_round_ms = self.device.spec_rt().last_round_ms();
            let probe_line = if was_probe {
                Some(format!(
                    "pos={pos} m={m} depth={depth} d={:?} ids={:?}",
                    &drafts[..depth.min(drafts.len())],
                    &ids[..(depth + 1).min(ids.len())]
                ))
            } else {
                None
            };
            let spec = self.ingress.tspec()?;
            if let Some(line) = probe_line {
                // 探测轮取证(2026-11-03 立案面):降级期**唯一**能看见
                // "草稿与当步目标对不对齐"的地方 —— 陈旧草稿 bug 就是靠
                // 这行(d[i] 恒 ≠ ids[i]、却 ≈ ids[i-k])定谳的。
                owl_shared::log_info!(
                    "spec-probe",
                    "探测轮(周期 {} tok)⇒ {}(明细 {line})",
                    spec.spec_probe_every,
                    if m > 0 {
                        "命中,下一轮恢复 spec"
                    } else {
                        "未命中,继续裸 decode"
                    }
                );
                owl_shared::log_debug!("spec-probe", "{line}");
                mcnt("spec.probe.round", 1);
                mcnt("spec.probe.accepted", m as u64);
            }
            // ── 本轮账分两条路：**探测轮只判恢复**（不累计窗口），
            //    正常投机轮累计窗口 + 判降级。旧实现把探测轮也混进窗口 ⇒
            //    窗口 AL 被降级期的少数探针稀释，判据两头失真。 ──
            let (streak, probe_every) = crate::exec::spec_streak_step(
                spec.spec_zero_streak,
                was_probe,
                spec.spec_probe_every,
                m,
                probe_every0,
            );
            let mut probe_next = probe_every;
            // 滚动轮成本 ewma（动态盈亏线分子;α=0.15;emit 前 —— 轮尾
            // tspec 可能已随 complete 消失,P0 同款）
            //
            // **口径修正（2026-11-03）**：本决策点在 accept 之后、轮尾之前，
            // 就地量会少算 fold/边界快照/⑦propose（实测 22.3 vs 全程 28.3）
            // ⇒ 盈亏线偏低 ⇒ 该降不降。改用引擎级保鲜的**上一轮全程**
            // （`SpecRuntime::last_round_ms`；轮尾写入，见函数末）。
            {
                let rc = if last_round_ms > 0.0 {
                    last_round_ms
                } else {
                    t_round.elapsed().as_secs_f32() * 1000.0
                };
                spec.round_cost_ewma_ms = if spec.round_cost_ewma_ms > 0.0 {
                    spec.round_cost_ewma_ms * 0.85 + rc * 0.15
                } else {
                    rc
                };
            }
            let break_even =
                crate::exec::break_even_line(spec.round_cost_ewma_ms, spec.bare_cost_ewma_ms);
            let mut degraded = spec.spec_degraded;
            if was_probe {
                // **降级态探测**：连续命中制（`spec_restore_verdict`）。
                let (restore, hits) = crate::exec::spec_restore_verdict(m, spec.probe_hits);
                spec.probe_hits = hits;
                if restore {
                    let line = crate::exec::break_even_text(break_even);
                    owl_shared::log_info!(
                        "spec-degrade",
                        "探测命中 m={m}（连续命中 {}/{}）→ 恢复 spec（降级步 {} / 盈亏线 {line}）",
                        if m >= crate::exec::RESTORE_DECISIVE_M {
                            crate::exec::RESTORE_HITS
                        } else {
                            hits
                        },
                        crate::exec::RESTORE_HITS,
                        spec.spec_degraded_steps
                    );
                    mcnt("spec.undegrad", 1);
                    // 恢复即清窗口（旧账里还留着降级前的低 AL）
                    spec.recent_rounds = 0;
                    spec.recent_tokens = 0;
                    spec.recent_ms = 0.0;
                    spec.low_windows = 0;
                    spec.spec_steps_degraded = 0;
                    degraded = false;
                } else {
                    if m >= 1 {
                        owl_shared::log_info!(
                            "spec-probe",
                            "探测小命中 m={m}（连续 {hits}/{}）⇒ 继续裸 decode（决定性命中 = m≥{}）",
                            crate::exec::RESTORE_HITS,
                            crate::exec::RESTORE_DECISIVE_M
                        );
                    }
                    degraded = true;
                }
            } else {
                // **正常投机轮**：窗口累计（16 轮或 600 ms 一窗）+ 经济性判决
                spec.recent_rounds += 1;
                spec.recent_tokens += (m + 1) as u32;
                spec.recent_ms += if last_round_ms > 0.0 {
                    last_round_ms
                } else {
                    t_round.elapsed().as_secs_f32() * 1000.0
                };
                let window_done = crate::exec::spec_window_done(spec.recent_rounds, spec.recent_ms);
                let mut window_al = f32::NAN;
                if window_done {
                    window_al = spec.recent_tokens as f32 / spec.recent_rounds.max(1) as f32;
                    let win_tps = spec.recent_tokens as f32 * 1000.0 / spec.recent_ms.max(1.0);
                    let line = crate::exec::break_even_text(break_even);
                    let deep =
                        break_even.is_some_and(|l| window_al < l * crate::exec::DEGRADE_DEEP_RATIO);
                    if break_even.is_some_and(|l| window_al < l) {
                        owl_shared::log_info!(
                            "spec-degrade",
                            "窗口 AL={window_al:.2} vs 盈亏线 {line}（{};轮 {:.0}ms/裸 {:.0}ms;窗口吞吐 {win_tps:.1} tok/s）",
                            if deep { "深饿" } else { "浅饿" },
                            spec.round_cost_ewma_ms,
                            spec.bare_cost_ewma_ms
                        );
                    }
                    spec.recent_rounds = 0;
                    spec.recent_tokens = 0;
                    spec.recent_ms = 0.0;
                }
                let (win_degrade, low) = crate::exec::spec_degrade_verdict(
                    window_done,
                    window_al,
                    break_even,
                    spec.low_windows,
                );
                spec.low_windows = low;
                // **连击捷径**（草稿系统性坏掉的保险）：连击达阈值 **且** 已有低窗
                // **且** 当前部分窗 AL 也低于盈亏线 —— 连击只减半确认，不单独构成依据。
                let al_partial = if spec.recent_rounds > 0 {
                    spec.recent_tokens as f32 / spec.recent_rounds as f32
                } else {
                    f32::INFINITY
                };
                let streak_confirm = streak >= degrade_after
                    && low >= 1
                    && break_even.is_some_and(|l| al_partial < l);
                if win_degrade || streak_confirm {
                    let line = crate::exec::break_even_text(break_even);
                    owl_shared::log_info!(
                        "spec-degrade",
                        "降级裸 decode（probe 每 {probe_every} tok）：连续低窗={low} 盈亏线={line} 因={} 窗口AL={window_al:.2} 连击={streak}",
                        if win_degrade { "窗口经济性" } else { "连击+低窗佐证" }
                    );
                    mcnt("spec.degrade", 1);
                    // 降级即丢草稿账（降级态不产草稿，留着会被很久之后的探测轮误用）
                    spec.spec_drafts_host = None;
                    spec.spec_steps_degraded = 0;
                    spec.probe_hits = 0;
                    spec.low_windows = 0;
                    // **探测周期从 floor 起算**（必须是实测值 —— 旧转移函数在
                    // 入降级时顺手写 floor;漏了它就沿用 turn 初值 0 ⇒
                    // `steps >= 0` 恒真 ⇒ 每一步都当探测轮 = 降级根本站不住)
                    probe_next = probe_every0;
                    degraded = true;
                }
            }
            spec.spec_zero_streak = streak;
            spec.spec_degraded = degraded;
            spec.spec_probe_every = probe_next;
            // 滚动 AL gauge（窗口均值 ×100；/debug/metrics 一屏可见盈亏）
            mcnt(
                "spec.al.win",
                u64::from(spec.recent_tokens * 100 / spec.recent_rounds.max(1)),
            );
            degraded_now = degraded;
        } else {
            degraded_now = self.ingress.tspec_ref()?.spec_degraded;
        }
        // **相位细分**：降级/AL/探测记账
        mrec("spec.acc.book", t_book0.elapsed());
        mrec(
            if batch {
                "spec.accept.batch"
            } else {
                "spec.accept"
            },
            t_acc0.elapsed(),
        );
        // **相位细分**：accept 之后到 emit 之前（含 fold/快照决策与事件合并）
        let t_em0 = std::time::Instant::now();
        // P0 修(2026-10-12):降级态在 emit 循环前定格 —— 预算/EOS 会在
        // 循环内 complete()(active 被取走),循环后触 tspec() = panic
        // mcnt("spec.pos.last", ...) 在 metrics 段(pos+m+1 gauge)
        // 对齐探针(E5-DF3 AL=0 排查)：判据与落点收在 `spec::log_draft_alignment`
        super::log_draft_alignment(self.boot.probes, &drafts, &ids, depth, pos);

        // pos = 本轮入口位置(接受前)。带上它 ⇒ 不用 `step_profile`(会加
        // ~30ms/轮同步读、实测把 AL 从 2.90 抬到 4.54)也能画 AL-vs-position。
        owl_shared::log_debug!(
            "spec-round",
            "pos={pos} 接受完成 m={m} bonus={bonus} emitted={}",
            emitted.len()
        );
        // 冷启动 AL 诊断（2026-11-12）：草稿 vs 目标验证行的逐位对齐。
        // `d[i] == ids[i+1]` = 草稿整体前移一格（播种裸步插队后的经典指纹）。
        owl_shared::log_debug!(
            "spec-round",
            "对齐 pos={pos} m={m} drafts={:?} ids={:?}",
            &drafts[..depth.min(drafts.len())],
            &ids[..(depth + 1).min(ids.len())]
        );
        // ⑤ 部分接受 → GDN 回滚 + 已接受前缀重放(v1 窗口重处理,施工
        // 方案 §四.4);快照无条件失效(下轮轮首重拍)。
        // 轮不变量:restore 只回到 state@F-1,而下一轮需要 state@fed'-1
        // = state@F+m —— [anchor, d1..dm] 的贡献在 verify 中已推进、被
        // restore 回滚,必须重放补回(已接受行 KV 覆写幂等 —— 同快照同
        // 输入确定性同值)。m=0 也要重放 anchor 一行。
        // ⑤ (已合并) 原此处先对 MTP 跑一次 propose，⑦ fed 提交后又跑一次
        // —— 两个分支输入/输出完全相同，MTP 每轮白付一倍 propose 税
        // （2026-10-21 定谳：8k ctx 时 propose 40.6ms/轮 = 2×19.4ms read）。
        // 统一只在 ⑦ 跑一次；toks 仍在这里准备。
        let toks: Vec<u32> = {
            let mut t = drafts[..m].to_vec();
            t.push(bonus);
            t
        };
        if hidden_owned {
            // **此处不还**（2026-10-28 M6）:`hidden` 在本轮 ⑦ 还要喂
            // `propose_round`（MTP）—— 旧实现在这里先 free 一次、⑦ 之后再
            // free 一次 ⇒ eager 档（`hidden_owned = true`）**双 free**
            // （现场：`free: 双 free —— 账上已无 id=… 的在借登记`，
            // 四个请求全挂；图态 `hidden_owned = false` 所以从没暴露）。
            // 归还点统一在后一个（⑦ 之后，那也是本轮最后一次用 `hidden`）。
        }
        owl_shared::log_debug!("spec-round", "⑤ 草稿入参准备完成(propose 统一在⑦)");
        // ⑦-a **提前发射 propose**（2026-11-03；P1-④ 的"无猜测版"）：
        //
        // propose 的捕获图只吃 ①verify 的 taps（图输出槽）②本轮 anchor ③m；
        // ⑥ 的 GDN 折叠 / 轮内边界快照写的是**主池**，propose 写的是**草稿池**
        // ⇒ 两者没有数据依赖，只是原来**串行发射**。
        //
        // 为什么值得动：实测 fold 的 host 侧（restore 拷贝 + 图入队）1.28 ms、
        // 轮内边界快照拷贝再加 0.82 ms/边界，全部**暴露在关键路径上**；而
        // propose 图自身有 ~2.8 ms GPU 工作。把发射提前 ⇒ 这些拷贝/入队与
        // propose 的 GPU 重叠，收割推迟到 ⑥ 之后（那时它多半已经算完）。
        //
        // 不做"猜锚点"：猜 m 的乐观路在这台机器上期望值为负（数学档
        // P(m=m_prev) ≈ 0.19，猜错要重发整图 4.8 ms；而可藏的量只有 ~2 ms）。
        let round_done_early = {
            let act = self.ingress.active_turn()?;
            act.out.len().saturating_add(toks.len()) >= act.max_new
        };
        // **S3：单 turn 兜底**（taps 拷进 propose 输入槽）已收进族内 `launch`：
        // 骨架不再知道"taps"是什么（批轮的 tap 行组由 `stage_batch_all` 预先 stage）。
        // **⑦-a 提前发射 + 收割前移**（2026-11-03 发射 / 2026-11-27 收割前移）：
        // propose 只吃 verify 的 taps 与本轮 anchor，与 ⑥ 的 fold（写主池）无
        // 数据依赖。发射后**立刻收割**（D2H 事件在 fold 之前记入 ⇒ 只等 propose），
        // 随后 fold/emit/prep 在 GPU 上排成连续流水；旧形态在 fold 之后收割，
        // 事件只能等 fold 跑完（同流 FIFO）⇒ 白丢一段。
        // **族句柄**（Arc 副本：避免 `spec_rt` 的不可变借与下面 `&mut self` 打架）。
        // 骨架从这里起只认 `Drafter` 契约，不再分族。
        let drafter = self.device.spec_rt().drafter.clone();
        let early_propose = if !round_done_early && !degraded_now {
            match drafter.as_ref() {
                None => None,
                Some(d) => {
                    let spec = RoundSpec::round(toks[m], pos, draft_pos, depth, &toks)
                        .with_batch(batch);
                    let plan = d.plan(&spec)?;
                    let ts = std::time::Instant::now();
                    // 族返回 None = 本族不走两段式（MTP 两族）：⑦ 里一段式 propose
                    let p = Drafter::launch(d, &mut *self, &spec, &plan).await?;
                    t_propose += ts.elapsed();
                    p.map(|p| (plan, p))
                }
            }
        } else {
            None
        };
        // **⑦-a' 收割后移**（2026-12-08）：propose 图已在 fold 前发射；
        // 不在发射后立刻 D2H 等它，而是先把 fold/emit 的 host 工作做完，
        // 再收割。propose 的 GPU 执行与 fold 的 host 工作重叠，少付一段
        // 纯等待（实测 propose.harvest 1.84ms/轮）。
        let mut early_drafts: Option<Vec<u32>> = None;
        let mut early_pending = early_propose;
        // **Qwen4 MTP 的 ⑦-a 试过并撤回**（2026-12-13 W20）：草稿图与 fold 同在
        // COMPUTE 流 ⇒ fold 之后收割等的是 **fold 的 GPU 时长**（实测 read 1.05→1.21 ms，
        // 反而更贵）。真要藏这段得用 side stream + event，`DeviceClient` 没有该接口。
        // ⑥ fold(尾部:图发射异步,restore 单命令;下一轮 verify 流序
        // 排其后,GPU ~1ms 藏于前端)
        //
        // **轮内页边界快照**(§9.1(6)a;`engine::DECODE_SNAP_STRIDE`):本轮提交
        // `(pos, pos+m]` 跨过页边界 b ⇒ 先把池态卷到 state@b 拍一张,再卷到
        // state@fed —— 这样生成相位的每个页边界都有快照(旧状:只有 prefill 段有
        // ⇒ 短 prompt 的尾部复用面受限于 prompt 里最后一个整页)。
        // 可行前提 = `spec_snap` 缓冲在本轮**保持 pristine**(= state@pos):
        // fold 族自本日起与 eager 路径同形(**写池**,不再就地写缓冲)。
        // **fold 图在非零 GDN 行上的状态写坏**（M2 实测：第二路 target 归零；
        // rows<depth 与 per-rows 桶图均复现）。单 turn ring0 的既有图路径保持；
        // 并发/第二路一律走两 rank 对称的 eager 快照+重放。
        // **2026-11-25 复审（两次实验）**：
        //  · 假设「fold 图坏是 conv bug 的连带」 → 试 `eager_fold = m < depth`：
        //    `exec` 只从 42~51ms 降到 24~34ms（AL≈2.5 时满接受罕见，条件几乎恒真）；
        //  · 再试「一律走 fold 图」：`exec` 降到 24~34ms，但**文本立刻退化成乱码**
        //    ⇒ `rows < depth`（部分接受）的 fold 图**确实坏**，与 conv 无关，独立立案。
        // ⇒ 并发/第二路继续走 eager fold（正确优先）；这 ~17ms/轮 是已知待修。
        // 生产默认：并发/第二路保守走 eager fold；`[probes] force_eager_fold`
        // 是 fold 路径恒等门的开关（把两条路分开跑、逐 token 对比）。
        // **2026-11-25 现状**：`fold_path_identity_gate` 已证 **单流**下
        // `fold 图` ≡ `eager fold`（27B / d7 / 2 段 × 48 tok，逐 token），
        // 且 fold 图 1.0ms vs eager 11.0ms（10×）。但**合批路径**用 fold 图仍会让
        // 文本退化（eager 正常）⇒ 批路径另有隐患（同一次 boot 里连做两次 fold +
        // 两次 stage 的交错）。在把门扩到「两会话并发」并修好之前，并发/第二路
        // 继续保守走 eager；`[probes] force_eager_fold` / 运行期 setter 供门禁使用。
        // **2026-11-26 定谳（worktree m2-tp2-race）**：旧的 "M2⇒强制 eager"
        // 前提（"fold 图在并发/第二路写坏状态"）是 `conv_fwd` batch 推导
        // 只跑 seq 0 的连带症状，根因已由 82357c30 修掉；且实测 **eager fold
        // 在 TP2 下算术错误**（`force_eager_fold=true` 单流即乱码，与合批无关），
        // 而 fold 图在 TP2 双流下正确。⇒ 让 M2 重新走 fold 图（同时省 ~20ms/轮）。
        let eager_fold =
            self.boot.probes.force_eager_fold || self.device.spec_rt().force_eager_fold();
        // **批记录直折**（2026-11-27）：合批轮里 `records` 直接就是**同宽**批 verify
        // 图的 W×rows_per 行记录块（stage 不再搬）⇒ fold 用 `cu=[lo, lo+rows]` 折本 turn 那一段。
        let fold_lo = turn_idx.zip(batch_w).map(|(t, w)| (w, t * (depth + 1)));
        // **verify-split**（2026-11-27）：verify 图不写主池 ⇒ 满接受也必须用
        // fold 把已接受前缀提交回主池（pool 在 verify 后仍是 state@pos）。
        let verify_split = self.spec_verify_split(depth);
        // **fused 判据按段取（M5-b）**：单卡/TP = 主 rank 的 verify 图带 `f0`；
        // PP 档首段恒无 `f0`（接受/head 在末段）⇒ **首段永远需要单独折**，
        // 而末段若 fused 就已到 state@pos+m+1（此时轮内页边界快照结构上不可做）。
        let pipeline = self.device.is_pipeline();
        let fused_fold = self
            .device
            .dev
            .graphs
            .verify_slot(depth, 0)
            .is_some_and(|g| g.has_output("f0"));
        let fused_fold_spec = self
            .device
            .spec_dev()
            .graphs
            .verify_slot(depth, 0)
            .is_some_and(|g| g.has_output("f0"));
        // **PP**：首段恒需单独折（无 `f0`，且主池停在 state@pos）；末段 fused 时不折。
        // **单卡/TP**：旧式 `(m<depth || split) && !fused`（fused 已折过任意 m）。
        let need_fold = if pipeline {
            m < depth || verify_split
        } else {
            (m < depth || verify_split) && !fused_fold
        };
        let foldable = records.len()
            == self.device.spec_dev().pool.gdn_count()
                * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
        if need_fold && verify_split && !foldable {
            // 结构不可能：verify-split 只给图档用，图档必有 fold 记录。若到了这里，
            // 主池未被 verify 推进、又没有记录可折 ⇒ 无法提交；响亮拒（不静默
            // 走 eager replay 的 restore，那会把 verify 出态（在 spec 缓冲）灌回主池）。
            return Err(ModelError::EngineInvariant {
                what: "verify-split 档缺 fold 记录（图/记录装配不一致）".into(),
            });
        }
        if need_fold {
            let ts = std::time::Instant::now();
            if foldable {
                // **消费方门**(2026-10-19,同 prefill 的 `snap_on` 判据):轮内页边界
                // 快照的唯一消费者 = **前缀复用**(`restore_snap` 只在 prefix 命中时调);
                // `prefix_cache = false` ⇒ 缓存区份额 0 ⇒ 复用面结构上恒 0
                // ⇒ 下面的「卷到边界 + 拍 + 卷回」三段是**纯浪费**。
                let snap_consumer =
                    self.boot.cfg.knobs.prefix_cache && self.device.snap_capacity() > 0;
                let boundary = snap_consumer
                    .then(|| {
                        // **PP + 末段 fused** ⇒ 末段已到 state@pos+m+1，回不到 b ⇒ 跳过
                        // （与单卡 fused 同律：fused 档本来就不拍轮内边界快照）。
                        if pipeline && fused_fold_spec {
                            return None;
                        }
                        crate::scheduler::decode_boundary_in(
                            pos,
                            pos + m + 1,
                            self.device.page(),
                            crate::engine::DECODE_SNAP_STRIDE,
                        )
                    })
                    .flatten();
                let mut folded_to = pos;
                if let Some(b) = boundary {
                    if b > pos {
                        let t_b = std::time::Instant::now();
                        self.spec_fold_to(
                            gdn_slot,
                            &records,
                            b - pos,
                            depth,
                            eager_fold,
                            batch && !verify_split,
                            fold_lo,
                            !verify_split,
                        )
                        .await?;
                        mrec("spec.bnd.fold1", t_b.elapsed());
                        folded_to = b;
                    }
                    // 尾 token = 本轮已提交、尚未进 `act.out` 的那几枚
                    let tail = &toks[..b - 1 - pos];
                    let t_b = std::time::Instant::now();
                    let prompt_len = self.ingress.active_turn()?.prompt_ids.len();
                    let page = self.device.page();
                    let first = crate::exec::phases::first_generation_boundary(b, prompt_len, page);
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
                    self.capture_gdn_snap_tail(sid, b, tail, durability, true, true, role)
                        .await?;
                    mrec("spec.bnd.snap", t_b.elapsed());
                }
                if folded_to < pos + m + 1 {
                    self.spec_fold_to(
                        gdn_slot,
                        &records,
                        m + 1,
                        depth,
                        eager_fold,
                        batch && !verify_split,
                        fold_lo,
                        !verify_split,
                    )
                    .await?;
                }
                if m == depth {
                    mrec("spec.bnd.full", ts.elapsed());
                }
            } else {
                // eager fallback:旧路 —— 前缀重放(整模前向,已接受行
                // KV 覆写幂等;m=0 也重放 anchor 一行)。此路只在**无 verify
                // 图**时出现 ⇒ 主池已被 verify_forward 就地推进 ⇒ 必须 restore。
                {
                    // ★ **双 rank 镜像**(P2.1-c,2026-10-19):GDN 快照是**每 rank 各自的池**
                    // ⇒ 两边都要恢复。只恢复 rank0 ⇒ 两 rank 状态不同源 ⇒ 重放出的
                    // logits 错 ⇒ **m=0 回滚路的输出与裸 decode 不一致**(现场定谳:
                    // `dumb` 档必走此路,同样退化)。
                    let (dev, peer) = (&mut self.device.dev, self.device.peer.as_mut());
                    match peer {
                        None => {
                            let face = dev.graphs.session.face_mut();
                            dev.pool.restore_spec_snap(face, gdn_slot).await?
                        }
                        Some(p) => {
                            let (r0, r1) = crate::exec::join2(
                                dev.pool
                                    .restore_spec_snap(dev.graphs.session.face_mut(), gdn_slot),
                                p.pool
                                    .restore_spec_snap(p.graphs.session.face_mut(), gdn_slot),
                            )
                            .await;
                            r1?;
                            r0?
                        }
                    }
                }
                let replay: Vec<u32> = std::iter::once(token)
                    .chain(drafts[..m].iter().copied())
                    .collect();
                owl_shared::log_debug!("spec-round", "回滚重放:eager verify_forward 起(peer 镜像)");
                let (_, replay_hidden, _) = self
                    .verify_forward(&replay, pos, gdn_slot, false, rope_delta)
                    .await?;
                owl_shared::log_debug!("spec-round", "回滚重放:eager verify_forward 完");
                let face = self.device.dev.graphs.session.face_mut();
                face.free(&[replay_hidden.id]).await?;
            }
            t_rollback = ts.elapsed();
        }
        self.ingress.tspec()?.spec_snap_valid = false;

        // ⑥ 提交:fed = bonus 位(F');发射 = 接受 drafts + bonus(m+1)
        // (A11:采样档 emitted = 采样表前 m+1 位;贪心档 = ids[..=m])
        let toks: Vec<u32> = emitted;
        {
            let act = self.ingress.active_turn_mut()?;
            act.fed = pos + m + 1;
        }
        // ⚠️ **不要在 spec 轮里拍页边界快照**(2026-10-19 试过并撤回):
        // ①`act.out` 的提交在本函数更后面 ⇒ 此处 `fed` 领先 `out`,
        // `capture_gdn_snap` 的 `tokens_upto` 立刻报"token N 未喂"(实测);
        // ②即便挪到提交之后,spec 轮**大多跨过**边界、状态已过界 ⇒ 按边界键存
        // = 静默错值。中段回卷法(用 `fold` 族把状态卷到边界再拍)见
        // `docs/arch/agent-服务面-设计与施工.md` §9.1(5)a —— 未做。
        let _ = sid;

        // **延迟收割 early propose**：fold/emit 的 host 段已跑完，propose
        // 图应已就绪；这里再 D2H，避免在 propose 发射后立刻阻塞。
        //
        // **suffix 接管（二选一档，2026-12-12 §21 步 1）**：宿主侧后缀先算，
        // 强命中（`match_len >= nstrong`）就直接用它铺满本 depth 位草稿，
        // **不读 `sel`** ⇒ 省掉 read_sel 的 D2H 等待。propose 图照常跑完（草稿
        // KV 链由它的 enc 段物化），下一轮 `stage_propose_taps` 覆写输入槽前
        // 会按 `propose_unharvested` 标记先同步。
        if let Some((plan, p)) = early_pending.take() {
            let d = drafter
                .as_ref()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "早发射的 propose 现场没有族句柄（草稿器中途消失？）".into(),
                })?;
            let spec = RoundSpec::round(toks[m], pos, draft_pos, depth, &toks).with_batch(batch);
            let ts = std::time::Instant::now();
            let out = Drafter::harvest(d, &mut *self, p, &spec, &plan).await?;
            t_propose += ts.elapsed();
            self.ingress.tspec()?.spec_drafts_host = Some(out.tokens.clone());
            early_drafts = Some(out.tokens);
        }

        // ⑦ extend + propose(同迭代消费 verify hidden;产出下轮草稿 host 账)。
        // **族的内部实现**（encode+噪声块 / 图桶一发 / eager）由 `Drafter::propose` 决定，
        // 骨架只负责"何时调、怎么记账"。
        // **预算尽则不再 propose**:tail 轮的 target 只算到 live 行，
        // 未算的 tap 行不能给下一轮满 W 草稿；此轮已是末轮，直接省掉。
        let round_done = {
            let act = self.ingress.active_turn()?;
            act.out.len().saturating_add(toks.len()) >= act.max_new
        };
        // **降级态不产草稿**:本轮已判"裸 decode"(或继续保持降级)⇒ 草稿无人
        // 消费(下一次探测在 8~64 步后),产了只会变成陈旧账(见 `acquire_drafts`
        // 注)。恢复轮(`degraded_now = false`)照常产 —— 下一轮正好接上。
        if !round_done && !degraded_now {
            if early_drafts.is_none() {
                // **一段式 propose**（首轮/图缺席/非两段式族）：族内自己决定
                // 图桶还是 eager、要不要编码草稿 KV、要不要截断。
                if let Some(d) = drafter.as_ref() {
                    let ts = std::time::Instant::now();
                    let spec = RoundSpec::round(toks[m], pos, draft_pos, depth, &toks)
                        .with_hidden(&hidden)
                        .with_batch(batch);
                    let plan = d.plan(&spec)?;
                    let out = Drafter::propose(d, &mut *self, &spec, &plan).await?;
                    t_propose += ts.elapsed();
                    self.ingress.tspec()?.spec_drafts_host = Some(out.tokens);

                }
            }
        } else {
            self.ingress.tspec()?.spec_drafts_host = None;
            mcnt("spec.propose.skip", 1);
        }
        if hidden_owned {
            // eager 路的 hidden = 竞技场根块,收割后归池;图态 = 图输出槽
            // (持久复用,free = 炸图,M4 立案注记)
            let face = self.device.dev.graphs.session.face_mut();
            face.free(&[hidden.id]).await?;
        }

        // **草稿逐位追踪**（`[probes] draft_trace`；定位"时序扰动哪一轮开始分歧"）：
        // 只打宿主已在手的账（零额外 D2H），TP2 可用。
        if self.boot.probes.draft_trace {
            owl_shared::log_info!(
                "spec-diag",
                "round pos={pos} m={m} drafts={drafts:?} toks={toks:?}"
            );
        }
        // ⑧ 逐 token 发射(eos/预算;事件入队,pump 逐个出)
        let t_emit0 = std::time::Instant::now();
        self.device.spec_dev_mut().spec_rt.record_round(m, depth, None);
        // E4:m 直方图进 metrics(tag 有界 0..=7;/debug/metrics 直读,
        // 免日志 grep;AL 均值 = spec.accepted/spec.rounds 同源可算)
        mcnt(&format!("spec.m{m}"), 1);
        // **先落本 turn 诊断账,再发事件**:`sample_and_emit` 可能在预算尽/
        // EOS 时把活跃 turn 收掉;若等发完再 `tspec()` 会命中"活跃 0 个"。
        {
            let ts = self.ingress.tspec()?;
            ts.spec_rounds += 1;
            ts.spec_accepted += m as u64;
            ts.spec_emitted += (m + 1) as u64;
        }
        let ts = std::time::Instant::now();
        let mut evq = std::collections::VecDeque::new();
        for (j, &t) in toks.iter().enumerate() {
            // **ITL 锚点（M5-d）**：`spec.itl.in` = 同轮内相邻 token（µs 级突发），
            // `spec.itl.cross` = 上一轮末 token → 本轮首 token（≈ 一轮时长）。
            // `spec.tl.emit.first` = 本轮首 token 距轮首的偏移（含 verify+accept）。
            let now = std::time::Instant::now();
            if j == 0 {
                crate::exec::mrec_at("spec.tl.emit.first", &t_round);
            }
            let prev = self.ingress.tspec_ref()?.last_emit_at;
            match prev {
                Some(p) => crate::exec::mrec(
                    if j == 0 { "spec.itl.cross" } else { "spec.itl.in" },
                    now.duration_since(p),
                ),
                None => crate::exec::mcnt("spec.itl.first", 1),
            }
            self.ingress.tspec()?.last_emit_at = Some(now);
            let ev = self.sample_and_emit(t).await?;
            // 预算尽的末 token 走 Token + pending Completed(见 phases)——
            // 故 active 已尽也算 done,余段作废
            let done = matches!(ev, TurnEvent::Completed { .. }) || self.ingress.active_is_empty();
            evq.push_back(ev);
            if done {
                break; // eos/预算:余段作废
            }
        }
        mrec("spec.fin.pre_emit", t_em0.elapsed());
        mrec("spec.emit", ts.elapsed());
        // ⚠️ **不许覆盖**:预算尽时 `sample_and_emit` 已把终态 Completed 压入
        // 本队列(它同时返回 Token),直接赋值 = 丢掉 Completed → actor 永不
        // 派发终态 → handler 卡在 recv → 客户端一帧不收且不 EOF(2026-10-13
        // 定谳:spec 档 + 跑满预算的请求挂死,**与流式无关**)。
        // 序:本轮 Token… 之后接终态事件。
        let mut merged = evq;
        let mut pending = self.ingress.take_events();
        merged.append(&mut pending);
        self.ingress.restore_events(merged);
        // E5-M5:spec 分相落账(/debug/metrics;与 spec_stats 同源双面)
        let t_all = t_round.elapsed();
        // 轮成本口径的唯一真源（见 `SpecRuntime::last_round_ms` 注）。
        // **C4**：合批轮不写（它含另一 turn 的 verify/finish）——否则 W1 下一轮
        // 会读到膨胀值，且 A 离开后 B 的降级账被污染。
        if degrade_on {
            self.device
                .spec_dev_mut()
                .spec_rt
                .set_last_round_ms(t_all.as_secs_f32() * 1000.0);
        }
        // **口径修正（M5-c）**：`fin.tail` 此前又叫了一遍 `t_em0.elapsed()`（与
        // `fin.pre_emit` 恒等）⇒ 本来想看的"发射之后那一段"根本没量到。这里改成
        // 真正的尾部：emit 循环 + 事件合并（`t_emit0` 起）。
        mrec("spec.fin.tail", t_emit0.elapsed());
        mrec("spec.round", t_all);
        mrec("spec.verify", t_verify);
        // **每 token 的轮成本**（M5-c）：投机轮的价值单位是"每 token 多少 ms"，
        // 而 `spec.round` 随 m 抖动（m=0 的轮也整轮付 verify）⇒ 两个口径都留：
        // `spec.round.pertok` = 本轮 wall / (m+1)，中位数就是 decode 的真实单 token 成本。
        if m + 1 > 0 {
            mrec("spec.round.pertok", t_all / (m as u32 + 1));
        }
        // **未归因余量**（M5-c）：round 减去已分相（verify/fold/propose/finish）。
        // 恒正才有意义；若贴近 0 说明分相齐了，剩下要优化的都在分相里。
        {
            let acc = t_verify + t_rollback + t_propose + t_finish0.elapsed();
            mrec("spec.round.rest", t_all.saturating_sub(acc));
        }
        if t_snap > std::time::Duration::ZERO {
            mrec("spec.snap", t_snap);
        }
        if t_rollback > std::time::Duration::ZERO {
            let tag = if records.len()
                == self.device.spec_dev().pool.gdn_count()
                    * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER
            {
                "spec.fold"
            } else {
                "spec.replay"
            };
            mrec(tag, t_rollback);
        }
        if t_propose > std::time::Duration::ZERO {
            mrec("spec.propose", t_propose);
        }
        mcnt("spec.rounds", 1);
        mcnt("spec.tokens", (m + 1) as u64);
        mcnt("spec.accepted", m as u64);
        mcnt("spec.pos.last", (pos + m + 1) as u64);
        if degraded_now {
            mcnt("spec.deg.rounds", 1);
            mrec("spec.round.deg", t_all);
        } else {
            mrec("spec.round.spec", t_all);
        }
        mrec(
            if batch {
                "spec.finish.batch"
            } else {
                "spec.finish"
            },
            t_finish0.elapsed(),
        );
        if prof {
            owl_shared::log_info!("spec-prof", "pos={pos} total={t_all:?} verify={t_verify:?} rollback={t_rollback:?} propose={t_propose:?} snap={t_snap:?} m={m} deg={degraded_now}"
            );
        }
        // **长上下文 decode 分相**（2026-11-29）：130K 后 decode 速度有台阶，
        // 每 64 轮打一行，分开看 verify / propose / rollback，避免只凭
        // turn 级 t/s 把“输出变长 / AL 变化 / verify 变慢”混在一起。
        if pos >= 120_000 && self.device.spec_rt().rounds().is_multiple_of(64) {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            owl_shared::log_info!(
                "decode-ctx",
                "sid={sid:#x} pos={pos} round={} total={:.1}ms verify={:.1}ms propose={:.1}ms rollback={:.1}ms snap={:.1}ms m={m} emit={} batch_w={:?} deg={degraded_now}",
                self.device.spec_rt().rounds(),
                ms(t_all),
                ms(t_verify),
                ms(t_propose),
                ms(t_rollback),
                ms(t_snap),
                m + 1,
                batch_w
            );
        }
        self.ingress
            .turns
            .pending_events
            .pop_front()
            .ok_or_else(|| owl_models::ModelError::Msg("spec 轮零事件(空块?)".into()))
    }
}
