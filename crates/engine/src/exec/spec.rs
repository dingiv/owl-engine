//! spec 轮机器(execute_spec_round)+ 块表写 + GDN 快照
use super::*;
use crate::spec_runtime::DraftHead as _;

use owl_models::ModelError;

/// **采样惩罚的历史窗**(tok):只回看最近这么多已发 token。
///
/// 口径 = 与裸 decode 的 `hist` 同式(逐 token 追加、窗口截尾),不是配置项:
/// 它约束的是"惩罚集有多大",过大会让长思考被无谓压制。
const SPEC_HIST_KEEP: usize = 64;

/// 自适应 depth 的观察窗（轮）：DOCS 29.7k 的 d7 尾部在第 8 轮后已足够
/// 稳定；16 轮会把 d7 的税拖得过长。
/// **verify 的逐行视图表**(KVMem 部分驻留档;v2 臂)。
///
/// 只在会话链真的含 `PENDING_LOAD_PLACEHOLDER` 时构造;无洞时保持旧 dense
/// 路径(逐字不变)。`bt8` 是 `[rows, nb]`,每行一条视图页链;`lens` 是视图内
/// token 数(不是逻辑 pos);`slots` 仍是会话链物理页的扁平槽号(K/V 写入位)。
struct VerifyViewTables {
    bt8: Vec<f32>,
    lens: Vec<f32>,
    slots: Vec<f32>,
    /// **单链页表**(共用的那一条,= 最后一行最长的视图):FI 臂的
    /// `fi_indices` 直接吃它 —— FI 的页表通道不是 `bt8` 矩阵,
    /// 而是"一条页链 + `ctx_total`"。2026-10-27 加。
    pages: Vec<u32>,
}

const SPEC_ADAPTIVE_WARMUP_ROUNDS: u32 = 8;
/// 本轮**提交面** live 草稿数 P：预算 rem 个 token 时最多 P+1 个提交行。
/// rem=1 ⇒ P=0（裸 decode，调用方不应发 spec）；rem>=2 ⇒ P=min(K, rem-1)。
///
/// ⚠️ **只裁提交/接受，不裁 verify 图**：verify 图与 FI plan 恒为 `K+1` 行
/// （2026-10-25 P0 判例；图形状改小会复用满宽 CUDA graph 并自旋）。
/// **C4（2026-11-28）**：只有单路/W1 轮才更新**轮成本降级账**。
///
/// 合批（W≥2）轮的轮成本包含 batch verify + 另一 turn 的 finish；若照常写入
/// `round_cost_ewma`/`recent_ms`，盈亏线会被抬高 ⇒ 可能在 W2 下误降级；
/// A 离开后 EWMA 仍高（α=0.15）⇒ B 恢复单流速度被延迟。合批轮的 AL 账
/// （`m`/接受率）仍照记；只是**成本/降级窗口不记**，保持 per-turn 口径。
fn degrade_accounting_on(batch_w: Option<usize>) -> bool {
    batch_w.map_or(true, |w| w <= 1)
}

fn live_depth_for_budget(depth: usize, remaining: usize) -> usize {
    if remaining <= 1 {
        0
    } else {
        depth.min(remaining - 1)
    }
}
/// **深度阶梯的动作**(P1-⑤,2026-11-03)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LadderAct {
    /// 不动
    Hold,
    /// 档位真切了(调用方记日志/记指标)
    Moved,
}

/// 阶梯的一步判决(纯函数;降/升都带滞回,绝不抖动)。
///
/// **为什么双向**(实测:129 轮里 verify 占 21.4ms/轮 = 76%,AL 2.1 ⇒ 9.1ms/token;
/// 而 m0 全拒轮占比可达 60%+ ⇒ 深档在低收益段是纯浪费):
///
/// - **降**:高 AL 线(`down_line` = `adaptive_min_tpr`,缺省 3.0)连续
///   [`LADDER_DOWN_WINDOWS`] 个观察窗都够不着 ⇒ 切浅档(verify 行数 K+1 → dmin+1);
/// - **升**:浅档**饱和**(窗口内 ≥ [`LADDER_FULL_RATIO`] 的轮把 `depth_min`
///   全部吃满)连续 [`LADDER_UP_WINDOWS`] 个窗 ⇒ 回深档 —— 这是 vLLM
///   `next_num_draft_tokens` 的 "copy 检测" 同族信号(对 pi agent 的
///   "整段重写/复制粘贴"形状直接有效),只是判据落在接受账上而不在 lookup 上;
/// - **滞回**:两方向各自计数,切换即清零;观察窗由调用方给(≥
///   [`SPEC_ADAPTIVE_WARMUP_ROUNDS`] 轮)。
///
/// 返回 `(新 down 态, 新 low_windows, 新 full_windows, 动作)`。
pub(crate) fn depth_ladder_step(
    down: bool,
    depth_min: usize,
    rounds: u32,
    tokens: u32,
    full: u32,
    down_line: f32,
    low_windows: u8,
    full_windows: u8,
) -> (bool, u8, u8, LadderAct) {
    if rounds < SPEC_ADAPTIVE_WARMUP_ROUNDS {
        return (down, low_windows, full_windows, LadderAct::Hold);
    }
    let al = tokens as f32 / rounds as f32;
    if !down {
        // 高 AL 线:连续够不着 ⇒ 降
        if al < down_line {
            let n = low_windows.saturating_add(1);
            if n >= LADDER_DOWN_WINDOWS {
                (true, 0, 0, LadderAct::Moved)
            } else {
                (false, n, 0, LadderAct::Hold)
            }
        } else {
            (false, 0, 0, LadderAct::Hold)
        }
    } else {
        // 浅档饱和 ⇒ 升(饱和 = 把 depth_min 全吃满的轮占比够高)
        let full_ratio = full as f32 / rounds as f32;
        let sat = full_ratio >= LADDER_FULL_RATIO && al >= depth_min as f32 + 0.5;
        if sat {
            let n = full_windows.saturating_add(1);
            if n >= LADDER_UP_WINDOWS {
                (false, 0, 0, LadderAct::Moved)
            } else {
                (true, 0, n, LadderAct::Hold)
            }
        } else {
            (true, 0, 0, LadderAct::Hold)
        }
    }
}

/// 降档需要连续几个观察窗(缺省 2;一窗就切 = 太敏感,与 B4 确认制同口径)
const LADDER_DOWN_WINDOWS: u8 = 2;
/// 升档需要连续几个饱和窗(缺省 2;升档更保守 —— 误升只在下一窗降回来)
const LADDER_UP_WINDOWS: u8 = 2;
/// "浅档饱和"的轮占比门(吃满 `depth_min` 的轮 ≥ 一半)
const LADDER_FULL_RATIO: f32 = 0.5;

/// **两半表 (max 值, 索引) 合并**(2026-10-26 分布式 argmax)。
///
/// `a` / `b` = 每行 2 个 f32(`[val, idx]`),`a` = rank0(低半词表),
/// **平局归 rank0** —— 与旧 host fold 的「取最小索引」逐位一致。
/// 返回每行**全局索引**(f32 过线,与 `tok` 槽同口径)。
fn dist_argmax_merge(a: &[f32], b: &[f32], half_vocab: usize) -> Result<Vec<f32>> {
    if a.len() != b.len() || !a.len().is_multiple_of(2) {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "分布式 argmax 行尺寸不符:a={} b={}(应为 2×行数)",
                a.len(),
                b.len()
            ),
        });
    }
    let rows = a.len() / 2;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let (va, ia) = (a[2 * r], a[2 * r + 1]);
        let (vb, ib) = (b[2 * r], b[2 * r + 1]);
        let idx = if vb > va {
            ib as usize + half_vocab
        } else {
            ia as usize
        };
        out.push(idx as f32);
    }
    Ok(out)
}

/// **批图候选的逐 turn 行组切片**（2026-11-27）。
///
/// `cand` 的布局由 `topk32_of_logits`（`Topk32Merge`）定义：
/// `[值块 total_rows·K ‖ 索引块 total_rows·K]`，**不是** `[rows, width]` 行主序。
/// 因此不能按 `ti·rows_per·row_bytes` 切一段连续字节（会跨两个块）——
/// 这里按「值块 + 索引块」各切 `rows_per·K`，拼成与单 turn 同形的
/// `[2·rows_per·K]`（供 `parse_local_cands`/`merge_sample_cands` 消费）。
fn cand_row_block(all: &[f32], ti: usize, rows_per: usize, total_rows: usize) -> Result<Vec<f32>> {
    const K: usize = 32;
    let need = 2 * total_rows * K;
    if all.len() < need {
        return Err(ModelError::EngineInvariant {
            what: format!("batch verify cand 槽 {} < {need}", all.len()),
        });
    }
    // 行组边界：`ti` 必须落在 `[0, total_rows / rows_per)`，否则 evict 为
    // 响亮拒（切片越界不许 panic）。
    if rows_per == 0 || !total_rows.is_multiple_of(rows_per) || ti >= total_rows / rows_per {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "batch verify cand 行组越界:ti={ti} rows_per={rows_per} total_rows={total_rows}"
            ),
        });
    }
    let lo = ti * rows_per * K;
    let hi = lo + rows_per * K;
    let ib = total_rows * K;
    let mut v = Vec::with_capacity(2 * rows_per * K);
    v.extend_from_slice(&all[lo..hi]);
    v.extend_from_slice(&all[ib + lo..ib + hi]);
    Ok(v)
}

/// 单 turn spec 轮的**准备半**（快照/草稿/verify 输入账）。批 verify 会先对
/// 两个 turn 各跑一次本函数，再统一做 target verify。
pub(crate) struct SpecPrepared {
    token: u32,
    pos: usize,
    /// DFlash2 文本影子序列的紧凑 position（target `pos` 不含图片剔除）。
    draft_pos: usize,
    depth: usize,
    gdn_slot: usize,
    sid: u64,
    dflash_graph_ok: bool,
    vlm_delta: i64,
    rope_delta: i64,
    t0: Option<std::time::Instant>,
    t_round: std::time::Instant,
    t_snap: std::time::Duration,
    t_drafts: std::time::Duration,
    drafts: Vec<u32>,
    proposal_q: Option<crate::exec::proposal_q::DraftQ>,
    live: usize,
    block: Vec<u32>,
    rows_n: usize,
    sampler_on: bool,
    sampler_cfg: crate::sampler::SamplerCfg,
    use_cand: bool,
    hist: Vec<u32>,
    /// **设备端重复惩罚集**（`penalty_history`：最近 256 个已提交 token，
    /// 去重升序 + 哨兵填充）。单 turn 由 verify 图的 `rep_hist` 槽消费；
    /// **合批图只有一份共享槽**（逐 turn 不同）⇒ 批路径在 host 侧对候选值
    /// 补一次（与设备同式：正除负乘）。
    rep_hist: Vec<u32>,
    seed_base: u64,
    xqa_pt_v: Vec<f32>,
    /// 批 verify 预计算结果（None = 本函数自己跑 verify_round）
    verify: Option<SpecVerify>,
    /// 本 turn 属于多路合批轮（finish 走两 rank 对称的 eager fold）
    batch: bool,
    /// 合批轮里本 turn 的行组号（0..W）：fold 从批图记录的 `turn_idx·rows_per` 行起折。
    turn_idx: Option<usize>,
    /// 合批轮宽度 W（= 本轮批图的行组数）；None = 单 turn。
    batch_w: Option<usize>,
}

pub(crate) struct SpecVerify {
    ids: Vec<u32>,
    hidden: owl_iface::contract::Bytes,
    records: Vec<owl_iface::contract::Bytes>,
    hidden_owned: bool,
    row_logits: Option<Vec<f32>>,
    cand_rows: Option<Vec<Vec<(f32, u32)>>>,
    elapsed: std::time::Duration,
}

impl<D: DeviceClient> crate::running::RunningEngine<D> {
    /// spec 轮准备半：快照、草稿、verify 块与采样账；不做 target verify。
    async fn prepare_spec_round(
        &mut self,
        token: u32,
        pos: usize,
        gdn_slot: usize,
        grew: bool,
        depth: usize,
    ) -> Result<SpecPrepared> {
        if depth == 0 || depth > self.dev.spec_rt.depth {
            return Err(ModelError::Msg(format!(
                "spec round depth={depth} 越界（max={}）",
                self.dev.spec_rt.depth
            )));
        }
        let sid = self.turns.active()?.session_id;
        let draft_pos = self.turns.active()?.draft_text_pos();
        // 并发档：每草稿 ring 各有一张 propose/select 图（K/V 叶在捕获期
        // 烘成该 ring 的独立块），按本 turn 的 GDN 行选；不再有“ring0 才走图、
        // ring1 落 eager”的第二套路径。
        let dflash_graph_ok = self
            .dev
            .graphs
            .dflash_for(self.turns.active()?.gdn_slot)
            .is_some();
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
            let act = self.turns.active()?;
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
        let mut proposal_q = self.tspec()?.spec_q_host.take();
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
            let act = self.turns.active()?;
            let rem = act.max_new.saturating_sub(act.out.len());
            live_depth_for_budget(depth, rem)
        };
        if live < depth {
            mcnt("spec.tail.cap", 1);
        }

        // ③ verify 块 [anchor, d1..dk] @ pos..pos+depth:图态(一次 replay
        // + fold 记录)或 eager fallback(旧 verify_forward)。fold 记录
        // = 每层 8 件(conv 三 raw + 递推五件)。
        let block: Vec<u32> = std::iter::once(token)
            .chain(drafts.iter().copied())
            .collect();
        // verify 行数 = anchor + 草稿(depth+1;与图的 depth1 桶同宽)
        let rows_n = block.len();
        // A11:采样接受开关 + 采样参数 + 惩罚历史(必须在借 verify_graph 前取好)
        let (sampler_on, sampler_cfg) = {
            let act = self.turns.active()?;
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
                .dev
                .graphs
                .verify_slot(depth, 0)
                .is_some_and(|g| g.has_output("cand"));
        let hist: Vec<u32> = {
            let act = self.turns.active()?;
            let tail = act.prompt_ids.len().saturating_sub(SPEC_HIST_KEEP);
            act.prompt_ids[tail..]
                .iter()
                .chain(act.out.iter())
                .copied()
                .collect()
        };
        // 设备端惩罚集（与单 turn `verify_dev` 写 `rep_hist` 的口径**同一函数**）。
        let rep_hist = if sampler_on && sampler_cfg.rep_penalty > 1.0 {
            let act = self.turns.active()?;
            crate::sampler::penalty_history(&act.prompt_ids, &act.out)
        } else {
            Vec::new()
        };
        let seed_base = {
            let act = self.turns.active()?;
            act.seed
                .unwrap_or_else(|| act.id.wrapping_mul(0x9E3779B97F4A7C15))
        };
        // XQA 页表:在借 self.dev.graphs.verify 之前算好(自 sessions 取真块链)
        let xqa_pt_v = self.xqa_pt_of(sid);

        Ok(SpecPrepared {
            token,
            pos,
            draft_pos,
            depth,
            gdn_slot,
            sid,
            dflash_graph_ok,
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
            dflash_graph_ok,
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
        let (ids, hidden, records, hidden_owned, row_logits, cand_rows, t_v) =
            if let Some(v) = verify {
                (
                    v.ids,
                    v.hidden,
                    v.records,
                    v.hidden_owned,
                    v.row_logits,
                    v.cand_rows,
                    v.elapsed,
                )
            } else {
                self.verify_round(
                    &block, pos, gdn_slot, sampler_on, rope_delta, &xqa_pt_v, sid, depth, use_cand,
                )
                .await?
            };
        let t_verify = t_v;
        if prof {
            owl_shared::log_info!("spec-prof", "pos={pos} verify={:?}", t0.unwrap().elapsed());
        }
        // **相位归因**（2026-11-27 P2）：accept（采样/AL/降档账）与 finish 总耗
        // 进 metrics（纯宿主时钟；/debug/metrics 读均值）。`batch` 分档，避免
        // 单流与合批混在一起。
        let t_finish0 = std::time::Instant::now();
        let t_acc0 = std::time::Instant::now();
        // **M2 的单流路径不需要任何镜像**：slot 0 的 fold/dflash 绑的就是 `verify`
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
                    // **DFlash2 拒绝采样**(2026-10-31 合流):q 路径需要的是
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
                    // 非 DFlash2(MTP/Dumb):旧「目标抽样 == draft」等价式。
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
                    &self.dev.spec_rt.q_dump,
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
                let vocab = self.dev.boot.model.vocab_size();
                if lg.len() < rows_n * vocab {
                    return Err(ModelError::Msg(format!(
                        "spec logits 槽尺寸不符:得 {} < {}×{}",
                        lg.len(),
                        rows_n,
                        vocab
                    )));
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
                    // 非 DFlash2（MTP/Dumb）：旧「目标抽样 == draft」等价式。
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
        } else {
            // **argmax/greedy 路**:只比 target live 前 P 个 draft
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
        // **边际名次探针**（只在 `dflash_walk` 消融臂记账；2026-11-03 S0 第二量具）：
        //
        // 目标在第 0 个草稿位选中的 token（`emitted[0]`；m=0 时它就是 bonus =
        // 目标自己的抽样）在草稿**边际候选表**里的名次。
        // 量的是"扇宽 W 的第一层能捞回多少"：AL_star(W) ≈ 1 + P(rank < W)。
        // 名次在表外 = `spec.cand.rank_miss`（该 token 根本不在 top-16）。
        if self.dev.spec_rt.dflash_walk != owl_shared::config::DflashWalk::Conditional {
            let (picked, row) = {
                let t = self.tspec()?;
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
        if self.dev.spec_rt.adaptive_depth {
            // ── **P1-⑤ 双向深度阶梯**(2026-11-03)──
            //
            // 旧实现"只降不升"+ 位置门:一次误判吃到 turn 末;而 verify 占一轮
            // 76% 的实测下,低收益段留在深档是纯浪费、复制粘贴段留在浅档是纯亏。
            // 判据全落在**接受账**上(down = AL 够不着;up = 浅档吃满饱和),
            // 与 vLLM 的 copy 检测同族但不需要额外的 lookup 信号。
            let (min_depth, down_line) = (
                self.dev.spec_rt.depth_min,
                self.dev.spec_rt.adaptive_min_tpr,
            );
            let t = self.tspec()?;
            t.adaptive_rounds = t.adaptive_rounds.saturating_add(1);
            t.adaptive_tokens = t.adaptive_tokens.saturating_add((m + 1) as u32);
            if t.adaptive_downshift && m >= min_depth {
                // 浅档饱和:本轮把 `depth_min` 全部吃满(还有 bonus)
                t.adaptive_full_rounds = t.adaptive_full_rounds.saturating_add(1);
            }
            let (rd, tk, fu) = (t.adaptive_rounds, t.adaptive_tokens, t.adaptive_full_rounds);
            let (down0, lw, fw, act) = depth_ladder_step(
                t.adaptive_downshift,
                min_depth,
                rd,
                tk,
                fu,
                down_line,
                t.adaptive_low_windows,
                t.adaptive_full_windows,
            );
            t.adaptive_low_windows = lw;
            t.adaptive_full_windows = fw;
            t.adaptive_downshift = down0;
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
                    "pos={pos} 深度阶梯:{} → {}(窗 {rd} 轮 / {tk} tok / 饱和 {fu} 轮;线 {down_line:.2})",
                    if to_min { depth } else { min_depth },
                    if to_min { min_depth } else { depth },
                );
            } else if rd >= SPEC_ADAPTIVE_WARMUP_ROUNDS {
                // 本窗不切 ⇒ 重开窗(累计平均会拖到几十轮才看见尾部衰减)
                t.adaptive_rounds = 0;
                t.adaptive_tokens = 0;
                t.adaptive_full_rounds = 0;
            }
        }
        // B4 自适应降级态机(§6.24;DFlash2 专属 —— 同步机制走 dflash encode)
        // 2026-10-12 深夜重放 + 滚动 AL 窗口:连击 streak 会被"偶发 m=1"
        // 破解(随机域 AL≈1.1 时 9.3 t/s 案),窗口均值 < 盈亏线即降级
        let degraded_now;
        if degrade_on && self.dev.spec_rt.dflash_tap_count > 0 && self.boot.probes.degrade_after > 0
        {
            let (degrade_after, probe_every0) =
                (self.boot.probes.degrade_after, self.boot.probes.probe_every);
            // **探测轮取证**(2026-11-03 立案):本轮进降级态 ⇒ 这一轮就是“反悔探测”。
            // 若探测长期 m=0 而普通轮 AL 正常 ⇒ 探测路径本身坏了(草稿面/位置面)。
            let was_probe = self.tspec_ref()?.spec_degraded;
            // 轮成本口径的引擎级保鲜值（借用 `tspec()` 前取出，见下）
            let last_round_ms = self.dev.spec_rt.last_round_ms;
            let probe_line = if was_probe {
                Some(format!(
                    "pos={pos} m={m} depth={depth} d={:?} ids={:?}",
                    &drafts[..depth.min(drafts.len())],
                    &ids[..(depth + 1).min(ids.len())]
                ))
            } else {
                None
            };
            let spec = self.tspec()?;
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
            degraded_now = self.tspec_ref()?.spec_degraded;
        }
        mrec(
            if batch {
                "spec.accept.batch"
            } else {
                "spec.accept"
            },
            t_acc0.elapsed(),
        );
        // P0 修(2026-10-12):降级态在 emit 循环前定格 —— 预算/EOS 会在
        // 循环内 complete()(active 被取走),循环后触 tspec() = panic
        // mcnt("spec.pos.last", ...) 在 metrics 段(pos+m+1 gauge)
        // 对齐探针(E5-DF3 AL=0 排查):drafts vs 目标验证行逐位对照 ——
        // 附近命中(drafts[i]==ids[i±1]) = 位移对齐 bug;全散 = 分布质量
        if self.boot.probes.dflash_probe || self.boot.probes.draft_trace {
            let hits = draft_alignment_hits(&drafts, &ids, depth);
            owl_shared::log_debug!(
                "dflash-probe",
                "pos={pos} ids={:?} {}",
                &ids[..depth.min(ids.len())],
                hits.join(" ")
            );
        }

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
            let act = self.turns.active()?;
            act.out.len().saturating_add(toks.len()) >= act.max_new
        };
        // **S3：单 turn 兜底** —— propose 图读自己的输入槽，把本 ring 单 verify
        // 图的 taps 拷进去（批轮由 `stage_batch_all` 直接拷批图行组）。
        if !batch && dflash_graph_ok {
            self.stage_propose_taps(gdn_slot, depth).await?;
        }
        // **⑦-a 提前发射 + 收割前移**（2026-11-03 发射 / 2026-11-27 收割前移）：
        // propose 只吃 verify 的 taps 与本轮 anchor，与 ⑥ 的 fold（写主池）无
        // 数据依赖。发射后**立刻收割**（D2H 事件在 fold 之前记入 ⇒ 只等 propose），
        // 随后 fold/emit/prep 在 GPU 上排成连续流水；旧形态在 fold 之后收割，
        // 事件只能等 fold 跑完（同流 FIFO）⇒ 白丢一段。
        let mut early_propose = if !round_done_early
            && !degraded_now
            && dflash_graph_ok
            && self
                .dev
                .spec_rt
                .drafter
                .as_ref()
                .map(|d| d.as_dflash2().is_some())
                .unwrap_or(false)
        {
            let ts = std::time::Instant::now();
            let p = self
                .dflash_propose_launch(m, pos, draft_pos, toks[m])
                .await?;
            t_propose += ts.elapsed();
            Some(p)
        } else {
            None
        };
        // **⑦-a' 收割前移**（2026-11-27）：harvest 的 D2H 事件在 propose 之后、
        // fold 之前记入 ⇒ 只等 propose；随后 fold/emit/prep 在 GPU 上排成
        // 连续流水。旧形态在 fold 之后才记事件 ⇒ 白等一次 fold（单流 FIFO）。
        let early_drafts = if let Some(p) = early_propose.take() {
            let ts = std::time::Instant::now();
            let lookup = self.dflash_lookup_for_tail(&emitted)?;
            let d = self.dflash_propose_harvest(p, lookup.as_ref()).await?;
            t_propose += ts.elapsed();
            Some(d)
        } else {
            None
        };
        if let Some(d) = early_drafts.clone() {
            self.tspec()?.spec_drafts_host = Some(d);
        }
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
        // `fold 图` ≡ `eager fold`（27B / DFlash2 d7 / 2 段 × 48 tok，逐 token），
        // 且 fold 图 1.0ms vs eager 11.0ms（10×）。但**合批路径**用 fold 图仍会让
        // 文本退化（eager 正常）⇒ 批路径另有隐患（同一次 boot 里连做两次 fold +
        // 两次 stage 的交错）。在把门扩到「两会话并发」并修好之前，并发/第二路
        // 继续保守走 eager；`[probes] force_eager_fold` / 运行期 setter 供门禁使用。
        // **2026-11-26 定谳（worktree m2-tp2-race）**：旧的 "M2⇒强制 eager"
        // 前提（"fold 图在并发/第二路写坏状态"）是 `conv_fwd` batch 推导
        // 只跑 seq 0 的连带症状，根因已由 82357c30 修掉；且实测 **eager fold
        // 在 TP2 下算术错误**（`force_eager_fold=true` 单流即乱码，与合批无关），
        // 而 fold 图在 TP2 双流下正确。⇒ 让 M2 重新走 fold 图（同时省 ~20ms/轮）。
        let eager_fold = self.boot.probes.force_eager_fold || self.dev.spec_rt.force_eager_fold;
        // **批记录直折**（2026-11-27）：合批轮里 `records` 直接就是**同宽**批 verify
        // 图的 W×rows_per 行记录块（stage 不再搬）⇒ fold 用 `cu=[lo, lo+rows]` 折本 turn 那一段。
        let fold_lo = turn_idx.zip(batch_w).map(|(t, w)| (w, t * (depth + 1)));
        // **verify-split**（2026-11-27）：verify 图不写主池 ⇒ 满接受也必须用
        // fold 把已接受前缀提交回主池（pool 在 verify 后仍是 state@pos）。
        let verify_split = self.spec_verify_split(depth);
        let need_fold = m < depth || verify_split;
        let foldable = records.len()
            == self.dev.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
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
                    self.boot.cfg.knobs.prefix_cache && self.dev.pool.snap_capacity() > 0;
                let boundary = snap_consumer
                    .then(|| {
                        Self::decode_boundary_in(
                            pos,
                            pos + m + 1,
                            self.dev.pool.geom.page,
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
                    // prompt 后的第一张页边界留作下一轮 follow-up 的复用点；
                    // 其余 spec 生成段边界仍是 Transient/History。
                    let prompt_len = self.turns.active()?.prompt_ids.len();
                    let page = self.dev.pool.geom.page;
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
                    let (dev, peer) = (&mut self.dev, self.peer.as_mut());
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
                let face = self.dev.graphs.session.face_mut();
                face.free(&[replay_hidden.id]).await?;
            }
            t_rollback = ts.elapsed();
        }
        self.tspec()?.spec_snap_valid = false;

        // ⑥ 提交:fed = bonus 位(F');发射 = 接受 drafts + bonus(m+1)
        // (A11:采样档 emitted = 采样表前 m+1 位;贪心档 = ids[..=m])
        let toks: Vec<u32> = emitted;
        {
            let act = self.turns.active_mut()?;
            act.fed = pos + m + 1;
        }
        // ⚠️ **不要在 spec 轮里拍页边界快照**(2026-10-19 试过并撤回):
        // ①`act.out` 的提交在本函数更后面 ⇒ 此处 `fed` 领先 `out`,
        // `capture_gdn_snap` 的 `tokens_upto` 立刻报"token N 未喂"(实测);
        // ②即便挪到提交之后,spec 轮**大多跨过**边界、状态已过界 ⇒ 按边界键存
        // = 静默错值。中段回卷法(用 `fold` 族把状态卷到边界再拍)见
        // `docs/arch/agent-服务面-设计与施工.md` §9.1(5)a —— 未做。
        let _ = sid;

        // ⑦ extend + propose(同迭代消费 verify hidden;产出下轮草稿
        // host 账)。DFlash2 = encode + 噪声块 propose;图态 = 桶 m 一发
        // (MTP);eager fallback = propose_round(MTP)。
        // **预算尽则不再 propose**:tail 轮的 target 只算到 live 行，
        // 未算的 tap 行不能给下一轮满 W 草稿；此轮已是末轮，直接省掉。
        let round_done = {
            let act = self.turns.active()?;
            act.out.len().saturating_add(toks.len()) >= act.max_new
        };
        // **降级态不产草稿**:本轮已判"裸 decode"(或继续保持降级)⇒ 草稿无人
        // 消费(下一次探测在 8~64 步后),产了只会变成陈旧账(见 `acquire_drafts`
        // 注)。恢复轮(`degraded_now = false`)照常产 —— 下一轮正好接上。
        if !round_done && !degraded_now {
            if early_drafts.is_none() {
                // MTP / eager / 无图路径：DFlash2 图态已在上面提前发射并收割。
                // DFlash2 lookup 草稿:历史 = prompt_ids + out(含当前 token)
                // + 本轮 verify 块 `toks`(ids[0..=m];末位 bonus 是下一轮 anchor)。
                let lookup = self.dflash_lookup_for_tail(&toks)?;
                let d2_arc7 = self
                    .dev
                    .spec_rt
                    .drafter
                    .as_ref()
                    .and_then(|d| d.dflash2_arc());
                if let Some(d2) = d2_arc7 {
                    let ts = std::time::Instant::now();
                    // E5-DF4:图态(单图一轮 encode+propose);图降级才走 eager 路
                    if dflash_graph_ok {
                        let d = self
                            .dflash_graph_round(m, pos, draft_pos, toks[m], lookup.as_ref())
                            .await?;
                        t_propose += ts.elapsed();
                        self.tspec()?.spec_drafts_host = Some(d);
                    } else {
                        // **本 turn 的 ring 图**（2026-11-26）：taps 必须来自本 turn 的
                        // verify 图，否则 eager dflash 臂会读别的 turn 的 taps。
                        let taps: Vec<owl_iface::contract::Bytes> =
                            (0..self.dev.spec_rt.dflash_tap_count)
                                .map(|i| {
                                    self.dev
                                        .graphs
                                        .verify_slot(depth, 0)
                                        .ok_or_else(|| ModelError::EngineInvariant {
                                            what: format!(
                                            "dflash 模式要求 verify 图(taps 输出; ring={gdn_slot})"
                                        ),
                                        })?
                                        .output_block(&format!("tap{i}"))
                                        .ok_or_else(|| ModelError::EngineInvariant {
                                            what: format!("tap{i} 输出槽缺席(草稿档位不一致)"),
                                        })
                                })
                                .collect::<Result<Vec<_>>>()?;
                        self.dflash_encode(&d2, &taps, m, draft_pos).await?;
                        let fp = pos + m + 1;
                        let draft_fp = draft_pos + m + 1;
                        let bonus = toks[m];
                        let d = self
                            .dflash_propose(bonus, fp, draft_fp, lookup.as_ref())
                            .await?;
                        if (self.boot.probes.dflash_probe || self.boot.probes.draft_trace)
                            && self.dev.spec_rt.stats.rounds < 3
                        {
                            let toks_txt = self.boot.tok.decode(&d);
                            owl_shared::log_debug!(
                                "dflash-probe",
                                "pos={fp} bonus={bonus} drafts={d:?} txt={toks_txt:?}"
                            );
                        }
                        t_propose += ts.elapsed();
                        self.tspec()?.spec_drafts_host = Some(d);
                    }
                } else if self.dev.graphs.has_propose(depth) {
                    let ts = std::time::Instant::now();
                    let d = self.propose_graph_step(m, &toks, pos, depth).await?;
                    t_propose += ts.elapsed();
                    self.tspec()?.spec_drafts_host = Some(d);
                } else if self.dev.spec_rt.drafter.is_some() {
                    let ts = std::time::Instant::now();
                    let nd = self.propose_round(&hidden, m, &toks, pos, depth).await?;
                    t_propose += ts.elapsed();
                    // 块 → host(轮首消费;块即焚)
                    let mut buf = vec![0u8; 4 * depth];
                    {
                        let face = self.dev.graphs.session.face_mut();
                        face.dtoh(&nd, &mut buf).await?;
                        face.free(&[nd.id]).await?;
                    }
                    self.tspec()?.spec_drafts_host = Some(
                        buf.chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                            .collect(),
                    );
                }
            }
        } else {
            self.tspec()?.spec_drafts_host = None;
            mcnt("spec.propose.skip", 1);
        }
        if hidden_owned {
            // eager 路的 hidden = 竞技场根块,收割后归池;图态 = 图输出槽
            // (持久复用,free = 炸图,M4 立案注记)
            let face = self.dev.graphs.session.face_mut();
            face.free(&[hidden.id]).await?;
        }

        // ⑧ 逐 token 发射(eos/预算;事件入队,pump 逐个出)
        self.dev.spec_rt.stats.rounds += 1;
        self.dev.spec_rt.stats.sum_m += m;
        if m == depth {
            self.dev.spec_rt.stats.full += 1;
        } else if m == 0 {
            self.dev.spec_rt.stats.zero += 1;
        } else {
            self.dev.spec_rt.stats.partial += 1;
        }
        // E4:m 直方图进 metrics(tag 有界 0..=7;/debug/metrics 直读,
        // 免日志 grep;AL 均值 = spec.accepted/spec.rounds 同源可算)
        mcnt(&format!("spec.m{m}"), 1);
        // **先落本 turn 诊断账,再发事件**:`sample_and_emit` 可能在预算尽/
        // EOS 时把活跃 turn 收掉;若等发完再 `tspec()` 会命中"活跃 0 个"。
        {
            let ts = self.tspec()?;
            ts.spec_rounds += 1;
            ts.spec_accepted += m as u64;
            ts.spec_emitted += (m + 1) as u64;
        }
        let ts = std::time::Instant::now();
        let mut evq = std::collections::VecDeque::new();
        for &t in &toks {
            let ev = self.sample_and_emit(t).await?;
            // 预算尽的末 token 走 Token + pending Completed(见 phases)——
            // 故 active 已尽也算 done,余段作废
            let done = matches!(ev, TurnEvent::Completed { .. }) || self.turns.active.is_empty();
            evq.push_back(ev);
            if done {
                break; // eos/预算:余段作废
            }
        }
        mrec("spec.emit", ts.elapsed());
        // ⚠️ **不许覆盖**:预算尽时 `sample_and_emit` 已把终态 Completed 压入
        // 本队列(它同时返回 Token),直接赋值 = 丢掉 Completed → actor 永不
        // 派发终态 → handler 卡在 recv → 客户端一帧不收且不 EOF(2026-10-13
        // 定谳:spec 档 + 跑满预算的请求挂死,**与流式无关**)。
        // 序:本轮 Token… 之后接终态事件。
        let mut merged = evq;
        merged.append(&mut self.turns.pending_events);
        self.turns.pending_events = merged;
        // E5-M5:spec 分相落账(/debug/metrics;与 spec_stats 同源双面)
        let t_all = t_round.elapsed();
        // 轮成本口径的唯一真源（见 `SpecRuntime::last_round_ms` 注）。
        // **C4**：合批轮不写（它含另一 turn 的 verify/finish）——否则 W1 下一轮
        // 会读到膨胀值，且 A 离开后 B 的降级账被污染。
        if degrade_on {
            self.dev.spec_rt.last_round_ms = t_all.as_secs_f32() * 1000.0;
        }
        mrec("spec.round", t_all);
        mrec("spec.verify", t_verify);
        if t_snap > std::time::Duration::ZERO {
            mrec("spec.snap", t_snap);
        }
        if t_rollback > std::time::Duration::ZERO {
            let tag = if records.len()
                == self.dev.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER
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
        if pos >= 120_000 && self.dev.spec_rt.stats.rounds.is_multiple_of(64) {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            owl_shared::log_info!(
                "decode-ctx",
                "sid={sid:#x} pos={pos} round={} total={:.1}ms verify={:.1}ms propose={:.1}ms rollback={:.1}ms snap={:.1}ms m={m} emit={} batch_w={:?} deg={degraded_now}",
                self.dev.spec_rt.stats.rounds,
                ms(t_all),
                ms(t_verify),
                ms(t_propose),
                ms(t_rollback),
                ms(t_snap),
                m + 1,
                batch_w
            );
        }
        self.turns
            .pending_events
            .pop_front()
            .ok_or_else(|| owl_models::ModelError::Msg("spec 轮零事件(空块?)".into()))
    }

    /// **多路 target verify**（M2）：一次 T=W·(depth+1) 前向（W = `preps.len()`，
    /// 必须等于一张已捕获的批宽）。
    ///
    /// 输入：各路 prepare 后的 block/pos/GDN 行；页表按行平铺。
    /// 图 = `spec_batch_verify`（v2 seq 臂；无 FI/XQA），输出留在图输出槽，
    /// 由 `stage_batch_turn` 逐 turn 拷回单 verify 图后走既有 finish。
    async fn verify_round_batch(
        &mut self,
        preps: &[&SpecPrepared],
        depth: usize,
    ) -> Result<std::time::Duration> {
        let width = preps.len();
        if width < 1 || self.dev.graphs.spec_batch_verify(width).is_none() {
            return Err(ModelError::EngineInvariant {
                what: format!("batch spec 宽度 {width} 无图（调度门应拦住）"),
            });
        }
        let rows_per = depth + 1;
        let total_rows = rows_per * preps.len();
        let page = self.dev.pool.geom.page.max(1);
        let nb = self.dev.pool.geom.nb;
        // **FI 面**(M2b):批图若带 FI 四件套槽,本轮必须写**逐序列**表
        // (`q_cu`/`indptr`/`last_len`/`indices`)+ 由引擎刷当轮真表。
        // 槽看**图**(拓扑事实),不看旋钮。
        // 门 = **槽在场** ∧ **臂在场**(与单 turn `fi_slots_on` 同律:槽恒在,
        // 但 v2 臂下 FI 面没人消费 —— 刷表/tables 都属白付)。
        let fi_on = self.boot.cfg.knobs.env.attn.verify_arm.uses_fi()
            && self
                .dev
                .graphs
                .spec_batch_verify(width)
                .map(|g| g.has_input("fi_q_cu"))
                .unwrap_or(false);
        let mut fi_q_cu: Vec<f32> = Vec::new();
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
            let chain = self.bank.session(p.sid)?.block_table.clone();
            let need = (p.pos + rows_per).div_ceil(page).max(1);
            if chain.len() < need {
                return Err(ModelError::Msg(format!(
                    "batch spec 页链 {} 页 < 本块需要 {need} 页（pos={} rows={rows_per}）",
                    chain.len(),
                    p.pos
                )));
            }
            if chain[..need].contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER) {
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
            Some(self.dev.pool.fi_plan_spec_batch(&fi_seqs)?)
        } else {
            None
        };
        let t_v = std::time::Instant::now();
        let t_fi = std::time::Instant::now();
        // **FI 表刷新先于入队**(与单 turn `verify_dev` 同律与同序):两 rank 各自
        // 刷自己的图账本,必须 `join2` 并发(单边先行 = 对端 AR 撞自旋)。
        if let Some(spec) = fi_spec {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            match peer {
                None => dev.batch_verify_plan_sync(spec, width).await?,
                Some(p) => {
                    let (r0, r1) = crate::exec::join2(
                        dev.batch_verify_plan_sync(spec, width),
                        p.batch_verify_plan_sync(spec, width),
                    )
                    .await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::exec::mrec(&format!("spec.batch.verify.fi.w{width}"), t_fi.elapsed());
        let t_step = std::time::Instant::now();
        {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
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
                    let (r0, r1) = crate::exec::join2(g0.step(&ins), g1.step(&ins)).await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::exec::mrec(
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
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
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
                        crate::exec::join2(g0.face_mut().sync(), g1.face_mut().sync()).await;
                    r1?;
                    r0?;
                }
            }
        }
        crate::exec::mrec(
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
    async fn stage_batch_all(
        &mut self,
        preps: &[&SpecPrepared],
        depth: usize,
        elapsed: std::time::Duration,
    ) -> Result<Vec<SpecVerify>> {
        let rows_per = depth + 1;
        let width = preps.len();
        let total_rows = rows_per * width;
        let n_records = self.dev.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
        // **记录不搬**（2026-11-27）：直折图把记录槽直接绑在**同宽**批图 `r{i}` 上，
        // fold 用 `cu=[turn·rows_per, …]` 折本 turn 那一段 ⇒ 每轮省数百条 D2D。
        // 直折图缺席时退回"搬记录 + 本 ring fold 图"（旧路，正确性等价）。
        let direct_rec = self.dev.graphs.has_fold_batch(width);
        // **批路径不再需要 verify_ring**（S3）：DFlash2 的 tap 走 propose
        // 输入槽、records 走 `fold_batch`（直折）、logits/cand 直读批图；
        // 只有 MTP 的 propose 还读 `hid`（它按 depth 绑 verify 图）。
        let is_dflash2 = self.dev.spec_rt.mode == crate::spec_runtime::SpecMode::DFlash2;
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
        let build = |graphs: &crate::graph::graph_fleet::GraphFleet<D>| -> Result<Vec<_>> {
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
        let c0 = build(&self.dev.graphs)?;
        let c1 = match self.peer.as_ref() {
            Some(p) => Some(build(&p.graphs)?),
            None => None,
        };
        let d_build = t_build.elapsed();
        let t_copy = std::time::Instant::now();
        // S3 清理：per-ring verify 图已删；只有 MTP 的 hid 拷贝需要排干 slot-0
        // verify 面（DFlash2 的 tap 目标已是 propose 输入槽，propose 前有全局排干）。
        let (dev, peer) = (&mut self.dev, self.peer.as_mut());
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
                let (r0, r1) = crate::exec::join2(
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
        let head_split = self.head_split_active();
        let half_vocab = self.dev.boot.model.logits_vocab();
        // **贪心 ids 才需要 `tok`/`tokv`**（2026-11-28）：采样档（候选/整行）
        // 的接受走 p/q 抽样，`ids` 完全没人读 ⇒ 跳过 D2H（DFlash2 默认采样，
        // 每轮省 2–3 次同步读）。混合批里只要有一路贪心才读。
        let need_ids = preps.iter().any(|p| !p.sampler_on);
        let t_tok = std::time::Instant::now();
        // ── 贪心档：批图 `tok` 槽（W·rows 行 argmax）一次读完，逐路切片 ──
        let toks = if !head_split && need_ids {
            self.dev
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
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "batch verify 图缺席(stage tokv)".into(),
                })?
                .read_output_f32("tokv")
                .await?;
            let p = self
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
        let vocab = self.dev.boot.model.vocab_size();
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
                    crate::running::concat_head_rows(&a_all[lo..hi], &b_all[lo..hi], v)?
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
                    Some(crate::exec::merge_sample_cands(
                        &cv, &pv, rows_per, half_vocab,
                    )?)
                } else {
                    Some(crate::exec::parse_local_cands(&cv))
                }
            } else {
                None
            };
            // **逐 turn 重复惩罚补偿**（2026-11-27）：批 verify 图的 `rep_hist`
            // 是**一份共享槽**（两个 turn 历史不同，设备端无法逐行施加）⇒
            // 批路径的候选值是无惩罚的。这里按本 turn 的惩罚集在 host 补一次
            // （与设备同式：正 logit 除、负 logit 乘；每个不同 token 一次）。
            let mut cand_rows = cand_rows;
            if let Some(rows) = cand_rows.as_mut() {
                let pen = p.sampler_cfg.rep_penalty;
                if pen > 1.0 && !p.rep_hist.is_empty() {
                    for row in rows.iter_mut() {
                        for (v, id) in row.iter_mut() {
                            if p.rep_hist.binary_search(id).is_ok() {
                                *v = if *v > 0.0 { *v / pen } else { *v * pen };
                            }
                        }
                    }
                }
            }
            // S3 清理：per-ring verify 图已删。批路径的 hid 取批图（DFlash2 不用；
            // MTP 已由调度门排除在批路径外），records 只走直折（`fold_batch`）。
            let bg = self.dev.graphs.spec_batch_verify(width).ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: format!("batch verify 图缺席(stage, width={width})"),
                }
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
        rows: Vec<crate::scheduler::SpecRow>,
    ) -> Result<TurnEvent> {
        let width = rows.len();
        if width < 1 || self.dev.graphs.spec_batch_verify(width).is_none() {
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
            self.turns.select(Some(r.turn));
            // ★ **逐路必拍快照**（2026-11-26 定谳；2026-11-27 槽位化后语义更硬）：
            // 快照缓冲按 `gdn_slot` 一槽一份，两路不互相覆盖；但 `spec_snap_valid`
            // 是**每 turn 的上轮残留标记**，本轮的成对 verify 仍必须从本轮的
            // 轮首态起算 ⇒ 每次 prep 前显式作废，强制重拍。
            self.tspec()?.spec_snap_valid = false;
            let mut p = self
                .prepare_spec_round(r.token, r.pos, r.gdn_slot, r.grew, r.depth)
                .await?;
            p.batch = true;
            p.turn_idx = Some(preps.len());
            p.batch_w = Some(width);
            preps.push((r.turn, p));
        }
        let t_prep = t_prep0.elapsed();
        crate::exec::mrec("spec.batch.prep", t_prep);
        let prep_refs: Vec<&SpecPrepared> = preps.iter().map(|(_, p)| p).collect();
        // ── M2 取证（轮前）：两路页链/槽位/重叠面 ──
        // 目的：把「第二路 target 归零」的嫌疑面拆成 (a) 逻辑槽错链、(b) 物理页互踩。
        // 只在 `probes.draft_trace` 开时打，生产零成本。
        if self.boot.probes.draft_trace {
            // **批图身份取证**(2026-11-25)：batch verify 图必须按 rows=2·depth1 捕获。
            // 若 hid/tap0 声明元素数只等于 depth1·hidden ⇒ 拿到的其实是单 turn 图
            // （第二次序列的行永远不会被计算 ⇒ 行组 1 读到 slab 垃圾/NaN）。
            {
                let g = self.dev.graphs.spec_batch_verify(width).ok_or_else(|| {
                    ModelError::EngineInvariant {
                        what: "M2 diag: batch verify 图缺席(identity)".into(),
                    }
                })?;
                owl_shared::log_info!(
                    "spec-diag",
                    "M2 graph id_hid={:?} id_tap0={:?} rows_expect={} hidden={}",
                    g.output_elems("hid"),
                    g.output_elems("tap0"),
                    depth + 1,
                    self.dev.pool.geom.dims.hidden
                );
            }
            let page = self.dev.pool.geom.page.max(1);
            let rows_per = depth + 1;
            let mut chains: Vec<(usize, usize, u64, Vec<u32>)> = Vec::new();
            for (_, p) in preps.iter() {
                let chain = self.bank.session(p.sid)?.block_table.clone();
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
        crate::exec::mrec(&format!("spec.batch.verify.w{width}"), t_v);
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
                    let (dev, peer) = (&mut self.dev, self.peer.as_mut());
                    crate::exec::mirror2!(dev, peer,
                        d => d.pool.restore_spec_snap(d.graphs.session.face_mut(), p0.gdn_slot),
                        p => p.pool.restore_spec_snap(p.graphs.session.face_mut(), p0.gdn_slot))?;
                }
                // 再取批图行组 0 的 tap0（solo verify 会覆盖单图槽，但不动批图）
                let batch_tap = self
                    .dev
                    .graphs
                    .spec_batch_verify_mut(width)
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "M2 solo-compare: 批图缺席(tap)".into(),
                    })?
                    .read_output_f32("tap0")
                    .await?;
                let (solo_ids, _, _, _, _, _, _) = self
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
                let vocab = self.dev.boot.model.logits_vocab();
                let lg = self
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
                        let (dev, peer) = (&mut self.dev, self.peer.as_mut());
                        crate::exec::mirror2!(dev, peer,
                            d => d.pool.restore_spec_snap(d.graphs.session.face_mut(), p1.gdn_slot),
                            p => p.pool.restore_spec_snap(p.graphs.session.face_mut(), p1.gdn_slot))?;
                    }
                    let (solo1, _, _, _, _, _, _) = self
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
                        .dev
                        .graphs
                        .spec_batch_verify_mut(width)
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: "M2 solo-compare: 批图缺席(logits1)".into(),
                        })?
                        .read_output_f32("logits")
                        .await?;
                    let vocab1 = self.dev.boot.model.logits_vocab();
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
                let hidden = self.dev.pool.geom.dims.hidden;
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
            let vocab = self.dev.boot.model.logits_vocab();
            let lg = self
                .dev
                .graphs
                .spec_batch_verify_mut(width)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "M2 diag: batch verify 图缺席".into(),
                })?
                .read_output_f32("logits")
                .await?;
            let tap = self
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
            let t = &mut self.dev.spec_rt.batch_gate_tick;
            *t = t.wrapping_add(1);
            *t <= 1 || *t % 4 == 0
        };
        if gate_due {
            let depth1 = depth + 1;
            // **只读每行前 64 个元素**（判据只看量级；整块 327KB 回读是纯浪费，
            // 实测该门 0.43ms/轮）。`rows` = 2·depth1（两行组）。
            let (tap, row_elems) = self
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
                self.dev.spec_rt.batch_verify_disabled = true;
            }
        }
        let t_gate = t_gate0.elapsed();
        if gate_due {
            crate::exec::mrec("spec.batch.gate", t_gate);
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
        crate::exec::mrec("spec.batch.stage", t_stage);
        let t_exec0 = std::time::Instant::now();
        // 逐 turn finish（顺序与行组布局同序：turn t 的输出槽段 = t·rows_per）
        let mut first_q: std::collections::VecDeque<TurnEvent> = std::collections::VecDeque::new();
        let mut finished: Vec<(u64, Option<u32>)> = Vec::with_capacity(width);
        for (_ti, (turn, mut p)) in preps.into_iter().enumerate() {
            self.turns.select(Some(turn));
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
                first_q.append(&mut self.turns.pending_events);
            } else {
                first_q.push_back(ev);
            }
            if self.boot.probes.draft_trace {
                let last = self
                    .turns
                    .active_by_id(turn)
                    .and_then(|a| a.out.last().copied());
                finished.push((turn, last));
            }
        }
        if self.boot.probes.draft_trace {
            owl_shared::log_info!("spec-diag", "M2 after finish last_out={finished:?}");
        }
        let mut rest = std::mem::take(&mut self.turns.pending_events);
        first_q.append(&mut rest);
        self.turns.pending_events = first_q;
        let t_exec = t_exec0.elapsed();
        crate::exec::mrec("spec.batch.finish_all", t_exec);
        crate::exec::mrec(&format!("spec.batch.finish.w{width}"), t_exec);
        crate::exec::mrec("spec.batch.round_ms", t_begin.elapsed());
        crate::exec::mrec(&format!("spec.batch.round_ms.w{width}"), t_begin.elapsed());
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
        self.turns
            .pending_events
            .pop_front()
            .ok_or_else(|| ModelError::Msg("batch spec 轮零事件".into()))
    }

    /// **回卷到 state@(pos + rows)**（spec 轮内唯一折叠口；§9.1(6)a）。
    ///
    /// 语义：`spec_snap` 缓冲（轮内**保持 pristine** = state@pos）→ 池，
    /// 再把 verify 记录的前 `rows` 行重放进池（行 0 = anchor）。
    ///
    /// - **图态** = 桶 `rows-1` 一发（fold 族叶子 = 池 GDN 态，`slots` = 会话行；
    ///   与 eager 路径**同形**）⇒ 缓冲不被写 ⇒ 同一轮可多次调用
    ///   （跨页边界： state@b 拍快照 → 再 state@fed）；
    /// - **eager 档**（无图）= 记录前缀一次 multi-root eval（零整模前向）。
    ///
    /// 调用方保证 `records` 齐（= 8 × GDN 层数）且 `1 ≤ rows ≤ depth + 1`。
    ///
    /// `rows = depth + 1` = verify 满接受（anchor + 全部草稿）；verify 记录
    /// 本身有 depth+1 行，fold 图也按 m=depth 捕获，故与 rows≤depth 同形。
    ///
    /// ⚠️ **TP 面现状**（对齐 `capture_gdn_snap` 的双 rank 形态看缺口）：rollback
    /// 目前只走本 rank（`self.dev`）；capture 已是 dual-rank（`snap_dev` + `join2`）。
    /// 两半不对称 = TP 真开时 fold 需同样补 peer 臂（W4A8-TP 的 lane，见其卷）。
    async fn spec_fold_to(
        &mut self,
        gdn_slot: usize,
        records: &[Bytes],
        rows: usize,
        depth: usize,
        eager: bool,
        // 批轮栅栏（见 `fold_step_dev`）：只有 M2 批路径需要，单流恒 false。
        fence_after: bool,
        // 批记录直折（None = 旧路：折本 ring 单 verify 图的记录）；
        // Some((宽 W, 行起点 lo)) —— 记录块属于「同宽」批 verify 图。
        rec_lo: Option<(usize, usize)>,
        // **是否需要 restore**：verify 图已改「读主池、写缓冲」⇒ 主池仍是
        // state@pos，原地重放即可（`false`）；eager verify / 旧图语义下
        // 主池已被就地推进 ⇒ 必须恢复（`true`）。
        need_restore: bool,
    ) -> Result<()> {
        if rows == 0 || rows > depth + 1 {
            return Err(ModelError::Msg(format!(
                "spec fold rows={rows} 越界（active depth={depth}）"
            )));
        }
        // ★ **双 rank 镜像**(P2.1-c,2026-10-19):fold 写的是**每 rank 自己的 GDN 池**
        // ⇒ 两 rank 必须同跑(否则下一轮 verify 读到本 rank 未 fold 的状态)。
        // 与 `capture_gdn_snap` 的双 rank 形态对齐(旧注释自认的缺口);单卡 = 原路。
        // **合批 finish 走双 rank 对称的 eager fold**（2026-11-25）：
        // fold 图在 rows<depth 的双流路径上实测会把状态写坏（第二路 target
        // 归零）；eager 快照+记录重放在单流已验证，且此处对两 rank 同跑。
        // 批轮：记录块是批图的 2×rows_per 行大块 ⇒ eager 重放（按本 turn 行数切视图）
        // 结构上不适用；且 eager fold 在 TP2 本就算术错误（2026-11-26 定谳）——
        // 显式忽略 `eager` 反而更安全（响亮记一行，不静默走错路）。
        if eager && rec_lo.is_some() {
            owl_shared::log_warn!(
                "spec-fold",
                "合批轮忽略 force_eager_fold（记录 = 批图 2×rows_per 行块，eager 视图不适用；TP2 下 eager fold 本就错）"
            );
        }
        if eager && rec_lo.is_none() {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.fold_step_eager(gdn_slot, rows, depth, need_restore),
                p => p.fold_step_eager(gdn_slot, rows, depth, need_restore))?;
            return Ok(());
        }
        if self.dev.graphs.has_fold(depth) {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.fold_step_dev(gdn_slot, rows, depth, fence_after, gdn_slot, rec_lo, !need_restore),
                p => p.fold_step_dev(gdn_slot, rows, depth, fence_after, gdn_slot, rec_lo, !need_restore))?;
            return Ok(());
        }
        if need_restore {
            let face = self.dev.graphs.session.face_mut();
            self.dev.pool.restore_spec_snap(face, gdn_slot).await?;
        }
        // eager fold（E5-M4）：快照态 + 记录前缀 → state@pos+rows，
        // **零整模前向**（96 副作用根一次 multi-root eval）
        let m1 = rows;
        let m = rows - 1;
        let d = self.dev.pool.geom.dims;
        let key_dim = d.nk * d.hk;
        let value_dim = d.nv * d.hv;
        let views: Vec<TensorOps> = records
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let shape = match i % owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER {
                    0 | 1 => vec![m1, key_dim],
                    2 => vec![m1, value_dim],
                    3 | 4 => vec![m1, d.nk, d.hk],
                    5 => vec![m1, d.nv, d.hv],
                    _ => vec![m1, d.nv],
                };
                TensorOps::of_block(b.id, d.dtype, shape)
            })
            .collect();
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![1],
            &[gdn_slot as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let gdns: Vec<owl_models::layers::gdn::GdnBuffers> = self
            .dev
            .pool
            .gdn_caches()
            .into_iter()
            .map(|l| owl_models::layers::gdn::GdnBuffers {
                conv_q: l.conv_q,
                conv_k: l.conv_k,
                conv_v: l.conv_v,
                rec: l.rec,
                slots: slots_t.clone(),
            })
            .collect();
        let cu_t = TensorOps::from_host(
            Dtype::F32,
            vec![2],
            &[0.0f32, m1 as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let roots = owl_models::spec::fold_tree(
            &self.dev.boot.model,
            &views,
            &gdns,
            &gdns,
            &slots_t,
            &cu_t,
            gdn_slot,
            m,
            self.dev.env().gdn.scalar,
        )?;
        let refs: Vec<&TensorOps> = roots.iter().collect();
        // env 值语义:先取(方法借 `&self`)再借 face
        let env = self.dev.env();
        let face = self.dev.graphs.session.face_mut();
        // 这些根是 **副作用根**（核就地写 GDN 池），没人读返回值；必须走
        // side-effect 口径把根也归还，否则每轮 fold 都把根挂在 Turn(t) 名下
        // （N8：marlin/dflash_select/narrow 残块的主因）。
        owl_models::interpreters::eval_ops_side_effect_env(
            &refs,
            face,
            env,
            self.dev.boot.tp.as_ref(),
        )
        .await?;
        Ok(())
    }

    /// 活跃会话块表 → 持久 bt 块(设备;StatePool::write_bt 落地,
    /// 本壳只解析会话块链)
    /// XQA 页表实时值 = **会话真块链**(`f32::from_bits(block_id)`;
    /// XQA 核按 `const uint32_t*` 读,与 state.rs 的 init 编码同源),
    /// 尾部补零到池 nb(与 bt8 同律:kv_lens 限界不读)。
    ///
    /// 为什么必须有它:图里若只用常量恒等链,则**只有单会话独占池**才正确 ——
    /// agent 面每请求新会话(pi 不发 session 键),块链从空闲链续,XQA 却仍读
    /// 0..nb ⇒ 读到别家 KV(§7.6 定谳:多请求"答上一题")。
    pub(crate) fn xqa_pt_of(&self, sid: u64) -> Vec<f32> {
        let empty: &[u32] = &[];
        let table = self
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.as_slice())
            .unwrap_or(empty);
        // 槽容量 = 池页数。overcommit 档的会话链会大于池(select_partial),
        // XQA 此时已禁用;仍按槽容量截断,避免 verify 输入装填越界。
        let nb = self.dev.pool.geom.nb.max(1);
        let mut v: Vec<f32> = table.iter().take(nb).map(|&b| f32::from_bits(b)).collect();
        v.resize(nb, 0.0);
        v
    }

    /// **verify 的逐行视图表**(KVMem 部分驻留档;v2 臂)。
    ///
    /// 判据:
    /// - 会话链 `[0, ceil((pos+rows)/page))` **无占位符** ⇒ `None`(旧 dense 路径);
    /// - 有洞 + 有视图 ⇒ 逐行 `bt8/lens/slots`;
    /// - 有洞 + 无视图 / `pos < recall_pos` / 页越界 / 视图超容量 ⇒ 结构化 Err。
    ///
    /// `len_r = selected_tokens + (p + 1 - recall_pos)` 是**视图内 token 数**;
    /// `bt8[r]` 是选中页 ++ 尾部页(到 `p/page`),零填充到 `nb`。
    /// `slots[r]` 仍是会话链物理页的扁平槽号 —— 新 token 的 K/V 写入位不变。
    fn verify_view_tables(
        &self,
        sid: u64,
        pos: usize,
        rows: usize,
        page: usize,
        nb: usize,
    ) -> Result<Option<VerifyViewTables>> {
        let page = page.max(1);
        let chain = self.bank.session(sid)?.block_table.clone();
        let need_pages = pos.saturating_add(rows).div_ceil(page);
        if chain.len() < need_pages {
            return Err(ModelError::Msg(format!(
                "spec verify 视图:会话链 {} 页 < 本轮回需要的 {need_pages} 页(pos={pos} rows={rows} page={page})",
                chain.len()
            )));
        }
        let has_hole = chain[..need_pages].contains(&crate::scheduler::PENDING_LOAD_PLACEHOLDER);
        if !has_hole {
            return Ok(None);
        }
        let view = self.sel.view().ok_or_else(|| {
            ModelError::Msg(format!(
                "spec verify:会话链前 {need_pages} 页含宿主占位符,但选择层视图缺席\
                 (pos={pos} recall=?)。部分驻留档必须每步有视图;拒发本轮。"
            ))
        })?;
        if pos < view.recall_pos {
            return Err(ModelError::Msg(format!(
                "spec verify:pos={pos} < 视图召回点 {} —— 视图不覆盖本轮,不能用它兜洞",
                view.recall_pos
            )));
        }
        // 选中页必须是设备页且不越界(写视图时已校验,这里防账漂)。
        for &pg in &view.pages {
            if pg == crate::scheduler::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:选中页 {pg} 非法(占位符或 ≥ 池页数 {nb})"
                )));
            }
        }
        // **所有行共用同一张页表**(= 最后一行,尾部最长),只让 `kv_lens` 逐行
        // 变短。dense verify 本来就是 8 行同表 + 逐行 lens;逐行不同页表虽然
        // v2 签名支持,但会把“尾部页边界”变成 8 份输入,且实测在 DFlash2
        // 接受行上暴露错值。同表 + 逐行 lens 与 dense 路径同构。
        let last = pos.saturating_add(rows.saturating_sub(1));
        let (pages, _) = crate::exec::coverage::view_pages_at(
            &view.pages,
            view.tokens,
            &chain,
            view.recall_pos,
            last,
            page,
        )
        .ok_or_else(|| {
            ModelError::Msg(format!(
                "spec verify 视图:pos={last} 在召回点 {} 之前,视图不覆盖",
                view.recall_pos
            ))
        })?;
        let mut pages = pages;
        // **verify 带宽上限**:只裁 verify 读的页链尾部;decode 仍用完整工作集。
        let verify_cap = self.boot.cfg.knobs.verify_view_tokens;
        let _ = crate::exec::coverage::cap_view_pages(&mut pages, page, verify_cap);
        let view_cap_tokens = pages.len().saturating_mul(page);
        if pages.len() > nb {
            return Err(ModelError::Msg(format!(
                "spec verify 视图超容量:{} 页 > 池 {nb}(pos={last};选中 {}),\
                 需先重选/回灌",
                pages.len(),
                view.pages.len()
            )));
        }
        for (i, &pg) in pages.iter().enumerate() {
            if pg == crate::scheduler::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:第 {i} 页={pg} 非法(占位符或 ≥ 池页数 {nb};pos={last})"
                )));
            }
        }
        let mut bt8 = vec![0.0f32; rows.saturating_mul(nb)];
        let mut lens = vec![0.0f32; rows];
        let mut slots = vec![0.0f32; rows];
        for r in 0..rows {
            let p = pos + r;
            let raw_len = view.tokens + (p + 1).saturating_sub(view.recall_pos);
            let len = raw_len.min(view_cap_tokens);
            if verify_cap == 0 && raw_len > view_cap_tokens {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:len={raw_len} > 页容量 {view_cap_tokens}(pos={p}),视图账不平"
                )));
            }
            let row = &mut bt8[r * nb..(r + 1) * nb];
            for (i, &pg) in pages.iter().enumerate() {
                row[i] = pg as f32;
            }
            lens[r] = len as f32;
            let pg = *chain.get(p / page).ok_or_else(|| {
                ModelError::Msg(format!(
                    "spec verify 视图:写入页 {} 越界(链 {} 页,pos={p})",
                    p / page,
                    chain.len()
                ))
            })?;
            if pg == crate::scheduler::PENDING_LOAD_PLACEHOLDER || pg as usize >= nb {
                return Err(ModelError::Msg(format!(
                    "spec verify 视图:写入页 {}={pg} 非法(pos={p})",
                    p / page
                )));
            }
            slots[r] = (pg * page as u32 + (p % page) as u32) as f32;
        }
        if self.boot.probes.dflash_probe {
            owl_shared::log_info!(
                "view-diag",
                "verify pos={} rows={} recall={} selected={} view_tokens={} cap={} pages={} len0={} slot0={} first={:?} last={:?}",
                pos,
                rows,
                view.recall_pos,
                view.pages.len(),
                view.tokens,
                verify_cap,
                pages.len(),
                lens.first().copied().unwrap_or(-1.0),
                slots.first().copied().unwrap_or(-1.0),
                &pages[..pages.len().min(6)],
                &pages[pages.len().saturating_sub(6)..]
            );
        }
        Ok(Some(VerifyViewTables {
            bt8,
            lens,
            slots,
            pages,
        }))
    }

    /// **③ verify 轮**(S6d):`[anchor, d1..dk]` 一次前向。
    ///
    /// 图态 = 一次 replay + fold 记录(每层 8 件);eager fallback = 旧
    /// `verify_forward`。TP 档两 rank 必须同跑(verify 图含 AR,T=depth+1 行
    /// RowParallel);词表切档 = 两 rank 各出半表、rank0 host 拼接。
    ///
    /// 返回 `(ids, hidden, records, hidden_owned, row_logits, 耗时)`。
    /// `hidden_owned = true` ⇒ 调用方负责 free(eager 路的中间块)。
    #[allow(clippy::type_complexity)]
    // 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
    #[allow(clippy::too_many_arguments)]
    async fn verify_round(
        &mut self,
        block: &[u32],
        pos: usize,
        gdn_slot: usize,
        sampler_on: bool,
        vlm_delta: i64,
        xqa_pt_v: &[f32],
        sid: u64,
        depth: usize,
        want_cand: bool,
    ) -> Result<(
        Vec<u32>,
        owl_iface::contract::Bytes,
        Vec<owl_iface::contract::Bytes>,
        bool,
        Option<Vec<f32>>,
        Option<Vec<Vec<(f32, u32)>>>,
        std::time::Duration,
    )> {
        let verify_elapsed;
        // **verify 图/FI plan 恒为满宽 depth+1**(2026-10-25 P0 修)。
        // 预算裁剪只作用于提交面(`execute_spec_round` 的 `live`)；
        // 这里不再收 target_rows 参数 —— 否则调用点可再次把图形状改小，
        // 复用满宽 CUDA graph 会触发 FI 尾部 CTA 自旋。
        let target_rows = block.len();
        // 图形状是 `depth+1` 行；块行数不符时**响亮拒**，不许带错形状复用图
        // （否则又回到 2026-10-25 P0 的 FI 尾 CTA 自旋）。
        if self.dev.graphs.verify_slot(depth, 0).is_some() && block.len() != depth + 1 {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "verify 块行数 {} != 图 depth+1 {}（预算裁剪只许改提交面）",
                    block.len(),
                    depth + 1
                ),
            });
        }
        // **视图化 verify(2026-10-23)**:先在 `vg` 借用之前取视图表 ——
        // `verify_view_tables` 只读 bank/sel;有洞 + 有视图 = 逐行表,
        // 无洞 = None(旧 dense 路径逐字不变)。
        let page = self.dev.pool.geom.page.max(1);
        let view_tables =
            self.verify_view_tables(sid, pos, block.len(), page, self.dev.pool.geom.nb)?;
        if view_tables.is_some() {
            // 证据面:本轮回真的走了逐行视图(而不是 dense 表)。
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("spec.verify.view", 1, file!(), line!());
            });
        }
        let (ids, hidden, records, hidden_owned, row_logits, cand_rows) = if self
            .dev
            .graphs
            .verify_slot(depth, 0)
            .is_some()
        {
            let vg = self.dev.graphs.verify_mut(depth)?;
            let ts = std::time::Instant::now();
            let bt_chain = {
                let s = self.bank.session(sid)?;
                s.block_table.clone()
            };
            let ids_f: Vec<f32> = block.iter().map(|&v| v as f32).collect();
            let rope_base = usize::try_from(pos as i64 + vlm_delta).map_err(|_| {
                ModelError::Msg(format!(
                    "spec verify: VLM 位置为负(pos={pos}, delta={vlm_delta})"
                ))
            })?;
            let pos_f: Vec<f32> = (rope_base..rope_base + block.len())
                .map(|p| p as f32)
                .collect();
            if bt_chain.len() <= (pos + block.len() - 1) / page {
                owl_shared::log_debug!(
                    "spec-dbg",
                    "pos={pos} block={} bt_len={bt_len} page={page}",
                    block.len(),
                    bt_len = bt_chain.len()
                );
            }
            // **视图化 verify**:有洞时用逐行视图表;无洞时用旧 dense 表
            // (8 伪序列共享会话链,逐字不变)。
            let (slots_f, lens_f, bt8_f) = if let Some(v) = &view_tables {
                (v.slots.clone(), v.lens.clone(), v.bt8.clone())
            } else {
                let slots_f: Vec<f32> = (pos..pos + block.len())
                    .map(|p| (bt_chain[p / page] * page as u32 + (p % page) as u32) as f32)
                    .collect();
                let lens_f: Vec<f32> = ((pos + 1)..=(pos + block.len()))
                    .map(|p| p as f32)
                    .collect();
                // §三十一:bt8 = 页链 × depth1 平铺(8 伪序列共享页链;v2 臂用);
                // 补零到池 nb(会话链短于池时尾部补无效页 0,kv_lens 限界不读)
                let nb_total = self.dev.pool.geom.nb.max(bt_chain.len());
                let bt8_f: Vec<f32> = (0..block.len())
                    .flat_map(|_| {
                        bt_chain
                            .iter()
                            .map(|&b| b as f32)
                            .chain(std::iter::repeat_n(0f32, nb_total - bt_chain.len()))
                    })
                    .collect();
                (slots_f, lens_f, bt8_f)
            };
            // XQA 臂:semaphores 每轮清零(KV-split 归约计数;**同流序先于图回放**;
            // 参考实现 = torch sem.zero_();图内不做,故在轮侧发 memset)
            // ⚠️ 必须用 **session face**(池块的账房;verify 图 face 是另一份
            // 账本 → 传别家的块 id = 打到别的块上 → `pump: DeadBlock` 实测踩过)
            // XQA seq_lens = **整请求总 KV 长**(含块内 depth+1 个位置;u32 位型走私)
            let xqa_seq_v = [f32::from_bits((pos + target_rows) as u32)];
            // semaphores 每轮写零(图输入槽;KV-split 归约计数)。
            // `.max(1)` 与声明端同式 —— "无 XQA 面"时槽仍存在(= 1 元素),
            // 避免零长写(挂账 #7)。
            let xqa_sem_v: Vec<f32> = vec![0.0; self.dev.pool.xqa_sem_n().max(1)];
            // **FI 断点臂**的逐轮值(该臂未开 ⇒ 空,不写槽):
            // ① 宿主标量槽 `ctx_total`(= 本轮 kv 总长;plan 的 key)
            // ② 表四件套(q_cu/indices/indptr/last_len;u32 位型过线)
            let page_fi = self.dev.pool.geom.page;
            let ctx_total_fi = pos + target_rows;
            // **视图档的 FI ctx 总长**(= 视图内可见 token 数;`None` = dense 旧路)。
            // 取最后一行(视图内最长那行)的可见数 —— 与 `view_pages_at` 的链一致。
            let view_tokens_fi: Option<usize> = view_tables.as_ref().map(|v| {
                let page = page.max(1);
                let _ = page;
                // 行 r 的可见数 = view.tokens + (pos+r+1 - recall_pos);取末行
                let last = pos + target_rows - 1;
                v.lens.last().map(|f| *f as usize).unwrap_or(last + 1)
            });
            // 门 = **槽在场**(槽属于**图**;判"某核在场"必须看节点/槽,不看旋钮)
            // 槽恒在 verify 图里声明(拓扑恒常);真正的“FI 臂是否消费”看单值臂。
            // **必须把槽在场与臂在场分开**:v2 档槽也在,但表不能按会话链铺
            // (overcommit 时链长 > 池页数,旧代码会写越 idx ⇒ panic)。
            let fi_slots_on =
                vg.has_input("fi_q_cu") && self.boot.cfg.knobs.env.attn.verify_arm.uses_fi();
            // **FI 臂 × 视图(2026-10-27 接通)**:FI 的页表通道是
            // `fi_indices`(一条页链)+ `ctx_total`(plan 的 key),**不是** `bt8`
            // 矩阵 ⇒ 只要把"链"和"ctx 总长"换成视图那份,v2 的逐行视图就
            // 等价成立(slots/lens 两条本来就已是视图)。此前这里直接拒,
            // 于是 select_partial 只能吃 v2 分页核:实测 verify 每轮
            // 51 ms(v2) vs 25 ms(FI) ⇒ decode 45 vs 92 t/s。
            let (fi_q_cu_v, fi_idx_v, fi_indptr_v, fi_ll_v): (
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
                Vec<f32>,
            ) = if fi_slots_on {
                // ⚠️ **必须写本轮真值**(verify 不吃桶化):T=8 的 plan split
                // chunk 数必须与核运行期 `ceil_div(kv_len, chunk)` 一致,否则
                // partial 行 stride 与 `merge_indptr` 打架(同参 A/B:桶 2048
                // ⇒ 空文本/`!!!`、42.9 t/s;真值 ⇒ 连贯 71 t/s)。
                // 视图档:链 = 视图页链(单链),ctx 总长 = 视图长度。
                let (fi_chain, ctx_total_use) = match (&view_tables, view_tokens_fi) {
                    (Some(v), Some(vt)) => (v.pages.as_slice(), vt),
                    _ => (bt_chain.as_slice(), ctx_total_fi),
                };
                let nb_used = ctx_total_use.div_ceil(page_fi).min(fi_chain.len()).max(1);
                let mut idx = vec![0f32; self.dev.pool.geom.nb];
                for (i, b) in fi_chain.iter().take(nb_used).enumerate() {
                    idx[i] = f32::from_bits(*b);
                }
                (
                    vec![0.0, f32::from_bits(target_rows as u32)],
                    idx,
                    vec![0.0, f32::from_bits(nb_used as u32)],
                    vec![f32::from_bits(
                        (ctx_total_use - (nb_used - 1) * page_fi) as u32,
                    )],
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            // **设备端重复惩罚历史**(2026-10-26):v1 = committed history
            // (prompt 尾部 + 已生成),不含本轮草稿。采样关/rep<=1 时写全哨兵
            // +1.0,核内跳过。两 rank 写同一份全局 id 历史(各自按 vocab_offset
            // 查本半表),图槽内容不触发重捕获。
            let (rep_hist_v, rep_penalty_v) = if vg.has_input("rep_hist") {
                let act = self.turns.active()?;
                let rep = if sampler_on {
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
                    vec![rep],
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let gdn_slot_v1 = [gdn_slot as f32];
            let gdn_cu_v = [0.0f32, target_rows as f32];
            let mut ins: Vec<(&str, &[f32])> = vec![
                ("ids", ids_f.as_slice()),
                ("pos", pos_f.as_slice()),
                ("kv_slots", slots_f.as_slice()),
                ("kv_lens", lens_f.as_slice()),
                ("gdn_slot", gdn_slot_v1.as_slice()),
                ("gdn_cu", gdn_cu_v.as_slice()),
                ("bt8", bt8_f.as_slice()),
                ("xqa_seq", xqa_seq_v.as_slice()),
                ("xqa_sem", xqa_sem_v.as_slice()),
                // XQA 页表:会话真链(槽在 verify 图无条件声明;
                // 不写 = 留着恒等链 = 读到别家 KV —— §7.6)
                ("xqa_pt", xqa_pt_v),
            ];
            // 设备端重复惩罚槽只随词表切存在;未切档不写(无消费者)。
            if vg.has_input("rep_hist") {
                ins.push(("rep_hist", rep_hist_v.as_slice()));
                ins.push(("rep_penalty", rep_penalty_v.as_slice()));
            }
            if !fi_q_cu_v.is_empty() {
                ins.push(("fi_q_cu", fi_q_cu_v.as_slice()));
                ins.push(("fi_indices", fi_idx_v.as_slice()));
                ins.push(("fi_indptr", fi_indptr_v.as_slice()));
                ins.push(("fi_last_len", fi_ll_v.as_slice()));
            }
            // **FI plan 表同步(W4)**:单图档(`fi_plan_bake`)的 verify 图里 FI 核
            // 不带自携表 ⇒ 每轮必须由图外刷**当轮精确表**(t=depth+1,ctx=本轮总长)。
            // 与 decode 同律:表必须与运行期 chunk 数一一对应(T=8 过供给会错)。
            // 门 = **档位在场** + 槽在场（W5：verify 恒随 `fi_plan_bake`；槽只证
            // "本图带 FI 面"，档位证"表刷新面有人消费"）。
            // ★ **双 rank 镜像**(P2.1-c,2026-10-19):verify 图含 AR(T=depth+1 行的
            // RowParallel)⇒ 两 rank 必须同跑(否则 AR 失步;`dumb` 档实测同样挂 ⇒
            // 与草稿无关,卡点就在这一句)。单卡档 = 原路(零分支)。
            // FI 表两 rank 各自的图都要刷 ⇒ 规格传进 `verify_dev`。
            let fi_spec = if self.boot.cfg.knobs.fi_plan_bake.is_some() && fi_slots_on {
                Some(
                    self.dev
                        .pool
                        .fi_plan_spec(target_rows, view_tokens_fi.unwrap_or(ctx_total_fi)),
                )
            } else {
                None
            };
            let t_step_v = std::time::Instant::now();
            owl_shared::log_debug!(
                "spec-round",
                "verify 镜像:ins={} peer={} fi={}",
                ins.len(),
                self.peer.is_some(),
                fi_spec.is_some()
            );
            // P1.1 词表切:切档 ⇒ 两 rank 各出**半表行**、rank0 host 拼接成全表
            // （实效判据：本 rank logits 宽 < 全量；tied 档装载期已响亮拒）
            let head_split = self.head_split_active();
            let half_vocab = self.dev.boot.model.logits_vocab();
            // **分布式 argmax 档**(2026-10-26):词表切 + 贪心 ⇒ 两 rank 各出
            // (max 值, 索引),host 只比较 2 个数/行;不再回读 4MB 半表 logits。
            // 采样档保留 logits 路径(host 采样需要完整分布)。
            let dist_argmax = head_split && !sampler_on;
            // 分布式采样(候选式):graph 有 cand 槽时不再读 logits。
            let dist_sample = want_cand;
            let (tok_f, row_logits, cand_rows) = {
                let (dev, peer) = (&mut self.dev, self.peer.as_mut());
                match peer {
                    None => {
                        // **单卡采样**(2026-10-31):有 cand 槽就只回读候选(不再读
                        // `depth1 × vocab` 行 logits)。无槽(贪心 flavor)= 原路。
                        let want_lg = sampler_on && !dist_sample;
                        let (tok, _tokv, cd, lg) = dev
                            .verify_dev(
                                &ins,
                                fi_spec,
                                want_lg,
                                depth,
                                0,
                                false,
                                dist_sample,
                                gdn_slot,
                            )
                            .await?;
                        let cands = if dist_sample {
                            Some(crate::exec::parse_local_cands(cd.as_deref().ok_or_else(
                                || ModelError::EngineInvariant {
                                    what: "单卡 verify:cand 槽声明了但本轮未回读".into(),
                                },
                            )?))
                        } else {
                            None
                        };
                        (tok, lg, cands)
                    }
                    Some(p) => {
                        // 两半都校验(纪律:`join2` 等另一半到底,吞错 = 挂住)
                        // 切档 ⇒ 两 rank 都要 logits 半表(rank0 拼接用);未切档
                        // = 原路(peer 不读 ⇒ 省那份 D2H 与 host 内存)。
                        let (r0, r1) = crate::exec::join2(
                            dev.verify_dev(
                                &ins,
                                fi_spec,
                                (sampler_on || head_split) && !dist_argmax && !dist_sample,
                                depth,
                                0,
                                dist_argmax,
                                dist_sample,
                                gdn_slot,
                            ),
                            p.verify_dev(
                                &ins,
                                fi_spec,
                                head_split && !dist_argmax && !dist_sample,
                                depth,
                                1,
                                dist_argmax,
                                dist_sample,
                                gdn_slot,
                            ),
                        )
                        .await;
                        let (_, tv1, cd1, lg1) = r1?;
                        let (tok0, tv0, cd0, lg0) = r0?;
                        if dist_argmax {
                            let (a, b) = match (tv0, tv1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:分布式 argmax 的 (值,索引) 行缺席"
                                            .into(),
                                    })
                                }
                            };
                            (dist_argmax_merge(&a, &b, half_vocab)?, None, None)
                        } else if dist_sample {
                            // **候选式采样**(2026-10-26):两 rank 各出 top-32,
                            // host 合并成全局候选(≤64),不再读 2MB 半表 logits。
                            let (cd0, cd1) = match (cd0, cd1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:分布式采样候选行缺席".into(),
                                    })
                                }
                            };
                            (
                                tok0,
                                None,
                                Some(merge_sample_cands(&cd0, &cd1, block.len(), half_vocab)?),
                            )
                        } else if head_split {
                            let (a, b) = match (lg0, lg1) {
                                (Some(a), Some(b)) => (a, b),
                                _ => {
                                    return Err(ModelError::EngineInvariant {
                                        what: "词表切 verify:半表行缺席(装配/读面不一致)".into(),
                                    })
                                }
                            };
                            (
                                tok0,
                                Some(crate::running::concat_head_rows(&a, &b, half_vocab)?),
                                None,
                            )
                        } else {
                            (tok0, lg0, None)
                        }
                    }
                }
            };
            owl_shared::log_debug!("spec-round", "verify 完成:tok={}", tok_f.len());
            let t_read_v = std::time::Instant::now();
            let t_tok = std::time::Instant::now();
            // 后续（块句柄 / 探针）继续用主 rank 的图 —— **本 ring 的那张**
            let vg = self.dev.graphs.verify_slot_mut(depth, 0).ok_or_else(|| {
                ModelError::EngineInvariant {
                    what: format!("verify 图缺席(depth={depth}, ring={gdn_slot})"),
                }
            })?;
            let t_lg = std::time::Instant::now();
            // E5 性能:verify 分相(step=上传+launch;read=同步+回读;
            // pure=**再排干一次** = 图独占 GPU 的尾段)。
            //
            // ⚠️ **禁止再 replay(2026-11-26 定谳)**:旧实现在这里又发一次
            // `vg.replay()` 读纯图时间 —— 但 verify 图里 GDN 的
            // `conv_fwd`/`recurrence_varlen` 是**就地对 `rec`/`conv` 读改写**
            // (非线性等:KV 写入可重放,状态更新不可重放)⇒ 多跑一遍 = 状态
            // 被推进两次 ⇒ 探针一开就**吐乱码**(实测:同一 build / 同一问题,
            // `step_profile=true` 输出乱码 12 tok 且 `al=1.0`,关掉则
            // `2+2 等于 4。` / `al=4.18`)。此前的『step_profile 不掩蔽』结论
            // 就是被这一行污染的 —— 观察力必须零副作用。
            if self.boot.probes.step_profile {
                let t_v1 = std::time::Instant::now();
                vg.face_mut().sync().await?;
                owl_shared::log_info!(
                    "verify-prof",
                    "step={:?} read={:?} tail={:?}",
                    t_read_v - t_step_v,
                    t_v1 - t_read_v,
                    t_v1.elapsed()
                );
            }
            mrec("spec.verify.step", t_read_v - t_step_v);
            // 2026-10-15:把 `verify.read` 拆开 —— 首轮归因发现它比「设备时间 + 采样」
            // 多出 ~19 ms/轮(且与采样档无关:greedy A/B 只差 0.75 ms),必须定位。
            mrec("spec.verify.tokread", t_tok.elapsed());
            mrec("spec.verify.lgread", t_lg.elapsed());
            mrec("spec.verify.read", t_read_v.elapsed());
            // P1.1:切档的设备 token 只是**半表局部** argmax ⇒ 从拼接后的全表行
            // 重算全局 argmax(贪心接受判据的唯一依据);未切档 = 原值。
            let ids: Vec<u32> = if head_split && row_logits.is_some() {
                let lg = row_logits
                    .as_ref()
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "词表切 verify:全表行 logits 缺席(greedy 判据无据)".into(),
                    })?;
                let v = self.dev.boot.model.vocab_size();
                if lg.len() < block.len() * v {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "词表切 verify:行 logits 尺寸不符 {} < {}×{}",
                            lg.len(),
                            block.len(),
                            v
                        ),
                    });
                }
                (0..block.len())
                    .map(|r| {
                        lg[r * v..(r + 1) * v]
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
                    .collect()
            } else {
                tok_f.iter().map(|&v| v as u32).collect()
            };
            let hidden = vg
                .output_block("hid")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "verify 图输出槽 hid 缺席(图装配与声明不一致)".into(),
                })?;
            let n_rec = self.dev.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
            let records: Vec<Bytes> = (0..n_rec)
                .map(|i| {
                    vg.output_block(&format!("r{i}"))
                        .ok_or_else(|| ModelError::EngineInvariant {
                            what: format!("fold 记录槽 r{i} 缺席(图装配与声明不一致)"),
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            verify_elapsed = ts.elapsed();
            (ids, hidden, records, false, row_logits, cand_rows) // 图输出槽:持久,不 free
        } else {
            if view_tables.is_some() {
                return Err(ModelError::Msg(
                    "spec verify:eager 路径不支持逐行视图页表(select_partial + 有洞);\
                 请开 verify 图(不要 [graph] no_graph)"
                        .into(),
                ));
            }
            let ts = std::time::Instant::now();
            let (ids, hidden, row_logits) = self
                .verify_forward(block, pos, gdn_slot, sampler_on, vlm_delta)
                .await?;
            verify_elapsed = ts.elapsed();
            (ids, hidden, Vec::new(), true, row_logits, None)
        };
        Ok((
            ids,
            hidden,
            records,
            hidden_owned,
            row_logits,
            cand_rows,
            verify_elapsed,
        ))
    }

    /// **① 轮首快照**(S6d):GDN 态回滚缓冲;仅失效时拍。
    ///
    /// ★ **双 rank 镜像**(P2.1-c,2026-10-19):快照缓冲是**每 rank 各自的池**
    /// ⇒ 两边都要拍(只拍 rank0 ⇒ peer 恢复的是陈旧/未初始化态 ⇒ 重放
    /// logits 错 ⇒ m=0 回滚路输出与裸 decode 不一致)。单卡 = 原路。
    ///
    /// 返回本次拍照耗时(已有效 = ZERO)。
    async fn ensure_spec_snap(&mut self, gdn_slot: usize) -> Result<std::time::Duration> {
        if self.tspec()?.spec_snap_valid {
            return Ok(std::time::Duration::ZERO);
        }
        // **共享快照缓冲的并发隔离**：本 turn 即将覆盖唯一的 spec GDN
        // 快照 ⇒ 其他活跃 turn 的“仍有效”标记必须作废（否则它们会恢复
        // 到本 turn 的 GDN 态）。单 turn 时集合为空，路径逐字节不变。
        let keep = self
            .turns
            .executing
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "spec 快照拍摄无执行 turn 选择（并发态漂移）".into(),
            })?;
        let invalidated = self.turns.invalidate_spec_snaps_except(keep);
        if invalidated > 0 {
            owl_shared::log_debug!(
                "spec-snap",
                "共享快照重拍 ⇒ 作废其他 {invalidated} 个 turn 的 spec_snap_valid"
            );
        }
        let ts = std::time::Instant::now();
        {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.pool.capture_spec_snap(d.graphs.session.face_mut(), gdn_slot),
                p => p.pool.capture_spec_snap(p.graphs.session.face_mut(), gdn_slot))?;
        }
        self.tspec()?.spec_snap_valid = true;
        Ok(ts.elapsed())
    }

    /// **verify-split 在场判据**（2026-11-27）：spec 状态缓冲在场 **且** 本 depth
    /// 的 verify 图已捕获（图捕获面把缓冲烘成 GDN 出态）。两者同门 ⇒ 同一
    /// boot 内所有 spec verify 图（单 turn / 批宽）语义一致。
    fn spec_verify_split(&self, depth: usize) -> bool {
        self.dev.pool.has_spec_shadow() && self.dev.graphs.verify_slot(depth, 0).is_some()
    }

    /// **② 取本轮草稿**(S6d):轮末 propose 的产物优先;首轮走 eager propose;
    /// Dumb 档 = anchor 重复。返回 (草稿, propose 耗时)。
    async fn acquire_drafts(
        &mut self,
        token: u32,
        pos: usize,
        draft_pos: usize,
        depth: usize,
    ) -> Result<(Vec<u32>, std::time::Duration)> {
        let mut spent = std::time::Duration::ZERO;
        // **降级态不许消费陈旧草稿**(2026-11-03 立案;`deg` 永不恢复的真凶):
        //
        // `spec_drafts_host` 是"**上一轮 ⑦** 为本轮预产的草稿"(位置 = 上一轮
        // 结束时的 fed)。降级态只在 `probe_every` 步之后开一轮探测 —— 中间隔着
        // 8~64 枚**裸 decode**,草稿早过期了;而旧实现在探测轮照旧 `take()` 它
        // ⇒ 每轮都在拿 ~64 token 之前的预测去对现在的 target ⇒ 必然 m=0。
        // 真机取证(双 3080 / 101k turn):降级 **53 次探测全部 m=0**、
        // `spec.undegrad=0`、`deg=3238/6445`(一半的解码步永久裸跑)。
        // ⇒ 降级态一律丢弃,改走下面的**当步 eager propose**。
        let degraded_now = self.tspec_ref()?.spec_degraded;
        if degraded_now {
            self.tspec()?.spec_drafts_host = None;
        }
        let drafts: Vec<u32> = if let Some(mut d) = self.tspec()?.spec_drafts_host.take() {
            // depth 联动截断(2026-10-09 depth=3 案):⑦ propose 恒产 7
            // 草稿,depth<7 时下轮 block=1+7 行装不进 T=depth+1 捕获图
            // (ids 8≠4 装填拒,pump 退役)。与轮首直调分支的
            // d.truncate(depth) 同款,收口在消费点单处。
            d.truncate(depth);
            owl_shared::log_debug!("spec-round", "acquire pos={pos} src=stored");
            d
        } else if self
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .map(|d| d.as_dflash2().is_some())
            .unwrap_or(false)
        {
            let ts = std::time::Instant::now();
            let lookup = self.dflash_lookup_for_tail(&[])?;
            let mut d = self
                .dflash_propose(token, pos, draft_pos, lookup.as_ref())
                .await?;
            d.truncate(depth); // depth ≤ 7(草稿恒 7 产;T 图定形 depth+1)
            spent = ts.elapsed();
            owl_shared::log_debug!(
                "spec-round",
                "acquire target_pos={pos} draft_pos={draft_pos} src=eager"
            );
            d
        } else if self.dev.spec_rt.drafter.is_some() {
            let ts = std::time::Instant::now();
            self.propose_first(token, pos, depth).await?;
            spent = ts.elapsed();
            self.tspec()?
                .spec_drafts_host
                .take()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "propose_first 未产出草稿(上游相位漂移)".into(),
                })?
        } else {
            vec![token; depth] // Dumb:哑草稿 = anchor 重复
        };
        Ok((drafts, spent))
    }

    pub(crate) async fn write_bt(&mut self, sid: u64) -> Result<()> {
        // **视图态:不写全量 bt**(2026-10-23)。部分驻留档的链上有宿主占位符;
        // decode 走 `sel_pt`、verify 走逐行 `bt8`,全量 `bt` 不是权威。
        // 之前 spec 轮 `grew`/DFlash2 propose 仍无条件写 ⇒ 撞占位符守卫。
        if self.sel.has_view() && self.dev.graphs.session.has_input("sel_pt") {
            return Ok(());
        }
        let table = self.bank.session(sid)?.block_table.clone();
        // ★ **双 rank 镜像**(P2.1-c,2026-10-19):页表是**每 rank 各自**的设备块 ⇒
        // TP 档必须两边都写(否则 peer 的寻址停代)。单卡档 = 原路(零分支)。
        match self.peer.as_mut() {
            None => {
                let face = self.dev.graphs.session.face_mut();
                self.dev.pool.write_bt(face, &table).await
            }
            Some(p) => {
                let (r0, r1) = crate::exec::join2(
                    self.dev
                        .pool
                        .write_bt(self.dev.graphs.session.face_mut(), &table),
                    p.pool.write_bt(p.graphs.session.face_mut(), &table),
                )
                .await;
                r1?;
                r0
            }
        }
    }

    /// GDN 快照拍摄(E2c;块边界跨越时调用):会话格状态 → 槽位缓冲。
    ///
    /// **key = 边界块的内容身份**(逐块父链哈希;`owl_store::ChainCursor`)
    /// —— **不是**物理块号:物理块号是会被回收复用的槽号(`decref` 归零 →
    /// 自由队列 → 下次分配即拿回),拿它当键 ⇒ 槽复用后 `has_snap(旧槽号)`
    /// 命中**别人的状态** = 静默错值(定谳见 store 设计卷 §9.1)。
    /// 边界 token 段来源 = 本 turn 的完整 token 链(`prompt_ids ++ out`;
    /// prefill 期落在 prompt 内,decode 期跨到生成段)—— `fed` 单调不减。
    /// 槽位选择/LRU 覆盖写在 StatePool::capture_snap(state.rs)。
    /// **块边界事件**(唯一入口;一次算身份、三件事共用)。
    ///
    /// 三件(2026-10-19 解耦;原先全被 `snap_device_slots == 0` 一起门掉 —— **语义错**):
    /// ① **链推进 + 逐块身份哈希**(总是;身份是索引与缓存树的共同键);
    /// ② **增量登记进缓存树**(`select_partial`;不登记 ⇒ 块永远 refs==1 ⇒
    ///    结构性不可沉,超卖档直接失效);
    /// ③ **索引采集**(`index_probe`;打分的前置件);
    /// ④ **GDN 快照拍摄**(仅 `pool.snap_capacity() > 0`;前缀复用面)。
    ///
    /// 为什么必须解耦:①③ 是**超卖机制的必需品**,② 是下沉的必需品 ——
    /// 它们与"要不要拍快照"无关。旧实现把四件塞在一个 `snap_device_slots == 0 ⇒ return`
    /// 之后:关快照面 ⇒ **索引不采 + 块不入树 ⇒ 静默不沉**(实测 `snap_device_slots = 0`
    /// 档:下沉 0 块 / 不可沉 1680 块;prefill 假快 942 tok/s)。
    pub(crate) async fn capture_gdn_snap(
        &mut self,
        sid: u64,
        fed: usize,
        snap_keep: bool,
        index_now: bool,
    ) -> Result<()> {
        // **前缀段**(prefill chunk 边界)专用:prompt 页边界有跨会话共享价值
        // ⇒ Durable(可下沉宿主)。生成段边界另走
        // [`Self::capture_gdn_snap_tail`] 的 Transient 档。
        //
        // `snap_keep` = 本边界**是否值得留快照**(2026-10-20 节奏化):
        // 链推进 / 增量登记 / 索引采集**每边界必做**(它们不是为了复用),
        // 只有"拍快照 + 槽满 DtoH 下沉(159 MB ≈ 31 ms)"这一半按节奏做 ——
        // 冷长 prefill 每 512/1024 tok 都拍 = 纯开销;复用只需要**末边界** +
        // 稀疏锚点(见 `phases.rs` 的 `SNAP_EVERY`)。
        // 淘汰优先级档(2026-11-12):末边界 = Dense;消息边界按 dense/binary/extra;
        // 其余 chunk 锚点 = Extra。
        let role = self.prefill_snap_role(fed);
        self.capture_gdn_snap_tail(
            sid,
            fed,
            &[],
            owl_store::SnapDurability::Durable,
            snap_keep,
            index_now,
            role,
        )
        .await
    }

    /// prefill 边界的快照角色：prompt 末页 / 消息边界按布局角色；
    /// 可删图锚点与普通 chunk 边界都落 History。
    ///
    /// **可删图锚点（`evict_snaps`）恒落 `History`**（2026-11-13）：它们是
    /// 删除发生时的恢复面，但**不是长期资产** —— 不进 `msg_snap_keys` /
    /// `tail_snap` / `Protected`；槽位/宿主/盘紧张时与其它 History 一样先走。
    fn prefill_snap_role(&self, fed: usize) -> owl_store::SnapRole {
        let Ok(act) = self.turns.active() else {
            return owl_store::SnapRole::History;
        };
        if fed >= act.prompt_ids.len() {
            return owl_store::SnapRole::Tail;
        }
        // 布局角色优先：消息边界点可能同时是可删图锚点，但它在
        // msg_snaps 里被标成 Tail/History，不能按图锚点降成 History。
        if let Ok(i) = act.msg_snaps.binary_search(&fed) {
            return act
                .msg_snap_roles
                .get(i)
                .copied()
                .unwrap_or(owl_store::SnapRole::History);
        }
        if act.evict_snaps.binary_search(&fed).is_ok() {
            return owl_store::SnapRole::History;
        }
        owl_store::SnapRole::History
    }

    /// **准入替换**:整体释放一条快照资产(设备槽 + 宿主/盘 + 状态账)。
    ///
    /// store 只持账,不持设备句柄 ⇒ 设备槽的清理留在引擎(两 rank 镜像)。
    /// 账在设备层但池内无槽 = 账/槽不平,响亮拒(不静默丢)。
    pub(crate) fn drop_snap_asset_for_admit(&mut self, key: owl_store::SnapKey) -> Result<()> {
        let drop = self.bank.drop_snap_asset(key)?;
        if let Some(path) = drop.disk_path {
            // store 已出账；文件删除归磁盘 I/O 面，下个安全点统一 unlink。
            self.disk.enqueue(path);
        }
        let tier = drop.tier;
        let bytes = drop.bytes;
        if tier == owl_store::Tier::Gpu {
            let slot = self.dev.pool.snap_slot_of(key).ok_or_else(|| {
                ModelError::Msg(format!("快照 {key:?} 在设备层但池内无槽(账/槽不平)"))
            })?;
            self.dev.pool.snap_clear_slot(slot);
            if let Some(pr) = self.peer.as_mut() {
                pr.pool.snap_clear_slot(slot);
            }
        }
        owl_shared::log_debug!("snap", "准入替换:淘汰 {key:?}(tier={tier:?}, {bytes} B)");
        Ok(())
    }

    /// **准入替换时优先保内容**（2026-11-27 ABA 修复）。
    ///
    /// `admit_snap` 的 `Replace` 只描述“设备槽要腾一个”，不代表内容该丢。
    /// Durable 快照必须先去宿主/磁盘；只有 offload 失败才回退到真丢。
    /// 旧实现直接 `drop_snap_asset_for_admit`，B 进场时会把 A 的 tail 快照
    /// 逐掉 ⇒ A 的 KV 单独留在设备/宿主也无法复用，ABA 回到 A 必然 miss。
    pub(crate) async fn displace_snap_for_admit(&mut self, key: owl_store::SnapKey) -> Result<()> {
        let durable = self.bank.snap_durability(key) == Some(owl_store::SnapDurability::Durable);
        if durable {
            if let Some(slot) = self.dev.pool.snap_slot_of(key) {
                // **账说 Host/Disk、池里却还绑着设备槽 = 镜像残留**。
                // 内容已经在更冷层，直接释放设备槽即可；再调 `snap_offload`
                // 会报“已在宿主层”，旧兜底随后把这条快照真的丢了，下一轮
                // restore 就撞 `身份未登记`（ABAB 实测）。
                match self.bank.state_locate(key) {
                    Some(owl_store::Tier::Host) | Some(owl_store::Tier::Disk) => {
                        self.clear_snap_slot(key, slot);
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.admit.stale_slot", 1, file!(), line!());
                        });
                        return Ok(());
                    }
                    _ => {}
                }
                match self.snap_offload(key, slot).await {
                    Ok(()) => {
                        owl_shared::metrics::with_metrics_store(|m| {
                            m.counter_add("store.snap.admit.offloaded", 1, file!(), line!());
                        });
                        owl_shared::log_debug!(
                            "snap",
                            "准入替换:快照 {key:?} 先下沉宿主(不丢内容;ABA/长前缀复用面)"
                        );
                        return Ok(());
                    }
                    Err(e) => {
                        // 已经落到 Host 的镜像残留：清槽保留内容，不许 drop。
                        if format!("{e}").contains("已在宿主层") {
                            self.clear_snap_slot(key, slot);
                            return Ok(());
                        }
                        owl_shared::log_warn!(
                            "snap",
                            "准入替换:快照 {key:?} 下沉失败（回退丢弃）: {e}"
                        );
                    }
                }
            }
        }
        self.drop_snap_asset_for_admit(key)
    }

    /// 释放一条快照在设备池里的镜像槽（不碰 store 内容账）。
    fn clear_snap_slot(&mut self, key: owl_store::SnapKey, slot: u32) {
        if self.dev.pool.snap_slot_of(key).is_some() {
            self.dev.pool.snap_clear_slot(slot);
        }
        if let Some(pr) = self.peer.as_mut() {
            if pr.pool.snap_slot_of(key).is_some() {
                pr.pool.snap_clear_slot(slot);
            }
        }
    }

    /// **在指定边界拍一张快照**(单一产地:正常 prefill/decode 边界与"中断补拍"
    /// 共用这一份 —— 槽位选择 / 双 rank 镜像 / 登记账簿 / 保护面全在此)。
    ///
    /// `key` = 边界块的内容身份;`full_blocks` = 该边界对应的整块数(记账口径)。
    /// 返回 `true` = 快照已在账(含同键 Touch);`false` = 准入 Skip(未拷贝)。
    async fn capture_snap_at_boundary(
        &mut self,
        sid: u64,
        key: owl_store::SnapKey,
        full_blocks: usize,
        durability: owl_store::SnapDurability,
        role: owl_store::SnapRole,
    ) -> Result<bool> {
        let gdn_slot = self.turns.active().map(|a| a.gdn_slot).unwrap_or(0);
        // **准入(2026-11-12)**:先问账,再选槽/拷贝。
        //
        // - `Skip` ⇒ 不占格、不选槽、不搬 159 MiB;
        // - `Replace(victim)` ⇒ 先整体释放 victim(设备槽 + 宿主/盘 + 账),
        //   再照常 capture(同一笔操作内完成,避免中间态超容);
        // - `Touch` ⇒ 同键已在账:照常重拍(内容刷新),不占新格;
        // - `Transient` / 无会话归属 / `session_cap=0` ⇒ `Add`(旧行为)。
        //
        // 快照准入只按角色优先级，不按活跃会话点名保护。
        let policy = owl_store::SnapAdmitPolicy {
            session_cap: self.boot.cfg.knobs.snap_session_cap,
            session_device_cap: self.boot.cfg.knobs.snap_session_device_cap,
        };
        match self.bank.admit_snap(sid, key, durability, policy, &[]) {
            owl_store::SnapAdmit::Add => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.add", 1, file!(), line!());
                });
            }
            owl_store::SnapAdmit::Touch => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.touch", 1, file!(), line!());
                });
            }
            owl_store::SnapAdmit::Skip(reason) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.skip", 1, file!(), line!());
                });
                owl_shared::log_debug!(
                    "snap",
                    "准入跳过:session={sid:#x} key={key:?} role={role:?} reason={reason:?}"
                );
                return Ok(false);
            }
            owl_store::SnapAdmit::Replace(victim) => {
                owl_shared::metrics::with_metrics_store(|m| {
                    m.counter_add("snap.admit.replace", 1, file!(), line!());
                });
                self.displace_snap_for_admit(victim).await?;
            }
        }
        let slot = match self
            .store_state_slot(key, &[], role == owl_store::SnapRole::Tail)
            .await?
        {
            Some(slot) => slot,
            None => {
                owl_shared::log_debug!(
                    "snap",
                    "快照槽满:跳过 {role:?} 捕获 key={key:?}（保住当前 Tail）"
                );
                return Ok(false);
            }
        };
        // 两 rank 各拍各自的池(镜像分配 ⇒ slot 号同构);
        // store 的 state 账是 **host 单份** ⇒ 身份只登记一次(内容相同)。
        {
            let (dev, peer) = (&mut self.dev, self.peer.as_mut());
            crate::exec::mirror2!(dev, peer,
                d => d.snap_dev(gdn_slot, key, slot),
                p => p.snap_dev(gdn_slot, key, slot))?;
        }
        if self.boot.cfg.knobs.probes.debug {
            owl_shared::log_debug!(
                "dbg snap",
                "捕获 blocks={full_blocks} key={key:?} slot={slot} ⇒ used={}",
                self.dev.pool.snap_used()
            );
        }
        // 登记/触达(层 = 设备;档 = 调用方给的事实)
        //
        // ⚠️ 2026-10-28 定谳:必须走 `register_snap_captured`(单源),
        // 不能直接 `state.register_snap_owned` —— 同名边界快照重拍
        // (truncate 尾部重算 / 同 prompt 再次到达同一边界)会产生同键,
        // 若旧键已在宿主/盘就**留尸** ⇒ 下次下沉 `snap_host.put` 撞
        // 「已在宿主层」⇒ 整个 turn 500(实测第 3 次请求必现)。
        // **记账单元 = 一条快照的总字节**(单 rank 平面 × world;2026-11-01):
        // 与盘上文件/宿主块/下沉检查同一口径 —— 按单 rank 记会让 TP2 的
        // `plan_snap_offload` 报「账 79MB ≠ 布局 159MB」而弃置整个 turn。
        let (ghosts, disk_ghost) = {
            let snap_bytes = self.bank.snap_file_bytes();
            self.bank
                .register_snap_captured(key, snap_bytes, durability, sid, full_blocks, role)?
        };
        if let Some(path) = disk_ghost {
            // 同键重拍：旧盘文件已出账，但文件必须删；否则盘上留尸。
            self.disk.enqueue(path);
        }
        if ghosts > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add(
                    "store.snap.rebind_ghost_dropped",
                    ghosts as u64,
                    file!(),
                    line!(),
                );
            });
        }
        // **P1-2**:本 turn 的最新边界进入显式保护面。快照面没有引用计数,
        // 若不记在这里,下一次 Idle/Pressure 可能把它当成最冷条目搬走。
        let at = full_blocks.saturating_mul(self.dev.pool.geom.page);
        {
            let act = self.turns.active_mut()?;
            act.last_snap = Some(key);
            act.last_snap_at = Some(at);
        }
        Ok(true)
    }

    /// **在游标当前链尾补拍一张快照**(2026-11-03:客户端中断长 prefill 时用)。
    ///
    /// 为什么需要:正常路径每个边界都会 `capture_gdn_snap_tail`(它**幂等** ——
    /// 同一 fed 不重复拍),而**是否真拍**由 `snap_keep` 节奏决定;本档(非虚拟化)
    /// 的节奏 = `last_boundary || 每 SNAP_EVERY 个边界 || 消息边界`。客户端在
    /// prefill **中段**断开时,既没有"末边界"也不一定撞上锚点 ⇒ 链虽然发布了
    /// (中断落账),但**边界上没有快照** ⇒ `reuse_face` 只能退回 1 块
    /// (实测 `matched=769 m_raw=1`)⇒ 中断前算完的几万 token 下一轮白重算。
    ///
    /// 这里强制在**当前链尾**重拍一张(`Durable`:prompt 段值得下沉宿主)——
    /// 花 ~31 ms 换回"已算完的前缀可复用"。
    pub(crate) async fn capture_snap_at_cursor(
        &mut self,
        sid: u64,
        durability: owl_store::SnapDurability,
        role: owl_store::SnapRole,
    ) -> Result<bool> {
        let (full_blocks, key) = {
            let s = self
                .bank
                .session_opt(sid)
                .ok_or_else(|| ModelError::Msg(format!("会话 {sid} 不在账")))?;
            (
                s.chain.blocks(),
                owl_store::SnapKey::at_boundary(s.chain.tail()),
            )
        };
        if full_blocks == 0 {
            return Ok(false);
        }
        // **键与 GDN 态必须同一边界**（2026-11-26）。
        //
        // 正常路径由页边界事件推进链游标；spec 满接受轮旧代码不拍边界，
        // 于是 `chain.blocks()` 可能落后于 `act.fed`。此时当前 GDN 态是
        // state@fed，把它存到 state@(blocks*page) 的键上 = 下一轮复原错状态
        // （实测输出跑偏）。宁可少一张尾快照，也不许静默错值。
        if let Ok(act) = self.turns.active() {
            let fed = act.fed;
            let at = full_blocks * self.dev.pool.geom.page.max(1);
            if at != fed {
                owl_shared::log_debug!(
                    "snap",
                    "cursor 补拍跳过:session={sid:#x} 链边界 {at} ≠ fed {fed}"
                );
                return Ok(false);
            }
        }
        let captured = self
            .capture_snap_at_boundary(sid, key, full_blocks, durability, role)
            .await?;
        if captured {
            // **L1 键回填**:cursor 边界若正好是某个消息边界,记下 key
            // （turn 末 Dense 尾锚点通常在最后一个消息边界之后，不匹配 = 正常）。
            let page = self.dev.pool.geom.page.max(1);
            let at = full_blocks * page;
            if let Ok(act) = self.turns.active_mut() {
                if let Ok(i) = act.msg_snaps.binary_search(&at) {
                    act.msg_snap_keys[i] = Some(key);
                }
            }
            owl_shared::log_info!(
                "snap",
                "cursor 补拍:session={sid:#x} 边界 {full_blocks} 块 的快照已就位(role={role:?})"
            );
        }
        Ok(captured)
    }

    /// 同上,但 `tail` = 最后几个**已提交尚未入 `act.out`** 的 token
    /// (spec 轮内边界快照:提交在 emit 之前,`out` 还差本轮那几枚;
    /// 位置 = `out` 尾的下一枚起 —— `out` 不变式:`out.len() = fed - prompt_len + 1`)、
    /// `durability` = 重要性档(生成段逐页边界 = [`Transient`](owl_store::SnapDurability::Transient):
    /// 链一往前就被取代 ⇒ 逐出即丢,不下沉宿主)。
    pub(crate) async fn capture_gdn_snap_tail(
        &mut self,
        sid: u64,
        fed: usize,
        tail: &[u32],
        durability: owl_store::SnapDurability,
        snap_keep: bool,
        index_now: bool,
        role: owl_store::SnapRole,
    ) -> Result<()> {
        // 快照面开关(只门住第 ④ 步;前三步照走)。
        //
        // ⚠️ 2026-10-19 **两道门合并**(两条线各自加的,合入时叠加,都留):
        // ① **消费方门**(perf 线):快照的唯一消费者是**前缀复用**
        //    (`reuse_face` 要求边界快照在场;`restore_snap` 只在 prefix 命中时调用)。
        //    `prefix_cache = false` ⇒ 缓存区份额为 0 ⇒ 复用面结构上恒为 0
        //    ⇒ 每块 152MiB 的 GDN 快照(= 192 片 copy_batch,槽满还要 DtoH 下沉)
        //    是**纯浪费**,实测 67ms/块(8k 请求 ≈ 1.0s ≈ prefill 的 17%:
        //    `prefill.bnd` 3039ms → 0)。
        // ② **容量门**(本线):`snap_device_slots = 0` ⇒ 池结构上无槽(调用方已先行跳过)。
        let snap_on =
            snap_keep && self.dev.pool.snap_capacity() > 0 && self.boot.cfg.knobs.prefix_cache;
        let page = self.dev.pool.geom.page;
        let full_blocks = fed / page;
        if page == 0 || full_blocks == 0 {
            return Ok(()); // 边界 0 = 无已完整块,无状态可拍
        }
        // 1) 纯读游标位置(借用即散)
        let start = self
            .bank
            .session_opt(sid)
            .map(|s| s.chain.blocks())
            .unwrap_or(0);
        if self.boot.cfg.knobs.probes.debug {
            owl_shared::log_debug!(
                "dbg snap",
                "fed={fed} full_blocks={full_blocks} start={start} snap_on={snap_on} cap={} used={}",
                self.dev.pool.snap_capacity(),
                self.dev.pool.snap_used()
            );
        }
        if start >= full_blocks {
            return Ok(()); // 幂等:同一 fed 不重复拍(状态由同一 token 链唯一确定)
        }
        // 2) 取新增整块的 token 段(活跃 turn 的链面;轮内调用带 `tail`)
        let seg = self.tokens_upto_with(start * page, full_blocks * page, tail)?;
        // 3) 推进身份链(段长不符 = 结构性拒,不静默;逐块哈希在同一处重放
        //    —— 身份与游标同源 `owl_store::hash_block`)
        //
        // 逐块**图像指纹**必须在块外取(下面要 `get_mut` 会话账);来源 = 会话
        // spans(已在 submit 侧按像素盖章)⇒ 游标 / 重放 / 增量登记三处同源。
        let mut tags = self.turn_block_tags_with_tail(sid, page, tail);
        // `tail`（spec 轮内已提交未入 out 的 token）也是链的一部分；
        // `turn_block_tags_with_tail` 已按 `next_rope_pos` 补齐位置签名。
        // 仍不足整块 = 结构账未齐，补零避免 advance 因长度拒；纯文本链
        // `block_tags` 返回空 = 无图像/位置身份，`advance` 接受空指纹。
        if !tags.is_empty() && tags.len() < full_blocks {
            tags.resize(full_blocks, 0);
        }
        let advance = self
            .bank
            .advance_session_chain(sid, page, &seg, full_blocks, &tags)?;
        let key = advance.key;
        let per_block = advance.per_block;
        let parent0 = advance.parent0;
        // **S2(§25.2)**:槽位选择 + 冷快照下沉 —— 快照账的真源是 store 的
        // `StateStore`;设备池只做槽位索引。槽满时先**下沉最冷的一条**
        // (内容留宿主),沉不下(宿主满/关)才丢(响亮打点)。
        let mut captured = false;
        if snap_on {
            captured = self
                .capture_snap_at_boundary(sid, key, full_blocks, durability, role)
                .await?;
            if !captured {
                owl_shared::log_debug!(
                    "snap",
                    "边界快照准入跳过(链/索引照常):session={sid:#x} key={key:?}"
                );
            }
        }
        // **L1 键回填**(2026-11-12 二刀):本边界确实拍到了 ⇒ 记下 key,
        // 下一轮 submit 只重分类(不搬内容)。消息边界以外的 chunk 锚点
        // 不在 `msg_snaps` 里,`binary_search` 失败即忽略。
        if captured {
            if let Ok(act) = self.turns.active_mut() {
                if let Ok(i) = act.msg_snaps.binary_search(&fed) {
                    act.msg_snap_keys[i] = Some(key);
                }
            }
        }
        // **B 轴 B-0:同一处顺手采索引**(同一"块边界 + 链尾身份"事件 ⇒
        // 一次算身份、一次推进游标;索引与 GDN 快照共享边界身份)。
        // 逐块登记:物理页由**会话块表**定(池可被多会话共享;旧实现拿
        // 逻辑块号当物理页号 = 单会话且顺序分配才对)。
        // 会话块表快照(两个块共用:增量登记要真槽、索引采集要物理页)
        let bt_now: Vec<u32> = self
            .bank
            .session_opt(sid)
            .map(|s| s.block_table.clone())
            .unwrap_or_default();
        // ── **轮内增量登记**(2026-11-25:目标前缀在飞发布)──
        //
        // 旧行为:目标链只在 turn_end 的 `publish_turn_chain` 登记。请求
        // prefill 完成并开始 decode 后,它的 245K 前缀仍只是 active
        // `block_table` 的私有块,共享前缀树里没有 ChainHash ⇒ 同前缀第二个
        // 请求在首请求 decode 期间 `match_prefix_tagged` 命中 0,整段重算。
        //
        // 这里在 **prefill 的每个页边界**把已写出的整块登记进树:
        // - `fed <= prompt_len` ⇒ 只发布 prompt 段;生成段仍留给 turn_end,
        //   避免把不稳定生成尾写进共享树;
        // - `prefix_cache` 是消费者门(树/快照/回收都在场才发布);
        // - `select_partial` 档继续走同一条路(宿主下沉需要在飞树条目)。
        //
        // `parent0` = 本次推进前的链尾(= 上次登记的尾,逐块父链连续)⇒
        // 每块一次哈希,全 prefill O(n)。只登记**真槽**块(占位块本来就在树里)。
        let publish_inflight = self.boot.cfg.knobs.prefix_cache
            && self
                .turns
                .active()
                .map(|a| fed <= a.prompt_ids.len() && !a.rope_gap)
                .unwrap_or(false)
            && self
                .bank
                .session_opt(sid)
                .map(|s| !s.local_chain)
                .unwrap_or(false);
        if publish_inflight {
            let bt = bt_now.clone();
            let mut blk_slices: Vec<(&[u32], u32)> = Vec::new();
            let mut inc_tags: Vec<owl_store::BlockTag> = Vec::new();
            for (_, blk) in per_block.iter() {
                let slot = bt.get(*blk).copied().unwrap_or(u32::MAX);
                if owl_store::is_host_placeholder(slot) {
                    continue;
                }
                let lo = (*blk - start) * page;
                blk_slices.push((&seg[lo..lo + page], slot));
                // 指纹必须与 `blk_slices` **一一对齐**(跳过占位块时也要一起跳)
                inc_tags.push(tags.get(*blk).copied().unwrap_or(0));
            }
            if !blk_slices.is_empty() {
                let up = self
                    .bank
                    .register_chain_inc_tagged(parent0, &blk_slices, &inc_tags)?;
                self.bank.set_chain_owner(sid, &up.inserted);
                mcnt("store.chain.inc.blocks", up.inserted.len() as u64);
                mcnt("store.chain.inc.evicted", up.evicted.len() as u64);
            }
        }
        // **B 轴 B-0:索引采集**(同一"块边界"事件;物理页由会话块表定)
        if self.boot.cfg.knobs.index_probe {
            let mut todo: Vec<(owl_store::ChainHash, usize, usize)> =
                Vec::with_capacity(per_block.len());
            for (hash, blk) in &per_block {
                let Some(phys) = bt_now.get(*blk).copied() else {
                    return Err(ModelError::Msg(format!(
                        "索引采集:逻辑块 {blk} 无物理页(块表 {} 项)",
                        bt_now.len()
                    )));
                };
                // **占位块跳过**(部分驻留档:内容在宿主 ⇒ 没有设备页可回读)。
                // 索引是**内容身份**键控的 ⇒ 该块在沉走之前就已采过(幂等早退也会挡),
                // 拿占位符当页号算 dtoh 偏移 = 越界读(27B Stage2 实测踩出)。
                if owl_store::is_host_placeholder(phys) {
                    mcnt("store.index.skip.host", 1);
                    continue;
                }
                todo.push((*hash, *blk, phys as usize));
            }
            if index_now {
                // 完整召回前一次补齐：把廉价边界攒下的项一起送进一次 D2H。
                let mut all = self.sel.take_index_pending();
                all.append(&mut todo);
                self.collect_index_for_blocks(&all).await?;
            } else {
                // 廉价边界：只记身份/页号，不触发 D2H（块在调和时受保护）。
                self.sel.push_index_pending(todo);
            }
        }
        Ok(())
    }

    /// **B-0 索引采集（GPU 版；2026-10-23）**。
    ///
    /// 池内 K **不回读**：逐块 × 逐层发射 `owl_mean_k_block_{f16,fp8}`，
    /// 核内完成逆 RoPE + page 个 token 的 Mean-K 归约；D2H 只有
    /// `[blocks][layers][hkv][hd]` f16（27B 几何 = 32 KiB/块）。
    ///
    /// 辅助面（物理页号 + cos/sin）打成一个 U8 块一次上传，再用
    /// `BlockSlice` 切给核；输出块最后登记为 `out`（槽序契约 4）。
    async fn collect_index_gpu(
        &mut self,
        todo: &[&(owl_store::ChainHash, usize, usize)],
        dim: usize,
        layers: usize,
        kv_heads: usize,
    ) -> Result<()> {
        let page = self.dev.pool.geom.page;
        let (hkv, hd) = (self.dev.pool.geom.dims.hkv, self.dev.pool.geom.dims.hd);
        let half = self.dev.boot.rope.rotary_dim() / 2;
        if half == 0 || 2 * half > hd {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：rotary half={half} 与 head_dim={hd} 不自洽"
            )));
        }
        let n = todo.len();
        let fp8 = self.dev.pool.geom.is_fp8();
        let entry = if fp8 {
            "owl_mean_k_block_fp8"
        } else {
            "owl_mean_k_block_f16"
        };
        // 池格式与索引几何必须同口径（f16 走 `__half`，bf16 尚未建臂）
        let per_block_elems = layers * kv_heads * dim;
        let out_elems = n * per_block_elems;
        let k_dtype = if fp8 { Dtype::U32 } else { Dtype::F16 };
        let k_layers: Vec<(u64, Dtype)> = self
            .dev
            .pool
            .kvs()
            .iter()
            .take(layers)
            .map(|kv| {
                let dt = kv.k_cache.0.dtype;
                (kv.k_cache.0.id, dt)
            })
            .collect();
        if k_layers.len() != layers {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：池层数 {} ≠ 索引层数 {layers}",
                k_layers.len()
            )));
        }
        for (id, dt) in &k_layers {
            if *dt != k_dtype {
                return Err(ModelError::Msg(format!(
                    "Mean-K 索引：层块 id={id} dtype={dt:?}，期望 {k_dtype:?}"
                )));
            }
        }
        let t_index = std::time::Instant::now();
        // 辅助块 = phys[n] u32 + cos[n*page*half] f32 + sin[n*page*half] f32
        let phys_bytes = n * 4;
        let rope_elems = n * page * half;
        let cos_off = phys_bytes;
        let sin_off = cos_off + rope_elems * 4;
        let aux_len = sin_off + rope_elems * 4;
        let mut aux = Vec::with_capacity(aux_len);
        for (_, _, phys) in todo {
            aux.extend_from_slice(&(*phys as u32).to_le_bytes());
        }
        let mut sin = Vec::with_capacity(rope_elems * 4);
        for (_, blk, _) in todo {
            for t in 0..page {
                let pos = blk * page + t;
                let Some((c, s)) = self.dev.boot.rope.cos_sin_at(pos) else {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：rope 表不含位置 {pos}（表长 {}）",
                        self.dev.boot.rope.max_pos()
                    )));
                };
                for v in c {
                    aux.extend_from_slice(&v.to_le_bytes());
                }
                for v in s {
                    sin.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        aux.extend_from_slice(&sin);
        let face = self.dev.graphs.session.face_mut();
        let aux_b = face
            .htod(Dtype::U8, &vec![aux_len], &aux, "kvmem.index.aux")
            .await?;
        let out_b = match face
            .alloc_uninit(Dtype::F16, out_elems, "kvmem.index.mean_k")
            .await
        {
            Ok(b) => b,
            Err(e) => {
                if let Err(fe) = face.free(&[aux_b.id]).await {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：输出分配失败 {e}；辅助块释放失败 {fe}"
                    )));
                }
                return Err(e);
            }
        };
        let src = owl_models::kernel::source(entry).to_string();
        let launch_res: Result<()> = async {
            for (layer, (id, dt)) in k_layers.iter().enumerate() {
                let msg = owl_iface::contract::LaunchMsg {
                    kernel: owl_iface::contract::KernelSource {
                        name: entry.to_string(),
                        source: src.clone(),
                    },
                    args: vec![
                        owl_iface::contract::Arg::block(*id, *dt, 1),
                        owl_iface::contract::Arg::block_slice(
                            aux_b.id,
                            cos_off as u64,
                            rope_elems as u64,
                            Dtype::F32,
                            2,
                        ),
                        owl_iface::contract::Arg::block_slice(
                            aux_b.id,
                            sin_off as u64,
                            rope_elems as u64,
                            Dtype::F32,
                            2,
                        ),
                        owl_iface::contract::Arg::block_slice(aux_b.id, 0, n as u64, Dtype::U32, 1),
                        owl_iface::contract::Arg::I32(page as i32),
                        owl_iface::contract::Arg::I32(hkv as i32),
                        owl_iface::contract::Arg::I32(hd as i32),
                        owl_iface::contract::Arg::I32(half as i32),
                        owl_iface::contract::Arg::I32(layer as i32),
                        owl_iface::contract::Arg::I32(layers as i32),
                        owl_iface::contract::Arg::block(out_b.id, Dtype::F16, 2),
                    ],
                    grid: (n as u32, hkv as u32, 1),
                    block: (hd as u32, 1, 1),
                    shared_mem: 0,
                    out_elems,
                };
                let got = face.launch(msg).await?;
                if got.id != out_b.id {
                    return Err(ModelError::Msg(format!(
                        "Mean-K 索引：发射回执输出块 {} ≠ 预期 {}",
                        got.id, out_b.id
                    )));
                }
            }
            Ok(())
        }
        .await;
        let dtoh_res = match launch_res {
            Ok(()) => {
                let mut bytes = vec![0u8; out_elems * 2];
                face.dtoh(&out_b, &mut bytes).await.map(|()| bytes)
            }
            Err(e) => Err(e),
        };
        let free_res = face.free(&[aux_b.id, out_b.id]).await;
        let bytes = match (dtoh_res, free_res) {
            (Ok(b), Ok(())) => b,
            (Ok(_), Err(fe)) => return Err(fe),
            (Err(e), Ok(())) => return Err(e),
            (Err(e), Err(fe)) => {
                return Err(ModelError::Msg(format!(
                    "Mean-K 索引：采集失败 {e}；且 scratch 释放失败 {fe}"
                )))
            }
        };
        if bytes.len() != out_elems * 2 {
            return Err(ModelError::Msg(format!(
                "Mean-K 索引：回读 {}B ≠ {out_elems}×2B",
                bytes.len()
            )));
        }
        let mut off = 0usize;
        for (hash, _, _) in todo {
            let end = off + per_block_elems * 2;
            let flat: Vec<u16> = bytes[off..end]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            self.bank.index_register_flat(*hash, flat)?;
            off = end;
        }
        let el = t_index.elapsed().as_secs_f64() * 1000.0;
        self.sel.note_index(el);
        Ok(())
    }

    /// **B-0 索引采集(批版)**(回读形态;§8.1 路 A;2026-10-20 批化+并行):
    /// 块边界新增的 N 块**一次 D2H** + **多线程 host 解码**,再逐块登记。
    ///
    /// 旧实现逐块 `dtoh_batch` + 单线程逐元素解码/逆 RoPE:27B/GGUF chunk1024
    /// 实测 **60 ms/边界**(32 块)—— 占 prefill 的 6%,且随 chunk 线性。
    /// 本版两条都不改语义:每块的 (层,头) 累加顺序与旧版**逐位相同**(线程按块
    /// 切分,块内循环不变);D2H 片序 = (块, 层)。
    ///
    /// - `items` = `(block_hash, logical_block, phys_page)`;
    /// - 幂等:已在索引账的块跳过(重复边界只会是重拍);
    /// - 关(缺省)= 调用方不调(零开销)。
    pub(crate) async fn collect_index_for_blocks(
        &mut self,
        items: &[(owl_store::ChainHash, usize, usize)],
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let Some(ix_geom) = self.bank.index().map(|i| i.geometry()) else {
            return Ok(()); // 索引未注册(未开采集)
        };
        let (dim, layers, kv_heads) = ix_geom;
        let page = self.dev.pool.geom.page;
        let (hkv, hd) = (self.dev.pool.geom.dims.hkv, self.dev.pool.geom.dims.hd);
        if hd != dim || hkv != kv_heads {
            return Err(owl_iface::contract::ModelError::Msg(format!(
                "索引几何与池不符:index (dim={dim}, hkv={kv_heads}) ≠ pool (hd={hd}, hkv={hkv})"
            )));
        }
        // **池页格式从池实况取**(单源:`KvPageFormat::of_pool`)。
        // 行解码/scale 槽由 `KvPageCodec` 多态提供；调用点不写格式分支。
        let codec = crate::exec::kvpage::KvPageFormat::of_pool(self.dev.pool.geom.kv_dtype).codec();
        let k_scale_elems = codec.k_scale_elems(page, hkv);
        let k_scale_bytes = k_scale_elems * std::mem::size_of::<u16>();
        let todo: Vec<&(owl_store::ChainHash, usize, usize)> = items
            .iter()
            .filter(|(h, _, _)| !self.bank.index().is_some_and(|i| i.contains(*h)))
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        // INT8 Mean-K 暂无 GPU 块级核；走本函数的 host K+scale 回读路径。
        // （f16/fp8 保持既有 GPU 快路。）
        if self.boot.cfg.knobs.index_gpu && !self.dev.pool.geom.is_int8() {
            return self.collect_index_gpu(&todo, dim, layers, kv_heads).await;
        }
        let t_index = std::time::Instant::now();
        let page_bytes = codec.page_bytes(page, hkv, hd);
        let per_block_bytes = layers * page_bytes;
        // 一条批命令读完 N 块 × layers 层的 K 页(片序 = 块, 层)
        let mut pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            Vec::with_capacity(todo.len() * layers);
        // INT8 的 K scale 与 K 页同序取回（普通格式槽数 = 0）。
        let mut scale_pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            Vec::with_capacity(todo.len() * layers);
        for (_, _, phys) in &todo {
            for kv in self.dev.pool.kvs().iter().take(layers) {
                pieces.push((&kv.k_cache.0, *phys * page_bytes, page_bytes));
                if k_scale_bytes > 0 {
                    let Some(int8) = kv.int8.as_ref() else {
                        return Err(owl_iface::contract::ModelError::Msg(
                            "INT8 索引采集缺 K scale 平面".into(),
                        ));
                    };
                    scale_pieces.push((&int8.k_scale.0, *phys * k_scale_bytes, k_scale_bytes));
                }
            }
        }
        let all = {
            let face = self.dev.graphs.session.face_mut();
            face.dtoh_batch(&pieces).await?
        };
        let scale_all = if scale_pieces.is_empty() {
            Vec::new()
        } else {
            let face = self.dev.graphs.session.face_mut();
            face.dtoh_batch(&scale_pieces).await?
        };
        let scale_f32: Vec<f32> = scale_all
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        // **cos/sin 表在主机线程取好**(位置 = 逻辑块;`Rope` 句柄不跨线程共享)
        let ropes: Vec<Vec<(Vec<f32>, Vec<f32>)>> = todo
            .iter()
            .map(|(_, blk, _)| {
                (0..page)
                    .map(|t| {
                        self.dev
                            .boot
                            .rope
                            .cos_sin_at(blk * page + t)
                            .map(|(c, s)| (c.to_vec(), s.to_vec()))
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .collect();
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(todo.len());
        // 原子游标放在 scope **外**:scoped 线程借用它到 scope 结束
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<(usize, Vec<owl_store::MeanKEntry>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                let (next, todo, all, ropes, scale_f32) = (&next, &todo, &all, &ropes, &scale_f32);
                handles.push(s.spawn(
                    move || -> Result<Vec<(usize, Vec<owl_store::MeanKEntry>)>> {
                        let mut local = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= todo.len() {
                                break;
                            }
                            let kbuf = &all[i * per_block_bytes..(i + 1) * per_block_bytes];
                            let mut collector =
                                owl_store::MeanKCollector::new(dim, layers, kv_heads)?;
                            let mut row = vec![0.0f32; hd];
                            for li in 0..layers {
                                let lb = &kbuf[li * page_bytes..(li + 1) * page_bytes];
                                let sb = (i * layers + li) * k_scale_elems;
                                let scale = crate::exec::kvpage::KvRowScale {
                                    k: &scale_f32[sb..sb + k_scale_elems],
                                    v: &[],
                                };
                                for t in 0..page {
                                    let Some((cos, sin)) = ropes[i].get(t) else {
                                        continue;
                                    };
                                    if cos.is_empty() {
                                        continue; // 位置超 rope 表(与旧版 `continue` 同)
                                    }
                                    for h in 0..hkv {
                                        codec.k_row(lb, &scale, t, h, hkv, hd, &mut row)?;
                                        collector.push_post_rope_halves(li, h, &row, cos, sin)?;
                                    }
                                }
                            }
                            local.push((i, collector.finish()?));
                        }
                        Ok(local)
                    },
                ));
            }
            let mut acc = Vec::new();
            let mut err: Option<owl_iface::contract::ModelError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(v)) => acc.extend(v),
                    Ok(Err(e)) => {
                        err.get_or_insert(e);
                    }
                    Err(_) => {
                        err.get_or_insert(owl_iface::contract::ModelError::Msg(
                            "索引采集线程 panic(设计外)".into(),
                        ));
                    }
                }
            }
            match err {
                Some(e) => Err(e),
                None => Ok(acc),
            }
        })?;
        // 顺序登记(身份 → 条目),与旧版同序
        let mut by_idx: Vec<Option<Vec<owl_store::MeanKEntry>>> =
            (0..todo.len()).map(|_| None).collect();
        for (i, e) in results {
            by_idx[i] = Some(e);
        }
        for (i, entries) in by_idx.into_iter().enumerate() {
            let (hash, _, _) = todo[i];
            self.bank.index_register(
                *hash,
                entries.ok_or_else(|| {
                    owl_iface::contract::ModelError::Msg(format!("索引采集漏块:第 {i} 块无条目"))
                })?,
            )?;
        }
        let el = t_index.elapsed().as_secs_f64() * 1000.0;
        self.sel.note_index(el);
        Ok(())
    }

    /// **快照下沉**(设备槽 → 宿主;一条 swap 搬 N 片)。
    ///
    /// ⚠️ 宿主梯满时由 **store 政策**先逐最冷条目(见 `plan_snap_offload`)——
    /// 逐出量在此上报(store 零日志依赖:`evicted_bytes` 差分)。
    pub(crate) async fn snap_offload(&mut self, key: owl_store::SnapKey, slot: u32) -> Result<()> {
        let ev0 = self.bank.snap_host_evicted_bytes();
        let (pieces, table) = self.bank.plan_snap_offload(key, slot)?;
        let table = match self
            .swap_all_ranks(owl_iface::contract::SwapDir::Out, &pieces, table)
            .await
        {
            Ok(t) => t,
            Err(e) => {
                self.bank.abort_snap_offload(key);
                return Err(e);
            }
        };
        self.bank.commit_snap_offload(key, table)?;
        let ev = self.bank.snap_host_evicted_bytes().saturating_sub(ev0);
        if ev > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.snap.host_evict_bytes", ev, file!(), line!());
            });
            owl_shared::log_debug!(
                "store",
                "宿主梯满 ⇒ 逐最冷快照 {ev}B(政策 = 与 KV 腿同一份 EvictPolicy;被逐边界从此不可复用)"
            );
        }
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.snap.out", 1, file!(), line!());
            m.counter_add(
                "store.snap.out.bytes",
                self.bank.snap_bytes() as u64,
                file!(),
                line!(),
            );
        });
        // **大页提示可观测面**(2026-10-19):宿主块若未拿到大页,冷写回到 4KiB
        // 缺页速度(159 MiB 约 80ms vs 12ms)⇒ 不许静默(指标 + 首次点名)。
        let hint_fail = self.bank.snap_host_hint_failures();
        if hint_fail > 0 {
            owl_shared::metrics::with_metrics_store(|m| {
                m.counter_add("store.host.hint_fail", hint_fail as u64, file!(), line!());
            });
            owl_shared::log_debug!(
                "store",
                "宿主块大页提示未生效 {hint_fail} 块:冷写按 4KiB 缺页(下沉会更慢;查 THP 姿态 /sys/kernel/mm/transparent_hugepage/enabled)"
            );
        }
        Ok(())
    }

    /// **快照回灌**(宿主 → 设备槽;一条 swap 搬 N 片)。
    pub(crate) async fn snap_onload(&mut self, key: owl_store::SnapKey, slot: u32) -> Result<()> {
        let (pieces, table) = self.bank.plan_snap_onload(key, slot)?;
        let table = match self
            .swap_all_ranks(owl_iface::contract::SwapDir::In, &pieces, table)
            .await
        {
            Ok(t) => t,
            Err(e) => {
                // 台子随失败的 connector 消失 ⇒ 内容已丢 ⇒ 条目一并删
                self.bank.abort_snap_onload(key);
                return Err(e);
            }
        };
        self.bank.commit_snap_onload(key, table)?;
        self.dev.pool.snap_place(slot, key);
        // **TP:peer 的池槽索引同刻对齐**(物理槽由 swap 两 rank 同步写入;
        // 索引不镜像 ⇒ 后续逐出/复用判据在两侧漂移)
        if let Some(pr) = self.peer.as_mut() {
            pr.pool.snap_place(slot, key);
        }
        // **触达入 store 账**(§30.6-②):store 的 `last_use` 是出序输入;
        // 池的 `last_use` 只是物理面。两处同刻更新 ⇒ 判据与池不再漂。
        self.bank.touch_snap(key);
        owl_shared::metrics::with_metrics_store(|m| {
            m.counter_add("store.snap.in", 1, file!(), line!());
            m.counter_add(
                "store.snap.in.bytes",
                self.bank.snap_bytes() as u64,
                file!(),
                line!(),
            );
        });
        Ok(())
    }

    /// **为一次快照拍摄选设备槽**（Phase 3）：池满时的受害者下沉/丢弃
    /// 全部在 `StoreHook::Acquire(State::Slot)` 内完成。
    pub(crate) async fn snap_ensure_slot(&mut self, key: owl_store::SnapKey) -> Result<u32> {
        let out = self
            .store_hook(crate::store_hook::StoreHook::state_slot(key))
            .await?;
        out.state_slot.ok_or_else(|| ModelError::EngineInvariant {
            what: format!("Acquire(State::Slot) 未返回快照槽: {key:?}"),
        })
    }

    /// **快照就位到设备**（restore 前置；§25.2）。
    ///
    /// Phase 3 起只经 `StoreHook::Acquire(State)`：Gpu 命中 / Host 回灌 /
    /// Disk→Host→Device 两跳、受害者下沉/丢弃全部在 store hook 内完成。
    pub(crate) async fn snap_ensure_resident(&mut self, key: owl_store::SnapKey) -> Result<u32> {
        let out = self
            .store_hook(crate::store_hook::StoreHook::state(key))
            .await?;
        out.state_slot.ok_or_else(|| ModelError::EngineInvariant {
            what: format!("Acquire(State) 未返回快照槽: {key:?}"),
        })
    }

    /// 取本 turn 已喂入 KV 的 token 段 `[lo, hi)`(= `prompt_ids ++ out`)。
    /// 越过已喂面 = **结构性拒**(快照边界不得越过 KV 真实内容 —— 静默截断
    /// 会让快照身份与实际内容脱节)。
    /// 本 turn 的 token 链区间 `[lo, hi)`(快照边界段来源;`coverage.rs` 回算
    /// 块身份同用 —— 链身份必须与索引登记同源)。
    pub(crate) fn tokens_upto(&self, lo: usize, hi: usize) -> Result<Vec<u32>> {
        self.tokens_upto_with(lo, hi, &[])
    }

    /// 同上,但 `hi` 越过 `act.out` 尾时由 `tail` 补(spec 轮内边界快照专用:
    /// 本轮已提交的 token 还在 `toks` 里,尚未进 `out`)。越界 = 响亮拒。
    pub(crate) fn tokens_upto_with(&self, lo: usize, hi: usize, tail: &[u32]) -> Result<Vec<u32>> {
        let act = self.turns.active().map_err(|_| {
            ModelError::Msg("无活跃 turn:快照边界必须落在本 turn 的 token 链上".into())
        })?;
        let plen = act.prompt_ids.len();
        let mut seg = Vec::with_capacity(hi.saturating_sub(lo));
        for i in lo..hi {
            if i < plen {
                seg.push(act.prompt_ids[i]);
            } else {
                let j = i - plen;
                // `out` 在先,`tail` 接在 `out` 尾之后(单源位置:不乱猜)
                let t = match act.out.get(j) {
                    Some(t) => Some(*t),
                    None => j
                        .checked_sub(act.out.len())
                        .and_then(|k| tail.get(k))
                        .copied(),
                };
                match t {
                    Some(t) => seg.push(t),
                    None => {
                        return Err(ModelError::Msg(format!(
                            "快照边界越界:token {i} 未喂(plen={plen} out={} tail={})",
                            act.out.len(),
                            tail.len()
                        )))
                    }
                }
            }
        }
        Ok(seg)
    }
}

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **eager fold**（合批 finish 的对称面）：快照恢复 + 记录前缀重放。
    /// 记录取自本 rank 的单 verify 图输出槽（batch stage 已逐 rank 拷好）。
    pub(crate) async fn fold_step_eager(
        &mut self,
        gdn_slot: usize,
        rows: usize,
        depth: usize,
        // verify-split：主池仍是 state@pos ⇒ 免 restore（见 `spec_fold_to`）。
        need_restore: bool,
    ) -> Result<()> {
        if rows == 0 || rows > depth + 1 {
            return Err(ModelError::Msg(format!(
                "fold eager rows={rows} 越界（active depth={depth}）"
            )));
        }
        let n_rec = self.pool.gdn_count() * owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER;
        let vg = self
            .graphs
            .verify_slot(depth, 0)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("fold eager: 单 verify 图缺席(depth={depth}, ring={gdn_slot})"),
            })?;
        let records: Vec<Bytes> = (0..n_rec)
            .map(|i| {
                vg.output_block(&format!("r{i}"))
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: format!("fold eager: 记录槽 r{i} 缺席"),
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        if need_restore {
            let face = self.graphs.session.face_mut();
            self.pool.restore_spec_snap(face, gdn_slot).await?;
            // **跨流栅栏(2026-11-26)**：restore 只在 session face 的 COMPUTE 流上
            // **入队** `copy_batch`（不同步，见 `mem/state.rs`），且 eager fold 不走
            // 图面而是同一 face 上重放 ops 树 —— TP 面的通信若走独立流即无跨流
            // 排序保证。与 `fold_step_dev` 同构补一道排干（成本 ≈ 0）。
            face.sync().await?;
        }
        let m1 = rows;
        let m = rows - 1;
        let d = self.pool.geom.dims;
        let key_dim = d.nk * d.hk;
        let value_dim = d.nv * d.hv;
        let views: Vec<TensorOps> = records
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let shape = match i % owl_shared::config::SPEC_FOLD_RECORDS_PER_LAYER {
                    0 | 1 => vec![m1, key_dim],
                    2 => vec![m1, value_dim],
                    3 | 4 => vec![m1, d.nk, d.hk],
                    5 => vec![m1, d.nv, d.hv],
                    _ => vec![m1, d.nv],
                };
                TensorOps::of_block(b.id, d.dtype, shape)
            })
            .collect();
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![1],
            &[gdn_slot as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let gdns: Vec<owl_models::layers::gdn::GdnBuffers> = self
            .pool
            .gdn_caches()
            .into_iter()
            .map(|l| owl_models::layers::gdn::GdnBuffers {
                conv_q: l.conv_q,
                conv_k: l.conv_k,
                conv_v: l.conv_v,
                rec: l.rec,
                slots: slots_t.clone(),
            })
            .collect();
        let cu_t = TensorOps::from_host(
            Dtype::F32,
            vec![2],
            &[0.0f32, m1 as f32]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let roots = owl_models::spec::fold_tree(
            &self.boot.model,
            &views,
            &gdns,
            &gdns,
            &slots_t,
            &cu_t,
            gdn_slot,
            m,
            self.env().gdn.scalar,
        )?;
        let refs: Vec<&TensorOps> = roots.iter().collect();
        let env = self.env();
        let face = self.graphs.session.face_mut();
        // 同 `fold_dev`：副作用根，收尾即还。
        owl_models::interpreters::eval_ops_side_effect_env(&refs, face, env, self.boot.tp.as_ref())
            .await?;
        Ok(())
    }

    /// **GDN 快照拍摄设备半**(两 rank 各拍各自的池;键 = 边界块**内容身份**)。
    ///
    /// `slot` 由 host 侧 `snap_ensure_slot` 选好(store 的 state 账是单份,
    /// 镜像分配 ⇒ 每 rank 的池同槽号);本方法只做 D2D 拍摄。
    pub(crate) async fn snap_dev(
        &mut self,
        gdn_slot: usize,
        key: owl_store::SnapKey,
        slot: u32,
    ) -> Result<()> {
        let face = self.graphs.session.face_mut();
        self.pool
            .capture_snap(face, gdn_slot, key, Some(slot))
            .await
    }
}

/// 草稿对齐探针的纯格式化：**空/短 drafts 不许越界**。
/// 2026-11-29 外部服务 `draft_trace=true` 实测空 drafts panic（len=0 index=0）。
fn draft_alignment_hits(drafts: &[u32], ids: &[u32], depth: usize) -> Vec<String> {
    (0..depth.min(drafts.len()))
        .map(|i| {
            let near = if i > 0 && i <= ids.len() && drafts[i] == ids[i - 1] {
                "←(i-1)"
            } else if i < ids.len() && drafts[i] == ids[i] {
                "HIT"
            } else if i + 1 < ids.len() && drafts[i] == ids[i + 1] {
                "→(i+1)"
            } else {
                ""
            };
            format!("d{}={}{}", i, drafts[i], near)
        })
        .collect()
}

#[cfg(test)]
mod draft_probe_tests {
    use super::draft_alignment_hits;

    #[test]
    fn empty_drafts_do_not_index() {
        assert!(draft_alignment_hits(&[], &[1, 2, 3], 5).is_empty());
    }

    #[test]
    fn short_drafts_and_ids_are_bounded() {
        let hits = draft_alignment_hits(&[7, 9], &[7, 9], 5);
        assert_eq!(hits, vec!["d0=7HIT", "d1=9HIT"]);
        let hits = draft_alignment_hits(&[7], &[], 5);
        assert_eq!(hits, vec!["d0=7"]);
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;

    /// C4：合批轮（W≥2）不得更新轮成本/降级窗口；W1/solo 必须更新。
    #[test]
    fn degrade_accounting_only_on_w1_or_solo() {
        assert!(degrade_accounting_on(None), "solo 轮要记");
        assert!(degrade_accounting_on(Some(1)), "W1 批轮要记");
        assert!(!degrade_accounting_on(Some(2)), "W2 不得污染降级账");
        assert!(!degrade_accounting_on(Some(4)), "W4 不得污染降级账");
    }

    const W: u32 = SPEC_ADAPTIVE_WARMUP_ROUNDS;
    const DMIN: usize = 3;

    /// 降档:连 2 个低窗才切;warmup 前双路都不动。
    #[test]
    fn ladder_downs_after_two_low_windows() {
        // warmup 前(W-1 轮):不判
        let (d, _, _, act) = depth_ladder_step(false, DMIN, W - 1, 1, 0, 3.0, 0, 0);
        assert!(!d && act == LadderAct::Hold, "warmup 前不许切");
        // 第 1 个低窗(AL 2.0 < 3.0)⇒ 只记数
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, W * 2, 0, 3.0, 0, 0);
        assert!(!d && lw == 1 && act == LadderAct::Hold, "一窗就切 = 太敏感");
        // 第 2 个低窗 ⇒ 切浅档,计数清零
        let (d, lw, fw, act) = depth_ladder_step(false, DMIN, W, W * 2, 0, 3.0, 1, 0);
        assert!(d && lw == 0 && fw == 0 && act == LadderAct::Moved);
    }

    /// 高收益窗**打断**降档计数(不许累积跨窗口的偶发低点)。
    #[test]
    fn healthy_window_resets_down_counter() {
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, W * 5, 0, 3.0, 1, 0);
        assert!(!d && lw == 0 && act == LadderAct::Hold);
    }

    /// 升档:浅档**饱和**(≥50% 轮吃满 + AL ≥ dmin+0.5)连 2 窗才回深档。
    #[test]
    fn ladder_ups_after_two_saturated_windows() {
        // 饱和:每轮 m+1 ≥ dmin+1 ⇒ tokens = W*(DMIN+1),且 full/rounds ≥ 0.5
        let (tk, fu) = (W * (DMIN as u32 + 1), W / 2);
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, tk, fu, 3.0, 0, 0);
        assert!(d && fw == 1 && act == LadderAct::Hold, "一窗不升");
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, tk, fu, 3.0, 0, 1);
        assert!(
            !d && fw == 0 && act == LadderAct::Moved,
            "两饱和窗 ⇒ 升高档"
        );
    }

    /// 不饱和(吃满占比 < 50%)⇒ 不升,计数清零。
    #[test]
    fn unsaturated_shallow_stays_down() {
        let (d, _, fw, act) =
            depth_ladder_step(true, DMIN, W, W * (DMIN as u32 + 1), W / 3, 3.0, 0, 1);
        assert!(d && fw == 0 && act == LadderAct::Hold);
        // AL 不够(dmin+0.5)也不升
        let (d, _, fw, _) = depth_ladder_step(true, DMIN, W, W * 2, W, 3.0, 0, 1);
        assert!(d && fw == 0);
    }

    /// 滞回:降档后的窗口不会立刻又降(只可能在饱和时升),不会抖动。
    #[test]
    fn no_flip_flop_on_marginal_windows() {
        let tk = W * 3; // AL 3.0 = 恰好压在线上
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, tk, 0, 3.0, 1, 0);
        assert!(!d && lw == 0 && act == LadderAct::Hold, "压线窗不算低收益");
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, tk, 0, 3.0, 0, 1);
        assert!(d && fw == 0 && act == LadderAct::Hold, "不饱和不升");
    }
}

#[cfg(test)]
mod live_depth_tests {
    use super::live_depth_for_budget;

    #[test]
    fn cap_reserves_bonus_slot() {
        assert_eq!(live_depth_for_budget(15, 0), 0);
        assert_eq!(live_depth_for_budget(15, 1), 0);
        assert_eq!(live_depth_for_budget(15, 2), 1);
        assert_eq!(live_depth_for_budget(15, 8), 7);
        assert_eq!(live_depth_for_budget(15, 16), 15);
        assert_eq!(live_depth_for_budget(7, 100), 7);
    }
}

/// **[标定] 草稿 q 的 dump**（`[probes] q_dump = "<path>"`；空 = 关）。
///
/// 每轮一行 JSONL：`raw`（第 e 步实际使用的 16 个分数，已乘 α）/ `cand`（全局 id）
/// / `p`（目标 verify 各行的 top-32 候选及其概率）。离线据此拟合 (α, ε)：
///
///   q_α ∝ softmax(α·raw / T)   →   P_accept(e) = Σ_d min(q_α(d), p(d))
///
/// 这是"q 的尾巴到底落在 p 的支撑上还是落在 p=0 的地方"的唯一事实源；
/// 生产档不写（空路径 = 零开销）。
fn dump_q_calibration(
    path: &str,
    pos: usize,
    depth: usize,
    m: usize,
    q: Option<&super::proposal_q::DraftQ>,
    p_rows: &[Vec<(u32, f32)>],
) -> Result<()> {
    use std::io::Write;
    if path.is_empty() || depth == 0 {
        return Ok(());
    }
    let Some(q) = q else { return Ok(()) };
    let raw = q.raw_rows();
    let cand = q.cands();
    if raw.len() < depth * super::proposal_q::CAND || cand.len() < depth * super::proposal_q::CAND {
        return Err(ModelError::Msg(format!(
            "q_dump: raw/cand 槽长不符 raw={} cand={} depth={depth}",
            raw.len(),
            cand.len()
        )));
    }
    let k = super::proposal_q::CAND;
    let mut s = String::with_capacity(2048 + depth * (k * 12 + p_rows.len() * 320));
    s.push_str(&format!(
        "{{\"pos\":{pos},\"depth\":{depth},\"m\":{m},\"k\":{k}"
    ));
    s.push_str(",\"raw\":[");
    for e in 0..depth {
        if e > 0 {
            s.push(',');
        }
        s.push('[');
        for (i, v) in raw[e * k..(e + 1) * k].iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{v:.5}"));
        }
        s.push(']');
    }
    s.push_str("],\"cand\":[");
    for e in 0..depth {
        if e > 0 {
            s.push(',');
        }
        s.push('[');
        for (i, v) in cand[e * k..(e + 1) * k].iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("{v}"));
        }
        s.push(']');
    }
    s.push_str("],\"p\":[");
    for (r, row) in p_rows.iter().enumerate() {
        if r > 0 {
            s.push(',');
        }
        s.push('[');
        for (i, (tok, p)) in row.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("[{tok},{p:.6}]"));
        }
        s.push(']');
    }
    s.push_str("]}\n");
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| ModelError::Msg(format!("q_dump: 打开 {path} 失败: {e}")))?;
    f.write_all(s.as_bytes())
        .map_err(|e| ModelError::Msg(format!("q_dump: 写 {path} 失败: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod batch_cand_tests {
    use super::*;

    /// **候选行块切片**：`[值块 total·K ‖ 索引块 total·K]` → 本 turn 的
    /// `[值块 rows·K ‖ 索引块 rows·K]`。回归 2026-11-27 的 M2 采样 P0：
    /// 按行主序连续搬运会跨块（第二路 AL 1.00）。
    #[test]
    fn cand_row_block_keeps_values_and_ids_together() {
        const K: usize = 32;
        let (rows_per, width) = (8usize, 2usize);
        let total = rows_per * width;
        // 值块：行 r 的 K 个值 = r*1000 + k；索引块 = r*100 + k。
        let mut all = Vec::with_capacity(2 * total * K);
        for r in 0..total {
            for k in 0..K {
                all.push((r * 1000 + k) as f32);
            }
        }
        for r in 0..total {
            for k in 0..K {
                all.push((r * 100 + k) as f32);
            }
        }
        for ti in 0..width {
            let got = cand_row_block(&all, ti, rows_per, total).expect("切片");
            assert_eq!(got.len(), 2 * rows_per * K);
            for r in 0..rows_per {
                let gr = ti * rows_per + r;
                for k in 0..K {
                    assert_eq!(got[r * K + k], (gr * 1000 + k) as f32, "值块 ti={ti} r={r}");
                    assert_eq!(
                        got[rows_per * K + r * K + k],
                        (gr * 100 + k) as f32,
                        "索引块 ti={ti} r={r}"
                    );
                }
            }
        }
        // 越界 = 响亮拒（不静默截断）
        assert!(cand_row_block(&all, 2, rows_per, total).is_err());
        assert!(cand_row_block(&all[..10], 0, rows_per, total).is_err());
    }
}
