//! spec 轮机器(execute_spec_round)+ 块表写 + GDN 快照
use super::*;

mod batch;
mod round;
mod snap;
mod verify;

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
pub(crate) struct VerifyViewTables {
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
    batch_w.is_none_or(|w| w <= 1)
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
/// - **升**:浅档**回本**(窗口 AL ≥ `depth_min + 0.5`，即平均每轮至少接受
///   `depth_min - 0.5` 枚)连续 [`LADDER_UP_WINDOWS`] 个窗 ⇒ 回深档。
///   ⚠️ 旧条件还叠了“吃满占比 ≥ 50%”（copy 检测），**2026-12-14
///   实测删掉**：浅档 `depth_min=2` 要“连续两枚都对”占一半轮次，prose 上只有
///   14~18%（trace 实测）⇒ 升档门**不可达**，一次降档就成永久降档（单向棘轮）。
///   饱和轮计数仍由调用方算、仍上进踪/日志，只不再当门。
/// - **滞回**:两方向各自计数,切换即清零;观察窗由调用方给(≥
///   [`SPEC_ADAPTIVE_WARMUP_ROUNDS`] 轮)。
///
/// 返回 `(新 down 态, 新 low_windows, 新 full_windows, 动作)`。
// 结构性豁免：参数就是 depth_ladder_step 的调用面，拆结构体会在热路径多一层装箱。
#[allow(clippy::too_many_arguments)]
pub(crate) fn depth_ladder_step(
    down: bool,
    depth_min: usize,
    rounds: u32,
    tokens: u32,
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
        // 浅档回本 ⇒ 升（判据只看 AL：吃满占比当门会变成不可达）
        let sat = al >= depth_min as f32 + 0.5;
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
/// 升档需要连续几个回本窗(缺省 2;升档更保守 —— 误升只在下一窗降回来)
const LADDER_UP_WINDOWS: u8 = 2;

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

/// **草稿对齐探针**（accept 之后、emit 之前）：drafts vs 目标验证行逐位对照。
///
/// 附近命中(`drafts[i]==ids[i±1]`) = 位移对齐 bug；全散 = 分布质量。
/// 只在 `[probes] dflash_probe` / `draft_trace` 开时出声（诊断面，生产零开销）。
pub(crate) fn log_draft_alignment(
    probes: crate::running::StepProbes,
    drafts: &[u32],
    ids: &[u32],
    depth: usize,
    pos: usize,
) {
    if !(probes.dflash_probe || probes.draft_trace) {
        return;
    }
    let hits = draft_alignment_hits(drafts, ids, depth);
    owl_shared::log_debug!(
        "spec-probe",
        "pos={pos} ids={:?} {}",
        &ids[..depth.min(ids.len())],
        hits.join(" ")
    );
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
                    // [0] = q|k|v 打包行（行跨距 = 2K+V；`conv_replay3` 按 xs/xo_* 直读）
                    0 => vec![m1, 2 * key_dim + value_dim],
                    1 | 2 => vec![m1, d.nk, d.hk],
                    3 => vec![m1, d.nv, d.hv],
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
        let gdns: Vec<owl_models::layers::qwen35::gdn::GdnBuffers> = self
            .pool
            .gdn_caches()
            .into_iter()
            .map(|l| owl_models::layers::qwen35::gdn::GdnBuffers {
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
        let roots = self.boot.model.fold_tree(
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
pub(crate) fn draft_alignment_hits(drafts: &[u32], ids: &[u32], depth: usize) -> Vec<String> {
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
        let (d, _, _, act) = depth_ladder_step(false, DMIN, W - 1, 1, 3.0, 0, 0);
        assert!(!d && act == LadderAct::Hold, "warmup 前不许切");
        // 第 1 个低窗(AL 2.0 < 3.0)⇒ 只记数
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, W * 2, 3.0, 0, 0);
        assert!(!d && lw == 1 && act == LadderAct::Hold, "一窗就切 = 太敏感");
        // 第 2 个低窗 ⇒ 切浅档,计数清零
        let (d, lw, fw, act) = depth_ladder_step(false, DMIN, W, W * 2, 3.0, 1, 0);
        assert!(d && lw == 0 && fw == 0 && act == LadderAct::Moved);
    }

    /// 高收益窗**打断**降档计数(不许累积跨窗口的偶发低点)。
    #[test]
    fn healthy_window_resets_down_counter() {
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, W * 5, 3.0, 1, 0);
        assert!(!d && lw == 0 && act == LadderAct::Hold);
    }

    /// 升档:浅档**回本**(AL ≥ dmin+0.5)连 2 窗才回深档。
    ///
    /// ⚠️ 2026-12-14 删掉了旧条件里的“吃满占比 ≥ 50%”（copy 检测）：trace 实测
    /// prose 上浅档吃满只有 14~18% ⇒ 升档门不可达，一次降档就成永久降档。
    #[test]
    fn ladder_ups_after_two_profitable_windows() {
        let tk = W * (DMIN as u32 + 1); // 每轮吃满 ⇒ AL = dmin+1 ≥ dmin+0.5
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, tk, 3.0, 0, 0);
        assert!(d && fw == 1 && act == LadderAct::Hold, "一窗不升");
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, tk, 3.0, 0, 1);
        assert!(!d && fw == 0 && act == LadderAct::Moved, "两回本窗 ⇒ 升高档");
    }

    /// **DFlash2 的档位线（2026-12-14 实测）**。
    ///
    /// 这个用例钉的是**机制**：低 AL 降、浅档饱和升；真机已验通（4080 上
    /// `spec.ladder.down` 一次、之后稳定在 d2，无形状错/无报错）。
    /// 但实测结论是 **DFlash2 不该开阶梯**：verify 成本分档（3 行 10.48 ≈ 4 行 10.55），
    /// 第 4 行只 0.07 ms 却换回 AL +0.2（54tok）/+0.7（4.4k）⇒ 降到 d2 纯亏。
    /// 所以生产配置 `adaptive_depth = false`，阶梯留给行成本阶梯真实的族（MTP 0.94 ms/步）。
    #[test]
    fn dflash_block_family_pins_line_at_2_05() {
        const DFLASH_DMIN: usize = 2;
        // ① 健康档（AL 2.26 > 2.05）**不许**被降到 d2 —— 默认 3.0 会误降
        //    （真实代价：11.47/2.01 = 5.71 vs 12.16/2.17 = 5.60 ms/token）。
        let (d, lw, _, act) = depth_ladder_step(false, DFLASH_DMIN, W, W * 2 + 3, 2.05, 1, 0);
        assert!(
            !d && lw == 0 && act == LadderAct::Hold,
            "AL 2.26 的健康档不许降"
        );
        // ② 难语料（AL 1.98）连两窗 ⇒ 降 d2（这时 d2 与 d3 盈亏齐平）
        let (d, _, _, act) = depth_ladder_step(false, DFLASH_DMIN, W, W * 2, 2.05, 1, 0);
        assert!(d && act == LadderAct::Moved, "AL 1.98 连两窗要降");
        // ③ copy/接管段：d2 的 AL 回到 dmin+0.5 以上 ⇒ 升回 d3
        let tk = W * (DFLASH_DMIN as u32 + 1);
        let (d, _, fw, act) = depth_ladder_step(true, DFLASH_DMIN, W, tk, 2.05, 0, 1);
        assert!(!d && fw == 0 && act == LadderAct::Moved, "回本两窗要升高档");
    }

    /// AL 不够（< dmin+0.5）⇒ 停在浅档，计数清零（棘轮仍可脱，只是不够本就不升）。
    #[test]
    fn shallow_stays_down_when_not_profitable() {
        // 每个浅档轮只 2 tok（AL 2 < dmin+0.5 = 3.5）
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W, W * 2, 3.0, 0, 1);
        assert!(d && fw == 0 && act == LadderAct::Hold);
    }

    /// 滞回:降档后的窗口不会立刻又降(只可能在回本时升),不会抖动。
    #[test]
    fn no_flip_flop_on_marginal_windows() {
        let tk = W * 3; // AL 3.0 = 恰好压在降档线上
        let (d, lw, _, act) = depth_ladder_step(false, DMIN, W, tk, 3.0, 1, 0);
        assert!(!d && lw == 0 && act == LadderAct::Hold, "压线窗不算低收益");
        // AL 3.5 = 恰好压在回本线（dmin+0.5）上 ⇒ 算回本；仍要连 2 窗
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W * 2, W * 7, 3.0, 0, 0);
        assert!(d && fw == 1 && act == LadderAct::Hold, "一窗不升");
        let (d, _, fw, act) = depth_ladder_step(true, DMIN, W * 2, W * 7, 3.0, 0, 1);
        assert!(!d && fw == 0 && act == LadderAct::Moved, "两回本窗 ⇒ 升高档");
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
