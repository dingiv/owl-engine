//! **B 轴 KVMem 选择层:覆盖率探针**(Q-2;B-1 打分器的前置实证件)。
//!
//! 设计出处 = `docs/arch/kvmem-选择层-设计与施工.md` §8.6(施工单)/ §8.8(Q-1
//! 类型面)/ §8.4(约定门),论文 = KVMem(arXiv:2609.04852)。
//!
//! # 它回答什么问题
//!
//! **「索引打分能否复现真实注意力」** —— 唯一的实证判据(§8.6 门):
//!
//! ```text
//! 真实面:post-RoPE Q × 池内 post-RoPE K → 逐 (层,查询头) softmax → 逐块质量
//! 索引面:去 RoPE 的 q̃ × Mean-K k̄ → score_blocks(Eq.10)→ 逐块分
//! 曲线  :top-k 块的质量占比(k = 1,2,4,8,…)vs 论文 top-8≈66.5% / top-16≈77%
//! ```
//!
//! 曲线落在论文量级 ⇒ B-1 打分器可开工;掉到 `k/块数`(随机水平)⇒ 先查
//! §8.2 的配对约定与 §8.3 的布局单源(两条曲线**同时**是该约定的实证:
//! 约定错 ⇒ 打分退化为噪声)。
//!
//! # 三段式(每段独立可回滚)
//!
//! 1. **Q 槽接入 + 单遍归约**(`eval_root_and_q`):探针档把 `ForwardCtx::q_sink`
//!    接到层侧(Q-1 已落),与主根**同一遍** `eval_ops_multi_scoped_env` 归约
//!    —— 前向带 GDN 状态副作用,**绝不双执行**(与 `pf_bisect` 同律)。
//! 2. **Q 回读**(`coverage_take_q`):探针档在**块边界 chunk**结束处把 Q 面
//!    dtoh 成 host f32(`[层][t·hq·hd]`),设备块当场 free。
//! 3. **分析**(`coverage_analyze`):在**块边界事件之后**(索引/快照已落)读
//!    池内 K(会话真页链)+ 索引账 ⇒ 出曲线。分析必须晚于边界事件,否则
//!    刚完成的块还没进索引(打分缺一块 = 覆盖率虚低)。
//!
//! # 纪律
//!
//! - **探针关(生产缺省)= 零改动**:`q_sink = None`,`eval_root_and_q` 走原
//!   `eval_ops_scoped_env` 逐字不变;
//! - 全部回读都是**只读**;唯一的写者仍是模型前向本身(一遍);
//! - 逆 RoPE 只有一份实现(`owl_store::derope_halves_inplace`,与
//!   `MeanKCollector::push_post_rope_halves` 同源)。

use super::*;
use owl_models::ops::PlanNode;
use owl_shared::config::PrefillViewMode;
use std::cell::RefCell;

mod analyze;
mod residency;
mod select;

/// Q 输出槽(探针档;索引 = **全注意力层序号** `fi_kvi`,与池 `kvs` 同序)。
pub(crate) type QSink = RefCell<Vec<Option<TensorOps>>>;

/// **位置方案**(B-2 决策;见设计卷 §7 待拍 1):`A` = 原位置稀疏(零 re-RoPE),
/// `B` = 紧凑窗口 + 有界 delta re-RoPE(需 B-3 的核)。先走 A ⇒ 拿到 dense 对照
/// 数字后再决定要不要为 B 付一枚新核。
pub(crate) const POS_SCHEME: &str = "A(原位置稀疏)";

// **query 窗宽**(本 chunk 末 W 行一起当 query;论文的 step 级 query 面对应到
// 我们的 chunk 边界 = 末 W 行)。
// **2026-10-23 定谳:8 太小**(原 `W_QUERY_TOKENS = 8`,已并入调用方参数)。10k needle + 结尾
// `"Reply with only the code, no explanation. Code:"` 时,末 8 行只剩
// `"only the code, no explanation. Code:"` —— `"secret"` 被挤出窗,选择层
// 直接答 `No`(召回失败)。上游 KVMem 的 query 是 last-user span,最多 512,
// 缺省回退 64(`--kvmem-query-last 64`);取 64 把完整问句纳回窗。

/// 待分析面(Q 已回读成 host f32;等块边界事件补齐索引账)。
#[derive(Debug)]
pub(crate) struct CoveragePending {
    /// 本 chunk 的绝对起点。
    pub(crate) base: usize,
    /// 本 chunk 的行数。
    pub(crate) t: usize,
    /// 池几何(回读时定格;分析期交叉校验,防档位漂移)
    pub(crate) hq: usize,
    pub(crate) hkv: usize,
    pub(crate) hd: usize,
    pub(crate) layers: usize,
    /// **本面存的行数**(= `W_QUERY_TOKENS.min(t)`)。
    ///
    /// 为什么不是整个 chunk:2026-10-19 相位账实测 —— 原实现把**整个 chunk**
    /// 的 Q(0.8B/chunk1024 = 6 层 × 4MB = 25MB)全量 D2H + 逐元素解码,
    /// 而分析面**只用末 8 行** ⇒ 查询面相位 **302ms/边界(占 B 轴 112%)** ——
    /// 128× 白烧。改为只回读末 W 行(仍一条批命令)⇒ 字节数与解码量同降。
    pub(crate) w: usize,
    /// **廉价边界**(不打分):不采 Q/不做 query 面;只更新视图/驻留账。
    pub(crate) cheap: bool,
    /// post-RoPE Q:`[层][w × hq × hd]`(层序 = 全注意力层出现序)。
    pub(crate) q: Vec<Vec<f32>>,
}

/// 一次覆盖率观测的 host 结果(供测试/调试断言)。
///
/// 诊断面(#5;#5):部分字段只被探针测试读 ⇒ lib 单独编译时为"无读者",
/// 保留完整读数面(不因告警删观测项)。
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub(crate) struct CoverageReport {
    /// 观测时的总 token 数(= 块边界位置,页对齐)。
    pub(crate) ctx_tokens: usize,
    /// 候选块数(= `ctx_tokens / page`)。
    pub(crate) blocks: usize,
    /// 打分时索引**实际在场**的候选块数(< 块数 = 索引缺口,曲线虚低)
    pub(crate) indexed: usize,
    /// query token 的绝对位置(= `ctx_tokens − 1`)。
    pub(crate) query_pos: usize,
    pub(crate) layers: usize,
    pub(crate) hq: usize,
    pub(crate) hkv: usize,
    pub(crate) hd: usize,
    /// `(k, 覆盖率)` 曲线(覆盖率 = 按索引分排序前 k 块的真实注意力质量之和)。
    pub(crate) curve: Vec<(usize, f64)>,
    /// **上界曲线**(按**真实质量**排序 —— 任何选择器的天花板;实测数据平坦度
    /// 的直接读数:上界也低 ⇒ 是数据平,不是选择器差)。
    pub(crate) oracle: Vec<(usize, f64)>,
    /// 索引 top-8 ∩ 真实质量 top-8 的重合数(0..=8;排序质量的直接读数)。
    pub(crate) overlap8: usize,
    /// 随机基线 `k / 块数`(约定错 ⇒ 曲线贴这条线)。
    pub(crate) uniform: f64,
    /// 逐块真实注意力质量(Σ=1;同序 = 逻辑块序)。
    pub(crate) mass: Vec<f32>,
    /// 逐块索引打分(同序;快路口径 = `ScoreMode::LogitMean`)。
    pub(crate) scores: Vec<f32>,
    /// **B-1 选择器读数**(预算 = `OWL_SELECT_BLOCKS`,缺省 64;sink=2 / recent=4)
    pub(crate) recall: RecallReport,
}

impl CoverageReport {
    /// 指定 k 的覆盖率(None = 该 k 不在曲线里)。
    #[allow(dead_code)] // 诊断读数面:探针测试用
    pub(crate) fn at(&self, k: usize) -> Option<f64> {
        self.curve.iter().find(|(kk, _)| *kk == k).map(|(_, c)| *c)
    }

    /// 人类可读一行(日志/断言失败信息用)。
    pub(crate) fn line(&self) -> String {
        let pts: Vec<String> = self
            .curve
            .iter()
            .map(|(k, c)| format!("top{k}={:.1}%", c * 100.0))
            .collect();
        let orc: Vec<String> = self
            .oracle
            .iter()
            .map(|(k, c)| format!("top{k}={:.1}%", c * 100.0))
            .collect();
        let rec = &self.recall;
        format!(
            "覆盖率探针:ctx={} tok / {} 块(索引在场 {})/ {} 层 × {} 头 × hd{} / query@{} —— {} | 上界 {} | top8 重合 {}/8 (随机基线 {:.1}%)\n\
             ‖ 选择器(B-1):预算 {}(sink {}+recent {}) ⇒ 选 {} · 掉 {} · 保底占位 {} | 覆盖 {:.1}%(同预算上界 {:.1}% / 论文口径 {:.1}%) | 打分 {:.1}ms + 选择 {:.1}ms\n\
             ‖ 视图(B-2):{} 页 / {} tok(**物化比 {:.1}%**)· 位置方案 {}\n\
             ‖ 方案对照(与 dense 的注意力输出):A cos={:.4} relL2={:.3} · B cos={:.4} relL2={:.3} · 集中度 dense/A/B = {:.3}/{:.3}/{:.3}",
            self.ctx_tokens,
            self.blocks,
            self.indexed,
            self.layers,
            self.hq,
            self.hd,
            self.query_pos,
            pts.join(" "),
            orc.join(" "),
            self.overlap8,
            self.uniform * 100.0,
            rec.budget,
            rec.sink,
            rec.recent,
            rec.selected,
            rec.dropped,
            rec.reserved,
            rec.coverage * 100.0,
            rec.oracle_coverage * 100.0,
            rec.paper_coverage * 100.0,
            rec.score_ms,
            rec.select_ms,
            rec.view_pages,
            rec.view_tokens,
            rec.materialize_ratio * 100.0,
            rec.pos_scheme,
            rec.scheme.cos_a,
            rec.scheme.rel_a,
            rec.scheme.cos_b,
            rec.scheme.rel_b,
            rec.scheme.topw_dense,
            rec.scheme.topw_a,
            rec.scheme.topw_b
        )
    }
}

/// **方案对照读数**(A = 原位置稀疏 / B = 紧凑 + re-RoPE;均与 dense 比)。
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SchemeStats {
    /// 与 dense 输出的余弦相似度(对 (层,头) 取均)
    pub(crate) cos_a: f64,
    pub(crate) cos_b: f64,
    /// 相对 L2 误差 `|out−dense| / |dense|`(对 (层,头) 取均)
    pub(crate) rel_a: f64,
    pub(crate) rel_b: f64,
    /// 三种方案下注意力“集中度”(softmax 最大权重,均值) —— 解释差异用
    pub(crate) topw_dense: f64,
    pub(crate) topw_a: f64,
    pub(crate) topw_b: f64,
}

/// **三方案注意力输出对照**(纯 host;单 query)。
///
/// - `dense` = 全 ctx token(原位置);
/// - `A` = **选中块**的 token(原 RoPE,即池内原样);
/// - `B` = 同一批 token 的 K **重旋到紧凑位置**(`0..W-1`),query 也重旋到 `W`
///   —— 即“选中块当成连续历史”。
///
/// re-RoPE 走**同一份原语**(`owl_store::derope_pair`;正向旋转 = 传 `-sin`),
/// 相对角用 rope 表在 `|Δ|` 处取样(`θ(a)−θ(b) = θ(a−b)`)⇒ 无第二套约定。
pub(crate) fn scheme_compare(
    q_post: &[Vec<f32>],
    k_post: &[Vec<f32>],
    v_post: &[Vec<f32>],
    picked_tok: &[usize],
    ctx_tokens: usize,
    geom: (usize, usize, usize, usize),
    rope: &owl_models::layers::rope::Rope,
) -> SchemeStats {
    let (layers, hq, hkv, hd) = geom;
    let half = rope.rotary_dim() / 2;
    let scale = 1.0 / (hd as f32).sqrt();
    let per_kv = (hq / hkv.max(1)).max(1);
    let (mut ca, mut cb, mut ra, mut rb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut td, mut ta, mut tb) = (0.0f64, 0.0f64, 0.0f64);
    let mut n = 0usize;
    let mut idx_dense: Vec<usize> = (0..ctx_tokens).collect();
    idx_dense.truncate(ctx_tokens);
    let w = picked_tok.len();
    if w == 0 || layers == 0 {
        return SchemeStats::default();
    }
    // B 的 K/query 重旋(逐 token × 头 × dim;相对角 = θ(|Δ|),Δ = new − old ≤ 0)
    let rotate_into =
        |dst: &mut [f32], src: &[f32], delta: i64, rope: &owl_models::layers::rope::Rope| {
            dst.copy_from_slice(src);
            if delta == 0 {
                return;
            }
            let a = delta.unsigned_abs() as usize;
            let Some((c, s)) = rope.cos_sin_at(a) else {
                return;
            };
            // Δ<0 ⇒ 正向旋转量 sin δ = −sin|Δ| ⇒ 传 s_eff = −sin δ = +sin|Δ|
            let sgn = if delta < 0 { 1.0f32 } else { -1.0f32 };
            for i in 0..half {
                let (x, y) = (dst[i], dst[i + half]);
                let (nx, ny) = owl_store::derope_pair(x, y, c[i], s[i] * sgn);
                dst[i] = nx;
                dst[i + half] = ny;
            }
        };
    let mut qbuf = vec![0.0f32; hd];
    let mut kbuf = vec![0.0f32; hd];
    for l in 0..layers {
        for h in 0..hq {
            let g = (h / per_kv).min(hkv.saturating_sub(1));
            let qo = h * hd;
            let dot = |k_row: &[f32], q: &[f32]| -> f32 {
                let mut d = 0.0f32;
                for (x, y) in k_row.iter().zip(q) {
                    d += x * y;
                }
                d * scale
            };
            // ── dense ──
            let mut lg: Vec<f32> = Vec::with_capacity(ctx_tokens);
            for &t in &idx_dense {
                let ko = (t * hkv + g) * hd;
                lg.push(dot(&k_post[l][ko..ko + hd], &q_post[l][qo..qo + hd]));
            }
            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if !mx.is_finite() {
                continue;
            }
            let mut sw = 0.0f32;
            for x in lg.iter_mut() {
                *x = (*x - mx).exp();
                sw += *x;
            }
            let mut out_d = vec![0.0f32; hd];
            let mut topw = 0.0f32;
            for (i, ww) in lg.iter().enumerate() {
                let p = ww / sw;
                topw = topw.max(p);
                let vo = (idx_dense[i] * hkv + g) * hd;
                for d in 0..hd {
                    out_d[d] += p * v_post[l][vo + d];
                }
            }
            // ── A:视图原位置 ──
            let mut la: Vec<f32> = Vec::with_capacity(w);
            for &t in picked_tok {
                let ko = (t * hkv + g) * hd;
                la.push(dot(&k_post[l][ko..ko + hd], &q_post[l][qo..qo + hd]));
            }
            let mxa = la.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut swa = 0.0f32;
            for x in la.iter_mut() {
                *x = (*x - mxa).exp();
                swa += *x;
            }
            let mut out_a = vec![0.0f32; hd];
            let mut topa = 0.0f32;
            for (i, ww) in la.iter().enumerate() {
                let p = ww / swa;
                topa = topa.max(p);
                let vo = (picked_tok[i] * hkv + g) * hd;
                for d in 0..hd {
                    out_a[d] += p * v_post[l][vo + d];
                }
            }
            // ── B:紧凑位置 + re-RoPE(K 与 query 都搬到紧凑帧)──
            let q_compact = w as i64; // query 落在紧凑历史尾部
            rotate_into(
                &mut qbuf,
                &q_post[l][qo..qo + hd],
                q_compact - (ctx_tokens as i64 - 1),
                rope,
            );
            let mut lb: Vec<f32> = Vec::with_capacity(w);
            for (i, &t) in picked_tok.iter().enumerate() {
                let ko = (t * hkv + g) * hd;
                rotate_into(
                    &mut kbuf,
                    &k_post[l][ko..ko + hd],
                    i as i64 - t as i64,
                    rope,
                );
                lb.push(dot(&kbuf, &qbuf));
            }
            let mxb = lb.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut swb = 0.0f32;
            for x in lb.iter_mut() {
                *x = (*x - mxb).exp();
                swb += *x;
            }
            let mut out_b = vec![0.0f32; hd];
            let mut topb = 0.0f32;
            for (i, ww) in lb.iter().enumerate() {
                let p = ww / swb;
                topb = topb.max(p);
                let vo = (picked_tok[i] * hkv + g) * hd;
                for d in 0..hd {
                    out_b[d] += p * v_post[l][vo + d];
                }
            }
            // ── 统计 ──
            let (mut dd, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
            let (mut na, mut nb) = (0.0f64, 0.0f64);
            for d in 0..hd {
                let (x, a, b) = (out_d[d] as f64, out_a[d] as f64, out_b[d] as f64);
                dd += x * x;
                da += a * a;
                db += b * b;
                na += x * a;
                nb += x * b;
            }
            let (nd, na2, nb2) = (dd.sqrt(), da.sqrt(), db.sqrt());
            if nd <= 1e-12 {
                continue;
            }
            ca += if na2 > 1e-12 { na / (nd * na2) } else { 0.0 };
            cb += if nb2 > 1e-12 { nb / (nd * nb2) } else { 0.0 };
            let ea: f64 = (0..hd)
                .map(|d| (out_a[d] as f64 - out_d[d] as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let eb: f64 = (0..hd)
                .map(|d| (out_b[d] as f64 - out_d[d] as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            ra += ea / nd;
            rb += eb / nd;
            td += topw as f64;
            ta += topa as f64;
            tb += topb as f64;
            n += 1;
        }
    }
    if n == 0 {
        return SchemeStats::default();
    }
    let k = n as f64;
    SchemeStats {
        cos_a: ca / k,
        cos_b: cb / k,
        rel_a: ra / k,
        rel_b: rb / k,
        topw_dense: td / k,
        topw_a: ta / k,
        topw_b: tb / k,
    }
}

/// 按值降序取前 k 的下标(稳定 ⇒ 同分值保序;与 `coverage_curve` 同律)。
pub(crate) fn top_k_idx(vals: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|a, b| {
        vals[*b]
            .partial_cmp(&vals[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    idx.truncate(k.min(vals.len()));
    idx
}

/// **真实逐块注意力质量**(论文口径,纯 host):
/// 逐 (层, 查询头) 对 `[0, visible)` 的**已可见**历史 token 做因果 softmax,
/// 按 32-token 块求和;再对 (层,头) 取均值(与 `score_blocks` 的 `mean_{l,h}` 同律
/// —— 两条曲线必须同口径才可比)。
///
/// `q_post[层]` = **单条** query 的 post-RoPE Q(`[hq × hd]`);
/// `k_post[层]` = 池内 post-RoPE K(`[tokens × hkv × hd]`);
/// `visible` = 该 query 的因果前缀长(= pos+1;query = 末 token 时 = 全 ctx);
/// `page` = 块 = 物理页 token 数。
pub(crate) fn true_block_mass(
    q_post: &[Vec<f32>],
    k_post: &[Vec<f32>],
    geom: (usize, usize, usize, usize),
    page: usize,
    visible: usize,
) -> Vec<f32> {
    let (layers, hq, hkv, hd) = geom;
    let tokens = k_post.first().map(|k| k.len() / (hkv * hd)).unwrap_or(0);
    let n_blocks = tokens.checked_div(page).unwrap_or(0);
    let vis = visible.min(tokens);
    if layers == 0 || hq == 0 || n_blocks == 0 || vir_empty(q_post.len(), layers, vis) {
        return vec![0.0; n_blocks];
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let per_kv = hq / hkv.max(1); // 核内同律:kv_head = q_head / (hq/hkv)
    let mut acc = vec![0.0f32; n_blocks];
    let mut heads = 0usize;
    let mut scratch = vec![f32::NEG_INFINITY; vis];
    for l in 0..layers {
        let ql = &q_post[l];
        let kl = &k_post[l];
        for h in 0..hq {
            let g = (h / per_kv.max(1)).min(hkv.saturating_sub(1));
            let qo = h * hd;
            // ① logits(可见区 = [0, visible);未掩码区之下的才是因果)
            let mut max = f32::NEG_INFINITY;
            for (i, s) in scratch.iter_mut().enumerate().take(vis) {
                let ko = (i * hkv + g) * hd;
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += ql[qo + d] * kl[ko + d];
                }
                let v = dot * scale;
                *s = v;
                if v > max {
                    max = v;
                }
            }
            if !max.is_finite() {
                continue;
            }
            // ② softmax + ③ 逐块求和
            let mut sum = 0.0f32;
            for s in scratch.iter_mut().take(vis) {
                let w = (*s - max).exp();
                *s = w;
                sum += w;
            }
            if sum <= 0.0 {
                continue;
            }
            for (i, w) in scratch.iter().take(vis).enumerate() {
                acc[i / page] += w / sum;
            }
            heads += 1;
        }
    }
    if heads > 0 {
        let denom = heads as f32;
        for a in acc.iter_mut() {
            *a /= denom;
        }
    }
    acc
}

/// 空可见区的早退判据(单独拆出:主函数留一行)。
#[inline]
fn vir_empty(q_layers: usize, layers: usize, vis: usize) -> bool {
    vis == 0 || q_layers < layers
}

/// **B-1 选择结果的真实读数**(召回点的产物;与曲线同一次观测)。
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // 诊断读数面:探针测试用
pub(crate) struct RecallReport {
    /// 预算(块数)与保底位数(论文:sink + recent 恒保留)
    pub(crate) budget: usize,
    pub(crate) sink: usize,
    pub(crate) recent: usize,
    /// 实际选中 / 因预算挤掉 / 保底占位
    pub(crate) selected: usize,
    pub(crate) dropped: usize,
    pub(crate) reserved: usize,
    /// 选中集的**真实注意力质量覆盖**(与 `curve` 同口径)
    pub(crate) coverage: f64,
    /// 同预算下**上界**覆盖(按真实质量排序取前 `budget` 块)
    pub(crate) oracle_coverage: f64,
    /// 论文口径(softmax 均值)在**同一预算**下的覆盖(对照)
    pub(crate) paper_coverage: f64,
    /// 耗时(ms):打分 / 选择
    pub(crate) score_ms: f64,
    pub(crate) select_ms: f64,
    /// **视图面**(B-2):写入视图页表的页数 / 视图 token 数
    pub(crate) view_pages: usize,
    pub(crate) view_tokens: usize,
    /// **物化比**(G3②)= 视图 token / 全 ctx token(越小越省)
    pub(crate) materialize_ratio: f64,
    /// 位置方案(`A` = 原位置稀疏,零 re-RoPE;`B` = 紧凑 + re-RoPE,待 B-3)
    pub(crate) pos_scheme: &'static str,
    /// **方案 A/B 的注意力输出对照**(`OWL_SCHEME_PROBE=1` 才算;与 dense 比)
    pub(crate) scheme: SchemeStats,
}

/// **同预算上界覆盖**(按真实质量排序取前 k 块的和;纯 host)。
fn oracle_at_budget(mass: &[f32], budget: usize) -> f64 {
    let total: f64 = mass.iter().map(|m| *m as f64).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut v: Vec<f32> = mass.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let hit: f64 = v.iter().take(budget).map(|m| *m as f64).sum();
    hit / total
}

/// 选中集的质量占比(与 `oracle_at_budget` 同口径)。
fn coverage_of_set(mass: &[f32], picked: &[usize]) -> f64 {
    let total: f64 = mass.iter().map(|m| *m as f64).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let hit: f64 = picked
        .iter()
        .filter(|i| **i < mass.len())
        .map(|i| mass[*i] as f64)
        .sum();
    hit / total
}

/// GQA 映射(查询头 → KV 头;核内同律 `head / (hq/hkv)`,见
/// `cu/attn/pagedattention_f16.cu` 与 `cu/attn/naive_attn_nc.cu`)。
pub(crate) fn gqa_map(hq: usize, hkv: usize) -> Vec<u16> {
    let per = hq.checked_div(hkv).unwrap_or(0).max(1);
    (0..hq)
        .map(|h| (h / per).min(hkv.saturating_sub(1)) as u16)
        .collect()
}

/// f16/e4m3 字节 → f32(回读解码;f32 池直读)。
fn decode_row(dt: Dtype, buf: &[u8]) -> Vec<f32> {
    match dt {
        Dtype::F16 => buf
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        Dtype::F32 => buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => Vec::new(),
    }
}

/// **当前 pos 的选择层视图快照**(纯 host;decode/verify 共用)。
///
/// `pages` = 选中块(时间序) ++ 尾部页(`recall_pos/page ..= pos/page`);
/// `len` = 视图内 token 数;`recall_pos` = 尾部起点(块边界)。
#[derive(Clone, Debug)]
pub(crate) struct SelectViewAt {
    pub pages: Vec<u32>,
    pub len: usize,
}

/// **视图页链 + 视图长度**(纯 host;decode 与 verify 的唯一语义来源)。
///
/// `selected` = 选中块物理页(时间序);`selected_tokens` = 选中 token 数;
/// `chain` = 会话真页链;`recall_pos` = 召回点(块边界);`pos` = 目标位置。
///
/// 返回 `(选中页 ++ 尾部页(recall_pos/page ..= pos/page), len)`;`len` 是视图内
/// token 数。`pos < recall_pos` ⇒ `None`(视图不覆盖)。
///
/// 本函数**不校验占位符/容量**:decode 允许截尾兜底;verify 必须结构化拒发。
pub(crate) fn view_pages_at(
    selected: &[u32],
    selected_tokens: usize,
    chain: &[u32],
    recall_pos: usize,
    pos: usize,
    page: usize,
) -> Option<(Vec<u32>, usize)> {
    if pos < recall_pos {
        return None;
    }
    let page = page.max(1);
    let tail_lo = recall_pos / page;
    let tail_hi = pos / page;
    let mut pages = Vec::with_capacity(selected.len() + tail_hi.saturating_sub(tail_lo) + 1);
    pages.extend_from_slice(selected);
    for lb in tail_lo..=tail_hi {
        if let Some(p) = chain.get(lb) {
            pages.push(*p);
        }
    }
    let len = selected_tokens + (pos + 1).saturating_sub(recall_pos);
    Some((pages, len))
}

/// **verify 视图裁剪**(纯函数;`cap_tokens=0` = 不裁)。
///
/// 只保留页链的**尾部** `ceil(cap_tokens/page)` 页(选中块按时间序 + 尾部),
/// 让 verify 的 `depth+1` 行只扫最近 N token;decode 视图不走这里。
pub(crate) fn cap_view_pages(pages: &mut Vec<u32>, page: usize, cap_tokens: usize) -> usize {
    if cap_tokens == 0 || pages.is_empty() {
        return pages.len();
    }
    let cap_pages = cap_tokens.div_ceil(page.max(1)).max(1);
    if pages.len() > cap_pages {
        pages.drain(..pages.len() - cap_pages);
    }
    pages.len()
}

/// 调和(effort)细分相位计时出口(唯一;`reconcile_residency` 内共用)。
///
/// 语义:一次调和的**一条腿**花了多少 —— 用来把 1.4s 的尖峰拆成
/// plan / swap(D2H·H2D + host 拷贝) / commit / ensure_host 四类,
/// 否则只能凭猜。tag 前缀 `select.rec.` 与 `select.reconcile`(整段)可对账。
fn rec_phase(tag: &'static str, t0: std::time::Instant) {
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !(ms.is_finite() && ms >= 0.0) {
        return; // 计时脏值不污染分布
    }
    owl_shared::metrics::with_metrics_store(|s| {
        s.timer_record_tag(
            tag,
            std::time::Duration::from_secs_f64(ms / 1000.0),
            file!(),
            line!(),
        );
    });
}

/// 调和(volume)计数出口:块数/字节数(搬了多少,与耗时分家)。
fn rec_count(tag: &'static str, n: u64) {
    owl_shared::metrics::with_metrics_store(|s| s.counter_add(tag, n, file!(), line!()));
}

/// **prefill 时间窗视图（纯算术）**：`sink 页 ++ 最近 window 页`。
///
/// 只在 `base` 已被窗口覆盖时返回；`base < recent_start` 说明本 chunk
/// 起点早于窗口，调用方应退回 dense（本函数的调用点还会再按
/// `cached_start > 0` 门控，冷 prefill 永远不走这里）。
pub(crate) fn plan_prefill_window(
    chain: &[u32],
    page: usize,
    base: usize,
    t: usize,
    window_tokens: usize,
    sink_tokens: usize,
) -> Result<Option<(Vec<u32>, usize)>> {
    if window_tokens == 0 || t == 0 {
        return Ok(None);
    }
    let page = page.max(1);
    let end = base
        .checked_add(t)
        .ok_or_else(|| ModelError::EngineInvariant {
            what: format!("prefill 窗口:base={base} + t={t} 溢出"),
        })?;
    let last_page = end.saturating_sub(1) / page;
    if last_page >= chain.len() {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "prefill 窗口页链失守:需要页 {last_page}，链只有 {} 页 \
                 (base={base} t={t} page={page})",
                chain.len()
            ),
        });
    }
    let recent_start = end.saturating_sub(window_tokens) / page * page;
    if base < recent_start {
        return Ok(None);
    }
    let recent_page = recent_start / page;
    // sink 与 recent 重叠时自动收成 recent（窗口小于 sink 预算）。
    let sink_pages = sink_tokens.min(recent_start).div_ceil(page);
    let mut pages = Vec::with_capacity(sink_pages + last_page - recent_page + 1);
    pages.extend_from_slice(&chain[..sink_pages]);
    pages.extend_from_slice(&chain[recent_page..=last_page]);
    if let Some(i) = pages
        .iter()
        .position(|p| owl_store::is_host_placeholder(*p))
    {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "prefill 窗口页链第 {i} 项是宿主占位符；窗口档不得与 \
                 select_partial 混用（base={base} t={t}）"
            ),
        });
    }
    // `tokens` = 本 chunk 起点可见的 key 数；`build_view` 会把第 i 行
    // 扩成 `tokens + i + 1`，与页链长度（取整后）自洽。
    let tokens = sink_pages * page + (base - recent_start);
    Ok(Some((pages, tokens)))
}

// 选择预算(环境旋钮;缺省 64 块 + sink 2 / recent 4)。

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **主根 (+ Q 槽)单遍归约**(Q-2 第一段)。
    ///
    /// - `sink = None`(生产 / 探针关)⇒ 原 `eval_ops_scoped_env`,**逐字不变**;
    /// - `sink = Some` ⇒ `eval_ops_multi_scoped_env`(多根共享 memo):主根与
    ///   Q 节点一次归约,共享子树只算一遍 —— 前向有 GDN 状态副作用,
    ///   双执行 = 双推进(与 `pf_bisect` 同一条律)。
    ///
    /// 返回 `(主根块, 回收清单, Q 块表)`;`sink = None` 时 Q 块表 = `None`。
    pub(crate) async fn eval_root_and_q(
        &mut self,
        root: &TensorOps,
        sink: Option<&QSink>,
        slab: Option<owl_models::interpreters::HtodSlab>,
        pool: Option<&mut owl_models::interpreters::planner::BlockPool>,
    ) -> Result<(Bytes, Vec<u64>, Option<Vec<Bytes>>)> {
        let Some(sink) = sink else {
            let env = self.env();
            let face = self.graphs.session.face_mut();
            let (b, arena) = owl_models::interpreters::eval_ops_scoped_env_slab_pool(
                root.step(),
                face,
                env,
                self.boot.tp.as_ref(),
                slab,
                pool,
            )
            .await?;
            return Ok((b, arena, None));
        };
        let qs: Vec<TensorOps> = sink.borrow().iter().flatten().cloned().collect();
        if qs.is_empty() {
            return Err(ModelError::Msg(
                "覆盖率探针:Q 槽为空 —— 本 chunk 未经过任何全注意力层(或层侧未接线)".into(),
            ));
        }
        let mut roots: Vec<&TensorOps> = Vec::with_capacity(qs.len() + 1);
        roots.push(root);
        roots.extend(qs.iter());
        let outs = {
            let env = self.env();
            let face = self.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_multi_scoped_env_slab_pool(
                &roots,
                face,
                env,
                self.boot.tp.as_ref(),
                slab,
                pool,
            )
            .await?
        };
        let hfb = outs[0].clone();
        // ⚠️ 根块**不被** multi_scoped 回收 ⇒ 调用方负责 hfb / Q 块的生命周期
        Ok((hfb, Vec::new(), Some(outs[1..].to_vec())))
    }

    /// **廉价边界**的待分析面:不采 Q、不做 query 面,只让 `coverage_analyze`
    /// 走视图/驻留账的廉价路径(`recall_every > 1` 时 15/16 的边界走这里)。
    pub(crate) fn coverage_mark_cheap(
        &self,
        base: usize,
        t: usize,
        cov: &mut Option<crate::exec::coverage::CoveragePending>,
    ) -> Result<()> {
        let d = self.pool.geom.dims;
        *cov = Some(CoveragePending {
            base,
            t,
            hq: d.hq,
            hkv: d.hkv,
            hd: d.hd,
            layers: self.pool.kvs().len(),
            w: 0,
            cheap: true,
            q: Vec::new(),
        });
        Ok(())
    }

    /// **Q 回读**(Q-2 第二段):设备 Q 块 → host f32(`[层][t·hq·hd]`),块当场 free。
    ///
    /// 只接**块边界 chunk**(调用方判 `(base+t) % page == 0`):分析期索引账
    /// 才完整(§8.4)。
    pub(crate) async fn coverage_take_q(
        &mut self,
        q_blocks: Vec<Bytes>,
        base: usize,
        t: usize,
        // `w_tokens` = query 窗 token 数(调用方从 `knobs.select_query_tokens`
        // 传给;与 `coverage_analyze` 的 `w` **同一真源**,口径不一致会硬断)。
        w_tokens: usize,
        prof: &mut crate::select::BAxisProfile,
        cov: &mut Option<crate::exec::coverage::CoveragePending>,
    ) -> Result<()> {
        let d = self.pool.geom.dims;
        let (hq, hkv, hd) = (d.hq, d.hkv, d.hd);
        // **只留 query 窗**(末 W 行;从尾部按行偏移切)—— W 口径与
        // `coverage_analyze` 同源(`W_QUERY_TOKENS`),此处不得再写第二个数。
        // 窗宽由调用方注入(`knobs.select_query_tokens`)—— `RankDev` 拿不到 knobs,
        // 所以旋钮值**必须**从 `coverage_analyze` 那条链传进来(单源;`pid.w` 硬断兜底)。
        let w = w_tokens.max(1).min(t);
        let elem = d.dtype.size_bytes();
        let row_bytes = hq * hd * elem;
        let off = (t - w) * row_bytes;
        let len = w * row_bytes;
        let t_q = std::time::Instant::now();
        let mut q = Vec::with_capacity(q_blocks.len());
        {
            // **一条批命令**读完所有层的末 W 行(原实现逐层一次 `dtoh`
            // ⇒ 层数个往返;此处与 store 的 `dtoh_batch` 同律)
            for b in &q_blocks {
                if b.len < t * hq * hd {
                    return Err(ModelError::Msg(format!(
                        "覆盖率探针:Q 面元素数不符(块 {} < 应有 {})",
                        b.len,
                        t * hq * hd
                    )));
                }
            }
            let pieces: Vec<(&Bytes, usize, usize)> =
                q_blocks.iter().map(|b| (b, off, len)).collect();
            let face = self.graphs.session.face_mut();
            let t_io = std::time::Instant::now();
            let all = face.dtoh_batch(&pieces).await?;
            let io_ms = t_io.elapsed().as_secs_f64() * 1000.0;
            let t_dec = std::time::Instant::now();
            for chunk in all.chunks_exact(len) {
                let row = decode_row(d.dtype, chunk);
                if row.len() != w * hq * hd {
                    return Err(ModelError::Msg(format!(
                        "覆盖率探针:Q 面解码长不符 {} ≠ {}(dtype={:?})",
                        row.len(),
                        w * hq * hd,
                        d.dtype
                    )));
                }
                q.push(row);
            }
            let ids: Vec<u64> = q_blocks.iter().map(|b| b.id).collect();
            let t_free = std::time::Instant::now();
            face.free(&ids).await?;
            prof.q_free_ms += t_free.elapsed().as_secs_f64() * 1000.0;
            prof.q_toh_ms += io_ms;
            prof.q_dec_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
        }
        *cov = Some(CoveragePending {
            base,
            t,
            hq,
            hkv,
            hd,
            layers: q.len(),
            w,
            cheap: false,
            q,
        });
        // 计时归入“查询面”(Q 回读 + 解码;逆 RoPE 在 `coverage_analyze`)
        prof.q_face_ms += t_q.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

#[cfg(test)]
mod view_tests {
    use super::{plan_prefill_window, view_pages_at};

    #[test]
    fn prefill_window_keeps_sink_and_recent() {
        let chain: Vec<u32> = (0..11).collect();
        // end=352，窗口 128 ⇒ recent_start=224（页 7）；sink=64 ⇒ 页 0..2
        let (pages, tokens) = plan_prefill_window(&chain, 32, 320, 32, 128, 64)
            .expect("window plan")
            .expect("window covered");
        assert_eq!(pages, vec![0, 1, 7, 8, 9, 10]);
        assert_eq!(tokens, 64 + (320 - 224));
    }

    #[test]
    fn prefill_window_falls_back_when_chunk_starts_before_window() {
        let chain: Vec<u32> = (0..11).collect();
        // chunk 长 160 > 窗口 32 ⇒ 起点 32 早于 recent_start=160
        assert_eq!(
            plan_prefill_window(&chain, 32, 32, 160, 32, 0).expect("plan"),
            None
        );
    }

    #[test]
    fn prefill_window_rejects_host_hole() {
        let mut chain: Vec<u32> = (0..11).collect();
        chain[8] = owl_store::HOST_PLACEHOLDER;
        assert!(plan_prefill_window(&chain, 32, 320, 32, 128, 64).is_err());
    }

    #[test]
    fn view_pages_at_selected_plus_tail() {
        let chain = vec![10, 11, 12, 13, 14];
        let selected = vec![1, 2];
        // recall=96（页 3 起），pos=100：尾页只有 12；len = 64 + 5
        assert_eq!(
            view_pages_at(&selected, 64, &chain, 96, 100, 32),
            Some((vec![1, 2, 13], 69))
        );
        // 同一页内到 pos=127：len = 64 + 32
        assert_eq!(
            view_pages_at(&selected, 64, &chain, 96, 127, 32),
            Some((vec![1, 2, 13], 96))
        );
        // 跨页到 pos=128：尾部追加 13，len = 64 + 33
        assert_eq!(
            view_pages_at(&selected, 64, &chain, 96, 128, 32),
            Some((vec![1, 2, 13, 14], 97))
        );
        // 召回点之前：视图不覆盖
        assert_eq!(view_pages_at(&selected, 64, &chain, 96, 95, 32), None);
    }

    #[test]
    fn cap_view_pages_keeps_recent_tail() {
        let mut pages = vec![1, 2, 3, 4, 5];
        assert_eq!(super::cap_view_pages(&mut pages, 32, 64), 2);
        assert_eq!(pages, vec![4, 5], "只留尾部 2 页");
        let mut keep = vec![1, 2, 3];
        assert_eq!(super::cap_view_pages(&mut keep, 32, 0), 3, "0 = 不裁");
        assert_eq!(keep, vec![1, 2, 3]);
        let mut one = vec![7, 8, 9];
        assert_eq!(super::cap_view_pages(&mut one, 32, 1), 1, "cap<页宽 = 1 页");
        assert_eq!(one, vec![9]);
    }

    #[test]
    fn view_pages_at_page_zero_is_treated_as_one() {
        // page=0 时按 1 处理（与调用方 max(1) 同律），不 panic。
        let chain = vec![7, 8];
        assert_eq!(
            view_pages_at(&[], 0, &chain, 0, 1, 0),
            Some((vec![7, 8], 2))
        );
    }
}
