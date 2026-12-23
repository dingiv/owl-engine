//! 采样器(S3-b v1;host 侧)。
//!
//! **为什么存在**:greedy 解码在 instruct 模型上塌进复读吸引子
//! (2026-10-01 实测:27B「长城是长城长城…」96 tok 全程;0.8B 同病),
//! checkpoint 自带 generation_config 即 `do_sample=true, temp=1.0,
//! top_k=20, top_p=0.95` —— 采样是官方推荐的默认姿势,不是可选项。
//!
//! **v1 形态 = host 采样**:decode 图每步已可回读 logits
//! (`read_output_f32("logits")`,OWL_HOST_ARGMAX 先例),host 侧做
//! temperature → top-k → top-p → 多项式采样。代价 = 每步 ~1MB logits
//! dtoh + host softmax(debug 档不可见;release ~10% 步时)。device
//! 采样核(每步零 D2H 律)留 E4 靶面,本模块 API 面按可搬迁设计。
//!
//! **控制面(显式依赖,2026-10-10)**:参数经 [`SamplerCfg`] 随
//! EngineKnobs 传入(入口/测试构造;`OWL_SAMPLER=greedy` 关采样、
//! `OWL_TEMP`/`OWL_TOPK`/`OWL_TOPP` 映射在 `EngineKnobs::from_env`
//! 唯一登记)—— 引擎热路径零 env 读取(原"每步 from_env"已废除)。
//!
//! **RNG 契约**:xorshift64*,seed 由调用方从 (turn id, step) 派生 ——
//! 同 turn 重放确定性(测试可复现),跨 turn 不同。


mod accept;
mod candidates;

pub(crate) use accept::*;
pub(crate) use candidates::*;

/// **设备端重复惩罚窗口**(2026-10-26):固定 256 = 图输入槽 `rep_hist` 的长度。
///
/// 为什么要固定:图槽形状是捕获期契约,长度不能随请求/上下文变 —— 变长就
/// 要新建图桶(本刀明确禁止)。语义 = 最近 256 个**已提交** token(去重排序)。
#[cfg(test)]
pub const REP_HISTORY_WINDOW: usize = 256;

/// 空槽/尾部填充值。真实词表 id < 2²⁴(见 argmax 契约),不会碰撞。
#[cfg(test)]
pub const REP_HISTORY_SENTINEL: u32 = u32::MAX;

/// 构建设备端惩罚集:最近 [`REP_HISTORY_WINDOW`] 个已提交 token,
/// **去重后升序**,尾部用 [`REP_HISTORY_SENTINEL`] 填满。
///
/// 输入拆成 prompt/generated 两段只是为了避免调用点各拼一份 Vec;语义上就是
/// `prompt_ids ++ generated` 的尾部窗口。草稿 token 不进入 v1 的历史(它们是
/// speculative,尚未提交;见交接文档 §3.1)。
#[cfg(test)]
#[must_use]
pub fn penalty_history(prompt_ids: &[u32], generated: &[u32]) -> Vec<u32> {
    let total = prompt_ids.len().saturating_add(generated.len());
    let start = total.saturating_sub(REP_HISTORY_WINDOW);
    let mut hist: Vec<u32> = Vec::with_capacity(REP_HISTORY_WINDOW);
    if start < prompt_ids.len() {
        hist.extend_from_slice(&prompt_ids[start..]);
        hist.extend_from_slice(generated);
    } else {
        hist.extend_from_slice(&generated[start - prompt_ids.len()..]);
    }
    hist.sort_unstable();
    hist.dedup();
    debug_assert!(hist.len() <= REP_HISTORY_WINDOW);
    hist.resize(REP_HISTORY_WINDOW, REP_HISTORY_SENTINEL);
    hist
}

/// **设备端全局惩罚的宿主账本缓存**（2026-12-18，turn 生命周期）。
///
/// 存储形式直接是**图输入槽的 f32 位型载体**（U32 槽按位型承载；与旧
/// `rep_hist` 同约定），从而每轮零转换直接 `write_block`：
/// - `rep_bits`   : prompt ∪ output 的 presence 位图（ceil(vocab/32) u32）
/// - `out_bits`   : output 的 presence 位图（presence-only 快路）
/// - `out_counts` : output 逐 token 计数（frequency != 0 才建；精确 u32）
///
/// 增量更新：prompt 只扫一次；`out` 追加新 token 时只补增量（`out.len()`
/// 增长由 `sample_and_emit` 完成）。语义与 [`apply_vllm_penalties`] 一致。
#[derive(Default)]
pub(crate) struct PenaltyCache {
    vocab: usize,
    prompt_len: usize,
    rep_prompt_built: usize,
    rep_out_built: usize,
    out_bits_built: usize,
    out_counts_built: usize,
    rep_bits: Vec<f32>,
    out_bits: Vec<f32>,
    out_counts: Vec<f32>,
}

/// 一到多槽的装填值（仅包含本步真正要写的槽；未写槽由内核标量关掉）。
pub(crate) struct PenaltySlotValues {
    pub scalars: Vec<f32>,
    pub rep_bits: Option<Vec<f32>>,
    pub out_bits: Option<Vec<f32>>,
    pub out_counts: Option<Vec<f32>>,
}

impl PenaltyCache {
    fn set_bit(table: &mut [f32], t: usize) {
        let idx = t >> 5;
        let bits = table[idx].to_bits() | (1u32 << (t & 31));
        table[idx] = f32::from_bits(bits);
    }

    /// 计算本步要装填的惩罚槽（未启用时只返回中性 scalar，不碰大表）。
    pub(crate) fn build_slots(
        &mut self,
        sampler_on: bool,
        cfg: &SamplerCfg,
        prompt_ids: &[u32],
        out: &[u32],
        vocab: usize,
    ) -> PenaltySlotValues {
        let active = sampler_on && cfg.has_penalties();
        if !active {
            return PenaltySlotValues {
                scalars: vec![1.0, 0.0, 0.0],
                rep_bits: None,
                out_bits: None,
                out_counts: None,
            };
        }
        if self.vocab != vocab || self.prompt_len != prompt_ids.len() {
            self.vocab = vocab;
            self.prompt_len = prompt_ids.len();
            let bits = vocab.div_ceil(32).max(1);
            self.rep_bits = vec![0.0; bits];
            self.out_bits = vec![0.0; bits];
            self.out_counts = vec![0.0; vocab.max(1)];
            self.rep_prompt_built = 0;
            self.rep_out_built = 0;
            self.out_bits_built = 0;
            self.out_counts_built = 0;
        }
        let rep = cfg.rep_penalty;
        let pres = cfg.presence_penalty;
        let freq = cfg.frequency_penalty;
        let need_rep = rep != 1.0;
        let need_freq = freq != 0.0;
        let need_out_bits = !need_freq && pres != 0.0;
        let bits = vocab.div_ceil(32).max(1);
        let mut out_rep = None;
        let mut out_bits = None;
        let mut out_counts = None;

        if need_rep {
            if self.rep_bits.len() != bits
                || out.len() < self.rep_out_built
                || prompt_ids.len() < self.rep_prompt_built
            {
                self.rep_bits = vec![0.0; bits];
                self.rep_prompt_built = 0;
                self.rep_out_built = 0;
            }
            for &t in &prompt_ids[self.rep_prompt_built..] {
                let t = t as usize;
                if t < vocab {
                    Self::set_bit(&mut self.rep_bits, t);
                }
            }
            self.rep_prompt_built = prompt_ids.len();
            for &t in &out[self.rep_out_built..] {
                let t = t as usize;
                if t < vocab {
                    Self::set_bit(&mut self.rep_bits, t);
                }
            }
            self.rep_out_built = out.len();
            out_rep = Some(self.rep_bits.clone());
        }
        if need_out_bits {
            if self.out_bits.len() != bits || out.len() < self.out_bits_built {
                self.out_bits = vec![0.0; bits];
                self.out_bits_built = 0;
            }
            for &t in &out[self.out_bits_built..] {
                let t = t as usize;
                if t < vocab {
                    Self::set_bit(&mut self.out_bits, t);
                }
            }
            self.out_bits_built = out.len();
            out_bits = Some(self.out_bits.clone());
        }
        if need_freq {
            if self.out_counts.len() != vocab.max(1) || out.len() < self.out_counts_built {
                self.out_counts = vec![0.0; vocab.max(1)];
                self.out_counts_built = 0;
            }
            for &t in &out[self.out_counts_built..] {
                let t = t as usize;
                if t < vocab {
                    let c = self.out_counts[t].to_bits().saturating_add(1);
                    self.out_counts[t] = f32::from_bits(c);
                }
            }
            self.out_counts_built = out.len();
            out_counts = Some(self.out_counts.clone());
        }
        PenaltySlotValues {
            scalars: vec![rep, pres, freq],
            rep_bits: out_rep,
            out_bits,
            out_counts,
        }
    }
}

/// 采样配置(generation_config 同款三维 + vLLM 同语义全局惩罚)
#[derive(Clone, Copy, Debug)]
pub struct SamplerCfg {
    pub temp: f32,
    pub topk: usize,
    pub topp: f32,
    /// **重复惩罚**（vLLM `repetition_penalty` 同语义）：对 prompt ∪ 已生成 output
    /// 出现过的每个不同 token 施加一次；正 logit 除、负 logit 乘；1.0 = 关。
    pub rep_penalty: f32,
    /// **频率惩罚**（vLLM `frequency_penalty` 同语义）：对已生成 output 每个 token
    /// 按出现次数扣分 `logits -= frequency_penalty * count`；0.0 = 关。
    pub frequency_penalty: f32,
    /// **存在惩罚**（vLLM `presence_penalty` 同语义）：已生成 output 中出现过的
    /// token 每个扣一次 `logits -= presence_penalty`；0.0 = 关（vLLM 缺省）。
    pub presence_penalty: f32,
}

impl Default for SamplerCfg {
    /// 缺省 = generation_config 同款三维 + 全部惩罚关闭
    fn default() -> Self {
        SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

impl SamplerCfg {
    /// **入口侧组装器**:自全量配置 sampling module 显式搬运
    /// (引擎内部经 EngineKnobs.sampler 携带,热路径零 env 读取)
    pub fn from_sampling(s: &owl_shared::config::SamplingCfg) -> Self {
        SamplerCfg {
            temp: s.temp,
            topk: s.topk,
            topp: s.topp,
            rep_penalty: s.rep_penalty,
            frequency_penalty: s.frequency_penalty,
            presence_penalty: s.presence_penalty,
        }
    }

    /// 是否有任何全局惩罚启用。
    ///
    /// 设备端 topk32 候选快路已实现 vLLM 同语义的全局惩罚（rep_bits /
    /// out_bits / out_counts + 行前 draft 前缀），在 top-k 选候选之前施加；
    /// 仅在无 cand 槽、top_k>32 或 W>1 合批等回退面才走整行 logits 的 host
    /// 采样路（同样按 vLLM 顺序先惩罚再 temperature/top-k/top-p）。
    pub fn has_penalties(&self) -> bool {
        self.rep_penalty != 1.0
            || self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
    }
}

/// 按 vLLM 惩罚管线（`penalties.py` / `apply_sampling_params`）在 **host 全词表
/// logits** 上施加惩罚；调用顺序必须在 temperature / min_p / top-k / top-p 之前。
///
/// 语义与 vLLM 对齐：
/// - `repetition_penalty`：prompt ∪ output（含本轮已接受的 speculative draft
///   前缀）中出现过的每个 token 罚一次；正除负乘；
/// - `frequency_penalty`：只统计已生成 output（含 draft 前缀）的出现次数；
/// - `presence_penalty`：已生成 output 中出现过即扣一次。
fn apply_vllm_penalties(
    logits: &mut [f32],
    cfg: &SamplerCfg,
    prompt_ids: &[u32],
    output_ids: &[u32],
    draft_prefix: &[u32],
) {
    let n = logits.len();
    if n == 0 {
        return;
    }
    if cfg.rep_penalty != 1.0 {
        let mut seen = std::collections::HashSet::<u32>::new();
        for &t in prompt_ids.iter().chain(output_ids).chain(draft_prefix) {
            let idx = t as usize;
            if idx < n && seen.insert(t) {
                let v = logits[idx];
                logits[idx] = if v > 0.0 {
                    v / cfg.rep_penalty
                } else {
                    v * cfg.rep_penalty
                };
            }
        }
    }
    if cfg.presence_penalty != 0.0 || cfg.frequency_penalty != 0.0 {
        let mut counts = std::collections::HashMap::<u32, u32>::new();
        for &t in output_ids.iter().chain(draft_prefix) {
            if (t as usize) < n {
                let e = counts.entry(t).or_insert(0);
                *e = e.saturating_add(1);
            }
        }
        for (t, c) in counts {
            let idx = t as usize;
            if idx < n {
                logits[idx] -=
                    cfg.presence_penalty + cfg.frequency_penalty * c as f32;
            }
        }
    }
}

/// xorshift64* 步进(返回 64 位;调用方持有 state)
fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545F4914F6CDD1D)
}

/// [0, 1) 均匀抽样(24 位尾数;f32 精度足够采样)
fn uniform(state: &mut u64) -> f32 {
    ((xorshift(state) >> 40) as f32) / (1u64 << 24) as f32
}

/// logits → 目标分布（**与 [`sample`] 同一套变换**：repeat-penalty →
/// temperature → top-k → softmax → top-p 重归一）。返回降序 `(token, prob)`。
///
/// 仅保留有正质量的截断集（top-k/top-p 之后 ≤ topk 项）；`temp <= 0` 返回
/// 单点 one-hot。投机拒绝采样需要这个稀疏表示：目标分布 p 的支撑最多
/// topk（缺省 20）项，残差 `max(p-q,0)` 也只在这个支撑上有值。
pub fn distribution(logits: &mut [f32], cfg: &SamplerCfg, history: &[u32]) -> Vec<(u32, f32)> {
    apply_vllm_penalties(logits, cfg, &[], history, &[]);
    distribution_core(logits, cfg)
}

/// 采样分布（**完整 vLLM 惩罚语义**）：prompt/output/draft_prefix 分开传入，
/// 先施加 repetition/frequency/presence 惩罚，再做 temperature → top-k →
/// softmax → top-p 重归一。
pub fn distribution_with_penalties(
    logits: &mut [f32],
    cfg: &SamplerCfg,
    prompt_ids: &[u32],
    output_ids: &[u32],
    draft_prefix: &[u32],
) -> Vec<(u32, f32)> {
    apply_vllm_penalties(logits, cfg, prompt_ids, output_ids, draft_prefix);
    distribution_core(logits, cfg)
}

fn distribution_core(logits: &mut [f32], cfg: &SamplerCfg) -> Vec<(u32, f32)> {
    let n = logits.len();
    debug_assert!(n > 0);
    if cfg.temp <= 0.0 {
        // greedy 臂(temp ≤ 0):纯 argmax(平局取小索引,与设备核同语义)
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return vec![(best as u32, 1.0)];
    }

    // ── top-k 选择(k=20 量级:有界 Vec + 线性 min 追踪;替换稀疏,
    //   均摊每元素 ~O(1);f32 非 Ord 故不走 BinaryHeap)──
    // OpenAI/vLLM/llama.cpp 同口径：`topk == 0` = 关闭 top-k（保留全表），
    // 不是 top-1（旧 `.max(1)` 会把 top_k=0 静默变成 greedy）。
    let k = if cfg.topk == 0 { n } else { cfg.topk.min(n).max(1) };
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut min_pos = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        let v = if v.is_finite() { v } else { f32::NEG_INFINITY };
        if cand.len() < k {
            cand.push((v, i as u32));
            if v < cand[min_pos].0 {
                min_pos = cand.len() - 1;
            }
        } else if v > cand[min_pos].0 {
            cand[min_pos] = (v, i as u32);
            min_pos = cand
                .iter()
                .enumerate()
                .min_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
                .unwrap()
                .0;
        }
    }

    // ── 规范化序(2026-10-26;分布式采样等价性的前提)──
    // 选出的 k 个候选按 **(值降, 索引升)** 重排后再做 softmax:
    // 拓扑选择只保证"集合"一致,而**槽位顺序**是扫描历史的产物(被替换的
    // 低值填充位会改变顺序)⇒ 求和顺序随实现漂移。规范化后,全表路径与
    // "两半 top-K 并集"路径的集合相同 ⇒ 采样**逐位相同**。
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // ── softmax(temperature;减 max 稳定化)──
    let mx = cand
        .iter()
        .map(|(v, _)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for (v, _) in cand.iter_mut() {
        *v = ((*v - mx) / cfg.temp).exp();
        sum += *v;
    }
    for (v, _) in cand.iter_mut() {
        *v /= sum;
    }

    // ── top-p 截断:降序累积,含跨过 topp 的那个 token(vLLM/HF 同语义)──
    // 尾部 token 置零后，**保留集按比例重归一**（不是把尾部质量均匀摊回）。
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut cum = 0f32;
    let mut cut = cand.len();
    for (i, (p, _)) in cand.iter().enumerate() {
        cum += p;
        if cum >= cfg.topp {
            cut = i + 1;
            break;
        }
    }
    let keep_mass: f32 = cand[..cut].iter().map(|(p, _)| *p).sum();
    let keep = &mut cand[..cut];
    if keep_mass.is_finite() && keep_mass > 0.0 {
        for (p, _) in keep.iter_mut() {
            *p /= keep_mass;
        }
    } else if let Some((p, _)) = keep.first_mut() {
        *p = 1.0;
    }
    keep.iter().map(|(p, t)| (*t, *p)).collect()
}

/// **候选集采样**(分布式采样,2026-10-26):TP 词表切下两半表各出 top-K,
/// host 合并后只在这 ≤2K 个候选上采样 —— 不再回读 4MB logits。
///
/// `union` = **(全局索引升序)** 的 `(logit, 全局 token id)`,由调用方排序。
/// 语义与 [`sample`] **逐位等价**:
/// - 全局 top-k ⊆ 两半 top-K 的并集 ⇒ 在并集上按同一"index 升序扫描 +
///   严格 `>` 替换"的算法选 k,其结果**集合与内部顺序**与全域扫描一致;
/// - 之后的 softmax/top-p/多项式抽样直接复用 [`distribution`]。
///
/// 前置门(调用方保证,不满足就走 logits 老路):`cfg.topk > 0`、
/// `cfg.topk <= K`、`union.len() >= cfg.topk`。
///
/// **重复惩罚已由设备端 top-32 核在选候选之前完成**(2026-10-26):这里
/// 传空 history 给 [`distribution`],不会二次惩罚;候选值就是最终比较值。
pub fn sample_from_candidates(union: &[(f32, u32)], cfg: &SamplerCfg, rng: &mut u64) -> u32 {
    debug_assert!(cfg.topk > 0 && union.len() >= cfg.topk);
    let mut vals: Vec<f32> = union.iter().map(|(v, _)| *v).collect();
    let keep = distribution(&mut vals, cfg, &[]);
    let u = uniform(rng);
    let mut acc = 0f32;
    for (pos, p) in keep.iter() {
        acc += *p;
        if u < acc {
            return union[*pos as usize].1;
        }
    }
    // 兜底取 **argmax**（2026-12-20）：原实现取末位 = 概率最小的候选，
    // fp 下 `Σp` 略小于 1 时会落成"抽一个零概率 token"（采样偏置）。
    keep.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(pos, _)| union[*pos as usize].1)
        .unwrap_or(0)
}

/// **已算好的稀疏分布 → 多项式抽样**(2026-10-31;与 [`sample`] 的 RNG 用法**逐字一致**
/// —— `distribution` 不消费 RNG,所以这里只做那一步采样)。
///
/// 用途:投机拒绝采样走**候选臂**时,bonus 需要从稀疏目标分布抽,而不能再
/// 回读整行 logits。
pub fn sample_sparse(p: &[(u32, f32)], rng: &mut u64) -> u32 {
    let u = uniform(rng);
    let mut acc = 0f32;
    for (tok, prob) in p {
        acc += *prob;
        if u < acc {
            return *tok;
        }
    }
    // 同上：兜底取 argmax（原 `p.last()` = 零质量 token）
    p.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(t, _)| *t)
        .unwrap_or(0)
}

/// **候选行 → 稀疏目标分布**(2026-10-31):`(值, 全局 id)` 列表走与整行
/// [`distribution`] **同一套变换**(temperature → top-k → softmax → top-p),
/// 但**不施加重复惩罚**(设备端 top-K 核已在选候选前施加过)。
///
/// 等价性根据:温度是单调变换 ⇒ 候选集上的 top-k 与全表 top-k 同集;
/// 只要 `cfg.topk <= 候选数`(调用方的 `use_cand` 门已保证 ≤32),归一化后的
/// 概率与整行路径**逐项相同**。
pub fn distribution_of_cands(cands: &[(f32, u32)], cfg: &SamplerCfg) -> Vec<(u32, f32)> {
    let mut vals: Vec<f32> = cands.iter().map(|(v, _)| *v).collect();
    distribution(&mut vals, cfg, &[])
        .into_iter()
        .map(|(pos, p)| (cands[pos as usize].1, p))
        .collect()
}

/// logits → 采样 token（[`distribution`] + 多项式抽样）。
/// repeat-penalty 会原地修改 `logits`（与旧行为一致）。
pub fn sample(logits: &mut [f32], cfg: &SamplerCfg, rng: &mut u64, history: &[u32]) -> u32 {
    sample_with_penalties(logits, cfg, rng, &[], history, &[])
}

/// **vLLM 同语义的整行采样**：prompt / output / 本轮 draft 前缀分别传入，
/// 先施加全局惩罚再采样。用于惩罚启用时回退的整行 logits 路。
pub fn sample_with_penalties(
    logits: &mut [f32],
    cfg: &SamplerCfg,
    rng: &mut u64,
    prompt_ids: &[u32],
    output_ids: &[u32],
    draft_prefix: &[u32],
) -> u32 {
    let keep = distribution_with_penalties(
        logits,
        cfg,
        prompt_ids,
        output_ids,
        draft_prefix,
    );
    let u = uniform(rng);
    let mut acc = 0f32;
    for (idx, p) in keep.iter() {
        acc += *p;
        if u < acc {
            return *idx;
        }
    }
    // 兜底取 argmax：sum 的 f32 舍入误差可能让 u ≥ acc，取末位会抽到
    // 概率最小的候选（与 `sample_sparse` / `sample_from_candidates` 同律）。
    keep.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(idx, _)| *idx)
        .unwrap_or(0)
}

/// 生成重复检测常量（与 Strata `reasoning_repeat_coverage` 同量级；
/// 这里是 token 域近似：8-token shingle 出现 ≥3 次覆盖最近 1024 token）。
pub(crate) const REPEAT_WINDOW_TOKENS: usize = 1024;
pub(crate) const REPEAT_SHINGLE_TOKENS: usize = 8;
pub(crate) const REPEAT_MIN_OCCURRENCES: usize = 3;
pub(crate) const REPEAT_COVERAGE_MIN: f32 = 0.25;
pub(crate) const REPEAT_CHECK_EVERY_TOKENS: usize = 256;

/// **生成重复覆盖率**（引擎侧 reasoning/正文循环检测的纯函数）。
///
/// 取最近 `window` 个已生成 token，把每个 `shingle` 长度的片段计数；
/// 出现次数 >= `min_count` 的片段所覆盖的 token 比例即覆盖率。
/// 正常文本/代码的 8-token 片段重复率极低；复读段落/循环代码会接近 1。
/// `tokens.len() < window` 或参数非法 ⇒ 0（不误报短输出）。
pub(crate) fn repeat_coverage(
    tokens: &[u32],
    window: usize,
    shingle: usize,
    min_count: usize,
) -> f32 {
    if window == 0 || shingle == 0 || shingle > window || min_count < 2 {
        return 0.0;
    }
    if tokens.len() < window {
        return 0.0;
    }
    let tail = &tokens[tokens.len() - window..];
    let n = window - shingle + 1;
    let mut counts: std::collections::HashMap<&[u32], usize> =
        std::collections::HashMap::new();
    for i in 0..n {
        *counts.entry(&tail[i..i + shingle]).or_insert(0) += 1;
    }
    let mut covered = vec![false; window];
    let mut any = false;
    for i in 0..n {
        if counts.get(&tail[i..i + shingle]).copied().unwrap_or(0) >= min_count {
            for c in &mut covered[i..i + shingle] {
                *c = true;
            }
            any = true;
        }
    }
    if !any {
        return 0.0;
    }
    covered.iter().filter(|&&c| c).count() as f32 / window as f32
}

#[cfg(test)]
mod candidate_tests {
    use super::*;

    /// 候选式采样必须与全表采样**逐 token 等价**(同 rng、同 cfg)。
    /// 覆盖:普通分布 / 大量平局 / topk=1 / topp=1.0。
    fn check(logits: &[f32], cfg: &SamplerCfg, k: usize, seeds: u64) {
        let n = logits.len();
        // 全表 top-32(值降,索引升)= 两半并集的上界
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
        let mut union: Vec<(f32, u32)> = order[..k.min(n)]
            .iter()
            .map(|&i| (logits[i], i as u32))
            .collect();
        union.sort_unstable_by_key(|&(_, i)| i);
        for sd in 0..seeds {
            let state = sd.wrapping_mul(0x9E3779B97F4A7C15) | 1;
            let (mut r1, mut r2) = (state, state);
            let mut full = logits.to_vec();
            let a = sample(&mut full, cfg, &mut r1, &[]);
            let b = sample_from_candidates(&union, cfg, &mut r2);
            assert_eq!(a, b, "seed={sd} cfg={cfg:?}");
            assert_eq!(r1, r2, "RNG 消耗必须一致");
        }
    }

    #[test]
    fn candidates_equal_full_table_random() {
        let n = 4096usize;
        let mut x = vec![0f32; n];
        let mut s = 123456789u64;
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0;
        }
        let cfg = SamplerCfg {
            temp: 0.9,
            topk: 20,
            topp: 0.92,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        check(&x, &cfg, 32, 500);
    }

    #[test]
    fn candidates_equal_full_table_heavy_ties() {
        // 大量同值:候选边界全是平局 —— 最考"取最小索引"语义
        let n = 512usize;
        let x: Vec<f32> = (0..n).map(|i| ((i % 7) as f32) * 0.5).collect();
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        check(&x, &cfg, 32, 500);
    }

    #[test]
    fn candidates_equal_full_table_k1_and_topp1() {
        let n = 1024usize;
        let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32) * 0.1).collect();
        check(
            &x,
            &SamplerCfg {
                temp: 1.3,
                topk: 1,
                topp: 0.95,
                rep_penalty: 1.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
            },
            32,
            200,
        );
        check(
            &x,
            &SamplerCfg {
                temp: 0.7,
                topk: 20,
                topp: 1.0,
                rep_penalty: 1.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
            },
            32,
            200,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_cache_builds_global_tables_incrementally() {
        let mut c = PenaltyCache::default();
        let prompt = [1u32, 2, 2, 5];
        let mut out = vec![3u32, 3, 7];
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.3,
            frequency_penalty: 0.8,
            presence_penalty: 0.5,
        };
        let v = c.build_slots(true, &cfg, &prompt, &out, 16);
        let rb = v.rep_bits.expect("rep bits");
        let oc = v.out_counts.expect("freq counts");
        for t in [1usize, 2, 3, 5, 7] {
            assert_ne!(rb[t / 32].to_bits() & (1 << (t % 32)), 0, "rep bit {t}");
        }
        assert_eq!(oc[3].to_bits(), 2);
        assert_eq!(oc[7].to_bits(), 1);
        assert_eq!(oc[0].to_bits(), 0);
        assert_eq!(v.out_bits.is_none(), true, "freq!=0 走 counts，不建 out_bits");
        // 增量追加 out:新 token 只补增量,旧计数保留。
        out.push(3);
        out.push(9);
        let cfg2 = SamplerCfg {
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 1.5,
            ..cfg
        };
        let v2 = c.build_slots(true, &cfg2, &prompt, &out, 16);
        assert!(v2.rep_bits.is_none() && v2.out_counts.is_none());
        let ob = v2.out_bits.expect("presence bits");
        for t in [3usize, 7, 9] {
            assert_ne!(ob[t / 32].to_bits() & (1 << (t % 32)), 0, "out bit {t}");
        }
        assert_eq!(ob[1 / 32].to_bits() & (1 << 1), 0, "prompt 不进 presence");
        // 关采样/全中性:只出中性 scalar。
        let v3 = c.build_slots(false, &cfg2, &prompt, &out, 16);
        assert_eq!(v3.scalars, vec![1.0, 0.0, 0.0]);
        assert!(v3.rep_bits.is_none() && v3.out_bits.is_none() && v3.out_counts.is_none());
    }

    /// 与 production `distribution` 同式的 host 惩罚(仅测试参考用)。
    fn apply_rep(logits: &mut [f32], rep: f32, history: &[u32]) {
        if rep <= 1.0 || history.is_empty() {
            return;
        }
        let mut uniq = history.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        for &t in &uniq {
            let t = t as usize;
            if t < logits.len() {
                let v = logits[t];
                logits[t] = if v > 0.0 { v / rep } else { v * rep };
            }
        }
    }

    #[test]
    fn penalty_history_is_recent_dedup_sorted_with_sentinel() {
        assert_eq!(
            penalty_history(&[], &[]),
            vec![REP_HISTORY_SENTINEL; REP_HISTORY_WINDOW]
        );

        let h = penalty_history(&[9, 3, 9, 7], &[3, 5]);
        // 最近窗口 = prompt ++ generated,去重升序,尾部哨兵
        assert_eq!(&h[..4], &[3, 5, 7, 9]);
        assert!(h[4..].iter().all(|&x| x == REP_HISTORY_SENTINEL));

        // 超过窗口:只保留最近 256 个,再做去重排序
        let prompt: Vec<u32> = (0..300).collect();
        let gen: Vec<u32> = (300..400).collect();
        let h = penalty_history(&prompt, &gen);
        assert_eq!(h.len(), REP_HISTORY_WINDOW);
        assert_eq!(h[0], 144, "窗口应从 400-256=144 开始");
        assert_eq!(h[REP_HISTORY_WINDOW - 1], 399);
        assert!(h.windows(2).all(|w| w[0] < w[1]), "必须严格升序");

        // 窗口内重复 token 只留一份;空位仍是哨兵
        let h = penalty_history(&[5, 5, 5], &[5, 6, 6]);
        assert_eq!(h[0], 5);
        assert_eq!(h[1], 6);
        assert!(h[2..].iter().all(|&x| x == REP_HISTORY_SENTINEL));
    }

    /// 候选路径的重复惩罚语义:设备端先惩罚再 top-32,host 只在候选上
    /// 做 temperature/top-k/top-p ⇒ 必须与全表 `sample` 逐 token 等价。
    #[test]
    fn candidates_equal_full_table_with_device_prepenalty() {
        let n = 4096usize;
        let mut x = vec![0f32; n];
        let mut s = 0x1234_5678u64;
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0;
        }
        // 让历史命中若干真实高概率 token,并带重复项
        let history: Vec<u32> = (20..70).chain(20..40).collect();
        let cfg = SamplerCfg {
            temp: 0.8,
            topk: 20,
            topp: 0.92,
            rep_penalty: 1.3,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };

        let mut penalized = x.clone();
        apply_rep(&mut penalized, cfg.rep_penalty, &history);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            penalized[b]
                .partial_cmp(&penalized[a])
                .unwrap()
                .then(a.cmp(&b))
        });
        let mut union: Vec<(f32, u32)> = order[..32]
            .iter()
            .map(|&i| (penalized[i], i as u32))
            .collect();
        union.sort_unstable_by_key(|&(_, i)| i);

        for seed in 0..300u64 {
            let state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
            let (mut r1, mut r2) = (state, state);
            let mut full = x.clone();
            let a = sample(&mut full, &cfg, &mut r1, &history);
            let b = sample_from_candidates(&union, &cfg, &mut r2);
            assert_eq!(a, b, "候选路径与全表路径不等价 seed={seed}");
            assert_eq!(r1, r2, "RNG 消耗必须一致 seed={seed}");
        }
    }

    #[test]
    fn greedy_arm_and_temp_zero() {
        let mut logits = vec![-1.0, 3.0, 2.0, 0.5];
        let g = SamplerCfg {
            temp: 0.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        assert_eq!(sample(&mut logits, &g, &mut 1, &[]), 1, "temp=0 → argmax");
    }

    #[test]
    fn dominant_token_wins_but_not_always() {
        // 双峰分布(top-p 保留两个 token):高频非独占 —— 与 greedy 本质区别
        let mut logits = vec![-10f32; 1000];
        logits[7] = 1.0; // P≈0.55
        logits[100] = 0.8; // P≈0.45(其余 exp(-10)≈0)
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let mut rng = 42u64;
        let (h7, h100) = (0..400).fold((0, 0), |(a, b), _| {
            match sample(&mut logits, &cfg, &mut rng, &[]) {
                7 => (a + 1, b),
                100 => (a, b + 1),
                _ => (a, b),
            }
        });
        assert!(h7 > 120 && h7 < 280, "主导 token 高频非必然:h7={h7}/400");
        assert!(h100 > 80, "次峰应实际参与采样:h100={h100}/400");
    }

    #[test]
    fn deterministic_same_seed() {
        let mut logits: Vec<f32> = (0..5000).map(|i| ((i * 37) % 97) as f32 / 10.0).collect();
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let (mut a, mut b) = (12345u64, 12345u64);
        let seq_a: Vec<u32> = (0..50)
            .map(|_| sample(&mut logits, &cfg, &mut a, &[]))
            .collect();
        let seq_b: Vec<u32> = (0..50)
            .map(|_| sample(&mut logits, &cfg, &mut b, &[]))
            .collect();
        assert_eq!(seq_a, seq_b, "同 seed 必同序列(测试可复现契约)");
    }

    #[test]
    fn nan_poison_ignored() {
        let mut logits = vec![-1f32; 100];
        logits[3] = f32::NAN;
        logits[50] = 2.0; // 真 max
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let mut rng = 7u64;
        for _ in 0..100 {
            let t = sample(&mut logits, &cfg, &mut rng, &[]);
            assert_ne!(t, 3, "NaN 位不得进分布");
        }
    }

    #[test]
    fn rep_penalty_breaks_attractor() {
        // 复读吸引子(真实 gap 形态:top 与次峰差 1.5 logit):惩罚后让位
        let mut logits = vec![-3f32; 500];
        logits[5] = 8.0;
        logits[10] = 6.5; // P(5) ≈ 0.82,top-p 后必高概率中
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.3,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let mut rng = 11u64;
        let no_pen = (0..200)
            .map(|_| sample(&mut logits.clone(), &cfg, &mut rng, &[]))
            .filter(|&t| t == 5)
            .count();
        let mut rng = 11u64;
        let with_pen = (0..200)
            .map(|_| sample(&mut logits.clone(), &cfg, &mut rng, &[5]))
            .filter(|&t| t == 5)
            .count();
        assert!(no_pen > 140, "无惩罚应高频: {no_pen}/200");
        assert!(with_pen < 120, "惩罚后应实质让位: {with_pen}/200");
    }

    /// **去重律**:同一 token 出现 k 次只罚一次(回归门;原实现 = 1.15^k 累积)
    #[test]
    fn rep_penalty_once_per_distinct_token() {
        let cfg = SamplerCfg {
            temp: 0.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.5,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let base = || {
            let mut v = vec![-3f32; 64];
            v[5] = 8.0;
            v[6] = 7.0;
            v
        };
        let once = {
            let mut l = base();
            sample(&mut l, &cfg, &mut 7, &[5]);
            l
        };
        let five = {
            let mut l = base();
            sample(&mut l, &cfg, &mut 7, &[5, 5, 5, 5, 5]);
            l
        };
        assert_eq!(once[5], five[5], "重复出现不得叠加惩罚(1.5^k 雷已焊死)");
        assert!(once[5] < base()[5], "至少罚一次");
        // 两个不同 token 各罚一次:8/1.5=5.333 vs 7/1.5=4.667
        let two = {
            let mut l = base();
            sample(&mut l, &cfg, &mut 7, &[5, 6]);
            l
        };
        assert!(
            (two[5] - 5.3333).abs() < 1e-3 && (two[6] - 4.6667).abs() < 1e-3,
            "{:?} {:?}",
            two[5],
            two[6]
        );
        // 1.0 = 关
        let off = SamplerCfg {
            rep_penalty: 1.0,
            ..cfg
        };
        let mut l = base();
        sample(&mut l, &off, &mut 7, &[5, 5, 5]);
        assert_eq!(l[5], 8.0, "rep_penalty=1.0 不得改动 logits");
    }

    /// vLLM 全局惩罚语义：
    /// - repetition 作用于 prompt ∪ output（每个不同 token 一次，正除负乘）；
    /// - frequency 只按 output 出现次数线性扣分；
    /// - presence 对 output 出现的 token 各扣一次；
    /// - 全部在 temperature/top-k/top-p 之前生效。
    #[test]
    fn vllm_penalties_match_semantics() {
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 4,
            topp: 1.0,
            rep_penalty: 1.2,
            frequency_penalty: 0.5,
            presence_penalty: 1.5,
        };
        // token 0 在 prompt 中，token 1 在 output 出现两次，token 2 只出现一次
        let prompt = [0u32, 3];
        let output = [1u32, 1, 2];
        let draft = [1u32];
        let mut logits = vec![10f32, 8.0, 6.0, 4.0];
        apply_vllm_penalties(&mut logits, &cfg, &prompt, &output, &draft);
        // token 0: only rep: 10 / 1.2
        assert!((logits[0] - 10.0 / 1.2).abs() < 1e-5);
        // token 1: rep(8/1.2) then -presence 1.5 -frequency 0.5*3
        let t1 = 8.0 / 1.2 - 1.5 - 0.5 * 3.0;
        assert!((logits[1] - t1).abs() < 1e-5, "{} vs {t1}", logits[1]);
        // token 2: 6/1.2 -1.5 -0.5
        let t2 = 6.0 / 1.2 - 1.5 - 0.5;
        assert!((logits[2] - t2).abs() < 1e-5);
        // token 3: only prompt rep: 4/1.2
        assert!((logits[3] - 4.0 / 1.2).abs() < 1e-5);
        // frequency/presence 不碰 prompt-only token 0（除 rep 外）
        let cfg2 = SamplerCfg {
            rep_penalty: 1.0,
            frequency_penalty: 0.5,
            presence_penalty: 1.5,
            ..cfg
        };
        let mut l2 = vec![10f32, 8.0, 6.0, 4.0];
        apply_vllm_penalties(&mut l2, &cfg2, &prompt, &output, &draft);
        assert_eq!(l2[0], 10.0, "prompt-only token 不受 frequency/presence 影响");
        assert_eq!(l2[3], 4.0);
        assert!((l2[1] - (8.0 - 1.5 - 1.5)).abs() < 1e-5);
    }

    /// top-p 截断后保留集按比例重归一（vLLM/HF 同语义），不是均匀摊尾。
    #[test]
    fn topp_renormalizes_kept_mass_proportionally() {
        // softmax([2,1,0]) = [0.6652, 0.2447, 0.0900]；topp=0.9 的 cut=2
        // ⇒ 保留项按 1/(0.6652+0.2447) 重归一，尾部 0 质量不得摊回。
        let mut logits = vec![2.0f32, 1.0, 0.0];
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 3,
            topp: 0.9,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let dist = distribution(&mut logits, &cfg, &[]);
        assert_eq!(dist.len(), 2, "尾部应被 top-p 截掉");
        let p0 = 1.0 / (1.0 + (-1.0f32).exp());
        let p1 = p0 * (-1.0f32).exp();
        let z = p0 + p1;
        assert_eq!(dist[0].0, 0);
        assert_eq!(dist[1].0, 1);
        assert!((dist[0].1 - p0 / z).abs() < 1e-5, "保留项比例必须保持");
        assert!((dist[1].1 - p1 / z).abs() < 1e-5);
        let total: f32 = dist.iter().map(|(_, p)| *p).sum();
        assert!((total - 1.0).abs() < 1e-6, "重归一后质量和应为 1");
    }

    /// top-p 截断后采样集中于头部(尖峰分布 + 大词表)。
    #[test]
    fn topp_mass_concentrates_head() {
        // 尖峰分布 + 大词表:top-p 截断后采样几乎全落头部
        let mut logits = vec![-20f32; 10000];
        for (i, v) in logits.iter_mut().enumerate().take(5) {
            *v = 3.0 - i as f32 * 0.5;
        }
        let cfg = SamplerCfg {
            temp: 1.0,
            topk: 20,
            topp: 0.95,
            rep_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        };
        let mut rng = 99u64;
        let head_hits = (0..300)
            .filter(|_| {
                let t = sample(&mut logits, &cfg, &mut rng, &[]);
                t < 5
            })
            .count();
        assert!(head_hits >= 295, "top-p 后应集中头部:hits={head_hits}/300");
    }
}


#[cfg(test)]
mod repeat_coverage_tests {
    use super::repeat_coverage;

    #[test]
    fn repeated_passage_is_covered_normal_is_not() {
        let pat: Vec<u32> = (0..16).collect();
        let looped: Vec<u32> = pat.iter().copied().cycle().take(1024).collect();
        assert!(repeat_coverage(&looped, 1024, 8, 3) > 0.9);
        let normal: Vec<u32> = (0..1024).collect();
        assert_eq!(repeat_coverage(&normal, 1024, 8, 3), 0.0);
        assert_eq!(repeat_coverage(&[1, 2, 3], 1024, 8, 3), 0.0);
    }

    #[test]
    fn topk_zero_means_no_topk_not_top1() {
        let mut logits = vec![2.0f32, 1.0, 0.5, 0.1];
        let cfg = crate::sampling::SamplerCfg {
            temp: 1.0,
            topk: 0,
            topp: 1.0,
            ..Default::default()
        };
        let d = crate::sampling::distribution(&mut logits, &cfg, &[]);
        assert!(d.len() > 1, "top_k=0 必须关闭 top-k（不能退化成 top-1）: {d:?}");
    }
}
