//! Qwen4 QSA CPU 参考（indexer 压缩 + top-k group 选择 + sparse GQA attention）。
//!
//! 本文件是 **纯 f32 host 语义**：不建 TensorOps、不碰 GPU/loader/模板。
//! 对齐的权威实现：
//! - HF `Qwen4MoeTextQSAIndexer` / `Qwen4MoeTextAttention`
//!   （`modeling_qwen4_moe.py`，2026-12-03）；
//! - vLLM `vllm/models/qwen4_exp/nvidia/indexer_qsa.py` + `ops/qsa_indexer.py`
//!   （外部存档）。
//!
//! # 语义（Qwen4-35B-A3B）
//!
//! ```text
//! indexer Q      = 4 heads × 128
//! indexer KV     = 1 head  × 128
//! compress ratio = 4 token / group
//! budget         = 2048 token = 512 groups
//! tail           = 最多 3 token
//! 输出宽度       = budget + compress - 1 = 2051（不足补 -1）
//! ```
//!
//! 每层 QSA 的 indexer 选择：
//!
//! 1. **压缩 K**：把完整的 4-token group 的 raw K 做 mean；
//! 2. **K norm**：对 group mean 做 RMSNorm（Qwen4 是 zero-centered，
//!    `x * rsqrt(mean(x²)+eps) * (1+w)`；权重是检查点里的
//!    `k_layernorm.weight`，初值≈0）；
//! 3. **group RoPE**：用该 group **第一个 token 的 position** 做 partial
//!    RoPE（NeoX 半旋转，只转前 `rotary_dim` 维）；
//! 4. **打分**：对 query `t`，`score[g] = Σ_h relu(q[t,h]·k[g]) / sqrt(128)`；
//!    只允许 `g < floor((t+1)/compress)`（完整 group）；
//! 5. **top-k**：取 `budget/compress = 512` 个 group；同分按 group index
//!    小者优先（稳定）；
//! 6. **展开**：每个选中 group 出 4 个 token，只保留 `<= t` 的；
//!    再追加当前未完成 group 的 tail（最多 `compress-1` 个，且 `<= t`）。
//!
//! # 输入约定（显式，不做猜测）
//!
//! - `q_idx`：`[T, idx_heads, idx_dim]`，**已做** q_layernorm + RoPE；
//! - `k_idx`：`[T, idx_kv_heads, idx_dim]`，**未做** k_layernorm（HF/vLLM 都是
//!   对 group mean 做 norm，不是对每个 token 做 norm）；
//! - `k_norm_weight`：`[idx_dim]`，检查点 `k_layernorm.weight`；
//! - `cos`/`sin`：`[T, rotary_dim]`，按 token 索引；group `g` 用行
//!   `g*compress`（该 group 第一个 token）。文本场景可直接用
//!   [`text_rope_tables`]（1D NeoX RoPE）生成；mRoPE 由调用方预计算。
//!
//! # Attention 约定
//!
//! - `q [T, 16, 256]`、`k/v [T, 2, 256]`、`gate [T, 16, 256]`；
//! - `gate` 是 **per-(head, dim)** 的 logits（HF `q_proj` 出
//!   `2 × heads × head_dim`，chunk 后 gate 的形状是 `[T, heads, head_dim]`，
//!   不是每 head 一个标量）；输出乘 `sigmoid(gate)`；
//! - GQA 映射：`kv_head = h / (n_heads / n_kv_heads)`（等价于 HF
//!   `repeat_kv` 的 `kv_head = h / group_size`）；
//! - softmax 在选中的 token 上做，严格 causal（`idx <= t`），f32 计算；
//! - 返回 `[T, n_heads * head_dim]` 行主序。
//!
//! # 错误语义
//!
//! 所有 shape / 越界 / 非因果索引 / 空选择一律返回 [`QsaError`]，
//! 不使用 `unwrap` 吞输入错误。

use std::fmt;

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------

/// QSA 参考面的结构化错误（消息带上下文，调用方负责上抛）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaError {
    message: String,
}

impl QsaError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for QsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QsaError {}

pub type QsaResult<T> = Result<T, QsaError>;

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------

/// Indexer 几何。默认值 = Qwen4-35B-A3B。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaIndexerCfg {
    /// indexer Q heads（Qwen4 = 4）。
    pub idx_heads: usize,
    /// indexer KV heads（Qwen4 = 1；本参考只支持 1）。
    pub idx_kv_heads: usize,
    /// indexer head_dim（Qwen4 = 128）。
    pub idx_dim: usize,
    /// 压缩比：多少 token 一个 group（Qwen4 = 4）。
    pub compress: usize,
    /// token budget（Qwen4 = 2048）；必须是 `compress` 的整数倍。
    pub budget: usize,
    /// partial RoPE 维数（Qwen4 = 64），必须是偶数且 `<= idx_dim`。
    pub rotary_dim: usize,
    /// RMSNorm eps（Qwen4 = 1e-6）。
    pub rms_eps: f32,
}

impl QsaIndexerCfg {
    /// Qwen4-35B-A3B 的官方几何。
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            idx_heads: 4,
            idx_kv_heads: 1,
            idx_dim: 128,
            compress: 4,
            budget: 2048,
            rotary_dim: 64,
            rms_eps: 1e-6,
        }
    }

    /// 选中的 group 数（512）。
    pub fn group_budget(&self) -> usize {
        self.budget / self.compress
    }

    /// 选择结果的每行宽度：`budget + compress - 1`（2051）。
    pub fn width(&self) -> usize {
        self.budget + self.compress - 1
    }

    fn validate(&self) -> QsaResult<()> {
        if self.idx_heads == 0 || self.idx_dim == 0 {
            return Err(QsaError::new("QSA: idx_heads/idx_dim 必须 > 0"));
        }
        if self.idx_kv_heads != 1 {
            return Err(QsaError::new(format!(
                "QSA: 本参考只支持 1 个 indexer KV head，得到 {}",
                self.idx_kv_heads
            )));
        }
        if self.compress == 0 || self.budget == 0 {
            return Err(QsaError::new("QSA: compress/budget 必须 > 0"));
        }
        if !self.budget.is_multiple_of(self.compress) {
            return Err(QsaError::new(format!(
                "QSA: budget {} 不能被 compress {} 整除",
                self.budget, self.compress
            )));
        }
        if self.rotary_dim == 0 || self.rotary_dim > self.idx_dim {
            return Err(QsaError::new(format!(
                "QSA: rotary_dim {} 必须落在 (0, idx_dim {}]",
                self.rotary_dim, self.idx_dim
            )));
        }
        if !self.rotary_dim.is_multiple_of(2) {
            return Err(QsaError::new(format!(
                "QSA: rotary_dim {} 必须是偶数（NeoX 半旋转）",
                self.rotary_dim
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps < 0.0 {
            return Err(QsaError::new(format!(
                "QSA: rms_eps 非法: {}",
                self.rms_eps
            )));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 选择结果
// ---------------------------------------------------------------------------

/// 每个 query 的 token 选择。
///
/// `indices` 是 `[T, width]` 行主序，`-1` 表示空槽；`valid[t]` 是第 `t`
/// 行非 `-1` 的个数（attention 的循环上界）。行内顺序 = group 分数降序，
/// 同分按 group index 升序；每个 group 内部 token 升序；tail 最后。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaSelection {
    pub width: usize,
    pub indices: Vec<i32>,
    pub valid: Vec<u32>,
}

impl QsaSelection {
    /// 第 `t` 行；越界返回 `None`（不 panic）。
    pub fn row(&self, t: usize) -> Option<&[i32]> {
        if self.width == 0 || t >= self.valid.len() {
            return None;
        }
        let start = t.checked_mul(self.width)?;
        let end = start.checked_add(self.width)?;
        self.indices.get(start..end)
    }
}

// ---------------------------------------------------------------------------
// paged KV：decode/prefill 的 metadata + ring/compressed slot 映射
// ---------------------------------------------------------------------------

/// owl 侧 QSA paged cache 几何。
///
/// 默认 = owl 主 KV：`TOKENS_PER_BLOCK=32`、`compress=4`、ring 容量 8。
/// 压缩 cache 复用主 KV 的 block table：一块 32 token 正好 8 个 group row。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaPagedCfg {
    /// 主 KV 每页 token 数（owl = 32）。
    pub page_tokens: usize,
    /// token / group（Qwen4 = 4）。
    pub compress: usize,
    /// raw ring 每请求槽数（vLLM = next_pow2(compress + spec)）。
    pub ring_size: usize,
}

impl QsaPagedCfg {
    pub fn qwen4() -> Self {
        Self {
            page_tokens: 32,
            compress: 4,
            ring_size: 8,
        }
    }

    /// 每个物理页里的压缩 group 行数（32/4 = 8）。
    pub fn states_per_block(&self) -> usize {
        self.page_tokens / self.compress
    }

    fn validate(&self) -> QsaResult<()> {
        if self.page_tokens == 0 || self.compress == 0 || self.ring_size == 0 {
            return Err(QsaError::new(
                "QSA paged: page_tokens/compress/ring_size 必须 > 0",
            ));
        }
        if !self.page_tokens.is_multiple_of(self.compress) {
            return Err(QsaError::new(format!(
                "QSA paged: page_tokens {} 不能被 compress {} 整除",
                self.page_tokens, self.compress
            )));
        }
        if self.ring_size < self.compress {
            return Err(QsaError::new(format!(
                "QSA paged: ring_size {} 必须 >= compress {}（要装下 open group）",
                self.ring_size, self.compress
            )));
        }
        if self.states_per_block() == 0 {
            return Err(QsaError::new("QSA paged: states_per_block = 0"));
        }
        Ok(())
    }
}

/// 每个 token 的 QSA 页表事实。
///
/// `ring_slot` / `comp_slot` 为 `-1` 表示“本 token 不写该 cache”。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaTokenMeta {
    /// token 所属 request。
    pub request: u32,
    /// 原始未压缩序列位置（含 prefix）。
    pub logical_pos: i32,
    /// 该 query 可见的完整 group 数（0..=seq_len/compress）。
    pub visible_groups: u32,
    /// raw ring 槽（seq * ring_size + pos % ring_size；只保留请求末尾 suffix）。
    pub ring_slot: i32,
    /// compressed cache 槽（只在该 group 边界且物理块有效时 >= 0）。
    pub comp_slot: i32,
}

/// 一个压缩工作项：`group = -1` 表示“只保存 raw 后缀，不压缩完整 group”。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaKWork {
    pub request: u32,
    /// request 内的工作序号（0 起）。
    pub local_index: u32,
    /// 要压缩的 group 下标；`-1` = 仅 raw 后缀。
    pub group: i32,
}

/// 一次 prefill chunk / decode step 的 QSA metadata。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaMeta {
    pub tokens: Vec<QsaTokenMeta>,
    pub k_work: Vec<QsaKWork>,
}

/// 构造 QSA metadata（纯 CPU 真值，GPU metadata 核照这个语义写）。
///
/// 输入：
/// - `token_to_req` `[T]`：每个 token 的 request 下标；
/// - `positions` `[T]`：每个 token 的原始序列位置（含 prefix）；
/// - `seq_lens` `[R]`：每个 request 的已接受长度（含 prefix）；
/// - `query_start_loc` `[R+1]`：本 batch 每个 request 的 token 区间；
/// - `block_table` `[R, max_blocks]`：主 KV 物理块号（-1 = 无效）；
/// - `cfg`：页/压缩/ring 几何。
///
/// 语义（对齐 vLLM `build_qsa_metadata`）：
/// - `logical_pos = seq_len - query_len + within_query`，并与 `positions[t]` 互证；
/// - `visible_groups = min((pos+1)/compress, seq_len/compress)`；
/// - ring 只保留请求末尾 `ring_size` 个 token（`pos + ring_size >= seq_len`）；
/// - compressed 只在 `(pos+1) % compress == 0` 写，cpos=pos/compress，
///   逻辑页=cpos/states_per_block，物理页查 block_table；
/// - k_work：每个 request 的 `num_groups = seq_len/compress - chunk_start/compress`，
///   至少 1 项（task 0 还要保存 raw 后缀）。
#[allow(clippy::too_many_arguments)]
pub fn build_qsa_meta(
    cfg: QsaPagedCfg,
    token_to_req: &[u32],
    positions: &[i32],
    seq_lens: &[usize],
    query_start_loc: &[usize],
    block_table: &[i32],
    max_blocks: usize,
) -> QsaResult<QsaMeta> {
    cfg.validate()?;
    let n_tokens = token_to_req.len();
    expect_len(positions.len(), n_tokens, "positions")?;
    let n_requests = seq_lens.len();
    expect_len(query_start_loc.len(), n_requests + 1, "query_start_loc")?;
    if max_blocks > 0 {
        expect_len(
            block_table.len(),
            n_requests
                .checked_mul(max_blocks)
                .ok_or_else(|| QsaError::new("QSA paged: block_table 长度溢出"))?,
            "block_table",
        )?;
    }
    if query_start_loc.first().copied() != Some(0) {
        return Err(QsaError::new("QSA paged: query_start_loc[0] 必须为 0"));
    }
    if query_start_loc.last().copied() != Some(n_tokens) {
        return Err(QsaError::new(format!(
            "QSA paged: query_start_loc 末尾 {:?} ≠ T {n_tokens}",
            query_start_loc.last()
        )));
    }
    for w in query_start_loc.windows(2) {
        if w[1] < w[0] {
            return Err(QsaError::new("QSA paged: query_start_loc 必须单调"));
        }
    }

    let states = cfg.states_per_block();
    let mut tokens = Vec::with_capacity(n_tokens);
    for t in 0..n_tokens {
        let req = token_to_req[t] as usize;
        if req >= n_requests {
            return Err(QsaError::new(format!(
                "QSA paged: token {t} 的 request {req} 越界（R={n_requests}）"
            )));
        }
        let qs = query_start_loc[req];
        let qe = query_start_loc[req + 1];
        if t < qs || t >= qe {
            return Err(QsaError::new(format!(
                "QSA paged: token {t} 不在 request {req} 的区间 [{qs},{qe})"
            )));
        }
        let query_len = qe - qs;
        let seq_len = seq_lens[req];
        if query_len > seq_len {
            return Err(QsaError::new(format!(
                "QSA paged: request {req} query_len {query_len} > seq_len {seq_len}"
            )));
        }
        let chunk_start = seq_len - query_len;
        let expected = chunk_start + (t - qs);
        if positions[t] < 0 || positions[t] as usize != expected {
            return Err(QsaError::new(format!(
                "QSA paged: token {t} position {} ≠ seq_len-query_len+within {expected}",
                positions[t]
            )));
        }
        let pos = positions[t] as usize;

        let visible = ((pos + 1) / cfg.compress).min(seq_len / cfg.compress);
        let visible = visible.min(u32::MAX as usize) as u32;

        // ring：只保留请求末尾 ring_size 个 token（open group + 未来 spec）。
        let ring_slot = if pos + cfg.ring_size >= seq_len {
            let slot = req
                .checked_mul(cfg.ring_size)
                .and_then(|base| base.checked_add(pos % cfg.ring_size))
                .ok_or_else(|| QsaError::new("QSA paged: ring slot 溢出"))?;
            slot.min(i32::MAX as usize) as i32
        } else {
            -1
        };

        // compressed：只写 group 边界；cpos -> 逻辑页 -> 物理页。
        let comp_slot = if (pos + 1).is_multiple_of(cfg.compress) {
            let cpos = pos / cfg.compress;
            let logical_block = cpos / states;
            if logical_block < max_blocks {
                let phys = block_table[req * max_blocks + logical_block];
                if phys >= 0 {
                    let slot = (phys as usize)
                        .checked_mul(states)
                        .and_then(|base| base.checked_add(cpos % states))
                        .ok_or_else(|| QsaError::new("QSA paged: comp slot 溢出"))?;
                    slot.min(i32::MAX as usize) as i32
                } else {
                    -1
                }
            } else {
                -1
            }
        } else {
            -1
        };

        tokens.push(QsaTokenMeta {
            request: req as u32,
            logical_pos: pos.min(i32::MAX as usize) as i32,
            visible_groups: visible,
            ring_slot,
            comp_slot,
        });
    }

    let mut k_work = Vec::new();
    for (req, &seq_len) in seq_lens.iter().enumerate() {
        let qs = query_start_loc[req];
        let qe = query_start_loc[req + 1];
        let query_len = qe - qs;
        if query_len == 0 {
            continue;
        }
        let chunk_start = seq_len - query_len;
        let num_groups = seq_len / cfg.compress - chunk_start / cfg.compress;
        let work_count = num_groups.max(1);
        for i in 0..work_count {
            let group = if i < num_groups {
                (chunk_start / cfg.compress + i).min(i32::MAX as usize) as i32
            } else {
                -1
            };
            k_work.push(QsaKWork {
                request: req as u32,
                local_index: i.min(u32::MAX as usize) as u32,
                group,
            });
        }
    }

    Ok(QsaMeta { tokens, k_work })
}

// ---------------------------------------------------------------------------
// RoPE（文本 1D，NeoX 半旋转）
// ---------------------------------------------------------------------------

/// 生成 1D NeoX RoPE 表：`cos/sin` 各 `[T, rotary_dim]`。
///
/// 频率 `inv_freq[j] = theta^(-2j/rotary_dim)`（`j < rotary_dim/2`），
/// 表按 HF `recomposition_frequencies` 的方式**复制成两半**：
/// `cos[j] == cos[j + half]`。因此前 `half` 与后 `half` 用同一角度，
/// 与 `rotate_half([x1, x2]) = [-x2, x1]` 的 NeoX 语义配套。
pub fn text_rope_tables(
    positions: &[i32],
    theta: f32,
    rotary_dim: usize,
) -> QsaResult<(Vec<f32>, Vec<f32>)> {
    if positions.is_empty() {
        return Err(QsaError::new("QSA RoPE: positions 不能为空"));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(QsaError::new(format!("QSA RoPE: theta 非法: {theta}")));
    }
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
        return Err(QsaError::new(format!(
            "QSA RoPE: rotary_dim {rotary_dim} 必须为正偶数"
        )));
    }
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| (theta as f64).powf(-2.0 * j as f64 / rotary_dim as f64))
        .collect();
    let mut cos = vec![0.0f32; positions.len() * rotary_dim];
    let mut sin = vec![0.0f32; positions.len() * rotary_dim];
    for (ti, &pos) in positions.iter().enumerate() {
        for j in 0..half {
            let angle = pos as f64 * inv_freq[j];
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            let base = ti * rotary_dim;
            cos[base + j] = c;
            cos[base + j + half] = c;
            sin[base + j] = s;
            sin[base + j + half] = s;
        }
    }
    Ok((cos, sin))
}

/// 对一段 `[.., rotary_dim]` 的前缀做 NeoX RoPE（原地）。
///
/// `x` 是 `[D]` 的一行；只旋转 `x[0..rotary_dim]`，其余维保持。
fn rope_apply_in_place(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    rotary_dim: usize,
) -> QsaResult<()> {
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > x.len() {
        return Err(QsaError::new(format!(
            "QSA RoPE: rotary_dim {rotary_dim} 与行宽 {} 不匹配",
            x.len()
        )));
    }
    if cos.len() != rotary_dim || sin.len() != rotary_dim {
        return Err(QsaError::new(format!(
            "QSA RoPE: cos/sin 长度 ({}, {}) ≠ rotary_dim {rotary_dim}",
            cos.len(),
            sin.len()
        )));
    }
    let half = rotary_dim / 2;
    for j in 0..half {
        let x1 = x[j];
        let x2 = x[j + half];
        x[j] = x1 * cos[j] - x2 * sin[j];
        x[j + half] = x2 * cos[j + half] + x1 * sin[j + half];
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// indexer：group 压缩
// ---------------------------------------------------------------------------

/// 把完整的 `compress`-token group 压成 key：`mean → k_layernorm → group RoPE`。
///
/// 输入：
/// - `k_idx`：`[T, idx_kv_heads=1, idx_dim]`，**raw**（未做 k_layernorm）；
/// - `k_norm_weight`：`[idx_dim]`；
/// - `cos/sin`：`[T, rotary_dim]`，group `g` 用行 `g*compress`。
///
/// 输出：`[T / compress, idx_dim]`（只含完整 group；尾部不足一个 group 的
/// token 不参与压缩）。Qwen4 的 k_layernorm 是 zero-centered
/// `x * rsqrt(mean(x²)+eps) * (1+w)`。
pub fn compress_group_keys(
    cfg: &QsaIndexerCfg,
    k_idx: &[f32],
    k_norm_weight: &[f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
) -> QsaResult<Vec<f32>> {
    cfg.validate()?;
    if n_tokens == 0 {
        return Err(QsaError::new("QSA: n_tokens 必须 > 0"));
    }
    let k_stride = cfg
        .idx_kv_heads
        .checked_mul(cfg.idx_dim)
        .ok_or_else(|| QsaError::new("QSA: idx_kv_heads*idx_dim 溢出"))?;
    expect_len(
        k_idx.len(),
        n_tokens
            .checked_mul(k_stride)
            .ok_or_else(|| QsaError::new("QSA: k_idx 长度溢出"))?,
        "k_idx",
    )?;
    expect_len(k_norm_weight.len(), cfg.idx_dim, "k_norm_weight")?;
    expect_len(
        cos.len(),
        n_tokens
            .checked_mul(cfg.rotary_dim)
            .ok_or_else(|| QsaError::new("QSA: cos 长度溢出"))?,
        "cos",
    )?;
    expect_len(sin.len(), cos.len(), "sin")?;

    let n_groups = n_tokens / cfg.compress;
    let mut out = vec![0.0f32; n_groups * cfg.idx_dim];
    for g in 0..n_groups {
        let raw_base = g * cfg.compress * k_stride;
        let raw = &k_idx[raw_base..raw_base + cfg.compress * k_stride];
        let first = g * cfg.compress;
        let rope_base = first * cfg.rotary_dim;
        let key = compress_one_group(
            cfg,
            raw,
            k_norm_weight,
            &cos[rope_base..rope_base + cfg.rotary_dim],
            &sin[rope_base..rope_base + cfg.rotary_dim],
        )?;
        let dst = g * cfg.idx_dim;
        out[dst..dst + cfg.idx_dim].copy_from_slice(&key);
    }
    Ok(out)
}

/// 压缩**一个**完整 group：raw K mean → zero-centered RMSNorm → group 首 token RoPE。
///
/// `raw` 是 `[compress, idx_dim]` 行主序（kv head 0）；`cos`/`sin` 是该 group
/// 第一个 token 的 `[rotary_dim]` 行。
fn compress_one_group(
    cfg: &QsaIndexerCfg,
    raw: &[f32],
    k_norm_weight: &[f32],
    cos: &[f32],
    sin: &[f32],
) -> QsaResult<Vec<f32>> {
    cfg.validate()?;
    expect_len(
        raw.len(),
        cfg.compress
            .checked_mul(cfg.idx_dim)
            .ok_or_else(|| QsaError::new("QSA: compress*idx_dim 溢出"))?,
        "raw group",
    )?;
    expect_len(k_norm_weight.len(), cfg.idx_dim, "k_norm_weight")?;
    expect_len(cos.len(), cfg.rotary_dim, "cos")?;
    expect_len(sin.len(), cfg.rotary_dim, "sin")?;

    let mut mean = vec![0.0f32; cfg.idx_dim];
    for j in 0..cfg.compress {
        let base = j * cfg.idx_dim;
        for d in 0..cfg.idx_dim {
            mean[d] += raw[base + d];
        }
    }
    let inv = 1.0 / cfg.compress as f32;
    for v in &mut mean {
        *v *= inv;
    }

    // zero-centered RMSNorm（HF Qwen4MoeTextRMSNorm）
    let mean_sq = mean.iter().map(|v| v * v).sum::<f32>() / cfg.idx_dim as f32;
    let inv_rms = 1.0 / (mean_sq + cfg.rms_eps).sqrt();
    for d in 0..cfg.idx_dim {
        mean[d] = mean[d] * inv_rms * (1.0 + k_norm_weight[d]);
    }

    rope_apply_in_place(&mut mean, cos, sin, cfg.rotary_dim)?;
    Ok(mean)
}

// ---------------------------------------------------------------------------
// indexer：打分
// ---------------------------------------------------------------------------

/// 对每个 query 给每个 group 打分：`Σ_h relu(q[t,h]·k[g]) / sqrt(idx_dim)`。
///
/// 输出 `[T, n_groups]`；不可见（非完整 group）的位置是 `NEG_INFINITY`。
/// 这样 [`select_from_scores`] 可以把“不可见”和“分数低”分开处理。
pub fn index_scores(
    cfg: &QsaIndexerCfg,
    q_idx: &[f32],
    group_keys: &[f32],
    n_tokens: usize,
) -> QsaResult<Vec<f32>> {
    cfg.validate()?;
    if n_tokens == 0 {
        return Err(QsaError::new("QSA: n_tokens 必须 > 0"));
    }
    let q_stride = cfg
        .idx_heads
        .checked_mul(cfg.idx_dim)
        .ok_or_else(|| QsaError::new("QSA: idx_heads*idx_dim 溢出"))?;
    expect_len(
        q_idx.len(),
        n_tokens
            .checked_mul(q_stride)
            .ok_or_else(|| QsaError::new("QSA: q_idx 长度溢出"))?,
        "q_idx",
    )?;
    let n_groups = n_tokens / cfg.compress;
    expect_len(
        group_keys.len(),
        n_groups
            .checked_mul(cfg.idx_dim)
            .ok_or_else(|| QsaError::new("QSA: group_keys 长度溢出"))?,
        "group_keys",
    )?;
    let mut scores = vec![f32::NEG_INFINITY; n_tokens * n_groups];
    for t in 0..n_tokens {
        // 只允许看到 floor((t+1)/compress) 个完整 group
        let visible = (t + 1) / cfg.compress;
        if visible == 0 {
            continue;
        }
        let row_start = t * q_stride;
        let row = score_one_group(
            cfg,
            &q_idx[row_start..row_start + q_stride],
            &group_keys[..visible * cfg.idx_dim],
        )?;
        scores[t * n_groups..t * n_groups + visible].copy_from_slice(&row);
    }
    Ok(scores)
}

/// 单个 query 对**所有**给定 group 打分：`Σ_h relu(q[h]·k[g]) / sqrt(idx_dim)`。
///
/// `q_t` 是 `[idx_heads * idx_dim]`（已 q_layernorm + RoPE）；
/// `group_keys` 是 `[n_groups, idx_dim]`。decode 的增量 cache 用这个入口。
fn score_one_group(cfg: &QsaIndexerCfg, q_t: &[f32], group_keys: &[f32]) -> QsaResult<Vec<f32>> {
    cfg.validate()?;
    let q_stride = cfg
        .idx_heads
        .checked_mul(cfg.idx_dim)
        .ok_or_else(|| QsaError::new("QSA: idx_heads*idx_dim 溢出"))?;
    expect_len(q_t.len(), q_stride, "q_t")?;
    if !group_keys.len().is_multiple_of(cfg.idx_dim) {
        return Err(QsaError::new(format!(
            "QSA: group_keys 长度 {} 不是 idx_dim {} 的整数倍",
            group_keys.len(),
            cfg.idx_dim
        )));
    }
    let n_groups = group_keys.len() / cfg.idx_dim;
    let scale = 1.0 / (cfg.idx_dim as f32).sqrt();
    let mut scores = vec![0.0f32; n_groups];
    for (g, score) in scores.iter_mut().enumerate() {
        let k_base = g * cfg.idx_dim;
        let mut acc = 0.0f32;
        for h in 0..cfg.idx_heads {
            let q_base = h * cfg.idx_dim;
            let mut dot = 0.0f32;
            for d in 0..cfg.idx_dim {
                dot += q_t[q_base + d] * group_keys[k_base + d];
            }
            acc += dot.max(0.0);
        }
        *score = acc * scale;
    }
    Ok(scores)
}

// ---------------------------------------------------------------------------
// indexer：top-k + 展开
// ---------------------------------------------------------------------------

/// 从 `[T, n_groups]` 分数里选 group、展开 token、追加 tail。
///
/// 语义（HF `select_compression_indices`）：
/// - 每行按分数降序取 `budget/compress` 个 group；同分按 group index 升序
///   （稳定 tie-break）；
/// - 每个 group 展开成 `compress` 个 token，只保留 `<= t` 的；
/// - 再追加当前未完成 group 的 `compress-1` 个 tail 槽（`<= t`）；
/// - 空槽补 `-1`，行宽 = `budget + compress - 1`。
pub fn select_from_scores(
    cfg: &QsaIndexerCfg,
    scores: &[f32],
    n_tokens: usize,
) -> QsaResult<QsaSelection> {
    cfg.validate()?;
    if n_tokens == 0 {
        return Err(QsaError::new("QSA: n_tokens 必须 > 0"));
    }
    let n_groups = n_tokens / cfg.compress;
    expect_len(
        scores.len(),
        n_tokens
            .checked_mul(n_groups)
            .ok_or_else(|| QsaError::new("QSA: scores 长度溢出"))?,
        "scores",
    )?;
    let width = cfg.width();
    if n_tokens > i32::MAX as usize {
        return Err(QsaError::new(format!(
            "QSA: n_tokens {n_tokens} 超过 i32 选择索引上限"
        )));
    }
    let mut indices = Vec::with_capacity(n_tokens * width);
    let mut valid = Vec::with_capacity(n_tokens);
    for t in 0..n_tokens {
        let row = select_row(cfg, &scores[t * n_groups..(t + 1) * n_groups], t, n_groups)?;
        let n_valid = row.iter().filter(|&&v| v >= 0).count();
        if n_valid > u32::MAX as usize {
            return Err(QsaError::new("QSA: valid 计数溢出"));
        }
        valid.push(n_valid as u32);
        indices.extend_from_slice(&row);
    }
    Ok(QsaSelection {
        width,
        indices,
        valid,
    })
}

/// 单行选择：top-k group → 展开 token → 追加 tail。
///
/// `t` 是 query 的 token index；`n_groups` 是该行 scores 的长度（prefill 时
/// 含未来 group，用 `-inf` 标记不可见；decode 时就是全部完整 group）。
fn select_row(
    cfg: &QsaIndexerCfg,
    row_scores: &[f32],
    t: usize,
    n_groups: usize,
) -> QsaResult<Vec<i32>> {
    cfg.validate()?;
    expect_len(row_scores.len(), n_groups, "scores row")?;
    let width = cfg.width();
    let group_budget = cfg.group_budget();

    let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(n_groups);
    for (g, &s) in row_scores.iter().enumerate() {
        if s.is_nan() {
            return Err(QsaError::new(format!(
                "QSA: scores[t={t},g={g}] 是 NaN（上游数值坏了）"
            )));
        }
        if s > f32::NEG_INFINITY {
            candidates.push((g, s));
        }
    }
    // 分数降序；同分 group index 升序（稳定 tie-break）。
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    candidates.truncate(group_budget);

    let mut row: Vec<i32> = Vec::with_capacity(width);
    for &(g, _) in &candidates {
        for j in 0..cfg.compress {
            let idx = g * cfg.compress + j;
            // 完整 group 的 token 必然 <= t；这里仍显式过滤，防止未来
            // 调用方传入非因果的 scores。
            row.push(if idx <= t { idx as i32 } else { -1 });
        }
    }
    // 分数不足 group_budget 时，剩余槽补 -1（HF topk 的 -inf 项）。
    if row.len() < cfg.budget {
        row.resize(cfg.budget, -1);
    }
    if row.len() != cfg.budget {
        return Err(QsaError::new(format!(
            "QSA: 内部错误，group 展开后 {} 列 ≠ budget {}",
            row.len(),
            cfg.budget
        )));
    }

    // 当前未完成 group 的 tail：group 首 token = complete*compress，
    // 只取前 compress-1 个，且 <= t。
    let complete = (t + 1) / cfg.compress;
    for j in 0..cfg.compress - 1 {
        let idx = complete * cfg.compress + j;
        row.push(if idx <= t { idx as i32 } else { -1 });
    }
    if row.len() != width {
        return Err(QsaError::new(format!(
            "QSA: 内部错误，行宽 {} ≠ {}",
            row.len(),
            width
        )));
    }
    Ok(row)
}

// ---------------------------------------------------------------------------
// indexer：组合入口
// ---------------------------------------------------------------------------

/// 完整 indexer 选择：压缩 → 打分 → top-k → 展开。
///
/// 输入见模块文档；`cos/sin` 是 `[T, rotary_dim]`。
pub fn select_indices(
    cfg: &QsaIndexerCfg,
    q_idx: &[f32],
    k_idx: &[f32],
    k_norm_weight: &[f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
) -> QsaResult<QsaSelection> {
    let group_keys = compress_group_keys(cfg, k_idx, k_norm_weight, cos, sin, n_tokens)?;
    let scores = index_scores(cfg, q_idx, &group_keys, n_tokens)?;
    select_from_scores(cfg, &scores, n_tokens)
}

/// 文本场景便捷入口：用 1D NeoX RoPE 从 `positions` 生成 `cos/sin` 后调用
/// [`select_indices`]。
pub fn select_indices_text(
    cfg: &QsaIndexerCfg,
    q_idx: &[f32],
    k_idx: &[f32],
    k_norm_weight: &[f32],
    positions: &[i32],
    rope_theta: f32,
    n_tokens: usize,
) -> QsaResult<QsaSelection> {
    expect_len(positions.len(), n_tokens, "positions")?;
    let (cos, sin) = text_rope_tables(positions, rope_theta, cfg.rotary_dim)?;
    select_indices(cfg, q_idx, k_idx, k_norm_weight, &cos, &sin, n_tokens)
}

// ---------------------------------------------------------------------------
// indexer：decode 增量 cache
// ---------------------------------------------------------------------------

/// Indexer 侧的增量状态：完整 group 的压缩 key + 当前未完成 group 的 raw tail。
///
/// 语义与 [`select_indices`] 的 prefix 调用等价（见 `incremental_cache_matches_batch`
/// 测试）。token index 是**从序列 0 开始**的逻辑下标；带窗口/分页偏移的引擎
/// 负责把结果映射到物理 KV 槽。
#[derive(Debug, Clone)]
pub struct QsaGroupCache {
    cfg: QsaIndexerCfg,
    k_norm_weight: Vec<f32>,
    /// `[group_count, idx_dim]`
    group_keys: Vec<f32>,
    /// `[tail_len, idx_dim]`，raw K（kv head 0）
    tail: Vec<f32>,
    /// 当前 tail 所属 group 的**首 token** cos/sin（压缩时用）
    tail_first_cos: Vec<f32>,
    tail_first_sin: Vec<f32>,
    n_tokens: usize,
}

impl QsaGroupCache {
    pub fn new(cfg: QsaIndexerCfg, k_norm_weight: &[f32]) -> QsaResult<Self> {
        cfg.validate()?;
        expect_len(k_norm_weight.len(), cfg.idx_dim, "k_norm_weight")?;
        Ok(Self {
            cfg,
            k_norm_weight: k_norm_weight.to_vec(),
            group_keys: Vec::new(),
            tail: Vec::new(),
            tail_first_cos: Vec::new(),
            tail_first_sin: Vec::new(),
            n_tokens: 0,
        })
    }

    /// 用一段 prefill 序列初始化（逐 token 走 [`Self::push_token`]）。
    pub fn from_prefill(
        cfg: QsaIndexerCfg,
        k_idx: &[f32],
        k_norm_weight: &[f32],
        cos: &[f32],
        sin: &[f32],
        n_tokens: usize,
    ) -> QsaResult<Self> {
        cfg.validate()?;
        let stride = cfg
            .idx_kv_heads
            .checked_mul(cfg.idx_dim)
            .ok_or_else(|| QsaError::new("QSA cache: k stride 溢出"))?;
        expect_len(
            k_idx.len(),
            n_tokens
                .checked_mul(stride)
                .ok_or_else(|| QsaError::new("QSA cache: k_idx 长度溢出"))?,
            "k_idx",
        )?;
        expect_len(
            cos.len(),
            n_tokens
                .checked_mul(cfg.rotary_dim)
                .ok_or_else(|| QsaError::new("QSA cache: cos 长度溢出"))?,
            "cos",
        )?;
        expect_len(sin.len(), cos.len(), "sin")?;

        let mut cache = Self::new(cfg, k_norm_weight)?;
        for t in 0..n_tokens {
            let kb = t * stride;
            let rb = t * cfg.rotary_dim;
            cache.push_token(
                &k_idx[kb..kb + stride],
                &cos[rb..rb + cfg.rotary_dim],
                &sin[rb..rb + cfg.rotary_dim],
            )?;
        }
        Ok(cache)
    }

    /// 追加一个 decode token 的 raw K；当它凑满一个 group 时自动压缩。
    pub fn push_token(&mut self, k_raw: &[f32], cos_row: &[f32], sin_row: &[f32]) -> QsaResult<()> {
        expect_len(k_raw.len(), self.cfg.idx_dim, "k_raw")?;
        expect_len(cos_row.len(), self.cfg.rotary_dim, "cos_row")?;
        expect_len(sin_row.len(), self.cfg.rotary_dim, "sin_row")?;
        if self.tail.is_empty() {
            self.tail_first_cos.clear();
            self.tail_first_cos.extend_from_slice(cos_row);
            self.tail_first_sin.clear();
            self.tail_first_sin.extend_from_slice(sin_row);
        }
        self.tail.extend_from_slice(k_raw);
        if self.tail.len() == self.cfg.compress * self.cfg.idx_dim {
            let key = compress_one_group(
                &self.cfg,
                &self.tail,
                &self.k_norm_weight,
                &self.tail_first_cos,
                &self.tail_first_sin,
            )?;
            self.group_keys.extend_from_slice(&key);
            self.tail.clear();
        }
        self.n_tokens += 1;
        Ok(())
    }

    /// 为当前 token 选择 indices（调用前必须先 [`Self::push_token`] 该 token）。
    pub fn select_next(&self, q_idx_t: &[f32]) -> QsaResult<QsaSelection> {
        if self.n_tokens == 0 {
            return Err(QsaError::new("QSA cache: 还没有 token，不能选择"));
        }
        let n_groups = self.group_keys.len() / self.cfg.idx_dim;
        if n_groups != self.n_tokens / self.cfg.compress {
            return Err(QsaError::new(format!(
                "QSA cache: 内部错误，group_keys {} 与 n_tokens {} 不一致",
                n_groups, self.n_tokens
            )));
        }
        let scores = score_one_group(&self.cfg, q_idx_t, &self.group_keys)?;
        let row = select_row(&self.cfg, &scores, self.n_tokens - 1, n_groups)?;
        let valid = row.iter().filter(|&&v| v >= 0).count();
        if valid > u32::MAX as usize {
            return Err(QsaError::new("QSA cache: valid 计数溢出"));
        }
        Ok(QsaSelection {
            width: self.cfg.width(),
            indices: row,
            valid: vec![valid as u32],
        })
    }

    pub fn n_tokens(&self) -> usize {
        self.n_tokens
    }

    pub fn group_count(&self) -> usize {
        self.group_keys.len() / self.cfg.idx_dim
    }

    pub fn tail_len(&self) -> usize {
        self.tail.len() / self.cfg.idx_dim
    }

    /// 已压缩的 group key（`[group_count, idx_dim]` 行主序）。
    pub fn group_keys(&self) -> &[f32] {
        &self.group_keys
    }

    /// 当前未完成 group 的 raw tail（`[tail_len, idx_dim]` 行主序）。
    pub fn tail_raw(&self) -> &[f32] {
        &self.tail
    }
}

// ---------------------------------------------------------------------------
// sparse GQA attention
// ---------------------------------------------------------------------------

/// 在选中的 token 上做 causal GQA attention + per-(head,dim) sigmoid gate。
///
/// 输入：
/// - `q`：`[T, n_heads, head_dim]`（已 q_norm + RoPE）；
/// - `k`/`v`：`[T, n_kv_heads, head_dim]`（已 k_norm + RoPE）；
/// - `gate`：`[T, n_heads, head_dim]`（q_proj 的 gate logits）；
/// - `selection`：来自 indexer，或测试里手工构造。
///
/// 语义：
/// - 每个 query `t` 只允许 `idx <= t`（越界/非因果 = 响亮错误）；
/// - `kv_head = h / (n_heads / n_kv_heads)`；
/// - `softmax(q·k / sqrt(head_dim))`，f32；
/// - 输出乘 `sigmoid(gate)`；
/// - 返回 `[T, n_heads * head_dim]`。
///
/// 某行为空选择（没有任何 token）时返回错误，而不是静默输出 0。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
pub fn sparse_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    selection: &QsaSelection,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> QsaResult<Vec<f32>> {
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
        return Err(QsaError::new("QSA attention: heads/head_dim 必须 > 0"));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(QsaError::new(format!(
            "QSA attention: n_heads {n_heads} 不能被 n_kv_heads {n_kv_heads} 整除"
        )));
    }
    if selection.width == 0 {
        return Err(QsaError::new("QSA attention: selection.width = 0"));
    }
    if !selection.indices.len().is_multiple_of(selection.width) {
        return Err(QsaError::new(format!(
            "QSA attention: indices 长度 {} 不是 width {} 的整数倍",
            selection.indices.len(),
            selection.width
        )));
    }
    let n_tokens = selection.indices.len() / selection.width;
    expect_len(selection.valid.len(), n_tokens, "selection.valid")?;
    if n_tokens == 0 {
        return Err(QsaError::new("QSA attention: T = 0"));
    }

    let q_stride = checked_mul3(n_heads, head_dim, "q")?;
    let kv_stride = checked_mul3(n_kv_heads, head_dim, "kv")?;
    expect_len(
        q.len(),
        n_tokens
            .checked_mul(q_stride)
            .ok_or_else(|| QsaError::new("QSA attention: q 长度溢出"))?,
        "q",
    )?;
    expect_len(
        k.len(),
        n_tokens
            .checked_mul(kv_stride)
            .ok_or_else(|| QsaError::new("QSA attention: k 长度溢出"))?,
        "k",
    )?;
    expect_len(v.len(), k.len(), "v")?;
    expect_len(
        gate.len(),
        n_tokens
            .checked_mul(q_stride)
            .ok_or_else(|| QsaError::new("QSA attention: gate 长度溢出"))?,
        "gate",
    )?;

    let kv_group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; n_tokens * q_stride];
    let mut logits: Vec<f32> = Vec::with_capacity(selection.width);

    for t in 0..n_tokens {
        let row = &selection.indices[t * selection.width..(t + 1) * selection.width];
        let mut candidates: Vec<usize> = Vec::with_capacity(selection.width);
        for &idx in row {
            if idx < 0 {
                continue;
            }
            let idx = idx as usize;
            if idx >= n_tokens {
                return Err(QsaError::new(format!(
                    "QSA attention: t={t} 选中越界 token {idx}（T={n_tokens}）"
                )));
            }
            if idx > t {
                return Err(QsaError::new(format!(
                    "QSA attention: t={t} 选中非因果 token {idx}"
                )));
            }
            candidates.push(idx);
        }
        if candidates.len() != selection.valid[t] as usize {
            return Err(QsaError::new(format!(
                "QSA attention: t={t} 有效索引 {} ≠ valid[{}]={}",
                candidates.len(),
                t,
                selection.valid[t]
            )));
        }
        if candidates.is_empty() {
            return Err(QsaError::new(format!(
                "QSA attention: t={t} 没有任何可见 token（选择集为空）"
            )));
        }

        for h in 0..n_heads {
            let kv_head = h / kv_group;
            let q_base = t * q_stride + h * head_dim;
            logits.clear();
            for &idx in &candidates {
                let k_base = idx * kv_stride + kv_head * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                logits.push(dot * scale);
            }

            // 数值稳定 softmax（f32）
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if !max.is_finite() {
                return Err(QsaError::new(format!(
                    "QSA attention: t={t} h={h} logits 非有限"
                )));
            }
            let mut sum = 0.0f32;
            for s in &mut logits {
                *s = (*s - max).exp();
                sum += *s;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(QsaError::new(format!(
                    "QSA attention: t={t} h={h} softmax 分母非法: {sum}"
                )));
            }
            let inv_sum = 1.0 / sum;

            let out_base = t * q_stride + h * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, &idx) in candidates.iter().enumerate() {
                    let v_base = idx * kv_stride + kv_head * head_dim;
                    acc += logits[j] * inv_sum * v[v_base + d];
                }
                let g = gate[out_base + d];
                let gate_sig = 1.0 / (1.0 + (-g).exp());
                out[out_base + d] = acc * gate_sig;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

fn expect_len(actual: usize, expected: usize, what: &str) -> QsaResult<()> {
    if actual != expected {
        return Err(QsaError::new(format!(
            "QSA: {what} 长度 {actual} ≠ 期望 {expected}"
        )));
    }
    Ok(())
}

fn checked_mul3(a: usize, b: usize, what: &str) -> QsaResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| QsaError::new(format!("QSA: {what} 维度乘积溢出")))
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_small() -> QsaIndexerCfg {
        QsaIndexerCfg {
            idx_heads: 1,
            idx_kv_heads: 1,
            idx_dim: 4,
            compress: 4,
            budget: 8,
            rotary_dim: 2,
            rms_eps: 1e-6,
        }
    }

    fn assert_close(actual: f32, expected: f32, tol: f32, what: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{what}: actual={actual} expected={expected} tol={tol}"
        );
    }

    // ---- group 压缩：mean → zero-centered RMSNorm → group 首 token RoPE ----

    #[test]
    fn compress_group_keys_mean_norm_rope() {
        let cfg = cfg_small();
        let n = 4usize;
        // 每行 [a, b, c, d]；4 行相加 = [2, 0, 1, 1] ⇒ mean = [0.5, 0, 0.25, 0.25]
        let rows = [
            [0.5f32, 0.0, 0.25, 0.25],
            [0.5, 0.0, 0.25, 0.25],
            [0.5, 0.0, 0.25, 0.25],
            [0.5, 0.0, 0.25, 0.25],
        ];
        let mut k = Vec::new();
        for r in rows {
            k.extend_from_slice(&r);
        }
        let w = [0.0f32; 4]; // 1 + w = 1
                             // 手动给 group 首 token（pos 0）一个非平凡旋转；cos/sin 是 [T, rotary_dim]
        let theta = 0.3f32;
        let c = theta.cos();
        let s = theta.sin();
        let cos = vec![c, c, c, c, c, c, c, c];
        let sin = vec![s, s, s, s, s, s, s, s];

        let g = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("compress");
        assert_eq!(g.len(), 4);

        let mean_sq = (0.25f32 + 0.0 + 0.0625 + 0.0625) / 4.0;
        let inv = 1.0 / (mean_sq + 1e-6).sqrt();
        let x0 = 0.5 * inv;
        let x2 = 0.25 * inv;
        assert_close(g[0], x0 * c - 0.0 * s, 1e-5, "g0");
        assert_close(g[1], 0.0 * c + x0 * s, 1e-5, "g1");
        assert_close(g[2], x2, 1e-5, "g2");
        assert_close(g[3], x2, 1e-5, "g3");
    }

    #[test]
    fn compress_uses_group_first_token_rope() {
        // 两个完整 group；第 2 个 group 的首 token 位置是 4，用第 4 行表。
        let cfg = cfg_small();
        let n = 8usize;
        let mut k = vec![0.0f32; n * 4];
        for t in 0..n {
            k[t * 4] = 1.0; // mean 恒为 [1,0,0,0]
        }
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5, 6, 7], 1e6, 2).expect("rope");
        let g = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("compress");
        assert_eq!(g.len(), 8);
        // mean=[1,0,0,0]，RMSNorm 的 mean(x²)=0.25 ⇒ ×2；w=0。
        // group 0 用 pos 0：cos=1,sin=0 ⇒ [2,0,0,0]
        assert_close(g[0], 2.0, 1e-4, "g0[0]");
        assert_close(g[1], 0.0, 1e-4, "g0[1]");
        // group 1 用 pos 4：绕 x 轴转 angle=4 rad
        let angle = 4.0f32;
        assert_close(g[4], 2.0 * angle.cos(), 1e-4, "g1[0]");
        assert_close(g[5], 2.0 * angle.sin(), 1e-4, "g1[1]");
    }

    #[test]
    fn compress_only_complete_groups() {
        let cfg = cfg_small();
        let n = 6usize; // 1 个完整 group + 2 个 tail
        let k = vec![0.0f32; n * 4];
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5], 1e6, 2).expect("rope");
        let g = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("compress");
        assert_eq!(g.len(), 4, "只应有 1 个完整 group");
    }

    // ---- causal / tail ----

    #[test]
    fn causal_and_tail_counts() {
        let cfg = cfg_small(); // compress 4, budget 8 ⇒ 2 groups, width 11
        let n = 8usize;
        let q = vec![0.0f32; n * 4];
        let k = vec![0.0f32; n * 4];
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5, 6, 7], 1e6, 2).expect("rope");
        let sel = select_indices(&cfg, &q, &k, &w, &cos, &sin, n).expect("select");
        assert_eq!(sel.width, 11);
        let expect_valid = [1u32, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(sel.valid, expect_valid);
        for t in 0..n {
            let row = sel.row(t).expect("row");
            for &idx in row {
                assert!(idx < 0 || idx <= t as i32, "t={t} 出现未来 token {idx}");
            }
            // tail 从 budget 列开始（HF：group 展开占满 budget 槽，tail 追加在后）
            if t < 3 {
                assert_eq!(row[8], 0, "t={t} tail 从 token 0 开始");
            }
            if t < 2 {
                assert_eq!(row[8 + t + 1], -1, "t={t} tail 之后应补 -1");
            }
            if t == 4 {
                // group 0 的 4 个 token + tail token 4（tail 在 budget 列）
                assert_eq!(&row[..4], &[0, 1, 2, 3]);
                assert_eq!(row[8], 4);
            }
            if t == 7 {
                assert_eq!(&row[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
                assert_eq!(&row[8..], &[-1, -1, -1]);
            }
        }
    }

    #[test]
    fn topk_tie_breaks_by_small_group_index() {
        let mut cfg = cfg_small();
        cfg.budget = 4; // 只选 1 个 group
        cfg.compress = 4;
        let n = 8usize;
        let q = vec![0.0f32; n * 4]; // 全 0 ⇒ 所有 score = 0，平局
        let k = vec![0.0f32; n * 4];
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5, 6, 7], 1e6, 2).expect("rope");
        let sel = select_indices(&cfg, &q, &k, &w, &cos, &sin, n).expect("select");
        assert_eq!(sel.width, 7);
        // t=7 两个 group 都可见且同分 ⇒ 稳定选 group 0（token 0..3）
        let row = sel.row(7).expect("row");
        assert_eq!(&row[..4], &[0, 1, 2, 3]);
        assert_eq!(&row[4..], &[-1, -1, -1]);
        assert_eq!(sel.valid[7], 4);
    }

    // ---- attention ----

    fn selection_from(rows: &[&[i32]]) -> QsaSelection {
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width));
        let mut indices = Vec::new();
        let mut valid = Vec::new();
        for r in rows {
            indices.extend_from_slice(r);
            valid.push(r.iter().filter(|&&v| v >= 0).count() as u32);
        }
        QsaSelection {
            width,
            indices,
            valid,
        }
    }

    #[test]
    fn gqa_head_mapping() {
        // n_heads=4, n_kv=2 ⇒ group_size=2；head 0/1 → kv0，2/3 → kv1。
        let n = 2usize;
        let (heads, kv_heads, dim) = (4usize, 2usize, 2usize);
        let mut q = vec![0.0f32; n * heads * dim];
        // row 0: q head0/1 = e0，head2/3 = e1
        q[0] = 1.0;
        q[2 * dim + 1] = 1.0;
        // row 1: 全 0（两候选均分）
        let mut k = vec![0.0f32; n * kv_heads * dim];
        // token 0: kv0 = e0，kv1 = e1
        k[0] = 1.0;
        k[dim + 1] = 1.0;
        let mut v = vec![0.0f32; n * kv_heads * dim];
        // token0 kv0 = [1,0]，kv1 = [3,4]
        v[0] = 1.0;
        v[dim] = 3.0;
        v[dim + 1] = 4.0;
        let gate = vec![100.0f32; n * heads * dim]; // sigmoid ≈ 1
        let sel = selection_from(&[&[0, -1], &[0, 1]]);

        let out = sparse_attention(&q, &k, &v, &gate, &sel, heads, kv_heads, dim).expect("attn");
        // row0: head0/1 只看 token0 kv0 ⇒ [1,0]
        assert_close(out[0], 1.0, 1e-6, "row0 h0 d0");
        assert_close(out[1], 0.0, 1e-6, "row0 h0 d1");
        // row0: head2/3 只看 token0 kv1 ⇒ [3,4]
        assert_close(out[2 * dim], 3.0, 1e-6, "row0 h2 d0");
        assert_close(out[2 * dim + 1], 4.0, 1e-6, "row0 h2 d1");
    }

    #[test]
    fn gate_is_per_dim_sigmoid() {
        let (heads, kv_heads, dim) = (1usize, 1usize, 2usize);
        let q = vec![1.0f32, 0.0];
        let k = vec![1.0f32, 0.0];
        let v = vec![2.0f32, 3.0];
        let sel = selection_from(&[&[0]]);
        for (gate_value, expect) in [(0.0f32, 0.5f32), (50.0, 1.0), (-50.0, 0.0)] {
            let gate = vec![gate_value; heads * dim];
            let out =
                sparse_attention(&q, &k, &v, &gate, &sel, heads, kv_heads, dim).expect("attn");
            assert_close(out[0], 2.0 * expect, 1e-5, "gated v0");
            assert_close(out[1], 3.0 * expect, 1e-5, "gated v1");
        }
    }

    #[test]
    fn softmax_over_selected_tokens() {
        // row1 选 token0/token1，q·k 相等 ⇒ p=0.5；v0=[2,0]，v1=[0,4] ⇒ [1,2]
        let n = 2usize;
        let (heads, kv_heads, dim) = (1usize, 1usize, 2usize);
        let q = vec![0.0f32, 0.0, 1.0, 0.0];
        let k = vec![1.0f32, 0.0, 1.0, 0.0];
        let v = vec![2.0f32, 0.0, 0.0, 4.0];
        let gate = vec![100.0f32; n * heads * dim];
        let sel = selection_from(&[&[0, -1], &[0, 1]]);
        let out = sparse_attention(&q, &k, &v, &gate, &sel, heads, kv_heads, dim).expect("attn");
        assert_close(out[2], 1.0, 1e-6, "row1 d0");
        assert_close(out[3], 2.0, 1e-6, "row1 d1");
    }

    // ---- RoPE 表 ----

    #[test]
    fn text_rope_tables_shape_and_duplication() {
        let (cos, sin) = text_rope_tables(&[0, 1], 10000.0, 4).expect("rope");
        assert_eq!(cos.len(), 8);
        assert_eq!(sin.len(), 8);
        // pos 0：cos=1, sin=0
        for j in 0..4 {
            assert_close(cos[j], 1.0, 1e-6, "pos0 cos");
            assert_close(sin[j], 0.0, 1e-6, "pos0 sin");
        }
        // 两半复制：cos[j] == cos[j+2]
        for j in 0..2 {
            assert_close(cos[4 + j], cos[4 + j + 2], 0.0, "duplicated cos");
            assert_close(sin[4 + j], sin[4 + j + 2], 0.0, "duplicated sin");
        }
        // pos 1 的角频率 theta^(-2j/4)：j=0 → 1，j=1 → theta^-0.5
        let expect0 = (1.0f64 * 10000.0f64.powf(0.0)).cos() as f32;
        let expect1 = (1.0f64 * 10000.0f64.powf(-0.5)).cos() as f32;
        assert_close(cos[4], expect0, 1e-6, "pos1 j0");
        assert_close(cos[5], expect1, 1e-6, "pos1 j1");
    }

    #[test]
    fn select_indices_text_matches_explicit_tables() {
        let cfg = cfg_small();
        let n = 8usize;
        let mut q = vec![0.0f32; n * cfg.idx_heads * cfg.idx_dim];
        let mut k = vec![0.0f32; n * cfg.idx_dim];
        for (i, slot) in q.iter_mut().enumerate() {
            *slot = ((i * 7 % 13) as f32 - 6.0) * 0.1;
        }
        for (i, slot) in k.iter_mut().enumerate() {
            *slot = ((i * 5 % 11) as f32 - 5.0) * 0.1;
        }
        let w = [0.0f32; 4];
        let positions: Vec<i32> = (0..n as i32).collect();
        let (cos, sin) = text_rope_tables(&positions, 1e6, cfg.rotary_dim).expect("rope");
        let a = select_indices(&cfg, &q, &k, &w, &cos, &sin, n).expect("select");
        let b = select_indices_text(&cfg, &q, &k, &w, &positions, 1e6, n).expect("select text");
        assert_eq!(a, b);
    }

    // ---- 错误路径 ----

    #[test]
    fn rejects_wrong_shapes() {
        let cfg = cfg_small();
        let n = 4usize;
        let q = vec![0.0f32; n * cfg.idx_heads * cfg.idx_dim];
        let k = vec![0.0f32; n * cfg.idx_dim];
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3], 1e6, 2).expect("rope");

        assert!(select_indices(&cfg, &q[..q.len() - 1], &k, &w, &cos, &sin, n).is_err());
        assert!(select_indices(&cfg, &q, &k[..k.len() - 1], &w, &cos, &sin, n).is_err());
        assert!(select_indices(&cfg, &q, &k, &w[..3], &cos, &sin, n).is_err());
        assert!(select_indices(&cfg, &q, &k, &w, &cos[..cos.len() - 1], &sin, n).is_err());
        assert!(select_indices(&cfg, &q, &k, &w, &cos, &sin, n + 1).is_err());
    }

    #[test]
    fn rejects_non_causal_and_empty_selection() {
        let n = 2usize;
        let (heads, kv_heads, dim) = (1usize, 1usize, 2usize);
        let q = vec![0.0f32; n * heads * dim];
        let k = vec![0.0f32; n * kv_heads * dim];
        let v = vec![0.0f32; n * kv_heads * dim];
        let gate = vec![0.0f32; n * heads * dim];

        // 非因果：t=0 选了 token 1
        let bad = selection_from(&[&[1], &[0]]);
        let err = sparse_attention(&q, &k, &v, &gate, &bad, heads, kv_heads, dim)
            .expect_err("必须拒非因果");
        assert!(err.to_string().contains("非因果"), "{err}");

        // 空选择
        let empty = selection_from(&[&[-1], &[0]]);
        let err = sparse_attention(&q, &k, &v, &gate, &empty, heads, kv_heads, dim)
            .expect_err("必须拒空选择");
        assert!(err.to_string().contains("没有任何可见 token"), "{err}");
    }

    #[test]
    fn rejects_bad_attention_shapes() {
        let (n, heads, kv_heads, dim) = (2usize, 2usize, 2usize, 2usize);
        let q = vec![0.0f32; n * heads * dim];
        let k = vec![0.0f32; n * kv_heads * dim];
        let v = vec![0.0f32; n * kv_heads * dim];
        let gate = vec![0.0f32; n * heads * dim];
        let sel = selection_from(&[&[0, -1], &[0, 1]]);

        assert!(
            sparse_attention(&q[..q.len() - 1], &k, &v, &gate, &sel, heads, kv_heads, dim).is_err()
        );
        assert!(
            sparse_attention(&q, &k[..k.len() - 1], &v, &gate, &sel, heads, kv_heads, dim).is_err()
        );
        assert!(
            sparse_attention(&q, &k, &v[..v.len() - 1], &gate, &sel, heads, kv_heads, dim).is_err()
        );
        assert!(sparse_attention(
            &q,
            &k,
            &v,
            &gate[..gate.len() - 1],
            &sel,
            heads,
            kv_heads,
            dim
        )
        .is_err());
        assert!(sparse_attention(&q, &k, &v, &gate, &sel, 3, 2, dim).is_err()); // 3 % 2 != 0
    }

    #[test]
    fn real_geometry_budget_boundary() {
        // 真几何（budget 2048 / compress 4 / 513 groups），只测 top-k/展开/tail 的边界，
        // 不做 dot product，保持测试秒级。
        let cfg = QsaIndexerCfg::qwen4_35b_a3b();
        let n = 2052usize; // 513 个完整 group，t=2051 时 visible=513 > 512
        let n_groups = n / cfg.compress;
        let mut scores = vec![f32::NEG_INFINITY; n * n_groups];
        for t in 0..n {
            let visible = (t + 1) / cfg.compress;
            for g in 0..visible {
                scores[t * n_groups + g] = 0.0; // 全平局 ⇒ 稳定选小组号
            }
        }
        let sel = select_from_scores(&cfg, &scores, n).expect("select");
        assert_eq!(sel.width, 2051);
        assert_eq!(sel.valid[3], 4);
        assert_eq!(sel.valid[2047], 2048); // 512 group 全部入选，tail 空
        assert_eq!(sel.valid[2048], 2049); // + tail token 2048
        assert_eq!(sel.valid[2049], 2050);
        assert_eq!(sel.valid[2050], 2051); // 512 group + 3 tail
        assert_eq!(sel.valid[2051], 2048); // 513 group 竞争，稳定丢 group 512
        let row = sel.row(2050).expect("row");
        assert_eq!(&row[2048..2051], &[2048, 2049, 2050]);
        let row = sel.row(2051).expect("row");
        assert_eq!(row[0], 0);
        assert_eq!(row[2047], 2047);
        assert_eq!(row[2048], -1);
        assert_eq!(row[2050], -1);
    }

    #[test]
    fn cache_tail_and_group_counts() {
        let cfg = cfg_small();
        let w = [0.0f32; 4];
        let mut cache = QsaGroupCache::new(cfg, &w).expect("cache");
        assert!(cache.select_next(&[0.0; 4]).is_err(), "空 cache 必须拒选");
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5, 6, 7], 1e6, 2).expect("rope");
        for t in 0..8 {
            cache
                .push_token(
                    &[0.0f32; 4],
                    &cos[t * 2..(t + 1) * 2],
                    &sin[t * 2..(t + 1) * 2],
                )
                .expect("push");
            assert_eq!(cache.n_tokens(), t + 1);
            assert_eq!(cache.group_count(), (t + 1) / 4);
            assert_eq!(cache.tail_len(), (t + 1) % 4);
        }
        assert_eq!(cache.group_keys().len(), 2 * 4);
        assert!(cache.tail_raw().is_empty());
    }

    #[test]
    fn incremental_cache_matches_batch() {
        let cfg = cfg_small();
        let n = 8usize;
        let q_stride = cfg.idx_heads * cfg.idx_dim;
        let mut q = vec![0.0f32; n * q_stride];
        let mut k = vec![0.0f32; n * cfg.idx_dim];
        for (i, slot) in q.iter_mut().enumerate() {
            *slot = ((i * 7 % 13) as f32 - 6.0) * 0.1;
        }
        for (i, slot) in k.iter_mut().enumerate() {
            *slot = ((i * 5 % 11) as f32 - 5.0) * 0.1;
        }
        let w = [0.0f32; 4];
        let (cos, sin) = text_rope_tables(&[0, 1, 2, 3, 4, 5, 6, 7], 1e6, 2).expect("rope");

        // 全量 prefill cache 的 group_keys 必须与 batch 压缩逐位一致
        let cache = QsaGroupCache::from_prefill(cfg, &k, &w, &cos, &sin, n).expect("prefill");
        let batch_keys = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("batch keys");
        close(cache.group_keys(), &batch_keys, 0.0, "cache group_keys");
        assert_eq!(cache.group_count(), 2);
        assert_eq!(cache.tail_len(), 0);

        // 每个前缀的 decode 选择必须与 batch select_indices 的对应行一致
        for t in 0..n {
            let mut c = QsaGroupCache::new(cfg, &w).expect("cache");
            for j in 0..=t {
                c.push_token(
                    &k[j * cfg.idx_dim..(j + 1) * cfg.idx_dim],
                    &cos[j * cfg.rotary_dim..(j + 1) * cfg.rotary_dim],
                    &sin[j * cfg.rotary_dim..(j + 1) * cfg.rotary_dim],
                )
                .expect("push");
            }
            let got = c
                .select_next(&q[t * q_stride..(t + 1) * q_stride])
                .expect("select_next");
            let batch = select_indices(
                &cfg,
                &q[..(t + 1) * q_stride],
                &k[..(t + 1) * cfg.idx_dim],
                &w,
                &cos[..(t + 1) * cfg.rotary_dim],
                &sin[..(t + 1) * cfg.rotary_dim],
                t + 1,
            )
            .expect("batch");
            assert_eq!(got.indices, batch.row(t).expect("row"), "t={t}");
            assert_eq!(got.valid[0], batch.valid[t], "t={t}");
        }
    }

    #[test]
    fn cache_rejects_bad_shapes() {
        let cfg = cfg_small();
        assert!(QsaGroupCache::new(cfg, &[0.0; 3]).is_err());
        let mut cache = QsaGroupCache::new(cfg, &[0.0; 4]).expect("cache");
        assert!(cache.push_token(&[0.0; 3], &[0.0; 2], &[0.0; 2]).is_err());
        assert!(cache.push_token(&[0.0; 4], &[0.0; 1], &[0.0; 2]).is_err());
        assert!(cache.push_token(&[0.0; 4], &[0.0; 2], &[0.0; 1]).is_err());
        assert!(
            QsaGroupCache::from_prefill(cfg, &[0.0; 3], &[0.0; 4], &[0.0; 2], &[0.0; 2], 1)
                .is_err()
        );
    }

    #[test]
    fn real_geometry_decode_cache() {
        // 真几何 + 真 token 数：验证 decode cache 的 group/tail 边界与行宽。
        let cfg = QsaIndexerCfg::qwen4_35b_a3b();
        let n = 2052usize; // 513 个完整 group
        let q = vec![0.0f32; cfg.idx_heads * cfg.idx_dim];
        let k = vec![0.0f32; n * cfg.idx_dim];
        let w = vec![0.0f32; cfg.idx_dim];
        let positions: Vec<i32> = (0..n as i32).collect();
        let (cos, sin) = text_rope_tables(&positions, 1e6, cfg.rotary_dim).expect("rope");

        let cache = QsaGroupCache::from_prefill(cfg, &k, &w, &cos, &sin, n).expect("prefill");
        assert_eq!(cache.group_count(), 513);
        assert_eq!(cache.tail_len(), 0);
        let sel = cache.select_next(&q).expect("select");
        assert_eq!(sel.width, 2051);
        assert_eq!(
            sel.valid[0], 2048,
            "513 group 竞争，top-512 只出 2048 token"
        );
        assert_eq!(sel.indices[0], 0);
        assert_eq!(sel.indices[2047], 2047);
        assert_eq!(sel.indices[2048], -1);

        // 2051 token = 512 完整 group + 3 tail
        let n2 = 2051usize;
        let cache2 = QsaGroupCache::from_prefill(
            cfg,
            &k[..n2 * cfg.idx_dim],
            &w,
            &cos[..n2 * cfg.rotary_dim],
            &sin[..n2 * cfg.rotary_dim],
            n2,
        )
        .expect("prefill2");
        assert_eq!(cache2.group_count(), 512);
        assert_eq!(cache2.tail_len(), 3);
        let sel2 = cache2.select_next(&q).expect("select2");
        assert_eq!(sel2.valid[0], 2051);
        assert_eq!(&sel2.indices[2048..2051], &[2048, 2049, 2050]);
    }

    // ---- paged metadata / ring / compressed slot ----

    fn pg() -> QsaPagedCfg {
        QsaPagedCfg::qwen4()
    }

    #[test]
    fn paged_meta_decode_boundary() {
        let m = build_qsa_meta(pg(), &[0], &[3], &[4], &[0, 1], &[5, -1, -1, -1], 4).expect("meta");
        assert_eq!(m.tokens.len(), 1);
        let t = m.tokens[0];
        assert_eq!(t.request, 0);
        assert_eq!(t.logical_pos, 3);
        assert_eq!(t.visible_groups, 1);
        assert_eq!(t.ring_slot, 3); // 0*8 + 3
        assert_eq!(t.comp_slot, 40); // 5*8 + 0
        assert_eq!(
            m.k_work,
            vec![QsaKWork {
                request: 0,
                local_index: 0,
                group: 0
            }]
        );
    }

    #[test]
    fn paged_meta_decode_nonboundary() {
        let m = build_qsa_meta(pg(), &[0], &[4], &[5], &[0, 1], &[5, -1, -1, -1], 4).expect("meta");
        let t = m.tokens[0];
        assert_eq!(t.visible_groups, 1);
        assert_eq!(t.ring_slot, 4);
        assert_eq!(t.comp_slot, -1, "非 group 边界不写 compressed");
        assert_eq!(m.k_work[0].group, -1, "只保存 raw 后缀");
    }

    #[test]
    fn paged_meta_prefill_tail_and_page_crossing() {
        // T=5, seq_len=36, chunk_start=31, positions 31..35
        let positions = [31i32, 32, 33, 34, 35];
        let block = [5, 9, -1, -1];
        let m = build_qsa_meta(pg(), &[0; 5], &positions, &[36], &[0, 5], &block, 4).expect("meta");
        let t31 = m.tokens[0];
        assert_eq!(t31.visible_groups, 8); // (31+1)/4 = 8
        assert_eq!(t31.ring_slot, 31 % 8);
        assert_eq!(t31.comp_slot, 5 * 8 + 7); // cpos=7, page 0
        let t35 = m.tokens[4];
        assert_eq!(t35.visible_groups, 9);
        assert_eq!(t35.comp_slot, (9 * 8)); // cpos=8, page 1
        assert_eq!(m.k_work.len(), 2);
        assert_eq!(m.k_work[0].group, 7);
        assert_eq!(m.k_work[1].group, 8);
    }

    #[test]
    fn paged_meta_ring_keeps_only_request_suffix() {
        let n = 1024usize;
        let positions: Vec<i32> = (0..n as i32).collect();
        let block: Vec<i32> = (0..32).collect(); // 32 页，物理块 = 逻辑块
        let m =
            build_qsa_meta(pg(), &vec![0; n], &positions, &[n], &[0, n], &block, 32).expect("meta");
        assert_eq!(m.tokens[0].ring_slot, -1);
        assert_eq!(m.tokens[1015].ring_slot, -1);
        for pos in 1016..1024 {
            assert_eq!(m.tokens[pos].ring_slot, (pos % 8) as i32);
        }
        // 边界 group 的 comp_slot = cpos（物理块=逻辑块时）
        assert_eq!(m.tokens[3].comp_slot, 0);
        assert_eq!(m.tokens[7].comp_slot, 1);
        assert_eq!(m.tokens[1023].comp_slot, 255);
        assert_eq!(m.tokens[2].comp_slot, -1);
        // k_work: 整段 prefill 的 256 个 group
        assert_eq!(m.k_work.len(), 256);
        assert_eq!(m.k_work[0].group, 0);
        assert_eq!(m.k_work[255].group, 255);
    }

    #[test]
    fn paged_meta_multi_request_does_not_collide() {
        // req0: seq 4, 1 decode token pos 3; req1: seq 8, 1 decode pos 7
        let block = [5, -1, 7, -1];
        let m =
            build_qsa_meta(pg(), &[0, 1], &[3, 7], &[4, 8], &[0, 1, 2], &block, 2).expect("meta");
        assert_eq!(m.tokens[0].ring_slot, 3);
        assert_eq!(m.tokens[1].ring_slot, 8 + 7);
        assert_eq!(m.tokens[0].comp_slot, 5 * 8);
        assert_eq!(m.tokens[1].comp_slot, 7 * 8 + 1); // cpos=7 -> page 0, row 1
        assert_eq!(m.k_work.len(), 2);
        assert_eq!(m.k_work[0].request, 0);
        assert_eq!(m.k_work[1].request, 1);
    }

    #[test]
    fn paged_meta_invalid_block_writes_nothing() {
        let m =
            build_qsa_meta(pg(), &[0], &[3], &[4], &[0, 1], &[-1, -1, -1, -1], 4).expect("meta");
        assert_eq!(m.tokens[0].comp_slot, -1);
    }

    #[test]
    fn paged_meta_rejects_bad_position_and_bad_request() {
        // position 与 seq_len/query_start_loc 推导不一致
        assert!(build_qsa_meta(pg(), &[0], &[2], &[4], &[0, 1], &[5, -1, -1, -1], 4).is_err());
        // request 越界
        assert!(build_qsa_meta(pg(), &[1], &[0], &[4], &[0, 1], &[5, -1, -1, -1], 4).is_err());
        // query_start_loc 不单调
        assert!(build_qsa_meta(
            pg(),
            &[0, 0],
            &[0, 1],
            &[4],
            &[0, 2, 1],
            &[5, -1, -1, -1],
            4
        )
        .is_err());
    }

    #[test]
    fn paged_meta_full_prefill_kwork_matches_groups() {
        let n = 16usize;
        let positions: Vec<i32> = (0..n as i32).collect();
        let m =
            build_qsa_meta(pg(), &vec![0; n], &positions, &[n], &[0, n], &[1, 2], 2).expect("meta");
        assert_eq!(m.k_work.len(), 4);
        let groups: Vec<i32> = m.k_work.iter().map(|w| w.group).collect();
        assert_eq!(groups, vec![0, 1, 2, 3]);
    }

    #[test]
    fn paged_meta_compressed_slots_roundtrip_with_noncontiguous_pages() {
        // 1024 token / 256 group / 32 页；物理块故意非连续。
        let n = 1024usize;
        let idx_cfg = QsaIndexerCfg {
            idx_heads: 1,
            idx_kv_heads: 1,
            idx_dim: 4,
            compress: 4,
            budget: 8,
            rotary_dim: 2,
            rms_eps: 1e-6,
        };
        let mut k = vec![0.0f32; n * 4];
        for (i, slot) in k.iter_mut().enumerate() {
            *slot = ((i * 7 % 13) as f32 - 6.0) * 0.1;
        }
        let w = [0.0f32; 4];
        let (cos, sin) =
            text_rope_tables(&(0..n as i32).collect::<Vec<_>>(), 1e6, 2).expect("rope");
        let group_keys = compress_group_keys(&idx_cfg, &k, &w, &cos, &sin, n).expect("compress");

        let pg = QsaPagedCfg::qwen4();
        let max_blocks = 32usize;
        let block_table: Vec<i32> = (0..max_blocks).map(|i| 100 + (i as i32) * 3).collect();
        let positions: Vec<i32> = (0..n as i32).collect();
        let meta = build_qsa_meta(
            pg,
            &vec![0; n],
            &positions,
            &[n],
            &[0, n],
            &block_table,
            max_blocks,
        )
        .expect("meta");

        // 逐 boundary token 写 paged compressed cache
        let mut paged = vec![f32::NAN; 256 * pg.states_per_block() * 4];
        for (t, tm) in meta.tokens.iter().enumerate() {
            if tm.comp_slot < 0 {
                continue;
            }
            let g = t / pg.compress;
            let dst = tm.comp_slot as usize * 4;
            paged[dst..dst + 4].copy_from_slice(&group_keys[g * 4..(g + 1) * 4]);
        }
        // 按 block table 反查，逻辑 group 顺序与连续 group_keys 逐元素一致
        for g in 0..(n / pg.compress) {
            let pb = block_table[g / pg.states_per_block()] as usize;
            let slot = pb * pg.states_per_block() + (g % pg.states_per_block());
            assert_eq!(
                &paged[slot * 4..slot * 4 + 4],
                &group_keys[g * 4..(g + 1) * 4],
                "group {g} slot roundtrip"
            );
        }
    }

    #[test]
    fn paged_meta_ring_slots_roundtrip() {
        // ring 只保留请求末尾 8 个 token；按 slot 写回后逐行可读。
        let n = 1024usize;
        let mut k = vec![0.0f32; n * 4];
        for (i, slot) in k.iter_mut().enumerate() {
            *slot = ((i * 11 % 17) as f32 - 8.0) * 0.05;
        }
        let positions: Vec<i32> = (0..n as i32).collect();
        let block = vec![3i32; 32];
        let meta =
            build_qsa_meta(pg(), &vec![0; n], &positions, &[n], &[0, n], &block, 32).expect("meta");
        let mut ring = vec![f32::NAN; pg().ring_size * 4];
        for t in (n - pg().ring_size)..n {
            let slot = meta.tokens[t].ring_slot;
            assert!(slot >= 0, "tail token {t} 应有 ring slot");
            let dst = slot as usize * 4;
            ring[dst..dst + 4].copy_from_slice(&k[t * 4..(t + 1) * 4]);
        }
        for t in (n - pg().ring_size)..n {
            let slot = meta.tokens[t].ring_slot as usize;
            assert_eq!(
                &ring[slot * 4..slot * 4 + 4],
                &k[t * 4..(t + 1) * 4],
                "token {t} ring roundtrip"
            );
        }
    }

    // ---- HF 5.26 tiny-config golden（src/layers/qwen4/qsa/golden.py 生成）----

    fn flat_f32(v: &serde_json::Value) -> Vec<f32> {
        fn rec(v: &serde_json::Value, out: &mut Vec<f32>) {
            match v {
                serde_json::Value::Array(a) => a.iter().for_each(|x| rec(x, out)),
                serde_json::Value::Number(n) => {
                    out.push(n.as_f64().expect("golden: number") as f32)
                }
                other => panic!("golden: 期望数字/数组，得到 {other:?}"),
            }
        }
        let mut out = Vec::new();
        rec(v, &mut out);
        out
    }

    fn flat_i32(v: &serde_json::Value) -> Vec<i32> {
        fn rec(v: &serde_json::Value, out: &mut Vec<i32>) {
            match v {
                serde_json::Value::Array(a) => a.iter().for_each(|x| rec(x, out)),
                serde_json::Value::Number(n) => {
                    out.push(n.as_i64().expect("golden: integer") as i32)
                }
                other => panic!("golden: 期望整数/数组，得到 {other:?}"),
            }
        }
        let mut out = Vec::new();
        rec(v, &mut out);
        out
    }

    fn close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
        assert_eq!(actual.len(), expected.len(), "{what}: 长度");
        for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "{what}[{i}]: actual={a} expected={e} tol={tol}"
            );
        }
    }

    fn golden_cfg(v: &serde_json::Value) -> QsaIndexerCfg {
        QsaIndexerCfg {
            idx_heads: v["cfg"]["idx_heads"].as_u64().expect("idx_heads") as usize,
            idx_kv_heads: v["cfg"]["idx_kv_heads"].as_u64().expect("idx_kv") as usize,
            idx_dim: v["cfg"]["idx_dim"].as_u64().expect("idx_dim") as usize,
            compress: v["cfg"]["compress"].as_u64().expect("compress") as usize,
            budget: v["cfg"]["budget"].as_u64().expect("budget") as usize,
            rotary_dim: v["cfg"]["rotary_dim"].as_u64().expect("rotary") as usize,
            rms_eps: v["cfg"]["rms_eps"].as_f64().expect("eps") as f32,
        }
    }

    /// HF 5.26 tiny-config oracle（生成物**不入库**；缺文件则 skip）。
    ///
    /// 生成：`crates/models/src/layers/qwen4/qsa/golden.py`（见该文件头注）。
    /// 生成产物与脚本**同目录**：`crates/models/src/layers/qwen4/qsa/golden.json`。
    #[test]
    fn hf_tiny_golden_indexer() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/layers/qwen4/qsa/golden.json");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            owl_shared::testkit::report::skip(
                "qwen4_qsa_golden.json 不在（生成物不入库；先跑 src/layers/qwen4/qsa/golden.py）",
            );
            return;
        };
        let v: serde_json::Value = serde_json::from_str(&raw).expect("golden json");
        let cfg = golden_cfg(&v);
        let n = v["n_tokens"].as_u64().expect("n_tokens") as usize;
        let q = flat_f32(&v["q_idx"]);
        let k = flat_f32(&v["k_idx"]);
        let w = flat_f32(&v["k_norm_weight"]);
        let cos = flat_f32(&v["cos"]);
        let sin = flat_f32(&v["sin"]);

        // group 压缩（mean → k_layernorm → group 首 token RoPE）
        let g = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("compress");
        close(&g, &flat_f32(&v["group_keys"]), 2e-5, "group_keys");

        // 打分：只比较可见 group；不可见必须是 -inf
        let scores = index_scores(&cfg, &q, &g, n).expect("scores");
        let golden = flat_f32(&v["scores"]);
        let n_groups = n / cfg.compress;
        for t in 0..n {
            let visible = (t + 1) / cfg.compress;
            for gr in 0..n_groups {
                let got = scores[t * n_groups + gr];
                if gr < visible {
                    let exp = golden[t * n_groups + gr];
                    assert!(
                        (got - exp).abs() <= 2e-5,
                        "score[t={t},g={gr}]: actual={got} expected={exp}"
                    );
                } else {
                    assert_eq!(got, f32::NEG_INFINITY, "t={t} g={gr} 不可见应为 -inf");
                }
            }
        }

        // 选择：逐字节（HF tiny config 没有平局）
        let sel = select_indices(&cfg, &q, &k, &w, &cos, &sin, n).expect("select");
        let golden_sel = flat_i32(&v["selection"]);
        assert_eq!(sel.indices, golden_sel);
        let golden_valid: Vec<u32> = (0..n)
            .map(|t| {
                golden_sel[t * sel.width..(t + 1) * sel.width]
                    .iter()
                    .filter(|&&x| x >= 0)
                    .count() as u32
            })
            .collect();
        assert_eq!(sel.valid, golden_valid);
    }

    /// 真实尺寸 GPU fixture（`crates/models/src/layers/qwen4/qsa/kernel_case.json`，可选门）。
    /// 设置 `OWL_QSA_KERNEL_CASE` 指向文件时启用；默认不读 9 MB 文件。
    #[test]
    fn hf_real_dims_kernel_case() {
        let Ok(path) = std::env::var("OWL_QSA_KERNEL_CASE") else {
            return;
        };
        let raw = std::fs::read_to_string(&path).expect("read kernel case");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("kernel case json");
        let cfg = golden_cfg(&v);
        let n = v["n_tokens"].as_u64().expect("n_tokens") as usize;
        let q = flat_f32(&v["q_idx"]);
        let k = flat_f32(&v["k_idx"]);
        let w = flat_f32(&v["k_norm_weight"]);
        let cos = flat_f32(&v["cos"]);
        let sin = flat_f32(&v["sin"]);

        let g = compress_group_keys(&cfg, &k, &w, &cos, &sin, n).expect("compress");
        close(&g, &flat_f32(&v["group_keys"]), 1e-4, "group_keys");

        let scores = index_scores(&cfg, &q, &g, n).expect("scores");
        let golden = flat_f32(&v["scores"]);
        let n_groups = n / cfg.compress;
        for t in 0..n {
            let visible = (t + 1) / cfg.compress;
            for gr in 0..n_groups {
                let got = scores[t * n_groups + gr];
                if gr < visible {
                    let exp = golden[t * n_groups + gr];
                    assert!(
                        (got - exp).abs() <= 2e-3,
                        "score[t={t},g={gr}]: actual={got} expected={exp}"
                    );
                } else {
                    assert_eq!(got, f32::NEG_INFINITY, "t={t} g={gr} 不可见应为 -inf");
                }
            }
        }

        let sel = select_indices(&cfg, &q, &k, &w, &cos, &sin, n).expect("select");
        assert_eq!(sel.indices, flat_i32(&v["selection"]), "selection");
        let golden_valid: Vec<u32> = (0..n)
            .map(|t| {
                sel.indices[t * sel.width..(t + 1) * sel.width]
                    .iter()
                    .filter(|&&x| x >= 0)
                    .count() as u32
            })
            .collect();
        assert_eq!(sel.valid, golden_valid);

        let aq = flat_f32(&v["attention"]["q"]);
        let ak = flat_f32(&v["attention"]["k"]);
        let av = flat_f32(&v["attention"]["v"]);
        let gate = flat_f32(&v["attention"]["gate"]);
        let out = sparse_attention(
            &aq,
            &ak,
            &av,
            &gate,
            &sel,
            v["cfg"]["n_heads"].as_u64().expect("n_heads") as usize,
            v["cfg"]["n_kv_heads"].as_u64().expect("n_kv") as usize,
            v["cfg"]["head_dim"].as_u64().expect("head_dim") as usize,
        )
        .expect("attn");
        close(
            &out,
            &flat_f32(&v["attention"]["out"]),
            2e-3,
            "attention out",
        );
    }

    /// 同上；生成物不入库，缺文件则 skip。
    #[test]
    fn hf_tiny_golden_attention() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/layers/qwen4/qsa/golden.json");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            owl_shared::testkit::report::skip(
                "qwen4_qsa_golden.json 不在（生成物不入库；先跑 src/layers/qwen4/qsa/golden.py）",
            );
            return;
        };
        let v: serde_json::Value = serde_json::from_str(&raw).expect("golden json");
        let n = v["n_tokens"].as_u64().expect("n_tokens") as usize;
        let sel = flat_i32(&v["selection"]);
        let width = sel.len() / n;
        let valid: Vec<u32> = (0..n)
            .map(|t| {
                sel[t * width..(t + 1) * width]
                    .iter()
                    .filter(|&&x| x >= 0)
                    .count() as u32
            })
            .collect();
        let selection = QsaSelection {
            width,
            indices: sel,
            valid,
        };

        let q = flat_f32(&v["attention"]["q"]);
        let k = flat_f32(&v["attention"]["k"]);
        let vv = flat_f32(&v["attention"]["v"]);
        let gate = flat_f32(&v["attention"]["gate"]);
        let out = sparse_attention(&q, &k, &vv, &gate, &selection, 4, 2, 8).expect("attn");
        close(
            &out,
            &flat_f32(&v["attention"]["out"]),
            2e-4,
            "attention out",
        );
    }
}
