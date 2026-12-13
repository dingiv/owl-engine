//! Qwen4 QSA paged-KV metadata：**D1（纯 CPU 公式 + 对拍）**。
//!
//! 对齐 `roadmap.local/qwen4-qsa-decode-paged-research.md` 的 vLLM 路线：
//!
//! - **raw ring**：每请求固定 `ring_size` 个 slot，只保留序列末尾
//!   `ring_size` 个 token；`slot = seq*ring_size + pos%ring_size`。
//! - **compressed paged**：每个完整 4-token group 一行，复用主 KV 的
//!   block table；主 block 32 token = 8 个 group：
//!   `logical_block = pos/32`，`slot = phys_block*8 + (pos/4)%8`。
//! - 只在 group 边界 `(pos+1)%4 == 0` 写 compressed。
//!
//! 本文件只产出 metadata（token→req / logical pos / visible groups /
//! ring/comp slot / k_work），不建 TensorOps、不碰 GPU；D2 的 prepare 核
//! 消费这些表。
//!
//! **对齐前提（D1）**：prefill query block 的长度按 `compress=4` 对齐时，
//! 组边界不会跨 chunk；若上层允许非 4 对齐的 chunk，D2 需要额外携带上一
//! chunk 的 raw tail（不能只依赖本 chunk 末尾的 ring 行）。
//!
//! 错误语义：所有输入/页表/越界问题返回 [`QsaPagedError`]，不做 panic；
//! 内部不会静默取 0 号页。

use std::fmt;

/// 空槽哨兵（ring/compressed 均用）。
pub const PAD_SLOT: u32 = u32::MAX;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaPagedError {
    message: String,
}

impl QsaPagedError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for QsaPagedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QsaPagedError {}

pub type QsaPagedResult<T> = Result<T, QsaPagedError>;

/// owl 主 KV 的块几何 + QSA indexer 的 ring。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaPagedCfg {
    /// 主 KV 每块 token 数（owl `TOKENS_PER_BLOCK=32`）。
    pub tokens_per_block: usize,
    /// QSA compress ratio（Qwen4 = 4）。
    pub compress: usize,
    /// raw key ring 容量（vLLM 典型 8；无 spec 时也取 8 对齐）。
    pub ring_size: usize,
}

impl Default for QsaPagedCfg {
    fn default() -> Self {
        Self {
            tokens_per_block: 32,
            compress: 4,
            ring_size: 8,
        }
    }
}

impl QsaPagedCfg {
    /// 主 KV 一块里能放几个 compressed group row。
    pub fn states_per_block(&self) -> usize {
        self.tokens_per_block / self.compress
    }

    pub fn validate(&self) -> QsaPagedResult<()> {
        if self.tokens_per_block == 0 || self.compress == 0 || self.ring_size == 0 {
            return Err(QsaPagedError::new(
                "QsaPagedCfg: tokens_per_block/compress/ring_size 必须 > 0",
            ));
        }
        if !self.tokens_per_block.is_multiple_of(self.compress) {
            return Err(QsaPagedError::new(format!(
                "QsaPagedCfg: tokens_per_block {} 不能被 compress {} 整除",
                self.tokens_per_block, self.compress
            )));
        }
        Ok(())
    }
}

/// 一个已完成的 group（供 prepare 核压缩）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaKWork {
    /// 请求号。
    pub seq: u32,
    /// group 号 = `pos / compress`（从 0 开始）。
    pub group: u32,
    /// packed token 下标（group 边界 token）。
    pub token: u32,
    /// compressed cache 的物理 slot（D1 已按 block table 算好）。
    pub slot: u32,
}

/// 一个 packed query block 的 QSA metadata。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaPagedMeta {
    /// `[T]` 每 token 属于哪个请求。
    pub token_to_req: Vec<u32>,
    /// `[T]` 原始未压缩序列位置（含 prefix）。
    pub logical_positions: Vec<u32>,
    /// `[T]` 每个 query 可见的完整 group 数（上界）。
    pub visible_groups: Vec<u32>,
    /// `[T]` raw ring slot；非末尾 ring_size 行 / 越界 = `PAD_SLOT`。
    pub ring_slots: Vec<u32>,
    /// `[T]` compressed group slot；非 group 边界 / 无页 = `PAD_SLOT`。
    pub comp_slots: Vec<u32>,
    /// 本 query block 完成的 group（每个边界一项）。
    pub k_work: Vec<QsaKWork>,
    /// `[S]` 每个请求的总长（含 prefix）。
    pub seq_lens: Vec<u32>,
    /// `[S]` 本 query block 的逻辑起点（`seq_len - query_len`）。
    pub seq_base: Vec<u32>,
    /// `[S+1]` packed token 起点。
    pub query_start: Vec<u32>,
}

/// group 内当前 open tail 的起点/长度（0..compress-1）。
///
/// `pos` 是 query token 的逻辑位置；`complete=(pos+1)/compress`。
pub fn open_group_tail(pos: u32, compress: usize) -> QsaPagedResult<(u32, u32)> {
    if compress == 0 {
        return Err(QsaPagedError::new("open_group_tail: compress 必须 > 0"));
    }
    let complete = (pos as u64 + 1) / compress as u64;
    let start = complete * compress as u64;
    let count = (pos as u64 + 1) - start;
    if start > u32::MAX as u64 || count > u32::MAX as u64 {
        return Err(QsaPagedError::new("open_group_tail: 计数溢出"));
    }
    Ok((start as u32, count as u32))
}

/// 构建一个 packed query block 的 metadata。
///
/// - `seq_lens[s]` = 请求 s 的**总长（含 prefix）**；
/// - `query_start` = `[S+1]` packed token 范围；第 s 段长度 = 本次 query 数；
/// - `block_tables` = `[S, block_stride]` 的 f32 物理块号（owl 现布局）。
///
/// 逻辑位置 = `seq_len - q_len + local`（vLLM 同式）。
pub fn build_metadata(
    cfg: QsaPagedCfg,
    seq_lens: &[usize],
    query_start: &[usize],
    block_tables: &[f32],
    block_stride: usize,
) -> QsaPagedResult<QsaPagedMeta> {
    cfg.validate()?;
    if query_start.len() != seq_lens.len() + 1 {
        return Err(QsaPagedError::new(format!(
            "QSA metadata: query_start {} 必须是 S+1={}",
            query_start.len(),
            seq_lens.len() + 1
        )));
    }
    if query_start.first().copied().unwrap_or(0) != 0 {
        return Err(QsaPagedError::new("QSA metadata: query_start[0] 必须为 0"));
    }
    for w in query_start.windows(2) {
        if w[1] < w[0] {
            return Err(QsaPagedError::new("QSA metadata: query_start 必须单调"));
        }
    }
    let total_tokens = *query_start.last().unwrap_or(&0);
    if total_tokens > u32::MAX as usize {
        return Err(QsaPagedError::new("QSA metadata: total_tokens 超过 u32"));
    }
    if block_stride == 0 {
        return Err(QsaPagedError::new("QSA metadata: block_stride 必须 > 0"));
    }
    let need_bt = seq_lens
        .len()
        .checked_mul(block_stride)
        .ok_or_else(|| QsaPagedError::new("QSA metadata: block table 长度溢出"))?;
    if block_tables.len() < need_bt {
        return Err(QsaPagedError::new(format!(
            "QSA metadata: block_tables {} < S×stride {}",
            block_tables.len(),
            need_bt
        )));
    }

    let mut token_to_req = vec![0u32; total_tokens];
    let mut logical_positions = vec![0u32; total_tokens];
    let mut visible_groups = vec![0u32; total_tokens];
    let mut ring_slots = vec![PAD_SLOT; total_tokens];
    let mut comp_slots = vec![PAD_SLOT; total_tokens];
    let mut k_work = Vec::new();
    let mut seq_base = Vec::with_capacity(seq_lens.len());
    let states = cfg.states_per_block();

    for (s, &seq_len) in seq_lens.iter().enumerate() {
        if s > u32::MAX as usize {
            return Err(QsaPagedError::new("QSA metadata: seq id 超过 u32"));
        }
        let start = query_start[s];
        let end = query_start[s + 1];
        let q_len = end - start;
        if seq_len < q_len {
            return Err(QsaPagedError::new(format!(
                "QSA metadata: seq {s} len {seq_len} < query_len {q_len}"
            )));
        }
        let base = seq_len - q_len;
        if seq_len > u32::MAX as usize || base > u32::MAX as usize {
            return Err(QsaPagedError::new("QSA metadata: 序列位置超过 u32"));
        }
        seq_base.push(base as u32);
        for local in 0..q_len {
            let t = start + local;
            let pos = base + local;
            token_to_req[t] = s as u32;
            logical_positions[t] = pos as u32;
            visible_groups[t] =
                (((pos + 1) / cfg.compress) as u32).min((seq_len / cfg.compress) as u32);

            // raw ring：只保留请求末尾 ring_size 个 token。
            if pos + cfg.ring_size >= seq_len {
                let slot = (s as u64)
                    .checked_mul(cfg.ring_size as u64)
                    .and_then(|v| v.checked_add((pos % cfg.ring_size) as u64))
                    .ok_or_else(|| QsaPagedError::new("QSA metadata: ring slot 溢出"))?;
                if slot > u32::MAX as u64 {
                    return Err(QsaPagedError::new("QSA metadata: ring slot 超过 u32"));
                }
                ring_slots[t] = slot as u32;
            }

            // compressed：只在完整 group 边界写。
            if (pos + 1) % cfg.compress == 0 {
                let cpos = pos / cfg.compress;
                let logical_block = cpos / states;
                let row = s * block_stride + logical_block;
                let phys = block_tables.get(row).copied().ok_or_else(|| {
                    QsaPagedError::new(format!(
                        "QSA metadata: seq {s} logical_block {logical_block} 超出 block table"
                    ))
                })?;
                let phys = block_id(phys, s, logical_block)?;
                let slot = (phys as u64)
                    .checked_mul(states as u64)
                    .and_then(|v| v.checked_add((cpos % states) as u64))
                    .ok_or_else(|| QsaPagedError::new("QSA metadata: comp slot 溢出"))?;
                if slot > u32::MAX as u64 {
                    return Err(QsaPagedError::new("QSA metadata: comp slot 超过 u32"));
                }
                comp_slots[t] = slot as u32;
                if cpos > u32::MAX as usize {
                    return Err(QsaPagedError::new("QSA metadata: group 号超过 u32"));
                }
                if t > u32::MAX as usize {
                    return Err(QsaPagedError::new("QSA metadata: token index 超过 u32"));
                }
                k_work.push(QsaKWork {
                    seq: s as u32,
                    group: cpos as u32,
                    token: t as u32,
                    slot: comp_slots[t],
                });
            }
        }
    }

    Ok(QsaPagedMeta {
        token_to_req,
        logical_positions,
        visible_groups,
        ring_slots,
        comp_slots,
        k_work,
        seq_lens: seq_lens.iter().map(|&x| x as u32).collect(),
        seq_base,
        query_start: query_start.iter().map(|&x| x as u32).collect(),
    })
}

/// QSA top-k 的 dynamic smem 上限（2026-12-07：48KiB → 92KiB）。
///
/// 旧 48KiB 是**自限**（未用 launch 侧 opt-in）；>48K 时 `Exec::launch` 会
/// `cuFuncSetAttribute`，sm_70+ 每 block 的 dynamic smem 上限 ≥ 96KiB。
/// 这把 ctx 上限从 ~23k 推到 ~45k；再长要换 radix/bitonic top-k。
pub const TOPK_SMEM_CAP: u64 = 92 * 1024;

/// gmax 超过它就走**长上下文流式档**（`..._paged_big`，smem 与 G 无关）。
/// ctx = BIG_GMAX·compress = 16384 起切换；短上下文继续走 O(G²) 小核
/// （少一次候选窗口排序，且已被现有金标覆盖）。
pub const BIG_GMAX: usize = 4096;

/// 流式档的 sanity 上界（G_max ≤ 1M ⇒ ctx ≤ 4M @compress 4）。
pub const MAX_GMAX: usize = 1 << 20;

/// **top-k 的 gmax 上界**：核内 `scores/used` 走 dynamic smem（上限
/// [`TOPK_SMEM_CAP`]），`smem = 4·(2·gmax + D + gb)` 字节（`gb = budget/compress`）。
///
/// `ctx_tokens` = 最大上下文长度（engine 的 `runtime.max_context_length`）。
/// 返回 `ceil(ctx/compress)`，并核验它能装进 smem —— 装不下就**响亮拒绝**
/// （长上下文需要 radix/bitonic top-k，不能静默截断可见 group）。
pub fn gmax_for_ctx(
    ctx_tokens: usize,
    compress: usize,
    dim: usize,
    budget: usize,
) -> QsaPagedResult<usize> {
    if compress == 0 || dim == 0 || budget == 0 {
        return Err(QsaPagedError::new(
            "gmax_for_ctx: compress/dim/budget 必须 > 0",
        ));
    }
    if !budget.is_multiple_of(compress) {
        return Err(QsaPagedError::new(format!(
            "gmax_for_ctx: budget {budget} 不能被 compress {compress} 整除"
        )));
    }
    // `G_max` 是**候选缓冲上界**（核内 `scores[g] = -inf` 铺满、循环只扫
    // `vis = min(visible, G_max)`）⇒ 任意值都合法（并行名次 top-k 无位序假设；
    // 2026-12-07 更正：旧的"必须 2 的幂"门是位序方案残留，已撤）。
    // 精确 `ceil` 不浪费 smem —— 它直接决定可用的上下文上限。
    let gmax = ctx_tokens.div_ceil(compress);
    if gmax == 0 {
        return Err(QsaPagedError::new("gmax_for_ctx: ctx_tokens = 0"));
    }
    let gb = budget / compress;
    let smem = 4u64 * (2 * gmax as u64 + dim as u64 + gb as u64);
    if gmax <= BIG_GMAX && smem > TOPK_SMEM_CAP {
        return Err(QsaPagedError::new(format!(
            "gmax_for_ctx: ctx={ctx_tokens} ⇒ gmax={gmax}，smem {smem}B > 92KiB \
             （短上下文档的 smem 上界）"
        )));
    }
    if gmax > MAX_GMAX {
        return Err(QsaPagedError::new(format!(
            "gmax_for_ctx: ctx={ctx_tokens} ⇒ gmax={gmax} > {MAX_GMAX}（流式档 sanity 上界）"
        )));
    }
    Ok(gmax)
}

fn block_id(x: f32, seq: usize, logical_block: usize) -> QsaPagedResult<u32> {
    if !x.is_finite() || x < 0.0 || x.fract() != 0.0 || x >= u32::MAX as f32 {
        return Err(QsaPagedError::new(format!(
            "QSA metadata: seq {seq} logical_block {logical_block} 的物理块号非法: {x}"
        )));
    }
    Ok(x as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> QsaPagedCfg {
        QsaPagedCfg::default()
    }

    #[test]
    fn default_geometry_is_qwen4() {
        let c = cfg();
        assert_eq!(c.states_per_block(), 8);
        assert!(c.validate().is_ok());
        assert!(QsaPagedCfg {
            tokens_per_block: 30,
            ..c
        }
        .validate()
        .is_err());
    }

    #[test]
    fn single_request_slots_and_visible() {
        let c = cfg();
        let m = build_metadata(c, &[10], &[0, 10], &[3.0, 5.0], 2).expect("meta");
        assert_eq!(m.logical_positions, (0..10).collect::<Vec<_>>());
        assert_eq!(m.token_to_req, vec![0; 10]);
        // 只有末尾 8 行进 ring（pos 2..9）。
        assert_eq!(
            m.ring_slots,
            vec![PAD_SLOT, PAD_SLOT, 2, 3, 4, 5, 6, 7, 0, 1]
        );
        // pos 3 / 7 是 group 边界；block 0 = phys 3。
        assert_eq!(m.comp_slots[3], 3 * 8);
        assert_eq!(m.comp_slots[7], 3 * 8 + 1);
        assert_eq!(
            m.comp_slots
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != 3 && *i != 7)
                .all(|(_, s)| *s == PAD_SLOT),
            true
        );
        assert_eq!(m.visible_groups, vec![0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(
            m.k_work,
            vec![
                QsaKWork {
                    seq: 0,
                    group: 0,
                    token: 3,
                    slot: 24,
                },
                QsaKWork {
                    seq: 0,
                    group: 1,
                    token: 7,
                    slot: 25,
                }
            ]
        );
    }

    #[test]
    fn multi_request_multi_block_slots() {
        let c = cfg();
        // 两个请求：40 + 6 token；block table 两页/请求。
        let m =
            build_metadata(c, &[40, 6], &[0, 40, 46], &[11.0, 12.0, 21.0, 22.0], 2).expect("meta");
        assert_eq!(m.token_to_req.len(), 46);
        assert!(m.token_to_req[..40].iter().all(|&s| s == 0));
        assert!(m.token_to_req[40..].iter().all(|&s| s == 1));
        // seq 0: pos31 在 phys 11 的最后一行；pos35 跨到 phys 12。
        assert_eq!(m.comp_slots[31], 11 * 8 + 7);
        assert_eq!(m.comp_slots[32], PAD_SLOT); // 32..35 这组在 pos35 才写
        assert_eq!(m.comp_slots[35], 12 * 8);
        assert_eq!(m.comp_slots[36], PAD_SLOT);
        assert_eq!(m.comp_slots[39], 12 * 8 + 1);
        // seq 1 的 ring 从 seq=1 的 8 槽起。
        assert_eq!(m.ring_slots[40], 8);
        assert_eq!(m.ring_slots[45], 13);
        // seq 1 的 pos3 是第一个 group 边界。
        assert_eq!(m.comp_slots[43], 21 * 8);
    }

    #[test]
    fn decode_and_tail() {
        let c = cfg();
        let m = build_metadata(c, &[10], &[0, 1], &[7.0, 9.0], 2).expect("meta");
        assert_eq!(m.logical_positions, vec![9]);
        assert_eq!(m.ring_slots, vec![1]);
        assert_eq!(m.comp_slots, vec![PAD_SLOT]);
        assert_eq!(m.visible_groups, vec![2]);
        assert!(m.k_work.is_empty());
        assert_eq!(open_group_tail(9, 4).expect("tail"), (8, 2));
        assert_eq!(open_group_tail(3, 4).expect("tail"), (4, 0));
        assert_eq!(open_group_tail(0, 4).expect("tail"), (0, 1));
    }

    #[test]
    fn small_sequence_all_in_ring() {
        let c = cfg();
        let m = build_metadata(c, &[6], &[0, 6], &[1.0], 1).expect("meta");
        assert_eq!(m.ring_slots, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn rejects_bad_inputs() {
        let c = cfg();
        assert!(build_metadata(c, &[10], &[0], &[3.0], 1).is_err());
        assert!(build_metadata(c, &[10], &[1, 10], &[3.0], 1).is_err());
        assert!(build_metadata(c, &[8], &[0, 9], &[3.0], 1).is_err());
        assert!(build_metadata(c, &[10], &[0, 10], &[], 1).is_err());
        assert!(build_metadata(c, &[10], &[0, 10], &[f32::NAN], 1).is_err());
        assert!(build_metadata(c, &[10], &[0, 10], &[1.5], 1).is_err());
        assert!(build_metadata(c, &[40], &[0, 40], &[3.0], 1).is_err());
    }

    #[test]
    fn gmax_budget_is_loud() {
        // Qwen4-35B-A3B：dim 128 / budget 2048 / compress 4
        assert_eq!(gmax_for_ctx(8192, 4, 128, 2048).expect("8k"), 2048);
        assert_eq!(
            gmax_for_ctx(8193, 4, 128, 2048).expect("非整倍上取整"),
            2049
        );
        // 短档（gmax ≤ 4096）仍受 92KiB；长档走流式核，无 smem 墙。
        assert!(gmax_for_ctx(23_000, 4, 128, 2048).is_ok());
        assert!(gmax_for_ctx(45_000, 4, 128, 2048).is_ok());
        assert!(gmax_for_ctx(262_144, 4, 128, 2048).is_ok());
        assert!(gmax_for_ctx(8 << 20, 4, 128, 2048).is_err());
        assert!(gmax_for_ctx(0, 4, 128, 2048).is_err());
        assert!(gmax_for_ctx(8192, 4, 128, 2047).is_err());
    }

    #[test]
    fn k_work_matches_qsa_group_cache() {
        use crate::layers::qwen4::qsa::reference::{QsaGroupCache, QsaIndexerCfg};

        let c = cfg();
        let n = 10usize;
        let qcfg = QsaIndexerCfg {
            idx_heads: 1,
            idx_kv_heads: 1,
            idx_dim: 4,
            compress: 4,
            budget: 8,
            rotary_dim: 2,
            rms_eps: 1e-6,
        };
        let k = vec![0.0f32; n * qcfg.idx_dim];
        let w = vec![0.0f32; qcfg.idx_dim];
        let cos = vec![0.0f32; n * qcfg.rotary_dim];
        let sin = vec![0.0f32; n * qcfg.rotary_dim];
        let cache = QsaGroupCache::from_prefill(qcfg, &k, &w, &cos, &sin, n).expect("group cache");
        let m = build_metadata(c, &[n], &[0, n], &[0.0], 1).expect("meta");
        assert_eq!(m.k_work.len(), cache.group_count());
        let groups: Vec<u32> = m.k_work.iter().map(|w| w.group).collect();
        assert_eq!(groups, vec![0, 1]);
    }
}
