//! **Qwen4 QSA 每步 metadata 装配**（engine 侧唯一构造点；2026-12-05）。
//!
//! 语义真源 = `owl_models::layers::qwen4_qsa::paged::build_metadata`（纯 CPU，
//! 已由 CPU 对拍覆盖）；本模块只负责：
//!
//! 1. 把引擎手里的 `(seq_lens, query_start, 物理块链)` 摊成 `build_metadata`
//!    的入参；
//! 2. 把 meta 向量转成设备小表（`from_host`，与 GDN 表同律：每步一张，零 D2H）；
//! 3. 给出 [`QsaStepTables`] 的借用视图（ctx 只借、不拥有）。
//!
//! **不做**：页分配（store 的事）、prefix 命中（store 的事）、selection 回读
//! （核内闭环，零 D2H）。
//!
//! 缺失输入一律 `Err`（`EngineInvariant`），不静默取 0 号页。

use owl_iface::contract::{Dtype, ModelError};
use owl_models::layers::qwen4_qsa::paged::{build_metadata, gmax_for_ctx, QsaPagedCfg};
use owl_models::layers::qwen4_qsa::QsaStepTables;
use owl_models::TensorOps;

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn u32b(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// 一个 chunk / 一步 decode 的 QSA 设备小表（**所有权在这里**，ctx 只借用）。
pub(crate) struct QsaStep {
    gmax: usize,
    token_to_req: TensorOps,
    logical_pos: TensorOps,
    visible: TensorOps,
    work_seq: TensorOps,
    work_group: TensorOps,
    work_slot: TensorOps,
    work_pos: TensorOps,
    seq_base: TensorOps,
    query_start: TensorOps,
    block_table_u32: TensorOps,
    block_table_f32: TensorOps,
    /// 本步可见 token 上界（= `max(visible_groups) * compress`；`None` = 不缩）。
    ///
    /// 结构性提速（2026-12-07）：selection 宽度 W 决定 attention 核的循环次数，
    /// 旧口径恒为 `budget + compress - 1`；prefill 的可见量由 host 精确知道，
    /// 传进去让 W 按实际可见缩（decode 图档传 `None`：W 烘进图必须冻结）。
    w_cap: Option<usize>,
}

impl QsaStep {
    /// `seq_lens[s]` = 请求 s 的**总长（含 prefix）**；
    /// `query_start` = `[S+1]` packed token 段（第 s 段 = 本步 query 数）；
    /// `blocks[s]` = 请求 s 的物理块链（长度 = 已分配页数，可短于 stride）。
    ///
    /// `gmax` 由 `StatePool::qsa_gmax()` 给出（派生期已过 smem 与池行数双门）。
    pub(crate) fn build(
        cfg: QsaPagedCfg,
        seq_lens: &[usize],
        query_start: &[usize],
        blocks: &[&[u32]],
        gmax: usize,
    ) -> Result<Self, ModelError> {
        if blocks.len() != seq_lens.len() {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "QSA 步表: blocks {} ≠ seq_lens {}",
                    blocks.len(),
                    seq_lens.len()
                ),
            });
        }
        let stride = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
        if stride == 0 {
            return Err(ModelError::EngineInvariant {
                what: "QSA 步表: 物理块链为空（paged 池必须有页）".into(),
            });
        }
        // 行内 pad 用 0：`build_metadata` 只读 `logical_block < ceil(seq_len/page)`
        // 的行，越界的 0 永不参与寻址（并在下方显式核验长度）。
        let mut flat: Vec<f32> = Vec::with_capacity(seq_lens.len() * stride);
        for (s, b) in blocks.iter().enumerate() {
            let need = seq_lens[s].div_ceil(cfg.tokens_per_block);
            if b.len() < need {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "QSA 步表: seq {s} 需要 {need} 页（len {} / page {}），块链只有 {}",
                        seq_lens[s],
                        cfg.tokens_per_block,
                        b.len()
                    ),
                });
            }
            flat.extend(b.iter().map(|&x| x as f32));
            flat.resize((s + 1) * stride, 0.0);
        }
        let meta = build_metadata(cfg, seq_lens, query_start, &flat, stride).map_err(|e| {
            ModelError::EngineInvariant {
                what: format!("QSA meta: {e}"),
            }
        })?;

        let w = meta.k_work.len();
        let wseq: Vec<u32> = meta.k_work.iter().map(|k| k.seq).collect();
        let wgroup: Vec<u32> = meta.k_work.iter().map(|k| k.group).collect();
        let wslot: Vec<u32> = meta.k_work.iter().map(|k| k.slot).collect();
        // group RoPE 行号 = group 首 token 的**逻辑位置**
        let wpos: Vec<f32> = meta
            .k_work
            .iter()
            .map(|k| (k.group * cfg.compress as u32) as f32)
            .collect();
        let bt_u32: Vec<u32> = flat.iter().map(|&x| x as u32).collect();

        let t = *query_start.last().unwrap_or(&0);
        let s = seq_lens.len();
        // 可见 token 上界：`visible_groups` 是**host 侧真值**（build_metadata 产出）
        let max_vis = meta.visible_groups.iter().copied().max().unwrap_or(0) as usize;
        let w_cap = Some(max_vis.saturating_mul(cfg.compress as usize));
        Ok(Self {
            w_cap,
            gmax,
            token_to_req: TensorOps::from_host(Dtype::U32, vec![t], &u32b(&meta.token_to_req)),
            logical_pos: TensorOps::from_host(Dtype::U32, vec![t], &u32b(&meta.logical_positions)),
            visible: TensorOps::from_host(Dtype::U32, vec![t], &u32b(&meta.visible_groups)),
            work_seq: TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wseq)),
            work_group: TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wgroup)),
            work_slot: TensorOps::from_host(Dtype::U32, vec![w], &u32b(&wslot)),
            work_pos: TensorOps::from_host(Dtype::F32, vec![w], &f32b(&wpos)),
            seq_base: TensorOps::from_host(Dtype::U32, vec![s], &u32b(&meta.seq_base)),
            query_start: TensorOps::from_host(Dtype::U32, vec![s + 1], &u32b(&meta.query_start)),
            block_table_u32: TensorOps::from_host(Dtype::U32, vec![s, stride], &u32b(&bt_u32)),
            block_table_f32: TensorOps::from_host(Dtype::F32, vec![s, stride], &f32b(&flat)),
        })
    }

    /// 借用视图（每步独立；与 `ForwardCtx` 同生命周期作用域）。
    pub(crate) fn tables(&self) -> QsaStepTables<'_> {
        QsaStepTables {
            token_to_req: &self.token_to_req,
            logical_pos: &self.logical_pos,
            visible: &self.visible,
            work_seq: &self.work_seq,
            work_group: &self.work_group,
            work_slot: &self.work_slot,
            work_pos: &self.work_pos,
            seq_base: &self.seq_base,
            query_start: &self.query_start,
            block_table_u32: &self.block_table_u32,
            block_table_f32: &self.block_table_f32,
            gmax: self.gmax,
            w_cap: self.w_cap,
        }
    }
}
