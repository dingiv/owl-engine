//! **QSA 每步 metadata 的设备小表（所有权版 + host 位型数组）**。
//!
//! 语义真源 = [`super::paged::build_metadata`]（纯 CPU）；本文件是它到
//! [`QsaStepTables`] 借用视图的**唯一物化点**。三类消费者：
//!
//! - engine（`crates/engine/src/exec/qsa.rs` 直接复用本类型）：prefill chunk /
//!   decode 步的表；
//! - Qwen4 MTP 草稿链（`layers::qwen4::mtp`）：extend 块与每个链步的表；
//! - **图槽装填面**（2026-12-12，MTP propose 图）：[`QsaStepArrays`] 给出
//!   host 位型数组，调用方写进 `GraphPlan` 输入槽即可（u32 表按
//!   `f32::from_bits` 承载 —— 与 verify 图的 `qsa_*` 槽同契约）。
//!
//! 缺输入一律 `Err`（不静默取 0 号页）。

use crate::contract::{Dtype, ModelError};
use crate::layers::qwen4::qsa::paged::{build_metadata, QsaPagedCfg, PAD_SLOT};
use crate::layers::qwen4::qsa::QsaStepTables;
use crate::TensorOps;

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `f32` 承载的 u32 位型 → LE 字节。
fn bitsb(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

/// **定宽槽声明**（图槽装填用；两块宽度互不相干，别混用）。
#[derive(Clone, Copy, Debug, Default)]
pub struct StepWidths {
    /// `work_*` 槽宽（`None` = 实际条数）。
    pub work: Option<usize>,
    /// 页表 stride（`None` = 最长块链）。
    pub page_table: Option<usize>,
}

impl StepWidths {
    /// 图槽档：work = 行数上界，页表 = 池页数（`nb`）。
    pub fn graph(rows: usize, pages: usize) -> Self {
        Self {
            work: Some(rows),
            page_table: Some(pages),
        }
    }
}

/// **QSA 小表的 host 位型数组**（图槽装填面的单一来源）。
///
/// `work_*` 宽度由 [`StepWidths::work`] 定：`None` = 实际条数；`Some(w)` =
/// 定宽，缺项补 [`PAD_SLOT`]（核内 `work_slot < 0` 即跳，见
/// `cu/attn/qsa_prepare.cu`）；条数超过 `w` = **Err**（绝不静默截断）。
pub struct QsaStepArrays {
    /// `[T]` u32 位型：每 token 属于哪个请求。
    pub token_to_req: Vec<f32>,
    /// `[T]` u32 位型：原始未压缩序列位置。
    pub logical_pos: Vec<f32>,
    /// `[T]` u32 位型：每个 query 可见的完整 group 数。
    pub visible: Vec<f32>,
    /// `[W]` u32 位型：本步完成的 group 工作项（请求号）。
    pub work_seq: Vec<f32>,
    /// `[W]` u32 位型：group 号。
    pub work_group: Vec<f32>,
    /// `[W]` u32 位型：compressed cache 物理行（PAD = 跳过）。
    pub work_slot: Vec<f32>,
    /// `[W]` f32：group 首 token 的逻辑位置（组 RoPE 行号）。
    pub work_pos: Vec<f32>,
    /// `[S]` u32 位型：每请求本步的逻辑起点。
    pub seq_base: Vec<f32>,
    /// `[S+1]` u32 位型：packed token 段起点。
    pub query_start: Vec<f32>,
    /// `[S, stride]` u32 位型：compressed 平面物理页表（select 用）。
    pub block_table_u32: Vec<f32>,
    /// `[S, stride]` f32：主 KV 物理页表（attention 用；与上表同值）。
    pub block_table_f32: Vec<f32>,
    /// 本步可见 token 上界（`max(visible)*compress`；eager 核按它缩行宽）。
    pub w_cap: Option<usize>,
}

impl QsaStepArrays {
    /// `blocks[s]` 的页数可以短于 `stride`（不足部分补 0：`build_metadata`
    /// 只读 `logical_block < ceil(seq_len/page)` 的行）。
    pub fn build(
        cfg: QsaPagedCfg,
        seq_lens: &[usize],
        query_start: &[usize],
        blocks: &[&[u32]],
        widths: StepWidths,
    ) -> Result<Self, ModelError> {
        if blocks.len() != seq_lens.len() {
            return Err(ModelError::Msg(format!(
                "QSA 步表: blocks {} ≠ seq_lens {}",
                blocks.len(),
                seq_lens.len()
            )));
        }
        let stride = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
        if stride == 0 {
            return Err(ModelError::Msg(
                "QSA 步表: 物理块链为空（paged 池必须有页）".into(),
            ));
        }
        // 定宽（图槽）时页表也按定宽铺；行内 pad 用 0：
        // `build_metadata` 只读 `logical_block < ceil(seq_len/page)` 的行，
        // 越界的 0 永不参与寻址（并在下方显式核验长度）。
        let stride = widths.page_table.map_or(stride, |w| w.max(stride));
        let mut flat: Vec<f32> = Vec::with_capacity(seq_lens.len() * stride);
        for (s, b) in blocks.iter().enumerate() {
            let need = seq_lens[s].div_ceil(cfg.tokens_per_block);
            if b.len() < need {
                return Err(ModelError::Msg(format!(
                    "QSA 步表: seq {s} 需要 {need} 页（len {} / page {}），块链只有 {}",
                    seq_lens[s],
                    cfg.tokens_per_block,
                    b.len()
                )));
            }
            flat.extend(b.iter().map(|&x| x as f32));
            flat.resize((s + 1) * stride, 0.0);
        }
        let meta = build_metadata(cfg, seq_lens, query_start, &flat, stride)
            .map_err(|e| ModelError::Msg(format!("QSA meta: {e}")))?;

        let _t = *query_start.last().unwrap_or(&0);
        let _s = seq_lens.len();
        // 可见 token 上界：`visible_groups` 是 **host 侧真值**（build_metadata 产出）。
        // `None` 的冻结档由调用方在需要时自行覆盖（decode/propose 图档：W 烘进图）。
        let max_vis = meta.visible_groups.iter().copied().max().unwrap_or(0) as usize;
        let w_cap = Some(max_vis.saturating_mul(cfg.compress));

        let width = widths.work.unwrap_or(meta.k_work.len());
        if meta.k_work.len() > width {
            return Err(ModelError::Msg(format!(
                "QSA 步表: work 条数 {} 超过槽宽 {width}（定宽图槽会截断；请查 work_width）",
                meta.k_work.len()
            )));
        }
        let pad = f32::from_bits(PAD_SLOT);
        let wseq: Vec<f32> = meta.k_work.iter().map(|k| f32::from_bits(k.seq)).collect();
        let wgroup: Vec<f32> = meta
            .k_work
            .iter()
            .map(|k| f32::from_bits(k.group))
            .collect();
        let wslot: Vec<f32> = meta.k_work.iter().map(|k| f32::from_bits(k.slot)).collect();
        // group RoPE 行号 = group 首 token 的**逻辑位置**
        let wpos: Vec<f32> = meta
            .k_work
            .iter()
            .map(|k| (k.group * cfg.compress as u32) as f32)
            .collect();
        let fill = |mut v: Vec<f32>, pad_v: f32| {
            v.resize(width, pad_v);
            v
        };
        Ok(Self {
            w_cap,
            token_to_req: meta
                .token_to_req
                .iter()
                .map(|&v| f32::from_bits(v))
                .collect(),
            logical_pos: meta
                .logical_positions
                .iter()
                .map(|&v| f32::from_bits(v))
                .collect(),
            visible: meta
                .visible_groups
                .iter()
                .map(|&v| f32::from_bits(v))
                .collect(),
            work_seq: fill(wseq, 0.0),
            work_group: fill(wgroup, 0.0),
            work_slot: fill(wslot, pad),
            work_pos: fill(wpos, 0.0),
            seq_base: meta.seq_base.iter().map(|&v| f32::from_bits(v)).collect(),
            query_start: meta
                .query_start
                .iter()
                .map(|&v| f32::from_bits(v))
                .collect(),
            block_table_u32: flat.iter().map(|&b| f32::from_bits(b as u32)).collect(),
            block_table_f32: flat,
        })
    }

    /// token 数（`T`）。
    pub fn tokens(&self) -> usize {
        self.token_to_req.len()
    }

    /// work 槽宽（`W`；定宽档 = 声明宽，含 PAD）。
    pub fn work_width(&self) -> usize {
        self.work_seq.len()
    }

    /// 请求数（`S`）。
    pub fn seqs(&self) -> usize {
        self.seq_base.len()
    }
}

/// **一步 QSA 小表的 arena 句柄**（2026-12-17）。
///
/// 11 张表原先各自一个 `Op::Htod` 叶（每 chunk 11 次设备排空 —— 这正是
/// 2026-12-16 M5-c「小表场地」要解决的问题；而那块共享场地 + 每次 eval 新建的
/// 偏移侧表就是 NaN 案的病根）。现在改成：本步申请一张 arena、一段一表，
/// 偏移由服务端算，叶子身份 `(arena, seg)` 在**建叶时**定死。
pub struct QsaTableArena {
    pub token_to_req: owl_iface::contract_vocab::Segment,
    pub logical_pos: owl_iface::contract_vocab::Segment,
    pub visible: owl_iface::contract_vocab::Segment,
    pub work_seq: owl_iface::contract_vocab::Segment,
    pub work_group: owl_iface::contract_vocab::Segment,
    pub work_slot: owl_iface::contract_vocab::Segment,
    pub work_pos: owl_iface::contract_vocab::Segment,
    pub seq_base: owl_iface::contract_vocab::Segment,
    pub query_start: owl_iface::contract_vocab::Segment,
    pub block_table_u32: owl_iface::contract_vocab::Segment,
    pub block_table_f32: owl_iface::contract_vocab::Segment,
}

/// 段长度（字段顺序 = 段号）。
pub struct QsaTableDims {
    pub tokens: usize,
    pub work: usize,
    pub seqs: usize,
    pub stride: usize,
}

impl QsaTableArena {
    pub const N_SEGS: usize = 11;

    fn decls(d: &QsaTableDims) -> Vec<owl_iface::contract_vocab::SegDecl> {
        use owl_iface::contract_vocab::{SegDecl, SegKind};
        vec![
            SegDecl::new(Dtype::U32, d.tokens, 8, SegKind::TokenIdx), // token_to_req
            SegDecl::new(Dtype::U32, d.tokens, 8, SegKind::Generic),  // logical_pos
            SegDecl::new(Dtype::U32, d.tokens, 8, SegKind::Generic),  // visible
            // `work` 可以是 0 条（本步没有完成的 group）；段须非零 ⇒ 留 1 个
            // 元素的占位（不写、叶子形状仍是真实的 `[0]`，核拿到 w=0 直接跳过）。
            SegDecl::new(Dtype::U32, d.work.max(1), 8, SegKind::Generic), // work_seq
            SegDecl::new(Dtype::U32, d.work.max(1), 8, SegKind::Generic), // work_group
            SegDecl::new(Dtype::U32, d.work.max(1), 8, SegKind::SlotTable), // work_slot
            SegDecl::new(Dtype::F32, d.work.max(1), 8, SegKind::PosTable), // work_pos
            SegDecl::new(Dtype::U32, d.seqs, 8, SegKind::Generic),        // seq_base
            SegDecl::new(Dtype::U32, d.seqs + 1, 8, SegKind::Generic),    // query_start
            SegDecl::new(Dtype::U32, d.seqs * d.stride, 8, SegKind::PageTable), // bt u32
            SegDecl::new(Dtype::F32, d.seqs * d.stride, 8, SegKind::PageTable), // bt f32
        ]
    }

    pub async fn alloc<D: crate::contract::DeviceClient>(
        face: &mut D,
        name: &str,
        d: &QsaTableDims,
    ) -> Result<Self, ModelError> {
        use owl_iface::contract_vocab::Segment;
        let (arena, m) = face.alloc_layout(&Self::decls(d), 0, name).await?;
        if m.segs.len() != Self::N_SEGS {
            return Err(ModelError::Msg(format!(
                "qsa arena: 服务端回执 {} 段 ≠ 声明 {} 段",
                m.segs.len(),
                Self::N_SEGS
            )));
        }
        Ok(Self {
            token_to_req: Segment::new(arena, 0),
            logical_pos: Segment::new(arena, 1),
            visible: Segment::new(arena, 2),
            work_seq: Segment::new(arena, 3),
            work_group: Segment::new(arena, 4),
            work_slot: Segment::new(arena, 5),
            work_pos: Segment::new(arena, 6),
            seq_base: Segment::new(arena, 7),
            query_start: Segment::new(arena, 8),
            block_table_u32: Segment::new(arena, 9),
            block_table_f32: Segment::new(arena, 10),
        })
    }

    /// arena id（引擎的 `free_layout` 用它归还）。
    pub fn arena(&self) -> u64 {
        self.token_to_req.arena
    }
}

/// 一个 chunk / 一步 decode / 一个草稿链步的 QSA 设备小表。
///
/// 字段全部拥有（`TensorOps` 只是声明树节点）；[`Self::tables`] 给借用视图。
pub struct QsaStepOwned {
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
    w_cap: Option<usize>,
}

impl QsaStepOwned {
    /// `seq_lens[s]` = 请求 s 的**总长（含 prefix）**；
    /// `query_start` = `[S+1]` packed token 段（第 s 段 = 本步 query 数）；
    /// `blocks[s]` = 请求 s 的物理块链（长度 = 已分配页数，可短于 stride）。
    pub fn build(
        cfg: QsaPagedCfg,
        seq_lens: &[usize],
        query_start: &[usize],
        blocks: &[&[u32]],
        gmax: usize,
    ) -> Result<Self, ModelError> {
        let a = QsaStepArrays::build(cfg, seq_lens, query_start, blocks, StepWidths::default())?;
        let s = a.seqs();
        let w = a.work_width();
        Ok(Self {
            gmax,
            token_to_req: TensorOps::from_host(
                Dtype::U32,
                vec![a.tokens()],
                &bitsb(&a.token_to_req),
            ),
            logical_pos: TensorOps::from_host(Dtype::U32, vec![a.tokens()], &bitsb(&a.logical_pos)),
            visible: TensorOps::from_host(Dtype::U32, vec![a.tokens()], &bitsb(&a.visible)),
            work_seq: TensorOps::from_host(Dtype::U32, vec![w], &bitsb(&a.work_seq)),
            work_group: TensorOps::from_host(Dtype::U32, vec![w], &bitsb(&a.work_group)),
            work_slot: TensorOps::from_host(Dtype::U32, vec![w], &bitsb(&a.work_slot)),
            work_pos: TensorOps::from_host(Dtype::F32, vec![w], &f32b(&a.work_pos)),
            seq_base: TensorOps::from_host(Dtype::U32, vec![s], &bitsb(&a.seq_base)),
            query_start: TensorOps::from_host(Dtype::U32, vec![s + 1], &bitsb(&a.query_start)),
            block_table_u32: TensorOps::from_host(
                Dtype::U32,
                vec![s, a.block_table_u32.len() / s],
                &bitsb(&a.block_table_u32),
            ),
            block_table_f32: TensorOps::from_host(
                Dtype::F32,
                vec![s, a.block_table_f32.len() / s],
                &f32b(&a.block_table_f32),
            ),
            w_cap: a.w_cap,
        })
    }

    /// **arena 口径**（2026-12-17；prefill 生产路）：11 张表各占一段。
    ///
    /// 与 [`Self::build`] 的差别只在"表的身份怎么定"：
    /// * `build` = 每表一个 `Op::Htod` 叶 ⇒ 每张表一次**设备排空**（`HtodChunk`
    ///   的 ack 落点 = 该流排到该处的全部前序工作）；一个 prefill chunk 11 张表
    ///   ⇒ 11 次排空；
    /// * `build_in` = 申请一张 arena（段偏移服务端算）+ 记账式写（不等 ack），
    ///   叶子的身份 `(arena, seg)` 在**建叶时**定死 ⇒ 零排空、零侧表偏移。
    ///
    /// 返回的是本步的 owned 句柄；arena 的**归还**由调用方负责（大对象、跨
    /// eval 寿命由引擎的 chunk 账统一管）。
    #[allow(clippy::too_many_arguments)]
    pub async fn build_in<D: crate::contract::DeviceClient>(
        face: &mut D,
        name: &str,
        cfg: QsaPagedCfg,
        seq_lens: &[usize],
        query_start: &[usize],
        blocks: &[&[u32]],
        gmax: usize,
    ) -> Result<(Self, QsaTableArena), ModelError> {
        use crate::contract::Dtype;
        let a = QsaStepArrays::build(cfg, seq_lens, query_start, blocks, StepWidths::default())?;
        let s = a.seqs();
        let w = a.work_width();
        let tokens = a.tokens();
        let stride = a.block_table_u32.len() / s.max(1);
        let dims = QsaTableDims {
            tokens,
            work: w,
            seqs: s,
            stride,
        };
        let arena = QsaTableArena::alloc(face, name, &dims).await?;

        // 写入（记账式：同流 FIFO 已保序，回执由 chunk 边界的 settle 统一收）
        face.write_seg_queued(
            arena.token_to_req.arena,
            arena.token_to_req.seg,
            0,
            Dtype::U32,
            bitsb(&a.token_to_req),
        )
        .await?;
        face.write_seg_queued(
            arena.logical_pos.arena,
            arena.logical_pos.seg,
            0,
            Dtype::U32,
            bitsb(&a.logical_pos),
        )
        .await?;
        face.write_seg_queued(
            arena.visible.arena,
            arena.visible.seg,
            0,
            Dtype::U32,
            bitsb(&a.visible),
        )
        .await?;
        face.write_seg_queued(
            arena.work_seq.arena,
            arena.work_seq.seg,
            0,
            Dtype::U32,
            bitsb(&a.work_seq),
        )
        .await?;
        face.write_seg_queued(
            arena.work_group.arena,
            arena.work_group.seg,
            0,
            Dtype::U32,
            bitsb(&a.work_group),
        )
        .await?;
        face.write_seg_queued(
            arena.work_slot.arena,
            arena.work_slot.seg,
            0,
            Dtype::U32,
            bitsb(&a.work_slot),
        )
        .await?;
        face.write_seg_queued(
            arena.work_pos.arena,
            arena.work_pos.seg,
            0,
            Dtype::F32,
            f32b(&a.work_pos),
        )
        .await?;
        face.write_seg_queued(
            arena.seq_base.arena,
            arena.seq_base.seg,
            0,
            Dtype::U32,
            bitsb(&a.seq_base),
        )
        .await?;
        face.write_seg_queued(
            arena.query_start.arena,
            arena.query_start.seg,
            0,
            Dtype::U32,
            bitsb(&a.query_start),
        )
        .await?;
        face.write_seg_queued(
            arena.block_table_u32.arena,
            arena.block_table_u32.seg,
            0,
            Dtype::U32,
            bitsb(&a.block_table_u32),
        )
        .await?;
        face.write_seg_queued(
            arena.block_table_f32.arena,
            arena.block_table_f32.seg,
            0,
            Dtype::F32,
            f32b(&a.block_table_f32),
        )
        .await?;

        let seg = |sg: owl_iface::contract_vocab::Segment, dt: Dtype, shape: Vec<usize>| {
            TensorOps::seg(sg.arena, sg.seg, dt, shape)
        };
        Ok((
            Self {
                gmax,
                token_to_req: seg(arena.token_to_req, Dtype::U32, vec![tokens]),
                logical_pos: seg(arena.logical_pos, Dtype::U32, vec![tokens]),
                visible: seg(arena.visible, Dtype::U32, vec![tokens]),
                work_seq: seg(arena.work_seq, Dtype::U32, vec![w]),
                work_group: seg(arena.work_group, Dtype::U32, vec![w]),
                work_slot: seg(arena.work_slot, Dtype::U32, vec![w]),
                work_pos: seg(arena.work_pos, Dtype::F32, vec![w]),
                seq_base: seg(arena.seq_base, Dtype::U32, vec![s]),
                query_start: seg(arena.query_start, Dtype::U32, vec![s + 1]),
                block_table_u32: seg(arena.block_table_u32, Dtype::U32, vec![s, stride]),
                block_table_f32: seg(arena.block_table_f32, Dtype::F32, vec![s, stride]),
                w_cap: a.w_cap,
            },
            arena,
        ))
    }

    /// 借用视图（与 `ForwardCtx` 同生命周期作用域）。
    pub fn tables(&self) -> QsaStepTables<'_> {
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

    /// 本步可见 token 上界（`max(visible_groups) * compress`）。
    pub fn w_cap(&self) -> Option<usize> {
        self.w_cap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> QsaPagedCfg {
        QsaPagedCfg {
            tokens_per_block: 32,
            compress: 4,
            ring_size: 8,
        }
    }

    /// 定宽 work 槽：不足补 PAD（核内跳过），单 token 一步且无边界 ⇒ 全 PAD。
    #[test]
    fn arrays_pads_work_to_declared_width() {
        let blocks = vec![7u32, 9, 11];
        // pos=5（无 4 对齐边界：group 1 在 token 3 完成，pos=5 不是边界）
        let a = QsaStepArrays::build(cfg(), &[6], &[0, 1], &[&blocks], StepWidths::graph(1, 3))
            .expect("arrays");
        assert_eq!(a.tokens(), 1);
        assert_eq!(a.work_width(), 1);
        assert_eq!(a.work_slot[0].to_bits(), PAD_SLOT);
        assert_eq!(a.visible[0].to_bits(), 1); // (5+1)/4 = 1
                                               // pos=7 ⇒ group 1 边界，slot = block[0]*8 + 1 = 57
        let a = QsaStepArrays::build(cfg(), &[8], &[0, 1], &[&blocks], StepWidths::graph(1, 3))
            .expect("arrays");
        assert_eq!(a.work_slot[0].to_bits(), 57);
        assert_eq!(a.visible[0].to_bits(), 2);
    }

    /// 定宽不足 = 响亮拒（绝不截断）。
    #[test]
    fn arrays_rejects_overflowing_work_width() {
        let blocks = vec![7u32, 9, 11];
        let e = QsaStepArrays::build(
            cfg(),
            &[8],
            &[0, 1],
            &[&blocks],
            StepWidths {
                work: Some(0),
                page_table: Some(3),
            },
        )
        .err()
        .expect("必须 Err");
        assert!(format!("{e:?}").contains("超过槽宽"), "{e:?}");
    }

    /// 未定宽：条数 = 实际（eager 路形状不漂移）。
    #[test]
    fn arrays_exact_width_by_default() {
        let blocks = vec![7u32, 9, 11];
        let a = QsaStepArrays::build(cfg(), &[8], &[0, 1], &[&blocks], StepWidths::default())
            .expect("arrays");
        assert_eq!(a.work_width(), 1); // pos=7 ⇒ 恰一个边界
        let a = QsaStepArrays::build(cfg(), &[6], &[0, 1], &[&blocks], StepWidths::default())
            .expect("arrays");
        assert_eq!(a.work_width(), 0); // pos=5 ⇒ 无边界
    }
}
