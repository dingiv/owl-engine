//! **Qwen4 QSA 每步 metadata 装配**（engine 侧入口；2026-12-05）。
//!
//! 实现在 `owl_models::layers::qwen4::qsa::step::QsaStepOwned`（2026-12-12
//! 上移：同一个物化点也被 Qwen4 MTP 草稿链使用，接口不设两套）：
//!
//! 1. 把引擎手里的 `(seq_lens, query_start, 物理块链)` 摊成
//!    `paged::build_metadata` 的入参；
//! 2. 把 meta 向量转成设备小表（`from_host`，与 GDN 表同律：每步一张，零 D2H）；
//! 3. 给出 [`QsaStepTables`] 的借用视图（ctx 只借、不拥有）。
//!
//! **不做**：页分配（store 的事）、prefix 命中（store 的事）、selection 回读
//! （核内闭环，零 D2H）。缺失输入一律 `Err`，不静默取 0 号页。

use owl_iface::contract::{Dtype, ModelError};
use owl_models::layers::qwen4::qsa::step::{QsaTableArena, QsaTableDims};
use owl_models::layers::qwen4::qsa::paged::{build_metadata, gmax_for_ctx, QsaPagedCfg};
use owl_models::layers::qwen4::qsa::QsaStepTables;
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

/// **一步 QSA 表的校验 + 计算**（`build`/`build_in` 的唯一计算面）。
///
/// 含 A6 页映射自洽门（2026-12-15）：`prepare_compress` 写 `work_slot`，indexer
/// 读 `block_table[g/states]*states + g%states` —— 两者必须逐 group 相等
/// （不等 = 写一处、读另一处，会静默读陈旧页）。
fn step_host_checked(
    cfg: QsaPagedCfg,
    seq_lens: &[usize],
    query_start: &[usize],
    blocks: &[&[u32]],
    gmax: usize,
) -> Result<QsaStepHost, ModelError> {
    let h = qsa_step_host(cfg, seq_lens, query_start, blocks, gmax, None)?;
    let states = cfg.states_per_block();
    for (i, &g) in h.wgroup.iter().enumerate() {
        let g = g as usize;
        let page = g / states;
        let phys = *h.bt.get(page).ok_or_else(|| ModelError::EngineInvariant {
            what: format!(
                "QSA 步表: group {g} 的页 {page} 越出块表（{} 项）",
                h.bt.len()
            ),
        })?;
        let want = phys * states as u32 + (g % states) as u32;
        if h.wslot[i] != want {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "QSA 页映射不一致: group {g} work_slot={} 而 block_table 推得 {want}\
                     （phys={phys}, states={states}）",
                    h.wslot[i]
                ),
            });
        }
    }
    Ok(h)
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
        let h = step_host_checked(cfg, seq_lens, query_start, blocks, gmax)?;
        Ok(Self {
            gmax: h.gmax,
            w_cap: h.w_cap,
            token_to_req: TensorOps::from_host(
                Dtype::U32,
                vec![h.t2r.len()],
                &u32b(&h.t2r),
            ),
            logical_pos: TensorOps::from_host(Dtype::U32, vec![h.lpos.len()], &u32b(&h.lpos)),
            visible: TensorOps::from_host(Dtype::U32, vec![h.vis.len()], &u32b(&h.vis)),
            work_seq: TensorOps::from_host(Dtype::U32, vec![h.wseq.len()], &u32b(&h.wseq)),
            work_group: TensorOps::from_host(Dtype::U32, vec![h.wgroup.len()], &u32b(&h.wgroup)),
            work_slot: TensorOps::from_host(Dtype::U32, vec![h.wslot.len()], &u32b(&h.wslot)),
            work_pos: TensorOps::from_host(Dtype::F32, vec![h.wpos.len()], &f32b(&h.wpos)),
            seq_base: TensorOps::from_host(Dtype::U32, vec![h.base.len()], &u32b(&h.base)),
            query_start: TensorOps::from_host(Dtype::U32, vec![h.qstart.len()], &u32b(&h.qstart)),
            block_table_u32: TensorOps::from_host(
                Dtype::U32,
                vec![h.base.len(), h.bt.len() / h.base.len().max(1)],
                &u32b(&h.bt),
            ),
            block_table_f32: {
                let v: Vec<f32> = h.bt.iter().map(|&b| b as f32).collect();
                TensorOps::from_host(
                    Dtype::F32,
                    vec![h.base.len(), h.bt.len() / h.base.len().max(1)],
                    &f32b(&v),
                )
            },
        })
    }

    /// **arena 口径**（2026-12-17；prefill 生产路）：11 张表各占一段。
    ///
    /// 与 [`Self::build`] 同校验、同内容，差别只在"表的身份怎么定"：
    /// `build` = 每表一个 `Op::Htod` 叶（每张表一次设备排空）；`build_in` =
    /// 一张 arena + 记账式写（零排空），叶子身份 `(arena, seg)` 建叶时定死。
    ///
    /// 返回的 arena id 由**调用方归还**（`free_layout`；prefill 走 chunk 账）。
    pub(crate) async fn build_in<D: owl_iface::contract::DeviceClient>(
        face: &mut D,
        name: &str,
        cfg: QsaPagedCfg,
        seq_lens: &[usize],
        query_start: &[usize],
        blocks: &[&[u32]],
        gmax: usize,
    ) -> Result<(Self, QsaTableArena), ModelError> {
        let h = step_host_checked(cfg, seq_lens, query_start, blocks, gmax)?;
        let s = h.base.len();
        let stride = h.bt.len() / s.max(1);
        let dims = QsaTableDims {
            tokens: h.t2r.len(),
            work: h.wseq.len(),
            seqs: s,
            stride,
        };
        let arena = QsaTableArena::alloc(face, name, &dims).await?;
        let bt_f32: Vec<f32> = h.bt.iter().map(|&b| b as f32).collect();
        let writes: [(&owl_iface::contract_vocab::Segment, Dtype, Vec<u8>); 11] = [
            (&arena.token_to_req, Dtype::U32, u32b(&h.t2r)),
            (&arena.logical_pos, Dtype::U32, u32b(&h.lpos)),
            (&arena.visible, Dtype::U32, u32b(&h.vis)),
            (&arena.work_seq, Dtype::U32, u32b(&h.wseq)),
            (&arena.work_group, Dtype::U32, u32b(&h.wgroup)),
            (&arena.work_slot, Dtype::U32, u32b(&h.wslot)),
            (&arena.work_pos, Dtype::F32, f32b(&h.wpos)),
            (&arena.seq_base, Dtype::U32, u32b(&h.base)),
            (&arena.query_start, Dtype::U32, u32b(&h.qstart)),
            (&arena.block_table_u32, Dtype::U32, u32b(&h.bt)),
            (&arena.block_table_f32, Dtype::F32, f32b(&bt_f32)),
        ];
        // **一条命令写完整张 QSA arena**（每写一个流回调 ⇒ 11 条 = 11 个回调，
        // 回调会打断提交批处理，实测 +9ms/chunk 的同源成本）。
        let batch: Vec<owl_iface::contract_vocab::SegWrite> = writes
            .into_iter()
            .filter(|(_, _, data)| !data.is_empty())
            .map(|(sg, dtype, bytes)| owl_iface::contract_vocab::SegWrite {
                arena: sg.arena,
                seg: sg.seg,
                off_bytes: 0,
                dtype,
                bytes,
            })
            .collect();
        if !batch.is_empty() {
            face.write_segs_queued(&batch).await?;
        }
        let seg = |sg: owl_iface::contract_vocab::Segment, dt: Dtype, shape: Vec<usize>| {
            TensorOps::seg(sg.arena, sg.seg, dt, shape)
        };
        Ok((
            Self {
                gmax: h.gmax,
                w_cap: h.w_cap,
                token_to_req: seg(arena.token_to_req, Dtype::U32, vec![dims.tokens]),
                logical_pos: seg(arena.logical_pos, Dtype::U32, vec![dims.tokens]),
                visible: seg(arena.visible, Dtype::U32, vec![dims.tokens]),
                work_seq: seg(arena.work_seq, Dtype::U32, vec![dims.work]),
                work_group: seg(arena.work_group, Dtype::U32, vec![dims.work]),
                work_slot: seg(arena.work_slot, Dtype::U32, vec![dims.work]),
                work_pos: seg(arena.work_pos, Dtype::F32, vec![dims.work]),
                seq_base: seg(arena.seq_base, Dtype::U32, vec![s]),
                query_start: seg(arena.query_start, Dtype::U32, vec![s + 1]),
                block_table_u32: seg(arena.block_table_u32, Dtype::U32, vec![s, stride]),
                block_table_f32: seg(arena.block_table_f32, Dtype::F32, vec![s, stride]),
            },
            arena,
        ))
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

/// **一步 QSA 表的 host 向量**（图档填槽 / eager `from_host` 共用一份）。
///
/// 与 [`QsaStep`] 的差别：那个是**已经上传**的设备小表；这个只是 host 数值，
/// 由调用方决定装填方式（图输入槽 / `from_host`）。
pub(crate) struct QsaStepHost {
    pub(crate) gmax: usize,
    pub(crate) t2r: Vec<u32>,
    pub(crate) lpos: Vec<u32>,
    pub(crate) vis: Vec<u32>,
    pub(crate) wseq: Vec<u32>,
    pub(crate) wgroup: Vec<u32>,
    pub(crate) wslot: Vec<u32>,
    pub(crate) wpos: Vec<f32>,
    pub(crate) base: Vec<u32>,
    pub(crate) qstart: Vec<u32>,
    /// 物理页表（长度 = 传入的 stride；不足补 0）
    pub(crate) bt: Vec<u32>,
    pub(crate) w_cap: Option<usize>,
}

/// **页表按池宽补齐**（2026-12-17 首 token 漂移案定谳）。
///
/// **为什么必须补到池页数**：`QsaStep` 的页表 stride 会被内核当成 `max_pages`，
/// 而内核用它做**池页号上界门**（2026-12-16 越界案加的）：
///
/// ```text
/// const int phys = block_table[req * max_pages + pg];
/// if (phys >= max_pages) { 丢弃该 cell }   // ← 门把 stride 当成了池页数
/// ```
///
/// stride = 链长时，任何**合法**池页号 ≥ 链长的页都会被判越界丢掉
/// （实测设备 printf：`[qsa-indexer] 块表页号越界 phys=2 max_pages=2`——
/// 链长 2 页、池 4 页、页 2 是刚分配的真页）。后果：indexer 的可打分组
/// 被成批丢掉（短 prompt 链短 ⇒ 几乎全丢）⇒ selection 空/稀疏 ⇒
/// 首 token 换成另一串、解码退化成重复数字。因为它按**池落点**生效，
/// 历史上一直被误读成“数值彩票”。
///
/// 图档早就按池宽补（`draft/qwen4_mtp/graph.rs`），**eager 路漏了** ——
/// 本函就是那个唯一补点。顺带做**响亮校验**：块链里的页号必须 < 池页数
/// （store 侧不变量；越界绝不静默补 0）。
pub(crate) fn pad_bt_to_pool(chain: &[u32], nb: usize) -> Result<Vec<u32>, ModelError> {
    if nb == 0 {
        return Err(ModelError::EngineInvariant {
            what: "QSA 页表补齐: 池页数为 0（paged 池必须先分配）".into(),
        });
    }
    if chain.len() > nb {
        return Err(ModelError::EngineInvariant {
            what: format!("QSA 页表补齐: 块链 {} 页 > 池宽 {nb} 页", chain.len()),
        });
    }
    if let Some((i, &p)) = chain
        .iter()
        .enumerate()
        .find(|(_, p)| **p as usize >= nb)
    {
        return Err(ModelError::EngineInvariant {
            what: format!("QSA 页表补齐: 块链第 {i} 项页号 {p} ≥ 池宽 {nb}（store 块账越界）"),
        });
    }
    let mut flat = vec![0u32; nb];
    flat[..chain.len()].copy_from_slice(chain);
    Ok(flat)
}

/// 构造一步的 QSA host 表。
///
/// `work_pad = Some(n)` ⇒ 把 `work_*` **补齐到 n 项**（图输入槽是定宽的），
/// 空位按 decode/verify 图的约定写 `wslot = u32::MAX`（核首行即跳）。
pub(crate) fn qsa_step_host(
    cfg: QsaPagedCfg,
    seq_lens: &[usize],
    query_start: &[usize],
    blocks: &[&[u32]],
    gmax: usize,
    work_pad: Option<usize>,
) -> Result<QsaStepHost, ModelError> {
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
    let mut wseq: Vec<u32> = meta.k_work.iter().map(|k| k.seq).collect();
    let mut wgroup: Vec<u32> = meta.k_work.iter().map(|k| k.group).collect();
    let mut wslot: Vec<u32> = meta.k_work.iter().map(|k| k.slot).collect();
    let mut wpos: Vec<f32> = meta
        .k_work
        .iter()
        .map(|k| (k.group * cfg.compress as u32) as f32)
        .collect();
    if let Some(n) = work_pad {
        if wseq.len() > n {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "QSA 步表: 工作项 {} 超过定宽槽 {n}（本步 query 数不够覆盖完成的 group）",
                    wseq.len()
                ),
            });
        }
        wseq.resize(n, 0);
        wgroup.resize(n, 0);
        wslot.resize(n, u32::MAX);
        wpos.resize(n, 0.0);
    }
    let max_vis = meta.visible_groups.iter().copied().max().unwrap_or(0) as usize;
    Ok(QsaStepHost {
        gmax,
        t2r: meta.token_to_req,
        lpos: meta.logical_positions,
        vis: meta.visible_groups,
        wseq,
        wgroup,
        wslot,
        wpos,
        base: meta.seq_base,
        qstart: meta.query_start,
        bt: flat.iter().map(|&x| x as u32).collect(),
        w_cap: Some(max_vis.saturating_mul(cfg.compress as usize)),
    })
}

#[cfg(test)]
mod pad_bt_tests {
    use super::pad_bt_to_pool;

    /// 链短于池宽：补到池宽、前缀逐位保留（内核拿 stride 当**池页上界门**，
    /// 不补就会把合法页当越界丢掉 —— 2026-12-17 首 token 漂移案）。
    #[test]
    fn pads_chain_to_pool_width() {
        let v = pad_bt_to_pool(&[3, 5], 8).expect("补齐");
        assert_eq!(v, vec![3, 5, 0, 0, 0, 0, 0, 0]);
    }

    /// 整链刚好等于池宽：原样。
    #[test]
    fn full_chain_unchanged() {
        let v = pad_bt_to_pool(&[2, 0, 1], 3).expect("补齐");
        assert_eq!(v, vec![2, 0, 1]);
    }

    /// 页号 ≥ 池宽 = store 块账越界：**响亮拒**（不静默补 0 —— 补 0 会把
    /// "读错页"变成静默的 0 号页）。
    #[test]
    fn rejects_page_beyond_pool() {
        let e = pad_bt_to_pool(&[0, 4], 4).expect_err("页号 4 ≥ 池宽 4 必须报错");
        let msg = format!("{e}");
        assert!(msg.contains("页号 4"), "错误信息要点名页号: {msg}");
    }

    /// 链比池还长：结构性错。
    #[test]
    fn rejects_chain_longer_than_pool() {
        assert!(pad_bt_to_pool(&[0, 1, 2], 2).is_err());
    }

    /// 池页数为 0：未分配池就建表 → 拒。
    #[test]
    fn rejects_zero_pool() {
        assert!(pad_bt_to_pool(&[], 0).is_err());
    }
}
