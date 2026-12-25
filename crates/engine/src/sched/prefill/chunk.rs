//! 块式 prefill(树根装配与执行;taps/encode/BISECT 取证)
use super::*;
use crate::utils::fnv1a64;

use crate::engine::EngineKnobs;
use crate::engine::StepProbes;
use crate::spec::DraftHead as _;
use owl_iface::contract::ModelError;
use owl_store::Store;

// ============================================================================
// chunk host 侧输入表(自 `feat/prefill-graph` 择取,2026-10-15;**不含图路**)
// ============================================================================
//
// 为什么收成结构:这些表的取值逻辑原先散在本文件里(FI 四件套 / slots / lens /
// ids / pos / seq_cu / gdn_slot),而 XQA prefill 臂需要**同一批值**(页链/整请求
// 长/位掩码)⇒ 抽成唯一取值点(纯计算:零 await/零设备/零副作用)。
// 顺带收敛:eager 的 slots/lens/gdn_slot 由**逐层各一份**收成**共享一份**
// (值逐字节相同 ⇒ 零行为变化,纯命令数下降)。
//
// ⚠️ 上游的图路(prefill-graph S0/S1)未取;本结构只服务 eager 路 + XQA 表件。
/// **INT8 稠密 prefill 的块表值**（= 本 chunk 的会话链，而不是持久
/// `bt_leaf` 的陈旧前缀）。
///
/// 背景：`select_partial` 关掉 Strict 准入地板后，会话链按 chunk 增量
/// `ensure_for_len`；`bt_leaf` 只在 turn 起点写一次。INT8 prefill 核直接读
/// `block_tables` 取物理页 ⇒ 新页不在表里时会被当成 0 号页（静默错页）。
/// FP8 走 FI 表（`indices` 每 chunk 从 `bt_chain` 重建）所以不受影响。
///
/// 视图页链（`past_view`）仍走 `select_view_leaf`，本函数只服务稠密 chunk。
fn dense_int8_bt_values(bt_chain: &[u32]) -> Result<Vec<f32>> {
    if let Some((i, _)) = bt_chain
        .iter()
        .enumerate()
        .find(|(_, b)| owl_store::protocol::is_host_placeholder(**b))
    {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "INT8 稠密 prefill 的会话链第 {i} 项是宿主占位符（{} 项）—— \
                 应走视图页表，不能把占位符当页号喂核",
                bt_chain.len()
            ),
        });
    }
    Ok(bt_chain.iter().map(|b| *b as f32).collect())
}

/// **本 chunk 的设备输入束**(S6i):KV/GDN 逐层缓冲 + 五张逐行叶子 + 块表。
///
/// 为什么成对象:这些叶子全是**池缓冲的视图**(地址由 `StatePool` 拥有)——
/// 执行函数只该拿"一手交齐"的束去建 `ForwardCtx`,不该逐行摊开 9 个 `let`
/// 与两段 `map`(旧形 40 行,一改池几何就要在 5 处同步)。
pub(crate) struct ChunkInputs {
    pub kvs_step: Vec<KvBuffers>,
    pub gdns_step: Vec<GdnBuffers>,
    pub ids_t: TensorOps,
    pub pos_t: TensorOps,
    pub slots_leaf: TensorOps,
    pub lens_leaf: TensorOps,
    pub gdn_slot: TensorOps,
    pub seq_cu: TensorOps,
}

// ============================================================================
// 本 chunk 的小表 arena（2026-12-17）
// ============================================================================
//
// **为什么换掉 M5-c 的"小表 htod 场地"**：那块场地把多张表塞进一块共享内存，
// 偏移记在**每次 eval 新建的**侧表里 —— 跨 eval 复用一个块（turn 域行表）就会
// 丢掉偏移、核按 offset 0 读到隔壁表（2026-12-16 NaN 案）。
//
// 现在：客户端只声明**段**（字段名 = 槽语义），偏移由服务端账房算，叶子的身份
// `(arena, seg)` 在**建叶时**定死 ⇒ "按 offset 0 读错表"在协议上不可表达。
//
// 可选表（SWA 环 / INT8 块表 / PLE 槽 / VLM 两表）用 `max(1)` 占位：本 chunk
// 不用它们时不建叶子、不写字节（段在账上存在，但没人读）。
/// **本 chunk 的段声明维度**（全部随 chunk 变 ⇒ 不能用 `arena_layout!` 的
/// 编译期字段形态；这里把"字段 ↔ 段号"的映射**只写一处**）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkArenaDims {
    pub t: usize,
    pub n_swa: usize,
    pub n_cu: usize,
    pub n_bt: usize,
    pub n_vlm: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkTableArena {
    pub slots: owl_iface::contract_vocab::Segment,
    pub slots_swa: owl_iface::contract_vocab::Segment,
    pub lens: owl_iface::contract_vocab::Segment,
    pub gdn_slot: owl_iface::contract_vocab::Segment,
    pub ids: owl_iface::contract_vocab::Segment,
    pub pos: owl_iface::contract_vocab::Segment,
    pub seq_cu: owl_iface::contract_vocab::Segment,
    pub bt: owl_iface::contract_vocab::Segment,
    pub ple_slot: owl_iface::contract_vocab::Segment,
    pub vlm_idx: owl_iface::contract_vocab::Segment,
    pub vlm_pos: owl_iface::contract_vocab::Segment,
}

/// 持久化 prefill 小表 arena（按最大需求分配一次，跨 chunk/turn 复用）。
///
/// 旧实现每 chunk `alloc_layout` + `free_layout`：服务端默认池分配在深上下文/
/// 内存紧张时会把主机扣到流追上（实测 145k 档 **~150 ms/chunk**，5 chunk 就是
/// ~0.75s TTFT）。小表 arena 只有几十 KB，且写入与消费都在 COMPUTE 同流 FIFO
/// ⇒ 固定一块最大尺寸 arena，写同位置覆盖，流序天然安全。
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChunkArenaCache {
    pub dims: ChunkArenaDims,
    pub arena: ChunkTableArena,
}

impl ChunkTableArena {
    /// 段数（字段 = 段，顺序即段号）。
    pub(crate) const N_SEGS: usize = 11;

    /// 段声明（**唯一** 的字段 ↔ 槽语义真源；服务端按此 bump 偏移）。
    fn decls(d: &ChunkArenaDims) -> Vec<owl_iface::contract_vocab::SegDecl> {
        use owl_iface::contract_vocab::{SegDecl, SegKind};
        let f32_ = Dtype::F32;
        vec![
            SegDecl::new(f32_, d.t, 8, SegKind::SlotTable), // slots
            SegDecl::new(f32_, d.n_swa, 8, SegKind::SlotTable), // slots_swa
            SegDecl::new(f32_, d.t, 8, SegKind::Generic),   // lens
            SegDecl::new(f32_, 1, 8, SegKind::Generic),     // gdn_slot
            SegDecl::new(f32_, d.t, 8, SegKind::TokenIdx),  // ids
            SegDecl::new(f32_, d.t, 8, SegKind::Generic),   // pos
            SegDecl::new(f32_, d.n_cu, 8, SegKind::Generic), // seq_cu
            SegDecl::new(f32_, d.n_bt, 8, SegKind::PageTable), // bt
            SegDecl::new(f32_, 1, 8, SegKind::SlotTable),   // ple_slot
            SegDecl::new(f32_, d.n_vlm, 8, SegKind::TokenIdx), // vlm_idx
            SegDecl::new(f32_, d.n_vlm, 8, SegKind::PosTable), // vlm_pos
        ]
    }

    /// 申请：服务端算布局、分配、发 arena id；段号 = 上面的声明顺序。
    pub(crate) async fn alloc<D: owl_iface::contract::DeviceClient>(
        face: &mut D,
        name: &str,
        d: &ChunkArenaDims,
    ) -> Result<Self> {
        use owl_iface::contract_vocab::Segment;
        let (arena, m) = face.alloc_layout(&Self::decls(d), 0, name).await?;
        if m.segs.len() != Self::N_SEGS {
            return Err(ModelError::EngineInvariant {
                what: format!(
                    "prefill arena: 服务端回执 {} 段 ≠ 声明 {} 段（布局契约失守）",
                    m.segs.len(),
                    Self::N_SEGS
                ),
            });
        }
        Ok(Self {
            slots: Segment::new(arena, 0),
            slots_swa: Segment::new(arena, 1),
            lens: Segment::new(arena, 2),
            gdn_slot: Segment::new(arena, 3),
            ids: Segment::new(arena, 4),
            pos: Segment::new(arena, 5),
            seq_cu: Segment::new(arena, 6),
            bt: Segment::new(arena, 7),
            ple_slot: Segment::new(arena, 8),
            vlm_idx: Segment::new(arena, 9),
            vlm_pos: Segment::new(arena, 10),
        })
    }
}

/// **打包的本 chunk 逐行小表**（纯 host；一次写进 arena 的对应段）。
///
/// 旧实现把它们拼成一块 `pack` 再用 6 个 `slice_view` 切开 —— 切片在 arena 里
/// **不可表达**（`Arg::Segment` 没有偏移，这是设计目标）⇒ 改成一段一表。
pub(crate) struct ChunkPack {
    slots: Vec<f32>,
    /// 空 = 本池没有 SWA 环（`slots_swa` 段被 `max(1)` 占位即可）
    swa: Vec<f32>,
    lens: Vec<f32>,
    gdn_slot: f32,
    ids: Vec<f32>,
    pos: Vec<f32>,
    seq_cu: Vec<f32>,
}

/// 一条 f32 表的写记录（`None` = 本 chunk 不用该段 ⇒ 不发）。
fn seg_write_f32(
    seg: owl_iface::contract_vocab::Segment,
    v: &[f32],
) -> Option<owl_iface::contract_vocab::SegWrite> {
    if v.is_empty() {
        return None; // 空表 = 本 chunk 不用这一段（`max(1)` 占位）
    }
    Some(owl_iface::contract_vocab::SegWrite {
        arena: seg.arena,
        seg: seg.seg,
        off_bytes: 0,
        dtype: Dtype::F32,
        bytes: v.iter().flat_map(|f| f.to_le_bytes()).collect(),
    })
}

/// **一次写完整张 arena**（记账式：不等回执，错误由 chunk 边界的 `settle` 上抛）。
///
/// 为什么必须一条命令：每次写要挂一个流回调收尾，回调会打断提交批处理 ——
/// 单发 19 张表/chunk 实测 **+9 ms/chunk**（−7% 吞吐）。合成一条 = 一个回调。
async fn write_arena<D: owl_iface::contract::DeviceClient>(
    face: &mut D,
    writes: Vec<Option<owl_iface::contract_vocab::SegWrite>>,
    what: &str,
) -> Result<()> {
    let writes: Vec<owl_iface::contract_vocab::SegWrite> = writes.into_iter().flatten().collect();
    if writes.is_empty() {
        return Ok(());
    }
    face.write_segs_queued(&writes)
        .await
        .map_err(|e| ModelError::Msg(format!("prefill arena({what}): 批量写段失败 :: {e}")))
}

impl ChunkInputs {
    /// **本 chunk 的打包表(纯 host)**:所有逐行小表的唯一取值点。
    ///
    /// 旧形态 = 拼成一块 `pack` + 6 个 `slice_view`（2026-12-04 为了"一次 Htod
    /// 装全部小表"）。arena 档下**切片不可表达**（`Arg::Segment` 无偏移）⇒
    /// 改成一段一表：语义更硬（字段名 = 槽语义），且每张表各自有身份。
    pub(crate) fn pack(pool: &crate::mem::StatePool, tb: &ChunkTables, t: usize) -> ChunkPack {
        let has_swa = pool.kv_has_swa();
        let swa_limit = pool.swa_slot_limit().max(1);
        // SWA 环是**逻辑 token 位置**的环（`pos % swa_cells`），不是全量池
        // 物理槽的环：全量池的物理页由 store 自由链分配，页号带任意基址；
        // 拿物理槽取模会让 `bt_swa` 与写入槽在页号基址非 0 时错位。
        let swa: Vec<f32> = if has_swa {
            (tb.kv_base..tb.kv_base + t)
                .map(|pos| (pos % swa_limit) as f32)
                .collect()
        } else {
            Vec::new()
        };
        ChunkPack {
            slots: tb.slots.clone(),
            swa,
            lens: tb.lens.clone(),
            gdn_slot: tb.gdn_slot,
            ids: tb.ids.clone(),
            pos: tb.pos.clone(),
            seq_cu: tb.seq_cu.clone(),
        }
    }

    /// 由 **arena 段句柄** + 池的层视图构造（写字节由调用方在 alloc 后立即做）。
    ///
    /// 叶子全是 `Op::Seg`（身份 = `(arena, seg)`，建叶时定死）—— 没有偏移、
    /// 没有侧表、没有"按 offset 0 读整块"的可能。
    pub(crate) fn build(
        pool: &crate::mem::StatePool,
        tb: &ChunkTables,
        t: usize,
        bt_leaf: TensorOps,
        a: &ChunkTableArena,
    ) -> Self {
        let seg = |s: owl_iface::contract_vocab::Segment, shape: Vec<usize>| {
            TensorOps::seg(s.arena, s.seg, Dtype::F32, shape)
        };
        let slots_leaf = seg(a.slots, vec![t]);
        let slots_swa_leaf = if pool.kv_has_swa() {
            seg(a.slots_swa, vec![t])
        } else {
            // 无 SWA 环 ⇒ 与 slots 同一张表（同一身份，零拷贝）
            slots_leaf.clone()
        };
        let bt_swa = pool.bt_swa_leaf().unwrap_or_else(|| bt_leaf.clone());
        let lens_leaf = seg(a.lens, vec![t]);
        let gdn_slot = seg(a.gdn_slot, vec![1]);
        let kvs_step: Vec<KvBuffers> = pool
            .kv_caches()
            .iter()
            .enumerate()
            .map(|(i, (k, v))| KvBuffers {
                k_cache: k.clone(),
                v_cache: v.clone(),
                slots: if pool.kv_is_swa(i) {
                    slots_swa_leaf.clone()
                } else {
                    slots_leaf.clone()
                },
                kv_lens: lens_leaf.clone(),
                block_tables: if pool.kv_is_swa(i) {
                    bt_swa.clone()
                } else {
                    bt_leaf.clone()
                },
                int8: pool.kv_int8_planes(i),
            })
            .collect();
        let gdns_step = pool
            .gdn_caches()
            .iter()
            .map(|g| GdnBuffers {
                conv_q: g.conv_q.clone(),
                conv_k: g.conv_k.clone(),
                conv_v: g.conv_v.clone(),
                rec: g.rec.clone(),
                slots: gdn_slot.clone(),
            })
            .collect();
        Self {
            kvs_step,
            gdns_step,
            ids_t: seg(a.ids, vec![t]),
            pos_t: seg(a.pos, vec![t]),
            slots_leaf,
            lens_leaf,
            gdn_slot,
            seq_cu: seg(a.seq_cu, vec![tb.seq_cu.len()]),
        }
    }
}

pub(crate) struct ChunkTables {
    pub ids: Vec<f32>,
    pub pos: Vec<f32>,
    /// 本 chunk 首 token 的绝对 KV 位置（SWA 环用它，不用全量池物理槽）
    pub kv_base: usize,
    /// KV 槽(物理页槽;legacy = 恒等直排)
    pub slots: Vec<f32>,
    pub lens: Vec<f32>,
    pub gdn_slot: f32,
    /// `[0, t]`(attn/gdn 的 cu_seqlens)
    pub seq_cu: Vec<f32>,
    /// 请求的**完整物理块链**（host；QSA metadata 的页表真源）。
    ///
    /// 与 `slots` 同源（`slots` 是它的逐 token 展开）；QSA 的 compressed
    /// 平面和主池共用同一张表，因此这里必须给**全链**（含 prefix 页）。
    pub bt: Vec<u32>,
    pub fi: Option<FiTables>,
    /// **建 FI 表时用的 `ctx_total`**(= `base_for_len + t`;单源)。
    ///
    /// 为什么必须带出来:模型层喂核的 `ctx_total` 默认是 `ctx_base + tokens`
    /// (**绝对**口径)。子集档下两者差 `base − view_tokens` ⇒ 核会越过
    /// `indptr` 读越界页号、静默喂垃圾(2026-10-28 定谳的长上下文塌陷)。
    /// `prefill_chunk_enqueue` 用它做**硬断**,把这条口径错配焊死。
    pub fi_ctx: Option<usize>,
}

/// FlashInfer 表四件套(U32 位型;`nb_used` = 本 chunk 实际覆盖页数)
pub(crate) struct FiTables {
    pub q_cu: Vec<u32>,
    pub indices: Vec<u32>,
    pub indptr: Vec<u32>,
    pub last_len: Vec<u32>,
    pub nb_used: usize,
}

impl ChunkTables {
    /// 构造本 chunk 的表(纯计算:无 await、无设备、无副作用)。
    ///
    /// `past = Some((pages, tokens))` ⇒ 本 chunk 的"过去"由**子集页链**表达
    /// (选中块;`tokens` = 子集 token 数),`context_lens[t'] = tokens + (p+1−recall)`。
    /// 语义 = 稀疏注意力:被踢出工作集的块**不参与**本 chunk 的过去。
    ///
    /// `slots` **不变**(新 token 仍写自己会话链的槽)⇒ 与下沉/回灌正交。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_view(
        ids: &[u32],
        base: usize,
        t: usize,
        paged: bool,
        page: usize,
        bt_chain: &[u32],
        gdn_slot_v: usize,
        fi_face: bool,
        past: Option<(&[u32], usize)>,
        positions: Option<&[[i32; 3]]>,
    ) -> Result<Self> {
        let seq =
            |start: usize, n: usize| -> Vec<f32> { (0..n).map(|i| (start + i) as f32).collect() };
        let slots = if paged {
            (base..base + t)
                .map(|pos| {
                    let b = bt_chain[pos / page];
                    (b * page as u32 + (pos % page) as u32) as f32
                })
                .collect()
        } else {
            seq(base, t)
        };
        // **过去视图**:表 = 子集页链;`lens[t'] = 子集 token + (base + t' + 1 − past_base)`
        let (tbl, lens, base_for_len) = match past {
            Some((pages, tokens)) if paged => {
                // `tokens` = **本 chunk 起点**处的可见 token 数(视图等效偏移;
                // 契约见 `coverage.rs::past_view_of`)。它同时喂两处:
                //   ① `lens[i] = tokens + i + 1`(本 chunk 第 i 行的可见数 —— 因果正确)
                //   ② `fi_tables_view(base_for_len, ..)` —— **等效偏移**契约:
                //      核按 `ctx_total = base_for_len + t` 反推因果前缀长与末页有效数;
                //      误传真实 `base` ⇒ `last_len` ≈ 全 ctx ⇒ 注意力窗口 O(ctx)。
                (pages.to_vec(), Vec::new(), tokens)
            }
            _ => (bt_chain.to_vec(), seq(base + 1, t), base),
        };
        let lens = if lens.is_empty() {
            // 子集档:每行 = 子集 token + 本 chunk 已见行数(= 本 chunk 位置偏移)
            (0..t).map(|i| (base_for_len + i + 1) as f32).collect()
        } else {
            lens
        };
        // ⚠️ **传 `base_for_len`(视图等效偏移),不是 `base`** —— 子集档下两者差
        // `base − recall_pos`(随 ctx 增长);传错的后果 = 注意力窗口 = 全 ctx
        // (O(ctx)/chunk ⇒ 总 O(ctx²))+ 末页读越界(2026-10-19 定谳)。
        let fi = if fi_face {
            Some(fi_tables_view(base_for_len, t, &tbl, page)?)
        } else {
            None
        };
        // **视图账逐 chunk 取证**(2026-10-28;`--log-level debug` 可见):
        // 稀疏 prefill 的硬塌(collapse)要逐 chunk diff 才能定位 —— 一行里把
        // "链长 vs 记账长度 vs FI 四件套 vs 本 chunk 写入槽"全摆出来。
        owl_shared::log_debug!(
            "view-acc",
            "base={base} t={t} paged={paged} page={page} view={:?} view_tokens={} ctx_total={} \
             need={} last_len={:?} idx_first={:?} idx_last={:?} lens_first={:?} lens_last={:?} \
             slot_first={:?} slot_last={:?} bt_len={}",
            past.map(|(p, n)| (p.len(), n)),
            base_for_len,
            base_for_len + t,
            (base_for_len + t).div_ceil(page.max(1)).max(1),
            fi.as_ref().map(|f| f.last_len.clone()),
            fi.as_ref().map(|f| f.indices.first().copied()),
            fi.as_ref().map(|f| f.indices.last().copied()),
            lens.first().copied(),
            lens.last().copied(),
            slots.first().copied(),
            slots.last().copied(),
            bt_chain.len()
        );
        Ok(Self {
            fi_ctx: fi.as_ref().map(|_| base_for_len + t),
            kv_base: base,
            ids: ids.iter().map(|v| *v as f32).collect(),
            pos: match positions {
                Some(p) => {
                    if p.len() < base + t {
                        return Err(ModelError::Msg(format!(
                            "ChunkTables: 位置表 {} 短于 [{}..{})",
                            p.len(),
                            base,
                            base + t
                        )));
                    }
                    // `ChunkTables.pos` 是**标量 rope 槽**(长度 t);m-RoPE
                    // 的三轴表由 VLM 注入面覆盖(`ctx.pos = vlm_pos`)。
                    p[base..base + t].iter().map(|v| v[0] as f32).collect()
                }
                None => seq(base, t),
            },
            slots,
            lens,
            gdn_slot: gdn_slot_v as f32,
            seq_cu: vec![0.0, t as f32],
            bt: bt_chain.to_vec(),
            fi,
        })
    }
}

/// FI 表四件套(**子集档**;B-3e-2 第 3 项):页链 = 传入的 `tbl`(可能 = 子集),
/// `last_len` = 末页在本**视图**内的有效行数(= 视图 token 数 − (nb_used−1)·page)。
fn fi_tables_view(base: usize, t: usize, tbl: &[u32], page: usize) -> Result<FiTables> {
    // 视图内 token 数:本 chunk 之前覆盖的页 × page 中**属于视图的部分**
    // —— 由调用方把 base 换成"视图起点等效偏移"后即 ctx_total 口径自洽
    let ctx_total = base + t;
    let nb = tbl.len();
    // 同 `fi_tables`:链短于覆盖页数 = 账本失守 ⇒ 响亮拒(子集档的 `tbl` 是
    // **视图页链**,其长度必须与"视图 token 数 ÷ 页"自洽 —— 契约见
    // `coverage.rs::past_view_of` 与本文件 §等效偏移注)。
    let need = ctx_total.div_ceil(page.max(1)).max(1);
    if nb < need {
        return Err(ModelError::Msg(format!(
            "FI 视图表失守:视图页链 {nb} 页 < 视图需要 {need} 页(base={base} t={t} page={page} ctx={ctx_total})"
        )));
    }
    let nb_used = need;
    Ok(FiTables {
        q_cu: vec![0, t as u32],
        indices: tbl[..nb_used].to_vec(),
        indptr: vec![0, nb_used as u32],
        last_len: vec![(ctx_total - (nb_used - 1) * page) as u32],
        nb_used,
    })
}

/// **prefill 设备半的主机侧事实**(S4 ⑤-K3):两 rank 共用一份**只读**事实
/// (`boot_seq`/`probes`/`knobs`/`tok`/块链/gdn 槽)+ **仅主 rank** 的账房
/// (`bank`:草稿臂的 MTP 表用;peer 镜像路 = None ⇒ 草稿臂响亮拒)。
pub(crate) struct ChunkHost<'a> {
    pub(crate) boot_seq: u64,
    pub(crate) probes: StepProbes,
    pub(crate) knobs: &'a EngineKnobs,
    /// 本会话 id(草稿臂的 MTP 表落户用)
    pub(crate) sid: u64,
    /// 本会话草稿链借来的前缀页数（engine SessionRuntime 的事实快照）。
    pub(crate) mtp_inherited_pages: usize,
    /// 本会话块链(logical → 物理页)
    pub(crate) bt_chain: &'a [u32],
    /// 本 turn 的完整 prompt token（PLE 的 n-gram 跨块上下文取自它；
    /// `base >= ctx_len` 时取 `[base-ctx_len, base)`，序列起点用 EOS 填充）
    pub(crate) prompt_ids: &'a [u32],
    /// 本 turn 的逐 token 绝对位置(prompt 坐标;leave-gap 含洞)
    pub(crate) positions: &'a [[i32; 3]],
    pub(crate) gdn_slot: usize,
    /// 本 chunk 是否为本 turn 的第一块（`base == cached_start`）：
    /// 首块必须把池内常驻的 QSA raw-K carry 清零（前缀命中点为压缩组边界，
    /// 正确 carry 为空；同 turn 后续块保留上一 chunk 的 carry）。
    pub(crate) reset_qsa_carry: bool,
    /// host 账房(草稿臂;peer 路 None)
    pub(crate) bank: Option<&'a mut Store>,
    /// **B 轴运行态**(host 单份;peer 路 None —— 覆盖率探针只在主 rank 采集)。
    /// 探针要的 `(prof, cov)` 通过 `analysis_pair()` 一次借出。
    pub(crate) sel: Option<&'a mut crate::kvmem::SelectRuntime>,
    /// **部分驻留的子集页链**(host 半算好传入:`past_view_of` 依赖
    /// `knobs.select_partial` 与 `sel_view` —— 都是 host 面)
    pub(crate) past_view: Option<(Vec<u32>, usize)>,
    /// 本边界是否需要 Q 面(完整召回/诊断);false = 廉价边界,省 Q D2H+逆RoPE。
    pub(crate) q_needed: bool,
    /// **VLM 备料**(Some = 本 turn 有图;prefill 绑 m-RoPE/image,桶图让位)
    pub(crate) vlm: Option<&'a crate::vision::VlmPrepared>,
    /// 本 chunk 的**文本 run**（草稿影子序列；纯文本 = 一整段）。
    pub(crate) draft_runs: &'a [crate::spec::DraftTextRun],
    /// 本 turn 是否剔除了图片/pad（true = 禁止走整 chunk 延迟 encode；
    /// 延迟账只存 target base，compact base 不同）。
    pub(crate) draft_compact: bool,
    /// **段入口（PP）**：`Some` ⇒ 本 chunk 从这 `hc_count` 条流继续（stage1）。
    pub(crate) hc_in: Option<&'a [TensorOps]>,
    /// **段出口（PP）**：`Some` ⇒ stage0 把本 chunk 末的 4 条流写进这里（不跑 head）。
    pub(crate) hc_out: Option<&'a mut Vec<Bytes>>,
}

impl ChunkHost<'_> {
    /// 草稿臂取账房(peer 镜像路无 ⇒ 响亮拒 —— TP v1 本就拒 depth > 0)
    fn bank_mut(&mut self) -> Result<&mut Store> {
        self.bank
            .as_deref_mut()
            .ok_or_else(|| ModelError::Msg("草稿臂需要 host 账房(peer 镜像路不支持草稿)".into()))
    }
}

/// prefill 末块的**收割票据**(入队半产出;每 rank 一份 —— 块 id 是本 rank 的)
pub(crate) struct PrefillTail {
    /// 设备采样 token 块(4B;不读也会归池)
    pub(crate) tok: Bytes,
    /// spec seed hidden(草稿臂;`None` = 非草稿档)
    pub(crate) seed_hidden: Option<Bytes>,
}

/// 收割半产物(主 rank 消费;peer 只取 `token` 丢弃)
pub(crate) struct PrefillHarvested {
    pub(crate) token: u32,
    pub(crate) seed_hidden: Option<Bytes>,
}

impl<D: DeviceClient> crate::engine::RankDev<D> {
    // ========================================================================
    // prefill 桶图路(M2b;设计 §4–§6)
    // ========================================================================

    /// 块式 prefill(W1;批P5 契约):ids [T] 从 KV 行 base 起步,
    /// 单序列语义(gdn_slot 恒 0;KV 行随 token 走)。末块走 logits 根
    /// 返回末行;中间块走 last_hidden 根(免 lm_head [T,V] 计算与大
    /// dtoh)返回 None。
    /// **prefill 收割半**:读回末块 token(仅主 rank;`read = false` 的 peer
    /// 只归设备采样块)+ 归块。必须在**两 rank 都已入队**之后调用。
    pub(crate) async fn prefill_harvest(
        &mut self,
        tail: PrefillTail,
        read: bool,
    ) -> Result<PrefillHarvested> {
        let face = self.graphs.session.face_mut();
        let mut token = 0u32;
        if read {
            let mut buf = [0u8; 4];
            face.dtoh(&tail.tok, &mut buf).await?;
            token = f32::from_le_bytes(buf) as u32;
        }
        face.free(&[tail.tok.id]).await?;
        Ok(PrefillHarvested {
            token,
            seed_hidden: tail.seed_hidden,
        })
    }

    /// **prefill 入队半**(S4 ⑤-K3 分相):除末块 token 回读外**零同步**
    /// (TP 镜像块契约)—— 末块返回 `PrefillTail`(收割票据,由主 rank 读回)。
    ///
    /// 2026-11-16:原 INT8 末块前的全设备栅栏已**删除**。真根因是
    /// `StatePool::write_gdn_tables` 用 H2D 流覆写持久槽,与 COMPUTE 上的
    /// 前一 chunk GDN 核跨流无序（详见 `mem/state.rs` 与 1k 质量门文档）。
    /// 改为同流写后,本函数对 FP8/INT8 都是零同步。
    pub(crate) async fn prefill_chunk_enqueue(
        &mut self,
        host: &mut ChunkHost<'_>,
        ids: &[u32],
        base: usize,
        is_last: bool,
    ) -> Result<Option<PrefillTail>> {
        let r = self.prefill_chunk_inner(host, ids, base, is_last).await;
        // **解释器块池只在一个 turn 的 chunk 之间存活**（2026-12-16）：
        // store 的块账按 turn 记（`turn_release` / `drain_turn_stale` 会在 turn 收尾
        // 把这些块当"漏"关掉 loan），池若跨 turn 留着，下一 turn 复用同一 id 的
        // free 就变**幽灵归还**（实测：第 2 个 turn 必炸，`tail.tok` 首当其冲）。
        // ⇒ 末块（或出错）把池**真 free 抽干**：零泄漏、跨 chunk 复用照旧。
        if is_last || r.is_err() {
            let drained = self.drain_interp_pool().await;
            if r.is_ok() {
                drained?;
            }
        }
        r
    }

    /// 抽干解释器块池（真 free 空闲表；在租块仍归调用方）。
    pub(crate) async fn drain_interp_pool(&mut self) -> Result<()> {
        // **收干在飞写/发射的回执**（2026-12-17，本 turn 的最后一道闸）。
        //
        // 为什么必须收：`flush()` 把整批发射的 ack 挂进 `pending_writes`（同流
        // FIFO 已保序，等 ack 只为**捞错误**）。若不在 turn 收尾收掉，最后一批
        // 的失败会被**静默丢弃** —— 本轮实测就踩到：家族路的段实参解析失败，
        // 每条发射都失败、turn 却"成功"返回残渣输出（最坏一类的静默失败）。
        //
        // 两代账（`pending_prev` / `pending_cur`）⇒ 收两次才清空。
        for _ in 0..2 {
            self.graphs
                .session
                .face_mut()
                .settle_pending_writes()
                .await?;
        }
        // 上一 chunk 的小表 arena 一并真还（末 chunk / 出错路径的确定归宿）。
        self.free_pending_chunk_arenas().await?;
        let Some(mut pool) = self.interp_pool.take() else {
            return Ok(());
        };
        let ids = pool.drain();
        if !ids.is_empty() {
            self.graphs.session.face_mut().free(&ids).await?;
        }
        self.interp_pool = Some(pool);
        Ok(())
    }

    /// **归还上一 chunk 申请的 arena**（2026-12-17）。
    ///
    /// 语义：解绑 arena + 把底层块交回服务端池（`free_layout`）；同流（COMPUTE）
    /// free ⇒ 排在它自己的核之后，无需等待。无待还 = 零命令。
    pub(crate) async fn free_pending_chunk_arenas(&mut self) -> Result<()> {
        let arenas = std::mem::take(&mut self.pending_chunk_arenas);
        for arena in arenas {
            self.graphs
                .session
                .face_mut()
                .free_layout(arena)
                .await
                .map_err(|e| {
                    ModelError::Msg(format!("prefill arena: free_layout({arena}) 失败 :: {e}"))
                })?;
        }
        Ok(())
    }

    /// **块池缓存块的豁免名单**（段边界/轮收尾清残块用）。
    ///
    /// 池缓存的块（`give_back` 入池）在 **store 块账上仍算在借** —— 归池不发
    /// free。而段边界的 `drain_turn_stale` 会按 `Owner::Turn(t)` 把它们当
    /// “上一 chunk 的残块”清掉，池却仍把它们记在空闲表里 ⇒ 下一 chunk 从池里
    /// 取到已死块（实测：首请求 500 `[copy-src-arg] … DeadBlock`；写入侧如果
    /// 没人查账就是**静默脏数据**）。
    ///
    /// 所以“清残块”的一律把这张名单当豁免；池的生命周期只由池自己
    /// （`drain_interp_pool`：末块/turn 收尾）决定。
    pub(crate) fn interp_pool_cached(&self) -> Vec<u64> {
        self.interp_pool
            .as_ref()
            .map(|p| p.cached_ids())
            .unwrap_or_default()
    }

    async fn prefill_chunk_inner(
        &mut self,
        host: &mut ChunkHost<'_>,
        ids: &[u32],
        base: usize,
        is_last: bool,
    ) -> Result<Option<PrefillTail>> {
        let t_chunk = std::time::Instant::now();
        // **上一拍的写在飞 ack**（2026-12-16）：同流 FIFO 已保证数据序，
        // 这里收只是为了把错误捞出来 + 不让 pinned 池堆住。
        let t_set = std::time::Instant::now();
        self.graphs
            .session
            .face_mut()
            .settle_pending_writes()
            .await?;
        mrec("pp.chunk.settle", t_set.elapsed());
        // **PP host 分段（2026-12-16）**：prep = 备料（build/表写/H2D + 根构造），
        // eval = 发射。用来把"stage0 68 p50 内层只 36.7"的那 ~31 ms 定位。
        let mut t_prep = std::time::Duration::ZERO;
        let mut t_eval = std::time::Duration::ZERO;
        let mut t_ext = std::time::Duration::ZERO;
        let d = self.pool.geom.dims;
        let t = ids.len();
        // **L4 NaN 尾巴探针入口**（2026-12-06）：先证明本函数真的被调用 ——
        // ⚠️ 探针一律 `eprintln!`：`log_*!` 在未开 `owl-shared/log` feature 的
        // 测试构建里是**编译期剔除**的（上一次 `[pf-ple]` 三次跑一次没打，就是这个）。
        if crate::debug::Mode::get().on() {
            owl_shared::log_debug!(
                "nanprobe",
                "enq base={base} t={t} last={is_last} ple={} slot={}",
                if self.ple.is_some() { "Some" } else { "None" },
                host.gdn_slot
            );
        }
        // 2026-11-16:**此前的 INT8 末块前全设备栅栏已删除**。真根因不是
        // “末块需要 sync”，而是 `write_gdn_tables` 把每 chunk 覆写的持久
        // GDN 表写在 **H2D 流**上，前一 chunk 仍在 COMPUTE 上跑的 GDN 核会
        // 读到被覆写的表（1k/2k needle 丢 `M`）。修法 = 持久表写入与消费者
        // 同流（COMPUTE），零事件、零栅栏；A/B 证据见
        // docs/bench/int8-1k-quality-gate-2026-11-04.md §6.6。
        // E2b:活跃会话块链 + GDN 格(逻辑位 → 物理槽由块表换算)
        // 块链/gdn 槽 = 主机侧事实(唯一取值点:调用方从账房取好传入)
        let (bt_chain, gdn_slot_v) = (host.bt_chain.to_vec(), host.gdn_slot);
        // **新序列起点：把 QSA 的跨 chunk raw-K carry 清零**（2026-12-13）。
        //
        // `carry/carry_len` 是**池内常驻小账**（boot 清零、跨会话复用）。新 turn
        // 第一块（`base == cached_start`）没有任何已算好的本 turn 尾部；前缀命中
        // 又按整页对齐，而 `compress | page` ⇒ 命中点必为压缩组边界，正确 carry
        // 就是**空**（见 `StateStore::reset_qsa_carry` 头注）。
        // 不清的后果：复用轮的第一个压缩组会吃上一轮/上一任会话的尾 K ⇒ 目标
        // hidden 微变（argmax 多数不变，但文本不逐位）。
        // 同 turn 的后续 chunk（`base > cached_start`）必须保留上一 chunk 的 carry。
        if host.reset_qsa_carry {
            if let Some(caches) = self.pool.qsa_layer_caches() {
                for c in caches {
                    crate::utils::zero_pool_block(
                        self.graphs.session.face_mut(),
                        &c.carry_len,
                        "prefill/qsa.carry_len",
                    )
                    .await?;
                    crate::utils::zero_pool_block(
                        self.graphs.session.face_mut(),
                        &c.carry,
                        "prefill/qsa.carry",
                    )
                    .await?;
                }
            }
        }
        // ── host 侧输入表**唯一取值点**(见 [`ChunkTables`])──
        // **B-3e-2 第 3 项**:部分驻留档下,本 chunk 的"过去" = **子集页链**
        // (选中块 ++ 新生成尾部)—— 因为被踢出工作集的块已沉到宿主,会话链上
        // 是**占位符**,直接读整条链就是静默错页。
        let past_view = host.past_view.clone();
        let tb = ChunkTables::build_view(
            ids,
            base,
            t,
            self.pool.geom.paged,
            self.pool.geom.page,
            &bt_chain,
            gdn_slot_v,
            self.pool.geom.fi_face,
            past_view
                .as_ref()
                .map(|(pages, tokens)| (pages.as_slice(), *tokens)),
            Some(host.positions),
        )?;
        // **B-3e-2 第 3 项**:子集档 ⇒ 把本 chunk 的"过去表"写进池里的视图块,
        // 并把它当作 `block_tables`(eager prefill 无图,块叶直接可用)。
        //
        // 两条来源必须分开（**不要**把"池里的持久叶"和"本 chunk 的 host 值"混成
        // 一个 `Option`：`Some((pages,_))` 分支若回落成 `bt_leaf_flat()` 就是
        // **子集档读错页**——持久叶只含 turn 起点的旧链）。
        enum ChunkBt {
            /// 本 chunk 从 host 现算（写进 arena 段 `bt`）
            Values(Vec<f32>),
            /// 池里的持久叶（地址固定，不走 arena；`select_view` / 稠密非 int8）
            Pool(TensorOps),
        }
        let bt: ChunkBt = match past_view.as_ref() {
            // **TTFT 窗口**：视图页链是临时的，不占 `select_view` 持久槽
            // （窗口档不搬块、不产生宿主占位符，故不需要选择层的池槽）。
            Some((pages, _)) if host.knobs.prefill_window_tokens > 0 => {
                ChunkBt::Values(pages.iter().map(|b| *b as f32).collect())
            }
            Some((pages, _)) => {
                {
                    let face = self.graphs.session.face_mut();
                    self.pool.write_select_view(face, pages).await?;
                }
                ChunkBt::Pool(self.pool.select_view_leaf().ok_or_else(|| {
                    owl_iface::contract::ModelError::Msg(
                        "部分驻留档缺视图表槽(PoolPlan::select_view 未开?)".into(),
                    )
                })?)
            }
            // INT8 prefill 核直接从 `block_tables` 取物理页；持久 `bt_leaf`
            // 只在 turn 起点写一次，而 `select_partial` 档的会话链按 chunk
            // 增量增长 ⇒ 新页从未进过持久表，核会把 0 当页号读（静默错页）。
            // 稠密 prefill 直接用本 chunk 的会话链做一次性页表；它只在
            // eager prefill 里活一个 chunk，不跨步复用。
            None if self.pool.geom.is_int8() => {
                let need = (base + t).div_ceil(self.pool.geom.page.max(1));
                if bt_chain.len() < need {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "INT8 稠密 prefill 块表失守:会话链 {} 页 < 本 chunk 需要 {need} 页 \
                             (base={base} t={t} page={})",
                            bt_chain.len(),
                            self.pool.geom.page.max(1)
                        ),
                    });
                }
                ChunkBt::Values(dense_int8_bt_values(&bt_chain)?)
            }
            None => ChunkBt::Pool(self.pool.bt_leaf_flat()),
        };
        // ── **本 chunk 的小表 arena**（2026-12-17，替换 M5-c htod 场地）──
        // 一张 arena、一段一表；偏移归服务端，叶子身份 `(arena, seg)` 建叶时定死。
        // 上一 chunk 的 arena 在这里才归还（同流 free ⇒ 排在它自己的核之后；
        // 顺带让"出错的 chunk"也有确定归宿：错误路径由 `drain_interp_pool` 收）。
        let t_p0 = std::time::Instant::now();
        let has_swa = self.pool.kv_has_swa();
        let dims = ChunkArenaDims {
            t,
            n_swa: if has_swa { t } else { 1 },
            n_cu: tb.seq_cu.len(),
            n_bt: match &bt {
                ChunkBt::Values(v) => v.len().max(1),
                ChunkBt::Pool(_) => 1,
            },
            n_vlm: if host.vlm.is_some() { t } else { 1 },
        };
        let fits = self.prefill_arena.is_some_and(|c| {
            c.dims.t >= dims.t
                && c.dims.n_swa >= dims.n_swa
                && c.dims.n_cu >= dims.n_cu
                && c.dims.n_bt >= dims.n_bt
                && c.dims.n_vlm >= dims.n_vlm
        });
        let a = if fits {
            self.prefill_arena
                .map(|c| c.arena)
                .expect("fits 已判 Some")
        } else {
            // 一次分到本 prompt 可能需要的上限（t 按整条 prompt、bt 按池页宽），
            // 后续 chunk/轮次不再 alloc_layout；旧 cache 仅换新时才归还。
            let t_cap = host.prompt_ids.len().max(dims.t).max(1);
            let cap_dims = ChunkArenaDims {
                t: t_cap,
                n_swa: if has_swa { t_cap } else { 1 },
                n_cu: dims.n_cu.max(2),
                n_bt: self.pool.geom.nb.max(dims.n_bt),
                n_vlm: if host.vlm.is_some() { t_cap } else { 1 },
            };
            let arena = {
                let face = self.graphs.session.face_mut();
                ChunkTableArena::alloc(face, "prefill-chunk-cache", &cap_dims).await?
            };
            if let Some(old) = self
                .prefill_arena
                .replace(ChunkArenaCache { dims: cap_dims, arena })
            {
                self.pending_chunk_arenas.push(old.arena.slots.arena);
            }
            arena
        };
        let pack = ChunkInputs::pack(&self.pool, &tb, t);
        {
            let face = self.graphs.session.face_mut();
            write_arena(
                face,
                vec![
                    seg_write_f32(a.slots, &pack.slots),
                    seg_write_f32(a.slots_swa, &pack.swa),
                    seg_write_f32(a.lens, &pack.lens),
                    seg_write_f32(a.gdn_slot, &[pack.gdn_slot]),
                    seg_write_f32(a.ids, &pack.ids),
                    seg_write_f32(a.pos, &pack.pos),
                    seg_write_f32(a.seq_cu, &pack.seq_cu),
                    match &bt {
                        ChunkBt::Values(v) => seg_write_f32(a.bt, v),
                        ChunkBt::Pool(_) => None,
                    },
                ],
                "chunk",
            )
            .await?;
        }
        let bt_leaf = match &bt {
            ChunkBt::Values(v) => {
                TensorOps::seg(a.bt.arena, a.bt.seg, Dtype::F32, vec![1, v.len().max(1)])
            }
            ChunkBt::Pool(t) => t.clone(),
        };
        // 可选表用 `max(1)` 占位：这里显式自证"写入量 ≤ 段容量"，免得将来
        // 改结构时出现"声明 1 元素、却写 n 行"（服务端 write_seg 也会拒，双保险）。
        debug_assert!(pack.swa.len() <= dims.n_swa);
        debug_assert!(pack.seq_cu.len() <= dims.n_cu);
        debug_assert!(match &bt {
            ChunkBt::Values(v) => v.len() <= dims.n_bt,
            ChunkBt::Pool(_) => true,
        });
        // **本 chunk 的设备输入束**(S6i):叶子全是池缓冲的视图(地址归池),
        // 由 `ChunkInputs::build` 一次备齐 —— 执行函数不再逐行摊 9 个 let。
        let ci = ChunkInputs::build(&self.pool, &tb, t, bt_leaf, &a);
        mrec("pp.build", t_p0.elapsed());
        // **M4（chunk 流水）**：本 chunk 用哪一份 A/B 持久表槽（FI 四件 + GDN 序列表）。
        // 每 chunk 翻一次；下一 chunk 写另一份 ⇒ 上一 chunk 仍在飞的核读的是旧份
        // （没有这条，去掉 chunk 边界同步就会读到被覆写的表 —— 见施工单 §M4 的隔离实验）。
        let prefill_buf = self.pool.next_prefill_buf();
        // FlashInfer 表四件套(i32 设备;OWL_FLASHINFER=1 时非空,E1.5):
        // q_cu=[0,T] / indices=块链 / indptr=[0,nb] / last_len=末页有效数。
        // ⚠️ 预物化(eval 往返同步)而非 from_host 叶子:Htod 在 H2D 流、
        // FI 核在 COMPUTE 流,无跨流序 —— 异步竞态会让 FI 偶发读到半写入
        // 表(渐进腐败案,2026-10-03;09-28 upload_pinned 同病史)。
        let fi_leaves;
        let fi_kv;
        // SWA 环页表叶子(boot 期写死的位型块;滑窗层 prefill 用它替 `indices`)
        let fi_ring;
        let fi = if let Some(ft) = tb.fi.as_ref() {
            // P-3:表件写**持久槽**(槽归 `KvBank` 所有 ⇒ 写入动作由它封装;
            // 单条批量命令 + 回执即落地 = 无跨流竞态)
            let face = self.graphs.session.face_mut();
            let t_fi = std::time::Instant::now();
            fi_leaves = self.pool.write_fi_tables(face, ft, prefill_buf).await?;
            mrec("pp.fi_tables", t_fi.elapsed());
            let (kcs, vcs): (Vec<TensorOps>, Vec<TensorOps>) = self
                .pool
                .kv_fi_leaves()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .unzip();
            fi_kv = (kcs, vcs);
            fi_ring = self.pool.fi_ring_leaf();
            Some(FiPrefillCtx {
                kcs: &fi_kv.0,
                vcs: &fi_kv.1,
                q_cu: &fi_leaves.q_cu,
                indices: &fi_leaves.indices,
                indices_swa: fi_ring.as_ref(),
                indptr: &fi_leaves.indptr,
                last_len: &fi_leaves.last_len,
            })
        } else {
            None
        };
        // P1′(2026-10-14):**cu_seqlens [0,T] 每 chunk 只上传一次**。
        // 原先 attn/gdn 层各自 `from_host([2])` 兜底(16 attn + 32 gdn = **48 次
        // 8 字节 H2D / chunk**)—— 每次 8B 上传的**往返延迟 ~3.5ms**(issue 侧仅
        // 16µs)⇒ ~170ms/chunk 白烧。注入面本就存在(verify 图先例 E5-M4:
        // `ctx.seq_cu`),eager prefill 只是没接。
        let seq_cu = ci.seq_cu.clone();
        // ── B 轴选择层:Q 槽接入 ──
        // 只在**块边界 chunk**采(`(base+t) % page == 0`):分析期索引账才完整
        // (§8.4)。
        // 🔴 **两扇门**(2026-10-19 拆分):**生产面**(`select_decode`)也要 Q 面 ——
        // 它才是打分的输入;`coverage_probe` 只是诊断面(额外算真实质量)。
        // 拆之前两条耦合在一起 ⇒ 低显存档想开功能就**必须**背诊断的账。
        // 缺省两门全关 ⇒ 槽恒 None、零开销。
        let cov_sink: Option<crate::kvmem::QSink> = (host.q_needed
            && self.pool.geom.paged
            && (base + t).is_multiple_of(self.pool.geom.page))
        .then(|| crate::kvmem::QSink::new(Vec::new()));
        let mut ctx = ForwardCtx::model_prefill(
            t,
            &ci.pos_t,
            &ci.kvs_step,
            &self.boot.rope,
            &ci.gdns_step,
            &ci.slots_leaf,
            &ci.lens_leaf,
            &ci.gdn_slot,
            // A13(2026-10-14):chunked/scalar 臂的 rec 态寻址吃这个 host 标量
            // —— 必须喂本会话真槽(曾恒 0 = 读写别人格 → 长 prompt 塌陷)
            Some(gdn_slot_v),
            base,
            fi,
        );
        // W4A8 prefill 固定 M tile：Marlin 的 `parallel` 随批 M 变，同一 token
        // 的 K 归约顺序会漂。固定 512 后 1024/2048 由 host 拆成 512 段，
        // 尾段由 Linear 补零到 512；token 行号恒为 `global_pos % 512`。
        // 只在这里设；decode/verify 的 ForwardCtx 保持 None。
        // 🔴 **FI 的 plan ctx 必须是“视图口径”,不是绝对位置**(2026-10-28 定谳)。
        //
        // 子集档(`prefill_view = always` / 超池后被迫稀疏)下,给 FI 的页链只有
        // `view_tokens 页 + 本 chunk 页`,而 `build_view` 建的 `indptr/last_len` 也按
        // `ctx_total = view_tokens + t` 算。但注意力层默认喂 `ctx_base + tokens`
        // = **绝对** base + t —— 两者差 `base − view_tokens`(= 被丢块数×页),
        // 核据此认为链更长 ⇒ 越过 `indptr` 读**越界页号** ⇒ 注意力喂垃圾。
        //
        // 实测征状(每一条都对得上):同样的 ws 下 prefill 走全链(`on-hole`)完全正常;
        // 一旦视图是真子集(哪怕只丢 6 块)⇒ 任何文档问题都退到 `:` 后 EOS;
        // 而宿主侧对照(`scheme_compare`)**拧不到这里**(它不过核)。
        if let Some((_, view_tokens)) = past_view.as_ref() {
            ctx.fi_plan_ctx = Some(view_tokens + t);
        }
        // **硬断(单源)**:喂 FI 的 plan ctx 必须等于建表用的 `ctx_total`。
        // 缺了它,`ctx_base` 的绝对口径会静静顶上去 —— 2026-10-28 的长上下文
        // 塌陷(64k 起 out=1、108k 修复后正常)就是这个错配,而且**宿主侧对照
        // 照不到**(`scheme_compare` 不过核)。这里改成响亮拒,不再靠人眼核表。
        if let Some(want) = tb.fi_ctx {
            let got = ctx.fi_plan_ctx.unwrap_or(ctx.ctx_base + t);
            if got != want {
                return Err(owl_iface::contract::ModelError::EngineInvariant {
                    what: format!(
                        "prefill FI 的 ctx_total 口径错配:喂核 {got} ≠ 建表 {want} \
                         (base={base} t={t} view={:?})—— 核会越 indptr 读越界页号",
                        past_view.as_ref().map(|(p, n)| (p.len(), *n))
                    ),
                });
            }
        }
        ctx.seq_cu = Some(&seq_cu);
        // ── PLE（Qwen4）：本 chunk 的 n-gram 查表 ──
        // 行号只看 token 本身 + 前 `context_len` 个 token（跨块/跨 turn 的
        // 边界用 EOS 填充，与 vLLM 的 `context` 初始化同义）。
        // `emb` 是**设备块**（查表核直读 pinned host 表）；`state` 是 StatePool
        // 的 conv 状态叶，`slots` 与 GDN 同源（同一个序列槽号）。
        let (ple_emb, ple_emb_blk, ple_state, ple_slots) = match self.ple.as_ref() {
            None => (None, None, None, None),
            Some(rt) => {
                let need = rt.context_len();
                if host.prompt_ids.len() < base {
                    return Err(ModelError::EngineInvariant {
                        what: format!(
                            "PLE: 本 chunk base={base} 超 prompt 长度 {}（上下文表缺）",
                            host.prompt_ids.len()
                        ),
                    });
                }
                let mut context: Vec<u32> = Vec::with_capacity(need);
                if base >= need {
                    context.extend_from_slice(&host.prompt_ids[base - need..base]);
                } else {
                    let eos = rt.cfg().eos_token_id;
                    context.extend(std::iter::repeat_n(eos, need - base));
                    context.extend_from_slice(&host.prompt_ids[..base]);
                }
                let (emb, emb_blk) = {
                    let face = self.graphs.session.face_mut();
                    rt.emb(face, ids, &context).await?
                };
                let state = self
                    .pool
                    .ple_states()
                    .and_then(|v| v.into_iter().next())
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "PLE: 池未附加 conv 状态（qwen4_ple 与 enable_ple 不同源？）".into(),
                    })?;
                // PLE 的槽标量也走 arena（同 chunk 的段）：本 chunk 内只读一次，
                // 没有跨 eval 生命周期 ⇒ 不需要侧表偏移。
                {
                    let face = self.graphs.session.face_mut();
                    write_arena(
                        face,
                        vec![seg_write_f32(a.ple_slot, &[gdn_slot_v as f32])],
                        "ple_slot",
                    )
                    .await?;
                }
                let slots = TensorOps::seg(a.ple_slot.arena, a.ple_slot.seg, Dtype::F32, vec![1]);
                (Some(emb), Some(emb_blk), Some(state), Some(slots))
            }
        };
        let ple_run = match (ple_emb, ple_state, ple_slots) {
            (Some(emb), Some(state), Some(slots)) => {
                Some(owl_models::layers::qwen4::ple::PleRun { emb, state, slots, state_cand: None })
            }
            _ => None,
        };
        if let Some(run) = ple_run.as_ref() {
            ctx.ple = Some(run);
        }
        // ── **chunk 起点账**（`OWL_QWEN4_NANPROBE`；细节见 `exec::nanprobe`）──
        // 一律在**本 chunk 发射之前**读：不改变计算序，只多一次 D2H。
        if crate::debug::Mode::get().on() && base == 0 {
            use crate::debug::Mode;
            let mode = Mode::get();
            let mut parts: Vec<(String, owl_iface::contract::Bytes, Dtype)> = Vec::new();
            if mode == Mode::Ple {
                if let Some(run) = ple_run.as_ref() {
                    for (name, t, dt) in [("ple.state", &run.state, Dtype::F32)] {
                        if let Some(b) = nanprobe::block_of(t, dt) {
                            parts.push((name.to_string(), b, dt));
                        }
                    }
                }
                for (gi, g) in self.pool.gdn_caches().iter().enumerate().take(2) {
                    for (name, leaf) in [
                        ("convq", &g.conv_q),
                        ("convk", &g.conv_k),
                        ("convv", &g.conv_v),
                        ("rec", &g.rec),
                    ] {
                        if let Some(b) = nanprobe::block_of(leaf, Dtype::F32) {
                            parts.push((format!("gdn{gi}.{name}"), b, Dtype::F32));
                        }
                    }
                }
            }
            if let Some(run) = ple_run.as_ref() {
                for (name, t, dt) in [
                    ("emb", &run.emb, Dtype::F16),
                    ("state", &run.state, Dtype::F32),
                ] {
                    if let Some(b) = nanprobe::block_of(t, dt) {
                        parts.push((name.to_string(), b, dt));
                    }
                }
            }
            let tag = format!("base={base} t={t} last={is_last} slot={gdn_slot_v}");
            {
                let face = self.graphs.session.face_mut();
                let line = nanprobe::readback_line(face, &tag, &parts).await?;
                owl_shared::log_debug!("nanprobe", "{line}");
            }
        }
        // ── QSA（Qwen4）：本 chunk 的 paged metadata ──
        // history 全走分页 cache ⇒ 每 chunk 一张小表（与 GDN 表同律：host 算好、
        // 一次打包上传，零 D2H）。
        // 子集/驱逐视图与 QSA 语义冲突：selection 指向**全序列**逻辑位，而子集
        // 页链换了物理映射 ⇒ 响亮拒（不赌"恰好没丢弃被选中的块"）。
        let qsa_step = match (self.pool.qsa_page_cfg(), self.pool.qsa_gmax()) {
            (Some(qcfg), Some(gmax)) => {
                if past_view.is_some() {
                    return Err(ModelError::EngineInvariant {
                        what: "QSA 与子集/驱逐视图不兼容（selection 指向全序列逻辑位）".into(),
                    });
                }
                // **arena 口径**（2026-12-17）：11 张步表各占一段、记账式写，
                // 不再每表一次设备排空（旧口径 = 11 个 `Op::Htod` ⇒ 11 次排空）。
                // **页表按池宽补**（2026-12-17）：stride 会被内核当池页上界门，
                // 链长 < 池宽时信息全部丢失 —— 见 `pad_bt_to_pool` 头注。
                let bt_pad = crate::sched::pad_bt_to_pool(tb.bt.as_slice(), self.pool.geom.nb)?;
                let (step, qsa_arena) = {
                    let face = self.graphs.session.face_mut();
                    crate::sched::QsaStep::build_in(
                        face,
                        "prefill-qsa",
                        qcfg,
                        &[base + t],
                        &[0, t],
                        &[bt_pad.as_slice()],
                        gmax,
                    )
                    .await?
                };
                self.pending_chunk_arenas.push(qsa_arena.arena());
                Some(step)
            }
            _ => None,
        };
        let qsa_kvs = if qsa_step.is_some() {
            self.pool.qsa_layer_caches()
        } else {
            None
        };
        if let Some(kv) = qsa_kvs.as_deref() {
            ctx.qsa_kvs = Some(kv);
        }
        let qsa_tables = qsa_step.as_ref().map(|q| q.tables());
        if let Some(qt) = qsa_tables.as_ref() {
            ctx.qsa_tables = Some(qt);
        }
        // ── GDN 序列表(cu|coff|idx;P-6b 2026-10-15)──
        //
        // 三张 FLA 表按**本 chunk 真行数 t** 铸,写进持久槽(地址恒定 ⇒ 图可烘);
        // `t_layout`(桶几何下的 t_pad)只进张量形状 —— 核的行区间与递推落点全
        // 由这三张表定 ⇒ 假行**不在序列里**。旧路:runtime 内部按 `t` 生成 ⇒
        // padding 假行推进递推态(探针 `gdn_bucket_pad_probe`:终态 Δ=3.6e-2)。
        // 序列表槽归 `KvBank` 所有 ⇒ 铸表 + 写槽由它封装(`write_gdn_tables`)。
        let gdn_tbl = {
            let face = self.graphs.session.face_mut();
            let nt = t.div_ceil(owl_models::kernel::GDN_BT).max(1);
            {
                let t_g = std::time::Instant::now();
                let r = self.pool.write_gdn_tables(face, t, nt, prefill_buf).await?;
                mrec("pp.gdn_tables", t_g.elapsed());
                r
            }
        };
        let gdn_tables = gdn_tbl.as_ref().map(|g| owl_models::module::GdnTableSlot {
            table: &g.leaf,
            nt: g.nt,
        });
        ctx.gdn_tables = gdn_tables;
        // **INT8 split-KV**：原核 grid = ceil(T/64)×Hq；70k 上下文下
        // q tile 数不足以填满 68 SM 时，靠 KV 分片补并行度。
        // 只接单 chunk 上限（scratch max_t）；超限走原核。
        if let Some(ss) = self.pool.prefill_split_scratch() {
            if t <= ss.max_t {
                ctx.prefill_split = Some(ss);
            }
        }
        // ── **VLM:本 chunk 的 m-RoPE / 图像注入**(2026-10-20)──
        // 行号表/余弦表按 chunk 行号切;`has_image=false` 的块只装 rope
        // (image_scatter 不必跑全 -1 表)。塔输出 `merged` 是 turn 域设备叶。
        let (vlm_cos, vlm_sin, vlm_idx, vlm_pos);
        if let Some(v) = host.vlm {
            // **两张表走本 chunk 的 arena**（2026-12-17；2026-12-16 NaN 案的正主）：
            // 旧实现是 `TensorOps::from_host` —— turn 域表进了"M5-c 共享场地"，
            // 偏移记在每次 eval 新建的侧表里；下一个 eval 查不到 ⇒ 核按 offset 0
            // 把 slots 当 cos/sin。现在段身份定死在叶子上，协议里没有偏移。
            let lo = base.min(v.ins.tokens);
            let hi = base.saturating_add(t).min(v.ins.tokens);
            let n = hi.saturating_sub(lo);
            let (idx_bytes, pos_bytes, has_image) =
                v.ins
                    .chunk_table_bytes(base, t, v.merged_row_map.as_deref());
            // pos 域：必须是本 chunk 的绝对行号 `[base, base+t)`，且落在 cos/sin
            // 行表内（越界 = 2026-12-15 那个"尾巴 2 行越表尾"的同型病）。
            let pos0 = lo as f32;
            let pos1 = pos0 + n as f32;
            if pos0 < 0.0 || pos1 > v.ins.cos.shape()[0] as f32 {
                return Err(ModelError::EngineInvariant {
                    what: format!(
                        "prefill VLM: pos 域 [{pos0}, {pos1}) 越 cos/sin 行表 {} 行（base={base} t={t}）",
                        v.ins.cos.shape()[0]
                    ),
                });
            }
            {
                let face = self.graphs.session.face_mut();
                let idx_f: Vec<f32> = idx_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let pos_f: Vec<f32> = pos_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                write_arena(
                    face,
                    vec![
                        seg_write_f32(a.vlm_idx, &idx_f),
                        seg_write_f32(a.vlm_pos, &pos_f),
                    ],
                    "vlm",
                )
                .await?;
            }
            vlm_cos = &v.ins.cos;
            vlm_sin = &v.ins.sin;
            vlm_idx = TensorOps::seg(a.vlm_idx.arena, a.vlm_idx.seg, Dtype::F32, vec![n]);
            vlm_pos = TensorOps::seg(a.vlm_pos.arena, a.vlm_pos.seg, Dtype::F32, vec![n]);
            if host.knobs.probes.debug {
                let lo = base.min(v.ins.tokens);
                let hi = base.saturating_add(t).min(v.ins.tokens);
                owl_shared::log_debug!(
                    "vlm-rope",
                    "chunk base={base} t={t} ⇒ pos 行 {lo}..{hi} · VLM 表 tokens={} half={} cos={:?} sin={:?}",
                    v.ins.tokens,
                    v.ins.half,
                    v.ins.cos.shape(),
                    v.ins.sin.shape()
                );
            }
            ctx = ctx.with_vlm_rope(vlm_cos, vlm_sin);
            // cos/sin = 整轮行表 ⇒ rope 的行号是**绝对 token 行号**（base+t）
            ctx.pos = Some(&vlm_pos);
            if has_image {
                let (_, _, merged) = v.merged.as_ref().ok_or_else(|| {
                    ModelError::Msg(
                        "prefill VLM:chunk 含图像但紧凑 merged 为空(缓存覆盖判定错)".into(),
                    )
                })?;
                ctx = ctx.with_vlm_image(merged, &vlm_idx);
            }
        }
        // ── B 轴覆盖率探针(Q-2 第一段):Q 槽接入(ctx 建完即挂)──
        if let Some(s) = cov_sink.as_ref() {
            ctx.q_sink = Some(s);
        }
        ctx.env = self.env();
        ctx.trace_gate = host.knobs.probes.trace_gate;
        let _vocab = self.boot.model.vocab_size();
        let _face = self.graphs.session.face_mut();
        // P1.1:同桶图路(stride = 本 rank logits 宽;token 在收割半重算)
        let vocab = self.boot.model.logits_vocab();
        // L4：首现层定位的 tap 层号（None = 关；只开诊断门时挂到生产根上）
        //   `OWL_QWEN4_NANPROBE=1`    → 只读回**已物化**的生产 hidden（零额外核）
        //   `OWL_QWEN4_NANPROBE=taps` → 再把层间 tap 挂进同一次 eval（多核，可能掩病）
        let probe_mode = crate::debug::Mode::get();
        // tap 层号：`100+li` = **注入前**四流之和，`li` = 注入后。
        // 缺省 `[1,101,2,102,3,103]`；`OWL_QWEN4_NANPROBE_TAP_IDS=0,8,16,…` 可改
        // （直扫整栋层时必须 **< 层数**）。
        let probe_tap_ids: Option<Vec<usize>> =
            (probe_mode == crate::debug::Mode::Taps).then(crate::debug::tap_ids);
        // **段入口/出口（PP；2026-12-13 M2）**：
        // - stage1：`host.hc_in` = 上一段 4 条流 → `ctx.hc`（模型从流起）；
        // - stage0：本 chunk 走 `streams_from_ids`，把 4 条流交给 caller
        //   （hand-off），**不跑 head**。
        if host.hc_in.is_some() {
            ctx.hc = host.hc_in;
        }
        if self.role == owl_models::layers::qwen4::StageRole::First {
            if host.hc_in.is_some() {
                return Err(ModelError::Msg(
                    "prefill: 首段不应同时收到段入口流（hc_in）".into(),
                ));
            }
            let t_e0 = std::time::Instant::now();
            let streams = self.boot.model.streams_from_ids(&ci.ids_t, &ctx)?;
            // **每流落成独立块**（同图侧）：HC 融合把 4 条流写成同一块的 4 个
            // 视图，直接当根求值会 4 次拿到**同一段列**（段间载荷全成 stream0）。
            let ones: Vec<TensorOps> = streams
                .iter()
                .map(|s| owl_models::layers::concat_rows(&[s], t, d.hidden))
                .collect();
            let roots: Vec<&TensorOps> = ones.iter().collect();
            let env = self.env();
            let face = self.graphs.session.face_mut();
            t_prep += t_e0.elapsed();
            let t_e1 = std::time::Instant::now();
            let outs = owl_models::interpreters::eval_ops_multi_scoped_env_borrowed_pool(
                &roots,
                face,
                env,
                self.boot.tp.as_ref(),
                self.interp_pool.as_mut(),
            )
            .await?;
            t_eval += t_e1.elapsed();
            if outs.len() != streams.len() {
                return Err(ModelError::EngineInvariant {
                    what: format!("prefill 首段: 根数 {} ≠ 流数 {}", outs.len(), streams.len()),
                });
            }
            let slot = host
                .hc_out
                .as_deref_mut()
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "prefill 首段: caller 未给 hc_out（段间 hand-off 无处落）".into(),
                })?;
            *slot = outs;
            t_prep += t_p0.elapsed();
            mrec("pp.chunk.prep", t_prep);
            mrec("pp.chunk.eval", t_eval);
            return Ok(None);
        }
        if is_last {
            // E3:末行设备 argmax(4B 回读,免 [T,V] 大 dtoh)。
            // E5-M5:树一 = hidden_full 根([T, hidden] 存活 → prefill
            // extend 消费行 0..T-1);树二 = 末行物化(OPS_NARROW,spec
            // 模式转正为 seed)+ lm_head → argmax。
            // DFlash2:同树多根(hidden + 5 taps;CSE 共享前向零额外计算)。
            // 树根 = concat(hidden, taps)(单根 scoped eval 竞技场回收照旧;
            // 块内切片消费 —— SliceView 作根丢偏移,故不走多根 plain eval)
            // **Qwen4 MTP**：同一条前向的第二出口 = 末层 4-stream 残差（final mixer
            // **之前**）。它既是本轮 `prefill extend` 的输入，末 chunk 的最后一行
            // 还会作为 `propose_first` 的种子（`h@(pos-1)`）留在 `seed_hidden` 里。
            let qmtp = self.spec_rt.is_builtin_mtp();
            let mut mtp_h_full: Option<TensorOps> = None;
            // 诊断面（`OWL_QWEN4_NANPROBE=taps`）：tap 根并进同一次生产求值（第三根）。
            let mut mtp_tap_full: Option<TensorOps> = None;
            let (hidden_full, prefill_taps) = if qmtp {
                let q4 = self
                    .boot
                    .model
                    .as_any()
                    .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                    .filter(|m| m.mtp.is_some())
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "prefill: spec.draft=mtp 但模型未建 MTP 头".into(),
                    })?;
                let tap_ids_last = probe_tap_ids
                    .as_deref()
                    .filter(|_| crate::debug::taps_last_on());
                if let Some(tid) = tap_ids_last {
                    let (last, hh, tp) = q4.last_hidden_with_mtp_h_taps(&ci.ids_t, &ctx, tid);
                    let all: Vec<&TensorOps> = tp.iter().collect();
                    mtp_tap_full = Some(owl_models::layers::concat_rows(&all, t, d.hidden));
                    mtp_h_full = Some(hh);
                    (last, None)
                } else {
                    let (last, hh) = q4.last_hidden_with_mtp_h(&ci.ids_t, &ctx);
                    mtp_h_full = Some(hh);
                    (last, None)
                }
            } else if self.spec_rt.dflash_tap_count > 0 {
                let (h, tp) =
                    self.boot
                        .model
                        .tapped_hidden(&ci.ids_t, &ctx, &self.spec_rt.dflash_tap_ids);
                let mut c = TensorOps::call(owl_models::ops::SemanticKernel::Concat).arg(&h);
                for t in &tp {
                    c = c.arg(t);
                }
                for _ in tp.len()..(owl_models::kernel::CONCAT_ROWS_SLOTS - 1) {
                    c = c.arg(&h);
                }
                let n = tp.len() + 1;
                let dd = h.shape()[1];
                // concat(n, r, d):r = 每份行数 t(非 t·dd!—— t·dd 会令
                // rd = t·dd² → in 恒 0 → taps 全变 hidden 越界复制)
                let root = c
                    .arg_usize(n)
                    .arg_usize(t)
                    .arg_usize(dd)
                    .with_shape(d.dtype, vec![n * t, dd]);
                (root, Some(tp))
            } else if let Some(tid) = probe_tap_ids.as_ref() {
                // **首现层定位**（2026-12-06 L4；`OWL_QWEN4_NANPROBE`）：
                // 与生产路**同一次 eval**（concat 单根，和 DFlash2 同构）——
                // 另起一遍前向会把设备排队全打散（实测 3/3 治好 = 赫森堡），
                // 必须共用这一遍。tap 顺序 = [final(末层 mixed), l{tap_ids}...]。
                let (h, tp) = self.boot.model.last_hidden_taps(&ci.ids_t, &ctx, tid);
                let root = {
                    let mut all: Vec<&TensorOps> = Vec::with_capacity(tp.len() + 1);
                    all.push(&h);
                    all.extend(tp.iter());
                    owl_models::layers::concat_rows(&all, t, d.hidden)
                };
                (root, None)
            } else {
                (self.boot.model.last_hidden(&ci.ids_t, &ctx), None)
            };
            let d_model = hidden_full.shape()[1];
            let ld = live_diag_begin(host.probes.live_diag);
            // Qwen4 MTP:两根一次求值（共享同一条前向）。覆盖率探针 × 两根未接线
            // —— 该组合是纯诊断，响亮拒，不静默丢一根。
            owl_models::interpreters::set_nan_scope("chunk-last");
            let (hfb, arena1, cov_q, mtp_h_blk, mtp_tap_blk) = if let Some(hh) = mtp_h_full.as_ref()
            {
                if cov_sink.is_some() {
                    return Err(ModelError::Msg(
                        "prefill: 覆盖率探针 × Qwen4 MTP（两根）未接线；请关 select_partial".into(),
                    ));
                }
                let mut roots: Vec<&TensorOps> = vec![&hidden_full, hh];
                if let Some(tr) = mtp_tap_full.as_ref() {
                    roots.push(tr);
                }
                let want = roots.len();
                let env = self.env();
                let face = self.graphs.session.face_mut();
                let outs = owl_models::interpreters::eval_ops_multi_scoped_env_borrowed_pool(
                    &roots,
                    face,
                    env,
                    self.boot.tp.as_ref(),
                    self.interp_pool.as_mut(),
                )
                .await;
                let outs = outs?;
                if outs.len() != want {
                    return Err(ModelError::EngineInvariant {
                        what: format!("prefill(Qwen4 MTP): 根数 {} ≠ {want}", outs.len()),
                    });
                }
                let tap_blk = outs.get(2).cloned();
                (
                    outs[0].clone(),
                    Vec::new(),
                    None,
                    Some(outs[1].clone()),
                    tap_blk,
                )
            } else {
                // 池先借出去（`eval_root_and_q` 要 `&mut self`，直接传会双借）
                let mut pool = self.interp_pool.take();
                let r = self
                    .eval_root_and_q(&hidden_full, cov_sink.as_ref(), pool.as_mut())
                    .await;
                self.interp_pool = pool;
                let (b, a, q) = r?;
                (b, a, q, None, None)
            };
            live_diag_end(ld, base, t);
            // Q 回读(探针档;设备块当场 free;分析在块边界事件后做)
            if let Some(qs) = cov_q {
                if let Some(sel) = host.sel.as_deref_mut() {
                    let (pl, pc) = sel.analysis_pair();
                    let w_tok = host.knobs.select_query_tokens.max(1);
                    self.coverage_take_q(qs, base, t, w_tok, pl, pc).await?;
                }
            } else if !host.q_needed
                && self.pool.geom.paged
                && (base + t).is_multiple_of(self.pool.geom.page)
            {
                if let Some(sel) = host.sel.as_deref_mut() {
                    let (_pl, pc) = sel.analysis_pair();
                    self.coverage_mark_cheap(base, t, pc)?;
                }
            }
            // DFlash2:草稿 KV 物化(root 块行 [T, 6T) 切片出 taps → encode)。
            // **首 token 不依赖草稿 KV**：挂起到 `sample_and_emit` 之后再 encode
            // （2026-11-13）；根块不 free，由 drain 统一回收。
            let mut keep_hfb = false;
            if let Some(tp) = &prefill_taps {
                let ts = std::time::Instant::now();
                let n_tp = tp.len();
                // **含图片 turn 也可延迟**：延迟账带 text runs（含紧凑坐标）⇒
                // 首 token 前不再等大 chunk 的草稿编码；草稿 KV 只服务后续
                // spec propose，放首 token 后统一 drain 等价且不占 TTFT。
                let defer = !host.probes.dflash_probe
                    && self.defer_dflash_encode(
                        hfb.clone(),
                        t,
                        n_tp,
                        d_model,
                        d.dtype,
                        host.draft_runs,
                        host.gdn_slot,
                        base,
                        host.prompt_ids.len(),
                    );
                if defer {
                    keep_hfb = true;
                    owl_shared::log_debug!(
                        "dflash",
                        "prefill encode 延迟到首 token 后:t={t} base={base} n_tp={n_tp} compact={}",
                        host.draft_compact
                    );
                } else {
                    let t_de = std::time::Instant::now();
                    self.encode_dflash_chunk(
                        &hfb,
                        t,
                        n_tp,
                        d_model,
                        d.dtype,
                        host.draft_runs,
                        host.gdn_slot,
                        host.probes,
                    )
                    .await?;
                    mrec("dflash.encode", t_de.elapsed());
                    // 探针:concat 父块整块落盘(python 对拍 taps;真块 dtoh)
                    if host.probes.dflash_probe && !self.spec_rt.mem_dumped2 {
                        self.spec_rt.mem_dumped2 = true;
                        let face = self.graphs.session.face_mut();
                        let mut rbuf = vec![0u8; (n_tp + 1) * t * d_model * 2];
                        face.dtoh(&hfb, &mut rbuf).await?;
                        if let Err(e) = owl_shared::file_loader::write(
                            crate::debug::probe_path("owl_dflash_root.bin"),
                            &rbuf,
                        ) {
                            owl_shared::log_error!("dump", "落盘失败(诊断面不许静默): {e}");
                        }
                        owl_shared::log_debug!(
                            "dflash-probe",
                            "concat 父块落盘 /tmp/owl_dflash_root.bin t={t}"
                        );
                    }
                    owl_shared::log_debug!(
                        "dflash",
                        "prefill encode {t} rows @{} {:?}",
                        base,
                        ts.elapsed()
                    );
                }
            }
            let hview = TensorOps::of_block(hfb.id, d.dtype, vec![t, d_model]);
            // 末行窄切 **物化**(OPS_NARROW):SliceView 作根透传父块丢偏移
            // (刀 3b 同族),根必须真块
            let last = TensorOps::call(owl_models::ops::SemanticKernel::Narrow)
                .arg(&hview)
                .arg_usize(1)
                .arg_usize(d_model)
                .arg_usize((t - 1) * d_model)
                .arg_usize(d_model)
                .with_shape(d.dtype, vec![1, d_model]);
            let (hb, arena2) = {
                let env = self.env();
                let face = self.graphs.session.face_mut();
                eval_ops_scoped_env(last.step(), face, env, self.boot.tp.as_ref()).await?
            };
            let hb_view = TensorOps::of_block(hb.id, d.dtype, vec![1, d_model]);
            let blks = {
                let env = self.env();
                let face = self.graphs.session.face_mut();
                let logits = self.boot.model.embed().lm_head_matmul(&hb_view, &env.gguf);
                // 崩坏排查:末行 logits top-2(id+值)——近局翻转判别
                if host.probes.dflash_probe {
                    let bs_seq = host.boot_seq;
                    let lb = owl_models::interpreters::eval_ops(logits.step(), face).await?;
                    let mut lbuf = vec![0u8; vocab * 2];
                    face.dtoh(&lb, &mut lbuf).await?;
                    let lb2 = owl_models::interpreters::eval_ops(logits.step(), face).await?;
                    let mut lbuf2 = vec![0u8; vocab * 2];
                    face.dtoh(&lb2, &mut lbuf2).await?;
                    let same_inproc = lbuf == lbuf2;
                    owl_shared::log_debug!(
                        "pf-probe",
                        "boot{bs_seq} 同boot两次lm_head一致={same_inproc}"
                    );
                    let mut top: Vec<(f32, u32)> = lbuf
                        .chunks_exact(2)
                        .enumerate()
                        .map(|(i, c)| (half::f16::from_le_bytes([c[0], c[1]]).to_f32(), i as u32))
                        .collect();
                    top.select_nth_unstable_by(1, |a, b| b.0.total_cmp(&a.0));
                    top.truncate(2);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    owl_shared::metrics::with_metrics_store(|s| {
                        s.counter_set("prefill.top1", u64::from(top[0].1), file!(), line!());
                        s.counter_set(
                            "prefill.top1.gap100",
                            ((top[0].0 - top[1].0) * 100.0) as u64,
                            file!(),
                            line!(),
                        );
                    });
                    owl_shared::log_debug!(
                        "pf-probe",
                        "boot{} argmax(top2)={} gap={:.5} top=({} {:.4}) ({:.4})",
                        bs_seq,
                        top[0].1,
                        top[0].0 - top[1].0,
                        top[0].1,
                        top[0].0,
                        top[1].0
                    );
                }
                // 两根**一次**求值(顺序 = [logits, token]):logits 根必须拿到
                // 块句柄 —— prefill 末块不走图 ⇒ 会话图 "logits" 输出槽不会被
                // 写;只求 token 根的话 logits 只是 memo 中间量(句柄拿不到,
                // scoped 回收后更拿不到)。见下方发布块。
                let tok = owl_models::ops::argmax_f32idx(&logits, vocab, 0);
                let trees: [&TensorOps; 2] = [&logits, &tok];
                owl_models::interpreters::eval_ops_multi_scoped_env_borrowed_pool(
                    &trees,
                    face,
                    env,
                    self.boot.tp.as_ref(),
                    self.interp_pool.as_mut(),
                )
                .await?
            };
            let b = blks[1].clone();
            // ── 取证面:末块 logits 发布进会话图输出槽 ──────────────────
            // 2026-10-17 定谳:`read_output_f32("logits")` 读的是**图 step** 的
            // 槽(`GraphPlan.last`);prefill 末块是 eager 路 ⇒ 首步读到的会是
            // 上一次图 step(装配/warmup)的残留 —— G8-b 的"首 token 互为
            // top-N"因此结构性不可判(实测:TP1/TP2 首条 logits 各是自己的
            // 残值,argmax 与 gen[0] 无关;i ≥ 1 步则严丝合缝 —— 每个 decode
            // 步的图自己写槽)。这里把末块 logits 拷进槽块(每 turn 一次,
            // D2D ≤ 500KB)。
            {
                let lb = &blks[0];
                // **只在捕获态发布**(2026-10-28):eager 档的 `last` 是瞬态块
                // (步末已回收)⇒ 拷进去 = 写死块(第二次请求必 DeadBlock)。
                // eager 本就不靠「图 step 槽」读 logits(它每步现算),故跳过无损。
                if self.graphs.session.is_captured() {
                    if let Some(slot) = self.graphs.session.output_block("logits") {
                        let n = lb.len.min(slot.len) * lb.dtype.size_bytes();
                        let face = self.graphs.session.face_mut();
                        face.copy_block_at(lb, 0, &slot, 0, n).await?;
                    }
                }
            }
            if crate::spec::needs_extend(&self.spec_rt, t) {
                // prefill extend(E5-M5):本 chunk 行 0..T-1 的 mtp KV
                // (行 T-1 的配对需下一 chunk 首 token,由其 extend 补;
                // 末位 P-1 由首轮 propose_first 的 extend 行补)
                let sid = host.sid;
                let bank = host.bank_mut()?;
                self.prefill_extend(bank, sid, &hfb, d_model, t - 1, ids, base)
                    .await?;
            }
            // **Qwen4 MTP 的 prefill extend**（2026-12-13 W20 续）：把本 chunk 的
            // `(h_p, x_{p+1}) @ p+1` 灌进草稿 KV —— 没有这一步，草稿层的 attention
            // 看到的是「前 pos 行全零、visible 却是 pos+1」的表（AL 0.45 的真因）。
            if let Some(mh) = mtp_h_blk.as_ref() {
                if let Some(qd) = self
                    .spec_rt
                    .drafter
                    .as_ref()
                    .and_then(|d| d.builtin_mtp_arc())
                {
                    let ts = std::time::Instant::now();
                    let sid2 = host.sid;
                    let inherited2 = host.mtp_inherited_pages;
                    let bank2 = host.bank_mut()?;
                    self.builtin_mtp_extend_chunk(bank2, sid2, inherited2, &qd, mh, t, ids, base)
                        .await?;
                    mrec("prefill.mtp.extend", ts.elapsed());
                }
            }
            // S4 ⑤-K3 分相:**末块 token 回读移出本函数**(收割半 `prefill_harvest`)
            // —— 入队半必须零同步(TP 镜像块契约:对端 stage 未入队时读数 = AR 死锁)。
            // **`[probes] logit_dump`**:首 token 的 top-K(**带 id**)。
            // 必须在归块之前 —— prefill 末块走 eager 路，图槽只在捕获态
            // 被发布(上方),而 piece 版探针不够对拍(见 debug/logit_dump.rs 头注)。
            // L4：readback（生产 logits/token **已物化之后**，只多一次 D2H）
            if probe_mode.on() {
                let seg = t * d.hidden;
                let segs: Vec<(String, usize, usize)> =
                    crate::debug::tap_names(probe_tap_ids.as_deref())
                        .into_iter()
                        .enumerate()
                        .map(|(i, n)| (n, i * seg, seg))
                        .collect();
                let esz = d.dtype.size_bytes();
                let mut buf = vec![0u8; hfb.len.min(segs.len() * seg) * esz];
                {
                    let face = self.graphs.session.face_mut();
                    face.dtoh(&hfb, &mut buf).await?;
                }
                owl_shared::log_debug!(
                    "nanprobe",
                    "{}",
                    crate::debug::line_from_slices("readback", &buf, d.dtype, &segs)
                );
                // PLE conv 状态**本 chunk 之后**的值：区分"NaN 来自 conv 支路"
                // 还是"gate 支路"（conv 会把递推状态写脏，后置读不扰计算）。
                let mut post: Vec<(String, owl_iface::contract::Bytes, Dtype)> = Vec::new();
                if let Some(st) = self.pool.ple_states().and_then(|v| v.into_iter().next()) {
                    if let Some(b) = crate::debug::block_of(&st, Dtype::F32) {
                        post.push(("state".to_string(), b, Dtype::F32));
                    }
                }
                let face = self.graphs.session.face_mut();
                let line = crate::debug::readback_line(face, "ple-after", &post).await?;
                eprintln!("{line}");
                // **末块逐段行扫描**（同 `rows_line` 口径：首个坏行/坏段/位型）。
                // 末块整块 NaN = 中间块的坏 KV 传下来的后果（用来确认传播面）。
                let tag = format!("last base={base} t={t}");
                let names = crate::debug::tap_names(probe_tap_ids.as_deref());
                let face = self.graphs.session.face_mut();
                crate::debug::scan_block(face, &tag, &hfb, t, d.hidden, &names[..1], d.dtype)
                    .await?;
                if let Some(mh) = mtp_h_blk.as_ref() {
                    let row_elems = mh.len / t.max(1);
                    crate::debug::scan_block(
                        face,
                        &tag,
                        mh,
                        t,
                        row_elems,
                        &["mtp_h".to_string()],
                        d.dtype,
                    )
                    .await?;
                }
                if let Some(tb2) = mtp_tap_blk.as_ref() {
                    crate::debug::scan_block(face, &tag, tb2, t, d.hidden, &names[1..], d.dtype)
                        .await?;
                }
            }
            if !self.logit_dump.off() {
                let lb = &blks[0];
                let esz = lb.dtype.size_bytes();
                let n = lb.len.min(vocab);
                let mut lbuf = vec![0u8; n * esz];
                let face = self.graphs.session.face_mut();
                face.dtoh(lb, &mut lbuf).await?;
                let (top, scan) = match esz {
                    2 => crate::debug::LogitDump::topk_f16(&lbuf),
                    4 => {
                        let v: Vec<f32> = lbuf
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        crate::debug::LogitDump::topk_f32(&v)
                    }
                    other => {
                        return Err(ModelError::Msg(format!(
                            "logit_dump: logits 根宽度 {other}B/elem 不在表内(f16/f32)"
                        )))
                    }
                };
                if scan.nonfinite() > 0 {
                    owl_shared::log_warn!(
                        "logit-dump",
                        "prefill 末行 logits 非有限 {} / {}（nan={} +inf={} -inf={}）—— \
                         候选被全部剔除 ⇒ top 只剩有限项（曾把 k=0 静默掉）",
                        scan.nonfinite(),
                        scan.n,
                        scan.nan,
                        scan.pinf,
                        scan.ninf
                    );
                }
                // turn = -1:本层无 turn 上下文,用 phase+pos 定位(每轮一行)
                self.logit_dump.record(
                    "prefill",
                    host.boot_seq,
                    -1,
                    0,
                    (base + t - 1) as i64,
                    &top,
                    scan,
                )?;
            }
            let mut seed_keep: Option<owl_iface::contract::Bytes> = None;
            {
                let face = self.graphs.session.face_mut();
                // multi_scoped 只留根块(logits / token);中间块已内部抽干
                face.free_queued(&[blks[0].id]).await?; // logits 根(已发布进槽)
                face.free_queued(&arena2).await?;
                // 只有 MTP 的 `propose_first` 消费 `spec_seed_hidden`；
                // DFlash2 的 propose 自带 anchor hidden，不读 prefill 末行。
                // 旧实现按 `drafter.is_some()` 保留 ⇒ DFlash2 每轮漏一块
                // [1, hidden]（N4 `owl_narrow_strided_f16`）。
                let is_mtp = crate::spec::present(&self.spec_rt);
                if is_mtp {
                    seed_keep = Some(hb);
                } else {
                    face.free_queued(&[hb.id]).await?;
                }
                // Qwen4 MTP 的种子 = 本 chunk 的 **mtp_h 整块**（`[T, hc*H]`）：
                // `propose_first` 取它的**末行**（`h@(pos-1)`）配对 anchor。
                // 与 Qwen35 的 `[1,hidden]` 互斥（两族不同档）。
                if let Some(mh) = mtp_h_blk.clone() {
                    seed_keep = Some(mh);
                }
                // tap 根（诊断面）没人消费：当场还（不还就每 chunk 漏一块）
                if let Some(tb) = mtp_tap_blk.as_ref() {
                    face.free_queued(&[tb.id]).await?;
                }
                if !keep_hfb {
                    face.free_queued(&[hfb.id]).await?;
                }
                face.free_queued(&arena1).await?; // E2a:中间块归池(每 chunk 零净增)
                                           // **PLE 查表结果本 chunk 用毕即还**（C 线移植）：`PleTable::emb`
                                           // 每次 `face.alloc` 一块 `[T, E]` f16（1024 tok ≈ 4 MiB），旧实现
                                           // 只把它塞进 `ctx.ple` 就再没人还 ⇒ N4 实测**每 turn 漏 1 块**。
                                           // 归还的是**设备块 id**（`emb()` 的第二个返回值），不是声明节点号。
                if let Some(blk) = ple_emb_blk {
                    face.free_queued(&[blk]).await?;
                }
            }

            // B7(2026-10-15):末块也记 `prefill.chunk`(中间块/桶路都有;此处缺行
            // 会让图表按"chunk 数"口径对不上)
            mrec("prefill.chunk", t_chunk.elapsed());
            Ok(Some(PrefillTail {
                tok: b,
                seed_hidden: seed_keep,
            }))
        } else {
            // 中间块:last_hidden 根(状态推进完整;lm_head 免算)。
            // DFlash2:同构 concat 单根(taps 随块回收前切片 encode)
            const BISECT_ROW: usize = 520;
            let bisect_on = host.probes.prefill_bisect
                && self.spec_rt.dflash_tap_count == 0
                && base <= BISECT_ROW
                && BISECT_ROW < base + t;
            // **Qwen4 MTP**（中间块）：同一条前向的第二出口 = `mtp_h`（见末块注）。
            let qmtp_mid = self.spec_rt.is_builtin_mtp();
            let mut mtp_h_mid: Option<TensorOps> = None;
            // 诊断面（`OWL_QWEN4_NANPROBE=taps`）：把层间 tap **并进同一次生产求值**
            // （第三个根）——不能另起一遍前向，也不能用 `prefill_bisect` 通道
            // （两者都是别的求值路径，施工单 §7.21）。
            let mut mtp_tap_mid: Option<TensorOps> = None;
            let (tree, prefill_taps) = if qmtp_mid {
                let q4 = self
                    .boot
                    .model
                    .as_any()
                    .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
                    .filter(|m| m.mtp.is_some())
                    .ok_or_else(|| ModelError::EngineInvariant {
                        what: "prefill: spec.draft=mtp 但模型未建 MTP 头".into(),
                    })?;
                let tap_ids_mid = probe_tap_ids
                    .as_deref()
                    .filter(|_| crate::debug::taps_mid_on());
                if let Some(tid) = tap_ids_mid {
                    let (last, hh, tp) = q4.last_hidden_with_mtp_h_taps(&ci.ids_t, &ctx, tid);
                    let all: Vec<&TensorOps> = tp.iter().collect();
                    mtp_tap_mid = Some(owl_models::layers::concat_rows(&all, t, d.hidden));
                    mtp_h_mid = Some(hh);
                    (last, None)
                } else {
                    let (last, hh) = q4.last_hidden_with_mtp_h(&ci.ids_t, &ctx);
                    mtp_h_mid = Some(hh);
                    (last, None)
                }
            } else if bisect_on {
                // 诊断：与生产 `last_hidden` **逐式同源**（含 F16 的
                // fused_add_rmsnorm 原地路）；只额外克隆 l0..l4。单根
                // concat 求值，避免多 root 改变批/发射边界。
                let tap_ids = [0usize, 1, 2, 3, 4, 7, 15, 31, 47, 63];
                let (hidden, taps) = self.boot.model.last_hidden_taps(&ci.ids_t, &ctx, &tap_ids);
                let mut all: Vec<&TensorOps> = Vec::with_capacity(taps.len() + 1);
                all.push(&hidden);
                all.extend(taps.iter());
                let root = owl_models::layers::concat_rows(&all, t, d.hidden);
                let n = all.len();
                let (b, arena) = {
                    let env = self.env();
                    let face = self.graphs.session.face_mut();
                    owl_models::interpreters::eval_ops_scoped_env(
                        root.step(),
                        face,
                        env,
                        self.boot.tp.as_ref(),
                    )
                    .await?
                };
                if host.bank.is_some() {
                    let local_row = BISECT_ROW - base;
                    let esz = d.dtype.size_bytes();
                    let mut buf = vec![0u8; b.len * esz];
                    {
                        let face = self.graphs.session.face_mut();
                        face.dtoh(&b, &mut buf).await?;
                    }
                    for (i, tap) in tap_ids.iter().enumerate() {
                        // 行序 = [hidden, l0, l1, l2, l3, l4]
                        let start = (i + 1) * t * d.hidden * esz + local_row * d.hidden * esz;
                        let row = &buf[start..start + d.hidden * esz];
                        let (fnv, rms, mx) = row_stats(row, d.dtype);
                        owl_shared::log_info!(
                            "pf-bisect",
                            "base={base} t={t} row={BISECT_ROW} l{tap} fnv={fnv:016x} rms={rms:.6e} max={mx:.6e}"
                        );
                    }
                    // 本 chunk 结束后的 GDN 常驻态（rec/conv）。chunk512 的
                    // probe 块止于 1024，chunk1024 的块也止于 1024 ⇒ 直接比
                    // “第一个 1024 token 之后”的 state。
                    for (j, g) in self.pool.gdn_caches().iter().enumerate() {
                        for (name, leaf) in [
                            ("convq", &g.conv_q),
                            ("convk", &g.conv_k),
                            ("convv", &g.conv_v),
                            ("rec", &g.rec),
                        ] {
                            let n: usize = leaf.shape().iter().product();
                            let mut sb = vec![0u8; n * 4];
                            let face = self.graphs.session.face_mut();
                            let blk = owl_models::interpreters::eval_ops(leaf.step(), face).await?;
                            face.dtoh(&blk, &mut sb).await?;
                            let (fnv, _, _) = row_stats(&sb, Dtype::F32);
                            owl_shared::log_info!(
                                "gd-state",
                                "base={base} t={t} g{j}.{name} fnv={fnv:016x}"
                            );
                        }
                    }
                }
                if !arena.is_empty() {
                    let face = self.graphs.session.face_mut();
                    face.free(&arena).await?;
                }
                let tree = TensorOps::of_block(b.id, d.dtype, vec![n * t, d.hidden]);
                (tree, None)
            } else if self.spec_rt.dflash_tap_count > 0 {
                let (h, tp) =
                    self.boot
                        .model
                        .tapped_hidden(&ci.ids_t, &ctx, &self.spec_rt.dflash_tap_ids);
                let mut c = TensorOps::call(owl_models::ops::SemanticKernel::Concat).arg(&h);
                for tt in &tp {
                    c = c.arg(tt);
                }
                for _ in tp.len()..(owl_models::kernel::CONCAT_ROWS_SLOTS - 1) {
                    c = c.arg(&h);
                }
                let n = tp.len() + 1;
                let dd = h.shape()[1];
                // concat(n, r, d):r = 每份行数 t(非 t·dd!—— t·dd 会令
                // rd = t·dd² → in 恒 0 → taps 全变 hidden 越界复制)
                let root = c
                    .arg_usize(n)
                    .arg_usize(t)
                    .arg_usize(dd)
                    .with_shape(d.dtype, vec![n * t, dd]);
                (root, Some((tp, dd)))
            } else {
                (self.boot.model.last_hidden(&ci.ids_t, &ctx), None)
            };
            let ld = live_diag_begin(host.probes.live_diag);
            owl_models::interpreters::set_nan_scope("chunk-mid");
            let (b, arena, cov_q, mtp_h_blk, mtp_tap_blk) = if let Some(hh) = mtp_h_mid.as_ref() {
                if cov_sink.is_some() {
                    return Err(ModelError::Msg(
                        "prefill: 覆盖率探针 × Qwen4 MTP（两根）未接线；请关 select_partial".into(),
                    ));
                }
                let mut roots: Vec<&TensorOps> = vec![&tree, hh];
                if let Some(tr) = mtp_tap_mid.as_ref() {
                    roots.push(tr);
                }
                let want = roots.len();
                let env = self.env();
                let face = self.graphs.session.face_mut();
                let outs = owl_models::interpreters::eval_ops_multi_scoped_env_borrowed_pool(
                    &roots,
                    face,
                    env,
                    self.boot.tp.as_ref(),
                    self.interp_pool.as_mut(),
                )
                .await;
                let outs = outs?;
                if outs.len() != want {
                    return Err(ModelError::EngineInvariant {
                        what: format!("prefill(Qwen4 MTP): 根数 {} ≠ {want}", outs.len()),
                    });
                }
                let tap_blk = outs.get(2).cloned();
                (
                    outs[0].clone(),
                    Vec::new(),
                    None,
                    Some(outs[1].clone()),
                    tap_blk,
                )
            } else {
                // 池先借出去（`eval_root_and_q` 要 `&mut self`，直接传会双借）
                let mut pool = self.interp_pool.take();
                let r = self
                    .eval_root_and_q(&tree, cov_sink.as_ref(), pool.as_mut())
                    .await;
                self.interp_pool = pool;
                let (b, a, q) = r?;
                (b, a, q, None, None)
            };
            live_diag_end(ld, base, t);
            if let Some(qs) = cov_q {
                if let Some(sel) = host.sel.as_deref_mut() {
                    let (pl, pc) = sel.analysis_pair();
                    let w_tok = host.knobs.select_query_tokens.max(1);
                    self.coverage_take_q(qs, base, t, w_tok, pl, pc).await?;
                }
            } else if !host.q_needed
                && self.pool.geom.paged
                && (base + t).is_multiple_of(self.pool.geom.page)
            {
                if let Some(sel) = host.sel.as_deref_mut() {
                    let (_pl, pc) = sel.analysis_pair();
                    self.coverage_mark_cheap(base, t, pc)?;
                }
            }
            // **NaN 首现面逐段扫描**（诊断面；本块 = NaN 真正注入的地方，
            // 末块整块 NaN 是它经 KV 传下去的后果）。报告见 `nanprobe::rows_line`：
            // 坏行数 / 首个坏行 / 坏行连续段 / 非有限位型（0xffff = 没写满）。
            if probe_mode.on() {
                let names = crate::debug::tap_names(probe_tap_ids.as_deref());
                let tag = format!("mid base={base} t={t}");
                let face = self.graphs.session.face_mut();
                crate::debug::scan_block(face, &tag, &b, t, d.hidden, &names[..1], d.dtype).await?;
                if let Some(mh) = mtp_h_blk.as_ref() {
                    let row_elems = mh.len / t.max(1);
                    crate::debug::scan_block(
                        face,
                        &tag,
                        mh,
                        t,
                        row_elems,
                        &["mtp_h".to_string()],
                        d.dtype,
                    )
                    .await?;
                }
                if let Some(tb2) = mtp_tap_blk.as_ref() {
                    crate::debug::scan_block(face, &tag, tb2, t, d.hidden, &names[1..], d.dtype)
                        .await?;
                }
            }
            {
                let face = self.graphs.session.face_mut();
                let esz = if d.dtype == Dtype::F16 { 2 } else { 4 };
                // DFlash2:b = concat 根 [n_tp·t + t, hidden](行 0 块 =
                // hidden,taps 同块后随)—— dtoh 整父块契约必须等大读
                // (曾用 t·hidden → 多 chunk DFlash2 首跑即炸;MTP 无 taps
                // 时 n_tp=0 同式兼容)
                let rows_b = if let Some(tp) = &prefill_taps {
                    tp.0.len() + 1
                } else {
                    1
                } * t;
                // 勘误(2026-10-27):原 `prefill_cksum` 探针已退役 —— 那段
                // 无条件 dtoh 在 2026-10-17 已收进门内,现在整段去掉(零回读)。
                let _ = (&face, rows_b, esz);
                // prefill extend(E5-M5):行 0..T-1 的 mtp KV(行 T-1 配对需
                // 下一 chunk 首 token,由其 extend 补)。DFlash2:草稿 KV
                // 物化(整 chunk 全行 taps → encode)；首 token 前不 encode，
                // 根块 b 挂起，`execute_prefill` 在首 token 后统一 drain。
                let mut keep_b = false;
                if let Some((tp, dd)) = &prefill_taps {
                    let n_tp = tp.len();
                    let defer = !host.probes.dflash_probe
                        && self.defer_dflash_encode(
                            b.clone(),
                            t,
                            n_tp,
                            *dd,
                            d.dtype,
                            host.draft_runs,
                            host.gdn_slot,
                            base,
                            host.prompt_ids.len(),
                        );
                    if defer {
                        keep_b = true;
                        owl_shared::log_debug!(
                            "dflash",
                            "prefill encode 延迟到首 token 后:t={t} base={base} n_tp={n_tp} compact={}",
                        host.draft_compact
                        );
                    } else {
                        let t_de = std::time::Instant::now();
                        self.encode_dflash_chunk(
                            &b,
                            t,
                            n_tp,
                            *dd,
                            d.dtype,
                            host.draft_runs,
                            host.gdn_slot,
                            host.probes,
                        )
                        .await?;
                        mrec("dflash.encode", t_de.elapsed());
                    }
                } else if crate::spec::needs_extend(&self.spec_rt, t) {
                    let ts = std::time::Instant::now();
                    let sid = host.sid;
                    let bank = host.bank_mut()?;
                    self.prefill_extend(bank, sid, &b, d.hidden, t - 1, ids, base)
                        .await?;
                    t_ext += ts.elapsed();
                } else if let Some(mh) = mtp_h_blk.as_ref() {
                    // **Qwen4 MTP 的 prefill extend**（中间块；见末块注）
                    if let Some(qd) = self
                        .spec_rt
                        .drafter
                        .as_ref()
                        .and_then(|d| d.builtin_mtp_arc())
                    {
                        let ts = std::time::Instant::now();
                        let sid2 = host.sid;
                        let inherited2 = host.mtp_inherited_pages;
                        let bank2 = host.bank_mut()?;
                        self.builtin_mtp_extend_chunk(bank2, sid2, inherited2, &qd, mh, t, ids, base)
                            .await?;
                        t_ext += ts.elapsed();
                    }
                }
                let face = self.graphs.session.face_mut();
                if !keep_b {
                    face.free_queued(&[b.id]).await?;
                }
                // `mtp_h` 是第二根（multi_scoped 不回收根）⇒ 显式还
                if let Some(mh) = mtp_h_blk.as_ref() {
                    face.free_queued(&[mh.id]).await?;
                }
                // tap 根（诊断面）没人消费：当场还（不还就每 chunk 漏一块）
                if let Some(tb) = mtp_tap_blk.as_ref() {
                    face.free_queued(&[tb.id]).await?;
                }
                face.free_queued(&arena).await?; // E2a:中间块归池(每 chunk 零净增)
                                          // 同上：PLE 查表结果（`ple.emb`，1024 tok ≈ 4 MiB）本 chunk 用毕即还
                                          // 同上：PLE 查表结果（`ple.emb`，1024 tok ≈ 4 MiB）本 chunk 用毕即还
                if let Some(blk) = ple_emb_blk {
                    face.free_queued(&[blk]).await?;
                }
            }
            mrec("prefill.chunk", t_chunk.elapsed());
            if t_ext > std::time::Duration::ZERO {
                mrec("prefill.extend", t_ext);
            }
            Ok(None)
        }
    }
}

// =====================================================================

// ============================================================================
// **chunk 活性归因诊断**(门:`OWL_LIVE_DIAG`;2026-10-19)
// ============================================================================
//
// 问题面:"27B prefill chunk 的激活面 16.5 MiB/token"(单 chunk 峰值 ~2-3 GiB,
// 直接把 KV 池挤到剩 1 GiB)。解释器侧**已有**中途活性回收(refcount 归零即
// free),所以"为什么还这么大"只能靠归因面回答:
//   - 影子 arena 双口径(容量峰值 vs 活跃峰值)的**构成 top-N**(按块名);
//   - 每个回收出口的**拒因直方图**(pending/users/alias/非竞技场/keep)+ 按名分账;
//   - 引用计数推送次数(证明求值器真在推,不是面断了)。
//
// 用法:`OWL_LIVE_DIAG=1`,跑一个 prefill 档,看 `[live-diag]` 四行。
/// 行 checksum:FNV-1a over **原始 dtype 字节**(NaN/±0 不归一;逐位可复现)。
fn row_stats(raw: &[u8], dt: Dtype) -> (u64, f32, f32) {
    let mut sum = 0f64;
    let mut mx = 0f32;
    let mut n = 0usize;
    let esz = dt.size_bytes();
    for c in raw.chunks_exact(esz) {
        let v = match dt {
            Dtype::F16 => half::f16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::BF16 => half::bf16::from_le_bytes([c[0], c[1]]).to_f32(),
            Dtype::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            other => {
                owl_shared::log_debug!(
                    "pf-bisect",
                    "row_stats: 未处理 dtype {other:?}，只回 checksum（rms/max 置 0）"
                );
                return (fnv1a64(raw), 0.0, 0.0);
            }
        };
        sum += f64::from(v) * f64::from(v);
        mx = mx.max(v.abs());
        n += 1;
    }
    let rms = if n == 0 {
        0.0
    } else {
        (sum / n as f64).sqrt() as f32
    };
    (fnv1a64(raw), rms, mx)
}

fn live_diag_begin(on: bool) -> bool {
    if !on {
        return false;
    }
    owl_shared::slab_hint::probe_on(true);
    true
}

fn live_diag_end(on: bool, base: usize, t: usize) {
    if !on {
        return;
    }
    let peak = owl_shared::slab_hint::probe_end();
    owl_shared::log_debug!(
        "live-diag",
        "chunk@{base} t={t}:影子 arena 高水位 = {} MiB",
        peak >> 20
    );
    let rep = owl_shared::slab_hint::take_probe_report();
    if !rep.is_empty() {
        owl_shared::log_debug!("live-diag", "峰值构成:{rep}");
    }
    owl_shared::log_debug!(
        "live-diag",
        "回收出口:{}",
        owl_shared::slab_hint::live_diag::take_report()
    );
    owl_shared::log_debug!(
        "live-diag",
        "引用计数推送 {} 次",
        owl_shared::slab_hint::refs_pushed()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_int8_bt_uses_current_chain_and_rejects_holes() {
        let vals = dense_int8_bt_values(&[0, 7, 9]).expect("无洞链应可转成页表");
        assert_eq!(vals, vec![0.0, 7.0, 9.0]);

        let err = dense_int8_bt_values(&[0, u32::MAX]).expect_err("占位符必须响亮拒");
        let msg = format!("{err}");
        assert!(msg.contains("占位符"), "错误信息应点名占位符: {msg}");
    }
}
