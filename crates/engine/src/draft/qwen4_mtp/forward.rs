//! **Qwen4-MTP 的计算本体**：一步草稿的公共体（`draft_steps`）+ prefill 期的
//! 草稿 KV 物化（`RankDev::qwen4_mtp_extend_chunk`）。
//!
//! 三个消费点（首轮 / 轮末 / prefill extend）共用 [`draft_steps`]：
//! `(h[rows, hc·H], ids[rows]) @ base` → 写 `rows` 行草稿 KV，末行可选出草稿 token。
//! 行/位置的配对口径见 `mod.rs` 的头注。

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::env::EnvProvider;
use owl_models::layers::qwen4::Qwen4Model;
use owl_models::layers::qwen4_mtp::Qwen4Mtp;
use owl_models::layers::qwen4_qsa::QsaLayerCache;
use owl_models::layers::qwen4_qsa::paged::QsaPagedCfg;
use owl_models::layers::rope::Rope;
use owl_models::model::CausalModel;
use owl_models::module::{ForwardCtx, KvBuffers, Module as _, StepKind, TpCtx};
use owl_models::TensorOps;

use super::{DraftHeadPick, Qwen4MtpDrafter};
use crate::draft::common::KvStepRows;
use crate::graph_plan::f32b;
use crate::Result;

/// **草稿步的池面句柄**（每次消费点现取；克隆零拷贝）。
pub(crate) struct Qwen4DraftIo {
    /// 草稿 KV 池叶（`DraftBank::mtp_kvs`，F16 承载）。
    pub(crate) kc: TensorOps,
    pub(crate) vc: TensorOps,
    /// 草稿层的 QSA indexer cache（1 层；与 KV 池**同一页号空间**）。
    pub(crate) qsa: QsaLayerCache,
    /// 草稿 QSA 步表几何（compress/ring 取草稿自己的 indexer 事实）。
    pub(crate) qcfg: QsaPagedCfg,
    pub(crate) gmax: usize,
    pub(crate) page: usize,
    /// `hc*hidden`（`mtp_h` 宽）。
    pub(crate) cols: usize,
    pub(crate) vocab: usize,
    pub(crate) dtype: Dtype,
    /// 会话的草稿页链（`mtp_chain_bt` 的产物；下标 = 逻辑位 / page）。
    pub(crate) bt: Vec<u32>,
}

/// 一步草稿的常量环境（借用；只在一帧内活着）。
pub(super) struct DraftStep<'a> {
    pub(super) q4: &'a Qwen4Model,
    pub(super) mtp: &'a Qwen4Mtp,
    pub(super) env: EnvProvider,
    pub(super) rope: &'a Rope,
    pub(super) tp: Option<&'a TpCtx>,
    /// **打分头的前缀行数上限**（`[spec] mtp_head_rows`；0 = 全表）。
    /// 与图档同源（`SpecRuntime::mtp_head_rows`）—— 图/eager 两条路必须同值。
    pub(super) head_rows: usize,
}

/// **取草稿步的池面句柄**（`None` = 该池没有草稿 KV = 本档不是 Qwen4 MTP）。
pub(crate) fn qwen4_draft_io(
    pool: &crate::state::StatePool,
    d: &Qwen4MtpDrafter,
) -> Result<Option<Qwen4DraftIo>> {
    let (_q4, _mtp) = d.parts()?;
    let Some((kc, vc)) = pool.mtp_kv_leaf() else {
        return Ok(None);
    };
    let qsa = pool
        .qsa_mtp_cache()
        .ok_or_else(|| ModelError::EngineInvariant {
            what: "Qwen4 MTP: 草稿 QSA cache 缺席（attach_qsa_mtp 未跑）".into(),
        })?;
    let qcfg = pool
        .qsa_mtp_page_cfg()
        .ok_or_else(|| ModelError::EngineInvariant {
            what: "Qwen4 MTP: 草稿 QSA 步表几何缺席".into(),
        })?;
    let gmax = pool
        .qsa_mtp_gmax()
        .ok_or_else(|| ModelError::EngineInvariant {
            what: "Qwen4 MTP: 草稿 QSA gmax 缺席".into(),
        })?;
    Ok(Some(Qwen4DraftIo {
        kc,
        vc,
        qsa,
        qcfg,
        gmax,
        page: pool.geom.page.max(1),
        cols: d.h_cols(),
        vocab: _q4.logits_vocab(),
        dtype: pool.geom.dims.dtype,
        bt: Vec::new(),
    }))
}

// ===========================================================================
// 一步草稿（三个消费者的公共体）
// ===========================================================================

/// **执行一段草稿行**：`h` 的第 i 行 → 位置 `base + i` 的草稿 KV 行，
/// `ids[i]` = 该位置的 token（`h` 的第 i 行与它配对）。
///
/// 返回 `(末行 argmax 的草稿 token, res_hc 块)`；`res_hc` 是**根**（调用方 free）。
/// `want_token = false` ⇒ 不算 lm_head/argmax、不做 D2H（prefill extend 只要 KV
/// 落盘：省一整趟全词表权重读 + 一次同步）。
pub(super) async fn draft_steps<D: DeviceClient>(
    face: &mut D,
    st: &DraftStep<'_>,
    io: &Qwen4DraftIo,
    sub: Option<&DraftHeadPick>,
    h: &TensorOps,
    ids: &[u32],
    base: usize,
    want_token: bool,
    // **小表 Htod 场地 + 跨 eval 持久块池**（2026-12-16 M5-c）：同 prefill chunk 的
    // 两刀。`None/None` ⇒ 与旧口径逐位同（老路）。
    //
    // 为什么必须有：非场地口径的每个 Htod 都要等 ack，而 ack 落点 = 该流排到此处的
    // **全部前序工作** ⇒ MTP extend 排在 prefill chunk 之后时，第一步就把整条 chunk
    // 流水等完（实测 `prefill.mtp.ext.hole` p50 **27 ms**，全是等待，不是算力）。
    slab: Option<owl_models::interpreters::HtodSlab>,
    pool: Option<&mut owl_models::interpreters::planner::BlockPool>,
) -> Result<(Vec<u32>, Option<Bytes>)> {
    let t = ids.len();
    if t == 0 {
        return Err(ModelError::EngineInvariant {
            what: "Qwen4 MTP: 0 行的草稿步".into(),
        });
    }
    let t_prep = std::time::Instant::now();
    let page = io.page;
    let last_pos = base + t - 1;
    if io.bt.len() < (last_pos + 1).div_ceil(page) {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "Qwen4 MTP: 页链 {} 页 < 位置 0..={last_pos} 需要的 {}",
                io.bt.len(),
                (last_pos + 1).div_ceil(page)
            ),
        });
    }
    // 行 → (槽号, 可见长度, RoPE 位置)：纯算术，收在 `draft::common::KvStepRows`
    let rows = KvStepRows::build(&io.bt, page, base, t)?;
    let (slots_x, lens_x, pos_x) = (rows.slots, rows.lens, rows.pos);
    let slots_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&slots_x));
    let lens_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&lens_x));
    let pos_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&pos_x));
    let ids_t = TensorOps::from_host(
        Dtype::F32,
        vec![t],
        &f32b(&ids.iter().map(|&v| v as f32).collect::<Vec<_>>()),
    );
    let bt_t = TensorOps::from_host(
        Dtype::F32,
        vec![1, io.bt.len()],
        &f32b(&io.bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
    );
    let kv = KvBuffers {
        k_cache: io.kc.clone(),
        v_cache: io.vc.clone(),
        slots: slots_t.clone(),
        kv_lens: lens_t.clone(),
        block_tables: bt_t,
        int8: None,
    };
    // QSA 步表：单请求、t 行 query、物理页链 = 草稿链
    // **计时（2026-12-13 W28）**：这一步是 O(页表) 的 host 重建 + 9 个 H2D 小张量，
    // 每轮草稿链跑 2~4 次 ⇒ 长上下文下是 propose 的主要 host 税。探针只是个 tag。
    let t_qsa_build = std::time::Instant::now();
    let step_qsa = crate::exec::qsa::QsaStep::build(
        io.qcfg,
        &[last_pos + 1],
        &[0, t],
        &[io.bt.as_slice()],
        io.gmax,
    )?;
    crate::exec::mrec("spec.qsa.build.draft", t_qsa_build.elapsed());
    let tables = step_qsa.tables();
    let mut ctx = ForwardCtx::minimal(t);
    ctx.kind = if t == 1 {
        StepKind::Decode
    } else {
        StepKind::Prefill
    };
    ctx.pos = Some(&pos_t);
    ctx.kv = Some(&kv);
    ctx.kv_slots = Some(&slots_t);
    ctx.kv_lens = Some(&lens_t);
    ctx.qsa_tables = Some(&tables);
    ctx.qsa_cache = Some(&io.qsa);
    ctx.rope = Some(st.rope);
    ctx.env = st.env;
    // 路由专家的**第二份 bank**（缺 = MoE 层响亮毒化）
    ctx.paged = st.mtp.paged_layer();
    // e = emb(t)，h = 种子/接力；前向 = front → 一层 Qwen4 → head_mix
    crate::exec::mrec("spec.qwen4mtp.dstep.prep", t_prep.elapsed());
    let e = st.q4.embed().forward(&ids_t, &ctx);
    // **catch-up（`want_token=false`）走 KV-only 前向**（2026-12-15）：
    // 只建 front + 一层 attn_mix + `K0 写/compress/carry` 三类副作用节点，
    // 跳过注意力 / MoE / combine / head（它们的产物本函数当场丢弃）。
    // 链 KV 由同一批投影与同一批写核产生 ⇒ 与整层前向**逐位同**（AL 不变）。
    // **catch-up 的 KV-only 开关**（2026-12-15）：核/模型面都通，实测 prefill
    // 3736→4609 t/s（8k，+23%），链 KV 由 `[probes] mtp_chain_hash` 逐位把关。
    //
    // **rebase 到 888f0d67 后曾撞 `[copy-src-arg] … DeadBlock`（首请求 500）——
    // 根因不在本档**：是「解释器块池 × 段边界清残块」的块寿命冲突
    // （`drain_turn_stale` 把池缓存的块真 free，池的空闲表留下已死 id；
    // `BlockPool::cached_ids` + `drain_prefill_stale` 豁免集 + turn 收尾先抽干
    // 已修）。修后本档在新基底上重开：
    //   ①首请求正常（同一 prompt 四发逐字节同）；②`[probes] mtp_chain_hash`
    //   与关臂逐位相同（chunk=256 / 1984 tok）；③8k prefill 4152 → 4.6~4.7k。
    const KV_ONLY_CATCHUP: bool = true;
    // **只对 t>1 的 chunk 主体走 KV-only**（2026-12-15）：洞行播种那一发（t=1，
    // `h=0`）在 side-effect 口径下写出的链 KV 与整层前向不同（`[probes]
    // mtp_chain_hash` 定位到"洞行非零"）；它只有 1 行、成本可忽略 ⇒ 保留整层路。
    let kv_only = KV_ONLY_CATCHUP && t > 1;
    if !want_token && kv_only {
        let ts_ev = std::time::Instant::now();
        let roots = st.mtp.forward_kv_only(h, &e, &ctx)?;
        let refs: Vec<&TensorOps> = roots.iter().collect();
        // **side-effect 口径**（根 = 写核 `K0写/compress/carry`，值没人读；收尾由
        // 解释器自还）+ main 的 Htod 场地 / 持久块池（同 chunk 的小表 Htod 不排干
        // 整条 chunk 流水）。
        owl_models::interpreters::eval_ops_side_effect_env_slab_pool(
            &refs, face, st.env, st.tp, slab, pool,
        )
        .await?;
        crate::exec::mrec("spec.qwen4mtp.eval.kvonly", ts_ev.elapsed());
        return Ok((Vec::new(), None));
    }
    let out = st.mtp.forward_streams(h, &e, &ctx)?;
    if out.y.is_poisoned() {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "Qwen4 MTP: 前向毒化（base={base} t={t}）—— \
                 多为缺 ctx.kv/qsa_cache/qsa_tables/专家 bank"
            ),
        });
    }
    if out.y.shape()[0] != t {
        return Err(ModelError::EngineInvariant {
            what: format!("Qwen4 MTP: y 行数 {} ≠ 步长 {t}", out.y.shape()[0]),
        });
    }
    crate::exec::mrec("spec.qwen4mtp.dstep.build", t_prep.elapsed());
    if !want_token {
        // **默认路**（`KV_ONLY_CATCHUP = false`）：整条前向跑完，只 eval 单根
        // `res_hc`（除链 KV 写之外全是废算，但它的数值行为是既有的、
        // 已被逐字节门口径覆盖过）。
        let roots: [&TensorOps; 1] = [&out.h];
        let ts_ev = std::time::Instant::now();
        let blks = owl_models::interpreters::eval_ops_multi_scoped_env_slab_pool(
            &roots, face, st.env, st.tp, slab, pool,
        )
        .await?;
        crate::exec::mrec("spec.qwen4mtp.eval.kvonly", ts_ev.elapsed());
        return Ok((Vec::new(), Some(blks[0].clone())));
    }
    // **只把末行喂 lm_head**（一段行的末位 = 最新预测位）：头是 Q6_K 全词表
    // （≈340 MB 权重），m 行的 MMVQ 是逐行重读 ⇒ 少一行就少一整趟权重读。
    // ⚠️ `out.y` 的行宽是 **hidden**（不是 `io.cols = hc*hidden`）——
    // 用 cols 算偏移会越过块尾（实测 `launch-arg: byte_offset=376832 >
    // block_len=98304`，98304 = 24×2048×2 = y 块）。
    let yw = out.y.shape()[1];
    let last_y = out.y.slice_view((t - 1) * yw, vec![1, yw]);
    // **子集头**（在时）只给子集行打分：0.61 ms → ~0.1 ms（Strata 同款）。
    // 读回的是**子集下标**，`row_to_id` 映回 token id（未命中子集 = 该 token
    // 永远草不出来，接受侧仍用 target 全表 ⇒ 正确性不变）。
    let (logits, n_rows) = super::draft_head_logits(
        st.q4,
        sub,
        &st.env.gguf,
        &last_y,
        st.head_rows,
        io.vocab,
    );
    let tok_op = owl_models::ops::argmax_f32idx(&logits, n_rows, 0);
    // 两出口一次求值：本步草稿 + res_hc（下一步的接力）
    let roots: [&TensorOps; 2] = [&tok_op, &out.h];
    let ts_ev = std::time::Instant::now();
    let blks = owl_models::interpreters::eval_ops_multi_scoped_env_slab_pool(
        &roots, face, st.env, st.tp, slab, pool,
    )
    .await?;
    crate::exec::mrec("spec.qwen4mtp.eval", ts_ev.elapsed());
    if blks.len() != 2 {
        return Err(ModelError::EngineInvariant {
            what: format!("Qwen4 MTP: 根数 {} ≠ 2", blks.len()),
        });
    }
    let mut buf = vec![0u8; 4];
    let ts_rd = std::time::Instant::now();
    face.dtoh(&blks[0], &mut buf).await?;
    face.free(&[blks[0].id]).await?;
    crate::exec::mrec("spec.qwen4mtp.read", ts_rd.elapsed());
    // ⚠️ `argmax_f32idx` 输出 **F32 承载的 id 值**（不是 u32 位型）——
    // 按 u32 位型读会得到 0x44EF0000 这类"浮点比特当 id"的垃圾草稿
    // （2026-12-13 W20 实测：drafts=[1156349952] = f32 1912.0）。
    let idx = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u32;
    let tok = match sub {
        Some(pick) => *pick
            .row_to_id()
            .get(idx as usize)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "Qwen4 MTP: 子集下标 {idx} 越界（子集 {} 行；argmax 槽宽错？）",
                    pick.row_to_id().len()
                ),
            })?,
        None => idx,
    };
    Ok((vec![tok], Some(blks[1].clone())))
}

/// **prefill 期是否把提示词灌进草稿 KV**（`(h_p, x_{p+1}) @ p+1`）。
///
/// 代价 = MTP 层整 chunk 前向（生产档 MoE 走 grouped Q5_K）。
/// **A/B 定谳（2026-12-13，4080 / 3 长度 ×1 轮）**：
///
/// | | prefill | AL | decode |
/// |---|---|---|---|
/// | 关 | 3657 / 4899 / 5763 | 0.78 | 140.5 |
/// | **开**（生产） | 3334 / 4462 / 4971（**−10%**） | **0.82~0.88** | **149.7** |
///
/// ⇒ 放弃 10% prefill 换 7% decode（decode 是主线）。要两全 = 给 MTP 的 Q5_K
/// 开 MMA 档（grouped 标量档只有 4 TFLOPS，见施工计划 §38.10-3）。
const QWEN4_MTP_PREFILL_EXTEND: bool = true;

impl<D: DeviceClient> crate::engine::RankDev<D> {
    /// **prefill 的草稿 KV 物化**（`(h_p, x_{p+1}) @ p+1`，逐 chunk）。
    ///
    /// `h` = 本 chunk 的 `mtp_h`（`[rows, hc*H]`），`ids` = chunk 的 token
    /// （`h` 的第 i 行配对 `ids[i+1]`）⇒ 写 **rows-1** 行
    /// （位置 `base+1 ..= base+rows-1`）。
    ///
    /// ⚠️ **本版不接跨 chunk 接力**（llama.cpp 的 `pending_h`）：末 chunk 的末行
    /// 交给 `propose_first`，但中间 chunk 的末行没人配对 ⇒ 每个 chunk 边界缺 1 行
    /// （位置 `base`）。影响 = 每 chunk 1 个 4-token 压缩组（chunk=2048 时 ≤0.2%），
    /// 已入档（施工单 §38.6 偏差）；要补齐得把"上一 chunk 末行 + 本 chunk 首 token"
    /// 拼成一行先写。
    pub(crate) async fn qwen4_mtp_extend_chunk(
        &mut self,
        bank: &mut crate::session::Store,
        sid: u64,
        d: &Qwen4MtpDrafter,
        h: &Bytes,
        rows: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<()> {
        if !QWEN4_MTP_PREFILL_EXTEND || rows < 2 {
            return Ok(());
        }
        if ids.len() < rows {
            return Err(ModelError::EngineInvariant {
                what: format!("Qwen4 MTP extend: ids {} < rows {rows}", ids.len()),
            });
        }
        // **分相探针（M5-c）**：`prefill.mtp.extend` 在 chunk 上实测 29 ms（chunk 墙钟
        // 的 29%），但里面是四件事（页链 / 新链清零 / 洞行 / 主 extend）——
        // 不分相就不知道该砍哪一刀。
        let t_all = std::time::Instant::now();
        let chain_hash_probe = self.boot.probes.mtp_chain_hash;
        let (q4, mtp) = d.parts()?;
        let mut io = qwen4_draft_io(&self.pool, d)?
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP extend: 草稿池缺席".into(),
            })?;
        // **本会话的草稿链是不是新建的**（`mtp_block_table` 为空）。
        //
        // ⚠️ 判据必须在 `table_for_session` **之前**取：那一步会 `ensure_mtp_for_len`
        // / `commit_mtp_table` 把表直接写进会话账（`crates/store/src/session/
        // sessions.rs`）⇒ 之后再看「表是否为空」永远为 false（2026-12-14 评审
        // 定谳：旧写法把 2026-12-13 的 carry 清零修复整个废掉了）。
        let fresh_chain = bank
            .session(sid)
            .map(|s| s.mtp_block_table.is_empty())
            .unwrap_or(true);
        // **借来的前缀页数**（内容寻址复用；0 = 自建链）。判据必须在
        // `table_for_session` 之前取 —— 那一步会增长表长度。
        let inherited = bank
            .session(sid)
            .map(|s| s.mtp_inherited_pages)
            .unwrap_or(0);
        // 页链：覆盖到 base+rows-1（含）⇒ token 数 = base+rows
        let t_bt = std::time::Instant::now();
        io.bt = crate::draft::mtp::chain::table_for_session(
            bank,
            self.spec_rt.mtp_ring(),
            io.page,
            sid,
            base + rows,
        )?;
        crate::exec::mrec("prefill.mtp.ext.bt", t_bt.elapsed());
        let t = rows - 1;
        let h_view = TensorOps::of_block(h.id, io.dtype, vec![t, io.cols]);
        let env = self.spec_rt.draft_env();
        let rope = self.boot.rope.clone();
        let tp = self.boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
            head_rows: self.spec_rt.mtp_head_rows(),
            env,
            rope: &rope,
            tp: tp.as_ref(),
        };
        // ── ① **洞行播种**（位置 `base`，2026-12-13 修）──────────────────────
        //
        // 位置 `base` 的草稿 KV 行需要 `(h_{base-1}, x_base)` 配对：
        // * 首 chunk(base=0)：`h_{-1}` 不存在（llama.cpp 同样从 pos=1 起链）；
        // * 后续 chunk：上一 chunk 的末行 h 不在本函数手里（跨 chunk 接力未做）。
        //
        // **旧实现直接跳过这一行 ⇒ 它永远是池里上一任页的内容**（草稿链页在会话
        // 之间复用，池只在 boot 期清零）。草稿的 attention 按 `lens = pos+1`
        // 把这一行**读进去**，脏值量级又随 boot 的页分配顺序变 ⇒
        // **同一 prompt/深度下 AL 跨 boot 不可复现**（实测 0.869 vs 0.947，
        // 而目标输出逐位相同 ⇒ 不确定的只是草稿）。
        //
        // 这里用 `h = 0` 给它播种：确定性、量级同分布（首 chunk 的 h_{-1} 本来就是 0），
        // 且只需一行（t=1、`want_token=false`，多一次 K/V 写 + 一次 MTP 前向）。
        // 正解 = 跨 chunk 接力（llama.cpp `pending_h`，W24 待办）：把上一 chunk
        // 末行 h 与本 chunk 首 token 拼成一行，届时本步可以删掉。
        let zero_h = TensorOps::zeros(io.dtype, vec![1, io.cols]);
        // ── ①a **新链起点：把 indexer 的 carry 尾巴清零**（2026-12-13）────
        //
        // `qsa_mtp` 的 `carry/carry_len`（跨 chunk raw-K tail，`[S,3,idx_dim]`）
        // 是**池内常驻小账**：boot 时清零，但**跨会话复用**（per seq 槽）。
        // 不清就继承上一任会话的尾 K ⇒ 索引器选出不同的压缩组 ⇒ 草稿不同。
        // 实测同 boot 内同一 prompt：先跑代码 0.932、再跑中文后变 0.882
        // （目标输出逐位不变 ⇒ 脏的只是草稿）；跨 boot 的 0.932/0.855 同源。
        //
        // 判据 = **本会话的草稿链是新建的**（`fresh_chain`，在领页之前取；见上）：
        // 此时草稿与上一任会话没有任何关系，carry 必须从 0 起步；显式会话的
        // 第二轮起保留链（carry 是上一轮的尾，本来就该继承）。
        let t_zero = std::time::Instant::now();
        if fresh_chain {
            // 自建链：压缩行全是池里上一任的键 ⇒ 必须整片清。
            // `compressed`（[nb, states, 1, idx_dim] 的压缩组键）同样是池内常驻、
            // 逐页复用：本会话只写自己覆盖到的组，未覆盖的组是上一任会话的键 ⇒
            // indexer 的选择会受污染。新链起点整片清零（256 KB 量级，一次 memset）。
            for t in [&io.qsa.carry_len, &io.qsa.carry, &io.qsa.compressed] {
                // **非阻塞版**（M5-c）：这里的 ack 会等整条 prefill 流水
                // （实测 16.4 ms/chunk 纯等待）；同流 FIFO 已保序。
                crate::exec::zero_pool_block_queued(
                    self.graphs.session.face_mut(),
                    t,
                    "qwen4-mtp/carry",
                )
                .await?;
            }
            crate::exec::mcnt("prefill.mtp.extend.fresh", 1);
        } else if inherited > 0 {
            // **借来的前缀（内容寻址复用）**：压缩行按**物理页**寻址，那些组键
            // 属于捐赠者、与本前缀逐位一致 —— 清掉等于把借来的索引抹了，
            // 草稿会瞎选组。只清 per-session 的 carry（跨 chunk raw K 尾）：
            // 页 32 / 组 4 ⇒ 复用边界天然组对齐，从 0 起步是对的。
            for t in [&io.qsa.carry_len, &io.qsa.carry] {
                crate::exec::zero_pool_block(
                    self.graphs.session.face_mut(),
                    t,
                    "qwen4-mtp/carry",
                )
                .await?;
            }
            crate::exec::mcnt("prefill.mtp.extend.inherit", 1);
            crate::exec::mcnt("prefill.mtp.extend.inherit_pages", inherited as u64);
        }
        crate::exec::mrec("prefill.mtp.ext.zero", t_zero.elapsed());
        let t_hole = std::time::Instant::now();
        owl_models::interpreters::set_nan_scope("mtp-hole");
        let (_tok_hole, res_hole) = draft_steps(
            self.graphs.session.face_mut(),
            &st,
            &io,
            None,
            &zero_h,
            &ids[0..1],
            base,
            false,
            // **不给场地（M5-c 修正）**：prefill chunk 的 A/B 场地是**两块轮转**，
            // 而 extend 跑在 chunk 之后、下一 chunk 之前 —— 无论借哪一块，都会与
            // 「上一 chunk 仍在飞的 H2D（>64 KB 的表走 H2d 流）」或「下一 chunk 的
            // 写」撞在同一段字节上（跨流无 FIFO 序）。实测后果 = 间歇性
            // `CUDA_ERROR_ILLEGAL_ADDRESS`（块表被踩 ⇒ 越界访问），且只在
            // 奇偶拍撞上时才复现。**持久池仍给**（池块的所有权在 eval 收尾就交还，
            // 不会与在飞核共享同一块）。
            None,
            self.interp_pool.as_mut(),
        )
        .await?;
        let t_hf = std::time::Instant::now();
        // KV-only 档（`want_token=false` 且 t>1）没有对外块（副作用根由解释器自还）；
        // 洞行那一发恒走整层前向 ⇒ 恒有块。
        if let Some(r) = res_hole {
            self.graphs.session.face_mut().free(&[r.id]).await?;
        }
        crate::exec::mrec("prefill.mtp.ext.hole.free", t_hf.elapsed());
        crate::exec::mrec("prefill.mtp.ext.hole", t_hole.elapsed());
        crate::exec::mcnt("prefill.mtp.extend.hole", 1);
        // ── ② 本 chunk 的 `(h_p, x_{p+1}) @ p+1` ────────────────────────────
        let t_main = std::time::Instant::now();
        owl_models::interpreters::set_nan_scope("mtp-main");
        let (_tok, res) = draft_steps(
            self.graphs.session.face_mut(),
            &st,
            &io,
            None,
            &h_view,
            &ids[1..rows],
            base + 1,
            false,
            // **不给场地（M5-c 修正）**：prefill chunk 的 A/B 场地是**两块轮转**，
            // 而 extend 跑在 chunk 之后、下一 chunk 之前 —— 无论借哪一块，都会与
            // 「上一 chunk 仍在飞的 H2D（>64 KB 的表走 H2d 流）」或「下一 chunk 的
            // 写」撞在同一段字节上（跨流无 FIFO 序）。实测后果 = 间歇性
            // `CUDA_ERROR_ILLEGAL_ADDRESS`（块表被踩 ⇒ 越界访问），且只在
            // 奇偶拍撞上时才复现。**持久池仍给**（池块的所有权在 eval 收尾就交还，
            // 不会与在飞核共享同一块）。
            None,
            self.interp_pool.as_mut(),
        )
        .await?;
        // 这一发的 res_hc 没人消费（extend 只要 KV 落盘）；KV-only 档没有块可还
        let t_mf = std::time::Instant::now();
        if let Some(r) = res {
            self.graphs.session.face_mut().free(&[r.id]).await?;
        }
        crate::exec::mrec("prefill.mtp.ext.main.free", t_mf.elapsed());
        crate::exec::mrec("prefill.mtp.ext.main", t_main.elapsed());
        crate::exec::mrec("prefill.mtp.extend.all", t_all.elapsed());
        crate::exec::mcnt("prefill.mtp.extend.rows", t as u64);
        // **链 KV 逐位指纹**（`[probes] mtp_chain_hash`，2026-12-15）：catch-up 的
        // 等价性只能靠它判 —— 直接把草稿池的 k/v 叶回读并打一枚 FNV-1a 64。
        // 注意：整片池而不是"链上的块"，因为池是**本会话独占**的草稿链池，
        // 且整片回读只需一次 dtoh（逐块会变成数十次小拷贝）。
        if chain_hash_probe {
            // **只哈希链上的块**（`io.bt`），不哈希整片池：池块跨请求复用，
            // 整片哈希会把"没写的块里的上一任残留"算进来 ⇒ 分配顺序一变就假阳性。
            // 池叶在**池 ledger**、dtoh 只能读本 face 的账 ⇒ 逐块拷进 session
            // 账的 scratch 再回读（同 `dump_kv_page` 的既有口径）。
            use owl_models::ops::PlanNode as _;
            let page = io.page;
            let blk_elems = io.kc.shape().iter().product::<usize>() / (self.pool.geom.nb.max(1));
            let blk_bytes = blk_elems * io.kc.dtype().size_bytes();
            let want = (base + rows).div_ceil(page).min(io.bt.len());
            let mut kv = [0u64; 2];
            let mut nz = 0usize;
            let mut first_blk = 0u64;
            let mut blocks_nz = String::new();
            for (slot, leaf) in [&io.kc, &io.vc].into_iter().enumerate() {
                let pool_id = match leaf.op() {
                    owl_models::ops::Op::Block { id } => *id,
                    _ => {
                        return Err(ModelError::EngineInvariant {
                            what: format!("mtp-chain-hash: 草稿池叶不是块叶（槽 {slot}）"),
                        })
                    }
                };
                let face = self.graphs.session.face_mut();
                let scratch = face.alloc(Dtype::U32, blk_bytes / 4, "probe.mtp_chain_hash").await?;
                let src = owl_iface::contract::Bytes::new(
                    pool_id,
                    blk_bytes / 4,
                    owl_iface::contract::Dtype::U32,
                    0,
                );
                let mut buf = vec![0u8; blk_bytes * want.max(1)];
                for (k, blk) in io.bt.iter().take(want).enumerate() {
                    face.copy_block_at(
                        &src,
                        *blk as usize * blk_bytes,
                        &scratch,
                        0,
                        blk_bytes,
                    )
                    .await?;
                    face.dtoh(&scratch, &mut buf[k * blk_bytes..(k + 1) * blk_bytes])
                        .await?;
                }
                let _ = face.free(&[scratch.id]).await;
                kv[slot] = fnv1a64(&buf[..blk_bytes * want]);
                if slot == 0 {
                    nz = buf[..blk_bytes * want].iter().filter(|b| **b != 0).count();
                    first_blk = fnv1a64(&buf[..blk_bytes.min(buf.len())]);
                    // 逐块 nz（定位"哪一块的行不同"；诊断期用）
                    let mut per = Vec::new();
                    for k in 0..want {
                        per.push(
                            buf[k * blk_bytes..(k + 1) * blk_bytes]
                                .iter()
                                .filter(|b| **b != 0)
                                .count(),
                        );
                    }
                    blocks_nz = format!("{per:?}");
                }
            }
            owl_shared::log_info!(
                "mtp-chain-hash",
                "base={} rows={} blocks={} k={:016x} v={:016x} nz={} b0={:016x} per={}",
                base,
                rows,
                (base + rows).div_ceil(page),
                kv[0],
                kv[1],
                nz,
                first_blk,
                blocks_nz
            );
        }
        Ok(())
    }
}

/// FNV-1a 64（探针用；只求"同字节必同值、异字节实际必异"）。
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}
