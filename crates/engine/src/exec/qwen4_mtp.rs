//! **Qwen4 内建 MTP 的引擎侧草稿面**（`blk.40.nextn.*`；2026-12-13 W20）。
//!
//! 与 27B 的 [`owl_models::layers::mtp::MtpPredictor`] **结构不同**：
//!
//! ```text
//! 27B MTP : (h, emb) → fc(concat) → 1 层 Transformer → lm_head
//! Qwen4 MTP: (h[hc·H], emb[H]) → MtpFront（组RMS ×1+w + 逐 stream eh_proj）
//!            → 一层完整 Qwen4（HC attn → **QSA**（自有 KV/indexer cache）→ combine
//!              → HC ffn → **paged MoE** → combine）
//!            → HyperConnection(Final) head_mix → 共享 lm_head
//! ```
//!
//! ⇒ 草稿步必须备齐 QSA 的四件（施工单 §37.5-2）：
//! `ctx.{kv, qsa_cache, qsa_tables}` + `ctx.pos/rope`；`kv` 是 `DraftBank::mtp_kvs`
//! （草稿池），`qsa_cache` 是 `StatePool::qsa_mtp`（1 层），两者**同一页号空间**。
//!
//! # 一条草稿步 = `(h[rows, hc·H], ids[rows])` @ 起始位置
//!
//! 「行」是**草稿层自己的一层网络**的 KV 行，行号 = **token 自己的位置**：
//! 第 i 行吃 `(h@(base+i-1), emb(x@(base+i)))`，其 `y` 预测 `x@(base+i+1)`
//! （llama.cpp `common/speculative.cpp` 头注：「pair (h_p, x_{p+1}) at MTP pos p+1」）。
//!
//! 三个消费者共用 [`Engine::qwen4_mtp_steps`]：
//!
//! | 消费者 | 行区间 | 用途 |
//! |---|---|---|
//! | **prefill extend**（`qwen4_mtp_extend_chunk`） | chunk 的 `base+1 ..= base+t-1` | 把提示词灌进草稿 KV |
//! | **首轮**（`qwen4_mtp_propose_first`） | prompt 末位 `pos`（1 行） | 第一枚草稿（吃 prefill 末 chunk 的 `h@pos-1`） |
//! | **轮末**（`qwen4_mtp_propose_round`） | `pos+1 ..= pos+m+1`（m+1 行）+ 链步 | 下一轮草稿块 |
//!
//! ⚠️ 与 DFlash2 的差别（别抄错）：
//! * 草稿 `h` 的种子**不是** `hid`（那是 final mixer 之后），是 `mtp_h`
//!   （`[T, hc*H]`，final mixer **之前**，逐 stream）；
//! * 位置口径差一位 = 草稿全废（RoPE 相位 + 可见集都跟着错）。
//!
//! # 回滚
//!
//! `depth=1` 时每轮写的行**全是要被保留的**（下一轮从新的 F 起写，旧行不被读）⇒
//! 不需要 rollback。`depth>1` 的链步会把 KV 写到"未来位置"，部分接受后必须回退
//! （W6 未做）⇒ 目前**响亮拒**，不赌"反正会被覆盖"。

use std::sync::Arc;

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

use crate::graph_plan::f32b;
use crate::Result;


/// **补齐草稿块到 `depth` 枚**（链步被压缩组门/短族跳过时）。
///
/// 为什么必须补齐：verify 图的块是**定形**的（depth+1 行）。
/// 为什么补**末位真草稿**（不是 `u32::MAX`）：verify 图会把块里**每一行**
/// 都真的送进 embedding 前向 —— 用 `u32::MAX` 当哨兵会在下一轮
/// `embed(4294967295)` 越界读，首请求级 `CUDA_ERROR_ILLEGAL_ADDRESS`
/// （2026-12-14 定谳：只在「m<depth 且链步被压缩组门跳过」的下一轮触发）。
/// 重复末位草稿是安全的：那一行的 target argmax 仍是**target 自己的预测**，
/// 被接受也只是多提交一个正确 token（同 `dumb` 档），不会产出错误文本。
fn pad_drafts(drafts: &mut Vec<u32>, depth: usize) {
    let fill = drafts.last().copied().unwrap_or(0);
    while drafts.len() < depth {
        drafts.push(fill);
    }
}

/// **草稿步的子集头**（Strata `draft_vocab.bin` 同款；2026-12-13 W22）。
///
/// 为什么：草稿步每轮要对全词表算一次 argmax ⇒ 读 340 MB 权重（0.61 ms，与
/// verify 的 head 各付一遍）。Strata 的草稿只给**子集行**打分（40,525 行），
/// 我们同法：boot 期把子集行块字节拷进一张小表，草稿步只读它。
///
/// ⚠️ **正确性**：子集只影响**草稿分布**（草中子集外的 token 永远草不出来），
/// 接受侧的 target 仍是全表 ⇒ 输出正确性不变（施工单 §37.5-6）。
#[derive(Clone)]
pub(crate) struct DraftHeadSubset {
    /// `[rows, row_bytes]` U8（块字节原样；每个 bank 行 = 一个 token id）
    pub bank: TensorOps,
    pub ty: owl_models::formats::gguf::GgmlTy,
    /// bank 行数（= 子集大小）
    pub rows: usize,
    /// bank 行号 → token id
    pub row_to_id: Vec<u32>,
    /// `[2]` F32 = {0, 1}（`expert_gguf_gemm` 的单槽区间；常量块，图里可烘）
    pub off: TensorOps,
    pub k: usize,
}

impl DraftHeadSubset {
    /// 子集行数上限的**健康门**：太少（< 4096）说明脚本判据把词表切废了。
    pub(crate) const MIN_ROWS: usize = 4096;
}


/// **选草稿子集**（Strata `tools/draft_vocab.py` 同精神，实现简化）。
///
/// 档位由 `[spec] mtp_draft_vocab` 决定（单一事实源；本函数不读 env）：
/// * `Auto`（出厂档）：`ASCII 且 id < 64k` ∪ **CJK/假名/谚文全留**（≈52% 行）
/// * `En`（纯英/代码档）：只留 `ASCII 且 id < 64k`（≈26% 行；中文几乎草不出来）
/// * `Full`：不得调用（调用点直接回 `None` = 全表头）；走到这里 = 接口误用，响亮拒
///
/// 不保：西里尔/阿拉伯/其它脚本 ⇒ 那些语言只会“草不出来”，**不影响正确性**
/// （接受侧 target 仍是全表）。
pub(crate) fn select_draft_vocab(
    tok: &owl_models::tokenizer::Tokenizer,
    vocab: usize,
    mode: owl_shared::config::MtpDraftVocab,
) -> std::result::Result<Vec<u32>, String> {
    use owl_shared::config::MtpDraftVocab;
    if mode == MtpDraftVocab::Full {
        return Err("mtp_draft_vocab=full 不走子集（调用点应直接回全表头）".into());
    }
    let keep_cjk = mode == MtpDraftVocab::Auto;
    fn keep_script(c: char) -> bool {
        let u = c as u32;
        // CJK 统一表意 / 扩展 A / 假名 / 谚文 / 全角标点
        matches!(u,
            0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F
            | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F
            | 0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF
            | 0x3000..=0x303F | 0xFF00..=0xFF65 | 0xFFA0..=0xFFEF)
    }
    // **ASCII 只留高频段，CJK 全留**（2026-12-13 W22 实测定谳）。
    //
    // 为什么 ASCII 要裁：本词表 ASCII token 有 127,792 个（byte-BPE 的长尾），
    // 全留 ⇒ 子集 78%、头只从 398 MiB 降到 310 MiB，草稿步只省 0.08 ms（不值）。
    // Qwen 系词表的 id ≈ BPE 合并频序 ⇒ 前 64k 已覆盖高频词。
    //
    // 为什么 CJK **不**裁：Strata 自己的教训（`terminal/tools/draft_vocab.py` 头注
    // `#137`）——"生成物主要来自英文与代码的子集只有 55,328 个 Han 里的 27 个，
    // 于是中文答案几乎草不出来"。他们**出厂的** `draft_vocab.bin` 因此是
    // **106,299 行**（`_en` 才是 40,525）。我们照"出厂档"办：CJK 全留（65,929），
    // ASCII 取前 64k ⇒ 合计 ≈129k（52%），中文/英文都能草。
    let id_cap = 65_536u32.min(vocab as u32);
    let mut out = Vec::with_capacity(160 * 1024);
    let mut ascii = 0usize;
    let mut cjk = 0usize;
    for id in 0..vocab as u32 {
        // 单 id 解码：空串 = 非独立 token（byte-level 残片）⇒ 跳过
        let s = tok.decode(&[id]);
        if s.is_empty() {
            continue;
        }
        let a = s.chars().all(|c| (c as u32) < 0x80);
        let c = keep_cjk && s.chars().any(keep_script);
        // CJK 无条件保；纯 ASCII 只在 id 上界内保
        if c || (a && id < id_cap) {
            ascii += a as usize;
            cjk += c as usize;
            out.push(id);
        }
    }
    eprintln!(
        "[draft-vocab] 词表 {vocab} → {} 行（档 {}；ascii≤64k {ascii} / cjk {cjk}）",
        out.len(),
        mode.label()
    );
    if out.is_empty() {
        return Err("子集为空（tokenizer decode 全失败？）".into());
    }
    Ok(out)
}

/// **草稿头句柄**：只持主模型 Arc + 位数事实（MTP 权重住在 `Qwen4Model.mtp`）。
pub(crate) struct Qwen4MtpDrafter {
    model: Arc<dyn CausalModel>,
    /// `mtp_h` 的列宽（`hc * hidden`）。
    h_cols: usize,
}

impl Qwen4MtpDrafter {
    pub(crate) fn new(model: Arc<dyn CausalModel>, h_cols: usize) -> Result<Self> {
        let q4 = model
            .as_any()
            .downcast_ref::<Qwen4Model>()
            .ok_or_else(|| ModelError::Msg("Qwen4MtpDrafter: 主模型不是 Qwen4Model".into()))?;
        let mtp = q4.mtp.as_ref().ok_or_else(|| {
            ModelError::Msg("Qwen4MtpDrafter: 模型未建 MTP 头（装载时 build_mtp=false）".into())
        })?;
        if h_cols != mtp.h_cols() {
            return Err(ModelError::Msg(format!(
                "Qwen4MtpDrafter: h 出口宽 {h_cols} ≠ hc*hidden {}（配置与模型不一致）",
                mtp.h_cols()
            )));
        }
        Ok(Self { model, h_cols })
    }

    pub(crate) fn model(&self) -> &Arc<dyn CausalModel> {
        &self.model
    }

    pub(crate) fn h_cols(&self) -> usize {
        self.h_cols
    }

    /// 取 `(模型, MTP 头)` 两个借用（供草稿步使用）。
    fn parts(&self) -> std::result::Result<(&Qwen4Model, &Qwen4Mtp), ModelError> {
        let q4 = self
            .model
            .as_any()
            .downcast_ref::<Qwen4Model>()
            .ok_or_else(|| ModelError::Msg("Qwen4 MTP: 主模型不是 Qwen4Model".into()))?;
        let mtp = q4
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Msg("Qwen4 MTP: 模型未建 MTP 头".into()))?;
        Ok((q4, mtp))
    }
}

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
struct DraftStep<'a> {
    q4: &'a Qwen4Model,
    mtp: &'a Qwen4Mtp,
    env: EnvProvider,
    rope: &'a Rope,
    tp: Option<&'a TpCtx>,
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
async fn draft_steps<D: DeviceClient>(
    face: &mut D,
    st: &DraftStep<'_>,
    io: &Qwen4DraftIo,
    sub: Option<&DraftHeadSubset>,
    h: &TensorOps,
    ids: &[u32],
    base: usize,
    want_token: bool,
) -> Result<(Vec<u32>, Bytes)> {
    let t = ids.len();
    if t == 0 {
        return Err(ModelError::EngineInvariant {
            what: "Qwen4 MTP: 0 行的草稿步".into(),
        });
    }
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
    // 行 → (槽号, 可见长度, RoPE 位置)
    let slot_at = |p: usize| (io.bt[p / page] * page as u32 + (p % page) as u32) as f32;
    let slots_x: Vec<f32> = (0..t).map(|i| slot_at(base + i)).collect();
    let lens_x: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
    let pos_x: Vec<f32> = (0..t).map(|i| (base + i) as f32).collect();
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
    let step_qsa = crate::exec::qsa::QsaStep::build(
        io.qcfg,
        &[last_pos + 1],
        &[0, t],
        &[io.bt.as_slice()],
        io.gmax,
    )?;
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
    let e = st.q4.embed().forward(&ids_t, &ctx);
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
    if !want_token {
        // 只要 KV：单根 = res_hc（顺带把整条前向跑完）
        let roots: [&TensorOps; 1] = [&out.h];
        let ts_ev = std::time::Instant::now();
        let blks =
            owl_models::interpreters::eval_ops_multi_scoped_env(&roots, face, st.env, st.tp).await?;
        crate::exec::mrec("spec.qwen4mtp.eval.kvonly", ts_ev.elapsed());
        return Ok((Vec::new(), blks[0].clone()));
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
    let (logits, n_rows) = match sub {
        Some(s) => {
            use owl_models::layers::moe::expert_gemm::{expert_gguf_gemm, gguf_quant_act_f16};
            let xq = gguf_quant_act_f16(&last_y, 1, s.k);
            let y = expert_gguf_gemm(
                &s.bank,
                s.ty,
                &s.off,
                None,
                &xq,
                1,
                s.rows,
                s.k,
                s.k,
                1,
                0,
                s.rows,
            );
            (y, s.rows)
        }
        None => (st.q4.embed().lm_head_matmul(&last_y, &st.env.gguf), io.vocab),
    };
    let tok_op = owl_models::ops::argmax_f32idx(&logits, n_rows, 0);
    // 两出口一次求值：本步草稿 + res_hc（下一步的接力）
    let roots: [&TensorOps; 2] = [&tok_op, &out.h];
    let ts_ev = std::time::Instant::now();
    let blks =
        owl_models::interpreters::eval_ops_multi_scoped_env(&roots, face, st.env, st.tp).await?;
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
        Some(s) => *s
            .row_to_id
            .get(idx as usize)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "Qwen4 MTP: 子集下标 {idx} 越界（子集 {} 行；argmax 槽宽错？）",
                    s.row_to_id.len()
                ),
            })?,
        None => idx,
    };
    Ok((vec![tok], blks[1].clone()))
}

// ===========================================================================
// 消费点①：轮末 / 首轮（`Engine`：verify 图输出槽 + 无投机轮的账）
// ===========================================================================

impl<D: DeviceClient> crate::running::Engine<D> {
    /// **首轮草稿**（turn 内还没有 verify 产物）：吃 prefill 末 chunk 的
    /// `mtp_h` **末行**（= `h@(pos-1)`），配对 anchor（= `x@pos`）@ 位置 `pos`
    /// ⇒ 写 1 行草稿 KV 并出第一枚草稿（llama.cpp 的 `pending_h` catch-up）。
    pub(crate) async fn qwen4_mtp_propose_first(
        &mut self,
        d: Arc<Qwen4MtpDrafter>,
        anchor: u32,
        pos: usize,
    ) -> Result<Vec<u32>> {
        let seed = self.ingress.tspec()?.spec_seed_hidden.take();
        let Some(seed) = seed else {
            // 没有 prefill 末 chunk 的 h（例如整段被前缀缓存命中）⇒ 显式降级
            crate::exec::mcnt("spec.qwen4mtp.first.noseed", 1);
            owl_shared::log_warn!(
                "spec-round",
                "Qwen4 MTP 首轮：缺 prefill `mtp_h` 种子 ⇒ 本轮草稿退化 = anchor 重复"
            );
            return Ok(vec![anchor]);
        };
        let out = self.qwen4_mtp_first_step(&d, &seed, anchor, pos).await;
        // 种子块是 prefill 的根（归我们还）
        let face = self.device.dev.graphs.session.face_mut();
        face.free(&[seed.id]).await?;
        out
    }

    async fn qwen4_mtp_first_step(
        &mut self,
        d: &Qwen4MtpDrafter,
        seed: &Bytes,
        anchor: u32,
        pos: usize,
    ) -> Result<Vec<u32>> {
        let (q4, mtp) = d.parts()?;
        if self.device.peer.is_some() {
            return Err(ModelError::Msg(
                "Qwen4 MTP: 只接单卡（TP 档的草稿分片未施工）".into(),
            ));
        }
        let mut io = qwen4_draft_io(&self.device.dev.pool, d)?
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮: 草稿池缺席".into(),
            })?;
        io.bt = self.mtp_chain_bt(pos + 1)?;
        // 种子的末行 = h@(pos-1)
        let rows = seed.len / io.cols.max(1);
        if rows == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮: 种子块为空".into(),
            });
        }
        let h = TensorOps::of_block(seed.id, io.dtype, vec![rows, io.cols])
            .slice_view((rows - 1) * io.cols, vec![1, io.cols]);
        let env = self.device.dev.spec_rt.draft_env();
        let rope = self.device.dev.boot.rope.clone();
        let tp = self.device.dev.boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
            env,
            rope: &rope,
            tp: tp.as_ref(),
        };
        let rows_cols = io.cols;
        let depth = self.device.dev.spec_rt.depth();
        let mut res: Option<Bytes> = None;
        let graph_ok = self.device.dev.graphs.qwen4_mtp_step_mut(1).is_some();
        let mut drafts = if graph_ok {
            // 图档：种子整块 D2D 拷进 `h` 槽（源偏移 = 末行）
            let (tok, r) = self
                .qwen4_mtp_graph_step(&io, seed, (rows - 1) * rows_cols * 2, &[anchor], pos)
                .await?;
            res = Some(r);
            tok
        } else {
            let (tok, r) = self.qwen4_mtp_steps(&st, &io, &h, &[anchor], pos).await?;
            res = Some(r);
            tok
        };
        // 链步（depth>1）：位置 pos+1, pos+2, …；压缩组门同轮末路
        for j in 1..depth {
            let chain_pos = pos + j;
            if (chain_pos + 1) % io.qcfg.compress == 0 {
                crate::exec::mcnt("spec.qwen4mtp.chain.skip", 1);
                break;
            }
            let tk = *drafts.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮链步: 缺上一步草稿".into(),
            })?;
            let prev = res.take().ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 首轮链步: 缺 h 接力块".into(),
            })?;
            let prev_rows = prev.len / io.cols.max(1);
            let (tok, next) = if graph_ok {
                let (t, r) = self
                    .qwen4_mtp_graph_step(
                        &io,
                        &prev,
                        (prev_rows - 1) * io.cols * 2,
                        &[tk],
                        chain_pos,
                    )
                    .await?;
                (t, r)
            } else {
                let hv = TensorOps::of_block(prev.id, io.dtype, vec![prev_rows, io.cols])
                    .slice_view((prev_rows - 1) * io.cols, vec![1, io.cols]);
                let (t, r) = self.qwen4_mtp_steps(&st, &io, &hv, &[tk], chain_pos).await?;
                if graph_ok {
                    unreachable!()
                }
                // eager 的接力根块要还（图档的 res_hc 是图槽）
                let face = self.device.dev.graphs.session.face_mut();
                face.free(&[prev.id]).await?;
                (t, r)
            };
            res = Some(next);
            drafts.extend(tok);
        }
        // 图档的 res_hc 是图输出槽（不 free）；eager 的接力根块要还
        if let Some(r) = res {
            if !graph_ok {
                let face = self.device.dev.graphs.session.face_mut();
                face.free(&[r.id]).await?;
            }
        }
        pad_drafts(&mut drafts, depth);
        crate::exec::mcnt("spec.qwen4mtp.first.real", 1);
        Ok(drafts)
    }

    /// **轮末草稿**：extend 步（T = m+1）+（depth>1 的链步）。
    ///
    /// 输入 `toks` = `[d1..dm, bonus]`（本轮接受块 + bonus，长度 = m+1），
    /// 种子 `h` 取 verify 图输出槽 `mtp_h` 的**行 0..m**（= 已接受前缀的位置）。
    ///
    /// **`short` = A3 短族**（2026-12-14，抄 Strata `skip_draft_for_lookup`）：
    /// 只跑 extend（把本轮 m+1 行写进草稿 KV 链）+ 1 次子集头，**不跑链步**。
    /// 严格给「下一轮大概率被后缀接管」的轮用：那批草稿由 suffix 整块铺满，
    /// 链步（每步一次完整的草稿层前向）纯属白算。预测判据 =
    /// `exec::lookup::LookupProposal::takeover_expected`（与接管口径同源）；
    /// 预测错 ⇒ 只有 1 个真草稿 + 重复补齐（只丢一轮 AL，不影响正确性）。
    /// 返回的向量长度恒为 `depth`（缺位用末位真草稿补齐；短族时后几位是
    /// 重复值，由调用方按 suffix 提案重铺）。
    pub(crate) async fn qwen4_mtp_propose_round(
        &mut self,
        d: Arc<Qwen4MtpDrafter>,
        m: usize,
        toks: &[u32],
        pos: usize,
        depth: usize,
        short: bool,
    ) -> Result<Vec<u32>> {
        if depth == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP: depth = 0".into(),
            });
        }
        // depth=2 起有链步。**链步的 rollback 用"不跨压缩组"避掉**（见下方门）：
        // 链步只写 1 行到"未来位置"，那一行的 KV 会被下一轮 extend 的首行覆写；
        // 唯一不可逆的副作用是**压缩组**（`prepare_compress` 完成组即写死）——
        // 链行恰好是某组末位时这一组会拿脏数据 ⇒ 这种轮**跳过链步**（少一枚草稿，
        // 但每轮的 KV/压缩面逐位干净，不需要快照回滚）。
        if depth > crate::state::QWEN4_MTP_MAX_DEPTH {
            return Err(ModelError::Msg(format!(
                "Qwen4 MTP: depth={depth} 超过上限 {}（一条压缩组 = 4 步链；                 深度空间见 `state::QWEN4_MTP_MAX_DEPTH`）",
                crate::state::QWEN4_MTP_MAX_DEPTH
            )));
        }
        if toks.len() != m + 1 {
            return Err(ModelError::EngineInvariant {
                what: format!("Qwen4 MTP: toks {} ≠ m+1 {}", toks.len(), m + 1),
            });
        }
        let (q4, mtp) = d.parts()?;
        if self.device.peer.is_some() {
            return Err(ModelError::Msg(
                "Qwen4 MTP: 只接单卡（TP 档的草稿分片未施工）".into(),
            ));
        }
        let ts_io = std::time::Instant::now();
        let mut io = qwen4_draft_io(&self.device.dev.pool, &d)?
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP: 草稿池缺席（spec.draft 不是 mtp？）".into(),
            })?;
        // 种子 h：verify 图输出槽（图态才有；eager 降级档 = 明确拒绝，不猜）
        let hb = self
            .device
            .dev
            .graphs
            .verify_slot(depth, 0)
            .and_then(|g| g.output_block("mtp_h"))
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!(
                    "Qwen4 MTP: verify 图(depth={depth}) 没有 mtp_h 输出槽\
                     （图未捕获 / 非 Qwen4 MTP 档？）"
                ),
            })?;
        // 位置账：extend 行 = (pos+1)..=(pos+m+1)；链步从 pos+m+2 起
        let base = pos + 1;
        let fp = base + m;
        let last_pos = fp + depth.saturating_sub(1);
        io.bt = self.mtp_chain_bt(last_pos + 1)?;
        crate::exec::mrec("spec.qwen4mtp.io", ts_io.elapsed());
        let h_view = TensorOps::of_block(hb.id, io.dtype, vec![m + 1, io.cols]);
        let env = self.device.dev.spec_rt.draft_env();
        let rope = self.device.dev.boot.rope.clone();
        let tp = self.device.dev.boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
            env,
            rope: &rope,
            tp: tp.as_ref(),
        };
        // ① extend：m+1 行（**图档优先**；depth=1 ⇒ res_hc 不需要）
        let graph_ok = self.device.dev.graphs.qwen4_mtp_step_mut(m + 1).is_some();
        // ⚠️ 图档的 `res_hc` 是**图输出槽**（持久块）：链步直接拿它的末行做 h
        // （D2D），不做任何 host 往返；eager 路则用刚 eval 出来的根块（要 free）。
        let mut graph_res: Option<Bytes> = None;
        let (mut drafts, mut carry) = if graph_ok {
            let (tok, res) = self.qwen4_mtp_graph_step(&io, &hb, 0, toks, base).await?;
            graph_res = Some(res);
            (tok, None)
        } else {
            let (d, c) = self.qwen4_mtp_steps(&st, &io, &h_view, toks, base).await?;
            (d, Some(c))
        };
        // ② 链步：各 1 行，吃上一步 res_hc 的末行。
        // `short`（A3）⇒ 链步归零：下一轮草稿由 suffix 整块接（见函数注）。
        let chain_steps = if short { 0 } else { depth.saturating_sub(1) };
        for step in 1..=chain_steps {
            // eager 路的接力根块（图档路 = `graph_res`，是图槽）
            let h = match (carry.as_ref(), graph_res.as_ref()) {
                (Some(c), _) => {
                    let rows = c.len / io.cols.max(1);
                    TensorOps::of_block(c.id, io.dtype, vec![rows, io.cols])
                        .slice_view((rows - 1) * io.cols, vec![1, io.cols])
                }
                (None, Some(g)) => {
                    let rows = g.len / io.cols.max(1);
                    TensorOps::of_block(g.id, io.dtype, vec![rows, io.cols])
                        .slice_view((rows - 1) * io.cols, vec![1, io.cols])
                }
                (None, None) => {
                    return Err(ModelError::EngineInvariant {
                        what: "Qwen4 MTP: 链步缺 h 接力块".into(),
                    })
                }
            };
            let tk = *drafts.last().ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP: 链步缺上一步草稿".into(),
            })?;
            let chain_pos = fp + step;
            // **压缩组门**（W6 的替代）：链行若是某 group 的末位，
            // `prepare_compress` 会把这一组写死（含链行的脏 K）⇒ 跳过链步。
            if (chain_pos + 1) % io.qcfg.compress == 0 {
                crate::exec::mcnt("spec.qwen4mtp.chain.skip", 1);
                break;
            }
            let Some(gres) = graph_res.as_ref() else {
                // 图档缺席（eager 路）：照旧吃 eval 出来的根块
                let (tok, next) = self.qwen4_mtp_steps(&st, &io, &h, &[tk], chain_pos).await?;
                if let Some(old) = carry.take() {
                    let face = self.device.dev.graphs.session.face_mut();
                    face.free(&[old.id]).await?;
                }
                carry = Some(next);
                drafts.extend(tok);
                continue;
            };
            if self.device.dev.graphs.qwen4_mtp_step_mut(1).is_none() {
                return Err(ModelError::EngineInvariant {
                    what: "Qwen4 MTP: 链步需要 t=1 图（缺）".into(),
                });
            }
            // 上一步 res_hc 的**末行**（D2D 进 t=1 图的 h 槽）
            let prev_rows = gres.len / io.cols.max(1);
            let off = (prev_rows - 1) * io.cols * 2;
            let prev = gres.clone();
            let (tok, next) = self
                .qwen4_mtp_graph_step(&io, &prev, off, &[tk], chain_pos)
                .await?;
            graph_res = Some(next);
            drafts.extend(tok);
        }
        // eager 路的接力根块没人消费（图档的 `res_hc` 是图槽，不 free）
        if let Some(old) = carry {
            let face = self.device.dev.graphs.session.face_mut();
            face.free(&[old.id]).await?;
        }
        let _ = graph_res;
        pad_drafts(&mut drafts, depth);
        crate::exec::mcnt("spec.qwen4mtp.rounds", 1);
        Ok(drafts)
    }

    /// **草稿步的图档**（`t ≤ 2`；W20 §38.10）：填小表 → 一次回放 → 读 `tok`。
    ///
    /// `h_src` + `h_off_bytes` = 种子的**原始块与字节偏移**（图槽是 f16 定宽，
    /// 用 D2D 拷贝而不是 H2D：种子本来就在显存里）。
    ///
    /// 与 eager 路**逐位同源**（同一套算子声明），差别只有"主机价摊平"。
    async fn qwen4_mtp_graph_step(
        &mut self,
        io: &Qwen4DraftIo,
        h_src: &Bytes,
        h_off_bytes: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<(Vec<u32>, Bytes)> {
        self.qwen4_mtp_graph_launch(io, h_src, h_off_bytes, ids, base)
            .await?;
        self.qwen4_mtp_graph_read().await
    }

    /// **只发射不收割**（与 fold 的 host 段重叠；Qwen35 的 ⑦-a 同款）。
    ///
    /// 收摊由 [`Self::qwen4_mtp_graph_read`] 做（读 `tok` 槽 = 一次 D2H 同步）。
    ///
    /// ⚠️ **不要**把收割挪到 fold 之后：同一条 COMPUTE 流上 D2H 排在 fold 的
    /// 发射之后 ⇒ 等的是 fold 的 GPU 时长（实测 read 1.05 → 1.21 ms，反而更贵）。
    /// 真要藏这段得用 side stream + event（`DeviceClient` 没有该接口）。
    async fn qwen4_mtp_graph_launch(
        &mut self,
        io: &Qwen4DraftIo,
        h_src: &Bytes,
        h_off_bytes: usize,
        ids: &[u32],
        base: usize,
    ) -> Result<()> {
        let t = ids.len();
        let page = io.page;
        let last_pos = base + t - 1;
        let nb = self.device.pool_nb();
        if io.bt.len() > nb {
            return Err(ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 图步: 页链 {} 页 > 池宽 {nb}", io.bt.len()),
            });
        }
        // 页表按**池宽**补齐（图槽定宽；`build_metadata` 只读有效页）
        let mut flat = vec![0u32; nb];
        flat[..io.bt.len()].copy_from_slice(&io.bt);
        let meta = crate::exec::qsa::qsa_step_host(
            io.qcfg,
            &[last_pos + 1],
            &[0, t],
            &[flat.as_slice()],
            io.gmax,
            Some(t),
        )?;
        let u32f = |v: &[u32]| v.iter().map(|&x| f32::from_bits(x)).collect::<Vec<f32>>();
        let tok_x: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
        let pos_x: Vec<f32> = (0..t).map(|i| (base + i) as f32).collect();
        let slot_at = |p: usize| (flat[p / page] * page as u32 + (p % page) as u32) as f32;
        let slots_x: Vec<f32> = (0..t).map(|i| slot_at(base + i)).collect();
        let lens_x: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
        let bt_f32: Vec<f32> = flat.iter().map(|&b| b as f32).collect();
        let fills: Vec<(&str, Vec<f32>)> = vec![
            ("tok_ext", tok_x),
            ("pos_ext", pos_x),
            ("slots_ext", slots_x),
            ("lens_ext", lens_x),
            ("qsa_t2r", u32f(&meta.t2r)),
            ("qsa_lpos", u32f(&meta.lpos)),
            ("qsa_vis", u32f(&meta.vis)),
            ("qsa_wseq", u32f(&meta.wseq)),
            ("qsa_wgroup", u32f(&meta.wgroup)),
            ("qsa_wslot", u32f(&meta.wslot)),
            ("qsa_wpos", meta.wpos.clone()),
            ("qsa_base", u32f(&meta.base)),
            ("qsa_qstart", u32f(&meta.qstart)),
            ("qsa_bt_u32", u32f(&meta.bt)),
            ("qsa_bt_f32", bt_f32),
        ];
        let refs: Vec<(&str, &[f32])> =
            fills.iter().map(|(n, v)| (*n, v.as_slice())).collect();
        let cols = io.cols;
        let nbytes = t * cols * 2;
        let g = self
            .device
            .dev
            .graphs
            .qwen4_mtp_step_mut(t)
            .ok_or_else(|| ModelError::EngineInvariant {
                what: format!("Qwen4 MTP 图步: t={t} 图缺席（应当在调用前判过）"),
            })?;
        let dst = g
            .input_block("h")
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP 图步: 槽 h 缺席".into(),
            })?;
        g.face_mut()
            .copy_block_at(h_src, h_off_bytes, &dst, 0, nbytes)
            .await
            .map_err(|e| {
                ModelError::EngineInvariant {
                    what: format!("Qwen4 MTP 图步: 种子拷贝失败（src 块 {} B, off {h_off_bytes}, 要 {nbytes} B）: {e}", h_src.len * 2),
                }
            })?;
        let ts_ev = std::time::Instant::now();
        g.step(&refs).await?;
        crate::exec::mrec("spec.qwen4mtp.eval", ts_ev.elapsed());
        // 记下"有待收割的草稿步"（消费点 = `qwen4_mtp_graph_read`）
        self.device.dev.spec_rt.qwen4_mtp_pending = t;
        Ok(())
    }

    /// **收割**：读图输出 `tok`（一次 D2H；`None` = 没有待收割的步）。
    async fn qwen4_mtp_graph_read(&mut self) -> Result<(Vec<u32>, Bytes)> {
        let t = self.device.dev.spec_rt.qwen4_mtp_pending;
        if t == 0 {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP: 无待收割的草稿步（发射面漏跑？）".into(),
            });
        }
        let ts_rd = std::time::Instant::now();
        let sub = self.device.dev.graphs.qwen4_head_subset.clone();
        let (out, res) = {
            let g = self
                .device
                .dev
                .graphs
                .qwen4_mtp_step_mut(t)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!("Qwen4 MTP: t={t} 图缺席（收割面）"),
                })?;
            // ⚠️ `res_hc` 是**图输出槽**（持久块，跨回放有效）⇒ 调用方只读不 free。
            let res = g
                .output_block("res_hc")
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: "Qwen4 MTP 图步: res_hc 槽缺席".into(),
                })?;
            (g.read_output_f32("tok").await?, res)
        };
        crate::exec::mrec("spec.qwen4mtp.read", ts_rd.elapsed());
        self.device.dev.spec_rt.qwen4_mtp_pending = 0;
        if out.is_empty() {
            return Err(ModelError::EngineInvariant {
                what: "Qwen4 MTP 图步: tok 槽为空".into(),
            });
        }
        let idx = out[0] as u32;
        // 图输出的是**子集下标** ⇒ host 映回 token id
        let tok = match sub.as_ref() {
            Some(s) => *s
                .row_to_id
                .get(idx as usize)
                .ok_or_else(|| ModelError::EngineInvariant {
                    what: format!(
                        "Qwen4 MTP 图步: 子集下标 {idx} 越界（{} 行）",
                        s.row_to_id.len()
                    ),
                })?,
            None => idx,
        };
        Ok((vec![tok], res))
    }

    /// 转调公共体（Engine 侧的 face 在 `graphs.session`）。
    async fn qwen4_mtp_steps(
        &mut self,
        st: &DraftStep<'_>,
        io: &Qwen4DraftIo,
        h: &TensorOps,
        ids: &[u32],
        base: usize,
    ) -> Result<(Vec<u32>, Bytes)> {
        let sub = self.device.dev.graphs.qwen4_head_subset.as_ref();
        draft_steps(
            self.device.dev.graphs.session.face_mut(),
            st,
            io,
            sub,
            h,
            ids,
            base,
            true,
        )
        .await
    }
}

// ===========================================================================
// 消费点②：prefill 的草稿 KV 物化（`RankDev`：chunk 循环住在那里）
// ===========================================================================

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
        let (q4, mtp) = d.parts()?;
        let mut io = qwen4_draft_io(&self.pool, d)?
            .ok_or_else(|| ModelError::EngineInvariant {
                what: "Qwen4 MTP extend: 草稿池缺席".into(),
            })?;
        // 页链：覆盖到 base+rows-1（含）⇒ token 数 = base+rows
        io.bt = crate::exec::draft::mtp_table_for_session(
            bank,
            self.spec_rt.mtp_ring(),
            io.page,
            sid,
            base + rows,
        )?;
        let t = rows - 1;
        let h_view = TensorOps::of_block(h.id, io.dtype, vec![t, io.cols]);
        let env = self.spec_rt.draft_env();
        let rope = self.boot.rope.clone();
        let tp = self.boot.tp.clone();
        let st = DraftStep {
            q4,
            mtp,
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
        // 判据 = **本会话的草稿链是新建的**（`mtp_block_table` 为空）：此时草稿
        // 与上一任会话没有任何关系，carry 必须从 0 起步；显式会话的第二轮起
        // 保留链（carry 是上一轮的尾，本来就该继承）。
        let fresh_chain = bank
            .session(sid)
            .map(|s| s.mtp_block_table.is_empty())
            .unwrap_or(true);
        if fresh_chain {
            // `compressed`（[nb, states, 1, idx_dim] 的压缩组键）同样是池内常驻、
            // 逐页复用：本会话只写自己覆盖到的组，未覆盖的组是上一任会话的键 ⇒
            // indexer 的选择会受污染。新链起点整片清零（256 KB 量级，一次 memset）。
            for t in [&io.qsa.carry_len, &io.qsa.carry, &io.qsa.compressed] {
                crate::exec::zero_pool_block(
                    self.graphs.session.face_mut(),
                    t,
                    "qwen4-mtp/carry",
                )
                .await?;
            }
            crate::exec::mcnt("prefill.mtp.extend.fresh", 1);
        }
        let (_tok_hole, res_hole) = draft_steps(
            self.graphs.session.face_mut(),
            &st,
            &io,
            None,
            &zero_h,
            &ids[0..1],
            base,
            false,
        )
        .await?;
        self.graphs.session.face_mut().free(&[res_hole.id]).await?;
        crate::exec::mcnt("prefill.mtp.extend.hole", 1);
        // ── ② 本 chunk 的 `(h_p, x_{p+1}) @ p+1` ────────────────────────────
        let (_tok, res) = draft_steps(
            self.graphs.session.face_mut(),
            &st,
            &io,
            None,
            &h_view,
            &ids[1..rows],
            base + 1,
            false,
        )
        .await?;
        // 这一发的 res_hc 没人消费（extend 只要 KV 落盘）
        let face = self.graphs.session.face_mut();
        face.free(&[res.id]).await?;
        crate::exec::mcnt("prefill.mtp.extend.rows", t as u64);
        Ok(())
    }
}
