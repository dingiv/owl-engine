//! **族③：Qwen4 内建 MTP 的引擎侧草稿面**（`blk.40.nextn.*`；2026-12-13 W20）。
//!
//! 从 `exec/qwen4_mtp.rs` **整族搬入**（M1，2026-12-14 分道）。本目录只放这一族：
//!
//! ```text
//! mod.rs      ← 草稿头句柄 + 子集头 + `Drafter` 实现（本文件）
//! forward.rs  ← 一步草稿的公共体 + prefill 期的草稿 KV 物化
//! propose.rs  ← 首轮 / 轮末两个消费点（走 `Drafter::propose`）
//! graph.rs    ← 草稿步的图档（填小表 → 回放 → 读 tok）
//! ```
//!
//! 与 27B 的 [`owl_models::layers::qwen35::mtp::MtpPredictor`] **结构不同**：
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
//! 三个消费者共用一步草稿的公共体（`forward::draft_steps`；引擎侧的薄壳
//! `Engine::qwen4_mtp_steps` 在 `graph.rs`；消费点在 `propose.rs` 与 `forward.rs`）：
//!
//! | 消费者 | 行区间 | 用途 |
//! |---|---|---|
//! | **prefill extend**（`qwen4_mtp_extend_chunk`） | chunk 的 `base+1 ..= base+t-1` | 把提示词灌进草稿 KV |
//! | **首轮**（`qwen4_mtp_propose_first`） | prompt 末位 `pos`（1 行） | 第一枚草稿（吃 prefill 末 chunk 的 `h@pos-1`） |
//! | **轮末**（`qwen4_mtp_propose_round`） | `pos+1 ..= pos+m+1`（m+1 行）+ 链步 | 下一轮草稿块 |
//!
//! 两条与别的草稿族不同的硬约束（**别抄错**）：
//! * 草稿 `h` 的种子**不是** target 的 `hid`（那是 final mixer 之后），是 `mtp_h`
//!   （`[T, hc*H]`，final mixer **之前**，逐 stream）；
//! * 位置口径差一位 = 草稿全废（RoPE 相位 + 可见集都跟着错）。
//!
//! # 回滚
//!
//! `depth=1` 时每轮写的行**全是要被保留的**（下一轮从新的 F 起写，旧行不被读）⇒
//! 不需要 rollback。`depth>1` 的链步会把 KV 写到"未来位置"，部分接受后**理论上**
//! 应回退，而 W6 未做 —— 现役做法是**照写 + 只污染草稿层**：链行落在压缩组末位时
//! 记 `spec.qwen4mtp.chain.dirty`（`QWEN4_MTP_CHAIN_SKIP = false` 档，见下方常量注），
//! 目标输出恒由全表 target 验证 ⇒ 最坏后果是草稿变差，不是错答案。
//! （旧注写「目前**响亮拒**」—— 那是 M1 前的形态，已与实现不符。）

use std::sync::Arc;

use owl_iface::contract::{DeviceClient, ModelError};
use owl_models::layers::qwen4::Qwen4Model;
use owl_models::layers::qwen4::mtp::Qwen4Mtp;
use owl_models::model::CausalModel;
use owl_models::TensorOps;

use crate::draft::{AcceptOut, DraftOut, DraftPhase, DraftPlan, Drafter, RoundSpec};
use crate::running::Engine;
use crate::spec_runtime::SpecMode;
use crate::Result;

mod forward;
mod graph;
mod propose;

/// **补齐草稿块到 `depth` 枚**（链步被压缩组门/短族跳过时）。
///
/// 为什么必须补齐：verify 图的块是**定形**的（depth+1 行）。
/// 为什么补**末位真草稿**（不是 `u32::MAX`）：verify 图会把块里**每一行**都真的送进
/// embedding 前向 —— 用 `u32::MAX` 当哨兵会在下一轮 `embed(4294967295)` 越界读，
/// 首请求级 `CUDA_ERROR_ILLEGAL_ADDRESS`（2026-12-14 定谳：只在「m<depth 且链步被
/// 压缩组门跳过」的下一轮触发）。重复末位草稿是安全的：那一行的 target argmax 仍是
/// **target 自己的预测**，被接受也只是多提交一个正确 token（同 `dumb` 档），不产出错误文本。
fn pad_drafts(drafts: &mut Vec<u32>, depth: usize) -> Result<()> {
    // **空表 = 错误**（2026-12-14 评审）：本函数只负责「补齐」，连一枚真草稿都没出
    // 说明上游链步/首步逻辑错了 —— 旧实现静默补 `token 0`（合法 id，不炸但也不可
    // 观测）。这里响亮拒，让「上游坏了」与「上游没草稿」不再混为一谈。
    let fill = drafts
        .last()
        .copied()
        .ok_or_else(|| ModelError::EngineInvariant {
            what: format!("Qwen4 MTP: 链步零草稿（要补到 depth={depth}）"),
        })?;
    while drafts.len() < depth {
        drafts.push(fill);
    }
    Ok(())
}

/// **A3 短族**（`true` = 允许"预测到下一轮会被后缀接管"时把链步归零）。
/// 判据与接管口径同源（`LookupProposal::takeover_expected`）；预测错只丢一轮 AL。
const PROPOSE_SHORT: bool = true;

/// **链步的压缩组门**（W6 前的替代）是否生效。
///
/// `true` = 老语义：链行落在压缩组末位就**跳过该步**（怕 `prepare_compress` 把
/// 草稿 token 的 K 当已提交 K 写死进压缩组）。
/// `false` = **现役**（2026-12-14 定谳）：照写，接受这一组的 K 可能被污染。
///
/// 判据（4080/GGUF，std 五点三轮，greedy、nonce 固定、lookup=on、d3）：
/// | 门 | AL | round | propose | per-token | decode |
/// |---|---|---|---|---|---|
/// | on  | 1.48 | 13.72 | 2.95 | 5.54 | 180 |
/// | off | **1.75~1.89** | 14.05 | 3.27 | **4.85~5.13** | **195~206** |
/// （d2 无 lookup 时：1.23→1.47、173.9→190.6；见总账 §10.6。）
///
/// 代价只落在**草稿层**：压缩组的路由键可能带一格草稿 K（脏组计数器
/// `spec.qwen4mtp.chain.dirty`）。目标输出恒由全表 target 验证 ⇒ 正确性不变；
/// 最坏后果 = 草稿变差（decode 回落到裸解码附近），不是错答案。
/// **正解仍是 W6**（carry 3→4 + 选表尾槽 +1，让"组封口只看已提交行"）——
/// 它能把这份收益拿掉污染；在那之前，本开关 + `chain.dirty` 计数是显式的取舍。
pub(crate) const QWEN4_MTP_CHAIN_SKIP: bool = false;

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
    /// `[rows]` F32 = `row_to_id` 的**设备副本**（图内 `id = map[idx]` 的唯一数据面）
    pub map: Option<owl_iface::contract::Bytes>,
    pub k: usize,
}

impl DraftHeadSubset {
    /// 子集行数上限的**健康门**：太少（< 4096）说明脚本判据把词表切废了。
    pub(crate) const MIN_ROWS: usize = 4096;
}

/// **int8 行量化头的挑选行子集**（2026-12-14；`[spec] mtp_draft_vocab` 的 AWQ 对位件）。
///
/// 与 [`DraftHeadSubset`]（GGUF 块槽）**同一个思想**、不同存储：
/// int8 头是 `q` [vocab, k] I8（行主，行 = k 字节）+ `s` [vocab] F32 per-row，
/// 于是子集 bank = 逐 run D2D 拷 `q` 的行 + `s` 的行（boot 一次，~0.3 s）。
/// 打分走 **同一个发射面** `Embedding::lm_head_i8_bank`（前缀子集也走它）。
#[derive(Clone)]
pub(crate) struct DraftHeadI8Subset {
    /// `[rows, k]` I8（行主；行 i 的语义 = token `row_to_id[i]`）
    pub q: TensorOps,
    /// `[rows]` F32 per-row 对称尺度
    pub s: TensorOps,
    pub rows: usize,
    /// bank 行号 → token id
    pub row_to_id: Vec<u32>,
    /// `[rows]` F32 = `row_to_id` 的**设备副本**（图内 `id = map[idx]` 的唯一数据面）
    pub map: Option<owl_iface::contract::Bytes>,
    pub k: usize,
}

/// **草稿步打分头的受控形态**（唯一载体；`None` = 全表/前缀见 `mtp_head_rows`）。
///
/// 为什么收成枚举而不是两个 `Option`：调用方只该问"子集在不在、下标怎么映回 id"，
/// 不该知道头是 GGUF 块槽还是 int8 行 —— 两个 `Option` 会立刻长出四条分支和
/// "两个都在场时谁赢"的隐式规范。
#[derive(Clone)]
pub(crate) enum DraftHeadPick {
    /// GGUF 块槽头：`expert_gguf_gemm` 打分（块字节原样）
    Gguf(DraftHeadSubset),
    /// int8 行量化头：紧凑 q/s bank + `GemvI8w`（同一发射面）
    I8(DraftHeadI8Subset),
}

impl DraftHeadPick {
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Gguf(s) => s.rows,
            Self::I8(s) => s.rows,
        }
    }

    /// bank 行号 → token id（host 映射；设备侧 `map_ids` 是后续刀）
    pub(crate) fn row_to_id(&self) -> &[u32] {
        match self {
            Self::Gguf(s) => &s.row_to_id,
            Self::I8(s) => &s.row_to_id,
        }
    }

    /// **子集下标 → token id 的设备映射表**（`[rows]` F32 块；`None` = 未建/全表头）。
    ///
    /// 消费面 = 图档闭包：草稿头 argmax 出来的是子集下标，链步 embedding 要的是
    /// 全词表 id ⇒ 图内 `gather_table_rows(map, idx, 1, 1)` 一步换域，链步从此
    /// 不再需要 host 往返（`spec.qwen4mtp.read` 从"每步一次"降到"每轮一次"）。
    pub(crate) fn map_blk(&self) -> Option<&owl_iface::contract::Bytes> {
        match self {
            Self::Gguf(s) => s.map.as_ref(),
            Self::I8(s) => s.map.as_ref(),
        }
    }

    /// boot 日志用的短名
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Gguf(_) => "gguf-blocks",
            Self::I8(_) => "i8-rows",
        }
    }
}

/// **草稿步的打分头**（唯一真源；2026-12-14）。
///
/// 两条消费路都必须调它 —— 图档（`graph_fleet::plan_qwen4_mtp_step`）与
/// eager 回退（`forward::draft_step`）。为什么要收成一处：头型/行数是
/// **`[spec] mtp_head_rows` 的同一个事实**，两处各写一份必然漂移（历史上
/// 图档走全表、eager 走子集这类"两条路两套规范"是既有的坑类）。
///
/// 三种形态（优先级从上到下；**子集在场 ⇒ 前缀上限不生效**，boot 日志点名）：
/// 1. `pick` 在场（`mtp_draft_vocab != full` 且头型可挑行）⇒ **挑选行**子集，
///    输出是**子集下标**（调用方用 `row_to_id` 映回 token id）；
/// 2. `head_rows > 0`（int8 行量化头 + `[spec] mtp_head_rows`）⇒ **id 序前缀**，
///    输出下标**直接就是 token id**（不需要映射表）；
/// 3. 否则 ⇒ 全表头（0.5 GB/步的那条账）。
///
/// 返回 `(logits, 行数)`；行数 = argmax 的扫描宽度（也是输出槽宽）。
pub(crate) fn draft_head_logits(
    q4: &Qwen4Model,
    pick: Option<&DraftHeadPick>,
    env: &owl_models::env::GgufEnv,
    last_y: &TensorOps,
    head_rows: usize,
    vocab: usize,
) -> (TensorOps, usize) {
    if let Some(DraftHeadPick::Gguf(s)) = pick {
        use owl_models::layers::qwen4::moe::expert_gemm::{expert_gguf_gemm, gguf_quant_act_f16};
        let xq = gguf_quant_act_f16(last_y, 1, s.k);
        let y = expert_gguf_gemm(
            &s.bank, s.ty, &s.off, None, &xq, 1, s.rows, s.k, s.k, 1, 0, s.rows,
        );
        return (y, s.rows);
    }
    if let Some(DraftHeadPick::I8(s)) = pick {
        let y = q4
            .embed()
            .lm_head_i8_bank(&s.q, &s.s, s.rows, last_y);
        return (y, s.rows);
    }
    if head_rows > 0 {
        // 前缀子集：下标 = 真 id（行序 = id 序；boot 门已保证 0 < N < vocab）
        return (q4.embed().lm_head_matmul_cap(last_y, env, head_rows), head_rows);
    }
    (q4.embed().lm_head_matmul(last_y, env), vocab)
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
    owl_shared::log_info!(
        "draft-vocab",
        "词表 {vocab} → {} 行（档 {}；ascii≤64k {ascii} / cjk {cjk}）",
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

// ===========================================================================
// 唯一契约（M1）：Qwen4-MTP 走 `Drafter::plan / propose / on_accept`
// ===========================================================================

impl Drafter for Qwen4MtpDrafter {
    fn family(&self) -> SpecMode {
        SpecMode::Mtp
    }

    /// **计划 = 纯换算**（M1 与搬家前逐位同义）：
    /// * 首轮：草稿步 1 行（`h@(pos-1)` 配对 anchor），没有 verify 块；
    /// * 轮末：草稿步 = 本轮块宽 `m+1`，草稿 `depth` 枚。
    ///
    /// `depth` 原样带过去（**不在这里截断**）：首轮 `propose_first` 仍从
    /// `spec_rt.depth()` 取链步长度（搬家前的行为），M4 收口时才让它吃 `plan`。
    fn plan(&self, spec: &RoundSpec<'_>) -> Result<DraftPlan> {
        if spec.block.is_empty() {
            return Ok(DraftPlan {
                phase: DraftPhase::First,
                depth: spec.depth,
                rows: 1,
                anchor: spec.token,
                pos: spec.pos,
                block: Vec::new(),
            });
        }
        Ok(DraftPlan {
            phase: DraftPhase::Round,
            depth: spec.depth,
            rows: spec.block.len(),
            anchor: spec.token,
            pos: spec.pos,
            block: spec.block.to_vec(),
        })
    }

    async fn propose<D: DeviceClient>(
        &self,
        eng: &mut Engine<D>,
        _spec: &RoundSpec<'_>,
        plan: &DraftPlan,
    ) -> Result<DraftOut> {
        let tokens = match plan.phase {
            DraftPhase::First => {
                eng.qwen4_mtp_propose_first(self, plan.anchor, plan.pos)
                    .await?
            }
            DraftPhase::Round => {
                let m = plan.block_m()?;
                // **A3 短族**（2026-12-14 自 main 移植）：后缀对"本轮提交后的尾巴"强命中
                // ⇒ 下一轮草稿会被 suffix 整块接管（`acquire_drafts` 的同一谓词）⇒
                // 本轮只跑 extend（写草稿 KV 链 + 1 次子集头），链步归零。
                // 开关 = `spec.lookup_skip_propose`（与 DFlash2 的接管共用旋钮）。
                // 宽窗口轮（`depth > 标称 depth`）的铺面由后缀负责，链步同样归零。
                let widened = plan.depth > eng.device.spec_dev().spec_rt.depth();
                let lookup = eng.lookup_for_tail(&plan.block)?;
                let pred_takeover = PROPOSE_SHORT
                    && !widened
                    && eng.device.spec_dev().spec_rt.lookup_skip_propose
                    && lookup.as_ref().is_some_and(|p| {
                        crate::exec::lookup::LookupProposal::takeover_expected(
                            crate::exec::lookup::LookupCfg::from_runtime(&eng.device.spec_dev().spec_rt),
                            p,
                        )
                    });
                let short = pred_takeover || widened;
                if pred_takeover {
                    crate::exec::mcnt("spec.propose.short_takeover", 1);
                }
                if widened {
                    crate::exec::mcnt("spec.propose.wide_short", 1);
                }
                let mut d = eng
                    .qwen4_mtp_propose_round(self, m, &plan.block, plan.pos, plan.depth, short)
                    .await?;
                if short {
                    // 短族只出了 1 枚真草稿 ⇒ 用**同一份提案**铺满 depth 位；提案意外
                    // 缺席时退化"重复那一个 token"（下一轮 verify 照常拒，绝不留洞）。
                    d = match lookup
                        .as_ref()
                        .filter(|p| p.valid > 0)
                        .map(|p| p.full_drafts(plan.depth))
                    {
                        Some(v) => v,
                        None => {
                            crate::exec::mcnt("spec.propose.short", 1);
                            let t = d.first().copied().unwrap_or(plan.anchor);
                            vec![t; plan.depth]
                        }
                    };
                }
                d
            }
        };
        Ok(DraftOut { tokens })
    }

    /// **接受面没有族内收尾**：链步 KV 在 `propose` 里就物化了（压缩组门负责
    /// "不把链行写进已写死的组"）；`depth≥2` 的部分接受回滚是 W6 的另一刀。
    async fn on_accept<D: DeviceClient>(
        &self,
        _eng: &mut Engine<D>,
        _acc: &AcceptOut,
    ) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **补齐**：短了按末位真草稿补（不是 0 / 不是 u32::MAX）。
    #[test]
    fn pad_drafts_fills_with_last_real_draft() {
        let mut d = vec![7u32, 11];
        pad_drafts(&mut d, 4).expect("补齐");
        assert_eq!(d, vec![7, 11, 11, 11], "补的是末位真草稿");
        // 已经够长 = 恒等（不截断：截断归共享层 `spec.draft.len_fix`）
        let mut long = vec![1u32, 2, 3];
        pad_drafts(&mut long, 2).expect("不补");
        assert_eq!(long, vec![1, 2, 3], "够长不动");
    }

    /// **空表 = 响亮拒**（旧实现静默补 token 0）。
    #[test]
    fn pad_drafts_rejects_empty() {
        let mut empty: Vec<u32> = Vec::new();
        let e = pad_drafts(&mut empty, 3).expect_err("空表必须报错");
        assert!(
            matches!(e, ModelError::EngineInvariant { .. }),
            "应为 EngineInvariant，得 {e:?}"
        );
        assert!(empty.is_empty(), "报错不改入参");
    }
}
