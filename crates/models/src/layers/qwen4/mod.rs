//! Qwen4 专用 DecoderLayer（4-stream HC + GDN/QSA + FeedForward）。
//!
//! **为什么不改现有 `DecoderLayer`**：Qwen4 检查点没有
//! `input_layernorm` / `post_attention_layernorm`；norm 由
//! `attn_hyper_connection.hc_norm` / `mlp_hyper_connection.hc_norm` 承担。
//! 层间状态是 4 份 `[T,H]` stream，而不是单流 `[T,H]`。
//!
//! 本文件先钉住：
//!
//! ```text
//! streams [4 × T,H]
//!   → attn_hc.mix
//!   → mixer（Gdn；Full 是 QSA 未接前的形状占位）
//!   → attn_hc.combine
//!   → mlp_hc.mix
//!   → FeedForward（Dense 对照 / SparseMoe）
//!   → mlp_hc.combine
//! ```
//!
//! QSA 的真正 indexer/sparse attention 由平行任务先做 CPU 参考；本层暂时用
//! `Qwen4Mixer::Full(Attention)` 保持形状可编译，**不声称它是 QSA**。

// ── Qwen4 独有的层（文件名不再带 `qwen4_` 前缀） ──
/// HyperConnection（4 条残差流 + 低秩 mixer；Qwen4 独有）。
pub mod hyper;
/// SparseMoE（256 路由专家 + shared_expert；Qwen3.5-27B 是**稠密**，故 MoE 只住这里）。
pub mod moe;
/// MTP 头（`blk.40.nextn.*` 草稿层）。
pub mod mtp;
/// PLE 注入面（4 条 HC 残差流 ↔ PLE 层）。
pub mod ple;
/// QSA 层（indexer 选择 + 稀疏注意力）+ paged 面与金标。
pub mod qsa;

use crate::contract::{Bytes, DeviceClient, Dtype, ModelError};
use crate::env::EnvProvider;
use crate::formats::qwen4::{LayerKind, Qwen4Cfg, Qwen4Convention};
use crate::layers::attention::Attention;
use crate::layers::embedding::Embedding;
use crate::layers::qwen35::gdn::{GatedDeltaNet, GdnOptions, GdnRec4, recurrence_varlen4};
use crate::layers::qwen4::hyper::HyperConnection;
use crate::layers::qwen4::moe::{paged, FeedForward, MoeFusion, MoeSpec};
use crate::layers::qwen4::ple::PleLayer;
use crate::layers::qwen4::ple::{self as ple_seam, PleRun};
use crate::layers::qwen4::qsa::{Qwen4Qsa, Qwen4QsaIndexerCfg};
use crate::model::CausalModel;
use crate::module::{
    ForwardCtx, KeyConvention, Loadable, LoaderCtx, LoaderOps, Module, QuantPlan, TpCtx,
};
use crate::ops::Op;
use crate::TensorOps;

/// Qwen4 token mixer。
///
/// `Qsa` 是生产 QSA（带 indexer/top-k）；`Full` 只保留给旧测试/对照臂，
/// 不把 `Full` 当成 QSA 的最终语义。
pub enum Qwen4Mixer {
    Gdn(GatedDeltaNet),
    /// 真 QSA（q/k/v/o + qk-norm + sparse attention；selection 外供）。
    Qsa(Qwen4Qsa),
    /// QSA 未接前的形状占位（保留给旧测试/对照臂）。
    Full(Attention),
}

impl Qwen4Mixer {
    pub fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        match self {
            Self::Gdn(g) => g.forward(xs, ctx),
            Self::Qsa(q) => q.forward(xs, ctx),
            Self::Full(a) => a.forward(xs, ctx),
        }
    }

    /// **只要 KV**（MTP catch-up，2026-12-15）：只有 QSA 有这条路。
    ///
    /// 返回该层三件副作用的根（`K0 写 → compress → carry`）；`None` = 本 mixer
    /// 不支持（GDN / Full）⇒ 调用方必须回落整层前向。
    pub fn write_kv_only(&self, xs: &TensorOps, ctx: &ForwardCtx) -> Option<TensorOps> {
        match self {
            Self::Qsa(q) => Some(q.write_kv_only(xs, ctx)),
            _ => None,
        }
    }

    /// 带预计算 selection 的前向；只有 QSA 消费 selection，其它臂忽略。
    pub fn forward_with_selection(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> TensorOps {
        match self {
            Self::Qsa(q) => q.forward_with_selection(xs, ctx, selection, valid),
            _ => self.forward(xs, ctx),
        }
    }

    pub fn is_full(&self) -> bool {
        matches!(self, Self::Full(_) | Self::Qsa(_))
    }

    pub fn is_qsa(&self) -> bool {
        matches!(self, Self::Qsa(_))
    }

    /// `Full` 当前只是 QSA 未接前的形状占位；可执行性门必须看见它。
    pub fn is_placeholder(&self) -> bool {
        matches!(self, Self::Full(_))
    }
}

impl Loadable for Qwen4Mixer {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        match self {
            Self::Gdn(g) => g.layout(ctx),
            Self::Qsa(q) => q.layout(ctx),
            Self::Full(a) => a.layout(ctx),
        }
    }
}

// ── DFlash2 tap 口径 ──────────────────────────────────────────────────────
/// Qwen4 DFlash2 tap：**第 k+1 层 sub-block 输入**（`attn_hc.mix` 的单流输出）。
///
/// 口径来源与实测（2026-12-17，4080/GGUF，见 roadmap.local
/// `2026-12-17-DFlash2-tap口径与语料分档.md`）：
/// * 参考实现 `repos/qwen4_fast`（Qwen4+DFlash2，`avg_accept 4.41`）在
///   `k_df_capture_tap_iq` 里抓的是 layer loop 里的 `d_mixed` —— 即
///   attention/GDN 支路的 HC mix 输出，而非层输出残差流的均值。
/// * 旧口径（第 k 层输出 4 条 stream 均值；曾按 `qwen38-dflash2-capture.patch`
///   的 `mean(dim=-2)` 注释实现）实测全面更差：math AL 3.20 vs **4.15**、
///   ms/tok 4.19 vs **3.23**；prose AL 1.89 vs **2.07**。
/// * 两种口径都**不影响 target**（taps 只喂草稿），差异全在 AL。
const TAP_FROM_ATTN_MIX: bool = true;

/// **旧口径（负结果，保留可复现）**：第 `layer` 层输出 4 条 HC stream 的算术均值。
/// 只在 `TAP_FROM_ATTN_MIX = false` 时使用；实测全面更差（见上）。
fn mean_hc_streams(streams: &[TensorOps], hidden: usize, layer: usize) -> TensorOps {
    if streams.is_empty() {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![0, hidden],
            format!("Qwen4Model: tap L{layer} 无 HC stream"),
        );
    }
    let mut acc = streams[0].clone();
    for s in &streams[1..] {
        acc = acc.add(s);
    }
    crate::layers::scale16(&acc, 1.0 / streams.len() as f32).tag(format!("L{layer}.tap"))
}

/// Qwen4 单层：HC 包住 mixer 和 FFN，输出仍是 4 条 stream。
pub struct Qwen4DecoderLayer {
    attn_hc: HyperConnection,
    mixer: Qwen4Mixer,
    mlp_hc: HyperConnection,
    ffn: FeedForward,
    hidden: usize,
}

impl Qwen4DecoderLayer {
    pub fn new(
        attn_hc: HyperConnection,
        mixer: Qwen4Mixer,
        mlp_hc: HyperConnection,
        ffn: FeedForward,
    ) -> Self {
        assert_eq!(
            attn_hc.hc(),
            mlp_hc.hc(),
            "Qwen4DecoderLayer: attn/mlp HC stream 数不一致"
        );
        assert_eq!(
            attn_hc.hidden(),
            mlp_hc.hidden(),
            "Qwen4DecoderLayer: attn/mlp HC hidden 不一致"
        );
        let hidden = attn_hc.hidden();
        Self {
            attn_hc,
            mixer,
            mlp_hc,
            ffn,
            hidden,
        }
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn is_full(&self) -> bool {
        self.mixer.is_full()
    }

    pub fn is_moe(&self) -> bool {
        self.ffn.is_moe()
    }

    /// QSA indexer 的几何（非 QSA 层 = None）；状态面派生用。
    pub fn qsa_indexer_cfg(&self) -> Option<Qwen4QsaIndexerCfg> {
        match &self.mixer {
            Qwen4Mixer::Qsa(q) => q.indexer_cfg(),
            _ => None,
        }
    }

    /// spec fold 面：GDN mixer（非 GDN 层 = None）。
    pub(crate) fn gdn_mixer(&self) -> Option<&GatedDeltaNet> {
        match &self.mixer {
            Qwen4Mixer::Gdn(g) => Some(g),
            _ => None,
        }
    }

    /// mixer 是否仍是 QSA 形状占位（不是真 QSA）。
    pub fn mixer_is_placeholder(&self) -> bool {
        self.mixer.is_placeholder()
    }

    /// mixer 是否是真 QSA（需要外供 selection）。
    pub fn mixer_is_qsa(&self) -> bool {
        self.mixer.is_qsa()
    }

    /// FFN 是否已真实接线（MoE 占位时为 false）。
    pub fn ffn_wired(&self) -> bool {
        self.ffn.wired()
    }

    /// 本层的 paged 专家规格（None = 全驻留 / 非 MoE）。
    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.ffn.paged_spec()
    }

    /// 4-stream 前向。返回新的 4 条 `[T,H]` stream。
    pub fn forward_streams(&self, streams: &[TensorOps], ctx: &ForwardCtx) -> Vec<TensorOps> {
        self.forward_streams_impl(streams, ctx, None).0
    }

    /// 4-stream 前向 + QSA selection（其它 mixer 忽略 selection）。
    pub fn forward_streams_with_selection(
        &self,
        streams: &[TensorOps],
        ctx: &ForwardCtx,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> Vec<TensorOps> {
        self.forward_streams_impl(streams, ctx, Some((selection, valid)))
            .0
    }

    /// **KV-only 前向**（MTP catch-up，2026-12-15）：只做
    /// `attn_hc.mix → mixer.write_kv_only`，**不**做 combine / FFN / 第二组 HC。
    ///
    /// 语义前提（调用方保证）：本层的输出（`[T,H]×hc` 残差）没人读，只要
    /// "本层在池里留下的 KV / indexer 压缩组 / carry" —— MTP 的 prefill catch-up
    /// 正是如此（`draft_steps(want_token=false)` 的返回值当场被 free）。
    /// 因此这一刀**不改任何数值**：链 KV 由同一批投影 + 同一批写核产生。
    ///
    /// 返回副作用根（1 个）；`Err` = 本层 mixer 不支持 KV-only（GDN/Full）。
    pub fn forward_kv_only(
        &self,
        streams: &[TensorOps],
        ctx: &ForwardCtx,
    ) -> Result<Vec<TensorOps>, crate::contract::ModelError> {
        if streams.len() != self.attn_hc.hc() {
            return Err(crate::contract::ModelError::Msg(format!(
                "Qwen4DecoderLayer(kv-only): streams {} ≠ hc {}",
                streams.len(),
                self.attn_hc.hc()
            )));
        }
        let attn = self.attn_hc.mix(streams, ctx);
        match self.mixer.write_kv_only(&attn.mixed, ctx) {
            Some(root) => Ok(vec![root]),
            None => Err(crate::contract::ModelError::Msg(
                "Qwen4DecoderLayer(kv-only): 本层 mixer 没有 KV-only 路（只有 QSA 有）".into(),
            )),
        }
    }

    /// 4-stream 前向 + **本层 attention/GDN 支路的 `mixed` 输入**（DFlash2 tap 用）。
    ///
    /// `mixed` = `attn_hc.mix(streams)` 的单流输出，即本层 sub-block 的输入
    /// （sglang `qwen4_exp` 的 aux hidden capture / `repos/qwen4_fast` 的
    /// `d_mixed` 同义）。返回 `(新 streams, mixed)`。
    pub fn forward_streams_mixed(
        &self,
        streams: &[TensorOps],
        ctx: &ForwardCtx,
    ) -> (Vec<TensorOps>, Option<TensorOps>) {
        self.forward_streams_impl(streams, ctx, None)
    }

    fn forward_streams_impl(
        &self,
        streams: &[TensorOps],
        ctx: &ForwardCtx,
        qsa_selection: Option<(&TensorOps, &TensorOps)>,
    ) -> (Vec<TensorOps>, Option<TensorOps>) {
        if streams.len() != self.attn_hc.hc() {
            return (
                (0..self.attn_hc.hc())
                    .map(|_| {
                        TensorOps::poisoned(
                            streams
                                .first()
                                .map(|s| s.dtype)
                                .unwrap_or(crate::contract::Dtype::F16),
                            vec![
                                streams
                                    .first()
                                    .and_then(|s| s.shape().first().copied())
                                    .unwrap_or(0),
                                self.hidden,
                            ],
                            format!(
                                "Qwen4DecoderLayer: streams {} ≠ hc {}",
                                streams.len(),
                                self.attn_hc.hc()
                            ),
                        )
                    })
                    .collect(),
                None,
            );
        }

        let attn = self.attn_hc.mix(streams, ctx);
        let attn_out = match qsa_selection {
            Some((selection, valid)) => {
                self.mixer
                    .forward_with_selection(&attn.mixed, ctx, selection, valid)
            }
            None => self.mixer.forward(&attn.mixed, ctx),
        };
        let Some(attn_inj) = attn.injection else {
            return (
                vec![
                    TensorOps::poisoned(
                        attn.mixed.dtype,
                        attn.mixed.shape().to_vec(),
                        "Qwen4DecoderLayer: attention HC 缺 injection（最终 mixer 不能当层内 HC）",
                    );
                    self.attn_hc.hc()
                ],
                None,
            );
        };
        // **F1a（2026-12-10）**：`attn.combine4` 与 `mlp.mix` 的 4-stream norm
        // 合成一发（一个 CTA 拥有 (token, stream) 整行 ⇒ combine 结果不回读）。
        // 不适用就原路两发（HW 融合档关闭 / 非 F16 / hc≠4）。
        let (ffn_hc, after_attn) = match self
            .mlp_hc
            .mix_after_combine(streams, &attn_out, &attn_inj, ctx)
        {
            Some((h, res)) => (h, res),
            None => {
                let s = self.attn_hc.combine(streams, &attn_out, &attn_inj);
                (self.mlp_hc.mix(&s, ctx), s)
            }
        };
        let ffn_out = self.ffn.forward(&ffn_hc.mixed, ctx);
        let Some(ffn_inj) = ffn_hc.injection else {
            return (
                vec![
                    TensorOps::poisoned(
                        ffn_hc.mixed.dtype,
                        ffn_hc.mixed.shape().to_vec(),
                        "Qwen4DecoderLayer: MLP HC 缺 injection",
                    );
                    self.mlp_hc.hc()
                ],
                None,
            );
        };
        (
            self.mlp_hc.combine(&after_attn, &ffn_out, &ffn_inj),
            Some(attn.mixed),
        )
    }
}

impl Loadable for Qwen4DecoderLayer {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        self.attn_hc
            .layout(ctx)
            .chain(self.mixer.layout(ctx))
            .chain(self.mlp_hc.layout(ctx))
            .chain(self.ffn.layout(ctx))
    }
}

/// Qwen4 文本主干：embed → 40×4-stream 层 → 最终 HC（内含 hc_norm）→ lm_head。
///
/// **当前阶段是接线容器，不是可生产执行的模型**：
/// - QSA 的 paged 前向（prefill chunk / decode 同路径）已接（2026-12-05）：
///   K/V 落主池 + compressed cache + carry + paged select/attention；
/// - `SparseMoe` 的 route/dispatch/grouped FP8/combine/shared 已接线；
/// - PLE 的引擎输入（emb/state/slots）由另一线收口。
///
/// [`Self::blockers`] 把未完成项显式列出；[`Module::forward`] 在任一阻断项
/// 在场时**响亮毒化**，不允许把占位路径当成能跑的 Qwen4。
/// **P1 host 热度账**（只住 host；不参与 forward/图捕获）。
/// **延迟提交的全局变槽**（ADAPT_LAG=2，对标 Strata `STRATA_ADAPT_LAG=2`）。
///
/// 权重先搬进当前未引用的空槽（H2d 流），当前轮/下一轮仍用旧槽表；
/// 到 `due_round` 才 `fence_streams(H2d)` + 在 COMPUTE 流写槽表。这样
/// 几十 MB 的专家搬运与两个 window 的 GPU 计算重叠，不再落在轮间关键路径。
struct PendingAdapt {
    due_round: u32,
    writes: Vec<(Bytes, usize, Vec<u8>)>,
    live: Vec<Vec<u32>>,
    slot_expert: Vec<Vec<u32>>,
    moves: Vec<(usize, u32)>,
    move_round: u32,
    swaps: usize,
}

#[derive(Default)]
struct AdaptiveState {
    /// 衰减后的每层每 expert 热度。
    heat: Vec<Vec<f32>>,
    /// 上一次读到的累计 hist（GPU plan 只增；差分用）。
    prev: Vec<Vec<u32>>,
    /// **自上次重排以来过了几轮**（`AdaptiveCfg::every` 的节奏闸）。
    rounds_since: u32,
    /// **本次启动后的绝对轮号**（缓存保护/冷却用；每次 adapt 打点自增）。
    round: u32,
    /// **每层每 expert 最近一次进/出 GPU 的轮号**（0 = 装载期初始驻留）。
    /// 新换入的 expert 在 protect_rounds 内受保护（不被换出）；换出的 expert
    /// 在 cooldown_rounds 内不立刻回换，保证稳态不抖动。
    last_move: Vec<Vec<u32>>,
    /// **当前驻留表的 host 镜像**（`res_expert` 槽序；每层一行）。
    /// 装载期 = `placement`，每次重排后用 D2H 快照刷新（重排本来就要读它）。
    /// 为什么要它：`[hit-ceiling]` 过去拿**装载期** `placement` 算覆盖率 ——
    /// 换过槽之后就失真（实测 K=64 换过 5803 次槽，那个数没意义）。
    live: Vec<Vec<u32>>,
    /// **稳定锁**：放置缺口低于锁阈值后冻结换槽（避免 top-K 边界噪声每拍
    /// 换 1~10 个槽并触发 `face.sync()`）；缺口回升超过解锁阈值再恢复在线学习。
    frozen: bool,
    /// 冻结态最近一次慢检查的绝对轮号（每 16 轮复检一次，兼顾漂移响应与静默）。
    frozen_check_round: u32,
    /// 连续多少次自适应拍没有产生任何合格换槽（用于无换槽稳定锁：
    /// 避免每拍 D2H+排序却零换槽的空转税）。
    no_swap_ticks: u32,
    /// **槽 → expert 的 host 权威镜像**（含哨兵 `u32::MAX`；变槽静态桥档用）。
    /// 初始由 `PagedRuntime.placement` 补齐到 `cap`；每次换槽后随 snaps 更新。
    /// 有了它 + host-mapped stat，变槽档的自适应可零 D2H 完成。
    slot_expert: Vec<Vec<u32>>,
    /// 已在 H2d 流预取、尚未提交到设备槽表的换槽。
    pending: Option<PendingAdapt>,
}

/// 稳定锁阈值（占每层总热度的比例）：锁定时要求理想 top-K 与当前驻留的
/// 热度质量缺口 < 0.3%（旧 1.5% 实测在 K64 锁在 placement loss 1.7 点，
/// 明显低于连续自适应的 0.1 点）；解锁要求 > 3%（回差防抖）。
const ADAPT_LOCK_GAP: f64 = 0.003;
const ADAPT_UNLOCK_GAP: f64 = 0.03;
/// 冻结态复检间隔（轮）：锁住后仅每 16 轮做一次 D2H/DMA 复检。
const ADAPT_FROZEN_RECHECK_ROUNDS: u32 = 16;
/// 全局变槽档的稳定锁：目标/当前驻留的热度质量缺口 < 0.6% 锁住，>3% 解锁
///（全局目标跨层移动比固定档更容易在 top-B 边界每拍抖 1~11 个 swap）。
const ADAPT_GLOBAL_LOCK_GAP: f64 = 0.006;
const ADAPT_GLOBAL_UNLOCK_GAP: f64 = 0.03;
const ADAPT_GLOBAL_LOCK_MIN_ROUND: u32 = 16;
/// 连续多少个自适应拍无合格换槽 ⇒ 锁定放置（即使热度缺口仍高于
/// `ADAPT_GLOBAL_LOCK_GAP`：剩余候选都被 min_gain/保护/冷却门挡住）。
const ADAPT_NO_SWAP_LOCK_TICKS: u32 = 4;

/// 缓存策略常数：新换入的 hot expert 至少钉住 32 个 decode/verify 轮
///（约一个 128-token turn）；换出的冷 expert 16 轮内不再回换。
/// 保护期/冷却期都按 `AdaptiveState::round`（每轮自增）计，而不是按重排次数。
const ADAPT_PROTECT_ROUNDS: u32 = 32;
const ADAPT_COOLDOWN_ROUNDS: u32 = 16;

/// 一层在 turn 末读回的驻留快照。
struct AdaptiveSnap {
    res_slot: Vec<u32>,
    res_expert: Vec<u32>,
    lastuse: Vec<u32>,
    res_slot_b: Bytes,
    res_expert_b: Bytes,
}

fn block_handle(t: &TensorOps) -> Result<Bytes, ModelError> {
    match &t.op {
        Op::Block { id } => {
            let elems = t.shape().iter().product();
            Ok(Bytes::new(*id, elems, t.dtype(), t.shape().len() as u8))
        }
        other => Err(ModelError::Msg(format!(
            "adaptive: 期望物化块句柄，得到 {other:?}"
        ))),
    }
}

fn decode_u32(
    blob: &[u8],
    off: usize,
    n: usize,
    layer: usize,
    what: &str,
) -> Result<Vec<u32>, ModelError> {
    let end = off
        .checked_add(n * 4)
        .ok_or_else(|| ModelError::Msg(format!("adaptive: 层 {layer} {what} 偏移溢出")))?;
    if end > blob.len() {
        return Err(ModelError::Msg(format!(
            "adaptive: 层 {layer} {what} 越界 off={off} n={n} blob={}",
            blob.len()
        )));
    }
    Ok(blob[off..end]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn encode_u32(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// **段角色**（PP / Layer Split；2026-12-13 M1）。
///
/// 首段只装 embed + 本段层（无 head/final HC）；末段只装本段层 + final HC
/// + head(+MTP)（无 embed）；`Whole` = 单卡/TP 原路（两者都装）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageRole {
    Whole,
    First,
    Last,
}

impl StageRole {
    /// 本段是否拥有 `token_embd`（== 是否是入口段）。
    pub fn owns_embed(self) -> bool {
        !matches!(self, Self::Last)
    }
    /// 本段是否拥有 `final_hc` + `output`（lm_head）。
    pub fn owns_head(self) -> bool {
        !matches!(self, Self::First)
    }
}

pub struct Qwen4Model {
    pub embed: Embedding,
    pub layers: Vec<Qwen4DecoderLayer>,
    pub final_hc: HyperConnection,
    keys: Qwen4Convention,
    hidden: usize,
    hc: usize,
    vocab: usize,
    /// **本段首层的绝对层号**（PP；单卡/TP 恒 0）。键命名与 MTP 块号
    /// 都用 `layer_base + 局部下标`（裁层只裁 `layers`，键面仍是全量语法）。
    layer_base: usize,
    /// 段角色（见 [`StageRole`]；`layout` 按它裁 embed/head/final_hc）。
    role: StageRole,
    /// PLE 层（Qwen4 只有一层；`None` = 本档无 PLE）
    ple: Option<PleLayer>,
    /// PLE 的**注入点**（0-based decoder 层下标；在**该层之后**注入）。
    /// 官方 `ple_layer_ids = [2]`（1-based）⇒ 这里 = 1。
    ple_layer: Option<usize>,
    /// **Paged Experts 运行时**（host store + K 槽 + 驻留状态；装载期 attach）。
    /// `None` = 全驻留档（或 paged 档尚未 attach —— `blockers()` 会拦）。
    paged: Option<paged::PagedRuntime>,
    /// P1 turn 边界重平衡的 host 热度账（B 线；`attach_paged` 之后才动）。
    adaptive: std::sync::Mutex<AdaptiveState>,
    /// **MTP 草稿头**（2026-12-13 W19；GGUF 自带 `blk.40.nextn.*`）。
    /// `None` = 本档不建（DFlash2/无投机）/ 尚未建（`build_mtp` 显式一步）。
    pub mtp: Option<crate::layers::qwen4::mtp::Qwen4Mtp>,
}

impl Qwen4Model {
    pub fn new(cfg: &Qwen4Cfg, plan: QuantPlan) -> Result<Self, ModelError> {
        Self::new_with_ple(cfg, plan, true)
    }

    /// **P0 smoke**：关闭 PLE 注入（不装载 PLE 小权重/不建注入点）。
    /// 输出不是官方语义；只用于 TP2/QSA/GDN/MoE 的短 prefill 接线门。
    pub fn new_with_ple(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
    ) -> Result<Self, ModelError> {
        Self::new_full(cfg, plan, enable_ple, None)
    }

    /// **Paged 档构造**：`paged = Some(spec)` ⇒ MoE 层走 host store + K 槽，
    /// 不声明/不装载 E-bank；host/槽/状态由装载器随后 [`Self::attach_paged`]。
    pub fn new_with_ple_paged(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
        paged: paged::PagedSpec,
    ) -> Result<Self, ModelError> {
        Self::new_full(cfg, plan, enable_ple, Some(paged))
    }

    fn new_full(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
    ) -> Result<Self, ModelError> {
        Self::new_full_src(cfg, plan, enable_ple, paged)
    }

    /// **整模**：`stage = None`（单卡/TP 原路，逐字不变）。
    pub fn new_full_src<'a>(
        cfg: &Qwen4Cfg,
        src: impl Into<crate::module::PlanSource<'a>>,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
    ) -> Result<Self, ModelError> {
        Self::new_full_src_stage(cfg, src, enable_ple, paged, None)
    }

    /// **一个流水线段**（2026-12-13 M1）：`cfg` 必须是
    /// [`Qwen4Cfg::staged`] 的产物（层表已裁），`stage` 仍要传 ——
    /// 因为**绝对层号**（键命名/MTP 块号）不在裁过的 cfg 里。
    pub fn new_stage_src<'a>(
        cfg: &Qwen4Cfg,
        src: impl Into<crate::module::PlanSource<'a>>,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
        stage: crate::formats::qwen4::StageRange,
    ) -> Result<Self, ModelError> {
        Self::new_full_src_stage(cfg, src, enable_ple, paged, Some(stage))
    }

    /// **逐键计划档**（GGUF）：`src` 在每个构造点按**完整键**被查询。
    ///
    /// 已接通全部吃计划的构造器：HC（down/up）、GDN（in_proj_qkv/z/a/b、out_proj、
    /// conv1d）、QSA（qkv/o、indexer）、MoE（shared expert 的 gate/up/down，
    /// `impl Into<PlanSource>`）、最终 HC 与 embed/head 保持 F16（键不在 layers.* 下）。
    ///
    /// **构造期尾声响亮拒**：逐键表里"模型问过但源没有"的键非空 ⇒ `Err`
    /// （禁静默落 F16：那会让显存账静默失真，且数值错得无声无息）。
    /// **构造体**（`stage = None` = 整模；`Some` = 一个流水线段）。
    fn new_full_src_stage<'a>(
        cfg: &Qwen4Cfg,
        src: impl Into<crate::module::PlanSource<'a>>,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
        stage: Option<crate::formats::qwen4::StageRange>,
    ) -> Result<Self, ModelError> {
        let src = src.into();
        // **段事实**：`layer_base` 是绝对首层号；角色决定 embed/head/final HC
        // 谁在场。`stage = None` ⇒ 整模（`Whole`，逐字旧行为）。
        let (layer_base, role) = match stage {
            None => (0usize, StageRole::Whole),
            Some(st) if st.first == 0 => (0, StageRole::First),
            Some(st) => (st.first, StageRole::Last),
        };
        let t = &cfg.text;
        if t.gdn.num_key_heads == 0 || !t.gdn.num_value_heads.is_multiple_of(t.gdn.num_key_heads) {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: GDN value heads {} 不能被 key heads {} 整除",
                t.gdn.num_value_heads, t.gdn.num_key_heads
            )));
        }
        let moe = MoeSpec::new(
            t.hidden_size,
            t.moe.num_experts,
            t.moe.top_k,
            t.moe.intermediate_size,
            t.moe.shared_intermediate_size,
            t.moe.norm_topk_prob,
        )
        .and_then(|m| m.with_expert_window(t.moe.expert_base, t.moe.local_experts))
        .map_err(|e| ModelError::Msg(format!("Qwen4Model: {e}")))?;
        // **专家窗口只在 paged 档接线**（2026-12-17）：全量 bank（`BankMode::Full`）
        // 按 `num_experts` 声明/装载，开窗会静默错位 ⇒ 构造期响亮拒。
        if moe.windowed() && paged.is_none() {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: 专家窗口 [{}, +{}) 只接 paged 档（GGUF）；非 paged 档的 bank 仍按全局 E={} 装载",
                moe.expert_base, moe.local_experts, moe.num_experts
            )));
        }
        if let Some(ps) = &paged {
            if ps.experts != moe.local_experts {
                return Err(ModelError::Msg(format!(
                    "Qwen4Model: PagedSpec.experts {} ≠ 本地窗口 {}（EP）",
                    ps.experts, moe.local_experts
                )));
            }
        }
        if let Some(ps) = &paged {
            owl_shared::log_info!(
                "boot",
                "[moe-dispatch] E={} 窗口[{},+{}) K={} H={} I={} quant={} resident={} adaptive={} swaps={} decay={} gain={} | {}",
                moe.num_experts,
                moe.expert_base,
                moe.local_experts,
                moe.top_k,
                moe.hidden,
                moe.intermediate,
                ps.quant.label(),
                ps.all_resident(),
                ps.adaptive.enabled,
                ps.adaptive.swaps,
                ps.adaptive.decay,
                ps.adaptive.min_gain,
                paged::MoeDispatch::for_model(&moe, ps)
            );
        }

        let gdn_options = GdnOptions {
            act_silu: t.gdn.output_gate_type == "silu",
            split_proj: true,
            selective_f16_qkv: false,
        };
        let mut layers = Vec::with_capacity(t.layer_types.len());
        for (i, kind) in t.layer_types.iter().enumerate() {
            layers.push(build_decoder_layer(
                t,
                *kind,
                layer_base + i,
                src.at_layer(layer_base + i),
                moe,
                paged.as_ref(),
                gdn_options,
            )?);
        }

        let final_hc = HyperConnection::new(
            crate::layers::qwen4::hyper::HyperRole::Final,
            t.hc_count,
            t.hidden_size,
            t.hc_lowrank,
            t.rms_norm_eps,
            // 最终 mixer 是**模块级**单件（不在 layers.* 下），dense-W4 源的
            // 键面覆盖不到它 ⇒ 保持 F16（4×8192，体量可忽略）。
            crate::module::QuantPlan::F16,
        );
        // PLE（Qwen4 只有一个 PLE 层；`ple_layer_ids` 是 1-based ⇒ 注入点
        // = id-1 号 decoder 层**之后**，检查点键也落在 `layers.{id-1}.ple.*`）。
        let (ple, ple_layer) = match &t.ple {
            Some(pc) if enable_ple => {
                let idx = pc.layer_index.checked_sub(1).ok_or_else(|| {
                    ModelError::Msg(format!(
                        "Qwen4Model: PLE layer_index 必须 >= 1（得 {}）",
                        pc.layer_index
                    ))
                })?;
                if idx >= t.layer_types.len() {
                    return Err(ModelError::Msg(format!(
                        "Qwen4Model: PLE 注入点 {idx} 越界（共 {} 层）",
                        t.layer_types.len()
                    )));
                }
                let layer = PleLayer::new(
                    pc.ple_embed_dim,
                    pc.hidden_size,
                    pc.hc_count,
                    pc.conv_kernel_size,
                    pc.ngram_size,
                    t.rms_norm_eps,
                    Dtype::F16,
                )?;
                (Some(layer), Some(idx))
            }
            _ => (None, None),
        };
        // **构造期尾声：未解析键响亮拒**（唯一消费点 —— 装载器不再自己判一遍）。
        let miss = src.take_unresolved();
        if !miss.is_empty() {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: 计划表未解析键 {} 个（模型问过、源里没有；前 8：{:?}）",
                miss.len(),
                &miss[..miss.len().min(8)]
            )));
        }
        // **embed / lm_head 走计划定形**（2026-12-13）：GGUF 档里 `token_embd` /
        // `output` 本来就是量化块（Q5_K/Q6_K）⇒ 表槽 = **块字节**、查表/头 GEMM
        // 在核内解量化（Qwen3.8-27B GGUF 的老路，`Model::new` 同源）。
        // 早先硬编码 `new_untied`（F16 表）⇒ 装载期 CPU 整表解量化 **24 s**
        // （708M 元素 ×2），是 61 s 启动的头号开销。
        let conv = Qwen4Convention::new("model.language_model");
        let embed = Embedding::new_untied_head_two_plans(
            t.vocab_size,
            t.vocab_size,
            t.hidden_size,
            src.at(
                &crate::module::KeyConvention::embed_key(&conv, "weight"),
                t.vocab_size,
                t.hidden_size,
            ),
            src.head(t.vocab_size, t.hidden_size),
        )?;
        Ok(Self {
            embed,
            layers,
            final_hc,
            keys: conv,
            hidden: t.hidden_size,
            hc: t.hc_count,
            vocab: t.vocab_size,
            layer_base,
            role,
            ple,
            ple_layer,
            paged: None,
            adaptive: std::sync::Mutex::new(AdaptiveState::default()),
            mtp: None,
        })
    }

    /// **装载期 attach**：Paged Experts 的 host store + K 槽 + 驻留状态。
    ///
    /// 必须在 `eval_load` 之后（槽 bank 已分配/播种）；重复 attach = 响亮拒。
    /// **paged 运行时只读句柄**（审计/诊断面；`None` = 本档没有 paged 专家）。
    ///
    /// 为什么由 model 给：槽表与 `PagedStat`（host-mapped 审计块）都住在这里；
    /// 审计逻辑本身在 `owl_store::moe_audit`（账房），engine 只做搬运与喂数。
    pub fn paged_runtime_ref(&self) -> Option<&paged::PagedRuntime> {
        self.paged.as_ref()
    }

    pub fn attach_paged(&mut self, runtime: paged::PagedRuntime) -> Result<(), ModelError> {
        if self.paged.is_some() {
            return Err(ModelError::Msg(
                "Qwen4Model: Paged Experts 已 attach（重复）".into(),
            ));
        }
        if self.layers.len() != runtime.layers.len() {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: Paged 层数 {} ≠ 模型层数 {}",
                runtime.layers.len(),
                self.layers.len()
            )));
        }
        let want = self
            .layers
            .iter()
            .find_map(|l| l.ffn.paged_spec())
            .ok_or_else(|| {
                ModelError::Msg(
                    "Qwen4Model: 本模型不是 paged 档（MoE 层无 PagedSpec），拒绝 attach".into(),
                )
            })?;
        if want != runtime.spec {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: attach 的 PagedSpec {runtime:?} ≠ 模型构造期 {want:?}",
                runtime = runtime.spec
            )));
        }
        // **K=E 全驻留档的「静默失效」在挂载时就说清**（2026-12-17 复核）：
        // `adaptive` 需要换槽（K<E），K=E 下无槽可换 ⇒ 每 turn 直接返回 0。
        // 合法配置但不会生效，必须在 boot 期出声（不静默）。
        if runtime.spec.all_resident() {
            if runtime.spec.adaptive.enabled {
                owl_shared::log_warn!(
                    "paged",
                    "[store.moe] adaptive=true 在 K=E 全驻留档无效：没有可换的槽（adaptive 只在 K<E 搬页档生效）"
                );
            }
        }
        self.paged = Some(runtime);
        Ok(())
    }

    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.layers.iter().find_map(|l| l.ffn.paged_spec())
    }

    /// **P1：turn 边界 decayed-LFU 重平衡**。
    ///
    /// 安全点 = turn end（调用方保证图/流已收口）。本方法只做：
    /// 1. 一次 `dtoh_batch` 读回全部层的 `res_slot/res_expert/lastuse`（小账，~100 KiB）；
    /// 2. 读 host-mapped 累计 hist，压成 decayed heat；
    /// 3. host 选 hot-missing / cold-resident 配对（`select_swaps`）；
    /// 4. H2D 更新驻留表 + 用现有 AWQ copy 核把 hot expert 九段搬进 victim 槽。
    ///
    /// 不在图内、不改 plan 核；搬页与下一轮 forward 同 COMPUTE 流 FIFO。
    /// 失败向上抛，由调用方决定是否只 WARN（当前 turn 已收口，不应回滚）。
    pub async fn rebalance_expert_cache<D: DeviceClient>(
        &self,
        face: &mut D,
        env: EnvProvider,
        tp: Option<&TpCtx>,
    ) -> Result<usize, ModelError> {
        let Some(pr) = self.paged.as_ref() else {
            return Ok(0);
        };
        let cfg = pr.spec.adaptive;
        if !cfg.enabled || pr.spec.all_resident() || pr.layers.is_empty() {
            return Ok(0);
        }
        let Some(moe) = self.layers.iter().find_map(|l| l.ffn.moe_spec()) else {
            return Ok(0);
        };
        // 策略对 K/E/层数完全通用：不做“按驻留比例关自适应/改预算”的特判；
        // 噪声由 select_swaps 的相对均值绝对收益地板 + 保护/冷却压住。
        let (every, total) = (cfg.every, cfg.swaps_total);
        // **节奏闸**（`every > 0`）：每 `every` 次调用才真重排一次。
        // 调用方每个 decode/verify 轮后都打一拍（`Engine::moe_adapt_round`）⇒
        // 等于“每 N 轮自适应”（对标 Strata `--adapt-every 2..4`，它默认 4）。
        // 计数器住 host（`AdaptiveState`），闸门本身零设备开销。
        let now_round = {
            let mut st = self
                .adaptive
                .lock()
                .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?;
            st.round = st.round.saturating_add(1);
            let round = st.round;
            if every > 0 {
                st.rounds_since += 1;
                if st.rounds_since < every {
                    return Ok(0);
                }
                st.rounds_since = 0;
            }
            // 冻结态：除慢复检轮外零设备往返（避免边界噪声每拍 swap + sync）。
            if st.frozen
                && round.saturating_sub(st.frozen_check_round) < ADAPT_FROZEN_RECHECK_ROUNDS
            {
                return Ok(0);
            }
            if st.frozen {
                st.frozen_check_round = round;
            }
            round
        };
        let e = pr.spec.experts;
        let k = pr.spec.slots;
        // **拿本地 E 比**（2026-12-17 复核）：`spec.experts` / `state.*` / `hist`
        // 的 bin 数都是**本 rank 的 bank**（EP 下 = local_experts），全局 E 只在
        // 路由域用。此前比 `num_experts` ⇒ 窗口档会被误判成「账不一致」。
        if moe.local_experts != e {
            return Err(ModelError::Msg(format!(
                "adaptive: MoE 本地专家 {} ≠ PagedSpec.experts {e}（全局 E={}）",
                moe.local_experts, moe.num_experts
            )));
        }

        // ── **ADAPT_LAG=2 提交**（H2d 预取完成 → COMPUTE 写新槽表）──
        // 预取写的是当前空闲槽，旧槽表在等待期仍原样服务；到 due_round 才
        // 用事件等待 H2d（零 host 阻塞）并在 COMPUTE 写入新的 res_slot/res_expert。
        let pending_due = {
            let mut st = self
                .adaptive
                .lock()
                .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?;
            match st.pending.as_ref() {
                Some(p) if now_round >= p.due_round => st.pending.take(),
                _ => None,
            }
        };
        if let Some(p) = pending_due {
            face.fence_streams(owl_iface::contract::UpStream::H2d).await?;
            let wrefs: Vec<(&Bytes, usize, &[u8])> = p
                .writes
                .iter()
                .map(|(b, o, d)| (b, *o, d.as_slice()))
                .collect();
            face.htod_batch(&wrefs).await?;
            if let Ok(mut st) = self.adaptive.lock() {
                st.live = p.live;
                if !p.slot_expert.is_empty() {
                    st.slot_expert = p.slot_expert;
                }
                for (li, ex) in p.moves {
                    if let Some(row) = st.last_move.get_mut(li) {
                        if let Some(cell) = row.get_mut(ex as usize) {
                            *cell = p.move_round;
                        }
                    }
                }
            }
            owl_shared::log_info!(
                "paged",
                "adaptive(global): 提交延迟换槽 {} expert（轮 {}，H2d 预取完成）",
                p.swaps,
                now_round
            );
        }
        if self
            .adaptive
            .lock()
            .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?
            .pending
            .is_some()
        {
            // 还在两 window 预取窗内：本轮/下轮继续用旧槽表服务，零设备往返。
            return Ok(0);
        }

        // ── ① 变槽静态桥档：零 D2H ────────────────────────────────────
        // `owl_moe_paged_bridge_front_f32` 直接把热度/命中账写到 host-mapped
        // `stat.tensor`；槽表 `res_expert` 在 static 档只由 host 自适应改，
        // 因此用 host 镜像即可。省掉每 2 轮一次 D2H 同步（实测 ~1.5-2.5ms/轮）。
        // **变槽静态桥档：槽表用 host 镜像，只 D2H stat.dev** ────────────
        // `res_expert` 在 static 档只由 host 自适应改（kernel 不写），`res_slot`
        // 可由它反推；变槽路径不用 lastuse。D2H 片段从 4/层降到 1/层（只读
        // stat.dev），仍保留设备写 stat 的快路（host-mapped 写穿 PCIe 实测拖慢 GPU）。
        let host_slot_shadow = pr.spec.variable_slots()
            && pr.spec.evict == paged::EvictPolicy::Static
            && pr.spec.pcie_num == 0
            && matches!(
                pr.spec.quant,
                paged::PagedQuant::AwqG32 | paged::PagedQuant::AwqG32A8
            )
            && pr
                .cpu_bridge
                .as_ref()
                .is_some_and(|b| b.max_cpu() == 0);
        let mut snaps: Vec<AdaptiveSnap> = Vec::with_capacity(pr.layers.len());
        if host_slot_shadow {
            let stat_bytes = paged::PagedStat::host_words(e) * 4;
            let mut pieces: Vec<(Bytes, usize, usize)> = Vec::with_capacity(pr.layers.len());
            let mut dyn_b: Vec<(Bytes, Bytes)> = Vec::with_capacity(pr.layers.len());
            for (li, l) in pr.layers.iter().enumerate() {
                if l.state.stat.experts != e {
                    return Err(ModelError::Msg(format!(
                        "adaptive: 层 {li} stat.experts {} ≠ {e}",
                        l.state.stat.experts
                    )));
                }
                let dev = l.state.stat.dev.as_ref().ok_or_else(|| {
                    ModelError::Msg(format!("adaptive: 层 {li} 缺 stat.dev（变槽档需要设备 stat）"))
                })?;
                pieces.push((block_handle(dev)?, 0, stat_bytes));
                dyn_b.push((
                    block_handle(&l.state.res_slot)?,
                    block_handle(&l.state.res_expert)?,
                ));
            }
            let refs: Vec<(&Bytes, usize, usize)> =
                pieces.iter().map(|(b, off, len)| (b, *off, *len)).collect();
            let blob = face.dtoh_batch(&refs).await?;
            let mut off = 0usize;
            for (_li, l) in pr.layers.iter().enumerate() {
                if l.state.stat.host != 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            blob.as_ptr().add(off),
                            l.state.stat.host as *mut u8,
                            stat_bytes,
                        );
                    }
                }
                off += stat_bytes;
            }
            // 槽表 host 镜像（首次从装载期 placement 补齐到 cap）。
            let mut slot_expert = {
                let mut st = self
                    .adaptive
                    .lock()
                    .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?;
                if st.slot_expert.len() != pr.layers.len()
                    || st.slot_expert.iter().any(|row| row.len() != k)
                {
                    st.slot_expert = (0..pr.layers.len())
                        .map(|li| {
                            let mut row = vec![u32::MAX; k];
                            if let Some(pl) = pr.placement.get(li) {
                                for (slot, &ex) in pl.iter().enumerate().take(k) {
                                    row[slot] = ex;
                                }
                            }
                            row
                        })
                        .collect();
                }
                st.slot_expert.clone()
            };
            for li in 0..pr.layers.len() {
                let re = std::mem::take(&mut slot_expert[li]);
                let mut rs = vec![u32::MAX; e];
                for (slot, &ex) in re.iter().enumerate() {
                    if (ex as usize) < e {
                        rs[ex as usize] = slot as u32;
                    }
                }
                snaps.push(AdaptiveSnap {
                    res_slot: rs,
                    res_expert: re,
                    lastuse: vec![0u32; k],
                    res_slot_b: dyn_b[li].0.clone(),
                    res_expert_b: dyn_b[li].1.clone(),
                });
            }
        } else {
            // ── 旧路：一次批量 D2H：全层 res_slot / res_expert / lastuse + 设备 stat ──
            let stat_bytes = paged::PagedStat::host_words(e) * 4;
            let mut pieces: Vec<(Bytes, usize, usize)> = Vec::with_capacity(pr.layers.len() * 4);
            let mut dyn_b: Vec<(Bytes, Bytes)> = Vec::with_capacity(pr.layers.len());
            for (li, l) in pr.layers.iter().enumerate() {
                if l.state.stat.experts != e {
                    return Err(ModelError::Msg(format!(
                        "adaptive: 层 {li} stat.experts {} ≠ {e}",
                        l.state.stat.experts
                    )));
                }
                let b_rs = block_handle(&l.state.res_slot)?;
                let b_re = block_handle(&l.state.res_expert)?;
                pieces.push((b_rs.clone(), 0, e * 4));
                pieces.push((b_re.clone(), 0, k * 4));
                pieces.push((block_handle(&l.state.lastuse)?, 0, k * 4));
                dyn_b.push((b_rs, b_re));
                if let Some(dev) = l.state.stat.dev.as_ref() {
                    pieces.push((block_handle(dev)?, 0, stat_bytes));
                }
            }
            let refs: Vec<(&Bytes, usize, usize)> =
                pieces.iter().map(|(b, off, len)| (b, *off, *len)).collect();
            let blob = face.dtoh_batch(&refs).await?;
            let mut off = 0usize;
            for (li, l) in pr.layers.iter().enumerate() {
                let rs = decode_u32(&blob, off, e, li, "res_slot")?;
                off += e * 4;
                let re = decode_u32(&blob, off, k, li, "res_expert")?;
                off += k * 4;
                let lu = decode_u32(&blob, off, k, li, "lastuse")?;
                off += k * 4;
                if l.state.stat.dev.is_some() {
                    // 设备 stat 回灌 host 镜像：read_hist/命中账/审计仍读 host 指针。
                    if l.state.stat.host != 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                blob.as_ptr().add(off),
                                l.state.stat.host as *mut u8,
                                stat_bytes,
                            );
                        }
                    }
                    off += stat_bytes;
                }
                snaps.push(AdaptiveSnap {
                    res_slot: rs,
                    res_expert: re,
                    lastuse: lu,
                    res_slot_b: dyn_b[li].0.clone(),
                    res_expert_b: dyn_b[li].1.clone(),
                });
            }
        }

        // 旧路 D2H 有读语义（先排空 COMPUTE）；新路 host-mapped 在轮末已可见。
        let Some(hist) = pr.read_hist() else {
            return Ok(0);
        };
        if hist.len() != pr.layers.len() || hist.iter().any(|h| h.len() != e) {
            return Err(ModelError::Msg(format!(
                "adaptive: hist 形状 {} 层 ≠ paged {} 层 / E {e}",
                hist.len(),
                pr.layers.len()
            )));
        }

        let decay_eff = cfg.decay;
        // ── ② decay + 差分（锁只覆盖纯 host 账，不跨 await）──
        let (heat, last_moves, frozen_was): (Vec<Vec<f32>>, Vec<Vec<u32>>, bool) = {
            let mut st = self
                .adaptive
                .lock()
                .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?;
            let shape_ok = st.heat.len() == hist.len()
                && st.heat.iter().zip(&hist).all(|(h, c)| h.len() == c.len());
            if !shape_ok {
                st.heat = hist
                    .iter()
                    .map(|row| row.iter().map(|&x| x as f32).collect())
                    .collect();
                st.prev = hist.clone();
            } else {
                for (li, row) in hist.iter().enumerate() {
                    for (ei, &cur) in row.iter().enumerate() {
                        let delta = cur.saturating_sub(st.prev[li][ei]) as f32;
                        st.heat[li][ei] = st.heat[li][ei] * decay_eff + delta;
                    }
                }
                st.prev = hist.clone();
            }
            let move_shape_ok =
                st.last_move.len() == hist.len() && st.last_move.iter().all(|row| row.len() == e);
            if !move_shape_ok {
                st.last_move = vec![vec![0u32; e]; hist.len()];
            }
            (st.heat.clone(), st.last_move.clone(), st.frozen)
        };

        // ── **可变槽预算（高卸载）**：全局 top-B 分配 ─────────────────────
        // 每层 bank 容量 cap=slots，总活跃预算 budget=layers×active_slots。
        // target = 全体 (层, expert) 按 heat 排名 top-B（每层 ≤cap；同热度
        // 优先保留当前 resident 防抖）。每拍只执行 gain 合格的跨层/层内配对
        // 换槽（1 add + 1 evict 保持总活跃 B），避免逐层固定 K 的 oracle 上限。
        if pr.spec.variable_slots() {
            let cap = pr.spec.slots;
            let n_layers = pr.layers.len();
            let budget = n_layers * pr.spec.active_slots;
            // 当前活跃集（过滤哨兵/越界）；同时建立每层 res_expert slot→expert。
            let mut resident = vec![vec![false; e]; n_layers];
            let mut active_slots: Vec<Vec<(usize, u32)>> = Vec::with_capacity(n_layers);
            for li in 0..n_layers {
                let mut row = Vec::new();
                for (slot, &ex) in snaps[li].res_expert.iter().enumerate() {
                    if (ex as usize) < e && snaps[li].res_slot[ex as usize] == slot as u32 {
                        resident[li][ex as usize] = true;
                        row.push((slot, ex));
                    }
                }
                active_slots.push(row);
            }
            // 全局 top-B（每层 cap）：同热度 resident 优先，再按 (li, e) 定序。
            // **不要全量 sort 10240 个候选**（每拍 ~1ms 主机税）：每层先
            // `select_nth` 取 top-cap（≤128），再全局 `select_nth` 取 top-budget。
            let mut cand: Vec<(f32, bool, usize, u32)> = Vec::with_capacity(n_layers * cap);
            for (li, row) in heat.iter().enumerate() {
                let mut lay: Vec<(f32, bool, u32)> = row
                    .iter()
                    .enumerate()
                    .filter(|(_, &h)| h.is_finite())
                    .map(|(x, &h)| (h, resident[li][x], x as u32))
                    .collect();
                if lay.len() > cap {
                    lay.select_nth_unstable_by(cap, |a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| b.1.cmp(&a.1))
                            .then_with(|| a.2.cmp(&b.2))
                    });
                    lay.truncate(cap);
                }
                for (h, res, x) in lay {
                    cand.push((h, res, li, x));
                }
            }
            if cand.len() > budget {
                cand.select_nth_unstable_by(budget, |a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                cand.truncate(budget);
            }
            let mut target = vec![vec![false; e]; n_layers];
            let mut taken = 0usize;
            for (_, _, li, x) in cand {
                if !target[li][x as usize] {
                    target[li][x as usize] = true;
                    taken += 1;
                }
            }
            if taken != budget {
                return Err(ModelError::Msg(format!(
                    "adaptive(global): 只能选出 {taken} 个目标槽 < 预算 {budget}"
                )));
            }
            // 全局放置缺口（热度质量）：锁住后不再每拍在 top-B 边界做 1~11
            // 个换槽 + face.sync；缺口回升 >3% 再解锁学习。
            let total_h: f64 = heat
                .iter()
                .flat_map(|r| r.iter())
                .filter(|x| x.is_finite())
                .map(|&x| x as f64)
                .sum();
            let cur_h: f64 = (0..n_layers)
                .map(|li| {
                    active_slots[li]
                        .iter()
                        .map(|&(_, ex)| heat[li][ex as usize] as f64)
                        .sum::<f64>()
                })
                .sum();
            let tgt_h: f64 = (0..n_layers)
                .map(|li| {
                    let row = &heat[li];
                    row.iter()
                        .enumerate()
                        .filter(|(x, _)| target[li][*x])
                        .map(|(_, &v)| v as f64)
                        .sum::<f64>()
                })
                .sum();
            let global_gap = if total_h > 0.0 {
                ((tgt_h - cur_h) / total_h).max(0.0)
            } else {
                0.0
            };
            if frozen_was {
                if global_gap <= ADAPT_GLOBAL_UNLOCK_GAP {
                    return Ok(0);
                }
                if let Ok(mut st) = self.adaptive.lock() {
                    st.frozen = false;
                    st.frozen_check_round = 0;
                    st.no_swap_ticks = 0;
                }
                owl_shared::log_info!(
                    "paged",
                    "adaptive(global): 解锁（全局放置缺口 {:.2}% > {:.2}%）",
                    global_gap * 100.0,
                    ADAPT_GLOBAL_UNLOCK_GAP * 100.0
                );
            } else if now_round >= ADAPT_GLOBAL_LOCK_MIN_ROUND
                && global_gap < ADAPT_GLOBAL_LOCK_GAP
            {
                if let Ok(mut st) = self.adaptive.lock() {
                    st.frozen = true;
                    st.frozen_check_round = now_round;
                }
                owl_shared::log_info!(
                    "paged",
                    "adaptive(global): 锁定放置（全局放置缺口 {:.2}% < {:.2}%，轮 {}）",
                    global_gap * 100.0,
                    ADAPT_GLOBAL_LOCK_GAP * 100.0,
                    now_round
                );
                return Ok(0);
            }
            // 每层按 target 做本地配对；余量进全局 adds/clears 池（跨层配对）。
            struct VOp {
                add_li: usize,
                add_slot: usize,
                hot: u32,
                evict: Option<(usize, usize, u32)>,
                gain: f32,
            }
            let mut ops: Vec<VOp> = Vec::new();
            let mut pand: Vec<(f32, usize, u32, usize)> = Vec::new();
            let mut pclr: Vec<(f32, usize, u32, usize)> = Vec::new();
            let mut total_heat = 0.0f64;
            let mut n_heat = 0usize;
            for row in &heat {
                for &h in row {
                    if h.is_finite() {
                        total_heat += h as f64;
                        n_heat += 1;
                    }
                }
            }
            let mean_heat = if n_heat > 0 { (total_heat / n_heat as f64) as f32 } else { 0.0 };
            let min_abs = 0.25 * cfg.min_gain.max(0.0) * mean_heat;
            let gain_req = cfg.min_gain.max(0.0);
            for li in 0..n_layers {
                let mut adds: Vec<(f32, u32)> = Vec::new();
                let mut removes: Vec<(f32, u32, usize)> = Vec::new();
                for x in 0..e {
                    if target[li][x] && !resident[li][x] {
                        adds.push((heat[li][x], x as u32));
                    }
                }
                for &(slot, ex) in &active_slots[li] {
                    if !target[li][ex as usize] {
                        removes.push((heat[li][ex as usize], ex, slot));
                    }
                }
                let mut free_slots: Vec<usize> = (0..cap)
                    .filter(|&slot| snaps[li].res_expert[slot] as usize >= e)
                    .collect();
                adds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
                removes.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                let npair = adds.len().min(removes.len());
                for i in 0..npair {
                    let (hh, hot) = adds[i];
                    let (hc, cold, slot) = removes[i];
                    ops.push(VOp {
                        add_li: li,
                        add_slot: slot,
                        hot,
                        evict: Some((li, slot, cold)),
                        gain: hh - hc,
                    });
                }
                for &(hh, hot) in adds.iter().skip(npair) {
                    let slot = free_slots.pop().ok_or_else(|| {
                        ModelError::Msg(format!(
                            "adaptive(global): 层 {li} 无空槽可放 expert {hot}（cap={cap}）"
                        ))
                    })?;
                    pand.push((hh, li, hot, slot));
                }
                for &(hc, cold, slot) in removes.iter().skip(npair) {
                    pclr.push((hc, li, cold, slot));
                }
            }
            pand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            pclr.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            let npair = pand.len().min(pclr.len());
            for i in 0..npair {
                let (hh, ali, hot, aslot) = pand[i];
                let (hc, eli, cold, eslot) = pclr[i];
                ops.push(VOp {
                    add_li: ali,
                    add_slot: aslot,
                    hot,
                    evict: Some((eli, eslot, cold)),
                    gain: hh - hc,
                });
            }
            // 收益/保护/冷却门：同 fixed select 的口径（target 边界不追噪声）。
            let recent = |li: usize, x: u32, win: u32| -> bool {
                let lm = last_moves.get(li).and_then(|r| r.get(x as usize)).copied().unwrap_or(0);
                lm != 0 && win > 0 && now_round.saturating_sub(lm) < win
            };
            ops.retain(|op| {
                let h = heat[op.add_li][op.hot as usize];
                let c = op
                    .evict
                    .as_ref()
                    .map(|&(el, _, cold)| heat[el][cold as usize])
                    .unwrap_or(0.0);
                if h <= 0.0 || h <= c * (1.0 + gain_req) || (h - c) <= min_abs {
                    return false;
                }
                if recent(op.add_li, op.hot, ADAPT_COOLDOWN_ROUNDS) {
                    return false;
                }
                if let Some((el, _, cold)) = op.evict {
                    if recent(el, cold, ADAPT_PROTECT_ROUNDS) {
                        return false;
                    }
                }
                true
            });
            ops.sort_by(|a, b| {
                b.gain.partial_cmp(&a.gain).unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.add_li.cmp(&b.add_li))
                    .then(a.add_slot.cmp(&b.add_slot))
            });
            let limit = if total > 0 { total } else { cap };
            ops.truncate(limit);
            if ops.is_empty() {
                let locked = {
                    let mut st = self
                        .adaptive
                        .lock()
                        .map_err(|_| ModelError::Msg("adaptive: host 热度账锁 poisoned".to_string()))?;
                    st.no_swap_ticks = st.no_swap_ticks.saturating_add(1);
                    if st.no_swap_ticks >= ADAPT_NO_SWAP_LOCK_TICKS && !st.frozen {
                        st.frozen = true;
                        st.frozen_check_round = now_round;
                        Some(st.no_swap_ticks)
                    } else {
                        None
                    }
                };
                if let Some(n) = locked {
                    owl_shared::log_info!(
                        "paged",
                        "adaptive(global): 无换槽锁定放置（连续 {n} 拍无合格换槽，轮 {now_round}）"
                    );
                }
                return Ok(0);
            }
            if let Ok(mut st) = self.adaptive.lock() {
                st.no_swap_ticks = 0;
            }
            // **ADAPT_LAG=2 预取**：新专家写入当前空槽（旧槽表仍服务本轮/下轮），
            // 到 due_round 才提交槽表；不再覆盖被换出槽 ⇒ 预取与旧表读取无数据竞争。
            let mut free_slots: Vec<Vec<usize>> = snaps
                .iter()
                .map(|sn| {
                    (0..cap)
                        .filter(|&slot| sn.res_expert[slot] as usize >= e)
                        .collect()
                })
                .collect();
            let mut chosen: Vec<VOp> = Vec::with_capacity(ops.len());
            for mut op in ops {
                let Some(slot) = free_slots[op.add_li].pop() else {
                    continue;
                };
                op.add_slot = slot;
                chosen.push(op);
            }
            if chosen.is_empty() {
                return Ok(0);
            }
            let mut new_re: Vec<Vec<u32>> = snaps.iter().map(|sn| sn.res_expert.clone()).collect();
            let mut new_rs: Vec<Vec<u32>> = snaps.iter().map(|sn| sn.res_slot.clone()).collect();
            let mut touched = vec![false; n_layers];
            let mut moves: Vec<(usize, u32)> = Vec::with_capacity(chosen.len() * 2);
            for op in &chosen {
                if let Some((el, eslot, cold)) = op.evict {
                    if new_re[el][eslot] != cold || new_rs[el][cold as usize] != eslot as u32 {
                        return Err(ModelError::Msg(format!(
                            "adaptive(global): 槽表失配 层 {el} slot {eslot} expect {cold}"
                        )));
                    }
                    new_re[el][eslot] = u32::MAX;
                    new_rs[el][cold as usize] = u32::MAX;
                    touched[el] = true;
                    moves.push((el, cold));
                }
                if new_re[op.add_li][op.add_slot] != u32::MAX {
                    return Err(ModelError::Msg(format!(
                        "adaptive(global): 层 {} 预取槽 {} 非空（={}）",
                        op.add_li, op.add_slot, new_re[op.add_li][op.add_slot]
                    )));
                }
                if new_rs[op.add_li][op.hot as usize] != u32::MAX {
                    return Err(ModelError::Msg(format!(
                        "adaptive(global): 层 {} expert {} 预取前仍在槽 {}",
                        op.add_li, op.hot, new_rs[op.add_li][op.hot as usize]
                    )));
                }
                new_rs[op.add_li][op.hot as usize] = op.add_slot as u32;
                new_re[op.add_li][op.add_slot] = op.hot;
                touched[op.add_li] = true;
                moves.push((op.add_li, op.hot));
            }
            let mut writes: Vec<(Bytes, usize, Vec<u8>)> = Vec::new();
            for li in 0..n_layers {
                if touched[li] {
                    writes.push((snaps[li].res_slot_b.clone(), 0, encode_u32(&new_rs[li])));
                    writes.push((
                        snaps[li].res_expert_b.clone(),
                        0,
                        encode_u32(&new_re[li]),
                    ));
                }
            }
            // DMA 源：从 add 层 host bank 的 hot expert 九段拷到该层空槽。
            let mut dma_srcs: Vec<(Bytes, usize, usize, usize)> = Vec::new();
            for op in &chosen {
                let (paged::PagedHost::Awq(h), paged::PagedSlot::Awq(s)) =
                    (&pr.layers[op.add_li].host, &pr.layers[op.add_li].slot)
                else {
                    return Err(ModelError::Msg(format!(
                        "adaptive(global): 层 {} 不是 AWQ host/slot",
                        op.add_li
                    )));
                };
                let cpu = h.cpu.ok_or_else(|| {
                    ModelError::Msg(format!("adaptive(global): 层 {} 缺 cpu 视图", op.add_li))
                })?;
                let handles = [
                    block_handle(&s.gate)?,
                    block_handle(&s.up)?,
                    block_handle(&s.down)?,
                    block_handle(&s.gate_scale)?,
                    block_handle(&s.up_scale)?,
                    block_handle(&s.down_scale)?,
                    block_handle(&s.gate_zp)?,
                    block_handle(&s.up_zp)?,
                    block_handle(&s.down_zp)?,
                ];
                let segs = cpu.expert_segments(op.hot as usize).map_err(|err| {
                    ModelError::Msg(format!(
                        "adaptive(global): 层 {} expert {}: {err}",
                        op.add_li, op.hot
                    ))
                })?;
                for (ix, seg) in segs.iter().enumerate() {
                    dma_srcs.push((
                        handles[ix].clone(),
                        op.add_slot * seg.len(),
                        seg.as_ptr() as usize,
                        seg.len(),
                    ));
                }
            }
            let drefs: Vec<(&Bytes, usize, &[u8])> = dma_srcs
                .iter()
                .map(|(b, off, ptr, len)| {
                    let src = unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) };
                    (b, *off, src)
                })
                .collect();
            face.htod_borrowed_batch_on(
                owl_iface::contract::UpStream::H2d,
                &drefs,
            )
            .await?;
            let swaps = chosen.len();
            let live: Vec<Vec<u32>> = new_re
                .iter()
                .map(|row| row.iter().copied().filter(|&x| (x as usize) < e).collect())
                .collect();
            if let Ok(mut st) = self.adaptive.lock() {
                st.pending = Some(PendingAdapt {
                    due_round: now_round + 2,
                    writes,
                    live,
                    slot_expert: if host_slot_shadow {
                        new_re
                    } else {
                        Vec::new()
                    },
                    moves,
                    move_round: now_round,
                    swaps,
                });
            }
            owl_shared::log_info!(
                "paged",
                "adaptive(global): 预取换入 {} expert（容量 {cap}/活跃预算 {}，跨层/层内配对，H2d 延迟 2 轮提交）",
                swaps,
                pr.spec.active_slots
            );
            return Ok(swaps);
        }

        // **放置缺口** = (理想 top-K 热度质量 − 当前驻留热度质量) / 总热度。
        let mut gap_sum = 0.0f64;
        let mut gap_layers = 0usize;
        for li in 0..pr.layers.len() {
            let row = &heat[li];
            let total_h: f64 = row
                .iter()
                .filter(|x| x.is_finite())
                .map(|&x| x as f64)
                .sum();
            if total_h <= 0.0 {
                continue;
            }
            let cur: f64 = snaps[li]
                .res_expert
                .iter()
                .filter_map(|&e| row.get(e as usize))
                .filter(|x| x.is_finite())
                .map(|&x| x as f64)
                .sum();
            let mut all: Vec<f32> = row.iter().copied().filter(|x| x.is_finite()).collect();
            all.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let ideal: f64 = all.iter().take(k.min(all.len())).map(|&x| x as f64).sum();
            gap_sum += ((ideal - cur) / total_h).max(0.0);
            gap_layers += 1;
        }
        let place_gap = if gap_layers > 0 {
            gap_sum / gap_layers as f64
        } else {
            0.0
        };
        if frozen_was {
            if place_gap <= ADAPT_UNLOCK_GAP {
                return Ok(0);
            }
            if let Ok(mut st) = self.adaptive.lock() {
                st.frozen = false;
                st.frozen_check_round = 0;
            }
            owl_shared::log_info!(
                "paged",
                "adaptive: 解锁（放置缺口 {:.2}% > {:.2}%）",
                place_gap * 100.0,
                ADAPT_UNLOCK_GAP * 100.0
            );
        } else if place_gap < ADAPT_LOCK_GAP {
            if let Ok(mut st) = self.adaptive.lock() {
                st.frozen = true;
                st.frozen_check_round = now_round;
            }
            owl_shared::log_info!(
                "paged",
                "adaptive: 锁定放置（放置缺口 {:.2}% < {:.2}%，轮 {}）",
                place_gap * 100.0,
                ADAPT_LOCK_GAP * 100.0,
                now_round
            );
            return Ok(0);
        }

        // ── ③ host 选 swap（目标 top-K 驻留集 + 保护/冷却；不碰设备）──
        let per_layer_cap = if total > 0 {
            cfg.swaps.min(total)
        } else {
            cfg.swaps
        };
        let mut plans: Vec<Vec<paged::ExpertSwap>> = (0..pr.layers.len())
            .map(|li| {
                paged::select_swaps(
                    &heat[li],
                    &snaps[li].res_expert,
                    &snaps[li].lastuse,
                    &last_moves[li],
                    now_round,
                    ADAPT_PROTECT_ROUNDS,
                    ADAPT_COOLDOWN_ROUNDS,
                    per_layer_cap,
                    cfg.min_gain,
                )
            })
            .collect();
        // **全局预算**（`swaps_total > 0`，对标 Strata 的 `--adapt-swaps 96`）：
        // 每层都挑满 `swaps` 会一次搬几百个（1.5 MiB/个）⇒ 一次重排几毫秒。
        // 按增益（hot−cold 的 decayed heat 差）全局排队，只取前 `swaps_total`。
        if total > 0 {
            let mut cand: Vec<(f32, usize, paged::ExpertSwap)> = Vec::new();
            for (li, sws) in plans.iter().enumerate() {
                for sw in sws {
                    let gain = heat[li][sw.hot as usize] - heat[li][sw.cold as usize];
                    cand.push((gain, li, *sw));
                }
            }
            cand.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.slot.cmp(&b.2.slot))
            });
            cand.truncate(total);
            for p in plans.iter_mut() {
                p.clear();
            }
            for (_, li, sw) in cand {
                plans[li].push(sw);
            }
        }
        let mut swapped = 0usize;
        let mut writes: Vec<(Bytes, usize, Vec<u8>)> = Vec::new();
        let mut roots: Vec<TensorOps> = Vec::new();
        // **DMA 直搬快路**（2026-12-15）：host 九段是 cudaHostAlloc 的 pinned
        // 连续区，`copy_awq` 核用 SM 读 UVA 实测只有 ~4 GB/s（PCIe 6.45GB/s
        // 的 63%）；adaptive 换槽每次 decode 可搬 1~3 GiB ⇒ copy 核占解码墙钟
        // 48%。对 CPU 视图可用的 AWQ 层改走 `htod_borrowed_batch`（memcpyHtoD
        // 从 pinned 直发；源地址在模型宿主 bank 生命周期内常驻 ⇒ 无需同步）。
        // 无 CPU 视图的夹具/非 AWQ 档保留原 copy 核回退。
        let use_dma = plans
            .iter()
            .enumerate()
            .filter(|(_, sws)| !sws.is_empty())
            .all(|(li, _)| {
                matches!(
                    &pr.layers[li].host,
                    paged::PagedHost::Awq(h) if h.cpu.is_some()
                ) && matches!(&pr.layers[li].slot, paged::PagedSlot::Awq(_))
            });
        let mut dma_srcs: Vec<(Bytes, usize, usize, usize)> = Vec::new();
        let dep = TensorOps::from_host(Dtype::F16, vec![1, 1], &[0u8; 2]);
        for (li, sws) in plans.iter().enumerate() {
            if sws.is_empty() {
                continue;
            }
            let snap = &mut snaps[li];
            let mut plan_u32: Vec<u32> = Vec::with_capacity(sws.len() * 2);
            let mut layer_pairs: Vec<(usize, usize)> = Vec::with_capacity(sws.len());
            for sw in sws {
                let slot = sw.slot as usize;
                let cold = sw.cold as usize;
                let hot = sw.hot as usize;
                if slot >= k || cold >= e || hot >= e {
                    return Err(ModelError::Msg(format!(
                        "adaptive: 层 {li} swap 越界 hot={hot} cold={cold} slot={slot}"
                    )));
                }
                // 读回后到搬页前没有其他读者；失配 = 账已脏，响亮拒。
                if snap.res_expert[slot] != sw.cold || snap.res_slot[cold] as usize != slot {
                    return Err(ModelError::Msg(format!(
                        "adaptive: 层 {li} 槽表不一致 slot={slot} expect={} got={} res_slot[cold]={}",
                        sw.cold, snap.res_expert[slot], snap.res_slot[cold]
                    )));
                }
                snap.res_slot[hot] = sw.slot;
                snap.res_slot[cold] = u32::MAX;
                snap.res_expert[slot] = sw.hot;
                plan_u32.push(sw.hot);
                plan_u32.push(sw.slot);
                layer_pairs.push((hot, slot));
            }
            writes.push((snap.res_slot_b.clone(), 0, encode_u32(&snap.res_slot)));
            writes.push((snap.res_expert_b.clone(), 0, encode_u32(&snap.res_expert)));
            if use_dma {
                let (paged::PagedHost::Awq(h), paged::PagedSlot::Awq(s)) =
                    (&pr.layers[li].host, &pr.layers[li].slot)
                else {
                    return Err(ModelError::Msg(format!(
                        "adaptive DMA: 层 {li} 不是 AWQ host/slot（use_dma 判据失守）"
                    )));
                };
                let cpu = h
                    .cpu
                    .ok_or_else(|| ModelError::Msg(format!("adaptive DMA: 层 {li} 缺 cpu 视图")))?;
                let handles = [
                    block_handle(&s.gate)?,
                    block_handle(&s.up)?,
                    block_handle(&s.down)?,
                    block_handle(&s.gate_scale)?,
                    block_handle(&s.up_scale)?,
                    block_handle(&s.down_scale)?,
                    block_handle(&s.gate_zp)?,
                    block_handle(&s.up_zp)?,
                    block_handle(&s.down_zp)?,
                ];
                for (hot, slot) in layer_pairs {
                    let segs = cpu.expert_segments(hot).map_err(|err| {
                        ModelError::Msg(format!("adaptive DMA: 层 {li} expert {hot}: {err}"))
                    })?;
                    for (ix, seg) in segs.iter().enumerate() {
                        dma_srcs.push((
                            handles[ix].clone(),
                            slot * seg.len(),
                            seg.as_ptr() as usize,
                            seg.len(),
                        ));
                    }
                }
            } else {
                let plan_b = encode_u32(&plan_u32);
                let plan_t = TensorOps::from_host(Dtype::U32, vec![plan_u32.len()], &plan_b);
                let cnt_t =
                    TensorOps::from_host(Dtype::U32, vec![1], &(sws.len() as u32).to_le_bytes());
                roots.push(paged::copy_awq_from_plan(
                    &pr.spec,
                    &moe,
                    &pr.layers[li],
                    &plan_t,
                    &cnt_t,
                    &dep,
                    sws.len(),
                ));
            }
            swapped += sws.len();
        }
        if swapped == 0 {
            owl_shared::log_info!(
                "paged",
                "adaptive: 0 swaps（候选 {}，hist 已更新；gain≥{:.2} decay={:.2}）",
                plans.iter().map(Vec::len).sum::<usize>(),
                cfg.min_gain,
                cfg.decay
            );
            return Ok(0);
        }

        // ── ④ H2D 表 + 搬页（同 COMPUTE 流；下一轮 forward 天然在后）──
        let wrefs: Vec<(&Bytes, usize, &[u8])> = writes
            .iter()
            .map(|(b, o, d)| (b, *o, d.as_slice()))
            .collect();
        face.htod_batch(&wrefs).await?;
        if use_dma {
            // SAFETY：ptr 指向本模型 pinned host bank（`AwqHostPtrs` 契约：
            // 进程/模型生命周期常驻），且 `htod_borrowed_batch` 只把指针交给
            // 服务端在 STREAM_COMPUTE 上 memcpyHtoD；下一次 sync 前始终有效。
            let drefs: Vec<(&Bytes, usize, &[u8])> = dma_srcs
                .iter()
                .map(|(b, off, ptr, len)| {
                    let src = unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) };
                    (b, *off, src)
                })
                .collect();
            face.htod_borrowed_batch(&drefs).await?;
        } else {
            let rrefs: Vec<&TensorOps> = roots.iter().collect();
            crate::interpreters::eval_ops_multi_scoped_env(&rrefs, face, env, tp).await?;
        }
        // 不在 host 侧等 swap 落地（Strata ADAPT_LAG 思路）：槽表与权重拷贝
        // 已入队 COMPUTE 流，下一轮图同流 FIFO 自然排在其后；host 立即返回。
        // 借用的源是常驻 pinned host bank / 命令池 staging，由服务端保活。
        // **实时镜刷新 + 保护/冷却账更新**（槽表已落）。
        if let Ok(mut st) = self.adaptive.lock() {
            st.live = snaps.iter().map(|s| s.res_expert.clone()).collect();
            for (li, sws) in plans.iter().enumerate() {
                for sw in sws {
                    if let (Some(row), Some(hot)) =
                        (st.last_move.get_mut(li), Some(sw.hot as usize))
                    {
                        if hot < row.len() {
                            row[hot] = now_round;
                        }
                        if (sw.cold as usize) < row.len() {
                            row[sw.cold as usize] = now_round;
                        }
                    }
                }
            }
        }
        owl_shared::log_info!(
            "paged",
            "adaptive: 重排换入 {swapped} 个 expert（{} 层，每层≤{}，全局预算 {}，gain≥{:.2}，decay={:.2}）",
            plans.iter().filter(|p| !p.is_empty()).count(),
            cfg.swaps,
            cfg.swaps_total,
            cfg.min_gain,
            cfg.decay
        );
        Ok(swapped)
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// 本段首层的**绝对层号**（单卡/TP 恒 0；PP 末段 = 切点）。
    pub fn layer_base(&self) -> usize {
        self.layer_base
    }

    /// 段角色（`Whole` / `First` / `Last`）。
    pub fn stage_role(&self) -> StageRole {
        self.role
    }

    /// MTP 草稿块号（`blk.{mtp_layer}`；仅末段/整模在场时有意义）。
    pub fn mtp_layer_index(&self) -> usize {
        self.layer_base + self.layers.len()
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// PLE 注入点（0-based；`None` = 本档无 PLE）。
    pub fn ple_layer(&self) -> Option<usize> {
        self.ple_layer
    }

    /// QSA indexer 的 `(idx_dim, compress, budget)`（全部 full 层同源；
    /// 无 QSA 层时返回 0 —— 调用方按 `n_qsa_layers` 判空）。
    pub fn qsa_indexer_dim(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| l.qsa_indexer_cfg())
            .map(|c| c.dim)
            .unwrap_or(0)
    }

    pub fn qsa_indexer_compress(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| l.qsa_indexer_cfg())
            .map(|c| c.compress)
            .unwrap_or(0)
    }

    pub fn qsa_indexer_budget(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| l.qsa_indexer_cfg())
            .map(|c| c.budget)
            .unwrap_or(0)
    }

    /// PLE 层（容器；权重装载/诊断用）。
    pub fn ple(&self) -> Option<&PleLayer> {
        self.ple.as_ref()
    }

    pub fn logits_vocab(&self) -> usize {
        self.embed.head_vocab()
    }

    /// 当前不能进入生产执行的原因；空 = 可执行。
    pub fn blockers(&self) -> Vec<String> {
        let mut out = Vec::new();
        // PLE 的引擎输入已在基线分支接上（原 blocker 由上游删除）；
        // paged 档的运行时 attach 是本分支新增的门。
        if self.paged_spec().is_some() && self.paged.is_none() {
            out.push("Paged Experts：host store / K 槽 / 驻留状态未 attach".to_string());
        }
        if self
            .layers
            .iter()
            .any(Qwen4DecoderLayer::mixer_is_placeholder)
        {
            out.push("QSA 仍是 Attention 形状占位（indexer/sparse mask 未接）".to_string());
        }
        if self.layers.iter().any(|l| !l.ffn_wired()) {
            out.push(
                "SparseMoe bank 几何不满足 grouped FP8（hidden/inter 需 128 整倍）".to_string(),
            );
        }
        out
    }

    pub fn is_executable(&self) -> bool {
        self.blockers().is_empty()
    }

    fn layer_ctx<'a>(&self, ctx: &'a ForwardCtx<'a>, kvi: usize, gi: usize) -> ForwardCtx<'a> {
        ForwardCtx {
            hc: None,
            tokens: ctx.tokens,
            kind: ctx.kind,
            pos: ctx.pos,
            kv: ctx.kvs.and_then(|s| s.get(kvi)),
            rope: ctx.rope,
            rope_alt: ctx.rope_alt.clone(),
            gdn: ctx.gdns.and_then(|s| s.get(gi)),
            gdn_out: ctx.gdns_out.and_then(|s| s.get(gi)),
            kvs: None,
            gdns: None,
            gdns_out: None,
            kv_slots: ctx.kv_slots,
            kv_lens: ctx.kv_lens,
            gdn_slot: ctx.gdn_slot,
            ctx_base: ctx.ctx_base,
            fi_plan_ctx: ctx.fi_plan_ctx,
            fi: ctx.fi,
            fi_kvi: kvi,
            seq_cu: ctx.seq_cu,
            gdn_tap: ctx.gdn_tap.clone(),
            env: ctx.env,
            trace_gate: ctx.trace_gate,
            gdn_slot_host: ctx.gdn_slot_host,
            gdn_tables: ctx.gdn_tables,
            ple: ctx.ple,
            qsa_kvs: None,
            qsa_tables: ctx.qsa_tables,
            qsa_cache: ctx.qsa_kvs.and_then(|s| s.get(kvi)),
            qsa_spec_cand: ctx.qsa_spec_cand,
            ts_buf: ctx.ts_buf.clone(),
            attn_v2: ctx.attn_v2.clone(),
            prefill_split: ctx.prefill_split.clone(),
            v2_bt8: ctx.v2_bt8,
            xqa: ctx.xqa.clone(),
            vlm_image: ctx.vlm_image,
            vlm_rope: ctx.vlm_rope,
            q_sink: ctx.q_sink,
            paged: None,
            gguf_q8: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// VLM 图像 token 注入（与 HF `masked_scatter` 同位：**embed 之后 /
    /// 4 流复制之前**）。`ctx.vlm_image = None` ⇒ 原地返回（纯文本路径
    /// 零节点零开销）。塔输出行号由 `VlmInputs::idx` 给（-1 = 文本）。
    fn vlm_inject(&self, xs: TensorOps, ctx: &ForwardCtx) -> TensorOps {
        match ctx.vlm_image {
            Some(inj) => xs.image_scatter(inj.merged, inj.idx).tag("vlm_image"),
            None => xs,
        }
    }

    /// 4-stream 主干：PLE 档从 `ctx.ple` 取运行时输入（引擎每步填）；
    /// 缺输入时在注入点**毒化**（不静默跳过）。
    pub fn forward_streams(&self, ids: &TensorOps, ctx: &ForwardCtx) -> Vec<TensorOps> {
        let run = ctx.ple;
        self.forward_streams_ple(ids, ctx, run)
    }

    /// 4-stream 主干 + **PLE 注入**（引擎每步给 `emb/state/slots`）。
    pub fn forward_streams_with_ple(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        ple: &PleRun,
    ) -> Vec<TensorOps> {
        self.forward_streams_ple(ids, ctx, Some(ple))
    }

    fn forward_streams_ple(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        ple: Option<&PleRun>,
    ) -> Vec<TensorOps> {
        self.forward_streams_ple_taps(ids, ctx, ple, &[]).0
    }

    /// **段入口（PP）**：从 4 条 HC 流继续（不跑 embed）。
    ///
    /// `hc` 必须是**本段首层期望的输入**（`hc_count` 条 `[T, hidden]`，
    /// 与上一段末端逐位同源）。语义与 `forward_streams` 的唯一差别 =
    /// 起点：那边从 `ids` 查表 + 复制 4 条流，这边直接吃上一段的结果。
    pub fn forward_streams_from_hc(&self, hc: &[TensorOps], ctx: &ForwardCtx) -> Vec<TensorOps> {
        self.forward_streams_ple_taps_from_hc(hc, ctx, ctx.ple, &[])
            .0
    }

    /// 4-stream 主干 + 可选 DFlash2 taps。
    ///
    /// 口径 = **第 k+1 层的 `attn_hc.mix` 输出**（`attn.mixed`，本层 sub-block 的
    /// 单流输入）；附带的 `TAP_FROM_ATTN_MIX = false` 分支是旧“4 流均值”口径，
    /// 只留作可重复的负结果对比（定论见 [`TAP_FROM_ATTN_MIX`] 注释）。
    fn forward_streams_ple_taps(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        ple: Option<&PleRun>,
        tap_ids: &[usize],
    ) -> (Vec<TensorOps>, Vec<TensorOps>) {
        // **段入口（PP）**：ctx.hc 在场 ⇒ 从上一段的 4 条流继续（不跑 embed）。
        if let Some(hc) = ctx.hc {
            if hc.len() != self.hc {
                let poisoned = TensorOps::poisoned(
                    Dtype::F16,
                    vec![ctx.tokens, self.hidden],
                    format!(
                        "Qwen4Model: 段入口收到 {} 条 HC 流（应为 {}）",
                        hc.len(),
                        self.hc
                    ),
                );
                return (vec![poisoned; self.hc], Vec::new());
            }
            return self.forward_streams_ple_taps_body(hc.to_vec(), ctx, ple, tap_ids);
        }
        let emb = self.embed.forward(ids, ctx).tag("embed");
        let emb = self.vlm_inject(emb, ctx);
        // HF：hidden_states.repeat(1, 1, hc_count) —— 初始 4 条流内容相同。
        let streams: Vec<TensorOps> = (0..self.hc).map(|_| emb.clone()).collect();
        self.forward_streams_ple_taps_body(streams, ctx, ple, tap_ids)
    }

    /// 段入口版（`hc` = 上一段末端；形状/条数在这里判死）。
    fn forward_streams_ple_taps_from_hc(
        &self,
        hc: &[TensorOps],
        ctx: &ForwardCtx,
        ple: Option<&PleRun>,
        tap_ids: &[usize],
    ) -> (Vec<TensorOps>, Vec<TensorOps>) {
        if hc.len() != self.hc {
            let poisoned = TensorOps::poisoned(
                Dtype::F16,
                vec![ctx.tokens, self.hidden],
                format!(
                    "Qwen4Model: 段入口收到 {} 条 HC 流（应为 {}；PP 段间载荷接错）",
                    hc.len(),
                    self.hc
                ),
            );
            return (vec![poisoned; self.hc], Vec::new());
        }
        self.forward_streams_ple_taps_body(hc.to_vec(), ctx, ple, tap_ids)
    }

    fn forward_streams_ple_taps_body(
        &self,
        mut streams: Vec<TensorOps>,
        ctx: &ForwardCtx,
        ple: Option<&PleRun>,
        tap_ids: &[usize],
    ) -> (Vec<TensorOps>, Vec<TensorOps>) {
        let mut taps: Vec<Option<TensorOps>> = (0..tap_ids.len()).map(|_| None).collect();
        let (mut kvi, mut gi) = (0usize, 0usize);
        for (li, layer) in self.layers.iter().enumerate() {
            let mut sub = self.layer_ctx(ctx, kvi, gi);
            if let Some(pr) = self.paged.as_ref() {
                sub.paged = pr.layers.get(li);
            }
            let (next_streams, mixed) = layer.forward_streams_mixed(&streams, &sub);
            streams = next_streams;
            // tap（attn_mix 口径）：id `k` 在第 `k+1` 层取（li ≥ 1）。
            if TAP_FROM_ATTN_MIX && li >= 1 {
                if let Some(pos) = tap_ids.iter().position(|id| *id + 1 == li) {
                    taps[pos] = Some(match mixed {
                        Some(m) => m.tag(format!("L{li}.mix")),
                        None => TensorOps::poisoned(
                            Dtype::F16,
                            vec![ctx.tokens, self.hidden],
                            format!("Qwen4Model: tap L{} 的 attn_mix 缺失", li - 1),
                        ),
                    });
                }
            }
            // 诊断探针：`100+li` = **注入前**的四流之和（定位"注入本身"是否产
            // 非有限；L4 定谳用：曾据此把 rank 差异钉在 conv 支路上）。
            if let Some(pos) = tap_ids.iter().position(|&v| v == 100 + li) {
                let mut acc = streams[0].add(&streams[1]);
                acc = acc.add(&streams[2]);
                acc = acc.add(&streams[3]);
                taps[pos] = Some(acc.tag(format!("pre{li}")));
            }
            // PLE：在该层**之后**注入（官方 `ple_layer_ids=[2]` ⇒ 下标 1）。
            if Some(li) == self.ple_layer {
                streams = match (ple, self.ple.as_ref()) {
                    (Some(run), Some(pl)) => ple_seam::seam::inject(
                        pl,
                        &streams,
                        run,
                        self.hidden,
                        ctx.kind,
                        ctx.tokens,
                    ),
                    (None, _) => (0..streams.len().max(1))
                        .map(|_| {
                            TensorOps::poisoned(
                                Dtype::F16,
                                vec![ctx.tokens, self.hidden],
                                format!("Qwen4Model: 第 {li} 层后需要 PLE 注入，但调用方没给 emb/state/slots"),
                            )
                        })
                        .collect(),
                    (Some(_), None) => (0..streams.len().max(1))
                        .map(|_| {
                            TensorOps::poisoned(
                                Dtype::F16,
                                vec![ctx.tokens, self.hidden],
                                "Qwen4Model: 传了 PLE 输入，但本模型没有 PLE 层".to_string(),
                            )
                        })
                        .collect(),
                };
            }
            let tag = format!("L{li}.{}", if layer.is_full() { "qsa" } else { "gdn" });
            streams = streams.into_iter().map(|s| s.tag(tag.clone())).collect();
            if !TAP_FROM_ATTN_MIX {
                if let Some(pos) = tap_ids.iter().position(|id| *id == li) {
                    taps[pos] = Some(mean_hc_streams(&streams, self.hidden, li));
                }
            }
            if layer.is_full() {
                kvi += 1;
            } else {
                gi += 1;
            }
        }
        // **P0 诊断：miss 专家的行数分布**（`plan` 直接写进 host-mapped 统计块，
        // 这里纯 host 读，不 dtoh 不同步）。只在前填报、且只报"行数 ≤ 26"这一档
        // —— 那是 CPU 腿的盈亏平衡点（搬页 195 µs/专家 vs 7.5 µs/行）。
        if let Some(pr) = self.paged.as_ref() {
            if ctx.tokens >= 2 {
                if let Some((n_miss, rows_miss, per)) = pr.read_stat() {
                    let (_, n_cpu, rows_cpu) = per[2]; // th = 26
                    if rows_miss > 0 {
                        owl_shared::log_info!(
                            "paged",
                            "miss 分布: {} 专家 / {} 行（{} token）｜≤26 行: {} 专家 / {} 行 = {:.1}% 行",
                            n_miss,
                            rows_miss,
                            ctx.tokens,
                            n_cpu,
                            rows_cpu,
                            rows_cpu as f64 / rows_miss as f64 * 100.0
                        );
                    }
                }
            }
        }
        let taps = taps
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                t.unwrap_or_else(|| {
                    TensorOps::poisoned(
                        Dtype::F16,
                        vec![ctx.tokens, self.hidden],
                        format!(
                            "Qwen4Model: DFlash2 tap[{i}] id={} 超出层范围（共 {} 层）",
                            tap_ids[i],
                            self.layers.len()
                        ),
                    )
                })
            })
            .collect();
        (streams, taps)
    }

    /// 最终 HC 混合（其 `hc_norm` 就是检查点的最终 norm，pre-lm_head）。
    pub fn last_hidden(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let streams = self.forward_streams(ids, ctx);
        self.final_hidden_from_streams(&streams, ctx.tokens, ctx)
    }

    /// **挂 MTP 的专家 PagedRuntime**（AWQ 档：`mtp.layers.0.mlp.experts.*` 的 K=E bank）。
    ///
    /// 与主干的 `attach_paged` 分开：MTP 的 bank 是**第二份**（不同前缀、1 层），
    /// 由引擎在 `attach_paged` 之后单独建、单独挂。
    pub fn attach_mtp_paged(
        &mut self,
        rt: crate::layers::qwen4::moe::paged::PagedRuntime,
    ) -> Result<(), ModelError> {
        let mtp = self.mtp.as_mut().ok_or_else(|| {
            ModelError::Msg(
                "Qwen4Model::attach_mtp_paged: 模型未建 MTP 头（装载时 ctx.mtp=false）".into(),
            )
        })?;
        mtp.attach_paged(rt)
    }

    /// **MTP 声明的专家档**（`build_mtp_with` 时给的那份；None = 非 paged 档）。
    pub fn mtp_paged_spec(&self) -> Option<crate::layers::qwen4::moe::paged::PagedSpec> {
        self.mtp.as_ref().and_then(|m| m.paged_spec())
    }

    /// **MTP 的 `h` 出口**（2026-12-13 W19；llama.cpp `t_h_nextn`）：
    /// 末层 4-stream 残差在 **final mixer 之前** 展平成 `[T, hc*H]`
    /// （stream-major：`h[t, c*H + i] = stream_c[t, i]`）。
    ///
    /// 为什么不能用 `taps`：DFlash2 的 taps 是**单流**（第 k+1 层 `attn_hc.mix` 输出，
    /// 每 tap 一张 `[T,H]`），而 MTP 的 `hnorm` 要逐 stream 各自归一后再拼
    /// （`graph_mtp` 的硬事实）—— 单流会把 4 条流的信息压成 1 条，数值全错。
    ///
    /// 返回 `(last_hidden, h_hc)`：第一个与 [`Self::last_hidden`] 逐位相同
    /// （同一条前向的两个出口），第二个是 MTP 的输入。
    pub fn last_hidden_with_mtp_h(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
    ) -> (TensorOps, TensorOps) {
        let streams = self.forward_streams(ids, ctx);
        self.last_hidden_with_mtp_h_from_streams(streams, ctx)
    }

    /// **段入口版**（PP 末段）：从上一段的 4 条流起，返回同样的两个出口。
    pub fn last_hidden_with_mtp_h_from_hc(
        &self,
        hc: &[TensorOps],
        ctx: &ForwardCtx,
    ) -> (TensorOps, TensorOps) {
        let streams = self.forward_streams_from_hc(hc, ctx);
        self.last_hidden_with_mtp_h_from_streams(streams, ctx)
    }

    fn last_hidden_with_mtp_h_from_streams(
        &self,
        streams: Vec<TensorOps>,
        ctx: &ForwardCtx,
    ) -> (TensorOps, TensorOps) {
        let last = self.final_hidden_from_streams(&streams, ctx.tokens, ctx);
        let refs: Vec<&TensorOps> = streams.iter().collect();
        let h = crate::layers::concat_cols(&refs, ctx.tokens, self.hidden).tag("mtp_h");
        (last, h)
    }

    /// **MTP 两出口 + 层间 tap（诊断面；2026-12-16 NaN 上游定位）**：
    ///
    /// 与 [`Self::last_hidden_with_mtp_h`] 是**同一条前向**（embed → 层循环 →
    /// 两个出口），只是额外把 `tap_ids` 的层输出也交出来。存在的理由：NaN 的
    /// 注入点只能在**生产那条求值**上定位 —— `tapped_hidden`/`prefill_bisect`
    /// 是另一条求值路径（单根 concat），实测在同 geometry 下干净，拿它当证据
    /// 会误判（施工单 §7.21）。
    ///
    /// tap 口径与 DFlash2 完全一致（`forward_streams_ple_taps`），所以
    /// `last`/`mtp_h` 与生产档**逐位同源**；tap id 越界/跳序由层循环内的
    /// poison 报错（不静默取隔壁层）。
    pub fn last_hidden_with_mtp_h_taps(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        tap_ids: &[usize],
    ) -> (TensorOps, TensorOps, Vec<TensorOps>) {
        let (streams, taps) = self.forward_streams_ple_taps(ids, ctx, ctx.ple, tap_ids);
        let last = self.final_hidden_from_streams(&streams, ctx.tokens, ctx);
        let refs: Vec<&TensorOps> = streams.iter().collect();
        let h = crate::layers::concat_cols(&refs, ctx.tokens, self.hidden).tag("mtp_h");
        (last, h, taps)
    }

    /// **末段出口（PP）**：4 条流 → final HC 混合后的 hidden（lm_head 之前）。
    pub fn hidden_from_hc_streams(&self, hc: &[TensorOps], ctx: &ForwardCtx) -> TensorOps {
        self.final_hidden_from_streams(hc, ctx.tokens, ctx)
    }

    fn final_hidden_from_streams(
        &self,
        streams: &[TensorOps],
        tokens: usize,
        ctx: &ForwardCtx,
    ) -> TensorOps {
        let mixed = self.final_hc.mix(streams, ctx);
        if mixed.injection.is_some() {
            return TensorOps::poisoned(
                mixed.mixed.dtype,
                vec![tokens, self.hidden],
                "Qwen4Model: final HC 不应有 injection（角色构造错误）",
            );
        }
        // Qwen4 没有独立的 final norm：最终 `hyper_connection_mixer.hc_norm`
        // 已在 `mix` 内完成归一化（官方索引也没有 `model.language_model.norm`）。
        mixed.mixed.tag("final_hc")
    }

    fn tapped_hidden_impl(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        tap_ids: &[usize],
    ) -> (TensorOps, Vec<TensorOps>) {
        if tap_ids.is_empty() {
            return (self.last_hidden(ids, ctx), Vec::new());
        }
        // **层切档未接 tap 跨界**（M6）：宁可毒化，也不能把绝对 id 当局部
        // 下标取到「隔壁段」的层输出（那是静默错值）。
        if self.role != StageRole::Whole {
            return (
                TensorOps::poisoned(
                    Dtype::F16,
                    vec![ctx.tokens, self.hidden],
                    "Qwen4Model: layer split 档的 DFlash2 taps 未接线（M6；请关 DFlash2）"
                        .to_string(),
                ),
                (0..tap_ids.len())
                    .map(|i| {
                        TensorOps::poisoned(
                            Dtype::F16,
                            vec![ctx.tokens, self.hidden],
                            format!("Qwen4Model: layer split tap[{i}] 未接线（M6）"),
                        )
                    })
                    .collect(),
            );
        }
        let invalid = tap_ids.iter().any(|id| *id >= self.layers.len())
            || tap_ids.windows(2).any(|w| w[0] >= w[1]);
        if invalid {
            return (
                TensorOps::poisoned(
                    Dtype::F16,
                    vec![ctx.tokens, self.hidden],
                    format!(
                        "Qwen4Model: DFlash2 taps {tap_ids:?} 必须严格升序且在 [0,{}) 内",
                        self.layers.len()
                    ),
                ),
                Vec::new(),
            );
        }
        let blockers = self.blockers();
        if !blockers.is_empty() {
            return (
                TensorOps::poisoned(
                    Dtype::F16,
                    vec![ctx.tokens, self.hidden],
                    format!(
                        "Qwen4Model 未接线，拒绝 DFlash2 taps：{}",
                        blockers.join("；")
                    ),
                ),
                Vec::new(),
            );
        }
        let (streams, taps) = self.forward_streams_ple_taps(ids, ctx, ctx.ple, tap_ids);
        {
            // 一次性 boot 标记：tap 口径必须可观测（错口径 = AL 静默塌陷）。
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                owl_shared::log_info!(
                    "boot",
                    "DFlash2 tap 口径 = {}（ids={:?}）",
                    if TAP_FROM_ATTN_MIX {
                        "attn_mix(第 k+1 层 sub-block 输入)"
                    } else {
                        "stream_mean(第 k 层输出 4 流均值)"
                    },
                    tap_ids
                );
            });
        }
        let last = self.final_hidden_from_streams(&streams, ctx.tokens, ctx);
        (last, taps)
    }
}

impl Module for Qwen4Model {
    fn forward(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let blockers = self.blockers();
        if !blockers.is_empty() {
            return TensorOps::poisoned(
                Dtype::F16,
                vec![ctx.tokens, self.logits_vocab()],
                format!("Qwen4Model 未接线，拒绝执行：{}", blockers.join("；")),
            );
        }
        let last = self.last_hidden(ids, ctx);
        self.embed
            .lm_head_matmul(&last, &ctx.env.gguf)
            .tag("logits")
    }
}

impl CausalModel for Qwen4Model {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn gdn_fold_replay3(&self) -> bool {
        self.layers
            .iter()
            .find_map(|l| l.gdn_mixer())
            .is_some_and(|n| n.fold_replay3())
    }

    fn fold_group4(&self) -> bool {
        let mut dims: Option<(usize, usize, usize, usize)> = None;
        let mut any = false;
        for layer in &self.layers {
            let Some(net) = layer.gdn_mixer() else {
                continue;
            };
            let Some(d) = net.fold_group_dims() else {
                return false;
            };
            match dims {
                None => dims = Some(d),
                Some(x) if x != d => return false,
                _ => {}
            }
            any = true;
        }
        any
    }

    fn embed(&self) -> &Embedding {
        &self.embed
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn vocab_size(&self) -> usize {
        Qwen4Model::vocab_size(self)
    }

    fn logits_vocab(&self) -> usize {
        Qwen4Model::logits_vocab(self)
    }

    fn forward(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        Module::forward(self, ids, ctx)
    }

    fn log_expert_cache_diag(&self) -> Result<(), ModelError> {
        let Some(pr) = self.paged.as_ref() else {
            return Ok(());
        };
        // **实时命中账**（2026-12-19；零 D2H）：plan 轻路把"本轮 distinct 路由
        // 专家的 hit/miss"累计在 host-mapped `stat[14]/[15]`。turn 末打一行，
        // 用来把"档不对"与"驻留表和路由对不上"分开。
        // **逐层命中率**（2026-12-19）：只打 4 个代表层，用来看"档的层对齐"
        let per: Vec<String> = [0usize, 13, 26, 39]
            .iter()
            .filter_map(|&l| {
                pr.read_hit_counts_layer(l)
                    .map(|(h, m)| format!("L{l}={:.0}%", h as f64 / (h + m) as f64 * 100.0))
            })
            .collect();
        if !per.is_empty() {
            owl_shared::log_info!("paged", "[hit-layers] {}", per.join(" "));
        }
        if let Some((hit, miss)) = pr.read_hit_counts() {
            let tot = (hit + miss) as f64;
            owl_shared::log_info!(
                "paged",
                "[hit-rt] 累计 distinct 路由专家 hit={hit} miss={miss} ⇒ 实测命中率 {:.1}%",
                hit as f64 / tot * 100.0
            );
        }
        let Some(hist) = pr.read_hist() else {
            return Ok(());
        };
        // **实时驻留表**（2026-12-19）：重排会换槽 ⇒ 装载期 `placement` 只在
        // 第一个 turn 前是真的。镜像由 `rebalance_expert_cache` 每次落表后刷新。
        let live: Vec<Vec<u32>> = self
            .adaptive
            .lock()
            .map(|st| st.live.clone())
            .unwrap_or_default();
        let placed = |li: usize| -> Option<&[u32]> {
            live.get(li)
                .filter(|p| !p.is_empty())
                .map(|p| p.as_slice())
                .or_else(|| pr.placement.get(li).map(|p| p.as_slice()))
        };
        // **命中率上限探针**（2026-12-19）：按**当前驻留表**算每层 top-K 覆盖率
        // = 驻留专家承接的路由条目 / 全部路由条目。它给的是"这个 K 在这份工况下
        // 的天花板"，用来把"命中率低"分成两类原因：档不对（覆盖率就低）vs 放置
        // 不对（覆盖率够高但实测 miss 多）。
        let k = pr.spec.slots.min(pr.spec.experts);
        let mut cov_sum = 0.0f64;
        let mut layers = 0usize;
        for li in 0..hist.len() {
            let (Some(row), Some(place)) = (hist.get(li), placed(li)) else {
                continue;
            };
            let total: u64 = row.iter().map(|&v| v as u64).sum();
            if total == 0 {
                continue;
            }
            let hit: u64 = place
                .iter()
                .filter_map(|&e| row.get(e as usize))
                .map(|&v| v as u64)
                .sum();
            cov_sum += hit as f64 / total as f64;
            layers += 1;
        }
        // **实时热度 vs 驻留表对拍**（2026-12-19）：取一层（有数据的最后一层），把
        // 直方图 top-3 与 `placement` 前 3 打出来；不一致 = 自适应未跟上热点。
        if let Some((li, row)) = hist
            .iter()
            .enumerate()
            .rev()
            .find(|(_, r)| r.iter().any(|&v| v != 0))
        {
            let mut top: Vec<usize> = (0..row.len()).collect();
            top.sort_by_key(|&e| std::cmp::Reverse(row[e]));
            let place = placed(li).map(|p| &p[..p.len().min(3)]).unwrap_or(&[]);
            owl_shared::log_info!(
                "paged",
                "[place-check] 层 {li}: 直方图 top3 = {:?} · placement 前3 = {:?}",
                &top[..3.min(top.len())],
                place
            );
        }
        if layers > 0 {
            owl_shared::log_info!(
                "paged",
                "[hit-ceiling] K={}{}/{} 每层 top-K 覆盖率均值 = {:.1}%（{} 层，按本轮路由条目加权）",
                if pr.spec.variable_slots() { format!("global-B{}/cap", pr.spec.active_slots) } else { format!("K={k}") },
                "",
                pr.spec.experts,
                cov_sum / layers as f64 * 100.0,
                layers
            );
        }
        // **理想覆盖率 / 放置缺口**（2026-12-19 用户提问）：
        // 变槽档按全局 top-B（每层 ≤cap）算理想目标；普通档仍是每层 top-K。
        {
            let var = pr.spec.variable_slots();
            let mut ideal_sum = 0.0f64;
            let mut ideal_layers = 0usize;
            let mut gap_num = 0usize;
            let mut gap_den = 0usize;
            let mut hot_miss_rows = 0u64;
            let mut all_rows = 0u64;
            if var {
                let cap = pr.spec.slots;
                let budget = hist.len() * pr.spec.active_slots;
                let mut cand: Vec<(u64, bool, usize, usize)> = Vec::new();
                for (li, row) in hist.iter().enumerate() {
                    let place = placed(li);
                    for (e, &v) in row.iter().enumerate() {
                        let res = place.is_some_and(|p| p.contains(&(e as u32)));
                        cand.push((v as u64, res, li, e));
                    }
                }
                cand.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| a.2.cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                });
                let mut target = vec![vec![false; pr.spec.experts]; hist.len()];
                let mut picked = vec![0usize; hist.len()];
                let mut taken = 0usize;
                for (_, _, li, e) in cand {
                    if taken >= budget {
                        break;
                    }
                    if picked[li] >= cap || target[li][e] {
                        continue;
                    }
                    target[li][e] = true;
                    picked[li] += 1;
                    taken += 1;
                }
                for (li, row) in hist.iter().enumerate() {
                    let total: u64 = row.iter().map(|&v| v as u64).sum();
                    if total == 0 {
                        continue;
                    }
                    let top: u64 = row
                        .iter()
                        .enumerate()
                        .filter(|(e, _)| target[li][*e])
                        .map(|(_, &v)| v as u64)
                        .sum();
                    ideal_sum += top as f64 / total as f64;
                    ideal_layers += 1;
                    all_rows += total;
                    if let Some(place) = placed(li) {
                        for (e, &v) in row.iter().enumerate() {
                            if target[li][e] {
                                gap_den += 1;
                                if !place.contains(&(e as u32)) {
                                    gap_num += 1;
                                    hot_miss_rows += v as u64;
                                }
                            }
                        }
                    }
                }
            } else {
                for (li, row) in hist.iter().enumerate() {
                    let total: u64 = row.iter().map(|&v| v as u64).sum();
                    if total == 0 {
                        continue;
                    }
                    let mut idx: Vec<usize> = (0..row.len()).collect();
                    idx.sort_by_key(|&e| std::cmp::Reverse(row[e]));
                    let top_k = idx.len().min(k);
                    let top: u64 = idx.iter().take(top_k).map(|&e| row[e] as u64).sum();
                    ideal_sum += top as f64 / total as f64;
                    ideal_layers += 1;
                    all_rows += total;
                    if let Some(place) = placed(li) {
                        for &e in idx.iter().take(top_k) {
                            gap_den += 1;
                            if !place.contains(&(e as u32)) {
                                gap_num += 1;
                                hot_miss_rows += row[e] as u64;
                            }
                        }
                    }
                }
            }
            if ideal_layers > 0 {
                owl_shared::log_info!(
                    "paged",
                    "[hit-ideal] {}/{} 同一份直方图重排覆盖率 = {:.1}%（{} 层）⇒ 放置损失 {:.1} 点",
                    if var { pr.spec.active_slots } else { k },
                    pr.spec.experts,
                    ideal_sum / ideal_layers as f64 * 100.0,
                    ideal_layers,
                    ideal_sum / ideal_layers as f64 * 100.0 - cov_sum / layers.max(1) as f64 * 100.0
                );
                if gap_den > 0 {
                    owl_shared::log_info!(
                        "paged",
                        "[place-gap] 理想热点有 {:.1}% 不在槽里（{} / {} 个层-专家）· 这些热点承接了 {:.1}% 的路由条目",
                        gap_num as f64 / gap_den as f64 * 100.0,
                        gap_num,
                        gap_den,
                        if all_rows > 0 { hot_miss_rows as f64 / all_rows as f64 * 100.0 } else { 0.0 }
                    );
                }
            }
            // **热点漏放名单**（2026-12-19，用户要求）：每个代表层列出
            // “路由最热但不在槽里”的前 4 个专家（id:行数）—— 这就是“本轮
            // 要算时发现不在 GPU 上”的那批，直接对着它就能看出档该怎么改。
            let mut lines: Vec<String> = Vec::new();
            for &li in &[0usize, 13, 26, 39] {
                let Some(row) = hist.get(li) else { continue };
                let total: u64 = row.iter().map(|&v| v as u64).sum();
                if total == 0 {
                    continue;
                }
                let place = placed(li);
                let mut idx: Vec<usize> = (0..row.len()).collect();
                idx.sort_by_key(|&e| std::cmp::Reverse(row[e]));
                let miss: Vec<String> = idx
                    .iter()
                    .filter(|&&e| row[e] != 0 && !place.is_some_and(|p| p.contains(&(e as u32))))
                    .take(4)
                    .map(|&e| format!("{e}:{}", row[e]))
                    .collect();
                if !miss.is_empty() {
                    lines.push(format!("L{li} [{}]", miss.join(" ")));
                }
            }
            if !lines.is_empty() {
                owl_shared::log_info!(
                    "paged",
                    "[hot-miss] 最热但不在槽里（专家:行数）：{}",
                    lines.join(" · ")
                );
            }
        }
        Ok(())
    }

    fn last_hidden(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        Qwen4Model::last_hidden(self, ids, ctx)
    }

    /// **PP 段入口/出口**（2026-12-13 M2）：与 `forward_streams` 同一棵树，
    /// 只换起点/终点（层实现零改动）。
    fn streams_from_ids(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Result<Vec<TensorOps>, ModelError> {
        Ok(Qwen4Model::forward_streams(self, ids, ctx))
    }

    fn streams_from_hc(
        &self,
        hc: &[TensorOps],
        ctx: &ForwardCtx,
    ) -> Result<Vec<TensorOps>, ModelError> {
        Ok(Qwen4Model::forward_streams_from_hc(self, hc, ctx))
    }

    fn hidden_from_streams(
        &self,
        hc: &[TensorOps],
        tokens: usize,
        ctx: &ForwardCtx,
    ) -> Result<TensorOps, ModelError> {
        if hc.len() != self.hc {
            return Err(ModelError::Msg(format!(
                "Qwen4 段出口: 收到 {} 条 HC 流（应为 {}）",
                hc.len(),
                self.hc
            )));
        }
        if tokens == 0 {
            return Err(ModelError::Msg("Qwen4 段出口: tokens = 0".into()));
        }
        Ok(Qwen4Model::hidden_from_hc_streams(self, hc, ctx))
    }

    fn tapped_hidden(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        tap_ids: &[usize],
    ) -> (TensorOps, Vec<TensorOps>) {
        self.tapped_hidden_impl(ids, ctx, tap_ids)
    }

    fn last_hidden_taps(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        tap_ids: &[usize],
    ) -> (TensorOps, Vec<TensorOps>) {
        self.tapped_hidden_impl(ids, ctx, tap_ids)
    }

    fn fold_tree(
        &self,
        rec: &[TensorOps],
        gdns_in: &[crate::layers::qwen35::gdn::GdnBuffers],
        gdns_out: &[crate::layers::qwen35::gdn::GdnBuffers],
        slots: &TensorOps,
        cu: &TensorOps,
        slot_host: usize,
        m: usize,
        scalar: bool,
    ) -> Result<Vec<TensorOps>, ModelError> {
        let n_gdn = gdns_in.len();
        if gdns_out.len() != n_gdn {
            return Err(ModelError::Msg(format!(
                "Qwen4 fold_tree: 读态层数 {n_gdn} ≠ 写态 {}",
                gdns_out.len()
            )));
        }
        let per = crate::spec::REC_PER_LAYER;
        if rec.len() != per * n_gdn {
            return Err(ModelError::Msg(format!(
                "Qwen4 fold_tree: 记录数 {} ≠ {per} × GDN 层数 {n_gdn}",
                rec.len()
            )));
        }
        let m1 = m + 1;
        // **4 层一组的 fold 递推**（与 `crate::spec::fold_tree` 同律）：
        // Qwen4 逐层 `recurrence_cols` 每轮 32 发（~0.24ms + 节点间隙）；
        // 快路几何一致时改走 `owl_gdn_fold4_cols_f16` ⇒ 8 发，算术/状态逐位不变。
        let mut dims: Option<(usize, usize, usize, usize)> = None;
        let mut gchk = 0usize;
        for layer in &self.layers {
            let Some(net) = layer.gdn_mixer() else {
                continue;
            };
            dims = net.fold_group_dims();
            gchk += 1;
        }
        if gchk != n_gdn {
            return Err(ModelError::Msg(format!(
                "Qwen4 fold_tree: 模型 GDN 层数 {gchk} ≠ 状态组 {n_gdn}"
            )));
        }
        let groupable = !scalar && self.fold_group4();
        let mut roots = Vec::with_capacity(4 * n_gdn);
        type Entry = (
            TensorOps,
            TensorOps,
            TensorOps,
            TensorOps,
            TensorOps,
            TensorOps,
            TensorOps,
            TensorOps,
        );
        let mut grouped: Vec<Entry> = Vec::new();
        let mut gi = 0usize;
        for layer in &self.layers {
            let Some(net) = layer.gdn_mixer() else {
                continue;
            };
            let rec_l = &rec[gi * per..(gi + 1) * per];
            let r = crate::layers::qwen35::gdn::fold_layer(
                net,
                rec_l,
                &gdns_in[gi],
                &gdns_out[gi],
                slots,
                slot_host,
                cu,
                m1,
                scalar,
            );
            if groupable {
                // 末根 = 逐层递推；分组档丢弃它，只保留 conv replay 根。
                for root in r.iter().take(r.len().saturating_sub(1)) {
                    roots.push(root.clone());
                }
                let (nv, _nk, _kd, hv) = dims.ok_or_else(|| {
                    ModelError::Msg("Qwen4 fold_tree: 分组档缺 GDN 几何（无 GDN 层？）".into())
                })?;
                let out = TensorOps::uninit(Dtype::F16, vec![m1, nv, hv]);
                grouped.push((
                    rec_l[1].clone(),
                    rec_l[2].clone(),
                    rec_l[3].clone(),
                    rec_l[4].clone(),
                    rec_l[5].clone(),
                    gdns_in[gi].rec.clone(),
                    gdns_out[gi].rec.clone(),
                    out,
                ));
            } else {
                roots.extend(r);
            }
            gi += 1;
        }
        if groupable {
            let (nv, nk, kd, hv) = dims.ok_or_else(|| {
                ModelError::Msg("Qwen4 fold_tree: 分组档缺 GDN 几何（无 GDN 层？）".into())
            })?;
            let vd = hv; // 每 head 的 v 维（不是 nv*hv）
            let q_scale = 1.0 / (kd as f32).sqrt();
            for chunk in grouped.chunks(4) {
                let mut four = chunk.to_vec();
                while four.len() < 4 {
                    four.push(four.last().expect("chunk 非空").clone());
                }
                let g = [0usize, 1, 2, 3].map(|i| GdnRec4 {
                    q: &four[i].0,
                    k: &four[i].1,
                    v: &four[i].2,
                    g: &four[i].3,
                    beta: &four[i].4,
                    state: &four[i].5,
                    state_out: Some(&four[i].6),
                    out: &four[i].7,
                });
                roots.push(recurrence_varlen4(
                    g,
                    slots,
                    cu,
                    nv,
                    nk,
                    kd,
                    vd,
                    q_scale,
                    chunk.len(),
                ));
            }
        }
        Ok(roots)
    }
}

impl Qwen4Model {
    /// **建 MTP 草稿头**（2026-12-13 W19）：显式一步，**必须在 `eval_load` 之前**
    /// 调用（源释放后没有第二次装载机会 —— AWQ 线就是在这一步撞缺键）。
    ///
    /// - 幂等性：已建 = 响亮拒（不做静默覆盖）；
    /// - MTP 层号 = `layer_types.len()`（GGUF 的 `blk.{trunk}`，block_count 已含它）；
    /// - MTP 层恒为 **QSA** 形态（llama.cpp `graph_mtp` 用 `build_layer_attn` +
    ///   indexer）；专家走与主干**同一条 paged 面**（K=E 全驻留，省 256 份专家键）。
    pub fn build_mtp(
        &mut self,
        cfg: &Qwen4Cfg,
        src: crate::module::PlanSource<'_>,
        paged: Option<&paged::PagedSpec>,
    ) -> Result<(), ModelError> {
        // GGUF 语义：MTP 块 = trunk 层号（`blk.{trunk}.nextn.*`）。
        // **必须用绝对 trunk 层数**（`layer_base + 本段层数`；PP 下 `layer_types`
        // 是**裁过的**：首/末段都只有 20 条，会把 `layers.40.*` 错读成 `layers.20.*`
        // ⇒ 装错层 = 整档乱码）。
        let keys = Qwen4Convention::new(self.keys.base());
        let layer = self.layer_base + self.layers.len();
        let _ = cfg;
        self.build_mtp_with(cfg, keys, layer, src, paged)
    }

    /// **MTP 构造（键约定/块号显式）**：AWQ 档的检查点把 MTP 放在**字面 `mtp.`** 下
    /// （`mtp.layers.0.*` + `mtp.{front}.weight`）⇒ 传 `Qwen4Convention::new("mtp")`
    /// 与块号 0 即可（2026-12-14 实测：与权重索引逐键对齐）。
    pub fn build_mtp_with(
        &mut self,
        cfg: &Qwen4Cfg,
        keys: Qwen4Convention,
        mtp_layer: usize,
        src: crate::module::PlanSource<'_>,
        paged: Option<&paged::PagedSpec>,
    ) -> Result<(), ModelError> {
        // 检查点目录档（AWQ/safetensors）的输入面是 `mtp.fc_embedding/fc_hidden` 形态；
        // GGUF 是 `mtp.nextn.eh_proj`。判据 = 键前缀（base == "mtp" 即目录档）。
        let front_kind = if keys.is_literal_mtp() {
            crate::layers::qwen4::mtp::MtpFrontKind::Hf
        } else {
            crate::layers::qwen4::mtp::MtpFrontKind::Gguf
        };
        if self.mtp.is_some() {
            return Err(ModelError::Msg(
                "Qwen4Model::build_mtp: MTP 已建过（幂等拒；重复调用会双份显存）".into(),
            ));
        }
        let t = &cfg.text;
        let moe = MoeSpec::new(
            t.hidden_size,
            t.moe.num_experts,
            t.moe.top_k,
            t.moe.intermediate_size,
            t.moe.shared_intermediate_size,
            t.moe.norm_topk_prob,
        )
        .and_then(|m| m.with_expert_window(t.moe.expert_base, t.moe.local_experts))
        .map_err(|e| ModelError::Msg(format!("Qwen4Model::build_mtp: {e}")))?;
        let gdn_options = GdnOptions {
            act_silu: t.gdn.output_gate_type == "silu",
            split_proj: true,
            selective_f16_qkv: false,
        };
        let mtp = crate::layers::qwen4::mtp::Qwen4Mtp::new_src_kind(
            t,
            src,
            keys,
            mtp_layer,
            LayerKind::IndexedAttention,
            moe,
            gdn_options,
            paged,
            front_kind,
        )?;
        self.mtp = Some(mtp);
        Ok(())
    }
}

impl Loadable for Qwen4Model {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // **段角色裁键面**（2026-12-13 M1）：只声明本段真装的东西。
        // 首段无 final HC/head；末段无 embed。整模（`Whole`）两者都装 ⇒
        // 单卡/TP 路径逐字不变。
        let mut ops = LoaderOps::new();
        // **末段带 MTP 也要 embed**（M5；2026-12-16）：草稿的输入是
        // `(h_p, x_{p+1})` —— 它要查 **token embedding** 把下一个 token 嵌进来。
        // 按角色裁掉 embed 时，propose 图会踩到未装载的 `token_embd`（boot 期
        // `毒值落地 Weight 'weight' 形状 [248320, 1408]=Q5_K 行字节` 报错）。
        if self.role.owns_embed() || self.mtp.is_some() {
            ops = ops.chain(self.embed.layout(ctx).map_keys(|k| self.keys.embed_key(k)));
        }
        if self.role.owns_head() {
            if let Some(lm) = self.embed.layout_lm_head(ctx) {
                ops = ops.chain(lm.map_keys(|k| self.keys.head_key(k)));
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            ops = ops.chain(
                layer
                    .layout(ctx)
                    .map_keys(|k| self.keys.layer_key(self.layer_base + i, k)),
            );
        }
        // PLE 的权重落在注入点那一层的 `ple.*` 下（官方
        // `layers.{id-1}.ple.{key_proj,value_proj,norm_*,conv1d}`）。
        if let (Some(ple), Some(i)) = (self.ple.as_ref(), self.ple_layer) {
            ops = ops.chain(
                ple.layout(ctx)
                    .map_keys(|k| self.keys.layer_key(self.layer_base + i, k)),
            );
        }
        if self.role.owns_head() {
            ops = ops.chain(
                self.final_hc
                    .layout(ctx)
                    .map_keys(|k| self.keys.global_key(k)),
            );
        }
        // MTP（若有）：front/head 用模块级键，层本体用 `layers.{trunk}.` 逐层语法。
        if let Some(mtp) = self.mtp.as_ref() {
            ops = ops.chain(mtp.layout(ctx));
        }
        ops
    }
}

/// **构造一层 Qwen4 解码层**（主干循环与 **MTP 层**共用；2026-12-13 W19）。
///
/// `layer` = 计划源的层号：主干 0..trunk-1，**MTP = `trunk_layers()`**
/// （GGUF 里就是 `blk.{trunk}`；键面由 `gguf_name_of` 的逐层语法统一解析）。
/// MTP 档传 `paged = None`（MTP 的 256 个路由专家**全驻留**，约 430 MiB，
/// 不走 paged store —— 见施工单 §4.3"）。
#[allow(clippy::too_many_arguments)]
pub fn build_decoder_layer(
    t: &crate::formats::qwen4::Qwen4TextCfg,
    kind: LayerKind,
    layer: usize,
    ls: crate::module::PlanSource<'_>,
    moe: MoeSpec,
    paged: Option<&paged::PagedSpec>,
    gdn_options: GdnOptions,
) -> Result<Qwen4DecoderLayer, ModelError> {
    // HC 低秩件跟随主干计划（Uniform 档：quant=w4* ⇒ 稠密 W4A16/marlin g128；
    // 形状 eligible ⇒ 每 token 从 640 MB 降到 160 MB）。
    let attn_hc = HyperConnection::new_src(
        crate::layers::qwen4::hyper::HyperRole::Attention,
        Some(layer),
        t.hc_count,
        t.hidden_size,
        t.hc_lowrank,
        t.rms_norm_eps,
        ls,
    )
    .with_fusion(crate::layers::qwen4::hyper::HcFusion::Fused);
    let mlp_hc = HyperConnection::new_src(
        crate::layers::qwen4::hyper::HyperRole::Mlp,
        Some(layer),
        t.hc_count,
        t.hidden_size,
        t.hc_lowrank,
        t.rms_norm_eps,
        ls,
    )
    .with_fusion(crate::layers::qwen4::hyper::HcFusion::Fused);
    let mixer = match kind {
        LayerKind::LinearAttention => {
            // **GDN selective F16**（2026-12-20）：qkv/b/a 保 F16（递归状态输入/门控），
            // z/out 走 block-FP8（省 ~480MiB，为 262k/400k 上下文腾显存；64K/100K
            // marker 此前已验证通过）。uniform Fp8Block 之外保持原计划。
            let selective = matches!(ls.uniform_plan(), Some(QuantPlan::Fp8Block));
            let mut gopts = gdn_options;
            gopts.selective_f16_qkv = selective;
            Qwen4Mixer::Gdn(GatedDeltaNet::new_with_options(
                t.gdn.num_key_heads,
                t.gdn.key_head_dim,
                t.gdn.num_value_heads,
                t.gdn.value_head_dim,
                t.hidden_size,
                t.rms_norm_eps,
                ls,
                gopts,
            ))
        }
        LayerKind::IndexedAttention => {
            let idx_rotary = (t.qsa.head_dim as f32 * t.qsa.partial_rotary_factor).round() as usize;
            let qsa_indexer = Qwen4QsaIndexerCfg {
                heads: t.qsa.indexer_n_heads,
                kv_heads: t.qsa.indexer_kv_heads,
                dim: t.qsa.indexer_head_dim,
                compress: t.qsa.indexer_compress_ratio,
                budget: t.qsa.indexer_budget,
                rotary_dim: idx_rotary,
            };
            Qwen4Mixer::Qsa(Qwen4Qsa::new_with_indexer(
                t.qsa.num_heads,
                t.qsa.num_kv_heads,
                t.qsa.head_dim,
                t.hidden_size,
                t.rms_norm_eps,
                ls,
                Some(qsa_indexer),
            )?)
        }
    };
    // shared expert：**gate|up 拼一条 [2I, H] bank 单发 GEMM**
    // （2026-12-08；收窄：`Mlp::new_merged` 只在 Uniform W4A16/AWQ 计划下真合并，
    // 其余计划自行回落拆键）
    let ffn = match paged {
        // **Qwen4-35B-A3B 快速路**（2026-12-10）：MoE 层融合档只在这里开，
        // 老路（MoeFusion::Off）保持给其它模型/回退用。
        Some(ps) => {
            FeedForward::moe_paged_merged(moe, ls, ps.clone()).with_moe_fusion(MoeFusion::Fused)
        }
        None => FeedForward::moe_merged(moe, ls).with_moe_fusion(MoeFusion::Fused),
    };
    Ok(Qwen4DecoderLayer::new(attn_hc, mixer, mlp_hc, ffn))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::mlp::Mlp;
    use crate::layers::qwen4::hyper::{HyperConnection, HyperRole};
    use crate::module::{QuantPlan, StepKind};

    fn dense_ffn(hidden: usize, inter: usize) -> FeedForward {
        FeedForward::dense(Mlp::new(hidden, inter, QuantPlan::F16))
    }

    fn hc(role: HyperRole, hc: usize, hidden: usize, lowrank: usize) -> HyperConnection {
        HyperConnection::new(role, hc, hidden, lowrank, 1e-6, QuantPlan::F16)
    }

    #[test]
    fn gdn_layer_keeps_four_streams() {
        let hidden = 8;
        let layer = Qwen4DecoderLayer::new(
            hc(HyperRole::Attention, 4, hidden, 2),
            Qwen4Mixer::Gdn(GatedDeltaNet::new(2, 4, 4, 4, hidden, 1e-6, QuantPlan::F16)),
            hc(HyperRole::Mlp, 4, hidden, 2),
            dense_ffn(hidden, 16),
        );
        let streams: Vec<_> = (0..4)
            .map(|_| TensorOps::zeros(crate::contract::Dtype::F16, vec![2, hidden]))
            .collect();
        let out = layer.forward_streams(&streams, &ForwardCtx::minimal(2));
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.shape() == [2, hidden]));
    }

    #[test]
    fn full_placeholder_layer_keeps_four_streams() {
        let hidden = 8;
        let layer = Qwen4DecoderLayer::new(
            hc(HyperRole::Attention, 4, hidden, 2),
            Qwen4Mixer::Full(Attention::new(2, 1, 4, hidden, 1e-6, QuantPlan::F16)),
            hc(HyperRole::Mlp, 4, hidden, 2),
            dense_ffn(hidden, 16),
        );
        let streams: Vec<_> = (0..4)
            .map(|_| TensorOps::zeros(crate::contract::Dtype::F16, vec![2, hidden]))
            .collect();
        let out = layer.forward_streams(&streams, &ForwardCtx::minimal(2));
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.shape() == [2, hidden]));
    }

    #[test]
    fn moe_placeholder_is_visible() {
        let hidden = 8;
        let layer = Qwen4DecoderLayer::new(
            hc(HyperRole::Attention, 4, hidden, 2),
            Qwen4Mixer::Gdn(GatedDeltaNet::new(2, 4, 4, 4, hidden, 1e-6, QuantPlan::F16)),
            hc(HyperRole::Mlp, 4, hidden, 2),
            FeedForward::moe(
                crate::layers::qwen4::moe::MoeSpec::new(8, 4, 2, 16, 16, true).unwrap(),
                QuantPlan::F16,
            ),
        );
        assert!(layer.is_moe());
        let streams: Vec<_> = (0..4)
            .map(|_| TensorOps::zeros(crate::contract::Dtype::F16, vec![2, hidden]))
            .collect();
        let out = layer.forward_streams(&streams, &ForwardCtx::minimal(2));
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.is_poisoned()));
    }

    fn tiny_cfg() -> crate::formats::qwen4::Qwen4Cfg {
        crate::formats::qwen4::Qwen4Cfg::from_json_str(
            r#"{
              "text_config": {
                "vocab_size": 64,
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "max_position_embeddings": 32,
                "rms_norm_eps": 1e-6,
                "partial_rotary_factor": 1.0,
                "rope_parameters": {"rope_theta": 10000.0, "mrope_section": [1, 1, 1]},
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 4,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
                "norm_topk_prob": true,
                "hc_count": 2,
                "hc_lowrank": 4,
                "ple_layer_ids": [],
                "eos_token_id": 0
              }
            }"#,
        )
        .expect("tiny Qwen4 cfg")
    }

    #[test]
    fn model_builds_layers_and_declares_checkpoint_keys() {
        let cfg = tiny_cfg();
        let model = Qwen4Model::new(&cfg, QuantPlan::F16).expect("Qwen4Model");
        assert_eq!(model.layers.len(), 2);
        assert_eq!((model.hidden(), model.hc()), (8, 2));
        match &model.layers[0].mixer {
            Qwen4Mixer::Gdn(g) => assert!(!g.act_silu(), "Qwen4 GDN 必须是 sigmoid 门"),
            Qwen4Mixer::Qsa(_) | Qwen4Mixer::Full(_) => panic!("layer 0 应为 GDN"),
        }
        let blockers = model.blockers().join("|");
        // QSA 的 paged 前向已接 ⇒ 只剩 MoE bank 几何门（tiny cfg 故意不满足）
        assert!(
            !blockers.contains("QSA"),
            "QSA 接线后不应再有 blocker: {blockers}"
        );
        assert!(blockers.contains("SparseMoe"), "{blockers}");
        assert!(!model.is_executable(), "MoE bank 门未过 ⇒ 不可执行");

        let ops = model.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for want in [
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "model.language_model.layers.0.linear_attn.A_log",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.1.self_attn.q_proj.weight",
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
        ] {
            assert!(keys.contains(&want), "缺声明键 {want}; got {keys:?}");
        }
        assert!(
            !keys.iter().any(|k| k.ends_with(".weight.weight")),
            "HC/MoE 键被重复补 .weight: {keys:?}"
        );
    }

    #[test]
    fn builds_official_shape_if_env() {
        let Ok(path) = std::env::var("OWL_QWEN4_CONFIG") else {
            return;
        };
        let cfg = crate::formats::qwen4::Qwen4Cfg::from_path(std::path::Path::new(&path))
            .expect("official Qwen4 config");
        let model = Qwen4Model::new(&cfg, QuantPlan::F16).expect("official Qwen4 skeleton");
        assert_eq!(model.layers.len(), 40);
        assert!(!model.layers[0].is_full(), "layer 0 = GDN");
        assert!(model.layers[3].is_full(), "layer 3 = QSA");
        assert!(model.layers[39].is_full(), "layer 39 = QSA");
        assert_eq!(model.hc(), 4);
        let blockers = model.blockers().join("|");
        assert!(
            !blockers.contains("SparseMoe"),
            "官方几何必须已过 MoE bank 门: {blockers}"
        );
        let ops = model.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        assert!(keys.contains(&"model.language_model.layers.39.self_attn.o_proj.weight"));
        assert!(
            keys.contains(&"model.language_model.layers.39.mlp_hyper_connection.hc_norm.weight")
        );
        assert!(keys.contains(&"model.language_model.hyper_connection_mixer.hc_norm.weight"));
    }

    /// **PLE P4 门**：官方 config 下注入点/键面/注入形状。
    #[test]
    fn official_ple_layer_wiring_if_env() {
        let Ok(path) = std::env::var("OWL_QWEN4_CONFIG") else {
            return;
        };
        let cfg = crate::formats::qwen4::Qwen4Cfg::from_path(std::path::Path::new(&path))
            .expect("official Qwen4 config");
        let model = Qwen4Model::new(&cfg, QuantPlan::F16).expect("official Qwen4 skeleton");

        // ple_layer_ids = [2]（1-based）⇒ 注入点 = 1 号 decoder 层之后
        assert_eq!(model.ple_layer(), Some(1), "注入点");
        assert!(model.ple().is_some(), "PLE 层容器");

        // bank 键面：五个权重落在 `layers.1.ple.*`
        let ops = model.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for k in [
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
            "model.language_model.layers.1.ple.norm_key.weight",
            "model.language_model.layers.1.ple.norm_query.weight",
            "model.language_model.layers.1.ple.norm_conv.weight",
            "model.language_model.layers.1.ple.conv1d.weight",
        ] {
            assert!(keys.contains(&k), "缺 PLE 键 {k}");
        }

        // 注入形状：4 流 → 4 流（真张量声明；不执行）
        let t = 3usize;
        let h = model.hidden();
        let hc = model.hc();
        let streams: Vec<TensorOps> = (0..hc)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![t, h]))
            .collect();
        let run = crate::layers::qwen4::ple::PleRun {
            emb: TensorOps::zeros(Dtype::F16, vec![t, model.ple().unwrap().embed_dim()]),
            state: TensorOps::zeros(Dtype::F32, vec![1, hc * h, 9]),
            slots: TensorOps::zeros(Dtype::F32, vec![1]),
            state_cand: None,
        };
        let ctx = ForwardCtx::minimal(t);
        let out = crate::layers::qwen4::ple::seam::inject(
            model.ple().unwrap(),
            &streams,
            &run,
            h,
            StepKind::Prefill,
            t,
        );
        assert_eq!(out.len(), hc);
        for (i, s) in out.iter().enumerate() {
            assert_eq!(s.shape(), [t, h], "stream[{i}]");
            assert!(!s.is_poisoned(), "stream[{i}] 不该毒");
        }

        // 不给 PLE 输入 ⇒ 主干**响亮毒化**（不静默跳注入）
        let ids = TensorOps::zeros(Dtype::F32, vec![t]);
        let poisoned = model.forward_streams(&ids, &ctx);
        assert!(
            poisoned.iter().all(|s| s.is_poisoned()),
            "PLE 档缺 emb/state/slots 必须毒化"
        );
    }

    #[test]
    fn model_forward_is_loud_until_wired() {
        let cfg = tiny_cfg();
        let model = Qwen4Model::new(&cfg, QuantPlan::F16).expect("Qwen4Model");
        let ids = TensorOps::from_host(Dtype::F32, vec![1], &crate::testkit::f32b(&[0.0]));
        let ctx = ForwardCtx::minimal(1);

        let streams = model.forward_streams(&ids, &ctx);
        assert_eq!(streams.len(), 2);
        assert!(streams.iter().all(|s| s.shape() == [1, 8]));
        let last = model.last_hidden(&ids, &ctx);
        assert_eq!(last.shape(), [1, 8]);
        assert!(!model.blockers().is_empty(), "未接线项必须显式可见");

        let logits = Module::forward(&model, &ids, &ctx);
        assert_eq!(logits.shape(), [1, 64]);
        assert!(logits.is_poisoned());
    }

    #[test]
    fn bad_stream_count_does_not_panic() {
        let hidden = 8;
        let layer = Qwen4DecoderLayer::new(
            hc(HyperRole::Attention, 4, hidden, 2),
            Qwen4Mixer::Gdn(GatedDeltaNet::new(2, 4, 4, 4, hidden, 1e-6, QuantPlan::F16)),
            hc(HyperRole::Mlp, 4, hidden, 2),
            dense_ffn(hidden, 16),
        );
        let one = vec![TensorOps::zeros(
            crate::contract::Dtype::F16,
            vec![2, hidden],
        )];
        let out = layer.forward_streams(&one, &ForwardCtx::minimal(2));
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|s| s.is_poisoned()));
    }
}
