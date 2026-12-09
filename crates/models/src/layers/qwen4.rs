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

use crate::contract::{Dtype, ModelError};
use crate::formats::qwen4::{LayerKind, Qwen4Cfg, Qwen4Convention};
use crate::layers::attention::Attention;
use crate::layers::embedding::Embedding;
use crate::layers::gdn::{GatedDeltaNet, GdnOptions};
use crate::layers::hyper::HyperConnection;
use crate::layers::moe::{paged, FeedForward, MoeFusion, MoeSpec};
use crate::layers::ple::PleLayer;
use crate::layers::qwen4_mtp::{MtpFront, Qwen4Mtp};
use crate::layers::qwen4_ple::{self as qwen4_ple, PleRun};
use crate::layers::qwen4_qsa::{QsaLayerCache, Qwen4Qsa, Qwen4QsaIndexerCfg};
use crate::model::CausalModel;
use crate::module::{
    ForwardCtx, KeyConvention, KvBuffers, Loadable, LoaderCtx, LoaderOps, Module, QuantPlan,
};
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

/// Qwen4 DFlash2 tap：**完成层输出**的 4 条 HC stream 求均值。
///
/// SGLang Qwen4 capture 补丁（`qwen38-dflash2-capture.patch`）原文：
/// `unflatten(-1, (hc, hidden)).mean(dim=-2)` —— 草稿是在“4 stream 均值”
/// 上训练的；用单条 stream 或 final HC mix 都会让 AL 静默塌陷。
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

    /// 旁路层（MTP）的 paged 专家档：ffn 的 `PagedSpec`。
    pub fn ffn_paged_spec(&self) -> Option<paged::PagedSpec> {
        self.ffn.paged_spec()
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

    /// 4-stream 前向。返回新的 4 条 `[T,H]` stream。
    pub fn forward_streams(&self, streams: &[TensorOps], ctx: &ForwardCtx) -> Vec<TensorOps> {
        self.forward_streams_impl(streams, ctx, None)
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
    }

    fn forward_streams_impl(
        &self,
        streams: &[TensorOps],
        ctx: &ForwardCtx,
        qsa_selection: Option<(&TensorOps, &TensorOps)>,
    ) -> Vec<TensorOps> {
        if streams.len() != self.attn_hc.hc() {
            return (0..self.attn_hc.hc())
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
                .collect();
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
            return vec![
                TensorOps::poisoned(
                    attn.mixed.dtype,
                    attn.mixed.shape().to_vec(),
                    "Qwen4DecoderLayer: attention HC 缺 injection（最终 mixer 不能当层内 HC）",
                );
                self.attn_hc.hc()
            ];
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
            return vec![
                TensorOps::poisoned(
                    ffn_hc.mixed.dtype,
                    ffn_hc.mixed.shape().to_vec(),
                    "Qwen4DecoderLayer: MLP HC 缺 injection",
                );
                self.mlp_hc.hc()
            ];
        };
        self.mlp_hc.combine(&after_attn, &ffn_out, &ffn_inj)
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
pub struct Qwen4Model {
    pub embed: Embedding,
    pub layers: Vec<Qwen4DecoderLayer>,
    pub final_hc: HyperConnection,
    keys: Qwen4Convention,
    hidden: usize,
    hc: usize,
    vocab: usize,
    ple_expected: bool,
    /// PLE 层（Qwen4 只有一层；`None` = 本档无 PLE）
    ple: Option<PleLayer>,
    /// PLE 的**注入点**（0-based decoder 层下标；在**该层之后**注入）。
    /// 官方 `ple_layer_ids = [2]`（1-based）⇒ 这里 = 1。
    ple_layer: Option<usize>,
    /// **Paged Experts 运行时**（host store + K 槽 + 驻留状态；装载期 attach）。
    /// `None` = 全驻留档（或 paged 档尚未 attach —— `blockers()` 会拦）。
    paged: Option<paged::PagedRuntime>,
    /// **MTP 头**（`spec.draft = mtp` 档才构造；装载期与主权重同一源）。
    mtp: Option<Qwen4Mtp>,
    /// **MTP 草稿子集头行数**（Strata `--mtp-vocab` 同构；0 = 全表）。
    /// 只作用于草稿的 argmax（正确性仍由 target 全表 verify）。
    mtp_head_rows: usize,
    /// **MTP 的专家 runtime**（paged K=E；与主层分开，避免层号撞车）。
    mtp_paged: Option<paged::PagedRuntime>,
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
        Self::new_full(cfg, plan, enable_ple, None, false)
    }

    /// **Paged 档构造**：`paged = Some(spec)` ⇒ MoE 层走 host store + K 槽，
    /// 不声明/不装载 E-bank；host/槽/状态由装载器随后 [`Self::attach_paged`]。
    pub fn new_with_ple_paged(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
        paged: paged::PagedSpec,
    ) -> Result<Self, ModelError> {
        Self::new_full(cfg, plan, enable_ple, Some(paged), false)
    }

    /// **装载入口档**：paged/全驻留二选一 + 是否同时构造 MTP 头
    /// （唯一真源 = 引擎 `spec.draft = mtp`；`eval_load` 之前必须建好，
    /// 否则 MTP 的 `mtp.*` 权重没有第二次装载机会）。
    pub fn new_with_ple_paged_mtp(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
        build_mtp: bool,
    ) -> Result<Self, ModelError> {
        Self::new_full(cfg, plan, enable_ple, paged, build_mtp)
    }

    fn new_full(
        cfg: &Qwen4Cfg,
        plan: QuantPlan,
        enable_ple: bool,
        paged: Option<paged::PagedSpec>,
        build_mtp: bool,
    ) -> Result<Self, ModelError> {
        let t = &cfg.text;
        if t.gdn.num_key_heads == 0 || t.gdn.num_value_heads % t.gdn.num_key_heads != 0 {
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
        .map_err(|e| ModelError::Msg(format!("Qwen4Model: {e}")))?;
        if let Some(ps) = &paged {
            owl_shared::log_info!(
                "boot",
                "[moe-dispatch] E={} K={} H={} I={} quant={} resident={} | {}",
                moe.num_experts,
                moe.top_k,
                moe.hidden,
                moe.intermediate,
                ps.quant.label(),
                ps.all_resident(),
                paged::MoeDispatch::for_model(&moe, ps)
            );
        }

        let gdn_options = GdnOptions {
            act_silu: t.gdn.output_gate_type == "silu",
            split_proj: true,
        };
        let mut layers = Vec::with_capacity(t.layer_types.len());
        for kind in &t.layer_types {
            // HC 低秩件跟随主干计划（Uniform 档：quant=w4* ⇒ 稠密 W4A16/marlin g128；
            // 形状 eligible ⇒ 每 token 从 640 MB 降到 160 MB）。
            let hc_plan = plan;
            let attn_hc = HyperConnection::new(
                crate::layers::hyper::HyperRole::Attention,
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
                t.rms_norm_eps,
                hc_plan,
            )
            .with_fusion(crate::layers::hyper::HcFusion::Fused);
            let mlp_hc = HyperConnection::new(
                crate::layers::hyper::HyperRole::Mlp,
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
                t.rms_norm_eps,
                hc_plan,
            )
            .with_fusion(crate::layers::hyper::HcFusion::Fused);
            let mixer = match kind {
                LayerKind::LinearAttention => Qwen4Mixer::Gdn(GatedDeltaNet::new_with_options(
                    t.gdn.num_key_heads,
                    t.gdn.key_head_dim,
                    t.gdn.num_value_heads,
                    t.gdn.value_head_dim,
                    t.hidden_size,
                    t.rms_norm_eps,
                    plan,
                    gdn_options,
                )),
                LayerKind::IndexedAttention => {
                    let idx_rotary =
                        (t.qsa.head_dim as f32 * t.qsa.partial_rotary_factor).round() as usize;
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
                        plan,
                        Some(qsa_indexer),
                    )?)
                }
            };
            // shared expert：**gate|up 拼一条 [2I, H] bank 单发 GEMM**
            // （2026-12-08；2026-12-08 → 2026-12-08 收窄：`Mlp::new_merged`
            // 只在 Uniform W4A16/AWQ 计划下真合并，其余计划自行回落拆键）
            let ffn = match paged.clone() {
                // **Qwen4-35B-A3B 快速路**（2026-12-10）：MoE 层融合档只在这里开，
                // 老路（MoeFusion::Off）保持给其它模型/回退用。
                Some(ps) => {
                    FeedForward::moe_paged_merged(moe, plan, ps).with_moe_fusion(MoeFusion::Fused)
                }
                None => FeedForward::moe_merged(moe, plan).with_moe_fusion(MoeFusion::Fused),
            };
            layers.push(Qwen4DecoderLayer::new(attn_hc, mixer, mlp_hc, ffn));
        }

        // **MTP 头**（llama.cpp graph_mtp 同构）：一层 QSA+MoE 的 4-stream 层
        // + fc_e/fc_h 输入面 + 全局 head mixer。全驻留（不走 paged）。
        let mtp = if build_mtp {
            if t.mtp_layers == 0 {
                return Err(ModelError::Msg(
                    "Qwen4Model: spec.draft = mtp 但检查点 mtp_num_hidden_layers = 0".into(),
                ));
            }
            // MTP 的 **稠密件**（attn/HC/fc/head）在检查点里是 bf16 稠密
            // （键无 `_packed`）；只有路由专家是 W4A16 ⇒ 稠密件一律 F16 计划。
            let mtp_dense = QuantPlan::F16;
            let attn_hc = HyperConnection::new(
                crate::layers::hyper::HyperRole::Attention,
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
                t.rms_norm_eps,
                mtp_dense,
            )
            .with_fusion(crate::layers::hyper::HcFusion::Fused);
            let mlp_hc = HyperConnection::new(
                crate::layers::hyper::HyperRole::Mlp,
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
                t.rms_norm_eps,
                mtp_dense,
            )
            .with_fusion(crate::layers::hyper::HcFusion::Fused);
            let idx_rotary = (t.qsa.head_dim as f32 * t.qsa.partial_rotary_factor).round() as usize;
            let qsa_indexer = Qwen4QsaIndexerCfg {
                heads: t.qsa.indexer_n_heads,
                kv_heads: t.qsa.indexer_kv_heads,
                dim: t.qsa.indexer_head_dim,
                compress: t.qsa.indexer_compress_ratio,
                budget: t.qsa.indexer_budget,
                rotary_dim: idx_rotary,
            };
            let mixer = Qwen4Mixer::Qsa(Qwen4Qsa::new_with_indexer(
                t.qsa.num_heads,
                t.qsa.num_kv_heads,
                t.qsa.head_dim,
                t.hidden_size,
                t.rms_norm_eps,
                mtp_dense,
                Some(qsa_indexer),
            )?);
            // **MTP 的专家 bank 走 paged K=E（all-resident）**（施工单 §16）：
            // paged W4A16 核以 `slots` 为 bank 容量、`slot_id = e` 寻址 ⇒
            // `slots = E` 就是完整的 device bank（≈0.5 GB），不必给
            // `ExpertBank` 新增 W4A16 分支。runtime 由引擎单独 build/attach。
            let mtp_paged = paged::PagedSpec {
                experts: moe.num_experts,
                slots: moe.num_experts,
                quant: paged.as_ref().map(|p| p.quant).ok_or_else(|| {
                    ModelError::Msg(
                        "Qwen4 MTP: 需要 paged 专家档（AWQ/FP8 paged）才能构造专家 bank".into(),
                    )
                })?,
                evict: paged::EvictPolicy::Lru,
                rank: None,
                heat_dump: None,
                cpu_share: false,
            };
            let ffn = FeedForward::moe_paged_merged(moe, plan, mtp_paged)
                .with_moe_fusion(MoeFusion::Fused);
            let layer = Qwen4DecoderLayer::new(attn_hc, mixer, mlp_hc, ffn);
            let front = MtpFront::new(t.hc_count, t.hidden_size, t.rms_norm_eps, mtp_dense);
            Some(Qwen4Mtp::new(
                front,
                layer,
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
                t.rms_norm_eps,
            ))
        } else {
            None
        };

        let final_hc = HyperConnection::new(
            crate::layers::hyper::HyperRole::Final,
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
        let mtp_is_some = mtp.is_some();
        Ok(Self {
            embed: Embedding::new_untied(t.vocab_size, t.hidden_size),
            layers,
            final_hc,
            keys: Qwen4Convention::new("model.language_model"),
            hidden: t.hidden_size,
            hc: t.hc_count,
            vocab: t.vocab_size,
            ple_expected: enable_ple && (t.ple.is_some() || !t.ple_layer_ids.is_empty()),
            ple,
            ple_layer,
            paged: None,
            mtp,
            // 草稿子集头（**草稿专用近似**，不参与 target 的 argmax）：
            //   - 65536（Strata 默认）vs 全表：41:00 d2 上 P1 0.352 vs 0.341、
            //     propose 1.34 vs 3.03 ms/轮 ⇒ 全表无收益（0 = 全表）。
            //   - 32768 vs 65536：P1 0.653 vs 0.660、P2 0.453 vs 0.469（噪声内），
            //     propose 1.34 vs 1.51 ms/轮（head 每发 143→71 µs）。
            // ⇒ 取 32768；若换到 tail-heavy 语料（CJK/稀有 token 多）出现
            //   接受率下滑，先退回 65536 复测（单常量，无其它面依赖）。
            mtp_head_rows: if mtp_is_some { 32768 } else { 0 },
            mtp_paged: None,
        })
    }

    /// **装载期 attach**：Paged Experts 的 host store + K 槽 + 驻留状态。
    ///
    /// 必须在 `eval_load` 之后（槽 bank 已分配/播种）；重复 attach = 响亮拒。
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
        self.paged = Some(runtime);
        Ok(())
    }

    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.layers.iter().find_map(|l| l.ffn.paged_spec())
    }

    /// **MTP 前向**（草稿链单步）：`h` = target 末层 HC 残差、`e` = 下一
    /// token embedding、selection/valid = draft QSA 的 indexer 选择。
    /// 返回 head_mix 后的 `[T, hidden]`。
    ///
    /// **`ctx.paged` 由本函数强制指向 MTP 自己的专家 bank**（施工单 §16）：
    /// `ForwardCtx` 不可 Clone，调用方给的 ctx 只提供 KV/GDN/步表等共享面；
    /// 主模型的 `paged` 在这里一定被替换掉——否则 MTP 的 MoE 会读主模型的槽
    /// 表（槽里是别的专家）。bank 未 attach = 装载期违约，响亮拒。
    pub fn forward_mtp(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &crate::module::ForwardCtx<'_>,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> Result<crate::layers::qwen4_mtp::MtpOut, ModelError> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Msg("Qwen4Model: 本档无 MTP 头".into()))?;
        let layer = self.mtp_paged_layer().ok_or_else(|| {
            ModelError::Msg(
                "Qwen4Model: MTP 专家 bank 未 attach（装载期漏了 build_qwen4_mtp_paged）".into(),
            )
        })?;
        let ctx = ctx.with_paged(Some(layer));
        mtp.forward_with_selection(h, e, &ctx, selection, valid)
    }

    /// 本档是否带 MTP 头（`spec.draft = mtp` 且检查点有 `mtp.*`）。
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// 草稿子集头行数（0 = 全表；>0 时只 argmax 前 N 行）。
    pub fn mtp_head_rows(&self) -> usize {
        self.mtp_head_rows.min(self.vocab)
    }

    /// 草稿 logits 的实际行数（cap>0 ⇒ cap；否则全表）。
    fn mtp_logits_rows(&self) -> usize {
        let cap = self.mtp_head_rows();
        if cap > 0 {
            cap
        } else {
            self.vocab
        }
    }

    /// 设置草稿子集头行数（A/B/诊断面；`0` = 全表）。
    pub fn set_mtp_head_rows(&mut self, rows: usize) {
        self.mtp_head_rows = rows.min(self.vocab);
    }

    /// **MTP 的两个输出（同一棵树）**：见 `CausalModel::last_hidden_and_h`。
    pub fn hidden_and_h(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Option<(TensorOps, TensorOps)> {
        self.mtp.as_ref()?;
        let streams = self.forward_streams(ids, ctx);
        let hidden = self.final_hidden_from_streams(&streams, ctx.tokens, ctx);
        let h = self.hc_residual(&streams, ctx.tokens);
        Some((hidden, h))
    }

    /// **MTP 草稿链的一步前向**（extend 块或链步；QSA paged 路径）。
    ///
    /// `h` = target HC 残差 `[T, hc*H]`、`e` = 输入 token embedding `[T, H]`，
    /// `base_pos` = 本步首个 query 的绝对位置（draft KV 里的逻辑位置）。
    /// 表/槽位/位置**由本函数**按 `draft.blocks` 现建（host 小表，零 D2H），
    /// 与主模型的 `exec::qsa` 共用 `QsaStepOwned` 单一物化点。
    ///
    /// **图档**（表/pos/slots 全部来自图输入槽）走
    /// [`Self::mtp_draft_step_tables`]；本函数只是它的 eager 装填壳。
    pub fn mtp_draft_step(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        base_pos: usize,
        draft: &crate::layers::qwen4_mtp::MtpDraftCache<'_>,
        rope: &crate::layers::rope::Rope,
        env: crate::env::EnvProvider,
    ) -> Result<crate::layers::qwen4_mtp::MtpOut, ModelError> {
        let tokens = e.shape()[0];
        if h.shape().len() != 2 || h.shape()[0] != tokens || h.shape()[1] != self.hc * self.hidden {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_draft_step: h 形状 {:?}，期望 [{tokens}, {}]",
                h.shape(),
                self.hc * self.hidden
            )));
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Msg("Qwen4Model: 本档无 MTP 头".into()))?;
        let ix = mtp.indexer_cfg().ok_or_else(|| {
            ModelError::Msg("Qwen4Model: MTP 层没有 QSA indexer（草稿链不可用）".into())
        })?;
        let page = env.kv.page;
        if page == 0 {
            return Err(ModelError::Msg(
                "Qwen4 mtp_draft_step: env.kv.page = 0（草稿 KV 未按 paged 建）".into(),
            ));
        }
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let seq_len = base_pos + tokens;
        let step = crate::layers::qwen4_qsa::QsaStepOwned::build(
            crate::layers::qwen4_qsa::paged::QsaPagedCfg {
                tokens_per_block: page,
                compress: ix.compress,
                ring_size: 8,
            },
            &[seq_len],
            &[0, tokens],
            &[draft.blocks],
            draft.gmax,
        )?;
        let slots: Vec<f32> = (base_pos..base_pos + tokens)
            .map(|p| (draft.blocks[p / page] * page as u32 + (p % page) as u32) as f32)
            .collect();
        let lens: Vec<f32> = (0..tokens).map(|i| (base_pos + i + 1) as f32).collect();
        let posv: Vec<f32> = (base_pos..base_pos + tokens).map(|p| p as f32).collect();
        let slots_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&slots));
        let lens_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&lens));
        let pos_t = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&posv));
        let tables = step.tables();
        let step_in = crate::layers::qwen4_mtp::MtpStepTensors {
            pos: &pos_t,
            slots: &slots_t,
            lens: &lens_t,
            tables,
        };
        self.mtp_draft_step_tables(h, e, &step_in, draft.kv, draft.cache, rope, env)
    }

    /// **MTP 一步前向（表驱动）**：pos/slots/lens 与 QSA 小表全部是
    /// `TensorOps`（完整图输入槽 / 设备缓冲），本函数**不建 host 表**。
    ///
    /// 因果边：本步的 K/V 由 `forward_streams` 内的 K0 写核先落池，indexer
    /// select / attention 从同一池读 ⇒ **写后读**在树序里天然成立。
    pub fn mtp_draft_step_tables(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        step: &crate::layers::qwen4_mtp::MtpStepTensors<'_>,
        kv: &KvBuffers,
        cache: &QsaLayerCache,
        rope: &crate::layers::rope::Rope,
        env: crate::env::EnvProvider,
    ) -> Result<crate::layers::qwen4_mtp::MtpOut, ModelError> {
        let tokens = e.shape()[0];
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Msg("Qwen4Model: 本档无 MTP 头".into()))?;
        let layer = self.mtp_paged_layer().ok_or_else(|| {
            ModelError::Msg(
                "Qwen4Model: MTP 专家 bank 未 attach（装载期漏了 build_qwen4_mtp_paged）".into(),
            )
        })?;
        if h.shape().len() != 2 || h.shape()[0] != tokens || h.shape()[1] != self.hc * self.hidden {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_draft_step_tables: h 形状 {:?}，期望 [{tokens}, {}]",
                h.shape(),
                self.hc * self.hidden
            )));
        }
        let flat_len = |t: &TensorOps| t.shape().iter().product::<usize>();
        for (name, t) in [
            ("pos", step.pos),
            ("slots", step.slots),
            ("lens", step.lens),
        ] {
            if flat_len(t) != tokens {
                return Err(ModelError::Msg(format!(
                    "Qwen4 mtp_draft_step_tables: {name} 形状 {:?}，期望 {tokens} 个元素",
                    t.shape()
                )));
            }
        }
        if flat_len(step.tables.token_to_req) != tokens
            || flat_len(step.tables.logical_pos) != tokens
            || flat_len(step.tables.visible) != tokens
        {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_draft_step_tables: QSA 表 token 列数与 {tokens} 不符（t2r {:?} / lpos {:?} / vis {:?}）",
                step.tables.token_to_req.shape(),
                step.tables.logical_pos.shape(),
                step.tables.visible.shape()
            )));
        }
        // `w == 0` 是合法档（本步没有 group 边界 ⇒ 不压缩；prepare 核不发）。
        let w = flat_len(step.tables.work_seq);
        if flat_len(step.tables.work_group) != w
            || flat_len(step.tables.work_slot) != w
            || flat_len(step.tables.work_pos) != w
        {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_draft_step_tables: work 表宽度不齐（seq {w} / group {:?} / slot {:?} / pos {:?}）",
                step.tables.work_group.shape(),
                step.tables.work_slot.shape(),
                step.tables.work_pos.shape()
            )));
        }
        let mut ctx = ForwardCtx::minimal(tokens);
        // **恒用 Prefill 词形**：QSA 层的槽表在 Prefill 档读 `ctx.kv_slots`
        // （Decode 档读 `kv.slots`，而草稿 KV 的 slots 是装载期占位张量）。
        // 这里 T=1 的链步也走同一形，语义仍是"本步 1 个 query 写 1 行"。
        ctx.kind = crate::module::StepKind::Prefill;
        ctx.pos = Some(step.pos);
        ctx.rope = Some(rope);
        ctx.kv = Some(kv);
        ctx.kv_slots = Some(step.slots);
        ctx.kv_lens = Some(step.lens);
        ctx.qsa_cache = Some(cache);
        ctx.qsa_tables = Some(&step.tables);
        ctx.env = env;
        ctx.paged = Some(layer);
        mtp.forward_streams(h, e, &ctx)
    }

    /// **MTP 草稿链（propose_ext 同构）**：extend 块（已接受 m+1 行）写 KV
    /// 并给出链种子，此后 `depth-1` 个 decode 形链步自反馈。
    ///
    /// - `tokens[i]` = 第 i 行要预测下一 token 的输入 token（左移一位语义，
    ///   与 legacy `MtpPredictor::propose_ext` 同：token = `t_{F+i+1}`）；
    /// - `hiddens[i]` = 同一行的 target **HC 残差** `[m1, hc*H]`；
    /// - `base_pos` = 第 0 行的绝对位置（= F）；
    /// - 返回 `[depth, 1]` F32 草稿 token（行 i = d_{i+1}）。
    ///
    /// 因果：extend 的末行输出（`res_hc` 与 head_mix）先于链步；每个链步的
    /// K/V 由该步自己的 K0 写核落池，indexer/attention 从同一池读 ⇒ 写后读。
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_propose_ext(
        &self,
        tokens: &TensorOps,
        hiddens: &TensorOps,
        base_pos: usize,
        depth: usize,
        draft: &crate::layers::qwen4_mtp::MtpDraftCache<'_>,
        rope: &crate::layers::rope::Rope,
        env: crate::env::EnvProvider,
    ) -> Result<TensorOps, ModelError> {
        if depth == 0 {
            return Err(ModelError::Msg(
                "Qwen4 mtp_propose_ext: depth 必须 > 0".into(),
            ));
        }
        let m1 = tokens.shape()[0];
        if m1 == 0 || hiddens.shape() != [m1, self.hc * self.hidden] {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_propose_ext: tokens {:?} / hiddens {:?} 形状不符（期望 [m1] / [m1, {}]）",
                tokens.shape(),
                hiddens.shape(),
                self.hc * self.hidden
            )));
        }
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Msg("Qwen4Model: 本档无 MTP 头".into()))?;
        let ix = mtp.indexer_cfg().ok_or_else(|| {
            ModelError::Msg("Qwen4Model: MTP 层没有 QSA indexer（草稿链不可用）".into())
        })?;
        let page = env.kv.page;
        if page == 0 {
            return Err(ModelError::Msg(
                "Qwen4 mtp_propose_ext: env.kv.page = 0（草稿 KV 未按 paged 建）".into(),
            ));
        }
        let cfg = crate::layers::qwen4_qsa::paged::QsaPagedCfg {
            tokens_per_block: page,
            compress: ix.compress,
            ring_size: 8,
        };
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // 每步的 host 表 + 位置/槽位张量（owner 先建完，再借出视图）。
        let mut owners: Vec<crate::layers::qwen4_qsa::QsaStepOwned> = Vec::with_capacity(depth);
        let mut pos_t: Vec<TensorOps> = Vec::with_capacity(depth);
        let mut slots_t: Vec<TensorOps> = Vec::with_capacity(depth);
        let mut lens_t: Vec<TensorOps> = Vec::with_capacity(depth);
        let mut push_step = |owners: &mut Vec<_>,
                             pos_t: &mut Vec<TensorOps>,
                             slots_t: &mut Vec<TensorOps>,
                             lens_t: &mut Vec<TensorOps>,
                             base: usize,
                             t: usize|
         -> Result<(), ModelError> {
            let step = crate::layers::qwen4_qsa::QsaStepOwned::build(
                cfg,
                &[base + t],
                &[0, t],
                &[draft.blocks],
                draft.gmax,
            )?;
            let slots: Vec<f32> = (base..base + t)
                .map(|p| (draft.blocks[p / page] * page as u32 + (p % page) as u32) as f32)
                .collect();
            let lens: Vec<f32> = (0..t).map(|i| (base + i + 1) as f32).collect();
            let posv: Vec<f32> = (base..base + t).map(|p| p as f32).collect();
            owners.push(step);
            pos_t.push(TensorOps::from_host(Dtype::F32, vec![t], &f32b(&posv)));
            slots_t.push(TensorOps::from_host(Dtype::F32, vec![t], &f32b(&slots)));
            lens_t.push(TensorOps::from_host(Dtype::F32, vec![t], &f32b(&lens)));
            Ok(())
        };
        push_step(
            &mut owners,
            &mut pos_t,
            &mut slots_t,
            &mut lens_t,
            base_pos,
            m1,
        )?;
        for j in 1..depth {
            push_step(
                &mut owners,
                &mut pos_t,
                &mut slots_t,
                &mut lens_t,
                base_pos + m1 + (j - 1),
                1,
            )?;
        }
        let steps: Vec<crate::layers::qwen4_mtp::MtpStepTensors<'_>> = (0..depth)
            .map(|i| crate::layers::qwen4_mtp::MtpStepTensors {
                pos: &pos_t[i],
                slots: &slots_t[i],
                lens: &lens_t[i],
                tables: owners[i].tables(),
            })
            .collect();
        self.mtp_propose_ext_tables(
            tokens,
            hiddens,
            &steps[0],
            &steps[1..],
            depth,
            draft.kv,
            draft.cache,
            rope,
            env,
        )
    }

    /// **MTP 草稿链（表驱动）**：extend 与 K−1 链步的全部输入面都是
    /// `TensorOps`（propose 图的一次捕获、每轮填槽）。
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_propose_ext_tables(
        &self,
        tokens: &TensorOps,
        hiddens: &TensorOps,
        ext: &crate::layers::qwen4_mtp::MtpStepTensors<'_>,
        chain: &[crate::layers::qwen4_mtp::MtpStepTensors<'_>],
        depth: usize,
        kv: &KvBuffers,
        cache: &QsaLayerCache,
        rope: &crate::layers::rope::Rope,
        env: crate::env::EnvProvider,
    ) -> Result<TensorOps, ModelError> {
        if depth == 0 {
            return Err(ModelError::Msg(
                "Qwen4 mtp_propose_ext_tables: depth 必须 > 0".into(),
            ));
        }
        let m1 = tokens.shape()[0];
        if m1 == 0 || hiddens.shape() != [m1, self.hc * self.hidden] {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_propose_ext_tables: tokens {:?} / hiddens {:?} 形状不符（期望 [m1] / [m1, {}]）",
                tokens.shape(),
                hiddens.shape(),
                self.hc * self.hidden
            )));
        }
        if chain.len() != depth - 1 {
            return Err(ModelError::Msg(format!(
                "Qwen4 mtp_propose_ext_tables: chain {} ≠ depth-1 = {}",
                chain.len(),
                depth - 1
            )));
        }
        let emb = self.embed.embed(tokens, m1);
        let out = self.mtp_draft_step_tables(hiddens, &emb, ext, kv, cache, rope, env)?;
        // extend 末行 = 链种子（`res_hc` 展平给下一步；head_mix 给 lm_head）
        let mut h = out.h.slice_view(
            (m1 - 1) * self.hc * self.hidden,
            vec![1, self.hc * self.hidden],
        );
        let mut logits = self.embed.lm_head_matmul_cap(
            &out.y
                .slice_view((m1 - 1) * self.hidden, vec![1, self.hidden]),
            &env.gguf,
            self.mtp_head_rows,
        );
        let mut tok = crate::ops::argmax_f32idx(&logits, self.mtp_logits_rows(), 0);
        let mut drafts = vec![tok.clone()];
        for step in chain {
            let e = self.embed.embed(&tok, 1);
            let o = self.mtp_draft_step_tables(&h, &e, step, kv, cache, rope, env)?;
            logits = self
                .embed
                .lm_head_matmul_cap(&o.y, &env.gguf, self.mtp_head_rows);
            tok = crate::ops::argmax_f32idx(&logits, self.mtp_logits_rows(), 0);
            drafts.push(tok.clone());
            h = o.h;
        }
        let refs: Vec<&TensorOps> = drafts.iter().collect();
        Ok(crate::layers::concat_rows(&refs, 1, 1))
    }

    /// **MTP 的 paged 层视图**（runtime 的 layer 0）。`Qwen4Model::forward_mtp`
    /// 内部自动注入（`ForwardCtx::with_paged`），外部只在诊断/探针时需要。
    pub fn mtp_paged_layer(&self) -> Option<&paged::PagedExpertLayer> {
        self.mtp_paged.as_ref().and_then(|rt| rt.layers.first())
    }

    /// **MTP 的 paged 专家档**（K=E 全驻留；`None` = 无 MTP 档）。
    pub fn mtp_paged_spec(&self) -> Option<paged::PagedSpec> {
        self.mtp.as_ref().and_then(|m| m.paged_spec())
    }

    /// **MTP 专家 runtime attach**（装载期，主 attach 之后）。
    pub fn attach_mtp_paged(&mut self, runtime: paged::PagedRuntime) -> Result<(), ModelError> {
        if self.mtp_paged.is_some() {
            return Err(ModelError::Msg(
                "Qwen4Model: MTP Paged Experts 已 attach（重复）".into(),
            ));
        }
        let want = self.mtp_paged_spec().ok_or_else(|| {
            ModelError::Msg("Qwen4Model: 本档无 MTP paged 专家（拒绝 attach）".into())
        })?;
        if want != runtime.spec {
            return Err(ModelError::Msg(format!(
                "Qwen4Model: attach 的 MTP PagedSpec {:?} ≠ 构造期 {want:?}",
                runtime.spec
            )));
        }
        self.mtp_paged = Some(runtime);
        Ok(())
    }

    pub fn hidden(&self) -> usize {
        self.hidden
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
            ts_buf: ctx.ts_buf.clone(),
            attn_v2: ctx.attn_v2.clone(),
            prefill_split: ctx.prefill_split.clone(),
            v2_bt8: ctx.v2_bt8,
            xqa: ctx.xqa.clone(),
            vlm_image: ctx.vlm_image,
            vlm_rope: ctx.vlm_rope,
            q_sink: ctx.q_sink,
            paged: None,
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

    /// 4-stream 主干 + 可选 DFlash2 taps：在**完成层输出**处按
    /// `tap_ids` 收集 `mean(4 streams)`（SGLang Qwen4 capture 同义）。
    fn forward_streams_ple_taps(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
        ple: Option<&PleRun>,
        tap_ids: &[usize],
    ) -> (Vec<TensorOps>, Vec<TensorOps>) {
        let emb = self.embed.forward(ids, ctx).tag("embed");
        let emb = self.vlm_inject(emb, ctx);
        // HF：hidden_states.repeat(1, 1, hc_count) —— 初始 4 条流内容相同。
        let mut streams: Vec<TensorOps> = (0..self.hc).map(|_| emb.clone()).collect();
        let mut taps: Vec<Option<TensorOps>> = (0..tap_ids.len()).map(|_| None).collect();
        let (mut kvi, mut gi) = (0usize, 0usize);
        for (li, layer) in self.layers.iter().enumerate() {
            let mut sub = self.layer_ctx(ctx, kvi, gi);
            if let Some(pr) = self.paged.as_ref() {
                sub.paged = pr.layers.get(li);
            }
            streams = layer.forward_streams(&streams, &sub);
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
                    (Some(run), Some(pl)) => qwen4_ple::inject(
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
                                format!("Qwen4Model: 传了 PLE 输入，但本模型没有 PLE 层"),
                            )
                        })
                        .collect(),
                };
            }
            let tag = format!("L{li}.{}", if layer.is_full() { "qsa" } else { "gdn" });
            streams = streams.into_iter().map(|s| s.tag(tag.clone())).collect();
            if let Some(pos) = tap_ids.iter().position(|id| *id == li) {
                taps[pos] = Some(mean_hc_streams(&streams, self.hidden, li));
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
            // **在线热度档**（`[store.moe] heat_dump`）：给了路径就把每层每专家
            // 的路由行数累积写成 STRP v1（下一次可用 `profile = 该档` 做热度
            // 放置）。写入是整模一次（首层触发），host 直读、零 dtoh。
            if let Some(path) = pr.spec.heat_dump.as_ref() {
                if ctx.tokens >= 2 {
                    if let Some(hist) = pr.read_hist() {
                        if let Err(e) = crate::layers::moe::paged::write_heat_profile(path, &hist) {
                            owl_shared::log_info!(
                                "paged",
                                "heat_dump {} 写入失败: {e}",
                                path.display()
                            );
                        }
                    }
                }
            }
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

    /// **MTP 的 `h` 输入**：末层 4 条 HC stream 拼成 `[T, hc*hidden]`
    /// （`final_hc` mixer **之前**，llama.cpp `graph_mtp` 同语义）。
    pub fn hc_residual(&self, streams: &[TensorOps], tokens: usize) -> TensorOps {
        crate::layers::concat_cols(&streams.iter().collect::<Vec<_>>(), tokens, self.hidden)
    }

    /// 最终 HC 混合（其 `hc_norm` 就是检查点的最终 norm，pre-lm_head）。
    pub fn last_hidden(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let streams = self.forward_streams(ids, ctx);
        self.final_hidden_from_streams(&streams, ctx.tokens, ctx)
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

    fn last_hidden(&self, ids: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        Qwen4Model::last_hidden(self, ids, ctx)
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

    fn last_hidden_and_h(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Option<(TensorOps, TensorOps)> {
        self.hidden_and_h(ids, ctx)
    }

    fn mtp_hc(&self) -> usize {
        if self.mtp.is_some() {
            self.hc
        } else {
            1
        }
    }

    fn fold_tree(
        &self,
        rec: &[TensorOps],
        gdns_in: &[crate::layers::gdn::GdnBuffers],
        gdns_out: &[crate::layers::gdn::GdnBuffers],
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
        // **4 层一组**（2026-12-13）：同 `spec::fold_tree` 的判据；非快路/replay3
        // 逐层回退（行为逐字不变）。
        let mut dims: Option<(usize, usize, usize, usize)> = None;
        let mut groupable = !scalar;
        let mut gchk = 0usize;
        for layer in &self.layers {
            let Some(net) = layer.gdn_mixer() else {
                continue;
            };
            if !net.fold_replay3() {
                groupable = false;
            }
            let qn = rec[gchk * per + 3].shape();
            let vc = rec[gchk * per + 5].shape();
            if qn.len() != 3 || vc.len() != 3 || qn[2] != 128 || (vc[1] * vc[2]) % 32 != 0 {
                groupable = false;
            } else {
                let d = (vc[1], qn[1], qn[2], vc[2]);
                match dims {
                    None => dims = Some(d),
                    Some(x) if x != d => groupable = false,
                    _ => {}
                }
            }
            gchk += 1;
        }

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
        let mut roots = Vec::with_capacity(4 * n_gdn);
        let mut gi = 0usize;
        for layer in &self.layers {
            let Some(net) = layer.gdn_mixer() else {
                continue;
            };
            let rec8 = &rec[gi * per..(gi + 1) * per];
            let r = crate::layers::gdn::fold_layer(
                net,
                rec8,
                &gdns_in[gi],
                &gdns_out[gi],
                slots,
                slot_host,
                cu,
                m1,
                scalar,
            );
            if groupable {
                for root in r.iter().take(r.len().saturating_sub(1)) {
                    roots.push(root.clone());
                }
                let vc_shape = rec8[5].shape();
                let out = TensorOps::uninit(Dtype::F16, vec![m1, vc_shape[1], vc_shape[2]]);
                grouped.push((
                    rec8[3].clone(),
                    rec8[4].clone(),
                    rec8[5].clone(),
                    rec8[6].clone(),
                    rec8[7].clone(),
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
            let (nv, nk, kd, hv) =
                dims.ok_or_else(|| ModelError::Msg("Qwen4 fold_tree: 分组档缺 GDN 几何".into()))?;
            for chunk in grouped.chunks(4) {
                let mut four = chunk.to_vec();
                while four.len() < 4 {
                    four.push(four.last().expect("chunk 非空").clone());
                }
                let g = [0usize, 1, 2, 3].map(|i| crate::layers::gdn::GdnRec4 {
                    q: &four[i].0,
                    k: &four[i].1,
                    v: &four[i].2,
                    g: &four[i].3,
                    beta: &four[i].4,
                    state: &four[i].5,
                    state_out: Some(&four[i].6),
                    out: &four[i].7,
                });
                roots.push(crate::layers::gdn::recurrence_varlen4(
                    g,
                    slots,
                    cu,
                    nv,
                    nk,
                    kd,
                    hv,
                    1.0 / (kd as f32).sqrt(),
                    chunk.len(),
                ));
            }
        }
        if gi != n_gdn {
            return Err(ModelError::Msg(format!(
                "Qwen4 fold_tree: 模型 GDN 层数 {gi} ≠ 状态组 {n_gdn}"
            )));
        }
        Ok(roots)
    }
}

impl Loadable for Qwen4Model {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self.embed.layout(ctx).map_keys(|k| self.keys.embed_key(k));
        if let Some(lm) = self.embed.layout_lm_head(ctx) {
            ops = ops.chain(lm.map_keys(|k| self.keys.head_key(k)));
        }
        for (i, layer) in self.layers.iter().enumerate() {
            ops = ops.chain(layer.layout(ctx).map_keys(|k| self.keys.layer_key(i, k)));
        }
        // PLE 的权重落在注入点那一层的 `ple.*` 下（官方
        // `layers.{id-1}.ple.{key_proj,value_proj,norm_*,conv1d}`）。
        if let (Some(ple), Some(i)) = (self.ple.as_ref(), self.ple_layer) {
            ops = ops.chain(ple.layout(ctx).map_keys(|k| self.keys.layer_key(i, k)));
        }
        if let Some(mtp) = self.mtp.as_ref() {
            ops = ops.chain(mtp.layout(ctx));
        }
        ops.chain(
            self.final_hc
                .layout(ctx)
                .map_keys(|k| self.keys.global_key(k)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::hyper::{HyperConnection, HyperRole};
    use crate::layers::mlp::Mlp;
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
                crate::layers::moe::MoeSpec::new(8, 4, 2, 16, 16, true).unwrap(),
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
        let run = crate::layers::qwen4_ple::PleRun {
            emb: TensorOps::zeros(Dtype::F16, vec![t, model.ple().unwrap().embed_dim()]),
            state: TensorOps::zeros(Dtype::F32, vec![1, hc * h, 9]),
            slots: TensorOps::zeros(Dtype::F32, vec![1]),
        };
        let ctx = ForwardCtx::minimal(t);
        let out = crate::layers::qwen4_ple::inject(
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
