//! Qwen4-35B-A3B 的 **MTP 头**（GGUF 自带草稿 `blk.40.nextn.*`）—— 2026-12-13 W19。
//!
//! 语义锚 = llama.cpp `src/models/qwen4exp.cpp:590-676`（`graph_mtp`），逐句对应：
//!
//! ```text
//! (h = target 末层的 HC 残差 [T, hc*H]（final mixer **之前**）, e = emb(next_t) [T, H])
//!   → h_norm = groupedRMS(h[hc][H], nextn.hnorm)      # 每条 stream 各自 ×(1+w)
//!   → e_norm = RMS(e, nextn.enorm)                    # 一次，广播到 hc 条
//!   → res_hc[c] = eh_proj @ concat(e_norm, h_norm[c]) # **逐 stream**，in = 2H
//!   → Qwen4DecoderLayer（attn_hc → QSA → combine；mlp_hc → MoE → combine）
//!   → flat = res_hc 展平（= 下一链步的 h）
//!   → head_mix = HyperConnection(Final, nextn.hc_head_*)  # 无 inject
//!   → y = head_mix（喂**共享** lm_head）
//! ```
//!
//! 与 AWQ 档的差别：GGUF 的 `nextn.eh_proj` 是**一个** `[H, 2H]` 张量
//! （AWQ 检查点预拆成 `fc_embedding`/`fc_hidden` 两半，语义同构）⇒ 本模块
//! 只留一个 `Linear`，前向按 stream 拼一次 GEMM（与 llama.cpp 的图同构）。
//!
//! 键面（全部走 `Qwen4GgufSource::gguf_name_of` 的 MTP 前缀）：
//! - `mtp.nextn.{hnorm,enorm,eh_proj}` → `blk.40.nextn.*`
//! - `mtp.layers.0.*` → `blk.40.*`（MTP 层 = 一层完整 Qwen4：QSA + MoE + HC×2）
//! - `mtp.hyper_connection_mixer.*` → `blk.40.nextn.hc_head_*`

use crate::contract::ModelError;
use crate::formats::qwen4::{LayerKind, Qwen4Convention};
use crate::layers::linear::Linear;
use crate::layers::narrow_strided;
use crate::layers::qwen35::gdn::GdnOptions;
use crate::layers::qwen4::hyper::{HyperConnection, HyperRole};
use crate::layers::qwen4::moe::paged;
use crate::layers::qwen4::qsa::Qwen4QsaIndexerCfg;
use crate::layers::qwen4::{build_decoder_layer, Qwen4DecoderLayer};
use crate::module::{
    ForwardCtx, KeyConvention, Loadable, LoaderCtx, LoaderOps, Module, PlanSource,
    Weight,
};
use crate::TensorOps;

/// MTP 单步的两个出口。
///
/// - `h` = `res_hc` 展平 `[T, hc*H]` —— **下一链步的输入**（llama.cpp `t_h_nextn`）；
/// - `y` = `head_mix(res_hc)` `[T, H]` —— 喂共享 `lm_head` 的 hidden。
///
/// 两个都要：只留 `y` 会让链步拿错残差（head_mix 不是恒等）。
pub struct MtpOut {
    pub h: TensorOps,
    pub y: TensorOps,
}

/// **MTP 输入面的两种检查点形态**（2026-12-14）：
/// - `Gguf`：`mtp.nextn.{hnorm,enorm,eh_proj}`，`eh_proj` 是 `[H, 2H]` 一块；
/// - `Hf`（AWQ/safetensors）：`mtp.pre_fc_norm_{hidden,embedding}` + `mtp.fc_embedding`
///   与 `mtp.fc_hidden` 两块 `[H, H]`（= 同一 `eh_proj` 的列半拆，llama.cpp 的
///   `mtp.fc_embedding/fc_hidden`）。数值含义相同，只是权重文件的分法不同。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpFrontKind {
    Gguf,
    Hf,
}

/// MTP 输入面：`h [T, hc*H]` + `e [T, H]` → `hc` 条 `[T, H]` stream。
pub struct MtpFront {
    kind: MtpFrontKind,
    norm_hidden: Weight,
    norm_embedding: Weight,
    eh_proj: Option<Linear>,
    /// HF 档：`fc_embedding`（吃 e_norm）与 `fc_hidden`（吃每条 stream）
    fc_embedding: Option<Linear>,
    fc_hidden: Option<Linear>,
    hc: usize,
    hidden: usize,
    eps: f32,
}

impl MtpFront {
    /// `src` 用**检查点全键**取计划（GGUF `mtp.nextn.eh_proj` / HF `mtp.fc_*`）。
    pub fn new(
        src: PlanSource<'_>,
        hc: usize,
        hidden: usize,
        eps: f32,
        kind: MtpFrontKind,
    ) -> Self {
        assert!(hc > 0 && hidden > 0, "MtpFront: hc/hidden 必须 > 0");
        match kind {
            MtpFrontKind::Gguf => Self {
                kind,
                norm_hidden: Weight::new("hnorm", vec![hc * hidden]),
                norm_embedding: Weight::new("enorm", vec![hidden]),
                eh_proj: Some(Linear::new(
                    "eh_proj",
                    hidden,
                    2 * hidden,
                    src.at("mtp.nextn.eh_proj", hidden, 2 * hidden),
                )),
                fc_embedding: None,
                fc_hidden: None,
                hc,
                hidden,
                eps,
            },
            MtpFrontKind::Hf => Self {
                kind,
                norm_hidden: Weight::new("pre_fc_norm_hidden", vec![hc * hidden]),
                norm_embedding: Weight::new("pre_fc_norm_embedding", vec![hidden]),
                eh_proj: None,
                fc_embedding: Some(Linear::new(
                    "fc_embedding",
                    hidden,
                    hidden,
                    src.at("mtp.fc_embedding", hidden, hidden),
                )),
                fc_hidden: Some(Linear::new(
                    "fc_hidden",
                    hidden,
                    hidden,
                    src.at("mtp.fc_hidden", hidden, hidden),
                )),
                hc,
                hidden,
                eps,
            },
        }
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    /// `h: [T, hc*H]`，`e: [T, H]` ⇒ `hc` 条 `[T, H]`。
    pub fn forward(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Result<Vec<TensorOps>, ModelError> {
        let width = self.hc * self.hidden;
        if h.shape().len() != 2 || h.shape()[1] != width {
            return Err(ModelError::Msg(format!(
                "MtpFront: h 形状 {:?}，期望 [T, {width}]",
                h.shape()
            )));
        }
        if e.shape().len() != 2 || e.shape()[1] != self.hidden {
            return Err(ModelError::Msg(format!(
                "MtpFront: e 形状 {:?}，期望 [T, {}]",
                e.shape(),
                self.hidden
            )));
        }
        let t = h.shape()[0];
        // 组 RMS（逐 stream，×1+w）；embedding 一条再广播。
        let w = self.norm_hidden.decl();
        let mut streams = Vec::with_capacity(self.hc);
        for c in 0..self.hc {
            let hx = narrow_strided(
                h,
                t,
                width,
                c * self.hidden,
                self.hidden,
                vec![t, self.hidden],
            );
            let wc = narrow_strided(
                &w,
                1,
                width,
                c * self.hidden,
                self.hidden,
                vec![self.hidden],
            );
            streams.push(hx.rmsnorm(&wc, self.eps, true));
        }
        let en = e.rmsnorm(&self.norm_embedding.decl(), self.eps, true);
        match self.kind {
            MtpFrontKind::Gguf => Ok(streams
                .iter()
                .map(|xn| {
                    // llama.cpp: `eh_proj @ concat(e_norm, h_norm_c)`（e 在前）
                    let cat = crate::layers::concat_cols(&[&en, xn], t, self.hidden);
                    self.eh_proj
                        .as_ref()
                        .expect("Gguf 档 eh_proj 必在")
                        .forward(&cat, ctx)
                })
                .collect()),
            MtpFrontKind::Hf => {
                // HF：`y_c = fc_hidden·h_norm_c + fc_embedding·e_norm`
                let fe = self
                    .fc_embedding
                    .as_ref()
                    .expect("Hf 档 fc_embedding 必在")
                    .forward(&en, ctx);
                Ok(streams
                    .iter()
                    .map(|xn| {
                        let fh = self
                            .fc_hidden
                            .as_ref()
                            .expect("Hf 档 fc_hidden 必在")
                            .forward(xn, ctx);
                        fh.add(&fe)
                    })
                    .collect())
            }
        }
    }
}

impl Loadable for MtpFront {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let kind = self.kind;
        self.norm_hidden
            .layout(ctx)
            .chain(self.norm_embedding.layout(ctx))
            .chain(match self.kind {
                MtpFrontKind::Gguf => self
                    .eh_proj
                    .as_ref()
                    .map(|l| l.layout(ctx))
                    .expect("Gguf 档 eh_proj 必在"),
                MtpFrontKind::Hf => self
                    .fc_embedding
                    .as_ref()
                    .map(|l| l.layout(ctx))
                    .expect("Hf 档 fc_embedding 必在")
                    .chain(
                        self.fc_hidden
                            .as_ref()
                            .map(|l| l.layout(ctx))
                            .expect("Hf 档 fc_hidden 必在"),
                    ),
            })
            .map_keys(move |k| match kind {
                MtpFrontKind::Gguf => format!("mtp.nextn.{k}"),
                // HF/safetensors：`Weight` 的 layout 只出局部名（无后缀），
                // 而检查点键是 `mtp.pre_fc_norm_*/fc_*.weight` ⇒ 补 `.weight`；
                // `Linear` 的键本来就带 `.weight`（量化档还会带 `.scales` 等），原样。
                MtpFrontKind::Hf => {
                    // 只出裸局部名时补 `.weight`；`Linear` 的键本就带后缀，原样
                    if k.ends_with(".weight") || k.contains(".scales") || k.contains(".zeros") {
                        format!("mtp.{k}")
                    } else {
                        format!("mtp.{k}.weight")
                    }
                }
            })
    }
}

/// **MTP 头** = 输入面 + 一整层 Qwen4（QSA+MoE）+ 全局 HC head mix。
pub struct Qwen4Mtp {
    front: MtpFront,
    layer: Qwen4DecoderLayer,
    head: HyperConnection,
    /// 键约定（与主干同一份；MTP 层用 `layer_key(trunk, ..)` 拼 `layers.{trunk}.`）
    keys: Qwen4Convention,
    /// MTP 层的层号（= `trunk_layers()`，GGUF 里就是 `blk.{trunk}`）
    mtp_layer: usize,
    hc: usize,
    hidden: usize,
    /// **路由专家的运行时**（paged 档；K=E 全驻留的**第二份** bank）。
    /// `None` = 全驻留档（专家进 Linear 表）或引擎尚未 attach ——
    /// 后者在前向里**响亮毒化**（不静默缺专家，见施工单 §37.5-5）。
    paged: Option<paged::PagedRuntime>,
}

impl Qwen4Mtp {
    /// 用**计划源**构造：MTP 层取 `src.at_layer(mtp_layer)`（GGUF = `blk.{trunk}`），
    /// head mixer 的键走 `mtp.hyper_connection_mixer.*`。
    ///
    /// `paged = None` ⇒ MTP 的 256 个路由专家**全驻留**（≈430 MiB，见施工单 §4.3）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_src(
        t: &crate::formats::qwen4::Qwen4TextCfg,
        src: PlanSource<'_>,
        keys: Qwen4Convention,
        mtp_layer: usize,
        kind: LayerKind,
        moe: crate::layers::qwen4::moe::MoeSpec,
        gdn_options: GdnOptions,
        paged: Option<&paged::PagedSpec>,
    ) -> Result<Self, ModelError> {
        Self::new_src_kind(
            t,
            src,
            keys,
            mtp_layer,
            kind,
            moe,
            gdn_options,
            paged,
            MtpFrontKind::Gguf,
        )
    }

    /// 同 [`Self::new_src`]，但显式给输入面形态（AWQ 档 = [`MtpFrontKind::Hf`]）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_src_kind(
        t: &crate::formats::qwen4::Qwen4TextCfg,
        src: PlanSource<'_>,
        keys: Qwen4Convention,
        mtp_layer: usize,
        kind: LayerKind,
        moe: crate::layers::qwen4::moe::MoeSpec,
        gdn_options: GdnOptions,
        paged: Option<&paged::PagedSpec>,
        front_kind: MtpFrontKind,
    ) -> Result<Self, ModelError> {
        let front = MtpFront::new(src, t.hc_count, t.hidden_size, t.rms_norm_eps, front_kind);
        let layer = build_decoder_layer(
            t,
            kind,
            mtp_layer,
            src.at_layer(mtp_layer),
            moe,
            paged,
            gdn_options,
        )?;
        // head mix 是**模块级**件（llama.cpp `nextn.hc_head_*`）；计划逐键取，
        // 无 inject（`HyperRole::Final`）。
        let head = HyperConnection::new_src(
            HyperRole::Final,
            Some(mtp_layer),
            t.hc_count,
            t.hidden_size,
            t.hc_lowrank,
            t.rms_norm_eps,
            src,
        )
        .with_fusion(crate::layers::qwen4::hyper::HcFusion::Fused);
        Ok(Self {
            front,
            layer,
            head,
            keys,
            mtp_layer,
            hc: t.hc_count,
            hidden: t.hidden_size,
            paged: None,
        })
    }

    /// **挂上 MTP 的专家 bank**（引擎侧第二份 K=E bank；幂等拒）。
    pub fn attach_paged(&mut self, runtime: paged::PagedRuntime) -> Result<(), ModelError> {
        if self.paged.is_some() {
            return Err(ModelError::Msg(
                "Qwen4Mtp::attach_paged: 已 attach 过（幂等拒）".into(),
            ));
        }
        if runtime.layers.len() != 1 {
            return Err(ModelError::Msg(format!(
                "Qwen4Mtp::attach_paged: MTP 只有 1 层，得到 {} 层 runtime",
                runtime.layers.len()
            )));
        }
        // **spec 等值校验**（2026-12-17 复核；与 `Qwen4Model::attach_paged` 同律）：
        // bank 的几何/量化/槽数必须与模型构造期声明一致 —— 分家时前向才发现
        // （`paged.experts != spec.local_experts()` 的毒化）已经太晚。
        let declared = self.paged_spec().ok_or_else(|| {
            ModelError::Msg(
                "Qwen4Mtp::attach_paged: 模型未声明 paged 专家档（new_src 漏传 paged?）".into(),
            )
        })?;
        if runtime.spec != declared {
            return Err(ModelError::Msg(format!(
                "Qwen4Mtp::attach_paged: bank 的 PagedSpec 与模型声明不一致（bank {:?} ≠ 声明 {:?}）",
                runtime.spec, declared
            )));
        }
        self.paged = Some(runtime);
        Ok(())
    }

    /// 本层的专家视图（引擎构造 `ForwardCtx.paged` 用）。
    pub fn paged_layer(&self) -> Option<&paged::PagedExpertLayer> {
        self.paged.as_ref().and_then(|p| p.layers.first())
    }

    /// 本档是不是 paged 专家档（引擎据此要求 attach，否则前向毒化）。
    pub fn needs_paged(&self) -> bool {
        self.layer.paged_spec().is_some()
    }

    /// MTP 层声明的 paged 规格（bank 构建的**唯一**几何真源）。
    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.layer.paged_spec()
    }

    /// 专家 bank 在场判据：paged 档缺 bank = **前向静默缺专家**
    /// （施工单 §37.5-5）⇒ 这里响亮拒，不赌“反正会算出来”。
    fn experts_ready(&self) -> Result<(), ModelError> {
        if self.needs_paged() && self.paged.is_none() {
            return Err(ModelError::Msg(
                "Qwen4Mtp: paged 专家档未 attach bank（前向会缺专家）—— \
                 引擎需照 `build_qwen4_paged_gguf` 给 MTP 建第二份 K=E bank"
                    .into(),
            ));
        }
        Ok(())
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    /// `mtp_h` 出口宽度（`hc * hidden`）。
    pub fn h_cols(&self) -> usize {
        self.hc * self.hidden
    }

    /// QSA indexer 几何（草稿链的 page/compress 由它派生）。
    pub fn indexer_cfg(&self) -> Option<Qwen4QsaIndexerCfg> {
        self.layer.qsa_indexer_cfg()
    }

    /// 无 selection 档（对照臂）。
    pub fn forward_streams(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Result<MtpOut, ModelError> {
        self.experts_ready()?;
        let streams = self.front.forward(h, e, ctx)?;
        let streams = self.layer.forward_streams(&streams, ctx);
        Ok(self.mix_and_flatten(&streams, ctx))
    }

    /// **KV-only 前向**（MTP catch-up，2026-12-15）：front → 一层的
    /// `attn_hc.mix` + QSA 的 `K0 写 / compress / carry`，到此为止。
    ///
    /// 与 [`Self::forward_streams`] 的差别只是"不建后面那些节点"：链 KV 由
    /// 同一批投影与写核产生 ⇒ **逐位同**；被省掉的是注意力（T=2048 时
    /// 20 ms/chunk）、MoE、两组 combine 与 head_mix —— 它们的产物在
    /// catch-up 里本来就被丢弃。返回副作用根。
    pub fn forward_kv_only(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Result<Vec<TensorOps>, ModelError> {
        // 专家 bank 不在场 = MoE 层会响亮毒化；catch-up 不跑 MoE，但沿用同一道门
        // （配置错时仍要在第一处报出来，不让"少跑一段"掩盖它）。
        self.experts_ready()?;
        let streams = self.front.forward(h, e, ctx)?;
        self.layer.forward_kv_only(&streams, ctx)
    }

    /// 生产档：QSA selection 由调用方（draft indexer / 引擎）供给。
    pub fn forward_with_selection(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> Result<MtpOut, ModelError> {
        self.experts_ready()?;
        let streams = self.front.forward(h, e, ctx)?;
        let streams = self
            .layer
            .forward_streams_with_selection(&streams, ctx, selection, valid);
        Ok(self.mix_and_flatten(&streams, ctx))
    }

    /// 两条出口：`res_hc` 展平（链步输入）+ head_mix（lm_head 输入）。
    fn mix_and_flatten(&self, streams: &[TensorOps], ctx: &ForwardCtx) -> MtpOut {
        let tokens = streams.first().map(|s| s.shape()[0]).unwrap_or(0);
        let refs: Vec<&TensorOps> = streams.iter().collect();
        let h = crate::layers::concat_cols(&refs, tokens, self.hidden);
        let y = self.head.mix(streams, ctx).mixed;
        MtpOut { h, y }
    }
}

impl Loadable for Qwen4Mtp {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // front 用模块级键（`mtp.nextn.*`）；层本体与 head mix 走**逐层语法**
        // （`layers.{trunk}.*` ⇒ GGUF `blk.{trunk}.*`，含 `nextn.hc_head_*`）。
        let i = self.mtp_layer;
        self.front
            .layout(ctx)
            .chain(
                self.layer
                    .layout(ctx)
                    .map_keys(|k| self.keys.layer_key(i, k)),
            )
            // head mix 是**模块级**件：`hyper_connection_mixer.*`（角色 Final）
            // → `mtp.hyper_connection_mixer.*` ⇒ GGUF `blk.{trunk}.nextn.hc_head_*`
            .chain(self.head.layout(ctx).map_keys(move |k| {
                // 字面 `mtp` 档（AWQ/safetensors）：`Weight` 只出裸局部名 ⇒ 补 .weight
                if self.keys.is_literal_mtp() && !k.ends_with(".weight") {
                    format!("mtp.{k}.weight")
                } else {
                    format!("mtp.{k}")
                }
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Dtype;
    use crate::module::QuantPlan;
    use owl_macros::owl_test;

    /// **真文件键面门**（2026-12-13 W19）：用真 GGUF 源把 `Qwen4Mtp` 整份
    /// `layout()` 的 want 逐条解析一遍 —— 任何一条解析不到就是 boot 期"缺键"，
    /// 这是 AWQ 线 `mtp.pre_fc_norm_hidden` 现形的同一道门。
    #[test]
    fn gguf_mtp_layout_keys_resolve_on_real_file() {
        use crate::formats::qwen4::gguf_source::Qwen4GgufSource;
        use crate::module::{LlamaFamily, SourceFacts};
        let Ok(dir) = std::env::var("OWL_QWEN4_GGUF_DIR") else {
            return;
        };
        let first = std::fs::read_dir(&dir)
            .expect("读目录")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
            .unwrap_or_else(|| panic!("目录里没有 -00001-of- 分片: {dir}"));
        let src = Qwen4GgufSource::open(&first).expect("打开 GGUF 源");
        let kv = src.kv();
        let cfg = kv.to_qwen4_cfg().expect("KV→cfg");
        let moe = crate::layers::qwen4::moe::MoeSpec::new(
            cfg.text.hidden_size,
            cfg.text.moe.num_experts,
            cfg.text.moe.top_k,
            cfg.text.moe.intermediate_size,
            cfg.text.moe.shared_intermediate_size,
            cfg.text.moe.norm_topk_prob,
        )
        .expect("MoeSpec");
        let keys = LlamaFamily::new("model.language_model");
        let plan = crate::module::PlanSource::keyed(
            &src,
            &keys,
            SourceFacts {
                norm_baked_plus_one: false,
                ..SourceFacts::GGUF
            },
        );
        let mtp = Qwen4Mtp::new_src(
            &cfg.text,
            plan,
            Qwen4Convention::new("model.language_model"),
            kv.trunk_layers(),
            LayerKind::IndexedAttention,
            moe,
            GdnOptions {
                act_silu: cfg.text.gdn.output_gate_type == "silu",
                split_proj: true,
                selective_f16_qkv: false,
            },
            // MTP 的路由专家走**同一条 paged 装载面**（K=E 全驻留；GGUF 块字节
            // 由引擎 bank 直发，模型侧不声明专家键）—— 与主干完全同路。
            Some(
                &crate::formats::qwen4::load::qwen4_gguf_paged_spec(
                    &src,
                    cfg.text.moe.local_experts,
                )
                .expect("paged spec"),
            ),
        )
        .expect("构造 Qwen4Mtp");
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        };
        let ops = mtp.layout(&ctx);
        let wants = ops.wants();
        let mut bad = Vec::new();
        for w in wants {
            if let Err(e) = src.kv().key_facts(src.set(), &w.key) {
                bad.push(format!("{}: {e}", w.key));
            }
        }
        assert!(
            bad.is_empty(),
            "MTP layout 有 {} 条 want 解析不到（前 8：{:?}）",
            bad.len(),
            &bad[..bad.len().min(8)]
        );
        let miss = plan.take_unresolved();
        assert!(
            miss.is_empty(),
            "计划表未解析键 {} 个: {:?}",
            miss.len(),
            &miss[..miss.len().min(8)]
        );
        eprintln!(
            "[gguf-mtp] Qwen4Mtp.layout() {} 条 want 全部解析 ✓",
            wants_len(&ops)
        );
    }

    /// **整模 + MTP 的装载面门**（host-only）：真 GGUF 源上
    /// `Qwen4Model::new_full_src` + `build_mtp` 之后，**整份 layout 的 want 逐条可解析**、
    /// `take_unresolved()` 为空，且 MTP 的两组键（`nextn.*` / `blk.40.*`）确实在表里。
    ///
    /// 这直接对应 AWQ 线 boot 期失败的那一步（`mtp.pre_fc_norm_hidden` 缺键）。
    #[test]
    fn gguf_model_with_mtp_builds_and_resolves() {
        use crate::formats::qwen4::gguf_source::Qwen4GgufSource;
        use crate::module::{LlamaFamily, SourceFacts};
        let Ok(dir) = std::env::var("OWL_QWEN4_GGUF_DIR") else {
            return;
        };
        let first = std::fs::read_dir(&dir)
            .expect("读目录")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
            .unwrap_or_else(|| panic!("目录里没有 -00001-of- 分片: {dir}"));
        let src = Qwen4GgufSource::open(&first).expect("打开 GGUF 源");
        let kv = src.kv();
        let cfg = kv.to_qwen4_cfg().expect("KV→cfg");
        let spec =
            crate::formats::qwen4::load::qwen4_gguf_paged_spec(&src, cfg.text.moe.local_experts)
                .expect("paged spec");
        let keys = LlamaFamily::new("model.language_model");
        let plan = crate::module::PlanSource::keyed(
            &src,
            &keys,
            SourceFacts {
                norm_baked_plus_one: false,
                ..SourceFacts::GGUF
            },
        );
        let mut model =
            crate::layers::qwen4::Qwen4Model::new_full_src(&cfg, plan, false, Some(spec.clone()))
                .expect("主干构造");
        model.build_mtp(&cfg, plan, Some(&spec)).expect("build_mtp");
        assert!(model.mtp.is_some());
        // 幂等拒
        assert!(
            model.build_mtp(&cfg, plan, Some(&spec)).is_err(),
            "重复 build_mtp 必须拒"
        );
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        };
        let ops = model.layout(&ctx);
        let wants = ops.wants();
        // 判据用 **WeightSource 面**（`elem_shape`）：它同时覆盖普通键、段键、
        // 专家键与 `ssm_out_perm` 这类**虚拟键**（后者不走 `key_facts`）。
        use crate::module::WeightSource;
        let mut bad = Vec::new();
        for w in wants {
            match src.elem_shape(&w.key) {
                Ok(Some(_)) => {}
                Ok(None) => bad.push(format!("{}: 源返回 None（无该键）", w.key)),
                Err(e) => bad.push(format!("{}: {e}", w.key)),
            }
        }
        assert!(
            bad.is_empty(),
            "整模+MTP 有 {} 条 want 解析不到（前 8：{:?}）",
            bad.len(),
            &bad[..bad.len().min(8)]
        );
        let miss = plan.take_unresolved();
        assert!(
            miss.is_empty(),
            "计划表未解析 {} 个: {:?}",
            miss.len(),
            &miss[..miss.len().min(8)]
        );
        // MTP 的两组键必须在表里（front/head 模块级 + 层本体逐层语法）
        let has = |needle: &str| wants.iter().any(|w| w.key.contains(needle));
        for needle in [
            "mtp.nextn.hnorm",
            "mtp.nextn.enorm",
            "mtp.nextn.eh_proj",
            "mtp.hyper_connection_mixer.hc_norm",
            "layers.40.self_attn.q_proj",
            "layers.40.attn_hyper_connection.hc_norm",
            "layers.40.mlp.shared_expert.gate_proj",
        ] {
            assert!(has(needle), "layout 缺 MTP 键 {needle}");
        }
        eprintln!(
            "[gguf-mtp] 整模 + MTP：{} 条 want 全部解析（含 blk.40 的 front/层/head）✓",
            wants.len()
        );
    }

    /// **GPU 数值门：`MtpFront` == 宿主参考**（2026-12-13 W19b）。
    ///
    /// 合成权重（以 0 为中心 ⇒ 同时验证 `×(1+w)`），f16 档：
    /// `forward` 的 `hc` 条 stream 必须与 `qwen4_ref::mtp_front`（同一套
    /// 组 RMS + 逐 stream `concat(e_norm,h_norm)` 一次 GEMM）逐元素贴合。
    #[owl_test(gpu)]
    async fn gpu_mtp_front_matches_reference() {
        use crate::formats::load::eval_load;
        use crate::formats::qwen4::reference::{mtp_front, MtpFrontWeights};
        use crate::testkit::{gpu_client, harvest_f16, Src};
        let (hc, hidden) = (4usize, 8usize);
        let width = hc * hidden;
        let eps = 1e-6f32;
        // 合成权重（f16 量化后再喂参考，两边同一份数值）
        let q = |v: f32| half::f16::from_f32(v).to_f32();
        let gen = |n: usize, k: f32, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| q(((i as f32 + k) * 0.37).sin() * amp))
                .collect()
        };
        let w_hn = gen(width, 1.0, 0.4);
        let w_en = gen(hidden, 7.0, 0.3);
        let w_eh = gen(hidden * 2 * hidden, 13.0, 0.5);
        let src: Src = [
            ("mtp.nextn.hnorm".to_string(), w_hn.clone()),
            ("mtp.nextn.enorm".to_string(), w_en.clone()),
            ("mtp.nextn.eh_proj".to_string(), w_eh.clone()),
        ]
        .into_iter()
        .collect();
        let front = MtpFront::new(QuantPlan::F16.into(), hc, hidden, eps, MtpFrontKind::Gguf);
        let mut gpu = gpu_client().await;
        let lctx = LoaderCtx {
            dtype: Dtype::F16,
            staging_mb: 128,
            ..Default::default()
        };
        eval_load(&front, &mut gpu, &src, &lctx)
            .await
            .expect("front 装载");
        // 输入：h [1, hc*H]（f16 量化）与 e [1, H]
        let h: Vec<f32> = (0..width)
            .map(|i| q(((i as f32) * 0.21).sin() * 0.7))
            .collect();
        let e: Vec<f32> = (0..hidden).map(|i| q(0.15 + 0.05 * i as f32)).collect();
        let hb: Vec<u8> = h
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let eb: Vec<u8> = e
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let ht = TensorOps::from_host(Dtype::F16, vec![1, width], &hb);
        let et = TensorOps::from_host(Dtype::F16, vec![1, hidden], &eb);
        let ctx = ForwardCtx::minimal(1);
        let streams = front.forward(&ht, &et, &ctx).expect("front forward");
        assert_eq!(streams.len(), hc);
        // 参考：同一份权重 / 输入（f32）
        let want = mtp_front(
            &h,
            &e,
            hc,
            hidden,
            eps,
            &MtpFrontWeights {
                norm_hidden: w_hn.clone(),
                norm_embedding: w_en.clone(),
                eh_proj: w_eh.clone(),
            },
        )
        .expect("ref mtp_front");
        let mut worst = 0f32;
        for c in 0..hc {
            let got = harvest_f16(&mut gpu, &streams[c]).await;
            for i in 0..hidden {
                worst = worst.max((got[i] - want[c * hidden + i]).abs());
            }
        }
        eprintln!("[mtp-front] GPU vs 宿主参考 max|Δ| = {worst:.3e}");
        assert!(worst < 5e-3, "MtpFront 数值偏离宿主参考：{worst:.3e}");
        gpu.close().await.expect("gpu close");
    }

    fn wants_len(ops: &LoaderOps) -> usize {
        ops.wants().len()
    }

    /// **声明面律**（不触设备）：`MtpFront::new` 的键/形状 + `layout` 的键面
    /// 必须是 `mtp.nextn.*`；`Qwen4Mtp::layout` 必须同时给出 front / 层 / head
    /// 三组键（层键由 `layers.{trunk}.` 逐层语法承担）。
    #[test]
    fn mtp_front_declares_gguf_keys() {
        let src = PlanSource::from(QuantPlan::F16);
        let f = MtpFront::new(src, 4, 2048, 1e-6, MtpFrontKind::Gguf);
        assert_eq!(f.hc(), 4);
        assert_eq!(f.hidden(), 2048);
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        };
        let keys: Vec<String> = f
            .layout(&ctx)
            .wants()
            .iter()
            .map(|w| w.key.clone())
            .collect();
        assert_eq!(
            keys,
            vec![
                "mtp.nextn.hnorm",
                "mtp.nextn.enorm",
                // F16 臂的 Linear 键不带 `.weight`（GGUF 块型臂带；源侧两者都认）
                "mtp.nextn.eh_proj",
            ],
            "front 键面"
        );
    }
}
