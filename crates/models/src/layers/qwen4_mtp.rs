//! Qwen4-35B-A3B 的 **MTP 头**（1 层 QSA+MoE，HC 包住）—— 2026-12-12 立项。
//!
//! 语义锚 = llama.cpp `src/models/qwen4exp.cpp:577-676`（`graph_mtp`）：
//!
//! ```text
//! (h = target 末层 HC 残差 [hc*H], e = emb(next_token) [H])
//!   → hnorm(h) 逐 stream RMS ×(1+w) / enorm(e) RMS ×(1+w)
//!   → streams[c] = fc_embedding@enorm + fc_hidden@hnorm_c
//!   → Qwen4DecoderLayer（attn_hc → QSA → combine；mlp_hc → MoE → combine）
//!   → head_mix（HyperConnection Role::Final，无 inject）→ [H]
//!   → 共享 lm_head（服务侧可换成 draft 子集头）
//! ```
//!
//! 张量前缀（AWQ 检查点）：`mtp.pre_fc_norm_*` / `mtp.fc_*` /
//! `mtp.hyper_connection_mixer.*` / `mtp.layers.0.*`。**全部 norm = ×(1+w)**
//! （本机权重实测以 0 为中心；与 `hyper.rs` 的 `w_off=true` 同律）。

use crate::contract::ModelError;
use crate::formats::qwen4::Qwen4Convention;
use crate::layers::hyper::{HyperConnection, HyperRole};
use crate::layers::linear::Linear;
use crate::layers::moe::paged;
use crate::layers::narrow_strided;
use crate::layers::qwen4::Qwen4DecoderLayer;
use crate::layers::qwen4_qsa::{QsaStepOwned, Qwen4QsaIndexerCfg};
use crate::module::{
    ForwardCtx, KvBuffers, Loadable, LoaderCtx, LoaderOps, Module, QuantPlan, StepKind, Weight,
};
use crate::TensorOps;

/// MTP 单步输出（llama.cpp `graph_mtp` 的两个出口）：
///
/// - `h` = `res_hc` 展平 `[T, hc*H]` —— **下一步链步的输入**（`t_h_nextn`）；
/// - `y` = `head_mix(res_hc)` `[T, H]` —— 喂共享 `lm_head` 的 hidden。
///
/// 两个都要：只留 `y` 会让链步拿错残差（head_mix 不是恒等）。
pub struct MtpOut {
    pub h: TensorOps,
    pub y: TensorOps,
}

/// **MTP 草稿 KV 的借用包**（engine 分配/持有；模型只读句柄）。
///
/// `blocks` 是该序列在草稿 KV 池里的物理页链（逻辑块 i = `blocks[i]`）；
/// `gmax` = 单请求可见 group 上界（smem 预算，engine 按池行数给）。
pub struct MtpDraftCache<'a> {
    pub kv: &'a KvBuffers,
    pub cache: &'a crate::layers::qwen4_qsa::QsaLayerCache,
    pub blocks: &'a [u32],
    pub gmax: usize,
}

/// **MTP 一步的「表驱动」输入面**（2026-12-12 propose 图）。
///
/// pos/slots/lens 与 QSA 小表全部是 `TensorOps`：eager 档由
/// `Qwen4Model::mtp_draft_step` 现场 `from_host`；图档由
/// `GraphPlan` 输入槽（每轮填值）提供。张量语义见 [`QsaStepTables`]。
pub struct MtpStepTensors<'a> {
    /// `[T]` F32：本步各 query 的绝对位置（RoPE 用）。
    pub pos: &'a TensorOps,
    /// `[T]` F32：草稿 KV 物理槽（Prefill 词形的 K0 写目标）。
    pub slots: &'a TensorOps,
    /// `[T]` F32：草稿 KV 可见长度（QSA 路不消费；保留与主模型同形）。
    pub lens: &'a TensorOps,
    /// QSA 小表（`QsaStepOwned` 或图输入槽）。
    pub tables: crate::layers::qwen4_qsa::QsaStepTables<'a>,
}

/// MTP 输入面：`h [T, hc*H]` + `e [T, H]` → `hc` 条 `[T, H]` stream。
pub struct MtpFront {
    norm_hidden: Weight,
    norm_embedding: Weight,
    fc_embedding: Linear,
    fc_hidden: Linear,
    hc: usize,
    hidden: usize,
    eps: f32,
}

impl MtpFront {
    pub fn new(hc: usize, hidden: usize, eps: f32, plan: QuantPlan) -> Self {
        assert!(hc > 0 && hidden > 0, "MtpFront: hc/hidden 必须 > 0");
        Self {
            norm_hidden: Weight::new("pre_fc_norm_hidden", vec![hc * hidden]),
            norm_embedding: Weight::new("pre_fc_norm_embedding", vec![hidden]),
            fc_embedding: Linear::new("fc_embedding", hidden, hidden, plan),
            fc_hidden: Linear::new("fc_hidden", hidden, hidden, plan),
            hc,
            hidden,
            eps,
        }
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
        let w = self.norm_hidden.decl();
        // 逐 stream：RMS(group = hidden) ×(1+w)，再做 fc_hidden。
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
            let xn = hx.rmsnorm(&wc, self.eps, true);
            streams.push(xn);
        }
        let en = e.rmsnorm(&self.norm_embedding.decl(), self.eps, true);
        let e_term = self.fc_embedding.forward(&en, ctx);
        Ok(streams
            .iter()
            .map(|xn| self.fc_hidden.forward(xn, ctx).add(&e_term))
            .collect())
    }
}

impl Loadable for MtpFront {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        self.norm_hidden
            .layout(ctx)
            .chain(self.norm_embedding.layout(ctx))
            .chain(self.fc_embedding.layout(ctx))
            .chain(self.fc_hidden.layout(ctx))
    }
}

/// **MTP 头** = 输入面 + 一整层 Qwen4（QSA+MoE）+ 全局 HC head mix。
pub struct Qwen4Mtp {
    front: MtpFront,
    layer: Qwen4DecoderLayer,
    head: HyperConnection,
    hc: usize,
    hidden: usize,
}

impl Qwen4Mtp {
    pub fn new(
        front: MtpFront,
        layer: Qwen4DecoderLayer,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
    ) -> Self {
        Self {
            front,
            layer,
            head: HyperConnection::new(HyperRole::Final, hc, hidden, lowrank, eps, QuantPlan::F16),
            hc,
            hidden,
        }
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    /// MTP 的 paged 专家档（K=E；引擎据此 build runtime）。
    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.layer.ffn_paged_spec()
    }

    /// 无 selection 档（`mixer = Full(Attention)` 的对照臂；生产 QSA 必须走下面的档）。
    pub fn forward_streams(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Result<MtpOut, ModelError> {
        let streams = self.front.forward(h, e, ctx)?;
        let streams = self.layer.forward_streams(&streams, ctx);
        Ok(self.mix_and_flatten(&streams, ctx.tokens, ctx))
    }

    /// 生产档：QSA selection 由调用方（draft indexer/引擎）供给。
    pub fn forward_with_selection(
        &self,
        h: &TensorOps,
        e: &TensorOps,
        ctx: &ForwardCtx,
        selection: &TensorOps,
        valid: &TensorOps,
    ) -> Result<MtpOut, ModelError> {
        let streams = self.front.forward(h, e, ctx)?;
        let streams = self
            .layer
            .forward_streams_with_selection(&streams, ctx, selection, valid);
        Ok(self.mix_and_flatten(&streams, ctx.tokens, ctx))
    }

    /// 两条出口：`res_hc` 展平（链步输入）+ head_mix（lm_head 输入）。
    fn mix_and_flatten(&self, streams: &[TensorOps], tokens: usize, ctx: &ForwardCtx) -> MtpOut {
        let refs: Vec<&TensorOps> = streams.iter().collect();
        let h = crate::layers::concat_cols(&refs, tokens, self.hidden);
        let y = self.head.mix(streams, ctx).mixed;
        MtpOut { h, y }
    }

    /// QSA indexer 几何（草稿链的 page/compress 由它派生）。
    pub fn indexer_cfg(&self) -> Option<Qwen4QsaIndexerCfg> {
        self.layer.qsa_indexer_cfg()
    }
}

impl Loadable for Qwen4Mtp {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // 键面规则**单源** = `Qwen4Convention::layer_parts`（`.weight` 后缀、
        // `self_attn.`/`*_hyper_connection.`/`mlp.` 前缀），只把 base 换成 `mtp.`。
        self.front
            .layout(ctx)
            .map_keys(Qwen4Convention::mtp_module_key)
            .chain(
                self.layer
                    .layout(ctx)
                    .map_keys(Qwen4Convention::mtp_layer_key),
            )
            .chain(
                self.head
                    .layout(ctx)
                    .map_keys(Qwen4Convention::mtp_module_key),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Dtype;
    use crate::formats::load::eval_load;
    use crate::formats::qwen4_ref::{mtp_front, MtpFrontWeights};
    use crate::testkit::{gpu_client, harvest_f16, Src};
    use owl_macros::owl_test;

    fn f16b(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
            .collect()
    }

    /// **键面门**：MTP 的 `layout` 必须产出检查点的字面 `mtp.*` 键
    /// （front/attn/HC/router/head）；paged 档不声明 E-bank。
    #[test]
    fn mtp_layout_uses_real_checkpoint_keys() {
        use crate::layers::attention::Attention;
        use crate::layers::hyper::{HyperConnection, HyperRole};
        use crate::layers::moe::{paged, FeedForward, MoeSpec};
        use crate::layers::qwen4::{Qwen4DecoderLayer, Qwen4Mixer};
        let (hc, hidden, lowrank, eps) = (2usize, 8usize, 4usize, 1e-6);
        let mk = |role| HyperConnection::new(role, hc, hidden, lowrank, eps, QuantPlan::F16);
        let ffn = FeedForward::moe_paged_merged(
            MoeSpec::new(hidden, 4, 2, 16, 16, true).unwrap(),
            QuantPlan::F16,
            paged::PagedSpec {
                experts: 4,
                slots: 4,
                quant: paged::PagedQuant::Fp8,
                evict: paged::EvictPolicy::Lru,
                rank: None,
                heat_dump: None,
                cpu_share: false,
            },
        );
        let layer = Qwen4DecoderLayer::new(
            mk(HyperRole::Attention),
            Qwen4Mixer::Full(Attention::new(2, 1, 4, hidden, eps, QuantPlan::F16)),
            mk(HyperRole::Mlp),
            ffn,
        );
        let mtp = Qwen4Mtp::new(
            MtpFront::new(hc, hidden, eps, QuantPlan::F16),
            layer,
            hc,
            hidden,
            lowrank,
            eps,
        );
        let ops = mtp.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for want in [
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.mlp.gate.weight",
        ] {
            assert!(keys.contains(&want), "缺 {want}; 实得 {keys:?}");
        }
        // paged 档：专家 E-bank 不得出现在 MTP 的声明里。
        assert!(
            !keys.iter().any(|k| k.contains("mlp.experts.gate_proj")),
            "paged MTP 不应声明 E-bank: {keys:?}"
        );
    }

    /// 输入面 GPU 门：对 `qwen4_ref::mtp_front`（合成权重，含 1+w 与 eh_proj 半拆）。
    #[owl_test(gpu)]
    async fn gpu_mtp_front_matches_reference() {
        const HC: usize = 4;
        const H: usize = 8;
        const T: usize = 2;
        let width = HC * H;
        let norm_h: Vec<f32> = (0..width)
            .map(|i| ((i as f32) * 0.13).sin() * 0.7)
            .collect();
        let norm_e: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.21).cos() * 0.6).collect();
        let fc_e: Vec<f32> = (0..H * H)
            .map(|i| ((i as f32) * 0.37).sin() * 0.05)
            .collect();
        let fc_h: Vec<f32> = (0..H * H)
            .map(|i| ((i as f32) * 0.29).cos() * 0.05)
            .collect();
        let mut src = Src::new();
        src.insert("pre_fc_norm_hidden".into(), norm_h.clone());
        src.insert("pre_fc_norm_embedding".into(), norm_e.clone());
        src.insert("fc_embedding".into(), fc_e.clone());
        src.insert("fc_hidden".into(), fc_h.clone());

        let front = MtpFront::new(HC, H, 1e-6, QuantPlan::F16);
        let mut gpu = gpu_client().await;
        eval_load(
            &front,
            &mut gpu,
            &src,
            &LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("eval_load MtpFront");

        let hf: Vec<f32> = (0..T * width).map(|i| ((i as f32) * 0.17).sin()).collect();
        let ef: Vec<f32> = (0..T * H).map(|i| ((i as f32) * 0.23).cos()).collect();
        let h = TensorOps::from_host(Dtype::F16, vec![T, width], &f16b(&hf));
        let e = TensorOps::from_host(Dtype::F16, vec![T, H], &f16b(&ef));
        let ctx = ForwardCtx::minimal(T);
        let streams = front.forward(&h, &e, &ctx).expect("front forward");
        assert_eq!(streams.len(), HC);

        // 参考：f32（输入按 f16 舍入后的值喂，避免拿 f32 原值比 f16 核）。
        let h16: Vec<f32> = hf
            .iter()
            .map(|v| half::f16::from_f32(*v).to_f32())
            .collect();
        let e16: Vec<f32> = ef
            .iter()
            .map(|v| half::f16::from_f32(*v).to_f32())
            .collect();
        let w = MtpFrontWeights {
            norm_hidden: norm_h,
            norm_embedding: norm_e,
            fc_embedding: fc_e,
            fc_hidden: fc_h,
        };
        // 参考按单行定义（S0 的 h/e 是一行）；逐行比。
        let mut wants: Vec<Vec<f32>> = Vec::with_capacity(T);
        for r in 0..T {
            let row = mtp_front(
                &h16[r * width..(r + 1) * width],
                &e16[r * H..(r + 1) * H],
                HC,
                H,
                1e-6,
                &w,
            )
            .expect("ref front");
            wants.push(row);
        }
        for c in 0..HC {
            let got = harvest_f16(&mut gpu, &streams[c]).await;
            for r in 0..T {
                for i in 0..H {
                    let g = got[r * H + i];
                    let wv = wants[r][c * H + i];
                    assert!((g - wv).abs() < 5e-3, "stream[{c}][{r},{i}] {g} vs {wv}");
                }
            }
        }
    }
}
