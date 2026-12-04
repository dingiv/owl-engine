//! Spark-X2.6-4B 起点族（XHToken / `Spark2_5ForCausalLM`）。
//!
//! 与 Qwen3.5 的**结构差异**（HF `modeling_spark.py` 逐行核对）：
//! - 36 层 **dense attention**（无 GDN）；`layer_types` = 27×sliding(512)
//!   + 9×full，但两层都是 full mixer（KV 层数 = 36，不是 9）；
//! - `self_attn.q_k_v_proj` 是 **q|k|v 三段融合**（不是 q⊕gate）；
//!   `g_proj` 是 **每 head 一个标量门**（不是 per-head × hd）；
//! - `out_proj`（HF 名）而不是 `o_proj`；无 q_norm/k_norm；
//! - norm 是 **×w**（HF 零中心，不是 Qwen 的 ×(1+w)）；
//! - MLP = `gelu_erf(gate) × up`（不是 SiLU）；
//! - sliding 层 RoPE = 全维 256 / θ1e4；full 层 = partial 64 / θ5e6。
//!
//! 本模块只做**起点适配**：
//! - [`spark_x2_6_4b`]：维度/激活/窗口/tokenizer 声明；
//! - [`SparkConvention`]：owl 局部键 → Spark 检查点键；
//! - [`SparkSource`]：把融合 qkv / g_proj / 缺省 qk-norm 合成为 owl
//!   `Attention` 能直接吃的虚拟键（q_proj = q 段；g_proj 独立标量门）。
//!
//! 这样通用 `Attention` / `Mlp` / `RmsNorm` 不需要认识 Spark；虚拟键是
//! **装载期一次性**的，运行期零分支（除 sliding 窗口/alt rope，那是层事实）。

use crate::contract::{Dtype, ModelError};
use crate::formats::model_source::{HfKind, PlanIntent, RopeFacts, SourceModel};
use crate::formats::safetensors::SafeTensorsSource;
use crate::model::{AltRopeSpec, Model, ModelSpec};
use crate::module::{KeyConvention, PlanSource, QuantPlan, SourceFacts, Taken, WeightSource};
use crate::tokenizer::{ChatFormat, TokenizerSpec};

use super::HfFamily;

/// Spark2.5 族策略。
pub struct SparkFamily;

impl HfFamily for SparkFamily {
    fn name(&self) -> &'static str {
        "spark2_5"
    }

    fn matches(&self, config: &serde_json::Value) -> bool {
        if config.get("model_type").and_then(|v| v.as_str()) == Some("spark2_5") {
            return true;
        }
        config
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|archs| {
                archs
                    .iter()
                    .any(|a| a.as_str() == Some("Spark2_5ForCausalLM"))
            })
    }

    fn preset(&self) -> Option<ModelSpec> {
        Some(spark_x2_6_4b())
    }

    fn validate_kind(&self, kind: HfKind) -> Result<(), ModelError> {
        if kind != HfKind::SafeTensors {
            return Err(ModelError::Msg(format!(
                "Spark-X2.6 只接 HF safetensors 目录（实得 {kind:?}）"
            )));
        }
        Ok(())
    }

    fn rope_facts(&self, _cfg: RopeFacts) -> RopeFacts {
        RopeFacts {
            max_pos: ROPE_FULL.2,
            rotary_dim: ROPE_FULL.0,
            theta: ROPE_FULL.1,
        }
    }

    fn source_facts(&self) -> SourceFacts {
        SourceFacts::SPARK_HF
    }

    fn wrap_safetensors(
        &self,
        src: SafeTensorsSource,
        base: &str,
        spec: &ModelSpec,
    ) -> Result<Box<dyn WeightSource + Send + Sync>, ModelError> {
        let (hq, hkv, hd) = spec.full_heads;
        Ok(Box::new(SparkSource::new(
            src,
            base,
            hq,
            hkv,
            hd,
            spec.hidden,
        )))
    }

    fn build_model(
        &self,
        spec: &ModelSpec,
        base: &str,
        _kind: HfKind,
        intent: &PlanIntent,
    ) -> Result<SourceModel, ModelError> {
        if intent.quant != QuantPlan::F16 || intent.head != QuantPlan::F16 || intent.embed.is_some()
        {
            return Err(ModelError::Msg(format!(
                "Spark-X2.6 当前只接 F16 基线（quant={:?} head={:?} embed={:?}）",
                intent.quant, intent.head, intent.embed
            )));
        }
        owl_shared::log_info!(
            "spark",
            "spec: layers={} windows={:?} mlp_act={:?} qk_norm={} alt_rope={:?}",
            spec.layer_types.len(),
            spec.layer_windows,
            spec.mlp_act,
            spec.qk_norm,
            spec.alt_rope
        );
        let ps = PlanSource::from(intent.quant).with_facts(SourceFacts::SPARK_HF);
        let model = Model::new_with_embed(spec, SparkConvention::new(base), ps, ps, None)?;
        Ok(SourceModel {
            model,
            quant_plan: Some(intent.quant),
        })
    }
}

/// 主 RoPE（full 层）：partial 0.25 × 256 = 64，θ 5e6。
pub const ROPE_FULL: (usize, f32, usize) = (64, 5.0e6, 131_072);
/// sliding 层 RoPE：全维 256，θ 1e4。
pub const ROPE_SLIDING: (usize, f32, usize) = (256, 1.0e4, 131_072);
/// Spark-X2.6-4B 的 sliding 窗口（config.sliding_window）。
pub const SLIDING_WINDOW: usize = 512;

/// 36 层窗口表：index % 4 == 3 为 full（0），其余 = 512。
pub fn spark_windows() -> Vec<usize> {
    (0..36)
        .map(|i| if i % 4 == 3 { 0 } else { SLIDING_WINDOW })
        .collect()
}

/// Spark-X2.6-4B 声明（dtype = F16 执行域；权重 BF16 装载期转换）。
pub fn spark_x2_6_4b() -> ModelSpec {
    ModelSpec {
        vocab: 131_072,
        head_vocab: 131_072,
        head_split: false,
        hidden: 2560,
        inter: 10_240,
        dtype: Dtype::F16,
        full_heads: (16, 4, 256),
        gdn_heads: (0, 0, 0, 0),
        eps: 1e-6,
        layer_types: vec![true; 36],
        layer_windows: spark_windows(),
        mlp_act: crate::layers::mlp::MlpAct::GeluErf,
        qk_norm: false,
        head_gate: true,
        alt_rope: Some(AltRopeSpec {
            max_pos: ROPE_SLIDING.2,
            rotary_dim: ROPE_SLIDING.0,
            theta: ROPE_SLIDING.1,
        }),
        tokenizer: TokenizerSpec {
            eos_tokens: vec!["<｜end▁of▁sentence｜>", "<|endoftext|>"],
            chat: ChatFormat {
                prefix: "<｜start▁of▁sentence｜><|User|>".into(),
                suffix: "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>".into(),
                im_open: "<｜start▁of▁sentence｜>".into(),
                im_close: "<｜end▁of▁sentence｜>".into(),
                assistant_open: "<｜start▁of▁sentence｜><|Bot|>".into(),
                think_prefill: "<think>".into(),
            },
        },
        tied: true,
    }
}

/// 局部键（owl `KeyConvention` 词汇）→ Spark 检查点全键。
pub struct SparkConvention {
    base: String,
}

impl SparkConvention {
    pub fn new(base: impl Into<String>) -> Self {
        Self { base: base.into() }
    }
}

impl KeyConvention for SparkConvention {
    fn embed_key(&self, local: &str) -> String {
        format!("{}.embedding.{local}", self.base)
    }

    fn norm_key(&self, local: &str) -> String {
        format!("{}.{local}.weight", self.base)
    }

    fn layer_key(&self, i: usize, local: &str) -> String {
        let (sub, name) = match local {
            "input_layernorm" | "post_attention_layernorm" => ("", local),
            "gate_proj" | "up_proj" | "down_proj" => ("mlp.", local),
            "q_proj" | "k_proj" | "v_proj" | "q_norm" | "k_norm" | "g_proj" => {
                ("self_attn.", local)
            }
            "o_proj" => ("self_attn.", "out_proj"),
            other => unreachable!("SparkConvention: 未知层内局部键 {other}"),
        };
        format!("{}.layers.{i}.{sub}{name}.weight", self.base)
    }
}

enum Virt {
    QProj,
    KProj,
    VProj,
    QNorm,
    KNorm,
}

/// Spark 检查点源适配器：虚拟键在 host 合成，其余键直通 safetensors。
pub struct SparkSource {
    inner: SafeTensorsSource,
    base: String,
    hq: usize,
    hkv: usize,
    hd: usize,
    hidden: usize,
}

impl SparkSource {
    pub fn new(
        inner: SafeTensorsSource,
        base: impl Into<String>,
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
    ) -> Self {
        Self {
            inner,
            base: base.into(),
            hq,
            hkv,
            hd,
            hidden,
        }
    }

    fn virt(&self, key: &str) -> Option<Virt> {
        let rest = key.strip_prefix(&format!("{}.layers.", self.base))?;
        let (i, tail) = rest.split_once('.')?;
        i.parse::<usize>().ok()?;
        match tail {
            "self_attn.q_proj.weight" => Some(Virt::QProj),
            "self_attn.k_proj.weight" => Some(Virt::KProj),
            "self_attn.v_proj.weight" => Some(Virt::VProj),
            "self_attn.q_norm.weight" => Some(Virt::QNorm),
            "self_attn.k_norm.weight" => Some(Virt::KNorm),
            _ => None,
        }
    }

    fn layer_key<'a>(&self, key: &'a str) -> Option<(usize, &'a str)> {
        let rest = key.strip_prefix(&format!("{}.layers.", self.base))?;
        let (i, tail) = rest.split_once('.')?;
        Some((i.parse().ok()?, tail))
    }

    fn qkv_rows(&self) -> usize {
        self.hq * self.hd + 2 * self.hkv * self.hd
    }

    fn read(&self, key: &str, len: usize) -> Result<Vec<f32>, ModelError> {
        self.inner
            .take_range(key, 0, len)?
            .ok_or_else(|| ModelError::Msg(format!("SparkSource: 缺键 {key}")))
    }

    fn synth(&self, key: &str, v: &Virt) -> Result<Vec<f32>, ModelError> {
        let Some((i, _)) = self.layer_key(key) else {
            return Err(ModelError::Msg(format!("SparkSource: 键不在层内 {key}")));
        };
        let qkv_key = format!("{}.layers.{i}.self_attn.q_k_v_proj.weight", self.base);
        let q_dim = self.hq * self.hd;
        let kv_dim = self.hkv * self.hd;
        match v {
            Virt::QNorm | Virt::KNorm => Ok(vec![1.0; self.hd]),
            Virt::KProj => {
                let qkv = self.read(&qkv_key, self.qkv_rows() * self.hidden)?;
                Ok(qkv[q_dim * self.hidden..(q_dim + kv_dim) * self.hidden].to_vec())
            }
            Virt::VProj => {
                let qkv = self.read(&qkv_key, self.qkv_rows() * self.hidden)?;
                Ok(qkv[(q_dim + kv_dim) * self.hidden..].to_vec())
            }
            Virt::QProj => {
                // 只取 q 段；标量门住独立 `g_proj`，不再把 hq×hd 行复制进 q_proj。
                let qkv = self.read(&qkv_key, self.qkv_rows() * self.hidden)?;
                Ok(qkv[..q_dim * self.hidden].to_vec())
            }
        }
    }

    fn virt_len(&self, v: &Virt) -> usize {
        match v {
            Virt::QProj => self.hq * self.hd * self.hidden,
            Virt::KProj | Virt::VProj => self.hkv * self.hd * self.hidden,
            Virt::QNorm | Virt::KNorm => self.hd,
        }
    }
}

impl WeightSource for SparkSource {
    fn prefetch(&self, keys: &[&str]) {
        self.inner.prefetch(keys)
    }

    fn prefetch_finish(&self) {
        self.inner.prefetch_finish()
    }

    fn take(&self, key: &str) -> Taken<Vec<f32>> {
        if let Some(v) = self.virt(key) {
            return Ok(Some(self.synth(key, &v)?));
        }
        self.inner.take(key)
    }

    fn take_range(&self, key: &str, offset_elems: usize, len: usize) -> Taken<Vec<f32>> {
        if let Some(v) = self.virt(key) {
            let full = self.synth(key, &v)?;
            return Ok(full
                .get(offset_elems..offset_elems.saturating_add(len))
                .map(<[f32]>::to_vec));
        }
        self.inner.take_range(key, offset_elems, len)
    }

    fn elem_len(&self, key: &str) -> Taken<usize> {
        if let Some(v) = self.virt(key) {
            return Ok(Some(self.virt_len(&v)));
        }
        self.inner.elem_len(key)
    }

    fn native_dtype(&self, key: &str) -> Taken<Dtype> {
        if self.virt(key).is_some() {
            return Ok(None);
        }
        self.inner.native_dtype(key)
    }

    fn copy_native_into(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        if self.virt(key).is_some() {
            return Ok(None);
        }
        self.inner.copy_native_into(key, offset_elems, len, dst)
    }

    fn convert_chunk_into_bytes(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
        dtype: Dtype,
    ) -> Taken<()> {
        if let Some(v) = self.virt(key) {
            let full = self.synth(key, &v)?;
            let Some(src) = full.get(offset_elems..offset_elems.saturating_add(len)) else {
                return Ok(None);
            };
            let need = match dtype {
                Dtype::F32 => len * 4,
                Dtype::F16 | Dtype::BF16 => len * 2,
                _ => return Ok(None),
            };
            if dst.len() < need {
                return Err(ModelError::Msg(format!(
                    "SparkSource: dst {}B < 需 {need}B({dtype:?}, len {len})",
                    dst.len()
                )));
            }
            for (i, f) in src.iter().enumerate() {
                match dtype {
                    Dtype::F32 => dst[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes()),
                    Dtype::F16 => dst[i * 2..i * 2 + 2]
                        .copy_from_slice(&half::f16::from_f32(*f).to_le_bytes()),
                    Dtype::BF16 => dst[i * 2..i * 2 + 2]
                        .copy_from_slice(&half::bf16::from_f32(*f).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            return Ok(Some(()));
        }
        self.inner
            .convert_chunk_into_bytes(key, offset_elems, len, dst, dtype)
    }
}
