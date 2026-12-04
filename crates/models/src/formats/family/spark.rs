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
        // 两种源:
        // - SafeTensors = 官方 BF16 基线(f16 执行);
        // - Awq = compressed-tensors pack-quantized(W4A16Awq;官方 INT4 或
        //   本地 awq-forge 产物)。其它(经典 AWQ `qweight` / GGUF)未接。
        match kind {
            HfKind::SafeTensors | HfKind::Awq => Ok(()),
            other => Err(ModelError::Msg(format!(
                "Spark-X2.6 只接 HF safetensors / compressed-tensors 量化目录（实得 {other:?}）"
            ))),
        }
    }

    /// 主 RoPE 事实：**rotary/θ 是本族的**（partial 0.25、θ 5e6），
    /// 但 `max_pos` 取检查点声明（`config.max_position_embeddings`）——
    /// 与 Qwen 的缺省实现同律。真正的表长由装配期的 `pos_cap`
    /// （`max_context_length + gap`）裁（见 `build_hf_rope`）：
    /// 写死 128k 会让 262k 档在 boot 期被"超表长"拒启。
    fn rope_facts(&self, cfg: RopeFacts) -> RopeFacts {
        RopeFacts {
            max_pos: cfg.max_pos,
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
        // 主干 plan: F16 基线 / W4A16-AWQ(pack-quantized)。
        // 头/embed 覆盖暂只接"不动"(tied 词表 + 官方 INT4 的独立 int8 头在
        // 整形阶段已丢弃;后续要 int8 头再单独接)。
        if !matches!(
            intent.quant,
            QuantPlan::F16 | QuantPlan::W4A16Awq | QuantPlan::W4A8Awq
        ) || !matches!(intent.head, QuantPlan::F16 | QuantPlan::I8W)
            || intent.embed.is_some()
        {
            return Err(ModelError::Msg(format!(
                "Spark-X2.6 只接 F16 / W4A16-AWQ / W4A8-AWQ 主干 + F16 / I8W 头                 （quant={:?} head={:?} embed={:?}）",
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
        // plan 的 `keys` 只用于把 local 拼成全键查表；模型的 KeyConvention 另给
        // 一份（两者同 base 等价；分开是因为 plan 借住它、模型要按值持有）。
        let plan_conv = SparkConvention::new(base);
        // 头单独走 `intent.head`(F16 = tied 表;量化头是 untied 才有的独立臂)。
        // 传主 plan 会把 tied 头也塞进 W4 臂 ⇒ 向源要 `lm_head.packed_raw`(缺键)。
        let hs = PlanSource::from(intent.head).with_facts(SourceFacts::SPARK_HF);
        // **逐键表恒用**：out_proj 必须钉在官方 int8 上，不能随主干一起变
        // （统一 W4 plan 会把 W8 现量化成 W4 ⇒ 单层 rms/sig 8~9%）。
        // 主干精度由 `intent.quant` 决定（w4a16 / w4a8）。
        let ct_plan = SparkCtPlan {
            trunk: intent.quant,
        };
        let ps = PlanSource::keyed(&ct_plan, &plan_conv, SourceFacts::SPARK_HF);
        // 表长按本档预算裁（spec 里是检查点声明 1M；见 `capped_spec`）。
        let spec = crate::formats::model_source::capped_spec(spec, intent.rope_cap);
        let model =
            Model::new_with_embed(&spec, SparkConvention::new(base), ps, hs, intent.embed)?;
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
        // 官方 CT 量化档的 `q_k_v_proj` 是 q|k|v 三段一个矩阵（cfg group_0
        // 的 target 即此名）⇒ 融合装载，一次 GEMM + 切片（2026-12-04）。
        fused_qkv: true,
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

/// **逐键计划表（CT 量化档）**：官方 INT4 的 `out_proj` 是 **W8**（比主干高一档），
/// 而 owl 的 AWQ 装载是**统一 plan** —— 若把 out_proj 也按 W4 现量化，单层
/// 对拍 rms/sig ≈ 8%（36 层残差叠加后模型崩坏）。故按**全键**给计划：
///
/// - `self_attn.out_proj` / `self_attn.g_proj` ⇒ F16（前者保留官方 W8 精度，
///   后者 out=16 本就不该进 marlin）；
/// - 其余 Linear ⇒ **`trunk`**（主干方案：`W4A16Awq` 或 `W4A8Awq`）。
///
/// **主干可变**（2026-12-04）：`[model] quant = "w4a8"` 时主干切 int8 激活
/// （`marlin_gemm_w4a8_awq`，kS8×kU4 走 int8 张量核），out_proj 仍是官方
/// int8（`I8W`）—— 三档精度互不串味。
struct SparkCtPlan {
    trunk: QuantPlan,
}

impl crate::module::PlanTable for SparkCtPlan {
    fn plan_at(&self, full_key: &str, _out_dim: usize, _in_dim: usize) -> QuantPlan {
        if full_key.contains(".self_attn.out_proj.") {
            // 官方 W8（int8 per-row）—— 与 f16 比省 ~0.37GB，decode 每步少读
            // 一截；形状满足 int8 核族（K%16、out%32）。
            //
            // **I8W8**（2026-12-04）：权重布局与 I8W 相同，额外给大 m 一条
            // int8 激活腿（`gemm_i8w_a8_tc_mt`，182 vs 80 TFLOPS）——
            // prefill 的 out_proj 是未复用算子里最大的一项（20.4%）。
            // decode（m=1）仍走 W8A16，不受影响。
            QuantPlan::I8W8
        } else if full_key.contains(".self_attn.g_proj.") {
            QuantPlan::F16
        } else {
            self.trunk
        }
    }
    fn take_unresolved(&self) -> Vec<String> {
        Vec::new()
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
        // 量化后缀(与 Qwen 族同表):local 可带 `.qweight/.scales/...`(marlin
        // 套件 + CT `packed_raw` 派生键)⇒ 剥离后按基名定子前缀,后缀原样带回。
        let (local, qsuffix) = match local.rsplit_once('.') {
            Some((b, s))
                if matches!(
                    s,
                    "qweight"
                        | "scales"
                        | "zeros"
                        | "ws"
                        | "marlin_ws"
                        | "marlin_ctmp"
                        | "packed_raw"
                        | "qweight_a8"
                        | "scales_a8"
                        | "zeros_a8"
                        | "a8_factor"
                        | "i8q"
                        | "i8s"
                ) =>
            {
                (b, Some(format!(".{s}")))
            }
            _ => (local, None),
        };
        let (sub, name) = match local {
            "input_layernorm" | "post_attention_layernorm" => ("", local),
            // 量化档的 MLP 合并臂(`gate_up_proj` = gate ⊕ up 沿 out;源侧整形)
            "gate_proj" | "up_proj" | "gate_up_proj" | "down_proj" => ("mlp.", local),
            // `q_k_v_proj` = 官方量化档的**融合** QKV 矩阵（q|k|v 三段沿 out;
            // 2026-12-04 起不再拆成三条 Linear —— 那条路每层多两个 1.25MB 的
            // 小 GEMM，decode 带宽效率最差）。
            "q_proj" | "k_proj" | "v_proj" | "q_k_v_proj" | "q_norm" | "k_norm" | "g_proj" => {
                ("self_attn.", local)
            }
            "o_proj" => ("self_attn.", "out_proj"),
            other => unreachable!("SparkConvention: 未知层内局部键 {other}"),
        };
        // 量化后缀替代 `.weight`(裸键不会被量化,互斥)
        let tail = qsuffix.unwrap_or_else(|| ".weight".to_string());
        format!("{}.layers.{i}.{sub}{name}{tail}", self.base)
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

#[cfg(test)]
mod tests {
    use crate::layers::linear::Linear;
    use crate::module::{LoaderCtx, Module};
    use crate::tensor::{Dtype, TensorOps};

    /// **CT 装载 parity(Spark INT4 定位用;Spark 专属门,不碰共享面)**:同一层的两份源同输入对拍:
    /// - `W4A16Awq` × INT4 目录 = 源侧 CT 三件套 → marlin B(生产路);
    /// - `F16` × 全反量化目录 = 逐元素 `(q−zp)·s` 的已知好值(已与 BF16 源
    ///   cos 0.9957 校验)。
    ///
    /// 若两者不一致 ⇒ 马林装箱(nibble/zp/scale perm)有错,与模型接线无关。
    ///
    /// 跑法:`OWL_TEST_DEVICE=81:00.0 cargo test --release -p owl-models --lib
    ///       spark_ct_layer_matches_f16_dequant -- --nocapture`
    #[tokio::test]
    async fn spark_ct_layer_matches_f16_dequant() {
        use crate::module::QuantPlan;
        use crate::testkit::{gpu_client, gpu_enabled};
        if !gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let (Some(dir_w4), Some(dir_f16)) = (
            owl_shared::testkit::resource("ckpt:spark-int4"),
            owl_shared::testkit::resource("ckpt:spark-dq"),
        ) else {
            owl_shared::testkit::report::skip("ckpt:spark-int4 / ckpt:spark-dq 未设");
            return;
        };
        // (local, prefix, out, in) —— 覆盖四条不同形状/来源的臂
        let cases = [
            (
                "gate_proj",
                "model.layers.0.mlp.",
                10240usize,
                2560usize,
                QuantPlan::W4A16Awq,
            ),
            // 注(2026-12-04):Spark 族的 MLP 是 gate/up 两条 Linear,
            // `gate_up_proj`(Qwen3.5 的合并臂)已从整形档删除(纯磁盘冗余),
            // 故这里用 k_proj(1024, 2560)覆盖窄 out 的形状。
            (
                "k_proj",
                "model.layers.0.self_attn.",
                1024usize,
                2560usize,
                QuantPlan::W4A16Awq,
            ),
            (
                "down_proj",
                "model.layers.0.mlp.",
                2560usize,
                10240usize,
                QuantPlan::W4A16Awq,
            ),
            (
                "q_proj",
                "model.layers.0.self_attn.",
                4096usize,
                2560usize,
                QuantPlan::W4A16Awq,
            ),
        ];
        struct Prefixed<'a>(&'a Linear, &'a str);
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let p = self.1.to_string();
                self.0.layout(ctx).map_keys(move |k| format!("{p}{k}"))
            }
        }
        let r16 = |x: f32| half::f16::from_f32(x).to_f32();
        let ms = [1usize, 8usize];
        for (local, prefix, out_dim, in_dim, plan_w4) in cases {
            // 注:I8W（out_proj 的 W8A16 混合臂）不在此门 —— 它同时声明 f16 备份键，
            // 而本门的 `Prefixed` 不做 KeyConvention 的 `.weight` 补齐；W8 已在
            // 模型级 std/prefill 与上线 smoke 中验证（单层一次 4.3e-3）。
            let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
            for (pi, (plan, dir, local)) in [
                (plan_w4, dir_w4.as_str(), local),
                (
                    QuantPlan::F16,
                    dir_f16.as_str(),
                    Box::leak(format!("{local}.weight").into_boxed_str()),
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let lin = Linear::new(local, out_dim, in_dim, plan);
                let comp = Prefixed(&lin, prefix);
                let mut gpu = gpu_client().await;
                let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
                crate::formats::load::load_from_dir(
                    std::path::Path::new(dir),
                    &mut gpu,
                    &comp,
                    opts,
                )
                .await
                .unwrap_or_else(|e| panic!("{plan:?} 装载失败({dir}): {e}"));
                for &m in &ms {
                    let xs: Vec<f32> = (0..m * in_dim)
                        .map(|i| r16(((i as f32) * 0.013).sin() * 0.8))
                        .collect();
                    let xb: Vec<u8> = xs
                        .iter()
                        .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                        .collect();
                    let x = TensorOps::from_host(Dtype::F16, vec![m, in_dim], &xb);
                    let decl = lin.forward(&x, &crate::module::ForwardCtx::minimal(m));
                    got[pi].push(crate::testkit::harvest_f16(&mut gpu, &decl).await);
                }
                gpu.close().await.expect("关机");
            }
            for (mi, &m) in ms.iter().enumerate() {
                let (a, b) = (&got[0][mi], &got[1][mi]);
                assert_eq!(a.len(), b.len());
                let sig: f64 = b.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                let err: f64 = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| ((*x - *y) as f64).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let cos: f64 = {
                    let d = a
                        .iter()
                        .zip(b.iter())
                        .map(|(x, y)| *x as f64 * *y as f64)
                        .sum::<f64>();
                    let na = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                    let nb = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
                    d / (na * nb + 1e-12)
                };
                eprintln!(
                    "[spark-ct] {local} m={m}: rms/sig={:.3e} cos={cos:.6} max|d|={:.4e}",
                    err / (sig + 1e-12),
                    a.iter()
                        .zip(b.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0f32, f32::max)
                );
                assert!(
                err / (sig + 1e-12) < 1e-2,
                "{local}: m={m}: marlin W4 与反量化参考不一致(rms/sig={:.3e}, cos={cos:.4})—— 装箱/布局级错误",
                err / (sig + 1e-12)
            );
            }
        }
    }
}
