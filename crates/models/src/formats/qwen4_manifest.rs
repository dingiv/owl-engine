//! Qwen4 权重清单（纯 host 审计面，2026-12-04）。
//!
//! 目的：在**不建 TensorOps、不上设备**的前提下，把 33 个 safetensors
//! shard 的 6 万余张量压成一张可校验的清单：
//!
//! - 层型覆盖：30 × GDN + 10 × QSA；
//! - MoE：每层 256 experts × 3 投影 + `weight_scale_inv`；
//! - HC：每层 attn/mlp 两组 4 件 + 全局 mixer；
//! - PLE：128 个 FP8 shard + checkpoint 自带 3 个 I64 buffer；
//! - 非 expert 的稠密权重保持 BF16（官方 FP8 档只量化 routed experts）。
//!
//! 这是后续 loader 的**形状/键面门**：任何缺键、错 shape、错 dtype 都在
//! 这里响亮拒，而不是等 57GB 装到一半才炸。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::contract::ModelError;

use super::mmap::open_raw_index;
use super::qwen4::{LayerKind, Qwen4Cfg};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Qwen4TensorClass {
    Embed,
    LmHead,
    Gdn,
    Qsa,
    Indexer,
    Router,
    Expert,
    ExpertScale,
    SharedExpert,
    HyperConnection,
    Norm,
    PleTable,
    PleSmall,
    PleBuffer,
    Mtp,
    Vision,
    Other,
}

impl Qwen4TensorClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::LmHead => "lm_head",
            Self::Gdn => "gdn",
            Self::Qsa => "qsa",
            Self::Indexer => "indexer",
            Self::Router => "router",
            Self::Expert => "expert",
            Self::ExpertScale => "expert_scale",
            Self::SharedExpert => "shared_expert",
            Self::HyperConnection => "hyper_connection",
            Self::Norm => "norm",
            Self::PleTable => "ple_table",
            Self::PleSmall => "ple_small",
            Self::PleBuffer => "ple_buffer",
            Self::Mtp => "mtp",
            Self::Vision => "vision",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: usize,
    pub class: Qwen4TensorClass,
}

impl Qwen4Tensor {
    pub fn is_fp8(&self) -> bool {
        self.dtype == "F8_E4M3"
    }

    pub fn is_scale(&self) -> bool {
        self.name.ends_with(".weight_scale_inv")
            || self.name.ends_with(".weight_scale")
            || self.name.ends_with("_scale_inv")
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4ManifestStats {
    pub files: usize,
    pub total_tensors: usize,
    pub total_bytes: usize,
    pub fp8_tensors: usize,
    pub fp8_bytes: usize,
    pub bf16_tensors: usize,
    pub f32_tensors: usize,
    pub i64_tensors: usize,
    pub ple_shards: usize,
    pub ple_bytes: usize,
    pub expert_weights: usize,
    pub expert_scales: usize,
    pub qsa_layers: Vec<usize>,
    pub gdn_layers: Vec<usize>,
    pub has_embed: bool,
    pub has_lm_head: bool,
    pub mtp_tensors: usize,
    pub vision_tensors: usize,
}

#[derive(Debug, Clone)]
pub struct Qwen4Manifest {
    pub files: usize,
    pub tensors: BTreeMap<String, Qwen4Tensor>,
    pub stats: Qwen4ManifestStats,
}

impl Qwen4Manifest {
    /// 扫描目录下全部 `*.safetensors`（mmap + header 解析，零权重拷贝）。
    pub fn scan_dir(dir: &Path) -> Result<Self, ModelError> {
        let (maps, raw) = open_raw_index(dir)?;
        let files = maps.len();
        let mut tensors = BTreeMap::new();
        for (name, e) in raw {
            let class = classify(&name);
            tensors.insert(
                name.clone(),
                Qwen4Tensor {
                    name,
                    dtype: format!("{:?}", e.dtype),
                    shape: e.shape,
                    bytes: e.nbytes,
                    class,
                },
            );
        }
        // 映射只用于 header/索引；清单建好后立即释放。
        drop(maps);
        let stats = stats_of(files, &tensors);
        Ok(Self {
            files,
            tensors,
            stats,
        })
    }

    pub fn get(&self, name: &str) -> Option<&Qwen4Tensor> {
        self.tensors.get(name)
    }

    /// 形状/键面/dtype 全量门。
    pub fn validate(&self, cfg: &Qwen4Cfg) -> Result<(), ModelError> {
        let t = &cfg.text;
        if self.files == 0 || self.tensors.is_empty() {
            return Err(ModelError::Msg("Qwen4 manifest: 空清单".into()));
        }
        let want_gdn: BTreeSet<usize> = t
            .layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, k)| (*k == LayerKind::LinearAttention).then_some(i))
            .collect();
        let want_qsa: BTreeSet<usize> = t
            .layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, k)| (*k == LayerKind::IndexedAttention).then_some(i))
            .collect();
        let got_gdn: BTreeSet<usize> = self.stats.gdn_layers.iter().copied().collect();
        let got_qsa: BTreeSet<usize> = self.stats.qsa_layers.iter().copied().collect();
        if got_gdn != want_gdn {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: GDN 层集 {:?} ≠ 配置 {:?}",
                got_gdn, want_gdn
            )));
        }
        if got_qsa != want_qsa {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: QSA 层集 {:?} ≠ 配置 {:?}",
                got_qsa, want_qsa
            )));
        }
        let experts = t.num_hidden_layers * t.moe.num_experts * 3;
        if self.stats.expert_weights != experts || self.stats.expert_scales != experts {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: expert 权重/尺度 = {}/{}，期望 {}",
                self.stats.expert_weights, self.stats.expert_scales, experts
            )));
        }
        if !self.stats.has_embed || !self.stats.has_lm_head {
            return Err(ModelError::Msg(
                "Qwen4 manifest: 缺 embed_tokens 或 lm_head".into(),
            ));
        }

        self.expect(
            "model.language_model.embed_tokens.weight",
            &[t.vocab_size, t.hidden_size],
            "BF16",
        )?;
        self.expect("lm_head.weight", &[t.vocab_size, t.hidden_size], "BF16")?;

        for layer in 0..t.num_hidden_layers {
            let base = format!("model.language_model.layers.{layer}");
            // 每层都有 MoE / HC / 两个 norm。
            self.expect(
                &format!("{base}.mlp.gate.weight"),
                &[t.moe.num_experts, t.hidden_size],
                "BF16",
            )?;
            self.expect(
                &format!("{base}.mlp.shared_expert.gate_proj.weight"),
                &[t.moe.shared_intermediate_size, t.hidden_size],
                "BF16",
            )?;
            self.expect(
                &format!("{base}.mlp.shared_expert.up_proj.weight"),
                &[t.moe.shared_intermediate_size, t.hidden_size],
                "BF16",
            )?;
            self.expect(
                &format!("{base}.mlp.shared_expert.down_proj.weight"),
                &[t.hidden_size, t.moe.shared_intermediate_size],
                "BF16",
            )?;
            self.expect(
                &format!("{base}.mlp.shared_expert_gate.weight"),
                &[1, t.hidden_size],
                "BF16",
            )?;
            self.check_hc(
                &format!("{base}.attn_hyper_connection"),
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
            )?;
            self.check_hc(
                &format!("{base}.mlp_hyper_connection"),
                t.hc_count,
                t.hidden_size,
                t.hc_lowrank,
            )?;

            for expert in 0..t.moe.num_experts {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    let (out, inp) = if proj == "down_proj" {
                        (t.hidden_size, t.moe.intermediate_size)
                    } else {
                        (t.moe.intermediate_size, t.hidden_size)
                    };
                    let w = format!("{base}.mlp.experts.{expert}.{proj}.weight");
                    let s = format!("{base}.mlp.experts.{expert}.{proj}.weight_scale_inv");
                    self.expect(&w, &[out, inp], "F8_E4M3")?;
                    self.expect(&s, &[out.div_ceil(128), inp.div_ceil(128)], "F32")?;
                }
            }

            if want_gdn.contains(&layer) {
                self.check_gdn(&base, t)?;
            }
            if want_qsa.contains(&layer) {
                self.check_qsa(&base, t)?;
            }
        }

        self.check_hc(
            "model.language_model.hyper_connection_mixer",
            t.hc_count,
            t.hidden_size,
            t.hc_lowrank,
        )?;

        if let Some(ple) = &t.ple {
            self.check_ple(ple, t)?;
        } else if self.stats.ple_shards != 0 {
            return Err(ModelError::Msg(
                "Qwen4 manifest: 配置无 PLE 但检查点有 PLE shard".into(),
            ));
        }

        // 本阶段不装载 MTP/视觉，但清单里必须能看见它们，防止“以为装了”。
        if t.mtp_layers > 0 && self.stats.mtp_tensors == 0 {
            return Err(ModelError::Msg(
                "Qwen4 manifest: 配置有 MTP 但清单无 mtp.* 张量".into(),
            ));
        }
        if cfg.vision.is_some() && self.stats.vision_tensors == 0 {
            return Err(ModelError::Msg(
                "Qwen4 manifest: 配置有 vision_config 但清单无 model.visual.* 张量".into(),
            ));
        }
        Ok(())
    }

    fn expect(&self, name: &str, shape: &[usize], dtype: &str) -> Result<(), ModelError> {
        let t = self
            .get(name)
            .ok_or_else(|| ModelError::Msg(format!("Qwen4 manifest: 缺张量 {name}")))?;
        if t.shape != shape {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: {name} shape {:?} ≠ {:?}",
                t.shape, shape
            )));
        }
        if t.dtype != dtype {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: {name} dtype {} ≠ {dtype}",
                t.dtype
            )));
        }
        Ok(())
    }

    fn check_hc(
        &self,
        base: &str,
        hc: usize,
        hidden: usize,
        lowrank: usize,
    ) -> Result<(), ModelError> {
        let width = hc * hidden;
        self.expect(
            &format!("{base}.input_mix_weight_down.weight"),
            &[lowrank, width],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.input_mix_weight_up.weight"),
            &[width, lowrank],
            "BF16",
        )?;
        self.expect(&format!("{base}.hc_norm.weight"), &[width], "BF16")?;
        // 全局 mixer 没有 block_inject；每层两组 HC 都有。
        if !base.ends_with("hyper_connection_mixer") {
            self.expect(
                &format!("{base}.block_inject_weight.weight"),
                &[hc, width],
                "BF16",
            )?;
        }
        Ok(())
    }

    fn check_gdn(&self, base: &str, t: &super::qwen4::Qwen4TextCfg) -> Result<(), ModelError> {
        let g = &t.gdn;
        let key_dim = g.num_key_heads * g.key_head_dim;
        let value_dim = g.num_value_heads * g.value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let b = format!("{base}.linear_attn");
        self.expect(
            &format!("{b}.in_proj_qkv.weight"),
            &[conv_dim, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.in_proj_z.weight"),
            &[value_dim, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.in_proj_b.weight"),
            &[g.num_value_heads, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.in_proj_a.weight"),
            &[g.num_value_heads, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.conv1d.weight"),
            &[conv_dim, 1, g.conv_kernel_dim],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.out_proj.weight"),
            &[t.hidden_size, value_dim],
            "BF16",
        )?;
        self.expect(&format!("{b}.A_log"), &[g.num_value_heads], "BF16")?;
        self.expect(&format!("{b}.dt_bias"), &[g.num_value_heads], "BF16")?;
        self.expect(&format!("{b}.norm.weight"), &[g.value_head_dim], "BF16")?;
        Ok(())
    }

    fn check_qsa(&self, base: &str, t: &super::qwen4::Qwen4TextCfg) -> Result<(), ModelError> {
        let q = &t.qsa;
        let b = format!("{base}.self_attn");
        self.expect(
            &format!("{b}.q_proj.weight"),
            &[2 * q.num_heads * q.head_dim, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.k_proj.weight"),
            &[q.num_kv_heads * q.head_dim, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.v_proj.weight"),
            &[q.num_kv_heads * q.head_dim, t.hidden_size],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.o_proj.weight"),
            &[t.hidden_size, q.num_heads * q.head_dim],
            "BF16",
        )?;
        self.expect(&format!("{b}.q_norm.weight"), &[q.head_dim], "BF16")?;
        self.expect(&format!("{b}.k_norm.weight"), &[q.head_dim], "BF16")?;
        self.expect(
            &format!("{b}.indexer.index_qk_proj.weight"),
            &[
                (q.indexer_n_heads + q.indexer_kv_heads) * q.indexer_head_dim,
                t.hidden_size,
            ],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.indexer.q_layernorm.weight"),
            &[q.indexer_head_dim],
            "BF16",
        )?;
        self.expect(
            &format!("{b}.indexer.k_layernorm.weight"),
            &[q.indexer_head_dim],
            "BF16",
        )?;
        Ok(())
    }

    fn check_ple(
        &self,
        ple: &crate::ple::config::PleCfg,
        t: &super::qwen4::Qwen4TextCfg,
    ) -> Result<(), ModelError> {
        let base = format!("model.language_model.layers.{}.ple", ple.layer_index - 1);
        self.expect(
            &format!("{base}.key_proj.weight"),
            &[ple.key_width(), ple.ple_embed_dim],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.value_proj.weight"),
            &[t.hidden_size, ple.ple_embed_dim],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.norm_key.weight"),
            &[ple.key_width()],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.norm_query.weight"),
            &[ple.key_width()],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.norm_conv.weight"),
            &[ple.key_width()],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.conv1d.weight"),
            &[ple.key_width(), 1, ple.conv_kernel_size],
            "BF16",
        )?;

        let layout = crate::ple::hash::NgramLayout::synthesize(ple)?;
        let padded = layout.padded_rows(ple.vocab_pad_divisor)?;
        if padded % ple.split_ngram_parts as u64 != 0 {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: PLE padded_rows {padded} 不能被 shard 数 {} 整除",
                ple.split_ngram_parts
            )));
        }
        let rows_per_shard = padded / ple.split_ngram_parts as u64;
        if self.stats.ple_shards != ple.split_ngram_parts {
            return Err(ModelError::Msg(format!(
                "Qwen4 manifest: PLE shard {} ≠ 配置 {}",
                self.stats.ple_shards, ple.split_ngram_parts
            )));
        }
        for i in 0..ple.split_ngram_parts {
            self.expect(
                &format!("{base}.ple_embedding.ngram_embedding.shard_{i}.weight"),
                &[rows_per_shard as usize, ple.head_dim()],
                "F8_E4M3",
            )?;
        }
        self.expect(
            &format!("{base}.ple_embedding.ngram_embedding.weight_scale"),
            &[1],
            "BF16",
        )?;
        self.expect(
            &format!("{base}.ple_embedding.layer_multipliers"),
            &[ple.ngram_size],
            "I64",
        )?;
        self.expect(
            &format!("{base}.ple_embedding.ngram_heads_vocab_sizes"),
            &[ple.ngram_heads()],
            "I64",
        )?;
        self.expect(
            &format!("{base}.ple_embedding.ngram_heads_offsets"),
            &[ple.ngram_heads()],
            "I64",
        )?;
        Ok(())
    }
}

fn stats_of(files: usize, tensors: &BTreeMap<String, Qwen4Tensor>) -> Qwen4ManifestStats {
    let mut s = Qwen4ManifestStats {
        files,
        total_tensors: tensors.len(),
        ..Default::default()
    };
    let mut gdn = BTreeSet::new();
    let mut qsa = BTreeSet::new();
    for t in tensors.values() {
        s.total_bytes += t.bytes;
        match t.dtype.as_str() {
            "F8_E4M3" => {
                s.fp8_tensors += 1;
                s.fp8_bytes += t.bytes;
            }
            "BF16" => s.bf16_tensors += 1,
            "F32" => s.f32_tensors += 1,
            "I64" => s.i64_tensors += 1,
            _ => {}
        }
        match t.class {
            Qwen4TensorClass::PleTable => {
                s.ple_shards += 1;
                s.ple_bytes += t.bytes;
            }
            Qwen4TensorClass::Expert => s.expert_weights += 1,
            Qwen4TensorClass::ExpertScale => s.expert_scales += 1,
            Qwen4TensorClass::Mtp => s.mtp_tensors += 1,
            Qwen4TensorClass::Vision => s.vision_tensors += 1,
            Qwen4TensorClass::Embed => s.has_embed = true,
            Qwen4TensorClass::LmHead => s.has_lm_head = true,
            _ => {}
        }
        if let Some(layer) = layer_of(&t.name) {
            match t.class {
                Qwen4TensorClass::Gdn => {
                    gdn.insert(layer);
                }
                Qwen4TensorClass::Qsa | Qwen4TensorClass::Indexer => {
                    qsa.insert(layer);
                }
                _ => {}
            }
        }
    }
    s.gdn_layers = gdn.into_iter().collect();
    s.qsa_layers = qsa.into_iter().collect();
    s
}

fn layer_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("model.language_model.layers.")?;
    let (n, _) = rest.split_once('.')?;
    n.parse().ok()
}

fn classify(name: &str) -> Qwen4TensorClass {
    if name.starts_with("mtp.") {
        return Qwen4TensorClass::Mtp;
    }
    if name.starts_with("model.visual.") {
        return Qwen4TensorClass::Vision;
    }
    if name.ends_with("embed_tokens.weight") {
        return Qwen4TensorClass::Embed;
    }
    if name == "lm_head.weight" {
        return Qwen4TensorClass::LmHead;
    }
    if name.contains(".ple.ple_embedding.ngram_embedding.shard_") {
        return Qwen4TensorClass::PleTable;
    }
    if name.contains(".ple.ple_embedding.") {
        return Qwen4TensorClass::PleBuffer;
    }
    if name.contains(".ple.") {
        return Qwen4TensorClass::PleSmall;
    }
    if name.contains(".mlp.experts.") {
        return if name.ends_with(".weight_scale_inv") {
            Qwen4TensorClass::ExpertScale
        } else {
            Qwen4TensorClass::Expert
        };
    }
    if name.contains(".mlp.shared_expert") || name.ends_with(".mlp.shared_expert_gate.weight") {
        return Qwen4TensorClass::SharedExpert;
    }
    if name.ends_with(".mlp.gate.weight") {
        return Qwen4TensorClass::Router;
    }
    if name.contains(".linear_attn.") {
        return Qwen4TensorClass::Gdn;
    }
    if name.contains(".self_attn.indexer.") {
        return Qwen4TensorClass::Indexer;
    }
    if name.contains(".self_attn.") {
        return Qwen4TensorClass::Qsa;
    }
    if name.contains("hyper_connection") {
        return Qwen4TensorClass::HyperConnection;
    }
    if name.contains("layernorm") || name.ends_with(".norm.weight") {
        return Qwen4TensorClass::Norm;
    }
    Qwen4TensorClass::Other
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_key_families() {
        assert_eq!(
            classify("model.language_model.layers.0.linear_attn.conv1d.weight"),
            Qwen4TensorClass::Gdn
        );
        assert_eq!(
            classify("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"),
            Qwen4TensorClass::Indexer
        );
        assert_eq!(
            classify("model.language_model.layers.3.mlp.experts.7.gate_proj.weight"),
            Qwen4TensorClass::Expert
        );
        assert_eq!(
            classify("model.language_model.layers.3.mlp.experts.7.gate_proj.weight_scale_inv"),
            Qwen4TensorClass::ExpertScale
        );
        assert_eq!(
            classify(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
            ),
            Qwen4TensorClass::PleTable
        );
        assert_eq!(
            classify("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"),
            Qwen4TensorClass::PleBuffer
        );
        assert_eq!(
            classify("mtp.layers.0.self_attn.q_proj.weight"),
            Qwen4TensorClass::Mtp
        );
    }

    #[test]
    fn layer_parser_is_strict() {
        assert_eq!(
            layer_of("model.language_model.layers.39.mlp.gate.weight"),
            Some(39)
        );
        assert_eq!(layer_of("model.language_model.embed_tokens.weight"), None);
    }

    /// 真机清单门：默认跳过；`OWL_QWEN4_DIR` 指向本地 FP8 目录时启用。
    #[test]
    fn scans_official_manifest_if_env() {
        let Ok(dir) = std::env::var("OWL_QWEN4_DIR") else {
            return;
        };
        let manifest = Qwen4Manifest::scan_dir(std::path::Path::new(&dir)).expect("manifest");
        let cfg =
            Qwen4Cfg::from_path(&std::path::Path::new(&dir).join("config.json")).expect("config");
        manifest.validate(&cfg).expect("manifest validate");
        assert_eq!(manifest.stats.ple_shards, 128);
        assert_eq!(manifest.stats.expert_weights, 30720);
        assert_eq!(manifest.stats.expert_scales, 30720);
        assert_eq!(manifest.stats.qsa_layers.len(), 10);
        assert_eq!(manifest.stats.gdn_layers.len(), 30);
        assert!(manifest.stats.fp8_bytes > 30_000_000_000);
    }
}
