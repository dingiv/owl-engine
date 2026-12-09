//! **维度事实的起点读取**(`ModelSpec::from_ckpt`):config.json 优先 +
//! 张量形状兜底(解释器化设计 §2.3;用户裁决 2026-10-16)。
//!
//! 规矩(与 `formats::kind` 同族):
//! - **config.json 优先**,逐项与索引实测形状**复核**;不符 ⇒ **以形状为准**
//!   并记入 [`SpecReport::mismatches`](响亮:warn 级,不静默);
//! - **键基座由索引实测定位**(哪个基座命中 `embed_tokens` 就用哪个),
//!   不写死在代码里(纯文本仓 `model` / 多模态仓 `model.language_model`);
//! - 层型表(`layer_types`)以**索引键面**为准(有 `self_attn.*` = full,
//!   有 `linear_attn.*` = GDN)—— config 只作复核;
//! - tokenizer/chat 文本**不从维度表推**(模型族事实,调用方给;
//!   [`SpecSource::tokenizer`]),dtype 同(计算档事实)。

use crate::contract::{Dtype, ModelError};
use crate::layers::mlp::MlpAct;
use crate::model::{AltRopeSpec, ModelSpec};
use crate::tokenizer::TokenizerSpec;
use std::collections::HashMap;
use std::path::Path;

/// 起点侧"非维度"事实(调用方给:计算 dtype + tokenizer 声明)
pub struct SpecSource<'a> {
    pub dtype: Dtype,
    pub tokenizer: &'a TokenizerSpec,
}

impl<'a> SpecSource<'a> {
    /// 组件档/族事实:dtype + tokenizer 声明取自模型族预设
    /// (维度事实仍从检查点读 —— 预设只供"非维度"两项)。
    pub fn family(preset: &'a ModelSpec) -> Self {
        Self {
            dtype: preset.dtype,
            tokenizer: &preset.tokenizer,
        }
    }
}

/// 读取账(键基座 + config↔形状 失配清单;空 = 完全一致)
#[derive(Debug, Default, Clone)]
pub struct SpecReport {
    /// 实测键基座(`model.language_model` / `model` / …;含尾点)。
    /// **空串 = 组件档**(草稿头/塔:检查点无 `embed_tokens` ⇒ 键为原生
    /// 命名直映,基座为空),此时维度事实全部来自 config.json。
    pub keys_base: String,
    /// 失配条目(`字段: config=X 形状=Y(采形状)`)
    pub mismatches: Vec<String>,
    /// 检查点声明的最大位置(`config.json: max_position_embeddings`;0 = 未声明)
    pub max_pos: usize,
    /// 根级 `vision_config` 在场(VLM 检查点)
    pub has_vision_cfg: bool,
    /// 根级 `image_token_id` 在场
    pub has_image_token: bool,
    /// 自带 MTP/NextN 层数(`mtp.layers.<n>.*` 去重计数;0 = 无)
    pub mtp_layers: usize,
}

/// **文本基座选择**（HF 键面；`from_ckpt` 与测试共用）。
///
/// 候选 = `*embed_tokens.weight` / `*embedding.weight` 的前缀；必须：
/// - 不是 MTP 头（`mtp.pre_fc_norm_embed_tokens.weight` 会伪装成基座）；
/// - 下面真的有 `layers.0.*`（视觉塔/词表塔不算）；
/// - 多个候选取最长前缀（`model.language_model.` 胜过 `model.`）。
fn text_base(keys: &[&str]) -> String {
    keys.iter()
        .filter_map(|k| {
            k.strip_suffix("embed_tokens.weight")
                .or_else(|| k.strip_suffix("embedding.weight"))
        })
        .filter(|b| !b.starts_with("mtp."))
        .filter(|b| {
            keys.iter().any(|k| {
                k.strip_prefix(*b)
                    .is_some_and(|r| r.starts_with("layers.0."))
            })
        })
        .max_by_key(|b| b.len())
        .map(str::to_string)
        .unwrap_or_default()
}

impl ModelSpec {
    /// 从检查点目录读维度事实(config.json 优先 + 形状兜底)。
    ///
    /// 终点侧(`Loadable::layout`)要什么形状由模型文件声明;本函数只负责
    /// **起点实测**,两者不符由装载器响亮拒(缺键/形状错归因)。
    pub fn from_ckpt(
        dir: &Path,
        src: SpecSource<'_>,
    ) -> Result<(ModelSpec, SpecReport), ModelError> {
        let cfg = owl_shared::file_loader::read(dir.join("config.json")).map_err(|e| {
            ModelError::Msg(format!("from_ckpt: 读 {}/config.json: {e}", dir.display()))
        })?;
        let v: serde_json::Value = serde_json::from_slice(&cfg)
            .map_err(|e| ModelError::Msg(format!("from_ckpt: config.json 解析: {e}")))?;
        let text = v.get("text_config").unwrap_or(&v);
        let (_, raw) = crate::formats::mmap::open_raw_index(dir)?;
        let idx: HashMap<String, crate::formats::mmap::RawEntry> = raw;

        // ---- 键基座:哪个前缀命中 embed_tokens(实测,禁写死)----
        // 组件档(草稿头/塔)本无 embed_tokens ⇒ 空基座(原生命名直映);
        // 维度事实退化为纯 config.json(缺项则由 pick 响亮拒)。
        // **基座必须带 `layers.0.*`**：Qwen3.8 检查点同时带
        // `mtp.pre_fc_norm_embed_tokens.weight`，只按后缀 `find_map` 会
        // 随机命中 `mtp.pre_fc_norm_`（HashMap 序）⇒ 层型表数出 0 层。
        // 过滤 MTP/视觉塔，并要求候选基座下真的有 `layers.0.*`。
        let keys: Vec<&str> = idx.keys().map(String::as_str).collect();
        let base = text_base(&keys);
        // 自带 MTP/NextN 头(键面事实;装载器与 `--check` 共用一条判据)
        let mtp_layers = {
            let mut idxs = std::collections::BTreeSet::new();
            for k in idx.keys() {
                if let Some(rest) = k.strip_prefix("mtp.layers.") {
                    if let Some(n) = rest.split('.').next().and_then(|x| x.parse::<usize>().ok()) {
                        idxs.insert(n);
                    }
                }
            }
            idxs.len()
        };
        let mut rep = SpecReport {
            keys_base: base.clone(),
            mismatches: Vec::new(),
            max_pos: text
                .get("max_position_embeddings")
                .and_then(|x| x.as_u64())
                .map(|n| n as usize)
                .unwrap_or(0),
            has_vision_cfg: v.get("vision_config").is_some(),
            has_image_token: v.get("image_token_id").and_then(|x| x.as_u64()).is_some(),
            mtp_layers,
        };

        // ---- 形状探针(指数级:`.weight` 直取;量化族 `.weight_packed` 配 `.weight_shape`)----
        let shape_of = |key: &str| -> Option<Vec<usize>> {
            if let Some(e) = idx.get(key) {
                return Some(e.shape.clone());
            }
            let shape_key = format!("{}_shape", key.strip_suffix(".weight")?);
            let mut s = idx.get(&shape_key)?.shape.clone();
            // weight_shape 语义 = [out, in] 或 [in, out](按条目判读);统一成 [rows, cols]
            if s.len() == 2 && s[0] < s[1] {
                s.swap(0, 1);
            }
            Some(s)
        };
        let first_layer = |suffix: &str| -> Option<Vec<usize>> {
            (0..256).find_map(|i| shape_of(&format!("{base}layers.{i}.{suffix}")))
        };
        let has = |suffix: &str| idx.keys().any(|k| k.ends_with(suffix));

        // ---- 层型表:索引键面为准 ----
        let mut layer_types: Vec<bool> = Vec::new();
        for i in 0..256 {
            let full = has(&format!("{base}layers.{i}.self_attn.q_proj.weight"))
                || has(&format!("{base}layers.{i}.self_attn.q_proj.weight_packed"))
                || has(&format!("{base}layers.{i}.self_attn.q_k_v_proj.weight"))
                || has(&format!(
                    "{base}layers.{i}.self_attn.q_k_v_proj.weight_packed"
                ));
            let gdn = has(&format!("{base}layers.{i}.linear_attn.in_proj_qkv.weight"))
                || has(&format!("{base}layers.{i}.linear_attn.in_proj_qkvz.weight"))
                || has(&format!(
                    "{base}layers.{i}.linear_attn.in_proj_qkv.weight_packed"
                ))
                || has(&format!(
                    "{base}layers.{i}.linear_attn.in_proj_qkvz.weight_packed"
                ));
            match (full, gdn) {
                (true, false) => layer_types.push(true),
                (false, true) => layer_types.push(false),
                (false, false) => break, // 连续层号断点 = 层数到顶
                (true, true) => {
                    return Err(ModelError::Msg(format!(
                        "from_ckpt: 层 {i} 同时带 self_attn 与 linear_attn 键(层型歧义)"
                    )))
                }
            }
        }
        let n_layers = layer_types.len();
        if n_layers == 0 {
            return Err(ModelError::Msg("from_ckpt: 索引里数不出任何解码层".into()));
        }
        let g =
            |k: &str| -> Option<usize> { text.get(k).and_then(|x| x.as_u64()).map(|x| x as usize) };
        let gf =
            |k: &str| -> Option<f32> { text.get(k).and_then(|x| x.as_f64()).map(|x| x as f32) };

        // 复核小器:config 值 vs 形状值(不符 ⇒ 采形状 + 记账)
        let mut pick = |field: &str,
                        cfg_v: Option<usize>,
                        shape_v: Option<usize>|
         -> Result<usize, ModelError> {
            match (cfg_v, shape_v) {
                (Some(c), Some(s)) if c != s => {
                    rep.mismatches
                        .push(format!("{field}: config={c} 形状={s}(采形状)"));
                    Ok(s)
                }
                (Some(c), _) => Ok(c),
                (None, Some(s)) => Ok(s),
                (None, None) => Err(ModelError::Msg(format!(
                    "from_ckpt: {field} 既无 config 也无形状"
                ))),
            }
        };

        let emb = shape_of(&format!("{base}embed_tokens.weight"))
            .or_else(|| shape_of(&format!("{base}embedding.weight")));
        let vocab = pick("vocab_size", g("vocab_size"), emb.as_ref().map(|s| s[0]))?;
        let hidden = pick("hidden_size", g("hidden_size"), emb.as_ref().map(|s| s[1]))?;
        let inter = pick(
            "intermediate_size",
            g("intermediate_size"),
            first_layer("mlp.gate_proj.weight").map(|s| s[0]),
        )?;
        let hd = pick(
            "head_dim",
            g("head_dim"),
            first_layer("self_attn.q_norm.weight").map(|s| s[0]),
        )?;
        let hkv = match first_layer("self_attn.k_proj.weight") {
            Some(s) => pick(
                "num_key_value_heads",
                g("num_key_value_heads"),
                Some(s[0] / hd),
            )?,
            None => g("num_key_value_heads")
                .ok_or_else(|| ModelError::Msg("from_ckpt: num_key_value_heads 无据".into()))?,
        };
        let gate_mul = text
            .get("attn_output_gate")
            .and_then(|x| x.as_bool())
            .unwrap_or(false) as usize
            + 1;
        let hq = match first_layer("self_attn.q_proj.weight") {
            Some(s) => pick(
                "num_attention_heads",
                g("num_attention_heads"),
                Some(s[0] / hd / gate_mul),
            )?,
            None => g("num_attention_heads")
                .ok_or_else(|| ModelError::Msg("from_ckpt: num_attention_heads 无据".into()))?,
        };
        // GDN 头:config 给头数+头维;索引只查**乘积**是否一致
        // (头维是 GDN 自己的 hk_dim,与 FA 的 hd 无关 —— 别拿 hd 去除)。
        // 纯 full-attention 档(草稿头/塔)无 GDN 层 ⇒ 四元组归零
        // (零不参与任何形状律;有 GDN 层而 config 缺项则响亮拒)。
        let has_gdn = layer_types.iter().any(|&full| !full);
        let (nk, hk_dim, nv, hv_dim) = if !has_gdn {
            (0, 0, 0, 0)
        } else {
            let nk = g("linear_num_key_heads")
                .ok_or_else(|| ModelError::Msg("from_ckpt: linear_num_key_heads 无据".into()))?;
            let nv = g("linear_num_value_heads")
                .ok_or_else(|| ModelError::Msg("from_ckpt: linear_num_value_heads 无据".into()))?;
            let mut gdn_pair = |field: &str,
                                cfg_dim: Option<usize>,
                                prod: Option<usize>,
                                heads: usize|
             -> Result<usize, ModelError> {
                let cfg_dim =
                    cfg_dim.ok_or_else(|| ModelError::Msg(format!("from_ckpt: {field} 无据")))?;
                let Some(p) = prod else { return Ok(cfg_dim) };
                if p == heads * cfg_dim {
                    return Ok(cfg_dim);
                }
                rep.mismatches.push(format!(
                    "{field}: config={cfg_dim}(×{heads}={}) 形状总宽={p}(采形状)",
                    heads * cfg_dim
                ));
                if p % heads == 0 {
                    Ok(p / heads)
                } else {
                    rep.mismatches.push(format!(
                        "{field}: 形状总宽 {p} 不被头数 {heads} 整除(采 config)"
                    ));
                    Ok(cfg_dim)
                }
            };
            // in_proj_qkv 行数 = 2·nk·hk_dim + nv·hv_dim(**三段融合:q|k|v**);
            // in_proj_z 行数 = nv·hv_dim(门)。故 v 段先定,再拿余量核 qk 段。
            let hv_dim = gdn_pair(
                "linear_value_head_dim",
                g("linear_value_head_dim"),
                first_layer("linear_attn.in_proj_z.weight").map(|s| s[0]),
                nv,
            )?;
            let hk_dim = gdn_pair(
                "linear_key_head_dim",
                g("linear_key_head_dim"),
                first_layer("linear_attn.in_proj_qkv.weight")
                    .map(|s| s[0].saturating_sub(nv * hv_dim) / 2),
                nk,
            )?;
            (nk, hk_dim, nv, hv_dim)
        };
        // tied:config 为准;索引见 lm_head 而 config 说 tied ⇒ 记账(config 胜,
        // 与装载面同律:tied 复 embed 表,lm_head 键不装载)
        let tied = v
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .or_else(|| text.get("tie_word_embeddings").and_then(|x| x.as_bool()))
            .unwrap_or(false);
        if tied && has("lm_head.weight") {
            rep.mismatches
                .push("tie_word_embeddings: config=true 但索引有 lm_head.weight(采 config)".into());
        }
        let eps = gf("rms_norm_eps")
            .or_else(|| gf("layer_norm_eps"))
            .unwrap_or(1e-6);
        // 激活是模型事实（Spark 的 hidden_act = gelu = exact erf；Qwen = silu）。
        // **qk_norm 检测必须扫层，不能只看 layer 0**（2026-12-04 主干现场）：
        // Qwen3.8 是 hybrid（layer 0 = GDN，根本没有 `self_attn`），旧检测
        // 恒 false ⇒ 不装 q_norm，而 attention 层的融合插池核仍引用它 ⇒
        // 执行期「Weight 'q_norm': 未装载」整 turn 弃置。
        // 扫到任一层的 `.self_attn.q_norm.weight` 即为真（层数上界 128）。
        // （2026-12-07 回归：Qwen4 合并把本扫描退回 layer-0 旧写法，
        //  27B AWQ / safetensors 档全部在装配期毒值落地。）
        let qk_norm = (0..128).any(|i| {
            has(&format!("{base}layers.{i}.self_attn.q_norm.weight"))
                || has(&format!("{base}layers.{i}.self_attn.q_norm.weight_packed"))
        });
        // Spark 的 per-head 标量门是独立 g_proj；Qwen 把 per-dim gate
        // 内联在 q_proj 输出里（无 g_proj 键）。
        let head_gate = has(&format!("{base}layers.0.self_attn.g_proj.weight"))
            || has(&format!("{base}layers.0.self_attn.g_proj.weight_packed"));
        // **q|k|v 融合**(2026-12-04):官方 CT 量化档把三段存成一个
        // `q_k_v_proj` 矩阵 ⇒ Attention 走 fused arm(一次 GEMM + 切片);
        // 拆成三条 Linear 的档(BF16 源 / 老整形)键面没有它 ⇒ 逐字旧行为。
        let fused_qkv = has(&format!("{base}layers.0.self_attn.q_k_v_proj.weight"))
            || has(&format!(
                "{base}layers.0.self_attn.q_k_v_proj.weight_packed"
            ));
        let mlp_act = match text
            .get("hidden_act")
            .and_then(|x| x.as_str())
            .unwrap_or("silu")
        {
            "silu" | "swish" => MlpAct::Silu,
            "gelu" => MlpAct::GeluErf,
            other => {
                return Err(ModelError::Msg(format!(
                    "from_ckpt: hidden_act={other:?} 未接（只接 silu/swish/gelu）"
                )))
            }
        };
        // sliding/full 的**逐层窗口**：config.layer_types 是语义权威；键面只能
        // 看出 "有 self_attn"，看不出 sliding。Spark 36 层 = 27 sliding + 9 full。
        let cfg_layer_types = text.get("layer_types").and_then(|x| x.as_array());
        let sliding_window = g("sliding_window").unwrap_or(0);
        let layer_windows: Vec<usize> = (0..n_layers)
            .map(|i| {
                let is_sliding = cfg_layer_types
                    .and_then(|a| a.get(i))
                    .and_then(|x| x.as_str())
                    .is_some_and(|s| s == "sliding_attention");
                if is_sliding {
                    sliding_window
                } else {
                    0
                }
            })
            .collect();
        let alt_rope = if layer_windows.iter().any(|&w| w > 0) {
            let rp = text
                .get("rope_parameters")
                .and_then(|x| x.get("sliding_attention"));
            let theta = rp
                .and_then(|x| x.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .unwrap_or(10_000.0) as f32;
            let partial = rp
                .and_then(|x| x.get("partial_rotary_factor"))
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0);
            let rotary_dim = ((hd as f64) * partial).round() as usize;
            // **这里是"模型事实"，不是"预算"**：`max_pos` 原样保留检查点声明
            // （Spark 声明 1M）。真正的表长由装配期按 `max_context_length + gap`
            // 算的 `pos_cap` 裁（见 `model_source::build_hf_rope`）—— spec 只
            // 负责"这模型最多能到哪"，不替引擎省内存。
            //
            // 历史：这里曾把 `max_pos` 硬砍到 131 072（"1M 模型只建到 128k"），
            // 于是 262k 档在 boot 期被"max_context_length > rope 表长"拒启；
            // 正确的收口点是 pos_cap（配置派生），不是 spec 常量。
            let cap = rep.max_pos;
            Some(AltRopeSpec {
                max_pos: cap,
                rotary_dim,
                theta,
            })
        } else {
            None
        };

        let spec = ModelSpec {
            vocab,
            head_vocab: vocab,
            head_split: false,
            hidden,
            inter,
            dtype: src.dtype,
            full_heads: (hq, hkv, hd),
            gdn_heads: (nk, hk_dim, nv, hv_dim),
            eps,
            layer_types,
            layer_windows,
            mlp_act,
            qk_norm,
            head_gate,
            fused_qkv,
            alt_rope,
            tokenizer: src.tokenizer.clone(),
            tied,
        };
        Ok((spec, rep))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **基座选择回归**（2026-12-02）：Qwen3.8 的 MTP 头带
    /// `mtp.pre_fc_norm_embed_tokens.weight`，不能让它抢走文本基座。
    #[test]
    fn text_base_skips_mtp_and_requires_layers() {
        let keys = [
            "mtp.pre_fc_norm_embed_tokens.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
        ];
        assert_eq!(text_base(&keys), "model.language_model.");
        // 没有 layers.0 的候选（纯组件/视觉塔）不得当基座。
        assert_eq!(
            text_base(&[
                "model.visual.embed_tokens.weight",
                "model.visual.blocks.0.attn.proj.weight"
            ]),
            ""
        );
    }

    /// 资源目录(清单优先,缺则默认路径;`key` = 资源清单键)
    fn dir(key: &str, default: &str) -> Option<std::path::PathBuf> {
        let p = std::path::PathBuf::from(owl_shared::testkit::resource_or(key, default));
        p.is_dir().then_some(p)
    }

    /// 对拍器:逐字段(数值 + 层型表),tokenizer/dtype 由调用方给不一致
    fn assert_same(got: &ModelSpec, want: &ModelSpec, tag: &str) {
        assert_eq!(got.vocab, want.vocab, "[{tag}] vocab");
        assert_eq!(got.hidden, want.hidden, "[{tag}] hidden");
        assert_eq!(got.inter, want.inter, "[{tag}] inter");
        assert_eq!(got.full_heads, want.full_heads, "[{tag}] full_heads");
        assert_eq!(got.gdn_heads, want.gdn_heads, "[{tag}] gdn_heads");
        assert!((got.eps - want.eps).abs() < 1e-9, "[{tag}] eps");
        assert_eq!(got.layer_types, want.layer_types, "[{tag}] layer_types");
        assert_eq!(got.tied, want.tied, "[{tag}] tied");
    }

    /// 手写常量 == from_ckpt(0.8B / 27B AWQ 两档真检查点)
    #[test]
    fn matches_handwritten_specs() {
        for (env, default, want_fn, tag) in [
            (
                "ckpt:0.8b",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../models/Qwen/Qwen3.5-0.8B"
                ),
                crate::formats::qwen35::qwen3_5_0_8b as fn() -> ModelSpec,
                "0.8B",
            ),
            (
                "ckpt:27b-awq",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../models/cyankiwi/Qwen3.8-27B-AWQ-INT4"
                ),
                crate::formats::qwen35::qwen3_8_27b as fn() -> ModelSpec,
                "27B-AWQ",
            ),
        ] {
            let Some(d) = dir(env, default) else {
                owl_shared::testkit::report::skip(format_args!("{default} 不在({env} 可指路)"));
                continue;
            };
            let want = want_fn();
            let (got, rep) = ModelSpec::from_ckpt(
                &d,
                SpecSource {
                    dtype: want.dtype,
                    tokenizer: &want.tokenizer,
                },
            )
            .unwrap_or_else(|e| panic!("[{tag}] from_ckpt: {e}"));
            eprintln!(
                "[{tag}] keys_base = {:?};失配 {} 条",
                rep.keys_base,
                rep.mismatches.len()
            );
            for m in &rep.mismatches {
                eprintln!("[{tag}]   · {m}");
            }
            assert_same(&got, &want, tag);
        }
    }

    /// **组件档**(DFlash2 草稿:无 `embed_tokens` ⇒ 空基座 + 维度全走
    /// config.json)—— 对拍旧手写常量(两种起点族同判据)。
    #[test]
    fn reads_component_draft_spec() {
        for (env, default, tag) in [
            (
                "ckpt:dflash2",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../models/syvai/Qwen3.8-27B-DFlash2-W4A16"
                ),
                "W4A16",
            ),
            (
                "ckpt:dflash2-bf16",
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../models/z-lab/Qwen3.8-27B-DFlash2"
                ),
                "BF16",
            ),
        ] {
            let Some(d) = dir(env, default) else {
                owl_shared::testkit::report::skip(format_args!(
                    "[{tag}] 草稿检查点不在({env} 可指路)"
                ));
                continue;
            };
            let preset = crate::formats::qwen35::qwen3_8_27b();
            let (spec, rep) = ModelSpec::from_ckpt(&d, SpecSource::family(&preset))
                .unwrap_or_else(|e| panic!("[{tag}] from_ckpt: {e}"));
            eprintln!(
                "[{tag}] draft keys_base={:?};失配 {} 条 {:?}",
                rep.keys_base,
                rep.mismatches.len(),
                rep.mismatches
            );
            assert_eq!(rep.keys_base, "", "[{tag}] 组件档 = 空基座(原生命名直映)");
            assert_eq!(
                (spec.hidden, spec.inter, spec.vocab),
                (5120, 17408, 248320),
                "[{tag}] 主维"
            );
            assert_eq!(spec.full_heads, (32, 8, 128), "[{tag}] FA 头");
            assert_eq!(spec.layer_types.len(), 5, "[{tag}] 草稿层数");
            assert!((spec.eps - 1e-6).abs() < 1e-9, "[{tag}] eps");
            assert_eq!(spec.gdn_heads, (0, 0, 0, 0), "[{tag}] 无 GDN 层");
        }
    }

    /// 4B-VL:from_ckpt 的文本 spec == `VlmCfg::from_json` 的 text_spec(同一份 config 两条读法)
    #[test]
    fn matches_vlm_text_spec() {
        let Some(d) = dir(
            "ckpt:qwen35-4b",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen/Qwen3.5-4B"),
        ) else {
            owl_shared::testkit::report::skip("4B-VL 检查点不在");
            return;
        };
        let raw = owl_shared::file_loader::read(d.join("config.json")).expect("config.json");
        let cfg = crate::vlm::VlmCfg::from_json(&raw).expect("VlmCfg::from_json");
        let spec = cfg.text_spec.as_ref().expect("4B-VL 整装档 text_spec");
        let (got, rep) = ModelSpec::from_ckpt(
            &d,
            SpecSource {
                dtype: spec.dtype,
                tokenizer: &spec.tokenizer,
            },
        )
        .expect("from_ckpt(4B)");
        eprintln!(
            "[4B-VL] keys_base = {:?};失配 {} 条",
            rep.keys_base,
            rep.mismatches.len()
        );
        assert!(
            rep.mismatches.is_empty(),
            "4B 应零失配: {:?}",
            rep.mismatches
        );
        assert_eq!(rep.keys_base, "model.language_model.");
        assert_same(&got, spec, "4B-VL");
    }
}
