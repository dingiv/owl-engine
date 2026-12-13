//! VLM 装配(Qwen3.5 系:视觉塔 + 文本主干)—— **M4 注入文本模型**。
//!
//! 与 [`crate::model`] 的分工(同 `specs/` 拆分律):主干机制住 model,
//! **装配**住这里 —— 塔输出 [N, D] 怎么进文本流、位置号怎么建、
//! 检查点两段键怎么合,是本文件的全部职责,零新数学。
//!
//! 数据流(与 HF `Qwen3_5ForConditionalGeneration` 同位):
//!
//! ```text
//! pixel_values ─→ VisionTower ─→ merged [N, D]
//! input_ids ─→ embed [L, D] ─→ image_scatter(idx) ─→ layers ─→ norm ─→ lm_head
//!                       ▲                              ▲
//!                   host idx [L]                  host m-RoPE 表 [L, half]
//! ```
//!
//! 三个注入点各自显式(`ForwardCtx::with_vlm_image` / `with_vlm_rope` +
//! 本文件的 host 表),`None` 时 = 现役纯文本路径,**零节点零开销**。
//!
//! 装配律:
//! - 塔输出宽 = 文本 hidden(4B:2560)—— `Vlm::new` 期互证,不匹配响亮拒;
//! - 占位 token 数(ids 里 `image_token_id` 的个数)必须 = 塔输出行数,
//!   否则 [`Vlm::inputs`] 响亮拒(HF 在 `masked_scatter` 处静默错位);
//! - prefill 位置表 = `arange(L)` **rank 2 [L,1]**(现役 rope 核声明 rank 2,
//!   塔侧同款;m-RoPE 表按行号直取 ⇒ 行号即 token 号);
//! - decode 增量位 = `past + delta`(HF `mrope_position_deltas` 同义)。

/// **图像预处理**（preprocessor_config.json 语义；2026-11-16 业务下沉 P5）。
///
/// 服务面/库使用者只需要 `pixel_values + grid`；解码/缩放/归一化是**视觉塔
/// 契约的产地**，不是 HTTP 应用的事。
pub mod preprocess;

use std::sync::Arc;

use crate::contract::{Dtype, ModelError};
use crate::formats::gguf::{mmproj_vision_cfg, rope_facts, token_id, Gguf};
use crate::formats::qwen35::Qwen35Convention;
use crate::layers::mrope::{split_video_frames, token_types, MropeCfg};
use crate::layers::vision::{GridThw, VisionCfg, VisionInputs, VisionTables, VisionTower};
use crate::model::{Model, ModelSpec};
use crate::module::{ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, PlanSource, QuantPlan};
use crate::TensorOps;

/// **一张图的预处理结果**(服务面 → 引擎的显式输入;值全为 host f32)。
///
/// `pixel_values` = `[n_patch, 3·temporal·16·16]`(processor 的 2×2 块序);
/// `grid` = `(t, h_patches, w_patches)`。产出方 = [`preprocess`]（本 crate）；
/// 引擎只消费这个契约。
#[derive(Clone, Debug, PartialEq)]
pub struct VlmImage {
    pub pixel_values: Pixels,
    pub grid: GridThw,
}

/// **一段视频的预处理结果**（服务面 → 引擎的显式输入）。
///
/// 与 [`VlmImage`] 的唯一口径差别 = `grid` 的 **t 轴是 temporal patch 数**
/// （= 帧数 / `temporal_patch_size`），`pixel_values` 的 temporal 槽里放的是
/// **相邻两帧**而不是同一帧广播两遍。`frames` 保留原始帧数（诊断/记账用）。
///
/// 形状：`pixel_values` = `[grid_t·grid_h·grid_w, 3·temporal·16·16]`，
/// 序与图像同为 `(grid_t, grid_h, grid_w, merge_h, merge_w, C, temporal, p, p)`
/// —— 词法上就是把图像的 `grid_h/grid_w` 外面再套一层 `grid_t`。
#[derive(Clone, Debug, PartialEq)]
pub struct VlmVideo {
    pub pixel_values: Pixels,
    pub grid: GridThw,
    /// 原始帧数（未配对前；= `grid.0 * temporal`，奇数时末帧被复制补齐）
    pub frames: usize,
}

/// 预处理像素的**廉价可克隆**容器（`Arc<Vec<f32>>`）。
///
/// GUI agent 每轮请求都会把历史截图逐字节重发；服务面按 data URL 缓存
/// `VlmImage`，但 `VlmImage::clone()` 仍会复制 20MiB 级像素（4 张图实测
/// ~33ms 进 TTFT）。改成 Arc 后 clone 只加引用计数，数据只读共享。
/// `Deref<Target=[f32]>` 保住既有 `&pixel_values` / `.len()` / 切片用法。
#[derive(Clone, Debug)]
pub struct Pixels {
    values: Arc<Vec<f32>>,
    hash: Arc<std::sync::OnceLock<(u64, u64)>>,
}

impl PartialEq for Pixels {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl Pixels {
    pub fn new(values: Vec<f32>) -> Self {
        Self {
            values: Arc::new(values),
            hash: Arc::new(std::sync::OnceLock::new()),
        }
    }

    pub fn as_slice(&self) -> &[f32] {
        self.values.as_slice()
    }

    /// 双 64 位内容指纹（逐 `f32.to_bits()`；首次调用算，之后随图复用）。
    ///
    /// 服务面每轮都会对**全部历史图**做删除识别/塔缓存查键；4 张 1280×704
    /// 图 = 86MiB 像素，逐轮重算会把 ~36ms 塞进 handler。像素不可变 ⇒
    /// 结果用 `Arc<OnceLock>` 跨 clone 缓存（新图仍只算一次，~9ms）。
    pub fn content_hash(&self) -> (u64, u64) {
        *self.hash.get_or_init(|| {
            let mut h1 = 0xcbf2_9ce4_8422_2325u64;
            let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
            for &v in self.values.iter() {
                let bits = v.to_bits() as u64;
                h1 = (h1 ^ bits).wrapping_mul(0x0000_0100_0000_01b3);
                h2 ^= bits
                    .wrapping_add(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(h2 << 6)
                    .wrapping_add(h2 >> 2);
            }
            (h1, h2)
        })
    }
}

impl std::ops::Deref for Pixels {
    type Target = [f32];

    fn deref(&self) -> &Self::Target {
        self.values.as_slice()
    }
}

impl AsRef<[f32]> for Pixels {
    fn as_ref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl From<Vec<f32>> for Pixels {
    fn from(values: Vec<f32>) -> Self {
        Self::new(values)
    }
}

impl FromIterator<f32> for Pixels {
    fn from_iter<I: IntoIterator<Item = f32>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Pixels {
    type Item = &'a f32;
    type IntoIter = std::slice::Iter<'a, f32>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// VLM 超参(`config.json` 单源;文本 + 塔 + 占位 token 三族)
pub struct VlmCfg {
    /// 塔超参
    pub vision: VisionCfg,
    /// m-RoPE 超参(sections / rotary_dim / theta / merge)
    pub mrope: MropeCfg,
    /// 文本 hidden(= 塔 out_hidden)
    pub hidden: usize,
    /// 文本层数
    pub layers: usize,
    /// 图像占位 token(248056)
    pub image_token: u32,
    /// 视频占位 token(248057;仅 `Some` 时参与位置号分段)
    pub video_token: Option<u32>,
    /// 检查点文本段前缀(`model.language_model`)
    pub text_prefix: String,
    /// 文本主干结构参数(config.json:text_config 直译;`Vlm::new` 消费)。
    /// **`None`** = 文本主干不由本对象装配（Qwen4：`Qwen4Model` 由引擎装载器
    /// 独立装好；本对象只承载塔 + 位置/占位事实）。
    pub text_spec: Option<ModelSpec>,
}

impl VlmCfg {
    /// **从模型目录 `config.json` 读**(零手工抄数;Holo/4B 通吃)
    pub fn from_json(cfg_text: &[u8]) -> Result<VlmCfg, ModelError> {
        let v: serde_json::Value = serde_json::from_slice(cfg_text)
            .map_err(|e| ModelError::Msg(format!("vlm config.json 解析: {e}")))?;
        let text = v
            .get("text_config")
            .ok_or_else(|| ModelError::Msg("config.json 无 text_config".into()))?;
        let g = |k: &str| -> Result<usize, ModelError> {
            text.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Msg(format!("text_config 缺 {k}")))
        };
        let gp = |k: &str| -> Result<f32, ModelError> {
            text.get("rope_parameters")
                .and_then(|r| r.get(k))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| ModelError::Msg(format!("rope_parameters 缺 {k}")))
        };
        let vision = VisionCfg::from_json(cfg_text)?;
        let head_dim = g("head_dim")?;
        let partial = gp("partial_rotary_factor")?;
        let rotary_dim = (head_dim as f32 * partial).round() as usize;
        let sections = text
            .get("rope_parameters")
            .and_then(|r| r.get("mrope_section"))
            .and_then(|x| x.as_array())
            .map(|a| {
                // 元素必须是非负整数(2026-10-17 审查 §六轮:原 `as_u64().unwrap_or(0)`
                // 是静默回退 —— 非数值元素会变成 0 段,切分悄悄变形)
                a.iter()
                    .map(|x| {
                        x.as_u64().map(|v| v as usize).ok_or_else(|| {
                            ModelError::Msg(format!("mrope_section 元素须为非负整数,实得 {x}"))
                        })
                    })
                    .collect::<Result<Vec<usize>, ModelError>>()
            })
            .transpose()?
            .ok_or_else(|| ModelError::Msg("rope_parameters 缺 mrope_section".into()))?;
        if sections.len() != 3 {
            return Err(ModelError::Msg(format!(
                "mrope_section 需三网格 [T,H,W],实得 {sections:?}"
            )));
        }
        let hidden = g("hidden_size")?;
        if vision.out_hidden != hidden {
            return Err(ModelError::Msg(format!(
                "塔 out_hidden {} ≠ 文本 hidden {hidden}(装配不成立)",
                vision.out_hidden
            )));
        }
        let image_token = v
            .get("image_token_id")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| ModelError::Msg("config.json 缺 image_token_id".into()))?
            as u32;
        let video_token = v
            .get("video_token_id")
            .and_then(|x| x.as_u64())
            .map(|x| x as u32);
        let layer_types = text
            .get("layer_types")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .map(|x| x.as_str() == Some("full_attention"))
                    .collect::<Vec<bool>>()
            })
            // 缺 `layer_types` ⇒ 按**家族规则**派生(3 GDN : 1 FA);
            // `num_hidden_layers` 缺失/为 0 = 层型表不可定 ⇒ **响亮拒**
            // (原 `unwrap_or(0)` 会静默生成空层型表 = "没有 GDN/FA 层" 的错模型)
            .map_or_else(
                || {
                    let n = g("num_hidden_layers")?;
                    if n == 0 {
                        return Err(ModelError::Msg(
                            "text_config.num_hidden_layers = 0(层型表不可定)".into(),
                        ));
                    }
                    Ok(crate::formats::qwen35::hybrid_3to1(n))
                },
                Ok,
            )?;
        // eos 字面量:Qwen3.5 家族共享(vocab 248320;`<|im_end|>` = 248044)
        let eos: Vec<&'static str> = if text.get("eos_token_id").is_some() {
            vec!["<|im_end|>"]
        } else {
            Vec::new()
        };
        let text_spec = ModelSpec {
            vocab: g("vocab_size")?,
            head_vocab: g("vocab_size")?, // VLM 不进 TP(v1):头 = 全量
            head_split: false,
            hidden,
            inter: g("intermediate_size")?,
            dtype: Dtype::F16,
            full_heads: (
                g("num_attention_heads")?,
                g("num_key_value_heads")?,
                head_dim,
            ),
            gdn_heads: (
                g("linear_num_key_heads")?,
                g("linear_key_head_dim")?,
                g("linear_num_value_heads")?,
                g("linear_value_head_dim")?,
            ),
            eps: gp("rms_norm_eps").unwrap_or_else(|_| {
                text.get("rms_norm_eps")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1e-6) as f32
            }),
            layer_types,
            layer_windows: vec![],
            mlp_act: crate::layers::mlp::MlpAct::Silu,
            qk_norm: true,
            head_gate: false,
            fused_qkv: false,
            alt_rope: None,
            // FIXME(M5 服务面):chat 注入文本需按 4B 的 `chat_template.jinja`
            // 逐字校订(思考开关 / reasoning effort);本刀走 id 直喂
            // (处理器产 input_ids),不进这条链。
            tokenizer: crate::tokenizer::TokenizerSpec {
                eos_tokens: eos,
                chat: crate::tokenizer::ChatFormat {
                    prefix: String::new(),
                    suffix: String::new(),
                    im_open: String::new(),
                    im_close: String::new(),
                    assistant_open: String::new(),
                    think_prefill: String::new(),
                },
            },
            tied: v
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
        };
        Ok(VlmCfg {
            mrope: MropeCfg::new(
                [sections[0], sections[1], sections[2]],
                rotary_dim,
                gp("rope_theta")?,
                vision.merge,
            )?,
            vision,
            hidden,
            layers: g("num_hidden_layers")?,
            image_token,
            video_token,
            text_prefix: "model.language_model".into(),
            text_spec: Some(text_spec),
        })
    }

    /// **Qwen4 装配档**（2026-12-07）：塔 + m-RoPE + 占位 token 的事实面。
    ///
    /// 与 [`Self::from_json`] 的差异（全部源自 Qwen4 检查点结构，不是省略）：
    /// - 文本主干是 `Qwen4Model`（QSA/GDN/MoE/HC），**不是** Qwen3.5 的
    ///   `ModelSpec` ⇒ `text_spec = None`（文本权重由引擎装载器负责）；
    /// - Qwen4 文本配置没有 `intermediate_size`（MoE 档），无法构造 `ModelSpec`；
    /// - m-RoPE 与 Qwen3.5 同谱（`rope_parameters.mrope_section` +
    ///   `mrope_interleaved = true`），复用 [`MropeCfg`]（interleaved 频率重组）。
    ///
    /// 三处装配互证与 `from_json` 同律：塔宽 = 文本 hidden、段和 = half、
    /// 占位 token 在场；任一不成立 = 响亮拒。
    pub fn from_qwen4(cfg_text: &[u8]) -> Result<VlmCfg, ModelError> {
        let v: serde_json::Value = serde_json::from_slice(cfg_text)
            .map_err(|e| ModelError::Msg(format!("Qwen4 vlm config.json 解析: {e}")))?;
        let text = v
            .get("text_config")
            .ok_or_else(|| ModelError::Msg("Qwen4 config.json 无 text_config".into()))?;
        let g = |k: &str| -> Result<usize, ModelError> {
            text.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Msg(format!("Qwen4 text_config 缺 {k}")))
        };
        let rope = text.get("rope_parameters");
        let gp = |k: &str| -> Result<f32, ModelError> {
            rope.and_then(|r| r.get(k))
                .or_else(|| text.get(k))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| ModelError::Msg(format!("Qwen4 rope_parameters 缺 {k}")))
        };
        let vision = VisionCfg::from_json(cfg_text)?;
        let head_dim = g("head_dim")?;
        let rotary_dim = (head_dim as f32 * gp("partial_rotary_factor")?).round() as usize;
        // interleaved 频率重组（`slice(offset, section*3, 3)`）是 [`MropeCfg`]
        // 的唯一实现；非 interleaved 的 Qwen4 变体 = 未接（响亮拒，不猜）。
        let interleaved = rope
            .and_then(|r| r.get("mrope_interleaved"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        if !interleaved {
            return Err(ModelError::Msg(
                "Qwen4 vlm: 只接 rope_parameters.mrope_interleaved = true（非 interleaved 未接）"
                    .into(),
            ));
        }
        let sections = rope
            .and_then(|r| r.get("mrope_section"))
            .and_then(|x| x.as_array())
            .ok_or_else(|| ModelError::Msg("Qwen4 rope_parameters 缺 mrope_section".into()))?
            .iter()
            .map(|x| {
                x.as_u64().map(|n| n as usize).ok_or_else(|| {
                    ModelError::Msg(format!("mrope_section 元素须为非负整数,实得 {x}"))
                })
            })
            .collect::<Result<Vec<usize>, ModelError>>()?;
        if sections.len() != 3 {
            return Err(ModelError::Msg(format!(
                "Qwen4 mrope_section 需三网格 [T,H,W],实得 {sections:?}"
            )));
        }
        let hidden = g("hidden_size")?;
        if vision.out_hidden != hidden {
            return Err(ModelError::Msg(format!(
                "Qwen4 塔 out_hidden {} ≠ 文本 hidden {}(装配不成立)",
                vision.out_hidden, hidden
            )));
        }
        let image_token = v
            .get("image_token_id")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| ModelError::Msg("Qwen4 config.json 缺 image_token_id".into()))?
            as u32;
        let video_token = v
            .get("video_token_id")
            .and_then(|x| x.as_u64())
            .map(|x| x as u32);
        Ok(VlmCfg {
            mrope: MropeCfg::new(
                [sections[0], sections[1], sections[2]],
                rotary_dim,
                gp("rope_theta")?,
                vision.merge,
            )?,
            vision,
            hidden,
            layers: g("num_hidden_layers")?,
            image_token,
            video_token,
            text_prefix: String::new(),
            text_spec: None,
        })
    }

    /// **从 GGUF 双文件读 VLM 超参**(2026-10-21):文本 `.gguf` 提供
    /// text/mRoPE/占位 token,mmproj `.gguf` 提供视觉塔。
    ///
    /// 与 [`Self::from_json`] 同律:三处（塔宽 = 文本 hidden、mRoPE 段和、
    /// 图像占位 token 在场）缺一/不符 = 响亮拒。GGUF 没有 `image_token_id`
    /// 冗余键 ⇒ 从 `tokenizer.ggml.tokens` 按词面查 id（`<|image_pad|>`）。
    ///
    /// `text_spec` = 引擎已推导的文本 spec（含 MTP 块排除后的解码层数）。
    pub fn from_gguf(
        text: &Gguf,
        mmproj: &Gguf,
        text_spec: ModelSpec,
    ) -> Result<VlmCfg, ModelError> {
        let vision = mmproj_vision_cfg(mmproj)?;
        if vision.out_hidden != text_spec.hidden {
            return Err(ModelError::Msg(format!(
                "GGUF VLM:塔 out_hidden {} ≠ 文本 hidden {}（装配不成立）",
                vision.out_hidden, text_spec.hidden
            )));
        }
        let rf = rope_facts(text)?;
        let sections = text
            .kv
            .opt_u32s("qwen35.rope.dimension_sections")
            .map_err(|e| ModelError::Msg(format!("GGUF VLM mRoPE: {e}")))?
            .ok_or_else(|| {
                ModelError::Msg(
                    "GGUF VLM: 缺 `qwen35.rope.dimension_sections`（不是 Qwen3.5-VL？）".into(),
                )
            })?;
        let sec = match sections.as_slice() {
            [a, b, c] => [*a as usize, *b as usize, *c as usize],
            [a, b, c, 0] => [*a as usize, *b as usize, *c as usize],
            other => {
                return Err(ModelError::Msg(format!(
                    "GGUF VLM: rope.dimension_sections={other:?}（期望 [T,H,W] 或 [T,H,W,0]）"
                )))
            }
        };
        let mrope = MropeCfg::new(sec, rf.rotary_dim, rf.theta, vision.merge)?;
        let image_token = token_id(text, "<|image_pad|>")?.ok_or_else(|| {
            ModelError::Msg("GGUF VLM: 词表缺 `<|image_pad|>`（图像占位 token 不可定）".into())
        })?;
        let video_token = token_id(text, "<|video_pad|>")?;
        if video_token == Some(image_token) {
            return Err(ModelError::Msg(
                "GGUF VLM: `<|image_pad|>` 与 `<|video_pad|>` 映射到同一 id".into(),
            ));
        }
        let hidden = text_spec.hidden;
        let layers = text_spec.layer_types.len();
        if layers == 0 {
            return Err(ModelError::Msg("GGUF VLM: 文本层数为 0".into()));
        }
        Ok(VlmCfg {
            vision,
            mrope,
            hidden,
            layers,
            image_token,
            video_token,
            // GGUF 文本主干用 `GgufConvention`；本字段只服务 `Vlm::new` 的
            // HF 装配，`from_model` 路径不读它。
            text_prefix: String::new(),
            text_spec: Some(text_spec),
        })
    }
}

/// VLM 一步的 host 表(一次 `build` 出齐;`prefill` 原样消费)
#[derive(Clone)]
pub struct VlmInputs {
    /// 位置表 [L, 1] f32 = arange(L)(m-RoPE 表按行号直取)
    pub pos: TensorOps,
    /// 行号表 [L] f32:≥ 0 = 取塔输出行;负 = 文本位保留 embed
    pub idx: TensorOps,
    /// 行号表 host 副本(断言/槽位映射用;与 `idx` 同源)
    pub idx_host: Vec<f32>,
    /// m-RoPE cos 行表 [L, half]
    pub cos: TensorOps,
    /// m-RoPE sin 行表 [L, half]
    pub sin: TensorOps,
    /// m-RoPE host 副本(chunk 切片用;元素 = f32)
    pub cos_host: Vec<f32>,
    pub sin_host: Vec<f32>,
    /// 每行 cos/sin 宽度(head_dim/2)
    pub half: usize,
    /// cos/sin 的打包 dtype(f16 = 塔/prefill 档)
    pub dtype: Dtype,
    /// 序列长
    pub tokens: usize,
    /// decode 增量位(HF `mrope_position_deltas`)
    pub delta: i64,
}

impl VlmInputs {
    /// **chunk 的两张行号表字节**（引擎 prefill 每块用）。
    ///
    /// 返回 `(idx_bytes, pos_bytes, has_image)`：
    /// * `idx` = 本 chunk 的塔行号表（`≥0` 取塔输出行；负 = 文本位保留 embed），
    ///   `map` = 紧凑化映射（`merged_row_map`；`-1` = 该图已被前缀覆盖）；
    /// * `pos` = **绝对** token 行号 `[lo, lo+n)`（rope 核按 `pos[t']` 索引整轮表）；
    /// * `has_image` = 本块含 ≥1 个视觉占位（否则调用方跳过 `image_scatter`）。
    ///
    /// 为什么返回**字节**而不是 `TensorOps`（2026-12-17）：这两张表是本 chunk 的
    /// 域内小表，走 arena 段（`write_seg`）—— 表身份 `(arena, seg)` 由调用方在
    /// **建叶时**定死，模型层只负责“填什么”，不参与偏移/分配。
    ///
    /// 表契约仍是**整轮 m-RoPE 表 + 绝对行号**（2026-12-07 统一）：`cos/sin` 是
    /// 整轮 `[L, half]`（见 [`VlmInputs::cos`]），`pos[t'] = base + t'`。不再按
    /// chunk 切表：Qwen4 的 indexer 压缩键用 **group 首 token 的绝对行号**
    /// （`work_pos`）做 RoPE，跨 chunk 边界的 group 首 token 落在上一块 ⇒ 局部表
    /// 里没有那一行。
    pub fn chunk_table_bytes(
        &self,
        base: usize,
        t: usize,
        map: Option<&[i32]>,
    ) -> (Vec<u8>, Vec<u8>, bool) {
        let lo = base.min(self.tokens);
        let hi = base.saturating_add(t).min(self.tokens);
        let n = hi.saturating_sub(lo);
        let idx = &self.idx_host[lo..hi];
        let has_image = idx.iter().any(|&x| x >= 0.0);
        let mut idx_bytes = Vec::with_capacity(n * 4);
        for &x in idx {
            let y = match map {
                Some(m) if x >= 0.0 => m
                    .get(x as usize)
                    .copied()
                    .map(|v| v as f32)
                    .unwrap_or(-1.0),
                Some(_) => -1.0,
                None => x,
            };
            idx_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let pos_bytes: Vec<u8> = (0..n)
            .flat_map(|i| ((lo + i) as f32).to_le_bytes())
            .collect();
        (idx_bytes, pos_bytes, has_image)
    }
}

/// 视觉装配 = 视觉塔 + 装配超参(+ **Qwen3.5 整装档**的文本主干句柄)。
///
/// 两种档位共用同一容器（接口唯一）：
/// - **整装档**（`new`/`load`/`from_model`）：塔 + 文本主干 `Arc<Model>`；
/// - **塔档**（`from_tower`；Qwen4）：只持有塔与位置/占位事实，文本主干
///   （`Qwen4Model`）由引擎装载器独立持有 —— 引擎只消费
///   `cfg()/hidden()/tower_inputs/tower_forward/inputs_with_positions`。
pub struct Vlm {
    tower: VisionTower,
    /// 文本主干（整装档 Some；塔档 None）
    model: Option<Arc<Model>>,
    /// 塔输出宽（= 文本 hidden；装配互证的唯一真值）
    hidden: usize,
    cfg: VlmCfg,
}

impl Vlm {
    /// 装配(`spec` 从 `cfg.text_spec` 取 —— 单一真源)。
    ///
    /// 装配期互证:塔输出宽 = 文本 hidden(`VlmCfg::from_json` 已查,这里
    /// 再按实际 spec 查一遍 —— 两处入口不互相假定)。
    pub fn new<'a>(
        cfg: VlmCfg,
        plan: impl Into<PlanSource<'a>>,
        head_plan: impl Into<PlanSource<'a>>,
    ) -> Result<Vlm, ModelError> {
        Self::new_tp(cfg, crate::plan::tp::TpPlan::single(), plan, head_plan)
    }

    /// **TP 塔装配**（引擎装载器用：视觉塔的 qkv/proj/MLP/merger 按
    /// `tp` 切分；文本主干仍由调用方传入的已装模型负责）。
    ///
    /// `tp = single` 与 [`Self::new`] 逐字等价；非单卡时塔按分片形状构造，
    /// 装载器必须用同一个 `(slice_id, shard)` 调 `load_from_dir`。
    pub fn new_tp<'a>(
        cfg: VlmCfg,
        tp: crate::plan::tp::TpPlan,
        plan: impl Into<PlanSource<'a>>,
        head_plan: impl Into<PlanSource<'a>>,
    ) -> Result<Vlm, ModelError> {
        let spec = cfg.text_spec.as_ref().ok_or_else(|| {
            ModelError::Msg(
                "Vlm::new_tp: 本档无 text_spec（Qwen4 装配档请用 Vlm::from_tower + 引擎装载器）"
                    .into(),
            )
        })?;
        if cfg.vision.out_hidden != spec.hidden {
            return Err(ModelError::Msg(format!(
                "Vlm::new: 塔 out_hidden {} ≠ 文本 hidden {}(装配不成立)",
                cfg.vision.out_hidden, spec.hidden
            )));
        }
        let hidden = spec.hidden;
        Ok(Vlm {
            tower: VisionTower::new_tp(cfg.vision, tp)?,
            model: Some(Arc::new(Model::new(
                spec,
                Qwen35Convention::new(&cfg.text_prefix),
                plan,
                head_plan,
            )?)),
            hidden,
            cfg,
        })
    }

    /// **塔档装配**（2026-12-07；Qwen4）：文本主干由引擎独立持有，
    /// 本对象只承载塔 + 装配超参（`cfg` 自带 hidden/占位 token/m-RoPE）。
    ///
    /// 装配互证：`cfg.vision.out_hidden == cfg.hidden`（`from_qwen4` 已查，
    /// 这里再按实际塔查一遍 —— 两个入口不互相假定）。
    pub fn from_tower(tower: VisionTower, cfg: VlmCfg) -> Result<Vlm, ModelError> {
        if cfg.vision.out_hidden != cfg.hidden {
            return Err(ModelError::Msg(format!(
                "Vlm::from_tower: 塔 out_hidden {} ≠ 文本 hidden {}(装配不成立)",
                cfg.vision.out_hidden, cfg.hidden
            )));
        }
        let hidden = cfg.hidden;
        Ok(Vlm {
            tower,
            model: None,
            hidden,
            cfg,
        })
    }

    /// **用引擎已装好的文本模型装配**(2026-10-20 视觉接线第一刀)。
    ///
    /// 引擎的文本模型已经过 `ModelLoader`(分片/量化/头计划)⇒ 塔只补视觉段,
    /// 文本主干**不再重装**;`model_arc` 与引擎的 `RankDev.model` 同一份。
    /// 装配互证沿用 [`Self::new`] 的同一条(塔 out_hidden = 文本 hidden)。
    pub fn from_model(
        model: Arc<Model>,
        tower: VisionTower,
        cfg: VlmCfg,
    ) -> Result<Vlm, ModelError> {
        if cfg.vision.out_hidden != model.hidden() {
            return Err(ModelError::Msg(format!(
                "Vlm::from_model: 塔 out_hidden {} ≠ 文本 hidden {}(装配不成立)",
                cfg.vision.out_hidden,
                model.hidden()
            )));
        }
        let hidden = model.hidden();
        Ok(Vlm {
            tower,
            model: Some(model),
            hidden,
            cfg,
        })
    }

    /// 引擎共享的文本主干(同一份 `Arc`;调用方不得重新 `Arc::new`)
    pub fn model_arc(&self) -> Result<Arc<Model>, ModelError> {
        self.model.clone().ok_or_else(|| {
            ModelError::Msg("Vlm::model_arc: 本档无文本主干（塔档；主干由引擎持有）".into())
        })
    }

    /// 文本主干只读视图（塔档 = 响亮拒）
    pub fn model(&self) -> Result<&Model, ModelError> {
        self.model.as_deref().ok_or_else(|| {
            ModelError::Msg("Vlm::model: 本档无文本主干（塔档；主干由引擎持有）".into())
        })
    }

    /// 视觉塔只读视图（引擎判 TP world / 诊断用）。
    pub fn tower(&self) -> &VisionTower {
        &self.tower
    }

    /// **从模型目录整装**(两段键同源:文本 `model.language_model.*` 经
    /// [`Qwen35Convention`](GDN `linear_attn.` / FA `self_attn.` / `mlp.`
    /// 三处子前缀 + A_log/dt_bias 裸键),塔 `model.visual.*` 自带前缀;一份
    /// [`SafeTensorsSource`] 供给两边)。
    ///
    /// `dtype` = 计算 dtype(权重 bf16 检查点 → f16 字节直转,不经 f32 中转)。
    pub async fn load<D: crate::contract::DeviceClient + 'static>(
        dir: &std::path::Path,
        face: &mut D,
        dtype: Dtype,
    ) -> Result<Vlm, ModelError> {
        Self::load_ctx(
            dir,
            face,
            LoaderCtx {
                dtype,
                shard: 1,
                slice_id: 0,
                device_repack: false,
                verify: false,
                debug_tap: false,
                staging_mb: 128,
                dump: false,
                mtp: false,
                stage: None,
            },
        )
        .await
    }

    /// 同上,装载 ctx 外给(分相探针 / 校验 / 分片调试面)
    pub async fn load_ctx<D: crate::contract::DeviceClient + 'static>(
        dir: &std::path::Path,
        face: &mut D,
        ctx: LoaderCtx,
    ) -> Result<Vlm, ModelError> {
        let raw = owl_shared::file_loader::read(dir.join("config.json")).map_err(|e| {
            ModelError::Msg(format!(
                "Vlm::load: config.json 读入 {}: {e}",
                dir.display()
            ))
        })?;
        let cfg = VlmCfg::from_json(&raw)?;
        let tp = crate::plan::tp::TpPlan::new(ctx.slice_id, ctx.shard).map_err(ModelError::Msg)?;
        let vlm = Vlm::new_tp(cfg, tp, QuantPlan::F16, QuantPlan::F16)?;
        // 装载走通用入口(起点探测 → 开源 → 求值);ctx → LoadOpts 单一映射
        let opts = crate::formats::load::LoadOpts {
            dtype: ctx.dtype,
            shard: ctx.shard,
            slice_id: ctx.slice_id,
            head_split: false,
            device_repack: Some(ctx.device_repack),
            verify: ctx.verify,
            debug_tap: ctx.debug_tap,
            staging_mb: 128,
            dump: false,
            gguf_dequant: false,
        };
        crate::formats::load::load_from_dir(dir, face, &vlm, opts).await?;
        Ok(vlm)
    }

    pub fn cfg(&self) -> &VlmCfg {
        &self.cfg
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// 文本词表宽（塔档 = 响亮拒：词表归主干的 tokenizer/spec）
    pub fn vocab_size(&self) -> Result<usize, ModelError> {
        self.model
            .as_ref()
            .map(|m| m.vocab_size())
            .ok_or_else(|| ModelError::Msg("Vlm::vocab_size: 本档无文本主干（塔档）".into()))
    }

    /// 塔的 host 表（按网格；图捕获档要自己拿 `leaf_bytes`/`inputs_from_ops`）。
    pub fn tower_tables(
        &self,
        grids: &[GridThw],
    ) -> Result<crate::layers::vision::VisionTables, ModelError> {
        crate::layers::vision::VisionTables::build(grids, self.cfg.vision)
    }

    /// 塔叶(前向输入;`px` = [rows, patch_flat] host f32)。塔的 interp /
    /// axial rope / cu 三张 host 表由 [`VisionTables::build`] 按网格现算。
    pub fn tower_inputs(
        &self,
        grids: &[GridThw],
        px: &[f32],
        dtype: Dtype,
    ) -> Result<VisionInputs, ModelError> {
        VisionTables::build(grids, self.cfg.vision)?.inputs(px, dtype)
    }

    /// 塔前向(出 merged [N, D];只在 prefill 首步用)
    pub fn tower_forward(&self, tb: &VisionInputs) -> TensorOps {
        self.tower.forward(tb).merged
    }

    /// 备好一步请求(host 表 + 塔输出);调用方再用
    /// [`VlmRequest::bind`] 把它绑到 prefill ctx 上。
    pub fn prepare(
        &self,
        ids: &[u32],
        grids: &[GridThw],
        video_grids: &[GridThw],
        px: &[f32],
    ) -> Result<VlmRequest, ModelError> {
        let ins = self.inputs(ids, grids, video_grids, Dtype::F16)?;
        self.prepare_from_inputs(ins, grids, video_grids, px)
    }

    /// **显式位置的备料**(leave-gap;2026-10-25):塔表照旧,文本位置表由
    /// `positions` 直接生成。
    pub fn prepare_with_positions(
        &self,
        ids: &[u32],
        grids: &[GridThw],
        video_grids: &[GridThw],
        px: &[f32],
        positions: &[[i32; 3]],
    ) -> Result<VlmRequest, ModelError> {
        let ins = self.inputs_with_positions(ids, grids, video_grids, Dtype::F16, positions)?;
        self.prepare_from_inputs(ins, grids, video_grids, px)
    }

    fn prepare_from_inputs(
        &self,
        ins: VlmInputs,
        grids: &[GridThw],
        video_grids: &[GridThw],
        px: &[f32],
    ) -> Result<VlmRequest, ModelError> {
        // 纯文本请求(无网格):不进塔(塔表构造器拒空网格),注入面自然为空
        let merged = if grids.is_empty() && video_grids.is_empty() {
            None
        } else {
            let tb = self.tower_inputs(grids, px, Dtype::F16)?;
            let m = self.tower_forward(&tb);
            if m.shape.last().copied() != Some(self.hidden()) {
                return Err(ModelError::Msg(format!(
                    "Vlm::prepare: 塔输出宽 {:?} ≠ 文本 hidden {}",
                    m.shape,
                    self.hidden()
                )));
            }
            Some(m)
        };
        Ok(VlmRequest { ins, merged })
    }

    /// prefill 一步(根 = logits [L, vocab])。
    ///
    /// **响亮拒**:ctx 缺任一面注入 ⇒ 拒发(而不是静默走纯文本)。
    pub fn prefill_logits(
        &self,
        ids: &TensorOps,
        ctx: &ForwardCtx<'_>,
    ) -> Result<TensorOps, ModelError> {
        if ctx.vlm_rope.is_none() {
            return Err(ModelError::Msg(
                "Vlm::prefill_logits: ctx 缺 VLM 注入(需 VlmRequest::bind;宁拒不错)".into(),
            ));
        }
        match &self.model {
            Some(m) => Ok(m.forward(ids, ctx)),
            None => Err(ModelError::Msg(
                "Vlm::prefill_logits: 本档无文本主干（塔档；用引擎的 model 前向）".into(),
            )),
        }
    }

    /// 文本一步(logits [L, vocab];decode 步同用 —— 注入面 None ✓)
    ///
    /// 塔档（Qwen4）没有主干 ⇒ 返回**毒化张量**（求值期响亮失败，
    /// 不静默产出假 logits）。
    pub fn text_logits(&self, ids: &TensorOps, ctx: &ForwardCtx<'_>) -> TensorOps {
        match &self.model {
            Some(m) => m.forward(ids, ctx),
            None => TensorOps::poisoned(
                Dtype::F16,
                vec![ctx.tokens, self.cfg.hidden],
                "Vlm::text_logits: 本档无文本主干（塔档；主干由引擎持有）",
            ),
        }
    }

    /// 一步的 host 表(位置号 + 行号 + m-RoPE 表)。
    ///
    /// **响亮拒绝**:占位 token 数与网格展开不符 / 网格与 token 类型不符 /
    /// 位置表宽 ≠ 塔 out_hidden —— 三处都是 HF 静默错位点。
    pub fn inputs(
        &self,
        ids: &[u32],
        grids: &[GridThw],
        video_grids: &[GridThw],
        dtype: Dtype,
    ) -> Result<VlmInputs, ModelError> {
        let ttypes = token_types(ids, self.cfg.image_token, self.cfg.video_token);
        let frames = split_video_frames(video_grids);
        let index = self.cfg.mrope.rope_index(ids, &ttypes, grids, &frames)?;
        self.inputs_from_positions(ids, grids, video_grids, dtype, index.pos, index.delta)
    }

    /// **显式位置输入**(leave-gap;2026-10-25):cos/sin 直接由调用方给的
    /// 逐 token 绝对位置生成,不再从 0 重算。行号/塔输出校验与 [`Self::inputs`]
    /// 同一条(单一产地)。
    pub fn inputs_with_positions(
        &self,
        ids: &[u32],
        grids: &[GridThw],
        video_grids: &[GridThw],
        dtype: Dtype,
        positions: &[[i32; 3]],
    ) -> Result<VlmInputs, ModelError> {
        if positions.len() != ids.len() {
            return Err(ModelError::Msg(format!(
                "Vlm::inputs_with_positions: 位置 {} ≠ token {}",
                positions.len(),
                ids.len()
            )));
        }
        let pos: Vec<[i64; 3]> = positions
            .iter()
            .map(|p| [p[0] as i64, p[1] as i64, p[2] as i64])
            .collect();
        let max_pos = pos
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap_or(0);
        let delta = max_pos + 1 - ids.len() as i64;
        self.inputs_from_positions(ids, grids, video_grids, dtype, pos, delta)
    }

    /// 位置表 → `VlmInputs`(两条入口的唯一实现)。
    fn inputs_from_positions(
        &self,
        ids: &[u32],
        grids: &[GridThw],
        video_grids: &[GridThw],
        dtype: Dtype,
        positions: Vec<[i64; 3]>,
        delta: i64,
    ) -> Result<VlmInputs, ModelError> {
        let l = ids.len();
        let ttypes = token_types(ids, self.cfg.image_token, self.cfg.video_token);
        let frames = split_video_frames(video_grids);
        if positions.len() != l {
            return Err(ModelError::Msg(format!(
                "Vlm::inputs_from_positions: 位置 {} ≠ token {l}",
                positions.len()
            )));
        }
        // 行号表:第 k 个视觉 token → 塔输出第 k 行(HF `masked_scatter` 同序)
        let mut idx = vec![-1.0f32; l];
        let mut n_vis = 0usize;
        for (t, &ty) in ttypes.iter().enumerate() {
            if ty != crate::layers::mrope::TYPE_TEXT {
                idx[t] = n_vis as f32;
                n_vis += 1;
            }
        }
        let n_merged: usize = grids
            .iter()
            .map(|&(t, h, w)| t * (h / self.cfg.vision.merge) * (w / self.cfg.vision.merge))
            .sum::<usize>()
            + frames
                .iter()
                .map(|&(t, h, w)| t * (h / self.cfg.vision.merge) * (w / self.cfg.vision.merge))
                .sum::<usize>();
        if n_vis != n_merged {
            return Err(ModelError::Msg(format!(
                "Vlm::inputs: 视觉占位 token {n_vis} ≠ 塔输出行数 {n_merged}(网格/占位不符)"
            )));
        }
        // **表尾留 2 行**（2026-12-15 越界案定谳）：prefill 末 chunk 之后，
        // `last_hidden_with_mtp_h` 还会用**位置值**（不是 token 行号）来索引这张
        // m-rope 表 —— 那 2 行是 prompt 末尾 + "下一个 token" 配对行，位置值 =
        // `max_pos + 1/2`。表按 `tokens` 行建时，第 `max_pos+1` 行就落在表外
        // （实测：226 tok 的图像 turn ⇒ 224 行 chunk 正常、**2 行尾巴**读越界 1~2 行，
        // compute-sanitizer 抓在 `owl_rope_half_partial_f16`；视频 784 tok 时
        // 越界幅度更大，直接把上下文毒化）。这里把 cos/sin 表多建 2 行，
        // 行内值 = 最后位置逐维 +1/+2（与续写 token 的自然位置一致）。
        const TABLE_TAIL_ROWS: usize = 2;
        let table_pos = {
            let last = positions.last().copied().unwrap_or([0, 0, 0]);
            let mut v = positions.clone();
            for k in 1..=TABLE_TAIL_ROWS as i64 {
                v.push([last[0] + k, last[1] + k, last[2] + k]);
            }
            v
        };
        let (mcos, msin) = self.cfg.mrope.cos_sin(&table_pos);
        let table_rows = table_pos.len();
        let half = self.cfg.mrope.half();
        let pack = |v: &[f32]| -> Vec<u8> {
            match dtype {
                Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                Dtype::F16 => v
                    .iter()
                    .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                    .collect(),
                other => unreachable!("Vlm::inputs: dtype {other:?}(塔只走 f32/f16)"),
            }
        };
        let pos_host: Vec<f32> = (0..l).map(|t| t as f32).collect();
        Ok(VlmInputs {
            pos: TensorOps::from_host(Dtype::F32, vec![l, 1], &pack_f32(&pos_host)),
            idx: TensorOps::from_host(Dtype::F32, vec![l], &pack_f32(&idx)),
            idx_host: idx,
            cos: TensorOps::from_host(dtype, vec![table_rows, half], &pack(&mcos)),
            sin: TensorOps::from_host(dtype, vec![table_rows, half], &pack(&msin)),
            cos_host: mcos,
            sin_host: msin,
            half,
            dtype,
            tokens: l,
            delta,
        })
    }
}

/// f32 host 值 → 字节(位置/行号表恒 f32 过线)
fn pack_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// 一步请求(host 表 + 塔输出;生命周期 = 调用方本地)
pub struct VlmRequest {
    /// 位置号 / 行号 / m-RoPE 表
    pub ins: VlmInputs,
    /// 塔输出 [N, D](纯文本请求 = None ⇒ 不注入图像面)
    pub merged: Option<TensorOps>,
}

impl VlmRequest {
    /// 把两面注入 + 行号位置表绑到调用方建好的 prefill ctx 上(消费式;无 Clone 需求)。
    ///
    /// pos 由本函数接管(= `ins.pos` = arange 行号)⇒ 无“忘设 pos”这一错法。
    pub fn bind<'a>(&'a self, base: ForwardCtx<'a>) -> ForwardCtx<'a> {
        let ctx = base
            .with_pos(&self.ins.pos)
            .with_vlm_rope(&self.ins.cos, &self.ins.sin);
        match &self.merged {
            Some(m) => ctx.with_vlm_image(m, &self.ins.idx),
            None => ctx,
        }
    }
}

impl Loadable for Vlm {
    /// 两段键各归其位:文本走 [`KeyConvention`](`model.language_model.*`),
    /// 塔自带 `model.visual.*` 前缀(见 `VisionTower::layout`)。
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // 塔档（Qwen4）：文本段不归本对象（引擎装载器自理）⇒ 只声明视觉段。
        match &self.model {
            Some(m) => m.layout(ctx).chain(self.tower.layout(ctx)),
            None => self.tower.layout(ctx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// chunk 两张表:行**绝对**编号（cos/sin 是整轮表）、`has_image` 只在含
    /// 视觉占位的块为真、紧凑映射把已覆盖的图行折成 `-1`。
    #[tokio::test]
    async fn chunk_tables_slice_and_image_flag() {
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let ins = VlmInputs {
            pos: TensorOps::from_host(Dtype::F32, vec![4, 1], &f32b(&[0., 1., 2., 3.])),
            idx: TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[-1., 0., -1., 1.])),
            idx_host: vec![-1., 0., -1., 1.],
            cos: TensorOps::from_host(Dtype::F32, vec![4, 2], &f32b(&[0.; 8])),
            sin: TensorOps::from_host(Dtype::F32, vec![4, 2], &f32b(&[0.; 8])),
            cos_host: vec![0.; 8],
            sin_host: vec![0.; 8],
            half: 2,
            dtype: Dtype::F32,
            tokens: 4,
            delta: 3,
        };
        let (_, pos, has) = ins.chunk_table_bytes(1, 2, None);
        assert!(has, "chunk 1..3 含 idx=0");
        assert_eq!(pos, f32b(&[1.0, 2.0]), "pos = 绝对 token 行号");
        let (idx, _, no) = ins.chunk_table_bytes(0, 1, None);
        assert!(!no, "chunk 0..1 全文本");
        assert_eq!(idx, f32b(&[-1.0]), "idx 原样（无映射）");
        let (_, pos, tail) = ins.chunk_table_bytes(3, 8, None);
        assert!(tail, "越界钳到 tokens");
        assert_eq!(pos, f32b(&[3.0]), "尾块 pos 同样是绝对行号");
        // 紧凑映射：图行 0/1 → 紧凑 7/5；文本位保持 -1
        let (idx, _, _) = ins.chunk_table_bytes(0, 4, Some(&[7, 5]));
        assert_eq!(idx, f32b(&[-1.0, 7.0, -1.0, 5.0]), "按 merged_row_map 折行");
    }

    /// **27B 真实 config.json 的 VLM 超参可解析**(纯 JSON,不装权重/不占卡)。
    /// 视觉接线第一刀的配置门:`vision_config` / `image_token_id` / mrope
    /// 三族缺一,`VlmCfg::from_json` 必须响亮拒。
    #[test]
    fn cfg_27b_vision_parses_from_real_config() {
        let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
            return; // 资源清单缺省 = skip(非失败)
        };
        let raw = owl_shared::file_loader::read(std::path::Path::new(&dir).join("config.json"))
            .expect("27B config.json");
        let cfg = VlmCfg::from_json(&raw).expect("VlmCfg::from_json");
        assert_eq!(cfg.hidden, 5120, "文本 hidden");
        assert_eq!(
            cfg.vision.out_hidden, 5120,
            "塔 out_hidden 必须 = 文本 hidden"
        );
        assert_eq!(cfg.image_token, 248056, "image_token_id");
    }
    use crate::testkit::{f32b, harvest};

    /// 4B 档模型目录(config.json 单源;可 `ckpt:qwen35-4b` 改指)
    fn ckpt_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(
            owl_shared::testkit::resource("ckpt:qwen35-4b").unwrap_or_else(|| {
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen/Qwen3.5-4B").into()
            }),
        )
    }

    fn cfg4b() -> VlmCfg {
        let raw = owl_shared::file_loader::read(ckpt_dir().join("config.json"))
            .expect("config.json 读入(ckpt:qwen35-4b 可指路)");
        VlmCfg::from_json(&raw).expect("VlmCfg::from_json")
    }

    /// config.json → 超参 + 文本 spec(零手工抄数)
    #[test]
    fn cfg_from_real_config() {
        let c = cfg4b();
        assert_eq!(c.hidden, 2560);
        assert_eq!(c.layers, 32);
        assert_eq!(c.image_token, 248056);
        assert_eq!(c.video_token, Some(248057));
        assert_eq!(
            (c.vision.depth, c.vision.hidden, c.vision.out_hidden),
            (24, 1024, 2560)
        );
        assert_eq!(c.mrope.half(), 32, "rotary_dim 64 → half 32");
        let s = c.text_spec.as_ref().expect("整装档 text_spec");
        assert_eq!(s.vocab, 248320);
        assert_eq!(s.hidden, 2560);
        assert_eq!(s.inter, 9216);
        assert_eq!(s.full_heads, (16, 4, 256));
        assert_eq!(s.gdn_heads, (16, 128, 32, 128));
        assert_eq!(s.layer_types.len(), 32);
        assert_eq!(
            s.layer_types.iter().filter(|&&f| f).count(),
            8,
            "8 FA + 24 GDN"
        );
        assert!(s.tied, "4B tie_word_embeddings = true");
    }

    /// host 表:行号 / 位置号 / m-RoPE 表 / delta(手算锚)+ 响亮拒
    #[test]
    fn inputs_hand_computed_and_loud() {
        let c = cfg4b();
        let vlm = match Vlm::new(c, QuantPlan::F16, QuantPlan::F16) {
            Ok(v) => v,
            Err(e) => panic!("装配: {e}"),
        };
        // [文本 3][图像 6][文本 2],网格 (1,4,6) → llm (1,2,3) = 6 行
        let mut ids = vec![10u32, 11, 12];
        ids.extend(vec![248056u32; 6]);
        ids.extend(vec![13u32, 14]);
        let ins = vlm
            .inputs(&ids, &[(1, 4, 6)], &[], Dtype::F16)
            .expect("inputs");
        assert_eq!(ins.tokens, 11);
        let want_idx = [-1.0, -1.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, -1.0, -1.0];
        for (i, (g, w)) in ins.idx_host.iter().zip(&want_idx).enumerate() {
            assert_eq!(g, w, "idx[{i}]");
        }
        assert_eq!(ins.pos.shape, vec![11, 1], "位置表 rank 2(核线契约)");
        assert_eq!(ins.cos.shape, vec![11, 32]);
        assert_eq!(ins.delta, -3, "delta = max+1-L = 7+1-11");
        // 占位 token 数 ≠ 网格展开 ⇒ 响亮拒(HF 在 masked_scatter 静默错位)
        let short = vec![248056u32; 5];
        assert!(
            vlm.inputs(&short, &[(1, 4, 6)], &[], Dtype::F16).is_err(),
            "占位 5 ≠ 6 应拒"
        );
        assert!(
            vlm.inputs(&ids, &[(1, 4, 6), (1, 2, 2)], &[], Dtype::F16)
                .is_err(),
            "多给网格应拒"
        );
    }

    /// **相邻多图**:占位 token → 塔行号连续;m-RoPE 两张图分别推进。
    #[test]
    fn inputs_multiple_adjacent_images() {
        let c = cfg4b();
        let vlm = Vlm::new(c, QuantPlan::F16, QuantPlan::F16).expect("装配");
        let ids = vec![248056u32; 6 + 2];
        let ins = vlm
            .inputs(&ids, &[(1, 4, 6), (1, 2, 4)], &[], Dtype::F16)
            .expect("相邻两图 inputs");
        assert_eq!(ins.idx_host, (0..8).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(ins.delta, -3, "两图最大位置 4 + 1 - 8");
    }

    /// image_scatter:CPU face vs host 手算锚 + 越界响亮拒(第三份独立副本)
    #[tokio::test]
    async fn image_scatter_matches_host_anchor() {
        let (l, n, dim) = (5usize, 2usize, 3usize);
        let h: Vec<f32> = (0..l * dim).map(|i| i as f32).collect();
        let merged: Vec<f32> = (0..n * dim).map(|i| 100.0 + i as f32).collect();
        let idx: Vec<f32> = vec![-1.0, 0.0, -1.0, 1.0, -1.0];

        let mut face = owl_cpu::CpuFace::new();
        let ht = TensorOps::from_host(Dtype::F32, vec![l, dim], &f32b(&h));
        let mt = TensorOps::from_host(Dtype::F32, vec![n, dim], &f32b(&merged));
        let it = TensorOps::from_host(Dtype::F32, vec![l], &f32b(&idx));
        let got = harvest(&mut face, &ht.image_scatter(&mt, &it)).await;

        for t in 0..l {
            let want: Vec<f32> = if idx[t] < 0.0 {
                h[t * dim..(t + 1) * dim].to_vec()
            } else {
                merged[(idx[t] as usize) * dim..(idx[t] as usize + 1) * dim].to_vec()
            };
            assert_eq!(&got[t * dim..(t + 1) * dim], &want[..], "行 {t}");
        }

        // 越界行号:CPU 面响亮拒(不许静默读飞)
        let bad = TensorOps::from_host(Dtype::F32, vec![l], &f32b(&[-1.0, 2.0, -1.0, -1.0, -1.0]));
        let out = ht.image_scatter(&mt, &bad);
        assert!(
            crate::interpreters::eval_ops(out.step(), &mut face)
                .await
                .is_err(),
            "行号 2 ≥ merged 行数 2 ⇒ 应拒"
        );
    }

    // ========================================================================
    // 真权重面(4B;重,双门控 flag:vlm-real=1 + OWL_TEST_DEVICE)
    // ========================================================================

    /// 生产面常驻缓冲(f16 模型 ⇒ paged KV:页 32 + kNHD K 池 + 恒等块表;
    /// GDN 三段 conv + rec 恒 f32,槽数 = 序列槽 8(单序列用槽 0))
    async fn real_bufs(
        gpu: &mut owl_cuda::GpuClient,
        c: &VlmCfg,
        nb: usize,
        slots_n: usize,
    ) -> (
        Vec<crate::module::KvBuffers>,
        Vec<crate::layers::qwen35::gdn::GdnBuffers>,
    ) {
        use crate::layers::qwen35::gdn::GdnBuffers;
        use crate::module::KvBuffers;
        let spec = c.text_spec.as_ref().expect("整装档 text_spec");
        let (hq, hkv, hd) = spec.full_heads;
        let _ = hq;
        let _ = hd;
        let (nk, hk_dim, nv, hv_dim) = spec.gdn_heads;
        let key_dim = nk * hk_dim;
        let value_dim = nv * hv_dim;
        let bt_data: Vec<u8> = (0..nb).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let bt = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![1, nb], &bt_data).step(),
            gpu,
        )
        .await
        .expect("恒等块表");
        let n_full = spec.layer_types.iter().filter(|&&f| f).count();
        let n_gdn = spec.layer_types.len() - n_full;
        let mut kvs = Vec::new();
        for _ in 0..n_full {
            kvs.push(KvBuffers {
                k_cache: zero_f16(
                    gpu,
                    nb * hkv * (hd / 8) * 32 * 8,
                    vec![nb, hkv, hd / 8, 32, 8],
                )
                .await,
                v_cache: zero_f16(gpu, nb * hkv * hd * 32, vec![nb, hkv, hd, 32]).await,
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                block_tables: TensorOps::of_block(bt.id, Dtype::F32, vec![1, nb]),

                int8: None,
            });
        }
        let mut gdns = Vec::new();
        for _ in 0..n_gdn {
            gdns.push(GdnBuffers {
                conv_q: zero_f32(gpu, slots_n * key_dim * 3, vec![slots_n, key_dim, 3]).await,
                conv_k: zero_f32(gpu, slots_n * key_dim * 3, vec![slots_n, key_dim, 3]).await,
                conv_v: zero_f32(gpu, slots_n * value_dim * 3, vec![slots_n, value_dim, 3]).await,
                rec: zero_f32(
                    gpu,
                    slots_n * nv * hk_dim * hv_dim,
                    vec![slots_n, nv, hk_dim, hv_dim],
                )
                .await,
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
            });
        }
        (kvs, gdns)
    }

    async fn zero_f32(gpu: &mut owl_cuda::GpuClient, n: usize, shape: Vec<usize>) -> TensorOps {
        let b = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![n], &vec![0u8; n * 4]).step(),
            gpu,
        )
        .await
        .expect("零块 f32");
        TensorOps::of_block(b.id, Dtype::F32, shape)
    }

    async fn zero_f16(gpu: &mut owl_cuda::GpuClient, n: usize, shape: Vec<usize>) -> TensorOps {
        let b = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F16, vec![n], &vec![0u8; n * 2]).step(),
            gpu,
        )
        .await
        .expect("零块 f16");
        TensorOps::of_block(b.id, Dtype::F16, shape)
    }

    /// v2 decode scratch(生产 decode 臂必需;v1 分页核无 kNHD 变体)
    async fn v2_scratch(
        gpu: &mut owl_cuda::GpuClient,
        hq: usize,
        hd: usize,
        nb: usize,
        page: usize,
    ) -> crate::module::AttnV2Scratch {
        let nparts = (nb * page).div_ceil(512);
        crate::module::AttnV2Scratch {
            exp_sums: zero_f32(gpu, hq * nparts, vec![1, hq * nparts]).await,
            max_logits: zero_f32(gpu, hq * nparts, vec![1, hq * nparts]).await,
            tmp_out: zero_f16(gpu, hq * nparts * hd, vec![hq * nparts * hd]).await,
            nparts,
            seqs: 1,
        }
    }

    /// 4B 真权重:**整装 + 文本 prefill 冒烟**(生产 f16 面;验两段键装载 /
    /// 缓冲账 / 单树前向)。门控:`flag:vlm-real=1` + `OWL_TEST_DEVICE`。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_real_weights_text_prefill_smoke() {
        use crate::layers::rope::Rope;
        if !owl_shared::testkit::resource_flag("flag:vlm-real") {
            owl_shared::testkit::report::skip("flag:vlm-real=1 未开(4B 整装 ~9.3G)");
            return;
        }
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let dir = ckpt_dir();
        let t0 = std::time::Instant::now();
        let mut gpu = crate::testkit::gpu_client().await;
        let dbg = owl_shared::testkit::resource_flag("flag:vlm-load-debug");
        if dbg {
            // 分相账本需要 store 上线(测试进程默认未装)
            let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
        }
        let vlm = Vlm::load_ctx(
            &dir,
            &mut gpu,
            crate::module::LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                shard: 1,
                slice_id: 0,
                device_repack: false,
                verify: false,
                debug_tap: dbg,
                staging_mb: 128,
                dump: false,
                stage: None,
            },
        )
        .await
        .expect("Vlm::load(4B)");
        eprintln!("[vlm] 4B 整装 {:.1}s", t0.elapsed().as_secs_f64());
        if dbg {
            let reps = owl_shared::metrics::collect_metrics(
                &owl_shared::metrics::MetricsFilter::new().limit(4096),
            );
            for r in reps.iter().filter(|r| {
                r.tag.starts_with("srv.")
                    || r.tag.starts_with("load.")
                    || r.tag.starts_with("loadv.")
            }) {
                eprintln!(
                    "[metrics] {:<28} n={:<8} total={:?}",
                    r.tag, r.count, r.total
                );
            }
        }

        let c = vlm.cfg();
        let spec = c.text_spec.as_ref().expect("整装档 text_spec");
        let (hq, _hkv, hd) = spec.full_heads;
        let rp = Rope::new(262_144, hd, 64, 10_000_000.0).expect("rope");
        crate::interpreters::eval_load(
            &rp,
            &mut gpu,
            &rp.tables(),
            &crate::module::LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                shard: 1,
                slice_id: 0,
                device_repack: false,
                verify: false,
                debug_tap: false,
                staging_mb: 128,
                dump: false,
                stage: None,
            },
        )
        .await
        .expect("rope 表(f16)");

        // 文本 prompt(12 token;prefill 单块)
        let prompt: Vec<u32> = (0..12).map(|i| 1000 + i * 137).collect();
        let l = prompt.len();
        let nb = l.div_ceil(32);
        let (kvs, gdns) = real_bufs(&mut gpu, c, nb, 8).await;
        let ids = TensorOps::from_host(
            Dtype::F32,
            vec![l],
            &f32b(&prompt.iter().map(|&x| x as f32).collect::<Vec<f32>>()),
        );
        // VLM host 表(纯文本:无网格 ⇒ 行号全 -1;m-RoPE 退化为 1D)
        let req = vlm
            .prepare(&prompt, &[], &[], &[])
            .expect("prepare(纯文本)");
        assert!(req.merged.is_none(), "纯文本不进塔");
        assert!(req.ins.idx_host.iter().all(|&x| x < 0.0), "纯文本无注入行");
        let slots = TensorOps::from_host(
            Dtype::F32,
            vec![l],
            &f32b(&(0..l).map(|t| t as f32).collect::<Vec<f32>>()),
        );
        let lens = TensorOps::from_host(
            Dtype::F32,
            vec![l],
            &f32b(&(0..l).map(|t| (t + 1) as f32).collect::<Vec<f32>>()),
        );
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let base = ForwardCtx::model_prefill(
            l,
            &req.ins.pos,
            &kvs,
            &rp,
            &gdns,
            &slots,
            &lens,
            &gdn_slot,
            None,
            0,
            None,
        );
        let ctx = req.bind(base);
        let logits = vlm.prefill_logits(&ids, &ctx).expect("prefill(须带注入面)");
        let row = crate::testkit::harvest_f16(&mut gpu, &logits).await;
        let last = &row[(l - 1) * spec.vocab..l * spec.vocab];
        let (arg, maxv) = last
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                if *v > a.1 {
                    (i, *v)
                } else {
                    a
                }
            });
        assert!(
            last.iter().all(|v| v.is_finite()),
            "logits 必须有限(不许毒值/NaN)"
        );
        eprintln!("[vlm] 文本 prefill 冒烟:argmax = {arg}, max logit = {maxv:.3}");
        assert!(arg < spec.vocab, "argmax 落词表内");

        // decode 两步(生产面:v2 scratch + qkv 融合插池)
        let scratch = v2_scratch(&mut gpu, hq, hd, nb.max(2), 32).await;
        let mut next = arg as u32;
        let mut gen = Vec::new();
        for step in 0..2usize {
            gen.push(next);
            let t = l + step;
            let ids1 = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[next as f32]));
            let pos1 = TensorOps::from_host(
                Dtype::F32,
                vec![1],
                &f32b(&[(t as i64 + req.ins.delta) as f32]),
            );
            let kvs_step: Vec<crate::module::KvBuffers> = kvs
                .iter()
                .map(|kv| crate::module::KvBuffers {
                    k_cache: kv.k_cache.clone(),
                    v_cache: kv.v_cache.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[(t + 1) as f32])),
                    block_tables: kv.block_tables.clone(),

                    int8: None,
                })
                .collect();
            let gdns_step: Vec<crate::layers::qwen35::gdn::GdnBuffers> = gdns
                .iter()
                .map(|g| crate::layers::qwen35::gdn::GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(1, &pos1, &kvs_step, &rp, &gdns_step);
            ctx.attn_v2 = Some(scratch.clone());
            ctx.env.attn.qkv_fuse = true;
            let logits = vlm.text_logits(&ids1, &ctx);
            let row = crate::testkit::harvest_f16(&mut gpu, &logits).await;
            assert!(row.iter().all(|v| v.is_finite()), "decode logits 必须有限");
            next = row
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                    if *v > a.1 {
                        (i, *v)
                    } else {
                        a
                    }
                })
                .0 as u32;
        }
        eprintln!("[vlm] decode 两步 id = {gen:?} → {next}");
        gpu.close().await.expect("关机");
    }

    /// **M4-d:owl 端到端识图**(塔 + 文本全链)vs HF 金标
    /// (`tools/vlm_e2e_golden.py` 产出)。
    ///
    /// 三层证据:① m-RoPE 位置号 vs **真模型** `get_rope_index`(整数逐元素;
    /// 闭合「shim vs 真身」缺口)② prefill 末位 logits 的 top-1 / top-10 交叠
    /// ③ 贪心 N 步**逐 token** 与 HF 一致 + 打印 owl 自己出的答案文本。
    ///
    /// 门控:`flag:vlm-real=1` + `OWL_TEST_DEVICE`(4B 整装 ~9G,占一卡)。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_real_image_e2e_matches_hf() {
        use crate::layers::rope::Rope;
        use crate::testkit::{gpu_client, gpu_enabled, skip_note, st_read};
        if !owl_shared::testkit::resource_flag("flag:vlm-real") {
            owl_shared::testkit::report::skip("flag:vlm-real=1 未开(4B 整装 ~9G)");
            return;
        }
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let golden = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/vlm_e2e.safetensors");
        if !golden.exists() {
            owl_shared::testkit::report::skip(format_args!(
                "{} 不在(先跑 tools/vlm_e2e_golden.py)",
                golden.display()
            ));
            return;
        }
        let dir = ckpt_dir();
        let mut gpu = gpu_client().await;
        let t0 = std::time::Instant::now();
        let vlm = Vlm::load(&dir, &mut gpu, Dtype::F16)
            .await
            .expect("Vlm::load(4B)");
        eprintln!("[e2e] 4B 整装 {:.1}s", t0.elapsed().as_secs_f64());
        let c = vlm.cfg();
        let spec = c.text_spec.as_ref().expect("整装档 text_spec");
        let vocab = spec.vocab;
        let (hq, _hkv, hd) = spec.full_heads;
        let rp = Rope::new(262_144, hd, 64, 10_000_000.0).expect("rope");
        crate::interpreters::eval_load(
            &rp,
            &mut gpu,
            &rp.tables(),
            &crate::module::LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                shard: 1,
                slice_id: 0,
                device_repack: false,
                verify: false,
                debug_tap: false,
                staging_mb: 128,
                dump: false,
                stage: None,
            },
        )
        .await
        .expect("rope 表(f16)");
        let tok = crate::formats::qwen35::load_tokenizer(&dir, &spec.tokenizer).expect("tokenizer");

        let json =
            std::fs::read_to_string(golden.with_extension("json")).expect("金标 sidecar json");
        let meta: serde_json::Value = serde_json::from_str(&json).expect("sidecar 解析");
        let tags: Vec<String> = meta["images"]
            .as_object()
            .expect("images 段")
            .keys()
            .cloned()
            .collect();
        assert!(!tags.is_empty(), "金标无图");

        for tag in tags {
            let ids_h = st_read(&golden, &format!("in.{tag}.ids"));
            let px = st_read(&golden, &format!("in.{tag}.pixel_values"));
            let grid_h = st_read(&golden, &format!("in.{tag}.grid_thw"));
            let want_pos = st_read(&golden, &format!("hf.{tag}.pos_ids"));
            let want_gen = st_read(&golden, &format!("hf.{tag}.gen_ids"));
            let want_top = st_read(&golden, &format!("hf.{tag}.top_idx"));
            let ids: Vec<u32> = ids_h.iter().map(|&x| x as u32).collect();
            let l = ids.len();
            let grids = vec![(grid_h[0] as usize, grid_h[1] as usize, grid_h[2] as usize)];

            // ① m-RoPE 位置号 vs HF 真模型(整数逐元素)
            let tt = crate::layers::mrope::token_types(&ids, c.image_token, c.video_token);
            let index = c
                .mrope
                .rope_index(&ids, &tt, &grids, &[])
                .expect("rope_index");
            assert_eq!(index.pos.len(), l, "[{tag}] 位置号长");
            let mut pos_ok = 0usize;
            for t in 0..l {
                for g in 0..3 {
                    assert_eq!(
                        index.pos[t][g] as f32,
                        want_pos[g * l + t],
                        "[{tag}] pos[{t}][{g}] vs HF 真模型"
                    );
                    pos_ok += 1;
                }
            }
            eprintln!(
                "[e2e/{tag}] ① 位置号 {pos_ok} 个整数逐元素 == HF 真模型 ✓(delta={})",
                index.delta
            );

            // ② prefill(塔 + 文本)
            let req = vlm.prepare(&ids, &grids, &[], &px).expect("prepare(真图)");
            assert!(req.merged.is_some(), "[{tag}] 有图 ⇒ 必须出塔");
            let nb = (l + want_gen.len()).div_ceil(32);
            let (kvs, gdns) = real_bufs(&mut gpu, c, nb, 8).await;
            let ids_t = TensorOps::from_host(
                Dtype::F32,
                vec![l],
                &f32b(&ids.iter().map(|&x| x as f32).collect::<Vec<f32>>()),
            );
            let slots = TensorOps::from_host(
                Dtype::F32,
                vec![l],
                &f32b(&(0..l).map(|t| t as f32).collect::<Vec<f32>>()),
            );
            let lens = TensorOps::from_host(
                Dtype::F32,
                vec![l],
                &f32b(&(0..l).map(|t| (t + 1) as f32).collect::<Vec<f32>>()),
            );
            let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
            let base = ForwardCtx::model_prefill(
                l,
                &req.ins.pos,
                &kvs,
                &rp,
                &gdns,
                &slots,
                &lens,
                &gdn_slot,
                None,
                0,
                None,
            );
            let ctx = req.bind(base);
            let logits = vlm.prefill_logits(&ids_t, &ctx).expect("prefill");
            let row_all = crate::testkit::harvest_f16(&mut gpu, &logits).await;
            let last = &row_all[(l - 1) * vocab..l * vocab];
            assert!(last.iter().all(|v| v.is_finite()), "[{tag}] logits 有限");
            let (arg, _) =
                last.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                        if *v > a.1 {
                            (i, *v)
                        } else {
                            a
                        }
                    });
            let want_first = want_gen[0] as usize;
            // top-10 交叠(数值面:不苛求逐位,但集合要重合)
            let mut mine: Vec<(usize, f32)> =
                last.iter().enumerate().map(|(i, &v)| (i, v)).collect();
            mine.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let hit = mine[..10]
                .iter()
                .filter(|(i, _)| want_top.iter().any(|&w| w as usize == *i))
                .count();
            eprintln!(
                "[e2e/{tag}] ② prefill 末位 top-1 = {arg}(HF {want_first});top-10 交叠 {hit}/10"
            );
            assert_eq!(arg, want_first, "[{tag}] 首 token argmax 必须 == HF");

            // ③ 贪心解码(生产 decode 面)
            let scratch = v2_scratch(&mut gpu, hq, hd, nb.max(2), 32).await;
            let mut gen: Vec<u32> = vec![arg as u32];
            for step in 1..want_gen.len() {
                let t = l + step - 1;
                let prev = gen[step - 1];
                let ids1 = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[prev as f32]));
                let pos1 = TensorOps::from_host(
                    Dtype::F32,
                    vec![1],
                    &f32b(&[(t as i64 + index.delta) as f32]),
                );
                let kvs_step: Vec<crate::module::KvBuffers> = kvs
                    .iter()
                    .map(|kv| crate::module::KvBuffers {
                        k_cache: kv.k_cache.clone(),
                        v_cache: kv.v_cache.clone(),
                        slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32])),
                        kv_lens: TensorOps::from_host(
                            Dtype::F32,
                            vec![1],
                            &f32b(&[(t + 1) as f32]),
                        ),
                        block_tables: kv.block_tables.clone(),

                        int8: None,
                    })
                    .collect();
                let gdns_step: Vec<crate::layers::qwen35::gdn::GdnBuffers> = gdns
                    .iter()
                    .map(|g| crate::layers::qwen35::gdn::GdnBuffers {
                        conv_q: g.conv_q.clone(),
                        conv_k: g.conv_k.clone(),
                        conv_v: g.conv_v.clone(),
                        rec: g.rec.clone(),
                        slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                    })
                    .collect();
                let mut dctx = ForwardCtx::model_decode(1, &pos1, &kvs_step, &rp, &gdns_step);
                dctx.attn_v2 = Some(scratch.clone());
                dctx.env.attn.qkv_fuse = true;
                let row =
                    crate::testkit::harvest_f16(&mut gpu, &vlm.text_logits(&ids1, &dctx)).await;
                assert!(
                    row.iter().all(|v| v.is_finite()),
                    "[{tag}] decode logits 有限"
                );
                let next = row
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                        if *v > a.1 {
                            (i, *v)
                        } else {
                            a
                        }
                    })
                    .0 as u32;
                gen.push(next);
            }
            let want_ids: Vec<u32> = want_gen.iter().map(|&x| x as u32).collect();
            let owl_ans = tok.decode(&gen);
            eprintln!("[e2e/{tag}] ③ owl 贪心: {:?}({} tok)", owl_ans, gen.len());
            let same = gen
                .iter()
                .zip(&want_ids)
                .take_while(|(a, b)| a == b)
                .count();
            eprintln!(
                "[e2e/{tag}] ③ 与 HF 逐 token 前缀一致 {same}/{};HF: {:?}",
                want_ids.len(),
                tok.decode(&want_ids)
            );
            assert_eq!(gen, want_ids, "[{tag}] owl 贪心序列必须与 HF 相同");
        }
        gpu.close().await.expect("关机");
    }

    /// **装载分相微基准**(定位瓶颈用;门控 `flag:vlm-bench=1` + `OWL_TEST_DEVICE`)。
    ///
    /// 量三段各自的上限:① bf16→f16 CPU 转换(F16C)② mmap→host memcpy
    /// ③ pinned→device DMA(异步上传 + 尾 sync)。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn bench_load_phases() {
        use crate::contract::DeviceClient as _;
        use crate::formats::safetensors::SafeTensorsSource;
        use crate::module::WeightSource;
        if !owl_shared::testkit::resource_flag("flag:vlm-bench") {
            owl_shared::testkit::report::skip("flag:vlm-bench=1 未开");
            return;
        }
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let dir = ckpt_dir();
        let mut gpu = crate::testkit::gpu_client().await;
        let src = SafeTensorsSource::open_dir(&dir).expect("源");
        // 样本 = 四个大键(≈ 0.4GB;真权重面)
        let keys = [
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
        ];
        // 合约检查:源必须知道首键元素数(2026-10-17 清 unused;原绑定 `n0` 无人读)
        let _ = src.elem_len(keys[0]).expect("源").expect("键");
        let tot_elems: usize = keys
            .iter()
            .map(|k| src.elem_len(k).expect("源").unwrap_or(0))
            .sum();
        let gb = tot_elems as f64 * 2.0 / 1e9;
        eprintln!("[bench] 样本 {gb:.3}GB(四键)");

        // ① CPU 转换 bf16→f16(单键 ×3 轮)
        for k in keys {
            let n = src.elem_len(k).expect("源").expect("键");
            let mut buf = vec![0u8; n * 2];
            let reps = 3;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                src.convert_chunk_into_bytes(k, 0, n, &mut buf, Dtype::F16)
                    .expect("源")
                    .expect("convert");
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[bench] ① convert {n:>9} elem: {:.2} GB/s",
                n as f64 * 2.0 * reps as f64 / 1e9 / dt
            );
        }

        // ② host 读(mmap 在页缓存 → Vec):raw 路径的拷贝下限
        let mut raw_gb = 0f64;
        let mut raw_s = 0f64;
        for k in keys {
            let n = src.elem_len(k).expect("源").expect("键");
            let t0 = std::time::Instant::now();
            let v = src.take_range(k, 0, n).expect("源").expect("取数"); // 含转换;只作"有数据"对照
            std::hint::black_box(&v);
            raw_gb += n as f64 * 2.0 / 1e9;
            raw_s += t0.elapsed().as_secs_f64();
        }
        eprintln!(
            "[bench] ② take_range(含转换)F32 面: {:.2} GB/s",
            raw_gb / raw_s
        );

        // ②' pinned 租约往返(热池):alloc + drop ×200 —— 摘掉 DMA 看纯命令延迟
        {
            let mut leases = Vec::new();
            for _ in 0..4 {
                leases.push(owl_iface::alloc_pinned!(gpu, 64 << 20).await.expect("warm"));
            }
            drop(leases); // 先放 4 个回池(池命中路径)
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                let l = owl_iface::alloc_pinned!(gpu, 64 << 20)
                    .await
                    .expect("pinned");
                drop(l);
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[bench] ②' alloc_pinned 往返(64MB,热池 ×200): {:.3} ms/次",
                dt * 1e3 / 200.0
            );
        }

        // ③ pinned → device DMA:单发大块(1GB)与多路并发(4 面)
        let n_big = 512usize << 20; // 1GB f16 = 512Mi 元素
        let mut big = vec![0u8; n_big * 2];
        for (i, c) in big.chunks_exact_mut(4096).enumerate() {
            c.fill((i & 0xff) as u8);
        }
        let blk = owl_iface::client_alloc!(gpu, Dtype::F16, n_big)
            .await
            .expect("1GB 设备块");
        // 单发 1GB(分块 128MB)+ 尾 sync
        for reps in [1usize, 3] {
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let mut off = 0usize;
                while off < n_big {
                    let len = (64usize << 20).min(n_big - off);
                    let mut lease = owl_iface::alloc_pinned!(gpu, len * 2)
                        .await
                        .expect("pinned");
                    lease.slice_bytes_mut()[..len * 2]
                        .copy_from_slice(&big[off * 2..(off + len) * 2]);
                    gpu.upload_pinned_async(lease, &blk, off * 2, len * 2)
                        .await
                        .expect("upload");
                    off += len;
                }
                gpu.sync().await.expect("sync");
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "[bench] ③ DMA 1GB/64MB 块 ×{reps}: {:.2} GB/s({dt:.2}s)",
                1.0 * reps as f64 / dt
            );
        }
        // 4 面并发(装载工件同款:每面各自 256MB)
        let faces: Vec<_> = gpu.loader_faces(4).expect("并发面");
        let per = 128usize << 20; // 每面 256MB f16 = 128Mi 元素
        let t0 = std::time::Instant::now();
        let mut futs = Vec::new();
        for (fi, mut f) in faces.into_iter().enumerate() {
            let blk = owl_iface::client_alloc!(f, Dtype::F16, per)
                .await
                .expect("分块");
            let src = big[..per * 2].to_vec();
            futs.push(async move {
                let mut off = 0usize;
                while off < per {
                    let len = (16usize << 20).min(per - off);
                    let mut lease = owl_iface::alloc_pinned!(f, len * 2).await.expect("pinned");
                    lease.slice_bytes_mut()[..len * 2]
                        .copy_from_slice(&src[off * 2..(off + len) * 2]);
                    f.upload_pinned_async(lease, &blk, off * 2, len * 2)
                        .await
                        .expect("upload");
                    off += len;
                }
                f.sync().await.expect("sync");
                let _ = fi;
            });
        }
        futures_util::future::join_all(futs).await;
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[bench] ③ DMA 4 面并发(每面 256MB,16MB 块): {:.2} GB/s({dt:.2}s)",
            0.25 * 4.0 / dt
        );
        gpu.close().await.expect("关机");
    }
}
