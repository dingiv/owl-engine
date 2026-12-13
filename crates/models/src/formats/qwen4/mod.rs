//! Qwen4-35B-A3B 检查点声明面（2026-12-04）。
//!
//! 本模块只做**形状事实 + 自洽校验**，不装载权重、不建 TensorOps、不碰模板。
//! 权威来源：
//! - `models/Qwen/Qwen4-35B-A3B-FP8/config.json`（本地完整检查点）；
//! - HF `Qwen4MoeTextConfig` / `Qwen4MoeVisionConfig`；
//! - vLLM `models/qwen4_exp/nvidia/model.py` 与 SGLang cookbook。
//!
//! 与 Qwen3.5 的关键差别（全部在这里显式声明，不做隐式猜测）：
//!
//! ```text
//! 40 层 = 10 × (3 × GDN + 1 × QSA)
//! GDN: 16 QK heads / 32 V heads × 128, conv k=4, output gate = sigmoid
//! QSA: 16 Q heads / 2 KV heads × 256, partial RoPE 64
//!      indexer: 4 Q heads / 1 KV head × 128, 4-token 压缩, budget 2048
//! MoE: 256 routed experts, top-8 + shared, intermediate 512
//! HC: 4 residual streams, lowrank 256
//! PLE: layer 2 (1-based), 16 n-gram heads × 128, FP8 host table
//! MTP: 1 层（本阶段不装载）
//! ```
//!
//! **本阶段边界**：纯文本、无 MTP、无视觉；`vision` 只解析声明，不参与
//! 首版装载。PLE 配置复用 [`crate::ple::config::PleCfg`]（P0–P3 已验收）。

// ── Qwen4 独有的各个面（文件名不再带 `qwen4_` 前缀） ──
/// expert per-expert → 连续 bank 的**权重源包装**（虚拟键）。
pub mod bank;
/// 族策略桩（`HfFamily` 注册表用；`--check` 认 `qwen4_moe`）。
pub mod family;
/// block-FP8 的 CPU 参考解量化。
pub mod fp8;
/// GGUF 容器面（元数据/键约定/块字节；零设备）。
pub mod gguf;
/// GGUF 权重源（键 → 字节）。
pub mod gguf_source;
/// 单卡装载入口（bank + `eval_load`）。
pub mod load;
/// 纯 host 权重清单审计面。
pub mod manifest;
/// CPU 参考块（HC / GDN / QSA 金标）。
pub mod reference;

use serde_json::Value;

use crate::contract::ModelError;
use crate::module::KeyConvention;
use crate::ple::config::PleCfg;

/// 单层 mixer 类型。检查点写 `full_attention`，Qwen4 实际语义是 QSA。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    IndexedAttention,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4GdnCfg {
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
    /// `sigmoid` / `silu`；Qwen4-35B-A3B = sigmoid。
    pub output_gate_type: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4QsaCfg {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    /// 选中 token 预算（2048）。
    pub indexer_budget: usize,
    /// 每压缩块的 token 数（4）。
    pub indexer_compress_ratio: usize,
    /// `budget / compress_ratio`（512）。
    pub indexer_groups: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4MoeCfg {
    /// **全局**专家数（router 行数）。
    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub norm_topk_prob: bool,
    /// **专家窗口（EP；2026-12-17）**：本 rank 的专家 bank 只驻留
    /// `[expert_base, expert_base + local_experts)`。
    ///
    /// 单卡/PP 档 = `(0, num_experts)`（默认）；TP 档由 [`Qwen4Cfg::sharded`]
    /// 按专家号切开（`sharded` 不动 FF 维，见那里的理由）。
    /// **文件事实仍由 `num_experts` 承载**（GGUF 的 `E`、检查点的专家数）。
    pub expert_base: usize,
    pub local_experts: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4TextCfg {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub mrope_section: Vec<usize>,
    pub layer_types: Vec<LayerKind>,
    pub gdn: Qwen4GdnCfg,
    pub qsa: Qwen4QsaCfg,
    pub moe: Qwen4MoeCfg,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    /// 1-based layer ids；空 = 无 PLE。
    pub ple_layer_ids: Vec<usize>,
    pub ple: Option<PleCfg>,
    pub mtp_layers: usize,
    pub eos_token_id: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionCfg {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4QuantCfg {
    /// `fp8`（官方块缩放）| `pack-quantized`（AWQ-INT4 g32；本仓只接 paged）。
    pub method: String,
    /// FP8 的块尺寸；非 FP8 = `[0, 0]`。
    pub weight_block: [usize; 2],
    /// pack-quantized 的组宽 / 位宽 / 对称性（非该格式 = 0/0/false）。
    pub group_size: usize,
    pub num_bits: usize,
    pub symmetric: bool,
    pub modules_to_not_convert: usize,
}

/// **一个流水线段的层区间**（2026-12-13 M1；v1 只 2 段）。
///
/// `count` 是**层数**（不是末层号）：`[first, first+count)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageRange {
    pub first: usize,
    pub count: usize,
}

impl StageRange {
    pub fn new(first: usize, count: usize) -> Result<Self, ModelError> {
        if count == 0 {
            return Err(ModelError::Msg("StageRange: count 必须 > 0".into()));
        }
        Ok(Self { first, count })
    }

    pub fn end(self) -> usize {
        self.first + self.count
    }

    pub fn contains(self, layer: usize) -> bool {
        layer >= self.first && layer < self.end()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Cfg {
    pub text: Qwen4TextCfg,
    pub vision: Option<Qwen4VisionCfg>,
    pub quant: Option<Qwen4QuantCfg>,
    /// `config.json` **顶层**的 `image_token_id`（Qwen4 放在根级，不在
    /// `vision_config` 里）。`--check`/装载的视觉门读它；`[vision] enabled=true`
    /// 的前提。缺键 = `None`（由视觉门响亮拒，不在这里抢先失败：纯文本检查点
    /// 也可能没有该键）。
    pub image_token_id: Option<u32>,
}

impl Qwen4Cfg {
    /// **切出一个流水线段**（2026-12-13 M1；v1 只 2 段）。
    ///
    /// 语义 = **只裁层表，不切任何维度**（与 [`Self::sharded`] 正交）：
    /// - `num_hidden_layers = count`；`layer_types` 取 `[first, first+count)`；
    /// - PLE 层（1-based id）落在本段 ⇒ 改成本段局部 id；不在本段 ⇒
    ///   `ple`/`ple_layer_ids` **一起清空**（`validate()` 的 `ple_layer_ids[0]`
    ///   在空表上会越界；留 `ple=Some` 而空 id = 构造期 panic）。
    ///
    /// 为什么重要：`num_hidden_layers/layer_types` 是**池与 spec 的形状单源**
    /// （`StatePool::alloc` / `compat_spec`）—— 裁了层，本段就只分配自己的
    /// QSA/GDN 状态，不需要另一套旁路。
    pub fn staged(&self, st: StageRange) -> Result<Self, ModelError> {
        if st.count == 0 {
            return Err(ModelError::Msg("Qwen4 staged: count 必须 > 0".into()));
        }
        if st.end() > self.text.num_hidden_layers {
            return Err(ModelError::Msg(format!(
                "Qwen4 staged: 区间 [{}, {}) 越过总层数 {}",
                st.first,
                st.end(),
                self.text.num_hidden_layers
            )));
        }
        let mut out = self.clone();
        let t = &mut out.text;
        t.layer_types = t.layer_types[st.first..st.end()].to_vec();
        t.num_hidden_layers = st.count;
        // **每段必须至少含一层 QSA**（QSA 每 4 层一个 ⇒ 每段 ≥ 4 层）：
        // 否则该段没有注意力/KV/池，却仍要占一张卡 —— 是切点错误，不是可运行档。
        // 不拦会落到 `validate()` 的笼统「至少一层 QSA」，看不出是切点的问题。
        if !t.layer_types.iter().any(|k| *k == LayerKind::IndexedAttention) {
            return Err(ModelError::Msg(format!(
                "Qwen4 staged: 区间 [{}, {}) 不含任何 QSA 层（QSA 每 4 层一个；每段至少 4 层）",
                st.first,
                st.end()
            )));
        }
        // PLE：1-based id ∈ (first, end] ⇒ 局部 id = id - first；否则清空。
        match t.ple_layer_ids.first().copied() {
            Some(id) if id >= st.first + 1 && id <= st.end() => {
                let local = id - st.first;
                t.ple_layer_ids = vec![local];
                if let Some(pc) = t.ple.as_mut() {
                    pc.layer_index = local;
                }
            }
            _ => {
                t.ple_layer_ids.clear();
                t.ple = None;
            }
        }
        out.validate()?;
        Ok(out)
    }

    /// 从 `config.json` 文本解析（严格：缺键 = 结构化拒）。
    pub fn from_json_str(s: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(s)
            .map_err(|e| ModelError::Msg(format!("Qwen4 config: JSON 解析失败: {e}")))?;
        Self::from_value(&v)
    }

    pub fn from_path(path: &std::path::Path) -> Result<Self, ModelError> {
        let s = std::fs::read_to_string(path).map_err(|e| {
            ModelError::Msg(format!("Qwen4 config: 读取 {} 失败: {e}", path.display()))
        })?;
        Self::from_json_str(&s)
    }

    pub fn from_value(v: &Value) -> Result<Self, ModelError> {
        let text = v
            .get("text_config")
            .ok_or_else(|| ModelError::Msg("Qwen4 config: 缺 text_config".into()))?;
        let text_cfg = parse_text(text)?;
        let vision = v.get("vision_config").map(parse_vision).transpose()?;
        let quant = v.get("quantization_config").map(parse_quant).transpose()?;
        let image_token_id = v
            .get("image_token_id")
            .and_then(Value::as_u64)
            .map(|x| x as u32);
        let cfg = Self {
            text: text_cfg,
            vision,
            quant,
            image_token_id,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// **TP 本地几何**（2026-12-04）：只切 head / intermediate，hidden/HC/
    /// indexer 保持全量（indexer 在所有 rank 复制的选择必须一致）。
    ///
    /// 切分约定与 `build_shard_pass` 的规则表一致：
    /// - QSA `num_heads`/`num_kv_heads`；
    /// - GDN `num_key_heads`/`num_value_heads`；
    /// - MoE routed + shared `intermediate`；
    /// - `indexer_*` 不切（小权重，复制；top-k 全 rank 相同）。
    pub fn sharded(&self, slice_id: usize, world: usize) -> Result<Self, ModelError> {
        if world == 0 || slice_id >= world {
            return Err(ModelError::Msg(format!(
                "Qwen4 shard: slice_id={slice_id} 必须在 [0,{world})"
            )));
        }
        if world == 1 {
            return Ok(self.clone());
        }
        let div = |name: &str, v: usize| -> Result<usize, ModelError> {
            if !v.is_multiple_of(world) {
                return Err(ModelError::Msg(format!(
                    "Qwen4 shard: {name}={v} 不能被 world={world} 整除"
                )));
            }
            Ok(v / world)
        };
        let mut out = self.clone();
        let t = &mut out.text;
        t.qsa.num_heads = div("qsa.num_heads", t.qsa.num_heads)?;
        t.qsa.num_kv_heads = div("qsa.num_kv_heads", t.qsa.num_kv_heads)?;
        t.gdn.num_key_heads = div("gdn.num_key_heads", t.gdn.num_key_heads)?;
        t.gdn.num_value_heads = div("gdn.num_value_heads", t.gdn.num_value_heads)?;
        // **MoE 的切分轴 = 专家号，不是 FF 维**（2026-12-17 定谳，TP 摸底）。
        //
        // 切 FF 会连锁三件事：① down 的 k 从 512→256（行字节 288→144，
        // 我们刚用「一 warp 吃两行」把 288 B 行从 35.9 压到 33.0 µs，144 B 会
        // 把这次优化抹掉）；② down 的部分和跨 rank 相加 ⇒ 约化序变 ⇒ 不再与
        // 单卡逐位同（本仓验收靠逐位门，重开代价大）；③ 与业界 EP 口径不符。
        //
        // 所以 cfg 这里**不动 FF**：每 rank 仍声明 `intermediate_size` = 文件事实
        // （专家块保持完整连续块 ⇒ `route`/`entry`/`entry2` 原样可用），
        // 专家数的切分由**专家窗口**承担（bank 窗口 + 路由本地化，
        // 见 `MoeSpec::{expert_base,local_experts}` / `moe::localize`）。
        // 共享专家是每层稠密件：两 rank 各持一份完整副本（不切）。
        let local_e = div("moe.num_experts", t.moe.num_experts)?;
        t.moe.expert_base = slice_id * local_e;
        t.moe.local_experts = local_e;
        // 这两个是全局配置字段；模型实际用 qsa.*，但保持声明自洽。
        if t.num_attention_heads.is_multiple_of(world) {
            t.num_attention_heads /= world;
        }
        if t.num_key_value_heads.is_multiple_of(world) {
            t.num_key_value_heads /= world;
        }
        out.validate()?;
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), ModelError> {
        let t = &self.text;
        if t.vocab_size == 0 || t.hidden_size == 0 || t.num_hidden_layers == 0 {
            return Err(ModelError::Msg(
                "Qwen4: vocab/hidden/layers 必须 > 0".into(),
            ));
        }
        if t.layer_types.len() != t.num_hidden_layers {
            return Err(ModelError::Msg(format!(
                "Qwen4: layer_types {} 与 num_hidden_layers {} 不等",
                t.layer_types.len(),
                t.num_hidden_layers
            )));
        }
        if !t
            .layer_types
            .iter()
            .any(|k| *k == LayerKind::IndexedAttention)
        {
            return Err(ModelError::Msg("Qwen4: 至少一层 QSA".into()));
        }
        if t.gdn.num_key_heads == 0
            || t.gdn.num_value_heads == 0
            || t.gdn.key_head_dim == 0
            || t.gdn.value_head_dim == 0
            || t.gdn.conv_kernel_dim == 0
        {
            return Err(ModelError::Msg("Qwen4: GDN 形状必须 > 0".into()));
        }
        if !matches!(t.gdn.output_gate_type.as_str(), "sigmoid" | "silu") {
            return Err(ModelError::Msg(format!(
                "Qwen4: output_gate_type={} 只接受 sigmoid/silu",
                t.gdn.output_gate_type
            )));
        }
        let q = &t.qsa;
        if q.num_heads == 0 || q.num_kv_heads == 0 || q.head_dim == 0 {
            return Err(ModelError::Msg("Qwen4: QSA 形状必须 > 0".into()));
        }
        if q.num_heads % q.num_kv_heads != 0 {
            return Err(ModelError::Msg(format!(
                "Qwen4: QSA heads {} 不能被 kv heads {} 整除",
                q.num_heads, q.num_kv_heads
            )));
        }
        if q.indexer_compress_ratio == 0 || q.indexer_budget == 0 {
            return Err(ModelError::Msg(
                "Qwen4: indexer budget/compress 必须 > 0".into(),
            ));
        }
        if !q.indexer_budget.is_multiple_of(q.indexer_compress_ratio) {
            return Err(ModelError::Msg(format!(
                "Qwen4: indexer_budget {} 不能被 compress_ratio {} 整除",
                q.indexer_budget, q.indexer_compress_ratio
            )));
        }
        if q.indexer_groups != q.indexer_budget / q.indexer_compress_ratio {
            return Err(ModelError::Msg(format!(
                "Qwen4: indexer_groups {} ≠ budget/compress {}",
                q.indexer_groups,
                q.indexer_budget / q.indexer_compress_ratio
            )));
        }
        let rotary_dim = (q.head_dim as f32 * q.partial_rotary_factor).round() as usize;
        if rotary_dim == 0 || rotary_dim > q.indexer_head_dim {
            return Err(ModelError::Msg(format!(
                "Qwen4: rotary_dim {rotary_dim} 必须落在 (0, indexer_head_dim {}]",
                q.indexer_head_dim
            )));
        }
        if t.moe.num_experts == 0 || !(1..=t.moe.num_experts).contains(&t.moe.top_k) {
            return Err(ModelError::Msg(format!(
                "Qwen4: MoE top_k {} 必须在 [1, {}]",
                t.moe.top_k, t.moe.num_experts
            )));
        }
        if t.moe.intermediate_size == 0 || t.moe.shared_intermediate_size == 0 {
            return Err(ModelError::Msg("Qwen4: MoE intermediate 必须 > 0".into()));
        }
        // **专家窗口（EP）**：bank 只驻留 `[base, base+local)`。
        if t.moe.local_experts == 0
            || t.moe
                .expert_base
                .checked_add(t.moe.local_experts)
                .is_none_or(|end| end > t.moe.num_experts)
        {
            return Err(ModelError::Msg(format!(
                "Qwen4: MoE 专家窗口 [{}, +{}) 越界（全局 {}）",
                t.moe.expert_base, t.moe.local_experts, t.moe.num_experts
            )));
        }
        if t.hc_count <= 1 || t.hc_lowrank == 0 {
            return Err(ModelError::Msg("Qwen4: hc_count>1 且 hc_lowrank>0".into()));
        }
        if t.ple_layer_ids.len() > 1 {
            return Err(ModelError::Msg(
                "Qwen4: 本阶段只支持一个 PLE 层（当前配置有多个）".into(),
            ));
        }
        if let Some(&id) = t.ple_layer_ids.first() {
            if id > t.num_hidden_layers {
                return Err(ModelError::Msg(format!(
                    "Qwen4: ple_layer_ids 含越界层 {id}（共 {} 层）",
                    t.num_hidden_layers
                )));
            }
        }
        if let Some(ple) = &t.ple {
            if ple.layer_index != t.ple_layer_ids[0] {
                return Err(ModelError::Msg(
                    "Qwen4: PLE layer_index 与 ple_layer_ids 不一致".into(),
                ));
            }
            if ple.hc_count != t.hc_count || ple.hidden_size != t.hidden_size {
                return Err(ModelError::Msg(
                    "Qwen4: PLE 的 hc/hidden 与 text 主干不一致".into(),
                ));
            }
        }
        if let Some(qc) = &self.quant {
            match qc.method.as_str() {
                "fp8" => {
                    if qc.weight_block != [128, 128] {
                        return Err(ModelError::Msg(format!(
                            "Qwen4: FP8 只接 128×128 block，得到 {:?}",
                            qc.weight_block
                        )));
                    }
                }
                "pack-quantized" => {
                    // AWQ-INT4 g32 非对称（routed experts；dense 主干是 BF16）。
                    if qc.num_bits != 4 || qc.group_size != 32 || qc.symmetric {
                        return Err(ModelError::Msg(format!(
                            "Qwen4: pack-quantized 只接 4bit / g32 / 非对称，得到 {}bit / g{} / symmetric={}",
                            qc.num_bits, qc.group_size, qc.symmetric
                        )));
                    }
                }
                other => {
                    return Err(ModelError::Msg(format!(
                        "Qwen4: 未知量化格式 {other}（只接 fp8 / pack-quantized）"
                    )));
                }
            }
        }
        Ok(())
    }

    /// 文本主干每层 mixer 类型（调试/装载用）。
    pub fn layer_kinds(&self) -> &[LayerKind] {
        &self.text.layer_types
    }
}

/// Qwen4 检查点键名约定（HF 原生布局）。
///
/// 主干 base = `model.language_model`；与 Qwen3.5 的差别：
/// - GDN 使用检查点原生的**拆分** `linear_attn.in_proj_qkv` + `in_proj_z`；
/// - HC / MoE / PLE 的局部键已含子路径，只补 `.weight`；
/// - 最终 HC mixer 不在 `layers.*` 下，走 [`Self::global_key`]。
///
/// 未知局部键 = 显式 panic（声明期错误；不允许静默拼错键）。
#[derive(Clone)]
pub struct Qwen4Convention {
    base: String,
}

impl Qwen4Convention {
    pub fn new(base: impl Into<String>) -> Self {
        Self { base: base.into() }
    }

    /// 键前缀（`model.language_model`）。MTP 等容器要复制一份同一约定。
    pub fn base(&self) -> &str {
        &self.base
    }

    /// `layers.*` 之外的全局件（最终 HC mixer）。
    pub fn global_key(&self, local: &str) -> String {
        format!("{}.{local}.weight", self.base)
    }

    /// 量化派生后缀（`Linear::layout_arm` 的 want 键）：剥离后按基键查表，
    /// 再把后缀接回去（例：`out_proj.qweight` → `linear_attn.out_proj.qweight`）。
    const DERIVED_SUFFIXES: &'static [&'static str] = &[
        ".qweight",
        ".scales",
        ".zeros",
        ".marlin_ws",
        ".marlin_ctmp",
        ".packed_raw",
        ".packed_raw_ct",
        ".i8q",
        ".i8s",
        ".qweight_a8",
        ".scales_a8",
        ".zeros_a8",
        ".a8_factor",
        ".marlin_ws_a8",
        ".marlin_ctmp_a8",
        // dense g32 bank 的两件（行主序、无 marlin 置换；2026-12-08）
        ".w4_g32_scale",
        ".w4_g32_zp",
    ];

    fn layer_parts(local: &str) -> (&'static str, &'static str) {
        if let Some(base) = Self::DERIVED_SUFFIXES
            .iter()
            .find_map(|s| local.strip_suffix(s))
        {
            let (prefix, _) = Self::layer_parts(base);
            // 后缀**已在 local 里**（调用方用完整 local 拼接）⇒ 不再追加。
            return (prefix, "");
        }
        match local {
            // GDN mixer（Qwen4 检查点是拆分投影，不是虚拟合并键）
            "in_proj_qkv" | "in_proj_z" | "in_proj_b" | "in_proj_a" | "out_proj" | "conv1d"
            | "norm" => ("linear_attn.", ".weight"),
            // GGUF 档的 `ssm_out` **内维列序表**（激活侧置换；见
            // `Linear::set_gguf_col_index` + 源侧虚拟键 `ssm_out_perm`）。
            // 与 `out_proj` 同层同子模块 ⇒ 键面同前缀，后缀 `.weight` 只为
            // 与其它权重的键形一致（表是 U32，dtype 由 `Weight::new_typed_u32` 定）。
            "ssm_out_perm" => ("linear_attn.", ".weight"),
            // GDN 裸键（全仓仅有的无 .weight 后缀特例）
            "A_log" | "dt_bias" => ("linear_attn.", ""),
            // QSA mixer（`qkv_proj` = **q|k|v 合并虚拟键**，2026-12-10：
            // 源侧由 `split_qkv` 拆回 q_proj/k_proj/v_proj 三个检查点张量）
            "q_proj" | "k_proj" | "v_proj" | "qkv_proj" | "o_proj" | "q_norm" | "k_norm" => {
                ("self_attn.", ".weight")
            }
            // QSA indexer（局部键已带 `indexer.`）
            "indexer.index_qk_proj" | "indexer.q_layernorm" | "indexer.k_layernorm" => {
                ("self_attn.", ".weight")
            }
            // HC（局部键已带 `*_hyper_connection.`）
            "attn_hyper_connection.hc_norm"
            | "attn_hyper_connection.input_mix_weight_down"
            | "attn_hyper_connection.input_mix_weight_up"
            | "attn_hyper_connection.block_inject_weight"
            | "mlp_hyper_connection.hc_norm"
            | "mlp_hyper_connection.input_mix_weight_down"
            | "mlp_hyper_connection.input_mix_weight_up"
            | "mlp_hyper_connection.block_inject_weight" => ("", ".weight"),
            // MoE / shared expert（局部键已带 `mlp.`）
            // `shared_expert.gate_up_proj` = **合并虚拟键**（gate|up 行堆叠，
            // 2026-12-08：单发 GEMM + silu_and_mul；源侧由
            // `split_gate_up` 拆回两个检查点张量）
            "mlp.gate"
            | "mlp.shared_expert_gate"
            | "mlp.shared_expert.gate_up_proj"
            | "mlp.shared_expert.gate_proj"
            | "mlp.shared_expert.up_proj"
            | "mlp.shared_expert.down_proj" => ("", ".weight"),
            // **专家 bank 虚拟键**（checkpoint 是 per-expert 张量，loader 拼成
            // 连续 bank；Qwen4 loader 尚未接线，先固定键面给 layout/清单门）
            "mlp.experts.gate_proj" | "mlp.experts.up_proj" | "mlp.experts.down_proj" => {
                ("", ".weight")
            }
            "mlp.experts.gate_proj.weight_scale_inv"
            | "mlp.experts.up_proj.weight_scale_inv"
            | "mlp.experts.down_proj.weight_scale_inv" => ("", ""),
            // PLE（局部键已带 `ple.`；routed PLE 小权重）
            "ple.key_proj" | "ple.value_proj" | "ple.norm_key" | "ple.norm_query"
            | "ple.norm_conv" | "ple.conv1d" => ("", ".weight"),
            other => panic!("Qwen4Convention: 未知层内局部键 {other}"),
        }
    }
}

impl Qwen4Convention {
    /// 是否「字面 `mtp`」前缀（检查点目录档 = AWQ/safetensors 的 MTP 形态）
    pub fn is_literal_mtp(&self) -> bool {
        self.base == "mtp"
    }

    /// **MTP 层内键**（`mtp.layers.0.{sub}{local}{suffix}`）—— 与 `layer_key`
    /// 同一套 `layer_parts` 规则，只换 base（检查点前缀是字面 `mtp.`）。
    pub(crate) fn mtp_layer_key(local: &str) -> String {
        let (sub, suffix) = Self::layer_parts(local);
        format!("mtp.layers.0.{sub}{local}{suffix}")
    }

    /// **MTP 模块级键**（front/head：`mtp.{local}.weight`）。
    pub(crate) fn mtp_module_key(local: &str) -> String {
        format!("mtp.{local}.weight")
    }
}

impl KeyConvention for Qwen4Convention {
    fn embed_key(&self, local: &str) -> String {
        format!("{}.embed_tokens.{local}", self.base)
    }

    fn layer_key(&self, i: usize, local: &str) -> String {
        // I8W 派生键：`in_proj_qkv.i8q` → 基键 `in_proj_qkv` 解析层前缀，
        // 再原样拼回 `.i8q/.i8s`（源侧由 Qwen4BankSource 现派生）。
        let (base, tail) = if let Some(b) = local.strip_suffix(".i8q") {
            (b, ".i8q")
        } else if let Some(b) = local.strip_suffix(".i8s") {
            (b, ".i8s")
        } else {
            (local, "")
        };
        let (sub, suffix) = Self::layer_parts(base);
        format!("{}.layers.{i}.{sub}{base}{suffix}{tail}", self.base)
    }

    fn norm_key(&self, local: &str) -> String {
        format!("{}.{local}.weight", self.base)
    }
}

fn parse_text(v: &Value) -> Result<Qwen4TextCfg, ModelError> {
    let vocab_size = req_usize(v, "vocab_size")?;
    let hidden_size = req_usize(v, "hidden_size")?;
    let num_hidden_layers = req_usize(v, "num_hidden_layers")?;
    let num_attention_heads = req_usize(v, "num_attention_heads")?;
    let num_key_value_heads = req_usize(v, "num_key_value_heads")?;
    let head_dim = req_usize(v, "head_dim")?;
    let max_position_embeddings = req_usize(v, "max_position_embeddings")?;
    let rms_norm_eps = req_f32(v, "rms_norm_eps")?;
    let partial_rotary_factor = v
        .get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .unwrap_or(1.0);
    let rope_theta = v
        .get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .or_else(|| {
            v.get("rope_theta")
                .and_then(Value::as_f64)
                .map(|x| x as f32)
        })
        .ok_or_else(|| ModelError::Msg("Qwen4: 缺 rope_theta".into()))?;
    let mrope_section = v
        .get("rope_parameters")
        .and_then(|r| r.get("mrope_section"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default();
    let layer_types = parse_layer_types(v, num_hidden_layers)?;
    let eos_token_id = req_eos(v)?;

    let gdn = Qwen4GdnCfg {
        num_key_heads: req_usize(v, "linear_num_key_heads")?,
        num_value_heads: req_usize(v, "linear_num_value_heads")?,
        key_head_dim: req_usize(v, "linear_key_head_dim")?,
        value_head_dim: req_usize(v, "linear_value_head_dim")?,
        conv_kernel_dim: req_usize(v, "linear_conv_kernel_dim")?,
        output_gate_type: req_str(v, "output_gate_type")?,
    };
    let indexer_budget = req_usize(v, "indexer_budget")?;
    let indexer_compress_ratio = req_usize(v, "indexer_compress_ratio")?;
    let qsa = Qwen4QsaCfg {
        num_heads: num_attention_heads,
        num_kv_heads: num_key_value_heads,
        head_dim,
        partial_rotary_factor,
        indexer_n_heads: req_usize(v, "indexer_n_heads")?,
        indexer_kv_heads: req_usize(v, "indexer_kv_heads")?,
        indexer_head_dim: req_usize(v, "indexer_head_dim")?,
        indexer_budget,
        indexer_compress_ratio,
        indexer_groups: indexer_budget / indexer_compress_ratio,
    };
    let num_experts = req_usize(v, "num_experts")?;
    let moe = Qwen4MoeCfg {
        num_experts,
        top_k: req_usize(v, "num_experts_per_tok")?,
        intermediate_size: req_usize(v, "moe_intermediate_size")?,
        shared_intermediate_size: req_usize(v, "shared_expert_intermediate_size")?,
        norm_topk_prob: v
            .get("norm_topk_prob")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        // 文件里没有窗口字段：默认全量（分片只在 `sharded()` 里发生）。
        expert_base: 0,
        local_experts: num_experts,
    };
    let hc_count = req_usize(v, "hc_count")?;
    let hc_lowrank = req_usize(v, "hc_lowrank")?;
    let ple_layer_ids = parse_ple_ids(v)?;
    let ple = if let Some(first) = ple_layer_ids.first().copied() {
        Some(PleCfg::from_text_config(v, first, 0)?)
    } else {
        None
    };
    let mtp_layers = v
        .get("mtp_num_hidden_layers")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .unwrap_or(0);

    Ok(Qwen4TextCfg {
        vocab_size,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        partial_rotary_factor,
        mrope_section,
        layer_types,
        gdn,
        qsa,
        moe,
        hc_count,
        hc_lowrank,
        ple_layer_ids,
        ple,
        mtp_layers,
        eos_token_id,
    })
}

fn parse_layer_types(v: &Value, layers: usize) -> Result<Vec<LayerKind>, ModelError> {
    let raw = v.get("layer_types").and_then(Value::as_array);
    let mut out = Vec::with_capacity(layers);
    if let Some(raw) = raw {
        for x in raw {
            let s = x
                .as_str()
                .ok_or_else(|| ModelError::Msg("Qwen4: layer_types 含非字符串".into()))?;
            out.push(match s {
                "linear_attention" => LayerKind::LinearAttention,
                "full_attention" | "indexed_attention" => LayerKind::IndexedAttention,
                other => return Err(ModelError::Msg(format!("Qwen4: 未知 layer_type {other}"))),
            });
        }
    } else {
        let interval = req_usize(v, "full_attention_interval")?;
        if interval == 0 {
            return Err(ModelError::Msg("Qwen4: full_attention_interval=0".into()));
        }
        for i in 0..layers {
            out.push(if (i + 1) % interval == 0 {
                LayerKind::IndexedAttention
            } else {
                LayerKind::LinearAttention
            });
        }
    }
    Ok(out)
}

fn parse_ple_ids(v: &Value) -> Result<Vec<usize>, ModelError> {
    let Some(arr) = v.get("ple_layer_ids").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut ids = Vec::with_capacity(arr.len());
    for x in arr {
        let id = x
            .as_u64()
            .ok_or_else(|| ModelError::Msg("Qwen4: ple_layer_ids 含非整数".into()))?
            as usize;
        if id == 0 {
            return Err(ModelError::Msg("Qwen4: ple_layer_ids 是 1-based".into()));
        }
        ids.push(id);
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

fn parse_vision(v: &Value) -> Result<Qwen4VisionCfg, ModelError> {
    Ok(Qwen4VisionCfg {
        depth: req_usize(v, "depth")?,
        hidden_size: req_usize(v, "hidden_size")?,
        num_heads: req_usize(v, "num_heads")?,
        intermediate_size: req_usize(v, "intermediate_size")?,
        patch_size: req_usize(v, "patch_size")?,
        spatial_merge_size: req_usize(v, "spatial_merge_size")?,
        temporal_patch_size: req_usize(v, "temporal_patch_size")?,
        out_hidden_size: req_usize(v, "out_hidden_size")?,
        num_position_embeddings: req_usize(v, "num_position_embeddings")?,
    })
}

fn parse_quant(v: &Value) -> Result<Qwen4QuantCfg, ModelError> {
    // `pack-quantized`（AWQ）没有 `quant_method`；FP8 有。两套键面显式分流。
    if v.get("quant_method").is_none() {
        let format = v
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Msg("Qwen4: quantization_config 缺 format".into()))?;
        if format != "pack-quantized" {
            return Err(ModelError::Msg(format!(
                "Qwen4: quant_method 缺失时只接 format = pack-quantized，得到 {format}"
            )));
        }
        let weights = v
            .get("config_groups")
            .and_then(|g| g.get("group_0"))
            .and_then(|g| g.get("weights"))
            .ok_or_else(|| {
                ModelError::Msg("Qwen4: pack-quantized 缺 config_groups.group_0.weights".into())
            })?;
        let num_bits = weights
            .get("num_bits")
            .and_then(Value::as_u64)
            .ok_or_else(|| ModelError::Msg("Qwen4: pack-quantized 缺 num_bits".into()))?
            as usize;
        let group_size = weights
            .get("group_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| ModelError::Msg("Qwen4: pack-quantized 缺 group_size".into()))?
            as usize;
        let symmetric = weights
            .get("symmetric")
            .and_then(Value::as_bool)
            .ok_or_else(|| ModelError::Msg("Qwen4: pack-quantized 缺 symmetric".into()))?;
        let modules = v
            .get("ignore")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        return Ok(Qwen4QuantCfg {
            method: format.to_string(),
            weight_block: [0, 0],
            group_size,
            num_bits,
            symmetric,
            modules_to_not_convert: modules,
        });
    }
    let method = req_str(v, "quant_method")?;
    let block = v
        .get("weight_block_size")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Msg("Qwen4: quantization_config 缺 weight_block_size".into()))?;
    if block.len() != 2 {
        return Err(ModelError::Msg(
            "Qwen4: weight_block_size 必须是 2 元".into(),
        ));
    }
    let a = block[0]
        .as_u64()
        .ok_or_else(|| ModelError::Msg("Qwen4: weight_block_size 非整数".into()))?
        as usize;
    let b = block[1]
        .as_u64()
        .ok_or_else(|| ModelError::Msg("Qwen4: weight_block_size 非整数".into()))?
        as usize;
    let modules = v
        .get("modules_to_not_convert")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    Ok(Qwen4QuantCfg {
        method,
        weight_block: [a, b],
        group_size: 0,
        num_bits: 0,
        symmetric: true,
        modules_to_not_convert: modules,
    })
}

fn req_usize(v: &Value, key: &str) -> Result<usize, ModelError> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| ModelError::Msg(format!("Qwen4: 缺整数键 {key}")))
}

fn req_f32(v: &Value, key: &str) -> Result<f32, ModelError> {
    v.get(key)
        .and_then(Value::as_f64)
        .map(|x| x as f32)
        .ok_or_else(|| ModelError::Msg(format!("Qwen4: 缺浮点键 {key}")))
}

fn req_str(v: &Value, key: &str) -> Result<String, ModelError> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| ModelError::Msg(format!("Qwen4: 缺字符串键 {key}")))
}

fn req_eos(v: &Value) -> Result<u32, ModelError> {
    match v.get("eos_token_id") {
        Some(Value::Number(n)) => n
            .as_u64()
            .map(|x| x as u32)
            .ok_or_else(|| ModelError::Msg("Qwen4: eos_token_id 非 u32".into())),
        Some(Value::Array(a)) => a
            .first()
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .ok_or_else(|| ModelError::Msg("Qwen4: eos_token_id 数组为空/非整数".into())),
        _ => Err(ModelError::Msg("Qwen4: 缺 eos_token_id".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic() -> Value {
        serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 8,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-6,
                "partial_rotary_factor": 0.5,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "mrope_section": [1, 1, 1]
                },
                "layer_types": [
                    "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 8,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 4,
                "shared_expert_intermediate_size": 4,
                "norm_topk_prob": true,
                "hc_count": 2,
                "hc_lowrank": 4,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 100,
                "ple_embed_dim": 8,
                "ple_conv_kernel_size": 2,
                "split_ngram_parts": 4,
                "make_ngram_vocab_size_divisible_by": 4,
                "eos_token_id": 0
            },
            "vision_config": {
                "depth": 2,
                "hidden_size": 8,
                "num_heads": 2,
                "intermediate_size": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 8,
                "num_position_embeddings": 64
            },
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head"]
            }
        })
    }

    #[test]
    fn parses_synthetic_qwen4() {
        let cfg = Qwen4Cfg::from_value(&synthetic()).expect("config");
        assert_eq!(cfg.text.num_hidden_layers, 4);
        assert_eq!(cfg.text.layer_types[3], LayerKind::IndexedAttention);
        assert_eq!(cfg.text.qsa.indexer_groups, 2);
        assert_eq!(cfg.text.moe.top_k, 2);
        assert_eq!(cfg.text.ple.as_ref().unwrap().layer_index, 2);
        assert_eq!(cfg.vision.as_ref().unwrap().depth, 2);
        assert_eq!(cfg.quant.as_ref().unwrap().weight_block, [128, 128]);
    }

    /// **切段**（2026-12-13 M1）：只裁层表；PLE 不在本段 ⇒ 一起清空；
    /// 无 QSA 的段 = 切点错误（响亮拒）。
    #[test]
    fn staged_slices_layers_and_ple() {
        let cfg = Qwen4Cfg::from_value(&synthetic()).expect("config");
        // [0,2) 不含 QSA（合成本只有第 3 层是 QSA）⇒ 拒
        let e = cfg
            .staged(StageRange { first: 0, count: 2 })
            .expect_err("无 QSA 的段必须拒");
        assert!(e.to_string().contains("不含任何 QSA"), "{e}");
        // 越界
        assert!(cfg.staged(StageRange { first: 3, count: 2 }).is_err());

        let tail = cfg
            .staged(StageRange { first: 2, count: 2 })
            .expect("尾段");
        assert_eq!(tail.text.num_hidden_layers, 2);
        assert_eq!(
            tail.text.layer_types,
            vec![LayerKind::LinearAttention, LayerKind::IndexedAttention]
        );
        // PLE 1-based id = 2（层下标 1）不在 [2,4) ⇒ ple 与 ids 一起清空
        assert!(tail.text.ple.is_none());
        assert!(tail.text.ple_layer_ids.is_empty());

        // 整段（含 PLE）⇒ 保持不变
        let all = cfg.staged(StageRange { first: 0, count: 4 }).expect("整段");
        assert_eq!(all.text.ple.as_ref().unwrap().layer_index, 2);
        assert_eq!(all.text.ple_layer_ids, vec![2]);
    }

    #[test]
    fn rejects_non_divisible_indexer_budget() {
        let mut v = synthetic();
        v["text_config"]["indexer_budget"] = serde_json::json!(7);
        let e = Qwen4Cfg::from_value(&v).expect_err("must reject");
        assert!(format!("{e}").contains("整除"));
    }

    #[test]
    fn rejects_unknown_layer_type() {
        let mut v = synthetic();
        v["text_config"]["layer_types"][0] = serde_json::json!("sliding_attention");
        let e = Qwen4Cfg::from_value(&v).expect_err("must reject");
        assert!(format!("{e}").contains("未知 layer_type"));
    }

    /// 真机配置解析门：默认跳过；设置 `OWL_QWEN4_CONFIG` 指向本地
    /// `Qwen4-35B-A3B-FP8/config.json` 时启用（不读模板/不读权重）。
    #[test]
    fn parses_official_config_if_env() {
        let Ok(path) = std::env::var("OWL_QWEN4_CONFIG") else {
            return;
        };
        let cfg = Qwen4Cfg::from_path(std::path::Path::new(&path)).expect("official config");
        assert_eq!(cfg.text.num_hidden_layers, 40);
        assert_eq!(cfg.text.hidden_size, 2048);
        assert_eq!(cfg.text.qsa.indexer_groups, 512);
        assert_eq!(cfg.text.qsa.head_dim, 256);
        assert_eq!(cfg.text.moe.num_experts, 256);
        assert_eq!(cfg.text.moe.top_k, 8);
        assert_eq!(cfg.text.hc_count, 4);
        assert_eq!(cfg.text.hc_lowrank, 256);
        assert_eq!(cfg.text.ple.as_ref().unwrap().layer_index, 2);
        assert_eq!(cfg.text.ple.as_ref().unwrap().ngram_heads(), 16);
        assert_eq!(cfg.text.ple.as_ref().unwrap().head_dim(), 128);
        assert_eq!(cfg.text.mtp_layers, 1);
        assert_eq!(cfg.quant.as_ref().unwrap().weight_block, [128, 128]);
        assert_eq!(cfg.vision.as_ref().unwrap().depth, 27);
    }

    #[test]
    fn key_convention_matches_checkpoint_names() {
        let c = Qwen4Convention::new("model.language_model");
        assert_eq!(
            c.embed_key("weight"),
            "model.language_model.embed_tokens.weight"
        );
        assert_eq!(
            c.layer_key(0, "in_proj_qkv"),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        );
        assert_eq!(
            c.layer_key(0, "in_proj_z"),
            "model.language_model.layers.0.linear_attn.in_proj_z.weight"
        );
        assert_eq!(
            c.layer_key(0, "A_log"),
            "model.language_model.layers.0.linear_attn.A_log"
        );
        assert_eq!(
            c.layer_key(3, "q_proj"),
            "model.language_model.layers.3.self_attn.q_proj.weight"
        );
        assert_eq!(
            c.layer_key(3, "indexer.index_qk_proj"),
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"
        );
        assert_eq!(
            c.layer_key(0, "attn_hyper_connection.hc_norm"),
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"
        );
        assert_eq!(
            c.layer_key(0, "mlp.shared_expert.gate_proj"),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
        );
        assert_eq!(
            c.global_key("hyper_connection_mixer.hc_norm"),
            "model.language_model.hyper_connection_mixer.hc_norm.weight"
        );
        assert_eq!(c.norm_key("norm"), "model.language_model.norm.weight");
        assert_eq!(c.head_key("lm_head"), "lm_head.weight");
    }

    #[test]
    fn rejects_non_fp8_quant() {
        let mut v = synthetic();
        v["quantization_config"]["quant_method"] = serde_json::json!("awq");
        let e = Qwen4Cfg::from_value(&v).expect_err("must reject");
        assert!(format!("{e}").contains("只接 fp8 / pack-quantized"), "{e}");
    }
}
