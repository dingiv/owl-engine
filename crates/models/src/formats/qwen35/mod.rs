//! Qwen3.5 规格集(批8 拆分,2026-09-26):只住 **Qwen3.5 特有**的
//! 参数事实,零机制 —— 通用主干见 [`crate::model`]。
//!
//! 拆分律:specs/<model>.rs = 该模型的维度预设 / 层型表约定 / 检查点
//! 特例。Qwen3.5 特有项:
//! - hybrid 3:1 层型(`linear_attention` ×3 + `full_attention` ×1 周期;
//!   config.json layer_types 实测,24 层 = 18 GDN + 6 full);
//! - 0.8B 维度档(hidden 1024 / GDN 16×128 / full 8q2kv×256 /
//!   vocab 248320 tied / eps 1e-6)。
//!
//! 未来新档(4B/…)加构造函数;新模型(qwen3 dense 等)另起
//! `specs/<model>.rs`,勿混居。
//!
//! **起点侧事实**(L4 后):Qwen35Convention(键名约定)+ 族预设
//! ([`qwen3_5_0_8b`] / [`qwen3_8_27b`]:维度 + tokenizer 声明)+ 检查点特例
//! ([`dflash2_draft`] 声明 + 两个 `Loadable` 键映射)——
//! **零装载机制**:装载一律走 [`load_from_dir`](crate::formats::load::load_from_dir)
//! 通用入口;通用层(model.rs/module.rs/formats/load.rs)零 Qwen3.5 知识。

//! 检查点实测(488 张量):BF16 为主 + `A_log`/`dt_bias` 两个 F32 裸键;
//! conv1d 为 3D `[6144,1,4]`(扁平直读)。visual/mtp 153 键不在最小路径。

/// **族装载类**（与 Qwen4 同一个契约：`formats::loader::FamilyLoad`）。
pub mod load;

use crate::contract::ModelError;
use crate::formats::model_source::{HfKind, PlanIntent, SourceModel};
use crate::model::{Model, ModelSpec};
use crate::module::{KeyConvention, Loadable, LoaderCtx, LoaderOps};
use std::path::Path;

use super::family::HfFamily;

/// Qwen3.5 / Qwen3.8 族策略。
pub struct Qwen35Family;

impl HfFamily for Qwen35Family {
    fn name(&self) -> &'static str {
        "qwen35"
    }

    fn matches(&self, config: &serde_json::Value) -> bool {
        let model_type = config.get("model_type").and_then(|v| v.as_str());
        if model_type == Some("qwen3_5") {
            return true;
        }
        config
            .get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|archs| {
                archs.iter().any(|a| {
                    matches!(
                        a.as_str(),
                        Some("Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration")
                    )
                })
            })
    }

    fn build_model(
        &self,
        spec: &ModelSpec,
        base: &str,
        kind: HfKind,
        intent: &PlanIntent,
    ) -> Result<SourceModel, ModelError> {
        if kind == HfKind::Awq {
            // 主干量化 plan:27B 档只认 W4A16Awq / W4A8Awq(其余 = 静默降级到
            // 全 f16,正是本仓禁止的那类错)
            match intent.quant {
                crate::module::QuantPlan::W4A16Awq => {}
                crate::module::QuantPlan::W4A8Awq => {
                    owl_shared::log_info!(
                        "boot",
                        "W4A8 档位开(model.quant = \"w4a8\"):权重 a8 布局 + 激活 per-token int8 + kS8×kU4 GEMM"
                    );
                }
                other => {
                    return Err(ModelError::Msg(format!(
                        "27B-AWQ 主干量化 plan 非法: {other:?} —— 只接受 W4A16Awq / W4A8Awq\
                         (engine::quant_plan_of 是唯一映射点)"
                    )));
                }
            }
        }
        let conv = Qwen35Convention::new(base);
        // 表长按本档预算裁（与 Spark 同律；`alt_rope = None` 的档是恒等）。
        let spec = crate::formats::model_source::capped_spec(spec, intent.rope_cap);
        let model = Model::new_with_embed(&spec, conv, intent.quant, intent.head, intent.embed)?;
        Ok(SourceModel {
            model,
            quant_plan: Some(intent.quant),
        })
    }
}

// ============================================================================
// 检查点键名约定(488 张量实测,2026-09-26)
// ============================================================================

/// Qwen3.5 检查点键名约定 —— 与 Llama 系默认的三处差异:
/// 1. GDN 层 mixer 键带 `linear_attn.` 子前缀,Full 层带 `self_attn.`;
/// 2. mlp 键带 `mlp.` 子前缀;
/// 3. `A_log` / `dt_bias` 是**裸键**(无 `.weight` 后缀;全仓仅有的
///    两个 F32 键)。
///
/// 局部键名在 GDN/Full 两侧互斥,按名分派无歧义(无需知道层型)。
pub struct Qwen35Convention {
    base: String,
}

impl Qwen35Convention {
    /// base = 检查点基座(多模态仓 `model.language_model`,纯文本仓 `model`)
    pub fn new(base: impl Into<String>) -> Self {
        Self { base: base.into() }
    }
}

impl KeyConvention for Qwen35Convention {
    fn embed_key(&self, local: &str) -> String {
        format!("{}.embed_tokens.{local}", self.base)
    }
    fn norm_key(&self, local: &str) -> String {
        format!("{}.{}{}.weight", self.base, "", local)
    }
    fn layer_key(&self, i: usize, local: &str) -> String {
        // E3 量化后缀:local 可带 `.qweight/.scales/.zeros/.ws`(marlin 套件
        // —— AWQ 臂增 zeros)—— 剥离后按基名定子前缀,量化后缀替代 `.weight`
        let (local, qsuffix) = match local.rsplit_once('.') {
            Some((b, s))
                if matches!(
                    s,
                    "qweight" | "scales" | "zeros" | "ws" | "marlin_ws" | "marlin_ctmp"
                        | "packed_raw"
                        // W4A8 键族(S2 2026-10-17;同样"后缀已内含")
                        | "qweight_a8" | "scales_a8" | "zeros_a8" | "a8_factor"
                ) =>
            {
                (b, Some(format!(".{s}")))
            }
            _ => (local, None),
        };
        let (sub, suffix) = match local {
            // 层共用件:双 norm 无子前缀
            "input_layernorm" | "post_attention_layernorm" => ("", ".weight"),
            // mlp（gate_up_proj = 合并虚拟键，W4A16/AWQ 目标档）
            "gate_proj" | "up_proj" | "gate_up_proj" | "down_proj" => ("mlp.", ".weight"),
            // GDN mixer(norm = 层内门控归一化,非 final norm;刀2:qkvz
            // 虚拟合并键 → linear_attn.in_proj_qkvz,由装载源合成)
            "in_proj_qkvz" | "in_proj_b" | "in_proj_a" | "out_proj" | "conv1d" | "norm" => {
                ("linear_attn.", ".weight")
            }
            // GDN 裸键(全仓仅有的无 .weight 后缀特例)
            "A_log" | "dt_bias" => ("linear_attn.", ""),
            // Full mixer
            "q_proj" | "k_proj" | "v_proj" | "o_proj" | "q_norm" | "k_norm" => {
                ("self_attn.", ".weight")
            }
            other => unreachable!("Qwen35Convention: 未知层内局部键 {other}"),
        };
        // 量化后缀替代 `.weight`(裸键 A_log/dt_bias 不会被量化,互斥)
        let tail = qsuffix.unwrap_or_else(|| suffix.to_string());
        format!("{}.layers.{i}.{}{local}{tail}", self.base, sub)
    }
}

/// fc 形态标记(Loadable 分派用;借用拆分)
pub(crate) enum FcShape {
    Q,
    F16T,
    /// GGUF 块字节臂(`fc_i.weight`,五拆;源侧按 tap 重排)
    G,
}

/// DFlash2 草稿键映射(检查点原生命名;conv 的 base_kernel 无 .weight
/// 后缀、codebook 两键亦然 —— 三特例在闭包内分流)。
impl crate::layers::dflash2::DFlash2Draft {
    pub(crate) fn fc_shape(&self) -> FcShape {
        if self.is_quant() {
            FcShape::Q
        } else if self.is_gguf_fc() {
            FcShape::G
        } else {
            FcShape::F16T
        }
    }
}

impl Loadable for crate::layers::dflash2::DFlash2Draft {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let w = |k: &str| format!("{k}.weight");
        // 键尾规则(双源通用):量化槽(qweight/scales/ws/marlin_ctmp)后缀
        // 已内含 → 前缀直拼;其余(norm 裸键 / f16 回落 Linear .weight)补
        // .weight(两源检查点的 norm 键均带 .weight)。
        let lin_tail = |k: &str| {
            if k.ends_with(".qweight")
                || k.ends_with(".scales")
                || k.ends_with(".ws")
                || k.ends_with(".marlin_ctmp")
                || k.ends_with(".marlin_ws")
                // 设备重排原始键(2026-10-13 DFlash2 草稿提速):`.packed_raw`
                // 已内含后缀,与 qweight 同款直拼 —— 原白名单漏它 → 被补成
                // `{base}.packed_raw.weight` → 源缺键(装载失败)。
                || k.ends_with(".packed_raw")
            {
                k.to_string()
            } else {
                format!("{k}.weight")
            }
        };
        let mut ops = match self.fc_shape() {
            FcShape::Q => {
                let mut o = self.fc_q()[0].layout(ctx);
                for l in &self.fc_q()[1..] {
                    o = o.chain(l.layout(ctx));
                }
                o
            }
            // GGUF:线性臂只发 `fc_i`(无量化后缀)⇒ 这里补 `.weight`
            FcShape::G => {
                let mut o = self.fc_g()[0]
                    .layout(ctx)
                    .map_keys(|k| format!("{k}.weight"));
                for l in &self.fc_g()[1..] {
                    o = o.chain(l.layout(ctx).map_keys(|k| format!("{k}.weight")));
                }
                o
            }
            FcShape::F16T => self.fc_t().layout(ctx).map_keys(|k| format!("{k}.weight")),
        };
        ops = ops.chain(self.hidden_norm().layout(ctx).map_keys(w));
        for (i, layer) in self.layers().iter().enumerate() {
            let conv_tail = |k: &str| {
                if k == "base_kernel" {
                    k.to_string()
                } else {
                    format!("{k}.weight")
                }
            };
            ops = ops
                .chain(
                    layer
                        .input_ln()
                        .layout(ctx)
                        .map_keys(|k| format!("layers.{i}.{k}.weight")),
                )
                .chain(
                    layer
                        .attn_conv()
                        .layout(ctx)
                        .map_keys(move |k| format!("layers.{i}.attention_conv.{}", conv_tail(k))),
                )
                .chain(
                    layer
                        .attn()
                        .layout(ctx)
                        .map_keys(|k| format!("layers.{i}.self_attn.{}", lin_tail(k))),
                )
                .chain(
                    layer
                        .post_ln()
                        .layout(ctx)
                        .map_keys(|k| format!("layers.{i}.{k}.weight")),
                )
                .chain({
                    let conv_tail = |k: &str| {
                        if k == "base_kernel" {
                            k.to_string()
                        } else {
                            format!("{k}.weight")
                        }
                    };
                    layer
                        .mlp_conv()
                        .layout(ctx)
                        .map_keys(move |k| format!("layers.{i}.mlp_conv.{}", conv_tail(k)))
                })
                .chain(
                    layer
                        .mlp()
                        .layout(ctx)
                        .map_keys(|k| format!("layers.{i}.mlp.{}", lin_tail(k))),
                );
        }
        ops.chain(self.norm_head().layout(ctx).map_keys(w)).chain(
            self.selector().layout(ctx).map_keys(|k| match k {
                "hidden_projection" => "candidate_selector.hidden_projection.weight".into(),
                other => format!("candidate_selector.{other}"),
            }),
        )
    }
}

/// MTP 头键映射(layout 期改写;与 Qwen35Convention::layer_key 同式,
/// base = "mtp",层序号恒 0 —— 键约定住 specs 家规的落点)。
impl Loadable for crate::layers::qwen35::mtp::MtpPredictor {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        if self.is_gguf() {
            // GGUF 单文件:NextN 块 = `blk.<n>.nextn.*` + 同块全解码层。
            // fc 的 in 维两半由 `GgufSource` 的虚拟键拆 Q6_K 行(零解量化);
            // norm 走 `SourceFacts::GGUF`(w_off=false,文件已 +1)。
            let b = self.gguf_block();
            let g = crate::formats::gguf::GgufConvention::new();
            return self
                .fc_e()
                .layout(ctx)
                .map_keys(|_| format!("blk.{b}.nextn.eh_proj.e.weight"))
                .chain(
                    self.fc_h()
                        .layout(ctx)
                        .map_keys(|_| format!("blk.{b}.nextn.eh_proj.h.weight")),
                )
                .chain(self.layer().layout(ctx).map_keys(|k| g.layer_key(b, k)))
                .chain(
                    self.pre_fc_norm_hidden()
                        .layout(ctx)
                        .map_keys(|_| format!("blk.{b}.nextn.hnorm.weight")),
                )
                .chain(
                    self.pre_fc_norm_embedding()
                        .layout(ctx)
                        .map_keys(|_| format!("blk.{b}.nextn.enorm.weight")),
                )
                .chain(
                    self.norm_head()
                        .layout(ctx)
                        .map_keys(|_| format!("blk.{b}.nextn.shared_head_norm.weight")),
                );
        }
        let keys = Qwen35Convention::new("mtp");
        self.fc_e()
            .layout(ctx)
            .map_keys(|k| format!("mtp.{k}.weight"))
            .chain(
                self.fc_h()
                    .layout(ctx)
                    .map_keys(|k| format!("mtp.{k}.weight")),
            )
            .chain(self.layer().layout(ctx).map_keys(|k| keys.layer_key(0, k)))
            .chain(
                self.pre_fc_norm_hidden()
                    .layout(ctx)
                    .map_keys(|k| format!("mtp.{k}.weight")),
            )
            .chain(
                self.pre_fc_norm_embedding()
                    .layout(ctx)
                    .map_keys(|k| format!("mtp.{k}.weight")),
            )
            .chain(
                self.norm_head()
                    .layout(ctx)
                    .map_keys(|k| format!("mtp.{k}.weight")),
            )
    }
}

/// **DFlash2 草稿声明**(起点 → 声明;**不装载**):
/// - 维度事实 = 草稿检查点自己的 `config.json`(组件档:无 `embed_tokens`
///   ⇒ 空基座,`ModelSpec::from_ckpt`);无自持常量;
/// - fc 臂 = 起点格式探测([`CheckpointKind`](crate::formats::kind::CheckpointKind):
///   `PackQuantized`/`AwqGemm` ⇒ W4A16 臂;`SafeTensors` ⇒ host 转置臂)
///   —— 与装载器同一探测口(不由函数名决定);
/// - dtype = BF16 全程(E5-DF3 同日十四;sglang 对齐):检查点 passthrough
///   权重(norms/conv 投影/codebooks)原生 BF16 直载零转换;marlin scales
///   钉 F16(dtype_override);激活/池全 bf16。
///
/// 装载交给调用方走通用入口
/// [`load_from_dir`](crate::formats::load::load_from_dir)(起点开源 + 求值)。
/// **草稿 spec 分片**(P2.1-a;纯函数,零 I/O)—— 草稿族双 rank 化的形状单源。
///
/// 草稿与主干**同 TpPlan**:`inter`/`(hq,hkv)` 切,`hidden`/`vocab` 不切
/// (hidden 来自 target taps 的复制态;embed/lm_head 共享 target 不持有)。
/// 规则表(`plan::rules::rule_of`)按键尾匹配 ⇒ 草稿的 `q/k/v/o_proj`、
/// `gate/up/down_proj` **天然认得出**,装载期由 `build_shard_pass` 同源切。
///
/// 设计参照:vLLM 的 draft model 与 target **同 TP group / 同 world size**;
/// SGLang 的 `spec_worker` 与 target 共享 `tp_size` —— 本仓形态 = 同一套
/// TpPlan 再走一遍(见路线图 §3 P2.1 详案)。
pub fn shard_draft_spec(
    spec: ModelSpec,
    plan: crate::plan::tp::TpPlan,
) -> Result<ModelSpec, ModelError> {
    if plan.is_single() {
        return Ok(spec);
    }
    let hidden = spec.hidden;
    let vocab = spec.vocab;
    let out = spec
        .sharded(plan)
        .map_err(|e| ModelError::Msg(format!("dflash2 草稿分片: {e}")))?;
    // 后置自证:草稿**必须**保持 hidden/vocab 全量(共享件;切了就是两套规范)
    if out.hidden != hidden || out.vocab != vocab {
        return Err(ModelError::Msg(format!(
            "dflash2 草稿分片:hidden/vocab 不得被切(得 hidden {}→{} / vocab {}→{};草稿共享 target 的 taps/embed/lm_head)",
            hidden, out.hidden, vocab, out.vocab
        )));
    }
    Ok(out)
}

/// **草稿几何事实**(P2.1-b;分片后)—— 池分配与**草稿算子环境**的同一单源。
///
/// 为什么单列:草稿池此前用 `state.rs` 的 `const DRAFT_POOL{hkv: 8}` **写死**,
/// 双 rank 下草稿的 KV 头是**分片后**的(4)⇒ 池会多算一倍且与注意力几何不符。
///
/// 2026-10-19 扩为结构体:除池要的 `(layers, hkv, hd)` 外,草稿的**算子几何门**
/// 还要 GQA 分组比 `hq/hkv`(`driver::resolve` 的 `ShapeQuery.grp`)。池与算子
/// 环境共用本结构 ⇒ 不会再出现"池按草稿、算子按目标"的双规范(10-10 悬案根因)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftGeom {
    /// 草稿层数
    pub layers: usize,
    /// 本 rank 的 query 头数(分片后)
    pub hq: usize,
    /// 本 rank 的 kv 头数(分片后)
    pub hkv: usize,
    /// 注意力头维(草稿 = 128;与池几何同一事实)
    pub hd: usize,
    /// 草稿注意力滑窗(检查点 `dflash_config.sliding_window`;环容量单源)
    pub window: usize,
}

impl DraftGeom {
    /// GQA 分组比 hq/hkv(0 = 不可用 —— 与 `KvEnv.grp` 的"未知"同义)
    pub fn grp(&self) -> usize {
        self.hq.checked_div(self.hkv).unwrap_or(0)
    }
}

/// **草稿池几何**(P2.1-b;分片后)—— 从检查点声明 + 本 rank 计划求 [`DraftGeom`]。
pub fn dflash2_draft_geom(
    dir: &Path,
    tp: crate::plan::tp::TpPlan,
) -> Result<DraftGeom, ModelError> {
    let (spec, _rep) = ModelSpec::from_ckpt(
        dir,
        crate::formats::spec::SpecSource::family(&qwen3_8_27b()),
    )?;
    let spec = shard_draft_spec(spec, tp)?;
    let (hq, hkv, hd) = spec.full_heads;
    // 环窗口 = 检查点声明(单一真源);缺声明 = NC 核当前能力(2048)
    let window = crate::formats::ckpt_config::CkptConfig::read(dir)?
        .dflash
        .and_then(|d| d.sliding_window)
        .unwrap_or(crate::layers::dflash2::NC_WINDOW);
    Ok(DraftGeom {
        layers: spec.layer_types.len(),
        hq,
        hkv,
        hd,
        window,
    })
}

/// 草稿检查点是否**量化族**(单一真源;`dflash2_draft` 与 `load_dflash2_draft` 共用)。
/// 影响面**只剩** `plan`(W4A16 / F16 普通路)—— **不再影响 dtype**(见
/// [`draft_exec_dt`])。
pub fn draft_is_quantized(dir: &Path) -> Result<bool, ModelError> {
    use crate::formats::kind::CheckpointKind;
    let kind = crate::formats::kind::detect(dir)?.kind;
    Ok(matches!(
        kind,
        CheckpointKind::PackQuantized | CheckpointKind::AwqGemm
    ))
}

/// 草稿块注意力**方向**（`config.json::is_causal`；2026-12-14 W2-fix）。
///
/// 两个已知检查点分家：z-lab/27B = `false`（双向块）、RadixArk/Qwen4 = `true`
/// （README 明写 "5 causal GQA layers"）。旧实现**恒双向** ⇒ causal 检查点的每个
/// query 行都会看到自己后面那些 MASK 行：实测 AL 随 depth **下降**
/// （causal 草稿数学上不可能），即加宽块把已产出的草稿弄坏。
///
/// 缺省（键缺失/读不到）= **false** = 旧档逐字节不变；装载日志点名当前模式。
fn draft_is_causal(dir: &Path) -> bool {
    let Ok(txt) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return false;
    };
    v.get("is_causal")
        .and_then(|x| x.as_bool())
        .or_else(|| {
            v.pointer("/dflash_config/is_causal")
                .and_then(|x| x.as_bool())
        })
        .unwrap_or(false)
}

/// 草稿源的**张量键全集**(索引 JSON 优先,单文件读头;都没有 = None)。
///
/// 只读头部/索引,不碰权重字节。两条源族:
/// - 分片:`model.safetensors.index.json` 的 `weight_map`
/// - 单文件:`.safetensors` 的 8B 长度 + JSON 头(跳过 `__metadata__`)
fn draft_tensor_keys(dir: &Path) -> Option<Vec<String>> {
    let idx = dir.join("model.safetensors.index.json");
    if let Ok(txt) = std::fs::read_to_string(&idx) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            if let Some(map) = v.get("weight_map").and_then(|x| x.as_object()) {
                return Some(map.keys().cloned().collect());
            }
        }
    }
    let mut st: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    st.sort();
    let file = st.into_iter().next()?;
    let mut f = std::fs::File::open(file).ok()?;
    use std::io::Read;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).ok()?;
    let n = u64::from_le_bytes(len) as usize;
    if n == 0 || n > 64 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&buf).ok()?;
    let obj = v.as_object()?;
    Some(
        obj.keys()
            .filter(|k| k.as_str() != "__metadata__")
            .cloned()
            .collect(),
    )
}

/// 草稿 `fc` 是否随层一起量化 —— **自动识别，不写死**。
///
/// 判据优先级（2026-12-17 加固）：
/// 1. **权重键是事实源**：出现 `fc.weight_packed` / `fc.qweight` /
///    `fc.packed_raw` / `fc.scales` ⇒ 已量化；只出现 `fc.weight` ⇒ 16-bit（fc16）。
///    这样 `-W4A16`、`-W4A16-fc16`、`-Dflash2`(BF16) 与将来的新变体都能自动分派，
///    **不依赖检查点 config 的措辞**。
/// 2. 键读不到（无索引/无 safetensors 头）时退回旧判据：`quantization_config.ignore`
///    里出现同时含 `fc` 与 `.*` 的项 ⇒ 视为 16-bit（`quant_dflash2.py --fc-bits 16`
///    写的是 `re:.*\.fc$`）。都读不到 ⇒ 保守视为已量化（与旧行为一致）。
///
/// fc 键匹配：`k` 是 `fc.<tail>` 本身，或某个前缀之后的 `.<same>`。
///
/// 真实检查点是**单文件 + 裸键**（`fc.weight`，没有层前缀），老变体带前缀
/// （`model…layers.0.fc.qweight`）—— 两种都要能认。
fn fc_key_is(k: &str, tail: &str) -> bool {
    k == tail || k.ends_with(&format!(".{tail}"))
}

/// fc 臂的**判据来源**（装载日志用；与 [`draft_fc_quantized`] 同源同优先级）。
fn draft_fc_evidence(dir: &Path) -> &'static str {
    let Some(keys) = draft_tensor_keys(dir) else {
        return "依据：config.json::quantization_config.ignore（读不到权重键）";
    };
    if keys.iter().any(|k| fc_key_is(k, "fc.weight_packed")) {
        "依据：权重键 fc.weight_packed"
    } else if keys.iter().any(|k| fc_key_is(k, "fc.qweight")) {
        "依据：权重键 fc.qweight"
    } else if keys.iter().any(|k| fc_key_is(k, "fc.packed_raw")) {
        "依据：权重键 fc.packed_raw"
    } else if keys.iter().any(|k| fc_key_is(k, "fc.weight")) {
        "依据：权重键只有 fc.weight（16-bit 单权）"
    } else {
        "依据：键里没有 fc.*（结构异常，退回 config.ignore 判据）"
    }
}

fn draft_fc_quantized(dir: &Path) -> bool {
    if let Some(keys) = draft_tensor_keys(dir) {
        let q = keys.iter().any(|k| {
            fc_key_is(k, "fc.weight_packed")
                || fc_key_is(k, "fc.qweight")
                || fc_key_is(k, "fc.packed_raw")
                || fc_key_is(k, "fc.scales")
        });
        let f16 = keys.iter().any(|k| fc_key_is(k, "fc.weight"));
        if q {
            return true;
        }
        if f16 {
            return false;
        }
        // 两个都没命中（结构异常）⇒ 落到 config 判据
    }
    let Ok(txt) = std::fs::read_to_string(dir.join("config.json")) else {
        return true;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return true;
    };
    let ignored = v
        .pointer("/quantization_config/ignore")
        .and_then(|x| x.as_array())
        .is_some_and(|a| {
            a.iter().any(|x| {
                x.as_str()
                    .is_some_and(|s| s.contains("fc") && s.contains(".*"))
            })
        });
    !ignored
}

/// **草稿执行 dtype 单源**(权重 / 激活 / 草稿池三处同一判据)= **恒 BF16**。
///
/// 为什么恒 BF16(2026-10-19 深夜**定谳**;推翻了同日早些时候的"未量化族走 F16"):
/// - F16 路的**数值域不够**:逐层探针(OWL_DFLASH_PROBE)实测 propose 残差流
///   `attn_fin` 2.5e4 → 逐层累加到 6.3e4 → 第 3 层起 `INF/NaN`(全 8×5120 行)
///   ⇒ 草稿提案纯噪声、AL 恒 1.0。这不是算子面问题,F16 就是装不下;
/// - BF16 指数域同 f32,sglang 参考实现也是 BF16(权重原生 BF16 直载,零舍入)。
/// - 该路需要的 BF16 算子面**已经齐备**(conv/select/norm_rope/rmsnorm/silu/
///   fused_add_rmsnorm/naive_attn_nc_v2/reshape_cache/gemm …;缺的就补算子,
///   **不许再拿数值域换算子面** —— 那条路会静默错到底)。
///
/// 同一判据必须贯穿:模型 dt(`DFlash2Draft::from_spec`)、装载 opts、草稿池
/// 分配与池叶子注解(`spec_runtime::draft_dt` → `PoolPlan::draft_dt`)。
pub fn draft_exec_dt() -> crate::contract::Dtype {
    crate::contract::Dtype::BF16
}

pub fn dflash2_draft(
    dir: &Path,
    kv_dt: crate::contract::Dtype,
) -> Result<crate::layers::dflash2::DFlash2Draft, ModelError> {
    use crate::formats::kind::CheckpointKind;
    let (spec, rep) = ModelSpec::from_ckpt(
        dir,
        crate::formats::spec::SpecSource::family(&qwen3_8_27b()),
    )?;
    if !rep.mismatches.is_empty() {
        owl_shared::log_warn!(
            "dflash2",
            "草稿 spec 失配 {} 条: {:?}",
            rep.mismatches.len(),
            rep.mismatches
        );
    }
    let kind = crate::formats::kind::detect(dir)?.kind;
    let is_q = matches!(
        kind,
        CheckpointKind::PackQuantized | CheckpointKind::AwqGemm
    );
    if !is_q {
        // 未量化原生家族(z-lab,81 键)分支(**2026-10-10 悬案已结**):
        // 旧的“实测全拒 AL=1.0”不是精度/家族问题,而是三个缺陷叠加——
        // ① 草稿算子按**目标几何**解析(hd=256 vs 草稿 128);
        // ② `load_transposed` 对非 F16 走 F32 分支 ⇒ fc 块 **F32 字节冒充**
        //    声明 dtype(memory 与参考实现 cos ≈ 0);
        // ③ 中途尝试的 F16 执行域在 propose 残差流上溢出(INF/NaN)。
        // 修后实测 AL = 3.10 / 4.96(同机 W4A16 syvai = 2.86 / 5.42)——
        // **精度不抬 AL**(4-bit 草稿不是瓶颈)。
        owl_shared::log_info!(
            "boot",
            "DFlash2 草稿 = 未量化原生家族(BF16 直载;AL 实测 3.10/4.96,与 W4A16 家族同量级 —— 生产仍推荐 W4A16 省显存)"
        );
        owl_shared::log_info!("boot", "dflash draft-pool kv_dt = {kv_dt:?}");
    }
    let plan = if is_q {
        crate::module::QuantPlan::W4A16
    } else {
        crate::module::QuantPlan::F16
    };
    let raw_fc_quantized = !is_q || draft_fc_quantized(dir);
    // fc 臂是**自动识别**的（权重键优先 → config.ignore 兜底），日志点名依据：
    // 「只吃 fc16」那种写死会让新变体静默走错臂（错臂 = AL 掉 0.12 且不报错）。
    owl_shared::log_info!(
        "boot",
        "DFlash2 草稿 fc 臂 = {}（{}）",
        if raw_fc_quantized {
            if is_q {
                "Q（随层 W4A16）"
            } else {
                "F16T/原生（未量化家族）"
            }
        } else {
            "F16T（fc 保持 16-bit，层仍量化）"
        },
        draft_fc_evidence(dir)
    );
    // dt = 草稿执行 dtype 单源(恒 BF16 —— 理由见 `draft_exec_dt`)
    let dt = draft_exec_dt();
    let causal = draft_is_causal(dir);
    owl_shared::log_info!(
        "boot",
        "DFlash2 草稿块注意力 = {}（config.json::is_causal）",
        if causal {
            "causal（自块 0..t）"
        } else {
            "双向（z-lab 旧档语义，逐字节不变）"
        }
    );
    Ok(
        crate::layers::dflash2::DFlash2Draft::from_spec_fc(
            &spec,
            plan,
            dt,
            kv_dt,
            raw_fc_quantized,
        )
        .with_causal(causal),
    )
}

/// **草稿装载的分片变体**(P2.1-a):与 [`dflash2_draft`] 同源,唯一差别 =
/// spec 先过 [`shard_draft_spec`](`plan.is_single()` ⇒ 与旧路径逐字节同物)。
pub fn dflash2_draft_sharded(
    dir: &Path,
    kv_dt: crate::contract::Dtype,
    tp: crate::plan::tp::TpPlan,
) -> Result<crate::layers::dflash2::DFlash2Draft, ModelError> {
    use crate::formats::kind::CheckpointKind;
    let (spec, rep) = ModelSpec::from_ckpt(
        dir,
        crate::formats::spec::SpecSource::family(&qwen3_8_27b()),
    )?;
    if !rep.mismatches.is_empty() {
        owl_shared::log_warn!(
            "dflash2",
            "草稿 spec 失配 {} 条: {:?}",
            rep.mismatches.len(),
            rep.mismatches
        );
    }
    let spec = shard_draft_spec(spec, tp)?;
    let (hq, hkv, hd) = spec.full_heads;
    owl_shared::log_info!(
        "tp-shape",
        "draft shard: rank={}/{} hq={hq} hkv={hkv} hd={hd} hidden={} inter={} layers={}",
        tp.rank(),
        tp.world(),
        spec.hidden,
        spec.inter,
        spec.layer_types.len()
    );
    let kind = crate::formats::kind::detect(dir)?.kind;
    let is_q = matches!(
        kind,
        CheckpointKind::PackQuantized | CheckpointKind::AwqGemm
    );
    let plan = if is_q {
        crate::module::QuantPlan::W4A16
    } else {
        crate::module::QuantPlan::F16
    };
    let raw_fc_quantized = !is_q || draft_fc_quantized(dir);
    owl_shared::log_info!(
        "boot",
        "DFlash2 草稿 fc 臂(分片) = {}（{}）",
        if raw_fc_quantized { "Q" } else { "F16T" },
        draft_fc_evidence(dir)
    );
    // 分片档与单卡档**同一判据**（块注意力方向是检查点事实，不是并行度事实）
    Ok(crate::layers::dflash2::DFlash2Draft::from_spec_fc(
        &spec,
        plan,
        draft_exec_dt(),
        kv_dt,
        raw_fc_quantized,
    )
    .with_causal(draft_is_causal(dir)))
}

/// Qwen3.5 tokenizer 装配:机制在 tokenizer.rs,事实在 spec 声明
/// (ModelSpec.tokenizer)—— 本函数只是两端的接线(jinja 全引擎挂账
/// serving 层)
pub fn load_tokenizer(
    dir: &Path,
    spec: &crate::tokenizer::TokenizerSpec,
) -> Result<crate::tokenizer::Tokenizer, ModelError> {
    // 2026-10-12 两参化(原恒用 0.8B 档):chat 前后缀是模型档事实 ——
    // 27B froggeric(thinking)与 0.8B 的注入面完全不同(AL 案根因之二)
    crate::tokenizer::Tokenizer::from_spec(dir, spec)
}

/// 3:1 周期(G,G,G,F)铺满 n 层(Qwen3.5 hybrid 惯例;
/// 24 层 → 18 GDN + 6 full,与 0.8B config.json 实测一致)
pub fn hybrid_3to1(n: usize) -> Vec<bool> {
    (0..n).map(|i| i % 4 == 3).collect()
}

/// Qwen3.5-0.8B 真实维度(M-e 灌真权重用;config.json 实测)
pub fn qwen3_5_0_8b() -> ModelSpec {
    ModelSpec {
        vocab: 248320,
        head_vocab: 248320,
        head_split: false,
        hidden: 1024,
        inter: 3584,
        dtype: crate::contract::Dtype::F16,
        full_heads: (8, 2, 256),
        gdn_heads: (16, 128, 16, 128),
        eps: 1e-6,
        layer_types: hybrid_3to1(24),
        layer_windows: vec![],
        mlp_act: crate::layers::mlp::MlpAct::Silu,
        qk_norm: true,
        head_gate: false,
        fused_qkv: false,
        alt_rope: None,
        tokenizer: crate::tokenizer::TokenizerSpec {
            eos_tokens: vec!["<|im_end|>", "<|endoftext|>"],
            chat: crate::tokenizer::ChatFormat {
                prefix: "<|im_start|>user\n".into(),
                // 默认(非思考)模式:模板预填空 think 块(tokenizer_config
                // chat_template add_generation_prompt 分支实证);缺它模型需
                // 自己生成空 think 块,greedy 会紧跟 eos 答空(2026-09-26 实测)。
                suffix: "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".into(),
                im_open: "<|im_start|>".into(),
                im_close: "<|im_end|>\n".into(),
                assistant_open: "<|im_start|>assistant\n".into(),
                think_prefill: "<think>\n\n</think>\n\n".into(),
            },
        },
        tied: true,
    }
}

/// Qwen3.8-27B 真实维度(2026-10-01;cyankiwi AWQ-INT4 检查点张量实测):
/// - full attention = **Qwen3Next 门控注意力**(vLLM qwen3_next.py 实证):
///   q_proj [12288, 5120] = q(24×256) ⊕ output_gate(24×256) per-head
///   [value|gate] 融合 —— owl Attention 层原生存(q_raw 2×Hq·HD 切分);
///   o_proj [5120, 6144] = 24×256 ✓;kv 4×256(k/v_proj [1024, 5120]);
/// - GDN:qk 16×128(in_proj_qkv [10240, 5120] = 2048+2048+6144)/
///   v 48×128(in_proj_z [6144, 5120]);
/// - 64 层 3:1 hybrid(i%4==3 为 full);vocab 248320 不 tied;
/// - rope:theta 1e7 + partial 0.25(rotary dim 64)与 0.8B 同。
pub fn qwen3_8_27b() -> ModelSpec {
    ModelSpec {
        vocab: 248320,
        head_vocab: 248320,
        head_split: false,
        hidden: 5120,
        inter: 17408,
        dtype: crate::contract::Dtype::F16,
        full_heads: (24, 4, 256),
        gdn_heads: (16, 128, 48, 128),
        eps: 1e-6,
        layer_types: hybrid_3to1(64),
        layer_windows: vec![],
        mlp_act: crate::layers::mlp::MlpAct::Silu,
        qk_norm: true,
        head_gate: false,
        fused_qkv: false,
        alt_rope: None,
        tokenizer: crate::tokenizer::TokenizerSpec {
            eos_tokens: vec!["<|im_end|>", "<|endoftext|>"],
            chat: crate::tokenizer::ChatFormat {
                // 27B(froggeric v22.5,thinking 模型)正确注入形态:
                // jinja add_generation_prompt 渲染实证(2026-10-12 AL 案)——
                // ① system 段 = reasoning effort 注入(模板默认 medium);
                // ② suffix 开 <think> 不预填空块(空块 = 非思考调法,模型
                //    在错误上下文生成 → 输出退化 + DFlash AL 1.45 vs vLLM 2.61)
                prefix: "<|im_start|>system\nReasoning effort is set to medium. Think through the task at a moderate depth: cover the key steps and verify the result, but keep the reasoning concise.<|im_end|>\n<|im_start|>user\n".into(),
                suffix: "<|im_end|>\n<|im_start|>assistant\n<think>\n".into(),
                im_open: "<|im_start|>".into(),
                im_close: "<|im_end|>\n".into(),
                assistant_open: "<|im_start|>assistant\n".into(),
                think_prefill: "<think>\n".into(),
            },
        },
        tied: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// fc 臂自动识别（2026-12-17）：键优先、config.ignore 兜底，不许写死。
    #[test]
    fn draft_fc_arm_autodetect() {
        fn mk(tag: &str, index: Option<&str>, cfg: Option<&str>) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "owl-fc-arm-{}-{}-{}",
                tag,
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            std::fs::create_dir_all(&dir).expect("mkdir");
            if let Some(i) = index {
                std::fs::write(dir.join("model.safetensors.index.json"), i).expect("index");
            }
            if let Some(c) = cfg {
                std::fs::write(dir.join("config.json"), c).expect("config");
            }
            dir
        }
        let idx = |key: &str| format!(r#"{{"weight_map":{{"{key}":"m-00001.safetensors"}}}}"#);

        // ① 键 = fc.weight ⇒ 16-bit
        let d = mk(
            "f16",
            Some(&idx("model.language_model.layers.0.fc.weight")),
            None,
        );
        assert!(!draft_fc_quantized(&d), "fc.weight ⇒ F16T");
        assert!(draft_fc_evidence(&d).contains("fc.weight"));
        // ② 键 = fc.weight_packed ⇒ 量化
        let d = mk(
            "q",
            Some(&idx("model.language_model.layers.0.fc.weight_packed")),
            None,
        );
        assert!(draft_fc_quantized(&d), "fc.weight_packed ⇒ Q");
        // ③ 键 = fc.qweight ⇒ 量化（旧变体）
        let d = mk(
            "qw",
            Some(&idx("model.language_model.layers.0.fc.qweight")),
            None,
        );
        assert!(draft_fc_quantized(&d));
        // ④ 读不到键 ⇒ 退回 config.ignore（`re:.*\.fc$` ⇒ 16-bit）
        let d = mk(
            "cfg",
            None,
            // JSON 里反斜杠要双写（`\.` ⇒ 字符串 `\.`），否则 JSON 非法 → 兜底成量化
            Some(r#"{"quantization_config":{"ignore":["re:.*\\.fc$"]}}"#),
        );
        assert!(!draft_fc_quantized(&d), "ignore 命中 ⇒ F16T（旧判据兜底）");
        // ④-b 真实形态：**单文件 + 裸键**（无层前缀）
        let d = mk("bare-f16", Some(&idx("fc.weight")), None);
        assert!(!draft_fc_quantized(&d), "裸键 fc.weight ⇒ F16T");
        let d = mk("bare-q", Some(&idx("fc.qweight")), None);
        assert!(draft_fc_quantized(&d), "裸键 fc.qweight ⇒ Q");
        // ⑤ 都读不到 ⇒ 保守视为量化（与旧行为一致，不静默改档）
        let d = mk("none", None, None);
        assert!(draft_fc_quantized(&d));
    }
    use crate::contract::{DeviceClient, ModelError};
    use crate::formats::load::{load_from_dir, manifest_mem_ledger, LoadOpts};
    use crate::model::Model;
    use crate::module::{ForwardCtx, Module};
    use crate::tensor::Dtype;
    use crate::testkit::{f32b, manifest_dir};
    use crate::TensorOps;
    use owl_macros::owl_test;
    use std::collections::HashMap;

    /// 0.8B 整装(测试路;与 engine/loader.rs 同构:声明 → 通用入口)
    async fn load_0_8b<D: crate::contract::DeviceClient>(
        dir: &Path,
        face: &mut D,
    ) -> Result<Model, ModelError> {
        let spec = qwen3_5_0_8b();
        let model = Model::new(
            &spec,
            Qwen35Convention::new("model.language_model"),
            crate::module::QuantPlan::F16,
            crate::module::QuantPlan::F16,
        )
        .expect("Model::new");
        let opts = LoadOpts::plain(spec.dtype);
        // 逐键分相账:旋钮归 `[load] debug_tap`(生产入口按配置落;本 helper 不读 env)
        load_from_dir(dir, face, &model, opts).await?;
        Ok(model)
    }

    /// DFlash2 草稿整装(测试路;device_repack 可覆写 = A/B 门)
    async fn load_dflash2_draft<D: crate::contract::DeviceClient>(
        dir: &Path,
        face: &mut D,
        kv_dt: crate::contract::Dtype,
        device_repack: Option<bool>,
    ) -> Result<
        (
            crate::layers::dflash2::DFlash2Draft,
            crate::module::LoadManifest,
        ),
        ModelError,
    > {
        let draft = dflash2_draft(dir, kv_dt)?;
        let opts = LoadOpts {
            // 与 `dflash2_draft` 的 dt 同一判据(草稿执行 dtype 单源)
            dtype: draft_exec_dt(),
            shard: 1,
            slice_id: 0,
            head_split: false,
            device_repack: Some(
                crate::module::RepackPath::resolve(device_repack, face.device_kernels())
                    .is_device(),
            ),
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            dump: false,
            // 草稿档恒走块型原样装载(解量化源只服务 MTP 头)
            gguf_dequant: false,
        };
        let manifest = load_from_dir(dir, face, &draft, opts).await?;
        manifest_mem_ledger(&manifest, "draft-mem");
        Ok((draft, manifest))
    }

    #[test]
    fn hybrid_3to1_matches_config() {
        let lt = hybrid_3to1(24);
        assert_eq!(lt.len(), 24);
        assert_eq!(lt.iter().filter(|&&f| f).count(), 6, "6 full 层");
        assert_eq!(lt.iter().filter(|&&f| !f).count(), 18, "18 GDN 层");
        assert!(lt[3] && lt[7] && lt[23], "full 层落在 i%4==3");
        let s = qwen3_5_0_8b();
        assert_eq!(s.layer_types, lt);
        assert_eq!(s.vocab, 248320);
    }

    /// DFlash2 草稿装载独立基准 + 设备重排逐 u32 对拍(2026-10-13 提速立案)
    ///
    /// **只装草稿**:不装主模型、不建图、不起服务器 —— 草稿装载路径的快速
    /// 迭代台。两件事:
    /// ① 生产姿势(设备重排 = GPU repack)装载计时(改前 CPU 两步
    ///    unpack+gather 66 张量 ≈ 24.6s);
    /// ② **真实草稿权重**上 CPU(host `pack_marlin_b_fused`)vs GPU
    ///    (`owl_ct_repack_u32`)重排 **逐 u32 一致** —— 接线正确性硬门。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_dflash2_draft_load_bench() {
        if !owl_shared::env_reader::flag("OWL_TEST_DEVICE") {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = owl_shared::testkit::resource("ckpt:dflash2") else {
            owl_shared::testkit::report::skip("ckpt:dflash2 未设");
            return;
        };
        let mut gpu = crate::testkit::gpu_client().await;

        // ① 生产姿势装载(设备重排臂)计时
        let t0 = std::time::Instant::now();
        let (draft_dev, manifest) = load_dflash2_draft(
            std::path::Path::new(&dir),
            &mut gpu,
            crate::contract::Dtype::BF16,
            Some(true),
        )
        .await
        .expect("草稿装载(设备重排)");
        eprintln!(
            "[draft-bench] 装载(设备重排) {:?};manifest {} 项",
            t0.elapsed(),
            manifest.entries().len()
        );

        // ② 逐位对拍:挑 3 个真实张量
        use crate::module::WeightSource as _;
        let src =
            crate::formats::w4a16::W4A16Source::open_dir(std::path::Path::new(&dir)).expect("源");
        let all: Vec<_> = manifest
            .entries()
            .iter()
            .filter(|e| e.key.ends_with(".packed_raw"))
            .cloned()
            .collect();
        // 抽样门(快):普通张量 2 个 + fc 列块 2 个(覆盖两条派生路);
        // 全量 40 项对拍走 OWL_DRAFT_AB=1(慢,~60s)
        let picks: Vec<_> = if owl_shared::env_reader::flag("OWL_DRAFT_AB") {
            all.clone()
        } else {
            let mut v: Vec<_> = all.iter().take(2).cloned().collect();
            v.extend(
                all.iter()
                    .filter(|e| e.key.starts_with("fc_"))
                    .take(2)
                    .cloned(),
            );
            v
        };
        assert!(
            !picks.is_empty(),
            "manifest 里应有 .packed_raw 条目(设备重排臂)"
        );
        eprintln!("[draft-bench] 逐位对拍 {} 项设备重排张量", picks.len());
        let mut checked = 0usize;
        for e in &picks {
            let base = e.key.strip_suffix(".packed_raw").expect("后缀");
            let rows = e.shape[0];
            let cols = e.shape[1];
            let k = cols * 8;
            // CPU 参考:原始 packed → host fused 重排
            let mut ph = vec![0u8; rows * cols * 4];
            src.convert_chunk_into_bytes(&e.key, 0, rows * cols, &mut ph, Dtype::U32)
                .expect("源")
                .expect("源取 packed_raw");
            let p32: Vec<i32> = ph
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let idx = owl_kernels::family::marlin::repack::marlin_fused_indices(k, rows);
            let mut b_ref: Vec<i32> = Vec::new();
            owl_kernels::family::marlin::repack::pack_marlin_b_fused(
                &p32,
                &idx,
                rows * k / 8,
                &mut b_ref,
            );
            // 引擎旧路(gather 两步)vs 新路(fused 单遍)对拍 —— 若此处不等,
            // 则“字节对拍”的参考选错了(旧路才是生产基线)
            let idx_g = owl_kernels::family::marlin::repack::marlin_gather_indices(k, rows);
            let mut q_buf: Vec<u8> = Vec::new();
            owl_kernels::family::marlin::repack::unpack_nibbles_into(&p32, rows, k, &mut q_buf);
            let mut b_g: Vec<i32> = Vec::new();
            owl_kernels::family::marlin::repack::pack_marlin_b_gather_into(
                &q_buf,
                &idx_g,
                rows * k / 8,
                &mut b_g,
            );
            let d_gf = b_g.iter().zip(b_ref.iter()).filter(|(a, b)| a != b).count();
            eprintln!(
                "[draft-bench] {base}: host gather-vs-fused 差 {d_gf}/{}",
                b_ref.len()
            );
            // GPU 臂:上传原始 packed → owl_ct_repack_u32 → 回读
            let raw = owl_iface::htod!(gpu, Dtype::U32, &vec![rows, cols], &ph)
                .await
                .expect("htod raw");
            let out_b = owl_iface::alloc_uninit!(gpu, Dtype::U32, rows * k / 8)
                .await
                .expect("alloc out");
            let env = gpu.op_env().expect("GPU env");
            let pick = owl_kernels::driver::resolve(owl_kernels::driver::OpReq {
                op: owl_kernels::driver::load::CT_REPACK,
                env: &env,
                dt: owl_kernels::driver::DType::U32,
                shapes: &[vec![rows, cols]],
                aux: &[],
                scalars: &[],
            });
            let msg = crate::contract::LaunchMsg {
                kernel: crate::contract::KernelSource {
                    name: pick.name.to_string(),
                    source: crate::kernel::source(pick.name).to_string(),
                },
                args: vec![
                    crate::contract::Arg::block(raw.id, crate::contract::Dtype::U32, 2), // ct packed [rows, cols]
                    crate::contract::Arg::U64(rows as u64),
                    crate::contract::Arg::U64(cols as u64),
                    // ct_repack out = marlin B [k/16, rows*2] U32
                    crate::contract::Arg::block(out_b.id, Dtype::U32, 2),
                ],
                grid: pick.shape.grid,
                block: pick.shape.block,
                shared_mem: pick.shape.smem,
                out_elems: rows * k / 8,
            };
            gpu.launch(msg).await.expect("CtRepack launch");
            gpu.sync().await.expect("sync");
            let mut gbuf = vec![0u8; rows * k / 8 * 4];
            gpu.dtoh(&out_b, &mut gbuf).await.expect("dtoh");
            let mut bad = 0usize;
            for (i, w) in gbuf.chunks_exact(4).enumerate() {
                if i32::from_le_bytes([w[0], w[1], w[2], w[3]]) != b_ref[i] {
                    bad += 1;
                }
            }
            eprintln!(
                "[draft-bench] {base}: {rows}x{cols} CPU-vs-GPU 坏字 {bad}/{}",
                b_ref.len()
            );
            assert_eq!(bad, 0, "{base}: 设备重排与 host fused 不逐位一致");
            checked += 1;
        }
        eprintln!("[draft-bench] 逐位对拍完成 {checked} 项,全绿");

        // ③ 行为对拍:CPU 臂 vs 设备臂,同一 taps 的草稿 memory 输出逐位一致
        // 设备臂输出**先算**(排除两次装载互相干扰的假象)
        let mk0 = |k: f32| -> Vec<u8> {
            vec![0.01 * k; 2 * 5120]
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect()
        };
        let fctx0 = ForwardCtx::minimal(2);
        let taps_d0: Vec<TensorOps> = (0..5)
            .map(|i| TensorOps::from_host(Dtype::F16, vec![2, 5120], &mk0(i as f32 + 1.0)))
            .collect();
        let mem_d0 = draft_dev.project_memory(&taps_d0, &fctx0);
        // 收割口径 = 声明(草稿档恒 BF16 ⇒ mem 是 BF16 块;用 harvest_f16
        // 等于把 bf16 位型按 f16 读 = 假幅度错,立案 §P 同坑)
        let got_d0 = crate::testkit::harvest_bf16(&mut gpu, &mem_d0).await;
        eprintln!(
            "[draft-bench] 设备臂 memory 前 4 值 = {:?}",
            &got_d0[..4.min(got_d0.len())]
        );
        if !owl_shared::env_reader::flag("OWL_DRAFT_AB") {
            eprintln!("[draft-bench] (CPU 臂行为对拍跳过;OWL_DRAFT_AB=1 开启)");
            gpu.close().await.ok();
            return;
        }
        let t_cpu = std::time::Instant::now();
        let (draft_cpu, _m2) = load_dflash2_draft(
            std::path::Path::new(&dir),
            &mut gpu,
            crate::contract::Dtype::BF16,
            Some(false),
        )
        .await
        .expect("草稿装载(CPU 臂)");
        eprintln!("[draft-bench] CPU 臂装载(对照) {:?}", t_cpu.elapsed());
        let mk = |k: f32| -> Vec<u8> {
            vec![0.01 * k; 2 * 5120]
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect()
        };
        let taps_d: Vec<TensorOps> = (0..5)
            .map(|i| TensorOps::from_host(Dtype::F16, vec![2, 5120], &mk(i as f32 + 1.0)))
            .collect();
        let taps_c: Vec<TensorOps> = (0..5)
            .map(|i| TensorOps::from_host(Dtype::F16, vec![2, 5120], &mk(i as f32 + 1.0)))
            .collect();
        let fctx = ForwardCtx::minimal(2);
        let mem_d = draft_dev.project_memory(&taps_d, &fctx);
        let got_d = crate::testkit::harvest_bf16(&mut gpu, &mem_d).await;
        let mem_c = draft_cpu.project_memory(&taps_c, &fctx);
        let got_c = crate::testkit::harvest_bf16(&mut gpu, &mem_c).await;
        let d_bad = got_d
            .iter()
            .zip(got_c.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let d_bad0 = got_d0
            .iter()
            .zip(got_c.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "[draft-bench] 设备臂(先算)vs CPU 臂 差 {d_bad0}/{}",
            got_c.len()
        );
        eprintln!(
            "[draft-bench] CPU 臂 memory 前 4 值 = {:?}",
            &got_c[..4.min(got_c.len())]
        );
        eprintln!(
            "[draft-bench] memory 输出 CPU-vs-DEV 差 {d_bad}/{}",
            got_c.len()
        );
        assert_eq!(d_bad, 0, "草稿 memory 输出两臂不一致(设备重排臂行为错)");

        // ③ scales 对拍:CPU 臂 vs 设备臂的 .scales 字节(唯一未被 ② 覆盖的量)
        let src_cpu = crate::formats::w4a16::W4A16Source::open_dir(std::path::Path::new(&dir))
            .expect("源 cpu");
        src_cpu.set_device_repack(false);
        let src_dev = crate::formats::w4a16::W4A16Source::open_dir(std::path::Path::new(&dir))
            .expect("源 dev");
        src_dev.set_device_repack(true);
        let scale_picks: Vec<_> = manifest
            .entries()
            .iter()
            .filter(|e| e.key.ends_with(".scales"))
            .take(4)
            .cloned()
            .collect();
        for e in &scale_picks {
            let elems: usize = e.shape.iter().product();
            let mut a = vec![0u8; elems * 2];
            let mut b = vec![0u8; elems * 2];
            let ok_a = src_cpu
                .convert_chunk_into_bytes(&e.key, 0, elems, &mut a, Dtype::F16)
                .expect("源")
                .is_some();
            let ok_b = src_dev
                .convert_chunk_into_bytes(&e.key, 0, elems, &mut b, Dtype::F16)
                .expect("源")
                .is_some();
            let bad = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            eprintln!(
                "[draft-bench] {}: scales CPU-vs-DEV 差 {bad}/{} (取到 {ok_a}/{ok_b})",
                e.key,
                elems * 2
            );
            assert_eq!(bad, 0, "{}: scales 两臂不一致", e.key);
        }
        gpu.close().await.ok();
    }

    /// 键名约定 vs 检查点实测(488 张量逐键核对过的样例)
    #[test]
    fn convention_matches_checkpoint() {
        let c = Qwen35Convention::new("model.language_model");
        // GDN 层(linear_attn 子前缀)
        assert_eq!(
            c.layer_key(0, "in_proj_qkvz"),
            "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight"
        );
        assert_eq!(
            c.layer_key(0, "conv1d"),
            "model.language_model.layers.0.linear_attn.conv1d.weight"
        );
        assert_eq!(
            c.layer_key(0, "norm"),
            "model.language_model.layers.0.linear_attn.norm.weight"
        );
        // 裸键特例(无 .weight)
        assert_eq!(
            c.layer_key(0, "A_log"),
            "model.language_model.layers.0.linear_attn.A_log"
        );
        assert_eq!(
            c.layer_key(0, "dt_bias"),
            "model.language_model.layers.0.linear_attn.dt_bias"
        );
        // Full 层(self_attn 子前缀)
        assert_eq!(
            c.layer_key(3, "q_proj"),
            "model.language_model.layers.3.self_attn.q_proj.weight"
        );
        // mlp / 层共用件
        assert_eq!(
            c.layer_key(0, "gate_proj"),
            "model.language_model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            c.layer_key(5, "input_layernorm"),
            "model.language_model.layers.5.input_layernorm.weight"
        );
        // embed / final norm
        assert_eq!(
            c.embed_key("weight"),
            "model.language_model.embed_tokens.weight"
        );
        assert_eq!(c.norm_key("norm"), "model.language_model.norm.weight");
    }

    // ==================================================================
    // 真权重装载 + 两步 decode 冒烟(门控 OWL_TEST_DEVICE;数值基准
    // 对比 transformers/vLLM 挂账)
    // ==================================================================

    const VOCAB: usize = 248_320;
    const HKV: usize = 2;
    const HD: usize = 256;
    const SLOTS: usize = 4;

    async fn zero_block(
        client: &mut owl_cuda::GpuClient,
        n: usize,
        shape: Vec<usize>,
    ) -> TensorOps {
        let b = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![n], &f32b(&vec![0.0; n])).step(),
            client,
        )
        .await
        .expect("zero block");
        TensorOps::of_block(b.id, Dtype::F32, shape)
    }

    /// f16 清零块(F5:KV cache;2B/元素)
    async fn zero_block_f16(
        client: &mut owl_cuda::GpuClient,
        n: usize,
        shape: Vec<usize>,
    ) -> TensorOps {
        let b = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F16, vec![n], &vec![0u8; n * 2]).step(),
            client,
        )
        .await
        .expect("zero block f16");
        TensorOps::of_block(b.id, Dtype::F16, shape)
    }

    /// v2 decode scratch(**生产 decode 臂必需**;台账 §11.8):v1 分页核无
    /// kNHD 变体,拿它读 kNHD 池 = 静默读错(层侧已有 fail-fast 守卫)。
    /// `nparts = ceil(nb·page/512)` 与 engine StatePool 同式(PARTITION=512)。
    async fn v2_scratch(
        client: &mut owl_cuda::GpuClient,
        hq: usize,
        hd: usize,
        nb: usize,
        page: usize,
    ) -> crate::module::AttnV2Scratch {
        let nparts = (nb * page).div_ceil(512);
        crate::module::AttnV2Scratch {
            exp_sums: zero_block(client, hq * nparts, vec![1, hq * nparts]).await,
            max_logits: zero_block(client, hq * nparts, vec![1, hq * nparts]).await,
            tmp_out: zero_block_f16(client, hq * nparts * hd, vec![hq * nparts * hd]).await,
            nparts,
            seqs: 1,
        }
    }

    /// decode ctx 装配**生产面**(v2 scratch + qkv 融合插池;与 engine
    /// 发射同构)。README:只动 attn 面 —— GDN 档不在本工单范围。
    fn prod_decode_attn(ctx: &mut ForwardCtx, scratch: &crate::module::AttnV2Scratch) {
        ctx.attn_v2 = Some(scratch.clone());
        ctx.env.attn.qkv_fuse = true;
    }

    /// CPU face 真权重装载(非门控;验源/约定/内存,不验 CUDA)
    #[tokio::test]
    async fn cpu_real_weights_load() {
        let dir = manifest_dir().join("assets/Qwen3.5-0.8B");
        let mut face = owl_cpu::CpuFace::new();
        let model = load_0_8b(&dir, &mut face).await.expect("load_0_8b(CPU)");
        assert_eq!(model.layers.len(), 24);
        assert!(model.embed.is_loaded() && model.norm.is_loaded());
    }

    /// 诊断(tap 单遍):真模型逐层 hidden rms 曲线(定位 step1 塌零层)。
    /// 整模单树单遍归约,StatsTap 只看层根 tag —— 零重放,状态每步只推进
    /// 一次(旧逐层 harvest 重放污染读数,已废;interpreter-tap.md §一)。
    #[tokio::test]
    async fn gpu_model_step_diag() -> Result<(), crate::contract::ModelError> {
        use crate::layers::qwen35::gdn::GdnBuffers;
        use crate::layers::rope::Rope;
        use crate::module::KvBuffers;

        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return Ok(());
        }
        let dir = manifest_dir().join("assets/Qwen3.5-0.8B");
        let mut gpu = crate::testkit::gpu_client().await;
        let model = load_0_8b(&dir, &mut gpu).await?;
        eprintln!("[diag] loaded");
        let rp = Rope::new(262_144, 256, 64, 10_000_000.0)?;
        // ⚠️ 表 dtype 必须与生产同档(F16):`owl_qknorm_rope_kv_insert_f16_*`
        // 契约声明 cos_t/sin_t = F16(旧 `Default::default()` = F32 ⇒ 准入门拒)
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
        .await?;

        let (kvs_n, gdns_n) = (6usize, 18usize);
        let mut mk_kvs = Vec::new();
        let mut mk_gdns = Vec::new();
        let bt_data: Vec<u8> = [0.0f32].iter().flat_map(|f| f.to_le_bytes()).collect();
        let bt0 = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![1, 1], &bt_data).step(),
            &mut gpu,
        )
        .await
        .expect("恒等块表");
        for _ in 0..kvs_n {
            mk_kvs.push(KvBuffers {
                k_cache: zero_block_f16(&mut gpu, 2 * 256 * 32, vec![1, 2, 256 / 8, 32, 8]).await,
                v_cache: zero_block_f16(&mut gpu, 2 * 256 * 32, vec![1, 2, 256, 32]).await,
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                block_tables: TensorOps::of_block(bt0.id, Dtype::F32, vec![1, 1]),

                int8: None,
            });
        }
        for _ in 0..gdns_n {
            mk_gdns.push(GdnBuffers {
                conv_q: zero_block(&mut gpu, SLOTS * 2048 * 3, vec![SLOTS, 2048, 3]).await,
                conv_k: zero_block(&mut gpu, SLOTS * 2048 * 3, vec![SLOTS, 2048, 3]).await,
                conv_v: zero_block(&mut gpu, SLOTS * 2048 * 3, vec![SLOTS, 2048, 3]).await,
                rec: zero_block(&mut gpu, SLOTS * 16 * 128 * 128, vec![SLOTS, 16, 128, 128]).await,
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
            });
        }
        let kvs = mk_kvs;
        let gdns = mk_gdns;
        // 生产 decode 面(v2 scratch + qkv 融合;台账 §11.8)
        let scratch = v2_scratch(&mut gpu, 8, 256, 1, 32).await;

        // (装载即校验已有专测 gpu_vram_manifest_checksum;此处二次装载
        //  在 f16 时代 = F32 ctx 污染权重 + 双倍耗时,F5-2 删)
        let steps = [
            (985.0f32, 0.0f32, 0.0f32, 1.0f32),
            (4123.0, 1.0, 1.0, 2.0f32),
        ];
        // 引用重读探针(竞速判决):记录层根块引用与 dtype,步终 sync 后
        // 重读 —— 窗口内读零 + 步终读非零 = D2H 流与 COMPUTE 流无同步的
        // 竞速读。字节口径随 dtype 推导,禁硬编码(×4/×2 均为雷)
        struct RefProbe {
            refs: Vec<(String, crate::contract::Bytes, usize, Dtype)>,
        }
        impl crate::interpreters::Tap for RefProbe {
            fn on_node(
                &mut self,
                ev: &crate::interpreters::NodeEvent<'_>,
            ) -> crate::interpreters::Want {
                if let Some(t) = ev.tag {
                    let elems: usize = ev.shape.iter().product();
                    self.refs.push((
                        t.to_string(),
                        crate::contract::Bytes::new(
                            ev.out.block_id,
                            elems,
                            ev.dtype,
                            ev.shape.len() as u8,
                        ),
                        elems,
                        ev.dtype,
                    ));
                }
                crate::interpreters::Want::Quiet
            }
        }
        let mut probe = RefProbe { refs: Vec::new() };
        for (si, &(id, pos, slot, kv_len)) in steps.iter().enumerate() {
            eprintln!("[diag] === step{si} (pos {pos} slot {slot} kv_len {kv_len}) ===");
            let ids = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[id]));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[pos]));
            let kvs_step: Vec<KvBuffers> = kvs
                .iter()
                .map(|kv| KvBuffers {
                    k_cache: kv.k_cache.clone(),
                    v_cache: kv.v_cache.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[kv_len])),
                    block_tables: kv.block_tables.clone(),

                    int8: None,
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdns
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot])),
                })
                .collect();
            let mut base_ctx = ForwardCtx::model_decode(1, &pos_t, &kvs_step, &rp, &gdns_step);
            prod_decode_attn(&mut base_ctx, &scratch);
            // ── 律 25(候选):带状态观测禁重放 —— 整模单树**单遍**归约,
            // tap 层根曲线代替旧逐层 harvest(旧法每层整链重放,GDN 状态
            // 被观测行为污染,读数不可信 —— interpreter-tap.md §一)。
            let tree = model.forward(&ids, &base_ctx); // embed→…→norm→logits,层根已打标
            let root = tree.step();
            // 步终判读:logits top-1(塌零 = top 落在 0 向量上)
            // 读回口径随声明链根 dtype 推导(f16 基线;禁硬编码)
            let logits_dt = root.dtype();
            let logits = {
                let mut curve = crate::interpreters::StatsTap::curve(si);
                let mut taps = crate::interpreters::observe::TapChain(&mut curve, &mut probe);
                crate::interpreters::eval_ops_tap(root, &mut gpu, &mut taps).await?
            };
            let mut buf = vec![0u8; model.vocab_size() * logits_dt.size_bytes()];
            gpu.dtoh(&logits, &mut buf).await?;
            let lh = crate::interpreters::eval::decode_host(logits_dt, &buf);
            let (ti, tv) = lh
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| {
                    if v > a.1 {
                        (i, v)
                    } else {
                        a
                    }
                });
            eprintln!("[diag]   step{si} top@{ti} logit={tv:.4}");
            // ── 竞速判决:三流 sync 后重读 L0 层根与 final_norm(窗口内读的同一块)──
            // 读回长度与解码均随块 dtype(RefProbe 记录),无硬编码
            gpu.sync().await?;
            for (tag, b, elems, dt) in &probe.refs {
                if !matches!(tag.as_str(), "L0.gdn" | "final_norm") {
                    continue;
                }
                let mut buf = vec![0u8; elems * dt.size_bytes()];
                gpu.dtoh(b, &mut buf).await?;
                let h = crate::interpreters::eval::decode_host(*dt, &buf);
                let rms = (h.iter().map(|v| v * v).sum::<f32>() / h.len() as f32).sqrt();
                eprintln!(
                    "[diag]   [sync后重读] {tag} rms={rms:.6} zeros={}",
                    h.iter().filter(|v| **v == 0.0).count()
                );
            }
            probe.refs.clear();
        }
        gpu.close().await?;
        Ok(())
    }

    /// ★ 核心校验:VRAM 块数据 vs 独立锚 逐位比较(门控 OWL_TEST_DEVICE)。
    /// 独立锚 = 自建文件读取(不经 SafeTensorsSource)+ 朴素 BF16 解码 +
    /// 朴素转置(不经 transpose_into_vec)—— 与被测装载链零共享。
    #[tokio::test]
    async fn gpu_vram_manifest_checksum() -> Result<(), crate::contract::ModelError> {
        use crate::module::Layout;
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return Ok(());
        }
        let dir = manifest_dir().join("assets/Qwen3.5-0.8B");
        let path = dir.join("model.safetensors-00001-of-00001.safetensors");

        // ── 独立锚:一次性自读文件 → 键 → (dtype, 字节区间视图)
        let raw_buf =
            owl_shared::file_loader::read(&path).map_err(|e| ModelError::Msg(format!("{e}")))?;
        let raw = std::sync::Arc::new(raw_buf);
        let st = safetensors::SafeTensors::deserialize(&raw)
            .map_err(|e| ModelError::Msg(format!("锚解析: {e}")))?;
        let mut anchor: HashMap<String, (safetensors::Dtype, usize, usize)> = HashMap::new();
        for (name, t) in st.iter() {
            let off = t.data().as_ptr() as usize - raw.as_ptr() as usize;
            anchor.insert(name.to_string(), (t.dtype(), off, t.data().len()));
        }
        let anchor_decode =
            |dtype: safetensors::Dtype, bytes: &[u8], out: &mut Vec<f32>| match dtype {
                safetensors::Dtype::F32 => {
                    out.clear();
                    out.extend(
                        bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                    );
                }
                safetensors::Dtype::BF16 => {
                    out.clear();
                    out.extend(
                        bytes.chunks_exact(2).map(|c| {
                            f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)
                        }),
                    );
                }
                _ => panic!("锚: 不支持的 dtype"),
            };

        // ── 装载(被测链;单次装载保留 manifest —— F5-2 前为重跑 load
        //    生成 manifest,双倍上传;F5-2 删)
        let mut gpu = crate::testkit::gpu_client().await;
        let model = Model::new(
            &qwen3_5_0_8b(),
            Qwen35Convention::new("model.language_model"),
            crate::module::QuantPlan::F16,
            crate::module::QuantPlan::F16,
        )
        .expect("Model::new");
        let manifest = {
            let src = crate::formats::safetensors::SafeTensorsSource::open_dir(&dir)?;
            let ctx = crate::module::LoaderCtx {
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
            };
            crate::interpreters::eval_load(&model, &mut gpu, &src, &ctx).await?
        };
        eprintln!("[chk] manifest {} 条", manifest.entries().len());

        // ── 逐条 dtoh 读回 + 朴素期望 + 逐位比较
        let mut bad = 0usize;
        for (i, e) in manifest.entries().iter().enumerate() {
            let n: usize = e.shape.iter().product();
            // 刀2:合并键锚 = 两子键解码行堆叠(检查点无合并条目)
            let merged_anchor: Option<Vec<f32>> = e
                .key
                .strip_suffix(".weight")
                .and_then(crate::formats::split_qkvz)
                .map(|(b1, b2)| {
                    let mut v = Vec::new();
                    for b in [format!("{b1}.weight"), format!("{b2}.weight")] {
                        let (dtype, off, nbytes) = anchor[&b];
                        let mut tmp = Vec::new();
                        anchor_decode(dtype, &raw[off..off + nbytes], &mut tmp);
                        v.extend(tmp);
                    }
                    v
                });
            let mut want = Vec::new();
            if let Some(v) = merged_anchor {
                want = v;
            } else {
                let (dtype, off, nbytes) = anchor[&e.key];
                let raw_slice = &raw[off..off + nbytes];
                anchor_decode(dtype, raw_slice, &mut want);
            }
            if e.layout == Layout::Transposed {
                // 源 [out, in] → 声明 [in, out]:朴素转置
                let (cols, rows) = (e.shape[0], e.shape[1]);
                let mut t = vec![0f32; n];
                for r in 0..rows {
                    for c in 0..cols {
                        t[c * rows + r] = want[r * cols + c];
                    }
                }
                want = t;
            }
            let esz = e.dtype.size_bytes();
            let mut got_bytes = vec![0u8; n * esz];
            gpu.dtoh(&e.block, &mut got_bytes).await?;
            // 期望链:锚 f32(含朴素转置)→ f16 位型(与装载链同一 half
            // 转换,位型应全等;f16 基线后块内字节 = f16)
            let mism = got_bytes
                .chunks_exact(esz)
                .zip(want.iter())
                .position(|(c, w)| {
                    let g = u16::from_le_bytes([c[0], c[1]]);
                    g != half::f16::from_f32(*w).to_bits()
                });
            match mism {
                None => {}
                Some(p) => {
                    bad += 1;
                    let g = half::f16::from_bits(u16::from_le_bytes([
                        got_bytes[p * 2],
                        got_bytes[p * 2 + 1],
                    ]));
                    eprintln!(
                        "[chk] ✗ #{i} {} 首个错位 {p}: gpu {g} vs 锚 f16({})",
                        e.key, want[p]
                    );
                }
            }
            if i % 100 == 0 {
                eprintln!("[chk] … {i}/{} 已核", manifest.entries().len());
            }
        }
        eprintln!("[chk] 完成: {} 条中 {bad} 条不符", manifest.entries().len());
        assert_eq!(bad, 0, "显存数据与独立锚逐位不一致");
        gpu.close().await?;
        Ok(())
    }

    /// ★ matmul 维度二分探针:同尺寸矩阵直调算子,host 参考逐元素对拍。
    /// 两种数据形态:from_host 叶子 / of_block 上传块(复刻 diag 场景)。
    #[tokio::test]
    async fn gpu_matmul_dim_probe() -> Result<(), crate::contract::ModelError> {
        use crate::contract::DeviceClient;
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return Ok(());
        }
        let mut gpu = crate::testkit::gpu_client().await;
        let cases: [(&str, usize, usize, usize); 5] = [
            ("fixture      m1-k6-n6", 1, 6, 6),
            ("k1024-n24   ", 1, 1024, 24),
            ("k1024-n384  ", 1, 1024, 384),
            ("k1024-n6144 ", 1, 1024, 6144),
            ("m4-k1024-n6144", 4, 1024, 6144),
        ];
        for (name, m, k, n) in cases {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.25).collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.125)
                .collect();

            // 形态一:from_host 叶子
            let a_t = TensorOps::from_host(Dtype::F32, vec![m, k], &f32b(&a));
            let b_t = TensorOps::from_host(Dtype::F32, vec![k, n], &f32b(&b));
            let got = crate::testkit::harvest(&mut gpu, &a_t.matmul(&b_t)).await;

            // host 参考(朴素)
            let mut want = vec![0f32; m * n];
            for i in 0..m {
                for p in 0..k {
                    let av = a[i * k + p];
                    for j in 0..n {
                        want[i * n + j] += av * b[p * n + j];
                    }
                }
            }
            let maxdiff = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            let zeros = got.iter().filter(|v| **v == 0.0).count();
            eprintln!(
                "[mm] {name} from_host : maxdiff={maxdiff:.6} zeros={zeros}/{}",
                got.len()
            );

            // 形态二:of_block 上传块(htod_f32 后以 Block 叶子引用)
            let sa = vec![m, k];
            let sb = vec![k, n];
            let ba = gpu.htod_f32(&sa, a.clone(), "testkit.ba").await?;
            let bb = gpu.htod_f32(&sb, b.clone(), "testkit.bb").await?;
            let a_b = TensorOps::of_block(ba.id, Dtype::F32, vec![m, k]);
            let b_b = TensorOps::of_block(bb.id, Dtype::F32, vec![k, n]);
            let got2 = crate::testkit::harvest(&mut gpu, &a_b.matmul(&b_b)).await;
            let maxdiff2 = got2
                .iter()
                .zip(&want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            let zeros2 = got2.iter().filter(|v| **v == 0.0).count();
            eprintln!(
                "[mm] {name} of_block  : maxdiff={maxdiff2:.6} zeros={zeros2}/{}",
                got2.len()
            );
            assert!(
                maxdiff < 1e-2 && maxdiff2 < 1e-2,
                "{name} matmul 错误: from_host {maxdiff} / of_block {maxdiff2}"
            );
        }
        gpu.close().await?;
        Ok(())
    }

    /// 批P5 真模型验收:0.8B prefill T=8 vs 8×decode 逐步(单序列语义:
    /// GDN 状态格恒 0,KV 行随 token 走)+ 生成冒烟(prefill 喂 prompt,
    /// greedy 4 步,tokenizer 解码打印)。
    /// ⚠️ KV 槽本测独立 8 槽(测试常量 SLOTS=4 是 smoke 的两步口径)。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_real_weights_prefill() {
        use crate::layers::qwen35::gdn::GdnBuffers;
        use crate::layers::rope::Rope;
        use crate::module::KvBuffers;
        // 门控补齐(2026-10-16 收尾):本测原无门 ⇒ 全量跑默认占 0 号卡
        // (本机 0 号常驻其他引擎 ⇒ OOM 假红);与邻居测同纪律。
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let dir = manifest_dir().join("assets/Qwen3.5-0.8B");
        let t_len = 2usize; // 两 token 判别
        let slots_n = 8usize;
        let mut gpu = crate::testkit::gpu_client().await;
        let model = load_0_8b(&dir, &mut gpu).await.expect("load_0_8b(真权重)");
        let rp = Rope::new(262_144, HD, 64, 10_000_000.0).expect("rope");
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
        .expect("rope 表(f16 正确姿势)");

        // 常驻缓冲 ×2 套(ref / prefill;KV 8 槽,GDN 状态格用 0)
        async fn mk(
            gpu: &mut owl_cuda::GpuClient,
            slots_n: usize,
            hd: usize,
            hkv: usize,
        ) -> (Vec<KvBuffers>, Vec<GdnBuffers>) {
            // paged 布局(页 32 = 层分派契约;恒等块表)
            let nb = slots_n.div_ceil(32);
            let kv_len = nb * hkv * hd * 32;
            let bt_data: Vec<u8> = (0..nb).flat_map(|i| (i as f32).to_le_bytes()).collect();
            let bt = crate::interpreters::eval_ops(
                TensorOps::from_host(Dtype::F32, vec![1, nb], &bt_data).step(),
                gpu,
            )
            .await
            .expect("恒等块表");
            let mut kvs = Vec::new();
            for _ in 0..6 {
                kvs.push(KvBuffers {
                    k_cache: zero_block_f16(gpu, kv_len, vec![nb, hkv, hd / 8, 32, 8]).await,
                    v_cache: zero_block_f16(gpu, kv_len, vec![nb, hkv, hd, 32]).await,
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                    block_tables: TensorOps::of_block(bt.id, Dtype::F32, vec![1, nb]),

                    int8: None,
                });
            }
            let mut gdns = Vec::new();
            for _ in 0..18 {
                gdns.push(GdnBuffers {
                    conv_q: zero_block(gpu, slots_n * 2048 * 3, vec![slots_n, 2048, 3]).await,
                    conv_k: zero_block(gpu, slots_n * 2048 * 3, vec![slots_n, 2048, 3]).await,
                    conv_v: zero_block(gpu, slots_n * 2048 * 3, vec![slots_n, 2048, 3]).await,
                    rec: zero_block(gpu, slots_n * 16 * 128 * 128, vec![slots_n, 16, 128, 128])
                        .await,
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                });
            }
            (kvs, gdns)
        }
        let (kvs_ref, gdns_ref) = mk(&mut gpu, slots_n, HD, HKV).await;
        let (kvs_pre, gdns_pre) = mk(&mut gpu, slots_n, HD, HKV).await;

        // prompt:8 token(合法 id;语义无关 —— 验的是路径等价)
        let prompt: Vec<f32> =
            [985.0, 4123.0, 711.0, 2023.0, 1546.0, 884.0, 3001.0, 4195.0].to_vec();

        // 参考臂 = **生产 decode 面**(v2 scratch + qkv 融合插池;与 engine
        // 发射同构)。⚠️ 此前本臂走 v1(`attn_v2 = None`)= 参考自身错:
        // v1 核只有 classic 实例化,读 kNHD 池 = 静态读错元素,实测差 2×
        // (台账 §11.8 定谳;层侧已加 fail-fast 守卫)。
        let scratch = v2_scratch(&mut gpu, 8, HD, 1, 32).await;

        // 参考:T 次 decode 步(单序列:gdn 恒 0,kv 行 = t)
        let mut ref_rows: Vec<Vec<f32>> = Vec::new();
        #[allow(clippy::needless_range_loop)]
        for t in 0..t_len {
            let ids = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[prompt[t]]));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32]));
            let kvs_step: Vec<KvBuffers> = kvs_ref
                .iter()
                .map(|kv| KvBuffers {
                    k_cache: kv.k_cache.clone(),
                    v_cache: kv.v_cache.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32 + 1.0])),
                    block_tables: kv.block_tables.clone(),

                    int8: None,
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdns_ref
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(1, &pos_t, &kvs_step, &rp, &gdns_step);
            prod_decode_attn(&mut ctx, &scratch);
            let logits = model.forward(&ids, &ctx);
            ref_rows.push(crate::testkit::harvest_f16(&mut gpu, &logits).await);
        }

        // 被测:一次 prefill T=t_len(与下方 ref_rows / pos_all / slots_all
        // 同口径 —— 2026-10-13 修:`vec![t_len]` 形状必须配 `prompt[..t_len]`
        // 数据,原直接传 8 元素 prompt → from_host 字节断言先炸(8≠32),
        // 测试根本跑不到自己的断言;注释里的 "T=8" 是更早版本的残留)
        let ids_all = TensorOps::from_host(Dtype::F32, vec![t_len], &f32b(&prompt[..t_len]));
        let pos_all = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &f32b(&(0..t_len).map(|t| t as f32).collect::<Vec<_>>()),
        );
        let slots_all = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &f32b(&(0..t_len).map(|t| t as f32).collect::<Vec<_>>()),
        );
        let lens_all = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &f32b(&(0..t_len).map(|t| t as f32 + 1.0).collect::<Vec<_>>()),
        );
        let gdn_slot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let ctx = ForwardCtx::model_prefill(
            t_len, &pos_all, &kvs_pre, &rp, &gdns_pre, &slots_all, &lens_all, &gdn_slot, None, 0,
            None,
        );
        let all = crate::testkit::harvest_f16(&mut gpu, &model.forward(&ids_all, &ctx)).await;

        // 池字节对账存档(统一契约 P2 诊断):kvs 全 knhd 化后 K 池差异 =
        // 1-2 ulp 浮序噪声(批量 NormRope+K0 vs 融合插池单次舍入),
        // V/K 逻辑一致;行0 独异、行1-7 全过 = 诊断史见工单 P2 挂账

        // 逐行等价(路径等价 = PF1a 契约):T 批 cuBLAS(m=8)vs 逐步
        // (m=1)核选型/浮序差 → 相对容差 5e-2 + top-1 逐行一致
        for t in 0..t_len {
            let row = &all[t * VOCAB..(t + 1) * VOCAB];
            for (i, (g, w)) in row.iter().zip(&ref_rows[t]).enumerate() {
                assert!(
                    (g - w).abs() <= 5e-2 * (1.0 + w.abs()),
                    "prefill 行{t}[{i}] {g} vs {w}"
                );
            }
            let (tp, tr) = (
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                        if *v > a.1 {
                            (i, *v)
                        } else {
                            a
                        }
                    })
                    .0,
                ref_rows[t]
                    .iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |a, (i, v)| {
                        if *v > a.1 {
                            (i, *v)
                        } else {
                            a
                        }
                    })
                    .0,
            );
            assert_eq!(tp, tr, "prefill 行{t} top-1 不一致: {tp} vs {tr}");
        }

        // 生成冒烟:prefill 喂 prompt → 末行 greedy → decode 4 步 → 文本打印
        // 测试档 = 27B(两参化;0.8B 档另有调用点)
        let tok = load_tokenizer(&dir, &qwen3_8_27b().tokenizer).expect("tokenizer");
        let mut gen_ids: Vec<u32> = Vec::new();
        let mut next = all[(t_len - 1) * VOCAB..t_len * VOCAB]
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
        for step in 0..4u32 {
            gen_ids.push(next);
            let t = t_len + step as usize;
            let ids1 = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[next as f32]));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32]));
            let kvs_step: Vec<KvBuffers> = kvs_pre
                .iter()
                .map(|kv| KvBuffers {
                    k_cache: kv.k_cache.clone(),
                    v_cache: kv.v_cache.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[t as f32 + 1.0])),
                    block_tables: kv.block_tables.clone(),

                    int8: None,
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdns_pre
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(1, &pos_t, &kvs_step, &rp, &gdns_step);
            prod_decode_attn(&mut ctx, &scratch);
            let logits = model.forward(&ids1, &ctx);
            let row = crate::testkit::harvest_f16(&mut gpu, &logits).await;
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
        let text = tok.decode(&gen_ids);
        eprintln!("[prefill-smoke] 生成: {text:?}");
        assert!(!text.is_empty(), "生成冒烟:非空");
        gpu.close().await.expect("关机");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_real_weights_smoke() {
        use crate::layers::qwen35::gdn::GdnBuffers;
        use crate::layers::rope::Rope;
        use crate::module::KvBuffers;
        // 门控恢复(2026-10-16 收尾):原注释掉 ⇒ 全量跑恒占 0 号卡
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let dir = manifest_dir().join("assets/Qwen3.5-0.8B");
        eprintln!("[smoke] boot server...");
        let mut gpu = crate::testkit::gpu_client().await;
        eprintln!("[smoke] booted; open safetensors...");
        // 实际字节量从文件取(禁硬编码口径 —— 3.9GB f32 是 f32 时代残留,
        // bf16 检查点 1.7GB,f16 装载后同为 1.7GB)
        let mut ckpt_bytes = 0u64;
        for e in owl_shared::file_loader::read_dir(&dir).expect("读目录") {
            let p = e.expect("dir entry").path();
            if p.extension().is_some_and(|x| x == "safetensors") {
                ckpt_bytes += p.metadata().expect("meta").len();
            }
        }
        let t_load = std::time::Instant::now();
        let model = load_0_8b(&dir, &mut gpu).await.expect("load_0_8b(真权重)");
        let dt = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[smoke] loaded 24 layers ({dt:.2}s,检查点 {:.2}GB → {:.2}GB/s)",
            ckpt_bytes as f64 / 1e9,
            ckpt_bytes as f64 / 1e9 / dt
        );
        assert_eq!(model.layers.len(), 24);
        assert_eq!(model.layers.iter().filter(|l| l.is_full()).count(), 6);

        // rope 表(theta 1e7 / partial 64 / max_pos 262144)
        let rp = Rope::new(262_144, HD, 64, 10_000_000.0).expect("rope");
        eprintln!("[smoke] rope 表...");
        // ⚠️ 表 dtype 必须随模型(F16):`LoaderCtx::default()` = F32 会让融合
        // 插池核(`const __half* cos_t`)读到 f32 位型 = 静默错值 —— 2026-10-15
        // L3 事实面门当场抓出(本测试此前从未编译过,故一直没暴露)
        crate::interpreters::eval_load(
            &rp,
            &mut gpu,
            &rp.tables(),
            &crate::module::LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("rope 表");
        eprintln!("[smoke] rope ok; 分配常驻缓冲...");

        // 常驻缓冲:6 full 层 KV + 18 gdn 层状态(真维度;全零起步)
        let nb = SLOTS.div_ceil(32); // paged 池(页 32 = 层分派契约)
        let kv_len = nb * HKV * HD * 32;
        let bt_data: Vec<u8> = (0..nb).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let bt = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![1, nb], &bt_data).step(),
            &mut gpu,
        )
        .await
        .expect("恒等块表");
        let kvs: Vec<KvBuffers> = {
            let mut v = Vec::new();
            for _ in 0..6 {
                v.push(KvBuffers {
                    // ⚠️ f16 池(KV/attn 核契约 = f16;原 f32 `zero_block`
                    // 让 v1 读半字 = 全零池 → 冒烟只证“不崩”不证“算对”)
                    k_cache: zero_block_f16(&mut gpu, kv_len, vec![nb, HKV, HD / 8, 32, 8]).await,
                    v_cache: zero_block_f16(&mut gpu, kv_len, vec![nb, HKV, HD, 32]).await,
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
                    block_tables: TensorOps::of_block(bt.id, Dtype::F32, vec![1, nb]),

                    int8: None,
                });
            }
            v
        };
        let key_dim = 2048;
        let gdns: Vec<GdnBuffers> = {
            let mut v = Vec::new();
            for _ in 0..18 {
                v.push(GdnBuffers {
                    conv_q: zero_block(&mut gpu, SLOTS * key_dim * 3, vec![SLOTS, key_dim, 3])
                        .await,
                    conv_k: zero_block(&mut gpu, SLOTS * key_dim * 3, vec![SLOTS, key_dim, 3])
                        .await,
                    conv_v: zero_block(&mut gpu, SLOTS * key_dim * 3, vec![SLOTS, key_dim, 3])
                        .await,
                    rec: zero_block(&mut gpu, SLOTS * 16 * 128 * 128, vec![SLOTS, 16, 128, 128])
                        .await,
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                });
            }
            v
        };

        eprintln!("[smoke] buffers ok; 两步 decode...");
        // 生产 decode 面(v2 scratch + qkv 融合;台账 §11.8:v1 臂无 kNHD
        // 变体,层侧已加 fail-fast 守卫)
        let scratch = v2_scratch(&mut gpu, 8, HD, nb, 32).await;
        // 两步 decode(tokenizer 未接,任意合法 id;验证数值健康与状态推进)
        let steps = [(985.0f32, 0.0f32, 0.0f32, 1.0f32), (4123.0, 1.0, 1.0, 2.0)];
        let mut prev_top: Option<usize> = None;
        for (si, &(id, pos, slot, kv_len)) in steps.iter().enumerate() {
            let ids = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[id]));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[pos]));
            let kvs_step: Vec<KvBuffers> = kvs
                .iter()
                .map(|kv| KvBuffers {
                    k_cache: kv.k_cache.clone(),
                    v_cache: kv.v_cache.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot])),
                    kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[kv_len])),
                    block_tables: kv.block_tables.clone(),

                    int8: None,
                })
                .collect();
            let gdns_step: Vec<GdnBuffers> = gdns
                .iter()
                .map(|g| GdnBuffers {
                    conv_q: g.conv_q.clone(),
                    conv_k: g.conv_k.clone(),
                    conv_v: g.conv_v.clone(),
                    rec: g.rec.clone(),
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot])),
                })
                .collect();
            let mut ctx = ForwardCtx::model_decode(1, &pos_t, &kvs_step, &rp, &gdns_step);
            prod_decode_attn(&mut ctx, &scratch);
            let logits = model.forward(&ids, &ctx);
            assert_eq!(logits.shape(), &[1, VOCAB]);
            // f16 logits(F5 整模切换):harvest_f16 解码回 f32(top 判读口径不变)
            let got = crate::testkit::harvest_f16(&mut gpu, &logits).await;
            assert!(
                got.iter().all(|v| v.is_finite()),
                "step{si} logits 应全有限"
            );
            let top = (0..VOCAB)
                .max_by(|&a, &b| got[a].abs().total_cmp(&got[b].abs()))
                .unwrap();
            println!(
                "  [smoke] step{si}: id {id} → top@{top} (logit {:.4})",
                got[top]
            );
            if let Some(p) = prev_top {
                assert_ne!(p, top, "两步状态应推进(top1 不应不变)");
            }
            prev_top = Some(top);
        }
        gpu.close().await.expect("关机");
    }
    /// E5-DF1 验收:DFlash2 检查点装载(81 键)+ fc 采样对拍 +
    /// encode/selector 真几何冒烟。门控 OWL_TEST_DEVICE + ckpt:dflash2
    /// (z-lab/Qwen3.8-27B-DFlash2 目录)。
    #[owl_test(gpu)]
    async fn gpu_dflash2_27b_loads_and_smokes() {
        let Some(dir) = owl_shared::testkit::resource("ckpt:dflash2") else {
            owl_shared::testkit::report::skip("ckpt:dflash2 未设(DFlash2 检查点目录)");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let mut gpu = crate::testkit::gpu_client().await;
        let (draft, manifest) =
            load_dflash2_draft(dir, &mut gpu, crate::contract::Dtype::BF16, None)
                .await
                .expect("DFlash2 装载");
        assert_eq!(draft.hidden(), 5120);

        // 键集断言:BF16 = 81 键;W4A16 = 量化三槽 × 41 线性 + passthrough
        let keys: Vec<String> = manifest.entries().iter().map(|e| e.key.clone()).collect();
        // 量化判据须认**两臂键名**:CPU 重排臂 = `.qweight`,设备重排臂 =
        // `.packed_raw`(2026-10-16 收尾:原判据只认 `.qweight` ⇒ 设备臂
        // 被误判成 BF16 族,撞 81 键断言 = 假红;两臂同门)
        let is_q = keys
            .iter()
            .any(|k| k.ends_with(".qweight") || k.ends_with(".packed_raw"));
        if is_q {
            assert!(
                keys.len() > 120 && keys.len() < 260,
                "W4A16 键数异常 {}",
                keys.len()
            );
        } else {
            assert_eq!(keys.len(), 81, "键数实际 {}", keys.len());
        }
        if is_q {
            for expect in [
                "fc_4.scales",
                "hidden_norm.weight",
                "norm.weight",
                "candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
                "layers.0.attention_conv.base_kernel",
                "layers.4.self_attn.k_norm.weight",
            ] {
                assert!(keys.iter().any(|k| k == expect), "缺键 {expect}");
            }
            // 量化线性主键:两臂命名二选一(CPU `.qweight` / 设备 `.packed_raw`)
            for base in [
                "fc_0",
                "layers.0.self_attn.q_proj",
                "layers.4.mlp.down_proj",
            ] {
                let cpu = format!("{base}.qweight");
                let dev = format!("{base}.packed_raw");
                assert!(
                    keys.iter().any(|k| k == &cpu || k == &dev),
                    "缺键 {cpu} / {dev}"
                );
            }
        } else {
            for expect in [
                "fc.weight",
                "hidden_norm.weight",
                "norm.weight",
                "candidate_selector.hidden_projection.weight",
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
                "layers.0.attention_conv.base_kernel",
                "layers.4.mlp_conv.kernel_projection.weight",
                "layers.4.self_attn.k_norm.weight",
                "layers.4.mlp.down_proj.weight",
            ] {
                assert!(keys.iter().any(|k| k == expect), "缺键 {expect}");
            }
        }

        // fc 采样对拍:y[o] = Σ_k tap[k]·W[o][k](W [5120, 25600] 行主序;
        // 采样 8 个输出元全量内积 —— 免 262M 全量 MAC)
        use crate::module::WeightSource;
        // host 参考:fc 反量化值(W4A16Source 反量化臂;BF16 源同键直读)
        let src = crate::formats::w4a16::W4A16Source::open_dir(dir).unwrap();
        let w_fc = src
            .dequant_linear("fc")
            .expect("源")
            .expect("fc 源(反量化)");
        let hn = src.take("hidden_norm.weight").expect("源").expect("hn 源");
        let fan = 5 * 5120usize;
        let (hidden_d, row_n) = (5120usize, 5120usize);
        let row: Vec<f32> = (0..row_n)
            .map(|i| half::f16::from_f32(((i as f32) * 0.13).sin() * 0.4).to_f32())
            .collect();
        let row_t = crate::TensorOps::from_host(
            crate::contract::Dtype::F16,
            vec![1, row_n],
            &row.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let ctx = crate::module::ForwardCtx::minimal(1);
        let mem = draft.project_memory(
            &[
                row_t.clone(),
                row_t.clone(),
                row_t.clone(),
                row_t.clone(),
                row_t.clone(),
            ],
            &ctx,
        );
        // **收割口径 = 张量声明**(2026-10-17 定谳 §P/§R):本档 opts.dtype=BF16
        // ⇒ memory 是 **BF16** 块;此前用 `harvest_f16` 收割 = 把 bf16 位型按
        // f16 读(同指数域、仅尾数截断 ⇒ **随量级漂移的 ~2× 假幅度错**,
        // cos≈0.85、比值 0.48~0.85)。§P 追了一整轮的“尺度按错格式读”全是
        // 它的伪影:探针(同 tap 同权)实测设备侧 fc 逐 tap cos=1.0000、
        // |d|/|h|=1.000,norm 逐点相等 —— 设备无罪。
        assert_eq!(
            mem.dtype,
            crate::contract::Dtype::BF16,
            "草稿 memory 档 = bf16"
        );
        let got = crate::testkit::harvest_bf16(&mut gpu, &mem).await;
        let r16 = |x: f32| half::f16::from_f32(x).to_f32();
        let bn = |x: f32| half::bf16::from_f32(x).to_f32();
        // 完整行 host 重建(1 行 fc = 131M MAC;debug 逐元素循环偏慢属预期)
        // 激活 = **bf16 铸后的 row**(设备侧 bf16 档 = taps→bf16;参照同口径)
        let mut fc_out = vec![0f32; hidden_d];
        for (o, out) in fc_out.iter_mut().enumerate() {
            // 五 taps 恒等 → y[o] = Σ_{j<fan} row[j % 5120]·W[o][j](全列块)
            let mut acc = 0f32;
            for j in 0..fan {
                acc += bn(row[j % row_n]) * r16(w_fc[o * fan + j]);
            }
            *out = acc;
        }
        let ms: f32 = fc_out.iter().map(|&v| v * v).sum::<f32>() / 5120.0;
        let inv = 1.0 / (ms + 1e-6).sqrt();
        let mut want = vec![0f32; 5120];
        for c in 0..5120 {
            // **6.18 律**:hidden_norm = plain ×w(非 ×(1+w);后者曾是 AL=0
            // 真根因,见 dflash2.rs 金标 3 与 qk-norm 注释)。本测试残留旧式
            // 参照,叠加上面收割口径错 ⇒ 长期红
            want[c] = fc_out[c] * inv * bn(hn[c]);
        }
        crate::testkit::assert_close(&got, &want, 5e-2, "project_memory(fc+hidden_norm)");

        // selector 真几何冒烟:logits [7, 248320](host 随机)→ topk →
        // lattice + walk;锚 = 输出有限 + token 落词表内
        let vocab = 248320usize;
        let rows = crate::layers::dflash2::DEPTH;
        let logits: Vec<f32> = (0..rows * vocab)
            .map(|i| half::f16::from_f32(((i as f32) * 0.017).sin() * 8.0).to_f32())
            .collect();
        let logits_t = crate::TensorOps::from_host(
            crate::contract::Dtype::F16,
            vec![rows, vocab],
            &logits
                .iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        // Topk16 线契约 = **out r1 单缓冲** [rows·2K]扁平(台账
        // `elems::Topk16F16`:t_out rank 1;行数走 aux)。此处曾声明
        // `[rows, 32]`(rank 2)—— 2026-10-17 L3 事实门当场拒
        // (“out 期望 rank = 1(声明) 实得 2”),是**测试声明陈旧**,
        // 生产调用点(dflash2.rs `select_with_logits`)始终 r1。
        let topk = crate::TensorOps::call(crate::ops::SemanticKernel::Topk16)
            .aux(&[rows])
            .arg(&logits_t)
            .arg_i32(vocab as i32)
            .with_shape(crate::contract::Dtype::F32, vec![rows * 2 * 16]);
        let topk_full = crate::testkit::harvest(&mut gpu, &topk).await;
        // 布局 = **两段连续**(值区 [rows·K) + 索引区 [rows·K, rows·2K);
        // 非逐行交错 —— 旧切法 `[r*32+16..]` 读的是错位数据(旧对拍只查
        // 越界/整除,静默滑过;现改与 dflash2.rs 契约测试同切)
        let unary: Vec<f32> = topk_full[..rows * 16].to_vec();
        let cand: Vec<f32> = topk_full[rows * 16..rows * 32].to_vec();
        // proj = hidden_projection(hidden)[rows, 256];hidden 随机 **BF16**
        // (草稿档 = bf16:proj 是非量化 Linear ⇒ 走 cublas,而 gemm 臂由
        // **激活声明**定 ⇒ 喂 f16 会选 cublas_gemm_f16 撞 bf16 权重被 L3 门拒
        // “b 期望 dtype = F16 实得 BF16”—— 测试声明必须跟模型档走)
        let hidden: Vec<f32> = (0..(rows + 1) * 5120)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.019).cos() * 0.3).to_f32())
            .collect();
        let hidden_t = crate::TensorOps::from_host(
            crate::contract::Dtype::BF16,
            vec![rows + 1, 5120],
            &hidden
                .iter()
                .flat_map(|f| half::bf16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let pred = hidden_t.slice_view(5120, vec![rows, 5120]);
        let proj = crate::interpreters::eval_ops(
            draft.selector().proj().forward(&pred, &ctx).step(),
            &mut gpu,
        )
        .await
        .expect("proj eval");
        let proj_t =
            crate::TensorOps::of_block(proj.id, crate::contract::Dtype::BF16, vec![rows, 256]);
        let anchor_t = crate::TensorOps::from_host(
            crate::contract::Dtype::F32,
            vec![1],
            &crate::testkit::f32b(&[42.0]),
        );
        let sel_out = crate::TensorOps::call(crate::ops::SemanticKernel::DflashSelect)
            // 臂 = **模型声明**(与生产同式 dflash2.rs:574 `(self.dt == BF16) as usize`);
            // 漂移≠节点 dt(输出恒 f32)⇒ 路由只能吃 aux。此处曾写死 0(f16)
            // ⇒ bf16 proj/码本 被 f16 表拒(“proj 期望 F16 实得 BF16”)
            .aux(&[(draft.dtype() == crate::contract::Dtype::BF16) as usize])
            .arg(&crate::TensorOps::from_host(
                crate::contract::Dtype::F32,
                vec![rows, 16],
                &crate::testkit::f32b(&cand),
            ))
            .arg(&crate::TensorOps::from_host(
                crate::contract::Dtype::F32,
                vec![rows, 16],
                &crate::testkit::f32b(&unary),
            ))
            .arg(&proj_t)
            .arg(&anchor_t)
            .arg(&draft.selector().a_code().decl())
            .arg(&draft.selector().b_code().decl())
            .arg_i32(rows as i32)
            .arg_i32(16)
            .arg_i32(256)
            .with_shape(crate::contract::Dtype::F32, vec![rows * (16 * 16 + 1)]);
        let sel_full = crate::testkit::harvest(&mut gpu, &sel_out).await;
        for (e, &tok) in sel_full[..rows].iter().enumerate() {
            assert!(
                tok >= 0.0 && tok < vocab as f32,
                "walk token 越界 e{e} = {tok}"
            );
            assert!(tok.fract() == 0.0, "walk token 非整 e{e} = {tok}");
        }
        eprintln!(
            "[dflash2] 27B 装载 + fc 对拍 + selector 冒烟全绿({} 键,W4A16 = {is_q})",
            keys.len()
        );
        gpu.close().await.expect("关机");
    }

    /// 0.8B 逐层 KV 格式对照(诊断):同一权重/prompt/GDN 状态,只切
    /// `KvEnv`。T / stage 由测试环境变量给(仅测试;生产零读取)。
    /// 2026-11-03 修复后:T=8/64/1024 的 int8-vs-int8 均逐位为 0;
    /// 多页/tile 读 K0、融合 Q/K scale 归约偏移、漏 1/sqrt(hd) 均已修。
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gpu_int8_vs_fp8_layerwise() -> Result<(), ModelError> {
        use crate::env::{EnvProvider, KvEnv, KvQuant};
        use crate::layers::qwen35::gdn::GdnBuffers;
        use crate::layers::rope::Rope;
        use crate::module::{KvBuffers, KvInt8Planes};
        use crate::TensorOps;

        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return Ok(());
        }
        let dir = [
            manifest_dir().join("assets/Qwen3.5-0.8B"),
            manifest_dir().join("../../../models/Qwen/Qwen3.5-0.8B"),
        ]
        .into_iter()
        .find(|p| p.is_dir())
        .expect("0.8B 资产目录(assets/Qwen3.5-0.8B 或 workspace models)");
        // 测试注册表默认 wildcard 会把 nvfp4 声明也纳入激活集(本机 sm86
        // 无 FP4 家族 ⇒ boot 拒)。这里显式排除 quant.nvfp4,其余全放行。
        let tags: Vec<_> = owl_kernels::spec::KERNEL_TAGS
            .iter()
            .filter(|e| !e.id.contains("nvfp4"))
            .map(|e| e.tag)
            .collect();
        let filter = owl_kernels::tag_filter::TagFilter::from_tags(&tags).with_prod_kv_layouts();
        let diag = owl_cuda::DiagOpts {
            tag_filter: filter,
            ..Default::default()
        };
        let mut gpu = owl_cuda::GpuClient::spawn_with(
            owl_cuda::DeviceSelector::Ordinal(owl_cuda::test_device_ordinal()),
            diag,
            false,
            owl_shared::log::LogSink::none(),
        )
        .expect("gpu server boot(layerwise)");
        let model = load_0_8b(&dir, &mut gpu).await?;
        let rp = Rope::new(262_144, HD, 64, 10_000_000.0)?;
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
        .await?;

        async fn zero_u32(gpu: &mut owl_cuda::GpuClient, n: usize, shape: Vec<usize>) -> TensorOps {
            let b = crate::interpreters::eval_ops(
                TensorOps::from_host(Dtype::U32, vec![n], &vec![0u8; n * 4]).step(),
                gpu,
            )
            .await
            .expect("zero u32");
            TensorOps::of_block(b.id, Dtype::U32, shape)
        }
        async fn zero_i8(gpu: &mut owl_cuda::GpuClient, n: usize, shape: Vec<usize>) -> TensorOps {
            let b = crate::interpreters::eval_ops(
                TensorOps::from_host(Dtype::I8, vec![n], &vec![0u8; n]).step(),
                gpu,
            )
            .await
            .expect("zero i8");
            TensorOps::of_block(b.id, Dtype::I8, shape)
        }

        let t = std::env::var("OWL_INT8_T")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8);
        let stage = std::env::var("OWL_INT8_STAGE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let nb = t.div_ceil(32);
        let long = std::env::var("OWL_INT8_LONG").is_ok();
        eprintln!("[int8-layerwise] T={t} NB={nb} stage={stage:?} long={long}");
        let kv_bytes = nb * HKV * HD * 32;
        let u32_n = kv_bytes / 4;
        let slots_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(&(0..t).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let lens_t = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &f32b(&(1..=t).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let bt_data: Vec<u8> = (0..nb).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let bt = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::F32, vec![1, nb], &bt_data).step(),
            &mut gpu,
        )
        .await?;
        let bt = TensorOps::of_block(bt.id, Dtype::F32, vec![1, nb]);
        let gslot = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let cu = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, t as f32]));

        // 结构性豁免：测试内层构造器，参数就是 KV 槽的每个维度。
        #[allow(clippy::too_many_arguments)]
        async fn mk_kvs(
            gpu: &mut owl_cuda::GpuClient,
            mode: u8, // 0=fp8, 1=int8, 2=f16
            u32_n: usize,
            kv_bytes: usize,
            nb: usize,
            slots: &TensorOps,
            lens: &TensorOps,
            bt: &TensorOps,
        ) -> Vec<KvBuffers> {
            let mut out = Vec::new();
            for _ in 0..6 {
                let (k, v) = if mode == 1 {
                    (
                        zero_i8(gpu, kv_bytes, vec![kv_bytes]).await,
                        zero_i8(gpu, kv_bytes, vec![kv_bytes]).await,
                    )
                } else if mode == 2 {
                    (
                        zero_block_f16(gpu, kv_bytes, vec![nb, HKV, HD / 8, 32, 8]).await,
                        zero_block_f16(gpu, kv_bytes, vec![nb, HKV, HD, 32]).await,
                    )
                } else {
                    (
                        zero_u32(gpu, u32_n, vec![u32_n]).await,
                        zero_u32(gpu, u32_n, vec![u32_n]).await,
                    )
                };
                let int8_planes = if mode == 1 {
                    Some(KvInt8Planes {
                        k_scale: zero_block_f16(gpu, nb * 32 * HKV * 8, vec![nb * 32 * HKV * 8])
                            .await,
                        v_scale: zero_block_f16(gpu, nb * 32 * HKV, vec![nb * 32 * HKV]).await,
                    })
                } else {
                    None
                };
                out.push(KvBuffers {
                    k_cache: k,
                    v_cache: v,
                    slots: slots.clone(),
                    kv_lens: lens.clone(),
                    block_tables: bt.clone(),
                    int8: int8_planes,
                });
            }
            out
        }

        async fn mk_gdns(gpu: &mut owl_cuda::GpuClient) -> Vec<GdnBuffers> {
            let mut out = Vec::new();
            for _ in 0..18 {
                out.push(GdnBuffers {
                    conv_q: zero_block(gpu, 4 * 2048 * 3, vec![4, 2048, 3]).await,
                    conv_k: zero_block(gpu, 4 * 2048 * 3, vec![4, 2048, 3]).await,
                    conv_v: zero_block(gpu, 4 * 2048 * 3, vec![4, 2048, 3]).await,
                    rec: zero_block(gpu, 4 * 16 * 128 * 128, vec![4, 16, 128, 128]).await,
                    slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0])),
                });
            }
            out
        }

        let int8_env = EnvProvider {
            kv: KvEnv {
                head_dim: HD,
                grp: 4,
                ..KvEnv::int8_paged()
            },
            ..Default::default()
        };
        let fp8_env = EnvProvider {
            kv: KvEnv {
                quant: KvQuant::Fp8E4M3,
                dtype: Dtype::F16,
                page: 32,
                x: 8,
                paged: true,
                head_dim: HD,
                grp: 4,
            },
            ..Default::default()
        };

        let f16_env = EnvProvider {
            kv: KvEnv {
                head_dim: HD,
                grp: 4,
                ..KvEnv::f16_paged()
            },
            ..Default::default()
        };

        let ids: Vec<f32> = (0..t).map(|i| ((985 + i * 37) % 20_000) as f32).collect();
        let ids_t = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&ids));
        let pos_t = TensorOps::from_host(
            Dtype::F32,
            vec![1, t],
            &f32b(&(0..t).map(|i| i as f32).collect::<Vec<_>>()),
        );

        // 结构性豁免：测试内层执行器，参数就是一次臂运行的输入面。
        #[allow(clippy::too_many_arguments)]
        async fn run_arm(
            gpu: &mut owl_cuda::GpuClient,
            model: &Model,
            rp: &Rope,
            ids: &TensorOps,
            pos: &TensorOps,
            slots: &TensorOps,
            lens: &TensorOps,
            gslot: &TensorOps,
            cu: &TensorOps,
            env: EnvProvider,
            mode: u8,
            u32_n: usize,
            kv_bytes: usize,
            nb: usize,
            t: usize,
            stage: Option<usize>,
            bt: &TensorOps,
        ) -> Result<(Vec<String>, Vec<Vec<f32>>), ModelError> {
            let kvs = mk_kvs(gpu, mode, u32_n, kv_bytes, nb, slots, lens, bt).await;
            let gdns = mk_gdns(gpu).await;
            let mut ctx = ForwardCtx::model_prefill(
                t, pos, &kvs, rp, &gdns, slots, lens, gslot, None, 0, None,
            );
            ctx.seq_cu = Some(cu);
            ctx.env = env;
            let (_, nodes) = model.prefill_bisect(ids, &ctx, stage);
            let names: Vec<String> = nodes.iter().map(|(n, _)| n.clone()).collect();
            let roots: Vec<&TensorOps> = nodes.iter().map(|(_, t)| t).collect();
            let outs = crate::interpreters::eval_ops_multi_env(&roots, gpu, env, None).await?;
            let mut vals = Vec::with_capacity(outs.len());
            for ((_, node), b) in nodes.iter().zip(&outs) {
                let dt = b.dtype;
                let mut buf = vec![0u8; b.len * dt.size_bytes()];
                gpu.dtoh(b, &mut buf)
                    .await
                    .map_err(|e| ModelError::Msg(format!("layerwise dtoh: {e:?}")))?;
                let v: Vec<f32> = match dt {
                    Dtype::F16 => buf
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    Dtype::F32 => buf
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                    other => {
                        return Err(ModelError::Msg(format!(
                            "layerwise: 未处理的 dtype {other:?} (node shape {:?})",
                            node.shape()
                        )))
                    }
                };
                vals.push(v);
            }
            Ok((names, vals))
        }

        let fp8 = run_arm(
            &mut gpu, &model, &rp, &ids_t, &pos_t, &slots_t, &lens_t, &gslot, &cu, fp8_env, 0,
            u32_n, kv_bytes, nb, t, stage, &bt,
        )
        .await?;
        let int8 = run_arm(
            &mut gpu, &model, &rp, &ids_t, &pos_t, &slots_t, &lens_t, &gslot, &cu, int8_env, 1,
            u32_n, kv_bytes, nb, t, stage, &bt,
        )
        .await?;
        let int8b = if long {
            None
        } else {
            Some(
                run_arm(
                    &mut gpu, &model, &rp, &ids_t, &pos_t, &slots_t, &lens_t, &gslot, &cu,
                    int8_env, 1, u32_n, kv_bytes, nb, t, stage, &bt,
                )
                .await?,
            )
        };

        let rel = |a: &[f32], b: &[f32]| {
            let (mut se, mut sr, mut mx) = (0f64, 0f64, 0f32);
            for (x, y) in a.iter().zip(b) {
                let d = (x - y).abs();
                se += (d as f64) * (d as f64);
                sr += (*x as f64) * (*x as f64);
                mx = mx.max(d);
            }
            ((se / sr.max(1e-30)).sqrt(), mx)
        };
        if let Some(int8b) = &int8b {
            for (i, name) in int8.0.iter().enumerate() {
                let (r, mx) = rel(&int8.1[i], &int8b.1[i]);
                println!("[int8-vs-int8] {name:10} rel_rms={r:.4e} max|d|={mx:.4e}");
            }
        }
        let f16 = if long {
            None
        } else {
            Some(
                run_arm(
                    &mut gpu, &model, &rp, &ids_t, &pos_t, &slots_t, &lens_t, &gslot, &cu, f16_env,
                    2, u32_n, kv_bytes, nb, t, stage, &bt,
                )
                .await?,
            )
        };
        for (i, name) in fp8.0.iter().enumerate() {
            let (r, mx) = rel(&fp8.1[i], &int8.1[i]);
            println!("[int8-vs-fp8] {name:10} rel_rms={r:.4e} max|d|={mx:.4e}");
        }
        if let Some(f16) = &f16 {
            for (i, name) in f16.0.iter().enumerate() {
                let (r, mx) = rel(&f16.1[i], &fp8.1[i]);
                println!("[fp8-vs-f16]  {name:10} rel_rms={r:.4e} max|d|={mx:.4e}");
            }
            for (i, name) in f16.0.iter().enumerate() {
                let (r, mx) = rel(&f16.1[i], &int8.1[i]);
                println!("[int8-vs-f16] {name:10} rel_rms={r:.4e} max|d|={mx:.4e}");
            }
        }
        gpu.close().await?;
        Ok(())
    }
}

#[cfg(test)]
mod draft_shard_tests {
    //! P2.1-a:草稿 spec 分片(纯逻辑;零 I/O —— 真机腿由 `tp_load_gate_27b` 的 draft 档覆盖)
    use crate::formats::qwen35::{qwen3_8_27b, shard_draft_spec};
    use crate::plan::tp::TpPlan;

    /// world=2:inter/heads 切半,hidden/vocab **必须**保持全量(共享件)
    #[test]
    fn draft_spec_shards_heads_only() {
        let full = qwen3_8_27b();
        let s = shard_draft_spec(full.clone(), TpPlan::new(0, 2).expect("plan")).expect("可切");
        assert_eq!(
            s.hidden, full.hidden,
            "hidden 不切(来自 target taps 的复制态)"
        );
        assert_eq!(s.vocab, full.vocab, "vocab 不切(embed/lm_head 共享 target)");
        assert_eq!(s.inter, full.inter / 2, "inter 切半");
        assert_eq!(
            s.full_heads,
            (
                full.full_heads.0 / 2,
                full.full_heads.1 / 2,
                full.full_heads.2
            ),
            "(hq,hkv) 切半"
        );
        assert_eq!(s.gdn_heads.0, full.gdn_heads.0 / 2, "nk 切半");
        assert_eq!(s.gdn_heads.1, full.gdn_heads.1, "hk 不切");
    }

    /// world=1:逐字段恒等(单卡退化;旧路径逐字节同物)
    #[test]
    fn draft_spec_single_is_identity() {
        let full = qwen3_8_27b();
        let s = shard_draft_spec(full.clone(), TpPlan::single()).expect("单卡");
        assert_eq!(
            (s.hidden, s.vocab, s.inter),
            (full.hidden, full.vocab, full.inter)
        );
        assert_eq!(s.full_heads, full.full_heads);
    }

    /// 两 rank 的分片尺寸相同(等分);且与主干同 plan 时形状自洽
    #[test]
    fn draft_spec_both_ranks_agree() {
        let full = qwen3_8_27b();
        let r0 = shard_draft_spec(full.clone(), TpPlan::new(0, 2).expect("plan")).expect("rank0");
        let r1 = shard_draft_spec(full, TpPlan::new(1, 2).expect("plan")).expect("rank1");
        assert_eq!((r0.inter, r0.full_heads), (r1.inter, r1.full_heads));
    }
}
