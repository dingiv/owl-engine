//! Qwen4 **权重装载入口**（2026-12-04，SparseMoe bank 接流）。
//!
//! 这里只做三件事，保持与既有装载域分层一致：
//!
//! ```text
//! config.json → Qwen4Cfg
//! Qwen4Model::new(cfg, plan)              # 层声明 / 形状
//! SafeTensorsSource::open_dir_allow_metadata
//!   → Qwen4BankSource                    # per-expert → 连续 bank
//!   → eval_load(&model, face, &src, ctx) # 既有装载解释器（零旁路）
//! ```
//!
//! **不是** engine `ModelSource`：Qwen4 的模型类型与 Qwen35 `Model` 不同，
//! engine profile 仍需另接；本入口先把 bank 拼装接进真正的 `Qwen4Model`
//! 装载链，供 `--check` / 单机装载门 / 后续 `ModelSource` 复用。

use std::path::Path;

use crate::contract::{DeviceClient, Dtype, ModelError};
use crate::formats::load::eval_load;
use crate::formats::qwen4::Qwen4Cfg;
use crate::formats::qwen4_bank::Qwen4BankSource;
use crate::formats::safetensors::SafeTensorsSource;
use crate::layers::mlp::MlpAct;
use crate::layers::moe::paged::{PagedQuant, PagedSpec};
use crate::layers::qwen4::Qwen4Model;
use crate::model::ModelSpec;
use crate::module::{LoadManifest, LoaderCtx, QuantPlan};
use crate::module::{Taken, WeightSource};
use crate::tokenizer::TokenizerSpec;

/// bank 拼装需要的几何（全部来自 Qwen4Cfg；不猜）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4BankGeom {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    /// **全局**专家数（文件事实）。
    pub experts: usize,
    /// 本 rank 驻留的专家数（EP 窗口；单卡 = `experts`）。
    pub local_experts: usize,
    pub expert_base: usize,
    pub block: usize,
}

impl Qwen4BankGeom {
    pub fn from_cfg(cfg: &Qwen4Cfg) -> Result<Self, ModelError> {
        let t = &cfg.text;
        if t.moe.intermediate_size == 0 || t.moe.num_experts == 0 {
            return Err(ModelError::Msg(
                "Qwen4 loader: MoE intermediate/experts 必须 > 0".into(),
            ));
        }
        if !t.hidden_size.is_multiple_of(128) || !t.moe.intermediate_size.is_multiple_of(128) {
            return Err(ModelError::Msg(format!(
                "Qwen4 loader: grouped FP8 bank 要求 hidden/inter 为 128 的整倍，得 {}/{}",
                t.hidden_size, t.moe.intermediate_size
            )));
        }
        Ok(Self {
            layers: t.num_hidden_layers,
            hidden: t.hidden_size,
            intermediate: t.moe.intermediate_size,
            experts: t.moe.num_experts,
            local_experts: t.moe.local_experts,
            expert_base: t.moe.expert_base,
            block: crate::layers::moe::expert_gemm::F8_SCALE_BLOCK,
        })
    }
}

/// 打开官方 Qwen4 目录的 **bank 源**（host；零设备分配）。
pub fn open_qwen4_source(
    dir: &Path,
    cfg: &Qwen4Cfg,
) -> Result<Qwen4BankSource<SafeTensorsSource>, ModelError> {
    open_qwen4_source_sharded(dir, cfg, 0, 1)
}

/// **TP 版 bank 源**：本地 intermediate = full/world；源仍是全量 expert。
pub fn open_qwen4_source_sharded(
    dir: &Path,
    cfg: &Qwen4Cfg,
    slice_id: usize,
    world: usize,
) -> Result<Qwen4BankSource<SafeTensorsSource>, ModelError> {
    let geom = Qwen4BankGeom::from_cfg(cfg)?;
    // **专家窗口（EP）只接 GGUF 档**（2026-12-17）：检查点目录档的 bank 由
    // `Qwen4BankSource` 交付，它的分片轴是 FF 维（`new_sharded`），没有专家
    // 窗口面；cfg 带了窗口（TP）却走目录档 ⇒ 响亮拒（不静默按全量 E 装载，
    // 那会让 off 的 bin 数与 bank 错位）。
    //
    // ⚠️ 本函数的所有现有调用点传的都是**未分片**的 `full` cfg
    // （`Qwen4BankSource::new_sharded` 要 full 的 `intermediate`），所以这条
    // 检查目前**从不触发**；真正的首道拒在 `load_qwen4_dir_impl` 建 model 之前。
    // 保留它 = 给将来「直接拿分片 cfg 开门」的新调用点一张网（别删）。
    if geom.local_experts != geom.experts {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: 目录档的专家窗口（EP）未接线（窗口 [{}, +{}) / 全局 E={}）——\
             TP 档请用 GGUF（`format = gguf`）",
            cfg.text.moe.expert_base, geom.local_experts, geom.experts
        )));
    }
    if world == 0 || slice_id >= world {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: slice_id={slice_id} 必须在 [0,{world})"
        )));
    }
    if !geom.intermediate.is_multiple_of(world) {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: intermediate {} 不能被 world {world} 整除",
            geom.intermediate
        )));
    }
    let local = geom.intermediate / world;
    let inner = SafeTensorsSource::open_dir_allow_metadata(dir)?;
    Qwen4BankSource::new_sharded(
        inner,
        "model.language_model",
        geom.layers,
        geom.hidden,
        local,
        geom.intermediate,
        geom.experts,
        geom.block,
        slice_id,
        world,
    )
    .map_err(ModelError::Msg)
}

/// **dense W4 源**（2026-12-07）：稠密主干（检查点是 BF16 裸权重）的 AWQ 派生键
/// 走 [`crate::formats::AwqSource`] 的"裸权重 → RTN g32-sym"物化面
/// （`.qweight/.scales/.zeros/.marlin_ws/.marlin_ctmp`）；其余键
/// （expert bank / PLE / I8 头派生）仍归 [`Qwen4BankSource`]。
///
/// 为什么需要分流：`Qwen4BankSource` 只认 bank 键 + I8 派生，不认识 W4A16Awq
/// 的五件套；而 `AwqSource` 正好有裸 F16/BF16 → AWQ 的兜底（RTN，无 observer）。
pub struct Qwen4DenseW4Source<S> {
    bank: Qwen4BankSource<S>,
    dense: crate::formats::AwqSource,
}

/// W4A16Awq 的派生键后缀（`Linear::layout_arm` 的 want 集）。
fn is_dense_w4_key(key: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        ".qweight",
        ".scales",
        ".zeros",
        ".marlin_ws",
        ".marlin_ctmp",
        ".packed_raw",
        ".packed_raw_ct",
        ".qweight_a8",
        ".scales_a8",
        ".zeros_a8",
        ".a8_factor",
        ".marlin_ws_a8",
        ".marlin_ctmp_a8",
        // dense g32 bank 两件（2026-12-08）
        ".w4_g32_scale",
        ".w4_g32_zp",
    ];
    SUFFIXES.iter().any(|s| key.ends_with(s))
}

impl<S: WeightSource> WeightSource for Qwen4DenseW4Source<S> {
    fn owns_shard(&self) -> bool {
        self.bank.owns_shard()
    }

    fn prefetch(&self, keys: &[&str]) {
        self.bank.prefetch(keys);
    }

    fn prefetch_per_rank(&self) -> bool {
        self.bank.prefetch_per_rank()
    }

    fn prefetch_finish(&self) {
        self.bank.prefetch_finish();
    }

    fn take(&self, key: &str) -> Taken<Vec<f32>> {
        if is_dense_w4_key(key) {
            self.dense.take(key)
        } else {
            self.bank.take(key)
        }
    }

    fn take_range(&self, key: &str, offset_elems: usize, len: usize) -> Taken<Vec<f32>> {
        if is_dense_w4_key(key) {
            self.dense.take_range(key, offset_elems, len)
        } else {
            self.bank.take_range(key, offset_elems, len)
        }
    }

    fn elem_len(&self, key: &str) -> Taken<usize> {
        if is_dense_w4_key(key) {
            self.dense.elem_len(key)
        } else {
            self.bank.elem_len(key)
        }
    }

    fn elem_shape(&self, key: &str) -> Taken<Vec<usize>> {
        if is_dense_w4_key(key) {
            self.dense.elem_shape(key)
        } else {
            self.bank.elem_shape(key)
        }
    }

    fn native_dtype(&self, key: &str) -> Taken<Dtype> {
        if is_dense_w4_key(key) {
            self.dense.native_dtype(key)
        } else {
            self.bank.native_dtype(key)
        }
    }

    fn copy_native_into(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Taken<()> {
        if is_dense_w4_key(key) {
            self.dense.copy_native_into(key, offset_elems, len, dst)
        } else {
            self.bank.copy_native_into(key, offset_elems, len, dst)
        }
    }

    fn copy_native_many(
        &self,
        copies: &[crate::module::NativeCopy<'_>],
        dst: &mut [u8],
    ) -> Taken<()> {
        // 混合批按段分派（bank 与 awq 各自批量；本档两边都只会收到单侧键）。
        let mut bank: Vec<crate::module::NativeCopy<'_>> = Vec::new();
        let mut dense: Vec<crate::module::NativeCopy<'_>> = Vec::new();
        for c in copies {
            if is_dense_w4_key(c.key) {
                dense.push(c.clone());
            } else {
                bank.push(c.clone());
            }
        }
        if !bank.is_empty() {
            self.bank.copy_native_many(&bank, dst)?;
        }
        if !dense.is_empty() {
            self.dense.copy_native_many(&dense, dst)?;
        }
        Ok(Some(()))
    }

    fn convert_chunk_into_bytes(
        &self,
        key: &str,
        offset_elems: usize,
        len: usize,
        dst: &mut [u8],
        dtype: Dtype,
    ) -> Taken<()> {
        if is_dense_w4_key(key) {
            self.dense
                .convert_chunk_into_bytes(key, offset_elems, len, dst, dtype)
        } else {
            self.bank
                .convert_chunk_into_bytes(key, offset_elems, len, dst, dtype)
        }
    }
}

/// **dense W4 档的源构造**：bank 键归 `Qwen4BankSource`，W4 派生键归 `AwqSource`。
pub fn open_qwen4_source_dense_w4(
    dir: &Path,
    cfg: &Qwen4Cfg,
    slice_id: usize,
    world: usize,
) -> Result<Qwen4DenseW4Source<SafeTensorsSource>, ModelError> {
    let bank = open_qwen4_source_sharded(dir, cfg, slice_id, world)?;
    let dense = crate::formats::AwqSource::open_dir(dir)?;
    Ok(Qwen4DenseW4Source { bank, dense })
}

/// **引擎 `ModelSpec` 兼容视图**（Qwen4 本地 cfg → 引擎池/图所需字段）。
///
/// Qwen4 的 `Qwen4Model` 不读 `ModelSpec`；引擎只靠它算 KV/GDN 池、
/// 层型表和 logits 宽度。字段必须与本地 cfg 同尺（TP 分片后）。
pub fn compat_spec(cfg: &Qwen4Cfg, dtype: Dtype, tokenizer: TokenizerSpec) -> ModelSpec {
    let t = &cfg.text;
    ModelSpec {
        vocab: t.vocab_size,
        head_vocab: t.vocab_size,
        head_split: false,
        hidden: t.hidden_size,
        inter: t.moe.intermediate_size,
        dtype,
        full_heads: (t.qsa.num_heads, t.qsa.num_kv_heads, t.qsa.head_dim),
        gdn_heads: (
            t.gdn.num_key_heads,
            t.gdn.key_head_dim,
            t.gdn.num_value_heads,
            t.gdn.value_head_dim,
        ),
        eps: t.rms_norm_eps,
        layer_types: t
            .layer_types
            .iter()
            .map(|k| matches!(k, crate::formats::qwen4::LayerKind::IndexedAttention))
            .collect(),
        layer_windows: vec![0; t.num_hidden_layers],
        mlp_act: MlpAct::Silu,
        qk_norm: true,
        head_gate: false,
        fused_qkv: false,
        alt_rope: None,
        tokenizer,
        tied: false,
    }
}

/// 官方目录装载：`config.json` + 全部权重（含 expert bank）。
///
/// `ctx.dtype` 是**非量化件**的目标 dtype（F16/BF16）；expert bank 固定
/// F8，router/shared_gate 固定 F32（由层自身的 `Weight::new_typed` 钉住）。
/// `ctx.shard > 1` 时模型用 `Qwen4Cfg::sharded` 的本地几何，bank 源按
/// expert 窗口交付；非 bank 键走既有 `build_shard_pass`。
pub async fn load_qwen4_dir<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_dir_impl(dir, face, ctx, true, None, QuantPlan::F16, QuantPlan::F16, QuantPlan::F16)
        .await
}

/// `enable_ple = false` = P0 smoke（不装载/不注入 PLE；输出非官方语义）。
pub async fn load_qwen4_dir_with_ple<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_dir_impl(
        dir,
        face,
        ctx,
        enable_ple,
        None,
        QuantPlan::F16,
        QuantPlan::F16,
        QuantPlan::F16,
    )
    .await
}

/// 同 [`load_qwen4_dir_with_ple`]，但显式给 lm_head 计划（I8W/I8W8）。
pub async fn load_qwen4_dir_with_ple_head<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    head_plan: QuantPlan,
    dense_plan: QuantPlan,
    // MTP 稠密件的计划（`[spec] mtp_dense_quant` → `F16` / `W4G32Derive`；
    // `mtp=false` 档不消费）。只影响草稿权重 ⇒ 只影响 AL。
    mtp_dense_plan: QuantPlan,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_dir_impl(
        dir,
        face,
        ctx,
        enable_ple,
        None,
        head_plan,
        dense_plan,
        mtp_dense_plan,
    )
    .await
}

/// **Paged 档装载**：MoE 层不声明 E-bank（显存只留 K 槽）。
///
/// host store / 槽 bank / 驻留状态由引擎随后构建并 `attach_paged` —— 本入口
/// 只保证「模型构造 + 非 bank 权重装载」与 paged 几何一致。
pub async fn load_qwen4_dir_paged<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: PagedSpec,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_dir_impl(
        dir,
        face,
        ctx,
        enable_ple,
        Some(paged),
        QuantPlan::F16,
        QuantPlan::F16,
        QuantPlan::F16,
    )
    .await
}

/// 同 [`load_qwen4_dir_paged`]，但显式给 lm_head 计划（I8W/I8W8）。
pub async fn load_qwen4_dir_paged_head<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: PagedSpec,
    head_plan: QuantPlan,
    dense_plan: QuantPlan,
    // MTP 稠密件的计划（`[spec] mtp_dense_quant`；`F16` = 旧行为）
    mtp_dense_plan: QuantPlan,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_dir_impl(
        dir,
        face,
        ctx,
        enable_ple,
        Some(paged),
        head_plan,
        dense_plan,
        mtp_dense_plan,
    )
    .await
}


/// **AWQ/safetensors 档的 MTP 构造**（2026-12-14 重接 C 线）。
///
/// 检查点把 MTP 放在字面 `mtp.` 下：层内 `mtp.layers.0.{sub}{local}{suffix}`、
/// 模块级 `mtp.{local}.weight` ⇒ 键约定 `Qwen4Convention::new("mtp")` + 块号 0
/// 与权重索引逐键对齐（实测 3101 个 `mtp.*` 键）。
///
/// 专家：AWQ 档走 **K=E 全驻留的 paged bank**（第二份，前缀 `mtp`，1 层），
/// 因此 MTP 的 `PagedSpec` = 主干那份克隆后把 `slots` 拉到 `experts`、关 ring/adaptive。
///
/// **MTP(AWQ) 启用闸**（2026-12-14 **已修并启用**）：
/// 历史断点为「首请求 CUDA ILLEGAL_ADDRESS」，根因不在装载面，而在草稿补齐：
/// `qwen4_mtp_propose_round` 在「链步被压缩组门跳过」时把草稿用 `u32::MAX`
/// （旧 `DRAFT_PAD` 哨兵）补齐，下一轮 verify 图把它当 token id 送进 embedding
/// 前向 ⇒ 越界读。现在补齐一律用**末位真草稿**，且 `prepare_spec_round` 对
/// 任何越界 id 做统一去毒（`spec.draft.invalid`）—— 两道门一起堵死这一类。
/// 保留此 const 作为回退开关（翻 `false` = 检查点目录档上 `spec.draft=mtp` 响亮拒）。
const MTP_AWQ_BRINGUP: bool = true;

fn build_awq_mtp<S: crate::module::WeightSource + crate::module::PlanTable>(
    model: &mut Qwen4Model,
    cfg: &Qwen4Cfg,
    src: &S,
    paged: Option<&PagedSpec>,
    on: bool,
    dense_plan: QuantPlan,
) -> Result<(), ModelError> {
    if !on {
        return Ok(());
    }
    if !MTP_AWQ_BRINGUP {
        return Err(ModelError::Msg(
            "MTP(AWQ) 已用 `MTP_AWQ_BRINGUP=false` 回退（2026-12-14 修好后保留的回退开关）。\
             请翻回 `crates/models/src/formats/qwen4_load.rs` 的 const，\
             或改用 spec.draft=dflash2"
                .into(),
        ));
    }
    let Some(base) = paged else {
        return Err(ModelError::Msg(
            "Qwen4 MTP(AWQ): 需要 paged 专家档才能建 MTP 的专家 bank".into(),
        ));
    };
    // **MTP 专家的块型 = 纯 AWQ g32**（2026-12-14 实测）：检查点里 MTP 的专家只有
    // `weight_packed/weight_scale/weight_zero_point`，**没有 A8 变体**（主干才是 w4a8）。
    // 照抄主干的 quant 会让运行期选 A8 臂去找不存在的 `a8_factor`（越界隐患）。
    let mtp_quant = match base.quant {
        crate::layers::moe::paged::PagedQuant::AwqG32A8 => {
            crate::layers::moe::paged::PagedQuant::AwqG32
        }
        q => q,
    };
    let mtp_spec = PagedSpec {
        quant: mtp_quant,
        experts: cfg.text.moe.num_experts,
        slots: cfg.text.moe.num_experts, // K=E：全驻留
        // **MTP 的槽序 = 专家序**（2026-12-17 复核）：`..base.clone()` 会把
        // trunk 的 `ranks`（profile）带进来，而 K=E 运行面按 expert id 直接
        // 寻址槽 bank ⇒ 播种按热度序 = 读错专家（只伤草稿 AL，不伤最终文本，
        // 但仍是静默错）。MTP 全驻留，热度放置没有意义 ⇒ 显式清掉。
        rank: None,
        ring_slots: 0,
        adaptive: crate::layers::moe::paged::AdaptiveCfg {
            enabled: false,
            swaps: 0,
            decay: 1.0,
            min_gain: 0.0,
        },
        ..base.clone()
    };
    let keys = crate::formats::qwen4::Qwen4Convention::new("mtp");
    // **计划必须走 Uniform**（2026-12-14 定谳）：MTP 层的稠密件全是 bf16，
    // 而 `Mlp::new_with` / `HyperConnection::new_src` 在构造期会用**裸局部键**
    // （`p.of("down_proj")`）查 plan —— Keyed 档会走 `layer_key(layer, "down_proj")`
    // 直接被 `layer_parts` 响亮拒（实测 panic）。主干那层不会踩到，是因为
    // AWQ 档给的是 Uniform(paged quant)。键面仍由 `layout` 链按 `mtp.*` 拼。
    let _ = src; // 计划与源无关（Uniform）；源留给 layout 期按键取值
    //
    // `dense_plan` 由引擎按 `[spec] mtp_dense_quant` 给（2026-12-14）：
    //   - `F16`（缺省）= 旧行为（bf16→f16 直读，cuBLAS）；
    //   - `W4G32Derive` = 装载期把 BF16 稠密件现量化成 g32 三件套
    //     （110 MB→28 MB/步；**只改草稿权重 ⇒ 只影响 AL**）。
    // 形状不达 g32 门的个别层（如 `shared_expert_gate` [1,2048]）由 `Linear::new`
    // 自己回落 f16 并记一条 warn —— 半量化是显式的，不是静默。
    if dense_plan == QuantPlan::W4G32Derive {
        owl_shared::log_info!(
            "load",
            "MTP 稠密件：装载期 W4A16 g32 量化（BF16 源 ⇒ packed_raw/w4_g32_scale/w4_g32_zp；\
             只影响草稿 AL）"
        );
    }
    let plan: crate::module::PlanSource<'_> = dense_plan.into();
    model.build_mtp_with(cfg, keys, 0, plan, Some(&mtp_spec))
}

async fn load_qwen4_dir_impl<D: DeviceClient>(
    dir: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: Option<PagedSpec>,
    head_plan: QuantPlan,
    dense_plan: QuantPlan,
    // MTP 稠密件的计划（`[spec] mtp_dense_quant` → `F16` / `W4G32Derive`；
    // `mtp=false` 档不消费）。只影响草稿权重 ⇒ 只影响 AL。
    mtp_dense_plan: QuantPlan,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    if ctx.shard == 0 || ctx.slice_id >= ctx.shard {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: slice_id={} / shard={} 非法",
            ctx.slice_id, ctx.shard
        )));
    }
    // **MTP 稠密量化的两道门**（`[spec] mtp_dense_quant = "w4g32"`；2026-12-14）：
    // ① 只在建 MTP 时才消费（非 MTP 档写它就是白写 ⇒ 响亮拒，不静默忽略）；
    // ② 只接单卡（派生 g32 的 zp 行轴按 out/8 打包，行切会错位）。
    if mtp_dense_plan == QuantPlan::W4G32Derive {
        if !ctx.mtp {
            return Err(ModelError::Msg(
                "[spec] mtp_dense_quant=w4g32 需要在建 MTP 的档（spec.draft=mtp + depth>0）；                 本档不建 MTP ⇒ 该键不生效，请删掉"
                    .into(),
            ));
        }
        if ctx.shard > 1 {
            return Err(ModelError::Msg(format!(
                "[spec] mtp_dense_quant=w4g32 只接单卡（shard={}）：派生 g32 的 zp 按 out/8                  打包，行切会错位",
                ctx.shard
            )));
        }
    }
    if !matches!(
        ctx.dtype,
        crate::contract::Dtype::F16 | crate::contract::Dtype::BF16
    ) {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: 非量化件只接 F16/BF16，得 {:?}",
            ctx.dtype
        )));
    }
    let cfg = Qwen4Cfg::from_path(&dir.join("config.json"))?;
    let want_quant = match (&cfg.quant, paged.as_ref().map(|p| p.quant)) {
        (Some(q), _) if q.method == "fp8" => {
            if q.weight_block != [128, 128] {
                return Err(ModelError::Msg(format!(
                    "Qwen4 loader: weight_block 必须是 [128,128]，得 {:?}",
                    q.weight_block
                )));
            }
            if let Some(p) = paged.as_ref() {
                if p.quant != PagedQuant::Fp8 {
                    return Err(ModelError::Msg(
                        "Qwen4 loader: 检查点是 FP8，但 PagedSpec.quant 不是 Fp8".into(),
                    ));
                }
            }
            PagedQuant::Fp8
        }
        (Some(q), spec) if q.method == "pack-quantized" => {
            if q.weight_block != [0, 0] || q.num_bits != 4 || q.symmetric {
                return Err(ModelError::Msg(format!(
                    "Qwen4 loader: pack-quantized 只接 4bit 非对称，得到 {:?}",
                    q
                )));
            }
            match spec {
                Some(q @ (PagedQuant::AwqG32 | PagedQuant::AwqG32A8)) => q,
                _ => {
                    return Err(ModelError::Msg(
                        "Qwen4 loader: AWQ(pack-quantized) 只接 Paged Experts 档（[store.moe] enabled = true）"
                            .into(),
                    ));
                }
            }
        }
        (Some(q), _) => {
            return Err(ModelError::Msg(format!(
                "Qwen4 loader: 只接 fp8 / pack-quantized，config 写的是 {}",
                q.method
            )));
        }
        (None, _) => {
            return Err(ModelError::Msg(
                "Qwen4 loader: config 缺 quantization_config（本入口只接 FP8 / AWQ 档）".into(),
            ));
        }
    };
    if let Some(p) = paged.as_ref() {
        if p.quant != want_quant {
            return Err(ModelError::Msg(format!(
                "Qwen4 loader: 检查点量化 {want_quant:?} ≠ PagedSpec {:?}",
                p.quant
            )));
        }
    }
    let t_all = std::time::Instant::now();
    let local_cfg = cfg.sharded(ctx.slice_id, ctx.shard)?;
    // **目录档的专家窗口（EP）未接线**（2026-12-17 复核）：
    //
    // `sharded()` 把 MoE 的切分轴定成「专家号」（`local_experts=E/world`），
    // 但目录档的 bank 由 `Qwen4BankSource` 交付，它的分片轴是 **FF 维**、
    // 没有专家窗口面。以前这个拒在 `Qwen4Model::new` 里以
    // 「PagedSpec.experts 256 ≠ 本地窗口 128（EP）」的形式报出来（理由错位，
    // 且已经白读了一遍 profile）；这里在**建 model 之前**用真实原因拒。
    if paged.is_some() && local_cfg.text.moe.local_experts != cfg.text.moe.num_experts {
        return Err(ModelError::Msg(format!(
            "Qwen4 loader: 目录档的专家窗口（EP）未接线（窗口 [{}, +{}) / 全局 E={}）——\
             TP 档请用 `format = gguf`（GGUF 由 `Qwen4GgufSource` 自担专家窗口）",
            local_cfg.text.moe.expert_base,
            local_cfg.text.moe.local_experts,
            cfg.text.moe.num_experts
        )));
    }
    let paged_for_mtp = paged.clone();
    let mut model = match paged {
        Some(spec) => {
            if spec.experts != local_cfg.text.moe.num_experts {
                return Err(ModelError::Msg(format!(
                    "Qwen4 paged: PagedSpec.experts {} ≠ cfg.num_experts {}",
                    spec.experts, local_cfg.text.moe.num_experts
                )));
            }
            Qwen4Model::new_with_ple_paged(&local_cfg, dense_plan, enable_ple, spec)?
        }
        None => Qwen4Model::new_with_ple(&local_cfg, dense_plan, enable_ple)?,
    };
    let t_model = t_all.elapsed();
    // lm_head 量化计划（I8W）：只换头槽，embed 表仍 F16。i8q/i8s
    // 由 `Qwen4BankSource` 按基权重 `[rows, cols]` 现派生（RTN per-row）。
    if head_plan != QuantPlan::F16 {
        if !matches!(head_plan, QuantPlan::I8W | QuantPlan::I8W8) {
            return Err(ModelError::Msg(format!(
                "Qwen4 loader: head_plan 只接 F16/I8W/I8W8，得到 {head_plan:?}"
            )));
        }
        model.embed = crate::layers::embedding::Embedding::new_untied_quant(
            local_cfg.text.vocab_size,
            local_cfg.text.hidden_size,
            head_plan,
        );
    }
    // 稠密 W4（2026-12-07）：W4A16Awq 的派生键归 AwqSource（裸 BF16 → RTN），
    // bank/PLE/I8 头键仍归 Qwen4BankSource。
    // **头最低 q8（2026-12-08 用户裁决）**：head 不走 W4/int4。
    let dense_w4 = matches!(dense_plan, QuantPlan::W4A16Awq);
    // dense W4 的 packed 键必须走**设备重排**（CPU 物化键不可矩形切）：
    // 源侧只交 `{base}.packed_raw` 矩形，上卡后 CtRepack 出 marlin 布局。
    let mut local_ctx;
    let ctx = if dense_w4 {
        local_ctx = *ctx;
        local_ctx.device_repack = true;
        &local_ctx
    } else {
        ctx
    };
    let t_src;
    let manifest = if dense_w4 {
        let src = open_qwen4_source_dense_w4(dir, &cfg, ctx.slice_id, ctx.shard)?;
        // **MTP 头必须在 `eval_load` 之前建**（源在 eval_load 后释放；施工单 §12）。
        // MTP 的稠密件是 bf16（无 `_packed`）⇒ 计划从**普通源**取，不走 dense-W4 派生键。
        if ctx.mtp {
            let src_mtp = open_qwen4_source_sharded(dir, &cfg, ctx.slice_id, ctx.shard)?;
            build_awq_mtp(
                &mut model,
                &local_cfg,
                &src_mtp,
                paged_for_mtp.as_ref(),
                true,
                mtp_dense_plan,
            )?;
        }
        t_src = t_all.elapsed();
        eval_load(&model, face, &src, ctx).await?
    } else {
        let src = open_qwen4_source_sharded(dir, &cfg, ctx.slice_id, ctx.shard)?;
        build_awq_mtp(
            &mut model,
            &local_cfg,
            &src,
            paged_for_mtp.as_ref(),
            ctx.mtp,
            mtp_dense_plan,
        )?;
        t_src = t_all.elapsed();
        eval_load(&model, face, &src, ctx).await?
    };
    if ctx.debug_tap {
        // 装载三段账（2026-12-06 装载性能）：model 构造 / 源索引 / 权重 eval_load。
        owl_shared::log_info!(
            "load-outer",
            "model={:.2}s source_index={:.2}s eval_load={:.2}s",
            t_model.as_secs_f32(),
            (t_src - t_model).as_secs_f32(),
            (t_all.elapsed() - t_src).as_secs_f32()
        );
    }
    Ok((model, manifest))
}

use crate::formats::qwen4_gguf_source::Qwen4GgufSource;

/// **GGUF 档装载**（2026-12-12）：单文件（可 split 多片）直接进 `Qwen4Model`。
///
/// 源类型 = [`crate::formats::qwen4_gguf_source::Qwen4GgufSource`]。
///
/// 与目录档的区别**只在源与计划**：
/// - 源 = [`Qwen4GgufSource`]（块字节原样 + 行置换 + 值变换，零解量化驻留）；
/// - 计划 = `PlanSource::keyed(&src, LlamaFamily("model.language_model"), facts)`
///   （逐张量型；`norm_baked_plus_one` 实测为真、`merged_segments_may_differ` 真）。
///
/// 构造期尾声：`src.take_unresolved()` 非空 ⇒ **响亮拒**（构造器自担）。
pub async fn load_qwen4_gguf_dir<D: DeviceClient>(
    first_shard: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: Option<PagedSpec>,
) -> Result<(Qwen4Model, LoadManifest, Qwen4GgufSource), ModelError> {
    load_qwen4_gguf_dir_ex(first_shard, face, ctx, enable_ple, paged, false).await
}

/// 同上 + **建 MTP 头**（`build_mtp = true` ⇒ boot 期多装 ≈546 MiB 草稿权重）。
pub async fn load_qwen4_gguf_dir_ex<D: DeviceClient>(
    first_shard: &Path,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: Option<PagedSpec>,
    build_mtp: bool,
) -> Result<(Qwen4Model, LoadManifest, Qwen4GgufSource), ModelError> {
    let src = Qwen4GgufSource::open(first_shard)?;
    let out =
        load_qwen4_gguf_from_ex(&src, face, ctx, enable_ple, paged, build_mtp).await?;
    Ok((out.0, out.1, src))
}

/// 同上，但源**已打开**（引擎侧还要用同一份 mmap 播种专家 bank ⇒ 一次开、两处用）。
pub async fn load_qwen4_gguf_from<D: DeviceClient>(
    src: &Qwen4GgufSource,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: Option<PagedSpec>,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    load_qwen4_gguf_from_ex(src, face, ctx, enable_ple, paged, false).await
}

/// 同上 + **建 MTP 头**（2026-12-13 W19；`build_mtp` 必须在 `eval_load` 之前）。
pub async fn load_qwen4_gguf_from_ex<D: DeviceClient>(
    src: &Qwen4GgufSource,
    face: &mut D,
    ctx: &LoaderCtx,
    enable_ple: bool,
    paged: Option<PagedSpec>,
    build_mtp: bool,
) -> Result<(Qwen4Model, LoadManifest), ModelError> {
    use crate::module::{LlamaFamily, PlanSource, SourceFacts};

    let cfg = src.kv().to_qwen4_cfg()?;
    // **流水线段**（2026-12-13 M1）：只裁层表（不切维度）；`stage` 仍需
    // 传给模型（绝对层号不在裁过的 cfg 里）。非 GGUF 档在引擎侧已拒。
    let cfg = match ctx.stage {
        Some(st) => cfg.staged(st)?,
        // **TP（2026-12-17 补齐）**：GGUF 档此前只接 stage、**没接 shard** ——
        // 模型侧仍按**全量几何**建层（`w.shape` = 全量 8192 行），而装载面
        // `build_shard_pass` 照 `world` 去 inflate ⇒ span 指向段外（实测报
        // 「in_proj_qkv 字节区间越界 11534336+5767168 > 11534336」）。
        // 与检查点目录档（`cfg.sharded`，见本文件上方）同律。
        None if ctx.shard > 1 => cfg.sharded(ctx.slice_id, ctx.shard)?,
        None => cfg,
    };
    // **TP 分片档**（2026-12-17）：Qwen4 GGUF 的分片由**源自担**
    // （`Qwen4GgufSource::owns_shard`）—— 量化列的块算术 + v-head tiled 列序 +
    // per-rank 列序表，通用 span 包装器表达不了。这里必须在 `eval_load` 之前设。
    src.set_shard((ctx.shard > 1).then_some(crate::formats::gguf::shard::ShardSel {
        id: ctx.slice_id,
        world: ctx.shard,
        // Qwen4 的 lm_head 不切词表（`[model] head_quant = off` ⇒ 整表复制）
        head_split: false,
    }))?;
    let keys = LlamaFamily::new("model.language_model");
    // **源事实 = GGUF 族**（2026-12-13）：`vhead_tiled_columns` 必须为真 ——
    // 文件里 `ssm_out` 的内维是 ggml tiled 序，GDN 据它索要激活侧列序表
    // （`ssm_out_perm`，见 `GatedDeltaNet::new` 的 `need_col_perm`）。
    // 漏了这一条 = ssm_out 吃错列序，输出**整体乱码**（点火首跑的实案）。
    //
    // `norm_baked_plus_one` **故意置 false**：源在 `take()` 里已把 HC norm 的
    // `+1` 还原成 HF 值（与 `ssm_a` 同族的值变换）⇒ 模型侧按 HF 语义走。
    let facts = SourceFacts {
        norm_baked_plus_one: false,
        // **TP 档**：本 rank 的列序由分片几何决定（`atom | hv` ⇒ grouped 窗口；
        // `atom > hv` ⇒ 原子序 + per-rank 表）—— GDN 的列序表判据消费它。
        tp_rank_shard: ctx.shard > 1,
        ..SourceFacts::GGUF
    };
    let plan = PlanSource::keyed(src, &keys, facts);
    let mut model = match ctx.stage {
        Some(st) => Qwen4Model::new_stage_src(&cfg, plan, enable_ple, paged.clone(), st)?,
        None => Qwen4Model::new_full_src(&cfg, plan, enable_ple, paged.clone())?,
    };
    if build_mtp {
        // **MTP 必须在此之前构造**：`eval_load` 之后源就释放了，没有第二次机会。
        //
        // ⚠️ **MTP 的专家块型与主干不同**（施工单 §34.2 实测：主干
        // gate/up = IQ4_XS、down = Q4_K，而 MTP 的 `blk.40.ffn_*_exps` 三件
        // 都是 **Q5_K**）⇒ 它的 `PagedSpec.quant` 必须**从 MTP 块自己的
        // 张量事实**派生，不能沿用主干的（否则核按 Q4_K 的 288 B/行去读
        // Q5_K 的 352 B/行 bank —— 装载期形状门当场拒）。
        let mtp_paged = qwen4_gguf_mtp_paged_spec(src, cfg.text.moe.local_experts)?;
        model.build_mtp(&cfg, plan, Some(&mtp_paged))?;
    }
    let manifest = eval_load(&model, face, src, ctx).await?;
    Ok((model, manifest))
}

/// **MTP 块的专家规格**（W20/W4）：类型取 **MTP 块自己**的张量事实。
///
/// Qwen4 GGUF 实测：主干 gate/up = IQ4_XS、down = Q4_K，而 `blk.{trunk}` 的
/// 三件**都是 Q5_K** ⇒ 两者不能共用一个 `PagedSpec`（核的行宽由它定）。
pub fn qwen4_gguf_mtp_paged_spec(
    src: &Qwen4GgufSource,
    local_experts: usize,
) -> Result<PagedSpec, ModelError> {
    use crate::layers::moe::paged::{GgufExpertTys, PagedQuant};
    let kv = src.kv();
    let trunk = kv.trunk_layers();
    let tys = GgufExpertTys {
        gate: kv.expert_facts(src.set(), trunk, "gate")?.ty,
        up: kv.expert_facts(src.set(), trunk, "up")?.ty,
        down: kv.expert_facts(src.set(), trunk, "down")?.ty,
    };
    // 槽数 = **本地**专家数（EP 窗口；单卡 = 全局 E）。
    PagedSpec::new_with_quant(local_experts, local_experts, PagedQuant::Gguf(tys))
        .map_err(ModelError::Msg)
}

/// **GGUF 档的 Paged Experts 规格**（2026-12-13）：类型取**文件事实**
/// （Qwen4 实测 gate/up = IQ4_XS、down = Q4_K），槽数 = 专家数（K=E 全驻留）。
pub fn qwen4_gguf_paged_spec(
    src: &Qwen4GgufSource,
    local_experts: usize,
) -> Result<PagedSpec, ModelError> {
    use crate::layers::moe::paged::{GgufExpertTys, PagedQuant};
    let kv = src.kv();
    let tys = GgufExpertTys {
        gate: kv.expert_facts(src.set(), 0, "gate")?.ty,
        up: kv.expert_facts(src.set(), 0, "up")?.ty,
        down: kv.expert_facts(src.set(), 0, "down")?.ty,
    };
    // 槽数 = **本地**专家数（EP 窗口；单卡 = 全局 E）。
    PagedSpec::new_with_quant(local_experts, local_experts, PagedQuant::Gguf(tys))
        .map_err(ModelError::Msg)
}

/// **从检查点读 PLE 的 n-gram 布局三件套**（2026-12-05）。
///
/// 表的大表行序 = `layer_multipliers` / `ngram_heads_vocab_sizes` /
/// `ngram_heads_offsets` 三块 I64 buffer 定义；`synthesize` 只是复算，
/// 生产必须用**检查点真值**（复算漂移 = 行号错位、不报错只变蠢）。
pub fn load_ple_layout(
    dir: &Path,
    cfg: &Qwen4Cfg,
) -> Result<crate::ple::hash::NgramLayout, ModelError> {
    let ple = cfg
        .text
        .ple
        .as_ref()
        .ok_or_else(|| ModelError::Msg("PLE 布局: 本档配置无 PLE".into()))?;
    let base = format!(
        "model.language_model.layers.{}.ple.ple_embedding",
        ple.layer_index - 1
    );
    let (maps, raw) = super::mmap::open_raw_index(dir)?;
    let mut read_i64 = |suffix: &str| -> Result<Vec<i64>, ModelError> {
        let key = format!("{base}.{suffix}");
        let e = raw
            .get(&key)
            .ok_or_else(|| ModelError::Msg(format!("PLE 布局: 检查点缺 {key}")))?;
        if !matches!(e.dtype, safetensors::Dtype::I64) {
            return Err(ModelError::Msg(format!(
                "PLE 布局: {key} dtype {:?} ≠ I64",
                e.dtype
            )));
        }
        let b = maps[e.map_ix].bytes(e.start, e.nbytes);
        Ok(b.chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("8B 对齐由 chunks_exact 保证")))
            .collect())
    };
    let multipliers = read_i64("layer_multipliers")?;
    let sizes = read_i64("ngram_heads_vocab_sizes")?;
    let offsets = read_i64("ngram_heads_offsets")?;
    crate::ple::hash::NgramLayout::from_checkpoint(&multipliers, &sizes, &offsets, ple.ngram_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_geom_rejects_non_128_shapes() {
        let cfg = Qwen4Cfg::from_json_str(
            r#"{"text_config":{
              "vocab_size":64,"hidden_size":120,"num_hidden_layers":1,
              "num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,
              "max_position_embeddings":32,"rms_norm_eps":1e-6,
              "layer_types":["full_attention"],
              "linear_num_key_heads":2,"linear_num_value_heads":4,
              "linear_key_head_dim":32,"linear_value_head_dim":32,
              "linear_conv_kernel_dim":4,"output_gate_type":"sigmoid",
              "num_experts":4,"num_experts_per_tok":2,
              "moe_intermediate_size":128,"shared_expert_intermediate_size":128,
              "norm_topk_prob":true,"hc_count":2,"hc_lowrank":4,
              "indexer_n_heads":1,"indexer_kv_heads":1,"indexer_head_dim":64,
              "indexer_budget":8,"indexer_compress_ratio":4,
              "partial_rotary_factor":1.0,
              "rope_parameters":{"rope_theta":10000.0},
              "eos_token_id":0}}"#,
        )
        .unwrap();
        assert!(Qwen4BankGeom::from_cfg(&cfg).is_err());
    }
}

#[cfg(test)]
mod official_layout {
    use super::*;
    use crate::module::{Loadable, WeightSource};

    /// 真机门（可选，纯 host）：官方 40 层布局的**每一个 Want** 都能在源里
    /// 找到，且元素数与形状一致。bank 会逐 expert 检查 256 个子键。
    ///
    /// `OWL_QWEN4_FP8=<官方目录> cargo test -p owl-models --lib
    ///  formats::qwen4_load::official_layout -- --nocapture`
    #[test]
    fn official_layout_has_no_missing_keys() {
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            crate::testkit::skip_note();
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let cfg = Qwen4Cfg::from_path(&dir.join("config.json")).expect("config");
        for (slice_id, world) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let local_cfg = cfg.sharded(slice_id, world).expect("local cfg");
            let model = Qwen4Model::new(&local_cfg, QuantPlan::F16).expect("model");
            let src = open_qwen4_source_sharded(&dir, &cfg, slice_id, world).expect("bank source");
            let mut ctx = LoaderCtx::default();
            ctx.dtype = crate::contract::Dtype::F16;
            ctx.shard = world;
            ctx.slice_id = slice_id;
            let mut ops = model.layout(&ctx);
            let spans =
                crate::formats::shard::build_shard_pass(&mut ops, &ctx).expect("build_shard_pass");
            let sharded = crate::formats::shard::ShardedSource::new(&src, spans);
            let mut banks = 0usize;
            for w in ops.wants() {
                let want: usize = w.shape.iter().product();
                if let Some(n) = src.check_bank(&w.key).expect("bank 子键") {
                    banks += 1;
                    assert_eq!(n, want, "bank {} 元素数不符", w.key);
                } else {
                    let got = sharded.elem_len(&w.key).expect("源 elem_len");
                    assert_eq!(
                        got,
                        Some(want),
                        "布局键 {} 缺少或元素数不符（声明 {}；shard {slice_id}/{world}）",
                        w.key,
                        want
                    );
                }
            }
            assert_eq!(banks, 40 * 6, "每层 6 个 bank：gate/up/down × (w,scale)");
            println!(
                "[qwen4-load] shard {slice_id}/{world}: {} wants / {banks} banks 全部命中",
                ops.wants().len()
            );
        }
    }
}

#[cfg(test)]
mod official_load_smoke {
    use super::*;
    use crate::testkit::{gpu_client, gpu_enabled, skip_note};

    /// 真机装载烟测（可选，重）：装**单个 TP rank** 的完整文本权重
    /// （40 层 + bank；PLE 不在本入口）。默认不跑，避免占用 3090。
    ///
    /// `OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<dir> OWL_QWEN4_LOAD=1 cargo test`
    #[tokio::test]
    async fn official_tp_rank_loads_full_text_weights() {
        if std::env::var("OWL_QWEN4_LOAD").ok().as_deref() != Some("1") {
            skip_note();
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            skip_note();
            return;
        };
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let dir = std::path::PathBuf::from(dir);
        let tap = std::env::var_os("OWL_QWEN4_LOAD_TAP").is_some();
        if tap {
            let _ = owl_shared::log::init_logger(owl_shared::log::LogConfig {
                level: owl_shared::log::LVL_INFO,
                ..Default::default()
            });
        }
        let mut gpu = gpu_client().await;
        let ctx = LoaderCtx {
            mtp: false,
            dtype: crate::contract::Dtype::F16,
            shard: 2,
            slice_id: 0,
            // 诊断面（测试专用）：逐键分相与 staging 计划上屏。
            debug_tap: tap,
            ..Default::default()
        };
        let (model, manifest) = load_qwen4_dir(&dir, &mut gpu, &ctx)
            .await
            .expect("Qwen4 TP rank0 装载");
        let bytes: usize = manifest
            .entries()
            .iter()
            .map(|e| e.shape.iter().product::<usize>() * e.dtype.size_bytes())
            .sum();
        println!(
            "[qwen4-load] rank0: {} 键 / {:.2} GiB / {} layers",
            manifest.entries().len(),
            bytes as f64 / (1u64 << 30) as f64,
            model.layers.len()
        );
        drop(model);
        gpu.close().await.expect("gpu close");
    }
}

/// **GGUF 上卡冒烟**（2026-12-12；`OWL_QWEN4_GGUF_DIR=<UD-IQ4_XS 目录>` 时真跑）。
///
/// 只验"**权重落卡 + 每个 want 都落地 + 无未解析键**"，不做前向（前向要等
/// 专家 `PagedQuant::Gguf` 臂）；`enable_ple=false` + `paged` 先绕开 E-bank 与 PLE 表。
#[cfg(test)]
mod gguf_gpu {
    use super::*;
    use crate::module::Loadable;
    use crate::layers::hyper::HyperConnection;
    use owl_macros::owl_test;

    fn first_shard() -> Option<std::path::PathBuf> {
        let dir = std::env::var("OWL_QWEN4_GGUF_DIR").ok()?;
        std::fs::read_dir(&dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.to_string_lossy().contains("-00001-of-"))
    }

    /// **MoE 层级金标**（2026-12-13）：GGUF 专家槽 bank + `routed_forward_paged_prepared`
    /// 的整条 MoE 链（q8_1 激活 → 专家 GEMM → silu → down → 加权 combine），
    /// 与**独立 CPU f32 参考**（同一份 GGUF 字节 dequant 后手算）对拍。
    ///
    /// 为什么必须有这条（本轮教训）：逐算子对拍全绿、逐张量 cos 全绿，但**层**仍然
    /// 可能错 —— 派发/`off[]`/combine/量化组装的错都不在单算子面上。本门把
    /// 「t=2（prefill 形）」与「t=1（decode 形）」各跑一遍，并用 CPU 参考钉值。
    /// **HC 层级金标（融合 vs 展开链）**（2026-12-13）：同一份 GGUF 权重，
    /// `HcFusion::Fused`（`hc_norm_concat → g32/marlin down → scale_silu →
    /// hc_up_mix / hc_mix_gate_inject`）与 `HcFusion::Off`（逐 stream 展开：
    /// narrow + sigmoid_gate_mul + add + abs 平均）必须给出同一个 `mixed`
    /// （与同一张 `injection` 标量表）。
    ///
    /// 为什么要有：`HcMixGateInject` 的 **t≤16 分支**（col=256、一列一线程）是
    /// decode 专属路径 —— 历史上"t≤16 只写半列"的乱码就出在这一族；层金标
    /// 把这条链在 t=1（decode）与 t=5（verify）钉死。
    /// **embed / lm_head 层级金标**（2026-12-13）：块槽表的查行（`GgufDequantRows`）
    /// 与头 GEMM（`GgufGemm` Q6_K）分别对 CPU f32 参考。
    ///
    /// 为什么单列：这两件是 12-13 才从「F16 元素槽」改成「块槽 + 核内解量化」的，
    /// 也是 prefill 首次出现废输出的时间点 —— 查表/头的行序或块口径错一位，
    /// 整条 prompt 就是垃圾（且不报错）。
    /// **专家 MMA 档 vs 稠密 MMQ2**（2026-12-13 W3）—— 开锁第一门。
    ///
    /// 用 `slots = 1` 把 MoE 分支退化成稠密矩阵乘：`bounds = [0, m]`、
    /// `ids = 0..m-1`。此时专家档与现役 dense `GgufMmq2` 应当**逐位相同**
    /// （同一 `mul_mat_q` 体、同 int8 累加序；J 不同只影响 y-tile 划分，不改
    /// 每个输出元素的累加顺序）。**任何非零差 = 参数映射接错**（权重槽基址 /
    /// bounds / ids / ncols_y / stride_col_dst），先在这里抓到，别等整模。
    #[owl_test(gpu)]
    async fn gpu_gguf_expert_mmq_matches_dense_mmq2() {
        use crate::layers::moe::expert_gemm::expert_gguf_mmq;
        use crate::ops::SemanticKernel;
        use crate::TensorOps;
        use owl_kernels::family::gguf as famg;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let (set, kv) = (src.set(), src.kv());
        let ef = kv.expert_facts(set, 0, "gate").expect("专家事实");
        let (rows, k) = (ef.ff, ef.inner);
        let (blk, _) = kv.expert_slice(set, 0, "gate", 0).expect("专家 0 切片");
        let bank = TensorOps::from_host(Dtype::U8, vec![rows, ef.row_bytes], blk);
        let m = 48usize; // < J*2，仍能吃满一个 48 行 tile
        let xb: Vec<u8> = (0..m * k)
            .map(|i| half::f16::from_f32(((i as f32) * 0.011).sin() * 1.2).to_le_bytes())
            .flat_map(|b| b)
            .collect();
        let x = TensorOps::from_host(Dtype::F16, vec![m, k], &xb);
        let mut gpu = crate::testkit::gpu_client().await;

        // ① 稠密档（现役路径）：J 由 m 选（48 → 64）
        let m_pad_dense = famg::mmq2_xq_tokens(m);
        let xq_d = TensorOps::call(SemanticKernel::GgufMmq2QuantD4)
            .arg(&x)
            .arg_i32(m_pad_dense as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(
                Dtype::U8,
                vec![k / famg::MMQ2_QK, m_pad_dense * famg::MMQ2_Q8_1_BLOCK_BYTES],
            );
        let y_dense = TensorOps::call(SemanticKernel::GgufMmq2)
            .arg(&bank)
            .arg(&xq_d)
            .arg_i32(rows as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[ef.ty.code() as usize, m, rows])
            .with_shape(Dtype::F16, vec![m, rows]);

        // ② 专家档（slots=1）
        for j in [famg::EXPERT_MMQ_J, famg::EXPERT_MMQ_J_LARGE, famg::EXPERT_MMQ_J_XL] {
        let m_pad = famg::expert_mmq_m_pad(m, j);
        let xq_e = TensorOps::call(SemanticKernel::GgufMmq2QuantD4)
            .arg(&x)
            .arg_i32(m_pad as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(
                Dtype::U8,
                vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
            );
        let bounds_bytes: Vec<u8> = [0u32, m as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bounds = TensorOps::from_host(Dtype::U32, vec![2], &bounds_bytes);
        let ids_bytes: Vec<u8> = (0..m_pad as u32).flat_map(|v| v.to_le_bytes()).collect();
        let ids = TensorOps::from_host(Dtype::U32, vec![m_pad], &ids_bytes);
        let y_expert = expert_gguf_mmq(
            &bank, ef.ty, &xq_e, &bounds, &ids, m, m_pad, rows, k, 1, j,
        );

        let a = crate::testkit::harvest_f16(&mut gpu, &y_dense).await;
        let b = crate::testkit::harvest_f16(&mut gpu, &y_expert).await;
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let mx = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        eprintln!(
            "[gguf-expert-mmq] {} slots=1 J={j} vs dense mmq2: max|Δ|/max = {:.3e}",
            ef.ty.name(),
            md / mx
        );
        assert!(
            md / mx < 3e-3,
            "专家 MMA 档与稠密 MMQ2 不一致（J={j}，{:.3e}）—— 参数映射接错",
            md / mx
        );
        }
    }

    /// **专家 MMA 列内循环版（P7）vs 现役档**：同 ABI、同 tile body、同顺序 ⇒
    /// **逐位相同**。这里刻意造 **多 tile** 的分布（4 专家、entries=1024 ⇒
    /// 每专家 ~256 行 > J=208 ⇒ `jt` 循环跑 2 圈），把循环边界也钉住。
    #[owl_test(gpu)]
    async fn gpu_gguf_expert_mmq_jt_matches_base() {
        use crate::layers::moe::expert_gemm::{
            expert_gguf_bounds, expert_gguf_ids, expert_gguf_mmq, expert_gguf_mmq_jt,
            gguf_quant_act_mmq,
        };
        use crate::TensorOps;
        use owl_kernels::family::gguf as famg;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let (set, kv) = (src.set(), src.kv());
        let slots = 4usize;
        let picks = [0usize, 3, 7, 200];
        let entries = 1024usize; // ⇒ 每专家 256 行，> J=208 ⇒ 2 个 m-tile
        let j = famg::EXPERT_MMQ_J_XL;
        let m_pad = famg::expert_mmq_m_pad(entries, j);
        // 只测 gate（IQ4_XS）：down 的 K 不同，本门验的是循环/散射，与型无关
        let ef = kv.expert_facts(set, 0, "gate").expect("专家事实");
        let (rows, k) = (ef.ff, ef.inner);
        let mut bank = Vec::with_capacity(slots * ef.expert_bytes);
        for e in picks {
            let (b, _) = kv.expert_slice(set, 0, "gate", e).expect("切片");
            bank.extend_from_slice(b);
        }
        let bank = TensorOps::from_host(Dtype::U8, vec![slots * rows, ef.row_bytes], &bank);
        // bounds：4 段各 256 行（均匀，正好吃满 2 个 tile）
        let bounds_bytes: Vec<u8> = (0..=slots as u32)
            .flat_map(|i| (i * (entries as u32 / slots as u32)).to_le_bytes())
            .collect();
        let bounds = TensorOps::from_host(Dtype::U32, vec![slots + 1], &bounds_bytes);
        let ids_bytes: Vec<u8> = (0..m_pad as u32).flat_map(|v| v.to_le_bytes()).collect();
        let ids = TensorOps::from_host(Dtype::U32, vec![m_pad], &ids_bytes);
        let xb: Vec<u8> = (0..entries * k)
            .map(|i| half::f16::from_f32(((i as f32) * 0.011).sin() * 1.2).to_le_bytes())
            .flat_map(|b| b)
            .collect();
        let x = TensorOps::from_host(Dtype::F16, vec![entries, k], &xb);
        let xq = gguf_quant_act_mmq(&x, entries, m_pad, k, ef.ty);
        let mut gpu = crate::testkit::gpu_client().await;
        let a = crate::testkit::harvest_f16(
            &mut gpu,
            &expert_gguf_mmq(&bank, ef.ty, &xq, &bounds, &ids, entries, m_pad, rows, k, slots, j),
        )
        .await;
        let b = crate::testkit::harvest_f16(
            &mut gpu,
            &expert_gguf_mmq_jt(&bank, ef.ty, &xq, &bounds, &ids, entries, m_pad, rows, k, slots, j),
        )
        .await;
        let md = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!(
            "[gguf-expert-mmq-jt] 4 专家 × 256 行（2 个 m-tile）vs 现役档: max|Δ| = {md:.3e}"
        );
        assert_eq!(md, 0.0, "列内循环版与现役档不逐位相等（{md:.3e}）");

        // ── **P8 多 J 分档（2026-12-13 W14）**：核内按专家行数选 72/136/208。
        // 两套分布：①均匀 256 行（走 J=208 列窗循环 2 圈）；
        //            ②混合 60/100/180/684 行（一路踩过 72 / 136 / 208 单窗 / 208 循环
        //              四个分支）——J 只划分列窗，不改沿 k 的累加序 ⇒ 必须**逐位相同**。
        use crate::layers::moe::expert_gemm::expert_gguf_mmq_jtb;
        let mut bad_cases: Vec<(&str, f32)> = Vec::new();
        for (tag, cuts) in [
            ("uniform-256", vec![0u32, 256, 512, 768, 1024]),
            ("mixed-60/100/180/684", vec![0u32, 60, 160, 340, 1024]),
            ("mixed-120/170/60/674", vec![0u32, 120, 290, 350, 1024]),
            // 单档隔离：只让 4 号专家有 c 行（前三个空槽直接早退）
            ("only-c60", vec![0u32, 0, 0, 0, 60]),
            ("only-c100", vec![0u32, 0, 0, 0, 100]),
            ("only-c120", vec![0u32, 0, 0, 0, 120]),
            ("only-c170", vec![0u32, 0, 0, 0, 170]),
            ("only-c250", vec![0u32, 0, 0, 0, 250]),
            ("only-c72", vec![0u32, 0, 0, 0, 72]),
            ("only-c73", vec![0u32, 0, 0, 0, 73]),
        ] {
            let bounds_bytes: Vec<u8> = cuts.iter().flat_map(|v| v.to_le_bytes()).collect();
            let bounds = TensorOps::from_host(Dtype::U32, vec![slots + 1], &bounds_bytes);
            // 基准档也用**同一份 cuts**（第一轮拿旧 bounds 比是台子自身的错）
            let bc = crate::testkit::harvest_f16(
                &mut gpu,
                &expert_gguf_mmq(&bank, ef.ty, &xq, &bounds, &ids, entries, m_pad, rows, k, slots, j),
            )
            .await;
            let c = crate::testkit::harvest_f16(
                &mut gpu,
                &expert_gguf_mmq_jtb(&bank, ef.ty, &xq, &bounds, &ids, entries, m_pad, rows, k, slots),
            )
            .await;
            // **只比"写过的行"**：`bounds[slots]` 之后的行没有任何专家覆盖 ⇒ 输出
            // 仍是池里的残留（两档残留不同 ⇒ 假 inf）。本门只钉数值一致性，不比垃圾。
            let written = (*cuts.last().unwrap() as usize) * rows;
            let md2 = bc[..written]
                .iter()
                .zip(&c[..written])
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("[gguf-expert-mmq-jtb] {tag} vs 现役档: max|Δ| = {md2:.3e}");
            bad_cases.push((tag, md2));
        }
        let bad: Vec<_> = bad_cases.iter().filter(|(_, d)| *d != 0.0).collect();
        assert!(bad.is_empty(), "多 J 分档版与现役档不逐位相等: {bad:?}");
    }

    /// **embed 查表金标**（2026-12-13）：块槽 + `GgufDequantRows` 的三行查表
    /// 与 CPU `dequant_all` 参考逐元素一致。
    ///
    /// 本门就是那场数值立案的告破点：Q5_K 的块解量化是 **64 线程协作**
    /// （`tid/16`），而 `rows_geom` 按 32 线程发 ⇒ 每块只写前 128 个元素、
    /// 后半是槽里的残留 ⇒ 整模从第一个 token 起全错（rel 0.64、与表零相关）。
    /// **embed 查表金标**（2026-12-13）：块槽 + `GgufDequantRows` 的三行查表
    /// 与 CPU `dequant_all` 参考逐元素一致。
    ///
    /// 本门就是那场数值立案的告破点：Q5_K 的块解量化是 **64 线程协作**
    /// （`tid/16`），而 `rows_geom` 按 32 线程发 ⇒ 每块只写前 128 个元素、
    /// 后半是槽里的残留 ⇒ 整模从第一个 token 起全错（rel 0.64、与表零相关）。
    #[owl_test(gpu)]
    async fn gpu_gguf_embed_lookup_matches_cpu() {
        use crate::formats::gguf::dequant::dequant_all;
        use crate::layers::embedding::Embedding;
        use crate::TensorOps;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let kv = src.kv();
        let (v, h) = (kv.vocab_size, kv.embedding_length);
        let keys = crate::module::LlamaFamily::new("model.language_model");
        let facts = crate::module::SourceFacts::GGUF;
        let plan = crate::module::PlanSource::keyed(&src, &keys, facts);
        let emb = Embedding::new_untied_head_two_plans(
            v,
            v,
            h,
            plan.at("model.language_model.embed_tokens.weight", v, h),
            plan.head(v, h),
        )
        .expect("embed/head");
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            ..Default::default()
        };
        let mut gpu = crate::testkit::gpu_client().await;
        let view = LayerView { src: &src, layer: 0 };
        crate::formats::load::eval_load(&emb, &mut gpu, &view, &ctx)
            .await
            .expect("embed/head 装载");
        // ---- ① 查表：3 个 token 行 ----
        let ids = [0u32, 760, 200_000];
        let idv: Vec<f32> = ids.iter().map(|x| *x as f32).collect();
        let ids_t = TensorOps::from_host(
            Dtype::F32,
            vec![ids.len()],
            &idv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        );
        // ---- ⓪ 先用**文件字节直接建槽**跑同一个核（把 kernel 与 load 分开）----
        {
            let kf = src.kv().key_facts(src.set(), "model.language_model.embed_tokens.weight").unwrap();
            let raw = src.set().tensor_bytes(&kf.phys).unwrap();
            let w = TensorOps::from_host(Dtype::U8, vec![kf.rows, kf.row_bytes], raw);
            let y0 = TensorOps::call(crate::ops::SemanticKernel::GgufDequantRows)
                .arg(&w)
                .arg(&ids_t)
                .arg_i32(kf.inner as i32)
                .arg_i32(ids.len() as i32)
                .arg_i32(kf.rows as i32)
                .aux(&[kf.ty.code() as usize, ids.len(), kf.inner])
                .with_shape(Dtype::F16, vec![ids.len(), kf.inner]);
            let g0 = crate::testkit::harvest_f16(&mut gpu, &y0).await;
            let t2 = src
                .take("model.language_model.embed_tokens.weight")
                .expect("take")
                .expect("表");
            let (mut md, mut sc) = (0f32, 0f32);
            for (n, id) in ids.iter().enumerate() {
                for j in 0..h {
                    let want = t2[*id as usize * h + j];
                    md = md.max((g0[n * h + j] - want).abs());
                    sc = sc.max(want.abs());
                }
            }
            let rel = md / sc.max(1e-12);
            eprintln!("[gguf-emb] 裸核（文件字节直建槽）：max|Δ|/max = {rel:.3e}  ← kernel 面");
            assert!(rel < 2e-2, "GgufDequantRows 与 CPU 参考差 {rel:.3e}（块线程数/行序？）");
        }
        let y = emb.embed(&ids_t, ids.len());
        let got = crate::testkit::harvest_f16(&mut gpu, &y).await;
        // 整表一次（f32）后按行切（参考侧只看 3 行）
        let table = src
            .take("model.language_model.embed_tokens.weight")
            .expect("take")
            .expect("表");
        let mut maxd = 0f32;
        let mut scale = 0f32;
        for (n, id) in ids.iter().enumerate() {
            let row = &table[*id as usize * h..(*id as usize + 1) * h];
            for j in 0..h {
                let g = got[n * h + j];
                maxd = maxd.max((g - row[j]).abs());
                scale = scale.max(row[j].abs());
            }
        }
        // 诊断：给 id 0 的返回行在整表里找**最相似的源行**（行映射偏了会直接现形）
        {
            let got0 = &got[..h];
            let mut best = (0usize, f64::MIN);
            for r in 0..v {
                let row = &table[r * h..(r + 1) * h];
                let dot: f64 = row
                    .iter()
                    .zip(got0)
                    .map(|(a, b)| *a as f64 * *b as f64)
                    .sum();
                if dot > best.1 {
                    best = (r, dot);
                }
            }
            eprintln!("[gguf-emb] id=0 返回行的最相似源行 = {}（dot {:.3}）", best.0, best.1);
        }
        let rel = maxd / scale.max(1e-12);
        eprintln!("[gguf-emb] 查表 3 行：max|Δ|/max = {rel:.3e}");
        assert!(rel < 2e-2, "embed 查表与 CPU 参考差 {rel:.3e}（行序/块口径错？）");
        gpu.close().await.expect("server 关机");
    }

    #[owl_test(gpu)]
    async fn gpu_gguf_hc_fused_matches_chain_at_t1() {
        use crate::layers::hyper::{HcFusion, HyperRole};
        use crate::TensorOps;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let kv = src.kv();
        let cfg = kv.to_qwen4_cfg().expect("cfg");
        let t = &cfg.text;
        let (hc, h, low) = (t.hc_count, t.hidden_size, t.hc_lowrank);
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            ..Default::default()
        };
        let mut gpu = crate::testkit::gpu_client().await;
        // 两份同权重：融合档 / 展开链档
        let mut make = |fusion: HcFusion| {
            let keys = crate::module::LlamaFamily::new("model.language_model");
            let plan = crate::module::PlanSource::keyed(
                &src,
                &keys,
                crate::module::SourceFacts::GGUF,
            )
            .at_layer(0);
            let layer = HyperConnection::new_src(
                HyperRole::Attention,
                Some(0),
                hc,
                h,
                low,
                t.rms_norm_eps,
                plan,
            )
            .with_fusion(fusion);
            layer
        };
        let fused = make(HcFusion::Fused);
        let chain = make(HcFusion::Off);
        // 同一输入：4 条流（f16 先舍入）
        let n = 8 * h;
        let sv: Vec<f32> = (0..n)
            .map(|i| half::f16::from_f32(((i as f32) * 0.011).sin() * 0.7).to_f32())
            .collect();
        for tt in [1usize, 5usize] {
            let streams: Vec<TensorOps> = (0..hc)
                .map(|c| {
                    let b: Vec<u8> = sv[..tt * h]
                        .iter()
                        .flat_map(|v| half::f16::from_f32(*v + c as f32 * 0.05).to_le_bytes())
                        .collect();
                    TensorOps::from_host(Dtype::F16, vec![tt, h], &b)
                })
                .collect();
            let mut out = Vec::new();
            for layer in [&fused, &chain] {
                // 装载（一次；同键二次 eval 由装载域缓存/幂等）
                let view = LayerView { src: &src, layer: 0 };
                crate::formats::load::eval_load(layer, &mut gpu, &view, &ctx)
                    .await
                    .expect("HC 装载");
                let m = layer.mix(&streams, &fwd_ctx());
                assert!(!m.mixed.is_poisoned(), "t={tt}: mixed 毒化: {:?}", m.mixed.err);
                let mut y = crate::testkit::harvest_f16(&mut gpu, &m.mixed).await;
                let inj = m
                    .injection
                    .as_ref()
                    .and_then(|v| v.first())
                    .map(|x| x.clone());
                if let Some(it) = inj {
                    let iv = crate::testkit::harvest_f16(&mut gpu, &it).await;
                    y.extend(iv);
                }
                out.push(y);
            }
            let (a, b) = (&out[0], &out[1]);
            assert_eq!(a.len(), b.len(), "t={tt}: 融合/展开输出长度不等");
            let (mut maxd, mut scale) = (0f32, 0f32);
            for (x, y) in a.iter().zip(b) {
                maxd = maxd.max((x - y).abs());
                scale = scale.max(x.abs());
            }
            let rel = maxd / scale.max(1e-12);
            eprintln!("[gguf-hc] t={tt}: fused vs chain max|Δ|/max = {rel:.3e}");
            assert!(
                rel < 2e-3,
                "t={tt}: HC 融合档与展开链差 {rel:.3e}（t≤16 分支的 col/grid 或 inject 序错）"
            );
        }
        gpu.close().await.expect("server 关机");
    }

    /// **单层测试源**：层内局部键（`attn_hyper_connection.hc_norm` 等）→ 全键
    /// （`model.language_model.layers.{i}.…`），其余原样委托给 GGUF 源。
    struct LayerView<'a> {
        src: &'a Qwen4GgufSource,
        layer: usize,
    }

    impl crate::module::WeightSource for LayerView<'_> {
        fn elem_len(&self, key: &str) -> crate::module::Taken<usize> {
            self.src.elem_len(&self.full(key))
        }
        fn elem_shape(&self, key: &str) -> crate::module::Taken<Vec<usize>> {
            self.src.elem_shape(&self.full(key))
        }
        fn native_dtype(&self, key: &str) -> crate::module::Taken<Dtype> {
            self.src.native_dtype(&self.full(key))
        }
        fn take(&self, key: &str) -> crate::module::Taken<Vec<f32>> {
            self.src.take(&self.full(key))
        }
        fn raw_slice(&self, key: &str) -> crate::module::Taken<&[u8]> {
            self.src.raw_slice(&self.full(key))
        }
        fn raw_slice_at(&self, key: &str, expert: usize) -> crate::module::Taken<&[u8]> {
            self.src.raw_slice_at(&self.full(key), expert)
        }
        fn copy_native_into(
            &self,
            key: &str,
            offset_elems: usize,
            len: usize,
            dst: &mut [u8],
        ) -> crate::module::Taken<()> {
            self.src.copy_native_into(&self.full(key), offset_elems, len, dst)
        }
        fn convert_chunk_into_bytes(
            &self,
            key: &str,
            offset_elems: usize,
            len: usize,
            dst: &mut [u8],
            dtype: Dtype,
        ) -> crate::module::Taken<()> {
            self.src
                .convert_chunk_into_bytes(&self.full(key), offset_elems, len, dst, dtype)
        }
    }

    impl LayerView<'_> {
        fn full(&self, key: &str) -> String {
            if key.starts_with("model.") || key.contains(".layers.") || key.starts_with("lm_head") {
                return key.to_string();
            }
            // embed 表的局部键就是 `weight`（模型侧由 `embed_key` 拼全）
            if key == "weight" {
                return "model.language_model.embed_tokens.weight".to_string();
            }
            format!("model.language_model.layers.{}.{key}", self.layer)
        }
    }

    fn fwd_ctx() -> crate::module::ForwardCtx<'static> {
        crate::module::ForwardCtx::minimal(1)
    }

    #[owl_test(gpu)]
    async fn gpu_gguf_moe_layer_matches_cpu_reference() {
        use crate::layers::moe::paged::{
            GgufBankTensors, GgufExpertTys, GgufHostBank, PagedExpertLayer, PagedHost,
            PagedQuant, PagedSpec, PagedState, PagedStat,
        };
        use crate::layers::moe::MoeSpec;
        use crate::layers::moe::paged::routed_forward_paged_prepared;
        use crate::TensorOps;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let kv = src.kv();
        let (h, i) = (kv.embedding_length, kv.expert_ff);
        let projs = ["gate", "up", "down"];
        // 只取 4 个专家（K=E=4）—— 一张卡上秒级复现，不碰 16 GiB 全量 bank
        let picks = [0usize, 3, 7, 200];
        let tys = GgufExpertTys {
            gate: kv.expert_facts(src.set(), 0, "gate").unwrap().ty,
            up: kv.expert_facts(src.set(), 0, "up").unwrap().ty,
            down: kv.expert_facts(src.set(), 0, "down").unwrap().ty,
        };
        // 槽 bank = 4 个专家的整块（[4·rows, row_bytes]）
        let mut parts: Vec<(Vec<u8>, usize, usize)> = Vec::new(); // (bytes, rows, row_bytes)
        for proj in projs {
            let ef = kv.expert_facts(src.set(), 0, proj).unwrap();
            let mut buf = Vec::with_capacity(picks.len() * ef.expert_bytes);
            for e in picks {
                let (b, _) = kv.expert_slice(src.set(), 0, proj, e).expect("切片");
                buf.extend_from_slice(b);
            }
            parts.push((buf, ef.ff, ef.row_bytes));
        }
        let (gb, g_rows, g_rb) = (&parts[0].0, parts[0].1, parts[0].2);
        let (ub, u_rows, u_rb) = (&parts[1].0, parts[1].1, parts[1].2);
        let (db, d_rows, d_rb) = (&parts[2].0, parts[2].1, parts[2].2);
        let bank = GgufBankTensors {
            gate: TensorOps::from_host(Dtype::U8, vec![picks.len() * g_rows, g_rb], gb),
            up: TensorOps::from_host(Dtype::U8, vec![picks.len() * u_rows, u_rb], ub),
            down: TensorOps::from_host(Dtype::U8, vec![picks.len() * d_rows, d_rb], db),
        };
        let e = picks.len();
        let spec = MoeSpec::new(h, e, 2, i, i, true).expect("MoeSpec");
        let paged = PagedSpec::new_with_quant(e, e, PagedQuant::Gguf(tys)).expect("spec");
        let state = PagedState {
            res_slot: TensorOps::zeros(Dtype::U32, vec![e]),
            res_expert: TensorOps::zeros(Dtype::U32, vec![e]),
            lastuse: TensorOps::zeros(Dtype::U32, vec![e]),
            step: TensorOps::zeros(Dtype::U32, vec![1]),
            waves: TensorOps::zeros(Dtype::U32, vec![e]),
            step_slot: TensorOps::zeros(Dtype::U32, vec![e]),
            plan: TensorOps::zeros(Dtype::U32, vec![2 * e]),
            plan_count: TensorOps::zeros(Dtype::U32, vec![1]),
            hits: TensorOps::zeros(Dtype::U32, vec![e]),
            page: TensorOps::zeros(Dtype::U32, vec![e]),
            stat: PagedStat {
                tensor: TensorOps::zeros(Dtype::U32, vec![PagedStat::host_words(e)]),
                host: 0,
                experts: e,
            },
        };
        let layer = PagedExpertLayer {
            host: PagedHost::Gguf(GgufHostBank {
                gate: bank.gate.clone(),
                up: bank.up.clone(),
                down: bank.down.clone(),
            }),
            slot: crate::layers::moe::paged::PagedSlot::Gguf(bank),
            state,
            ring: None,
            cpu_bridge: None,
            cpu_share: None,
        };
        // CPU 参考：4 个专家的三投影 f32（同一份 GGUF 字节，走源的元素通道）
        let mut wr: Vec<[Vec<f32>; 3]> = Vec::new();
        for e in picks {
            let mut row = Vec::new();
            for proj in projs {
                let key = format!(
                    "model.language_model.layers.0.mlp.experts.{e}.{proj}_proj.weight"
                );
                row.push(src.take(&key).expect("take").expect("专家张量"));
            }
            let [g, u, d]: [Vec<f32>; 3] = row.try_into().expect("三投影");
            wr.push([g, u, d]);
        }
        let mut gpu = crate::testkit::gpu_client().await;
        // t=64：entries = 128 > slots(4) ⇒ **走 MMA 档**（2026-12-13 W3）；
        // CPU 参考在 t=64 仍秒级，t 再大就变成分钟级（f64 标量）。
        // t=256：entries=512（每专家 128 行 = **2.67 个 J=48 tile**）⇒ 多 tile 路径；
        // CPU 参考在这里太慢（f64 标量 O(t·2·i·h)），只查有限性 + 与 t=64 的同段比较。
        // t=192：entries=384 / slots=4 ⇒ count_est=96 ⇒ **J=136 档**（P5b），
        // 这一档必须过数值门（f64 参考在 t=192 约数秒）。
        for t in [2usize, 1usize, 64usize, 192usize] {
            // 每个 token 两条路由（top_k=2），权重固定
            let ids: Vec<f32> = (0..t).flat_map(|k| [0.0f32, (1 + k % 2) as f32]).collect();
            let ws: Vec<f32> = (0..t).flat_map(|k| [0.75f32, 0.25]).collect();
            // 激活：f16 先舍入（与生产同口径）
            let xv: Vec<f32> = (0..t * h)
                .map(|n| half::f16::from_f32(((n as f32) * 0.017).sin() * 0.5).to_f32())
                .collect();
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            let xs = TensorOps::from_host(Dtype::F16, vec![t, h], &xb);
            let wid = TensorOps::from_host(Dtype::F32, vec![t * 2], &{
                let mut b = Vec::new();
                for w in &ws {
                    b.extend_from_slice(&w.to_le_bytes());
                }
                b
            });
            let iid = TensorOps::from_host(Dtype::F32, vec![t * 2], &{
                let mut b = Vec::new();
                for v in &ids {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            });
            let y = routed_forward_paged_prepared(spec, &xs, &wid, &iid, &layer, &paged);
            assert!(!y.is_poisoned(), "t={t}: MoE 声明毒化: {:?}", y.err);
            let got = crate::testkit::harvest_f16(&mut gpu, &y).await;
            assert_eq!(got.len(), t * h);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "t={t}: 输出含非有限值（decode 档 NaN 现象的单层复现）"
            );
            if t > 256 {
                eprintln!("[gguf-moe-layer] t={t}: 只查有限性（CPU 参考过慢）");
                continue;
            }
            // CPU 参考（f32）
            let mut want = vec![0f64; t * h];
            for k in 0..t {
                for slot in 0..2usize {
                    let ent = k * 2 + slot;
                    let eix = ids[ent] as usize;
                    let wgt = ws[ent] as f64;
                    let [g, u, d] = &wr[eix];
                    // act = silu(g·x) * (u·x)
                    let mut act = vec![0f64; i];
                    for r in 0..i {
                        let mut gr = 0f64;
                        let mut ur = 0f64;
                        for c in 0..h {
                            let x = xv[k * h + c] as f64;
                            gr += g[r * h + c] as f64 * x;
                            ur += u[r * h + c] as f64 * x;
                        }
                        act[r] = (gr / (1.0 + (-gr).exp())) * ur;
                    }
                    for r in 0..h {
                        let mut acc = 0f64;
                        for c in 0..i {
                            acc += d[r * i + c] as f64 * act[c];
                        }
                        want[k * h + r] += wgt * acc;
                    }
                }
            }
            let (mut maxd, mut scale, mut worst) = (0f64, 0f64, 0usize);
            for n in 0..t * h {
                let g = got[n] as f64;
                let dd = (g - want[n]).abs();
                if dd > maxd {
                    maxd = dd;
                    worst = n;
                }
                scale = scale.max(want[n].abs());
            }
            let rel = maxd / scale.max(1e-12);
            eprintln!(
                "[gguf-moe-layer] t={t}: max|Δ|/max = {rel:.3e}（@ {worst}）"
            );
            assert!(
                rel < 6e-2,
                "t={t}: MoE 层输出与 CPU 参考差 {rel:.3e}（超 q8_1 量化噪声量级）"
            );
        }
        gpu.close().await.expect("server 关机");
    }

    #[owl_test(gpu)]
    async fn gpu_gguf_expert_gemm_matches_per_expert_dense() {
        // **专家 GEMM（槽间接 MMVQ）与逐专家稠密 GEMM 逐值相等**（2026-12-13）
        //
        // 两臂同一核体同一 `vec_dot` 序 ⇒ 判据是 **逐位相同**（差 = 0），
        // 不是 allclose；任何非零差就是槽偏移/行窗/out_off 接错。
            use crate::layers::moe::expert_gemm::{expert_gguf_gemm, gguf_quant_act_f16};
        use crate::ops::SemanticKernel;
        use crate::TensorOps;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let (set, kv) = (src.set(), src.kv());
        // 层 0：gate = IQ4_XS（Qwen4 routed 实测型）、down = Q4_K；
        // **MTP 块（blk.{trunk}）三件都是 Q5_K**（2026-12-13 W20 补的实例，同门）。
        let trunk = kv.trunk_layers();
        for (layer, proj) in [(0usize, "gate"), (0, "down"), (trunk, "gate"), (trunk, "down")] {
            let ef = kv.expert_facts(set, layer, proj).expect("专家事实");
            let picks = [0usize, 5, 7, 3];
            let (rows, k) = (ef.ff, ef.inner);
            // 槽 bank = 四个专家的连续整块拼接（= 3D 张量的行切片）
            let mut bank = Vec::with_capacity(picks.len() * ef.expert_bytes);
            let mut want_blocks: Vec<&[u8]> = Vec::new();
            for e in picks {
                let (b, _) = kv.expert_slice(set, layer, proj, e).expect("切片");
                bank.extend_from_slice(b);
                want_blocks.push(b);
            }
            // 激活：4 条 entry（f16 先舍入，与生产同口径）
            let xv: Vec<f32> = (0..picks.len() * k)
                .map(|i| half::f16::from_f32((i as f32 * 0.013_7).cos() * 1.1).to_f32())
                .collect();
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            let n = picks.len();
            let x = TensorOps::from_host(Dtype::F16, vec![n, k], &xb);
            let xq = gguf_quant_act_f16(&x, n, k);
            let bank_t = TensorOps::from_host(
                Dtype::U8,
                vec![n * rows, ef.row_bytes],
                &bank,
            );
            // 分组派发区间：一 entry 一槽（slot i 持有 picks[i] 的整块）
            let off_bytes: Vec<u8> = (0..=n as u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
            let off_t = TensorOps::from_host(Dtype::F32, vec![n + 1], &off_bytes);
            let mut gpu = crate::testkit::gpu_client().await;
            // 专家臂：同一张 [n, 2*rows] 输出的**两个列窗**各来一发
            // （out_off 语义 = 稠密臂同义：`out[entry*out_ld + out_off + row]`）
            let ld = 2 * rows;
            let mut got = Vec::with_capacity(2 * n * ld);
            for off in [0usize, rows] {
                let y = expert_gguf_gemm(
                    &bank_t, ef.ty, &off_t, None, &xq, n, rows, k, k, n, off, ld,
                );
                got.extend(crate::testkit::harvest_f16(&mut gpu, &y).await);
            }
            // 参考臂：逐专家稠密 GEMM（m=1，该 entry 的 xq 行）
            let mut want = vec![0f32; n * rows];
            for (i, blk) in want_blocks.iter().enumerate() {
                let w = TensorOps::from_host(Dtype::U8, vec![rows, ef.row_bytes], blk);
                // 该 entry 的 q8_1 行（量化是行局部 ⇒ 与整批逐位一致）
                let xi = x.slice_view(i * k, vec![1, k]);
                let xqi = gguf_quant_act_f16(&xi, 1, k);
                let yi = TensorOps::call(SemanticKernel::GgufGemm)
                    .arg(&w)
                    .arg(&xqi)
                    .arg_i32(1)
                    .arg_i32(rows as i32)
                    .arg_i32(k as i32)
                    .arg_i32(k as i32)
                    .arg_i32(0)
                    .arg_i32(rows as i32)
                    .aux(&[ef.ty.code() as usize, 1, rows])
                    .with_shape(Dtype::F16, vec![1, rows]);
                let v = crate::testkit::harvest_f16(&mut gpu, &yi).await;
                want[i * rows..(i + 1) * rows].copy_from_slice(&v);
            }
            // **per-entry 臂**（decode 档）：route = 0..n（slot == entry），
            // 与逐专家稠密 GEMM 也必须**逐位相等**（同一核体同一 dot 序）。
            {
                use crate::layers::moe::expert_gemm::expert_gguf_gemm_entry;
                let route_bytes: Vec<u8> = (0..n as u32)
                    .flat_map(|i| (i as f32).to_le_bytes())
                    .collect();
                let route = TensorOps::from_host(Dtype::F32, vec![n], &route_bytes);
                let y = expert_gguf_gemm_entry(
                    &bank_t, ef.ty, &route, None, &xq, n, rows, k, k, 0, rows,
                );
                let got_e = crate::testkit::harvest_f16(&mut gpu, &y).await;
                let mut md = 0f32;
                for (i, (g, w)) in got_e[..n * rows].iter().zip(&want).enumerate() {
                    let d = (g - w).abs();
                    if d > md {
                        md = d;
                    }
                    let _ = i;
                }
                eprintln!("[gguf-expert] layer0.{proj} per-entry vs dense max|Δ| = {md:.3e}");
                assert!(
                    md == 0.0,
                    "layer0.{proj}: per-entry 档与逐专家稠密 GEMM 不逐位相等（{md:.3e}）"
                );
            }
            // **dispatch 序 per-entry 臂**（2026-12-13 W1；生产档）：槽号由核内
            // `upper_bound(off, entry)` 得出。判据 = 与 **grouped 档同一张 off**
            // 逐位相等（off 取**非恒等**分组：[0,2,3,4] ⇒ slot0 ← entry 0,1；
            // slot1 ← entry 2；slot2 ← entry 3；slot3 空），这样二分表、槽偏移、
            // 输出行序三处同时受检；而 grouped 档与逐专家稠密 GEMM 的逐位等价
            // 已由上面的臂钉住（传递链：dense ≡ grouped ≡ disp）。
            {
                use crate::layers::moe::expert_gemm::expert_gguf_gemm_disp;
                // slots = 4（bank 就是 4 个专家块）；off = [0,2,3,4,4] ⇒
                // slot0 ← entry 0,1；slot1 ← entry 2；slot2 ← entry 3；slot3 空
                let off_bytes: Vec<u8> = [0f32, 2.0, 3.0, 4.0, 4.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let off_disp = TensorOps::from_host(Dtype::F32, vec![5], &off_bytes);
                let y_g = expert_gguf_gemm(
                    &bank_t, ef.ty, &off_disp, None, &xq, n, rows, k, k, 4, 0, rows,
                );
                let want_g = crate::testkit::harvest_f16(&mut gpu, &y_g).await;
                let y_d = expert_gguf_gemm_disp(
                    &bank_t, ef.ty, &off_disp, None, &xq, n, n, rows, k, k, 4, 0, rows,
                );
                let got_d = crate::testkit::harvest_f16(&mut gpu, &y_d).await;
                let md = got_d
                    .iter()
                    .zip(&want_g)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                eprintln!(
                    "[gguf-expert] layer0.{proj} disp(off 二分) vs grouped(同 off) max|Δ| = {md:.3e}"
                );
                assert!(
                    md == 0.0,
                    "layer0.{proj}: dispatch 序 per-entry 档与 grouped 档不逐位相等（{md:.3e}）"
                );
            }
            // **gsrc 臂**（A 行 gather）：xq 按 token 行量化，entry 取 src_row[e] 的行
            {
                let toks = n; // 3 行 token 池，4 条 entry 复用之（含非恒等序）
                let map = [2usize, 0, 1, 2];
                let map_bytes: Vec<u8> =
                    map.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                let src_row = TensorOps::from_host(Dtype::F32, vec![n], &map_bytes);
                let xq_tok = gguf_quant_act_f16(&x.slice_view(0, vec![toks, k]), toks, k);
                let y = expert_gguf_gemm(
                    &bank_t,
                    ef.ty,
                    &off_t,
                    Some(&src_row),
                    &xq_tok,
                    n,
                    rows,
                    k,
                    k,
                    n,
                    0,
                    rows,
                );
                let got_g = crate::testkit::harvest_f16(&mut gpu, &y).await;
                for (i, tok) in map.iter().enumerate() {
                    let w = TensorOps::from_host(
                        Dtype::U8,
                        vec![rows, ef.row_bytes],
                        want_blocks[i],
                    );
                    let xqi = gguf_quant_act_f16(&x.slice_view(tok * k, vec![1, k]), 1, k);
                    let yi = TensorOps::call(SemanticKernel::GgufGemm)
                        .arg(&w)
                        .arg(&xqi)
                        .arg_i32(1)
                        .arg_i32(rows as i32)
                        .arg_i32(k as i32)
                        .arg_i32(k as i32)
                        .arg_i32(0)
                        .arg_i32(rows as i32)
                        .aux(&[ef.ty.code() as usize, 1, rows])
                        .with_shape(Dtype::F16, vec![1, rows]);
                    let v = crate::testkit::harvest_f16(&mut gpu, &yi).await;
                    for j in 0..rows {
                        let d = (got_g[i * rows + j] - v[j]).abs();
                        assert!(
                            d == 0.0,
                            "layer0.{proj} gsrc: entry {i}(src_row {tok}) 行 {j} 差 {d:.3e}"
                        );
                    }
                }
                eprintln!("[gguf-expert] layer0.{proj} gsrc(src_row) 逐位一致 ✓");
            }
            gpu.close().await.expect("server 关机");
            let mut maxd = 0f32;
            let mut worst = 0usize;
            for w in 0..2usize {
                let off = w * rows;
                for i in 0..n {
                    for j in 0..rows {
                        let g = got[w * n * ld + i * ld + off + j];
                        let x = want[i * rows + j];
                        let d = (g - x).abs();
                        if d > maxd {
                            maxd = d;
                            worst = i * rows + j;
                        }
                    }
                }
            }
            eprintln!(
                "[gguf-expert] layer0.{proj} {} {}×{}（两列窗）: expert-slot vs dense max|Δ| = {:.3e} @ {worst}",
                ef.ty.name(),
                rows,
                k,
                maxd
            );
            assert!(
                maxd == 0.0,
                "layer0.{proj}: 专家槽间接与逐专家稠密 GEMM 不逐位相等（max|Δ| {maxd:.3e} @ {worst}）"
            );
        }
    }

    /// **gate|up 一发 ≡ 旧四发（逐位）**（2026-12-13 W23 = 施工单 §40.3-B）。
    ///
    /// 新臂把 gate MMVQ / up MMVQ / `silu_and_mul` / `quant_act` 四发合成一发
    /// （act 的 q8_1 直接出）。判据 = **逐位相同**：q8_1 块含 `d`（块内 max）、
    /// `sum`、32 个 `q` 三面，任何一处接错（silu 的 f16 舍入点、块归约树、
    /// 槽二分、gsrc 行映射）都会当场红。
    ///
    /// 两臂：①恒等派发（prefill/verify 形）；②`src_row` 非恒等 + `xq_rows=1`
    /// （decode 形：8 条 entry 共用一个 token 行）。
    #[owl_test(gpu)]
    async fn gpu_gguf_expert_gu_disp_matches_four_launches() {
        use crate::layers::moe::expert_gemm::{
            expert_gguf_gemm_disp, expert_gguf_gemm_gu_disp, gguf_quant_act_f16,
        };
        use crate::ops::SemanticKernel;
        use crate::TensorOps;
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        // U8 模板：声明求值 + 原字节 dtoh（q8_1 三面整体比较）
        async fn harvest_u8(
            face: &mut impl crate::contract::DeviceClient,
            t: &TensorOps,
        ) -> Vec<u8> {
            assert_eq!(t.dtype, Dtype::U8, "harvest_u8: 声明必须 U8");
            let n: usize = t.shape().iter().product();
            let bytes = crate::interpreters::eval_ops(t.step(), face)
                .await
                .expect("eval");
            let mut buf = vec![0u8; n];
            face.dtoh(&bytes, &mut buf).await.expect("dtoh");
            buf
        }
        let src = Qwen4GgufSource::open(&first).expect("open source");
        let (set, kv) = (src.set(), src.kv());
        let trunk = kv.trunk_layers();
        let mut gpu = crate::testkit::gpu_client().await;
        for layer in [0usize, trunk] {
            let efg = kv.expert_facts(set, layer, "gate").expect("gate 专家事实");
            let efu = kv.expert_facts(set, layer, "up").expect("up 专家事实");
            assert_eq!((efg.ff, efg.inner), (efu.ff, efu.inner), "gate/up 几何必须相同");
            let (rows, k) = (efg.ff, efg.inner);
            assert_eq!(rows % 32, 0, "本门要求 rows 为 32 整块");
            // gate / up 取**不同**专家（增一次槽号错位的机会，归因更强）
            let gate_picks = [0usize, 5, 7, 3];
            let up_picks = [1usize, 6, 2, 4];
            let bank_of = |proj: &str, picks: &[usize]| {
                let mut bank = Vec::new();
                for e in picks {
                    let (b, _) = kv.expert_slice(set, layer, proj, *e).expect("切片");
                    bank.extend_from_slice(b);
                }
                bank
            };
            let n = gate_picks.len();
            let gate_bank = TensorOps::from_host(
                Dtype::U8,
                vec![n * rows, efg.row_bytes],
                &bank_of("gate", &gate_picks),
            );
            let up_bank = TensorOps::from_host(
                Dtype::U8,
                vec![n * rows, efu.row_bytes],
                &bank_of("up", &up_picks),
            );
            let off_bytes: Vec<u8> =
                (0..=n as u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
            let off_t = TensorOps::from_host(Dtype::F32, vec![n + 1], &off_bytes);
            // 激活 4 行（f16 先舍入，与生产同口径）
            let xv: Vec<f32> = (0..n * k)
                .map(|i| half::f16::from_f32((i as f32 * 0.013_7).cos() * 1.1).to_f32())
                .collect();
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect();
            let x = TensorOps::from_host(Dtype::F16, vec![n, k], &xb);
            let xq = gguf_quant_act_f16(&x, n, k);
            // 参考臂 = 旧四发（按生产调用同参）
            let ref_xq2 = |xq: &TensorOps, sr: Option<&TensorOps>, xq_rows: usize| {
                let g = expert_gguf_gemm_disp(
                    &gate_bank, efg.ty, &off_t, sr, xq, n, xq_rows, rows, k, k, n, 0, rows,
                );
                let u = expert_gguf_gemm_disp(
                    &up_bank, efu.ty, &off_t, sr, xq, n, xq_rows, rows, k, k, n, 0, rows,
                );
                let act = TensorOps::call(SemanticKernel::SiluAndMul)
                    .aux(&[n * rows])
                    .arg(&g)
                    .arg(&u)
                    .arg_usize(n * rows)
                    .with_shape(Dtype::F16, vec![n, rows]);
                gguf_quant_act_f16(&act, n, rows)
            };
            // 臂①：恒等派发（无 src_row）
            {
                let got_t = expert_gguf_gemm_gu_disp(
                    &gate_bank, &up_bank, efg.ty, &off_t, None, &xq, n, n, rows, k, k, n,
                );
                let got = harvest_u8(&mut gpu, &got_t).await;
                let want_t = ref_xq2(&xq, None, n);
                let want = harvest_u8(&mut gpu, &want_t).await;
                assert_eq!(got.len(), want.len(), "字节数必须相等");
                let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                eprintln!(
                    "[gguf-gu] layer {layer}.{} {}×{} 恒等派发: 差异字节 {diffs}/{}",
                    efg.ty.name(),
                    rows,
                    k,
                    got.len()
                );
                assert_eq!(diffs, 0, "layer {layer}: gate|up 一发与旧四发不逐位相等（{diffs} 字节）");
            }
            // 臂②：`src_row` 非恒等 + xq_rows = 1（decode 形：8 entry 共用一行）
            {
                let map = [2usize, 0, 1, 2];
                let map_bytes: Vec<u8> =
                    map.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                let src_row = TensorOps::from_host(Dtype::F32, vec![n], &map_bytes);
                let xq_tok = gguf_quant_act_f16(&x.slice_view(0, vec![n, k]), n, k);
                let got_t = expert_gguf_gemm_gu_disp(
                    &gate_bank,
                    &up_bank,
                    efg.ty,
                    &off_t,
                    Some(&src_row),
                    &xq_tok,
                    n,
                    n,
                    rows,
                    k,
                    k,
                    n,
                );
                let got = harvest_u8(&mut gpu, &got_t).await;
                let want_t = ref_xq2(&xq_tok, Some(&src_row), n);
                let want = harvest_u8(&mut gpu, &want_t).await;
                let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                eprintln!("[gguf-gu] layer {layer} src_row 非恒等: 差异字节 {diffs}");
                assert_eq!(diffs, 0, "layer {layer}: gsrc 臂不逐位相等（{diffs} 字节）");
            }
        }
        gpu.close().await.expect("server 关机");
    }

    /// **GGUF MTP 落卡门**（2026-12-13 W19）：同一份源、同一条 paged 面，
    /// `build_mtp = true` 必须把 MTP 的稠密件（front + 一层 QSA + 两处 HC +
    /// shared expert）**全部落卡**，且字节账增量落在 **30–60 MB**（这些件在 GGUF 里
    /// 是 **Q5_K 块字节**不是 F16：attn_q 11.5 + attn_output 5.8 + eh_proj 5.8 +
    /// hc_up×4 5.8 + hc_down_inject×2 5.8 + indexer 2.5 + 其余 ≈ 37 MB）。
    /// 256 个路由专家**不在**这张表（与主干同走 paged bank）。
    #[owl_test(gpu)]
    async fn gpu_load_qwen4_gguf_with_mtp_lands_every_want() {
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let mut gpu = crate::testkit::gpu_client().await;
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            ..Default::default()
        };
        let paged = PagedSpec::new(256, 256).expect("PagedSpec");
        let t0 = std::time::Instant::now();
        let (model, manifest, _src) =
            load_qwen4_gguf_dir_ex(&first, &mut gpu, &ctx, false, Some(paged), true)
                .await
                .unwrap_or_else(|e| panic!("GGUF+MTP 装载失败: {e}"));
        assert!(model.mtp.is_some(), "build_mtp 之后 model.mtp 必须在场");
        let mbytes = |keys: &dyn Fn(&str) -> bool| -> u64 {
            manifest
                .entries()
                .iter()
                .filter(|e| keys(&e.key))
                .map(|e| {
                    let numel: u64 = e.shape.iter().map(|&d| d as u64).product();
                    numel * e.dtype.size_bytes() as u64
                })
                .sum()
        };
        let mtp_b = mbytes(&|k| k.contains("nextn.") || k.contains("layers.40."));
        let all_b = mbytes(&|_| true);
        eprintln!(
            "[gguf-mtp-load] 落卡 {:.2} GB（其中 MTP {:.1} MB）· {} 条 · {:.1}s",
            all_b as f64 / 1e9,
            mtp_b as f64 / 1e6,
            manifest.entries().len(),
            t0.elapsed().as_secs_f32()
        );
        assert!(
            mtp_b > 30_000_000 && mtp_b < 60_000_000,
            "MTP 落卡字节 {mtp_b} 不在量级（Q5_K 块字节 ≈37 MB，路由专家走 bank）"
        );
        // MTP 的三组键都要真落地
        for needle in [
            "mtp.nextn.eh_proj",
            "mtp.nextn.hnorm",
            "layers.40.self_attn.q_proj",
            "layers.40.mlp.shared_expert.gate_proj",
            "layers.40.attn_hyper_connection.hc_norm",
        ] {
            assert!(
                manifest.entries().iter().any(|e| e.key.contains(needle)),
                "MTP 键 {needle} 未落卡"
            );
        }
        gpu.close().await.expect("gpu close");
    }

    #[owl_test(gpu)]
    async fn gpu_load_qwen4_gguf_lands_every_want() {
        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let mut gpu = crate::testkit::gpu_client().await;
        let ctx = LoaderCtx {
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            ..Default::default()
        };
        // 单卡全量专家（paged 先只声明槽表，不装 bank）
        let paged = PagedSpec::new(256, 256).expect("PagedSpec");
        let (model, manifest, _src) =
            load_qwen4_gguf_dir(&first, &mut gpu, &ctx, false, Some(paged))
                .await
                .unwrap_or_else(|e| panic!("GGUF 装载失败: {e}"));
        let n = manifest.entries().len();
        assert!(n > 100, "装载条目过少（{n}）——有键被静默跳过?");
        assert_eq!(model.layers.len(), 40);
        // 字节账：全量主干（专家 bank 不在本表）应 > 9 GB
        let mut bytes = 0u64;
        let mut merged: Option<Vec<usize>> = None;
        for e in manifest.entries() {
            let numel: u64 = e.shape.iter().map(|&d| d as u64).product();
            bytes += numel * e.dtype.size_bytes() as u64;
            if e.key.contains("layers.3.self_attn.indexer.index_qk_proj") {
                merged = Some(e.shape.clone());
            }
        }
        eprintln!(
            "[gguf-load] 落卡 {n} 条 / {:.2} GB；index_qk_proj 合并键 shape={:?}",
            bytes as f64 / 1e9,
            merged
        );
        // 2.42 GB = 主干块字节（embed/lm_head 改块槽后从 3.69 GB 降下来：
        // 那 1.27 GB 差正是"F16 元素表"vs"Q5_K/Q6_K 块表"的差）
        assert!(
            bytes > 2_300_000_000 && bytes < 2_600_000_000,
            "落卡字节 {bytes} 不在主干量级（~2.42 GB 块字节）——档位/键面变了?"
        );
        assert!(
            !manifest.entries().iter().any(|e| e.key.contains(".mlp.experts.")),
            "paged 档的 routed experts 不进 Linear 装载表（应交给 bank）"
        );
        assert_eq!(
            merged.as_deref(),
            Some(&[640usize, 2048][..]),
            "index_qk_proj = q(320 行) ⊕ k(320 行) 的行拼接"
        );
    }

    /// **Layer Split 的装载面门**（2026-12-13 M1）：两段装载的**键面与字节账**
    /// 必须与整模严格对账。
    ///
    /// 判据（三条，缺一不可）：
    /// 1. 键面：`full_keys == stage0_keys ∪ stage1_keys` 且两段**不相交**；
    /// 2. 归属：stage0 有 `embed`/无 `lm_head`/无 final HC；stage1 反之；
    ///    PLE 只在拥有 PLE 层（下标 1）的 stage0；
    /// 3. 字节：`bytes(stage0) + bytes(stage1) == bytes(full)`（**差 0**，
    ///    不是"量级相当"——历史教训：条数对但只装了一半）。
    ///
    /// 为什么用"三份装载"而不是查声明：`Loadable::layout` 是唯一真源，
    /// 只有真装载才能证明"裁层 = 裁键"没有旁路。
    #[owl_test(gpu)]
    async fn gpu_load_qwen4_gguf_stages_partition_bytes() {
        use crate::formats::qwen4::StageRange;
        use std::collections::BTreeSet;

        let Some(first) = first_shard() else {
            owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设");
            return;
        };
        let mut gpu = crate::testkit::gpu_client().await;
        let paged = PagedSpec::new(256, 256).expect("PagedSpec");

        // 键面 + 字节账（manifest 是唯一"实际落了什么"的账）
        let tally = |m: &LoadManifest| -> (BTreeSet<String>, u64) {
            let mut keys = BTreeSet::new();
            let mut bytes = 0u64;
            for e in m.entries() {
                keys.insert(e.key.clone());
                let numel: u64 = e.shape.iter().map(|&d| d as u64).product();
                bytes += numel * e.dtype.size_bytes() as u64;
            }
            (keys, bytes)
        };

        // ① 整模
        let ctx_full = LoaderCtx {
            dtype: Dtype::F16,
            shard: 1,
            slice_id: 0,
            ..Default::default()
        };
        let (m_full, man_full, _s) =
            load_qwen4_gguf_dir_ex(&first, &mut gpu, &ctx_full, true, Some(paged.clone()), false)
                .await
                .expect("整模装载");
        assert_eq!(m_full.layers.len(), 40, "整模层数");
        assert_eq!(m_full.layer_base(), 0);
        let (keys_full, bytes_full) = tally(&man_full);
        drop(m_full);

        // ② 两段（各 20 层）
        let mut keys_all = BTreeSet::new();
        let mut bytes_sum = 0u64;
        for (st, role) in [
            (StageRange { first: 0, count: 20 }, crate::layers::qwen4::StageRole::First),
            (StageRange { first: 20, count: 20 }, crate::layers::qwen4::StageRole::Last),
        ] {
            let ctx = LoaderCtx {
                dtype: Dtype::F16,
                shard: 1,
                slice_id: 0,
                stage: Some(st),
                ..Default::default()
            };
            let (m, man, _s) =
                load_qwen4_gguf_dir_ex(&first, &mut gpu, &ctx, true, Some(paged.clone()), false)
                    .await
                    .unwrap_or_else(|e| panic!("段 [{}, {}) 装载失败: {e}", st.first, st.end()));
            assert_eq!(m.layers.len(), st.count, "段层数");
            assert_eq!(m.layer_base(), st.first, "段绝对首层号");
            assert_eq!(m.stage_role(), role, "段角色");
            let (keys, bytes) = tally(&man);
            eprintln!(
                "[pp-load] 段 [{}, {})：{} 键 / {:.3} GiB / 首段={:?}",
                st.first,
                st.end(),
                keys.len(),
                bytes as f64 / (1u64 << 30) as f64,
                role
            );

            // 归属判据（按键名）
            let has = |needle: &str| keys.iter().any(|k| k.contains(needle));
            let has_own_layers = keys.iter().any(|k| {
                // 本段必须有自己的层键（且只有自己的）
                k.contains(&format!(".layers.{}.", st.first))
                    || k.contains(&format!(".layers.{}.", st.end() - 1))
            });
            assert!(has_own_layers, "段 [{}, {}) 缺本段层键", st.first, st.end());
            for l in 0..40usize {
                if st.contains(l) {
                    continue;
                }
                assert!(
                    !keys.iter().any(|k| k.contains(&format!(".layers.{l}."))),
                    "段 [{}, {}) 误装了段外层 layers.{l}",
                    st.first,
                    st.end()
                );
            }
            match role {
                crate::layers::qwen4::StageRole::First => {
                    assert!(has("embed_tokens"), "首段必须装 embed");
                    assert!(!has("lm_head"), "首段不能装 lm_head");
                    assert!(!has("hyper_connection_mixer"), "首段不能装 final HC");
                    assert!(has(".layers.1.ple."), "PLE 层（下标 1）在首段");
                }
                crate::layers::qwen4::StageRole::Last => {
                    assert!(has("lm_head"), "末段必须装 lm_head");
                    assert!(has("hyper_connection_mixer"), "末段必须装 final HC");
                    assert!(!has("embed_tokens"), "末段不能装 embed");
                    assert!(!has(".layers.1.ple."), "末段不能装 PLE");
                }
                crate::layers::qwen4::StageRole::Whole => unreachable!(),
            }

            for k in &keys {
                assert!(keys_all.insert(k.clone()), "两段键面重叠: {k}");
            }
            bytes_sum += bytes;
            drop(m);
        }

        // ③ 对账（键面 + 字节，**差 0**）
        assert_eq!(
            keys_all.len(),
            keys_full.len(),
            "两段键数之和 {} ≠ 整模 {}（缺/多都在这一行）",
            keys_all.len(),
            keys_full.len()
        );
        let missing: Vec<&String> = keys_full.difference(&keys_all).collect();
        let extra: Vec<&String> = keys_all.difference(&keys_full).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "键面不对账：缺 {}（前 5 {:?}）/ 多 {}（前 5 {:?}）",
            missing.len(),
            &missing[..missing.len().min(5)],
            extra.len(),
            &extra[..extra.len().min(5)]
        );
        assert_eq!(
            bytes_sum, bytes_full,
            "字节账不对账：两段 {:.3} GiB ≠ 整模 {:.3} GiB（差 {} B）",
            bytes_sum as f64 / (1u64 << 30) as f64,
            bytes_full as f64 / (1u64 << 30) as f64,
            bytes_full as i64 - bytes_sum as i64
        );
        eprintln!(
            "[pp-load] OK：两段 {} 键 / {:.3} GiB == 整模（差 0）",
            keys_all.len(),
            bytes_sum as f64 / (1u64 << 30) as f64
        );
        gpu.close().await.expect("gpu close");
    }
}
