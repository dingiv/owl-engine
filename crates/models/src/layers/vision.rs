//! **Qwen3.5-VL 视觉塔**(ViT;Holo-3.1-9B/35B-A3B 同款)——
//! 2026-10-15 `feat/vision-tower` 立项;设计文档
//! `docs/arch/vision-tower-设计与CPU对拍.md`(事实面/算子差分/对拍判据)。
//!
//! # 与主干层的关系(为什么不复用 `Module::forward` 的 `(xs, ctx)` 形态)
//! 塔的输入不是"文本 token 序列",而是 `(pixel_values [n_patch, 3·2·16·16], grid_thw)`
//! 外加**每图一组 host 表**(双线性 4-tap 索引/权重、axial rope 的 cos/sin、
//! cu_seqlens)。这些表由 [`VisionTables::build`] 这个**纯 host 函数**算出(可单测、
//! 可与 HF 逐元素对拍),再经 `TensorOps::from_host` 成为叶节点 ⇒ 前向本身仍是
//! **纯声明**(零 host 副作用)。故本模块只提供 inherent 方法,不挂 `Module`
//! trait(塔不在文本主干的层链里;M4 注入 = 在 embed 之后做一次 scatter)。
//!
//! # 逐算子对应(HF `modeling_qwen3_5.py`,行号见设计文档 §1.2)
//! | 塔内步骤 | 落地 |
//! |---|---|
//! | patch_embed(`Conv3d` k=s=(2,16,16)) | `MatmulNt`(权重 [1152,3,2,16,16] 按 [1152,1536] 行主序直读)+ `BiasAdd` |
//! | pos_embed(48² 表 → 图网格,4-tap) | `PosEmbedBilinear`(`VisionTables::build` 出索引/权重) |
//! | 2D axial rope | `Rope`(**复用** `owl_rope_half_partial_*`;half = head_dim/2 ⇒ partial 直通段空) |
//! | block: LN → qkv → rope → **非因果**全注意力 → proj | `Layernorm` + `MatmulNt` + `Rope` + `AttnFull` + `BiasAdd` |
//! | mlp: LN → fc1 → **GELU(tanh)** → fc2 | `MatmulNt` + `GeluTanh` + `BiasAdd` |
//! | merger: LN(1152) → view(4608) → fc1 → **GELU(erf)** → fc2 | `Layernorm` + `Reshape` + `GeluErf` |
//!
//! ⚠️ 两条易错点(设计文档 §1.2):**merger 用精确 erf GELU**(与 MLP 的 tanh 版不可互替);
//! **merger 的 LN 在 shuffle 之前**(逐 patch 归一,再 `view(-1, 4608)`)。
//!
//! # 键面
//! 权重槽名与检查点同构(`patch_embed.proj.weight` … `merger.linear_fc2.bias`),
//! 本容器 `layout` 内**自己**加 `model.visual.` 前缀 ⇒ 可直接挂到任意 LoaderOps 链上。

use crate::contract::ModelError;
use crate::layers::layernorm::LayerNorm;
use crate::layers::narrow_strided;
use crate::module::{Loadable, LoaderCtx, LoaderOps, Module, Weight};
use crate::ops::SemanticKernel;
use crate::plan::rules::{SegKind, WeightRule};
use crate::plan::tp::TpPlan;
use crate::tensor::Dtype;
use crate::TensorOps;

/// 塔的超参(来自 `config.json:vision_config`;Holo-9B/35B 逐字段相同)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionCfg {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub out_hidden: usize,
    pub num_pos: usize,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub in_channels: usize,
    /// LayerNorm eps(HF `vision_config` 缺省 1e-6;GGUF mmproj 从
    /// `clip.vision.attention.layer_norm_epsilon` 读)
    pub eps: f32,
    /// 塔线性层 GEMM 档（从 `[vision] gemm` 注入；缺省 F16 = 逐字节旧行为）。
    /// 只影响**复制档**（`tp_world == 1`）的 fused epilogue 路径。
    pub gemm: VisionGemm,
}

/// **视觉塔线性层 GEMM 档**（`[vision] gemm`）。
///
/// 2026-12-11：接线期的 `OWL_VIS_I8` env 门收编为显式配置（AGENTS 纪律：
/// 引擎行为不许由环境变量决定）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionGemm {
    /// f16 cuBLASLt（BIAS/GELU epilogue；缺省）
    #[default]
    F16,
    /// int8 CUTLASS GEMM + per-row 权重量化 + 反量化尾巴（需 `cutlass-i8`；
    /// 2026-12-11 A/B：GEMM 达标但被量化/反量化+节点数吃平，保留为实验档）
    Int8,
    /// **fp8(e4m3) cuBLASLt**（固定量程铸 + alpha=sA·sW，一次发射；
    /// 视觉塔 2026-12-11 定案走这条）
    Fp8,
}

/// **fp8 固定量程**（e4m3 满量程 ±448）。
///
/// e4m3 是浮点格式：正常数区间的相对精度与量程无关 ⇒ 固定量程只影响
/// **越界钳位（SATFINITE）与次正规下界**，换来省掉每线性一发 amax 归约。
/// - 激活 512：塔内 LN/注意力/MLP 输出量级的 10× 以上余量；
/// - 权重 16：Qwen4 塔 GEMM 权重实测 amax = 1.19（`mlp.linear_fc2`），
///   16 = 13× 余量（换 checkpoint 也够）。
pub const FP8_ACT_RANGE: f32 = 512.0;
pub const FP8_W_RANGE: f32 = 16.0;
/// 铸核乘数 = 448 / 量程。
pub const FP8_INV_ACT: f32 = 448.0 / FP8_ACT_RANGE;
pub const FP8_INV_W: f32 = 448.0 / FP8_W_RANGE;
/// GEMM 的 alpha = sA·sW（两量程乘积；见 `matmul_nt_fp8`）。
pub const FP8_ALPHA: f32 = (FP8_ACT_RANGE / 448.0) * (FP8_W_RANGE / 448.0);

/// **fp8 权重伴生件**（装载期烘焙；键 = `{base}.fp8`）。
///
/// `Weight.key` 是 `&'static str`（零分配热路径），键名在构造期一次性定型
/// ⇒ 用 `Box::leak`（全塔 112 条 × ~40 B，进程生命周期常量）。
/// 源侧派生见 `formats::safetensors::convert_chunk_into_bytes` 的 `.fp8` 臂。
fn fp8_sidecar(base: &str, shape: Vec<usize>) -> Weight {
    let key: &'static str = Box::leak(format!("{base}.fp8").into_boxed_str());
    Weight::new_typed(key, shape, Dtype::F8E4M3)
}

/// 线性层权重选择：fp8 档且有伴生件 ⇒ 用已烘焙的 e4m3；否则 f16 原件。
fn linear_weight(base: &Weight, side: &Option<Weight>, gemm: VisionGemm) -> TensorOps {
    match (side, gemm) {
        (Some(q), VisionGemm::Fp8) => q.decl(),
        _ => base.decl(),
    }
}

impl VisionCfg {
    /// **从 `config.json:vision_config` 读**(任意 qwen3_5 系 VLM;零手工抄数)
    pub fn from_json(cfg_text: &[u8]) -> Result<Self, ModelError> {
        let v: serde_json::Value = serde_json::from_slice(cfg_text)
            .map_err(|e| ModelError::Msg(format!("vision config.json 解析: {e}")))?;
        let vc = v
            .get("vision_config")
            .ok_or_else(|| ModelError::Msg("config.json 无 vision_config(不是 VLM?)".into()))?;
        let g = |k: &str| -> Result<usize, ModelError> {
            vc.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Msg(format!("vision_config 缺 {k}")))
        };
        let eps = vc
            .get("layer_norm_epsilon")
            .or_else(|| vc.get("layer_norm_eps"))
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1e-6);
        Ok(VisionCfg {
            depth: g("depth")?,
            hidden: g("hidden_size")?,
            intermediate: g("intermediate_size")?,
            heads: g("num_heads")?,
            out_hidden: g("out_hidden_size")?,
            num_pos: g("num_position_embeddings")?,
            patch: g("patch_size")?,
            temporal: g("temporal_patch_size")?,
            merge: g("spatial_merge_size")?,
            in_channels: g("in_channels")?,
            eps,
            gemm: VisionGemm::F16,
        })
    }

    /// Holo-3.1-9B / 35B-A3B 实测值(`config.json:vision_config`)
    pub fn holo() -> Self {
        VisionCfg {
            depth: 27,
            hidden: 1152,
            intermediate: 4304,
            heads: 16,
            out_hidden: 4096,
            num_pos: 2304,
            patch: 16,
            temporal: 2,
            merge: 2,
            in_channels: 3,
            eps: 1e-6,
            gemm: VisionGemm::F16,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// 塔侧 rope 是 axial 全旋转 ⇒ rotary_dim = head_dim(half = head_dim/2)
    pub fn half(&self) -> usize {
        self.head_dim() / 2
    }

    /// 位置表边长(= √num_pos;Qwen 视觉塔恒为完全平方)
    pub fn grid_side(&self) -> Result<usize, ModelError> {
        let s = (self.num_pos as f64).sqrt().round() as usize;
        // release 也要拦(2026-10-17 审查:原 debug_assert ⇒ 非完全平方时
        // 静默取整,后续 tap/index 全按错误边长算 = 静默错值)
        if s * s != self.num_pos {
            return Err(ModelError::Msg(format!(
                "grid_side: num_pos {} 非完全平方(表边长不可定)",
                self.num_pos
            )));
        }
        Ok(s)
    }

    /// patch 展平宽 = in_channels · temporal · patch²
    pub fn patch_flat(&self) -> usize {
        self.in_channels * self.temporal * self.patch * self.patch
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }
}

/// 视觉塔的 TP 分片维度（工厂构造期的**唯一**校验点）。
///
/// 与文本主干不同，塔的 `hidden` 不在层间切（残差全程全宽），只切：
/// - `heads`：注意力头（qkv/attn/proj 的列/行并行都随头走）；
/// - `intermediate`：MLP 的 fc1/fc2；
/// - `merged`：merger 的 fc1/fc2。
///
/// `patch_embed` / `pos_embed` / LayerNorm 保持复制（小件；切它们只会
/// 增加 gather 而不省多少显存）。所有被切维度必须被 world 整除，否则
/// 这里**响亮拒**，不允许 pad/静默退化。
fn shard_local(plan: TpPlan, dim: usize, what: &str) -> Result<usize, ModelError> {
    plan.shard_len(dim)
        .map_err(|e| ModelError::Msg(format!("视觉塔 TP（{what}）: {e}")))
}

/// 线性 + 输出列偏置的**唯一发射点**。
///
/// - **复制档**（`tp_world == 1`）：走 cuBLASLt 的 BIAS epilogue
///   （`matmul_nt_bias`，一次 GEMM 出结果；2026-12-07 视觉塔性能刀）；
/// - **TP 切分档**（world > 1）：必须保持 `matmul_nt → AR → bias_add` 的
///   次序 —— bias 在 AR **之前**加会被乘 world（vision.rs 顶部已有此律）。
///
/// `row_parallel` = 该 GEMM 的行并行面（`UniformRow`，AR 后加全量 bias）；
/// 融合档把 role 标在融合节点上（复制档无 AR，标记零副作用）。
/// `int8` = 配置 `[vision] gemm = "int8"`（只对复制档生效；权重评估期
/// per-row 量化 + CUTLASS GEMM + 反量化尾巴）。
fn linear_bias(
    x: &TensorOps,
    w: &TensorOps,
    b: &TensorOps,
    fused: bool,
    row_parallel: bool,
    gemm: VisionGemm,
) -> TensorOps {
    // epilogue 臂只有 F16（cuBLASLt 通道）；F32 CPU 对拍档保持两步发射。
    let fused = fused && x.dtype == Dtype::F16;
    // **fp8 档**（`[vision] gemm = "fp8"`）：固定量程铸就 + cuBLASLt fp8 GEMM
    // （一次发射，bias/gelu 在 epilogue；alpha = sA·sW）。
    if fused && gemm == VisionGemm::Fp8 {
        let y = x.matmul_nt_fp8(w, b, FP8_ALPHA, FP8_INV_ACT, FP8_INV_W, false);
        return if row_parallel {
            y.with_tp_role(WeightRule::UniformRow)
        } else {
            y
        };
    }
    // **int8 档**（`[vision] gemm = "int8"`）：权重评估期 per-row 量化 +
    // CUTLASS GEMM + 反量化尾巴。
    if fused && gemm == VisionGemm::Int8 {
        let (wq, sw) = w.quant_i8_row_w();
        let y = x.matmul_nt_i8(&wq, &sw, b, false);
        return if row_parallel {
            y.with_tp_role(WeightRule::UniformRow)
        } else {
            y
        };
    }
    if fused {
        let y = x.matmul_nt_bias(w, b);
        return if row_parallel {
            y.with_tp_role(WeightRule::UniformRow)
        } else {
            y
        };
    }
    let y = x.matmul_nt(w);
    let y = if row_parallel {
        y.with_tp_role(WeightRule::UniformRow)
    } else {
        y
    };
    y.bias_add(b)
}

/// **残差加 + LayerNorm 融合**（2026-12-07）：返回 `(ln, sum)`。
///
/// - `ln` = 节点值（`Op::CallDst` 的 dest）⇒ 消费者天然依赖本节点；
/// - `sum` = **侧输出块**（`t_inout`，内核一并写入）= 新的残差基。它的消费者
///   （下一层的 fused add+LN）同时依赖 `ln` 的后继 ⇒ 对写者有**结构化的
///   传递依赖**，不需要额外顺序边。
///
/// 语义与 `x.add(a)` + `LayerNorm(x+a)` 逐位同（`sum` 先落 f16 再被 LN 读，
/// 与旧两步的舍入点一致）。只接 F16（GPU 核）；F32 CPU 对拍走两步。
fn add_layernorm_fused(
    x: &TensorOps,
    addend: &TensorOps,
    w: &TensorOps,
    b: &TensorOps,
    eps: f32,
    rows: usize,
    cols: usize,
) -> (TensorOps, TensorOps) {
    let ln = TensorOps::uninit(Dtype::F16, vec![rows, cols]);
    let sum = TensorOps::uninit(Dtype::F16, vec![rows, cols]);
    let node = TensorOps::call_dst(&ln, SemanticKernel::AddLayernorm)
        .arg(x)
        .arg(addend)
        .arg(w)
        .arg(b)
        .arg(&sum)
        .arg_i32(cols as i32)
        .arg_f32(eps)
        .with_shape(Dtype::F16, vec![rows, cols]);
    (node, sum)
}

/// 视觉 qkv 投影输出 → q/k/v 分段 + axial rope 单核（F16）。
///
/// 旧路径 = 3×`narrow_strided` + 2×`Rope`（5 发/层）；本核一次发射写
/// `q/k/v [rows, heads, head_dim]`（q/k 走 rotate-half rope，v 直通），
/// 数值与原两段逐位同式（见 `cu/vis/vision_ops.cu::owl_vis_qkv_split_rope_f16`）。
fn qkv_split_rope_fused(
    qkv: &TensorOps,
    cos: &TensorOps,
    sin: &TensorOps,
    pos: &TensorOps,
    rows: usize,
    heads: usize,
    head_dim: usize,
    half: usize,
) -> (TensorOps, TensorOps, TensorOps) {
    let shape = vec![rows, heads, head_dim];
    let q = TensorOps::uninit(Dtype::F16, shape.clone());
    let k = TensorOps::uninit(Dtype::F16, shape.clone());
    let v = TensorOps::uninit(Dtype::F16, shape.clone());
    let node = TensorOps::call_dst(&q, SemanticKernel::QkvSplitRope)
        .arg(qkv)
        .arg(cos)
        .arg(sin)
        .arg(pos)
        .arg(&k)
        .arg(&v)
        .arg_usize(heads)
        .arg_usize(head_dim)
        .arg_usize(half)
        .with_shape(Dtype::F16, shape);
    (node, k, v)
}

/// 线性 + 偏置 + **GELU 融合**（cuBLASLt `GELU_BIAS` epilogue）。
///
/// 复制档一次发射出 `gelu(x·w + b)`；TP 切分档走三步（bias 在 AR 之后，
/// 且 tanh 版与 epilogue 的 erf 版不可互替 —— 切分档保持 tanh 原语义）。
fn linear_bias_gelu(
    x: &TensorOps,
    w: &TensorOps,
    b: &TensorOps,
    fused: bool,
    gemm: VisionGemm,
) -> TensorOps {
    let fused = fused && x.dtype == Dtype::F16;
    if fused && gemm == VisionGemm::Fp8 {
        return x.matmul_nt_fp8(w, b, FP8_ALPHA, FP8_INV_ACT, FP8_INV_W, true);
    }
    if fused && gemm == VisionGemm::Int8 {
        let (wq, sw) = w.quant_i8_row_w();
        return x.matmul_nt_i8(&wq, &sw, b, true);
    }
    if fused {
        x.matmul_nt_bias_gelu(w, b)
    } else {
        x.matmul_nt(w).bias_add(b).gelu_tanh()
    }
}

// ============================================================================
// §1 host 表(纯函数;逐元素可与 HF `vision_utils` 对拍)
// ============================================================================

/// 一图网格:时间片数 × 高 × 宽(patch 数)
pub type GridThw = (usize, usize, usize);

/// 塔的全部 host 表(一次 `build` 出齐;`TensorOps::from_host` 上传后可前向)
#[derive(Clone, Debug)]
pub struct VisionTables {
    /// 双线性 4-tap 索引 [n, 4](表行序)
    pub idx: Vec<f32>,
    /// 4-tap 权重 [n, 4]
    pub wts: Vec<f32>,
    /// axial rope cos [n, half](半表;`owl_rope_half_partial_*` 的 rotate-half 形式)
    pub cos: Vec<f32>,
    /// axial rope sin [n, half]
    pub sin: Vec<f32>,
    /// rope 选表行(恒等 0..n-1;表按 token 序)
    pub pos: Vec<f32>,
    /// 注意力段界 [n_seq+1](f32 数值过线;契约 5)
    pub cu: Vec<f32>,
    /// token 总数(= Σ t·h·w)
    pub rows: usize,
    /// 图/视频数
    pub n_seq: usize,
    /// 逐图 (t,h,w)
    pub grid: Vec<GridThw>,
    /// 超参快照(前向要用)
    pub cfg: VisionCfg,
}

impl VisionTables {
    /// 由 `grid_thw` 算出全部表(HF `get_vision_interpolation_indices_and_weights`
    /// / `get_vision_position_ids` / rope 三处逐式复刻;见设计文档 §1.2 #3/#4)。
    // 结构性豁免(2026-11-02 clippy 清理):循环变量是**维度序**(多数组同索引 / 手工归约要显式序);zip 会藏住对应关系
    #[allow(clippy::needless_range_loop)]
    pub fn build(grid: &[GridThw], cfg: VisionCfg) -> Result<VisionTables, ModelError> {
        if grid.is_empty() {
            return Err(ModelError::Msg("VisionTables::build: grid_thw 为空".into()));
        }
        let merge = cfg.merge;
        let side = cfg.grid_side()?;
        let half = cfg.half();
        let n_pos = cfg.num_pos;

        let rows: usize = grid.iter().map(|(t, h, w)| t * h * w).sum();
        let mut idx = Vec::with_capacity(rows * 4);
        let mut wts = Vec::with_capacity(rows * 4);
        let mut cos = Vec::with_capacity(rows * half);
        let mut sin = Vec::with_capacity(rows * half);
        let mut pos = Vec::with_capacity(rows);
        let mut cu = Vec::with_capacity(grid.len() + 1);
        cu.push(0.0);

        // inv_freq[j] = theta^(-2j/(head_dim/2)),j < half/2 = head_dim/4
        let spatial = cfg.head_dim() / 2;
        let inv: Vec<f32> = (0..spatial / 2)
            .map(|j| 10000.0f32.powf(-(2.0 * j as f32) / spatial as f32))
            .collect();
        if inv.len() * 2 != half {
            return Err(ModelError::Msg(format!(
                "VisionTables::build: head_dim {} 非 4 的整数倍 ⇒ axial rope 半表不齐",
                cfg.head_dim()
            )));
        }

        let mut n = 0usize;
        for &(t, h, w) in grid {
            if h == 0 || w == 0 || t == 0 {
                return Err(ModelError::Msg(format!(
                    "VisionTables::build: 非法网格 ({t},{h},{w})"
                )));
            }
            if h % merge != 0 || w % merge != 0 {
                return Err(ModelError::Msg(format!(
                    "VisionTables::build: 网格 ({h},{w}) 不是 merge {merge} 的整数倍"
                )));
            }
            let (bh, bw) = (h / merge, w / merge);
            for _frame in 0..t {
                for block_row in 0..bh {
                    for block_col in 0..bw {
                        for in_row in 0..merge {
                            for in_col in 0..merge {
                                let row = block_row * merge + in_row;
                                let col = block_col * merge + in_col;
                                let (ht, hw) = axis_taps(row, h, side);
                                let (wt, ww) = axis_taps(col, w, side);
                                for kk in 0..2 {
                                    for jj in 0..2 {
                                        let tap = ht[kk] * side + wt[jj];
                                        // 越界 tap 会被 pos-embed 核拿去查表(读越界/静默错值);
                                        // release 也要拦(2026-10-17 审查:原 debug_assert)
                                        if tap >= n_pos {
                                            return Err(ModelError::Msg(format!(
                                                "VisionTables::build: tap {tap} 越出表行数 {n_pos}\
                                                 (grid {t},{h},{w} / side {side})"
                                            )));
                                        }
                                        idx.push(tap as f32);
                                        wts.push(hw[kk] * ww[jj]);
                                    }
                                }
                                // 2D axial rope:half 表 = [cos(h·f), cos(w·f)]
                                for j in 0..inv.len() {
                                    cos.push((row as f32 * inv[j]).cos());
                                    sin.push((row as f32 * inv[j]).sin());
                                }
                                for j in 0..inv.len() {
                                    cos.push((col as f32 * inv[j]).cos());
                                    sin.push((col as f32 * inv[j]).sin());
                                }
                                pos.push(n as f32);
                                n += 1;
                            }
                        }
                    }
                }
            }
            cu.push(n as f32);
        }
        Ok(VisionTables {
            idx,
            wts,
            cos,
            sin,
            pos,
            cu,
            rows: n,
            n_seq: grid.len(),
            grid: grid.to_vec(),
            cfg,
        })
    }

    /// `pixel_values` 的 host 表 + 图叶(对拍/eager 用;`px` = [rows, patch_flat] f32)。
    ///
    /// `dtype` = **计算 dtype**(须与权重装载的 `LoaderCtx.dtype` 一致):px 与 rope 表随之,
    /// 而 `idx`/`wts`/`pos`/`cu` 恒 f32 —— 线契约如此声明(`vis.pos_embed` 的索引/权重、
    /// `ops.rope` 的 pos、`vis.attn_full` 的 cu_seqlens 都是 F32 槽)。
    pub fn inputs(&self, px: &[f32], dtype: Dtype) -> Result<VisionInputs, ModelError> {
        let raw = self.leaf_bytes(px, dtype)?;
        Ok(self.inputs_from_ops(
            TensorOps::from_host(dtype, raw.px_shape.clone(), &raw.px),
            TensorOps::from_host(Dtype::F32, raw.idx_shape.clone(), &raw.idx),
            TensorOps::from_host(Dtype::F32, raw.wts_shape.clone(), &raw.wts),
            TensorOps::from_host(dtype, raw.cos_shape.clone(), &raw.cos),
            TensorOps::from_host(dtype, raw.sin_shape.clone(), &raw.sin),
            TensorOps::from_host(Dtype::F32, raw.pos_shape.clone(), &raw.pos),
            TensorOps::from_host(Dtype::F32, raw.cu_shape.clone(), &raw.cu),
        ))
    }

    /// **host 字节面**（图捕获/预上传用）：所有输入叶的字节 + 形状。
    ///
    /// `inputs()` = 本函数 + 7 个 `from_host`（同源两条路：图捕获档要求
    /// 图内**零 Htod**，叶由引擎预上传 + htod_batch 原位填）。
    pub fn leaf_bytes(&self, px: &[f32], dtype: Dtype) -> Result<VisionLeafBytes, ModelError> {
        let flat = self.cfg.patch_flat();
        if px.len() != self.rows * flat {
            return Err(ModelError::Msg(format!(
                "VisionTables::leaf_bytes: pixel_values 长 {} ≠ rows·patch_flat = {}",
                px.len(),
                self.rows * flat
            )));
        }
        let cast = |v: &[f32], dt: Dtype| -> Vec<u8> { pack(v, dt) };
        Ok(VisionLeafBytes {
            px: cast(px, dtype),
            px_shape: vec![self.rows, flat],
            idx: cast(&self.idx, Dtype::F32),
            idx_shape: vec![self.rows, 4],
            wts: cast(&self.wts, Dtype::F32),
            wts_shape: vec![self.rows, 4],
            cos: cast(&self.cos, dtype),
            cos_shape: vec![self.rows, self.cfg.half()],
            sin: cast(&self.sin, dtype),
            sin_shape: vec![self.rows, self.cfg.half()],
            // ⚠️ `pos` 按 **rank 2** 声明(`owl_rope_half_partial_*` 的线契约是 [tokens, 1];
            // 核内线性取 `pos[t]`)—— 文本侧 caller 传的是 rank 1,属既存不一致,已记台账。
            pos: cast(&self.pos, Dtype::F32),
            pos_shape: vec![self.rows, 1],
            cu: cast(&self.cu, Dtype::F32),
            cu_shape: vec![self.n_seq + 1],
        })
    }

    /// 由**已有叶**装配前向输入（捕获档：叶是设备块；普通档：`from_host` 叶）。
    #[allow(clippy::too_many_arguments)]
    pub fn inputs_from_ops(
        &self,
        px: TensorOps,
        idx: TensorOps,
        wts: TensorOps,
        cos: TensorOps,
        sin: TensorOps,
        pos: TensorOps,
        cu: TensorOps,
    ) -> VisionInputs {
        VisionInputs {
            px,
            idx,
            wts,
            cos,
            sin,
            pos,
            cu,
            rows: self.rows,
            n_seq: self.n_seq,
            cfg: self.cfg,
        }
    }
}

/// f32 host 值 → 目标 dtype 字节(f16 存储换档;只认塔用到的两档)
fn pack(v: &[f32], dtype: Dtype) -> Vec<u8> {
    match dtype {
        Dtype::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Dtype::F16 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect(),
        other => panic!("vision::pack: 未预期的 dtype {other:?}(塔只走 f32/f16)"),
    }
}

/// 双线性两 tap(HF `_interpolation_axis_taps_weights`;align_corners=True,padding=border)
fn axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    // src = index·(side−1)/max(size−1, 1)(HF 的 clamp(min=1) 防 size==1 除零)
    let src = index as f32 * (side as f32 - 1.0) / (size.max(2) - 1) as f32;
    let floor = src.floor();
    let mut taps = [0usize; 2];
    let mut weights = [0.0f32; 2];
    for k in 0..2 {
        let raw = floor as i64 + k as i64;
        taps[k] = raw.clamp(0, side as i64 - 1) as usize;
        weights[k] = (1.0 - (src - floor - k as f32).abs()).max(0.0);
    }
    (taps, weights)
}

/// `pixel_values` → 目标 dtype 字节（图捕获档每图只重打这一份）。
pub fn pack_pixels(px: &[f32], dtype: Dtype) -> Vec<u8> {
    pack(px, dtype)
}

/// 塔输入叶的 **host 字节**（预上传 / 图捕获档；`VisionTables::leaf_bytes`）。
#[derive(Clone, Debug)]
pub struct VisionLeafBytes {
    pub px: Vec<u8>,
    pub px_shape: Vec<usize>,
    pub idx: Vec<u8>,
    pub idx_shape: Vec<usize>,
    pub wts: Vec<u8>,
    pub wts_shape: Vec<usize>,
    pub cos: Vec<u8>,
    pub cos_shape: Vec<usize>,
    pub sin: Vec<u8>,
    pub sin_shape: Vec<usize>,
    pub pos: Vec<u8>,
    pub pos_shape: Vec<usize>,
    pub cu: Vec<u8>,
    pub cu_shape: Vec<usize>,
}

/// 塔的前向输入叶(host 表已上传;`rows`/`n_seq`/`cfg` 为标量事实)
pub struct VisionInputs {
    pub px: TensorOps,
    pub idx: TensorOps,
    pub wts: TensorOps,
    pub cos: TensorOps,
    pub sin: TensorOps,
    pub pos: TensorOps,
    pub cu: TensorOps,
    pub rows: usize,
    pub n_seq: usize,
    pub cfg: VisionCfg,
}

// ============================================================================
// §2 容器(权重槽 + 前向声明)
// ============================================================================

/// patch_embed:`Conv3d(3→1152, k=s=(2,16,16))` ≡ `MatmulNt([1152, patch_flat])`
///
/// **TP 档保持复制**：权重只有 ~3.5MiB，且输出是残差流的全宽入口；
/// 切它需要在 attention 前 gather，收益为负。vLLM 的 Qwen2/3-VL 同样
/// 只把 qkv/proj/MLP/merger 并行化，patch_embed 保持单卡全量。
pub struct VisionPatchEmbed {
    w: Weight,
    /// fp8 档的装载期量化权重（键 `patch_embed.proj.weight.fp8`；仅 Fp8 档在场）
    wq: Option<Weight>,
    b: Weight,
    patch_flat: usize,
}

impl VisionPatchEmbed {
    pub fn new(cfg: &VisionCfg) -> Self {
        VisionPatchEmbed {
            // 检查点原布局 [hidden, in, t, p, p];前向按 [hidden, patch_flat] 行主序直读
            w: Weight::new(
                "patch_embed.proj.weight",
                vec![
                    cfg.hidden,
                    cfg.in_channels,
                    cfg.temporal,
                    cfg.patch,
                    cfg.patch,
                ],
            ),
            wq: (cfg.gemm == VisionGemm::Fp8).then(|| {
                fp8_sidecar(
                    "patch_embed.proj.weight",
                    vec![
                        cfg.hidden,
                        cfg.in_channels,
                        cfg.temporal,
                        cfg.patch,
                        cfg.patch,
                    ],
                )
            }),
            b: Weight::new("patch_embed.proj.bias", vec![cfg.hidden]),
            patch_flat: cfg.patch_flat(),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.w.is_loaded() && self.b.is_loaded() && self.wq.as_ref().is_none_or(|q| q.is_loaded())
    }

    fn forward(&self, px: &TensorOps, cfg: &VisionCfg) -> TensorOps {
        let w =
            linear_weight(&self.w, &self.wq, cfg.gemm).reshape(vec![cfg.hidden, self.patch_flat]);
        // patch_embed 恒复制（不切）⇒ 恒可融合 epilogue
        linear_bias(px, &w, &self.b.decl(), true, false, cfg.gemm)
    }
}

/// 视觉注意力(qkv 融合 + proj;无 GQA、非因果 —— 见 `AttnFull`)。
///
/// **TP 形态（对齐 vLLM Qwen2/3-VL）**：
/// - `qkv` 按 **q/k/v 三段各自切头**（`SegmentedCol`，每 rank 拿连续的
///   `heads/world` 个头）；不是把 `3·hidden` 连续切一半；
/// - 每个 rank 只算自己的头，`proj` 是行并行（in 切）；
/// - `proj` 的 matmul 输出标记 `UniformRow`，解释器先 allreduce 再叠
///   **全量 bias**（bias 不能在 AR 前加，否则会被乘 world）。
pub struct VisionAttention {
    qkv_w: Weight,
    /// fp8 档伴生件（`attn.qkv.weight.fp8`；仅 Fp8 档在场）
    qkv_wq: Option<Weight>,
    qkv_b: Weight,
    proj_w: Weight,
    /// fp8 档伴生件（`attn.proj.weight.fp8`）
    proj_wq: Option<Weight>,
    proj_b: Weight,
    local_hidden: usize,
    local_heads: usize,
    head_dim: usize,
    half: usize,
    /// 复制档（world=1）⇒ GEMM 可带 BIAS epilogue（见 `linear_bias`）
    fused_bias: bool,
    /// `[vision] gemm`（只对复制档生效）
    gemm: VisionGemm,
}

impl VisionAttention {
    pub fn new_tp(cfg: &VisionCfg, plan: TpPlan) -> Result<Self, ModelError> {
        let local_hidden = shard_local(plan, cfg.hidden, "attention.hidden")?;
        let local_heads = shard_local(plan, cfg.heads, "attention.heads")?;
        let head_dim = cfg.head_dim();
        if local_hidden != local_heads * head_dim {
            return Err(ModelError::Msg(format!(
                "视觉塔 TP：attention 分片宽 {local_hidden} ≠ 分片头 {local_heads} × head_dim {head_dim}"
            )));
        }
        let fp8 = cfg.gemm == VisionGemm::Fp8;
        Ok(VisionAttention {
            qkv_wq: fp8.then(|| fp8_sidecar("attn.qkv.weight", vec![3 * local_hidden, cfg.hidden])),
            proj_wq: fp8.then(|| fp8_sidecar("attn.proj.weight", vec![cfg.hidden, local_hidden])),
            qkv_w: Weight::new("attn.qkv.weight", vec![3 * local_hidden, cfg.hidden]),
            qkv_b: Weight::new("attn.qkv.bias", vec![3 * local_hidden]),
            proj_w: Weight::new("attn.proj.weight", vec![cfg.hidden, local_hidden]),
            proj_b: Weight::new("attn.proj.bias", vec![cfg.hidden]),
            local_hidden,
            local_heads,
            head_dim,
            half: cfg.half(),
            fused_bias: plan.world() == 1,
            gemm: cfg.gemm,
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.qkv_w.is_loaded()
            && self.qkv_b.is_loaded()
            && self.proj_w.is_loaded()
            && self.proj_b.is_loaded()
            && self.qkv_wq.as_ref().is_none_or(|q| q.is_loaded())
            && self.proj_wq.as_ref().is_none_or(|q| q.is_loaded())
    }

    /// `x [n, hidden]` + 表 ⇒ `[n, hidden]`
    fn forward(&self, x: &TensorOps, tb: &VisionInputs) -> TensorOps {
        // ⚠️ `local_hidden` = 本 rank 的 hidden 宽(切列/形状用)；
        //    `local_heads` = 本 rank 的头数。两者都不可用全量 cfg。
        let (n, hw, h, hd, half) = (
            tb.rows,
            self.local_hidden,
            self.local_heads,
            self.head_dim,
            self.half,
        );
        let qkv = linear_bias(
            x,
            &linear_weight(&self.qkv_w, &self.qkv_wq, self.gemm),
            &self.qkv_b.decl(),
            self.fused_bias,
            false,
            self.gemm,
        );
        let dt = qkv.dtype;
        // F16 视觉塔（GPU 生产路径）走单核 qkv 分段 + rope；F32/异常形状回落旧
        // 五发链（3×narrow + 2×rope），保持 CPU 对拍/边界形状语义不变。
        let fused_ok = dt == Dtype::F16
            && tb.cos.dtype == Dtype::F16
            && tb.sin.dtype == Dtype::F16
            && tb.pos.dtype == Dtype::F32
            && qkv.shape() == vec![n, 3 * hw]
            && n > 0
            && h > 0
            && hd > 0
            && hw == h * hd
            && half > 0
            && 2 * half <= hd
            && tb.cos.shape().len() == 2
            && tb.sin.shape().len() == 2
            && tb.cos.shape()[1] == half
            && tb.sin.shape()[1] == half
            && tb.cos.shape()[0] >= n
            && tb.sin.shape()[0] >= n
            && tb.pos.shape().iter().product::<usize>() >= n
            && !qkv.is_poisoned();
        let (q, k, v) = if fused_ok {
            qkv_split_rope_fused(&qkv, &tb.cos, &tb.sin, &tb.pos, n, h, hd, half)
        } else {
            // 三段列切（q/k/v 各 `local_hidden` 宽；源维 = 3·local_hidden）
            let part = |start: usize| -> TensorOps {
                narrow_strided(&qkv, n, 3 * hw, start * hw, hw, vec![n, hw])
            };
            let (q, k, v) = (part(0), part(1), part(2));
            let rope = |z: &TensorOps| -> TensorOps {
                // **几何普查 + 表宽门（2026-12-15）**：核按 `half` 走 `cos_t + p*half`，
                // 表列宽与之不符（或 pos 行数与启动行数不符）必然越表尾。ViT 这条
                // 此前没有任何断言，是"784 token 单段视频之后 rope 越界"的头号余下嫌疑。
                {
                    use std::sync::{Mutex, OnceLock};
                    static SEEN: OnceLock<Mutex<std::collections::HashSet<(usize, usize, usize)>>> =
                        OnceLock::new();
                    let cols = tb.cos.shape().get(1).copied().unwrap_or(0);
                    let rows = tb.cos.shape().first().copied().unwrap_or(0);
                    let key = (n, half, cols);
                    let set = SEEN.get_or_init(|| Mutex::new(Default::default()));
                    let first = set.lock().map(|mut g| g.insert(key)).unwrap_or(false);
                    if first {
                        owl_shared::log_debug!(
                            "vit-rope-census",
                            "rows={n} half={half} 表={:?} pos={:?}（表行 {rows} / 列宽 {cols}）",
                            tb.cos.shape(),
                            tb.pos.shape()
                        );
                    }
                }
                TensorOps::call(SemanticKernel::Rope)
                    .aux(&[n])
                    .arg(z)
                    .arg(&tb.cos)
                    .arg(&tb.sin)
                    .arg(&tb.pos)
                    .arg_usize(h)
                    .arg_usize(hd)
                    .arg_usize(half)
                    .with_shape(dt, vec![n, hw])
            };
            let (q, k) = (
                rope(&q).reshape(vec![n, h, hd]),
                rope(&k).reshape(vec![n, h, hd]),
            );
            (q, k, v.reshape(vec![n, h, hd]))
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let attn = q.attn_full(&k, &v, &tb.cu, tb.n_seq, scale);
        // **AR 在 bias 之前**：proj 是行并行 ⇒ 输出是部分和；先 allreduce，
        // 再由每个 rank 加同一份全量 bias。bias 若先加会被 AR 求和放大 world 倍。
        // （复制档 fused_bias 时无 AR ⇒ 直接走 BIAS epilogue。）
        let y = attn.reshape(vec![n, h * hd]);
        linear_bias(
            &y,
            &linear_weight(&self.proj_w, &self.proj_wq, self.gemm),
            &self.proj_b.decl(),
            self.fused_bias,
            true,
            self.gemm,
        )
    }
}

/// 视觉 MLP(fc1 → **GELU(tanh)** → fc2;两段都有 bias)。
///
/// **TP 形态**：fc1 列并行（out=intermediate 切半），fc2 行并行（in 切半）；
/// fc2 先 AR 再加全量 bias。
pub struct VisionMlp {
    fc1_w: Weight,
    /// fp8 档伴生件（`mlp.linear_fc1.weight.fp8`）
    fc1_wq: Option<Weight>,
    fc1_b: Weight,
    fc2_w: Weight,
    /// fp8 档伴生件（`mlp.linear_fc2.weight.fp8`）
    fc2_wq: Option<Weight>,
    fc2_b: Weight,
    /// 复制档（world=1）⇒ GEMM 可带 BIAS epilogue
    fused_bias: bool,
    /// `[vision] gemm`（只对复制档生效）
    gemm: VisionGemm,
}

impl VisionMlp {
    pub fn new_tp(cfg: &VisionCfg, plan: TpPlan) -> Result<Self, ModelError> {
        let local_inter = shard_local(plan, cfg.intermediate, "mlp.intermediate")?;
        let fp8 = cfg.gemm == VisionGemm::Fp8;
        Ok(VisionMlp {
            fc1_wq: fp8
                .then(|| fp8_sidecar("mlp.linear_fc1.weight", vec![local_inter, cfg.hidden])),
            fc2_wq: fp8
                .then(|| fp8_sidecar("mlp.linear_fc2.weight", vec![cfg.hidden, local_inter])),
            fc1_w: Weight::new("mlp.linear_fc1.weight", vec![local_inter, cfg.hidden]),
            fc1_b: Weight::new("mlp.linear_fc1.bias", vec![local_inter]),
            fc2_w: Weight::new("mlp.linear_fc2.weight", vec![cfg.hidden, local_inter]),
            fc2_b: Weight::new("mlp.linear_fc2.bias", vec![cfg.hidden]),
            fused_bias: plan.world() == 1,
            gemm: cfg.gemm,
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.fc1_w.is_loaded()
            && self.fc1_b.is_loaded()
            && self.fc2_w.is_loaded()
            && self.fc2_b.is_loaded()
            && self.fc1_wq.as_ref().is_none_or(|q| q.is_loaded())
            && self.fc2_wq.as_ref().is_none_or(|q| q.is_loaded())
    }

    fn forward(&self, x: &TensorOps) -> TensorOps {
        // fc1：复制档 = **BIAS+GELU 单发 epilogue**；切分档 = bias_add + tanh 两步
        let h = linear_bias_gelu(
            x,
            &linear_weight(&self.fc1_w, &self.fc1_wq, self.gemm),
            &self.fc1_b.decl(),
            self.fused_bias,
            self.gemm,
        );
        linear_bias(
            &h,
            &linear_weight(&self.fc2_w, &self.fc2_wq, self.gemm),
            &self.fc2_b.decl(),
            self.fused_bias,
            true,
            self.gemm,
        )
    }
}

/// 视觉 block:`x += attn(LN1(x)); x += mlp(LN2(x))`
pub struct VisionBlock {
    norm1: LayerNorm,
    attn: VisionAttention,
    norm2: LayerNorm,
    mlp: VisionMlp,
}

impl VisionBlock {
    pub fn new_tp(cfg: &VisionCfg, plan: TpPlan) -> Result<Self, ModelError> {
        Ok(VisionBlock {
            norm1: LayerNorm::new("norm1.weight", "norm1.bias", cfg.hidden, cfg.eps()),
            attn: VisionAttention::new_tp(cfg, plan)?,
            norm2: LayerNorm::new("norm2.weight", "norm2.bias", cfg.hidden, cfg.eps()),
            mlp: VisionMlp::new_tp(cfg, plan)?,
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.norm1.is_loaded()
            && self.attn.is_loaded()
            && self.norm2.is_loaded()
            && self.mlp.is_loaded()
    }

    fn forward(&self, x: &TensorOps, tb: &VisionInputs) -> TensorOps {
        let ctx = crate::module::ForwardCtx::minimal(tb.rows);
        let a = self.attn.forward(&self.norm1.forward(x, &ctx), tb);
        let x = x.add(&a);
        let m = self.mlp.forward(&self.norm2.forward(&x, &ctx));
        x.add(&m)
    }

    /// LN1 前归一（塔首层/非融合档用）
    fn norm1_forward(&self, x: &TensorOps, rows: usize) -> TensorOps {
        self.norm1
            .forward(x, &crate::module::ForwardCtx::minimal(rows))
    }

    /// 注意力段（输入已是 LN 后）
    fn attn_part(&self, ln: &TensorOps, tb: &VisionInputs) -> TensorOps {
        self.attn.forward(ln, tb)
    }

    /// MLP 段（输入已是 LN 后）
    fn mlp_part(&self, ln: &TensorOps) -> TensorOps {
        self.mlp.forward(ln)
    }

    fn norm2_ref(&self) -> &LayerNorm {
        &self.norm2
    }

    fn norm1_ref(&self) -> &LayerNorm {
        &self.norm1
    }
}

/// merger:LN(1152) → `view(-1, 4608)` → fc1 → **GELU(erf)** → fc2 ⇒ `[n/4, out_hidden]`。
///
/// **TP 形态**：fc1 列并行（merged 维切半），fc2 行并行（in 切半）；
/// fc2 先 AR 再加全量 bias。输出 `merged` 在两 rank 上都是全量（文本主干
/// 需要同构输入），所以不再做 peer 广播。
pub struct VisionMerger {
    norm: LayerNorm,
    fc1_w: Weight,
    /// fp8 档伴生件（`merger.linear_fc1.weight.fp8`）
    fc1_wq: Option<Weight>,
    fc1_b: Weight,
    fc2_w: Weight,
    /// fp8 档伴生件（`merger.linear_fc2.weight.fp8`）
    fc2_wq: Option<Weight>,
    fc2_b: Weight,
    hidden: usize,
    merged_dim: usize,
    /// 复制档（world=1）⇒ GEMM 可带 BIAS epilogue
    fused_bias: bool,
    /// `[vision] gemm`（只对复制档生效）
    gemm: VisionGemm,
}

impl VisionMerger {
    pub fn new_tp(cfg: &VisionCfg, plan: TpPlan) -> Result<Self, ModelError> {
        let merged = cfg.hidden * cfg.merge * cfg.merge;
        let local_merged = shard_local(plan, merged, "merger.merged")?;
        Ok(VisionMerger {
            // HF:`use_postshuffle_norm=False` ⇒ LN 宽度 = hidden(逐 patch),先归一再 shuffle
            norm: LayerNorm::new(
                "merger.norm.weight",
                "merger.norm.bias",
                cfg.hidden,
                cfg.eps(),
            ),
            fc1_wq: (cfg.gemm == VisionGemm::Fp8)
                .then(|| fp8_sidecar("merger.linear_fc1.weight", vec![local_merged, merged])),
            fc2_wq: (cfg.gemm == VisionGemm::Fp8).then(|| {
                fp8_sidecar(
                    "merger.linear_fc2.weight",
                    vec![cfg.out_hidden, local_merged],
                )
            }),
            fc1_w: Weight::new("merger.linear_fc1.weight", vec![local_merged, merged]),
            fc1_b: Weight::new("merger.linear_fc1.bias", vec![local_merged]),
            fc2_w: Weight::new(
                "merger.linear_fc2.weight",
                vec![cfg.out_hidden, local_merged],
            ),
            fc2_b: Weight::new("merger.linear_fc2.bias", vec![cfg.out_hidden]),
            hidden: cfg.hidden,
            merged_dim: merged,
            fused_bias: plan.world() == 1,
            gemm: cfg.gemm,
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.norm.is_loaded()
            && self.fc1_w.is_loaded()
            && self.fc1_b.is_loaded()
            && self.fc2_w.is_loaded()
            && self.fc2_b.is_loaded()
            && self.fc1_wq.as_ref().is_none_or(|q| q.is_loaded())
            && self.fc2_wq.as_ref().is_none_or(|q| q.is_loaded())
    }

    fn forward(&self, x: &TensorOps, rows: usize) -> TensorOps {
        let ctx = crate::module::ForwardCtx::minimal(rows);
        let y = self.norm.forward(x, &ctx);
        let n_merged = rows / (self.merged_dim / self.hidden);
        let y = y.reshape(vec![n_merged, self.merged_dim]);
        // ⚠️ **精确 erf GELU**(与 block MLP 的 tanh 版不同)——
        // cuBLASLt 的 GELU epilogue 就是 erf ⇒ 复制档单发且逐语义精确。
        let h = if self.fused_bias && y.dtype == Dtype::F16 && self.gemm != VisionGemm::Fp8 {
            y.matmul_nt_bias_gelu(&self.fc1_w.decl(), &self.fc1_b.decl())
        } else {
            let h = linear_bias(
                &y,
                &linear_weight(&self.fc1_w, &self.fc1_wq, self.gemm),
                &self.fc1_b.decl(),
                self.fused_bias,
                false,
                self.gemm,
            );
            h.gelu_erf()
        };
        let y = h;
        linear_bias(
            &y,
            &linear_weight(&self.fc2_w, &self.fc2_wq, self.gemm),
            &self.fc2_b.decl(),
            self.fused_bias,
            true,
            self.gemm,
        )
    }
}

/// 塔(容器:patch_embed / pos_embed / 27 block / merger)。
///
/// `plan = single` 是单卡退化；`world > 1` 时构造期按 `TpPlan` 切
/// attention/MLP/merger 的权重，`patch_embed`/`pos_embed`/norm 复制。
/// 前向末尾 `merged` 是 AR 后的全量，两 rank 各持一份 —— 文本主干不需要
/// 再做 peer 广播。
pub struct VisionTower {
    patch_embed: VisionPatchEmbed,
    pos_embed: Weight,
    blocks: Vec<VisionBlock>,
    merger: VisionMerger,
    cfg: VisionCfg,
    plan: TpPlan,
    local_hidden: usize,
    local_heads: usize,
    local_merged: usize,
}

/// 前向产物(逐层 hidden 供对拍;`merged` = 出塔喂文本模型的那一份)
pub struct VisionOut {
    /// 每 block 的输出 [n_patch, hidden](索引 = 层号)
    pub blocks: Vec<TensorOps>,
    /// 出 merger 前(norm 前)的 hidden [n_patch, hidden]
    pub pre_merger: TensorOps,
    /// 出塔 [n_patch/4, out_hidden]
    pub merged: TensorOps,
}

impl VisionTower {
    /// 单卡构造（测试/旧路径；等价 `new_tp(cfg, TpPlan::single())`）。
    pub fn new(cfg: VisionCfg) -> Self {
        Self::new_tp(cfg, TpPlan::single()).expect("单卡视觉塔构造：TpPlan::single 恒等、不会失败")
    }

    /// **TP 构造**（加载器按 `(slice_id, shard)` 调用）。
    ///
    /// 只切视觉塔的 qkv/proj、MLP fc1/fc2、merger fc1/fc2；残差流保持
    /// 全宽。所有被切维必须整除，否则构造期响亮拒。
    pub fn new_tp(cfg: VisionCfg, plan: TpPlan) -> Result<Self, ModelError> {
        if cfg.heads == 0 {
            return Err(ModelError::Msg("视觉塔 TP：heads = 0".into()));
        }
        if !cfg.hidden.is_multiple_of(cfg.heads) {
            return Err(ModelError::Msg(format!(
                "视觉塔 TP：hidden {} 不被 heads {} 整除（head_dim 不整）",
                cfg.hidden, cfg.heads
            )));
        }
        let local_hidden = shard_local(plan, cfg.hidden, "tower.hidden")?;
        let local_heads = shard_local(plan, cfg.heads, "tower.heads")?;
        if local_hidden != local_heads * cfg.head_dim() {
            return Err(ModelError::Msg(format!(
                "视觉塔 TP：hidden 分片 {local_hidden} ≠ 头分片 {local_heads} × head_dim {}",
                cfg.head_dim()
            )));
        }
        let merged = cfg.hidden * cfg.merge * cfg.merge;
        let local_merged = shard_local(plan, merged, "tower.merged")?;
        let blocks = (0..cfg.depth)
            .map(|_| VisionBlock::new_tp(&cfg, plan))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(VisionTower {
            patch_embed: VisionPatchEmbed::new(&cfg),
            pos_embed: Weight::new("pos_embed.weight", vec![cfg.num_pos, cfg.hidden]),
            blocks,
            merger: VisionMerger::new_tp(&cfg, plan)?,
            cfg,
            plan,
            local_hidden,
            local_heads,
            local_merged,
        })
    }

    pub fn cfg(&self) -> VisionCfg {
        self.cfg
    }

    /// 本塔的 TP world（1 = 复制档）。
    pub fn tp_world(&self) -> usize {
        self.plan.world()
    }

    /// 本 rank 的 attention hidden 宽（单卡 = full hidden）。
    pub fn local_hidden(&self) -> usize {
        self.local_hidden
    }

    /// 本 rank 的头数（单卡 = full heads）。
    pub fn local_heads(&self) -> usize {
        self.local_heads
    }

    /// 本 rank 的 merger 分片宽（单卡 = full merged）。
    pub fn local_merged(&self) -> usize {
        self.local_merged
    }

    pub fn is_loaded(&self) -> bool {
        self.patch_embed.is_loaded()
            && self.pos_embed.is_loaded()
            && self.blocks.iter().all(|b| b.is_loaded())
            && self.merger.is_loaded()
    }

    /// 前向(**纯声明**;表已由 [`VisionTables`] 备好)。
    ///
    /// TP 档每层 attention.proj / mlp.fc2 各一次 AR，merger.fc2 一次 AR；
    /// 这些 AR 由解释器按 `UniformRow` 标记注入。残差流始终是全宽。
    pub fn forward(&self, tb: &VisionInputs) -> VisionOut {
        let cfg = &tb.cfg;
        // ① patch_embed + ② pos_embed(4-tap 重采样)
        let h0 = self.patch_embed.forward(&tb.px, cfg);
        let pos = self.pos_embed.decl().pos_embed_bilinear(&tb.idx, &tb.wts);
        let mut h = h0.add(&pos);
        // ③ ×depth:block(LN → attn → LN → mlp)
        //
        // **add+LN 融合流水**（2026-12-07）：每层的"残差加"与**紧随其后的
        // LayerNorm** 合成一发（`owl_add_layernorm_f16`，一次写 sum+norm）：
        // 层内 `x+attn` 配 norm2，跨层 `x+mlp` 配下一层 norm1 ⇒ 每层省 2 发
        // （末层只省 norm2，末残差用普通 add）。
        let rows = tb.rows;
        let hidden = cfg.hidden;
        let fuse_ln = tb.px.dtype == Dtype::F16;
        let mut blocks = Vec::with_capacity(cfg.depth);
        if !fuse_ln || self.blocks.is_empty() {
            for blk in &self.blocks {
                h = blk.forward(&h, tb);
                blocks.push(h.clone());
            }
        } else {
            let mut ln = self.blocks[0].norm1_forward(&h, rows);
            for (i, blk) in self.blocks.iter().enumerate() {
                let a = blk.attn_part(&ln, tb);
                let (ln2, x1) = add_layernorm_fused(
                    &h,
                    &a,
                    &blk.norm2_ref().weight_decl(),
                    &blk.norm2_ref().bias_decl(),
                    blk.norm2_ref().eps(),
                    rows,
                    hidden,
                );
                let m = blk.mlp_part(&ln2);
                if let Some(next) = self.blocks.get(i + 1) {
                    let (ln1, x2) = add_layernorm_fused(
                        &x1,
                        &m,
                        &next.norm1_ref().weight_decl(),
                        &next.norm1_ref().bias_decl(),
                        next.norm1_ref().eps(),
                        rows,
                        hidden,
                    );
                    h = x2;
                    ln = ln1;
                } else {
                    h = x1.add(&m);
                }
                blocks.push(h.clone());
            }
        }
        // ④ merger(注意:merger 自己内含 LN;pre_merger = 归一前 hidden)
        let merged = self.merger.forward(&h, tb.rows);
        VisionOut {
            blocks,
            pre_merger: h,
            merged,
        }
    }
}

// ============================================================================
// §3 装载(槽名与检查点同构;前缀 `model.visual.` 由本容器自己加)
// ============================================================================

impl Loadable for VisionPatchEmbed {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // patch_embed 小件，保持复制（vLLM 同款）。
        let mut ops = self.w.layout(ctx);
        if let Some(q) = &self.wq {
            ops = ops.chain(q.layout(ctx));
        }
        ops.chain(self.b.layout(ctx))
    }
}

impl Loadable for VisionAttention {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // qkv 是 q⊕k⊕v 三段，每段各自按头等分；连续切 3·hidden 会切错。
        let qkv_segs = vec![self.local_hidden; 3];
        let mut ops = self
            .qkv_w
            .layout(ctx)
            .with_rule(WeightRule::SegmentedCol(SegKind::VisionQKV))
            .with_segments(qkv_segs.clone());
        if let Some(q) = &self.qkv_wq {
            ops = ops.chain(
                q.layout(ctx)
                    .with_rule(WeightRule::SegmentedCol(SegKind::VisionQKV))
                    .with_segments(qkv_segs.clone()),
            );
        }
        let mut ops = ops
            .chain(
                self.qkv_b
                    .layout(ctx)
                    .with_rule(WeightRule::SegmentedCol(SegKind::VisionQKV))
                    .with_segments(qkv_segs),
            )
            .chain(self.proj_w.layout(ctx).with_rule(WeightRule::UniformRow));
        if let Some(q) = &self.proj_wq {
            ops = ops.chain(q.layout(ctx).with_rule(WeightRule::UniformRow));
        }
        ops.chain(self.proj_b.layout(ctx).with_rule(WeightRule::Replicate))
    }
}

impl Loadable for VisionMlp {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self.fc1_w.layout(ctx).with_rule(WeightRule::UniformCol);
        if let Some(q) = &self.fc1_wq {
            ops = ops.chain(q.layout(ctx).with_rule(WeightRule::UniformCol));
        }
        let mut ops = ops.chain(self.fc1_b.layout(ctx).with_rule(WeightRule::UniformCol));
        ops = ops.chain(self.fc2_w.layout(ctx).with_rule(WeightRule::UniformRow));
        if let Some(q) = &self.fc2_wq {
            ops = ops.chain(q.layout(ctx).with_rule(WeightRule::UniformRow));
        }
        ops.chain(self.fc2_b.layout(ctx).with_rule(WeightRule::Replicate))
    }
}

impl Loadable for VisionBlock {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        self.norm1
            .layout(ctx)
            .chain(self.attn.layout(ctx))
            .chain(self.norm2.layout(ctx))
            .chain(self.mlp.layout(ctx))
    }
}

impl Loadable for VisionMerger {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self.norm.layout(ctx);
        ops = ops.chain(self.fc1_w.layout(ctx).with_rule(WeightRule::UniformCol));
        if let Some(q) = &self.fc1_wq {
            ops = ops.chain(q.layout(ctx).with_rule(WeightRule::UniformCol));
        }
        ops = ops.chain(self.fc1_b.layout(ctx).with_rule(WeightRule::UniformCol));
        ops = ops.chain(self.fc2_w.layout(ctx).with_rule(WeightRule::UniformRow));
        if let Some(q) = &self.fc2_wq {
            ops = ops.chain(q.layout(ctx).with_rule(WeightRule::UniformRow));
        }
        ops.chain(self.fc2_b.layout(ctx).with_rule(WeightRule::Replicate))
    }
}

impl Loadable for VisionTower {
    /// 槽名 → 检查点全键(`model.visual.` 前缀在此**唯一**落点)
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self
            .patch_embed
            .layout(ctx)
            .chain(self.pos_embed.layout(ctx));
        for (i, blk) in self.blocks.iter().enumerate() {
            ops = ops.chain(blk.layout(ctx).map_keys(|k| format!("blocks.{i}.{k}")));
        }
        ops.chain(self.merger.layout(ctx))
            .map_keys(|k| format!("model.visual.{k}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::DeviceClient;
    use crate::formats::shard::build_shard_pass;
    use crate::testkit::{assert_close, f32_of, st_read, Src};
    use owl_macros::owl_test;

    /// **测试夹具**：`OWL_VIS_GEMM=int8` 把塔切 int8 档（A/B 对拍用）。
    ///
    /// 生产开关是配置 `[vision] gemm`（引擎装载期注入 `VisionCfg.gemm`）；
    /// 测试允许 env 夹具（AGENTS 豁免），但 env 不进入引擎行为。
    fn apply_test_gemm(vcfg: &mut crate::vlm::VlmCfg) {
        match std::env::var("OWL_VIS_GEMM").as_deref() {
            Ok("int8") => vcfg.vision.gemm = VisionGemm::Int8,
            Ok("fp8") => vcfg.vision.gemm = VisionGemm::Fp8,
            _ => {}
        }
    }
    use std::path::{Path, PathBuf};

    /// TP2 视觉塔的**装载形状门**：qkv/proj/MLP/merger 按层侧分片形状声明，
    /// `build_shard_pass` 必须能反推全量并覆盖两 rank；patch/pos/norm 保持全量。
    ///
    /// 这条不跑 GPU，只锁“层侧声明 ↔ 分片规则 ↔ Span 计划”三者一致；
    /// 真正的数值/AR 门由 TP2 vision 冒烟另跑。
    #[test]
    fn vision_tower_tp2_layout_shards_only_the_parallel_weights() {
        let cfg = VisionCfg {
            depth: 2,
            hidden: 1152,
            intermediate: 4304,
            heads: 16,
            out_hidden: 4096,
            num_pos: 2304,
            patch: 16,
            temporal: 2,
            merge: 2,
            in_channels: 3,
            eps: 1e-6,
            gemm: VisionGemm::F16,
        };
        let merged = cfg.hidden * cfg.merge * cfg.merge;
        for rank in 0..2 {
            let plan = TpPlan::new(rank, 2).unwrap();
            let tower = VisionTower::new_tp(cfg, plan).unwrap();
            let ctx = LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                shard: 2,
                slice_id: rank,
                device_repack: false,
                verify: false,
                debug_tap: false,
                staging_mb: 128,
                dump: false,
                stage: None,
            };
            let mut ops = tower.layout(&ctx);
            let spans = build_shard_pass(&mut ops, &ctx).unwrap();
            assert!(!spans.is_empty(), "rank{rank}: TP2 视觉层应产生分片 span");
            let by_key = |key: &str| {
                ops.wants()
                    .iter()
                    .find(|w| w.key == key)
                    .unwrap_or_else(|| panic!("rank{rank}: 缺 want {key}"))
                    .shape
                    .clone()
            };
            let p = "model.visual.blocks.0";
            assert_eq!(
                by_key(&format!("{p}.attn.qkv.weight")),
                vec![3 * cfg.hidden / 2, cfg.hidden],
                "qkv: 三段各切一半，不是 3·hidden 连续切"
            );
            assert_eq!(
                by_key(&format!("{p}.attn.qkv.bias")),
                vec![3 * cfg.hidden / 2]
            );
            assert_eq!(
                by_key(&format!("{p}.attn.proj.weight")),
                vec![cfg.hidden, cfg.hidden / 2]
            );
            assert_eq!(
                by_key(&format!("{p}.attn.proj.bias")),
                vec![cfg.hidden],
                "proj bias 全量（AR 后加）"
            );
            assert_eq!(
                by_key(&format!("{p}.mlp.linear_fc1.weight")),
                vec![cfg.intermediate / 2, cfg.hidden]
            );
            assert_eq!(
                by_key(&format!("{p}.mlp.linear_fc2.weight")),
                vec![cfg.hidden, cfg.intermediate / 2]
            );
            assert_eq!(
                by_key(&format!("{p}.mlp.linear_fc2.bias")),
                vec![cfg.hidden]
            );
            assert_eq!(
                by_key("model.visual.merger.linear_fc1.weight"),
                vec![merged / 2, merged]
            );
            assert_eq!(
                by_key("model.visual.merger.linear_fc2.weight"),
                vec![cfg.out_hidden, merged / 2]
            );
            assert_eq!(
                by_key("model.visual.merger.linear_fc2.bias"),
                vec![cfg.out_hidden]
            );
            // 小件复制：patch_embed / pos_embed / norm 不在 span 表里。
            for key in [
                "model.visual.patch_embed.proj.weight",
                "model.visual.pos_embed.weight",
                "model.visual.blocks.0.norm1.weight",
            ] {
                assert!(
                    !spans.contains_key(key),
                    "rank{rank}: {key} 应保持 Replicate"
                );
            }
        }
    }

    /// 前向声明面：TP2 的 merged 仍是 `[rows/4, out_hidden]` 全量，
    /// 且行并行节点（attention.proj / mlp.fc2 / merger.fc2）在图上存在。
    /// 这条不跑 GPU，锁的是“AR 标记 + 输出形状”不会在 TP 档被切错。
    #[test]
    fn vision_tower_tp2_forward_shape_is_full_width() {
        let cfg = VisionCfg {
            depth: 2,
            hidden: 8,
            intermediate: 16,
            heads: 2,
            out_hidden: 8,
            num_pos: 4,
            patch: 2,
            temporal: 1,
            merge: 2,
            in_channels: 3,
            eps: 1e-6,
            gemm: VisionGemm::F16,
        };
        let grid = vec![(1usize, 4usize, 4usize)];
        let tables = VisionTables::build(&grid, cfg).unwrap();
        let px = vec![0.0f32; tables.rows * cfg.patch_flat()];
        let tb = tables.inputs(&px, Dtype::F16).unwrap();
        for rank in 0..2 {
            let tower = VisionTower::new_tp(cfg, TpPlan::new(rank, 2).unwrap()).unwrap();
            let out = tower.forward(&tb);
            assert_eq!(out.merged.shape(), vec![tables.rows / 4, cfg.out_hidden]);
            assert_eq!(out.pre_merger.shape(), vec![tables.rows, cfg.hidden]);
            assert_eq!(out.blocks.len(), cfg.depth);
        }
    }

    #[test]
    fn vision_tower_tp_rejects_non_divisible_heads() {
        let mut cfg = VisionCfg::holo();
        cfg.heads = 15; // hidden 1152 / 15 = 76.8
        let err = match VisionTower::new_tp(cfg, TpPlan::new(0, 2).unwrap()) {
            Err(e) => e,
            Ok(_) => panic!("heads=15 不可被 world=2 整除，必须拒"),
        };
        assert!(format!("{err}").contains("heads"));
    }

    fn golden_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata")
    }

    /// 全部在场金标(档一 = (1,4,6) 方形小网格;档二 = (1,8,10) 非方形 ⇒ T4 尺寸门)
    fn golden_paths() -> Vec<PathBuf> {
        ["vision_golden.safetensors", "vision_golden2.safetensors"]
            .iter()
            .map(|n| golden_root().join(n))
            .filter(|p| p.exists())
            .collect()
    }

    /// 金标里的网格(工具已存 f32)
    fn golden_grid(g: &Path) -> Vec<GridThw> {
        let raw = st_read(g, "in.grid_thw");
        let mut out = vec![GridThw::default()];
        out[0] = (raw[0] as usize, raw[1] as usize, raw[2] as usize);
        out
    }

    /// 真权重直读(只取 `model.visual.*`;f32 化 —— 与 HF 金标同口径)。
    /// 扫目录里的 `model-*.safetensors`(不解析 index.json ⇒ 零 serde_json 依赖)。
    fn visual_weights() -> (std::collections::HashMap<String, Vec<f32>>, VisionCfg) {
        // 默认档 = **Qwen3.5-4B**(用户裁决 2026-10-15:塔更小(hidden 1024/24 层/hd **64**)
        // + 文本 4B ⇒ 单张 3080 装得下;Holo-9B 塔 head_dim 72 不落 FlashInfer 实例化档)。
        let ckpt = owl_shared::testkit::resource("ckpt:qwen35-4b").unwrap_or_else(|| {
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen/Qwen3.5-4B").into()
        });
        let dir = PathBuf::from(ckpt);
        let mut out = std::collections::HashMap::new();
        let mut shards: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("读模型目录(ckpt:qwen35-4b 可指路)")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                // shard 命名两种:HF 分隔点(`model-00001-of-00002.safetensors`)
                // 与新式(`model.safetensors-00001-of-00002.safetensors`)⇒ 只认 `model` + `.safetensors`
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("model") && n.ends_with(".safetensors"))
            })
            .collect();
        shards.sort();
        assert!(
            !shards.is_empty(),
            "{} 下没有 model-*.safetensors",
            dir.display()
        );
        for shard in shards {
            let bytes = owl_shared::file_loader::read(&shard).expect("shard 读入");
            let st = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors 解析");
            for name in st.names() {
                if !name.starts_with("model.visual.") {
                    continue;
                }
                let t = st.tensor(name).expect("张量");
                let v = match t.dtype() {
                    safetensors::Dtype::F32 => f32_of(t.data()),
                    safetensors::Dtype::BF16 => t
                        .data()
                        .chunks_exact(2)
                        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    safetensors::Dtype::F16 => t
                        .data()
                        .chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect(),
                    other => panic!("{name}: 未预期的 dtype {other:?}"),
                };
                // 键 = **检查点全键**(layout 已带 `model.visual.` 前缀;数据源按全键取数)
                out.insert(name.to_string(), v);
            }
        }
        let cfg_text = owl_shared::file_loader::read(dir.join("config.json"))
            .expect("config.json 读入(视觉塔超参唯一来源)");
        let cfg = VisionCfg::from_json(&cfg_text).expect("vision_config 解析");
        (out, cfg)
    }

    /// 逐层判据(**尺度感知 allclose**):`|Δ| ≤ ATOL_REL·scale + RTOL·|want|`,
    /// `scale = max(1, rms(want))`。
    ///
    /// 依据(实测,两档网格):
    /// - 27 层 f32 流水线的归约序漂移(naive 串行点积 vs torch 分块 SIMD)逐层累积到
    ///   **2.5e-4 绝对**,且常落在**近零元素**上(纯相对项对它无意义)⇒ 需要绝对项;
    /// - 末层激活会**爆量**(HF 自身同爆:max|·| ~7.5e2, rms 122)⇒ 绝对项必须随层尺度缩放,
    ///   否则爆量层上 9.2e-2 的漂移会被误判(相对误差其实只有 1.2e-4);
    /// - 真 bug(布局/公式/错位)的误差是**信号量级**(≈ scale)⇒ 本判据差 2~3 个数量级,不会漏。
    const ATOL_REL: f32 = 2e-3;
    const RTOL: f32 = 1e-4;

    /// f16 档判据(M3):对照 = **HF 的 f16 金标**(`h.*`;同档 ⇒ 只剩归约序差异)。
    /// 尺度感知:`1e-2·max(1,rms) + 2e-2·|want|`。
    /// 注:对 **f32 金标**(`g.*`)只作信息打印 —— 那条差里混着"f16 存储本该有的漂移",
    /// 分不清核错还是精度税(实测 27 层后可达 rms 的 ~10%)。
    /// 实测(档一 24 patch / 27 层,vs **HF f16**):逐层漂移随深度增长,近零元素上
    /// 绝对项主导(blk_14 最坏 1.2e-2 @ |want| 9.3e-2)。判据取 5% rms ——
    /// 真 bug(布局/公式错)的误差是 ~100% rms,差一个数量级,不会漏。
    const F16_ATOL_REL: f32 = 5e-2;
    const F16_RTOL: f32 = 5e-2;

    /// allclose 返回 (最大归一化误差, 该元素下标);误差 ≤ 1 即过。
    /// `atol = atol_rel · max(1, rms(want))`(尺度感知;rms 为 0 的层退回 atol_rel)
    fn allclose(got: &[f32], want: &[f32], atol_rel: f32, rtol: f32) -> (f32, usize) {
        assert_eq!(got.len(), want.len(), "长度不符");
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len().max(1) as f32).sqrt();
        let atol = atol_rel * rms.max(1.0);
        let mut worst = 0.0f32;
        let mut at = 0usize;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let e = (g - w).abs() / (atol + rtol * w.abs());
            if e > worst {
                worst = e;
                at = i;
            }
        }
        (worst, at)
    }

    /// T1:host 表逐元素对拍(interp 索引/权重、axial cos/sin、段界)
    #[test]
    fn t1_tables_match_golden() {
        let goldens = golden_paths();
        if goldens.is_empty() {
            owl_shared::testkit::report::skip("金标不在(tools/vision_golden.py 生成)");
            return;
        }
        let (_, cfg) = visual_weights();
        for g in &goldens {
            let grid = golden_grid(g);
            eprintln!(
                "[vis] 表对拍 档 {} grid={grid:?}",
                g.file_name().unwrap().to_string_lossy()
            );
            tables_match_golden(g, cfg, &grid);
        }
    }

    fn tables_match_golden(g: &Path, cfg: VisionCfg, grid: &[GridThw]) {
        let tb = VisionTables::build(grid, cfg).expect("build tables");
        let want_idx = st_read(g, "g.interp_indices");
        let want_wts = st_read(g, "g.interp_weights");
        assert_eq!(tb.idx.len(), want_idx.len(), "idx 长度");
        assert_eq!(tb.wts.len(), want_wts.len(), "wts 长度");
        assert_eq!(tb.idx, want_idx, "interp 索引逐元素");
        // 容差:三角函数/libm 逐 ULP 差异(torch cos vs Rust cos),绝不足以影响塔判据(1e-4)
        assert_close(&tb.wts, &want_wts, 1e-7, "interp 权重");
        // rope 半表 vs 金标 72 宽表的**前 36 列**(HF 复制两份;我们取半表)
        let want_cos = st_read(g, "g.cos");
        let want_sin = st_read(g, "g.sin");
        let half = cfg.half();
        let rows = tb.rows;
        assert_eq!(want_cos.len(), rows * 2 * half, "金标 cos 应 72 宽");
        let mut got = Vec::with_capacity(rows * half);
        for r in 0..rows {
            got.extend_from_slice(&want_cos[r * 2 * half..r * 2 * half + half]);
        }
        assert_close(&tb.cos, &got, 1e-6, "cos 半表 vs 金标前半");
        let mut gots = Vec::with_capacity(rows * half);
        for r in 0..rows {
            gots.extend_from_slice(&want_sin[r * 2 * half..r * 2 * half + half]);
        }
        assert_close(&tb.sin, &gots, 1e-6, "sin 半表 vs 金标前半");
    }

    /// 装权重 + 前向(CPU face)⇒ 逐层/末层对拍
    async fn tower_forward(
        face: &mut owl_cpu::CpuFace,
        tb: &VisionTables,
        px: &[f32],
    ) -> VisionOut {
        let (weights, cfg) = visual_weights();
        let tower = VisionTower::new(cfg);
        let src = Src::from(weights);
        crate::interpreters::eval_load(&tower, face, &src, &Default::default())
            .await
            .expect("eval_load(vision tower)");
        assert!(tower.is_loaded(), "塔权重未装载齐");
        let inputs = tb.inputs(px, Dtype::F32).expect("inputs");
        tower.forward(&inputs)
    }

    /// **M3 首战**:塔 **f16 GPU 路径**(五个新核 + 声明/拾取/线格式全链)
    /// vs HF **f32** 金标(f16 档判据)。数据源 = 真权重(BF16 检查点 → f16 装载)。
    #[owl_test(gpu)]
    async fn gpu_f16_tower_matches_golden() {
        let goldens = golden_paths();
        let Some(g) = goldens.first() else {
            owl_shared::testkit::report::skip("金标不在(tools/vision_golden.py 生成)");
            return;
        };
        let (weights, cfg) = visual_weights();
        let grid = golden_grid(g);
        let tb = VisionTables::build(&grid, cfg).expect("tables");
        let px = st_read(g, "in.pixel_values");
        let tower = VisionTower::new(cfg);
        let mut gpu = crate::testkit::gpu_client().await;
        let lctx = crate::module::LoaderCtx {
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
        crate::interpreters::eval_load(&tower, &mut gpu, &Src::from(weights), &lctx)
            .await
            .expect("塔 f16 装载(GPU)");
        assert!(tower.is_loaded(), "塔权重未装载齐");
        let inputs = tb.inputs(&px, Dtype::F16).expect("inputs(f16)");
        let out = tower.forward(&inputs);
        let mut roots: Vec<&TensorOps> = out.blocks.iter().collect();
        roots.push(&out.pre_merger);
        roots.push(&out.merged);
        // 诊断:单根 vs 多根(定位 multi-root 影响)
        {
            let single = crate::testkit::harvest_f16(&mut gpu, &out.blocks[0]).await;
            let want = st_read(g, "h.blk_00");
            let d = single
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[vis-mr2] f16 单根 blk_00 对金标 max|Δ| = {d:.3e}");
        }
        let vals = crate::interpreters::eval_ops_multi(&roots, &mut gpu, None)
            .await
            .expect("eval_multi(gpu)");

        for (i, b) in vals.iter().take(cfg.depth).enumerate() {
            let n = tb.rows * cfg.hidden;
            let mut buf = vec![0u8; n * 2];
            gpu.dtoh(b, &mut buf).await.expect("dtoh(f16)");
            let got: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let want = st_read(g, &format!("h.blk_{i:02}")); // HF f16 档
            let want_f32 = st_read(g, &format!("g.blk_{i:02}")); // HF f32 档(信息)
            let drift = got
                .iter()
                .zip(&want_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let (worst, at) = allclose(&got, &want, F16_ATOL_REL, F16_RTOL);
            eprintln!(
                "[vis-gpu] blk_{i:02} f16 档归一化误差 {worst:.3e}(@[{at}] |Δ| {:.3e} / |want| {:.3e});                 对 f32 档最大 |Δ| {drift:.3e}",
                (got[at] - want[at]).abs(),
                want[at].abs()
            );
            assert!(
                worst <= 1.0,
                "gpu blk_{i:02}: f16 档归一化误差 {worst:.3e} > 1"
            );
        }
        {
            let n = (tb.rows / 4) * cfg.out_hidden;
            let mut buf = vec![0u8; n * 2];
            gpu.dtoh(&vals[cfg.depth + 1], &mut buf)
                .await
                .expect("dtoh(f16)");
            let got: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let want = st_read(g, "h.merged");
            let want_f32 = st_read(g, "g.merged");
            let drift = got
                .iter()
                .zip(&want_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let (worst, at) = allclose(&got, &want, F16_ATOL_REL, F16_RTOL);
            eprintln!(
                "[vis-gpu] merged f16 档归一化误差 {worst:.3e}(@[{at}] |Δ| {:.3e});对 f32 档最大 |Δ| {drift:.3e}",
                (got[at] - want[at]).abs()
            );
            assert!(worst <= 1.0, "gpu merged: f16 档归一化误差 {worst:.3e} > 1");
        }
        gpu.close().await.expect("GPU 关机");
    }

    /// **M3 性能实测**(门控 `OWL_VIS_BENCH=1` + `OWL_TEST_DEVICE`):
    /// 1280×736 截图(patch 16 ⇒ 网格 80×46 = **3680 patch**,1024 merged token)
    /// ①整塔 f16 前向(装载后 3 次取最好)②仅注意力核(10 次平均)。
    /// 判据(设计文档 §5 M3):整塔 ≤ 150 ms。
    #[owl_test(gpu)]
    async fn gpu_f16_tower_bench_1280x736() {
        if !owl_shared::env_reader::flag("OWL_VIS_BENCH") {
            owl_shared::testkit::report::skip("OWL_VIS_BENCH 未开(性能档不随常规测试跑)");
            return;
        }
        let (weights, cfg) = visual_weights();
        // 1280×736 px ⇒ 80×46 patch(merge 2 整除 ✓)
        let grid = vec![(1usize, 80usize, 46usize)];
        let tb = VisionTables::build(&grid, cfg).expect("tables");
        let px: Vec<f32> = (0..tb.rows * cfg.patch_flat())
            .map(|i| (i as f32 * 1.7e-4).sin())
            .collect();
        let tower = VisionTower::new(cfg);
        let mut gpu = crate::testkit::gpu_client().await;
        let lctx = crate::module::LoaderCtx {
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
        crate::interpreters::eval_load(&tower, &mut gpu, &Src::from(weights), &lctx)
            .await
            .expect("塔 f16 装载");
        let inputs = tb.inputs(&px, Dtype::F16).expect("inputs(f16)");
        let out = tower.forward(&inputs);
        let mut roots: Vec<&TensorOps> = out.blocks.iter().collect();
        roots.push(&out.merged);
        // 暖机(首次含装载后首调/workspace 初始化)。
        // ⚠️ 用 **scoped**(回收中间块;引擎运行期同款):plain `eval_ops_multi` 会把
        // 27 层全部中间块留活 ⇒ 实测 7.8 GB 常驻,第二轮即撞池碎片化 OOM。
        let trees: Vec<TensorOps> = roots.iter().map(|t| (*t).clone()).collect();
        let refs: Vec<&TensorOps> = trees.iter().collect();
        let _ = crate::interpreters::eval_ops_multi_scoped_env(
            &refs,
            &mut gpu,
            crate::env::EnvProvider::default(),
            None,
        )
        .await
        .expect("warmup");
        gpu.sync().await.expect("sync");
        eprintln!(
            "[vis-bench] 暖机后 vram live {:.1} MiB / total {:.0} MiB",
            owl_shared::vram::live_bytes() as f64 / 1048576.0,
            owl_shared::vram::total_bytes() as f64 / 1048576.0,
        );
        let mut best = f64::MAX;
        for _ in 0..3 {
            gpu.sync().await.expect("sync");
            let t0 = std::time::Instant::now();
            let _ = crate::interpreters::eval_ops_multi_scoped_env(
                &refs,
                &mut gpu,
                crate::env::EnvProvider::default(),
                None,
            )
            .await
            .expect("bench");
            gpu.sync().await.expect("sync"); // ⚠️ server 是异步提交 ⇒ 必须 sync 才含设备时间
            best = best.min(t0.elapsed().as_secs_f64());
        }
        eprintln!(
            "[vis-bench] 整塔 f16 rows={} merged={} ⇒ **{:.1} ms**(3 次最好)",
            tb.rows,
            tb.rows / 4,
            best * 1e3
        );

        // ②仅注意力核(同形状;10 次平均)
        let n = tb.rows * cfg.hidden;
        let hb = |v: &[f32]| -> Vec<u8> { pack(v, Dtype::F16) };
        let q = TensorOps::from_host(
            Dtype::F16,
            vec![tb.rows, cfg.heads, cfg.head_dim()],
            &hb(&vec![0.01f32; n]),
        );
        let k = TensorOps::from_host(
            Dtype::F16,
            vec![tb.rows, cfg.heads, cfg.head_dim()],
            &hb(&vec![0.02f32; n]),
        );
        let v = TensorOps::from_host(
            Dtype::F16,
            vec![tb.rows, cfg.heads, cfg.head_dim()],
            &hb(&vec![0.03f32; n]),
        );
        let cu = TensorOps::from_host(Dtype::F32, vec![tb.n_seq + 1], &pack(&tb.cu, Dtype::F32));
        let scale = 1.0f32 / (cfg.head_dim() as f32).sqrt();
        let attn = q.attn_full(&k, &v, &cu, tb.n_seq, scale);
        let _ = crate::interpreters::eval_ops(attn.step(), &mut gpu)
            .await
            .expect("warm");
        gpu.sync().await.expect("sync");
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            let _ = crate::interpreters::eval_ops(attn.step(), &mut gpu)
                .await
                .expect("bench");
        }
        gpu.sync().await.expect("sync");
        eprintln!(
            "[vis-bench] 仅 attn_full(rows={} × {} 头 × hd{};FlashInfer ragged(FA2 家族);单图,非因果)⇒ **{:.1} ms/层**",
            tb.rows,
            cfg.heads,
            cfg.head_dim(),
            t0.elapsed().as_secs_f64() * 1e2
        );
        gpu.close().await.expect("关机");
    }

    /// 真图金标路径 + 图标签枚举(in./<tag>.pixel_values 推断)
    fn real_golden() -> PathBuf {
        golden_root().join("vision_real.safetensors")
    }

    /// 图筛选(env `OWL_VIS_IMAGE=dog` 只跑指定图;缺省全图)
    fn real_tags(g: &Path) -> Vec<String> {
        let all = real_tags_all(g);
        match std::env::var("OWL_VIS_IMAGE") {
            Ok(pick) => all
                .into_iter()
                .filter(|t| pick.split(',').any(|p| p == t))
                .collect(),
            Err(_) => all,
        }
    }

    fn real_tags_all(g: &Path) -> Vec<String> {
        let buf = owl_shared::file_loader::read(g).expect("真图金标读入");
        let st = safetensors::SafeTensors::deserialize(&buf).expect("safetensors 解析");
        let mut tags: Vec<String> = st
            .names()
            .iter()
            .filter_map(|n| {
                n.strip_prefix("in.")
                    .and_then(|r| r.strip_suffix(".pixel_values"))
                    .map(|s| s.to_string())
            })
            .collect();
        tags.sort();
        tags.dedup();
        tags
    }

    /// **真图验收**(R2 闭环;GPU f16 = 生产路径):
    /// `assets/{bird,cat,dog,flower_blue}.png` 经 HF `Qwen3VLProcessor` 真预处理
    /// (缩放 / patchify / **2×2 块序**)⇒ 我们的塔 vs HF 塔同档金标。
    #[owl_test(gpu)]
    async fn real_images_gpu_f16_match_golden() {
        let g = real_golden();
        if !g.exists() {
            owl_shared::testkit::report::skip("真图金标不在(tools/vision_image_check.py 生成)");
            return;
        }
        let (weights, cfg) = visual_weights();
        let mut gpu = crate::testkit::gpu_client().await;
        let tower = VisionTower::new(cfg);
        let lctx = crate::module::LoaderCtx {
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
        crate::interpreters::eval_load(&tower, &mut gpu, &Src::from(weights), &lctx)
            .await
            .expect("塔 f16 装载");
        for tag in real_tags(&g) {
            let pv = st_read(&g, &format!("in.{tag}.pixel_values"));
            let gr = st_read(&g, &format!("in.{tag}.grid_thw"));
            let grid = vec![(gr[0] as usize, gr[1] as usize, gr[2] as usize)];
            let tb = VisionTables::build(&grid, cfg).expect("tables");
            let inputs = tb.inputs(&pv, Dtype::F16).expect("inputs(f16)");
            let out = tower.forward(&inputs);
            let roots: Vec<&TensorOps> = vec![&out.pre_merger, &out.merged];
            let vals = crate::interpreters::eval_ops_multi(&roots, &mut gpu, None)
                .await
                .expect("eval(gpu)");
            for (i, (name, want_key)) in [
                ("pre_merger", format!("h.{tag}.pre_merger")),
                ("merged", format!("h.{tag}.merged")),
            ]
            .iter()
            .enumerate()
            {
                let n = if i == 0 {
                    tb.rows * cfg.hidden
                } else {
                    (tb.rows / 4) * cfg.out_hidden
                };
                let mut buf = vec![0u8; n * 2];
                gpu.dtoh(&vals[i], &mut buf).await.expect("dtoh");
                let got: Vec<f32> = buf
                    .chunks_exact(2)
                    .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect();
                let want = st_read(&g, want_key);
                let want_f32 = st_read(&g, &want_key.replacen("h.", "g.", 1));
                let ours = got
                    .iter()
                    .zip(&want_f32)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let hf_gap = want
                    .iter()
                    .zip(&want_f32)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let dmax = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "[vis-real] {:12} grid {:?} {:10} f16: vs HF-f16 max|Δ| {dmax:.3e} | 我方 vs **f32** 参考 {ours:.3e} vs HF 自身 f16 偏差 {hf_gap:.3e}(比值 {:.2}x)",
                    tag,
                    grid,
                    name,
                    ours / hf_gap.max(1e-9)
                );
                // **f16 判据 = "不比 HF 自己的 f16 更差"**(对共同 f32 参考各量一次):
                // 实测锚:HF 自己 f32↔f16 在 pre_merger 上相差 rms×6.2~45(按图变),
                // 我方 f16 与它的差距同量级(bird 3.6 vs 7.0;cat 14.3 vs 14.1)⇒ f16 量化主导。
                // 真 bug(hd 错配那类)会给出 rms 的 1000× 量级 ⇒ 与"HF 自身噪声"差 2 个数量级。
                // ⚠️ 实测我方 f16 比 HF 自身 f16 噪声 **大一档**(pre 1.5× / merged 2.8×,bird)——
                // 答案仍全对(见 tools/vision_inject_check.py),但这是**已知精度缺口**,
                // 记在台账待 M4 前查(候选:GEMM 累加设置/中间量保存精度)。
                assert!(
                    ours <= 4.0 * hf_gap + 1e-6,
                    "{tag}/{name}: 我方 f16 偏差 {ours:.3e} > 4 x HF 自身 f16 偏差 {hf_gap:.3e}"
                );
            }
        }
        gpu.close().await.expect("GPU 关机");
    }

    /// 真图 CPU f32 档(与 GPU 档同锚;debug 构建下很慢 ⇒ 门控 `OWL_VIS_CPU_REAL=1`)
    #[tokio::test]
    async fn real_images_cpu_f32_match_golden() {
        if !owl_shared::env_reader::flag("OWL_VIS_CPU_REAL") {
            owl_shared::testkit::report::skip(
                "OWL_VIS_CPU_REAL 未开(debug 下逐图需数十分钟;用 --release)",
            );
            return;
        }
        let g = real_golden();
        if !g.exists() {
            owl_shared::testkit::report::skip("真图金标不在");
            return;
        }
        let (weights, cfg) = visual_weights();
        let mut cpu = owl_cpu::CpuFace::new();
        let tower = VisionTower::new(cfg);
        let lctx = crate::module::LoaderCtx {
            mtp: false,
            dtype: Dtype::F32,
            shard: 1,
            slice_id: 0,
            device_repack: false,
            verify: false,
            debug_tap: false,
            staging_mb: 128,
            dump: false,
            stage: None,
        };
        crate::interpreters::eval_load(&tower, &mut cpu, &Src::from(weights), &lctx)
            .await
            .expect("塔 f32 装载");
        for tag in real_tags(&g) {
            let pv = st_read(&g, &format!("in.{tag}.pixel_values"));
            let gr = st_read(&g, &format!("in.{tag}.grid_thw"));
            let grid = vec![(gr[0] as usize, gr[1] as usize, gr[2] as usize)];
            let tb = VisionTables::build(&grid, cfg).expect("tables");
            let inputs = tb.inputs(&pv, Dtype::F32).expect("inputs");
            let out = tower.forward(&inputs);
            let pm = crate::testkit::harvest(&mut cpu, &out.pre_merger).await;
            let mg = crate::testkit::harvest(&mut cpu, &out.merged).await;
            let wp = st_read(&g, &format!("g.{tag}.pre_merger"));
            let wm = st_read(&g, &format!("g.{tag}.merged"));
            let (w1, a1) = allclose(&pm, &wp, ATOL_REL, RTOL);
            let (w2, a2) = allclose(&mg, &wm, 1e-3, 1e-3);
            let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
            eprintln!(
                "[vis-real-cpu] {:12} grid {:?} pre {w1:.3e}(@[{a1}] |Δ| {:.3e} want {:.3e} rms {:.3e}) merged {w2:.3e}(@[{a2}] |Δ| {:.3e} rms {:.3e})",
                tag,
                grid,
                (pm[a1] - wp[a1]).abs(),
                wp[a1],
                rms(&wp),
                (mg[a2] - wm[a2]).abs(),
                rms(&wm)
            );
            assert!(
                w1 <= 1.0 && w2 <= 1.0,
                "{tag}: 归一化误差 pre {w1:.3e} / merged {w2:.3e}"
            );
        }
    }

    /// T2/T3:逐层 + 末层对拍(HF 金标;CPU face f32)
    #[tokio::test]
    async fn t2_layers_match_golden() {
        let goldens = golden_paths();
        if goldens.is_empty() {
            owl_shared::testkit::report::skip("金标不在(tools/vision_golden.py 生成)");
            return;
        }
        let (_, cfg) = visual_weights();
        for g in &goldens {
            eprintln!(
                "[vis] 塔对拍 档 {} grid={:?}",
                g.file_name().unwrap().to_string_lossy(),
                golden_grid(g)
            );
            tower_matches_golden(g, cfg).await;
        }
    }

    async fn tower_matches_golden(g: &Path, cfg: VisionCfg) {
        let grid = golden_grid(g);
        let tb = VisionTables::build(&grid, cfg).expect("build tables");
        let px = st_read(g, "in.pixel_values");

        let mut face = owl_cpu::CpuFace::new();
        let out = tower_forward(&mut face, &tb, &px).await;

        // 多根一次求值(共享 CSE;别逐根重跑 —— 那是 27× 整塔)
        let mut roots: Vec<&TensorOps> = out.blocks.iter().collect();
        roots.push(&out.pre_merger);
        roots.push(&out.merged);
        let blocks = crate::interpreters::eval_ops_multi(&roots, &mut face, None)
            .await
            .expect("eval_multi");

        for (i, b) in blocks.iter().take(cfg.depth).enumerate() {
            let n = tb.rows * cfg.hidden;
            let mut buf = vec![0u8; n * 4];
            face.dtoh(b, &mut buf).await.expect("dtoh");
            let got = f32_of(&buf);
            let want = st_read(g, &format!("g.blk_{i:02}"));
            let (worst, at) = allclose(&got, &want, ATOL_REL, RTOL);
            eprintln!(
                "[vis] blk_{i:02} 归一化误差 {worst:.3e}(@[{at}] |Δ| {:.3e} / |want| {:.3e})",
                (got[at] - want[at]).abs(),
                want[at].abs()
            );
            assert!(worst <= 1.0, "blk_{i:02}: 归一化误差 {worst:.3e} > 1");
        }
        // pre_merger
        {
            let n = tb.rows * cfg.hidden;
            let mut buf = vec![0u8; n * 4];
            face.dtoh(&blocks[cfg.depth], &mut buf).await.expect("dtoh");
            let got = f32_of(&buf);
            let want = st_read(g, "g.pre_merger");
            let (worst, at) = allclose(&got, &want, ATOL_REL, RTOL);
            eprintln!(
                "[vis] pre_merger 归一化误差 {worst:.3e}(@[{at}] |Δ| {:.3e})",
                (got[at] - want[at]).abs()
            );
            assert!(worst <= 1.0, "pre_merger: 归一化误差 {worst:.3e} > 1");
        }
        // merged
        {
            let n = (tb.rows / 4) * cfg.out_hidden;
            let mut buf = vec![0u8; n * 4];
            face.dtoh(&blocks[cfg.depth + 1], &mut buf)
                .await
                .expect("dtoh");
            let got = f32_of(&buf);
            let want = st_read(g, "g.merged");
            let (worst, at) = allclose(&got, &want, 1e-3, 1e-3);
            eprintln!(
                "[vis] merged 归一化误差 {worst:.3e}(@[{at}] |Δ| {:.3e})",
                (got[at] - want[at]).abs()
            );
            assert!(worst <= 1.0, "merged: 归一化误差 {worst:.3e} > 1");
        }
    }

    /// **完全平方门**(2026-10-17 审查 §五轮):`num_pos` 非完全平方时表边长
    /// 不可定 ⇒ `grid_side` 必须**响亮拒**(修前 debug_assert ⇒ release 静默取整,
    /// 后续 tap/index 全按错误边长算)。
    #[test]
    fn grid_side_is_loud_on_non_square() {
        let mut cfg = VisionCfg::holo(); // 任意基线,只改 num_pos
        cfg.num_pos = 5; // 非完全平方
        let e = cfg.grid_side().expect_err("非完全平方必须拒");
        assert!(format!("{e}").contains("完全平方"), "{e}");
        cfg.num_pos = 4;
        assert_eq!(cfg.grid_side().expect("4 = 2²"), 2);
    }

    /// **Qwen4 视觉装配冒烟**（2026-12-07，视觉接线第一刀）。
    ///
    /// 真权重（`OWL_QWEN4_FP8` 目录的 `model.visual.*`，BF16）+ **合成像素**
    /// ⇒ 走引擎同一条装配面：`VlmCfg::from_qwen4` → `VisionTower::new_tp` →
    /// `Vlm::from_tower` → `tower_inputs/tower_forward` → `inputs`（m-RoPE/行号）。
    ///
    /// 判据：`merged [rows/4, out_hidden]`、逐元素有限、非全零，且
    /// `inputs()` 的占位-token 数 == 塔行数（HF `masked_scatter` 同一不变量）。
    /// 数值对拍门在 4B 金标档（塔与 Qwen3.5-VL 几何逐字段相同）。
    ///
    /// 跑法：`OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<目录> cargo test \
    ///        -p owl-models --lib qwen4_tower_smoke_gpu -- --nocapture`
    /// **int8 链路小台子**（2026-12-10）：`matmul_nt_bias` vs
    /// `quant_i8_row_w + matmul_nt_i8` 的数值对拍，定位量化链 bug。
    #[tokio::test]
    async fn i8_gemm_probe_gpu() {
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let mut gpu = crate::testkit::gpu_client().await;
        // `cutlass-i8` 关着时 int8 臂跑期响亮拒 —— 台子按"跳过"记账
        // （不让"没开 feature"变成红门）。
        if !owl_kernels::family::i8_cutlass::available() {
            owl_shared::testkit::report::skip("cutlass-i8 未构建（int8 台子跳过）");
            gpu.close().await.expect("关机");
            return;
        }
        let (m, k, n) = (64usize, 64usize, 32usize);
        let hb = |cnt: usize, step: f32| -> Vec<u8> {
            (0..cnt)
                .flat_map(|i| half::f16::from_f32(((i as f32) * step).sin() * 0.5).to_le_bytes())
                .collect()
        };
        let a = TensorOps::from_host(Dtype::F16, vec![m, k], &hb(m * k, 0.017));
        let w = TensorOps::from_host(Dtype::F16, vec![n, k], &hb(n * k, 0.031));
        let b = TensorOps::from_host(Dtype::F16, vec![n], &vec![0u8; n * 2]);
        let (wq, sw) = w.quant_i8_row_w();
        let y16 = a.matmul_nt_bias(&w, &b);
        let y8 = a.matmul_nt_i8(&wq, &sw, &b, false);
        let v16 = crate::testkit::harvest_f16(&mut gpu, &y16).await;
        let v8 = crate::testkit::harvest_f16(&mut gpu, &y8).await;
        let mx16 = v16.iter().fold(0f32, |x, y| x.max(y.abs()));
        let mx8 = v8.iter().fold(0f32, |x, y| x.max(y.abs()));
        let d = v16
            .iter()
            .zip(&v8)
            .fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        eprintln!(
            "[i8-probe] m={m} k={k} n={n} max16={mx16:.4} max8={mx8:.4} max|d|={d:.4} ratio={:.2}",
            mx8 / mx16.max(1e-9)
        );
        eprintln!("  y16[0..4]={:?}", &v16[..4.min(v16.len())]);
        eprintln!("  y8 [0..8]={:?}", &v8[..8.min(v8.len())]);
        eprintln!("  y16[32..36]={:?}", &v16[32..36.min(v16.len())]);
        let sv = crate::testkit::harvest(&mut gpu, &sw).await;
        eprintln!(
            "  sw[0..4]={:?} sw.len={}",
            &sv[..4.min(sv.len())],
            sv.len()
        );
        eprintln!("  y8 [32..36]={:?}", &v8[32..36.min(v8.len())]);
        gpu.close().await.expect("关机");
    }

    /// **fp8 铸位型对拍**（2026-12-11）：设备核 `owl_cast_fp8_f16` vs 装载期
    /// host 量化 `ple::fp8::f32_to_e4m3` —— **逐字节相等**（RN-even + 饱和）。
    ///
    /// 为什么必须有：装载期烘焙（`.fp8` 伴生件）与评估期现铸是同一语义的
    /// 两条路；rounding 差一位就会让"同一 checkpoint 两种装载方式"数值漂移，
    /// 且只在真机对拍时才显形。
    #[tokio::test]
    async fn fp8_cast_bit_parity_gpu() {
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let mut gpu = crate::testkit::gpu_client().await;
        let n = 4096usize;
        // 覆盖量程两端 + 次正规 + 负数（用确定性伪随机）
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let x = ((i as f32) * 0.618_034).fract() * 2.0 - 1.0;
                x * if i % 3 == 0 {
                    1.0
                } else if i % 3 == 1 {
                    0.01
                } else {
                    400.0
                }
            })
            .collect();
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let x = TensorOps::from_host(Dtype::F16, vec![n], &bytes);
        let q = x.cast_fp8(FP8_INV_W);
        let qb = crate::interpreters::eval_ops(q.step(), &mut gpu)
            .await
            .expect("eval cast");
        let mut got = vec![0u8; n];
        gpu.dtoh(&qb, &mut got).await.expect("dtoh");
        let mut bad = 0usize;
        for (i, v) in vals.iter().enumerate() {
            let want = crate::ple::fp8::f32_to_e4m3(half::f16::from_f32(*v).to_f32() * FP8_INV_W);
            if got[i] != want {
                if bad < 8 {
                    eprintln!(
                        "[fp8-parity] i={i} v={v} got={:#04x} want={:#04x}",
                        got[i], want
                    );
                }
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "设备铸与 host 量化有 {bad} 处位型失配");
        gpu.close().await.expect("关机");
    }

    /// **fp8 GEMM 台子**（2026-12-11）：固定小矩阵 vs f16 bias 臂对拍。
    ///
    /// 对拍口径：`alpha·inv_act·inv_w == 1`（量程一致）⇒ 差异只剩 e4m3 舍入。
    #[tokio::test]
    async fn fp8_gemm_probe_gpu() {
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let mut gpu = crate::testkit::gpu_client().await;
        let (m, k, n) = (64usize, 128usize, 32usize);
        let hb = |cnt: usize, step: f32| -> Vec<u8> {
            (0..cnt)
                .flat_map(|i| half::f16::from_f32(((i as f32) * step).sin() * 0.5).to_le_bytes())
                .collect()
        };
        let a = TensorOps::from_host(Dtype::F16, vec![m, k], &hb(m * k, 0.017));
        let w = TensorOps::from_host(Dtype::F16, vec![n, k], &hb(n * k, 0.031));
        let b = TensorOps::from_host(Dtype::F16, vec![n], &vec![0u8; n * 2]);
        let y16 = a.matmul_nt_bias(&w, &b);
        let y8 = a.matmul_nt_fp8(&w, &b, FP8_ALPHA, FP8_INV_ACT, FP8_INV_W, false);
        let v16 = crate::testkit::harvest_f16(&mut gpu, &y16).await;
        let v8 = crate::testkit::harvest_f16(&mut gpu, &y8).await;
        let mx16 = v16.iter().fold(0f32, |x, y| x.max(y.abs()));
        let mx8 = v8.iter().fold(0f32, |x, y| x.max(y.abs()));
        let bad = v8.iter().filter(|v| !v.is_finite()).count();
        let d = v16
            .iter()
            .zip(&v8)
            .fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        let rel = v16
            .iter()
            .zip(&v8)
            .fold(0f32, |x, (p, q)| x.max((p - q).abs() / p.abs().max(1e-3)));
        let rows_bad: Vec<usize> = (0..m)
            .map(|r| (0..n).filter(|c| !v8[r * n + c].is_finite()).count())
            .collect();
        eprintln!(
            "[fp8-probe] m={m} k={k} n={n} max16={mx16:.4} max8={mx8:.4} nonfinite={bad} max|d|={d:.4} maxrel={rel:.4}"
        );
        eprintln!(
            "[fp8-probe] first-row bad={} tail rows bad={:?}",
            rows_bad[0],
            &rows_bad[m.saturating_sub(4)..]
        );
        eprintln!("[fp8-probe] v8[0..8]={:?}", &v8[..8.min(v8.len())]);
        // 受控台子：x=0.25、w=1、alpha=1、inv=1 ⇒ y = k*0.25（e4m3 两值都精确）
        {
            let (mm, kk, nn) = (64usize, 128usize, 32usize);
            let hx: Vec<u8> = (0..mm * kk)
                .flat_map(|_| half::f16::from_f32(0.25).to_le_bytes())
                .collect();
            let hw: Vec<u8> = (0..nn * kk)
                .flat_map(|_| half::f16::from_f32(1.0).to_le_bytes())
                .collect();
            let x = TensorOps::from_host(Dtype::F16, vec![mm, kk], &hx);
            let w2 = TensorOps::from_host(Dtype::F16, vec![nn, kk], &hw);
            let b2 = TensorOps::from_host(Dtype::F16, vec![nn], &vec![0u8; nn * 2]);
            // 标定：x = [0.25, 0.5, 1, 2, 4] 重复；inv=1 与 inv=2 各看一次位型
            let vals = [0.25f32, 0.5, 1.0, 2.0, 4.0];
            let hx2: Vec<u8> = (0..mm * kk)
                .flat_map(|i| half::f16::from_f32(vals[i % vals.len()]).to_le_bytes())
                .collect();
            let xr = TensorOps::from_host(Dtype::F16, vec![mm, kk], &hx2);
            for inv in [1.0f32, 2.0] {
                let qx = xr.cast_fp8(inv);
                let qb = crate::interpreters::eval_ops(qx.step(), &mut gpu)
                    .await
                    .expect("eval cast");
                let mut raw = vec![0u8; mm * kk];
                gpu.dtoh(&qb, &mut raw).await.expect("dtoh cast");
                eprintln!(
                    "[fp8-probe] inv={inv} qx[0..5]={:?}（期望 inv=1: 0x28,0x30,0x38,0x40,0x48）",
                    &raw[..5]
                );
            }
            let y = x.matmul_nt_fp8(&w2, &b2, 1.0, 1.0, 1.0, false);
            let v = crate::testkit::harvest_f16(&mut gpu, &y).await;
            eprintln!(
                "[fp8-probe] 受控 y[0..4]={:?}（期望 32.0）",
                &v[..4.min(v.len())]
            );
        }
        assert_eq!(bad, 0, "fp8 输出必须有限");
        // 判据：最大绝对误差 ≤ 5%·max|v16|（逐元素 rel 在近零处无意义）
        assert!(
            d <= 0.05 * mx16.max(1e-3),
            "fp8 max|d|={d} 超 5%·max16={:.4}",
            0.05 * mx16
        );
        gpu.close().await.expect("关机");
    }

    #[tokio::test]
    async fn qwen4_tower_smoke_gpu() {
        use crate::vlm::{Vlm, VlmCfg};
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
            return;
        };
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let dir = PathBuf::from(dir);
        let raw = std::fs::read(dir.join("config.json")).expect("config.json");
        // 装配超参（config.json 单源；防手抄漂移）
        let mut vcfg = VlmCfg::from_qwen4(&raw).expect("VlmCfg::from_qwen4");
        apply_test_gemm(&mut vcfg);
        assert_eq!(
            (
                vcfg.vision.depth,
                vcfg.vision.hidden,
                vcfg.vision.out_hidden
            ),
            (27, 1152, 2048)
        );
        assert_eq!(
            (vcfg.vision.heads, vcfg.vision.merge, vcfg.vision.num_pos),
            (16, 2, 2304)
        );
        assert_eq!(vcfg.hidden, 2048, "塔 out_hidden = 文本 hidden");
        assert_eq!(vcfg.image_token, 248056);
        assert_eq!(vcfg.mrope.half(), 32, "rotary 64 → half 32");
        assert!(vcfg.text_spec.is_none(), "Qwen4 文本主干由引擎持有");

        // 合成图：t=1,h=4,w=6 ⇒ 24 patch ⇒ merged 6 行
        let grid = vec![(1usize, 4usize, 6usize)];
        let tower = VisionTower::new_tp(vcfg.vision, TpPlan::single()).expect("塔构造");
        let mut gpu = crate::testkit::gpu_client().await;
        let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
        // 视觉段 = BF16 裸权重：直接开 SafeTensors 源（Qwen4-FP8 目录里的
        // PLE `.weight_scale` 会让 `detect` 误判成 pack-quantized 半套；
        // PLE 的 I64 偏移表须走 allow_metadata 不进索引）。
        let src = crate::formats::safetensors::SafeTensorsSource::open_dir_allow_metadata(&dir)
            .expect("视觉源打开");
        crate::formats::load::load_component(&mut gpu, &tower, &src, opts)
            .await
            .expect("Qwen4 model.visual.* 装载");
        let vlm = Vlm::from_tower(tower, vcfg).expect("Vlm::from_tower");
        assert!(vlm.tower().is_loaded(), "塔权重必须装齐");

        let tables = VisionTables::build(&grid, vlm.cfg().vision).expect("tables");
        let px: Vec<f32> = (0..tables.rows * vlm.cfg().vision.patch_flat())
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let tb = vlm
            .tower_inputs(&grid, &px, Dtype::F16)
            .expect("tower_inputs");
        let m = vlm.tower_forward(&tb);
        assert_eq!(
            m.shape(),
            vec![tables.rows / 4, vlm.cfg().vision.out_hidden],
            "merged = [rows/4, out_hidden]"
        );
        let v = crate::testkit::harvest_f16(&mut gpu, &m).await;
        assert_eq!(v.len(), tables.rows / 4 * vlm.cfg().vision.out_hidden);
        assert!(
            v.iter().all(|x| x.is_finite()),
            "塔输出必须有限（NaN/Inf = 装载或核错）"
        );
        assert!(
            v.iter().any(|x| x.abs() > 1e-3),
            "塔输出不应全零（果真跑了塔，不是零块）"
        );

        // 引擎 prepare_vlm_rank 的同一条 host 面：占位 token 数必须 == 塔行数
        let ids = vec![vlm.cfg().image_token; tables.rows / 4];
        let ins = vlm
            .inputs(&ids, &grid, &[], Dtype::F16)
            .expect("Vlm::inputs(占位/m-RoPE/行号)");
        assert_eq!(ins.tokens, ids.len());
        assert_eq!(
            ins.idx_host,
            (0..ids.len()).map(|i| i as f32).collect::<Vec<f32>>(),
            "行号表 = 0..n（HF masked_scatter 同序）"
        );
        assert_eq!(ins.cos.shape(), vec![ids.len(), 32]);
        eprintln!(
            "[qwen4-vis] grid={grid:?} merged={:?} max|·|={:.4}",
            m.shape(),
            v.iter().fold(0f32, |a, x| a.max(x.abs()))
        );
        gpu.close().await.expect("关机");
    }

    /// **Qwen4 塔性能剖析**（2026-12-07）：用内置性能框架（`OWL_GPU_PROF=1`
    /// 的逐核设备时 `gpu.<核名>` + metrics epoch）给出算子级热点。
    ///
    /// 三个网格：小图 (1,8,8)=64 patch、中图 (1,32,32)=1024、真实截图量级
    /// (1,44,80)=3520 patch（1280×704 / 16）⇒ merged 16 / 256 / 880 行。
    ///
    /// 跑法：
    /// ```text
    /// OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<dir> OWL_GPU_PROF=1 \
    ///   cargo test -p owl-models --lib qwen4_tower_perf_gpu -- --nocapture
    /// ```
    /// ⚠️ `OWL_GPU_PROF` 每发射同步 ⇒ 墙钟 = Σ核时 + 每次 ~10µs 底噪；热点
    /// 排序有效，绝对吞吐看无剖析档（e2e 门的 prefill 墙钟）。
    #[tokio::test]
    async fn qwen4_tower_perf_gpu() {
        use crate::vlm::{Vlm, VlmCfg};
        use owl_shared::metrics::{MetricsFilter, MetricsSort};
        let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
            return;
        };
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        // 剖析档（逐核）可选：不开只打墙钟（真实吞吐）。
        let prof = owl_shared::env_reader::flag("OWL_GPU_PROF");
        let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
        let dir = PathBuf::from(dir);
        let raw = std::fs::read(dir.join("config.json")).expect("config.json");
        let mut vcfg = VlmCfg::from_qwen4(&raw).expect("VlmCfg::from_qwen4");
        apply_test_gemm(&mut vcfg);
        let tower = VisionTower::new(vcfg.vision);
        let mut gpu = crate::testkit::gpu_client().await;
        let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
        let src = crate::formats::safetensors::SafeTensorsSource::open_dir_allow_metadata(&dir)
            .expect("视觉源");
        crate::formats::load::load_component(&mut gpu, &tower, &src, opts)
            .await
            .expect("塔装载");
        let vlm = Vlm::from_tower(tower, vcfg).expect("from_tower");

        // **RTT 分账**：400 次 alloc / free（无核）vs 400 节点链。
        {
            let t = std::time::Instant::now();
            let mut bs = Vec::with_capacity(400);
            for _ in 0..400 {
                bs.push(
                    gpu.alloc(Dtype::F16, 1024, "micro.alloc")
                        .await
                        .expect("alloc"),
                );
            }
            let ta = t.elapsed();
            let ids: Vec<u64> = bs.iter().map(|b| b.id).collect();
            let t = std::time::Instant::now();
            gpu.free(&ids).await.expect("free");
            let tf = t.elapsed();
            eprintln!(
                "[vis-perf] RTT：400 alloc={:.1}ms（{:.1}µs/次）· 400 free={:.1}ms（{:.1}µs/次）",
                ta.as_secs_f64() * 1e3,
                ta.as_secs_f64() * 1e6 / 400.0,
                tf.as_secs_f64() * 1e3,
                tf.as_secs_f64() * 1e6 / 400.0
            );
        }
        // **逐节点底噪标定**：400 个 add 节点（GPU 时≈0）⇒ eval 墙钟 / 节点。
        {
            let one = TensorOps::from_host(Dtype::F16, vec![1024], &vec![0u8; 2048]);
            let mut x = TensorOps::from_host(Dtype::F16, vec![1024], &vec![0u8; 2048]);
            for _ in 0..400 {
                x = x.add(&one);
            }
            let t = std::time::Instant::now();
            let _ = crate::testkit::harvest_f16(&mut gpu, &x).await;
            eprintln!(
                "[vis-perf] 底噪：400 节点 eval = {:.1}ms ⇒ {:.1}µs/节点",
                t.elapsed().as_secs_f64() * 1e3,
                t.elapsed().as_secs_f64() * 1e6 / 400.0
            );
        }

        // `OWL_VIS_PERF_GRID=HxW`：只跑一个网格（或缺省三档）；
        // 给任意 HxW 也可（例如 96x54 / 160x90 对应 1536x864 / 2560x1440）。
        let only_grid = std::env::var("OWL_VIS_PERF_GRID").ok();
        let grids: Vec<GridThw> = match only_grid.as_deref() {
            Some(want) => {
                let (h, w) = want
                    .split_once('x')
                    .and_then(|(h, w)| Some((h.parse().ok()?, w.parse().ok()?)))
                    .unwrap_or_else(|| panic!("OWL_VIS_PERF_GRID 需 HxW，实得 {want:?}"));
                vec![(1, h, w)]
            }
            None => vec![(1, 44, 80), (1, 8, 8), (1, 32, 32)],
        };
        for grid in grids {
            let tables = VisionTables::build(&[grid], vlm.cfg().vision).expect("tables");
            let px: Vec<f32> = (0..tables.rows * vlm.cfg().vision.patch_flat())
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let tb = vlm.tower_inputs(&[grid], &px, Dtype::F16).expect("inputs");
            // 预热（lazy 初始化/cuBLAS 句柄等不进统计）
            let m = vlm.tower_forward(&tb);
            let _ = crate::testkit::harvest_f16(&mut gpu, &m).await;
            let epoch = owl_shared::metrics::with_metrics_store(|s| s.mark_epoch())
                .expect("metrics 未 init");
            let reps = 2usize;
            // 两档 eval：plain（无块池）vs scoped+BlockPool（生产路径）。
            let n_out = vlm.cfg().vision.out_hidden * tables.rows / 4;
            let mut walls = [0f64; 2];
            // plain 归约不回收中间块（测试诊断用）：大图（>4096 patch）会漏满显存，
            // 只跑生产同款的 scoped+BlockPool。
            let modes: Vec<(usize, bool)> = if tables.rows > 4096 {
                vec![(1, true)]
            } else {
                vec![(0, false), (1, true)]
            };
            for (mi, scoped) in modes {
                let env = crate::env::EnvProvider::default();
                let t0 = std::time::Instant::now();
                let mut t_decl = 0f64;
                let mut t_eval = 0f64;
                for _ in 0..reps {
                    let ta = std::time::Instant::now();
                    let m = vlm.tower_forward(&tb);
                    t_decl += ta.elapsed().as_secs_f64();
                    let tb2 = std::time::Instant::now();
                    let bytes = if scoped {
                        let (b, arena) =
                            crate::interpreters::eval_ops_scoped_env(&m, &mut gpu, env, None)
                                .await
                                .expect("scoped eval");
                        gpu.free(&arena).await.expect("free arena");
                        b
                    } else {
                        crate::interpreters::eval_ops(m.step(), &mut gpu)
                            .await
                            .expect("eval")
                    };
                    t_eval += tb2.elapsed().as_secs_f64();
                    let mut buf = vec![0u8; n_out * 2];
                    gpu.dtoh(&bytes, &mut buf).await.expect("dtoh");
                }
                walls[mi] = t0.elapsed().as_secs_f64() / reps as f64;
                eprintln!(
                    "[vis-perf] {} decl={:.2}ms eval={:.2}ms ⇒ {:.1}ms/iter",
                    if scoped { "scoped+" } else { "plain " },
                    t_decl * 1e3 / reps as f64,
                    t_eval * 1e3 / reps as f64,
                    walls[mi] * 1e3
                );
            }
            let wall = walls[1];
            let rows = tables.rows;
            if !prof {
                eprintln!(
                    "[vis-perf] grid={grid:?} patches={rows} merged={} ⇒ 墙钟 {:.1}ms/iter（无剖析）",
                    rows / 4,
                    wall * 1e3
                );
                continue;
            }
            let reports = owl_shared::metrics::with_metrics_store(|s| {
                s.collect_since_epoch(
                    MetricsFilter::new()
                        .tag_prefix("gpu.")
                        .since(epoch)
                        .sort(MetricsSort::TotalDesc)
                        .min_count(1),
                )
            })
            .unwrap_or_default();
            let total: f64 = reports.iter().map(|r| r.total.as_secs_f64()).sum();
            eprintln!(
                "[vis-perf] grid={grid:?} patches={rows} merged={} ⇒ 墙钟 {:.1}ms/iter · Σ核时 {:.1}ms · {} 个核 tag",
                rows / 4,
                wall * 1e3,
                total * 1e3,
                reports.len()
            );
            for r in reports.iter().take(16) {
                eprintln!(
                    "    {:<42} n={:<3} tot={:>7.2}ms avg={:>6.1}µs ({:.1}%)",
                    r.tag,
                    r.count,
                    r.total.as_secs_f64() * 1e3,
                    r.avg.as_secs_f64() * 1e6,
                    100.0 * r.total.as_secs_f64() / total.max(1e-9),
                );
            }
        }
        gpu.close().await.expect("关机");
    }

    /// **bias-epilogue GEMM 数值门**（2026-12-07）：`matmul_nt_bias` 必须与
    /// `matmul_nt + bias_add` 逐元素同（f16 容差），覆盖视觉塔的两种形状
    /// （`[T,1152]×[1152,3456]`、`[T,4304]×[4304,1152]`）。
    #[tokio::test]
    async fn matmul_nt_bias_matches_bias_add_gpu() {
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let mut gpu = crate::testkit::gpu_client().await;
        let f16b = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect()
        };
        // **逐发成本 A/B**（同形状、同流；各自 N 发后 sync 一次）
        {
            let (t, k, n) = (3520usize, 1152usize, 3456usize);
            let x = TensorOps::from_host(Dtype::F16, vec![t, k], &f16b(&vec![0.01; t * k]));
            let w = TensorOps::from_host(Dtype::F16, vec![n, k], &f16b(&vec![0.001; n * k]));
            let b = TensorOps::from_host(Dtype::F16, vec![n], &f16b(&vec![0.1; n]));
            let fused = x.matmul_nt_bias(&w, &b);
            let split = x.matmul_nt(&w).bias_add(&b);
            let reps = 20usize;
            for (name, node) in [("fused", &fused), ("split", &split)] {
                // warmup（首个 Lt 调用含启发式）
                let _ = crate::interpreters::eval_ops(node.step(), &mut gpu)
                    .await
                    .expect("warm");
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let _ = crate::interpreters::eval_ops(node.step(), &mut gpu)
                        .await
                        .expect("eval");
                }
                gpu.sync().await.expect("sync");
                eprintln!(
                    "[vis-gemm-bias] {name}: x{t}x{k}x{n} · {:.1}µs/发（含 host 发射）",
                    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                );
            }
        }
        let cases: [(usize, usize, usize); 3] =
            [(24, 1152, 3456), (64, 1152, 1152), (352, 4608, 2048)];
        for (t, k, n) in cases {
            let x: Vec<f32> = (0..t * k)
                .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                .collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32) * 0.007).cos() * 0.05)
                .collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect();
            let xt = TensorOps::from_host(Dtype::F16, vec![t, k], &f16b(&x));
            let wt = TensorOps::from_host(Dtype::F16, vec![n, k], &f16b(&w));
            let bt = TensorOps::from_host(Dtype::F16, vec![n], &f16b(&b));
            let fused = xt.matmul_nt_bias(&wt, &bt);
            let split = xt.matmul_nt(&wt).bias_add(&bt);
            let a = crate::testkit::harvest_f16(&mut gpu, &fused).await;
            let c = crate::testkit::harvest_f16(&mut gpu, &split).await;
            assert_eq!(a.len(), c.len());
            let (max_d, max_ref) = a.iter().zip(&c).fold((0f32, 0f32), |(m, r), (x, y)| {
                ((*x - *y).abs().max(m), y.abs().max(r))
            });
            eprintln!(
                "[vis-gemm-bias] t={t} k={k} n={n} max|Δ|={max_d:.3e} max|ref|={max_ref:.3e}"
            );
            // cuBLAS 与 cuBLASLt 的累加序可不同 ⇒ 相对判据（f16 输入/输出）
            assert!(
                max_d <= 2e-2 * max_ref.max(1.0),
                "matmul_nt_bias ≠ bias_add: max|Δ|={max_d:.3e} / ref={max_ref:.3e}"
            );
        }
        gpu.close().await.expect("关机");
    }

    /// **融合门**（2026-12-07）：`matmul_nt_bias_gelu` vs `bias_add + gelu_erf`、
    /// `add_layernorm` vs `add + layernorm`，逐元素对拍（f16 容差）。
    #[tokio::test]
    async fn vision_fusions_match_two_step_gpu() {
        if !crate::testkit::gpu_enabled() {
            crate::testkit::skip_note();
            return;
        }
        let mut gpu = crate::testkit::gpu_client().await;
        let f16b = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect()
        };
        let maxdiff = |a: &[f32], b: &[f32]| -> (f32, f32) {
            a.iter().zip(b).fold((0f32, 0f32), |(m, r), (x, y)| {
                ((*x - *y).abs().max(m), y.abs().max(r))
            })
        };
        // ① GELU epilogue：erf 版（与 cuBLASLt 同式）vs 两步
        {
            let (t, k, n) = (352usize, 1152usize, 4304usize);
            let x = TensorOps::from_host(
                Dtype::F16,
                vec![t, k],
                &f16b(
                    &(0..t * k)
                        .map(|i| ((i as f32) * 0.011).sin() * 0.8)
                        .collect::<Vec<_>>(),
                ),
            );
            let w = TensorOps::from_host(
                Dtype::F16,
                vec![n, k],
                &f16b(
                    &(0..n * k)
                        .map(|i| ((i as f32) * 0.003).cos() * 0.03)
                        .collect::<Vec<_>>(),
                ),
            );
            let b = TensorOps::from_host(
                Dtype::F16,
                vec![n],
                &f16b(
                    &(0..n)
                        .map(|i| ((i as f32) * 0.07).sin() * 0.2)
                        .collect::<Vec<_>>(),
                ),
            );
            let fused = x.matmul_nt_bias_gelu(&w, &b);
            let split = x.matmul_nt(&w).bias_add(&b).gelu_erf();
            let a = crate::testkit::harvest_f16(&mut gpu, &fused).await;
            let c = crate::testkit::harvest_f16(&mut gpu, &split).await;
            let (d, r) = maxdiff(&a, &c);
            eprintln!("[vis-fuse] gelu_epilogue max|Δ|={d:.3e} ref={r:.3e}");
            assert!(
                d <= 2e-2 * r.max(1.0),
                "gelu epilogue 超容差: {d:.3e}/{r:.3e}"
            );
        }
        // ② add+LN 融合：两个输出分别对拍
        {
            let (t, n) = (352usize, 1152usize);
            let x = TensorOps::from_host(
                Dtype::F16,
                vec![t, n],
                &f16b(
                    &(0..t * n)
                        .map(|i| ((i as f32) * 0.009).sin() * 0.6)
                        .collect::<Vec<_>>(),
                ),
            );
            let a = TensorOps::from_host(
                Dtype::F16,
                vec![t, n],
                &f16b(
                    &(0..t * n)
                        .map(|i| ((i as f32) * 0.013).cos() * 0.4)
                        .collect::<Vec<_>>(),
                ),
            );
            let w = TensorOps::from_host(
                Dtype::F16,
                vec![n],
                &f16b(
                    &(0..n)
                        .map(|i| 0.9 + ((i as f32) * 0.05).sin() * 0.1)
                        .collect::<Vec<_>>(),
                ),
            );
            let b = TensorOps::from_host(
                Dtype::F16,
                vec![n],
                &f16b(
                    &(0..n)
                        .map(|i| ((i as f32) * 0.03).sin() * 0.05)
                        .collect::<Vec<_>>(),
                ),
            );
            let (ln, sum) = add_layernorm_fused(&x, &a, &w, &b, 1e-6, t, n);
            let s2 = x.add(&a);
            let ln2 = s2.layernorm(&w, &b, 1e-6);
            // ⚠️ 侧输出块必须与**写者同一棵树**求值（`sum` 是 Uninit 节点，
            // 单独 harvest 会重新分配一块未初始化块）⇒ 多根共享 memo。
            let blocks = crate::interpreters::eval_ops_multi(&[&ln, &sum], &mut gpu, None)
                .await
                .expect("eval multi");
            let (got_ln, got_sum) = (blocks[0].clone(), blocks[1].clone());
            let got_ln = crate::testkit::harvest_f16(
                &mut gpu,
                &TensorOps::of_block(got_ln.id, Dtype::F16, vec![t, n]),
            )
            .await;
            let got_sum = crate::testkit::harvest_f16(
                &mut gpu,
                &TensorOps::of_block(got_sum.id, Dtype::F16, vec![t, n]),
            )
            .await;
            let want_ln = crate::testkit::harvest_f16(&mut gpu, &ln2).await;
            let want_sum = crate::testkit::harvest_f16(&mut gpu, &s2).await;
            let (d1, r1) = maxdiff(&got_sum, &want_sum);
            let (d2, r2) = maxdiff(&got_ln, &want_ln);
            eprintln!(
                "[vis-fuse] add_ln sum max|Δ|={d1:.3e} ln max|Δ|={d2:.3e} ref={r1:.3e}/{r2:.3e}"
            );
            assert!(d1 <= 2e-2 * r1.max(1.0), "add+LN 的 sum 超容差: {d1:.3e}");
            assert!(d2 <= 2e-2 * r2.max(1.0), "add+LN 的 ln 超容差: {d2:.3e}");
        }
        // ③ qkv split + rope 单核（3×narrow + 2×rope 融合）：F16 逐位对拍
        //    （含 partial straight-through 分支 head_dim=80/half=32）。
        for (head_dim, half) in [(72usize, 36usize), (80, 32), (64, 16)] {
            let (rows, heads) = (67usize, 3usize);
            let hw = heads * head_dim;
            let qkv_v: Vec<f32> = (0..rows * 3 * hw)
                .map(|i| ((i as f32) * 0.017).sin() * 0.7)
                .collect();
            let cos_v: Vec<f32> = (0..rows * half)
                .map(|i| ((i as f32) * 0.021).cos())
                .collect();
            let sin_v: Vec<f32> = (0..rows * half)
                .map(|i| ((i as f32) * 0.023).sin())
                .collect();
            let pos_v: Vec<f32> = (0..rows).map(|i| i as f32).collect();
            let qkv = TensorOps::from_host(
                Dtype::F16,
                vec![rows, 3 * hw],
                &f16b(&qkv_v),
            );
            let cos = TensorOps::from_host(Dtype::F16, vec![rows, half], &f16b(&cos_v));
            let sin = TensorOps::from_host(Dtype::F16, vec![rows, half], &f16b(&sin_v));
            let pos = TensorOps::from_host(
                Dtype::F32,
                vec![rows, 1],
                &pos_v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            );
            let (qf, kf, vf) =
                qkv_split_rope_fused(&qkv, &cos, &sin, &pos, rows, heads, head_dim, half);
            let blocks = crate::interpreters::eval_ops_multi(&[&qf, &kf, &vf], &mut gpu, None)
                .await
                .expect("eval fused qkv+rope");
            let shape = vec![rows, heads, head_dim];
            let mut got = Vec::new();
            for b in &blocks {
                got.push(
                    crate::testkit::harvest_f16(
                        &mut gpu,
                        &TensorOps::of_block(b.id, Dtype::F16, shape.clone()),
                    )
                    .await,
                );
            }
            let rope_ref = |start: usize| {
                let z = narrow_strided(&qkv, rows, 3 * hw, start * hw, hw, vec![rows, hw]);
                TensorOps::call(SemanticKernel::Rope)
                    .aux(&[rows])
                    .arg(&z)
                    .arg(&cos)
                    .arg(&sin)
                    .arg(&pos)
                    .arg_usize(heads)
                    .arg_usize(head_dim)
                    .arg_usize(half)
                    .with_shape(Dtype::F16, vec![rows, hw])
                    .reshape(shape.clone())
            };
            let qr = rope_ref(0);
            let kr = rope_ref(1);
            let vr = narrow_strided(&qkv, rows, 3 * hw, 2 * hw, hw, vec![rows, hw])
                .reshape(shape.clone());
            let want = [
                crate::testkit::harvest_f16(&mut gpu, &qr).await,
                crate::testkit::harvest_f16(&mut gpu, &kr).await,
                crate::testkit::harvest_f16(&mut gpu, &vr).await,
            ];
            for (name, (g, w)) in ["q", "k", "v"].into_iter().zip(got.iter().zip(want.iter())) {
                let diff = g
                    .iter()
                    .zip(w)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    diff, 0,
                    "qkv_split_rope {name} hd={head_dim} half={half} 与两段路径不逐位一致"
                );
            }
        }
        gpu.close().await.expect("关机");
    }
}
