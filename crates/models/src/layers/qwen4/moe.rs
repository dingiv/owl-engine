//! Qwen4 Sparse MoE（2026-12-04 接线）：
//!
//! ```text
//! router (F32 权重) → route → offsets → dispatch → gather
//!   → grouped FP8 expert GEMM/GEMV（gate/up）
//!   → silu(gate)·up → grouped down → combine（F16）
//!   → + sigmoid(shared_gate·x)·shared_expert
//! ```
//!
//! 关键纪律：
//! - **F32 router**（BF16 源装 F32 槽；F16 会翻转 top-k）；
//! - expert bank 是**连续 packed F8**（loader 用 `Qwen4BankSource` 拼）；
//! - grouped 核只有 **F16** 执行域，BF16 模型在入口/出口各一次 cast；
//! - 缺 weight / 越界 / 几何不支持 = 毒化或结构化错误，**不静默走 Dense**。

/// **CPU expert pool**（P0；一 worker 一 expert，学 SGLang KT 的 submit/sync）
pub mod cpu_bridge;
pub mod cpu_pool;
pub mod cpu_row_pool;
pub mod expert_gemm;
pub mod paged;
/// **冷专家的 CPU 计算档**（对标 Strata 的 CPU share；见模块头注）
pub mod paged_cpu;

use crate::contract::Dtype;
use crate::layers::mlp::Mlp;
use crate::module::{ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, Weight};
use crate::ops::SemanticKernel;
use crate::plan::rules::WeightRule;
use crate::TensorOps;

/// MoE 的形状事实（全部来自 Qwen4 config；不做默认猜测）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeSpec {
    pub hidden: usize,
    /// **全局**专家数（router 的行数 / top-k 的候选域）。
    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate: usize,
    pub shared_intermediate: usize,
    pub norm_topk_prob: bool,
    /// **专家窗口（EP；2026-12-17）**：本 rank 的 bank 只驻留
    /// `[expert_base, expert_base + local_experts)`。默认 `(0, num_experts)`
    /// = 全量（与旧行为逐字相同）。
    ///
    /// 路由仍在**全局**域做（norm_topk 必须对全局 top-k 归一）；落 bank 之前
    /// 经 [`localize`] 换成**本地** id。见 `Qwen4Cfg::sharded`.
    pub expert_base: usize,
    pub local_experts: usize,
}

impl MoeSpec {
    pub fn new(
        hidden: usize,
        num_experts: usize,
        top_k: usize,
        intermediate: usize,
        shared_intermediate: usize,
        norm_topk_prob: bool,
    ) -> Result<Self, String> {
        if hidden == 0 {
            return Err("MoeSpec: hidden 必须 > 0".into());
        }
        if num_experts == 0 {
            return Err("MoeSpec: num_experts 必须 > 0".into());
        }
        if top_k == 0 || top_k > num_experts {
            return Err(format!("MoeSpec: top_k {top_k} 必须在 [1, {num_experts}]"));
        }
        if intermediate == 0 || shared_intermediate == 0 {
            return Err("MoeSpec: intermediate/shared_intermediate 必须 > 0".into());
        }
        Ok(Self {
            hidden,
            num_experts,
            top_k,
            intermediate,
            shared_intermediate,
            norm_topk_prob,
            expert_base: 0,
            local_experts: num_experts,
        })
    }

    /// **专家窗口（EP）**：bank 只驻留 `[base, base+count)` 个专家。
    ///
    /// 路由域仍是 `num_experts`（全局）；`count == num_experts` 且 `base == 0`
    /// 时与未设窗口逐字等价（调用方不必分支）。
    pub fn with_expert_window(mut self, base: usize, count: usize) -> Result<Self, String> {
        if count == 0 {
            return Err("MoeSpec: 专家窗口 count 必须 > 0".into());
        }
        if base
            .checked_add(count)
            .is_none_or(|end| end > self.num_experts)
        {
            return Err(format!(
                "MoeSpec: 专家窗口 [{base}, {}+{count}) 越界（全局 E={}）",
                base, self.num_experts
            ));
        }
        if count < self.top_k {
            return Err(format!(
                "MoeSpec: 本地窗口 {count} 个专家 < top_k {}（EP 下每 rank 的 bank 至少要装得下一条 top-k 路由）",
                self.top_k
            ));
        }
        self.expert_base = base;
        self.local_experts = count;
        Ok(self)
    }

    /// 本 rank 驻留的专家数（= bank 的 E / off 的 bin 数）。
    pub fn local_experts(&self) -> usize {
        self.local_experts
    }

    /// 是否有专家窗口（EP 档）。
    pub fn windowed(&self) -> bool {
        self.expert_base != 0 || self.local_experts != self.num_experts
    }

    /// 当前 grouped FP8 核的几何前提（128×128 块缩放；单 expert 的行/列
    /// 都必须是 128 的整倍）。真实 Qwen4 满足；tiny 形状只用于容器测试。
    pub fn supports_fp8_bank(&self) -> bool {
        const B: usize = crate::layers::qwen4::moe::expert_gemm::F8_SCALE_BLOCK;
        self.hidden.is_multiple_of(B) && self.intermediate.is_multiple_of(B)
    }
}

/// packed expert 权重（**bank 视角**）：
///
/// ```text
/// gate/up: [E·I, H] F8E4M3 + [E·I/128, H/128] F32
/// down:    [E·H, I] F8E4M3 + [E·H/128, I/128] F32
/// ```
///
/// checkpoint 是每 expert 一个张量；bank 的拼装由 Qwen4 loader 负责
/// （虚拟键见 `layout`）。前向只认连续 bank，因此设备侧不需要指针表。
pub struct ExpertBank {
    gate: Weight,
    gate_scale: Weight,
    up: Weight,
    up_scale: Weight,
    down: Weight,
    down_scale: Weight,
}

/// bank 的设备声明视图（测试/前向共用；零拷贝句柄）。
#[derive(Clone)]
pub struct ExpertBankTensors {
    pub gate: TensorOps,
    pub gate_scale: TensorOps,
    pub up: TensorOps,
    pub up_scale: TensorOps,
    pub down: TensorOps,
    pub down_scale: TensorOps,
}

impl ExpertBank {
    pub fn new(spec: MoeSpec) -> Self {
        let (e, h, i) = (spec.num_experts, spec.hidden, spec.intermediate);
        let b = crate::layers::qwen4::moe::expert_gemm::F8_SCALE_BLOCK;
        Self {
            gate: Weight::new_typed("mlp.experts.gate_proj", vec![e * i, h], Dtype::F8E4M3),
            gate_scale: Weight::new_typed(
                "mlp.experts.gate_proj.weight_scale_inv",
                vec![(e * i).div_ceil(b), h.div_ceil(b)],
                Dtype::F32,
            ),
            up: Weight::new_typed("mlp.experts.up_proj", vec![e * i, h], Dtype::F8E4M3),
            up_scale: Weight::new_typed(
                "mlp.experts.up_proj.weight_scale_inv",
                vec![(e * i).div_ceil(b), h.div_ceil(b)],
                Dtype::F32,
            ),
            down: Weight::new_typed("mlp.experts.down_proj", vec![e * h, i], Dtype::F8E4M3),
            down_scale: Weight::new_typed(
                "mlp.experts.down_proj.weight_scale_inv",
                vec![(e * h).div_ceil(b), i.div_ceil(b)],
                Dtype::F32,
            ),
        }
    }

    pub fn tensors(&self) -> ExpertBankTensors {
        ExpertBankTensors {
            gate: self.gate.decl(),
            gate_scale: self.gate_scale.decl(),
            up: self.up.decl(),
            up_scale: self.up_scale.decl(),
            down: self.down.decl(),
            down_scale: self.down_scale.decl(),
        }
    }

    pub fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        self.gate
            .layout(ctx)
            .chain(self.gate_scale.layout(ctx))
            .chain(self.up.layout(ctx))
            .chain(self.up_scale.layout(ctx))
            .chain(self.down.layout(ctx))
            .chain(self.down_scale.layout(ctx))
            // bank 已由 `Qwen4BankSource` 按 rank 交付本地窗口（expert 主序
            // 不能按行/列直切）⇒ 通用分片 pass 必须跳过这些虚拟键。
            .with_rule(WeightRule::Replicate)
    }
}

/// Qwen4 Sparse MoE：router（F32 语义）→ route → dispatch → gather →
/// grouped FP8 expert GEMM/GEMV → combine → shared expert。
///
/// 专家 bank 固定走 **F16 执行域**（当前 grouped 核只有 f16）；模型若是
/// BF16，入口/出口各一次 `bf16↔f16` 铸边界。router 权重固定 F32（避免
/// F16 翻转 top-k），shared expert 跟随模型 plan。
pub struct SparseMoe {
    spec: MoeSpec,
    router: Weight,
    bank: BankMode,
    /// Paged 档几何（`None` = 全驻留；与 `bank` 同步由构造器决定）。
    paged: Option<paged::PagedSpec>,
    shared: Mlp,
    shared_gate: Weight,
    /// 融合档（构造期定形；见 [`MoeFusion`]）
    fusion: MoeFusion,
}

/// expert 权重的两种形态：全驻留 bank / host store + K 槽（Paged）。
#[allow(clippy::large_enum_variant)]
enum BankMode {
    Full(ExpertBank),
    Paged,
}

impl SparseMoe {
    /// **选融合档**（链式；构造期一次定形）。默认 `MoeFusion::Off`。
    pub fn with_fusion(mut self, fusion: MoeFusion) -> Self {
        self.fusion = fusion;
        self
    }

    pub fn new<'a>(spec: MoeSpec, plan: impl Into<crate::module::PlanSource<'a>>) -> Self {
        Self::build(spec, plan, false, None)
    }

    /// **shared expert 合并档**（2026-12-08）：Gate/Up 拼一条 `[2I, H]` bank
    /// 单发 GEMM + `silu_and_mul`，省一次发射（40 层 × ~10 µs/步）。
    /// 只在 Uniform W4A16/AWQ 计划下真合并（其余计划 `Mlp` 自行回落拆键）。
    pub fn new_merged<'a>(spec: MoeSpec, plan: impl Into<crate::module::PlanSource<'a>>) -> Self {
        Self::build(spec, plan, true, None)
    }

    /// **Paged 档**：不声明/不装载 E-bank（显存只留 K 槽），前向从
    /// `ctx.paged` 取 host store + 槽表 + 驻留状态。
    pub fn new_paged<'a>(
        spec: MoeSpec,
        plan: impl Into<crate::module::PlanSource<'a>>,
        paged: paged::PagedSpec,
    ) -> Self {
        Self::build(spec, plan, false, Some(paged))
    }

    /// Paged + shared expert 合并档（生产 Qwen4 单卡档走这条）
    pub fn new_paged_merged<'a>(
        spec: MoeSpec,
        plan: impl Into<crate::module::PlanSource<'a>>,
        paged: paged::PagedSpec,
    ) -> Self {
        Self::build(spec, plan, true, Some(paged))
    }

    fn build<'a>(
        spec: MoeSpec,
        plan: impl Into<crate::module::PlanSource<'a>>,
        merge_shared: bool,
        paged: Option<paged::PagedSpec>,
    ) -> Self {
        let h = spec.hidden;
        // **shared expert 的 TP 标记 = 复制**（2026-12-17）：这里是**唯一**的
        // 规则声明点 —— `Linear::layout` 由 `tp_role` 反推装载规则（同一个
        // `Linear` 字段同时喂解释器的 AR 判定），所以装载面/运行面不会再分家。
        // 漏掉本调用 = 解释器 AR 一个**已复制**的张量 = 两 rank 各加一遍
        // （Qwen4 TP2 实案：shared 贡献翻倍 ⇒ 输出整体失真）。
        // **shared expert 用 W4A16AWQ，不跟 dense block-FP8**（2026-12-19 性能修复）：
        // shared gate|up/down 是小矩阵（512/2048），W4A16 走 `g32_add_shared` 融合
        // 核（gate_up->silu->add_shared 2 发）；FP8 走 3 个通用 f8w 节点且带宽极低。
        let plan_src: crate::module::PlanSource<'a> = plan.into();
        let shared_src = match plan_src.uniform_plan() {
            Some(crate::module::QuantPlan::Fp8Block) => {
                crate::module::PlanSource::from(crate::module::QuantPlan::W4A16Awq)
                    .with_facts(plan_src.facts())
            }
            _ => plan_src,
        };
        let shared = if merge_shared {
            Mlp::new_merged(h, spec.shared_intermediate, shared_src).with_replicated_tp()
        } else {
            Mlp::new(h, spec.shared_intermediate, shared_src).with_replicated_tp()
        };
        Self {
            spec,
            // F32 router：权重来自 BF16 源，但装载/累加保持 F32。
            router: Weight::new_typed("mlp.gate", vec![spec.num_experts, h], Dtype::F32),
            bank: match paged {
                Some(_) => BankMode::Paged,
                None => BankMode::Full(ExpertBank::new(spec)),
            },
            paged,
            shared,
            // shared gate 也是 F32（单个 logit，不能先降到 f16 再 sigmoid）。
            shared_gate: Weight::new_typed("mlp.shared_expert_gate", vec![1, h], Dtype::F32),
            // 默认老路；Qwen4 装配处用 `.with_fusion(MoeFusion::Fused)` 打开快速路
            fusion: MoeFusion::Off,
        }
    }

    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        self.paged.clone()
    }

    pub fn spec(&self) -> MoeSpec {
        self.spec
    }

    /// 代码路径已接线；几何是否可跑由 [`Self::bank_supported`] 给出。
    pub const fn wired(&self) -> bool {
        true
    }

    pub fn bank_supported(&self) -> bool {
        self.spec.supports_fp8_bank()
    }

    pub fn bank(&self) -> Option<ExpertBankTensors> {
        match &self.bank {
            BankMode::Full(b) => Some(b.tensors()),
            BankMode::Paged => None,
        }
    }
}

pub(crate) fn cast_f16_f32(x: &TensorOps) -> TensorOps {
    let n: usize = x.shape().iter().product();
    TensorOps::call(SemanticKernel::CastF16F32)
        .arg(x)
        .arg_i32(n as i32)
        .with_shape(Dtype::F32, x.shape().to_vec())
}

fn cast_f32_f16(x: &TensorOps) -> TensorOps {
    let n: usize = x.shape().iter().product();
    TensorOps::call(SemanticKernel::CastF32F16)
        .arg(x)
        .arg_i32(n as i32)
        .with_shape(Dtype::F16, x.shape().to_vec())
}

pub(super) fn silu_mul(gate: &TensorOps, up: &TensorOps) -> TensorOps {
    let n: usize = gate.shape().iter().product();
    TensorOps::call(SemanticKernel::SiluAndMul)
        .aux(&[n])
        .arg(gate)
        .arg(up)
        .arg_usize(n)
        .with_shape(gate.dtype, gate.shape().to_vec())
}

/// 路由 + expert 的纯张量核心（shared expert 在外层叠加）。
///
/// `router` 必须是 `[E,H] F32`；`bank` 是连续 packed bank；`xs` 只接
/// F16/BF16（F16 是当前 grouped 核的执行域）。
#[allow(clippy::too_many_arguments)]
pub fn routed_forward(
    spec: MoeSpec,
    xs: &TensorOps,
    router: &TensorOps,
    bank: &ExpertBankTensors,
) -> TensorOps {
    let bad = |detail: String| {
        TensorOps::poisoned(
            Dtype::F16,
            vec![xs.shape().first().copied().unwrap_or(0), spec.hidden],
            detail,
        )
    };
    if !spec.supports_fp8_bank() {
        return bad(format!(
            "SparseMoe: FP8 bank 要求 hidden/intermediate 都是 128 的整倍，得 hidden={}, inter={}",
            spec.hidden, spec.intermediate
        ));
    }
    let xsh = xs.shape();
    if xsh.is_empty() || xsh[xsh.len() - 1] != spec.hidden {
        return bad(format!(
            "SparseMoe: xs {xsh:?} 末维必须是 hidden={}",
            spec.hidden
        ));
    }
    let t: usize = xsh[..xsh.len() - 1].iter().product();
    if t == 0 {
        return bad("SparseMoe: tokens 必须 >= 1".into());
    }
    let x2 = xs.reshape(vec![t, spec.hidden]);
    let x16 = if x2.dtype == Dtype::BF16 {
        crate::layers::cast_16(&x2, Dtype::F16)
    } else if x2.dtype == Dtype::F16 {
        x2.clone()
    } else {
        return bad(format!("SparseMoe: 激活只接 F16/BF16，得到 {:?}", x2.dtype));
    };
    let x32 = cast_f16_f32(&x16);
    routed_forward_pre(spec, &x16, &x32, router, bank)
}

/// 预化输入版（2026-12-09）：`x16/x32` 由调用方一次算好 —— router 与
/// shared gate 共用同一份 f32 激活（旧版每层化两遍，80 发/步）。
pub fn routed_forward_pre(
    spec: MoeSpec,
    x16: &TensorOps,
    x32: &TensorOps,
    router: &TensorOps,
    bank: &ExpertBankTensors,
) -> TensorOps {
    let t: usize = x16.shape().first().copied().unwrap_or(0);
    if t == 0 {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![t, spec.hidden],
            "SparseMoe: tokens 必须 >= 1",
        );
    }
    // router：F32 权重 + F32 激活（x32 由调用方复用）。
    let logits = router_logits(x32, router);
    routed_forward_pre_logits(spec, x16, &logits, spec.num_experts, bank)
}

/// **预计算 logits 版**（2026-12-10，router + shared-gate 合流）：`logits` 是
/// `[T, lstride]` F32，前 `E` 列是 router logits（合流档末列是 sg logit）。
pub fn routed_forward_pre_logits(
    spec: MoeSpec,
    x16: &TensorOps,
    logits: &TensorOps,
    lstride: usize,
    bank: &ExpertBankTensors,
) -> TensorOps {
    let t: usize = x16.shape().first().copied().unwrap_or(0);
    let bad = |detail: String| TensorOps::poisoned(Dtype::F16, vec![t, spec.hidden], detail);
    if !spec.supports_fp8_bank() {
        return bad(format!(
            "SparseMoe: FP8 bank 要求 hidden/intermediate 都是 128 的整倍，得 hidden={}, inter={}",
            spec.hidden, spec.intermediate
        ));
    }
    if t == 0 {
        return bad("SparseMoe: tokens 必须 >= 1".into());
    }
    let k = spec.top_k;
    let e = spec.num_experts;
    let slots = t * k;

    // router 输出是**平面**布局 [2, T*K]：前段权重、后段 expert 下标。
    // （行内交错 [T,2K] 需要额外一趟 compact 核才能喂 offsets/dispatch，
    // 平面布局直接切片 —— 见 `route()` 的文档。）
    let routed = route_strided(logits, t, e, lstride, k, spec.norm_topk_prob);
    let weights = routed.slice_view(0, vec![slots]);
    let ids = routed.slice_view(slots, vec![slots]);
    let off = offsets(&ids, e, slots);
    // 非 paged 链不用 `inv`（散射只服务 paged 的 down-GEMM 收尾），但 dispatch
    // 顺手写它：给一块真块，省一个分支/一种入口。
    let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
    let disp = dispatch(&ids, &weights, &off, &inv, e, slots, k);

    // dispatch 序 gather：Embed 就是按 id 查表（x 当表，ids = token 下标）。
    let token_ids = disp.slice_view(0, vec![slots]);
    let xe = TensorOps::call(SemanticKernel::Embed)
        .aux(&[slots])
        .arg(x16)
        .arg(&token_ids)
        .arg_usize(spec.hidden)
        .with_shape(Dtype::F16, vec![slots, spec.hidden]);

    let decode = t == 1;
    let gemm = |x: &TensorOps, w: &TensorOps, s: &TensorOps, rows: usize, cols: usize| {
        if decode {
            crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv(
                x, &off, w, s, slots, rows, cols, e,
            )
        } else {
            crate::layers::qwen4::moe::expert_gemm::moe_expert_gemm(
                x, &off, w, s, slots, rows, cols, e,
            )
        }
    };
    let gate = gemm(
        &xe,
        &bank.gate,
        &bank.gate_scale,
        spec.intermediate,
        spec.hidden,
    );
    let up = gemm(
        &xe,
        &bank.up,
        &bank.up_scale,
        spec.intermediate,
        spec.hidden,
    );
    let act = silu_mul(&gate, &up);
    // **混合臂**（2026-12-12）：t≤8 时 **只把 down 换成零补零的 GEMV**。
    // 判据：decode 窗 CUPTI（无 prefill 污染）显示 verify 的 down 落在
    // `moe_expert_gemm_w4a16_v2`（BM=64 tile，5 真行 + 59 补零行，40 发/步 ≈1.0 ms），
    // 而 GEMV 族同几何是 539 GB/s（38.9 µs/层）。gate|up 保持原路（它们走
    // Fused 档的 `gu_silu` 融合核，不能被这条替掉 —— 上一版把三路一起放宽
    // 到 t≤8 就是丢了这个融合核才回归 5%）。
    let down_narrow = t <= 8 && t > 1;
    let ye = if down_narrow {
        crate::layers::qwen4::moe::expert_gemm::moe_expert_gemv(
            &act,
            &off,
            &bank.down,
            &bank.down_scale,
            slots,
            spec.hidden,
            spec.intermediate,
            e,
        )
    } else {
        gemm(
            &act,
            &bank.down,
            &bank.down_scale,
            spec.hidden,
            spec.intermediate,
        )
    };

    // down 的 in 维（intermediate）被 TP 切分 ⇒ 每 rank 只算部分和。
    //
    // **AR 点在 combine 之后**（2026-12-07 TP2 prefill 结构修复）：
    // combine = `Σ_e w_e·y_e` 对 rank 线性 ⇒ `Σ_r Σ_e w_e y_e^r` 与
    // `Σ_e w_e Σ_r y_e^r` 同值。标在 `ye`（[entries=T·K, hidden]）上会让
    // 每次 AR 搬 **T·K·H·2B**（T=1024 ⇒ 33.5 MB，正好顶死 32 MiB 单槽 ⇒
    // chunk ≤ 1024），标在 combine 之后只搬 `T·H·2B`（4 MB）= **少 8 倍**。
    // shared 专家的加法在 `add_shared`（AR 之下游）⇒ 复制的 shared 不会被
    // 重复求和。
    combine(&ye, &disp, t, k, spec.hidden).with_tp_role(WeightRule::UniformRow)
}

/// `routed + sigmoid(shared_gate·x) · shared`：两件 shared 结果都必须
/// 先铸到 F16（expert 路径的 dtype）。`sg_logits` 是**原始 logit**，
/// `GateMul` 内部才做 sigmoid；调用方不要先 sigmoid（双重 sigmoid）。
fn add_shared(
    routed: &TensorOps,
    shared: &TensorOps,
    sg_logits: &TensorOps,
    sg_stride: usize,
    sg_col: usize,
    tokens: usize,
    hidden: usize,
) -> TensorOps {
    let shared16 = crate::layers::cast_16(shared, Dtype::F16);
    // **四节点链合一**（2026-12-09）：cast_f32_f16 + head_gate_expand +
    // sigmoid_gate_mul + add ⇒ 一发 `owl_add_shared_gated_f16`；核内逐步
    // 复现 f16 舍入（门 = add_shared_gated_matches_chain）。非 F16 回落旧链。
    //
    // 2026-12-10：sg 可以是连续 `[T]`（旧链）或 `[T,E+1]` 的末列（router
    // 合流档）⇒ 融合核按 (sg_stride, sg_col) 寻址；旧链回落时先窄切到连续。
    let sgs = sg_logits.shape();
    if sgs.len() != 2 || sgs[0] != tokens || sgs[1] != sg_stride || sg_col >= sg_stride {
        return TensorOps::poisoned(
            Dtype::F16,
            vec![tokens, hidden],
            format!(
                "add_shared: sgate {sgs:?} 与 (stride={sg_stride}, col={sg_col}) 不匹配\
                 （需 [{tokens}, {sg_stride}]、col < stride）"
            ),
        );
    }
    if shared16.dtype == Dtype::F16 && sg_logits.dtype == Dtype::F32 {
        return TensorOps::call(SemanticKernel::AddSharedGated)
            .arg(routed)
            .arg(&shared16)
            .arg(sg_logits)
            .arg_i32(sg_stride as i32)
            .arg_i32(sg_col as i32)
            .arg_usize(tokens)
            .arg_usize(hidden)
            .with_shape(Dtype::F16, vec![tokens, hidden]);
    }
    let sg_col_t = if sg_stride == 1 && sg_col == 0 {
        sg_logits.reshape(vec![tokens])
    } else {
        crate::layers::narrow_strided(sg_logits, tokens, sg_stride, sg_col, 1, vec![tokens])
    };
    let sg16 = cast_f32_f16(&sg_col_t).reshape(vec![tokens]);
    let gate = TensorOps::call(SemanticKernel::HeadGateExpand)
        .arg(&sg16)
        .arg_usize(tokens * hidden)
        .arg_usize(hidden)
        .with_shape(Dtype::F16, vec![tokens, hidden]);
    let gated_shared = TensorOps::call(SemanticKernel::GateMul)
        .arg(&gate)
        .arg(&shared16)
        .arg_usize(tokens * hidden)
        .with_shape(Dtype::F16, vec![tokens, hidden]);
    routed.add(&gated_shared)
}

/// **MoE 快速路选择（构造期定形，运行期零分支翻档）**
///
/// 2026-12-10 用户裁决：**老路必须原样保留**，快速路只给 Qwen4-35B-A3B
/// （`format=qwen4`）的装配处开。任何新融合都只能加在 `Fused` 分支里，
/// 不得改动 `Off` 分支的节点图 —— 这样 Qwen3.8-27B / 其它 MoE 模型的行为
/// 与提交前逐字一致（可随时用 `with_fusion(MoeFusion::Off)` 回退）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MoeFusion {
    /// 老路（默认）：route→offsets→dispatch→gsrc×2→down→combine→add_shared
    #[default]
    Off,
    /// Qwen4-35B-A3B 快速路：在这里逐步加融合节点（当前与 Off 同图，
    /// 差异只在后续刀：route 写 off / gate|up 合一 / combine+add_shared 合一）
    Fused,
}

impl Module for SparseMoe {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let xsh = xs.shape();
        if xsh.is_empty() || xsh[xsh.len() - 1] != self.spec.hidden {
            return TensorOps::poisoned(
                xs.dtype,
                xsh.to_vec(),
                format!(
                    "SparseMoe: xs {xsh:?} 末维必须是 hidden={}",
                    self.spec.hidden
                ),
            );
        }
        let t: usize = xsh[..xsh.len() - 1].iter().product();
        // MLP HC 融合核的 q8_1 侧输出（若在 ctx 缓存里命中，直接喂专家 GEMM）
        let pre_xq = (xs.dtype == Dtype::F16)
            .then(|| ctx.gguf_q8_get(xs, t, self.spec.hidden, 0))
            .flatten();
        let x2 = xs.reshape(vec![t, self.spec.hidden]);
        // **一次铸边界**（2026-12-09）：router 与 shared gate 共用 x16/x32。
        let x16 = crate::layers::cast_16(&x2, Dtype::F16);
        let x32 = cast_f16_f32(&x16);
        // **router + shared-gate 合流**（2026-12-10）：decode/verify（T ≤ 8）里
        // `router_logits` 与 `sg_logits` 是两发只差权重行的 `owl_matmul_nt_f32`
        // ⇒ 一发 `[T, E+1]`（末列 = sg logit）。前 E 列与旧 router 单发、末列
        // 与旧 sg 单发**逐字节相同**（核内同一份 m≤8 归约）。
        // prefill（T > 8）保旧两发（tiled 核 + 标量核，节点不是瓶颈）。
        let e = self.spec.num_experts;
        // **shared expert 第二 stream**（2026-12-11；Strata f_moe 同形）：
        // Fused + decode/verify（T ≤ 8）时，shared gate_up + plain down 在 AUX
        // 上与 router/routed MoE 并行。fork 锚在 `x16`（cast 之后、router 之前）
        // ⇒ shared 分支连 router 的 0.3 ms 也能盖住；`x16` 的“切回 COMPUTE”
        // 只做 host 侧路由切换（不建等待边），router/routed 仍可在 COMPUTE 上
        // 立刻开跑。真正的 GPU 边只有入口 fork 与出口 join。
        //
        // 图捕获纪律（2026-12-11 定谳）：每层都要重新 fork —— `capture_join`
        // 会把已收口的支流从 `involved` 摘掉；否则第二层 AUX 不依赖新输入。
        // 口径门：`graph_multistream_repeat_gate`（两段同形，o1=19）。
        // F8a（GDN conv3）与 verify 的 shared AUX 在 3090 图捕获下会撞
        // 「q/k inout 缓冲被 slab 提前复用」⇒ verify（t>1）只走 COMPUTE；
        // decode（t=1）没有 F8a，保留 shared AUX 重叠。
        //
        // **2026-12-23 重开（照搬 Strata shared-expert 第二流）**：
        // 1) 解释器 scoped 回收加跨流延迟：AUX fork→join 之间逻辑死亡的块不进
        //    slab/池（`EvalCtx::aux_active/deferred_release`），到 Join（origin
        //    等 AUX 尾）再归还；
        // 2) 家族核流归属修：`GpuRes as DeviceRes::stream()` 旧实现硬编码
        //    STREAM_COMPUTE，Marlin 等 family 核在 fork 后仍落 COMPUTE，与
        //    AUX 上的 native silu/down 失去同流 FIFO（实测 shared 输出垃圾）。
        //    现改走 `ctx.launch_stream()`（捕获=当前路由；图外无路由=COMPUTE）。
        // 范围保守：仅 Fused + Paged + cpu_bridge + t≤8（K64 verify/decode）。
        const SHARED_AUX_OVERLAP: bool = true;
        let paged_bridge_now = matches!(self.bank, BankMode::Paged)
            && ctx
                .paged
                .as_ref()
                .is_some_and(|l| l.cpu_bridge.is_some());
        let overlap = SHARED_AUX_OVERLAP
            && self.fusion == MoeFusion::Fused
            && t <= 8
            && paged_bridge_now;
        let mut shared_side: Option<(TensorOps, TensorOps)> = None;
        let x16 = if overlap {
            let aux = x2.route_after(&x16, paged::SID_COMPUTE_AUX);
            let h = self.shared.forward_gate_up(&aux, ctx);
            let sd = self.shared.forward_down(&h, ctx);
            if sd.is_poisoned() {
                return sd.reshape(xsh.to_vec());
            }
            shared_side = Some((sd.clone(), h));
            x16.route_after(&sd, paged::SID_COMPUTE)
        } else {
            x16
        };
        let fused = if t <= 8 {
            let lg = router_sg_logits_f16(&x16, &self.router.decl(), &self.shared_gate.decl());
            if lg.is_poisoned() {
                return lg.reshape(xsh.to_vec());
            }
            Some(lg)
        } else {
            None
        };
        // **K64 CPU-bridge 重叠（2026-12-23）**：AWQ paged + CPU bridge 档，
        // 每层 CPU miss consume (~100µs) 与 GPU hit 窗口(~60µs) 差 30~40µs；
        // 把 shared gate_up（生产 ~27µs/层）在 combine_cpu 等待前发射（hook
        // 在 paged 内 hit 之后产出 h，join_after(hit) 钉顺序），CPU 计算期间
        // GPU 不再干等；shared down+add 仍走原 Fused 链（逐位不变）。
        let has_bridge = paged_bridge_now;
        let hook_ok = self.fusion == MoeFusion::Fused && has_bridge && t <= 8 && !overlap;
        let shared_ref = &self.shared;
        let mut pre_hook = || shared_ref.forward_gate_up(&x2, ctx);
        let mut pre_shared_h: Option<TensorOps> = None;
        let routed = match (&self.bank, self.paged.as_ref()) {
            (BankMode::Full(b), _) => match &fused {
                Some(lg) => routed_forward_pre_logits(self.spec, &x16, lg, e + 1, &b.tensors()),
                None => {
                    routed_forward_pre(self.spec, &x16, &x32, &self.router.decl(), &b.tensors())
                }
            },
            (BankMode::Paged, Some(ps)) => match ctx.paged {
                Some(layer) => match &fused {
                    Some(lg) => {
                        let hook: Option<&mut dyn FnMut() -> TensorOps> =
                            if hook_ok { Some(&mut pre_hook) } else { None };
                        paged::routed_forward_paged_pre_logits(
                            self.spec,
                            &x16,
                            lg,
                            e + 1,
                            layer,
                            ps,
                            self.fusion == MoeFusion::Fused,
                            pre_xq.as_ref(),
                            hook,
                            &mut pre_shared_h,
                        )
                    }
                    None => paged::routed_forward_paged_pre(
                        self.spec,
                        &x16,
                        &x32,
                        &self.router.decl(),
                        layer,
                        ps,
                        self.fusion == MoeFusion::Fused,
                        pre_xq.as_ref(),
                    ),
                },
                None => TensorOps::poisoned(
                    Dtype::F16,
                    vec![t, self.spec.hidden],
                    "SparseMoe(paged): 缺 ctx.paged（引擎未注入 host store / K 槽 / 驻留状态）",
                ),
            },
            (BankMode::Paged, None) => TensorOps::poisoned(
                Dtype::F16,
                vec![t, self.spec.hidden],
                "SparseMoe(paged): 构造期缺 PagedSpec（内部不一致）",
            ),
        };
        if routed.is_poisoned() {
            return routed.reshape(xsh.to_vec());
        }

        // shared expert：跟随模型 dtype；输出铸到路由核的 F16 域再相加。
        // **x16/x32 复用**（2026-12-09）：上方路由已一次算好，这里不再重化。
        //
        // **F2b 融合**（2026-12-10）：Fused 档先算 gate_up，再试「shared-down +
        // add_shared 合成一发」（g32 epilogue，逐位等价旧链）；不适用（非 g32
        // 档 / m 越窗 / dtype 不符）就原路 `forward_down → add_shared`。
        //
        // **Off 档必须逐字保留旧图的建节序**（共享专家 → sg → add_shared）：
        // 用户裁决“老路原样保留”是包括节点的**创建次序**（影响块复用/行号），
        // 所以两档各自写一遍 sg 来源，不做“先算 sg 再分支”的合并。
        // sg 的来源随路由档：合流档 = `[T, E+1]` 的末列（stride=E+1, col=E），
        // 旧档 = 单独一发 `[T,1]`（stride=1, col=0）。
        let y16 = if let Some((sd, h)) = shared_side {
            // join 必须**进入 add_shared 的祖先链**（不能把 join 当死端节点）：
            // `join_after` 的值 = shared_down 别名，且它保证 join 命令先于
            // add_shared 发射。2026-12-11 的 `!!!!` 就是 join 没进消费链。
            //
            // `h` 是 AUX 上的 gate_up 中间块：down 之后没有值消费者，但最后一个
            // 读它的 down 还在 AUX 上 ⇒ 必须钉到 join，防止 slab 分配器把它复用
            // 给 join 之前的主链核（跨流 UAF）。
            let lg = fused.as_ref().expect("overlap 需要 fused logits");
            let joined = sd.join_after_keep(&routed, &[&h]);
            add_shared(&routed, &joined, lg, e + 1, e, t, self.spec.hidden)
        } else {
            match self.fusion {
                MoeFusion::Fused if pre_shared_h.is_some() => {
                    let h = pre_shared_h.expect("刚判 Some");
                    let (sg_logits, sg_stride, sg_col) = match &fused {
                        Some(lg) => (lg.clone(), e + 1, e),
                        None => (x32.matmul_nt(&self.shared_gate.decl()), 1, 0),
                    };
                    add_shared(
                        &routed,
                        &self.shared.forward_down(&h, ctx),
                        &sg_logits,
                        sg_stride,
                        sg_col,
                        t,
                        self.spec.hidden,
                    )
                }
                MoeFusion::Fused => {
                    // **shared 单链档开关**（2026-12-15）：down 的 A staging 现算 silu
                    // ⇒ `gate_up → down+add_shared` 两个节点（旧链三个）。核/门/接线全通，
                    // 且与旧链**逐字节等价**（`dense_g32_add_shared_silu_gate`），但 e2e
                    // **噪声内**（同 build A/B：round p50 10.5086 vs 10.5035；节点 1049→1010）
                    // —— shared 支路与路由支路并行，省下的这一发**不在关键路径上**。
                    // ⇒ 默认关（保留可一键翻回；同 gu2 的先例）。
                    const SHARED_SILU_FOLD: bool = false;
                    let folded = if SHARED_SILU_FOLD {
                        match &fused {
                            Some(lg) => self.shared.forward_gate_up_down_add_shared(
                                &x2,
                                ctx,
                                &routed,
                                lg,
                                e + 1,
                                e,
                            ),
                            None => None,
                        }
                    } else {
                        None
                    };
                    match folded {
                        Some(y) => y,
                        None => {
                            if let Some(sd) = self
                                .shared
                                .forward_gate_up_down_gguf_q8_fused(&x2, ctx)
                            {
                                let (sg_logits, sg_stride, sg_col) = match &fused {
                                    Some(lg) => (lg.clone(), e + 1, e),
                                    None => (x32.matmul_nt(&self.shared_gate.decl()), 1, 0),
                                };
                                add_shared(
                                    &routed,
                                    &sd,
                                    &sg_logits,
                                    sg_stride,
                                    sg_col,
                                    t,
                                    self.spec.hidden,
                                )
                            } else {
                                let h = self.shared.forward_gate_up(&x2, ctx);
                                let (sg_logits, sg_stride, sg_col) = match &fused {
                                    Some(lg) => (lg.clone(), e + 1, e),
                                    None => (x32.matmul_nt(&self.shared_gate.decl()), 1, 0),
                                };
                                match self.shared.forward_down_add_shared(
                                    &h,
                                    &routed,
                                    &sg_logits,
                                    sg_stride,
                                    sg_col,
                                ) {
                                    Some(y) => y,
                                    None => add_shared(
                                        &routed,
                                        &self.shared.forward_down(&h, ctx),
                                        &sg_logits,
                                        sg_stride,
                                        sg_col,
                                        t,
                                        self.spec.hidden,
                                    ),
                                }
                            }
                        }
                    }
                }
                MoeFusion::Off => {
                    let shared = self.shared.forward(&x2, ctx);
                    let (sg_logits, sg_stride, sg_col) = match &fused {
                        Some(lg) => (lg.clone(), e + 1, e),
                        None => (x32.matmul_nt(&self.shared_gate.decl()), 1, 0),
                    };
                    add_shared(
                        &routed,
                        &shared,
                        &sg_logits,
                        sg_stride,
                        sg_col,
                        t,
                        self.spec.hidden,
                    )
                }
            }
        };
        let y = if xs.dtype == Dtype::BF16 {
            crate::layers::cast_16(&y16, Dtype::BF16)
        } else {
            y16
        };
        y.reshape(xsh.to_vec())
    }
}

impl Loadable for SparseMoe {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        // **共享专家两 rank 各持一整份**（2026-12-17，TP 摸底）：它是每层稠密件
        // （FF 512，3×1.09 MB），切它没有任何收益，却会被 `rule_of_want` 当成
        // 列切（实测 `down_proj` 的目标 rows 被 inflate 到 2×⇒ 取值越界）。
        //
        // **单源 = `Linear.tp_role`**（2026-12-17 复核后收口）：`SparseMoe::build`
        // 用 `Mlp::with_replicated_tp()` 把 shared 的三/四条 Linear 标成
        // `Replicate`，而 `Linear::layout` 本来就会在「声明规则 ≠ 键表默认」时
        // 自动给 LoaderOps 打 `rule=Some(tp_role)` ⇒ 装载面与运行面**同一出处**。
        // 这里**不再**外挂 `.with_rule(Replicate)`（两套规范 = 上一轮
        // 「shared down 被 AR、贡献翻倍」的温床）。
        let shared = self
            .shared
            .layout(ctx)
            .map_keys(|k| format!("mlp.shared_expert.{k}"));
        let base = self.router.layout(ctx).chain(shared);
        match &self.bank {
            // 全驻留：bank 键（Qwen4BankSource 拼 E 份 expert）
            BankMode::Full(b) => base
                .chain(b.layout(ctx))
                .chain(self.shared_gate.layout(ctx)),
            // Paged：E-bank 不进显存，host store 由 engine 单独构建
            BankMode::Paged => base.chain(self.shared_gate.layout(ctx)),
        }
    }
}

/// FeedForward 接缝：稠密路径与 Qwen4 MoE 并列。
#[allow(clippy::large_enum_variant)]
pub enum FeedForward {
    Dense(Mlp),
    SparseMoe(SparseMoe),
}

impl FeedForward {
    pub fn dense(mlp: Mlp) -> Self {
        Self::Dense(mlp)
    }

    pub fn moe<'a>(spec: MoeSpec, plan: impl Into<crate::module::PlanSource<'a>>) -> Self {
        Self::SparseMoe(SparseMoe::new(spec, plan))
    }

    /// Paged 档：E-bank 不进显存（host store + K 槽由引擎注入）。
    pub fn moe_paged<'a>(
        spec: MoeSpec,
        plan: impl Into<crate::module::PlanSource<'a>>,
        paged: paged::PagedSpec,
    ) -> Self {
        Self::SparseMoe(SparseMoe::new_paged(spec, plan, paged))
    }

    /// 转发融合档到内部 `SparseMoe`（非 MoE 的稠密层不受影响）。
    pub fn with_moe_fusion(self, fusion: MoeFusion) -> Self {
        match self {
            Self::SparseMoe(m) => Self::SparseMoe(m.with_fusion(fusion)),
            other => other,
        }
    }

    /// Paged + **shared expert 合并档**（Qwen4 单卡生产档：gate|up 一条 bank）
    pub fn moe_paged_merged<'a>(
        spec: MoeSpec,
        plan: impl Into<crate::module::PlanSource<'a>>,
        paged: paged::PagedSpec,
    ) -> Self {
        Self::SparseMoe(SparseMoe::new_paged_merged(spec, plan, paged))
    }

    /// 全驻留 + shared expert 合并档
    pub fn moe_merged<'a>(spec: MoeSpec, plan: impl Into<crate::module::PlanSource<'a>>) -> Self {
        Self::SparseMoe(SparseMoe::new_merged(spec, plan))
    }

    pub fn paged_spec(&self) -> Option<paged::PagedSpec> {
        match self {
            Self::Dense(_) => None,
            Self::SparseMoe(m) => m.paged_spec(),
        }
    }

    /// Paged 重平衡需要 MoE 几何（hidden/intermediate/top_k）。
    pub fn moe_spec(&self) -> Option<MoeSpec> {
        match self {
            Self::Dense(_) => None,
            Self::SparseMoe(m) => Some(m.spec()),
        }
    }

    pub fn is_moe(&self) -> bool {
        matches!(self, Self::SparseMoe(_))
    }

    /// 真实 MoE 路由是否已接线（Dense 恒 true；MoE 需 bank 几何可跑）。
    pub fn wired(&self) -> bool {
        match self {
            Self::Dense(_) => true,
            Self::SparseMoe(m) => m.wired() && m.bank_supported(),
        }
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        match self {
            Self::Dense(m) => m.forward(xs, ctx),
            Self::SparseMoe(m) => m.forward(xs, ctx),
        }
    }
}

impl Loadable for FeedForward {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        match self {
            Self::Dense(m) => m.layout(ctx),
            Self::SparseMoe(m) => m.layout(ctx),
        }
    }
}

// ============================================================================
// Router（2026-12-04）：softmax → stable top-k → renormalize
// ============================================================================

/// 路由核的几何上限（与 `owl_moe_router_f32` 的 shared 账同源）。
pub const ROUTER_MAX_EXPERTS: usize = 1024;
pub const ROUTER_MAX_TOP_K: usize = 32;

/// 一次路由的输出（单缓冲 `[T, 2K]` 的语义视图）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteShape {
    pub tokens: usize,
    pub experts: usize,
    pub top_k: usize,
}

/// 路由结果的**布局**（**平面**）：`out [2, T*K]` —— 前 `T*K` 个是槽位权重
/// （按 `t*K + j`），后 `T*K` 个是 expert 整数下标。
///
/// 平面布局的动因：下游 `offsets` / `dispatch` / gather 都吃**连续**数组，
/// 交错布局（`[T,2K]` 行内）需要额外一趟 compact 核才能切片。
pub fn route_slots(tokens: usize, top_k: usize) -> usize {
    tokens * top_k
}

/// 路由结果的总长度（`2·T·K`）。
pub fn route_len(tokens: usize, top_k: usize) -> usize {
    2 * tokens * top_k
}

/// **MoE router logits**（`x [T,H] F32 × router [E,H] F32`，tiled NT GEMM）。
///
/// 专用快核：64×64×16 分块 + 4×4 寄存器累加；语义与 `matmul_nt` 相同
/// （f32 累加、nt 布局），只换求和顺序。实测 T=1024/E=256/H=2048 2.82ms→~0.2ms。
pub fn router_logits(x32: &TensorOps, router: &TensorOps) -> TensorOps {
    let xs = x32.shape();
    let ws = router.shape();
    let bad = |detail: String| {
        TensorOps::poisoned(
            Dtype::F32,
            vec![
                xs.first().copied().unwrap_or(0),
                ws.first().copied().unwrap_or(0),
            ],
            detail,
        )
    };
    if xs.len() != 2 || ws.len() != 2 || xs[1] != ws[1] {
        return bad(format!(
            "router_logits: 形状 x {xs:?} × router {ws:?}（需 [T,H] × [E,H]）"
        ));
    }
    if x32.dtype != Dtype::F32 || router.dtype != Dtype::F32 {
        return bad(format!(
            "router_logits: 只接 F32（得 {:?}/{:?}）",
            x32.dtype, router.dtype
        ));
    }
    let (t, k) = (xs[0], xs[1]);
    let e = ws[0];
    // T < 128 用标量核（tiled 的 64 行 tile 在单 token 下 62/63 空转，
    // profiler：T=1 0.167 ms vs 0.070 ms）；prefill 才走 tiled。
    if t < 128 {
        return x32.matmul_nt(router);
    }
    TensorOps::call(SemanticKernel::RouterMatmulNtF32)
        .arg(x32)
        .arg(router)
        .arg_i32(t as i32)
        .arg_i32(k as i32)
        .arg_i32(e as i32)
        .aux(&[t, k, e])
        .with_shape(Dtype::F32, vec![t, e])
}

/// **router + shared-gate 合流**（2026-12-10）：`x [T,H] F32` ×
/// (`router [E,H]`，`sg [1,H]`) → `logits [T, E+1]`（末列 = sg logit）。
///
/// 只接 decode/verify 档（`T ≤ 8`）：核内每列走 `owl_matmul_nt_f32` 的
/// m≤8 分支**同一份**归约 ⇒ 前 E 列与 `router_logits`、末列与
/// `x.matmul_nt(sg)` **逐字节相同**（门：`router_sg_logits_matches_two_calls`）。
/// 不合用档（T > 8）由调用方保旧两发——本函数响亮拒绝，不做静默回退。
pub fn router_sg_logits(x32: &TensorOps, router: &TensorOps, shared_gate: &TensorOps) -> TensorOps {
    let xs = x32.shape();
    let ws = router.shape();
    let ss = shared_gate.shape();
    let bad = |detail: String| {
        TensorOps::poisoned(
            Dtype::F32,
            vec![
                xs.first().copied().unwrap_or(0),
                ws.first().copied().unwrap_or(0) + 1,
            ],
            detail,
        )
    };
    if xs.len() != 2 || ws.len() != 2 || ss.len() != 2 {
        return bad(format!(
            "router_sg_logits: 形状 x {xs:?} × router {ws:?} × sg {ss:?}"
        ));
    }
    let (t, k) = (xs[0], xs[1]);
    let e = ws[0];
    if ws[1] != k || ss != [1, k] {
        return bad(format!(
            "router_sg_logits: 需 router [E,{k}] × sg [1,{k}]，得 {ws:?} / {ss:?}"
        ));
    }
    if x32.dtype != Dtype::F32 || router.dtype != Dtype::F32 || shared_gate.dtype != Dtype::F32 {
        return bad(format!(
            "router_sg_logits: 只接 F32（得 {:?}/{:?}/{:?}）",
            x32.dtype, router.dtype, shared_gate.dtype
        ));
    }
    if !(1..=8).contains(&t) {
        return bad(format!(
            "router_sg_logits: 只接 T ∈ [1,8]（decode/verify 档），得 T={t}；\
             prefill 请走 router_logits + matmul_nt 两发"
        ));
    }
    TensorOps::call(SemanticKernel::RouterSgLogitsF32)
        .arg(x32)
        .arg(router)
        .arg(shared_gate)
        .arg_i32(t as i32)
        .arg_i32(k as i32)
        .arg_i32(e as i32)
        .aux(&[t, k, e])
        .with_shape(Dtype::F32, vec![t, e + 1])
}

/// **router + shared-gate（f16 激活版）**：直接吃 `x16`，省掉 `cast_f16_f32` 一发
/// 与一半读字节；与 f32 版**逐位等价**（f16→f32 是精确提升，归约次序相同）。
pub fn router_sg_logits_f16(
    x16: &TensorOps,
    router: &TensorOps,
    shared_gate: &TensorOps,
) -> TensorOps {
    let xs = x16.shape();
    let ws = router.shape();
    let ss = shared_gate.shape();
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![1, 1], detail);
    if xs.len() != 2 || ws.len() != 2 || ss.len() != 2 || ss != [1, xs[1]] || ws[1] != xs[1] {
        return bad(format!(
            "router_sg_logits_f16: 形状不符 x {xs:?} / w {ws:?} / sg {ss:?}"
        ));
    }
    let (t, k) = (xs[0], xs[1]);
    let e = ws[0];
    if !(1..=8).contains(&t) {
        return bad(format!("router_sg_logits_f16: 只接 T ∈ [1,8]，得 T={t}"));
    }
    TensorOps::call(SemanticKernel::RouterSgLogitsF16)
        .arg(x16)
        .arg(router)
        .arg(shared_gate)
        .arg_i32(t as i32)
        .arg_i32(k as i32)
        .arg_i32(e as i32)
        .aux(&[t, k, e])
        .with_shape(Dtype::F32, vec![t, e + 1])
}

/// 声明一次 MoE 路由：`logits [T,E] f32 → out [T,2K] f32`。
///
/// 约束（与 driver/核同源）：`E ∈ [1,1024]`、`K ∈ [1,32]`、`tokens >= 1`。
/// `norm_topk` = 是否在 top-k 内重新归一（Qwen4 为 true）。
pub fn route(
    logits: &TensorOps,
    tokens: usize,
    experts: usize,
    top_k: usize,
    norm_topk: bool,
) -> TensorOps {
    route_strided(logits, tokens, experts, experts, top_k, norm_topk)
}

/// **带行跨步的路由**（2026-12-10）：`logits [T, lstride]` 的前 `E` 列有效。
///
/// 合流档里 logits = `[T, E+1]`（末列是 shared-gate logit，路由不能读它）
/// ⇒ `lstride = E+1 > E`。核内只改 `lg` 的行指针，选择/归约路径一字未动
/// （门：`route_strided_matches_plain` 逐字节）。
pub fn route_strided(
    logits: &TensorOps,
    tokens: usize,
    experts: usize,
    lstride: usize,
    top_k: usize,
    norm_topk: bool,
) -> TensorOps {
    let (all, _off) = route_impl(logits, tokens, experts, lstride, top_k, norm_topk, false);
    if all.is_poisoned() {
        return all;
    }
    all.slice_view(0, vec![2, route_slots(tokens, top_k)])
}

/// 同 [`route_strided`]，额外返回核内顺手写好的 `off[E+1]`
/// （`off[e]` = expert e 的起始槽，`off[E]` = slots；与 `offsets` 核逐位同值）。
pub fn route_strided_off(
    logits: &TensorOps,
    tokens: usize,
    experts: usize,
    lstride: usize,
    top_k: usize,
    norm_topk: bool,
) -> (TensorOps, TensorOps) {
    route_impl(logits, tokens, experts, lstride, top_k, norm_topk, true)
}

/// `route_strided`/`route_strided_off` 的共用体。`with_off=false` 时核内
/// `use_scratch=2` 直接跳过 off 直方图/前缀（paged verify 的 off 由
/// bridge_front 产出且在调用方本就被丢弃）⇒ 省 ~0.5µs/层。
fn route_impl(
    logits: &TensorOps,
    tokens: usize,
    experts: usize,
    lstride: usize,
    top_k: usize,
    norm_topk: bool,
    with_off: bool,
) -> (TensorOps, TensorOps) {
    let ls = logits.shape();
    let slots = route_slots(tokens, top_k);
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![2, slots], detail);
    // 毒化时 off 也一起毒化（调用方 `is_poisoned` 会短路，不会读到它）
    let bad2 = |detail: String| {
        (
            bad(detail),
            TensorOps::poisoned(
                Dtype::F32,
                vec![experts + 1],
                String::from("route: off 未产出"),
            ),
        )
    };
    if experts == 0 || top_k == 0 || top_k > experts {
        return bad2(format!(
            "route: 需要 1 <= K <= E，得 E={experts}, K={top_k}"
        ));
    }
    if experts > ROUTER_MAX_EXPERTS || top_k > ROUTER_MAX_TOP_K {
        return bad2(format!(
            "route: 核上限 E <= {ROUTER_MAX_EXPERTS}、K <= {ROUTER_MAX_TOP_K}，得 E={experts}, K={top_k}"
        ));
    }
    if ls.len() != 2 || ls[0] != tokens || ls[1] != lstride {
        return bad2(format!(
            "route: logits {ls:?} ≠ [{tokens},{lstride}]（行跨步 = 声明的列数）"
        ));
    }
    if lstride < experts {
        return bad2(format!(
            "route: lstride={lstride} < experts={experts}（前 E 列必须装得下）"
        ));
    }
    if logits.dtype != Dtype::F32 {
        return bad2(format!("route: logits 必须是 F32，得到 {:?}", logits.dtype));
    }
    // **⚠️ off 返回值是 API 陷阱（2026-12-10 两次实证）**：核内 off 的直方图
    // **只统计本 CTA 的 token**，而发射几何是 grid=(T,1) ⇒ T>1 时 off 只含
    // 最后一个 token 的计数（实测直接退化成 "!!!!"）。**不要消费第二个返回值**；
    // 要 off 就继续用 `offsets(&ids, ...)` 那一发。单 CTA 版（grid=(1,1)）会在
    // T=5 时把 5 个 top-k 串行（≈40 µs），比两发更贵。

    // **单缓冲三段**（2026-12-10）：weights ‖ ids ‖ off 同一节点输出块，
    // off 才是**真输出**（不再用 inout 参数 —— 那样分配器跟踪不到，会被踩）。
    // `with_off=false`：只分配/只写 weights ‖ ids（核内 use_scratch=2 提前返回）。
    let total = if with_off { 2 * slots + experts + 1 } else { 2 * slots };
    let routed = TensorOps::call(SemanticKernel::MoeRouterF32)
        .arg(logits)
        // scratch 只在 use_scratch=1 时读；当前生产=0（用 offsets 那发）。
        .arg(logits)
        .arg_i32(tokens as i32)
        .arg_i32(experts as i32)
        .arg_i32(lstride as i32)
        .arg_i32(top_k as i32)
        .arg_i32(if norm_topk { 1 } else { 0 })
        .arg_i32(if with_off { 0 } else { 2 })
        .aux(&[tokens, experts, top_k])
        .with_shape(Dtype::F32, vec![total]);
    let off = if with_off {
        routed.slice_view(2 * slots, vec![experts + 1])
    } else {
        TensorOps::poisoned(
            Dtype::F32,
            vec![experts + 1],
            String::from("route: off 未请求（use_scratch=2）"),
        )
    };
    (routed, off)
}

/// **MoE 前奏三合一**（2026-12-13 W16）：`route + offsets + dispatch` **一发**。
///
/// 只接 **`tokens == 1`**（decode）。物理原因：`MoeRouterF32` 是 grid=(T,1)
/// 的一 token 一 CTA 发射，它顺手写的 `off` 在多 token 下只是"最后一个 CTA
/// 的计数"（2026-12-10 两次 off 复用失败的真正原因，见融合清单 §12.2）。
/// 本档改由**单 CTA 串行**做完整个前奏 ⇒ 直方图天然全局。
///
/// 返回 `(weights, ids, off, disp)`，四个切片都落在**同一节点输出块**里：
/// `[0,K) | [K,2K) | [2K,2K+E+1) | [2K+E+1,+3K)`。值与三发链**逐位相等**
/// （门 `moe_front_matches_three_launches`）。
pub fn front_route_dispatch(
    logits: &TensorOps,
    lstride: usize,
    experts: usize,
    top_k: usize,
    norm_topk: bool,
) -> (TensorOps, TensorOps, TensorOps, TensorOps) {
    let slots = top_k; // tokens == 1
    let total = 2 * slots + (experts + 1) + 3 * slots;
    let bad = |detail: String| {
        let p = |n: usize| TensorOps::poisoned(Dtype::F32, vec![n], detail.clone());
        (p(slots), p(slots), p(experts + 1), p(3 * slots))
    };
    if logits.dtype != Dtype::F32 {
        return bad(format!(
            "moe::front: logits 必须是 F32，得 {:?}",
            logits.dtype
        ));
    }
    let ls = logits.shape();
    if ls.len() != 2 || ls[0] != 1 || ls[1] != lstride {
        return bad(format!(
            "moe::front: logits {ls:?} ≠ [1,{lstride}]（只接 t == 1）"
        ));
    }
    if lstride < experts {
        return bad(format!(
            "moe::front: lstride={lstride} < experts={experts}（前 E 列必须装得下）"
        ));
    }
    if !norm_topk {
        // 见 `owl_moe_front_f32` 头注：`norm_topk == 0` 的权重 = p/p_total，
        // 而 p_total 是全部 E 个概率的 f32 和（加法不结合）⇒ 单 warp 换归约树
        // 会差最后几位。该档**响亮拒**，调用方回落到三发链。
        return bad(
            "moe::front: 只接 norm_topk == 1（norm_topk=0 的 p_total 求和树不可复现）\n\
             ⇒ 调用方应回落 route + offsets + dispatch 三发链"
                .into(),
        );
    }
    if experts == 0 || experts > ROUTER_MAX_EXPERTS || top_k == 0 || top_k > ROUTER_MAX_TOP_K {
        return bad(format!(
            "moe::front: 要求 E ∈ [1,{ROUTER_MAX_EXPERTS}]、K ∈ [1,{ROUTER_MAX_TOP_K}]（得 E={experts}, K={top_k}）"
        ));
    }
    let out = TensorOps::call(SemanticKernel::MoeFrontF32)
        .arg(logits)
        .arg_i32(experts as i32)
        .arg_i32(lstride as i32)
        .arg_i32(top_k as i32)
        .arg_i32(if norm_topk { 1 } else { 0 })
        .aux(&[experts, top_k])
        .with_shape(Dtype::F32, vec![total]);
    if out.is_poisoned() {
        return (out.clone(), out.clone(), out.clone(), out);
    }
    let weights = out.slice_view(0, vec![slots]);
    let ids = out.slice_view(slots, vec![slots]);
    let off = out.slice_view(2 * slots, vec![experts + 1]);
    let disp = out.slice_view(2 * slots + experts + 1, vec![3 * slots]);
    (weights, ids, off, disp)
}

/// dispatch 单缓冲区 `[3·T·K]` 的三段语义下标（唯一布局源）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchLayout {
    pub slots: usize,
}

impl DispatchLayout {
    pub fn new(tokens: usize, top_k: usize) -> Self {
        Self {
            slots: tokens * top_k,
        }
    }
    /// 铺平序的 token 下标（`[slots]`）。
    pub fn token_off(&self) -> usize {
        0
    }
    /// 铺平序的路由权重（`[slots]`）。
    pub fn weight_off(&self) -> usize {
        self.slots
    }
    /// 反查表：`slot = t*K + j → pos`（`[slots]`）。
    pub fn pos_off(&self) -> usize {
        2 * self.slots
    }
    pub fn len(&self) -> usize {
        3 * self.slots
    }
    pub fn is_empty(&self) -> bool {
        self.slots == 0
    }
}

/// 每 expert 槽数 + 前缀和：`ids [slots] f32 → off [E+1] f32`。
///
/// `off[E] == slots` ⇔ 所有 id 都落在 `[0,E)`（router 保证；越界 id 会被
/// 跳过而**不会**改派到 0 号 expert，调用方拿 `off[E]` 可当场发现）。
pub fn offsets(ids: &TensorOps, experts: usize, slots: usize) -> TensorOps {
    offsets_skip(ids, experts, slots, -1)
}

/// 同 [`offsets`]，但调用方**显式声明哨兵值** `skip`（`< 0` = 无哨兵）。
///
/// 为什么要这个口：paged 多波档的 `ids` 是**槽号**，非本波条目写哨兵 `slots`
/// （`slot_ids` 的约定），于是 `off[E] != n` 是**设计内事实**，不是坏数据。
/// 不声明的话核里那两条越界/未覆盖诊断（Xid31 案的取证件）会被每波每层
/// 刷一遍——内核 printf 在 prefill 里是实打实的开销。
pub fn offsets_skip(ids: &TensorOps, experts: usize, slots: usize, skip: i32) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![experts + 1], detail);
    if ids.dtype != Dtype::F32 {
        return bad(format!(
            "moe::offsets: ids 必须是 F32，得到 {:?}",
            ids.dtype
        ));
    }
    if ids.shape() != [slots] {
        return bad(format!("moe::offsets: ids {:?} ≠ [{slots}]", ids.shape()));
    }
    if experts == 0 || experts > ROUTER_MAX_EXPERTS || slots == 0 {
        return bad(format!(
            "moe::offsets: 需要 1 <= E <= {ROUTER_MAX_EXPERTS}、slots >= 1（得 E={experts}, slots={slots}）"
        ));
    }
    TensorOps::call(SemanticKernel::MoeOffsetsF32)
        .arg(ids)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(skip)
        .aux(&[experts, slots])
        .with_shape(Dtype::F32, vec![experts + 1])
}

/// **控制面融合**：router top-k + off + 铺平一发（2026-12-13）。
/// 返回 `(weights, ids, disp, off)`；off 是节点真输出；scratch = 每次 zeros [E+1]。
/// 只适合小 n（T·K ≤ 64）；prefill 大 n 走旧两发。
#[allow(clippy::too_many_arguments)]
pub fn route_plan_fused(
    logits: &TensorOps,
    tokens: usize,
    experts: usize,
    lstride: usize,
    top_k: usize,
    norm_topk: bool,
) -> (TensorOps, TensorOps, TensorOps, TensorOps) {
    let slots = tokens * top_k;
    let weights = TensorOps::uninit(Dtype::F32, vec![slots]);
    let ids = TensorOps::uninit(Dtype::F32, vec![slots]);
    let disp = TensorOps::uninit(Dtype::F32, vec![3 * slots]);
    let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
    let scratch = TensorOps::zeros(Dtype::F32, vec![experts + 1]);
    let off_blk = TensorOps::uninit(Dtype::F32, vec![experts + 1]);
    let off = TensorOps::call_dst(&off_blk, SemanticKernel::MoeRoutePlanF32)
        .arg(logits)
        .arg(&weights)
        .arg(&ids)
        .arg(&disp)
        .arg(&inv)
        .arg(&scratch)
        .arg_i32(tokens as i32)
        .arg_i32(experts as i32)
        .arg_i32(lstride as i32)
        .arg_i32(top_k as i32)
        .arg_i32(if norm_topk { 1 } else { 0 })
        .aux(&[tokens, experts, lstride, top_k])
        .with_shape(Dtype::F32, vec![experts + 1]);
    (weights, ids, disp, off)
}

/// **`dispatch` / `rank_plan` 家族的声明面校验**（2026-12-17 复核）。
///
/// 这些函数把 `ids/weights/off` 的形状与 dtype 当**协议**用，核内不做边界检查：
/// `slots % top_k != 0` 会让 `DispatchLayout` 算出比核实际写入更短的缓冲
/// （设备侧越界写）；`off` 短一截会让 `upper_bound` 读越界。此前只有
/// `dispatch` 有这套门，`rank_plan*` / `dispatch_zeroed` 是照抄出来的空壳。
/// ⇒ 统一到这里（一条规范，不允许旁路）。`off/inv = None` = rank 版
/// （off 是节点输出，inv 是内部 scratch，无入参可验）。
#[allow(clippy::too_many_arguments)]
fn check_route_plane(
    op: &str,
    ids: &TensorOps,
    weights: &TensorOps,
    off: Option<&TensorOps>,
    inv: Option<&TensorOps>,
    experts: usize,
    slots: usize,
    top_k: usize,
) -> Result<(), String> {
    if experts == 0 {
        return Err(format!("{op}: experts 必须 > 0"));
    }
    if top_k == 0 || slots == 0 || !slots.is_multiple_of(top_k) {
        return Err(format!("{op}: slots {slots} 必须是 top_k {top_k} 的整倍"));
    }
    if ids.shape() != [slots] || weights.shape() != [slots] {
        return Err(format!(
            "{op}: ids {:?} / weights {:?} ≠ [{slots}]",
            ids.shape(),
            weights.shape()
        ));
    }
    if ids.dtype != Dtype::F32 || weights.dtype != Dtype::F32 {
        return Err(format!(
            "{op}: ids/weights 必须是 F32，得 {:?}/{:?}",
            ids.dtype, weights.dtype
        ));
    }
    if let Some(off) = off {
        if off.shape() != [experts + 1] {
            return Err(format!("{op}: off {:?} ≠ [{}]", off.shape(), experts + 1));
        }
        if off.dtype != Dtype::F32 {
            return Err(format!("{op}: off 必须是 F32，得 {:?}", off.dtype));
        }
    }
    if let Some(inv) = inv {
        if inv.dtype != Dtype::U32 || inv.shape() != [slots] {
            return Err(format!(
                "{op}: inv 必须是 U32 [{slots}]，得到 {:?} {:?}",
                inv.dtype,
                inv.shape()
            ));
        }
    }
    Ok(())
}

/// **rank 版 off+perm**（`disp` 预清零；EP 窗口档专用）。
///
/// 越窗条目（`id < 0`）不铺平、不写 disp ⇒ token 段保持 0（合法行），值由
/// `combine_masked` 丢弃。**为什么必须清零**：核内给越窗条目写 0 会与别的
/// 条目的 `disp[pos]` 同址竞态（GPU 无序）⇒ 非确定。
///
/// 输入越界的处置 = **两个输出全毒化**（调用方两者都会消费，任一即炸）。
pub fn rank_plan_zeroed(
    ids: &TensorOps,
    weights: &TensorOps,
    experts: usize,
    slots: usize,
    k: usize,
) -> (TensorOps, TensorOps, TensorOps) {
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::F32, vec![3 * slots.max(1)], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![experts + 1], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![slots.max(1)], detail),
        )
    };
    if let Err(detail) = check_route_plane(
        "moe::rank_plan_zeroed",
        ids,
        weights,
        None,
        None,
        experts,
        slots,
        k,
    ) {
        return bad(detail);
    }
    // 核内 `s_ids[64]` 是小 n 专用（`owl_moe_rank_plan_f32`）：prefill 走
    // `offsets+dispatch`，本档只接 entries ≤ 64。
    if slots > 64 {
        return bad(format!(
            "moe::rank_plan_zeroed: slots {slots} > 64（rank 核的 shared 表上限）"
        ));
    }
    if experts > 256 {
        return bad(format!(
            "moe::rank_plan_zeroed: experts {experts} > 256（rank 核 blockDim；off[256..] 会少写）"
        ));
    }
    let disp = TensorOps::zeros(Dtype::F32, vec![3 * slots]);
    let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
    let route = TensorOps::uninit(Dtype::F32, vec![slots]);
    let off_blk = TensorOps::uninit(Dtype::F32, vec![experts + 1]);
    let off = TensorOps::call_dst(&off_blk, SemanticKernel::MoeRankPlanF32)
        .arg(ids)
        .arg(weights)
        .arg(&disp)
        .arg(&inv)
        .arg(&route)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(k as i32)
        .aux(&[slots, experts, k])
        .with_shape(Dtype::F32, vec![experts + 1]);
    (disp, off, route)
}

/// 同 [`dispatch`]，但 `out`（disp）**预清零**（EP 窗口档：越窗条目无归宿，
/// token 段读 0 行合法；值被 `combine_masked` 丢弃）。
#[allow(clippy::too_many_arguments)]
pub fn dispatch_zeroed(
    ids: &TensorOps,
    weights: &TensorOps,
    off: &TensorOps,
    inv: &TensorOps,
    experts: usize,
    slots: usize,
    top_k: usize,
) -> TensorOps {
    if let Err(detail) = check_route_plane(
        "moe::dispatch_zeroed",
        ids,
        weights,
        Some(off),
        Some(inv),
        experts,
        slots,
        top_k,
    ) {
        return TensorOps::poisoned(Dtype::F32, vec![3 * slots.max(1)], detail);
    }
    let layout = DispatchLayout::new(slots / top_k, top_k);
    let out = TensorOps::zeros(Dtype::F32, vec![layout.len()]);
    // `out` 是 `MoeDispatchF32` 的 **t_out 槽** ⇒ 用 `call_dst` 绑定到清零块
    // （不能进 `.arg` 链：签名槽位对不上 ⇒ 组装期 panic）。
    TensorOps::call_dst(&out, SemanticKernel::MoeDispatchF32)
        .arg(ids)
        .arg(weights)
        .arg(off)
        .arg(inv)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(top_k as i32)
        .aux(&[experts, slots, top_k])
        .with_shape(Dtype::F32, vec![layout.len()])
}

/// **rank 版 off+perm**（2026-12-13）：全并行（每线程扫 n 次），避开单 CTA 串行
/// 前缀/perm。返回 `(disp, off)`；off 是节点真输出。n ≤ 64 档。
pub fn rank_plan(
    ids: &TensorOps,
    weights: &TensorOps,
    experts: usize,
    slots: usize,
    k: usize,
) -> (TensorOps, TensorOps, TensorOps) {
    let bad = |detail: String| {
        (
            TensorOps::poisoned(Dtype::F32, vec![3 * slots.max(1)], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![experts + 1], detail.clone()),
            TensorOps::poisoned(Dtype::F32, vec![slots.max(1)], detail),
        )
    };
    if let Err(detail) = check_route_plane(
        "moe::rank_plan",
        ids,
        weights,
        None,
        None,
        experts,
        slots,
        k,
    ) {
        return bad(detail);
    }
    if slots > 64 {
        return bad(format!(
            "moe::rank_plan: slots {slots} > 64（rank 核的 shared 表上限）"
        ));
    }
    if experts > 256 {
        return bad(format!(
            "moe::rank_plan: experts {experts} > 256（rank 核 blockDim；off[256..] 会少写）"
        ));
    }
    let disp = TensorOps::uninit(Dtype::F32, vec![3 * slots]);
    let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
    let route = TensorOps::uninit(Dtype::F32, vec![slots]);
    let off_blk = TensorOps::uninit(Dtype::F32, vec![experts + 1]);
    let off = TensorOps::call_dst(&off_blk, SemanticKernel::MoeRankPlanF32)
        .arg(ids)
        .arg(weights)
        .arg(&disp)
        .arg(&inv)
        .arg(&route)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(k as i32)
        .aux(&[slots, experts, k])
        .with_shape(Dtype::F32, vec![experts + 1]);
    (disp, off, route)
}

/// **专家窗口本地化**（EP；2026-12-17）：全局 route 平面 → 本 rank 窗口。
///
/// `ids` 是 router 的全局专家号；bank 只驻留 `[base, base+count)`。
/// 输出 `[2·slots]` =（本地权重 ‖ 本地 id），布局与 `front` / `cpu_publish` 同律。
///
/// **越窗条目写 `(w=0, id=−1)`**（`id < 0`）：`offsets`/`dispatch`/`rank_plan`
/// 都跳过负号（`off[e]` = 有效条数），`route_from_off` 对
/// `e ≥ off[n]` 写 −1，`entry`/`entry2`/`gu_entry` 见负号整条早退 ⇒
/// **本 rank 不为对端条目白算 GEMM**。combine 必须走 masked 档
/// （`w==0` 的行不读 pos）—— 窗口档的 disp 缓冲因此必须由调用方**预清零**
/// （核内写 0 会与别的条目的 `disp[pos]` 同址竞态）。
///
/// 同族约定：`cpu_publish` 也用 −1 表示「CPU entry」，两条 −1 生产者
/// **互斥**（窗口档 ⇒ all_resident ⇒ bridge/cpu_share 恒为 None，
/// 构造处已加显式拒）。
pub fn localize(
    weights: &TensorOps,
    ids: &TensorOps,
    slots: usize,
    base: usize,
    count: usize,
) -> TensorOps {
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![2 * slots], detail);
    if weights.dtype != Dtype::F32 || ids.dtype != Dtype::F32 {
        return bad(format!(
            "moe::localize: weights/ids 必须是 F32，得 {:?}/{:?}",
            weights.dtype, ids.dtype
        ));
    }
    if weights.shape() != [slots] || ids.shape() != [slots] {
        return bad(format!(
            "moe::localize: weights {:?} / ids {:?} ≠ [{slots}]",
            weights.shape(),
            ids.shape()
        ));
    }
    if count == 0 || slots == 0 {
        return bad(format!(
            "moe::localize: count/slots 必须 > 0（得 {count}/{slots}）"
        ));
    }
    TensorOps::call(SemanticKernel::MoeLocalizeF32)
        .arg(weights)
        .arg(ids)
        .arg_i32(slots as i32)
        .arg_i32(base as i32)
        .arg_i32(count as i32)
        .aux(&[slots])
        .with_shape(Dtype::F32, vec![2 * slots])
}

/// **单 CTA 融合**：直方图+前缀（off）+铺平（disp/inv）一发（2026-12-13）。
/// 返回 `(disp [3·slots], off [E+1])`；off 是节点真输出（O 槽末位），
/// 供专家 GEMM/combine 与 paged plan 消费。与 `offsets`+`dispatch` 两发**逐字节相同**。
pub fn dispatch_off(
    ids: &TensorOps,
    weights: &TensorOps,
    experts: usize,
    slots: usize,
    k: usize,
) -> (TensorOps, TensorOps) {
    let out = TensorOps::uninit(Dtype::F32, vec![3 * slots]);
    let inv = TensorOps::uninit(Dtype::U32, vec![slots]);
    let off_blk = TensorOps::uninit(Dtype::F32, vec![experts + 1]);
    let off = TensorOps::call_dst(&off_blk, SemanticKernel::MoeDispatchOffF32)
        .arg(ids)
        .arg(weights)
        .arg(&out)
        .arg(&inv)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(k as i32)
        .aux(&[slots, experts, k])
        .with_shape(Dtype::F32, vec![experts + 1]);
    (out, off)
}

/// expert 主序铺平：`ids/weights [slots] + off [E+1] → disp [3·slots]`。
#[allow(clippy::too_many_arguments)]
/// `inv` = 铺平位置 → entry 的反查表块（**刀 A**：down-GEMM 收尾直接散射到
/// entry 序，省掉 `unpermute` 一发）。必填：dispatch 顺手写它（4·n 字节，
/// 相对 disp 的 12·n 可以忽略），不用它的调用点传一块 `[slots]` U32 即可。
pub fn dispatch(
    ids: &TensorOps,
    weights: &TensorOps,
    off: &TensorOps,
    inv: &TensorOps,
    experts: usize,
    slots: usize,
    top_k: usize,
) -> TensorOps {
    let layout = DispatchLayout::new(slots / top_k.max(1), top_k);
    let bad = |detail: String| TensorOps::poisoned(Dtype::F32, vec![layout.len()], detail);
    if let Err(detail) = check_route_plane(
        "moe::dispatch",
        ids,
        weights,
        Some(off),
        Some(inv),
        experts,
        slots,
        top_k,
    ) {
        return bad(detail);
    }
    TensorOps::call(SemanticKernel::MoeDispatchF32)
        .arg(ids)
        .arg(weights)
        .arg(off)
        .arg(inv)
        .arg_i32(slots as i32)
        .arg_i32(experts as i32)
        .arg_i32(top_k as i32)
        .aux(&[experts, slots, top_k])
        .with_shape(Dtype::F32, vec![layout.len()])
}

/// 按 token 收回：`ye [slots,H] (dispatch 序) + disp [3·slots] → y [T,H]`。
pub fn combine(
    ye: &TensorOps,
    disp: &TensorOps,
    tokens: usize,
    top_k: usize,
    hidden: usize,
) -> TensorOps {
    let slots = tokens * top_k;
    let out_dtype = ye.dtype;
    let bad = |detail: String| TensorOps::poisoned(out_dtype, vec![tokens, hidden], detail);
    if tokens == 0 || top_k == 0 || hidden == 0 {
        return bad("moe::combine: tokens/top_k/hidden 必须 > 0".into());
    }
    if ye.shape() != [slots, hidden] {
        return bad(format!(
            "moe::combine: ye {:?} ≠ [{slots},{hidden}]",
            ye.shape()
        ));
    }
    if disp.shape() != [DispatchLayout::new(tokens, top_k).len()] {
        return bad(format!(
            "moe::combine: disp {:?} ≠ [{}]",
            disp.shape(),
            DispatchLayout::new(tokens, top_k).len()
        ));
    }
    if disp.dtype != Dtype::F32 {
        return bad("moe::combine: disp 必须是 F32(token/weight/pos)".into());
    }
    let kern = match ye.dtype {
        Dtype::F32 => SemanticKernel::MoeCombineF32,
        Dtype::F16 => SemanticKernel::MoeCombineF16,
        other => {
            return bad(format!("moe::combine: ye 只接 F32/F16,得到 {other:?}"));
        }
    };
    TensorOps::call(kern)
        .arg(ye)
        .arg(disp)
        .arg_i32(tokens as i32)
        .arg_i32(top_k as i32)
        .arg_i32(hidden as i32)
        .aux(&[tokens, top_k, hidden])
        .with_shape(out_dtype, vec![tokens, hidden])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Dtype;
    use crate::module::QuantPlan;
    use crate::testkit::f32b;
    use owl_macros::owl_test;

    /// **HF 金标对拍**：路由器（`moe.py` → `Qwen4ExpTextTopKRouter`）。
    ///
    /// 只锁"路由"这一段（softmax → 稳定 top-k → norm_topk 归一），因为它是
    /// Qwen4 MoE 里最容易静默跑偏的一段（K/E 边界、并列分数、归一化系数）；
    /// expert GEMM 另有真权重门（`gpu_routed_forward_matches_cpu_reference`）。
    ///
    /// 门控：`OWL_HF_PARITY=1` + `OWL_TEST_DEVICE`（路由核只有设备实现）。
    #[owl_test(gpu)]
    async fn parity_router_matches_hf() {
        use crate::testkit::{
            assert_close, gpu_client, harvest, hf_python, parity_enabled, skip_note, st_read,
            st_write, tmp_path,
        };

        if !parity_enabled() {
            skip_note();
            return;
        }

        // 故意让分数接近 / 有并列的趋势，压 top-k 稳定性
        let (t, h, e, k) = (5usize, 6usize, 8usize, 3usize);
        let x: Vec<f32> = (0..t * h)
            .map(|i| ((i as f32 * 0.41) - 0.9).sin())
            .collect();
        let router: Vec<f32> = (0..e * h)
            .map(|i| (i as f32 * 0.09).cos() * 0.7 - 0.05)
            .collect();

        let inp = tmp_path("moe_router_hf_in");
        let outp = tmp_path("moe_router_hf_out");
        st_write(
            &inp,
            &[("x", &x, vec![t, h]), ("router", &router, vec![e, h])],
        );
        let contract = format!(r#"{{"hidden":{h},"experts":{e},"top_k":{k},"norm_topk":true}}"#);
        let manifest = hf_python(
            "moe.py",
            &[inp.to_str().unwrap(), outp.to_str().unwrap(), &contract],
        );
        eprintln!("[hf manifest] moe: {manifest}");
        let want_logits = st_read(&outp, "logits");
        let want_scores = st_read(&outp, "scores");
        let want_idx = st_read(&outp, "indices");

        // ① 转置方向：host 侧 x @ W.T 必须等于 HF logits
        let mut logits = vec![0.0f32; t * e];
        for r in 0..t {
            for j in 0..e {
                let mut acc = 0.0f32;
                for d in 0..h {
                    acc += x[r * h + d] * router[j * h + d];
                }
                logits[r * e + j] = acc;
            }
        }
        assert_close(&logits, &want_logits, 1e-4, "moe.router_logits");

        // ② 路由核：权重 + 专家号都必须与 HF 一致
        let lg = TensorOps::from_host(Dtype::F32, vec![t, e], &f32b(&logits));
        let routed = route(&lg, t, e, k, true);
        let mut gpu = gpu_client().await;
        let got = harvest(&mut gpu, &routed).await;
        gpu.close().await.expect("server 关机");

        let slots = t * k;
        assert_eq!(got.len(), 2 * slots, "route 输出布局 = [2, T*K]");
        // 前 T*K = 权重（按 t*K + j），后 T*K = 专家号（整数，f32 承载）
        assert_close(&got[..slots], &want_scores, 1e-5, "moe.router_weights");
        for i in 0..slots {
            let g = got[slots + i].round();
            let w = want_idx[i].round();
            assert!(
                (g - w).abs() < 0.5,
                "moe.router_ids[{i}] {} vs {}（top-k 不稳定或顺序不同）",
                g,
                w
            );
        }
    }

    #[test]
    fn official_layout_declares_router_bank_and_shared() {
        let spec = MoeSpec::new(2048, 256, 8, 512, 512, true).unwrap();
        let m = SparseMoe::new(spec, QuantPlan::F16);
        assert!(m.wired());
        assert!(m.bank_supported());
        let ops = m.layout(&LoaderCtx::default());
        let keys: Vec<&str> = ops.wants().iter().map(|w| w.key.as_str()).collect();
        for k in [
            "mlp.gate",
            "mlp.experts.gate_proj",
            "mlp.experts.gate_proj.weight_scale_inv",
            "mlp.experts.up_proj",
            "mlp.experts.down_proj",
            "mlp.experts.down_proj.weight_scale_inv",
            "mlp.shared_expert_gate",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ] {
            assert!(keys.contains(&k), "缺布局键 {k}: {keys:?}");
        }
        let gate = ops
            .wants()
            .iter()
            .find(|w| w.key == "mlp.experts.gate_proj")
            .unwrap();
        assert_eq!(gate.shape, vec![256 * 512, 2048]);
        let gate_s = ops
            .wants()
            .iter()
            .find(|w| w.key == "mlp.experts.gate_proj.weight_scale_inv")
            .unwrap();
        assert_eq!(gate_s.shape, vec![256 * 512 / 128, 2048 / 128]);
    }

    #[test]
    fn spec_rejects_bad_topk() {
        assert!(MoeSpec::new(8, 256, 0, 512, 512, true).is_err());
        assert!(MoeSpec::new(8, 256, 257, 512, 512, true).is_err());
        assert!(MoeSpec::new(8, 256, 8, 512, 512, true).is_ok());
    }

    /// 毒化细节里是否含某子串（`TensorOps.err` 是 `Option<LazyError>`）。
    fn has_err(t: &TensorOps, needle: &str) -> bool {
        t.err.as_ref().is_some_and(|e| e.detail.contains(needle))
    }

    /// **EP 入口点的声明面校验**（2026-12-17 复核）：`rank_plan_zeroed` /
    /// `dispatch_zeroed` 原先是没有门的空壳 —— 误用不会在组装期炸，而是变成
    /// 设备侧越界写（`DispatchLayout` 算短缓冲 / rank 核 shared 表截断）。
    #[test]
    fn zeroed_route_helpers_reject_bad_declarations() {
        let ids = TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[0.0, 1.0, 0.0, 1.0]));
        let w = TensorOps::from_host(Dtype::F32, vec![4], &f32b(&[1.0, 0.5, 0.5, 0.5]));
        let ids16 = TensorOps::from_host(Dtype::F16, vec![4], &[0u8; 8]);
        // dtype 错
        let (d, o, _) = rank_plan_zeroed(&ids16, &w, 2, 4, 2);
        assert!(d.is_poisoned() && o.is_poisoned());
        assert!(has_err(&d, "F32"), "{:?}", d.err);
        // slots 不是 top_k 整倍
        let (d, _, _) = rank_plan_zeroed(&ids, &w, 2, 4, 3);
        assert!(d.is_poisoned() && has_err(&d, "整倍"), "{:?}", d.err);
        // rank 核 shared 表上限 64
        let ids66 = TensorOps::from_host(Dtype::F32, vec![66], &f32b(&vec![0.0; 66]));
        let w66 = TensorOps::from_host(Dtype::F32, vec![66], &f32b(&vec![1.0; 66]));
        let (d, _, _) = rank_plan_zeroed(&ids66, &w66, 2, 66, 2);
        assert!(d.is_poisoned() && has_err(&d, "> 64"), "{:?}", d.err);
        // dispatch_zeroed：off 形状错 ⇒ 毒化（不再直接把短 off 交给核）
        let inv = TensorOps::from_host(Dtype::U32, vec![4], &[0u8; 16]);
        let off_bad = TensorOps::from_host(Dtype::F32, vec![2], &f32b(&[0.0, 4.0]));
        let out = dispatch_zeroed(&ids, &w, &off_bad, &inv, 2, 4, 2);
        assert!(out.is_poisoned() && has_err(&out, "off"), "{:?}", out.err);
        // 合法声明不毒化
        let off_ok = TensorOps::from_host(Dtype::F32, vec![3], &f32b(&[0.0, 2.0, 4.0]));
        let out = dispatch_zeroed(&ids, &w, &off_ok, &inv, 2, 4, 2);
        assert!(!out.is_poisoned(), "{:?}", out.err);
    }

    #[test]
    fn moe_path_is_wired_but_tiny_geometry_is_blocked_loudly() {
        let m = SparseMoe::new(MoeSpec::new(8, 4, 2, 16, 16, true).unwrap(), QuantPlan::F16);
        assert!(m.wired(), "代码路径已接线");
        assert!(!m.bank_supported(), "tiny inter=16 不满足 128 块");
        let xs = TensorOps::zeros(Dtype::F16, vec![2, 8]);
        let out = m.forward(&xs, &ForwardCtx::minimal(2));
        assert_eq!(out.shape(), [2, 8]);
        assert!(out.is_poisoned());
    }

    #[test]
    fn route_declares_t_2k_and_rejects_bad_geometry() {
        let logits = TensorOps::zeros(Dtype::F32, vec![3, 256]);
        let r = route(&logits, 3, 256, 8, true);
        assert_eq!(r.shape(), [2, route_slots(3, 8)]);
        assert!(!r.is_poisoned());

        // K > E / logits 形状不符 / 非 F32 都必须响亮拒
        assert!(route(&logits, 3, 256, 257, true).is_poisoned());
        assert!(route(&logits, 4, 256, 8, true).is_poisoned());
        let f16_logits = TensorOps::zeros(Dtype::F16, vec![3, 256]);
        assert!(route(&f16_logits, 3, 256, 8, true).is_poisoned());
    }

    #[tokio::test]
    async fn gpu_routed_forward_matches_cpu_reference() {
        use crate::formats::qwen4::reference::{MoeExpert, MoeWeights};
        use crate::ple::fp8::f32_to_e4m3;
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest_f16, skip_note};

        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (h, i, e, k) = (128usize, 128usize, 4usize, 2usize);
        let spec = MoeSpec::new(h, e, k, i, i, true).unwrap();

        let f8 = |v: &[f32]| {
            let bytes: Vec<u8> = v.iter().map(|&x| f32_to_e4m3(x)).collect();
            bytes
        };
        let gate_v: Vec<f32> = (0..e * i * h)
            .map(|n| ((n as f32 * 0.013).sin() * 0.17) + 0.03)
            .collect();
        let up_v: Vec<f32> = (0..e * i * h)
            .map(|n| ((n as f32 * 0.017).cos() * 0.11) - 0.02)
            .collect();
        let down_v: Vec<f32> = (0..e * h * i)
            .map(|n| ((n as f32 * 0.011).sin() * 0.09) + 0.01)
            .collect();
        let gate_s: Vec<f32> = (0..e).map(|x| 0.7 + 0.11 * x as f32).collect();
        let up_s: Vec<f32> = (0..e).map(|x| 0.6 + 0.13 * x as f32).collect();
        let down_s: Vec<f32> = (0..e).map(|x| 0.8 + 0.07 * x as f32).collect();

        let gate = TensorOps::from_host(Dtype::F8E4M3, vec![e * i, h], &f8(&gate_v));
        let up = TensorOps::from_host(Dtype::F8E4M3, vec![e * i, h], &f8(&up_v));
        let down = TensorOps::from_host(Dtype::F8E4M3, vec![e * h, i], &f8(&down_v));
        let scale = |v: &[f32], rows: usize, cols: usize| {
            TensorOps::from_host(Dtype::F32, vec![rows, cols], &f32b(v))
        };
        let bank = ExpertBankTensors {
            gate,
            gate_scale: scale(&gate_s, e * i / 128, h / 128),
            up,
            up_scale: scale(&up_s, e * i / 128, h / 128),
            down,
            down_scale: scale(&down_s, e * h / 128, i / 128),
        };
        let router_v: Vec<f32> = (0..e * h)
            .map(|n| ((n as f32 * 0.019).cos() * 0.21) - 0.04)
            .collect();
        let router = TensorOps::from_host(Dtype::F32, vec![e, h], &f32b(&router_v));

        // CPU 真值：同一份 F16 输入 + bank 解量化。
        let deq = |w: &[f32], s: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            let f8b = f8(w);
            crate::formats::qwen4::fp8::dequant_block_fp8(&f8b, s, rows, cols, 128).unwrap()
        };
        let experts: Vec<MoeExpert> = (0..e)
            .map(|ex| MoeExpert {
                gate: deq(&gate_v[ex * i * h..(ex + 1) * i * h], &[gate_s[ex]], i, h),
                up: deq(&up_v[ex * i * h..(ex + 1) * i * h], &[up_s[ex]], i, h),
                down: deq(&down_v[ex * h * i..(ex + 1) * h * i], &[down_s[ex]], h, i),
            })
            .collect();
        let weights = MoeWeights {
            router: router_v.clone(),
            shared_gate: vec![0.0; h],
            shared: MoeExpert {
                gate: vec![0.0; i * h],
                up: vec![0.0; i * h],
                down: vec![0.0; h * i],
            },
            experts,
        };

        let mut gpu = gpu_client().await;
        for t in [1usize, 5usize] {
            let xv: Vec<f32> = (0..t * h)
                .map(|n| half::f16::from_f32(((n as f32 * 0.037).sin() * 0.9) + 0.05).to_f32())
                .collect();
            let xb: Vec<u8> = xv
                .iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect();
            let x = TensorOps::from_host(Dtype::F16, vec![t, h], &xb);
            let got = harvest_f16(&mut gpu, &routed_forward(spec, &x, &router, &bank)).await;
            let mut want = Vec::with_capacity(t * h);
            for row in xv.chunks(h) {
                want.extend(
                    crate::formats::qwen4::reference::moe_token(row, h, i, k, &weights).unwrap(),
                );
            }
            let mut max_ref = 0f32;
            let mut max_d = 0f32;
            for (g, w) in got.iter().zip(&want) {
                max_ref = max_ref.max(w.abs());
                max_d = max_d.max((g - w).abs());
            }
            let rel = max_d / max_ref.max(1e-30);
            println!("[sparse-moe] t={t} max|ref|={max_ref:.4e} max|Δ|={max_d:.4e} rel={rel:.3e}");
            assert!(rel < 3e-3, "SparseMoe t={t}: rel={rel:.3e}");
        }
        gpu.close().await.expect("gpu close");
    }

    #[tokio::test]
    async fn gpu_add_shared_uses_single_sigmoid() {
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest_f16, skip_note};
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (t, h) = (2usize, 4usize);
        let half_zeros: Vec<u8> = vec![0u8; t * h * 2];
        let one = half::f16::from_f32(1.0).to_le_bytes();
        let ones: Vec<u8> = std::iter::repeat_n(one, t * h).flatten().collect();
        let routed = TensorOps::from_host(Dtype::F16, vec![t, h], &half_zeros);
        let shared = TensorOps::from_host(Dtype::F16, vec![t, h], &ones);
        let sg = TensorOps::from_host(Dtype::F32, vec![t, 1], &f32b(&[0.0, 0.0]));
        let mut gpu = gpu_client().await;
        let got = harvest_f16(&mut gpu, &add_shared(&routed, &shared, &sg, 1, 0, t, h)).await;
        gpu.close().await.expect("gpu close");
        for (i, x) in got.iter().enumerate() {
            assert!(
                (x - 0.5).abs() < 1e-3,
                "[{i}] {x} != 0.5（双重 sigmoid 会得到 ~0.31）"
            );
        }
    }

    /// **router + shared-gate 合流逐位门**（2026-12-10）：`owl_moe_router_sg_f32`
    /// 的前 E 列必须与 `router_logits`（m≤8 走 `owl_matmul_nt_f32`）、末列必须
    /// 与 `x.matmul_nt(sg)` **逐字节相同**。
    #[tokio::test]
    async fn gpu_router_sg_logits_matches_two_calls() {
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest, skip_note};
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (h, e) = (2048usize, 256usize);
        let xv: Vec<f32> = (0..h)
            .map(|n| half::f16::from_f32(((n as f32 * 0.021).sin() * 0.8) - 0.05).to_f32())
            .collect();
        let router_v: Vec<f32> = (0..e * h)
            .map(|n| ((n as f32 * 0.019).cos() * 0.21) - 0.04)
            .collect();
        let sg_v: Vec<f32> = (0..h)
            .map(|n| ((n as f32 * 0.011).sin() * 0.3) + 0.02)
            .collect();
        let mut gpu = gpu_client().await;
        for t in [1usize, 5, 8] {
            let xb: Vec<u8> = (0..t)
                .flat_map(|k| {
                    xv.iter()
                        .map(move |v| half::f16::from_f32(*v + 0.001 * k as f32).to_le_bytes())
                })
                .flatten()
                .collect();
            let x16 = TensorOps::from_host(Dtype::F16, vec![t, h], &xb);
            let x32 = cast_f16_f32(&x16);
            let router = TensorOps::from_host(Dtype::F32, vec![e, h], &f32b(&router_v));
            let sg_w = TensorOps::from_host(Dtype::F32, vec![1, h], &f32b(&sg_v));
            let fused = router_sg_logits(&x32, &router, &sg_w);
            assert_eq!(fused.shape(), [t, e + 1]);
            let fused_v = harvest(&mut gpu, &fused).await;
            let want_r = harvest(&mut gpu, &router_logits(&x32, &router)).await;
            let want_s = harvest(&mut gpu, &x32.matmul_nt(&sg_w)).await;
            let mut bad = 0usize;
            let mut worst = 0f32;
            for row in 0..t {
                for c in 0..e {
                    let a = fused_v[row * (e + 1) + c];
                    let b = want_r[row * e + c];
                    if a.to_bits() != b.to_bits() {
                        bad += 1;
                        worst = worst.max((a - b).abs());
                    }
                }
                let a = fused_v[row * (e + 1) + e];
                let b = want_s[row];
                if a.to_bits() != b.to_bits() {
                    bad += 1;
                    worst = worst.max((a - b).abs());
                }
            }
            eprintln!(
                "[router-sg] t={t} 不同 {bad}/{} 元素, max|Δ|={worst:.3e}",
                t * (e + 1)
            );
            assert_eq!(bad, 0, "t={t}: 合流 logits 必须与两发逐位一致");
        }
        // f16 激活路径（2026-12-23 新几何：一 CTA 一列 + 4 路展开）必须与 f32 版逐位一致。
        let router = TensorOps::from_host(Dtype::F32, vec![e, h], &f32b(&router_v));
        let sg_w = TensorOps::from_host(Dtype::F32, vec![1, h], &f32b(&sg_v));
        for t in [1usize, 2, 3, 5, 8] {
            let xb: Vec<u8> = (0..t)
                .flat_map(|k| {
                    xv.iter()
                        .map(move |v| half::f16::from_f32(*v + 0.001 * k as f32).to_le_bytes())
                })
                .flatten()
                .collect();
            let x16 = TensorOps::from_host(Dtype::F16, vec![t, h], &xb);
            let x32 = cast_f16_f32(&x16);
            let got = harvest(&mut gpu, &router_sg_logits_f16(&x16, &router, &sg_w)).await;
            let want = harvest(&mut gpu, &router_sg_logits(&x32, &router, &sg_w)).await;
            let bad = got
                .iter()
                .zip(want.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(bad, 0, "router_sg_logits_f16 t={t} 与 f32 合流逐位不一致");
        }
        // T > 8 必须响亮拒（prefill 走旧两发）
        let x9 = TensorOps::from_host(Dtype::F16, vec![9, h], &vec![0u8; 9 * h * 2]);
        let x9 = cast_f16_f32(&x9);
        let router = TensorOps::from_host(Dtype::F32, vec![e, h], &f32b(&router_v));
        let sg_w = TensorOps::from_host(Dtype::F32, vec![1, h], &f32b(&sg_v));
        assert!(router_sg_logits(&x9, &router, &sg_w).is_poisoned());
        gpu.close().await.expect("gpu close");
    }

    /// `route_strided` 与旧 `route` 逐位（只挪行指针，选择/归约一字未动）。
    #[tokio::test]
    async fn gpu_route_strided_matches_plain() {
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest, skip_note};
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (t, e, k) = (5usize, 256usize, 8usize);
        let logits: Vec<f32> = (0..t * e)
            .map(|n| ((n as f32 * 0.017).sin() * 1.7) - 0.2)
            .collect();
        // 合流档：末列塞干扰值（路由不许读它）
        let mut wide = Vec::with_capacity(t * (e + 1));
        for row in 0..t {
            wide.extend_from_slice(&logits[row * e..(row + 1) * e]);
            wide.push(9.0 + row as f32);
        }
        let plain = TensorOps::from_host(Dtype::F32, vec![t, e], &f32b(&logits));
        let strided = TensorOps::from_host(Dtype::F32, vec![t, e + 1], &f32b(&wide));
        let mut gpu = gpu_client().await;
        let a = harvest(&mut gpu, &route(&plain, t, e, k, true)).await;
        let b = harvest(&mut gpu, &route_strided(&strided, t, e, e + 1, k, true)).await;
        gpu.close().await.expect("gpu close");
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "route strided [{i}] 不同");
        }
        assert!(
            route_strided(&strided, t, e, e, k, true).is_poisoned(),
            "lstride 与声明列数不符必须响亮拒"
        );
    }

    /// **前奏三合一 vs 三发链逐位门**（2026-12-13 W16）。
    ///
    /// 判据：`front_route_dispatch`（`owl_moe_front_f32`，单 CTA）写出的
    /// weights / ids / off / disp 与 `route_strided_off` + `offsets` +
    /// `dispatch` 三发链**逐位相等**（老路是 decode 前的生产口径）。
    /// 覆盖三种几何：E=256（Qwen4 生产）、E=8（无重复 expert）、E=1024（核上限）。
    ///
    /// 收割口径：两边各**一次**整块收割（`harvest` 是"只评该节点的子树"，
    /// 分片多次收割会被 slab 复用串味 —— 本门第一版就踩过，见 §12.2 的教训）。
    #[tokio::test]
    async fn gpu_moe_front_matches_three_launches() {
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest, skip_note};
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let mut gpu = gpu_client().await;
        for (e, k) in [(256usize, 8usize), (8, 2), (1024, 8)] {
            // 同一批 logits：`[1, e+1]`（末列是 shared-gate，路由不许读）
            let mut logits: Vec<f32> = (0..e)
                .map(|n| ((n as f32 * 0.017).sin() * 1.7) - 0.2)
                .collect();
            logits.push(9.0);
            let lg = TensorOps::from_host(Dtype::F32, vec![1, e + 1], &f32b(&logits));

            // 一发档：一次整块收割（`[2K | E+1 | 3K]`）
            let (wf, _idf, _offf, _dispf) = front_route_dispatch(&lg, e + 1, e, k, true);
            assert!(!wf.is_poisoned(), "front 毒化: {:?}", wf.err);
            let total = 2 * k + (e + 1) + 3 * k;
            let fv = harvest(&mut gpu, &wf.slice_view(0, vec![total])).await;

            // 三发链：routed（`[2K | E+1]`）+ disp（`[3K]`）各一次整块
            let (routed, _off3) = route_strided_off(&lg, 1, e, e + 1, k, true);
            let w3 = routed.slice_view(0, vec![k]);
            let i3 = routed.slice_view(k, vec![k]);
            let inv = TensorOps::uninit(Dtype::U32, vec![k]);
            let off3 = offsets(&i3, e, k);
            let d3 = dispatch(&i3, &w3, &off3, &inv, e, k, k);
            let rv = harvest(&mut gpu, &routed).await;
            let ov = harvest(&mut gpu, &off3).await;
            let dv = harvest(&mut gpu, &d3).await;

            let cmp = |name: &str, a: &[f32], b: &[f32]| {
                assert_eq!(a.len(), b.len(), "{name}(E={e}): 长度");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{name}[{i}] 不逐位相等（E={e}, K={k}）: front {x} vs chain {y}"
                    );
                }
            };
            cmp("weights|ids", &fv[..2 * k], &rv[..2 * k]);
            cmp("off", &fv[2 * k..2 * k + e + 1], &ov);
            cmp("disp", &fv[2 * k + e + 1..], &dv);
            eprintln!("[front] E={e} K={k}: weights/ids/off/disp 逐位相等 ✓");
        }
        // `norm_topk = 0` 的 p_total 求和树不可复现 ⇒ 必须响亮拒（不是静默改语义）
        let lg = TensorOps::from_host(Dtype::F32, vec![1, 9], &f32b(&[0.0; 9]));
        let (pw, _, _, _) = front_route_dispatch(&lg, 9, 8, 2, false);
        assert!(pw.is_poisoned(), "norm_topk=0 必须拒");
        // t > 1 ⇒ 拒（核只接单 token）
        let lg2 = TensorOps::from_host(Dtype::F32, vec![2, 9], &f32b(&[0.0; 18]));
        let (pw2, _, _, _) = front_route_dispatch(&lg2, 9, 8, 2, true);
        assert!(pw2.is_poisoned(), "t>1 必须拒");
        gpu.close().await.expect("gpu close");
    }

    /// `add_shared` 的 sg 跨步读取逐位（合流档走 `[T,E+1]` 末列）。
    #[tokio::test]
    async fn gpu_add_shared_gated_strided_matches_plain() {
        use crate::testkit::{f32b, gpu_client, gpu_enabled, harvest_f16, skip_note};
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (t, h, e) = (5usize, 256usize, 256usize);
        let hb = |seed: f32| -> Vec<u8> {
            (0..t * h)
                .flat_map(|i| {
                    half::f16::from_f32(((i as f32 * seed).sin() * 0.7) - 0.1).to_le_bytes()
                })
                .collect()
        };
        let routed = TensorOps::from_host(Dtype::F16, vec![t, h], &hb(0.017));
        let shared = TensorOps::from_host(Dtype::F16, vec![t, h], &hb(0.031));
        let sg_v: Vec<f32> = (0..t).map(|i| (i as f32 - 1.5) * 1.7).collect();
        let sg_plain = TensorOps::from_host(Dtype::F32, vec![t, 1], &f32b(&sg_v));
        let mut wide = vec![0f32; t * (e + 1)];
        for row in 0..t {
            for c in 0..e {
                wide[row * (e + 1) + c] = 7.0 + c as f32; // 干扰列
            }
            wide[row * (e + 1) + e] = sg_v[row];
        }
        let sg_wide = TensorOps::from_host(Dtype::F32, vec![t, e + 1], &f32b(&wide));
        let mut gpu = gpu_client().await;
        let a = harvest_f16(
            &mut gpu,
            &add_shared(&routed, &shared, &sg_plain, 1, 0, t, h),
        )
        .await;
        let b = harvest_f16(
            &mut gpu,
            &add_shared(&routed, &shared, &sg_wide, e + 1, e, t, h),
        )
        .await;
        gpu.close().await.expect("gpu close");
        let bad = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| {
                half::f16::from_f32(**x).to_bits() != half::f16::from_f32(**y).to_bits()
            })
            .count();
        assert_eq!(bad, 0, "跨步 sg 读取必须与连续档逐位一致");
        assert!(
            add_shared(&routed, &shared, &sg_wide, e + 1, e + 1, t, h).is_poisoned(),
            "col >= stride 必须响亮拒"
        );
    }

    /// 融合收尾 `add_shared` 与旧四节点链**逐位一致**（t>16 路径）
    #[owl_test(gpu)]
    async fn add_shared_gated_matches_chain() {
        use crate::testkit::{f32b, gpu_client, harvest_f16};
        for h in [2048usize, 4usize] {
            let t = 3usize;
            let hb = |seed: f32| -> Vec<u8> {
                (0..t * h)
                    .flat_map(|i| {
                        let v = ((i as f32 + seed) * 0.013).sin() * 2.5;
                        half::f16::from_f32(v).to_le_bytes()
                    })
                    .collect()
            };
            let routed = TensorOps::from_host(Dtype::F16, vec![t, h], &hb(1.0));
            let shared = TensorOps::from_host(Dtype::F16, vec![t, h], &hb(2.0));
            let sg = TensorOps::from_host(Dtype::F32, vec![t, 1], &f32b(&[0.7, -1.3, 2.1]));
            let chain = {
                let sg16 = cast_f32_f16(&sg).reshape(vec![t]);
                let gate = TensorOps::call(SemanticKernel::HeadGateExpand)
                    .arg(&sg16)
                    .arg_usize(t * h)
                    .arg_usize(h)
                    .with_shape(Dtype::F16, vec![t, h]);
                let gated = TensorOps::call(SemanticKernel::GateMul)
                    .arg(&gate)
                    .arg(&shared)
                    .arg_usize(t * h)
                    .with_shape(Dtype::F16, vec![t, h]);
                routed.add(&gated)
            };
            let fused = add_shared(&routed, &shared, &sg, 1, 0, t, h);
            let mut gpu = gpu_client().await;
            let a = harvest_f16(&mut gpu, &chain).await;
            let b = harvest_f16(&mut gpu, &fused).await;
            assert_eq!(a, b, "add_shared 融合与四节点链不逐位一致 (h={h})");
            gpu.close().await.expect("gpu close");
        }
    }

    #[test]
    fn dispatch_pipeline_declares_shapes() {
        let (t, k, e) = (5usize, 4usize, 8usize);
        let n = t * k;
        let ids = TensorOps::zeros(Dtype::F32, vec![n]);
        let w = TensorOps::zeros(Dtype::F32, vec![n]);
        let off = offsets(&ids, e, n);
        assert_eq!(off.shape(), [e + 1]);
        assert!(!off.is_poisoned());

        let inv = TensorOps::uninit(Dtype::U32, vec![n]);
        let disp = dispatch(&ids, &w, &off, &inv, e, n, k);
        let layout = DispatchLayout::new(t, k);
        assert_eq!(disp.shape(), [layout.len()]);
        assert_eq!(layout.token_off(), 0);
        assert_eq!(layout.weight_off(), n);
        assert_eq!(layout.pos_off(), 2 * n);
        assert!(!disp.is_poisoned());

        let ye = TensorOps::zeros(Dtype::F32, vec![n, 16]);
        let y = combine(&ye, &disp, t, k, 16);
        assert_eq!(y.shape(), [t, 16]);
        assert!(!y.is_poisoned());

        // slots 不整除 top_k ⇒ 拒
        let inv = TensorOps::uninit(Dtype::U32, vec![n]);
        assert!(dispatch(&ids, &w, &off, &inv, e, n, 3).is_poisoned());
    }
}

#[cfg(test)]
mod bench_router_sg {
    //! 微基准（2026-12-10）：`router + shared-gate` 合流 vs 两发 `matmul_nt`。
    //! 服务端 decode 有 ±8% 邻卡噪声 ⇒ 这一刀的判据用设备侧重复计时。
    use super::*;
    use crate::testkit::{f32b, gpu_client, gpu_enabled, skip_note};

    #[tokio::test]
    async fn bench_router_sg_vs_two_calls() {
        if !gpu_enabled() {
            skip_note();
            return;
        }
        let (h, e) = (2048usize, 256usize);
        let router_v: Vec<f32> = (0..e * h)
            .map(|n| ((n as f32 * 0.019).cos() * 0.21) - 0.04)
            .collect();
        let sg_v: Vec<f32> = (0..h)
            .map(|n| ((n as f32 * 0.011).sin() * 0.3) + 0.02)
            .collect();
        let mut gpu = gpu_client().await;
        for t in [1usize, 5] {
            let xb: Vec<u8> = vec![0u8; t * h * 2];
            let x16 = TensorOps::from_host(Dtype::F16, vec![t, h], &xb);
            let x32 = cast_f16_f32(&x16);
            let router = TensorOps::from_host(Dtype::F32, vec![e, h], &f32b(&router_v));
            let sg_w = TensorOps::from_host(Dtype::F32, vec![1, h], &f32b(&sg_v));
            // A：40 层两发（router 求和 / sg 求和）
            let mut r_sum: Option<TensorOps> = None;
            let mut s_sum: Option<TensorOps> = None;
            for _ in 0..40 {
                let r = router_logits(&x32, &router);
                let sg = x32.matmul_nt(&sg_w);
                r_sum = Some(match r_sum {
                    Some(a) => a.add(&r),
                    None => r,
                });
                s_sum = Some(match s_sum {
                    Some(a) => a.add(&sg),
                    None => sg,
                });
            }
            // B：40 层合流
            let mut f_sum: Option<TensorOps> = None;
            for _ in 0..40 {
                let f = router_sg_logits(&x32, &router, &sg_w);
                f_sum = Some(match f_sum {
                    Some(a) => a.add(&f),
                    None => f,
                });
            }
            let (r_sum, s_sum, f_sum) = (r_sum.unwrap(), s_sum.unwrap(), f_sum.unwrap());
            // 预热
            let _ = crate::interpreters::eval_ops(f_sum.step(), &mut gpu)
                .await
                .expect("eval");
            let t0 = std::time::Instant::now();
            let _ = crate::interpreters::eval_ops(r_sum.step(), &mut gpu)
                .await
                .expect("eval");
            let _ = crate::interpreters::eval_ops(s_sum.step(), &mut gpu)
                .await
                .expect("eval");
            let d_two = t0.elapsed();
            let t0 = std::time::Instant::now();
            let _ = crate::interpreters::eval_ops(f_sum.step(), &mut gpu)
                .await
                .expect("eval");
            let d_fused = t0.elapsed();
            eprintln!(
                "[bench-router-sg] t={t} 40 层 两发={:.3} ms / 合流={:.3} ms ⇒ {:+.1}%",
                d_two.as_secs_f64() * 1e3,
                d_fused.as_secs_f64() * 1e3,
                (d_two.as_secs_f64() / d_fused.as_secs_f64() - 1.0) * 100.0
            );
        }
        gpu.close().await.expect("gpu close");
    }
}
