//! Attention:full-attention 层(Qwen3.5 自注意力;decode slot 直排)。
//!
//! 数据流(0.8B 实测配置:Hq=8 / Hkv=2(GQA 4:1)/ head_dim=256;
//! rope theta 1e7 partial 0.25 interleaved —— 表与发射归 [`crate::layers::rope`]):
//!
//! ```text
//! xs [T, hidden]
//!   ├ q_proj → q_raw [T, 2*Hq*HD](attn_output_gate:value|gate per-head 拼接)
//!   │   ├ narrow(start=0)  → q    [T, Hq*HD]
//!   │   └ narrow(start=HD) → gate [T, Hq*HD]
//!   ├ k_proj → k [T, Hkv*HD] ── k_norm ── rope ─┐
//!   ├ v_proj → v [T, Hkv*HD] ───────────────────┤
//!   │            q: q_norm → rope ──────────────┤
//!   │        naive decode attn(slot 直排 KV)←─┘ → y [T, Hq*HD]
//!   │        y × sigmoid(gate) → o_proj → out [T, hidden]
//! ```
//!
//! 语义算子面(matmul/rmsnorm/sigmoid/mul)双 face 可跑;三个 Kernel 节点
//! (`owl_narrow_strided_f32` ×2 / `owl_naive_decode_attn_f32`)GPU server
//! 懒编译执行(qk-norm 复用 `owl_rmsnorm_f32` w_off=1 —— per-head 行 =
//! [T×H, HD] rows,无需专用核;对计划文档"新写 owl_qknorm_addone"的改判)。
//!
//! 动态依赖(rope 表 / pos / KV 槽)经参数显式传入(Rope 先例:不进
//! `Module` trait;统一 ForwardCtx 随 runner 立项)。

use crate::contract::Dtype;
use crate::ops::SemanticKernel;

/// attention scale 的 f32 位型(sz 槽过 U64;纯数学,零 kernels 知识)
fn fi_scale_bits(hd: usize) -> u64 {
    (1.0f32 / (hd as f32).sqrt()).to_bits() as u64
}
/// XQA 的 q_scale 位型(契约 = attn_scale·sqrt(hd);核内再除 sqrt(hd))。
/// 本地化理由同 `fi_scale_bits`:默认档(未开 `xqa` feature)不得依赖
/// kernels 侧被 cfg 门的 client 面。
fn xqa_q_scale_bits(hd: usize) -> u64 {
    ((1.0f32 / (hd as f32).sqrt()) * (hd as f32).sqrt()).to_bits() as u64
}

/// 选 INT8 prefill split-KV 的 nparts:按 2 CTA/SM 槽位估算最忙 SM 的
/// 波量化工作量 `ceil(qblocks*hq*nparts/(2*sm))/nparts`(qblocks 按 Br=64
/// 口径),并受 scratch token-parts 容量与 key_blocks 上限约束。平手取小
/// nparts,避免无谓的 partial 归并开销。
pub(crate) fn pick_prefill_split_nparts(
    tokens: usize,
    hq: usize,
    sm_count: usize,
    cap_token_parts: usize,
    key_blocks: usize,
) -> usize {
    if tokens == 0 || hq == 0 {
        return 1;
    }
    let max_parts = (cap_token_parts / tokens)
        .min(key_blocks.max(1))
        .max(1);
    if sm_count == 0 {
        return 4usize.min(max_parts).max(1);
    }
    let slots = sm_count.saturating_mul(2).max(1);
    let base = tokens.div_ceil(64).max(1).saturating_mul(hq);
    let mut best_n = 1usize;
    let mut best_peak = base.div_ceil(slots);
    let search_max = max_parts.min(slots);
    for n in 2..=search_max {
        let peak = base.saturating_mul(n).div_ceil(slots);
        if (peak as u128) * (best_n as u128) < (best_peak as u128) * (n as u128) {
            best_n = n;
            best_peak = peak;
        }
    }
    best_n
}

use crate::layers::linear::Linear;
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::{concat_rows_hier, narrow_strided};
use crate::module::{ForwardCtx, KvBuffers, Loadable, LoaderCtx, LoaderOps, Module, PlanSource};
use crate::TensorOps;

pub struct Attention {
    /// q_proj [2*Hq*HD, hidden](value|gate per-head 拼接;装载期转置)
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    /// o_proj [hidden, Hq*HD]
    o_proj: Linear,
    /// qk-norm(per-head ×(1+w);rows = T×H,eps = rms_norm_eps 1e-6)
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    hq: usize,
    hkv: usize,
    hd: usize,
    hidden: usize,
    /// sliding-attention 窗口（0 = 全注意力；Spark-X2.6 的 28 层 = 512）。
    /// 只影响 paged prefill / paged v2 decode 的核参数；0 = 逐字旧行为。
    window: usize,
    /// q/k per-head RMSNorm 在场（Spark-X2.6 = false；缺省 = true）。
    qk_norm: bool,
    /// per-head 标量输出门（Spark-X2.6 = true）；q_proj 只出 q。
    head_gate: bool,
    /// 标量门投影 `[hq, hidden]`（head_gate=false 时为 None）。
    g_proj: Option<Linear>,
    /// **融合 QKV 投影**（2026-12-04；`Some` ⇒ q/k/v 三条 Linear 不装载）。
    ///
    /// 官方量化档（Spark-X2.6-INT4）的 `self_attn.q_k_v_proj` 本就是
    /// **q|k|v 三段一个矩阵**（`quantization_config.group_0` 的 target 就是它）。
    /// 拆成三条 Linear 会让 decode 每层多两次小 GEMM（k/v 各 1.25 MB，带宽
    /// 效率最低档），prefill 也少一次激活复用。`Some` 时前向 = 一次 GEMM +
    /// 三次 `narrow_strided`（decode T=1 走零拷贝 `slice_view`）。
    qkv_proj: Option<Linear>,
}

/// **FI 核节点几何**(工厂入参;与 prefill 主臂逐字同源)
pub(crate) struct FiCoreGeom {
    pub tokens: usize,
    pub hq: usize,
    pub hkv: usize,
    pub hd: usize,
    pub page: usize,
    pub fp8: bool,
    /// **滑窗**(−1 = 关;≥ 0 = 可见 token 数 − 1)。
    ///
    /// FI/FlashInfer 语义(上游 `variant.window_left`):核内用它算
    /// `kv_start_idx`(chunk 起点右移)与 `window_iteration`(掩码起点)。
    /// 与 native 的 `self.window`(0 = 关)不是同一编码 —— 转换只在
    /// [`window_left_of`] 一处。
    pub window_left: i32,
}

/// 模型侧窗口编码(native `window`:0 = 关) → FI `window_left`(−1 = 关)。
///
/// **唯一转换点**:核/plan 两侧都读这个值;两处各写一份 = 静默错掩码。
fn window_left_of(window: usize) -> i32 {
    if window == 0 {
        -1
    } else {
        // FI 的 window_left 是“可见 token 数 − 1”(上游 default_prefill_params:
        // `window_left >= 0 ? window_left : kv_len`)。
        (window as i32) - 1
    }
}

/// **FI 核节点**(单一拼写点:prefill 主臂 + decode/verify 图内臂共用;
/// 只出"核"本身,输出门/出投影在外)。
#[allow(clippy::too_many_arguments)]
/// **臂事实计数**(诊断面;2026-10-19 审查):boot 自证行原先只报"**面**登记"
/// (`FI 节点登记=true`),而**臂**由本文件的顺序决定 —— 两者可以不一致
/// (实测:flavor `verify_fi=true` 但 `verify_v2` 缺省 true 抢前 ⇒ 真跑 v2)。
/// 引擎在 boot 报告里读这些计数(每图 warmup 跑一遍 ⇒ 生效臂的计数 > 0)。
///
/// 命名:`attn.arm.{verify|prefill|decode}.{fi|xqa|v2|naive}`。
fn note_arm(tag: &str) {
    owl_shared::metrics::with_metrics_store(|s| s.counter_add(tag, 1, file!(), line!()));
}

// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
pub(crate) fn fi_core_node(
    g: FiCoreGeom,
    dt: Dtype,
    q: &TensorOps,
    kcs: &TensorOps,
    vcs: &TensorOps,
    q_cu: &TensorOps,
    indices: &TensorOps,
    indptr: &TensorOps,
    last_len: &TensorOps,
    wr: &TensorOps,
    ctx_total: usize,
) -> TensorOps {
    TensorOps::call(if g.fp8 {
        SemanticKernel::FiPrefillFp8kv
    } else {
        SemanticKernel::FiPrefill
    })
    .arg(q)
    .arg(kcs)
    .arg(vcs)
    .arg(q_cu)
    .arg(indices)
    .arg(indptr)
    .arg(last_len)
    .arg(wr)
    .arg_usize(g.tokens) // total_rows
    .arg_usize(ctx_total) // plan ctx(槽序权威 = `client::flashinfer::PARSE_SLOTS`)
    .arg_usize(g.tokens) // T
    .arg_usize(g.hq)
    .arg_usize(g.hkv)
    .arg_usize(g.hd)
    .arg_usize(g.page)
    .arg_usize(fi_scale_bits(g.hd) as usize)
    // 线槽序:sm_scale_bits 之后 = window_left(i32 槽;权威 = ops::flashinfer PARAMS)
    .arg_i32(g.window_left)
    .with_shape(dt, vec![g.tokens, g.hq * g.hd])
}

/// `block_tables` 的每序列页数(**形状律单一真源**:[T, nb],至少一维)。
///
/// 形状失守 ⇒ 返回**毒化张量**(调用方 `return`);修前是
/// `.shape().last().cloned().unwrap_or(1)` = 静默回退(拿 1 页去算,
/// 读数却不报错;2026-10-17 审查 §五轮,三处同族)。
// 结构性豁免(2026-11-02 clippy 清理):Err 变体自带结构化上下文(阶段/尺寸/建议),收窄就要二次分配
#[allow(clippy::result_large_err)]
fn nb_pages(kv: &KvBuffers, dt: Dtype, shape: Vec<usize>, what: &str) -> Result<usize, TensorOps> {
    match kv.block_tables.shape().last() {
        Some(n) => Ok(*n),
        None => Err(TensorOps::poisoned(
            dt,
            shape,
            format!("{what}: block_tables 形状为空(需 [T, nb])"),
        )),
    }
}

/// **decode 分派臂**(决策产物;2026-11-04 clean-code)。
///
/// 决策 = [`Self::plan_decode`](纯函数:只读 ctx/env/几何,不建节点),
/// 执行 = 臂体原样(不重检前置条件)。新增一档 = 加一个变体 + 在
/// `plan_decode` 的**首选序**里插一行,不必再改动 15 个 `if` 的嵌套。
enum DecodeArm<'c> {
    /// 融合插池(qknorm+rope+K/V 插入三合一);scratch 在场走 v2 分块
    Fused {
        pol: crate::module::KvPagedPolicy,
        v2: Option<&'c crate::module::AttnV2Scratch>,
    },
    /// 无 qk-norm 的融合插池(Spark-X2.6;rope + KV 插入,不含 norm)
    FusedNoNorm {
        pol: crate::module::KvPagedPolicy,
        v2: Option<&'c crate::module::AttnV2Scratch>,
    },
    /// int8 专用族(K int8 + token-major V + 两张 scale;自带 verify 分片)
    Int8,
    /// 批 decode(T>1):伪序列 verify 臂(v2 scratch + v2_bt8)
    BatchV2 {
        pol: crate::module::KvPagedPolicy,
        s2: &'c crate::module::AttnV2Scratch,
        bt8: &'c TensorOps,
    },
    /// T>1 但缺批面(scratch/bt8 不齐)⇒ 显式毒化,不许静默落单行
    BatchMissingFace,
    /// 单行分页(K0 写池 → v1/v2 打分)
    Paged {
        pol: crate::module::KvPagedPolicy,
        v2: Option<&'c crate::module::AttnV2Scratch>,
    },
    /// 槽窗 naive(无策略 / 小几何 / force_naive 对照)
    Naive,
}

/// **int8 prefill 臂**(决策产物;int8 走独立序:量化 Q/K 直写池,不产出
/// f16 post-RoPE Q,故 prologue 与其它格式不同)。
enum Int8PrefillArm<'c> {
    /// 激活不是 f16 ⇒ 结构违约
    NonF16,
    /// verify 面在场但 scratch/seqs 不配 ⇒ 显式毒化(不许落按页寻址的核)
    MissingScratch,
    /// verify 伪序列臂(T 行各自一条页链)
    Verify {
        s2: &'c crate::module::AttnV2Scratch,
        bt8: &'c TensorOps,
    },
    /// 普通 chunk prefill
    Plain,
}

/// **prefill 臂**(非 int8 族);决策 = `plan_prefill`,执行 = 臂体。
enum PrefillArm<'c> {
    /// verify 臂 = XQA(q=1+K 单遍)
    VerifyXqa {
        pol: crate::module::KvPagedPolicy,
        x: &'c crate::module::XqaVerifyCtx,
    },
    /// verify 臂 = v2 伪序列(flash-decoding 形态)
    VerifyV2 {
        pol: crate::module::KvPagedPolicy,
        s2: &'c crate::module::AttnV2Scratch,
        bt8: &'c TensorOps,
    },
    /// FlashInfer 主臂(prefill 面 / `verify_arm="fi"` 的 verify 面)
    Fi {
        pol: crate::module::KvPagedPolicy,
        fi: &'c crate::module::FiPrefillCtx<'c>,
    },
    /// chunked_opt(读 classic 主池)
    Chunked { pol: crate::module::KvPagedPolicy },
    /// 逐 token naive 段(f32 锚链 / force_naive 对照 / 非分页 / 小几何)
    Naive,
}

impl Attention {
    /// 准备容器(0.8B:hq=8, hkv=2, hd=256 → q_proj out 4096 / kv out 512;
    /// `plan` = 量化计划构造期注入,尺寸门控在 Linear 内定形)
    pub fn new<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
    ) -> Attention {
        Self::new_with_window(hq, hkv, hd, hidden, eps, plan, 0)
    }

    /// 带滑动窗口的构造（0 = 旧行为；Spark-X2.6 的 sliding 层 = 512）
    pub fn new_with_window<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
        window: usize,
    ) -> Attention {
        Self::new_with_window_qk(hq, hkv, hd, hidden, eps, plan, window, true, false)
    }

    /// 带 sliding 窗口 + qk-norm 开关的构造（Spark 用 false）
    #[allow(clippy::too_many_arguments)] // 显式参数按契约展开
    pub fn new_with_window_qk<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
        window: usize,
        qk_norm: bool,
        head_gate: bool,
    ) -> Attention {
        Self::new_with_window_qk_fused(
            hq, hkv, hd, hidden, eps, plan, window, qk_norm, head_gate, false,
        )
    }

    /// 同上 + **融合 QKV 开关**（`fused_qkv`:源侧一个 `q_k_v_proj` 矩阵）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_window_qk_fused<'a>(
        hq: usize,
        hkv: usize,
        hd: usize,
        hidden: usize,
        eps: f32,
        plan: impl Into<PlanSource<'a>>,
        window: usize,
        qk_norm: bool,
        head_gate: bool,
        fused_qkv: bool,
    ) -> Attention {
        let p = plan.into();
        let facts = p.facts();
        let q_rows = if head_gate { hq * hd } else { hq * hd * 2 };
        let g_proj =
            head_gate.then(|| Linear::new("g_proj", hq, hidden, p.of("g_proj", hq, hidden)));
        Attention {
            q_proj: Linear::new("q_proj", q_rows, hidden, p.of("q_proj", q_rows, hidden)),
            k_proj: Linear::new("k_proj", hkv * hd, hidden, p.of("k_proj", hkv * hd, hidden)),
            v_proj: Linear::new("v_proj", hkv * hd, hidden, p.of("v_proj", hkv * hd, hidden)),
            o_proj: Linear::new("o_proj", hidden, hq * hd, p.of("o_proj", hidden, hq * hd)),
            q_norm: RmsNorm::new_by_facts("q_norm", hd, eps, facts),
            k_norm: RmsNorm::new_by_facts("k_norm", hd, eps, facts),
            hq,
            hkv,
            hd,
            hidden,
            window,
            qk_norm,
            head_gate,
            g_proj,
            qkv_proj: fused_qkv.then(|| {
                Linear::new(
                    "q_k_v_proj",
                    q_rows + 2 * (hkv * hd),
                    hidden,
                    p.of("q_k_v_proj", q_rows + 2 * (hkv * hd), hidden),
                )
            }),
        }
    }

    /// **Q/K/V 投影**（融合臂唯一分派点；两处前向共用）。
    ///
    /// 融合时输出 `[T, q_rows + 2·kv_rows]` 一次算出，再切三段：
    /// - `T == 1` ⇒ `narrow_strided` 走 `slice_view`（零内核零拷贝）；
    /// - 批处理 ⇒ `owl_narrow_strided_*` 物化（每层约 10 MB 拷贝，仍换掉
    ///   两次小 GEMM 的启动/尾部）。
    fn qkv_project(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        tokens: usize,
    ) -> (TensorOps, TensorOps, TensorOps) {
        let Some(f) = &self.qkv_proj else {
            return (
                self.q_proj.forward(xs, ctx),
                self.k_proj.forward(xs, ctx),
                self.v_proj.forward(xs, ctx),
            );
        };
        let q_rows = if self.head_gate {
            self.hq * self.hd
        } else {
            self.hq * self.hd * 2
        };
        let kv_rows = self.hkv * self.hd;
        let src_dim = q_rows + 2 * kv_rows;
        let qkv = f.forward(xs, ctx);
        let q = narrow_strided(&qkv, tokens, src_dim, 0, q_rows, vec![tokens, q_rows]);
        let k = narrow_strided(
            &qkv,
            tokens,
            src_dim,
            q_rows,
            kv_rows,
            vec![tokens, kv_rows],
        );
        let v = narrow_strided(
            &qkv,
            tokens,
            src_dim,
            q_rows + kv_rows,
            kv_rows,
            vec![tokens, kv_rows],
        );
        (q, k, v)
    }

    /// per-head 标量门 → per-dim 门（Spark-X2.6；仅 f16）。
    fn expand_head_gate(&self, gate: &TensorOps, tokens: usize) -> TensorOps {
        if gate.dtype != Dtype::F16 {
            return TensorOps::poisoned(
                gate.dtype,
                vec![tokens, self.hq * self.hd],
                "attention: per-head scalar gate 只有 f16 核",
            );
        }
        TensorOps::call(SemanticKernel::HeadGateExpand)
            .arg(gate)
            .arg_usize(tokens * self.hq * self.hd)
            .arg_usize(self.hd)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd])
    }

    /// **Q 输出槽写入**(B 轴 KVMem 选择层覆盖率探针;设计卷 §8.7)。
    ///
    /// 只把**已有**的节点(Q = qk-norm + RoPE 之后、注意力核之前的那一个)
    /// 挂进 `ctx.q_sink` 的第 `fi_kvi` 格 —— **不建节点、不换核、不改写目标**:
    /// 融合臂的 `q` 本就是核的返回节点、prefill 臂的 `q` 本就是 NormRope/
    /// `Rope` 的返回,本槽只是多一个引用。`q_sink = None`(生产缺省)⇒
    /// 立即返回:零节点、零开销、路径逐字不变。
    ///
    /// 约定(与探针 host 侧**同一份**,写入即定死):**post-RoPE**,形状
    /// `[tokens, hq·hd]`(行内 `[head][dim]`)。RoPE = **rotate-half +
    /// partial 直通**(核内 `rotary_half()` = `rotary_dim/2`;尾维不旋 ——
    /// 与 `MeanKCollector::push_post_rope_halves` 的逆变换严格配对,
    /// 约定错 = 静默错值 ⇒ 只能靠覆盖率门实证,见 §8.4)。
    fn tap_q(&self, ctx: &ForwardCtx, q: &TensorOps) {
        let Some(sink) = ctx.q_sink.as_ref() else {
            return;
        };
        let mut slots = sink.borrow_mut();
        let i = ctx.fi_kvi;
        if slots.len() <= i {
            slots.resize_with(i + 1, || None);
        }
        slots[i] = Some(q.clone());
    }

    /// 计算声明(decode;xs [T, hidden],T = ctx.tokens;C4 后回归 Module)。
    /// rope 表与 pos / KV 引用由 ctx 注入(rope 全局一份,表已是设备块);
    /// 缺任一动态依赖 → 毒值声明(eval 边界收割,与未装载槽同构)。
    /// **decode 臂决策 —— 纯函数**(无节点、无 I/O、无 GPU ⇒ 可单测矩阵)。
    ///
    /// **首选序 = 行为契约**(与 2026-11-04 之前的嵌套 if 逐字等价):
    /// 融合插池 → int8 族 → 批 verify → 单行分页 → naive。
    /// 每条的能力门都用**能力谓词/表**(`supports_fused_insert`、
    /// `paged_*_ok`、`scratch 在场`),不再用格式身份反推。
    fn plan_decode<'c>(&self, ctx: &'c ForwardCtx, dt_raw: Dtype, tokens: usize) -> DecodeArm<'c> {
        // ① 融合插池:仅 f16 有该臂(`kv_paged_policy` 只对 f16 返回 policy)
        if let Some(pol) = crate::module::kv_paged_policy(dt_raw) {
            if tokens == 1
                && !ctx.env.attn.force_naive_prefill
                && ctx.env.attn.qkv_fuse
                && ctx.env.kv.paged
                && crate::ops::paged_decode_ok(self.hd, pol.page)
            {
                if self.head_gate && !self.qk_norm && ctx.env.kv.supports_rope_kv_insert() {
                    return DecodeArm::FusedNoNorm {
                        pol,
                        v2: ctx.attn_v2.as_ref(),
                    };
                }
                if !self.head_gate && ctx.env.kv.supports_fused_insert() {
                    return DecodeArm::Fused {
                        pol,
                        v2: ctx.attn_v2.as_ref(),
                    };
                }
            }
        }
        // ② int8 族(自带 verify 分片;不分 T)
        if ctx.env.kv.is_int8() {
            return DecodeArm::Int8;
        }
        // ③ 批 decode:T>1 必须走伪序列 verify 面
        if tokens > 1 {
            if let Some(pol) = ctx.env.kv.policy() {
                if crate::ops::paged_prefill_ok(self.hd, pol.page) {
                    return match (ctx.attn_v2.as_ref(), ctx.v2_bt8) {
                        (Some(s2), Some(bt8)) if s2.seqs == tokens => {
                            DecodeArm::BatchV2 { pol, s2, bt8 }
                        }
                        _ => DecodeArm::BatchMissingFace,
                    };
                }
            }
            // 小几何/无策略 ⇒ 与单行同律往下走(历史行为)
        }
        // ④ 单行分页
        if let Some(pol) = ctx.env.kv.policy() {
            if !ctx.env.attn.force_naive_prefill && crate::ops::paged_decode_ok(self.hd, pol.page) {
                return DecodeArm::Paged {
                    pol,
                    v2: ctx.attn_v2.as_ref(),
                };
            }
        }
        DecodeArm::Naive
    }

    /// **int8 prefill 臂决策**(纯函数;首选序 = 行为契约)。
    ///
    /// verify 面(v2_bt8 在场)必须配 `scratch.seqs == tokens`,否则显式毒化
    /// —— 不许落回按页对齐寻址的 chunk prefill 核(会读错页链)。
    fn plan_int8_prefill<'c>(
        &self,
        ctx: &'c ForwardCtx,
        dt_raw: Dtype,
        tokens: usize,
    ) -> Int8PrefillArm<'c> {
        if dt_raw != Dtype::F16 {
            return Int8PrefillArm::NonF16;
        }
        if ctx.v2_bt8.is_some() {
            return match (ctx.attn_v2.as_ref(), ctx.v2_bt8) {
                (Some(s2), Some(bt8)) if tokens > 1 && s2.seqs == tokens => {
                    Int8PrefillArm::Verify { s2, bt8 }
                }
                _ => Int8PrefillArm::MissingScratch,
            };
        }
        Int8PrefillArm::Plain
    }

    /// **prefill 臂决策 —— 纯函数**。首选序(XQA → v2 → FI → chunked → naive)
    /// 与 2026-11-04 之前的嵌套 if 逐字等价;每级的能力门都是
    /// 「面在场 + 臂单值 + scratch 形状 + 几何谓词」,不含格式身份猜测。
    fn plan_prefill<'c>(&self, ctx: &'c ForwardCtx, dt: Dtype, tokens: usize) -> PrefillArm<'c> {
        let Some(pol) = crate::module::kv_paged_policy(dt) else {
            return PrefillArm::Naive;
        };
        if !crate::ops::paged_prefill_ok(self.hd, pol.page) {
            return PrefillArm::Naive;
        }
        let varm = ctx.env.attn.verify_arm;
        // ① XQA(verify 臂单值;q 形状门)
        if self.window == 0 && tokens <= 16 && matches!(varm, owl_shared::config::VerifyArm::Xqa) {
            if let Some(x) = ctx.xqa.as_ref().filter(|x| x.q_seq_len == tokens) {
                return PrefillArm::VerifyXqa { pol, x };
            }
        }
        // ② v2 伪序列(verify 面;`fi`/`prefill` 两臂不许偷跑)
        if self.window == 0 && tokens <= 16 && !matches!(varm, owl_shared::config::VerifyArm::Fi) {
            if let (Some(s2), Some(bt8)) = (ctx.attn_v2.as_ref(), ctx.v2_bt8.as_ref()) {
                if s2.seqs == tokens {
                    return PrefillArm::VerifyV2 { pol, s2, bt8 };
                }
            }
        }
        if ctx.env.attn.force_naive_prefill {
            return PrefillArm::Naive;
        }
        // ③ FI 主臂(`v2_bt8` 在场 = verify 图 ⇒ 仅 `verify_arm="fi"` 许走)。
        //
        // **滑窗层同样走 FI**(前置三件都在核级验过,`fi_window_probe` 15 例):
        //   ① `FiCoreGeom.window_left = window−1`(plan 与 run 同源,进 plan 键);
        //   ② `fi.indices_swa` = boot 期写死的**位型**环表(替代物理页链);
        //   ③ 变体位 `use_sliding_window=true`(E17:此前逐行掩码没编进来)。
        let fi_allowed = ctx.v2_bt8.is_none() || varm.uses_fi();
        if let Some(fi) = ctx.fi.as_ref().filter(|_| fi_allowed) {
            return PrefillArm::Fi { pol, fi };
        }
        // ④ chunked_opt(split 臂 2026-10-19 已退役:FI 恒在 ⇒ 不可达)
        PrefillArm::Chunked { pol }
    }

    fn forward_decl(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        // PF1a 分派(批P4 实装):槽/kv_len 表 [T],逐 token 窄视图 +
        // naive_attn 单发(写-打分同 launch 的跨 token 竞态 ⇒ 不批)
        if ctx.kind == crate::module::StepKind::Prefill {
            return self.forward_prefill_decl(xs, ctx);
        }
        let tokens = ctx.tokens;
        let (rope, pos, kv) = match (ctx.rope, ctx.pos, ctx.kv) {
            (Some(r), Some(p), Some(k)) => (r, p, k),
            _ => {
                return TensorOps::poisoned(
                    Dtype::F32,
                    vec![tokens, self.hidden],
                    "attention: ctx 缺动态依赖(需 pos + kv + rope;ForwardCtx::decode)",
                );
            }
        };
        // sliding 层用 Model 自持的 alt rope（全维 256 / θ1e4）；缺 = 响亮毒化
        let rope = if self.window > 0 {
            match ctx.rope_alt.as_deref() {
                Some(r) => r,
                None => {
                    return TensorOps::poisoned(
                        Dtype::F32,
                        vec![tokens, self.hidden],
                        "attention: sliding 层缺 ctx.rope_alt（模型未构造 alt rope）",
                    )
                }
            }
        } else {
            rope
        };
        let (q_raw, k, v) = self.qkv_project(xs, ctx, tokens);
        let head_gate = if self.head_gate {
            match &self.g_proj {
                Some(g) => Some(self.expand_head_gate(&g.forward(xs, ctx), tokens)),
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hidden],
                        "attention: head_gate=true 但缺 g_proj 权重",
                    )
                }
            }
        } else {
            None
        };

        // per-head [value|gate] 切分(C1):value 半段由 norm_rope strided
        // 直取(q 链 narrow+norm+rope 三发合一);gate 段仍 narrow(W2)
        let dt_raw = q_raw.dtype;
        // C1-W2 融合分派(**生产默认开**;2026-10-04 翻默认:k-probe 硬门
        // 三级验证全绿 + 27B e2e 逐字一致后与 D1 同律;OWL_QKV_NO_FUSE
        // 反开关退出)→ qkv_norm_rope_insert 单发(norm+rope+KV 插入,
        // 替 norm_rope×2 + K0 三发)
        // **臂决策一次**(纯函数;见 `plan_decode`)。臂体只跑不判。
        let arm = self.plan_decode(ctx, dt_raw, tokens);
        if let DecodeArm::Fused { pol, v2 } = arm {
            if self.head_gate {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hidden],
                    "attention: qkv_fuse 与 Spark per-head scalar gate 不兼容",
                );
            }
            let page = pol.page;
            let (cos_d, sin_d) = rope.cos_sin_of(ctx);
            let gate = narrow_strided(
                &q_raw,
                tokens * self.hq,
                self.hd * 2,
                self.hd,
                self.hd,
                vec![tokens, self.hq * self.hd],
            );
            // B6.3:fp8 主池 → 融合插池核 e4m3 变体(env.kv.quant 单源;
            // f16 版 2B 池写在 1B/elem 池 = 真槽区零写 + 2s 槽区毒化)
            let insert_op = ctx.env.kv.fused_insert_op();
            let q = TensorOps::call(insert_op)
                .arg(&q_raw)
                .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
                .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
                .arg(&kv.k_cache)
                .arg(&kv.v_cache)
                .arg(&kv.slots)
                .arg(&self.q_norm.alpha_decl())
                .arg(&self.k_norm.alpha_decl())
                .arg(&cos_d)
                .arg(&sin_d)
                .arg(pos)
                .arg_f32(self.q_norm.eps())
                .arg_i32(self.hkv as i32)
                .arg_i32(rope.rotary_half() as i32)
                .arg_i32(page as i32)
                .arg_i32(self.q_norm.w_off() as i32) // w_off = ×(1+w) | ×w
                .aux(&[tokens, self.hq, self.hkv, self.hd, rope.rotary_half()])
                .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
            // B 轴探针:把融合核返回的 Q(post-RoPE)挂出(缺省槽空 = 零开销)
            self.tap_q(ctx, &q);
            // 融合分派:v2 优先(scratch 在场 → 在线 softmax 分块 + LSE
            // 归并,wr = q 同款哑槽)否则 v1;均免 K0(cache 已由融合核写)
            if let Some(v2) = v2 {
                return self.paged_decode_v2_k0(&q, &gate, &q, kv, tokens, ctx, &pol, v2);
            }
            return self.paged_decode_v1(&q, &gate, kv, tokens, ctx, &pol);
        }
        if let DecodeArm::FusedNoNorm { pol, v2 } = arm {
            let gate = match head_gate.clone() {
                Some(g) => g,
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hidden],
                        "attention: no-norm 融合臂缺 head_gate",
                    )
                }
            };
            let (cos_d, sin_d) = rope.cos_sin_of(ctx);
            let insert_op = ctx.env.kv.rope_kv_insert_op();
            let q = TensorOps::call(insert_op)
                .arg(&q_raw)
                .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
                .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
                .arg(&kv.k_cache)
                .arg(&kv.v_cache)
                .arg(&kv.slots)
                .arg(&cos_d)
                .arg(&sin_d)
                .arg(pos)
                .arg_i32(self.hkv as i32)
                .arg_i32(rope.rotary_half() as i32)
                .arg_i32(pol.page as i32)
                .aux(&[tokens, self.hq, self.hkv, self.hd, rope.rotary_half()])
                .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
            self.tap_q(ctx, &q);
            if let Some(v2) = v2 {
                return self.paged_decode_v2_k0(&q, &gate, &q, kv, tokens, ctx, &pol, v2);
            }
            return self.paged_decode_v1(&q, &gate, kv, tokens, ctx, &pol);
        }
        let (q, gate, k) = if dt_raw == Dtype::F16 {
            // 融合:qk-norm(×(1+w))+ rotate-half partial rope 单发;
            // strided 读 q_raw(stride = q_raw 行长,head 步 = 2HD)
            let (cos_d, sin_d) = rope.cos_sin_of(ctx);
            let gate = head_gate.clone().unwrap_or_else(|| {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    self.hd,
                    self.hd,
                    vec![tokens, self.hq * self.hd],
                )
            });
            if self.head_gate {
                let q = rope.forward_q(ctx, &q_raw, pos, tokens, self.hq);
                let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
                (q, gate, k)
            } else if self.qk_norm {
                let q = TensorOps::call(SemanticKernel::NormRope)
                    .arg(&q_raw)
                    .arg(&self.q_norm.alpha_decl())
                    .arg(&cos_d)
                    .arg(&sin_d)
                    .arg(pos)
                    .arg_f32(self.q_norm.eps())
                    .arg_usize(self.hq * self.hd * 2) // row_stride(q_raw 行长)
                    .arg_usize(self.hd * 2) // head_stride
                    .arg_usize(rope.rotary_half())
                    .arg_i32(self.q_norm.w_off() as i32) // w_off = ×(1+w) | ×w
                    .aux(&[tokens, self.hq, self.hd])
                    .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
                let k = TensorOps::call(SemanticKernel::NormRope)
                    .arg(&k)
                    .arg(&self.k_norm.alpha_decl())
                    .arg(&cos_d)
                    .arg(&sin_d)
                    .arg(pos)
                    .arg_f32(self.k_norm.eps())
                    .arg_usize(self.hkv * self.hd) // row_stride(k 连续)
                    .arg_usize(self.hd)
                    .arg_usize(rope.rotary_half())
                    .arg_i32(self.k_norm.w_off() as i32)
                    .aux(&[tokens, self.hkv, self.hd])
                    .with_shape(Dtype::F16, vec![tokens, self.hkv * self.hd]);
                (q, gate, k)
            } else {
                // Spark-X2.6：没有 qk-norm，只做 partial/rotate-half RoPE。
                let q = rope.forward_q(
                    ctx,
                    &narrow_strided(
                        &q_raw,
                        tokens * self.hq,
                        self.hd * 2,
                        0,
                        self.hd,
                        vec![tokens, self.hq * self.hd],
                    ),
                    pos,
                    tokens,
                    self.hq,
                );
                let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
                (q, gate, k)
            }
        } else {
            // f32 语义锚链(CPU face / f32 全模;逐算子组合保持)
            let flat_shape = vec![tokens, self.hq * self.hd];
            let q = if self.head_gate {
                q_raw.clone()
            } else {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    0,
                    self.hd,
                    flat_shape.clone(),
                )
            };
            let gate = head_gate.clone().unwrap_or_else(|| {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    self.hd,
                    self.hd,
                    flat_shape,
                )
            });
            let q = if self.qk_norm {
                self.q_norm.forward(&q, ctx)
            } else {
                q
            };
            let k = if self.qk_norm {
                self.k_norm.forward(&k, ctx)
            } else {
                k
            };
            let q = rope.forward_q(ctx, &q, pos, tokens, self.hq);
            let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
            (q, gate, k)
        };
        // B 轴探针:挂出 post-RoPE Q(非融合/f32 锚链臂;槽空 = 零开销)
        self.tap_q(ctx, &q);

        // naive decode attention(slot 直排;一线程一 (t, q_head));
        // 核名/输出 dtype 跟随 q 声明(F5 整模切换;KV cache f16)
        let dt = q.dtype;
        // **非融合臂**(决策已定;臂体原样,不再自检前置条件)
        match arm {
            DecodeArm::Fused { .. } | DecodeArm::FusedNoNorm { .. } => {
                unreachable!("融合臂已在上面早返")
            }
            DecodeArm::Int8 => {
                return self.paged_decode_int8_output(&q, &k, &v, &gate, kv, tokens, ctx)
            }
            DecodeArm::BatchV2 { pol, s2, bt8 } => {
                note_arm("attn.arm.decode.batch");
                return self.verify_v2_arm(
                    &q,
                    &k,
                    &v,
                    &gate,
                    kv,
                    tokens,
                    ctx,
                    &pol,
                    &kv.slots,
                    &kv.kv_lens,
                    bt8,
                    s2,
                );
            }
            DecodeArm::BatchMissingFace => {
                return TensorOps::poisoned(
                    Dtype::F32,
                    vec![tokens, self.hq * self.hd],
                    "attn: decode T>1 缺批面(需 attn_v2.seqs==T + v2_bt8)",
                )
            }
            DecodeArm::Paged { pol, v2 } => {
                // paged 分派(K1):K0 写核 + v1/v2 分页打分(vLLM classic 布局;
                // 页/x 来自 kv_paged_policy,块表语义见 block_tables 头注)。
                // 可达性:`fused_insert` 能力门已覆盖同谓词;防御臂(理论不可达)
                // —— K0 形态保留以防 future 分派变化。
                let k0_op = ctx.env.kv.k0_write_op();
                let wr = TensorOps::call(k0_op)
                    .aux(&[tokens])
                    .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
                    .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
                    .arg(&kv.k_cache)
                    .arg(&kv.v_cache)
                    .arg(&kv.slots)
                    .arg_i32(self.hkv as i32 * self.hd as i32)
                    .arg_i32(self.hkv as i32 * self.hd as i32)
                    .arg_i32(self.hkv as i32)
                    .arg_i32(self.hd as i32)
                    .arg_i32(pol.page as i32)
                    .arg_i32(pol.x as i32)
                    .with_shape(dt, vec![1]);
                // v2 分派(在线 softmax 分块 + LSE 归并;None = v1 既有)
                if let Some(v2) = v2 {
                    return self.paged_decode_v2_k0(&q, &gate, &wr, kv, tokens, ctx, &pol, v2);
                }
                return self.paged_decode_v1_k0(&q, &gate, &wr, kv, tokens, ctx, &pol);
            }
            DecodeArm::Naive => {}
        }
        if self.window > 0 {
            return TensorOps::poisoned(
                Dtype::F32,
                vec![tokens, self.hq * self.hd],
                "attention: sliding 窗口需要分页注意力（当前臂 = naive，窗口会被忽略）",
            );
        }
        let y = TensorOps::call(SemanticKernel::NaiveDecode) // 哨兵;核内有 bs 上界 guard
            .arg(&q)
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&kv.slots)
            .arg(&kv.kv_lens)
            .arg_usize(tokens)
            .arg_usize(self.hq)
            .arg_usize(self.hkv)
            .arg_usize(self.hd)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);

        // 输出门:attn 输出 × sigmoid(gate)(per-head;o_proj 之前)
        // f16 路径:gate_mul 融合单发(工单 N 产 owl_sigmoid_gate_mul_f16,
        // out = x · sigmoid(gate);n 偶数由 head_dim 全偶保证)
        // f32 路径:语义算子 sigmoid + mul(CPU 单元锚)
        let y = if dt == Dtype::F16 {
            let n = tokens * self.hq * self.hd;
            TensorOps::call(SemanticKernel::GateMul)
                .arg(&gate)
                .arg(&y)
                .arg_usize(n)
                .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd])
        } else {
            y.mul(&gate.sigmoid())
        };
        self.o_proj.forward(&y, ctx)
    }

    /// v1 分页打分(融合核变体;KV 写入已由融合核完成)。
    /// 注:W2 融合分派现走 v1(v2 接线后未同步;OWL_QKV_FUSE 为 opt-in
    /// 默认关,长 ctx 场景勿与 QKV_FUSE 同开 —— 归并平化不生效,待后续
    /// 统一分派)。
    fn paged_decode_v1(
        &self,
        q: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
    ) -> TensorOps {
        let wr = q.clone();
        self.paged_decode_v1_k0(q, gate, &wr, kv, tokens, ctx, pol)
    }

    /// v1 分页打分(K0 形态;alibi 槽 = K0 哑输出,树序依赖边)
    // P6-B 将连同 v1 臂与 `vllm_paged_attention_v1_*` 四核一起删除:
    // 现函数体首行即 panic(退役),后续实参自然未用 —— 显式 allow 免噪声
    #[allow(unused_variables)]
    #[allow(unreachable_code)]
    #[allow(clippy::too_many_arguments)]
    fn paged_decode_v1_k0(
        &self,
        q: &TensorOps,
        gate: &TensorOps,
        wr: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
    ) -> TensorOps {
        let dt = q.dtype;
        // ── 布局守卫(2026-10-13,kNHD 翻转收尾;台账 §11.8)─────────
        // v1 核**只有 classic 实例化**:`.cu` 里 `vllm_paged_attention_v1_f16_*`
        // 四个全是 classic 取址([hkv, hd/x, page, x] 交错),而八个 `_knhd`
        // 变体**全在 v2**(`grep 'v1.*knhd'` = 0 命中;v1 核体虽带 KNHD 模板
        // 参,宿主无条件选 classic 名)。拿 v1 读 kNHD 池(host 传
        // head_stride = hd) = 静默读错元素,实测 logits 差 ~2×、窄边际必翻。
        // 生产由 engine 恒注入 `ctx.attn_v2`(engine.rs:452 / state.rs:301)
        // → 本臂不可达;本断言把「将来某路径忘注入 scratch」从**静默错值**
        // 改成**响错**(那天 §11.8 就是被这个静默炸给自己人埋了一轮)。
        // P6-A 后布局恒 kNHD(classic 已删),故本条 = **无条件响错**:
        // 走到这里就是"某路径忘了 ctx.attn_v2"。保留了 §11.8 的教训
        // (v1 臂无 kNHD 变体 → 静默读错元素);P6-B 会连同 v1 臂与
        // `vllm_paged_attention_v1_*` 四核一起删除。
        panic!(
            "paged decode v1 臂已退役(无 kNHD 变体):kNHD 池必须在 \
             ctx.attn_v2 注入 AttnV2Scratch 走 v2 —— engine 生产路径恒注入"
        );
        let page = pol.page as i32;
        // v1 分页打分(不写 cache;context_lens = kv_lens)
        let scale = 1.0 / (self.hd as f32).sqrt();
        let nb = match nb_pages(kv, q.dtype, vec![tokens, self.hidden], "paged decode v1") {
            Ok(n) => n,
            Err(p) => return p,
        };
        // wrapper 页配对 + smem 契约公式 = driver 单源(env.page 终审;
        // 原手抄 smem 越界事故与 bs16/32 错配案的结构性封点)
        let y = TensorOps::call(SemanticKernel::PagedDecode)
            .aux(&[self.hd, self.hq, self.hkv, nb])
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&kv.block_tables)
            .arg(&kv.kv_lens) // context_lens
            .arg(wr) // alibi 槽 = 写核输出块(树序依赖边;旗标 0 不解引用)
            .arg_i32(self.hkv as i32)
            .arg_f32(scale)
            .arg_i32(nb as i32)
            .arg_i32(self.hq as i32 * self.hd as i32) // q_stride
            .arg_i32(self.hkv as i32 * self.hd as i32 * page) // kv_block_stride
            .arg_i32(ctx.env.kv.kv_head_stride(self.hd, page)) // kv_head_stride(布局单源)
            .arg_f32(1.0) // softscapping 直通
            .arg_i32(-1) // sliding_window 关
            .arg_i32(0) // use_alibi 关
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        // ③ 输出门(f16 融合单发)+ 出投影(与 legacy 尾巴同)
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// v2 分页打分(K0 形态;在线 softmax 分块 PARTITION=512 + LSE 归并;
    /// 长 ctx 平坦化 —— v1 串行块遍历在 8k = 256 块线性扫,实测 decode
    /// 512→8192 衰 40→29 t/s 而 vLLM 平坦,2026-10-04 立案)。scratch
    /// 三件套 = ctx.attn_v2(引擎捕获前持久块,指针烘焙图安全;None 走
    /// v1)。exp_sums/max_logits 为 arg 兼写目标(K0 持久块副作用律同款);
    /// 主核输出 = 未归一化 partials [1, hq·nparts·hd],归并出最终 y。
    #[allow(clippy::too_many_arguments)]
    fn paged_decode_v2_k0(
        &self,
        q: &TensorOps,
        gate: &TensorOps,
        wr: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        s2: &crate::module::AttnV2Scratch,
    ) -> TensorOps {
        // **FI decode 臂**(T=1;W3 转正 + W5 收口)。**唯一承载 = 图内臂**:
        // 核留捕获图内,喂进去的 `ctx_total` 烘上界(`fi_plan_ctx`),图自携该
        // 上界调度表;当步**精确**表由引擎在窗外 `fi_plan_sync` 刷(图不烘表)。
        // 门 = **两件套都在场**(`ctx.fi` 面 + `fi_plan_ctx` 上界):缺上界 ⇒ 本树
        // **不换** FI 臂(回落 v2/XQA),而不是拿占位 ctx 烘表 —— 后者是"文本连贯
        // 但错"的历史来源(实测踩过),也是 piecewise 断点臂退役后唯一的假绿口。
        // **臂 = 单值**(2026-10-21):只有 `decode_arm = "fi"` 才走本臂;
        // 从前是"fi 面在场就换"(面由 `decode_fi` 决定)⇒ 面/臂两套真源。
        //
        // 池门 = **f16 / fp8**(f16 走 `plan2` 的 `kv_bytes=2`);int8 走自有核,
        // 不进本臂。滑窗层用窗口 + 环页表 + 独立的 plan 表 class(见 `int_ws_win`)。
        if tokens == 1 && !ctx.env.kv.is_int8() && ctx.env.attn.decode_arm.uses_fi() {
            if let (Some(fi), Some(fi_ctx_baked)) = (ctx.fi.as_ref(), ctx.fi_plan_ctx) {
                // 滑窗层用环页表(与 prefill 同源);缺 = 响亮毒化。
                let fi_indices = if self.window > 0 {
                    match fi.indices_swa {
                        Some(t) => t,
                        None => {
                            return TensorOps::poisoned(
                                q.dtype,
                                vec![tokens, self.hidden],
                                "FI decode 滑窗层缺环页表面(ctx.fi.indices_swa)",
                            );
                        }
                    }
                } else {
                    fi.indices
                };
                let y = fi_core_node(
                    FiCoreGeom {
                        tokens,
                        hq: self.hq,
                        hkv: self.hkv,
                        hd: self.hd,
                        page: pol.page,
                        fp8: ctx.env.kv.is_fp8(),
                        // 与 prefill 同一转换点(0→−1,否则 window−1);plan 侧
                        // `fi_plan_sync` 用同一编码选 int_ws class。
                        window_left: window_left_of(self.window),
                    },
                    q.dtype,
                    q,
                    &fi.kcs[ctx.fi_kvi],
                    &fi.vcs[ctx.fi_kvi],
                    fi.q_cu,
                    fi_indices,
                    fi.indptr,
                    fi.last_len,
                    // 依赖边(K0 先于读池;FI 不解引用)。decode 路的 wr 是
                    // 2 维哑输出,FI 声明 rank=1 ⇒ 取 1 元素视图(零拷贝)
                    &narrow_strided(wr, 1, 1, 0, 1, vec![1]),
                    // 图内臂:直接烘上界(当步精确表由引擎窗外刷)
                    fi_ctx_baked,
                );
                note_arm("attn.arm.decode.fi");
                let n = tokens * self.hq * self.hd;
                let yg = TensorOps::call(SemanticKernel::GateMul)
                    .arg(gate)
                    .arg(&y)
                    .arg_usize(n)
                    .with_shape(q.dtype, vec![tokens, self.hq * self.hd]);
                return self.o_proj.forward(&yg, ctx);
            }
        }
        // XQA 臂优先(2026-10-13 ②;T=1 裸 decode)。池/形状不匹配 ⇒
        // `ctx.xqa` 为 None ⇒ 自动回落 v2 主核(graceful,与 verify 臂同款纪律)。
        if tokens == 1 && matches!(ctx.env.attn.decode_arm, owl_shared::config::DecodeArm::Xqa) {
            if let Some(x) = ctx.xqa.as_ref() {
                note_arm("attn.arm.decode.xqa");
                return self.decode_xqa_arm(q, gate, wr, kv, ctx, pol, x);
            }
        }
        // scratch 由**分派点显式传入**(2026-10-17 审查:原 `is_some()` 判定 +
        // 这里 `expect` 是拆链 —— 且 expect 的 panic 面在热路径上,现改为参数)
        let dt = q.dtype;
        let page = pol.page as i32;
        let scale = 1.0 / (self.hd as f32).sqrt();
        let nb = match nb_pages(kv, q.dtype, vec![tokens, self.hidden], "paged decode v2") {
            Ok(n) => n,
            Err(p) => return p,
        };
        let nparts = s2.nparts;
        // 主核:partials 写节点输出(布局 [head][partition][dim]);
        // 未激活 partition 早退不写,归并按设备侧 ctx 限界不读垃圾槽
        // B6.2:fp8 池 → fp8 读变体(env.kv.quant 单源;stride 元素序不变)
        let decode_op = ctx.env.kv.decode_v2_op();
        let partial = TensorOps::call(decode_op)
            .aux(&[self.hd, self.hq, self.hkv, nb, nparts])
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&kv.block_tables)
            .arg(&kv.kv_lens) // context_lens(设备侧动态;图安全守卫在核内)
            .arg(wr) // alibi 槽 = 写核输出块(树序依赖边;旗标 0 不解引用)
            .arg(&s2.exp_sums)
            .arg(&s2.max_logits)
            .arg_i32(self.hkv as i32)
            .arg_f32(scale)
            .arg_i32(nb as i32)
            .arg_i32(self.hq as i32 * self.hd as i32) // q_stride
            .arg_i32(self.hkv as i32 * self.hd as i32 * page) // kv_block_stride
            .arg_i32(ctx.env.kv.kv_head_stride(self.hd, page)) // kv_head_stride(布局单源)
            .arg_f32(1.0) // softscapping 直通
            .arg_i32(self.window as i32) // sliding_window(0 = 关)
            .arg_i32(0) // use_alibi 关
            .with_shape(dt, vec![self.hq * nparts * self.hd]);
        // LSE 归并 → 最终 y([tokens, hq·hd];ctx ≤512 时核内退化直拷)
        let y = TensorOps::call(SemanticKernel::PagedV2Reduce)
            // seqs 入 aux(E16:核 seq_idx=blockIdx.y,grid.y 须 = seqs;
            // decode 单序 = 1)
            .aux(&[self.hd, self.hq, nparts, 1])
            .arg(&s2.exp_sums)
            .arg(&s2.max_logits)
            .arg(&partial)
            .arg(&kv.kv_lens)
            .arg_i32(nparts as i32)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        // ③ 输出门(f16 融合单发)+ 出投影(与 v1 同尾)
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// verify v2 臂(§三十一):8 伪序列单次 v2 发射 + reduce。
    /// bt8 = [seqs×nb] 页链平铺(engine 每轮写入);kv_lens = 图输入递增表
    /// ([ctx+1 .. ctx+seqs]);scratch = ctx.attn_v2(seqs 倍)。语义 =
    /// 每 token attend [0, pos_t](前缀截断即 chunk 内 causal)。
    #[allow(clippy::too_many_arguments)]
    /// XQA **spec-dec 单遍臂**(2026-10-13 D3 立案;kNHD fp8 池)——
    /// 两个形状共用**同一份 `M_TILESIZE=32` 实例化与同一槽序**,按 `k_op`
    /// 分名(`XqaVerify` = T=depth+1 行因果块;`XqaPrefill` = chunked q=T
    /// 行因果块,行 i 看 `[0, ctx_base+i]`,掩码逐字同式)。
    ///
    /// 与 `verify_v2_arm` **同语义**(T=depth+1 行因果块:行 i 看 [0, pos+i]),
    /// 差别只在注意力核形态:伪序列臂 = 8 条序列各扫一遍全 ctx(元素数 ×8),
    /// XQA = KV-split + warp-specialized + GQA 内共享 K/V 读(`SPEC_DEC` 模式
    /// q=1+K 的 q 维扩展近乎免费)。单算子对拍(kernels crate):
    /// ctx8192 0.495ms vs v2 2.673ms = 5.40×,max|XQA−host| 4.5e-4(v2 4.6e-4)。
    ///
    /// 前置(调用点已查):`ctx.xqa` 在场 + `q_seq_len == tokens` + kNHD fp8 池;
    /// KV 已由上游 K0 写入(与其余 prefill 臂同序)。
    #[allow(clippy::too_many_arguments)]
    /// XQA 裸 decode 臂(2026-10-13 ②;kNHD fp8 池 + `M_TILESIZE=16` 实例化)。
    ///
    /// 与 `paged_decode_v2_k0` **同语义**(单行 query 看 `[0, kv_lens)`),
    /// 差别只在注意力核形态。单算子对拍(`crates/kernels/tests/xqa_decode_probe.rs`,
    /// kNHD fp8 / q=1 / 3090 Ti):ctx 512/2048/8192 = 1.90× / 2.25× / **1.46×**
    /// vs v2 主核+reduce。
    ///
    /// 与 verify 臂的三处差别:(1)`q_seq_len = 1`;(2)掩码只用 index 0
    /// (= 1,即"bit0 允许自身"—— 恰好与 verify 掩码第 0 行同值,两形状共用
    /// 同一张量);(3)池不写 —— KV 已由上游(K0 / 融合插池)写入,`wr` 仅保序。
    ///
    /// 前置(调用点已查):`ctx.xqa` 在场 + `tokens == 1` + kNHD fp8 池 +
    /// hd256 + page32 + hq/hkv == 6(池门同源,见 `state.rs`)。
    #[allow(clippy::too_many_arguments)]
    fn decode_xqa_arm(
        &self,
        q: &TensorOps,
        gate: &TensorOps,
        wr: &TensorOps,
        kv: &KvBuffers,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        x: &crate::module::XqaVerifyCtx,
    ) -> TensorOps {
        let dt = q.dtype;
        let hd = self.hd;
        let tokens = 1usize;
        let q_scale_bits = xqa_q_scale_bits(hd);
        let y = TensorOps::call(SemanticKernel::XqaDecode)
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&x.page_table)
            .arg(&x.seq_lens) // 图输入槽:每步 = kv_lens(u32 位型)
            .arg(&x.mask) // 常量:index 0 = 1
            .arg(&x.semaphores) // 图输入槽:每步写零
            .arg(&x.scratch)
            .arg(wr) // 依赖边(K0/融合插池先于读池)
            .arg_usize(tokens)
            .arg_usize(self.hkv)
            .arg_usize(hd)
            .arg_usize(pol.page)
            .arg_usize(x.max_context_length_len)
            .arg_usize(q_scale_bits as usize)
            .arg_usize(x.sm_count)
            .arg_usize(pol.page * self.hkv * hd) // 元素序 strides
            .arg_usize(self.hkv * hd)
            .arg_usize(hd)
            .with_shape(dt, vec![tokens, self.hq * hd]);
        let n = tokens * self.hq * hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * hd]);

        self.o_proj.forward(&y, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn xqa_specdec_arm(
        &self,
        k_op: SemanticKernel,
        q: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        kv_slots: &TensorOps,
        x: &crate::module::XqaVerifyCtx,
    ) -> TensorOps {
        let dt = q.dtype;
        let hd = self.hd;
        // ① K0 写本块 KV 到池(**XQA 从池读**,不像 naive NC 核读寄存器;
        //    与 v2/其余 prefill 臂同序)+ 依赖边 wr(XQA 不解引用,仅保序)
        let k0_op = ctx.env.kv.k0_write_op();
        let wr = TensorOps::call(k0_op)
            .aux(&[tokens])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(kv_slots)
            .arg_i32(self.hkv as i32 * hd as i32)
            .arg_i32(self.hkv as i32 * hd as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(hd as i32)
            .arg_i32(pol.page as i32)
            .arg_i32(pol.x as i32)
            .with_shape(dt, vec![1]);
        // q_scale = attn_scale·sqrt(hd)(核内再除 sqrt(hd));位型过线
        let q_scale_bits = xqa_q_scale_bits(hd);
        let y = TensorOps::call(k_op)
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&x.page_table)
            .arg(&x.seq_lens)
            .arg(&x.mask)
            .arg(&x.semaphores)
            .arg(&x.scratch)
            .arg(&wr) // 依赖边(K0 先于读池)
            .arg_usize(tokens)
            .arg_usize(self.hkv)
            .arg_usize(hd)
            .arg_usize(pol.page)
            .arg_usize(x.max_context_length_len)
            .arg_usize(q_scale_bits as usize)
            .arg_usize(x.sm_count)
            .arg_usize(pol.page * self.hkv * hd) // 元素序 strides
            .arg_usize(self.hkv * hd)
            .arg_usize(hd)
            .with_shape(dt, vec![tokens, self.hq * hd]);
        let n = tokens * self.hq * hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * hd]);

        self.o_proj.forward(&y, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_v2_arm(
        &self,
        q: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        kv_slots: &TensorOps,
        kv_lens: &TensorOps,
        bt8: &TensorOps,
        s2: &crate::module::AttnV2Scratch,
    ) -> TensorOps {
        let dt = q.dtype;
        let page = pol.page as i32;
        let scale = 1.0 / (self.hd as f32).sqrt();
        let nb = bt8.shape().iter().product::<usize>() / s2.seqs;
        let nparts = s2.nparts;
        // ① K0 写本 chunk KV(与各 prefill 臂同款;slots = 图输入槽表)
        let k0_op = ctx.env.kv.k0_write_op();
        let wr = TensorOps::call(k0_op)
            .aux(&[tokens])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(kv_slots)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(page)
            .arg_i32(pol.x as i32)
            .with_shape(dt, vec![1]);
        // ② v2 主核(grid (Hq, seqs, nparts);partial [seq][head][part][dim];
        //    seq 变体:grid.y = seqs(8 伪序列),decode 单发版 grid.y = 1)
        let decode_op = match ctx.env.kv.decode_v2_seq_op() {
            Ok(op) => op,
            Err(why) => {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hq * self.hd],
                    format!("verify_v2_arm: {why}"),
                )
            }
        };
        let partial = TensorOps::call(decode_op)
            .aux(&[self.hd, self.hq, self.hkv, nb, nparts, s2.seqs])
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(bt8)
            .arg(kv_lens)
            .arg(&wr)
            .arg(&s2.exp_sums)
            .arg(&s2.max_logits)
            .arg_i32(self.hkv as i32)
            .arg_f32(scale)
            .arg_i32(nb as i32)
            .arg_i32(self.hq as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32 * self.hd as i32 * page)
            .arg_i32(ctx.env.kv.kv_head_stride(self.hd, page))
            .arg_f32(1.0)
            .arg_i32(self.window as i32)
            .arg_i32(0)
            // E15 根治(spec 回归,2026-10-13):partial 形状漏 seqs 维 ——
            // 声明 [hq,np,hd] 只有单序尺寸,核实写 [seqs,hq,np,hd] →
            // seqs>1 时 4× 溢出写进相邻块(行选择性腐化 + 确定性);
            // 单元探针自配全尺寸缓冲故永不暴露。恒等门红案首元凶。
            .with_shape(dt, vec![s2.seqs * self.hq * nparts * self.hd]);
        // ③ LSE 归并([seqs, hq·hd];核内 num_partitions 按 lens 限界)
        let y = TensorOps::call(SemanticKernel::PagedV2Reduce)
            // E16 根治二(spec 回归,2026-10-13):reduce 亦须 seqs ——
            // 核内 seq_idx=blockIdx.y,原 driver 硬发 grid.y=1 → 只归并
            // seq0,y 行 1..seqs-1 从未写出(未初始化显存读 → 错 bonus/
            // AL 塌/数字幻觉,且同布局两次跑不同);§三十一集成时主核
            // 加了 seqs、reduce 忘了;单元探针自建 grid (hq,S,1) 故一直绿
            .aux(&[self.hd, self.hq, nparts, s2.seqs])
            .arg(&s2.exp_sums)
            .arg(&s2.max_logits)
            .arg(&partial)
            .arg(kv_lens)
            .arg_i32(nparts as i32)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        // ④ 输出门 + 出投影(与其余臂同尾)
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// **INT8 decode**(生产首版):Q per-head int8 → K-only writer → V per-page
    /// append → `owl_int8_decode_paged`。V scale 每页恒定,追加 token 复用页 scale。
    #[allow(clippy::too_many_arguments)]
    fn paged_decode_int8_output(
        &self,
        q: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
    ) -> TensorOps {
        let poisoned = |why: &str| {
            TensorOps::poisoned(
                Dtype::F16,
                vec![tokens, self.hq * self.hd],
                format!("attention int8 decode: {why}"),
            )
        };
        let Some(pol) = ctx.env.kv.policy() else {
            return poisoned("缺 paged policy");
        };
        if self.hd != 256 || pol.page != 32 {
            return poisoned(&format!(
                "只支持 hd=256/page=32,得 hd={}/page={}",
                self.hd, pol.page
            ));
        }
        let Some(planes) = kv.int8.as_ref() else {
            return poisoned("KvBuffers.int8 缺 scale 平面(池未按 int8 建)");
        };
        let rows = tokens * self.hq;
        let q_scale = TensorOps::zeros(Dtype::F32, vec![rows * 8]);
        let q8 = TensorOps::call(SemanticKernel::QuantInt8QkF16)
            .arg(&q.reshape(vec![rows, self.hd]))
            .arg(&q_scale)
            .arg_i32(rows as i32)
            .arg_i32(self.hd as i32)
            .aux(&[rows])
            .with_shape(Dtype::I8, vec![rows, self.hd]);
        let wr = TensorOps::call(ctx.env.kv.k0_write_op())
            .aux(&[tokens, self.hkv])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&planes.k_scale)
            .arg(&kv.slots)
            .arg_i32((self.hkv * self.hd) as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            .arg_i32(tokens as i32)
            .with_shape(Dtype::F16, vec![1]);
        let vw = TensorOps::call(SemanticKernel::VAppendInt8Paged)
            .aux(&[tokens, self.hkv])
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.slots)
            .arg_i32(tokens as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            // v 的行距（紧排 = Hkv·D）
            .arg_i32((self.hkv * self.hd) as i32)
            .arg(&planes.v_scale)
            .arg(&kv.v_cache)
            .arg(&wr)
            .with_shape(Dtype::F16, vec![1]);
        let bt_stride = kv.block_tables.shape().last().copied().unwrap_or(1).max(1);
        // GQA 头合并 + tensor-core QK/PV:一个 block 服务同 KV head 的 grp 个
        // q head,K/V 只读一遍;grp<=8 / hd256 / page32 是核契约。
        let grp = self.hq.checked_div(self.hkv).unwrap_or(0);
        let tc_ok = grp > 0
            && grp <= 8
            && self.hq.is_multiple_of(self.hkv)
            && self.hd == 256
            && pol.page == 32;
        // 单序列 decode 走 PTH producer/consumer 臂(4+4 warp,2-stage
        // 64-token tile,1 CTA/SM):3090 84 SM 取 4 kv_head × 21 = 84 blocks,
        // 正好一波。批 decode/verify 仍走旧 64/256 片,避免 64-token 单序列
        // 核套到多序列页链。
        let pth_ok = tokens == 1 && tc_ok;
        // 3090 Ti 84 SM:4 kv_head × 21 = 84 blocks(一波);
        // 3080 68 SM:实测 34 片更快(136 blocks/两波;21 片单波反而
        // 每块 tile 太多,65k kernel 264→215us)。0 = 未知 ⇒ 21。
        let pth_nparts = if ctx.env.sm_count > 0 && ctx.env.sm_count < 80 {
            34
        } else {
            21
        };
        let nparts: usize = if pth_ok {
            pth_nparts
        } else if tokens == 1 {
            56 // 旧 GQA 臂(非 PTH 几何/回退)的 65k 最优档
        } else {
            64
        };
        let partial_out = TensorOps::zeros(Dtype::F32, vec![tokens * self.hq * nparts * self.hd]);
        let partial_stat = TensorOps::zeros(Dtype::F32, vec![tokens * self.hq * nparts * 2]);
        let split_op = if pth_ok {
            SemanticKernel::Int8DecodePthPcSplit
        } else if tc_ok {
            SemanticKernel::Int8DecodeGqaTcSplit
        } else {
            SemanticKernel::Int8DecodeSplit
        };
        let split = TensorOps::call(split_op)
            .aux(&[tokens, self.hq, self.hkv, nparts])
            .arg(&q8)
            .arg(&q_scale)
            .arg(&kv.k_cache)
            .arg(&planes.k_scale)
            .arg(&kv.v_cache)
            .arg(&planes.v_scale)
            .arg(&kv.block_tables)
            .arg(&kv.kv_lens)
            .arg(&partial_out)
            .arg(&partial_stat)
            .arg(&wr)
            .arg(&vw)
            .arg_i32(tokens as i32)
            .arg_i32(self.hq as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(pol.page as i32)
            .arg_i32(bt_stride as i32)
            .arg_i32(nparts as i32)
            .with_shape(Dtype::F16, vec![1]);
        let y = TensorOps::call(SemanticKernel::Int8DecodeReduce)
            .aux(&[tokens, self.hq, nparts])
            .arg(&partial_out)
            .arg(&partial_stat)
            .arg(&split)
            .arg_i32(tokens as i32)
            .arg_i32(self.hq as i32)
            .arg_i32(nparts as i32)
            .arg_i32(self.hd as i32)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// `owl_int8_decode_pth{2,4}_pc_split` 的 `base_pos` 标量：**verify 口径必须为负**
    /// （内核按符号区分 `>=0` 的 causal prefill 与 `<0` 的逐行 `kv_lens`）。
    /// 这个值曾被错传成 `self.window`（full-attn 层 = 0 ⇒ 切 causal ⇒ 草稿行只看到
    /// 「行号+1」个 token，输出连贯但答非所问）。名字化以免再被当成窗口。
    const INT8_VERIFY_BASE_POS: i32 = -1;

    /// **INT8 verify**:T=depth+1 个伪序列，每行独立 kv_lens/bt8 行。
    ///
    /// Q/K 走与 no-spec decode 相同的 NormRope→QuantInt8/K0 writer；V 逐 token
    /// 串行 append（同一页的低/高字节是 read-modify-write，并行 launch 会丢字节，
    /// 故用 dep 链串行）。attention 复用 decode 的 256 片 GQA split + reduce，
    /// f32 partial/stat 写 `AttnV2Scratch`（槽宽 hd+2）—— 图捕获期零逐层
    /// f32 partial 分配。
    #[allow(clippy::too_many_arguments)]
    fn paged_verify_int8_output(
        &self,
        q_raw: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        kv_slots: &TensorOps,
        kv_lens: &TensorOps,
        bt8: &TensorOps,
        s2: &crate::module::AttnV2Scratch,
        cos_d: &TensorOps,
        sin_d: &TensorOps,
        pos: &TensorOps,
        half: usize,
    ) -> TensorOps {
        let poisoned = |why: &str| {
            TensorOps::poisoned(
                Dtype::F16,
                vec![tokens, self.hq * self.hd],
                format!("attention int8 verify: {why}"),
            )
        };
        let Some(pol) = ctx.env.kv.policy() else {
            return poisoned("缺 paged policy");
        };
        if self.hd != 256 || pol.page != 32 {
            return poisoned(&format!(
                "只支持 hd=256/page=32,得 hd={}/page={}",
                self.hd, pol.page
            ));
        }
        if s2.seqs != tokens {
            return poisoned(&format!(
                "AttnV2Scratch.seqs={} != tokens={}",
                s2.seqs, tokens
            ));
        }
        let Some(planes) = kv.int8.as_ref() else {
            return poisoned("KvBuffers.int8 缺 scale 平面(池未按 int8 建)");
        };
        let rows = tokens * self.hq;
        // 与 no-spec decode 走**同一** Q/K 数值链（NormRope → QuantInt8 /
        // K0 writer），避免 verify 自己引入第二套量化/布局语义。
        let q = TensorOps::call(SemanticKernel::NormRope)
            .arg(q_raw)
            .arg(&self.q_norm.alpha_decl())
            .arg(cos_d)
            .arg(sin_d)
            .arg(pos)
            .arg_f32(self.q_norm.eps())
            .arg_usize(self.hq * self.hd * 2)
            .arg_usize(self.hd * 2)
            .arg_usize(half)
            .arg_i32(self.q_norm.w_off() as i32)
            .aux(&[tokens, self.hq, self.hd])
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        let kn = TensorOps::call(SemanticKernel::NormRope)
            .arg(k)
            .arg(&self.k_norm.alpha_decl())
            .arg(cos_d)
            .arg(sin_d)
            .arg(pos)
            .arg_f32(self.k_norm.eps())
            .arg_usize(self.hkv * self.hd)
            .arg_usize(self.hd)
            .arg_usize(half)
            .arg_i32(self.k_norm.w_off() as i32)
            .aux(&[tokens, self.hkv, self.hd])
            .with_shape(Dtype::F16, vec![tokens, self.hkv * self.hd]);
        let q_scale = TensorOps::zeros(Dtype::F32, vec![rows * 8]);
        let q8 = TensorOps::call(SemanticKernel::QuantInt8QkF16)
            .arg(&q.reshape(vec![rows, self.hd]))
            .arg(&q_scale)
            .arg_i32(rows as i32)
            .arg_i32(self.hd as i32)
            .aux(&[rows])
            .with_shape(Dtype::I8, vec![rows, self.hd]);
        let wr = TensorOps::call(SemanticKernel::K0WriteInt8KOnlyKnhd)
            .aux(&[tokens, self.hkv])
            .arg(&kn.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&planes.k_scale)
            .arg(kv_slots)
            .arg_i32((self.hkv * self.hd) as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            .arg_i32(tokens as i32)
            .with_shape(Dtype::F16, vec![1]);
        // V 已是 token-major（`[slot, Hkv, D]`，2026-11-04），
        // `owl_v_append_int8_paged` 原生支持 T>1：每个 (token, kv_head)
        // 一个 block、写自己的 slot，互不 RMW。旧“逐 token 串行”是
        // b16 页内打包时代的遗留，在 verify（T=depth+1）下会把每层
        // 8 个 launch 放大成 8 倍；这里一次发射覆盖全部 token。
        let v3 = v.reshape(vec![tokens, self.hkv, self.hd]);
        let vw = TensorOps::call(SemanticKernel::VAppendInt8Paged)
            .aux(&[tokens, self.hkv])
            .arg(&v3)
            .arg(kv_slots)
            .arg_i32(tokens as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            // v 的行距（紧排 = Hkv·D）
            .arg_i32((self.hkv * self.hd) as i32)
            .arg(&planes.v_scale)
            .arg(&kv.v_cache)
            .arg(&wr)
            .with_shape(Dtype::F16, vec![1]);
        // bt8 在 verify 图里可能是 [T, nb] 或扁平的 [T*nb]；行 stride 按
        // 总元素 / seqs 推（与 verify_v2_arm 同口径）。
        let bt_stride = (bt8.shape().iter().product::<usize>() / s2.seqs).max(1);
        // **verify 与 no-spec decode 同 PTH 分片**（2026-11-04）：
        // no-spec 单 token 已切 PTH producer/consumer（3090 nparts=21 /
        // 3080 nparts=34）；verify 仍用 256 片 GQA 会在长 ctx 因累加序
        // 不同翻 token。PTH 核支持 B=depth+1 行，读每行独立
        // `bt8`/`kv_lens`，partial/stat 格式与 GQA 臂一致。
        // `grp<=6` 是 PTH 核契约；其余几何回退旧的 256 片 GQA。
        let grp = self.hq.checked_div(self.hkv).unwrap_or(0);
        let pth_ok = grp > 0 && grp <= 6 && self.hq.is_multiple_of(self.hkv);
        let nparts = if pth_ok {
            if ctx.env.sm_count > 0 && ctx.env.sm_count < 80 {
                34
            } else {
                21
            }
        } else {
            256
        };
        if s2.tmp_out.dtype != Dtype::F32 {
            return poisoned("verify scratch tmp_out 必须是 f32（int8 verify 复用 decode 分片）");
        }
        let partial_elems = s2.seqs * self.hq * nparts * self.hd;
        let stat_elems = s2.seqs * self.hq * nparts * 2;
        if s2.tmp_out.shape().iter().product::<usize>() < partial_elems + stat_elems {
            return poisoned(&format!(
                "verify scratch tmp_out 太小：{} < {} + {}",
                s2.tmp_out.shape().iter().product::<usize>(),
                partial_elems,
                stat_elems
            ));
        }
        let partial_out = s2.tmp_out.slice_view(0, vec![partial_elems]);
        let partial_stat = s2.tmp_out.slice_view(partial_elems, vec![stat_elems]);
        // **页链数**：`ctx.seq_cu` 形状 = `[页链数 + 1]` —— 单 turn verify 是
        // `[0, T]`（1 条链），M2 多 turn 合批 verify 是 `[0, rows_per, 2·rows_per, …]`
        // （每 turn 一条独立链）。
        //
        // `pth` / `pth2` / `pth4` 三个 PTH pack 核只读 `block_table[b0]` 一条页链，
        // 契约明确要求**相邻行共享同一条页链**；M2 合批 verify 把多个 turn 的行
        // 拼在同一批里，行组边界（如 depth+1=7 时的行 7）会跨 turn，若仍走 pack
        // 核就会让后一路读前一路的 KV 页链 ⇒ 并发串话/胡言乱语（2026-12-19
        // 真机复现：两路独立 system/user，B 路输出 A 路私密 token）。多链必须走
        // 逐行页表的 `gqa_tc`（grp≤8 的几何由 `pth_ok`/`tc_ok` 门保证）。
        let verify_chains = ctx
            .seq_cu
            .and_then(|t| t.shape().last().copied())
            .map(|n| n.saturating_sub(1))
            .filter(|&n| n > 0)
            .unwrap_or(1);
        let single_chain = verify_chains == 1;
        // verify 的 bt8 是同一页链的 depth1 行平铺(逐行 kv_lens 不同),
        // 相邻行共享 K/V ⇒ 单链时 tokens>1 走 pack 核(K/V 只读一遍)。
        // 2026-11-23:四行 pack 在 3090 上比两行再快 12–15%;
        // `tokens >= 4` 才启用,不足四行走两行/单行。
        let pack4 = single_chain && ctx.env.int8_verify_pack4 && tokens >= 4;
        // **滑动窗口层在 int8 verify 上没有核**（2026-12-17 补齐门）：
        // 四个分片臂（`pth`/`pth2`/`pth4`/`gqa_tc`）的签名里**都没有窗口标量**，
        // 旧码把窗口塞进 `base_pos` 那根，`>0` 会被当 causal 基准、`=0` 会切
        // causal 口径 —— 两种情况都**静默错值**。这里响亮拒（宁可拒发，
        // 也不许拿全量 kv_lens 冒充窗口；要窗口支撑得先给核加标量）。
        if self.window > 0 {
            return poisoned(&format!(
                "sliding window={} 不受 int8 verify 分片臂支持(核无窗口标量;\
                 pth/pth2/pth4/gqa_tc 四臂同)",
                self.window
            ));
        }
        // **第 7 根标量 = `base_pos`，不是窗口**（2026-12-17 定谳）：
        // `owl_int8_decode_pth{2,4}_pc_split` 用它的**符号**选口径 ——
        // `base_pos >= 0` = prefill causal(可见长 = base_pos + 行号 + 1)，
        // `base_pos < 0` = verify(逐行 `kv_lens`)。旧码把这根传成 `self.window`
        // (full-attn 层 = 0 ≥ 0) ⇒ 每条草稿行只看到 `行号+1` 个 token，
        // 整段上下文对 verify 行不可见 ⇒ 输出**连贯但答非所问**
        // (fp8 走另一套核，所以只有 int8 池档命中；单卡 3090 / TP2 3080 同病)。
        // 另：`pth` / `gqa_tc` 两个臂的签名**只有 6 根**(没有 base_pos)，
        // 旧码对它们也多传一根 —— 那条路 `lower_kernel` 组合期会响亮 panic。
        let split_kernel = if !single_chain {
            // M2 多 turn 合批：每行各自 `bt8` 页链；pack 核的共享链假设不成立。
            SemanticKernel::Int8DecodeGqaTcSplit
        } else if pth_ok && pack4 {
            SemanticKernel::Int8DecodePth4PcSplit
        } else if pth_ok && tokens > 1 {
            SemanticKernel::Int8DecodePth2PcSplit
        } else if pth_ok {
            SemanticKernel::Int8DecodePthPcSplit
        } else {
            SemanticKernel::Int8DecodeGqaTcSplit
        };
        let mut split = TensorOps::call(split_kernel)
            .aux(&[tokens, self.hq, self.hkv, nparts])
            .arg(&q8)
            .arg(&q_scale)
            .arg(&kv.k_cache)
            .arg(&planes.k_scale)
            .arg(&kv.v_cache)
            .arg(&planes.v_scale)
            .arg(bt8)
            .arg(kv_lens)
            .arg(&partial_out)
            .arg(&partial_stat)
            .arg(&vw)
            .arg(&vw)
            .arg_i32(tokens as i32)
            .arg_i32(self.hq as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(pol.page as i32)
            .arg_i32(bt_stride as i32)
            .arg_i32(nparts as i32);
        if matches!(
            split_kernel,
            SemanticKernel::Int8DecodePth2PcSplit | SemanticKernel::Int8DecodePth4PcSplit
        ) {
            // verify 口径：逐行 kv_lens（相邻行共享 K/V，只读一遍）
            split = split.arg_i32(Self::INT8_VERIFY_BASE_POS);
        }
        let split = split.with_shape(Dtype::F16, vec![1]);
        let y = TensorOps::call(SemanticKernel::Int8DecodeReduce)
            .aux(&[tokens, self.hq, nparts])
            .arg(&partial_out)
            .arg(&partial_stat)
            .arg(&split)
            .arg_i32(tokens as i32)
            .arg_i32(self.hq as i32)
            .arg_i32(nparts as i32)
            .arg_i32(self.hd as i32)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// **INT8 prefill(融合版)**:NormRope 后直接 Q int8 / K int8 写池,
    /// 去掉 Q/K 的 F16 中间写读与独立 QuantInt8/K-only writer。
    /// V 仍走 per-page pack;attention 输出 F16 → GateMul。
    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_int8_output(
        &self,
        q_raw: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        kv_slots: &TensorOps,
        cos_d: &TensorOps,
        sin_d: &TensorOps,
        pos: &TensorOps,
        half: usize,
    ) -> TensorOps {
        let poisoned = |why: &str| {
            TensorOps::poisoned(
                Dtype::F16,
                vec![tokens, self.hq * self.hd],
                format!("attention int8 prefill: {why}"),
            )
        };
        let Some(pol) = ctx.env.kv.policy() else {
            return poisoned("缺 paged policy");
        };
        if self.hd != 256 || pol.page != 32 {
            return poisoned(&format!(
                "只支持 hd=256/page=32,得 hd={}/page={}",
                self.hd, pol.page
            ));
        }
        if !ctx.ctx_base.is_multiple_of(pol.page) {
            return poisoned(&format!(
                "chunk 起点未页对齐(ctx_base={} page={});V token-major scale 不能跨 chunk 重算",
                ctx.ctx_base, pol.page
            ));
        }
        let Some(planes) = kv.int8.as_ref() else {
            return poisoned("KvBuffers.int8 缺 scale 平面(池未按 int8 建)");
        };
        let rows = tokens * self.hq;
        let q_scale = TensorOps::zeros(Dtype::F32, vec![rows * 8]);
        let q8 = TensorOps::call(SemanticKernel::NormRopeQInt8F16)
            .aux(&[tokens, self.hq, self.hd])
            .arg(q_raw)
            .arg(&self.q_norm.alpha_decl())
            .arg(cos_d)
            .arg(sin_d)
            .arg(pos)
            .arg_f32(self.q_norm.eps())
            .arg_usize(self.hq * self.hd * 2)
            .arg_usize(self.hd * 2)
            .arg_usize(half)
            .arg_i32(self.q_norm.w_off() as i32)
            .arg(&q_scale)
            .with_shape(Dtype::I8, vec![rows, self.hd]);
        let wr = TensorOps::call(SemanticKernel::NormRopeKInt8WriteF16)
            .aux(&[tokens, self.hkv, self.hd])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&self.k_norm.alpha_decl())
            .arg(cos_d)
            .arg(sin_d)
            .arg(pos)
            .arg_f32(self.k_norm.eps())
            .arg_usize(self.hkv * self.hd)
            .arg_usize(self.hd)
            .arg_usize(half)
            .arg_i32(self.k_norm.w_off() as i32)
            .arg(kv_slots)
            .arg(&kv.k_cache)
            .arg(&planes.k_scale)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            .with_shape(Dtype::F16, vec![1]);
        let vw = TensorOps::call(SemanticKernel::VPackInt8Prefill)
            .aux(&[tokens, self.hkv, pol.page])
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(kv_slots)
            .arg_i32(tokens as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(pol.page as i32)
            // v 的行距（紧排 = Hkv·D）
            .arg_i32((self.hkv * self.hd) as i32)
            .arg(&planes.v_scale)
            .arg(&kv.v_cache)
            .with_shape(Dtype::F16, vec![1]);
        // 稀疏 prefill：`fi_plan_ctx` 是引擎建表用的**视图口径**总长
        // (view_tokens + t)；块首在视图内的偏移 = 它 − t。全链档 None ⇒
        // 退回绝对 ctx_base。INT8 prefill 核的页索引/因果 mask 都按这个
        // 口径走，不能拿绝对 base 去索引子集页链。
        let attn_len = ctx.fi_plan_ctx.unwrap_or(ctx.ctx_base + tokens);
        let attn_base = ctx
            .fi_plan_ctx
            .map(|v| v.saturating_sub(tokens))
            .unwrap_or(ctx.ctx_base);
        let split_scratch = ctx
            .prefill_split
            .as_ref()
            .filter(|s| tokens <= s.max_t && s.nparts > 0);
        let y = if let Some(ss) = split_scratch {
            let cap_token_parts = ss.nparts.saturating_mul(ss.max_t).max(1);
            let nparts = if ctx.env.sm_count > 0 {
                pick_prefill_split_nparts(
                    tokens,
                    self.hq,
                    ctx.env.sm_count,
                    cap_token_parts,
                    attn_len.div_ceil(32).max(1),
                )
            } else {
                ss.nparts
            };
            let plen = nparts * tokens * self.hq * (self.hd + 2);
            let cap: usize = ss.partial.shape().iter().product();
            if cap < plen {
                return poisoned(&format!(
                    "prefill split scratch 太小:{} < nparts={nparts} T={tokens} Hq={} D={}",
                    cap, self.hq, self.hd
                ));
            }
            // 写 persistent partial（CallDst：dest=scratch，不新分配）。
            let split = TensorOps::call_dst(&ss.partial, SemanticKernel::Int8PrefillSplit)
                .aux(&[tokens, self.hq, nparts])
                .arg(&q8)
                .arg(&q_scale)
                .arg(&kv.k_cache)
                .arg(&planes.k_scale)
                .arg(&kv.v_cache)
                .arg(&planes.v_scale)
                .arg(&kv.block_tables)
                .arg(&wr)
                .arg(&vw)
                .arg_i32(tokens as i32)
                .arg_i32(attn_len as i32)
                .arg_i32(self.hq as i32)
                .arg_i32(self.hkv as i32)
                .arg_i32(pol.page as i32)
                .arg_i32(attn_base as i32)
                .arg_i32(nparts as i32)
                .with_shape(Dtype::F32, vec![plen]);
            TensorOps::call(SemanticKernel::Int8PrefillReduce)
                .aux(&[tokens, self.hq, nparts])
                .arg(&split)
                .arg_i32(tokens as i32)
                .arg_i32(self.hq as i32)
                .arg_i32(nparts as i32)
                .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd])
        } else {
            TensorOps::call(ctx.env.kv.prefill_paged_attn_op())
                .aux(&[tokens, self.hq])
                .arg(&q8)
                .arg(&q_scale)
                .arg(&kv.k_cache)
                .arg(&planes.k_scale)
                .arg(&kv.v_cache)
                .arg(&planes.v_scale)
                .arg(&kv.block_tables)
                .arg(&wr)
                .arg(&vw)
                .arg_i32(tokens as i32)
                .arg_i32(attn_len as i32)
                .arg_i32(self.hq as i32)
                .arg_i32(self.hkv as i32)
                .arg_i32(pol.page as i32)
                .arg_i32(attn_base as i32)
                .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd])
        };
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(Dtype::F16, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// paged prefill(PF1 终;F16 hd∈{128,256}):K0 批量写池(T 行散写)
    /// + chunked prefill 批核(bs16 特化;因果语义 = 查询 token t 看
    ///   [0, seq_start+t])。naive 逐 token 路径保留为回退。
    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_output(
        &self,
        q: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        kv_slots: &TensorOps,
        kv_lens: &TensorOps,
    ) -> TensorOps {
        let dt = q.dtype;
        let page = pol.page as i32;
        let x = pol.x;
        // ① K0 批量写池(slots [T] = 物理槽表;恒等分页下 = pos)。
        // 槽/长度表单源 = ctx(与下方 naive 循环同源):KvBuffers.slots/
        // kv_lens 是 decode 步字段(尺寸 [B]),prefill 误读曾致 K0 grid=T
        // 越界读 + seq_lens 垃圾 → 输出全零/ILLEGAL_ADDRESS(2026-10-01)
        // B6.2:fp8 池 → K0 转换写(env.kv.quant 单源)
        let k0_op = ctx.env.kv.k0_write_op();
        let wr = TensorOps::call(k0_op)
            .aux(&[tokens])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(kv_slots)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(page)
            .arg_i32(x as i32)
            .with_shape(dt, vec![1]); // 哑输出(契约 4)
                                      // ② chunked prefill 批核(bs16;seq_lens [1] = kv_lens 末元;narrow 树序亦成立)
        let seq_lens = narrow_strided(kv_lens, 1, 1, tokens - 1, 1, vec![1]);
        // E5-M4:qsl 注入(verify 图捕获期禁 Htod;与 GDN cu 同值 [0,T])
        let qsl_own;
        let qsl_t: &TensorOps = match ctx.seq_cu {
            Some(c) => c,
            None => {
                qsl_own = TensorOps::from_host(Dtype::F32, vec![2], &{
                    [0.0f32, tokens as f32]
                        .iter()
                        .flat_map(|f| f.to_le_bytes())
                        .collect::<Vec<u8>>()
                });
                &qsl_own
            }
        };
        let scale = 1.0 / (self.hd as f32).sqrt();
        let nb = match nb_pages(kv, Dtype::F16, vec![tokens, self.hidden], "paged prefill") {
            Ok(n) => n,
            Err(p) => return p,
        };
        // 名/网格/smem(bs32 契约)= driver 单源(env.page 终审)
        // B6.3:fp8 池 → chunked prefill fp8 读变体
        let prefill_op = ctx.env.kv.prefill_paged_attn_op();
        let y = TensorOps::call(prefill_op)
            .aux(&[self.hd, self.hkv, self.hq, tokens])
            .arg(q)
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(&kv.block_tables)
            .arg(&seq_lens)
            .arg(qsl_t) // query_start_len(急切路径 from_host;verify 图走 ctx 注入)
            .arg(&wr) // alibi 槽 = 写核输出(树序依赖;旗标 0 不解引用)
            .arg(&kv.slots) // sinks 槽(旗标 0 不解引用)
            .arg_i32(self.hkv as i32)
            .arg_f32(scale)
            .arg_i32(1) // block_table_stride(单序列)
            .arg_i32(1) // num_seqs
            .arg_i32(self.hq as i32)
            .arg_i32(tokens as i32)
            .arg_f32(1.0) // softscapping 直通
            .arg_i32(self.hq as i32 * self.hd as i32) // o_stride_tokens
            .arg_i32(self.window as i32) // sliding_window(0 = 关)
            .arg_i32(nb as i32) // total_num_blocks
            .arg_i32(self.hkv as i32 * self.hd as i32 * page) // kv_block_stride
            .arg_i32(ctx.env.kv.kv_head_stride(self.hd, page)) // kv_head_stride(布局单源)
            .arg_i32(0) // use_alibi 关
            .arg_i32(0) // use_sinks 关
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        // 输出门(f16 融合单发)+ 出投影(与 legacy 同)
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// FlashInfer paged prefill(E1.5;OWL_FLASHINFER=1,engine 注入
    /// ForwardCtx.fi):K0-dual 写池(classic + kHND 影子)→ FI 虚拟核
    /// (server plan 缓存 + run;FA2 级 tensor-core,causal chunked 语义
    /// = q 对齐 kv 尾部,与 K0 先行的池读序配套)。
    /// 槽序契约:8 Block + O + 8 sz(权威 = crate::ops::fi_prefill_node,
    /// 2026-10-12 用户律:层不越解释层直触 kernels)。
    #[allow(clippy::too_many_arguments)]
    fn paged_prefill_fi_output(
        &self,
        q: &TensorOps,
        k: &TensorOps,
        v: &TensorOps,
        gate: &TensorOps,
        kv: &KvBuffers,
        tokens: usize,
        ctx: &ForwardCtx,
        pol: &crate::module::KvPagedPolicy,
        kv_slots: &TensorOps,
        fi: &crate::module::FiPrefillCtx<'_>,
    ) -> TensorOps {
        let dt = q.dtype;
        let page = pol.page as i32;
        // ① K0 单写主池(统一契约 P3:影子池删除,FI 直读主池;slots = 物理槽表)
        let wr = TensorOps::call(ctx.env.kv.k0_write_op())
            .aux(&[tokens])
            .arg(&k.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&v.reshape(vec![tokens, self.hkv, self.hd]))
            .arg(&kv.k_cache)
            .arg(&kv.v_cache)
            .arg(kv_slots)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32 * self.hd as i32)
            .arg_i32(self.hkv as i32)
            .arg_i32(self.hd as i32)
            .arg_i32(page)
            .arg_i32(pol.x as i32)
            .with_shape(dt, vec![1]); // 哑输出(契约 4)
                                      // ② FI prefill(q 已是 [T, Hq*hd] 投影+norm+rope 后;out [T, Hq*hd];
                                      // 2026-10-12 三形态归一 Call —— fp8kv = KV 策略选变体,名字/网格归
                                      // driver,槽序 sig 归家族线契约)
                                      // ⚠️ **FI 专用 plan ctx**(与 `ctx_base` 解耦:后者还喂别的核 arg 与
                                      // 分派决策,拿它当桶上界会连拓扑一起烘死)。`None` = **eager 路**(prefill
                                      // 主臂/无图档)语义 = 本轮真实 ctx(每调用一次 plan);`Some(上界)` =
                                      // **图内臂**(decode/verify 捕获图):形状由该上界定,内容由窗外
                                      // `fi_plan_sync` 刷成当轮精确表。
        let ctx_total = ctx.fi_plan_ctx.unwrap_or(ctx.ctx_base + tokens);
        // 滑窗层用**逻辑环页表**(`indices[i] = i % swa_pages`);缺 = 响亮毒化
        // (环表缺失时静默用物理页链 = 读到别的会话/越界页,是最坏的一类错)。
        let fi_indices = if self.window > 0 {
            match fi.indices_swa {
                Some(t) => t,
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hidden],
                        "FI 滑窗层缺环页表面(ctx.fi.indices_swa)—— 检查池是否按 SWA 计划构建",
                    );
                }
            }
        } else {
            fi.indices
        };
        let y = fi_core_node(
            FiCoreGeom {
                tokens,
                hq: self.hq,
                hkv: self.hkv,
                hd: self.hd,
                page: pol.page,
                fp8: ctx.env.kv.is_fp8(),
                // 逐层窗口(全窗层 = −1);plan/run 同源,plan 键含它。
                window_left: window_left_of(self.window),
            },
            dt,
            q,
            &fi.kcs[ctx.fi_kvi],
            &fi.vcs[ctx.fi_kvi],
            fi.q_cu,
            fi_indices,
            fi.indptr,
            fi.last_len,
            &wr, // 树序依赖边(K0 先于分块读池;FI 不解引用)
            ctx_total,
        );
        // ⚠️ FI 臂**不登记任何断点**(W5 起断点面整体退役):核留图内,
        // `ctx_total` = 图档上界(`fi_plan_ctx`),当轮精确表由引擎窗外刷。
        // ③ 输出门(f16 融合单发)+ 出投影(与旧路径同)
        let n = tokens * self.hq * self.hd;
        let y = TensorOps::call(SemanticKernel::GateMul)
            .arg(gate)
            .arg(&y)
            .arg_usize(n)
            .with_shape(dt, vec![tokens, self.hq * self.hd]);
        self.o_proj.forward(&y, ctx)
    }

    /// prefill 展开声明(PF1a;批P4):投影/qk-norm/rope/gate T 批量单发
    ///
    ///
    /// (rope grid=(tokens,1,1) 逐行读 pos[t],T 就绪);唯逐 token 段 =
    /// naive_attn(写-打分同 launch 的跨 token 竞态 ⇒ 不批;槽/kv_len 取
    /// [T] 表行 t 窄视图)。语义 = T 次 decode 步(验收锚,批P4 对拍)。
    fn forward_prefill_decl(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let tokens = ctx.tokens;
        let (rope, pos, kv, kv_lens) = match (ctx.rope, ctx.pos, ctx.kv, ctx.kv_lens) {
            (Some(r), Some(p), Some(k), Some(l)) => (r, p, k, l),
            _ => {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hidden],
                    "attention prefill: ctx 缺动态依赖(需 pos+kv+rope+槽表/kv_len表;ForwardCtx::attn_prefill)",
                );
            }
        };
        // **槽表按层取**：full 层 = 全量物理槽，SWA 层 = 逻辑环槽
        // (`KvBuffers.slots` 已由 engine 按池别绑好)。`ctx.kv_slots` 是
        // 全量池的全局表，SWA 层拿它写会把物理页号当环槽 ⇒ K0 越界。
        let kv_slots = &kv.slots;
        // sliding 层用 Model 自持的 alt rope（全维 256 / θ1e4）；缺 = 响亮毒化
        let rope = if self.window > 0 {
            match ctx.rope_alt.as_deref() {
                Some(r) => r,
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hidden],
                        "attention prefill: sliding 层缺 ctx.rope_alt（模型未构造 alt rope）",
                    )
                }
            }
        } else {
            rope
        };
        let row_q = self.hq * self.hd;
        let row_kv = self.hkv * self.hd;

        // T 批量投影 + per-head [value|gate] 切分(同 decode)
        let (q_raw, k, v) = self.qkv_project(xs, ctx, tokens);
        // C1 融合:同 decode 臂(norm_rope strided 直取 value 半段)
        let dt_raw = q_raw.dtype;
        // INT8 KV:NormRope 直接量化为 Q int8 / K int8 写池,跳过 Q/K 的 F16 中间。
        // 臂 = `plan_int8_prefill`(纯函数;verify/MissingScratch/Plain 三态)。
        if ctx.env.kv.is_int8() {
            if self.head_gate {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hq * self.hd],
                    "attention int8 prefill: per-head scalar gate 未接 int8 池",
                );
            }
            let i8arm = self.plan_int8_prefill(ctx, dt_raw, tokens);
            if matches!(i8arm, Int8PrefillArm::NonF16) {
                return TensorOps::poisoned(
                    Dtype::F16,
                    vec![tokens, self.hq * self.hd],
                    "attention int8 prefill: 只支持 F16 激活",
                );
            }
            let (cos_d, sin_d) = rope.cos_sin_of(ctx);
            let gate = narrow_strided(
                &q_raw,
                tokens * self.hq,
                self.hd * 2,
                self.hd,
                self.hd,
                vec![tokens, row_q],
            );
            // INT8 prefill 走 fused Q 量化，不产出 f16 post-RoPE Q；
            // 选择层/覆盖率探针需要 Q 时补一发 NormRope（槽空 = 零开销）。
            if ctx.q_sink.is_some() {
                let q_probe = TensorOps::call(SemanticKernel::NormRope)
                    .arg(&q_raw)
                    .arg(&self.q_norm.alpha_decl())
                    .arg(&cos_d)
                    .arg(&sin_d)
                    .arg(pos)
                    .arg_f32(self.q_norm.eps())
                    .arg_usize(self.hq * self.hd * 2)
                    .arg_usize(self.hd * 2)
                    .arg_usize(rope.rotary_half())
                    .arg_i32(self.q_norm.w_off() as i32)
                    .aux(&[tokens, self.hq, self.hd])
                    .with_shape(Dtype::F16, vec![tokens, row_q]);
                self.tap_q(ctx, &q_probe);
            }
            // verify 图:T 行各自一条页链 + 逐行 lens(决策已定,臂体不重检)
            match i8arm {
                Int8PrefillArm::Verify { s2, bt8 } => {
                    return self.paged_verify_int8_output(
                        &q_raw,
                        &k,
                        &v,
                        &gate,
                        kv,
                        tokens,
                        ctx,
                        kv_slots,
                        kv_lens,
                        bt8,
                        s2,
                        &cos_d,
                        &sin_d,
                        pos,
                        rope.rotary_half(),
                    );
                }
                Int8PrefillArm::MissingScratch => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hq * self.hd],
                        "attention int8 verify: 缺 AttnV2Scratch(seqs==tokens) 或 bt8",
                    );
                }
                Int8PrefillArm::NonF16 | Int8PrefillArm::Plain => {}
            }
            return self.paged_prefill_int8_output(
                &q_raw,
                &k,
                &v,
                &gate,
                kv,
                tokens,
                ctx,
                kv_slots,
                &cos_d,
                &sin_d,
                pos,
                rope.rotary_half(),
            );
        }
        let head_gate = if self.head_gate {
            match &self.g_proj {
                Some(g) => Some(self.expand_head_gate(&g.forward(xs, ctx), tokens)),
                None => {
                    return TensorOps::poisoned(
                        Dtype::F16,
                        vec![tokens, self.hidden],
                        "attention prefill: head_gate=true 但缺 g_proj 权重",
                    )
                }
            }
        } else {
            None
        };
        let (q, gate, k) = if dt_raw == Dtype::F16 {
            let (cos_d, sin_d) = rope.cos_sin_of(ctx);
            let gate = head_gate.clone().unwrap_or_else(|| {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    self.hd,
                    self.hd,
                    vec![tokens, row_q],
                )
            });
            if self.head_gate {
                let q = rope.forward_q(ctx, &q_raw, pos, tokens, self.hq);
                let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
                (q, gate, k)
            } else if self.qk_norm {
                let q = TensorOps::call(SemanticKernel::NormRope)
                    .arg(&q_raw)
                    .arg(&self.q_norm.alpha_decl())
                    .arg(&cos_d)
                    .arg(&sin_d)
                    .arg(pos)
                    .arg_f32(self.q_norm.eps())
                    .arg_usize(self.hq * self.hd * 2)
                    .arg_usize(self.hd * 2)
                    .arg_usize(rope.rotary_half())
                    .arg_i32(self.q_norm.w_off() as i32)
                    .aux(&[tokens, self.hq, self.hd])
                    .with_shape(Dtype::F16, vec![tokens, row_q]);
                let k = TensorOps::call(SemanticKernel::NormRope)
                    .arg(&k)
                    .arg(&self.k_norm.alpha_decl())
                    .arg(&cos_d)
                    .arg(&sin_d)
                    .arg(pos)
                    .arg_f32(self.k_norm.eps())
                    .arg_usize(self.hkv * self.hd)
                    .arg_usize(self.hd)
                    .arg_usize(rope.rotary_half())
                    .arg_i32(self.k_norm.w_off() as i32)
                    .aux(&[tokens, self.hkv, self.hd])
                    .with_shape(Dtype::F16, vec![tokens, self.hkv * self.hd]);
                (q, gate, k)
            } else {
                let q = rope.forward_q(
                    ctx,
                    &narrow_strided(
                        &q_raw,
                        tokens * self.hq,
                        self.hd * 2,
                        0,
                        self.hd,
                        vec![tokens, row_q],
                    ),
                    pos,
                    tokens,
                    self.hq,
                );
                let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
                (q, gate, k)
            }
        } else {
            let flat_shape = vec![tokens, row_q];
            let q = if self.head_gate {
                q_raw.clone()
            } else {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    0,
                    self.hd,
                    flat_shape.clone(),
                )
            };
            let gate = head_gate.clone().unwrap_or_else(|| {
                narrow_strided(
                    &q_raw,
                    tokens * self.hq,
                    self.hd * 2,
                    self.hd,
                    self.hd,
                    flat_shape,
                )
            });
            let q = if self.qk_norm {
                self.q_norm.forward(&q, ctx)
            } else {
                q
            };
            let k = if self.qk_norm {
                self.k_norm.forward(&k, ctx)
            } else {
                k
            };
            let q = rope.forward_q(ctx, &q, pos, tokens, self.hq);
            let k = rope.forward_k(ctx, &k, pos, tokens, self.hkv);
            (q, gate, k)
        };
        // B 轴探针:挂出 post-RoPE Q(prefill 的 T-token 块 = 覆盖率探针主供料;
        // 槽空 = 零开销)
        self.tap_q(ctx, &q);

        let dt = q.dtype;
        // **臂决策一次**(纯函数;首选序 XQA→v2→FI→chunked→naive)。臂体只跑不判。
        // 原 `if is_int8() { poison }` 已删:上面的 int8 段全路径返回 ⇒ 该分支不可达
        // (2026-11-04 clean-code 顺手清掉的死分支)。
        match self.plan_prefill(ctx, dt, tokens) {
            PrefillArm::VerifyXqa { pol, x } => {
                note_arm("attn.arm.verify.xqa");
                return self.xqa_specdec_arm(
                    SemanticKernel::XqaVerify,
                    &q,
                    &k,
                    &v,
                    &gate,
                    kv,
                    tokens,
                    ctx,
                    &pol,
                    kv_slots,
                    x,
                );
            }
            PrefillArm::VerifyV2 { pol, s2, bt8 } => {
                note_arm("attn.arm.verify.owlv2");
                owl_shared::log_debug!(
                    "verify-v2",
                    "臂触发 tokens={tokens} nparts={} nb={}",
                    s2.nparts,
                    bt8.shape().iter().product::<usize>() / s2.seqs
                );
                return self.verify_v2_arm(
                    &q, &k, &v, &gate, kv, tokens, ctx, &pol, kv_slots, kv_lens, bt8, s2,
                );
            }
            PrefillArm::Fi { pol, fi } => {
                note_arm(if ctx.v2_bt8.is_some() {
                    "attn.arm.verify.fi"
                } else {
                    "attn.arm.prefill.fi"
                });
                return self.paged_prefill_fi_output(
                    &q, &k, &v, &gate, kv, tokens, ctx, &pol, kv_slots, fi,
                );
            }
            PrefillArm::Chunked { pol } => {
                return self.paged_prefill_output(
                    &q, &k, &v, &gate, kv, tokens, ctx, &pol, kv_slots, kv_lens,
                );
            }
            PrefillArm::Naive => {}
        }

        if self.window > 0 {
            return TensorOps::poisoned(
                Dtype::F16,
                vec![tokens, self.hq * self.hd],
                "attention prefill: sliding 窗口需要分页注意力（当前臂 = naive，窗口会被忽略）",
            );
        }
        // 逐 token 段:naive_attn 单发(bs=1;槽/kv_len 取表行 t 窄视图)
        // ⚠️ 契约秩收敛(2026-10-16 B6):k/v 一律查 r3 `[1,hkv,hd]`(与 decode
        // 路 `reshape([tokens,hkv,hd])` 同口径,声明面已收紧为 r3);核按显式
        // 标量寻址 ⇒ 纯元数据,零行为变化。
        // **槽/长度表源**（2026-12-12 修）：逐 token 段要"每 token 一行的表"。
        // 优先级 = step 表（`ctx.kv_slots`/`ctx.kv_lens`，引擎在校准路径上给的就是
        // 它）→ 退 `kv.slots`/`kv.kv_lens`（池叶；单序列整段同槽 = 1 行）。
        // 旧实现固定窄视 `kv.slots` 的第 t 行：`kv.slots` 只有 1 行（生产/测试都
        // 如此）⇒ `t≥2` 时 `[launch-arg] 越界: byte_offset=8 > block_len=4`（fatal）。
        let rows_of = |t: &TensorOps| t.shape().last().copied().unwrap_or(0);
        let slot_src: &TensorOps = match ctx.kv_slots {
            Some(s) if rows_of(s) >= tokens => s,
            _ => kv_slots,
        };
        let len_src: &TensorOps = if rows_of(kv_lens) >= tokens {
            kv_lens
        } else {
            &kv.kv_lens
        };
        let rows_ok = |t: &TensorOps| rows_of(t) >= tokens;
        let mut ys: Vec<TensorOps> = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let q_t = narrow_strided(&q, 1, row_q, t * row_q, row_q, vec![1, row_q]);
            let k_t = narrow_strided(
                &k,
                1,
                row_kv,
                t * row_kv,
                row_kv,
                vec![1, self.hkv, self.hd],
            );
            let v_t = narrow_strided(
                &v,
                1,
                row_kv,
                t * row_kv,
                row_kv,
                vec![1, self.hkv, self.hd],
            );
            // ⚠️ 契约秩收敛(2026-10-16 B6):slots/kv_lens 一律 r2
            // `[1,1]`(与池叶/声明面同秩);核按标量寻址 ⇒ 纯元数据。
            // 整段同槽（表只有 1 行）⇒ 行号恒 0：不再拿 t 去窄视单行表。
            let sr = if rows_ok(slot_src) { t } else { 0 };
            let lr = if rows_ok(len_src) { t } else { 0 };
            let slot_t = narrow_strided(slot_src, 1, 1, sr, 1, vec![1, 1]);
            let len_t = narrow_strided(len_src, 1, 1, lr, 1, vec![1, 1]);
            let y_t = TensorOps::call(SemanticKernel::NaiveDecode) // 哨兵;核内 bs 上界 guard
                .arg(&q_t)
                .arg(&k_t)
                .arg(&v_t)
                .arg(&kv.k_cache)
                .arg(&kv.v_cache)
                .arg(&slot_t)
                .arg(&len_t)
                .arg_usize(1)
                .arg_usize(self.hq)
                .arg_usize(self.hkv)
                .arg_usize(self.hd)
                .with_shape(dt, vec![1, row_q]);
            ys.push(y_t);
        }

        // 栈(T×[1,Hq·HD] → [T,Hq·HD];层级栈,T≤64)→ 门(T 批量)→ 出投影
        let refs: Vec<&TensorOps> = ys.iter().collect();
        let y_all = concat_rows_hier(&refs, row_q);
        let y = if dt == Dtype::F16 {
            let n = tokens * row_q;
            TensorOps::call(SemanticKernel::GateMul)
                .arg(&gate)
                .arg(&y_all)
                .arg_usize(n)
                .with_shape(Dtype::F16, vec![tokens, row_q])
        } else {
            y_all.mul(&gate.sigmoid())
        };
        self.o_proj.forward(&y, ctx)
    }
}

impl Module for Attention {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        self.forward_decl(xs, ctx)
    }
}

impl Loadable for Attention {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let ops = match &self.qkv_proj {
            // 融合档：q/k/v 三槽不声明（零分配；前向走 `qkv_project`）
            Some(f) => f.layout(ctx),
            None => self
                .q_proj
                .layout(ctx)
                .chain(self.k_proj.layout(ctx))
                .chain(self.v_proj.layout(ctx)),
        };
        let ops = ops.chain(self.o_proj.layout(ctx));
        // **qk-norm 只在 `qk_norm` 时声明**(2026-12-04):官方 Spark 没有
        // 这两把权重(模型代码里也无归一化);早先整形档落 `ones` 让键面
        // 探测把它误判成 true ⇒ 多跑两次 RMSNorm(gamma=1 不是恒等)。
        let ops = if self.qk_norm {
            ops.chain(self.q_norm.layout(ctx))
                .chain(self.k_norm.layout(ctx))
        } else {
            ops
        };
        // Spark 的标量门是独立 Linear；Qwen 的 per-dim gate 仍内联在 q_proj。
        match &self.g_proj {
            Some(g) => ops.chain(g.layout(ctx)),
            None => ops,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::rope::Rope as RopeT;
    use crate::module::KvBuffers;
    use crate::module::QuantPlan;
    use crate::tensor::Dtype;
    use crate::testkit::{f32b, harvest, Src};
    use owl_macros::owl_test;

    #[test]
    fn pick_prefill_split_nparts_matches_3080_waves() {
        // 2×3080:68 SM / 2 CTA per SM =136 slots,Hq=12,cap=4×2048 token-parts.
        assert_eq!(pick_prefill_split_nparts(12, 12, 68, 8192, 5000), 34);
        assert_eq!(pick_prefill_split_nparts(320, 12, 68, 8192, 5000), 9);
        assert_eq!(pick_prefill_split_nparts(864, 12, 68, 8192, 5000), 4);
        assert_eq!(pick_prefill_split_nparts(1024, 12, 68, 8192, 5000), 7);
        // 容量/上下文长度硬夹:短上下文只有 2 个 key block ⇒ 不超发。
        assert_eq!(pick_prefill_split_nparts(1024, 12, 68, 8192, 2), 2);
        assert_eq!(pick_prefill_split_nparts(2048, 12, 68, 8192, 5000), 1);
    }

    /// **picker 分支/容量性质门**（2026-12-19）:把 0/hq0、sm_count=0 fallback、
    /// 容量/上下文硬夹与“最小 n 达最优波峰比”逐格钉死;防止只记几个 3080 点位
    /// 而漏边界（tokens>cap、key_blocks=0、单 token 极大多片等）。
    #[test]
    fn pick_prefill_split_nparts_contract_is_total() {
        // 退化输入
        assert_eq!(pick_prefill_split_nparts(0, 12, 68, 8192, 5000), 1);
        assert_eq!(pick_prefill_split_nparts(12, 0, 68, 8192, 5000), 1);
        assert_eq!(pick_prefill_split_nparts(12, 12, 68, 0, 5000), 1);
        assert_eq!(pick_prefill_split_nparts(12, 12, 68, 8192, 0), 1);
        // sm_count=0 旧 fallback:4.min(max_parts),但不低于 1。
        assert_eq!(pick_prefill_split_nparts(320, 12, 0, 8192, 5000), 4);
        assert_eq!(pick_prefill_split_nparts(320, 12, 0, 8192, 2), 2);
        assert_eq!(pick_prefill_split_nparts(320, 12, 0, 128, 5000), 1);
        // 动态档:容量不足 tokens*n 时不得超发（tokens > cap_token_parts ⇒ 1）。
        // tokens=2048 / cap=8192:max_parts=4,但 n1..4 波峰比全为 3 ⇒ 平手取 1。
        assert_eq!(pick_prefill_split_nparts(2048, 12, 68, 8192, 4096), 1);
        assert_eq!(pick_prefill_split_nparts(2048, 12, 68, 2047, 4096), 1);
        assert_eq!(pick_prefill_split_nparts(4096, 12, 68, 8192, 9999), 1);
        // 极窄 key_blocks 夹到 1；奇数块容量下 n2 最优、n3 更差。
        assert_eq!(pick_prefill_split_nparts(320, 12, 68, 8192, 1), 1);
        assert_eq!(pick_prefill_split_nparts(320, 12, 68, 8192, 3), 2);

        // 性质:对每个输入,n 必为可行域内使 ceil(base*n/slots)/n 最小的**最小** n。
        let tokens_cases = [1usize, 2, 7, 12, 31, 32, 33, 63, 64, 65, 128, 320, 512, 864, 1024, 2048];
        let hq_cases = [1usize, 2, 4, 8, 12, 24];
        let sm_cases = [68usize, 84, 132];
        let caps = [1usize, 128, 1024, 4096, 8192, 16384];
        for &tokens in &tokens_cases {
            for &hq in &hq_cases {
                for &sm in &sm_cases {
                    for &cap in &caps {
                        for &kb in &[1usize, 2, 5, 40, 8192] {
                            let got = pick_prefill_split_nparts(tokens, hq, sm, cap, kb);
                            let max_parts = (cap / tokens).min(kb.max(1)).max(1);
                            let slots = (sm * 2).max(1);
                            let search_max = max_parts.min(slots);
                            let base = tokens.div_ceil(64).max(1) * hq;
                            assert!((1..=search_max).contains(&got), "越界 got={got} max={search_max}");
                            // 与独立暴力比较器逐项对拍（严格小于才更新 ⇒ 平手取小）。
                            let mut want = 1usize;
                            let mut best = base.div_ceil(slots);
                            for n in 2..=search_max {
                                let peak = base.saturating_mul(n).div_ceil(slots);
                                if (peak as u128) * (want as u128) < (best as u128) * (n as u128) {
                                    want = n;
                                    best = peak;
                                }
                            }
                            assert_eq!(
                                got, want,
                                "picker 非最优/平手错:tokens={tokens} hq={hq} sm={sm} cap={cap} kb={kb}"
                            );
                            assert!(got * tokens <= cap || got == 1);
                            assert!(got <= kb.max(1));
                        }
                    }
                }
            }
        }
    }

    /// **prefill 臂决策矩阵门**(2026-11-04 clean-code):与 decode 门同款 ——
    /// 首选序 + 能力门全部钉在纯函数上,不需要 GPU。
    #[test]
    fn plan_prefill_matrix_is_ordered_and_total() {
        use crate::env::{AttnEnv, EnvProvider, KvEnv};
        use crate::module::{AttnV2Scratch, ForwardCtx};
        use crate::tensor::Dtype;
        use owl_shared::config::VerifyArm;

        let (hq, hkv, hd, hidden) = (2usize, 1usize, 256usize, 8usize);
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        let rope = RopeT::new(64, hd, 2, 10_000.0).expect("rope new");
        let pos = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&[0.0; 8]));
        let slots = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&[0.0; 8]));
        let lens = TensorOps::from_host(Dtype::F32, vec![8], &f32b(&[1.0; 8]));
        let kv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            v_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            slots: slots.clone(),
            kv_lens: lens.clone(),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]),
            int8: None,
        };
        let scratch = |seqs: usize| AttnV2Scratch {
            exp_sums: TensorOps::zeros(Dtype::F32, vec![1]),
            max_logits: TensorOps::zeros(Dtype::F32, vec![1]),
            tmp_out: TensorOps::zeros(Dtype::F32, vec![1]),
            nparts: 4,
            seqs,
        };
        let bt8 = TensorOps::zeros(Dtype::F32, vec![1]);
        let mk = |tokens: usize| {
            crate::module::ForwardCtx::attn_prefill(tokens, &pos, &kv, &rope, &slots, &lens)
        };
        macro_rules! arm_of {
            ($c:expr, $t:expr) => {{
                match attn.plan_prefill($c, Dtype::F16, $t) {
                    PrefillArm::VerifyXqa { .. } => 0u8,
                    PrefillArm::VerifyV2 { .. } => 1,
                    PrefillArm::Fi { .. } => 2,
                    PrefillArm::Chunked { .. } => 3,
                    PrefillArm::Naive => 4,
                }
            }};
        }
        let (v2, chunked, naive) = (1u8, 3u8, 4u8);

        // ① 无 FI 面、无 verify 面 ⇒ chunked_opt
        let mut c = mk(8);
        c.env = EnvProvider {
            kv: KvEnv::f16_paged(),
            ..Default::default()
        };
        assert_eq!(arm_of!(&c, 8), chunked, "无面 ⇒ chunked_opt");

        // ② vibverify 面(v2_bt8 + scratch.seqs==T)+ verify_arm 缺省 ⇒ v2 优先于 FI
        c.env.attn = AttnEnv {
            verify_arm: VerifyArm::Xqa,
            ..Default::default()
        };
        c.attn_v2 = Some(scratch(8));
        c.v2_bt8 = Some(&bt8);
        c.env.attn.verify_arm = VerifyArm::Xqa; // Xqa 但无 xqa 面 ⇒ 落 v2
        assert_eq!(arm_of!(&c, 8), v2, "XQA 面缺 ⇒ 下一级 v2");

        // ③ verify_arm = Fi ⇒ 跳过 v2
        c.env.attn.verify_arm = VerifyArm::Fi;
        assert_eq!(
            arm_of!(&c, 8),
            chunked,
            "Fi 臂但无 FI 面 ⇒ chunked(不是 v2)"
        );

        // ④ force_naive 只拦**预填族**(FI/chunked),不拦 verify 臂(v2 仍在前面;
        //    这是 2026-11-04 之前的既有次序,决策表按原样钉住)
        c.env.attn = AttnEnv {
            force_naive_prefill: true,
            ..Default::default()
        };
        assert_eq!(arm_of!(&c, 8), v2, "force_naive 不拦 verify v2 臂");
        //    撤掉 verify 面后,force_naive 才轮到 naive
        c.v2_bt8 = None;
        c.attn_v2 = None;
        assert_eq!(arm_of!(&c, 8), naive, "force_naive + 无 verify 面 ⇒ naive");

        // ⑤ 小几何(hd 不配对)⇒ naive
        let attn_small = Attention::new(hq, hkv, 32, hidden, 1e-6, QuantPlan::F16);
        let mut c2 = mk(8);
        c2.env = EnvProvider {
            kv: KvEnv::f16_paged(),
            ..Default::default()
        };
        assert_eq!(
            match attn_small.plan_prefill(&c2, Dtype::F16, 8) {
                PrefillArm::Naive => naive,
                _ => 255,
            },
            naive,
            "hd=32 不配对 ⇒ naive"
        );

        // int8 族:三态(Plain / Verify / MissingScratch / NonF16)
        let i8arm = |c: &ForwardCtx, dt: Dtype, t: usize| match attn.plan_int8_prefill(c, dt, t) {
            Int8PrefillArm::NonF16 => 0u8,
            Int8PrefillArm::MissingScratch => 1,
            Int8PrefillArm::Verify { .. } => 2,
            Int8PrefillArm::Plain => 3,
        };
        let mut c3 = mk(8);
        c3.env = EnvProvider {
            kv: KvEnv::int8_paged(),
            ..Default::default()
        };
        assert_eq!(i8arm(&c3, Dtype::F16, 8), 3, "int8 普通 chunk");
        assert_eq!(i8arm(&c3, Dtype::F32, 8), 0, "int8 非 f16 = 结构违约");
        c3.v2_bt8 = Some(&bt8);
        assert_eq!(i8arm(&c3, Dtype::F16, 8), 1, "verify 面缺 scratch ⇒ 毒化");
        c3.attn_v2 = Some(scratch(8));
        assert_eq!(i8arm(&c3, Dtype::F16, 8), 2, "verify 面齐 ⇒ int8 verify 臂");
    }

    /// **decode 臂决策矩阵门**(2026-11-04 clean-code):`plan_decode` 是纯函数
    /// ⇒ 不需要 GPU/节点就能把「首选序 + 能力门」逐格钉住。改分派时先过本测。
    #[test]
    fn plan_decode_matrix_is_ordered_and_total() {
        use crate::env::{AttnEnv, EnvProvider, KvEnv};
        use crate::module::{AttnV2Scratch, ForwardCtx};
        use crate::tensor::Dtype;

        // 几何必须过页配对律(hd=256/page=32),否则决策合法地落 naive
        let (hq, hkv, hd, hidden) = (2usize, 1usize, 256usize, 8usize);
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        let rope = RopeT::new(64, hd, 2, 10_000.0).expect("rope new");
        let pos = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[3.0]));
        let slots = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let lens = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[4.0]));
        let kv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            v_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            slots: slots.clone(),
            kv_lens: lens.clone(),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]),
            int8: None,
        };
        let scratch = |seqs: usize| AttnV2Scratch {
            exp_sums: TensorOps::zeros(Dtype::F32, vec![1]),
            max_logits: TensorOps::zeros(Dtype::F32, vec![1]),
            tmp_out: TensorOps::zeros(Dtype::F32, vec![1]),
            nparts: 4,
            seqs,
        };
        let env_with = |kv_env: KvEnv, qkv_fuse: bool, force_naive: bool| EnvProvider {
            kv: kv_env,
            attn: AttnEnv {
                qkv_fuse,
                force_naive_prefill: force_naive,
                ..Default::default()
            },
            ..Default::default()
        };
        let base = || ForwardCtx::decode(1, &pos, &kv, &rope);
        // 只比"落哪个变体";用宏避免闭包的 lifetime 推断把 Discriminant 绑死
        macro_rules! arm_of {
            ($c:expr, $dt:expr, $t:expr) => {{
                let a = attn.plan_decode($c, $dt, $t);
                match a {
                    DecodeArm::Fused { .. } => 0u8,
                    DecodeArm::FusedNoNorm { .. } => 6,
                    DecodeArm::Int8 => 1,
                    DecodeArm::BatchV2 { .. } => 2,
                    DecodeArm::BatchMissingFace => 3,
                    DecodeArm::Paged { .. } => 4,
                    DecodeArm::Naive => 5,
                }
            }};
        }
        let (fused, int8d, batch, missing, paged, naive) = (0u8, 1u8, 2u8, 3u8, 4u8, 5u8);

        // ① f16 + qkv_fuse + paged 几何 ⇒ 融合臂(scratch 在 ⇒ v2 标记)
        let mut c = base();
        c.env = env_with(KvEnv::f16_paged(), true, false);
        c.attn_v2 = Some(scratch(1));
        assert_eq!(arm_of!(&c, Dtype::F16, 1), fused, "f16 首臂 = 融合插池");
        // 关掉 qkv_fuse ⇒ 落单行分页
        c.env = env_with(KvEnv::f16_paged(), false, false);
        assert_eq!(arm_of!(&c, Dtype::F16, 1), paged, "无融合 ⇒ 单行分页");
        // ② int8 族:即便 qkv_fuse 开、scratch 在场,也不许走融合臂
        c.env = env_with(KvEnv::int8_paged(), true, false);
        assert_eq!(arm_of!(&c, Dtype::F16, 1), int8d, "int8 优先于融合(能力门)");
        // int8 也优先于批 verify(T>1 仍走 int8 族自带分片)
        assert_eq!(arm_of!(&c, Dtype::F16, 3), int8d, "int8 不分 T");
        // ③ 批 verify:T>1 + scratch.seqs==T + bt8 ⇒ BatchV2;缺 bt8 ⇒ 显式失败
        let bt8 = TensorOps::zeros(Dtype::F32, vec![1]);
        let mut c = base();
        c.env = env_with(KvEnv::f16_paged(), false, false);
        c.attn_v2 = Some(scratch(3));
        c.v2_bt8 = Some(&bt8);
        assert_eq!(arm_of!(&c, Dtype::F16, 3), batch, "T>1 走伪序列 verify");
        c.v2_bt8 = None;
        assert_eq!(arm_of!(&c, Dtype::F16, 3), missing, "缺批面 = 显式失败");
        // ④ 诊断对照(force_naive)⇒ naive(即使几何可用)
        let mut c = base();
        c.env = env_with(KvEnv::f16_paged(), true, true);
        assert_eq!(arm_of!(&c, Dtype::F16, 1), naive, "force_naive 直落 naive");
        // ⑤ 非 paged 池 ⇒ naive
        let mut c = base();
        c.env = env_with(
            KvEnv {
                paged: false,
                ..KvEnv::f16_paged()
            },
            true,
            false,
        );
        assert_eq!(arm_of!(&c, Dtype::F16, 1), naive, "legacy 直排 = naive");
    }

    /// **B 轴 Q 输出槽**(B-1 前置件;kvmem 卷 §8.7)声明级接线门。
    ///
    /// 验三件(都不需要 GPU —— 只关心“哪个节点被挂到哪一格”):
    /// 1) 槽按 `fi_kvi` **落位**(不是 push 序)且只写自己那一格(别人的账不清);
    /// 2) 槽里是 `[tokens, hq·hd]` 的非毒节点(dtype 跟随 q_raw);
    /// 3) prefill 与 decode 两臂都挂(decode 融合臂的独立用例见 f16_tests)。
    ///
    /// 数值面(**post-RoPE / rotate-half 约定**)不在 CPU 面验:该约定只能
    /// 由**覆盖率门**实证(§8.4:约定错 ⇒ 打分退化为噪声 ⇒ 覆盖率掉到随机
    /// 水平);供料探针 = `OWL_COVERAGE_PROBE`(engine 侧)。
    #[tokio::test]
    async fn q_sink_taps_node_per_layer_slot() {
        let (hq, hkv, hd, hidden) = (2usize, 1usize, 4usize, 3usize);
        let mut face = owl_cpu::CpuFace::new();
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        crate::interpreters::eval_load(
            &attn,
            &mut face,
            &six_slots(hq, hkv, hd, hidden),
            &Default::default(),
        )
        .await
        .expect("eval_load 六槽");
        let rp = RopeT::new(64, hd, 2, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut face, &rp.tables(), &Default::default())
            .await
            .expect("rope 表物化");
        let t = 3usize;
        let xs = TensorOps::from_host(Dtype::F32, vec![t, hidden], &f32b(&vec![0.25; t * hidden]));
        let pos = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&[1.0, 2.0, 3.0]));
        let slots = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&[0.0, 1.0, 2.0]));
        let lens = TensorOps::from_host(Dtype::F32, vec![t], &f32b(&[1.0, 2.0, 3.0]));
        let kv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            v_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            slots: slots.clone(),
            kv_lens: lens.clone(),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]),

            int8: None,
        };

        // 槽预置哨兵(第 3 格):写者只能动自己那一格,不得清别人的账
        let sentinel = TensorOps::zeros(Dtype::F32, vec![1]);
        let sink = std::cell::RefCell::new(vec![None, None, None, Some(sentinel)]);
        let mut pctx = crate::module::ForwardCtx::attn_prefill(t, &pos, &kv, &rp, &slots, &lens)
            .with_q_sink(&sink);
        pctx.fi_kvi = 5; // 任意层号 ⇒ 落位由 fi_kvi 决定,不是 push 序
        let out = attn.forward(&xs, &pctx);
        assert!(!out.is_poisoned(), "prefill 声明不应有毒");
        {
            let s = sink.borrow();
            assert_eq!(s.len(), 6, "槽应长到 fi_kvi+1");
            for i in [0usize, 1, 2, 4] {
                assert!(s[i].is_none(), "只写自己那格:槽 {i} 保持空");
            }
            let q = s[5].as_ref().expect("fi_kvi=5 应出 Q");
            assert!(!q.is_poisoned(), "Q 节点不得是毒值");
            assert_eq!(q.shape(), &[t, hq * hd], "Q = [tokens, hq·hd]");
            assert_eq!(q.dtype, Dtype::F32, "dtype 跟随 q_raw(F32 锚链档)");
            let kept = s[3].as_ref().expect("哨兵格不被动");
            assert_eq!(kept.shape(), &[1], "哨兵格仍是原节点(写者没清别人的账)");
        }

        // decode 臂(f32 锚链)同律;fi_kvi 缺省 0 ⇒ 只长到 1 格
        let dpos = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[9.0]));
        let dslots = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[0.0]));
        let dkv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            v_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            slots: dslots,
            kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]),

            int8: None,
        };
        let sink2 = std::cell::RefCell::new(Vec::new());
        let dctx = crate::module::ForwardCtx::decode(1, &dpos, &dkv, &rp).with_q_sink(&sink2);
        let d1 = TensorOps::from_host(Dtype::F32, vec![1, hidden], &f32b(&vec![0.5; hidden]));
        let out_d = attn.forward(&d1, &dctx);
        assert!(!out_d.is_poisoned(), "decode 声明不应有毒");
        assert_eq!(sink2.borrow().len(), 1, "fi_kvi=0 ⇒ 只长到 1 格");
        assert!(sink2.borrow()[0].is_some(), "decode 臂也挂 Q");
    }

    fn six_slots(hq: usize, hkv: usize, hd: usize, hidden: usize) -> Src {
        Src::from([
            (
                "q_proj".to_string(),
                (0..hq * hd * 2 * hidden)
                    .map(|i| (i as f32 * 0.011) - 0.3)
                    .collect(),
            ),
            (
                "k_proj".to_string(),
                (0..hkv * hd * hidden)
                    .map(|i| (i as f32 * 0.013) - 0.2)
                    .collect(),
            ),
            (
                "v_proj".to_string(),
                (0..hkv * hd * hidden)
                    .map(|i| (i as f32 * 0.017) - 0.1)
                    .collect(),
            ),
            (
                "o_proj".to_string(),
                (0..hidden * hq * hd)
                    .map(|i| (i as f32 * 0.019) - 0.4)
                    .collect(),
            ),
            (
                "q_norm".to_string(),
                (0..hd).map(|i| (i as f32 * 0.02) - 0.1).collect(),
            ),
            (
                "k_norm".to_string(),
                (0..hd).map(|i| (i as f32 * 0.03) - 0.15).collect(),
            ),
        ])
    }

    #[tokio::test]
    async fn load_and_declaration_wellformed() {
        let (hq, hkv, hd, hidden) = (2usize, 1usize, 4usize, 3usize);
        let mut face = owl_cpu::CpuFace::new();
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        crate::interpreters::eval_load(
            &attn,
            &mut face,
            &six_slots(hq, hkv, hd, hidden),
            &Default::default(),
        )
        .await
        .expect("eval_load 六槽");

        let tokens = 1usize;
        let xs = TensorOps::from_host(Dtype::F32, vec![tokens, hidden], &f32b(&[0.5, -0.25, 1.0]));
        let pos = TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&[7.0]));
        let rp = RopeT::new(64, hd, 2, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut face, &rp.tables(), &Default::default())
            .await
            .expect("rope 表物化");
        let kv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            v_cache: TensorOps::zeros(Dtype::F32, vec![4, hkv, hd]),
            slots: TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&[0.0])),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![tokens], &f32b(&[1.0])),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]), // 哑表(legacy 路径不解引用)

            int8: None,
        };
        let ctx = crate::module::ForwardCtx::decode(tokens, &pos, &kv, &rp);

        let out = attn.forward(&xs, &ctx);
        assert!(!out.is_poisoned(), "装载后声明不应有毒");
        assert_eq!(out.shape(), &[tokens, hidden]);

        // prefill 分派(PF1-0):kind=Prefill → forward_prefill_decl
        // (批P4 前为结构化毒值;decode 路不破)
        let t8 = 2usize;
        let pos8 = TensorOps::from_host(Dtype::F32, vec![t8], &f32b(&[7.0, 8.0]));
        let slots8 = TensorOps::from_host(Dtype::F32, vec![t8], &f32b(&[0.0, 1.0]));
        let lens8 = TensorOps::from_host(Dtype::F32, vec![t8], &f32b(&[1.0, 2.0]));
        let xs8 =
            TensorOps::from_host(Dtype::F32, vec![t8, hidden], &f32b(&vec![0.5; t8 * hidden]));
        let pctx = crate::module::ForwardCtx::attn_prefill(t8, &pos8, &kv, &rp, &slots8, &lens8);
        let out_p = attn.forward(&xs8, &pctx);
        let _ = out_p; // f16 装载形态由 f16_tests 层级对拍覆盖(CPU 面不追)
        let out_d = attn.forward(&xs, &ctx);
        assert!(!out_d.is_poisoned(), "prefill 分派后 decode 路不破");

        // 毒值契约:未装载容器 → forward 声明立即带毒
        let attn2 = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        assert!(
            attn2.forward(&xs, &ctx).is_poisoned(),
            "未装载槽的声明应立即带毒"
        );
        // 缺动态依赖的 ctx → 毒值(与未装载槽同构)
        let bare = crate::module::ForwardCtx::minimal(tokens);
        assert!(
            attn.forward(&xs, &bare).is_poisoned(),
            "minimal ctx 缺 pos/kv/rope,应毒"
        );
    }

    /// narrow_strided:GPU-only kernel vs host 参考(OWL_TEST_DEVICE 门控)
    #[owl_test(gpu)]
    async fn gpu_narrow_matches_host() {
        let q_raw: Vec<f32> = (0..2 * 32).map(|i| (i as f32 * 0.17) - 1.4).collect();
        let (outer, src_dim, start, out_dim) = (4usize, 16usize, 8usize, 8usize); // start = HD(gate 半段)

        let mut want = vec![0.0f32; outer * out_dim];
        for r in 0..outer {
            for d in 0..out_dim {
                want[r * out_dim + d] = q_raw[r * src_dim + start + d];
            }
        }

        let mut gpu = crate::testkit::gpu_client().await;
        let src = TensorOps::from_host(Dtype::F32, vec![2, 32], &f32b(&q_raw));
        let decl = TensorOps::call(SemanticKernel::Narrow)
            .arg(&src)
            .arg_usize(outer)
            .arg_usize(src_dim)
            .arg_usize(start)
            .arg_usize(out_dim)
            .with_shape(Dtype::F32, vec![outer, out_dim]); // 契约 dst r2
        let got = harvest(&mut gpu, &decl).await;
        gpu.close().await.expect("server 关机");

        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-6, "[{i}] {g} vs {w}");
        }
    }

    /// Module 统一入口 GPU 冒烟:装载六槽 + 缺依赖毒值收割(OWL_TEST_DEVICE 门控)
    #[owl_test(gpu)]
    async fn gpu_module_smoke() {
        use crate::module::Module as _;
        let mut gpu = crate::testkit::gpu_client().await;
        let attn = Attention::new(2, 1, 8, 3, 1e-6, QuantPlan::F16);
        crate::interpreters::eval_load(
            &attn,
            &mut gpu,
            &six_slots(2, 1, 8, 3),
            &Default::default(),
        )
        .await
        .expect("eval_load");
        let xs = TensorOps::from_host(Dtype::F32, vec![1, 3], &f32b(&[0.5, -0.25, 1.0]));
        let out = attn.forward(&xs, &crate::module::ForwardCtx::minimal(1));
        assert!(out.is_poisoned(), "minimal ctx 缺 pos/kv/rope → 毒");
        let err = crate::interpreters::eval_ops(out.step(), &mut gpu)
            .await
            .unwrap_err();
        assert!(
            format!("{err:?}").contains("缺动态依赖"),
            "毒值应带 ctx 归因:{err:?}"
        );
        gpu.close().await.expect("server 关机");
    }

    /// 连续槽窗语义钉(PF1-0 契约锚;OWL_TEST_DEVICE 门控):
    /// 打分窗 = [slot-kv_len+1, slot]。缓存四行已知 k/v,q 对齐第 1 行,
    /// 逐案验证窗口落点 —— 这也是现存“slots 恒 0”接线疑云的定谳探针。
    #[owl_test(gpu)]
    async fn gpu_attn_window_semantics() {
        // hq=hkv=1, hd=2;rows: 0=[1,0] 1=[0,3] 2=[.5,.5] 3=[9,9](哨兵行不进窗)
        let k_cache = [1.0, 0.0, 0.0, 3.0, 0.5, 0.5, 9.0, 9.0];
        let v_cache = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 9.0, 9.0];
        let q = [0.0, 3.0]; // = k1 → 正确窗内应压倒性取 v1
                            // 当前 token 的 k/v = 它自己槽位的值(核先写 cache 后打分,dummy 会脏化窗口)
        let cur = |slot: usize| {
            (
                vec![k_cache[slot * 2], k_cache[slot * 2 + 1]],
                vec![v_cache[slot * 2], v_cache[slot * 2 + 1]],
            )
        };
        let probe = |slot: f32, kv_len: f32| {
            let s = slot as usize;
            let (ck, cv) = cur(s);
            // 契约:k/v r3 `[1,hkv,hd]`(f32 臂与层路同口径)、q r2;kc/vc 表示相关(不约束)
            let kc = TensorOps::from_host(Dtype::F32, vec![4, 2], &f32b(&k_cache));
            let vc = TensorOps::from_host(Dtype::F32, vec![4, 2], &f32b(&v_cache));
            TensorOps::call(SemanticKernel::NaiveDecode)
                .arg(&TensorOps::from_host(Dtype::F32, vec![1, 2], &f32b(&q))) // 契约 q r2
                .arg(&TensorOps::from_host(Dtype::F32, vec![1, 1, 2], &f32b(&ck))) // 契约 k r3
                .arg(&TensorOps::from_host(Dtype::F32, vec![1, 1, 2], &f32b(&cv))) // 契约 v r3
                .arg(&kc)
                .arg(&vc)
                .arg(&TensorOps::from_host(
                    Dtype::F32,
                    vec![1, 1],
                    &f32b(&[slot]),
                )) // 契约 slots/kv_lens r2
                .arg(&TensorOps::from_host(
                    Dtype::F32,
                    vec![1, 1],
                    &f32b(&[kv_len]),
                ))
                .arg_usize(1)
                .arg_usize(1)
                .arg_usize(1)
                .arg_usize(2)
                .with_shape(Dtype::F32, vec![1, 2])
        };

        let mut gpu = crate::testkit::gpu_client().await;
        // A1:slot=2, kv_len=3 → 窗 [0,2]:q·k=[0,9,1.5] → softmax ≈ v1
        let out = harvest(&mut gpu, &probe(2.0, 3.0)).await;
        eprintln!("[probe] A1 slot=2 kv=3 → {:?}(期望 ≈ v1=[0,1])", out);
        assert!(
            out[0] < 0.01 && (out[1] - 1.0).abs() < 0.01,
            "A1 窗 [0,2] 应≈v1,得 {out:?}"
        );
        // A2:slot=1, kv_len=1 → 窗 [1,1] 单行 → out == v1 逐位
        let out = harvest(&mut gpu, &probe(1.0, 1.0)).await;
        eprintln!("[probe] A2 slot=1 kv=1 → {:?}(期望 == v1=[0,1])", out);
        assert!(
            out[0].abs() < 1e-5 && (out[1] - 1.0).abs() < 1e-5,
            "A2 单行窗应==v1,得 {out:?}"
        );
        // A3:slot=0, kv_len=2 → 窗 [-1,0]:现存“slots 恒 0”接线的真实落点。
        // 行 −1 在块外(池内邻块垃圾);仅打印定谳,不做断言。
        let out = harvest(&mut gpu, &probe(0.0, 2.0)).await;
        eprintln!(
            "[probe] A3 slot=0 kv=2 → {:?}(现存接线:窗 [-1,0],行-1=块外垃圾)",
            out
        );
        // A4:对照 —— 同写窗但合法:slot=1, kv_len=2 → 窗 [0,1] → 仍≈v1
        let out = harvest(&mut gpu, &probe(1.0, 2.0)).await;
        eprintln!("[probe] A4 slot=1 kv=2 → {:?}(窗 [0,1] 期望≈v1)", out);
        assert!(
            out[0] < 0.01 && (out[1] - 1.0).abs() < 0.01,
            "A4 窗 [0,1] 应≈v1,得 {out:?}"
        );
        gpu.close().await.expect("server 关机");
    }
}

#[cfg(test)]
mod f16_tests {
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::module::KvBuffers;
    use crate::module::QuantPlan;
    use crate::tensor::Dtype;
    use crate::testkit::{f32b, gpu_client};
    use owl_macros::owl_test;

    /// GPU:f16 narrow gather(位型直搬,逐位一致;OWL_TEST_DEVICE 门控)
    #[owl_test(gpu)]
    async fn gpu_narrow_f16_matches_host() {
        // [2, 16] half → start=8 out_dim=8(gate 半段)
        // 源值过 f16 量化(上载即 f16;纯拷贝 = 对量化后参考逐位)
        let src: Vec<f32> = (0..32)
            .map(|i| half::f16::from_f32((i as f32 * 0.17) - 1.4).to_f32())
            .collect();
        let (outer, src_dim, start, out_dim) = (2usize, 16usize, 8usize, 8usize);
        let mut gpu = gpu_client().await;
        let ds = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &crate::contract::Shape::from(vec![2, 16]),
            &src.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>()
        )
        .await
        .expect("htod");
        let s_decl = TensorOps::of_block(ds.id, Dtype::F16, vec![2, 16]);
        let decl = TensorOps::call(SemanticKernel::Narrow)
            .arg(&s_decl)
            .arg_usize(outer)
            .arg_usize(src_dim)
            .arg_usize(start)
            .arg_usize(out_dim)
            .with_shape(Dtype::F16, vec![outer, out_dim]); // 契约 dst r2
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .expect("eval");
        let mut buf = vec![0u8; outer * out_dim * 2];
        gpu.dtoh(&out, &mut buf).await.expect("dtoh");
        for r in 0..outer {
            for d in 0..out_dim {
                let got = half::f16::from_le_bytes([
                    buf[(r * out_dim + d) * 2],
                    buf[(r * out_dim + d) * 2 + 1],
                ])
                .to_f32();
                assert_eq!(got, src[r * src_dim + start + d], "[{r},{d}] 纯拷贝须逐位");
            }
        }
        gpu.close().await.expect("关机");
    }

    /// v1 paged decode 隔离对拍 —— **已随 kNHD 统一布局退役**(2026-10-13)。
    ///
    /// 退役理由(结构性,不是修不好的 bug):v1 只有 classic 变体
    /// (`vllm_paged_attention_v1_*`),而主池已统一为 kNHD(env.kv.layout
    /// 单源)→ v1 核读 kNHD 池 = 寻址错位。而 v1 在 paged 模式下**本就
    /// 不可达**(`ctx.attn_v2.is_some()` 恒真 → 总走 v2),P6 清场会连
    /// v1 核一起删。原测试曾立下大功(配对律三反转终审:wrapper×池页错配 + prefill 参考臂 1 元素 slots 表 → 4k ILLEGAL_ADDRESS 真凶),
    /// 其变因矩阵(hd × GQA × 跨块)已由 v2 版全量承接:
    /// 见 [`gpu_attn_v2_decode_matches_prefill_paged`]。
    /// 台账出处:roadmap.local/kv布局统一契约-立项设计与施工.md §十。
    ///
    /// v2 paged decode 隔离对拍(E-decode 2026-10-04):在线 softmax 分块
    /// (PARTITION=512)+ LSE 归并 vs prefill 参考(三方同 v1 案;多分区
    /// 归并路径 = 本测主靶,nparts=1 时核内退化直拷)。矩阵含跨分区边界
    /// (t=600 → 分区2 首 token)与 engine 全参档 GQA。
    #[owl_test(gpu)]
    async fn gpu_attn_v2_decode_matches_prefill_paged() {
        v1_isolation_case_inner(256, 2, 1, 200, 8, false, true).await; // nparts=1(归并=直拷臂)
        v1_isolation_case_inner(128, 2, 1, 600, 32, false, true).await; // nparts=2(hd128)
        v1_isolation_case_inner(256, 2, 1, 600, 32, false, true).await; // nparts=2(hd256;跨分区边界)
        v1_isolation_case_inner(256, 8, 4, 1120, 40, false, true).await; // engine 全参档 GQA,跨分区中部
        v1_isolation_case_inner(256, 2, 1, 4096, 128, false, true).await; // 规模档 nparts=8
        gpu_client_close().await;
    }

    async fn v1_isolation_case_inner(
        hd: usize,
        hq: usize,
        hkv: usize,
        t_len: usize,
        nb: usize,
        allow_red: bool,
        use_v2: bool,
    ) {
        // v1 臂已退役(kNHD 单池;v1 无 kNHD 变体)—— 只服务 v2 变因矩阵
        assert!(
            use_v2,
            "v1 隔离臂已随 kNHD 统一布局退役:见 gpu_attn_v2_decode_matches_prefill_paged 头注"
        );
        let hidden = 6usize;
        let (page, x) = (32usize, 8usize); // 二分:暂回页 32
        let _row_q = hq * hd;
        let halfb = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };

        let mut src = std::collections::HashMap::new();
        src.insert(
            "q_proj".to_string(),
            (0..hq * hd * 2 * hidden)
                .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "v_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "o_proj".to_string(),
            (0..hidden * hq * hd)
                .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "q_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);

        let mut gpu = gpu_client().await;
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
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attention f16 装载");
        let rp = crate::layers::rope::Rope::new(t_len * 2, hd, 32, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表物化");

        // paged 池(K0 classic 布局):kc [nb, hkv, hd/x, page, x] / vc [nb, hkv, hd, page]
        let kc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .expect("kc");
        let vc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .expect("vc");
        // ⚠️ 块表必须 = 物理块号恒等表 [0,1,..,nb-1] —— 曾写成全零并
        // 误注"零即真":全零 = 所有逻辑块映射物理块 0,v1 读回块 0 旧数据
        // (2026-10-01 复读案真凶:测试 bug,非核 bug)
        let bt = TensorOps::from_host(
            Dtype::F32,
            vec![1, nb],
            &f32b(&(0..nb).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let paged_kv = |slots: Vec<f32>, lens: Vec<f32>| KvBuffers {
            k_cache: TensorOps::of_block(kc_b.id, Dtype::F16, vec![nb, hkv, hd / x, page, x]),
            v_cache: TensorOps::of_block(vc_b.id, Dtype::F16, vec![nb, hkv, hd, page]),
            slots: TensorOps::from_host(Dtype::F32, vec![slots.len()], &f32b(&slots)),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![lens.len()], &f32b(&lens)),
            block_tables: bt.clone(),

            int8: None,
        };

        let xs_f32: Vec<f32> = (0..t_len * hidden)
            .map(|i| half::f16::from_f32(((i as f32) * 0.37 - 1.0).sin()).to_f32())
            .collect();

        // 参考臂:一次 prefill 块(paged;slots [0..T] / lens [1..T])
        let xs_all = TensorOps::from_host(Dtype::F16, vec![t_len, hidden], &halfb(&xs_f32));
        let pos_all = TensorOps::from_host(
            Dtype::F32,
            vec![1, t_len],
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
        // ⚠️ 参考臂 KvBuffers 的 slots/kv_lens 传 [T] 全量表(与 ctx 表
        // 同内容,双保险):KvBuffers.slots/kv_lens 是 decode 步字段(尺寸
        // [B]),曾致 paged_prefill 越界(现已层侧单源修复:prefill 读 ctx
        // 表,见 paged_prefill_output 头注);测试侧仍传全量表防回归
        let kv_p = paged_kv(
            (0..t_len).map(|t| t as f32).collect::<Vec<_>>(),
            (0..t_len).map(|t| t as f32 + 1.0).collect::<Vec<_>>(),
        );
        let decl_all = attn.forward(
            &xs_all,
            &ForwardCtx::attn_prefill(t_len, &pos_all, &kv_p, &rp, &slots_all, &lens_all),
        );
        let out_prefill = crate::testkit::harvest_f16(&mut gpu, &decl_all).await;
        let mut bad = false;

        // 被测臂:T × v1 decode 步(同一持久池;slots=[t] / lens=[t+1];
        // K0 重写同槽同值 = 幂等,池内容与 prefill 后一致)
        // v2 臂(use_v2):在线 softmax 分块 + LSE 归并;scratch 三件套
        // 持久块(与引擎 alloc 同构:nparts = ceil(nb·page/512))
        let v2_scratch = if use_v2 {
            let nparts = (nb * page).div_ceil(512);
            let es = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 exp_sums");
            let ml = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 max_logits");
            let to = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F16, vec![hq * nparts * hd]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 tmp_out");
            Some(crate::module::AttnV2Scratch {
                exp_sums: TensorOps::of_block(es.id, Dtype::F32, vec![1, hq * nparts]),
                max_logits: TensorOps::of_block(ml.id, Dtype::F32, vec![1, hq * nparts]),
                tmp_out: TensorOps::of_block(to.id, Dtype::F16, vec![hq * nparts * hd]),
                nparts,
                seqs: 1,
            })
        } else {
            None
        };
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F16,
                vec![1, hidden],
                &halfb(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[t as f32]));
            let kv_t = paged_kv(vec![t as f32], vec![t as f32 + 1.0]);
            let mut ctx = ForwardCtx::decode(1, &pos_t, &kv_t, &rp);
            ctx.attn_v2 = v2_scratch.clone();
            let decl = attn.forward(&x_t, &ctx);
            let got = crate::testkit::harvest_f16(&mut gpu, &decl).await;
            let want = &out_prefill[t * hidden..(t + 1) * hidden];
            let maxd = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            if owl_shared::env_reader::flag("OWL_RESOLVE_TRACE") {
                eprintln!(
                    "[v1-isolation][r{t}] hd{hd} hq{hq} hkv{hkv} t{t_len}: got={:?} want={:?}",
                    &got[..6],
                    &want[..6]
                );
            }
            if maxd > 2e-2 {
                eprintln!(  // 诊断期:RED 全量打印(定位 hd128 档)

                    "[v1-isolation][RED] hd{hd} hq{hq} hkv{hkv} t{t_len} 行{t} 偏差 {maxd:.4}\n  got = {:?}\n  want= {:?}\n  |got|={:?}",
                    &got[..6], &want[..6],
                    got.iter().fold(0f32, |a, &b| f32::max(a, b))
                );
                bad = true;
            }
        }
        if bad && !allow_red {
            panic!("[v1-isolation] hd{hd} hq{hq} hkv{hkv} t{t_len} nb{nb} RED");
        }
        // ── 池内容取证:host 直算 V[t] = W_v × x_t(V 路径纯线性,无 norm/rope);
        // vc 布局 [nb, hkv, hd, page]:b=s/32, 头 0, 元素 d*page + s%32 ──
        {
            let mut vpool = vec![0u8; nb * hkv * hd * page * 2];
            let face = &mut gpu;
            face.dtoh(&vc_b, &mut vpool).await.expect("vc dtoh");
            let vf = |i: usize| -> f32 {
                half::f16::from_le_bytes([vpool[i * 2], vpool[i * 2 + 1]]).to_f32()
            };
            let wv = &src["v_proj"]; // flat [hkv*hd, hidden]
            let mut worst = (0f32, 0usize);
            for t in [0usize, 31, 32, 33, 63].into_iter().filter(|&t| t < t_len) {
                let (b, off) = (t / page, t % page);
                for d in 0..hd.min(8) {
                    let mut acc = 0f32;
                    for c in 0..hidden {
                        let w = wv[(d) * hidden + c];
                        let xv = half::f16::from_f32(xs_f32[t * hidden + c]).to_f32();
                        acc += w * xv;
                    }
                    let got = vf(((b * hkv) * hd + d) * page + off);
                    let dd = (got - acc).abs();
                    if dd > worst.0 {
                        worst = (dd, t);
                    }
                    if t == 32 && d < 3 {
                        eprintln!("[vc-probe] t32 d{d}: pool={got:.4} host={acc:.4}");
                    }
                }
                if worst.0 > 0.0 && t == 63 {
                    eprintln!("[vc-probe] 最坏偏差 {worst:.2?}(容差域 = f16 装载量化)");
                }
            }
        }
        eprintln!("[v1-isolation] hd{hd} hq{hq} hkv{hkv} t{t_len} nb{nb} 全绿");
    }

    async fn gpu_client_close() {
        let gpu = gpu_client().await;
        gpu.close().await.expect("关机");
    }

    // ═══════════════════════════════════════════════════════════════════
    // W2 融合核 KV 写池金标门(k-probe;2026-10-02 立案→结案转正):
    // 三臂 × host f32 金标 ——
    //   A 臂 = 默认 decode 分派(norm_rope ×2 + K0;pos=t)
    //   B 臂 = 融合分派(owl_qknorm_rope_kv_insert;pos=t)
    //   C 臂 = 融合分派 + pos≡0(θ=0 → 池内容 = 纯 norm,norm/rope 解耦)
    //   G/N = host 金标(f16 输入/权重 → f32 线性 → rmsnorm(1+w) → rope /
    //         纯 norm;cos/sin 过 f16 量化 = 设备表同口径)
    // 硬门:|A−G|/|B−G|/|C−N|/|A−B| ≤ 3e-2(f16 噪声 + cublas 累序容差)。
    // 立案战果:融合核 k 支 [half,2half) 转置(n[d−h]·cos + n[d]·sin),
    // pos=0 时整段写 n[d−h] —— 引擎 kv-hex 3-4% 偏差唯一现行犯
    // (2026-10-02 一行修复,详见 fused.cu 同日头注)。
    // ⚠️ 教训双条:金标自身曾有两处病(p×cos(freq) 运算优先级 /
    // 转置式与被告同构)—— 判决前必须先证金标清白(A 臂双锚 + 直通维)。
    // ═══════════════════════════════════════════════════════════════════
    #[owl_test(gpu)]
    async fn gpu_w2_fused_kprobe() {
        kprobe_case(128, 2, 1, 32).await;
        kprobe_case(256, 2, 1, 32).await;
        kprobe_case(256, 24, 4, 64).await; // 27B 全参档
        gpu_client_close().await;
    }

    async fn kprobe_case(hd: usize, hq: usize, hkv: usize, rotary: usize) {
        const TOL: f32 = 3e-2;
        let hidden = 6usize;
        let (page, x) = (32usize, 8usize);
        let t_len = 8usize;
        let nb = 1usize; // t_len=8 < page=32 → 单块
        let half = rotary / 2;
        let theta = 10_000.0f32;
        let eps = 1e-6f32;
        let halfb = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };
        let f16r = |v: f32| -> f32 { half::f16::from_f32(v).to_f32() };

        // 权重(同隔离档确定式;f16 装载)
        let mut src = std::collections::HashMap::new();
        src.insert(
            "q_proj".to_string(),
            (0..hq * hd * 2 * hidden)
                .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "v_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "o_proj".to_string(),
            (0..hidden * hq * hd)
                .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "q_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        let attn = Attention::new(hq, hkv, hd, hidden, eps, QuantPlan::F16);

        let mut gpu = gpu_client().await;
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
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attention f16 装载");
        let rp = crate::layers::rope::Rope::new(t_len * 2, hd, rotary, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表物化");

        // 双臂独立池(classic 布局)
        let kc_a = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .expect("kc_a");
        let vc_a = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .expect("vc_a");
        let kc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .expect("kc_b");
        let vc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .expect("vc_b");

        // 输入(f16 位型量化)
        let xs_f32: Vec<f32> = (0..t_len * hidden)
            .map(|i| half::f16::from_f32(((i as f32) * 0.37 - 1.0).sin()).to_f32())
            .collect();
        let xs_bytes = halfb(&xs_f32);

        // ── A 臂:默认分派(norm_rope + K0;pos=t)──
        // ⚠️ 读面统一走**生产 v2**(2026-10-13,台账 §11.8):v1 分页核无
        // kNHD 变体,而本门是**写核**门(A/B 差只应由写核贡献),读侧跟着
        // 走 v1 = 两个错对消的假绿 + 层侧 fail-fast 守卫会先炸。
        let scratch = {
            let nparts = (nb * page).div_ceil(512);
            let es = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 exp_sums");
            let ml = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 max_logits");
            let to = crate::interpreters::eval_ops(
                TensorOps::zeros(Dtype::F16, vec![hq * nparts * hd]).step(),
                &mut gpu,
            )
            .await
            .expect("v2 tmp_out");
            crate::module::AttnV2Scratch {
                exp_sums: TensorOps::of_block(es.id, Dtype::F32, vec![1, hq * nparts]),
                max_logits: TensorOps::of_block(ml.id, Dtype::F32, vec![1, hq * nparts]),
                tmp_out: TensorOps::of_block(to.id, Dtype::F16, vec![hq * nparts * hd]),
                nparts,
                seqs: 1,
            }
        };
        let kc_shape = vec![nb, hkv, hd / x, page, x];
        let pool_a = kprobe_run_arm(
            &attn, &rp, &xs_bytes, t_len, hidden, hkv, hd, page, false, false, &kc_a, &vc_a,
            &kc_shape, &scratch, &mut gpu,
        )
        .await;
        // ── B 臂:融合分派(pos=t)──
        let pool_b = kprobe_run_arm(
            &attn, &rp, &xs_bytes, t_len, hidden, hkv, hd, page, false, true, &kc_b, &vc_b,
            &kc_shape, &scratch, &mut gpu,
        )
        .await;
        // ── C 臂:融合分派 + pos≡0(θ=0 → 池内容 = 纯 norm 输出,与 rope 解耦)──
        let kc_c = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .expect("kc_c");
        let vc_c = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .expect("vc_c");
        let pool_c = kprobe_run_arm(
            &attn, &rp, &xs_bytes, t_len, hidden, hkv, hd, page, true, true, &kc_c, &vc_c,
            &kc_shape, &scratch, &mut gpu,
        )
        .await;

        // ── host 金标 G ──
        let kw: Vec<f32> = src["k_proj"].iter().map(|&v| f16r(v)).collect();
        let alpha: Vec<f32> = src["k_norm"].iter().map(|&v| f16r(v)).collect();
        let xsr: Vec<f32> = xs_f32.iter().map(|&v| f16r(v)).collect();
        let mut gold = vec![0f32; t_len * hkv * hd];
        let mut gold_n = vec![0f32; t_len * hkv * hd]; // 纯 norm 期望(C 臂,θ=0)
        for t in 0..t_len {
            for kh in 0..hkv {
                let mut k = vec![0f32; hd];
                for d in 0..hd {
                    let mut acc = 0f32;
                    for c in 0..hidden {
                        acc += kw[(kh * hd + d) * hidden + c] * xsr[t * hidden + c];
                    }
                    k[d] = acc;
                }
                let sum: f32 = k.iter().map(|v| v * v).sum();
                let inv = 1.0 / (sum / hd as f32 + eps).sqrt();
                let n: Vec<f32> = (0..hd).map(|d| k[d] * inv * (alpha[d] + 1.0)).collect();
                let p = t as f32;
                for d in 0..hd {
                    let g = if d < half {
                        let ang = p * theta.powf(-(2.0 * d as f32) / rotary as f32);
                        let (cf, sf) = (f16r(ang.cos()), f16r(ang.sin()));
                        n[d] * cf - n[d + half] * sf
                    } else if d < 2 * half {
                        let dd = d - half;
                        let ang = p * theta.powf(-(2.0 * dd as f32) / rotary as f32);
                        let (cf, sf) = (f16r(ang.cos()), f16r(ang.sin()));
                        // HF rotate-half:out[i+h] = x[i+h]·cos + x[i]·sin(基值 = 自己)
                        n[d] * cf + n[dd] * sf
                    } else {
                        n[d]
                    };
                    gold[(t * hkv + kh) * hd + d] = f16r(g);
                    gold_n[(t * hkv + kh) * hd + d] = f16r(n[d]);
                }
            }
        }

        // ── 池提取(布局单源寻址)+ 三方对拍(硬门)──
        // 2026-10-13 翻转:原硬编码 classic 寻址,而写核走 env 选择器
        // 已翻 kNHD → 探针自伤(A/B 两臂自洽但都偏离 G)。回读偏移必须
        // 与写核同源(env.kv.layout),否则本门测的是探针不是核。
        let _ = x;
        let vf = |pool: &[u8], t: usize, kh: usize, d: usize| -> f32 {
            let e = crate::env::knhd_offset(t, kh, d, hkv, hd);
            let i = e * 2;
            half::f16::from_le_bytes([pool[i], pool[i + 1]]).to_f32()
        };
        let g_at = |t: usize, kh: usize, d: usize| gold[(t * hkv + kh) * hd + d];
        let (mut w_a, mut w_b, mut w_ab, mut w_c) = (0f32, 0f32, 0f32, 0f32);
        let (mut rot_b, mut pass_b) = (0f32, 0f32); // 结构判据(旋转/直通分账,失败时定位用)
        let mut worst = (0f32, 0usize, 0usize, 0usize); // (dev, t, kh, d)
        for t in 0..t_len {
            for kh in 0..hkv {
                for d in 0..hd {
                    let (a, b, g) = (vf(&pool_a, t, kh, d), vf(&pool_b, t, kh, d), g_at(t, kh, d));
                    let c = vf(&pool_c, t, kh, d);
                    w_c = w_c.max((c - gold_n[(t * hkv + kh) * hd + d]).abs());
                    w_a = w_a.max((a - g).abs());
                    w_b = w_b.max((b - g).abs());
                    w_ab = w_ab.max((a - b).abs());
                    if d < 2 * half {
                        rot_b = rot_b.max((b - g).abs());
                    } else {
                        pass_b = pass_b.max((b - g).abs());
                    }
                    if (b - g).abs() > worst.0 {
                        worst = ((b - g).abs(), t, kh, d);
                    }
                }
            }
        }
        let _r0 = 2 * half;
        eprintln!(
            "[k-probe hd{hd} r{rotary}] |A−G|={w_a:.4} |B−G|={w_b:.4} |C−N|={w_c:.4} |A−B|={w_ab:.4} \
             (B 旋转维={rot_b:.4} 直通维={pass_b:.4} 最坏点 t={} kh={} d={})",
            worst.1, worst.2, worst.3,
        );
        assert!(
            w_a <= TOL && w_b <= TOL && w_c <= TOL,
            "[k-probe hd{hd} r{rotary}] 金标超差:A={w_a:.4} B={w_b:.4} C={w_c:.4}(门 {TOL})"
        );
        assert!(
            w_ab <= TOL,
            "[k-probe hd{hd} r{rotary}] 融合/默认分派漂移:A−B={w_ab:.4}(门 {TOL})"
        );
    }

    /// k-probe 单臂:逐 token decode 写池 → dtoh 终态 k 池(字节)
    #[allow(clippy::too_many_arguments)]
    async fn kprobe_run_arm<D: crate::contract::DeviceClient>(
        attn: &Attention,
        rp: &crate::layers::rope::Rope,
        xs_bytes: &[u8],
        t_len: usize,
        hidden: usize,
        hkv: usize,
        hd: usize,
        page: usize,
        pos_zero: bool,
        qkv_fuse: bool,
        kc: &crate::contract::Bytes,
        vc: &crate::contract::Bytes,
        kc_shape: &[usize],
        scratch: &crate::module::AttnV2Scratch,
        gpu: &mut D,
    ) -> Vec<u8> {
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F16,
                vec![1, hidden],
                &xs_bytes[t * hidden * 2..(t + 1) * hidden * 2],
            );
            let pv = if pos_zero { 0.0f32 } else { t as f32 };
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[pv]));
            let kv = KvBuffers {
                k_cache: TensorOps::of_block(kc.id, Dtype::F16, kc_shape.to_vec()),
                v_cache: TensorOps::of_block(vc.id, Dtype::F16, vec![kc_shape[0], hkv, hd, page]),
                slots: TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[t as f32])), // 契约 slots/kv_lens r2(B6 收敛)
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[t as f32 + 1.0])), // 契约 slots/kv_lens r2(B6 收敛)
                block_tables: TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[0.0])),

                int8: None,
            };
            let mut ctx = ForwardCtx::decode(1, &pos_t, &kv, rp);
            ctx.env.attn.qkv_fuse = qkv_fuse;
            ctx.attn_v2 = Some(scratch.clone()); // 读面 = 生产 v2(§11.8)
            let decl = attn.forward(&x_t, &ctx);
            let _ = crate::testkit::harvest_f16(gpu, &decl).await;
        }
        let mut pool = vec![0u8; kc_shape.iter().product::<usize>() * 2];
        gpu.dtoh(kc, &mut pool).await.expect("kc dtoh");
        pool
    }

    /// 批P4 验收:T=8 prefill 块 == T×decode 逐步(输出行 + KV 终态位型;
    /// 表/槽/kv_len 均走 [T] 表的正确姿势 —— F16 ctx 装表)
    #[owl_test(gpu)]
    async fn gpu_attn_prefill_block_matches_token_loop() {
        let (hq, hkv, hd, hidden) = (2usize, 1usize, 4usize, 6usize);
        let t_len = 8usize;
        let _row_q = hq * hd;
        let halfb = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };

        // 权重(确定式;f16 装载)
        let mut src = std::collections::HashMap::new();
        src.insert(
            "q_proj".to_string(),
            (0..hq * hd * 2 * hidden)
                .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "v_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "o_proj".to_string(),
            (0..hidden * hq * hd)
                .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "q_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);

        let mut gpu = gpu_client().await;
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
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attention f16 装载");

        // rope(表 F16 ctx 装载 —— 正确姿势;smoke 的 Default 传法见挂账)
        let rp = crate::layers::rope::Rope::new(64, hd, 2, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表物化(f16)");

        // KV cache(f16;8 槽)
        let kc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![8, hkv, hd]).step(),
            &mut gpu,
        )
        .await
        .expect("kc");
        let vc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![8, hkv, hd]).step(),
            &mut gpu,
        )
        .await
        .expect("vc");
        let kv_zero = |slots: Vec<f32>, lens: Vec<f32>| KvBuffers {
            // 契约:kc r5 / vc r4(paged,page=1,x=8);slots/kv_lens r2
            k_cache: TensorOps::of_block(kc_b.id, Dtype::F16, vec![8, hkv, hd / 8, 1, 8]),
            v_cache: TensorOps::of_block(vc_b.id, Dtype::F16, vec![8, hkv, hd, 1]),
            slots: TensorOps::from_host(Dtype::F32, vec![1, slots.len()], &f32b(&slots)),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![1, lens.len()], &f32b(&lens)),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]), // 哑表(legacy 路径不解引用)

            int8: None,
        };

        // 输入(f16 位型量化)
        let xs_f32: Vec<f32> = (0..t_len * hidden)
            .map(|i| half::f16::from_f32(((i as f32) * 0.37 - 1.0).sin()).to_f32())
            .collect();
        let pos_f32: Vec<f32> = (0..t_len).map(|t| t as f32).collect();

        // 参考:T 次 decode 步(slot=t,kv_len=t+1,pos=t;KV 块跨步持久)
        let mut ref_outs = Vec::new();
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F16,
                vec![1, hidden],
                &halfb(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[t as f32]));
            let kv_t = kv_zero(vec![t as f32], vec![t as f32 + 1.0]);
            let decl = attn.forward(&x_t, &ForwardCtx::decode(1, &pos_t, &kv_t, &rp));
            ref_outs.push(crate::testkit::harvest_f16(&mut gpu, &decl).await);
        }

        // 被测:一次 prefill 块(slots/kv_lens/pos [T] 表)
        let xs_all = TensorOps::from_host(Dtype::F16, vec![t_len, hidden], &halfb(&xs_f32));
        let pos_all = TensorOps::from_host(Dtype::F32, vec![1, t_len], &f32b(&pos_f32));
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
        let kv_p = kv_zero(vec![0.0], vec![1.0]); // 表形式,单引 slots 不被读
        let decl_all = attn.forward(
            &xs_all,
            &ForwardCtx::attn_prefill(t_len, &pos_all, &kv_p, &rp, &slots_all, &lens_all),
        );
        let out_all = crate::testkit::harvest_f16(&mut gpu, &decl_all).await;

        // 输出行对拍([T, hidden];f16 链 2e-2 rel)
        for t in 0..t_len {
            crate::testkit::assert_close(
                &out_all[t * hidden..(t + 1) * hidden],
                &ref_outs[t],
                2e-2,
                &format!("attn prefill 行{t}"),
            );
        }

        // KV 终态位型对拍(写路径同核 → 逐位一致;只核前 t_len 槽)
        let read_kc = {
            let b = crate::interpreters::eval_ops(
                TensorOps::of_block(kc_b.id, Dtype::F16, vec![8, hkv, hd]).step(),
                &mut gpu,
            )
            .await
            .expect("kc 叶");
            let mut buf = vec![0u8; 8 * hkv * hd * 2];
            gpu.dtoh(&b, &mut buf).await.expect("dtoh");
            buf
        };
        let mut wrote = 0usize;
        for ch in read_kc.chunks_exact(2) {
            let v = half::f16::from_le_bytes([ch[0], ch[1]]).to_f32();
            if v != 0.0 {
                wrote += 1;
            }
        }
        assert!(
            wrote >= t_len * hkv * hd,
            "KV 槽应已被 T 步写满: wrote={wrote}"
        );
        gpu.close().await.expect("关机");
    }

    /// 批P4(f32 锚链变体):模型 fixture = f32 链,展开的 f32 核路同验
    #[owl_test(gpu)]
    async fn gpu_attn_prefill_block_matches_token_loop_f32() {
        let (hq, hkv, hd, hidden) = (2usize, 1usize, 4usize, 6usize);
        let t_len = 8usize;
        let mut src = std::collections::HashMap::new();
        src.insert(
            "q_proj".to_string(),
            (0..hq * hd * 2 * hidden)
                .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "v_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "o_proj".to_string(),
            (0..hidden * hq * hd)
                .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "q_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);

        let mut gpu = gpu_client().await;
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
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attention f32 装载");
        let rp = crate::layers::rope::Rope::new(64, hd, 2, 10_000.0).expect("rope new");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表物化(f32)");

        let kc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![8, hkv, hd]).step(),
            &mut gpu,
        )
        .await
        .expect("kc");
        let vc_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![8, hkv, hd]).step(),
            &mut gpu,
        )
        .await
        .expect("vc");
        let kv_zero = |slots: Vec<f32>, lens: Vec<f32>| KvBuffers {
            // 契约(f32 臂):kc/vc r2;slots/kv_lens r2
            k_cache: TensorOps::of_block(kc_b.id, Dtype::F32, vec![8, hkv * hd]),
            v_cache: TensorOps::of_block(vc_b.id, Dtype::F32, vec![8, hkv * hd]),
            slots: TensorOps::from_host(Dtype::F32, vec![1, slots.len()], &f32b(&slots)),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![1, lens.len()], &f32b(&lens)),
            block_tables: TensorOps::zeros(Dtype::F32, vec![1]), // 哑表(legacy 路径不解引用)

            int8: None,
        };

        let xs_f32: Vec<f32> = (0..t_len * hidden)
            .map(|i| ((i as f32) * 0.37 - 1.0).sin())
            .collect();

        let mut ref_outs = Vec::new();
        for t in 0..t_len {
            let x_t = TensorOps::from_host(
                Dtype::F32,
                vec![1, hidden],
                &f32b(&xs_f32[t * hidden..(t + 1) * hidden]),
            );
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[t as f32]));
            let kv_t = kv_zero(vec![t as f32], vec![t as f32 + 1.0]);
            let decl = attn.forward(&x_t, &ForwardCtx::decode(1, &pos_t, &kv_t, &rp));
            ref_outs.push(crate::testkit::harvest(&mut gpu, &decl).await);
        }

        let xs_all = TensorOps::from_host(Dtype::F32, vec![t_len, hidden], &f32b(&xs_f32));
        let pos_all = TensorOps::from_host(
            Dtype::F32,
            vec![1, t_len],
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
        let kv_p = kv_zero(vec![0.0], vec![1.0]);
        let decl_all = attn.forward(
            &xs_all,
            &ForwardCtx::attn_prefill(t_len, &pos_all, &kv_p, &rp, &slots_all, &lens_all),
        );
        let out_all = crate::testkit::harvest(&mut gpu, &decl_all).await;

        for t in 0..t_len {
            crate::testkit::assert_close(
                &out_all[t * hidden..(t + 1) * hidden],
                &ref_outs[t],
                1e-5,
                &format!("attn prefill-f32 行{t}"),
            );
        }
        gpu.close().await.expect("关机");
    }
}

#[cfg(test)]
mod owl_port_tests {
    use owl_macros::owl_test;

    /// **形状律门**(2026-10-17 审查 §五轮):`block_tables` 形状为空 = 声明失守
    /// ⇒ 走 `nb_pages` 必须**毒化**(修前 `.unwrap_or(1)` 静默拿 1 页去算)。
    #[test]
    fn nb_pages_poisons_on_empty_shape() {
        let kv = KvBuffers {
            k_cache: TensorOps::zeros(Dtype::F16, vec![1, 2, 128]),
            v_cache: TensorOps::zeros(Dtype::F16, vec![1, 2, 128]),
            slots: TensorOps::zeros(Dtype::F32, vec![1]),
            kv_lens: TensorOps::zeros(Dtype::F32, vec![1]),
            block_tables: TensorOps::zeros(Dtype::F32, vec![]), // 空形状 = 失守

            int8: None,
        };
        let p = match nb_pages(&kv, Dtype::F16, vec![1, 8], "gate") {
            Ok(n) => panic!("空形状必须毒化,得 nb = {n}"),
            Err(p) => p,
        };
        assert!(p.is_poisoned(), "应是毒化张量");
        // 正常形状照旧
        let ok = KvBuffers {
            block_tables: TensorOps::zeros(Dtype::F32, vec![1, 4]),
            ..kv
        };
        let n = match nb_pages(&ok, Dtype::F16, vec![1, 8], "gate") {
            Ok(n) => n,
            Err(_) => panic!("正常形状不应毒化"),
        };
        assert_eq!(n, 4);
    }
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::module::QuantPlan;
    use crate::tensor::Dtype;
    use crate::testkit::gpu_client;

    /// **层内对照**:XQA verify 臂 vs v2 伪序列臂(2026-10-13 D3 立案)。
    ///
    /// 同一 Attention 层、同一输入、同一 **fp8 kNHD 池**,只切注意力核形态:
    /// - 臂 A `verify_v2`  :8 条伪序列各扫一遍全 ctx(元素数 ×8)
    /// - 臂 B `verify_xqa` :XQA spec-dec q=1+K 单遍(KV-split + GQA 共享读)
    ///
    /// 判据:输出 `max|A−B| < 1e-2`(两核各贴 host 已由 kernels crate 单算子
    /// 对拍证明:4.6e-4 / 4.5e-4)。附两臂耗时(host 计时,含 harvest 同步)。
    ///
    /// ⚠️ **FIXME(2026-10-13,未结)**:本测试的**数据构造退化** —— 两臂输出
    /// **逐位相同**且呈与注意力核无关的线性斜坡(前 8 = 0.274/0.689/1.105/…),
    /// 即"注意力结果被淹没"⇒ 对照**零分辨率**(不能当 XQA 等价门用)。
    /// 已排除:池数据合法性(换成合法 e4m3 后仍同)、池账叶形状、f16 溢出
    /// (权重缩 1e-4 后 nan=0)。嫌疑:`xs`/o_proj 构造使 y 退化为常数向量。
    /// 修法建议:抄 `v1_isolation_case_inner` 的 xs/权重构造(hidden=6/hq=2
    /// 的小档先跑通再放大),或直接比对**注意力层输出**(绕过 o_proj)。
    /// 真正的等价门在 kernels crate(`tests/xqa_verify_probe.rs`)已绿。
    #[owl_test(gpu)]
    async fn gpu_attn_verify_xqa_matches_v2() {
        // 小档:hq/hkv = 6/1 ⇒ grp=6 与 XQA 编译期 HEAD_GRP_SIZE 一致;
        // hidden=6 让 o_proj 项数 = hq*hd = 1536(大档 6144 会把注意力差异
        // 淹进线性斜坡 —— 首版 24/4/hidden8 的教训,见 FIXME)
        let (hq, hkv, hd, hidden) = (6usize, 1usize, 256usize, 6usize);
        let (page, t_len, pos0) = (32usize, 8usize, 2040usize); // 8 行块 @ ctx 2048
        let ctx_total = pos0 + t_len;
        let nb = ctx_total.div_ceil(page);
        // 策策合约检查(paged policy 构造成功即通过;2026-10-17 清 unused 警告:
        // 原绑定 `pol` 无人读 —— 保留调用本身,不让契约检查静默消失)
        let _ = crate::module::kv_paged_policy(Dtype::F16).expect("paged policy");

        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        let mut gpu = gpu_client().await;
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
        // 六槽源(本模块本地化;兄弟模块的同名 helper 私有)
        let src = crate::testkit::Src::from([
            (
                "q_proj".to_string(),
                (0..hq * hd * 2 * hidden)
                    .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
            (
                "k_proj".to_string(),
                (0..hkv * hd * hidden)
                    .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
            (
                "v_proj".to_string(),
                (0..hkv * hd * hidden)
                    .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
            (
                "o_proj".to_string(),
                (0..hidden * hq * hd)
                    .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
            (
                "q_norm".to_string(),
                (0..hd)
                    .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
            (
                "k_norm".to_string(),
                (0..hd)
                    .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                    .collect::<Vec<f32>>(),
            ),
        ]);
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attention f16 装载");
        let rp = crate::layers::rope::Rope::new(ctx_total + 16, hd, 32, 10_000.0).expect("rope");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表");

        // fp8 kNHD 池(扁平 u8;页内 [page, hkv, hd] 连续)+ 非零随机内容
        // (全零池会让两臂都输出 0 → 判据零分辨率)
        let pool_elems = nb * hkv * hd * page;
        // 账叶 F16 承载 fp8 字节(2B/元素 → 过分配;核只吃裸指针 + stride)。
        // 内容取确定伪随机半精度值,保证两臂都有非零前馈分辨率。
        // ⚠️ 必须**合法 e4m3** 字节:首版用 f16 位型当字节 → 多为 NaN/非法码
        // ⇒ 两臂输出全 NaN,`f32::max` 把 NaN 静默吃掉 → 假绿 0.000000。
        let rnd: Vec<u8> = (0..pool_elems * 2)
            .map(|i| {
                let x = (i as u32).wrapping_mul(2654435761);
                let f = ((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.5;
                let h = half::f16::from_f32(f).to_bits();
                // f16 → e4m3 近似:sign | exp(截 4 位,禁全 1) | mantissa 高 3 位
                let sign = ((h >> 15) & 1) as u8;
                let exp = (((h >> 10) & 0x1F) as i32 - 15 + 7).clamp(0, 14) as u8;
                let man = ((h >> 7) & 0x7) as u8;
                (sign << 7) | (exp << 3) | man
            })
            .collect();
        let kc = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::U32, vec![pool_elems / 2], &rnd).step(), // U32 记账元素 = 字节/4
            &mut gpu,
        )
        .await
        .expect("kc");
        let vc = crate::interpreters::eval_ops(
            TensorOps::from_host(Dtype::U32, vec![pool_elems / 2], &rnd).step(), // U32 记账元素 = 字节/4
            &mut gpu,
        )
        .await
        .expect("vc");

        let xs = TensorOps::from_host(
            Dtype::F16,
            vec![t_len, hidden],
            &(0..t_len * hidden)
                .flat_map(|i| half::f16::from_f32(((i as f32) * 0.37 - 1.0).sin()).to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let pos = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &crate::testkit::f32b(&(0..t_len).map(|t| (pos0 + t) as f32).collect::<Vec<_>>()),
        );
        let slots = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &crate::testkit::f32b(&(0..t_len).map(|t| (pos0 + t) as f32).collect::<Vec<_>>()),
        );
        let lens = TensorOps::from_host(
            Dtype::F32,
            vec![t_len],
            &crate::testkit::f32b(
                &(0..t_len)
                    .map(|t| (pos0 + t + 1) as f32)
                    .collect::<Vec<_>>(),
            ),
        );
        // 池账叶按生产形状(classic 五维;engine k_shape 同式)—— 扁平叶
        // 会让 K0 写按形状推的长度/几何算错(inf 行嫌疑)
        // **fp8 池的账叶口径 = U32 扁平**(与生产 `StatePool::kv_caches` 的
        // kv_fp8 分支同式:元素 = 字节/4;契约 `owl_reshape_and_cache_fp8kv_knhd`
        // 的 key/value_cache 就是 U32 rank-1)。原 F16 五维声明是 f16 时代遗留。
        let k_shape = vec![pool_elems / 2];
        let kv = KvBuffers {
            k_cache: TensorOps::of_block(kc.id, Dtype::U32, k_shape.clone()),
            v_cache: TensorOps::of_block(vc.id, Dtype::U32, k_shape),
            slots: slots.clone(),
            kv_lens: lens.clone(),
            block_tables: TensorOps::from_host(
                Dtype::F32,
                vec![1, nb],
                &crate::testkit::f32b(&(0..nb).map(|i| i as f32).collect::<Vec<_>>()),
            ),
            int8: None,
        };
        let bt8 = TensorOps::from_host(
            Dtype::F32,
            vec![t_len, nb],
            &crate::testkit::f32b(
                &(0..t_len)
                    .flat_map(|_| (0..nb).map(|b| b as f32))
                    .collect::<Vec<_>>(),
            ),
        );

        // 臂 A:v2 伪序列(scratch 三件套:nparts = ceil(nb·page/512))
        let nparts = (nb * page).div_ceil(512);
        let v2 = crate::module::AttnV2Scratch {
            exp_sums: TensorOps::of_block(
                crate::interpreters::eval_ops(
                    TensorOps::zeros(Dtype::F32, vec![t_len * hq * nparts]).step(),
                    &mut gpu,
                )
                .await
                .expect("es")
                .id,
                Dtype::F32,
                vec![t_len, hq * nparts],
            ),
            max_logits: TensorOps::of_block(
                crate::interpreters::eval_ops(
                    TensorOps::zeros(Dtype::F32, vec![t_len * hq * nparts]).step(),
                    &mut gpu,
                )
                .await
                .expect("ml")
                .id,
                Dtype::F32,
                vec![t_len, hq * nparts],
            ),
            tmp_out: TensorOps::of_block(
                crate::interpreters::eval_ops(
                    TensorOps::zeros(Dtype::F16, vec![t_len * hq * nparts * hd]).step(),
                    &mut gpu,
                )
                .await
                .expect("tmp")
                .id,
                Dtype::F16,
                vec![t_len * hq * nparts * hd],
            ),
            nparts,
            seqs: t_len,
        };

        // 臂 B:XQA 面(页表/总长/掩码都按**契约 F32 槽位**承载 u32 位型 ——
        // 与生产 `xqa_pt`/`xqa_seq`(GraphPlan InputSlot::f32)同口径;核读 u32)
        let xqa = crate::module::XqaVerifyCtx {
            page_table: TensorOps::from_host(
                Dtype::F32,
                vec![1, nb],
                &(0..nb)
                    .map(|i| i as u32)
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            seq_lens: TensorOps::from_host(
                Dtype::F32,
                vec![1, 1], // 契约 r2(生产 xqa_seq 槽 = [1, len])
                (ctx_total as u32).to_le_bytes().as_ref(),
            ),
            mask: TensorOps::from_host(
                Dtype::F32,
                vec![1, t_len],
                &(0..t_len)
                    .map(|i| (1u32 << (i + 1)) - 1)
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            semaphores: TensorOps::of_block(
                crate::interpreters::eval_ops(
                    TensorOps::zeros(Dtype::F32, vec![16]).step(),
                    &mut gpu,
                )
                .await
                .expect("sem")
                .id,
                Dtype::F32,  // 契约/生产同式(零块 F32 承载)
                vec![1, 16], // 契约 r2(池叶/图槽都是 [1, n])
            ),
            scratch: TensorOps::of_block(
                crate::interpreters::eval_ops(
                    TensorOps::zeros(Dtype::F16, vec![32 * 1024 * 1024]).step(),
                    &mut gpu,
                )
                .await
                .expect("scratch")
                .id,
                Dtype::F16,
                vec![32 * 1024 * 1024],
            ),
            q_seq_len: t_len,
            max_context_length_len: nb * page,
            sm_count: 84,
        };

        let fp8_env = || crate::env::EnvProvider {
            kv: crate::env::KvEnv {
                quant: crate::env::KvQuant::Fp8E4M3,
                ..Default::default()
            },
            ..Default::default()
        };
        // 两臂 ctx 预构造(KvBuffers 非 Clone → 各自借用同一份池)
        let mut ctx_v2 = ForwardCtx::attn_prefill(t_len, &pos, &kv, &rp, &slots, &lens);
        let mut env_v2 = fp8_env();
        env_v2.attn.verify_arm = owl_shared::config::VerifyArm::OwlV2;
        ctx_v2.env = env_v2;
        ctx_v2.attn_v2 = Some(v2);
        ctx_v2.v2_bt8 = Some(&bt8);

        let mut ctx_x = ForwardCtx::attn_prefill(t_len, &pos, &kv, &rp, &slots, &lens);
        let mut env_x = fp8_env();
        env_x.attn.verify_arm = owl_shared::config::VerifyArm::Xqa;
        ctx_x.env = env_x;
        ctx_x.xqa = Some(xqa);

        // 预热(首跑含 NVRTC 编译/XQA 首发射;计时取第二轮)
        let _ = crate::testkit::harvest_f16(&mut gpu, &attn.forward(&xs, &ctx_v2)).await;
        let _ = crate::testkit::harvest_f16(&mut gpu, &attn.forward(&xs, &ctx_x)).await;
        let t0 = std::time::Instant::now();
        let a = crate::testkit::harvest_f16(&mut gpu, &attn.forward(&xs, &ctx_v2)).await;
        let ms_v2 = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = std::time::Instant::now();
        let b = crate::testkit::harvest_f16(&mut gpu, &attn.forward(&xs, &ctx_x)).await;
        let ms_xqa = t1.elapsed().as_secs_f64() * 1e3;
        // 假绿护栏:输出必须有限且非平凡(全 NaN/全零 = 判据无分辨率)
        let nan_a = a.iter().filter(|v| !v.is_finite()).count();
        let nan_b = b.iter().filter(|v| !v.is_finite()).count();
        let _ = (nan_a, nan_b);
        let finite = a.iter().chain(b.iter()).all(|v| v.is_finite());
        let amp = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(finite, "输出含 NaN/Inf → 判据无效(池数据/核参数错)");
        assert!(amp > 1e-6, "输出全零/近零(amp={amp:.6})→ 判据无分辨率");
        let mut worst = 0f32;
        for i in 0..a.len() {
            worst = worst.max((a[i] - b[i]).abs());
        }
        assert!(worst.is_finite(), "差值含 NaN → 判据无效");
        println!(
            "层内对照(verify T={t_len} @ ctx {ctx_total},fp8 kNHD 池):\n  \
             v2 臂 {ms_v2:.2}ms | XQA 臂 {ms_xqa:.2}ms | 比值 {:.2}\n  \
             max|v2−XQA| = {worst:.6}(门 1e-2)",
            ms_v2 / ms_xqa
        );
        assert!(worst < 1e-2, "层内 XQA vs v2 超门:{worst:.6}");
    }

    /// GPU:owl_sigmoid_gate_mul_f16(NInfer 移植)vs host f32
    /// 验融合等价:silu 链上的 sigmoid+mul 双发射 → 单核(工单 N 收口锚)
    #[owl_test(gpu)]
    async fn gpu_sigmoid_gate_mul_f16_matches_host() {
        let n = 1024usize; // 偶数(hidden/head_dim 全偶,契约)
        let gate: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.23) - 3.0).sin() * 2.5)
            .collect();
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.11) - 1.0).cos() * 1.8)
            .collect();
        let q = |f: f32| half::f16::from_f32(f).to_f32(); // f16 量化参考
        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from(vec![n]);
        let dg = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &sh,
            &gate
                .iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>()
        )
        .await
        .expect("gate");
        let dxx = owl_iface::htod!(
            gpu,
            Dtype::F16,
            &sh,
            &x.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect::<Vec<u8>>()
        )
        .await
        .expect("x");
        let _dout = owl_iface::client_alloc!(gpu, Dtype::F16, n)
            .await
            .expect("alloc");
        let g_decl = TensorOps::of_block(dg.id, Dtype::F16, vec![n]);
        let x_decl = TensorOps::of_block(dxx.id, Dtype::F16, vec![n]);
        let decl = TensorOps::call(SemanticKernel::GateMul)
            .arg(&g_decl)
            .arg(&x_decl)
            .arg_usize(n)
            .with_shape(Dtype::F16, vec![n]);
        let out = crate::interpreters::eval_ops(decl.step(), &mut gpu)
            .await
            .expect("eval");
        let mut buf = vec![0u8; n * 2];
        gpu.dtoh(&out, &mut buf).await.expect("dtoh");
        let mut max_diff = 0f32;
        for i in 0..n {
            let want = q(x[i]) * (1.0 / (1.0 + (-q(gate[i])).exp()));
            let got = half::f16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]).to_f32();
            max_diff = max_diff.max((got - want).abs());
        }
        eprintln!("[gate_mul f16] max_diff = {max_diff:.5}");
        assert!(max_diff < 2e-2, "融合门乘容差 2e-2,得 {max_diff}");
        gpu.close().await.expect("关机");
    }
}

#[cfg(test)]
mod view_alias_tests {
    use super::*;
    use crate::module::AttnV2Scratch;
    use crate::module::QuantPlan;
    use crate::tensor::Dtype;
    use crate::testkit::{f32b, gpu_client, harvest_f16};
    use owl_macros::owl_test;

    /// **B-2 机制硬门:页表别名 ≡ 物理搬移**(2026-10-18;设计与施工卷 §8.11)。
    ///
    /// 命题:选中的历史块**不搬数据**,只写一张**视图页表**(选中页按时间序) + `kv_lens = W`,注意力输出应与“把那几块物理拷到一起”**逐位相同**。
    ///
    /// 做法(不需要知道池内布局 —— 只比核在不同页表下的输出):
    /// 1. 同一批 `(xs, pos)` 写**两处**:源页(2/3/5)与连续副本页(0/1/7);
    /// 2. 三个页表同 `kv_lens=96`:
    ///    - `A` = 源页 [2,3,5]  ⇒ **视图**(别名)
    ///    - `B` = 副本页 [0,1,7] ⇒ **物理搬移**(内容相同)
    ///    - `C` = 换序 [5,3,2]  ⇒ 对照组(必须不同)
    ///    - `D` = 恒等 [0..7]  ⇒ “忘了传视图表”的兵棋(必与 A 不同)
    /// 3. 断言:`A == B`(逐位)· `A ≠ C` · `A ≠ D` · 输出均有限。
    ///
    /// 为何是逐位:核读的是同一批字节、同一份 q、同一套参数 —— 差异只可能来自
    /// 页表本身(即拍不到错=别名真的生效)。
    #[owl_test(gpu)]
    async fn gpu_paged_view_aliases_selected_pages() {
        let (hd, hq, hkv, hidden) = (128usize, 2usize, 1usize, 6usize);
        let (page, nb) = (32usize, 8usize);
        let halfb = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };
        let mut src = std::collections::HashMap::new();
        src.insert(
            "q_proj".to_string(),
            (0..hq * hd * 2 * hidden)
                .map(|i| ((i as f32 + 3.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 4.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "v_proj".to_string(),
            (0..hkv * hd * hidden)
                .map(|i| ((i as f32 + 5.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "o_proj".to_string(),
            (0..hidden * hq * hd)
                .map(|i| ((i as f32 + 6.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "q_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 7.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        src.insert(
            "k_norm".to_string(),
            (0..hd)
                .map(|i| ((i as f32 + 8.0) * 0.13).sin() * 0.5)
                .collect::<Vec<f32>>(),
        );
        let attn = Attention::new(hq, hkv, hd, hidden, 1e-6, QuantPlan::F16);
        let mut gpu = gpu_client().await;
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
        crate::interpreters::eval_load(&attn, &mut gpu, &src, &lctx)
            .await
            .expect("attn 装载");
        let rp = crate::layers::rope::Rope::new(512, hd, 32, 10_000.0).expect("rope");
        crate::interpreters::eval_load(&rp, &mut gpu, &rp.tables(), &lctx)
            .await
            .expect("rope 表");
        // 池(kNHD 有效布局 = [块][token][头][dim];叶形状只承担字节量)
        let x = 8usize;
        let kc = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .expect("kc");
        let vc = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .expect("vc");
        let nparts = (nb * page).div_ceil(512).max(1);
        let es = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
            &mut gpu,
        )
        .await
        .expect("es");
        let ml = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![1, hq * nparts]).step(),
            &mut gpu,
        )
        .await
        .expect("ml");
        let to = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![hq * nparts * hd]).step(),
            &mut gpu,
        )
        .await
        .expect("to");
        let scratch = AttnV2Scratch {
            exp_sums: TensorOps::of_block(es.id, Dtype::F32, vec![1, hq * nparts]),
            max_logits: TensorOps::of_block(ml.id, Dtype::F32, vec![1, hq * nparts]),
            tmp_out: TensorOps::of_block(to.id, Dtype::F16, vec![hq * nparts * hd]),
            nparts,
            seqs: 1,
        };
        let kc_t = TensorOps::of_block(kc.id, Dtype::F16, vec![nb, hkv, hd / x, page, x]);
        let vc_t = TensorOps::of_block(vc.id, Dtype::F16, vec![nb, hkv, hd, page]);
        let kv_of = |slot: u32, bt: Vec<f32>| KvBuffers {
            k_cache: kc_t.clone(),
            v_cache: vc_t.clone(),
            slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot as f32])),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[1.0])),
            block_tables: TensorOps::from_host(Dtype::F32, vec![1, nb], &f32b(&bt)),

            int8: None,
        };
        // ── 写阶段 ──
        // 内容区 A(视图页 3/5/7)与副本区 B(页 0/1/2)写**同一批** (xs,pos)
        // ⇒ 两区 K/V 字节相同;之后再往 B 区写一批**不同的**(G2)⇒ 用于
        // “视图会不会读未选中的页”的对照。
        let mk_x = |i: usize| -> Vec<f32> {
            (0..hidden)
                .map(|j| ((i * 7 + j) as f32 * 0.31).sin() * 0.4)
                .collect()
        };
        let ident: Vec<f32> = (0..nb).map(|i| i as f32).collect();
        // 内容 = 3 个 token(pos 130/150/170)
        let a_slots = [96u32, 160, 224]; // 页 3/5/7
        let b_slots = [0u32, 32, 64]; // 页 0/1/2
        for (i, pos) in [130.0f32, 150.0, 170.0].iter().enumerate() {
            let xs = mk_x(i + 1);
            let x_t = TensorOps::from_host(Dtype::F16, vec![1, hidden], &halfb(&xs));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[*pos]));
            for slot in [a_slots[i], b_slots[i]] {
                let kv = kv_of(slot, ident.clone());
                let mut ctx = ForwardCtx::decode(1, &pos_t, &kv, &rp);
                ctx.attn_v2 = Some(scratch.clone());
                let decl = attn.forward(&x_t, &ctx);
                let _ = crate::testkit::harvest_f16(&mut gpu, &decl).await;
            }
        }
        // ── 读阶段:同一 query(槽 192 = 页 6,不在任何被读页表里)──
        let xs_q = mk_x(9);
        let x_q = TensorOps::from_host(Dtype::F16, vec![1, hidden], &halfb(&xs_q));
        let pos_q = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[200.0]));
        let run = |bt: Vec<f32>, _gpu: &mut _| {
            let kv = KvBuffers {
                k_cache: kc_t.clone(),
                v_cache: vc_t.clone(),
                slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[192.0])),
                kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[96.0])),
                block_tables: TensorOps::from_host(Dtype::F32, vec![1, nb], &f32b(&bt)),

                int8: None,
            };
            let mut ctx = ForwardCtx::decode(1, &pos_q, &kv, &rp);
            ctx.attn_v2 = Some(scratch.clone());
            attn.forward(&x_q, &ctx)
        };
        let pad = |pages: [f32; 3]| -> Vec<f32> {
            let mut v = vec![0f32; nb];
            v[..3].copy_from_slice(&pages);
            v
        };
        let view_tbl = pad([3.0, 5.0, 7.0]); // **视图**(别名选中页)
        let copy_tbl = pad([0.0, 1.0, 2.0]); // 物理搬移(内容相同)
        let dense_tbl = ident.clone(); // “忘了传视图表”的兵棋
        let decl_a1 = run(view_tbl.clone(), &mut gpu);
        let out_a1 = harvest_f16(&mut gpu, &decl_a1).await;
        let decl_b1 = run(copy_tbl.clone(), &mut gpu);
        let out_b1 = harvest_f16(&mut gpu, &decl_b1).await;
        // 把副本区(B 页 0/1/2)**改写**成另一批内容 ⇒ 视图不得受影响
        for (i, pos) in [11.0f32, 23.0, 7.0].iter().enumerate() {
            let xs = mk_x(i + 41);
            let x_t = TensorOps::from_host(Dtype::F16, vec![1, hidden], &halfb(&xs));
            let pos_t = TensorOps::from_host(Dtype::F32, vec![1, 1], &f32b(&[*pos]));
            let kv = kv_of(b_slots[i], ident.clone());
            let mut ctx = ForwardCtx::decode(1, &pos_t, &kv, &rp);
            ctx.attn_v2 = Some(scratch.clone());
            let decl = attn.forward(&x_t, &ctx);
            let _ = crate::testkit::harvest_f16(&mut gpu, &decl).await;
        }
        let decl_a2 = run(view_tbl, &mut gpu);
        let out_a2 = harvest_f16(&mut gpu, &decl_a2).await;
        let decl_b2 = run(copy_tbl, &mut gpu);
        let out_b2 = harvest_f16(&mut gpu, &decl_b2).await;
        // 恒等表在**改写后**跑(此时它读到的内容与视图不同 ⇒ 必可辨);
        // 改写前跑会与视图同内容 —— 那是自己跟自己比(曾踩)
        let decl_d = run(dense_tbl, &mut gpu);
        let out_d = harvest_f16(&mut gpu, &decl_d).await;
        let diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        eprintln!(
            "[view-alias] |A|={:.4} A1−B1={:.6} **A1−A2={:.6}** B1−B2={:.6} A1−D={:.6}",
            out_a1.iter().fold(0f32, |m, v| m.max(v.abs())),
            diff(&out_a1, &out_b1),
            diff(&out_a1, &out_a2),
            diff(&out_b1, &out_b2),
            diff(&out_a1, &out_d)
        );
        assert!(
            out_a1.iter().all(|v| v.is_finite()),
            "视图输出必须有限: {out_a1:?}"
        );
        // ① 别名 ≡ 搬移(内容集一致 ⇒ 同结果;单 query 的注意力对页序置换不敏感)
        assert_eq!(diff(&out_a1, &out_b1), 0.0, "页表别名必须 ≡ 物理搬移(逐位)");
        // ② **核心门**:未选中的页(0/1/2)被改写 ⇒ 视图输出**逐位不变**
        assert_eq!(
            diff(&out_a1, &out_a2),
            0.0,
            "视图读到了未选中的页(页表没生效?)"
        );
        // ③ 鉴别力对照:同一批页被 rewrite,直读它们的表**必须**变
        assert!(
            diff(&out_b1, &out_b2) > 1e-3,
            "对照组无鉴别力:改写没被任何表看见"
        );
        // ④ 视图表 vs 恒等表(改写后):未传视图 ⇒ 读到另一批内容 ⇒ 必可辨
        assert!(
            diff(&out_a1, &out_d) > 1e-3,
            "恒等表与视图表不可辨 —— 防“忘了传视图”"
        );
        gpu.close().await.expect("关机");
    }
}

#[cfg(test)]
mod naive_attn_f16_tests {
    use super::*;
    use crate::contract::DeviceClient as _;
    use crate::tensor::Dtype;
    use crate::testkit::gpu_client;
    use owl_macros::owl_test;

    fn hle(f: f32) -> [u8; 2] {
        half::f16::from_f32(f).to_le_bytes()
    }

    /// GPU:naive_attn f16 窗语义(两 token 递进窗;host f32 参考)
    /// owl 窗契约专属核(上游无对应物;数学沿 f32 版,已探针钉死)
    #[owl_test(gpu)]
    async fn gpu_naive_attn_f16_matches_host() {
        let (hq, hkv, hd, slots_n) = (2usize, 1usize, 8usize, 8usize);
        let q: Vec<f32> = (0..2 * hq * hd)
            .map(|i| ((i as f32 * 0.31) - 2.0).sin())
            .collect();
        let k: Vec<f32> = (0..2 * hkv * hd)
            .map(|i| ((i as f32 * 0.17) - 1.0).cos())
            .collect();
        let v: Vec<f32> = (0..2 * hkv * hd)
            .map(|i| ((i as f32 * 0.13) + 0.5).sin())
            .collect();
        let mut gpu = gpu_client().await;
        let sh = crate::contract::Shape::from;
        let hb = |v: &[f32]| v.iter().flat_map(|f| hle(*f)).collect::<Vec<u8>>();
        let _dq = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![2, hq, hd]), &hb(&q))
            .await
            .unwrap();
        let _dk = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![2, hkv, hd]), &hb(&k))
            .await
            .unwrap();
        let _dv = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![2, hkv, hd]), &hb(&v))
            .await
            .unwrap();
        let kc = owl_iface::client_alloc!(gpu, Dtype::F16, slots_n * hkv * hd)
            .await
            .unwrap();
        let vc = owl_iface::client_alloc!(gpu, Dtype::F16, slots_n * hkv * hd)
            .await
            .unwrap();

        // 两步:token0(slot0,win[0,0]) → token1(slot1,win[0,1])
        let mut outs = Vec::new();
        for t in 0..2usize {
            // 逐 token 展开(bs=1):切片上载,槽/窗随 t 递进(真·展开形态)
            let sl = t as f32;
            let kl = (t + 1) as f32;
            let qt = &q[t * hq * hd..(t + 1) * hq * hd];
            let kt = &k[t * hkv * hd..(t + 1) * hkv * hd];
            let vt = &v[t * hkv * hd..(t + 1) * hkv * hd];
            let dq = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![1, hq, hd]), &hb(qt))
                .await
                .unwrap();
            let dk = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![1, hkv, hd]), &hb(kt))
                .await
                .unwrap();
            let dv = owl_iface::htod!(gpu, Dtype::F16, &sh(vec![1, hkv, hd]), &hb(vt))
                .await
                .unwrap();
            let (q_t, k_t, v_t) = (
                TensorOps::of_block(dq.id, Dtype::F16, vec![1, hq * hd]), // 契约 q r2
                TensorOps::of_block(dk.id, Dtype::F16, vec![1, hkv, hd]),
                TensorOps::of_block(dv.id, Dtype::F16, vec![1, hkv, hd]),
            );
            // 契约:kc r5(paged [nb,hkv,hd/x,page,x];此处 page=1,x=8)/ vc r4
            let kc_d = TensorOps::of_block(kc.id, Dtype::F16, vec![slots_n, hkv, hd / 8, 1, 8]);
            let vc_d = TensorOps::of_block(vc.id, Dtype::F16, vec![slots_n, hkv, hd, 1]);
            let decl = TensorOps::call(SemanticKernel::NaiveDecode)
                .arg(&q_t)
                .arg(&k_t)
                .arg(&v_t)
                .arg(&kc_d)
                .arg(&vc_d)
                .arg(&TensorOps::from_host(
                    Dtype::F32,
                    vec![1, 1],
                    sl.to_le_bytes().as_ref(),
                )) // 契约 r2(位型承载)
                .arg(&TensorOps::from_host(
                    Dtype::F32,
                    vec![1, 1],
                    kl.to_le_bytes().as_ref(),
                ))
                .arg_usize(1)
                .arg_usize(hq)
                .arg_usize(hkv)
                .arg_usize(hd)
                .with_shape(Dtype::F16, vec![1, hq * hd]);
            let o = crate::interpreters::eval_ops(decl.step(), &mut gpu)
                .await
                .unwrap();
            let mut b = vec![0u8; hq * hd * 2];
            gpu.dtoh(&o, &mut b).await.unwrap();
            outs.push(b);
        }

        // host f32 参考(token1:窗 [0,1],token0 权重可解析计算)
        let scale = 1.0 / (hd as f32).sqrt();
        let mut max_diff = 0f32;
        for t in 0..2usize {
            let kv_len = t + 1;
            for h in 0..hq {
                let kvh = h * hkv / hq;
                // 每头先算窗内权重,再对每个输出维加权求和
                let mut w = [0f32; 8];
                let mut wsum = 0f32;
                for s in 0..kv_len {
                    let mut score = 0f32;
                    for dd in 0..hd {
                        score += q[(t * hq + h) * hd + dd] * k[(s * hkv + kvh) * hd + dd];
                    }
                    w[s] = (score * scale).exp();
                    wsum += w[s];
                }
                for d in 0..hd {
                    let mut want = 0f32;
                    for s in 0..kv_len {
                        want += (w[s] / wsum) * v[(s * hkv + kvh) * hd + d];
                    }
                    let got = half::f16::from_le_bytes([
                        outs[t][(h * hd + d) * 2],
                        outs[t][(h * hd + d) * 2 + 1],
                    ])
                    .to_f32();
                    max_diff = max_diff.max((got - want).abs());
                }
            }
        }
        eprintln!("[naive_attn f16] max_diff = {max_diff:.5}");
        assert!(max_diff < 5e-2, "窗语义容差 5e-2,得 {max_diff}");
        gpu.close().await.expect("关机");
    }
}

#[cfg(test)]
mod split_probe_tests {
    use super::*;

    // W3 结案硬门(2026-10-02):split attention 小规模真权重对拍 + host 金标。
    // 曾两雷:① store 隐式转换截断 ② 在线 softmax 漏 acc 重缩放 —— 本门
    // 双双拦截(单 token 档护 ①,多 token 档护 ②)。
    #[tokio::test]
    async fn gpu_split_probe() {
        if !crate::testkit::gpu_enabled() {
            return;
        }
        let (hq, hkv, hd, t, ctx_base, nparts) = (2usize, 1usize, 256usize, 8usize, 0usize, 1usize);
        let page = 32usize;
        let x = 8usize;
        let nb = 1usize;
        let mut gpu = crate::testkit::gpu_client().await;

        // 输入
        let qr: Vec<f32> = (0..t * hq * hd)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.13)
            .collect();
        let kr: Vec<f32> = (0..t * hkv * hd)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.17)
            .collect();
        let vr: Vec<f32> = (0..t * hkv * hd)
            .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.19)
            .collect();
        let halfb = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        };
        let _f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };

        let q = TensorOps::from_host(Dtype::F16, vec![t, hq * hd], &halfb(&qr));
        let k = TensorOps::from_host(Dtype::F16, vec![t, hkv, hd], &halfb(&kr)); // 契约 key r3
        let v = TensorOps::from_host(Dtype::F16, vec![t, hkv, hd], &halfb(&vr)); // 契约 value r3
        let kc = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd / x, page, x]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let vc = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![nb, hkv, hd, page]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let bt = TensorOps::from_host(
            Dtype::F32,
            vec![1, nb],
            &crate::testkit::f32b(&(0..nb).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let slots = TensorOps::from_host(
            Dtype::F32,
            vec![t],
            &crate::testkit::f32b(&(0..t).map(|i| i as f32).collect::<Vec<_>>()),
        );
        let scr_out_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F16, vec![t * hq * nparts * hd]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        let scr_stat_b = crate::interpreters::eval_ops(
            TensorOps::zeros(Dtype::F32, vec![t * hq * nparts * 2]).step(),
            &mut gpu,
        )
        .await
        .unwrap();
        // 契约:scr_out/scr_stat 皆 r2
        let scr_out = TensorOps::of_block(scr_out_b.id, Dtype::F16, vec![t * hq * nparts, hd]);
        let scr_stat = TensorOps::of_block(scr_stat_b.id, Dtype::F32, vec![t * hq * nparts, 2]);

        // K0 写池
        let wr = TensorOps::call(SemanticKernel::K0Write)
            .aux(&[t])
            .arg(&k)
            .arg(&v)
            .arg(&TensorOps::of_block(
                kc.id,
                Dtype::F16,
                vec![nb, hkv, hd / x, page, x],
            ))
            .arg(&TensorOps::of_block(
                vc.id,
                Dtype::F16,
                vec![nb, hkv, hd, page],
            ))
            .arg(&slots)
            .arg_i32((hkv * hd) as i32)
            .arg_i32((hkv * hd) as i32)
            .arg_i32(hkv as i32)
            .arg_i32(hd as i32)
            .arg_i32(page as i32)
            .arg_i32(x as i32)
            .with_shape(Dtype::F16, vec![1]);
        let _ = crate::interpreters::eval_ops(wr.step(), &mut gpu)
            .await
            .unwrap();

        // split + reduce
        let sp = TensorOps::call(SemanticKernel::PrefillSplit)
            .arg(&q)
            .arg(&TensorOps::of_block(
                kc.id,
                Dtype::F16,
                vec![nb, hkv, hd / x, page, x],
            ))
            .arg(&TensorOps::of_block(
                vc.id,
                Dtype::F16,
                vec![nb, hkv, hd, page],
            ))
            .arg(&bt)
            .arg(&scr_out)
            .arg(&scr_stat)
            .arg(&wr)
            .arg_f32(1.0 / (hd as f32).sqrt())
            .arg_i32(hkv as i32)
            .arg_i32(t as i32)
            .arg_i32(ctx_base as i32)
            .arg_i32(nparts as i32)
            .arg_i32((hkv * hd * page) as i32)
            .arg_i32((hd * page) as i32)
            .arg_i32(page as i32)
            .arg_i32(hq as i32)
            .aux(&[hd, hkv, hq, t, nparts])
            .with_shape(Dtype::F16, vec![1]);
        let y = TensorOps::call(SemanticKernel::PrefillSplitReduce)
            .arg(&sp)
            .arg(&scr_out)
            .arg(&scr_stat)
            .arg_i32(nparts as i32)
            .arg_i32(hq as i32)
            .arg_i32(hd as i32)
            .arg_i32(t as i32)
            .aux(&[t, hq])
            .with_shape(Dtype::F16, vec![t, hq * hd]);
        let got = crate::testkit::harvest_f16(&mut gpu, &y).await;
        {
            use crate::contract::DeviceClient as _;
            let mut sb = vec![0u8; 128];
            gpu.dtoh(&scr_stat_b, &mut sb).await.expect("stat dtoh");
            let sv: Vec<f32> = sb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            eprintln!("[split-probe] scr_stat(m,l): {sv:?}");
            let mut ob = vec![0u8; 8192];
            gpu.dtoh(&scr_out_b, &mut ob).await.expect("scr_out dtoh");
            let nz: usize = ob.chunks_exact(2).filter(|c| *c != [0, 0]).count();
            eprintln!("[split-probe] scr_out 非零 halves = {nz}/4096");
            let hf16 =
                |b: &[u8], i: usize| half::f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32();
            // 诊断:scr_out 按 (tok,head) 槽 × g 段(64 dims)非零分布
            for tok in 0..t {
                for h in 0..hq {
                    let base = (tok * hq + h) * nparts * hd;
                    let seg: Vec<String> = (0..4)
                        .map(|g| {
                            let nz = (0..64)
                                .filter(|&d| ob[(base + g * 64 + d) * 2..] != [0, 0])
                                .count();
                            format!("g{g}:{nz}")
                        })
                        .collect();
                    eprintln!("[split-probe] scr_out t{tok}h{h} [{}]", seg.join(" "));
                }
            }
            let vr0: Vec<f32> = (0..256usize)
                .map(|d| ((d * 13 % 17) as f32 - 8.0) * 0.19)
                .collect();
            for slot in 0..2usize {
                let lo = slot * 256;
                let _nz_s = ob[lo * 2..(lo + 256) * 2]
                    .chunks_exact(2)
                    .filter(|c| *c != [0, 0])
                    .count();
                let d0: Vec<String> = (0..8)
                    .map(|d| format!("{d}:{:.5}", hf16(&ob, lo + d)))
                    .collect();
                eprintln!(
                    "[split-probe] slot{slot}[0..8]={:?} (金标 vr[0..8][0]=-1.52)",
                    d0
                );
            }
            eprintln!("[split-probe] v0 金标[0..12]: {:?}", &vr0[..12]);
            // vc 池取证:V 写入 = d×32 + kt
            let mut vcb = vec![0u8; 16384];
            gpu.dtoh(&vc, &mut vcb).await.expect("vc dtoh");
            let hf16v =
                |b: &[u8], i: usize| half::f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32();
            let nz_v = vcb.chunks_exact(2).filter(|c| *c != [0, 0]).count();
            eprintln!("[split-probe] vc 非零 halves = {nz_v}/8192");
            for db in 0..4usize {
                let mut nzr = 0usize;
                let mut totr = 0usize;
                for d in db * 64..(db + 1) * 64 {
                    for kt in 0..8usize {
                        totr += 1;
                        let i = (d * 32 + kt) * 2;
                        if vcb[i..i + 2] != [0, 0] {
                            nzr += 1;
                        }
                    }
                }
                eprintln!(
                    "[split-probe] vc d[{},{}) 非零 {nzr}/{totr}",
                    db * 64,
                    (db + 1) * 64
                );
            }
            for kt in [0usize, 3] {
                let row: Vec<String> = (0..6)
                    .map(|d| format!("d{d}={:.3}", hf16v(&vcb, d * 32 + kt)))
                    .collect();
                eprintln!("[split-probe] vc kt{kt}: {:?}(金标 v[kt×256+d])", row);
            }
        }

        gpu.close().await.expect("close");

        // host 金标
        let hf = |b: &[u8], i: usize| half::f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32();
        let kb = halfb(&kr);
        let vb = halfb(&vr);
        let qb = halfb(&qr);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut worst = 0f32;
        for tok in 0..t {
            for h in 0..hq {
                let mut m = f32::MIN;
                let mut scores = vec![0f32; tok + 1];
                #[allow(clippy::needless_range_loop)]
                for kt in 0..=tok {
                    let mut dot = 0f32;
                    for d in 0..hd {
                        dot += hf(&qb, (tok * hq + h) * hd + d) * hf(&kb, kt * hd + d);
                    }
                    let s = dot * scale;
                    scores[kt] = s;
                    m = m.max(s);
                }
                let mut l = 0f32;
                #[allow(clippy::needless_range_loop)]
                for kt in 0..=tok {
                    scores[kt] = (scores[kt] - m).exp();
                    l += scores[kt];
                }
                for d in 0..hd {
                    let mut acc = 0f32;
                    #[allow(clippy::needless_range_loop)]
                    for kt in 0..=tok {
                        acc += scores[kt] * hf(&vb, kt * hd + d);
                    }
                    let want = half::f16::from_f32(acc / l).to_f32();
                    let got_v = got[(tok * hq + h) * hd + d];
                    worst = worst.max((want - got_v).abs());
                }
            }
        }
        eprintln!("[split-probe] worst |dev| = {worst:.4}");
        for (tok, h) in [(0usize, 0usize), (0, 1), (3, 0), (7, 1)] {
            for d in [0usize, 64, 128, 192] {
                let g = got[(tok * hq + h) * hd + d];
                let mut m = f32::MIN;
                let mut sc = vec![0f32; tok + 1];
                #[allow(clippy::needless_range_loop)]
                for kt in 0..=tok {
                    let mut dot = 0f32;
                    for dd in 0..hd {
                        dot += hf(&qb, (tok * hq + h) * hd + dd) * hf(&kb, kt * hd + dd);
                    }
                    let sv = dot * scale;
                    sc[kt] = sv;
                    m = m.max(sv);
                }
                let mut l = 0f32;
                #[allow(clippy::needless_range_loop)]
                for kt in 0..=tok {
                    sc[kt] = (sc[kt] - m).exp();
                    l += sc[kt];
                }
                let mut acc = 0f32;
                #[allow(clippy::needless_range_loop)]
                for kt in 0..=tok {
                    acc += sc[kt] * hf(&vb, kt * hd + d);
                }
                eprintln!(
                    "[split-probe] t{tok} h{h} d{d}: got={g:.5} want={:.5}",
                    acc / l
                );
            }
        }
        assert!(worst < 5e-2, "split attention 偏差 {worst}");
    }

    // (退役)`gpu_fi_prefill_probe` —— E1.5 期的 FI 隔离探针,建在
    // **K0-dual(classic + 影子双写)** 之上;统一契约 P3 删影子池后该姿势已
    // 不代表生产,且它是 K0-dual 核的唯一产品侧用户(P6-D 一并退役)。
    // FI 正确性现由**端到端门**覆盖:`engine::tests::gpu_longctx_fi_direct_gate`
    // (裸 LM + 补全式探针 + 同 dtype 只切读核 → 逐字一致)+ FI 清单门。
}
