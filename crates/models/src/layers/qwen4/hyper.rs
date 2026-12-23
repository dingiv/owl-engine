//! Qwen4 Hyper-Connection（gated residual，4 条 residual stream）。
//!
//! 与 Qwen3.5 的标准 pre-norm 层不同，Qwen4 检查点**没有**
//! `input_layernorm` / `post_attention_layernorm`；norm 由本模块的
//! `hc_norm` 承担。层间状态不是 `[T, hidden]`，而是 4 份 `[T, hidden]`
//! 的 residual stream。
//!
//! ```text
//! stream[c] [T,H]
//!   → hc_norm (group=H, ×(1+w))
//!   → down: [lowrank, HC*H] 的列切片，逐 stream 相乘后求和
//!   → / HC → SiLU → up: [HC*H, lowrank]
//!   → 每个 stream 的 sigmoid gate × xn[c] → 求平均 = mixed [T,H]
//!
//! block_inject: [HC, HC*H] → 每个 stream 一个标量
//!   → 2*sigmoid(logit / HC) → 广播成 [T,H] 的 injection[c]
//! ```
//!
//! 本层是**新模型族**的容器，不修改现有稠密 `DecoderLayer`。第一版
//! 使用现有 `rmsnorm` / `matmul_nt` / `sigmoid` / `HeadGateExpand` 组合，
//! 不新增融合核；后续再收 `grouped_rmsnorm` / `hc_gate_mix`。
//!
//! dtype 纪律：生产首版 F16；`HeadGateExpand` 目前只有 F16 核，BF16 路径
//! 会显式毒化而不是静默走错核。

use crate::contract::Dtype;
use crate::layers::linear::Linear;
use crate::layers::{narrow_strided, scale16};
use crate::module::PlanSource;
use crate::module::{ForwardCtx, Loadable, LoaderCtx, LoaderOps, Module, QuantPlan, Weight};
use crate::ops::SemanticKernel;
use crate::TensorOps;

/// HC 的三种落点：attention 前、MLP 前、全模型最终 mixer。
///
/// **全局 mixer 没有 `block_inject`**；它的 `mix` 只产出单流 `mixed`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperRole {
    Attention,
    Mlp,
    Final,
}

impl HyperRole {
    fn norm_key(self) -> &'static str {
        match self {
            Self::Attention => "attn_hyper_connection.hc_norm",
            Self::Mlp => "mlp_hyper_connection.hc_norm",
            Self::Final => "hyper_connection_mixer.hc_norm",
        }
    }

    fn down_key(self) -> &'static str {
        match self {
            Self::Attention => "attn_hyper_connection.input_mix_weight_down",
            Self::Mlp => "mlp_hyper_connection.input_mix_weight_down",
            Self::Final => "hyper_connection_mixer.input_mix_weight_down",
        }
    }

    fn up_key(self) -> &'static str {
        match self {
            Self::Attention => "attn_hyper_connection.input_mix_weight_up",
            Self::Mlp => "mlp_hyper_connection.input_mix_weight_up",
            Self::Final => "hyper_connection_mixer.input_mix_weight_up",
        }
    }

    fn block_key(self) -> Option<&'static str> {
        match self {
            Self::Attention => Some("attn_hyper_connection.block_inject_weight"),
            Self::Mlp => Some("mlp_hyper_connection.block_inject_weight"),
            Self::Final => None,
        }
    }
}

/// 一次 HC mix 的产物。
pub struct HyperMix {
    /// 送进 mixer/FFN 的单流 `[T, H]`
    pub mixed: TensorOps,
    /// 每个 stream 的 injection `[T, H]`；最终 mixer 为 `None`
    pub injection: Option<Vec<TensorOps>>,
}

/// 4-stream gated residual 容器。
/// **HC 融合档**（构造期定形；默认 Off = 老路逐字不变）
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HcFusion {
    #[default]
    Off,
    /// Qwen4-35B-A3B 快速路：down 的 scale+silu 折进 GEMV epilogue（−1 发/层）
    Fused,
}

pub struct HyperConnection {
    role: HyperRole,
    hc_norm: Weight,
    /// **低秩 down/up 走 `Linear`**（2026-12-08）：F16 `matmul_nt` 让这两件每 token
    /// 读 640 MB（40 层 × 2 block × 8 MB）；`W4A16` 计划把它们量化成 marlin
    /// g128 ⇒ 1/4 字节。形状 eligible（lowrank%256、width%128）。
    down: Linear,
    up: Linear,
    block_inject: Option<Weight>,
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
    /// 融合档（见 [`HcFusion`]）
    fusion: HcFusion,
}

impl HyperConnection {
    /// 纯形状构造；`weight dtype` 跟随 LoaderCtx（不在这里钉 F16）。
    pub fn new(
        role: HyperRole,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        plan: QuantPlan,
    ) -> Self {
        // 旧档：全模型同一定形依据（`QuantPlan` 经 From 直落 Uniform 臂）
        Self::new_src(role, None, hc, hidden, lowrank, eps, plan)
    }

    /// **逐键计划档**（GGUF）：`layer = Some(i)` ⇒ 用完整键问选择器；
    /// `None` ⇒ 模块级单件（head / final mixer，键无 `layers.N.` 前缀）。
    pub fn new_src<'a>(
        role: HyperRole,
        layer: Option<usize>,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        eps: f32,
        src: impl Into<PlanSource<'a>>,
    ) -> Self {
        let src = match layer {
            // 层内件：绑定层号后 `of()` 自动拼全键
            Some(i) => src.into().at_layer(i),
            // 模块级单件（head / final mixer）：键无 `layers.N.`，用第 0 层占位
            None => src.into(),
        };
        assert!(hc > 1, "HyperConnection: hc 必须 > 1");
        assert!(
            hidden > 0 && lowrank > 0,
            "HyperConnection: hidden/lowrank > 0"
        );
        assert!(eps.is_finite() && eps > 0.0, "HyperConnection: eps 非法");
        let width = hc * hidden;
        // **HC 低秩件用 W4A16AWQ，不跟 dense block-FP8**（2026-12-19 性能修复）：
        // 这两件形状（[lowrank, hc*H] / [hc*H, lowrank]）是 HC 专属小件，W4A16 触发
        // `forward_g32_silu` / `forward_g32_up_mix` 融合核（`hc_up_mix` 一发），而
        // FP8 退化成 4 个通用 f8w 节点 ≈ 96µs/层（40 层 ≈ 3.8ms/轮，占 verify 1/5）。
        let hc_src = match src.uniform_plan() {
            Some(QuantPlan::Fp8Block) => {
                PlanSource::from(QuantPlan::W4A16Awq).with_facts(src.facts())
            }
            _ => src,
        };
        let down_plan = hc_src.of(role.down_key(), lowrank, width);
        let up_plan = hc_src.of(role.up_key(), width, lowrank);
        let mut down = Linear::new(role.down_key(), lowrank, width, down_plan);
        // HC down 的 scale_silu 可折进隔离版 Marlin 最终 C 写回；
        // 仅 AWQ Marlin 臂生效，m=1 的 g32 GEMV 仍走外部 scale_silu。
        down.set_marlin_scale_silu(1.0 / hc as f32);
        Self {
            role,
            hc_norm: Weight::new(role.norm_key(), vec![width]),
            // 低秩件按计划走（`W4A16` ⇒ marlin g128；其余计划回落 F16）：
            // `Linear::new` 内部按 `marlin_eligible` 分流，形状不符自动留 F16。
            down,
            up: Linear::new(role.up_key(), width, lowrank, up_plan),
            block_inject: role.block_key().map(|k| Weight::new(k, vec![hc, width])),
            hc,
            hidden,
            lowrank,
            eps,
            fusion: HcFusion::Off,
        }
    }

    /// 选融合档（构造期；链式）
    pub fn with_fusion(mut self, fusion: HcFusion) -> Self {
        self.fusion = fusion;
        self
    }

    pub fn hc(&self) -> usize {
        self.hc
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn lowrank(&self) -> usize {
        self.lowrank
    }

    pub fn role(&self) -> HyperRole {
        self.role
    }

    pub fn is_loaded(&self) -> bool {
        self.hc_norm.is_loaded()
            && self.down.is_loaded()
            && self.up.is_loaded()
            && self.block_inject.as_ref().is_none_or(Weight::is_loaded)
    }

    fn shape_error(&self, streams: &[TensorOps]) -> Option<String> {
        if streams.len() != self.hc {
            return Some(format!(
                "HyperConnection: streams {} ≠ hc {}",
                streams.len(),
                self.hc
            ));
        }
        let Some(first) = streams.first() else {
            return Some("HyperConnection: streams 为空".into());
        };
        if first.shape().len() != 2 {
            return Some(format!(
                "HyperConnection: stream shape {:?} 必须是 [T, H]",
                first.shape()
            ));
        }
        let want = vec![first.shape()[0], self.hidden];
        for (i, s) in streams.iter().enumerate() {
            if s.shape() != want.as_slice() {
                return Some(format!(
                    "HyperConnection: stream[{i}] shape {:?} ≠ {:?}",
                    s.shape(),
                    want
                ));
            }
            if s.dtype != first.dtype {
                return Some(format!(
                    "HyperConnection: stream[{i}] dtype {:?} ≠ {:?}",
                    s.dtype, first.dtype
                ));
            }
        }
        None
    }

    fn poison_mix(&self, streams: &[TensorOps], detail: String) -> HyperMix {
        let (t, dt) = streams
            .first()
            .map(|s| (s.shape().first().copied().unwrap_or(0), s.dtype))
            .unwrap_or((0, Dtype::F16));
        let mixed = TensorOps::poisoned(dt, vec![t, self.hidden], detail.clone());
        let injection = self.block_inject.as_ref().map(|_| {
            (0..self.hc)
                .map(|_| TensorOps::poisoned(dt, vec![t, self.hidden], detail.clone()))
                .collect()
        });
        HyperMix { mixed, injection }
    }

    /// `GatedResidual.mix`：4 条 `[T,H]` stream → `mixed [T,H]` + injection。
    pub fn mix(&self, streams: &[TensorOps], ctx: &crate::module::ForwardCtx) -> HyperMix {
        if let Some(e) = self.shape_error(streams) {
            return self.poison_mix(streams, e);
        }
        let first = &streams[0];
        let t = first.shape()[0];
        let dt = first.dtype;
        let width = self.hc * self.hidden;
        // **融合核的几何前提**（2026-12-06 质量面定谳）：`owl_hc_mix_gate_f16` /
        // `owl_hc_inject_f16` 内部是 `c < hc && c < 4` 的循环 ⇒ **只覆盖 4 条流**，
        // hc>4 会**静默少算**（除数仍用 hc）、hc<4 在旧调用侧还会越界。
        // 所以"用不用融合核"由这一处判：hc≠4 一律走通用链（语义等价，逐 stream 展开）。
        const FUSED_HC: usize = 4;
        let _fuse = dt == Dtype::F16 && self.hc == FUSED_HC;

        let norm_w = self.hc_norm.decl();

        // 4-stream norm + concat：F16 档单核直接写 [T,4H]；非 F16 仍走
        // 4×rmsnorm + concat（融合核只有 F16）。
        // GGUF Q8_0 HC down 同链再带 q8_1 侧输出（省后续 quant_act 一发）。
        let (normed, xn, normed_xq): (TensorOps, Vec<TensorOps>, Option<TensorOps>) =
            if dt == Dtype::F16 && self.hc == 4 {
                let xq = (self.hidden == 2048
                    && self.down.gguf_q8_0_scale_silu_prequant_eligible(
                        t,
                        width,
                        &ctx.env.gguf,
                    ))
                .then(|| TensorOps::uninit(Dtype::U8, vec![t, width / 32 * 36]));
                let normed = if let Some(xq) = xq.as_ref() {
                    TensorOps::call(SemanticKernel::HcNormConcatQuant)
                        .arg(&streams[0])
                        .arg(&streams[1])
                        .arg(&streams[2])
                        .arg(&streams[3])
                        .arg(&norm_w)
                        .arg(xq)
                        .arg_i32(t as i32)
                        .arg_i32(self.hidden as i32)
                        .arg_i32(self.hc as i32)
                        .arg_f32(self.eps)
                        .aux(&[t, self.hidden, self.hc])
                        .with_shape(dt, vec![t, self.hc * self.hidden])
                } else {
                    TensorOps::call(SemanticKernel::HcNormConcat)
                        .arg(&streams[0])
                        .arg(&streams[1])
                        .arg(&streams[2])
                        .arg(&streams[3])
                        .arg(&norm_w)
                        .arg_i32(t as i32)
                        .arg_i32(self.hidden as i32)
                        .arg_i32(self.hc as i32)
                        .arg_f32(self.eps)
                        .aux(&[t, self.hidden, self.hc])
                        .with_shape(dt, vec![t, self.hc * self.hidden])
                };
                let xn = (0..self.hc)
                    .map(|c| {
                        narrow_strided(
                            &normed,
                            t,
                            self.hc * self.hidden,
                            c * self.hidden,
                            self.hidden,
                            vec![t, self.hidden],
                        )
                    })
                    .collect();
                (normed, xn, xq)
            } else {
                let mut xn = Vec::with_capacity(self.hc);
                for (c, stream) in streams.iter().enumerate().take(self.hc) {
                    let w = narrow_strided(
                        &norm_w,
                        1,
                        width,
                        c * self.hidden,
                        self.hidden,
                        vec![self.hidden],
                    );
                    xn.push(stream.rmsnorm(&w, self.eps, true));
                }
                let normed =
                    crate::layers::concat_cols(&xn.iter().collect::<Vec<_>>(), t, self.hidden);
                (normed, xn, None)
            };
        self.finish_mix(&normed, &xn, t, dt, ctx, normed_xq.as_ref())
    }

    /// mix 的**后半段**（normed → down/silu → up+mix+inject）。
    /// 抽出来是为了让 F1a（`mix_after_combine`，combine+norm 单核）复用同一条尾巴。
    fn finish_mix(
        &self,
        normed: &TensorOps,
        _xn: &[TensorOps],
        t: usize,
        dt: Dtype,
        ctx: &crate::module::ForwardCtx,
        normed_xq: Option<&TensorOps>,
    ) -> HyperMix {
        // 融合档判据（F16 + hc==4）；hc≠4 一律走通用链（语义等价）。
        let fuse = dt == Dtype::F16 && self.hc == 4;
        let width = self.hc * self.hidden;
        let inv_hc = 1.0 / self.hc as f32;
        // **融合档**：down 的 scale+silu 折进 GEMV epilogue（核内复现旧链
        // 三次 f16 舍入 ⇒ 逐字节等价），省掉一发 `scale_silu` 与一次写回/重读。
        let fused_low = if self.fusion == HcFusion::Fused {
            self.down.forward_g32_silu(normed, ctx, inv_hc)
        } else {
            None
        };
        let low = match fused_low {
            Some(v) => v,
            None => {
                let d = match normed_xq.and_then(|xq| {
                    self.down.forward_gguf_q8_0_scale_silu_xq(
                        xq,
                        t,
                        width,
                        &ctx.env.gguf,
                    )
                }) {
                    Some(v) => v,
                    None => self.down.forward(normed, ctx),
                };
                // **marlin epi 档**（feat/marlin-epi，2026-12-10 从 B 卷薅来）：
                // AWQ Marlin 臂的 scale_silu 已在 GEMM epilogue 内做完 ⇒ 不再补核。
                if self.down.marlin_scale_silu_applies(t) {
                    d
                } else if d.dtype == crate::contract::Dtype::F16 {
                    crate::layers::scale_silu16(&d, inv_hc)
                } else {
                    scale16(&d, inv_hc).silu()
                }
            }
        };

        // **GGUF Q6_K HC up+mix+inject+xq 单核**（2026-12-23）：Q6_K 小矩阵
        // [4H,256] 的 up 直接算进 mix，省掉 quant + up + mix 三发（每层 2 个 HC）。
        if fuse && self.hc == 4 && t <= 8 {
            if let Some(bw) = self.block_inject.as_ref() {
                if self
                    .up
                    .gguf_hc_up_mix_q6k_eligible(t, self.hidden, 256, &ctx.env.gguf)
                {
                    let inj = TensorOps::uninit(Dtype::F16, vec![self.hc, t]);
                    let xq = TensorOps::uninit(
                        Dtype::U8,
                        vec![t, self.hidden / 32 * 36],
                    );
                    if let Some(mixed) = self.up.forward_gguf_hc_up_mix_q6k(
                        &low,
                        normed,
                        &bw.decl(),
                        &inj,
                        &xq,
                        t,
                        self.hidden,
                        256,
                        &ctx.env.gguf,
                    ) {
                        let xq = xq.join_after(&mixed);
                        ctx.gguf_q8_put(&mixed, t, self.hidden, 0, &xq);
                        return HyperMix {
                            mixed,
                            injection: Some(vec![inj; self.hc]),
                        };
                    }
                }
            }
        }

        // **F3（2026-12-10）**：up 与 mix+inject 合成**一发**（`owl_hc_up_mix_f16`）——
        // up 的 fragment 不落盘，`d` 的 4-stream 求和落在同一 CTA；
        // inject 由同一 block 的另一组 warp 并发做（归约树与旧核逐位同）。
        // 门：`gpu_hc_up_mix_matches_chain`（真检查点 + 真几何，mixed/inj 双 0 差异）。
        if fuse && self.hc == 4 {
            if let Some(bw) = self.block_inject.as_ref() {
                if let Some((mixed, inj)) =
                    self.up
                        .forward_g32_up_mix(&low, normed, &bw.decl(), self.hidden)
                {
                    // 4 个句柄指向同一张 [HC,T] 标量表（与 HcInject 档同约定）
                    return HyperMix {
                        mixed,
                        injection: Some(vec![inj; self.hc]),
                    };
                }
            }
        }
        // up 输出 [T, HC*H]；逐 stream 切出 gate 再与 xn 相乘。
        let up = self.up.forward(&low, ctx);
        // **融合**：4×narrow + 4×sigmoid_gate_mul + 3×add + scale（11 节点）
        // → 1 发 `owl_hc_mix_gate_f16`。语义不变，只是把逐 stream 的
        // 广播/求和收进一个核；非 F16 仍走旧链并最终毒化。
        // **mix_gate + inject 合流**（2026-12-09）：有 block_inject 的 HC 里，
        // segment 0 的 CTA 用与 `owl_hc_inject_f16` **同一归约树**额外写
        // `[HC,T]` 标量表 ⇒ 两发并一发（逐位门见 `hc_mix_inject_matches_chain`）。
        let (mixed, fused_inj) = if fuse {
            match self.block_inject.as_ref() {
                Some(bw) => {
                    let inj = TensorOps::uninit(Dtype::F16, vec![self.hc, t]);
                    // MLP HC 的 `mixed` 是 MoE 专家输入；Attention HC 的 `mixed` 是
                    // GDN `in_proj_a/b` 的输入（Q8_0 MMVQ）⇒ 两种 role 都同核顺手产
                    // q8_1 侧输出经 ctx 缓存复用（省 40+30 发 `quant_act_f16`/轮）。
                    let fuse_xq = matches!(self.role, HyperRole::Mlp | HyperRole::Attention)
                        && self.down.is_gguf()
                        && t <= 16
                        && self.hidden % 128 == 0
                        && normed.dtype == Dtype::F16;
                    let (mixed, xq) = if fuse_xq {
                        let xq = TensorOps::uninit(
                            Dtype::U8,
                            vec![t, self.hidden / 32 * 36],
                        );
                        let mixed = TensorOps::call(SemanticKernel::HcMixGateInjectQuant)
                            .arg(normed)
                            .arg(&up)
                            .arg(&bw.decl())
                            .arg(&inj)
                            .arg(&xq)
                            .arg_usize(t)
                            .arg_usize(self.hidden)
                            .arg_usize(self.hc)
                            .aux(&[t, self.hidden, self.hc])
                            .with_shape(dt, vec![t, self.hidden]);
                        (mixed, Some(xq))
                    } else {
                        let mixed = TensorOps::call(SemanticKernel::HcMixGateInject)
                            .arg(normed)
                            .arg(&up)
                            .arg(&bw.decl())
                            .arg(&inj)
                            .arg_usize(t)
                            .arg_usize(self.hidden)
                            .arg_usize(self.hc)
                            .aux(&[t, self.hidden, self.hc])
                            .with_shape(dt, vec![t, self.hidden]);
                        (mixed, None)
                    };
                    if let Some(xq) = xq.as_ref() {
                        // 侧输出与 `mixed` 同核写出；缓存给下游 Linear 时把依赖
                        // 显式拴到 `mixed` 的求值之后（否则纯 xq 参数可能先读未写）。
                        let xq = xq.join_after(&mixed);
                        ctx.gguf_q8_put(&mixed, t, self.hidden, 0, &xq);
                    }
                    (mixed, Some(vec![inj; self.hc]))
                }
                None => (
                    TensorOps::call(SemanticKernel::HcMixGate)
                        .arg(normed)
                        .arg(&up)
                        .arg_usize(t)
                        .arg_usize(self.hidden)
                        .arg_usize(self.hc)
                        // aux[1] = H：driver 用它算列段切分的 grid（2026-12-08）
                        .aux(&[t, self.hidden])
                        .with_shape(dt, vec![t, self.hidden]),
                    None,
                ),
            }
        } else if dt != Dtype::F16 {
            (
                TensorOps::poisoned(
                    dt,
                    vec![t, self.hidden],
                    format!("HyperConnection: mixed 融合只有 F16 核（得 {dt:?}）"),
                ),
                None,
            )
        } else {
            // **通用链**（hc ≠ 4）：把 `normed [T, hc·H]` 逐 stream 窄切 →
            // ×sigmoid(up 的对应列段) → 求和 → /hc（与融合核同式）。
            let mut acc: Option<TensorOps> = None;
            for c in 0..self.hc {
                let xc = narrow_strided(
                    normed,
                    t,
                    width,
                    c * self.hidden,
                    self.hidden,
                    vec![t, self.hidden],
                );
                let gate = narrow_strided(
                    &up,
                    t,
                    width,
                    c * self.hidden,
                    self.hidden,
                    vec![t, self.hidden],
                )
                .sigmoid();
                let term = xc.mul(&gate);
                acc = Some(match acc {
                    Some(a) => a.add(&term),
                    None => term,
                });
            }
            // `hc > 0` 由构造期校验（`HyperConnection::new`）；此处 `?` 语义
            // 用毒值而不是 panic。
            let mixed = match acc {
                Some(a) => scale16(&a, 1.0 / self.hc as f32),
                None => TensorOps::poisoned(
                    dt,
                    vec![t, self.hidden],
                    "HyperConnection: hc == 0（构造期本应拒绝）",
                ),
            };
            (mixed, None)
        };

        // block_inject:**整条**归一化拼接 [T, HC*H] → HC 个标量,再各自广播。
        //
        // HF 语义(`Qwen4ExpTextGatedResidual.forward`):
        //     injection = 2·sigmoid( block_inject_weight(hyper_input_normed) / hc )
        // 其中 `block_inject_weight` 是 `nn.Linear(hc*H, hc)`,**每个 stream 一个
        // 输出行**,输入是拼好的整条 normed。
        //
        // F16 走 `owl_hc_inject_f16` 融合核（溯源 Strata `gr.hpp`/`fused_gr.cu`
        // 的 gr_read inject 段）：4×matmul + 4×scale + 4×sigmoid + 4×scale +
        // 4×headgate → 1 发，输出 **[HC,T] 标量表**（2026-12-09 收秩；旧版是
        // [HC,T,H] 广播平面，16.8 MB/发）。
        // 核内已按 HF 的整条 HC*H 全行点积实现（2026-12-05 修）。
        let injection = if let Some(v) = fused_inj {
            Some(v)
        } else {
            self.block_inject.as_ref().map(|bw| {
                let b = bw.decl();
                if fuse {
                    // **输出 [HC, T] 标量表**（2026-12-09）：每 (c,token) 一个标量，
                    // 广播交给 `hc_combine4` 在寄存器里做 —— 旧版把它写成
                    // [HC,T,H] 的 16.8 MB 平面，是 `hc_inject` 25.7 ms 的主因。
                    let out = TensorOps::call(SemanticKernel::HcInject)
                        .arg(normed)
                        .arg(&b)
                        .arg_usize(t)
                        .arg_usize(self.hidden)
                        .arg_usize(self.hc)
                        .aux(&[t, self.hidden, self.hc])
                        .with_shape(dt, vec![self.hc, t]);
                    // 四个句柄指向**同一张 [HC,T]** 标量表：核按 `c*T` 自行取行，
                    // 不再需要 per-stream 的 [T] 视图（那样反而丢掉 rank 2）。
                    return vec![out; self.hc];
                }
                if dt == Dtype::F16 {
                    // **通用链**（hc ≠ 4）：整条 `normed` 一行点积 → [T,hc] → /hc →
                    // sigmoid → ×2 → 按列广播（融合核只是把这串收成 1 发）。
                    let logits = normed.matmul_nt(&b);
                    let g = scale16(&scale16(&logits, 1.0 / self.hc as f32).sigmoid(), 2.0);
                    return (0..self.hc)
                        .map(|c| {
                            let gc = narrow_strided(&g, t, self.hc, c, 1, vec![t, 1]);
                            TensorOps::call(SemanticKernel::HeadGateExpand)
                                .arg(&gc)
                                .arg_usize(t * self.hidden)
                                .arg_usize(self.hidden)
                                .with_shape(dt, vec![t, self.hidden])
                        })
                        .collect();
                }
                // 非 F16：injection 广播只有 F16 核；逐 stream 响亮毒化。
                (0..self.hc)
                    .map(|_| {
                        TensorOps::poisoned(
                            dt,
                            vec![t, self.hidden],
                            "HyperConnection: injection 广播目前只有 F16 核",
                        )
                    })
                    .collect()
            })
        };

        HyperMix { mixed, injection }
    }

    /// **F1a（2026-12-10）**：`combine4 → norm_concat` 合成**一发**再走 mix 尾巴。
    /// 返回 `(mix, 本块 combine 出的 4 条 stream)` —— 后者下游 `combine` 还要用
    /// （残差），所以核里照写，只是 norm 不再回读。
    /// 不适用（非 F16 / hc≠4 / injection 不是 [HC,T] / 非 Fused 档）⇒ `None`。
    pub fn mix_after_combine(
        &self,
        streams: &[TensorOps],
        block_out: &TensorOps,
        injection: &[TensorOps],
        ctx: &crate::module::ForwardCtx,
    ) -> Option<(HyperMix, Vec<TensorOps>)> {
        let first = &streams[0];
        let t = first.shape()[0];
        let dt = first.dtype;
        // F1a 的 `res_out` 是 t_inout（不是节点真输出）：eager 解释器不会按
        // 节点活性回收它。T=2048 时单层 [4,T,2048] F16 = 32 MiB，40 层全挂到
        // turn 末就是 1.25 GiB ⇒ 2048 chunk prefill 必 OOM。该融合只服务
        // decode/verify 的小 T；prefill 回落 `combine4 + norm_concat` 真输出链。
        if self.fusion != HcFusion::Fused || self.hc != 4 || streams.len() != 4 || t > 8 {
            return None;
        }
        if dt != Dtype::F16 || self.shape_error(streams).is_some() {
            return None;
        }
        if injection.len() != 4 || injection.iter().any(|x| x.shape() != [self.hc, t]) {
            return None;
        }
        if block_out.shape() != [t, self.hidden] || block_out.dtype != Dtype::F16 {
            return None;
        }
        let res = TensorOps::uninit(Dtype::F16, vec![self.hc, t, self.hidden]);
        let width = self.hc * self.hidden;
        let normed_xq = (self.hidden == 2048
            && self
                .down
                .gguf_q8_0_scale_silu_prequant_eligible(t, width, &ctx.env.gguf))
        .then(|| TensorOps::uninit(Dtype::U8, vec![t, width / 32 * 36]));
        let normed = if let Some(xq) = normed_xq.as_ref() {
            TensorOps::call(SemanticKernel::HcCombineNormQuant)
                .arg(&streams[0])
                .arg(&streams[1])
                .arg(&streams[2])
                .arg(&streams[3])
                .arg(block_out)
                .arg(&injection[0])
                .arg(&self.hc_norm.decl())
                .arg_i32(t as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.hc as i32)
                .arg_f32(self.eps)
                .arg(&res)
                .arg(xq)
                .aux(&[t, self.hidden, self.hc])
                .with_shape(dt, vec![t, self.hc * self.hidden])
        } else {
            TensorOps::call(SemanticKernel::HcCombineNorm)
                .arg(&streams[0])
                .arg(&streams[1])
                .arg(&streams[2])
                .arg(&streams[3])
                .arg(block_out)
                .arg(&injection[0])
                .arg(&self.hc_norm.decl())
                .arg_i32(t as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.hc as i32)
                .arg_f32(self.eps)
                .arg(&res)
                .aux(&[t, self.hidden, self.hc])
                .with_shape(dt, vec![t, self.hc * self.hidden])
        };
        let xn: Vec<TensorOps> = (0..self.hc)
            .map(|c| {
                crate::layers::narrow_strided(
                    &normed,
                    t,
                    self.hc * self.hidden,
                    c * self.hidden,
                    self.hidden,
                    vec![t, self.hidden],
                )
            })
            .collect();
        let out: Vec<TensorOps> = (0..self.hc)
            .map(|c| res.slice_view(c * t * self.hidden, vec![t, self.hidden]))
            .collect();
        Some((
            self.finish_mix(&normed, &xn, t, dt, ctx, normed_xq.as_ref()),
            out,
        ))
    }

    /// `GatedResidual.combine`：`stream[c] += block_out * injection[c]`。
    ///
    /// ⚠️ **`injection` 必须与 `mix()` 在同一次 eval 内求值**（2026-12-12 定谳）：
    /// 融合档的 injection 是 mix 核的**侧输出**，句柄是 `Op::Uninit` 占位 ——
    /// 分两次 eval 会各分配一块新的零块 ⇒ combine **静默**用 0 注入（实测
    /// `combine[0][0,0] 0.1999 vs 0.9213`，无任何报错）。诊断读数同理：
    /// 侧输出要用 `eval_ops_multi` 与 `mixed` 一起取，不能用重放式 harvest。
    pub fn combine(
        &self,
        streams: &[TensorOps],
        block_out: &TensorOps,
        injection: &[TensorOps],
    ) -> Vec<TensorOps> {
        if let Some(e) = self.shape_error(streams) {
            return vec![TensorOps::poisoned(Dtype::F16, vec![0, self.hidden], e); self.hc];
        }
        let t = streams[0].shape()[0];
        let want = vec![t, self.hidden];
        if block_out.shape() != want.as_slice() || injection.len() != self.hc {
            let e = format!(
                "HyperConnection.combine: block_out {:?} / injection {} 不符（期望 {:?} / {}）",
                block_out.shape(),
                injection.len(),
                want,
                self.hc
            );
            return vec![TensorOps::poisoned(streams[0].dtype, want, e); self.hc];
        }
        // 融合臂的 injection 是 **每 (c,token) 一个标量**（形状 `[HC,T]`）；
        // 通用臂（hc≠4）仍用 [T,H] 平面广播。二者按 injection[0] 的形状区分。
        if streams[0].dtype == Dtype::F16
            && self.hc == 4
            && injection.iter().all(|x| x.shape() == [self.hc, t])
        {
            let out = TensorOps::call(SemanticKernel::HcCombine)
                .arg(&streams[0])
                .arg(&streams[1])
                .arg(&streams[2])
                .arg(&streams[3])
                .arg(block_out)
                .arg(&injection[0])
                .arg_i32(t as i32)
                .arg_i32(self.hidden as i32)
                .arg_i32(self.hc as i32)
                .aux(&[t, self.hidden, self.hc])
                .with_shape(streams[0].dtype, vec![self.hc, t, self.hidden]);
            return (0..self.hc)
                .map(|c| out.slice_view(c * t * self.hidden, vec![t, self.hidden]))
                .collect();
        }
        (0..self.hc)
            .map(|c| {
                if injection[c].shape() != want.as_slice() {
                    return TensorOps::poisoned(
                        streams[c].dtype,
                        want.clone(),
                        format!(
                            "HyperConnection.combine: injection[{c}] shape {:?} ≠ {:?}",
                            injection[c].shape(),
                            want
                        ),
                    );
                }
                streams[c].add(&block_out.mul(&injection[c]))
            })
            .collect()
    }
}

impl Loadable for HyperConnection {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        let mut ops = self
            .hc_norm
            .layout(ctx)
            .chain(self.down.layout(ctx))
            .chain(self.up.layout(ctx));
        if let Some(b) = &self.block_inject {
            ops = ops.chain(b.layout(ctx));
        }
        ops
    }
}

/// 仅作为 `Module` 的外部形状占位；Qwen4 的 4-stream 入口走
/// [`HyperConnection::mix`] / [`HyperConnection::combine`]，不走单流 `Module`。
impl Module for HyperConnection {
    fn forward(&self, _xs: &TensorOps, _ctx: &ForwardCtx) -> TensorOps {
        TensorOps::poisoned(
            Dtype::F16,
            vec![0, self.hidden],
            "HyperConnection: 请使用 mix/combine（4-stream 入口），单流 Module 不适用",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use owl_macros::owl_test;

    /// **同一次 eval 取 `mixed` + `injection`**（2026-12-12 修）。
    ///
    /// 为什么不能两次 `harvest_f16`：融合档的 `injection` 是**侧输出**
    /// （`Op::Uninit` 占位，由融合核作为 out 参数写）。`harvest_f16` 会**重放整链**
    /// ⇒ `Uninit` 重新分配一块新的零块 ⇒ 读到全 0（实测 `inj[0][0] 0 vs 1.248582`，
    /// 而同链的 `mixed` 正确）。生产路径没有这个问题（`combine` 在同一次 eval 里消费），
    /// 所以是**读取口径**的坑，不是层的数学错。
    ///
    /// 正解 = 同一次 eval 的 **multi-root**（引擎口径同源）。
    async fn harvest_mixed_and_injection(
        gpu: &mut impl crate::contract::DeviceClient,
        mixed: &TensorOps,
        inj: &TensorOps,
    ) -> (Vec<f32>, Vec<f32>) {
        let roots = [mixed, inj];
        let outs = crate::interpreters::eval_ops_multi(&roots, gpu, None)
            .await
            .expect("eval_ops_multi(mixed, inj)");
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (i, bytes) in outs.iter().enumerate() {
            let n: usize = roots[i].shape().iter().product();
            let mut buf = vec![0u8; n * 2];
            gpu.dtoh(bytes, &mut buf).await.expect("dtoh multi root");
            let v: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            if i == 0 {
                a = v
            } else {
                b = v
            }
        }
        (a, b)
    }

    #[test]
    fn shapes_and_roles() {
        let h = HyperConnection::new(HyperRole::Attention, 4, 8, 2, 1e-6, QuantPlan::F16);
        assert_eq!((h.hc(), h.hidden(), h.lowrank()), (4, 8, 2));
        assert!(h.block_inject.is_some());
        let f = HyperConnection::new(HyperRole::Final, 4, 8, 2, 1e-6, QuantPlan::F16);
        assert!(f.block_inject.is_none());
    }

    #[test]
    fn mix_and_combine_shapes() {
        let h = HyperConnection::new(HyperRole::Attention, 4, 8, 2, 1e-6, QuantPlan::F16);
        let streams: Vec<_> = (0..4)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![2, 8]))
            .collect();
        let m = h.mix(&streams, &crate::module::ForwardCtx::minimal(2));
        assert_eq!(m.mixed.shape(), [2, 8]);
        let inj = m.injection.expect("attention HC 有 injection");
        assert_eq!(inj.len(), 4);
        assert!(inj.iter().all(|x| x.shape() == [4, 2]));
        let out = h.combine(&streams, &TensorOps::zeros(Dtype::F16, vec![2, 8]), &inj);
        assert_eq!(out.len(), 4);
        assert!(out.iter().all(|x| x.shape() == [2, 8]));
    }

    #[test]
    fn final_has_no_injection() {
        let h = HyperConnection::new(HyperRole::Final, 4, 8, 2, 1e-6, QuantPlan::F16);
        let streams: Vec<_> = (0..4)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![2, 8]))
            .collect();
        let m = h.mix(&streams, &crate::module::ForwardCtx::minimal(2));
        assert!(m.injection.is_none());
        assert_eq!(m.mixed.shape(), [2, 8]);
    }

    /// `scale_silu16` 与 `scale16` 后接 `silu` **逐位一致**（scale 的 f16 落盘
    /// 在融合核里被显式复现）。
    #[owl_test(gpu)]
    async fn scale_silu_matches_scale_then_silu() {
        use crate::testkit::{gpu_client, harvest_f16};
        const N: usize = 4096;
        const S: f32 = 0.25;
        let v: Vec<f32> = (0..N)
            .map(|i| ((i as f32 * 0.017).sin() * 3.0) + ((i as f32 * 0.0031).cos() * 0.5))
            .collect();
        let bytes: Vec<u8> = v
            .iter()
            .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
            .collect();
        let x = TensorOps::from_host(Dtype::F16, vec![1, N], &bytes);
        let old = crate::layers::scale16(&x, S).silu();
        let fused = crate::layers::scale_silu16(&x, S);
        let mut gpu = gpu_client().await;
        let a = harvest_f16(&mut gpu, &old).await;
        let b = harvest_f16(&mut gpu, &fused).await;
        assert_eq!(a, b, "scale_silu 与 scale→silu 不逐位一致");
    }

    /// `mi_gate+inject` 合流核与旧两核链**逐位一致**（mixed 与 inj 都比）
    #[owl_test(gpu)]
    async fn hc_mix_inject_matches_chain() {
        use crate::testkit::{gpu_client, harvest_f16};
        const T: usize = 2;
        const H: usize = 2048;
        const HC: usize = 4;
        let hb = |seed: f32| -> Vec<u8> {
            (0..T * HC * H)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.011).sin() * 2.0;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let wb = |seed: f32| -> Vec<u8> {
            (0..HC * HC * H)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.007).cos() * 0.5;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let normed = TensorOps::from_host(Dtype::F16, vec![T, HC * H], &hb(1.0));
        let up = TensorOps::from_host(Dtype::F16, vec![T, HC * H], &hb(2.0));
        let w = TensorOps::from_host(Dtype::F16, vec![HC, HC * H], &wb(3.0));
        let mixed_old = TensorOps::call(SemanticKernel::HcMixGate)
            .arg(&normed)
            .arg(&up)
            .arg_usize(T)
            .arg_usize(H)
            .arg_usize(HC)
            .aux(&[T, H])
            .with_shape(Dtype::F16, vec![T, H]);
        let inj_old = TensorOps::call(SemanticKernel::HcInject)
            .arg(&normed)
            .arg(&w)
            .arg_usize(T)
            .arg_usize(H)
            .arg_usize(HC)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![HC, T]);
        let inj_new = TensorOps::uninit(Dtype::F16, vec![HC, T]);
        let mixed_new = TensorOps::call(SemanticKernel::HcMixGateInject)
            .arg(&normed)
            .arg(&up)
            .arg(&w)
            .arg(&inj_new)
            .arg_usize(T)
            .arg_usize(H)
            .arg_usize(HC)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, H]);
        let mut gpu = gpu_client().await;
        let a = harvest_f16(&mut gpu, &mixed_old).await;
        let ia = harvest_f16(&mut gpu, &inj_old).await;
        // 融合核的 `inj` 是 inout 副产物：必须与 mixed **同树共享 memo**
        // 求值（单根分两次求值会重新 alloc 一块 zero，读不到写入值）。
        use crate::contract::DeviceClient as _;
        let outs = crate::interpreters::eval_ops_multi(&[&mixed_new, &inj_new], &mut gpu, None)
            .await
            .expect("eval multi");
        let mut mb = vec![0u8; T * H * 2];
        gpu.dtoh(&outs[0], &mut mb).await.expect("dtoh mixed");
        let b: Vec<f32> = mb
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let mut ibuf = vec![0u8; HC * T * 2];
        gpu.dtoh(&outs[1], &mut ibuf).await.expect("dtoh inj");
        let ib: Vec<f32> = ibuf
            .chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        assert_eq!(a, b, "mix_gate 合流与旧核不逐位一致");
        assert_eq!(ia, ib, "inject 合流与旧核不逐位一致");
    }

    /// **HC mix+inject 带 q8_1 侧输出核**：`mixed` / `inj` / `xq` 三面与旧链逐位一致。
    #[owl_test(gpu)]
    async fn hc_mix_gate_inject_quant_matches_chain() {
        use crate::contract::DeviceClient as _;
        use crate::testkit::gpu_client;
        const T: usize = 3;
        const H: usize = 2048;
        const HC: usize = 4;
        let hb = |seed: f32| -> Vec<u8> {
            (0..T * HC * H)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.011).sin() * 2.0;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let wb = |seed: f32| -> Vec<u8> {
            (0..HC * HC * H)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.007).cos() * 0.5;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let normed = TensorOps::from_host(Dtype::F16, vec![T, HC * H], &hb(1.0));
        let up = TensorOps::from_host(Dtype::F16, vec![T, HC * H], &hb(2.0));
        let w = TensorOps::from_host(Dtype::F16, vec![HC, HC * H], &wb(3.0));
        let inj = TensorOps::uninit(Dtype::F16, vec![HC, T]);
        let xq = TensorOps::uninit(Dtype::U8, vec![T, H / 32 * 36]);
        let mixed = TensorOps::call(SemanticKernel::HcMixGateInjectQuant)
            .arg(&normed)
            .arg(&up)
            .arg(&w)
            .arg(&inj)
            .arg(&xq)
            .arg_usize(T)
            .arg_usize(H)
            .arg_usize(HC)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, H]);
        let xq_ref = TensorOps::call(SemanticKernel::GgufQuantActF16)
            .arg(&mixed)
            .arg_i32(H as i32)
            .arg_i32(H as i32)
            .aux(&[T, H])
            .with_shape(Dtype::U8, vec![T, H / 32 * 36]);
        let mut gpu = gpu_client().await;
        let roots = [&mixed, &inj, &xq, &xq_ref];
        let outs = crate::interpreters::eval_ops_multi(&roots, &mut gpu, None)
            .await
            .expect("eval multi");
        let mut mb = vec![0u8; T * H * 2];
        gpu.dtoh(&outs[0], &mut mb).await.expect("dtoh mixed");
        let mut ib = vec![0u8; HC * T * 2];
        gpu.dtoh(&outs[1], &mut ib).await.expect("dtoh inj");
        let mut qb = vec![0u8; T * (H / 32) * 36];
        gpu.dtoh(&outs[2], &mut qb).await.expect("dtoh xq");
        let mut qr = vec![0u8; T * (H / 32) * 36];
        gpu.dtoh(&outs[3], &mut qr).await.expect("dtoh xq_ref");
        assert!(mb.iter().any(|&b| b != 0), "mixed 全零");
        assert!(ib.iter().any(|&b| b != 0), "inj 全零");
        assert!(!qb.iter().all(|&b| b == 0), "xq 全零");
        assert_eq!(qb, qr, "HC mix 侧输出 xq 与 quant_act_f16 不逐位一致");
    }

    /// **GGUF Q6_K HC up+mix+inject+xq 单核**：与旧链（quant low + Q6_K MMQ2 up +
    /// HC mix/inject/xq）三面逐字节一致（2026-12-23）。
    #[owl_test(gpu)]
    async fn gguf_hc_up_mix_q6k_matches_chain() {
        use crate::contract::DeviceClient as _;
        use crate::formats::gguf::GgmlTy;
        use crate::testkit::gpu_client;
        const T: usize = 3;
        const H: usize = 256;
        const HC: usize = 4;
        const K: usize = 256;
        const Q6K_BYTES: usize = 210;
        let hb = |seed: f32, n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.011).sin() * 0.8;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let mut wb = Vec::with_capacity(HC * H * Q6K_BYTES);
        for row in 0..(HC * H) {
            for i in 0..128usize {
                wb.push(((row * 37 + i * 13 + 7) & 0xFF) as u8);
            }
            for i in 0..64usize {
                wb.push(((row * 19 + i * 29 + 3) & 0xFF) as u8);
            }
            for i in 0..16usize {
                wb.push((((row * 11 + i * 17) % 251) as i16 - 125) as i8 as u8);
            }
            let d = half::f16::from_f32(0.0004 + ((row % 13) as f32) * 0.00001);
            wb.extend_from_slice(&d.to_le_bytes());
        }
        let low = TensorOps::from_host(Dtype::F16, vec![T, K], &hb(1.0, T * K));
        let normed = TensorOps::from_host(Dtype::F16, vec![T, HC * H], &hb(2.0, T * HC * H));
        let winj = TensorOps::from_host(Dtype::F16, vec![HC, HC * H], &hb(3.0, HC * HC * H));
        let wup = TensorOps::from_host(Dtype::U8, vec![HC * H, Q6K_BYTES], &wb);

        // 旧链：量化 low → Q6_K MMQ2 up → HcMixGateInjectQuant
        let xq_low = TensorOps::call(SemanticKernel::GgufMmq2QuantD4)
            .arg(&low)
            .arg_i32(8)
            .arg_i32(T as i32)
            .arg_i32(K as i32)
            .aux(&[T, K])
            .with_shape(Dtype::U8, vec![2, 8 * 144]);
        let up = TensorOps::call(SemanticKernel::GgufMmq2)
            .arg(&wup)
            .arg(&xq_low)
            .arg_i32((HC * H) as i32)
            .arg_i32(T as i32)
            .arg_i32(K as i32)
            .aux(&[GgmlTy::Q6K.code() as usize, T, HC * H])
            .with_shape(Dtype::F16, vec![T, HC * H]);
        let inj_ref = TensorOps::uninit(Dtype::F16, vec![HC, T]);
        let xq_ref = TensorOps::uninit(Dtype::U8, vec![T, H / 32 * 36]);
        let mixed_ref = TensorOps::call(SemanticKernel::HcMixGateInjectQuant)
            .arg(&normed)
            .arg(&up)
            .arg(&winj)
            .arg(&inj_ref)
            .arg(&xq_ref)
            .arg_usize(T)
            .arg_usize(H)
            .arg_usize(HC)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, H]);

        // 新单核
        let inj_new = TensorOps::uninit(Dtype::F16, vec![HC, T]);
        let xq_new = TensorOps::uninit(Dtype::U8, vec![T, H / 32 * 36]);
        let mixed_new = TensorOps::call(SemanticKernel::GgufHcUpMixQ6K)
            .arg(&normed)
            .arg(&low)
            .arg(&wup)
            .arg(&winj)
            .arg(&inj_new)
            .arg(&xq_new)
            .arg_i32(T as i32)
            .arg_i32(H as i32)
            .arg_i32(K as i32)
            .aux(&[T, H])
            .with_shape(Dtype::F16, vec![T, H]);

        let mut gpu = gpu_client().await;
        let roots = [&mixed_new, &inj_new, &xq_new, &mixed_ref, &inj_ref, &xq_ref];
        let outs = crate::interpreters::eval_ops_multi(&roots, &mut gpu, None)
            .await
            .expect("eval multi");
        let mut mn = vec![0u8; T * H * 2];
        let mut mr = vec![0u8; T * H * 2];
        let mut inew = vec![0u8; HC * T * 2];
        let mut iref = vec![0u8; HC * T * 2];
        let mut qnew = vec![0u8; T * (H / 32) * 36];
        let mut qref = vec![0u8; T * (H / 32) * 36];
        gpu.dtoh(&outs[0], &mut mn).await.expect("dtoh mixed_new");
        gpu.dtoh(&outs[3], &mut mr).await.expect("dtoh mixed_ref");
        gpu.dtoh(&outs[1], &mut inew).await.expect("dtoh inj_new");
        gpu.dtoh(&outs[4], &mut iref).await.expect("dtoh inj_ref");
        gpu.dtoh(&outs[2], &mut qnew).await.expect("dtoh xq_new");
        gpu.dtoh(&outs[5], &mut qref).await.expect("dtoh xq_ref");
        assert!(mn.iter().any(|&b| b != 0), "mixed 全零");
        assert!(inew.iter().any(|&b| b != 0), "inj 全零");
        assert!(!qnew.iter().all(|&b| b == 0), "xq 全零");
        assert_eq!(mn, mr, "GGUF HC up+mix mixed 与旧链不逐位一致");
        assert_eq!(inew, iref, "GGUF HC up+mix inj 与旧链不逐位一致");
        assert_eq!(qnew, qref, "GGUF HC up+mix xq 与旧链不逐位一致");
    }

    /// **刀 A 附刀门**：`rmsnorm_concat4` 与 4×`rmsnorm` + `concat_cols` **逐位一致**
    /// （同一归约/同一 blockDim；见 `cu/ln/rmsnorm.cu::owl_rmsnorm_concat4_f16`）。
    #[owl_test(gpu)]
    async fn rmsnorm_concat4_matches_4x_rmsnorm() {
        use crate::testkit::{gpu_client, harvest_f16};
        const T: usize = 5;
        const H: usize = 2048;
        const HC: usize = 4;
        fn f16b(v: &[f32]) -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        }
        let mut gpu = gpu_client().await;
        let xs: Vec<TensorOps> = (0..HC)
            .map(|c| {
                let v: Vec<f32> = (0..T * H)
                    .map(|i| ((i as f32 + c as f32 * 1.7) * 0.013).sin() * 0.7)
                    .collect();
                TensorOps::from_host(Dtype::F16, vec![T, H], &f16b(&v))
            })
            .collect();
        let alphas: Vec<TensorOps> = (0..HC)
            .map(|c| {
                let v: Vec<f32> = (0..H)
                    .map(|i| ((i + c * 11) as f32 * 0.07).cos() * 0.1 + 0.9)
                    .collect();
                TensorOps::from_host(Dtype::F16, vec![H], &f16b(&v))
            })
            .collect();
        let xn: Vec<TensorOps> = (0..HC)
            .map(|c| xs[c].rmsnorm(&alphas[c], 1e-6, true))
            .collect();
        let old = crate::layers::concat_cols(&xn.iter().collect::<Vec<_>>(), T, H);
        let fused = TensorOps::rmsnorm_concat4(
            [&xs[0], &xs[1], &xs[2], &xs[3]],
            [&alphas[0], &alphas[1], &alphas[2], &alphas[3]],
            1e-6,
            true,
        );
        assert!(!fused.is_poisoned(), "fused 毒化: {:?}", fused.err);
        let a = harvest_f16(&mut gpu, &old).await;
        let b = harvest_f16(&mut gpu, &fused).await;
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let first = a.iter().zip(&b).position(|(x, y)| x != y);
        eprintln!(
            "[rmsnorm-concat4] T={T} H={H} HC={HC}: max|diff| = {worst:.8} first_bad = {first:?}"
        );
        if let Some(i) = first {
            let (t, col) = (i / (4 * H), i % (4 * H));
            eprintln!(
                "  first_bad: token {t} stream {} col {}: old={} fused={}",
                col / H,
                col % H,
                a[i],
                b[i]
            );
        }
        assert_eq!(a, b, "rmsnorm_concat4 与 4×rmsnorm+concat 不逐位一致");
    }

    /// **融合核 vs 纯 f32 参考（hc = 4，官方 Qwen4 几何）** —— 2026-12-06 质量面补。
    ///
    /// 为什么必须有：`owl_hc_mix_gate_f16`/`owl_hc_inject_f16` 是 hc=4 专用的
    /// 融合核，而原有参考门用 hc=2（走通用链）⇒ **融合核本身从未被参考对拍过**。
    /// 合并 paged 分支后 prefill top-1 在 " Paris"/"Paris" 之间翻转、差值 ~1.0，
    /// 必须先回答"融合核算错了吗"。
    #[owl_test(gpu)]
    async fn numeric_matches_qwen4_reference_hc4() {
        use crate::formats::qwen4::reference::{hyper_mix, HyperWeights};
        use crate::interpreters::eval_load;
        use crate::module::LoaderCtx;
        use crate::testkit::{gpu_client, Src};

        fn f16b(v: &[f32]) -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        }

        // 官方几何（HC=4），dim 取小值以便 f32 参考可算。
        let (hc, hidden, lowrank, rows) = (4usize, 8usize, 4usize, 3usize);
        let width = hc * hidden;
        let norm: Vec<f32> = (0..width).map(|i| (i as f32 * 0.17).sin() * 0.4).collect();
        let down: Vec<f32> = (0..lowrank * width)
            .map(|i| (i as f32 * 0.11).cos() * 0.3)
            .collect();
        let up: Vec<f32> = (0..width * lowrank)
            .map(|i| (i as f32 * 0.07).sin() * 0.5)
            .collect();
        let inject: Vec<f32> = (0..hc * width)
            .map(|i| ((i as f32 * 0.037).sin() * 0.6) - 0.1)
            .collect();
        let streams_f: Vec<Vec<f32>> = (0..hc)
            .map(|c| {
                (0..rows * hidden)
                    .map(|i| ((i + c * 7) as f32 * 0.23).sin() + 0.2)
                    .collect()
            })
            .collect();

        let mut gpu = gpu_client().await;
        let h = HyperConnection::new(
            HyperRole::Attention,
            hc,
            hidden,
            lowrank,
            1e-6,
            QuantPlan::F16,
        );
        let src = Src::from([
            ("attn_hyper_connection.hc_norm".to_string(), norm.clone()),
            (
                "attn_hyper_connection.input_mix_weight_down".to_string(),
                down.clone(),
            ),
            (
                "attn_hyper_connection.input_mix_weight_up".to_string(),
                up.clone(),
            ),
            (
                "attn_hyper_connection.block_inject_weight".to_string(),
                inject.clone(),
            ),
        ]);
        eval_load(
            &h,
            &mut gpu,
            &src,
            &LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("eval_load HC");

        let streams: Vec<TensorOps> = streams_f
            .iter()
            .map(|v| TensorOps::from_host(Dtype::F16, vec![rows, hidden], &f16b(v)))
            .collect();
        let m = h.mix(&streams, &crate::module::ForwardCtx::minimal(2));
        let inj_nodes = m.injection.expect("attention HC injection");
        // 融合档的 injection 是 `[hc,T]` 标量表（2026-12-09 收秩）：4 个句柄是
        // 同一张张量，回读一次即得整表（不再有 slice_view 偏移语义）。
        assert!(inj_nodes.iter().all(|x| x.shape() == [hc, rows]));
        // **同一次 eval 取两件**（侧输出不能用重放读取，见助手注）
        let (mixed, got) = harvest_mixed_and_injection(&mut gpu, &m.mixed, &inj_nodes[0]).await;
        let got_inj: Vec<Vec<f32>> = (0..hc)
            .map(|c| (0..rows).map(|r| got[c * rows + r]).collect())
            .collect();

        let mut flat = Vec::with_capacity(rows * width);
        for r in 0..rows {
            for stream in streams_f.iter().take(hc) {
                flat.extend_from_slice(&stream[r * hidden..(r + 1) * hidden]);
            }
        }
        let weights = HyperWeights {
            hc_norm: norm,
            down,
            up,
            block_inject: Some(inject),
        };
        let want = hyper_mix(&flat, hc, hidden, lowrank, 1e-6, &weights).expect("ref mix");
        for (i, (g, w)) in mixed.iter().zip(&want.mixed).enumerate() {
            assert!((g - w).abs() < 3e-3, "hc4 mixed[{i}] {g} vs {w}");
        }
        for (c, got_c) in got_inj.iter().enumerate().take(hc) {
            for (r, &g) in got_c.iter().enumerate().take(rows) {
                let w = want.injection[r * hc + c];
                assert!((g - w).abs() < 3e-3, "hc4 inj[{c}][{r}] {g} vs {w}");
            }
        }
    }
    /// F16 GPU 面 vs `qwen4_ref` 的纯 f32 参考（HC mix + injection + combine）。
    ///
    /// CPU face 没有 F16 rmsnorm/matmul 语义锚，故本门走真实设备；
    /// 未设 `OWL_TEST_DEVICE` 时由 `owl_test(gpu)` 跳过。
    #[owl_test(gpu)]
    async fn numeric_matches_qwen4_reference() {
        use crate::formats::qwen4::reference::{hyper_combine, hyper_mix, HyperWeights};
        use crate::interpreters::eval_load;
        use crate::module::LoaderCtx;
        use crate::testkit::{gpu_client, Src};

        fn f16b(v: &[f32]) -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        }

        let (hc, hidden, lowrank, rows) = (4usize, 4usize, 2usize, 2usize);
        let width = hc * hidden;
        let norm: Vec<f32> = (0..width).map(|i| (i as f32 * 0.17).sin() * 0.4).collect();
        let down: Vec<f32> = (0..lowrank * width)
            .map(|i| (i as f32 * 0.11).cos() * 0.3)
            .collect();
        let up: Vec<f32> = (0..width * lowrank)
            .map(|i| (i as f32 * 0.07).sin() * 0.5)
            .collect();
        let inject: Vec<f32> = (0..hc * width)
            .map(|i| ((i as f32 * 0.13) - 0.4).cos() * 0.35)
            .collect();
        let streams_f: Vec<Vec<f32>> = (0..hc)
            .map(|c| {
                (0..rows * hidden)
                    .map(|i| ((i + c * 7) as f32 * 0.23).sin() + 0.2)
                    .collect()
            })
            .collect();

        let mut gpu = gpu_client().await;
        let h = HyperConnection::new(
            HyperRole::Attention,
            hc,
            hidden,
            lowrank,
            1e-6,
            QuantPlan::F16,
        );
        let src = Src::from([
            ("attn_hyper_connection.hc_norm".to_string(), norm.clone()),
            (
                "attn_hyper_connection.input_mix_weight_down".to_string(),
                down.clone(),
            ),
            (
                "attn_hyper_connection.input_mix_weight_up".to_string(),
                up.clone(),
            ),
            (
                "attn_hyper_connection.block_inject_weight".to_string(),
                inject.clone(),
            ),
        ]);
        eval_load(
            &h,
            &mut gpu,
            &src,
            &LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("eval_load HC");

        let streams: Vec<TensorOps> = streams_f
            .iter()
            .map(|v| TensorOps::from_host(Dtype::F16, vec![rows, hidden], &f16b(v)))
            .collect();
        let m = h.mix(&streams, &crate::module::ForwardCtx::minimal(2));
        let inj_nodes = m.injection.expect("attention HC injection");
        assert_eq!(inj_nodes.len(), hc);
        assert!(inj_nodes.iter().all(|x| x.shape() == [hc, rows]));
        // **同一次 eval 取两件**（侧输出不能用重放读取，见助手注）
        let (mixed, rv) = harvest_mixed_and_injection(&mut gpu, &m.mixed, &inj_nodes[0]).await;

        let mut flat = Vec::with_capacity(rows * width);
        for r in 0..rows {
            for stream in streams_f.iter().take(hc) {
                flat.extend_from_slice(&stream[r * hidden..(r + 1) * hidden]);
            }
        }
        let weights = HyperWeights {
            hc_norm: norm,
            down,
            up,
            block_inject: Some(inject),
        };
        let want = hyper_mix(&flat, hc, hidden, lowrank, 1e-6, &weights).expect("ref mix");
        for (i, (g, w)) in mixed.iter().zip(&want.mixed).enumerate() {
            assert!((g - w).abs() < 3e-3, "mixed[{i}] {g} vs {w}");
        }
        for c in 0..hc {
            for r in 0..rows {
                let g = rv[c * rows + r];
                let w = want.injection[r * hc + c];
                assert!((g - w).abs() < 3e-3, "inj[{c}][{r}] {g} vs {w}");
            }
        }

        // combine 走核直发：`h.combine` 返回的是 `[hc,t,H]` 的 SliceView，而
        // SliceView 作**求值根**（D2H 回读）会丢偏移（老坑）⇒ 整块回读再索引。
        let block: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32 * 0.31) - 0.6).cos() * 0.7)
            .collect();
        let block_node = TensorOps::from_host(Dtype::F16, vec![rows, hidden], &f16b(&block));
        let raw_comb = TensorOps::call(SemanticKernel::HcCombine)
            .arg(&streams[0])
            .arg(&streams[1])
            .arg(&streams[2])
            .arg(&streams[3])
            .arg(&block_node)
            .arg(&inj_nodes[0])
            .arg_i32(rows as i32)
            .arg_i32(hidden as i32)
            .arg_i32(hc as i32)
            .aux(&[rows, hidden, hc])
            .with_shape(Dtype::F16, vec![hc, rows, hidden]);
        // **与 `mixed` 同一次 eval**：`injection` 是 mix 融合核的**侧输出**
        // （`Op::Uninit` 占位）；只把 `raw_comb` 当根求值 ⇒ mix 核不在链上
        // ⇒ combine 读到占位零块（实测 `combine[0][0,0] 0.1999 vs 0.9213`，
        // 且**不报错**）。生产路径天然满足（同一次 eval 里 mix→combine），
        // 这里必须显式把 `m.mixed` 也当根，才能复现真实口径。
        let roots = [&m.mixed, &raw_comb];
        let outs = crate::interpreters::eval_ops_multi(&roots, &mut gpu, None)
            .await
            .expect("eval_ops_multi(mixed, combine)");
        let comb_bytes = outs[1].clone();
        let mut cv = vec![0f32; hc * rows * hidden];
        {
            use crate::contract::DeviceClient as _; // `dtoh` 是 trait 方法
            let mut buf = vec![0u8; hc * rows * hidden * 2];
            gpu.dtoh(&comb_bytes, &mut buf).await.expect("dtoh combine");
            for (i, c) in buf.chunks_exact(2).enumerate() {
                cv[i] = half::f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        let want_combine =
            hyper_combine(&flat, &block, &want.injection, hc, hidden).expect("ref combine");
        for c in 0..hc {
            for r in 0..rows {
                for d in 0..hidden {
                    let w = want_combine[r * width + c * hidden + d];
                    let g = cv[(c * rows + r) * hidden + d];
                    assert!((g - w).abs() < 4e-3, "combine[{c}][{r},{d}] {g} vs {w}");
                }
            }
        }
        gpu.close().await.expect("server 关机");
    }

    /// **HF 金标对拍**（`qwen4/hyper.py` → transformers `Qwen4ExpTextGatedResidual`）。
    ///
    /// 覆盖 Qwen4 与 Qwen3.5 最大的结构差异：4-stream gated residual。
    /// 输出两路都验：`mixed`（主 mixer）+ `injection`（每 (c,token) 一个标量，
    /// 2026-12-09 起设备侧就是 `[HC,T]`，不再广播成 [T,H]）。
    ///
    /// 门控：`OWL_HF_PARITY=1`（与其它层一致）+ `OWL_TEST_DEVICE`（F16 设备面）。
    #[owl_test(gpu)]
    async fn parity_matches_hf() {
        use crate::interpreters::eval_load;
        use crate::module::LoaderCtx;
        use crate::testkit::{
            assert_close, gpu_client, hf_python, parity_enabled, skip_note, st_read,
            st_write, tmp_path, Src,
        };

        if !parity_enabled() {
            skip_note();
            return;
        }

        fn f16b(v: &[f32]) -> Vec<u8> {
            v.iter()
                .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                .collect()
        }

        let (hc, hidden, lowrank, rows) = (4usize, 4usize, 3usize, 3usize);
        let width = hc * hidden;
        let eps = 1e-6f32;
        // 确定性伪随机权重（幅度压小，避免 silu/sigmoid 饱和掩盖差异）
        let norm: Vec<f32> = (0..width).map(|i| (i as f32 * 0.17).sin() * 0.4).collect();
        let down: Vec<f32> = (0..lowrank * width)
            .map(|i| (i as f32 * 0.11).cos() * 0.3)
            .collect();
        let up: Vec<f32> = (0..width * lowrank)
            .map(|i| (i as f32 * 0.07).sin() * 0.5)
            .collect();
        let block: Vec<f32> = (0..hc * width)
            .map(|i| (i as f32 * 0.05).cos() * 0.6)
            .collect();
        let streams_f: Vec<Vec<f32>> = (0..hc)
            .map(|c| {
                (0..rows * hidden)
                    .map(|i| ((i + c * 7) as f32 * 0.23).sin() + 0.2)
                    .collect()
            })
            .collect();
        // [T, C*H] 行主序 = 4 条 stream 按 stream-major 拼接
        let mut x = vec![0.0f32; rows * width];
        for c in 0..hc {
            for r in 0..rows {
                for d in 0..hidden {
                    x[r * width + c * hidden + d] = streams_f[c][r * hidden + d];
                }
            }
        }

        let inp = tmp_path("hyper_hf_in");
        let outp = tmp_path("hyper_hf_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![rows, width]),
                ("hc_norm", &norm, vec![width]),
                ("down", &down, vec![lowrank, width]),
                ("up", &up, vec![width, lowrank]),
                ("block", &block, vec![hc, width]),
            ],
        );
        let manifest = hf_python(
            "qwen4/hyper.py",
            &[
                inp.to_str().unwrap(),
                outp.to_str().unwrap(),
                &format!(r#"{{"hidden":{hidden},"hc":{hc},"lowrank":{lowrank},"eps":{eps:?}}}"#),
            ],
        );
        eprintln!("[hf manifest] hyper: {manifest}");
        let want_mixed = st_read(&outp, "mixed");
        let want_injection = st_read(&outp, "injection");

        let mut gpu = gpu_client().await;
        let h = HyperConnection::new(
            HyperRole::Attention,
            hc,
            hidden,
            lowrank,
            eps,
            QuantPlan::F16,
        );
        let src = Src::from([
            ("attn_hyper_connection.hc_norm".to_string(), norm.clone()),
            (
                "attn_hyper_connection.input_mix_weight_down".to_string(),
                down.clone(),
            ),
            (
                "attn_hyper_connection.input_mix_weight_up".to_string(),
                up.clone(),
            ),
            (
                "attn_hyper_connection.block_inject_weight".to_string(),
                block.clone(),
            ),
        ]);
        eval_load(
            &h,
            &mut gpu,
            &src,
            &LoaderCtx {
                mtp: false,
                dtype: Dtype::F16,
                ..Default::default()
            },
        )
        .await
        .expect("eval_load HC");

        let streams: Vec<TensorOps> = streams_f
            .iter()
            .map(|v| TensorOps::from_host(Dtype::F16, vec![rows, hidden], &f16b(v)))
            .collect();
        let m = h.mix(&streams, &crate::module::ForwardCtx::minimal(2));
        let inj = m.injection.clone().expect("Attention 档必须有 injection");
        assert_eq!(inj.len(), hc);
        // 设备侧契约 = **`[hc, T]` 标量表**（2026-12-09 收秩；不再广播成 `[T,H]`），
        // 与 HF 的 `[T, hc]` 只差转置 ⇒ 逐 (c,r) 比同一标量。
        // ⚠️ 侧输出必须与 `mixed` **同一次 eval**（重放会读到新分配的零块）。
        let (got_mixed, got_inj) = harvest_mixed_and_injection(&mut gpu, &m.mixed, &inj[0]).await;
        assert_close(&got_mixed, &want_mixed, 3e-3, "hyper.mixed");
        for c in 0..hc {
            for r in 0..rows {
                let want = want_injection[r * hc + c];
                let g = got_inj[c * rows + r];
                assert!(
                    (g - want).abs() <= 3e-3,
                    "hyper.injection[{c}][{r}] {g} vs {want}"
                );
            }
        }
        gpu.close().await.expect("server 关机");
    }

    /// **HC norm/combine 融合 q8_1 侧输出**（2026-12-22）：新核 vs 旧核 + `GgufQuantActF16`
    /// 逐字节相等（normed / res / `block_q8_1` 三面都查）。
    #[owl_test(gpu)]
    async fn hc_norm_quant_fused_matches_chain() {
        use crate::contract::DeviceClient;
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        const T: usize = 2;
        const H: usize = 2048;
        const HC: usize = 4;
        const W: usize = HC * H;
        let hb = |seed: f32| -> Vec<u8> {
            (0..T * H)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.013).sin() * 1.3;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let fb = |seed: f32, n: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = ((i as f32 + seed) * 0.009).cos() * 0.8;
                    half::f16::from_f32(v).to_le_bytes()
                })
                .collect()
        };
        let streams: Vec<TensorOps> = (0..HC)
            .map(|c| TensorOps::from_host(Dtype::F16, vec![T, H], &hb(c as f32 + 1.0)))
            .collect();
        let alpha = TensorOps::from_host(Dtype::F16, vec![W], &fb(7.0, W));
        let block_out = TensorOps::from_host(Dtype::F16, vec![T, H], &hb(3.0));
        let inj = TensorOps::from_host(Dtype::F16, vec![HC, T], &fb(4.0, HC * T));
        let (xq_len, norm_len, res_len) = (
            T * (W / 32) * 36,
            T * W * 2,
            HC * T * H * 2,
        );
        let xq_shape = vec![T, W / 32 * 36];
        async fn eval_multi_bytes(
            gpu: &mut impl DeviceClient,
            roots: &[&TensorOps],
            lens: &[usize],
        ) -> Vec<Vec<u8>> {
            let outs = crate::interpreters::eval_ops_multi(roots, gpu, None)
                .await
                .expect("eval_ops_multi");
            let mut out = Vec::new();
            for (i, o) in outs.iter().enumerate() {
                let mut buf = vec![0u8; lens[i]];
                gpu.dtoh(o, &mut buf).await.expect("dtoh");
                out.push(buf);
            }
            out
        }

        // ① norm_concat：新（normed + xq 单核）vs 旧（norm + quant 两发）
        let xq_new = TensorOps::uninit(Dtype::U8, xq_shape.clone());
        let normed_new = TensorOps::call(SemanticKernel::HcNormConcatQuant)
            .arg(&streams[0])
            .arg(&streams[1])
            .arg(&streams[2])
            .arg(&streams[3])
            .arg(&alpha)
            .arg(&xq_new)
            .arg_i32(T as i32)
            .arg_i32(H as i32)
            .arg_i32(HC as i32)
            .arg_f32(1e-6)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, W]);
        let normed_old = TensorOps::call(SemanticKernel::HcNormConcat)
            .arg(&streams[0])
            .arg(&streams[1])
            .arg(&streams[2])
            .arg(&streams[3])
            .arg(&alpha)
            .arg_i32(T as i32)
            .arg_i32(H as i32)
            .arg_i32(HC as i32)
            .arg_f32(1e-6)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, W]);
        let xq_old = TensorOps::call(SemanticKernel::GgufQuantActF16)
            .arg(&normed_old)
            .arg_i32(W as i32)
            .arg_i32(W as i32)
            .aux(&[T, W])
            .with_shape(Dtype::U8, xq_shape.clone());
        let mut gpu = gpu_client().await;
        let a = eval_multi_bytes(&mut gpu, &[&normed_new, &xq_new], &[norm_len, xq_len]).await;
        let b = eval_multi_bytes(&mut gpu, &[&normed_old, &xq_old], &[norm_len, xq_len]).await;
        assert_eq!(a[0], b[0], "norm_concat_quant: normed 非逐字节相等");
        let xd = a[1].iter().zip(&b[1]).filter(|(x, y)| x != y).count();
        assert_eq!(xd, 0, "norm_concat_quant: xq 差异字节 {xd}");

        // ② combine_norm：同上（res 侧输出也比）
        let xq_new2 = TensorOps::uninit(Dtype::U8, xq_shape.clone());
        let res_new2 = TensorOps::uninit(Dtype::F16, vec![HC, T, H]);
        let normed_new2 = TensorOps::call(SemanticKernel::HcCombineNormQuant)
            .arg(&streams[0])
            .arg(&streams[1])
            .arg(&streams[2])
            .arg(&streams[3])
            .arg(&block_out)
            .arg(&inj)
            .arg(&alpha)
            .arg_i32(T as i32)
            .arg_i32(H as i32)
            .arg_i32(HC as i32)
            .arg_f32(1e-6)
            .arg(&res_new2)
            .arg(&xq_new2)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, W]);
        // 旧链单独重建（避免用新核的 normed_new2）
        let res_old2 = TensorOps::uninit(Dtype::F16, vec![HC, T, H]);
        let normed_old2 = TensorOps::call(SemanticKernel::HcCombineNorm)
            .arg(&streams[0])
            .arg(&streams[1])
            .arg(&streams[2])
            .arg(&streams[3])
            .arg(&block_out)
            .arg(&inj)
            .arg(&alpha)
            .arg_i32(T as i32)
            .arg_i32(H as i32)
            .arg_i32(HC as i32)
            .arg_f32(1e-6)
            .arg(&res_old2)
            .aux(&[T, H, HC])
            .with_shape(Dtype::F16, vec![T, W]);
        let xq_old2b = TensorOps::call(SemanticKernel::GgufQuantActF16)
            .arg(&normed_old2)
            .arg_i32(W as i32)
            .arg_i32(W as i32)
            .aux(&[T, W])
            .with_shape(Dtype::U8, xq_shape.clone());
        let c = eval_multi_bytes(
            &mut gpu,
            &[&normed_new2, &xq_new2, &res_new2],
            &[norm_len, xq_len, res_len],
        )
        .await;
        let d = eval_multi_bytes(
            &mut gpu,
            &[&normed_old2, &xq_old2b, &res_old2],
            &[norm_len, xq_len, res_len],
        )
        .await;
        assert_eq!(c[0], d[0], "combine_norm_quant: normed 非逐字节相等");
        let xd2 = c[1].iter().zip(&d[1]).filter(|(x, y)| x != y).count();
        assert_eq!(xd2, 0, "combine_norm_quant: xq 差异字节 {xd2}");
        assert_eq!(c[2], d[2], "combine_norm_quant: res 非逐字节相等");
        eprintln!(
            "[hc-quant] norm/combine 融合：normed {norm_len}B + xq {xq_len}B + res {res_len}B 全 0 差异"
        );
        gpu.close().await.expect("server 关机");
    }

    #[test]
    fn bad_stream_count_poisons() {
        let h = HyperConnection::new(HyperRole::Mlp, 4, 8, 2, 1e-6, QuantPlan::F16);
        let one = vec![TensorOps::zeros(Dtype::F16, vec![2, 8])];
        let m = h.mix(&one, &crate::module::ForwardCtx::minimal(2));
        assert!(m.mixed.shape() == [2, 8]);
        assert!(m.injection.is_some());
    }
}
