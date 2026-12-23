//! Mlp:SwiGLU 前馈(gate/up → silu(gate) × up → down;全语义算子,
//! 双 face(CPU/GPU)可对拍)。
//!
//! 融合优化(silu_and_mul kernel,port 自 dry_kernels.cu)留算子面
//! 立项 —— 语义组合(silu + mul)先行,正确性优先。
//! 容器 + LoaderOps 装载形态(子层描述 chain 聚合)。

use super::linear::Linear;
use crate::module::{ForwardCtx, Module};
use crate::module::{Loadable, LoaderCtx, LoaderOps, PlanSource, QuantPlan};
use crate::TensorOps;

/// 前馈门控激活族（数据事实；Spark-X2.6 = GELU-exact，Qwen = SiLU）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpAct {
    /// silu(gate) × up（Qwen3.5 / 27B 全系）
    Silu,
    /// gelu_erf(gate) × up（Spark-X2.6 的 `hidden_act = "gelu"`）
    GeluErf,
}

pub struct Mlp {
    /// 未合并臂（F16/GGUF/DFlash2 等）
    gate_proj: Option<Linear>,
    up_proj: Option<Linear>,
    /// 合并臂（W4A16/AWQ 目标档）：单 Linear out=2·inter，装载期虚拟行堆叠
    gate_up: Option<Linear>,
    down_proj: Linear,
    /// 本 rank 的 intermediate（TP 分片后；merged 段长声明用）
    inter: usize,
    /// 门控激活（构造期定形；热路径不查配置）
    act: MlpAct,
}

impl Mlp {
    /// 准备容器(hidden = 1024, intermediate = 3584 —— 0.8B 实测配置;
    /// `plan` = 量化计划构造期注入,尺寸门控在 Linear 内定形)
    pub fn new<'a>(hidden: usize, intermediate: usize, plan: impl Into<PlanSource<'a>>) -> Mlp {
        Self::new_with(hidden, intermediate, plan.into(), false, MlpAct::Silu)
    }

    /// 指定激活的构造（Spark-X2.6 的 GELU-exact；其余臂零行为变化）
    pub fn new_act<'a>(
        hidden: usize,
        intermediate: usize,
        plan: impl Into<PlanSource<'a>>,
        act: MlpAct,
    ) -> Mlp {
        Self::new_with(hidden, intermediate, plan.into(), false, act)
    }

    /// **合并 gate+up 的目标档构造**：仅 Uniform W4A16/W4A16Awq 时启用；
    /// 其余计划自动回退拆键（DFlash2/GGUF/F16 路径零行为变化）。
    pub fn new_merged<'a>(
        hidden: usize,
        intermediate: usize,
        plan: impl Into<PlanSource<'a>>,
    ) -> Mlp {
        Self::new_merged_act(hidden, intermediate, plan, MlpAct::Silu)
    }

    /// 合并臂 + 指定激活（Spark 走 F16 拆键臂，此口留给将来量化档）
    pub fn new_merged_act<'a>(
        hidden: usize,
        intermediate: usize,
        plan: impl Into<PlanSource<'a>>,
        act: MlpAct,
    ) -> Mlp {
        let p = plan.into();
        let merge = matches!(
            p.uniform_plan(),
            Some(QuantPlan::W4A16 | QuantPlan::W4A16Awq | QuantPlan::W4A8Awq)
        );
        Self::new_with(hidden, intermediate, p, merge, act)
    }

    fn new_with<'a>(
        hidden: usize,
        intermediate: usize,
        p: PlanSource<'a>,
        merge: bool,
        act: MlpAct,
    ) -> Mlp {
        let down_proj = Linear::new(
            "down_proj",
            hidden,
            intermediate,
            p.of("down_proj", hidden, intermediate),
        );
        if merge {
            Mlp {
                gate_proj: None,
                up_proj: None,
                gate_up: Some(Linear::new(
                    "gate_up_proj",
                    2 * intermediate,
                    hidden,
                    p.of("gate_up_proj", 2 * intermediate, hidden),
                )),
                down_proj,
                inter: intermediate,
                act,
            }
        } else {
            Mlp {
                gate_proj: Some(Linear::new(
                    "gate_proj",
                    intermediate,
                    hidden,
                    p.of("gate_proj", intermediate, hidden),
                )),
                up_proj: Some(Linear::new(
                    "up_proj",
                    intermediate,
                    hidden,
                    p.of("up_proj", intermediate, hidden),
                )),
                gate_up: None,
                down_proj,
                inter: intermediate,
                act,
            }
        }
    }

    /// **输出 dtype 钉定**(草稿 GGUF 臂;三条 Linear 统一;判据见
    /// [`Linear::with_out_dtype`](crate::layers::linear::Linear::with_out_dtype))
    pub fn with_out_dtype(mut self, dt: crate::contract::Dtype) -> Self {
        self.gate_proj = self.gate_proj.map(|l| l.with_out_dtype(dt));
        self.up_proj = self.up_proj.map(|l| l.with_out_dtype(dt));
        self.gate_up = self.gate_up.map(|l| l.with_out_dtype(dt));
        self.down_proj = self.down_proj.with_out_dtype(dt);
        self
    }
}

impl Mlp {
    /// **TP 标记改成"复制"**（2026-12-17；唯一消费者 = Qwen4 的 shared expert）。
    ///
    /// `Linear::new` 的标记来自**键名表**（`down_proj` ⇒ `UniformRow`）⇒ 解释器
    /// 会给共享专家的 down **加 allreduce**，等于两个 rank 各加一遍（实测：
    /// Qwen4 TP2 的 shared 贡献翻倍 ⇒ 输出整体失真）。
    ///
    /// **本方法是 shared expert 规则的唯一出处**：改 `Linear.tp_role` 同时决定
    /// ①解释器的 AR 判定、②`Linear::layout` 反推的装载规则
    /// （`rule=Some(tp_role)`，见 `Linear::layout` 的「层声明的规则覆盖」）。
    /// 组合层（`SparseMoe::layout`）**不要**再外挂 `.with_rule(Replicate)`。
    pub fn with_replicated_tp(mut self) -> Self {
        let rule = crate::plan::rules::WeightRule::Replicate;
        if let Some(g) = self.gate_proj.take() {
            self.gate_proj = Some(g.with_tp_rule(rule));
        }
        if let Some(u) = self.up_proj.take() {
            self.up_proj = Some(u.with_tp_rule(rule));
        }
        if let Some(gu) = self.gate_up.take() {
            self.gate_up = Some(gu.with_tp_rule(rule));
        }
        self.down_proj = self.down_proj.with_tp_rule(rule);
        self
    }

    pub(crate) fn forward_gate_up(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        if let Some(gu) = &self.gate_up {
            // **家族 gu2 快路**（S1'，2026-12-13）：一条合并 bank `[2I,H]` 单发算出 gate/up
            // 两半（核内按 half 偏移取），收尾一发做「定序求和 + silu(g)·u」。
            // 台子（rows=1024 merged / k=2048 / m=5）：6.78µs vs 现役合并档 9.56µs = **1.41×**；
            // nz=1 与现役链**逐字节同**。资格不符时原路回落（不静默改语义）。
            /// **gu2 快路开关**（2026-12-13）：核/驱动/模型三面都已接线并逐字节验证，但
            /// e2e 实测**打平/微负 +0.4%**（`spec.round` 10.834 vs 10.790）——台子里的
            /// 「生产基线」用的是自有 dense g32（9.56µs），真机是 marlin 合并档（8.9~9.7µs），
            /// gu2 的 6.78µs 只剩 1~2µs 优势，正好被收尾那一发（2.15µs）吃掉。
            /// ⇒ **等把收尾做成「同核 ticket 收尾」或折进 down 的 A staging 之后再打开**。
            /// 详见 roadmap.local/2026-12-13-稠密搭专家车-算子家族-设计稿.md §11.6。
            const GU2_ENABLED: bool = true;
            // gu2 快路：先取维度（同时校验 AllM + g32 形状），再取 bank
            let gu2 = if GU2_ENABLED {
                match (gu.gu2_dims(), gu.gu2_eligible()) {
                    (Some((rows, cols)), Some((q, s, z))) => Some((rows, cols, q, s, z)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((rows, cols, q, s, z)) = gu2 {
                let m = xs.shape()[0];
                let inter = rows / 2;
                let nchunk = cols / 128;
                if xs.dtype == crate::tensor::Dtype::F16
                    && xs.shape().len() == 2
                    && xs.shape()[1] == cols
                    && (1..=16).contains(&m)
                    && nchunk >= 1
                {
                    // 目标 ~512 CTA（8 CTA/SM × 84 SM 的一半），并按 nchunk 取可整除的档
                    let per_cta = rows / 64;
                    let mut nz = 1usize;
                    for cand in [8usize, 4, 2] {
                        if nchunk % cand == 0 && per_cta * cand <= 512 {
                            nz = cand;
                            break;
                        }
                    }
                    let part = TensorOps::uninit(crate::tensor::Dtype::F32, vec![2, nz, m, inter]);
                    // ticket：每列块一个计数（核内用完清零 ⇒ 每次 replay 初值为 0）
                    //
                    // FIXME(捕获期 Htod)：这里的 `from_host` 只在 **eager** 档合法。
                    // 一旦 gu2 真被走通（前提 = `gu2_eligible` 的门修好；当前 shared
                    // `gate_up_proj` 是 `GemvOnly` ⇒ 本路不命中），这行会落在 CUDA Graph
                    // **捕获**期内 —— 那是“捕获期禁 Htod”的硬门。打开前必须先换成
                    // boot 期建好的持久零初值设备缓冲（同 fold 记录 / id_map 的做法）。
                    let nblk = rows / 64;
                    let zeros = vec![0u8; nblk * 4];
                    let ticket =
                        TensorOps::from_host(crate::tensor::Dtype::U32, vec![nblk], &zeros);
                    TensorOps::call(crate::ops::SemanticKernel::W4a16MmGu2)
                        .arg(xs)
                        .arg(&q)
                        .arg(&s)
                        .arg(&z)
                        .arg_i32(rows as i32)
                        .arg_i32(cols as i32)
                        .arg_i32((cols / 32) as i32)
                        .arg_i32(m as i32)
                        .arg_i32((nchunk / nz) as i32)
                        .arg(&part)
                        .arg(&ticket)
                        .aux(&[m, rows, cols, cols / 32, nz])
                        .with_shape(crate::tensor::Dtype::F16, vec![m, inter]);
                }
            }
            let both = gu.forward(xs, ctx);
            let rows = both.shape()[0];
            let inter = both.shape()[1] / 2;
            let h = match self.act {
                MlpAct::Silu
                    if both.dtype == crate::tensor::Dtype::F16
                        || both.dtype == crate::tensor::Dtype::BF16 =>
                {
                    TensorOps::call(crate::ops::SemanticKernel::SiluAndMulMerged)
                        .aux(&[rows, inter])
                        .arg(&both)
                        .arg_usize(rows)
                        .arg_usize(inter)
                        .with_shape(both.dtype, vec![rows, inter])
                }
                MlpAct::Silu => {
                    // F32 锚链（合并臂只给 W4A16/AWQ，理论上不可达；保持显式）
                    let gate = both.slice_view(0, vec![rows, inter]);
                    let up = both.slice_view(rows * 2 * inter - rows * inter, vec![rows, inter]);
                    gate.silu().mul(&up)
                }
                MlpAct::GeluErf => {
                    let gate = both.slice_view(0, vec![rows, inter]);
                    let up = both.slice_view(rows * 2 * inter - rows * inter, vec![rows, inter]);
                    gate.gelu_erf().mul(&up)
                }
            };
            return h;
        }
        let (gp, up) = match (&self.gate_proj, &self.up_proj) {
            (Some(g), Some(u)) => (g, u),
            _ => unreachable!("Mlp: 拆键臂缺 gate/up（构造不变量失守）"),
        };
        // **GGUF 同输入组批**（2026-12-13 W24）：gate/up 读同一个 `xs` ⇒ 一发
        // （`owl_mmq2_grp2_*_j8`，arena `[2m, I]` + 两段 `slice_view`）。
        // 不适用（W4A16/m<4/异型/开关关）就逐条原路 —— `gguf_group_shape` 是
        // **单发 mmq2 臂的同一道门**，不存在“组批挑了一个单发不会走的臂”。
        let (gate, up) = match crate::layers::linear::gguf_group_gemm(&[gp, up], xs, &ctx.env.gguf)
        {
            Some(v) => (v[0].clone(), v[1].clone()),
            None => (gp.forward(xs, ctx), up.forward(xs, ctx)),
        };
        // silu(gate) * up(门控)—— C1 融合:silu_and_mul 单发(float 中间,
        // 双发中间量化消除);f32 语义组合保留(CPU 锚)。BF16 臂(E5-DF3
        // 同日十四;DFlash2 草稿 MLP)同吃融合核(owl_silu_and_mul_bf16)
        let h = match self.act {
            MlpAct::Silu
                if gate.dtype == crate::tensor::Dtype::F16
                    || gate.dtype == crate::tensor::Dtype::BF16 =>
            {
                let n: usize = gate.shape().iter().product();
                TensorOps::call(crate::ops::SemanticKernel::SiluAndMul)
                    .aux(&[n])
                    .arg(&gate)
                    .arg(&up)
                    .arg_usize(n)
                    .with_shape(gate.dtype, gate.shape().to_vec())
            }
            MlpAct::Silu => gate.silu().mul(&up),
            MlpAct::GeluErf => gate.gelu_erf().mul(&up),
        };
        h
    }
}

impl Mlp {
    /// **shared expert 全链单口**（2026-12-15）：合并 gate_up GEMM → down GEMM 的
    /// A staging 现算 `f16(silu(g)·u)` → add_shared epilogue，**一条链只发 2 个节点**
    /// （旧链 3 个：gate_up → silu_and_mul_merged → down+add_shared）。
    ///
    /// 返回 `None` = 本档不适用（非合并臂 / 非 Silu / 形状或档位不符）
    /// ⇒ 调用方走原链（`forward_gate_up` + `forward_down_add_shared`）。
    /// 逐位等价由台子门 `dense_g32_add_shared_silu_matches_chain` 保证。
    pub(crate) fn forward_gate_up_down_add_shared(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        let gu = self.gate_up.as_ref()?;
        if self.act != MlpAct::Silu {
            return None;
        }
        let sh = xs.shape();
        if sh.len() != 2 || xs.dtype != crate::tensor::Dtype::F16 {
            return None;
        }
        // 资格先判（不发射）：判不过就不白算一次 gate_up GEMM
        if !self.down_proj.g32_add_shared_arm(sh[0]) {
            return None;
        }
        let both = gu.forward(xs, ctx);
        let bh = both.shape();
        if both.dtype != crate::tensor::Dtype::F16
            || bh.len() != 2
            || bh[0] != sh[0]
            || bh[1] != 2 * self.inter
        {
            return None;
        }
        self.down_proj
            .forward_g32_add_shared_silu(&both, routed, sg, sg_stride, sg_col)
    }

    /// **GGUF Q8_0 shared MLP 单发融合**：`pair(gate/up) → silu·mul+MMQ2 D4 量化 → Q8_0 down`
    /// （旧链：pair → `silu_and_mul` → `gguf.mmq2_quant_d4` → down）。
    /// 仅当 pair 路径命中（Q8_0/N=2/m=4）且 down 命中 `GgufMmq2Q8_0J8Dual` 时返回 Some；
    /// 否则返回 None（零节点），调用方保持原链。数值与旧链逐位同（fused quant 同式）。
    pub(crate) fn forward_gate_up_down_gguf_q8_fused(
        &self,
        xs: &TensorOps,
        ctx: &ForwardCtx,
    ) -> Option<TensorOps> {
        if self.act != MlpAct::Silu {
            return None;
        }
        let sh = xs.shape();
        if sh.len() != 2 || xs.dtype != crate::contract::Dtype::F16 {
            return None;
        }
        let (m, k) = (sh[0], self.inter);
        if k == 0 || !self.down_proj.gguf_q8_0_dual_prequant_eligible(
            m, k, &ctx.env.gguf,
        ) {
            return None;
        }
        let (gp, up) = match (&self.gate_proj, &self.up_proj) {
            (Some(g), Some(u)) => (g, u),
            _ => return None,
        };
        let v = crate::layers::linear::gguf_group_gemm(&[gp, up], xs, &ctx.env.gguf)?;
        if v.len() != 2 {
            return None;
        }
        let (gate, up) = (&v[0], &v[1]);
        if gate.dtype != crate::contract::Dtype::F16
            || up.dtype != crate::contract::Dtype::F16
            || gate.shape() != [m, k]
            || up.shape() != [m, k]
        {
            return None;
        }
        use owl_kernels::family::gguf as famg;
        let m_pad = famg::mmq2_xq_tokens(m);
        let xq = TensorOps::call(crate::ops::SemanticKernel::GgufSiluMulQuantD4)
            .arg(gate)
            .arg(up)
            .arg_i32(m_pad as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(
                crate::contract::Dtype::U8,
                vec![k / famg::MMQ2_QK, m_pad * famg::MMQ2_Q8_1_BLOCK_BYTES],
            );
        self.down_proj
            .forward_gguf_q8_0_dual_xq(&xq, m, k, &ctx.env.gguf)
    }

    /// 只做 down（供 shared expert 的 g32 down 分流复用）。
    pub(crate) fn forward_down(&self, h: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        self.down_proj.forward(h, ctx)
    }

    /// **down + add_shared_gated 融合拍**（F2b，2026-12-10；MoE shared expert）。
    /// `h` = 本层 gate_up 的输出（`forward_gate_up`），返回 `None` = 本档不适用
    /// （非 g32/mini-batch 档外的 m、dtype 不符等）⇒ 调用方照旧 `forward_down`
    /// 再 `add_shared`。逐位等价由 `Linear::forward_g32_add_shared` 保证。
    pub(crate) fn forward_down_add_shared(
        &self,
        h: &TensorOps,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        self.down_proj
            .forward_g32_add_shared(h, routed, sg, sg_stride, sg_col)
    }

    /// 同 [`Self::forward_down_add_shared`]，但 routed-first 参数序（K64 重叠档）。
    pub(crate) fn forward_down_add_shared_rev(
        &self,
        h: &TensorOps,
        routed: &TensorOps,
        sg: &TensorOps,
        sg_stride: usize,
        sg_col: usize,
    ) -> Option<TensorOps> {
        self.down_proj
            .forward_g32_add_shared_rev(h, routed, sg, sg_stride, sg_col)
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        let h = self.forward_gate_up(xs, ctx);
        self.forward_down(&h, ctx)
    }
}

impl Loadable for Mlp {
    fn layout(&self, ctx: &LoaderCtx) -> LoaderOps {
        match (&self.gate_up, &self.gate_proj, &self.up_proj) {
            (Some(gu), None, None) => gu
                .layout(ctx)
                // 合并权重的段长事实（本 rank 的 gate|up；与 GDN qkvz 同律）
                .with_segments_for("gate_up_proj", vec![self.inter, self.inter])
                .chain(self.down_proj.layout(ctx)),
            (None, Some(g), Some(u)) => g
                .layout(ctx)
                .chain(u.layout(ctx))
                .chain(self.down_proj.layout(ctx)),
            _ => unreachable!("Mlp: layout 臂不唯一（gate_up 与 gate/up 混存）"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::QuantPlan;
    use crate::plan::rules::WeightRule;
    use crate::tensor::Dtype;
    use crate::testkit::{
        assert_close, f32b, harvest, hf_python, parity_enabled, skip_note, st_read, st_write,
        tmp_path, Src,
    };
    use std::collections::HashMap;

    /// **GGUF shared MLP：silu·mul + MMQ2 D4 单发 vs 旧两发逐字节对拍**。
    /// 输入/输出都含 f16 落点与补齐行（m=4, m_pad=8）；判据 = 整个 q8_1_mmq
    /// 缓冲逐字节 0 差异（含 d4 与尾行 0）。
    #[tokio::test]
    async fn gpu_gguf_silu_mul_quant_matches_chain() {
        use crate::contract::DeviceClient;
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let (m, k) = (4usize, 512usize);
        let m_pad = owl_kernels::family::gguf::mmq2_xq_tokens(m);
        let f16b = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect()
        };
        let g: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 1.7 - 0.2)
            .collect();
        let u: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.023 + 0.4).cos() * 0.9)
            .collect();
        let gate = TensorOps::from_host(Dtype::F16, vec![m, k], &f16b(&g));
        let up = TensorOps::from_host(Dtype::F16, vec![m, k], &f16b(&u));
        let shape = vec![
            k / owl_kernels::family::gguf::MMQ2_QK,
            m_pad * owl_kernels::family::gguf::MMQ2_Q8_1_BLOCK_BYTES,
        ];
        let fused = TensorOps::call(crate::ops::SemanticKernel::GgufSiluMulQuantD4)
            .arg(&gate)
            .arg(&up)
            .arg_i32(m_pad as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(Dtype::U8, shape.clone());
        let act = TensorOps::call(crate::ops::SemanticKernel::SiluAndMul)
            .aux(&[m * k])
            .arg(&gate)
            .arg(&up)
            .arg_usize(m * k)
            .with_shape(Dtype::F16, vec![m, k]);
        let chain = TensorOps::call(crate::ops::SemanticKernel::GgufMmq2QuantD4)
            .arg(&act)
            .arg_i32(m_pad as i32)
            .arg_i32(m as i32)
            .arg_i32(k as i32)
            .aux(&[m, k])
            .with_shape(Dtype::U8, shape);
        async fn harvest_u8(
            face: &mut impl DeviceClient,
            t: &TensorOps,
        ) -> Vec<u8> {
            let n: usize = t.shape().iter().product();
            let bytes = crate::interpreters::eval_ops(t.step(), face)
                .await
                .expect("eval");
            let mut buf = vec![0u8; n];
            face.dtoh(&bytes, &mut buf).await.expect("dtoh");
            buf
        }
        let mut gpu = gpu_client().await;
        let a = harvest_u8(&mut gpu, &fused).await;
        let b = harvest_u8(&mut gpu, &chain).await;
        let diffs = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        assert_eq!(a.len(), b.len());
        assert_eq!(diffs, 0, "fused vs silu_and_mul→quant 差异字节 {diffs}");
        eprintln!("[gguf-silu-quant] {k}×m{m}/m_pad{m_pad}: 差异字节 0/{}", a.len());
        gpu.close().await.expect("server 关机");
    }

    /// **shared expert 的 TP 规则 = 单源**（2026-12-17 复核）：
    /// `with_replicated_tp()` 只改 `Linear.tp_role` 一处 —— 运行面的 AR 判定
    /// 与装载面的 `Want.rule` 都必须从它派生。少了任何一面就是上一轮
    /// 「shared down 被 AR ⇒ 贡献翻倍」的回归。
    #[test]
    fn replicated_tp_declares_replicate_on_both_faces() {
        let ctx = crate::module::LoaderCtx {
            dtype: Dtype::F16,
            ..Default::default()
        };
        for merged in [false, true] {
            let build = || {
                if merged {
                    Mlp::new_merged(16, 8, QuantPlan::F16)
                } else {
                    Mlp::new(16, 8, QuantPlan::F16)
                }
            };
            // 默认档：装载规则归键表（无覆盖）；运行规则 = 键表默认。
            let plain = build();
            let ops = Loadable::layout(&plain, &ctx);
            assert!(!ops.wants().is_empty(), "merged={merged}: Mlp 必须有 want");
            assert!(
                ops.wants().iter().all(|w| w.rule.is_none()),
                "merged={merged}: 未显式声明的 Mlp 不该带规则覆盖"
            );
            assert_ne!(plain.down_proj.tp_rule(), WeightRule::Replicate);
            // 复制档：两面都必须是 Replicate。
            let repl = build().with_replicated_tp();
            let ops = Loadable::layout(&repl, &ctx);
            for w in ops.wants() {
                assert_eq!(
                    w.rule,
                    Some(WeightRule::Replicate),
                    "merged={merged}: want {} 的装载规则没跟 tp_role 同源",
                    w.key
                );
            }
            let _ = repl.gate_proj.as_ref().map(|l| {
                assert_eq!(l.tp_rule(), WeightRule::Replicate, "gate_proj 运行规则");
            });
            let _ = repl.up_proj.as_ref().map(|l| {
                assert_eq!(l.tp_rule(), WeightRule::Replicate, "up_proj 运行规则");
            });
            let _ = repl.gate_up.as_ref().map(|l| {
                assert_eq!(l.tp_rule(), WeightRule::Replicate, "gate_up_proj 运行规则");
            });
            assert_eq!(repl.down_proj.tp_rule(), WeightRule::Replicate);
        }
    }

    /// **合并 gate|up 验收门（GPU + 真检查点）**：同一条真实 shared expert，
    /// 两条路径对拍 ——
    /// A：`new_merged`（一条 `[2I, H]` W4 bank ⇒ **单发** marlin + `silu_and_mul`）；
    /// B：拆键（`gate_proj` + `up_proj` 两发 + `silu_and_mul`）。
    ///
    /// 判据 = **噪声/信号 RMS < 1e-3**。为什么不要求逐位：两臂的 n 不同
    /// （1024 vs 2×512）⇒ marlin 的 `determine_exec_config` 会选**不同 tile /
    /// k-slice 数** ⇒ 累加次序变，末位 f16 舍入会差 1 ULP（实测 max|Δ|
    /// = 2.4e-4 ≈ 信号 0.5 的 1 个 f16 ULP）。布局/段界错是 ≥10⁻¹ 量级，
    /// 阈值 1e-3 留了 6× 余量又不漏抓。
    ///
    /// 跑法：`OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_AWQ=<Qwen4-35B-A3B-AWQ-INT4> \
    ///        cargo test -p owl-models --lib gpu_merged_gate_up_matches_split -- --nocapture`
    #[tokio::test]
    async fn gpu_merged_gate_up_matches_split() {
        use crate::testkit::gpu_client;
        if !crate::testkit::gpu_enabled() {
            owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
            return;
        }
        let Some(dir) = std::env::var_os("OWL_QWEN4_AWQ") else {
            owl_shared::testkit::report::skip("OWL_QWEN4_AWQ 未设（AWQ-INT4 目录）");
            return;
        };
        let dir = dir.to_string_lossy().to_string();
        let (hidden, inter) = (2048usize, 512usize);
        let prefix = "model.language_model.layers.0.mlp.shared_expert.";
        struct Prefixed<'a>(&'a Mlp, &'a str);
        impl crate::module::Loadable for Prefixed<'_> {
            fn layout(&self, ctx: &LoaderCtx) -> crate::module::LoaderOps {
                let p = self.1.to_string();
                self.0.layout(ctx).map_keys(move |k| format!("{p}{k}"))
            }
        }
        let mlp_a = Mlp::new_merged(hidden, inter, QuantPlan::W4A16Awq);
        let mlp_b = Mlp::new(hidden, inter, QuantPlan::W4A16Awq);
        let ms = [1usize, 5, 8];
        let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
        for (pi, mlp) in [&mlp_a, &mlp_b].into_iter().enumerate() {
            let comp = Prefixed(mlp, prefix);
            let mut gpu = gpu_client().await;
            let opts = crate::formats::load::LoadOpts::new(&gpu, Dtype::F16);
            let manifest = crate::formats::load::load_from_dir(
                std::path::Path::new(&dir),
                &mut gpu,
                &comp,
                opts,
            )
            .await
            .unwrap_or_else(|e| panic!("臂 {pi} 装载失败: {e}"));
            let keys: Vec<String> = manifest.entries().iter().map(|e| e.key.clone()).collect();
            eprintln!("[merged-ab] 臂{pi} 装载 {} 键", keys.len());
            if pi == 0 {
                assert!(
                    keys.iter()
                        .any(|k| k.contains("shared_expert.gate_up_proj")),
                    "合并臂必须声明 gate_up_proj 虚拟键；实得 {keys:?}"
                );
            } else {
                assert!(
                    !keys.iter().any(|k| k.contains("gate_up_proj")),
                    "拆键臂不得出现合并键；实得 {keys:?}"
                );
            }
            for &m in &ms {
                let xb: Vec<u8> = (0..m * hidden)
                    .flat_map(|i| {
                        let v = ((i as f32) * 0.011).sin() * 0.6;
                        half::f16::from_f32(half::f16::from_f32(v).to_f32()).to_le_bytes()
                    })
                    .collect();
                let x = TensorOps::from_host(Dtype::F16, vec![m, hidden], &xb);
                let decl = mlp.forward(&x, &crate::module::ForwardCtx::minimal(m));
                let out = crate::testkit::harvest_f16(&mut gpu, &decl).await;
                got[pi].push(out);
            }
            gpu.close().await.expect("关机");
        }
        for (mi, &m) in ms.iter().enumerate() {
            let (a, b) = (&got[0][mi], &got[1][mi]);
            assert_eq!(a.len(), b.len());
            let bad = a.iter().zip(b).filter(|(x, y)| x != y).count();
            let n = a.len();
            let rms = (a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n as f64).sqrt();
            let maxd = a
                .iter()
                .zip(b)
                .map(|(x, y)| ((x - y) as f64).abs())
                .fold(0.0f64, f64::max);
            let d: f64 = a
                .iter()
                .zip(b)
                .map(|(x, y)| ((x - y) as f64).abs())
                .sum::<f64>()
                / n as f64;
            let noise = d / rms.max(1e-9);
            let nan = a.iter().filter(|v| !v.is_finite()).count();
            eprintln!(
                "[merged-ab] shared expert m={m}: 不同 {bad}/{n} 元素 | 噪声/信号 RMS = {noise:.6} | max|Δ| = {maxd:.3e} | 信号 RMS = {rms:.4} | 非有限 {nan}"
            );
            assert_eq!(nan, 0, "合并臂输出含非有限值");
            assert!(
                noise < 1e-3,
                "合并 gate|up 与拆键偏差过大（m={m}, {noise:.6}）—— 段界/拼接错量级 ≫ 10⁻¹"
            );
        }
    }

    #[tokio::test]
    async fn chain_matches_host_reference() {
        let (hidden, intermediate) = (4usize, 6usize);
        let gate_w: Vec<f32> = (0..intermediate * hidden)
            .map(|i| (i as f32 * 0.01) - 0.1)
            .collect();
        let up_w: Vec<f32> = (0..intermediate * hidden)
            .map(|i| 0.2 - (i as f32 * 0.005))
            .collect();
        let down_w: Vec<f32> = (0..hidden * intermediate)
            .map(|i| (i as f32 * 0.008) + 0.05)
            .collect();
        let x = vec![0.5, -0.25, 1.0, 0.0];

        let mut face = owl_cpu::CpuFace::new();
        let layer = Mlp::new(hidden, intermediate, QuantPlan::F16);
        let src = Src::from([
            ("gate_proj".to_string(), gate_w.clone()),
            ("up_proj".to_string(), up_w.clone()),
            ("down_proj".to_string(), down_w.clone()),
        ]);
        crate::interpreters::eval_load(&layer, &mut face, &src, &Default::default())
            .await
            .expect("eval_load");

        let xs = TensorOps::from_host(Dtype::F32, vec![1, hidden], &f32b(&x));
        let got = harvest(&mut face, &layer.forward(&xs, &ForwardCtx::minimal(1))).await;
        assert_eq!(got.len(), hidden);

        let mut want = vec![0.0f32; hidden];
        for o in 0..hidden {
            let mut acc = 0.0f32;
            for j in 0..intermediate {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for i in 0..hidden {
                    g += x[i] * gate_w[j * hidden + i];
                    u += x[i] * up_w[j * hidden + i];
                }
                acc += (g / (1.0 + (-g).exp())) * u * down_w[o * intermediate + j];
            }
            want[o] = acc;
        }
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
    }

    /// HF parity(Qwen3_5MLP 同式 SwiGLU;门控 OWL_HF_PARITY=1)
    #[tokio::test]
    async fn parity_matches_hf() {
        if !parity_enabled() {
            skip_note();
            return;
        }
        let (tokens, hidden, inter) = (2usize, 4usize, 6usize);
        let x: Vec<f32> = (0..tokens * hidden)
            .map(|i| ((i as f32 * 0.41) - 0.9).sin())
            .collect();
        let gate_w: Vec<f32> = (0..inter * hidden)
            .map(|i| (i as f32 * 0.013) - 0.3)
            .collect();
        let up_w: Vec<f32> = (0..inter * hidden)
            .map(|i| (i as f32 * 0.027) - 0.2)
            .collect();
        let down_w: Vec<f32> = (0..hidden * inter)
            .map(|i| (i as f32 * 0.031) - 0.1)
            .collect();
        let xs = TensorOps::from_host(Dtype::F32, vec![tokens, hidden], &f32b(&x));
        let ctx = ForwardCtx::minimal(tokens);

        let inp = tmp_path("mlp_in");
        let outp = tmp_path("mlp_out");
        st_write(
            &inp,
            &[
                ("x", &x, vec![tokens, hidden]),
                ("gate_w", &gate_w, vec![inter, hidden]),
                ("up_w", &up_w, vec![inter, hidden]),
                ("down_w", &down_w, vec![hidden, inter]),
            ],
        );
        let manifest = hf_python(
            "mlp.py",
            &[
                inp.to_str().unwrap(),
                outp.to_str().unwrap(),
                &format!(r#"{{"hidden": {hidden}, "inter": {inter}}}"#),
            ],
        );
        eprintln!("[hf manifest] mlp: {manifest}");
        let want = st_read(&outp, "y");

        for (face_tag, on_gpu) in [("cpu", false), ("gpu", true)] {
            if on_gpu && !crate::testkit::gpu_enabled() {
                continue;
            }
            let (_, out) = if !on_gpu {
                let mut face = owl_cpu::CpuFace::new();
                let layer = Mlp::new(hidden, inter, QuantPlan::F16);
                let src = HashMap::from([
                    ("gate_proj".to_string(), gate_w.clone()),
                    ("up_proj".to_string(), up_w.clone()),
                    ("down_proj".to_string(), down_w.clone()),
                ]);
                crate::interpreters::eval_load(&layer, &mut face, &src, &Default::default())
                    .await
                    .expect("eval_load");
                ("cpu", harvest(&mut face, &layer.forward(&xs, &ctx)).await)
            } else {
                let mut gpu = crate::testkit::gpu_client().await;
                let layer = Mlp::new(hidden, inter, QuantPlan::F16);
                let src = HashMap::from([
                    ("gate_proj".to_string(), gate_w.clone()),
                    ("up_proj".to_string(), up_w.clone()),
                    ("down_proj".to_string(), down_w.clone()),
                ]);
                crate::interpreters::eval_load(&layer, &mut gpu, &src, &Default::default())
                    .await
                    .expect("eval_load");
                let o = harvest(&mut gpu, &layer.forward(&xs, &ctx)).await;
                gpu.close().await.expect("server 关机");
                ("gpu", o)
            };
            assert_close(&out, &want, 1e-4, &format!("mlp-{face_tag}"));
        }
        owl_shared::file_loader::remove_file(&inp).ok();
        owl_shared::file_loader::remove_file(&outp).ok();
    }
}
