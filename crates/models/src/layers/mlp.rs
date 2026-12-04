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

impl Module for Mlp {
    fn forward(&self, xs: &TensorOps, ctx: &ForwardCtx) -> TensorOps {
        if let Some(gu) = &self.gate_up {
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
            return self.down_proj.forward(&h, ctx);
        }
        let (gp, up) = match (&self.gate_proj, &self.up_proj) {
            (Some(g), Some(u)) => (g, u),
            _ => unreachable!("Mlp: 拆键臂缺 gate/up（构造不变量失守）"),
        };
        let gate = gp.forward(xs, ctx);
        let up = up.forward(xs, ctx);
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
        self.down_proj.forward(&h, ctx)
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
    use crate::tensor::Dtype;
    use crate::testkit::{
        assert_close, f32b, harvest, hf_python, parity_enabled, skip_note, st_read, st_write,
        tmp_path, Src,
    };
    use std::collections::HashMap;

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
