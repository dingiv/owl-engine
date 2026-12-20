//! **Qwen4 PLE 注入面（P4）** —— 4 条 HC 残差流与 PLE 层之间的唯一接缝。
//!
//! ```text
//! streams: 4 × [T,H]  ──concat_cols──▶  hidden [T,C]   (C = hc·H)
//!                                     │
//!          emb [T,E] ─────────────────┤→ PleLayer::{forward,forward_step}
//!          state/slots ───────────────┘        │
//!                                              ▼  out [T,C]（已含 hidden + gated + conv）
//!                    4 × [T,H] ◀──按列窄切──┘
//! ```
//!
//! 为什么单独成文件：`layers/qwen4.rs` 的主干（HC/mixer/FFN）与 PLE 注入是
//! 两条独立演进的分支；注入面只依赖 [`PleLayer`] + 列栈核，测试可以完全
//! 脱开模型跑。
//!
//! **所有权**：`emb` / `state` / `slots` 全由调用方（引擎）持有 —— 本模块
//! 只借不存，与 `PleLayer` 的"conv 状态归调用方"同律。

use super::PleLayer;
use crate::contract::Dtype;
use crate::layers::{concat_cols, narrow_strided};
use crate::module::StepKind;
use crate::TensorOps;

/// PLE 的**运行时输入**（引擎每步提供；模型侧零所有权）。
///
/// - `emb`：`[T, E]`，P2 host 表查表产物（`engine::mem::ple_host`）；
/// - `state`：conv 状态块 `[slots, C, (K-1)·D]` f32（`StatePool` 分配）；
/// - `slots`：`[S]` f32 槽号（prefill 单序列 = 1 个；decode = B 个；负 = padding）。
#[derive(Clone)]
pub struct PleRun {
    pub emb: TensorOps,
    pub state: TensorOps,
    pub slots: TensorOps,
    /// 投机 verify：Some ⇒ 不原地推进 `state`，写 conv 状态候选
    /// `[PLE_SPEC_STATE_ROWS, C, (K-1)·D]`；收 m 后由引擎拷回 `state`。
    pub state_cand: Option<TensorOps>,
}

/// 把 PLE 注入 4 条残差流；返回**新的** 4 条流。
///
/// 形状/精度违约 → 返回 4 条毒化流（描述期零 panic，与全仓同律）。
pub fn inject(
    layer: &PleLayer,
    streams: &[TensorOps],
    run: &PleRun,
    hidden: usize,
    kind: StepKind,
    tokens: usize,
) -> Vec<TensorOps> {
    let hc = streams.len();
    let c = hc * hidden;
    let dt = streams.first().map(|s| s.dtype).unwrap_or(Dtype::F16);
    let poison = |detail: String| -> Vec<TensorOps> {
        (0..hc)
            .map(|_| TensorOps::poisoned(dt, vec![tokens, hidden], detail.clone()))
            .collect()
    };
    if hc == 0 {
        return poison("qwen4_ple: 没有残差流（hc = 0）".into());
    }
    for (i, s) in streams.iter().enumerate() {
        if s.shape() != [tokens, hidden] {
            return poison(format!(
                "qwen4_ple: stream[{i}] {:?} ≠ [{tokens},{hidden}]",
                s.shape()
            ));
        }
        if s.dtype != Dtype::F16 {
            return poison(format!(
                "qwen4_ple: 注入只接 F16 残差流（stream[{i}] = {:?}）",
                s.dtype
            ));
        }
    }
    if layer.channels() != c {
        return poison(format!(
            "qwen4_ple: 层通道 {} ≠ hc·hidden {c}",
            layer.channels()
        ));
    }
    if run.emb.shape() != [tokens, layer.embed_dim()] {
        return poison(format!(
            "qwen4_ple: emb {:?} ≠ [{tokens},{}]",
            run.emb.shape(),
            layer.embed_dim()
        ));
    }

    let refs: Vec<&TensorOps> = streams.iter().collect();
    let packed = concat_cols(&refs, tokens, hidden); // [T, C]
    let out = match (kind, run.state_cand.as_ref()) {
        (StepKind::Prefill, Some(cand)) => layer.forward_spec(
            &run.emb,
            &packed,
            &run.state,
            &run.slots,
            cand,
            tokens,
        ),
        (StepKind::Prefill, None) => layer.forward(
            &run.emb,
            &packed,
            &run.state,
            &run.slots,
            tokens,
        ),
        (StepKind::Decode, _) => layer.forward_step(
            &run.emb,
            &packed,
            &run.state,
            &run.slots,
            tokens,
        ),
    };
    if out.is_poisoned() {
        return poison(format!(
            "qwen4_ple: PleLayer 返回毒值（{kind:?}，tokens={tokens}）"
        ));
    }
    // 按列窄切回 hc 条流：out[:, i·H .. (i+1)·H]
    (0..hc)
        .map(|i| narrow_strided(&out, tokens, c, i * hidden, hidden, vec![tokens, hidden]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::PleLayer;
    use super::*;

    fn layer(hidden: usize, hc: usize) -> PleLayer {
        PleLayer::new(16, hidden, hc, 4, 3, 1e-6, Dtype::F16).expect("ple layer")
    }

    fn run(tokens: usize, e: usize) -> PleRun {
        PleRun {
            emb: TensorOps::zeros(Dtype::F16, vec![tokens, e]),
            state: TensorOps::zeros(Dtype::F32, vec![1, 1, 1]),
            slots: TensorOps::zeros(Dtype::F32, vec![1]),
            state_cand: None,
        }
    }

    #[test]
    fn inject_returns_hc_streams_with_ple_nodes() {
        let (h, hc, t) = (32usize, 4usize, 5usize);
        let pl = layer(h, hc);
        let streams: Vec<TensorOps> = (0..hc)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![t, h]))
            .collect();
        let out = inject(&pl, &streams, &run(t, 16), h, StepKind::Prefill, t);
        assert_eq!(out.len(), hc);
        for (i, s) in out.iter().enumerate() {
            assert_eq!(s.shape(), [t, h], "stream[{i}] 形状");
            assert_eq!(s.dtype, Dtype::F16);
            assert!(!s.is_poisoned(), "stream[{i}] 不该毒");
        }
    }

    #[test]
    fn shape_mismatch_poisons_all_streams() {
        let (h, hc, t) = (32usize, 4usize, 5usize);
        let pl = layer(h, hc);
        // 少一条流
        let streams: Vec<TensorOps> = (0..hc - 1)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![t, h]))
            .collect();
        let out = inject(&pl, &streams, &run(t, 16), h, StepKind::Prefill, t);
        assert!(out.iter().all(|s| s.is_poisoned()), "违约必须响亮毒化");

        // 流宽不对
        let streams: Vec<TensorOps> = (0..hc)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![t, h + 1]))
            .collect();
        let out = inject(&pl, &streams, &run(t, 16), h, StepKind::Prefill, t);
        assert!(out.iter().all(|s| s.is_poisoned()));

        // emb 宽度不对
        let streams: Vec<TensorOps> = (0..hc)
            .map(|_| TensorOps::zeros(Dtype::F16, vec![t, h]))
            .collect();
        let out = inject(&pl, &streams, &run(t, 8), h, StepKind::Prefill, t);
        assert!(out.iter().all(|s| s.is_poisoned()));
    }
}
