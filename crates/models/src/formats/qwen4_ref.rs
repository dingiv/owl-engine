//! Qwen4 的纯 CPU 参考块（2026-12-04）。
//!
//! 只覆盖首批需要“先钉语义”的两块：
//!
//! 1. **Hyper-connection**：4 条残差流的 norm → lowrank down/up → gated mean，
//!    以及 block 输出按每条 stream 的 injection gate 写回；
//! 2. **MoE**：router softmax → top-k 归一 → 每 expert 的
//!    `down(silu(gate·x) * up·x)` → shared expert + sigmoid shared gate。
//!
//! 这些函数是 host f32 真值，不建 TensorOps、不分配设备；QSA/GDN 的参考
//! 在后续模块补齐。所有形状错误一律 `Err`，不做静默广播。

use crate::contract::ModelError;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// 零中心 RMSNorm（Qwen4 全系：`x * rsqrt(mean(x²)+eps) * (1+w)`）。
///
/// `group` = 每组宽度（HC 用 `hidden`；普通 norm 用 `cols`）。
pub fn rms_norm_grouped(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    eps: f32,
) -> Result<Vec<f32>, ModelError> {
    if rows == 0 || cols == 0 || group == 0 || cols % group != 0 {
        return Err(ModelError::Msg(format!(
            "Qwen4 ref rmsnorm: rows={rows} cols={cols} group={group} 非法"
        )));
    }
    if x.len() != rows * cols || weight.len() != cols {
        return Err(ModelError::Msg(format!(
            "Qwen4 ref rmsnorm: x={} weight={}，期望 {} / {}",
            x.len(),
            weight.len(),
            rows * cols,
            cols
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(ModelError::Msg("Qwen4 ref rmsnorm: eps 非正".into()));
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        for g in 0..cols / group {
            let off = g * group;
            let mut ss = 0.0f32;
            for i in 0..group {
                ss += row[off + i] * row[off + i];
            }
            let inv = 1.0 / (ss / group as f32 + eps).sqrt();
            for i in 0..group {
                let idx = r * cols + off + i;
                out[idx] = row[off + i] * inv * (1.0 + weight[off + i]);
            }
        }
    }
    Ok(out)
}

/// 行主序 `W [out, in]` × `x [rows, in]` → `[rows, out]`。
pub fn linear(
    x: &[f32],
    w: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, ModelError> {
    if rows == 0 || in_dim == 0 || out_dim == 0 {
        return Err(ModelError::Msg("Qwen4 ref linear: 维度必须 > 0".into()));
    }
    if x.len() != rows * in_dim || w.len() != out_dim * in_dim {
        return Err(ModelError::Msg(format!(
            "Qwen4 ref linear: x={} w={}，期望 {} / {}",
            x.len(),
            w.len(),
            rows * in_dim,
            out_dim * in_dim
        )));
    }
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc = xr[i].mul_add(wr[i], acc);
            }
            out[r * out_dim + o] = acc;
        }
    }
    Ok(out)
}

/// HC 的权重（全部行主序，bias 无）。
#[derive(Debug, Clone)]
pub struct HyperWeights {
    pub hc_norm: Vec<f32>,
    /// `[lowrank, hc*hidden]`
    pub down: Vec<f32>,
    /// `[hc*hidden, lowrank]`
    pub up: Vec<f32>,
    /// `[hc, hc*hidden]`；全局 mixer 为 `None`
    pub block_inject: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct HyperMix {
    /// `[T, hidden]`：送进 attention/MLP 的单流
    pub mixed: Vec<f32>,
    /// `[T, hc]`：block 输出写回每条 stream 的 gate；全局 mixer 为 1.0
    pub injection: Vec<f32>,
}

/// `GatedResidual.mix`：`hyper_input [T, hc*hidden]` → `(mixed, injection)`。
pub fn hyper_mix(
    hyper_input: &[f32],
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
    w: &HyperWeights,
) -> Result<HyperMix, ModelError> {
    let width = hc * hidden;
    if hyper_input.len() % width != 0 {
        return Err(ModelError::Msg(format!(
            "Qwen4 ref HC: 输入 {} 不是 hc*hidden={width} 的整数倍",
            hyper_input.len()
        )));
    }
    let rows = hyper_input.len() / width;
    if w.hc_norm.len() != width || w.down.len() != lowrank * width || w.up.len() != width * lowrank
    {
        return Err(ModelError::Msg("Qwen4 ref HC: 权重形状不符".into()));
    }
    let xn = rms_norm_grouped(hyper_input, &w.hc_norm, rows, width, hidden, eps)?;
    let mut low = linear(&xn, &w.down, rows, width, lowrank)?;
    for v in &mut low {
        *v = silu(*v / hc as f32);
    }
    let gate = linear(&low, &w.up, rows, lowrank, width)?;
    let mut mixed = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        for h in 0..hidden {
            let mut acc = 0.0f32;
            for c in 0..hc {
                let g = sigmoid(gate[r * width + c * hidden + h]);
                acc += g * xn[r * width + c * hidden + h];
            }
            mixed[r * hidden + h] = acc / hc as f32;
        }
    }
    let injection = match &w.block_inject {
        Some(b) => {
            if b.len() != hc * width {
                return Err(ModelError::Msg(
                    "Qwen4 ref HC: block_inject 形状不符".into(),
                ));
            }
            let logits = linear(&xn, b, rows, width, hc)?;
            logits
                .into_iter()
                .map(|v| 2.0 * sigmoid(v / hc as f32))
                .collect()
        }
        None => vec![1.0f32; rows * hc],
    };
    Ok(HyperMix { mixed, injection })
}

/// `GatedResidual.combine`：`hyper_input += block_out * injection`（逐 stream）。
pub fn hyper_combine(
    hyper_input: &[f32],
    block_out: &[f32],
    injection: &[f32],
    hc: usize,
    hidden: usize,
) -> Result<Vec<f32>, ModelError> {
    let width = hc * hidden;
    if hyper_input.len() % width != 0 {
        return Err(ModelError::Msg("Qwen4 ref HC combine: 输入形状不符".into()));
    }
    let rows = hyper_input.len() / width;
    if block_out.len() != rows * hidden || injection.len() != rows * hc {
        return Err(ModelError::Msg(
            "Qwen4 ref HC combine: block/injection 形状不符".into(),
        ));
    }
    let mut out = hyper_input.to_vec();
    for r in 0..rows {
        for c in 0..hc {
            let g = injection[r * hc + c];
            for h in 0..hidden {
                out[r * width + c * hidden + h] += block_out[r * hidden + h] * g;
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct MoeExpert {
    /// `[inter, hidden]`
    pub gate: Vec<f32>,
    /// `[inter, hidden]`
    pub up: Vec<f32>,
    /// `[hidden, inter]`
    pub down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MoeWeights {
    /// `[num_experts, hidden]`
    pub router: Vec<f32>,
    /// `[1, hidden]`
    pub shared_gate: Vec<f32>,
    pub shared: MoeExpert,
    pub experts: Vec<MoeExpert>,
}

/// **Qwen4 MTP 的输入面权重**（llama.cpp `graph_mtp`: hnorm/enorm/eh_proj）。
///
/// 语义（本机 AWQ 实测）：`pre_fc_norm_*` 是**原始 w，×（1+w）**；
/// `fc_embedding/fc_hidden` 是 `eh_proj` 的列半拆：对每条 HC stream c，
/// `streams[c] = fc_embedding @ enorm(e) + fc_hidden @ hnorm_c`。
#[derive(Debug, Clone)]
pub struct MtpFrontWeights {
    /// `[hc*hidden]`（每条 stream 的组权重，组宽 = hidden）
    pub norm_hidden: Vec<f32>,
    /// `[hidden]`
    pub norm_embedding: Vec<f32>,
    /// `[hidden, hidden]`（out, in）
    pub fc_embedding: Vec<f32>,
    /// `[hidden, hidden]`（out, in）
    pub fc_hidden: Vec<f32>,
}

/// MTP 输入面：`(h [hc*hidden], e [hidden]) -> streams [hc*hidden]`。
pub fn mtp_front(
    h: &[f32],
    e: &[f32],
    hc: usize,
    hidden: usize,
    eps: f32,
    w: &MtpFrontWeights,
) -> Result<Vec<f32>, ModelError> {
    let width = hc * hidden;
    if hc == 0 || h.len() != width || e.len() != hidden {
        return Err(ModelError::Msg(format!(
            "Qwen4 MTP front: h={} e={}，期望 {width}/{hidden}",
            h.len(),
            e.len()
        )));
    }
    if w.norm_hidden.len() != width
        || w.norm_embedding.len() != hidden
        || w.fc_embedding.len() != hidden * hidden
        || w.fc_hidden.len() != hidden * hidden
    {
        return Err(ModelError::Msg("Qwen4 MTP front: 权重形状不符".into()));
    }
    // 逐 stream 的组 RMSNorm（1+w）；embedding 侧一条 norm 再广播到 hc 条。
    let hn = rms_norm_grouped(h, &w.norm_hidden, 1, width, hidden, eps)?;
    let en = rms_norm_grouped(e, &w.norm_embedding, 1, hidden, hidden, eps)?;
    let e_term = linear(&en, &w.fc_embedding, 1, hidden, hidden)?;
    let mut out = vec![0.0f32; width];
    for c in 0..hc {
        let hterm = linear(
            &hn[c * hidden..(c + 1) * hidden],
            &w.fc_hidden,
            1,
            hidden,
            hidden,
        )?;
        for i in 0..hidden {
            out[c * hidden + i] = e_term[i] + hterm[i];
        }
    }
    Ok(out)
}

/// **MTP 单步**（不含 attention 本体；`attn`/`ffn` 由调用方给，
/// 服务侧 `attn` = draft QSA、`ffn` = MoE+shared）。
///
/// 顺序 = llama.cpp `graph_mtp`：
/// `front → attn_mix → attn → combine → ffn_mix → ffn → combine → head_mix`。
pub fn mtp_layer(
    streams: &[f32],
    hc: usize,
    hidden: usize,
    lowrank: usize,
    eps: f32,
    attn_hc: &HyperWeights,
    mlp_hc: &HyperWeights,
    head_hc: &HyperWeights,
    attn: impl Fn(&[f32]) -> Result<Vec<f32>, ModelError>,
    ffn: impl Fn(&[f32]) -> Result<Vec<f32>, ModelError>,
) -> Result<Vec<f32>, ModelError> {
    let am = hyper_mix(streams, hc, hidden, lowrank, eps, attn_hc)?;
    let attn_out = attn(&am.mixed)?;
    let s1 = hyper_combine(streams, &attn_out, &am.injection, hc, hidden)?;
    let fm = hyper_mix(&s1, hc, hidden, lowrank, eps, mlp_hc)?;
    let ffn_out = ffn(&fm.mixed)?;
    let s2 = hyper_combine(&s1, &ffn_out, &fm.injection, hc, hidden)?;
    // 全局 head mixer：无 block_inject（`hyper_mix` 已按 None 返回 inject=1）。
    let hm = hyper_mix(&s2, hc, hidden, lowrank, eps, head_hc)?;
    Ok(hm.mixed)
}

fn expert_forward(
    x: &[f32],
    w: &MoeExpert,
    hidden: usize,
    inter: usize,
) -> Result<Vec<f32>, ModelError> {
    let gate = linear(x, &w.gate, 1, hidden, inter)?;
    let up = linear(x, &w.up, 1, hidden, inter)?;
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        act[i] = silu(gate[i]) * up[i];
    }
    linear(&act, &w.down, 1, inter, hidden)
}

/// 单 token MoE：router softmax → top-k 归一 → experts + shared。
pub fn moe_token(
    x: &[f32],
    hidden: usize,
    inter: usize,
    top_k: usize,
    w: &MoeWeights,
) -> Result<Vec<f32>, ModelError> {
    if x.len() != hidden || w.router.len() % hidden != 0 {
        return Err(ModelError::Msg(
            "Qwen4 ref MoE: 输入/router 形状不符".into(),
        ));
    }
    let num_experts = w.router.len() / hidden;
    if top_k == 0 || top_k > num_experts || w.experts.len() != num_experts {
        return Err(ModelError::Msg(format!(
            "Qwen4 ref MoE: top_k={top_k} experts={num_experts}/{}",
            w.experts.len()
        )));
    }
    let logits = linear(x, &w.router, 1, hidden, num_experts)?;
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut probs: Vec<(f32, usize)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| ((v - max).exp(), i))
        .collect();
    let sum: f32 = probs.iter().map(|(p, _)| *p).sum();
    for (p, _) in &mut probs {
        *p /= sum;
    }
    probs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top = &probs[..top_k];
    let norm: f32 = top.iter().map(|(p, _)| *p).sum();
    let mut out = vec![0.0f32; hidden];
    for (p, e) in top {
        let y = expert_forward(x, &w.experts[*e], hidden, inter)?;
        let weight = p / norm;
        for i in 0..hidden {
            out[i] = y[i].mul_add(weight, out[i]);
        }
    }
    let shared = expert_forward(x, &w.shared, hidden, inter)?;
    let gate = sigmoid(linear(x, &w.shared_gate, 1, hidden, 1)?[0]);
    for i in 0..hidden {
        out[i] += gate * shared[i];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_is_zero_centered_and_grouped() {
        let x = [1.0f32, 1.0, 2.0, 2.0];
        let w = [0.0f32; 4];
        let y = rms_norm_grouped(&x, &w, 1, 4, 2, 1e-6).unwrap();
        // group0: mean=1 => 1; group1: mean=4 => 2/2=1
        assert!((y[0] - 1.0).abs() < 1e-6);
        assert!((y[1] - 1.0).abs() < 1e-6);
        assert!((y[2] - 1.0).abs() < 1e-6);
        assert!((y[3] - 1.0).abs() < 1e-6);
        let w = [1.0f32; 4];
        let y = rms_norm_grouped(&x, &w, 1, 4, 2, 1e-6).unwrap();
        assert!((y[0] - 2.0).abs() < 1e-6, "1+w 是 2");
    }

    #[test]
    fn hyper_identity_path() {
        // hc=2, hidden=2, lowrank=2；down/up/block 全零 => gate=0.5, inject=1.0
        let hc = 2;
        let hidden = 2;
        let lowrank = 2;
        let width = hc * hidden;
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = HyperWeights {
            hc_norm: vec![0.0; width],
            down: vec![0.0; lowrank * width],
            up: vec![0.0; width * lowrank],
            block_inject: Some(vec![0.0; hc * width]),
        };
        let m = hyper_mix(&x, hc, hidden, lowrank, 1e-6, &w).unwrap();
        // norm 后 [1,2,3,4]（group=2 各自 mean 后：1,2,3,4 的 RMS 不为 1？
        // group0 mean=2.5 -> x*rsqrt(2.5) ≈ 0.632,1.265；不是 1/2。
        // 这里只验证 gate=0.5、inject=1 的线性关系：
        let xn = rms_norm_grouped(&x, &w.hc_norm, 1, width, hidden, 1e-6).unwrap();
        // 4 条 stream 的 gated mean：每条 gate=0.5，mixed[h] = mean_c(0.5*xn[c,h])
        assert!((m.mixed[0] - 0.25 * (xn[0] + xn[2])).abs() < 1e-6);
        assert!((m.mixed[1] - 0.25 * (xn[1] + xn[3])).abs() < 1e-6);
        assert_eq!(m.injection, vec![1.0, 1.0]);
        let combined = hyper_combine(&x, &[10.0, 20.0], &m.injection, hc, hidden).unwrap();
        assert_eq!(combined, vec![11.0, 22.0, 13.0, 24.0]);
    }

    #[test]
    fn moe_top1_and_shared() {
        let hidden = 2;
        let inter = 2;
        let expert = MoeExpert {
            gate: vec![1.0, 0.0, 0.0, 1.0],
            up: vec![1.0, 0.0, 0.0, 1.0],
            down: vec![1.0, 0.0, 0.0, 1.0],
        };
        let shared = MoeExpert {
            gate: vec![0.0; 4],
            up: vec![0.0; 4],
            down: vec![0.0; 4],
        };
        let w = MoeWeights {
            // expert0 logit 大，expert1 小
            router: vec![10.0, 10.0, -10.0, -10.0],
            shared_gate: vec![0.0; hidden],
            shared,
            experts: vec![expert.clone(), expert],
        };
        let got = moe_token(&[1.0, 2.0], hidden, inter, 1, &w).unwrap();
        // expert0: silu(1)*1, silu(2)*2；shared 全零；shared gate sigmoid(0)=0.5
        let want = [silu(1.0), silu(2.0) * 2.0];
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-6, "got {a} want {b}");
        }
    }

    #[test]
    fn mtp_front_splits_eh_proj_and_uses_w_off() {
        let (hc, hidden) = (2usize, 2usize);
        let width = hc * hidden;
        let h = [1.0f32, 2.0, 3.0, 4.0];
        let e = [5.0f32, 6.0];
        // norm 权重全 0 ⇒ ×(1+w) = ×1；fc_e=0、fc_h=I ⇒ streams_c = hnorm_c。
        let w = MtpFrontWeights {
            norm_hidden: vec![0.0; width],
            norm_embedding: vec![0.0; hidden],
            fc_embedding: vec![0.0; hidden * hidden],
            fc_hidden: vec![1.0, 0.0, 0.0, 1.0],
        };
        let got = mtp_front(&h, &e, hc, hidden, 1e-6, &w).unwrap();
        let hn = rms_norm_grouped(&h, &w.norm_hidden, 1, width, hidden, 1e-6).unwrap();
        for i in 0..width {
            assert!((got[i] - hn[i]).abs() < 1e-6, "got {:?} want {:?}", got, hn);
        }
        // 反过来：fc_e=I、fc_h=0 ⇒ 每条 stream 都等于广播的 enorm(e)。
        let w2 = MtpFrontWeights {
            fc_embedding: vec![1.0, 0.0, 0.0, 1.0],
            fc_hidden: vec![0.0; hidden * hidden],
            ..w
        };
        let got2 = mtp_front(&h, &e, hc, hidden, 1e-6, &w2).unwrap();
        let en = rms_norm_grouped(&e, &w2.norm_embedding, 1, hidden, hidden, 1e-6).unwrap();
        for c in 0..hc {
            for i in 0..hidden {
                assert!((got2[c * hidden + i] - en[i]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn mtp_layer_zero_blocks_are_identity_and_head_mix_is_gated_mean() {
        let (hc, hidden, lowrank) = (2usize, 2usize, 2usize);
        let width = hc * hidden;
        let streams = [1.0f32, 2.0, 3.0, 4.0];
        let zero_hc = HyperWeights {
            hc_norm: vec![0.0; width],
            down: vec![0.0; lowrank * width],
            up: vec![0.0; width * lowrank],
            block_inject: Some(vec![0.0; hc * width]),
        };
        let head_hc = HyperWeights {
            block_inject: None,
            ..zero_hc.clone()
        };
        let out = mtp_layer(
            &streams,
            hc,
            hidden,
            lowrank,
            1e-6,
            &zero_hc,
            &zero_hc,
            &head_hc,
            |_| Ok(vec![0.0; hidden]),
            |_| Ok(vec![0.0; hidden]),
        )
        .unwrap();
        // 与直接把 head_hc 用在同一 streams 上的 hyper_mix 同值。
        let want = hyper_mix(&streams, hc, hidden, lowrank, 1e-6, &head_hc).unwrap();
        assert_eq!(out, want.mixed);
    }

    #[test]
    fn mtp_front_rejects_bad_shapes() {
        let w = MtpFrontWeights {
            norm_hidden: vec![0.0; 4],
            norm_embedding: vec![0.0; 2],
            fc_embedding: vec![0.0; 4],
            fc_hidden: vec![0.0; 4],
        };
        // h 长度不足
        assert!(mtp_front(&[1.0, 2.0], &[1.0, 2.0], 2, 2, 1e-6, &w).is_err());
        // 权重缺一半
        let bad = MtpFrontWeights {
            fc_hidden: vec![0.0; 2],
            ..w
        };
        assert!(mtp_front(&[1.0, 2.0, 3.0, 4.0], &[1.0, 2.0], 2, 2, 1e-6, &bad).is_err());
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(rms_norm_grouped(&[1.0], &[1.0], 1, 2, 2, 1e-6).is_err());
        assert!(hyper_mix(
            &[1.0],
            2,
            2,
            2,
            1e-6,
            &HyperWeights {
                hc_norm: vec![0.0; 4],
                down: vec![0.0; 8],
                up: vec![0.0; 8],
                block_inject: None,
            }
        )
        .is_err());
    }
}
