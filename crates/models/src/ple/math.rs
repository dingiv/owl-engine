//! PLE 的融合数学:gated memory + dilated short conv(CPU 参考)。
//!
//! 对应 vLLM `common/ops/ple.py`:
//!
//! ```text
//! d = <RMSNorm(key_c), RMSNorm(hidden_c)> / sqrt(H)
//! g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
//! gated_c = g * value
//! conv_in_c = RMSNorm(gated_c)                  # 每 branch 独立
//! conv_out = SiLU(depthwise_conv(conv_in))      # kernel K, dilation=ngram_size
//! out = hidden + gated + conv_out
//! ```
//!
//! 注意 vLLM 的 `Qwen4ExpPLEGroupedNorm` 是**零中心**的:
//! `normalized * (1 + weight)`,不是 `× weight`。group_size = H,即每个
//! hyper-connection branch 独立归一化。
//!
//! 本模块用 f32 计算;vLLM 的 Triton 核在若干中间张量边界会先 round 到
//! BF16/FP16 再继续。P1 只对齐**数学值**(黄金向量用 float64 生成),
//! 逐位 dtype 对齐留给 P3 的 GPU 对拍门。

use crate::contract::ModelError;

/// 逐 branch RMSNorm:`out = x * rsqrt(mean(x²)+eps) * (1+w)`。
pub fn rms_norm_branch(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), ModelError> {
    if x.is_empty() || x.len() != weight.len() || x.len() != out.len() {
        return Err(ModelError::Msg(format!(
            "PLE norm: 长度不匹配 x={} w={} out={}",
            x.len(),
            weight.len(),
            out.len()
        )));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(ModelError::Msg(format!(
            "PLE norm: eps 必须是有限非负数,得到 {eps}"
        )));
    }
    let n = x.len() as f32;
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * (1.0 + weight[i]);
    }
    Ok(())
}

/// `ple_gate` 的两个输出(行优先,形状 `[T, hc*H]`)。
#[derive(Debug, Clone, PartialEq)]
pub struct PleGateOut {
    /// `g * value`,每个 branch 一份(同一 value)。
    pub gated: Vec<f32>,
    /// `RMSNorm(gated)`;short conv 的输入。
    pub conv_input: Vec<f32>,
}

/// 逐 branch 门控 + 归一化。
///
/// - `key`:`[T, hc*H]`(`key_proj` 输出);
/// - `value`:`[T, H]`(`value_proj` 输出;所有 branch 共享);
/// - `hidden`:`[T, hc*H]`(多流残差状态);
/// - `nk` / `nq` / `ncw`:`[hc*H]`(零中心 norm 权重)。
#[allow(clippy::too_many_arguments)]
pub fn ple_gate(
    key: &[f32],
    value: &[f32],
    hidden: &[f32],
    nk: &[f32],
    nq: &[f32],
    ncw: &[f32],
    hc: usize,
    h: usize,
    eps: f32,
) -> Result<PleGateOut, ModelError> {
    if hc == 0 || h == 0 {
        return Err(ModelError::Msg("PLE gate: hc/h 必须 > 0".into()));
    }
    let width = hc * h;
    if key.len() != hidden.len()
        || !key.len().is_multiple_of(width)
        || !value.len().is_multiple_of(h)
        || value.len() / h != key.len() / width
    {
        return Err(ModelError::Msg(format!(
            "PLE gate: 形状不匹配 key={} value={} hidden={} (hc={hc} h={h})",
            key.len(),
            value.len(),
            hidden.len()
        )));
    }
    if nk.len() != width || nq.len() != width || ncw.len() != width {
        return Err(ModelError::Msg(format!(
            "PLE gate: norm 权重长度应为 {width},得到 nk={} nq={} ncw={}",
            nk.len(),
            nq.len(),
            ncw.len()
        )));
    }
    let tokens = key.len() / width;
    let mut gated = vec![0f32; key.len()];
    let mut conv_input = vec![0f32; key.len()];
    let mut k_norm = vec![0f32; h];
    let mut q_norm = vec![0f32; h];
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();

    for t in 0..tokens {
        for branch in 0..hc {
            let off = branch * h;
            let row = t * width + off;
            let k = &key[row..row + h];
            let q = &hidden[row..row + h];
            rms_norm_branch(k, &nk[off..off + h], eps, &mut k_norm)?;
            rms_norm_branch(q, &nq[off..off + h], eps, &mut q_norm)?;
            let dot: f32 = k_norm.iter().zip(q_norm.iter()).map(|(a, b)| a * b).sum();
            let d = dot * inv_sqrt_h;
            let sign = if d < 0.0 {
                -1.0
            } else if d > 0.0 {
                1.0
            } else {
                0.0
            };
            let g = 1.0 / (1.0 + (-(sign * d.abs().max(1e-6).sqrt())).exp());
            let value_row = &value[t * h..(t + 1) * h];
            for j in 0..h {
                gated[row + j] = g * value_row[j];
            }
            rms_norm_branch(
                &gated[row..row + h],
                &ncw[off..off + h],
                eps,
                &mut conv_input[row..row + h],
            )?;
        }
    }
    Ok(PleGateOut { gated, conv_input })
}

/// 跨步 dilated depthwise short-conv 状态。
///
/// 状态布局 `[C, state_len]`(行主;`state[c*state_len + i]`),与 vLLM 的
/// `state[slot, window, channel]` 是同一组值的转置。`state_len =
/// (kernel-1) * dilation`;decode 时最后一 tap 读当前 token,其余读状态。
#[derive(Debug, Clone)]
pub struct DilatedConvState {
    channels: usize,
    kernel: usize,
    dilation: usize,
    state: Vec<f32>,
}

impl DilatedConvState {
    /// 零状态。
    pub fn new(channels: usize, kernel: usize, dilation: usize) -> Result<Self, ModelError> {
        if channels == 0 || kernel == 0 || dilation == 0 {
            return Err(ModelError::Msg(format!(
                "PLE conv: channels/kernel/dilation 必须 > 0,得到 {channels}/{kernel}/{dilation}"
            )));
        }
        let state_len = (kernel - 1)
            .checked_mul(dilation)
            .ok_or_else(|| ModelError::Msg("PLE conv: state_len 溢出".into()))?;
        Ok(Self {
            channels,
            kernel,
            dilation,
            state: vec![0f32; channels * state_len],
        })
    }

    /// 从既有状态构造(会话恢复;`state` 行主 `[C, state_len]`)。
    pub fn with_state(
        channels: usize,
        kernel: usize,
        dilation: usize,
        state: Vec<f32>,
    ) -> Result<Self, ModelError> {
        let mut s = Self::new(channels, kernel, dilation)?;
        if state.len() != s.state.len() {
            return Err(ModelError::Msg(format!(
                "PLE conv: 状态长度 {} ≠ channels({channels}) × state_len({})",
                state.len(),
                s.state_len()
            )));
        }
        s.state = state;
        Ok(s)
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn kernel(&self) -> usize {
        self.kernel
    }

    pub fn dilation(&self) -> usize {
        self.dilation
    }

    pub fn state_len(&self) -> usize {
        self.state.len() / self.channels
    }

    pub fn state(&self) -> &[f32] {
        &self.state
    }

    /// 单步(decode T=1):返回 SiLU(conv) `[C]`,并原地推进状态。
    pub fn step(&mut self, x: &[f32], weight: &[f32]) -> Result<Vec<f32>, ModelError> {
        if x.len() != self.channels {
            return Err(ModelError::Msg(format!(
                "PLE conv: x 长度 {} ≠ channels {}",
                x.len(),
                self.channels
            )));
        }
        self.check_weight(weight)?;
        let state_len = self.state_len();
        let mut out = vec![0f32; self.channels];
        for (c, &x_c) in x.iter().enumerate() {
            let mut acc = 0f32;
            for k in 0..self.kernel {
                let tap = k * self.dilation;
                let value = if tap < state_len {
                    self.state[c * state_len + tap]
                } else {
                    // 单 token 步:唯一输入 tap 就是当前 token。
                    x_c
                };
                acc += weight[c * self.kernel + k] * value;
            }
            out[c] = acc * (1.0 / (1.0 + (-acc).exp()));
        }
        if state_len > 0 {
            // 左移一格,尾部追加当前输入。
            for (c, &xc) in x.iter().enumerate().take(self.channels) {
                let base = c * state_len;
                self.state.copy_within(base + 1..base + state_len, base);
                self.state[base + state_len - 1] = xc;
            }
        }
        Ok(out)
    }

    /// 一个 chunk(prefill / verify):`x` 行主 `[t, C]`,返回 `[t, C]`。
    pub fn prefill(&mut self, x: &[f32], t: usize, weight: &[f32]) -> Result<Vec<f32>, ModelError> {
        let want = t
            .checked_mul(self.channels)
            .ok_or_else(|| ModelError::Msg("PLE conv: t × channels 溢出".into()))?;
        if x.len() != want {
            return Err(ModelError::Msg(format!(
                "PLE conv: x 长度 {} ≠ t({t}) × channels({}) = {want}",
                x.len(),
                self.channels
            )));
        }
        self.check_weight(weight)?;
        let state_len = self.state_len();
        let mut out = vec![0f32; want];
        for j in 0..t {
            for c in 0..self.channels {
                let mut acc = 0f32;
                for k in 0..self.kernel {
                    let h = j + k * self.dilation;
                    let value = if h < state_len {
                        self.state[c * state_len + h]
                    } else {
                        x[(h - state_len) * self.channels + c]
                    };
                    acc += weight[c * self.kernel + k] * value;
                }
                out[j * self.channels + c] = acc * (1.0 / (1.0 + (-acc).exp()));
            }
        }
        if state_len > 0 {
            // 状态 = (旧状态 ++ 本 chunk) 的最后 state_len 个 token。
            for c in 0..self.channels {
                let dst = c * state_len;
                if t >= state_len {
                    for i in 0..state_len {
                        self.state[dst + i] = x[(t - state_len + i) * self.channels + c];
                    }
                } else {
                    // 先搬旧状态的尾部 (state_len - t) 个,再接本 chunk。
                    for i in 0..(state_len - t) {
                        self.state[dst + i] = self.state[c * state_len + t + i];
                    }
                    for i in 0..t {
                        self.state[dst + state_len - t + i] = x[i * self.channels + c];
                    }
                }
            }
        }
        Ok(out)
    }

    fn check_weight(&self, weight: &[f32]) -> Result<(), ModelError> {
        if weight.len() != self.channels * self.kernel {
            return Err(ModelError::Msg(format!(
                "PLE conv: weight 长度 {} ≠ channels({}) × kernel({})",
                weight.len(),
                self.channels,
                self.kernel
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn golden() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ple_golden.json"
        )))
        .expect("golden json")
    }

    fn f32s(v: &Value) -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    fn f32s2(v: &Value) -> Vec<Vec<f32>> {
        v.as_array().unwrap().iter().map(f32s).collect()
    }

    fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: len");
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{what}[{i}]: got {a} want {b}"
            );
        }
    }

    #[test]
    fn rms_norm_uses_zero_centered_weight() {
        let mut out = [0f32; 2];
        rms_norm_branch(&[1.0, 1.0], &[1.0, -0.5], 0.0, &mut out).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn gate_matches_golden() {
        let g = golden();
        let c = &g["gate"];
        let hc = c["HC"].as_u64().unwrap() as usize;
        let h = c["H"].as_u64().unwrap() as usize;
        let eps = c["eps"].as_f64().unwrap() as f32;
        let key = f32s2(&c["key"]);
        let value = f32s2(&c["value"]);
        let hidden = f32s2(&c["hidden"]);
        let flat = |rows: &[Vec<f32>]| -> Vec<f32> { rows.iter().flatten().copied().collect() };
        let out = ple_gate(
            &flat(&key),
            &flat(&value),
            &flat(&hidden),
            &f32s(&c["nk"]),
            &f32s(&c["nq"]),
            &f32s(&c["ncw"]),
            hc,
            h,
            eps,
        )
        .unwrap();
        let want_gated = flat(&f32s2(&c["expected_gated"]));
        let want_normed = flat(&f32s2(&c["expected_normed"]));
        close(&out.gated, &want_gated, 1e-5, "gated");
        close(&out.conv_input, &want_normed, 1e-5, "normed");
    }

    #[test]
    fn conv_matches_golden_and_state() {
        let g = golden();
        let c = &g["conv"];
        let ch = c["C"].as_u64().unwrap() as usize;
        let k = c["K"].as_u64().unwrap() as usize;
        let dil = c["DIL"].as_u64().unwrap() as usize;
        let t = c["T"].as_u64().unwrap() as usize;
        let state = f32s2(&c["state"]).into_iter().flatten().collect::<Vec<_>>();
        let x2 = f32s2(&c["x"]);
        let x = x2.iter().flatten().copied().collect::<Vec<_>>();
        let w2 = f32s2(&c["w"]);
        let w = w2.iter().flatten().copied().collect::<Vec<_>>();
        let want = f32s2(&c["expected"])
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        let want_state = f32s2(&c["state_after"])
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        let mut conv = DilatedConvState::with_state(ch, k, dil, state).unwrap();
        let got = conv.prefill(&x, t, &w).unwrap();
        close(&got, &want, 1e-5, "conv");
        close(conv.state(), &want_state, 1e-5, "state");
    }

    #[test]
    fn step_by_step_equals_prefill() {
        let g = golden();
        let c = &g["conv"];
        let ch = c["C"].as_u64().unwrap() as usize;
        let k = c["K"].as_u64().unwrap() as usize;
        let dil = c["DIL"].as_u64().unwrap() as usize;
        let state = f32s2(&c["state"]).into_iter().flatten().collect::<Vec<_>>();
        let x = f32s2(&c["x"]);
        let w = f32s2(&c["w"]).into_iter().flatten().collect::<Vec<_>>();
        let mut conv = DilatedConvState::with_state(ch, k, dil, state.clone()).unwrap();
        let mut got = Vec::new();
        for row in &x {
            got.extend(conv.step(row, &w).unwrap());
        }
        let want = f32s2(&c["expected"])
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        close(&got, &want, 1e-5, "stepwise");
        let want_state = f32s2(&c["state_after"])
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        close(conv.state(), &want_state, 1e-5, "stepwise state");
        assert_eq!(conv.state_len(), (k - 1) * dil);
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(DilatedConvState::new(0, 4, 3).is_err());
        let mut conv = DilatedConvState::new(2, 4, 3).unwrap();
        assert!(conv.step(&[0.0], &[0.0; 8]).is_err());
        assert!(conv.step(&[0.0; 2], &[0.0; 7]).is_err());
        assert!(DilatedConvState::with_state(2, 4, 3, vec![0.0; 3]).is_err());
        assert!(ple_gate(
            &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0; 3], &[0.0; 4], &[0.0; 4], 2, 2, 1e-6
        )
        .is_err());
    }
}
