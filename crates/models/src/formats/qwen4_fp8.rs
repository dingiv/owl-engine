//! Qwen4 block-FP8 权重的 CPU 参考解量化（2026-12-04）。
//!
//! 官方 FP8 档只量化 **routed experts**（以及 PLE 表）；每个 expert 权重是
//! `[out, in]` 的 E4M3 字节，配一张 `weight_scale_inv`：
//!
//! ```text
//! out = fp8_weight[r, c] * scale_inv[r/128, c/128]
//! ```
//!
//! `weight_scale_inv` 已是**反量化乘子**（不是除法），形状为
//! `[ceil(out/128), ceil(in/128)]`、行主序。本模块只做 host 参考；
//! GPU 侧的 W8A16 反量化 GEMM 以后单独实现。

use crate::contract::ModelError;
use crate::ple::fp8::e4m3_to_f32;

/// 把一个 block-scaled FP8 权重矩阵解成 f32（`[out, in]` 行主序）。
///
/// 这是 loader / 对拍门的唯一 CPU 真值；不做任何“猜 layout”的兜底：
/// 长度、shape、scale 数不匹配一律结构化拒。
pub fn dequant_block_fp8(
    weight: &[u8],
    scale_inv: &[f32],
    out_dim: usize,
    in_dim: usize,
    block: usize,
) -> Result<Vec<f32>, ModelError> {
    if out_dim == 0 || in_dim == 0 || block == 0 {
        return Err(ModelError::Msg("Qwen4 FP8: out/in/block 必须 > 0".into()));
    }
    let want_w = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| ModelError::Msg("Qwen4 FP8: 权重元素数溢出".into()))?;
    if weight.len() != want_w {
        return Err(ModelError::Msg(format!(
            "Qwen4 FP8: 权重长度 {} ≠ {out_dim}×{in_dim}={want_w}",
            weight.len()
        )));
    }
    let blocks_r = out_dim.div_ceil(block);
    let blocks_c = in_dim.div_ceil(block);
    let want_s = blocks_r
        .checked_mul(blocks_c)
        .ok_or_else(|| ModelError::Msg("Qwen4 FP8: scale 元素数溢出".into()))?;
    if scale_inv.len() != want_s {
        return Err(ModelError::Msg(format!(
            "Qwen4 FP8: scale 长度 {} ≠ {blocks_r}×{blocks_c}={want_s}",
            scale_inv.len()
        )));
    }
    let mut out = vec![0.0f32; want_w];
    for r in 0..out_dim {
        let sr = (r / block) * blocks_c;
        let wrow = r * in_dim;
        let srow = sr;
        for c in 0..in_dim {
            let s = scale_inv[srow + c / block];
            let v = e4m3_to_f32(weight[wrow + c]) * s;
            out[wrow + c] = v;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ple::fp8::f32_to_e4m3;

    #[test]
    fn dequant_matches_manual_blocks() {
        let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = w.iter().map(|&v| f32_to_e4m3(v)).collect();

        // block=2：scale 形状 [1, 2]（块列 0 覆盖 c=0,1；块列 1 覆盖 c=2）。
        let s = [0.5f32, 0.25];
        let got = dequant_block_fp8(&bytes, &s, 2, 3, 2).expect("dequant block2");
        let want = [
            1.0 * 0.5,
            2.0 * 0.5,
            3.0 * 0.25,
            4.0 * 0.5,
            5.0 * 0.5,
            6.0 * 0.25,
        ];
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() <= 1e-6, "block2 got {a} want {b}");
        }

        // block=1：每元素独立 scale，验证 scale 行主序索引。
        let s = [0.5f32, 0.25, 0.125, 0.0625, 0.03125, 0.015625];
        let got = dequant_block_fp8(&bytes, &s, 2, 3, 1).expect("dequant block1");
        let want: Vec<f32> = w.iter().zip(s.iter()).map(|(v, q)| v * q).collect();
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() <= 1e-6, "block1 got {a} want {b}");
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(dequant_block_fp8(&[0], &[1.0], 2, 2, 128).is_err());
        assert!(dequant_block_fp8(&[0, 0], &[], 2, 1, 128).is_err());
        assert!(dequant_block_fp8(&[0], &[1.0], 0, 1, 128).is_err());
    }
}
