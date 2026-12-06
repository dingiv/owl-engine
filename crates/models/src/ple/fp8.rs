//! FP8 E4M3FN 编解码(PLE host 表的存储格式)。
//!
//! 官方 `Qwen3.8-Flash-Next` checkpoint 的 PLE 表是 **BF16**
//! (320,001,536 行 × 160 维 = 102.4 GB);本机可用 RAM ~89 GB,必须量化。
//! FP8 表 = 51.2 GB,是 P2 的第一档目标。vLLM 的
//! `Qwen4ExpPLEFp8EmbeddingMethod` 用**一个 per-tensor scale**:
//! 表里存 E4M3 字节,查表后 `f32 = e4m3_to_f32(byte) * scale`。
//!
//! E4M3FN 语义(与 NVIDIA/Torch `float8_e4m3fn` 一致):
//! - 1 sign / 4 exp(bias 7)/ 3 mantissa;
//! - 无 inf;`0x7F`/`0xFF` = NaN;最大有限值 448(`0x7E`);
//! - exp=0 是 subnormal:`2^-6 × mant/8`(最小 2^-9)。
//!
//! 量化端用 **round-to-nearest-even**(与 vLLM/AWQ 的 `__float2int_rn`
//! 口径一致;`f32::round()` 是 half-away,不可用)。

use crate::contract::ModelError;

/// E4M3FN 字节 → f32。
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as f32;
    if exp == 0 {
        // subnormal(含 ±0)
        return sign * (mant / 8.0) * 2f32.powi(-6);
    }
    if exp == 15 && (bits & 0x07) == 0x07 {
        return f32::NAN;
    }
    sign * (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
}

/// f32 → E4M3FN 字节(饱和到 ±448;NaN → 0x7F;保留 -0)。
pub fn f32_to_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let sign = if value.is_sign_negative() { 0x80 } else { 0x00 };
    let a = value.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= 448.0 {
        return sign | 0x7E;
    }
    const MIN_NORMAL: f32 = 0.015625; // 2^-6
    const SUB_STEP: f32 = 0.001953125; // 2^-9
    if a < MIN_NORMAL {
        let q = (a / SUB_STEP).round_ties_even();
        if q >= 8.0 {
            return sign | 0x08;
        }
        return sign | (q as u8);
    }
    let e = a.log2().floor() as i32; // -6 ..= 8
    let mut mant = ((a / 2f32.powi(e) - 1.0) * 8.0).round_ties_even() as i32;
    let mut exp = e + 7;
    if mant == 8 {
        mant = 0;
        exp += 1;
    }
    if exp > 15 {
        return sign | 0x7E;
    }
    sign | ((exp as u8) << 3) | (mant as u8)
}

/// per-tensor 量化:`scale = max|x| / 448`(全零时 scale=1)。
///
/// 返回 `(fp8 bytes, scale)`;与 vLLM 的 `weight_scale` 同一口径。
pub fn quantize_per_tensor(values: &[f32]) -> (Vec<u8>, f32) {
    let max_abs = values.iter().fold(
        0f32,
        |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc },
    );
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 448.0 };
    let data = values.iter().map(|&v| f32_to_e4m3(v / scale)).collect();
    (data, scale)
}

/// 反量化一行(供 CPU 参考 / GPU 对拍)。
pub fn dequantize_row(data: &[u8], scale: f32) -> Result<Vec<f32>, ModelError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(ModelError::Msg(format!(
            "FP8: scale 必须是有限正数,得到 {scale}"
        )));
    }
    Ok(data.iter().map(|&b| e4m3_to_f32(b) * scale).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        for (v, bits) in [
            (0.0f32, 0x00u8),
            (-0.0, 0x80),
            (1.0, 0x38),
            (-2.0, 0xC0),
            (0.5, 0x30),
            (448.0, 0x7E),
            (0.001953125, 0x01),
            (-0.001953125, 0x81),
        ] {
            assert_eq!(f32_to_e4m3(v), bits, "encode {v}");
            let back = e4m3_to_f32(bits);
            if v == 0.0 {
                assert_eq!(back, v);
            } else {
                assert!((back - v).abs() <= v.abs() * 1e-3, "decode {bits:#04x}");
            }
        }
        assert!(e4m3_to_f32(0x7F).is_nan());
        assert!(e4m3_to_f32(0xFF).is_nan());
        assert_eq!(f32_to_e4m3(f32::NAN), 0x7F);
        assert_eq!(f32_to_e4m3(449.0), 0x7E);
    }

    #[test]
    fn roundtrip_bounded_by_step() {
        // 覆盖正规区 + 次正规区 + 饱和区;量化误差不超过半个 ULP。
        for i in -4000..=4000 {
            let v = i as f32 * 0.11;
            let bits = f32_to_e4m3(v);
            let back = e4m3_to_f32(bits);
            if back.is_nan() {
                panic!("unexpected NaN for {v}");
            }
            let tol = (v.abs() * 0.0625).max(0.001953125);
            assert!(
                (back - v).abs() <= tol,
                "v={v} bits={bits:#04x} back={back} tol={tol}"
            );
        }
    }

    #[test]
    fn per_tensor_quantize_preserves_shape_and_scale() {
        let values = [-1.0f32, -0.5, 0.0, 0.5, 1.0];
        let (data, scale) = quantize_per_tensor(&values);
        assert_eq!(data.len(), values.len());
        assert!((scale - 1.0 / 448.0).abs() < 1e-9);
        let back = dequantize_row(&data, scale).unwrap();
        for (a, b) in values.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-3);
        }
        let (zeros, s) = quantize_per_tensor(&[0.0, 0.0]);
        assert_eq!(s, 1.0);
        assert_eq!(zeros, vec![0, 0]);
    }

    #[test]
    fn rejects_bad_scale() {
        assert!(dequantize_row(&[0], 0.0).is_err());
        assert!(dequantize_row(&[0], f32::NAN).is_err());
        assert!(dequantize_row(&[0], -1.0).is_err());
    }
}
