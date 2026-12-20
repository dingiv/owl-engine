//! F16 small-m 张量核 GEMM 门（BN32/BK64/G4）。
//! 对拍 CPU f32 参考；覆盖 tokens=1/6/8、rows 非 32 对齐（尾部谓词）、cols=512。
#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;
use owl_kernels::device::Exec;

fn lcg_f16(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0).to_bits()
        })
        .collect()
}
fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[owl_test(gpu)]
fn f16_smallm_matches_cpu_reference() {
    use owl_kernels::contract::LaunchVal;
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let (rows, cols) = (70usize, 512usize);
    let w_h = lcg_f16(rows * cols, 401);
    let w = res.upload(&f16s(&w_h));
    let (pw, _) = (res.ptr(w.id), ());
    let src = <owl_kernels::ops::elems::GemmF16SmallmF16 as owl_kernels::spec::KernelSpec>::SRC;
    for &tok in &[1usize, 6, 8] {
        let x_h = lcg_f16(tok * cols, 409 + tok as u32);
        let x = res.upload(&f16s(&x_h));
        let y = res.zeros(tok * rows * 2);
        let (px, py) = (res.ptr(x.id), res.ptr(y.id));
        let pick = owl_kernels::driver::elems::gemm_f16_smallm_f16(&[tok, rows, cols]);
        let _ = owl_macros::launch_aot!(&mut res, exec, "owl_gemm_f16_smallm_f16", src, pick, [
            LaunchVal::Ptr(px), LaunchVal::Ptr(pw), LaunchVal::Ptr(py),
            LaunchVal::I32(tok as i32), LaunchVal::I32(cols as i32), LaunchVal::I32(rows as i32)]);
        let got = res.take_u16(y.id);
        let mut mref = 0f32;
        let mut mdiff = 0f32;
        for t in 0..tok {
            for r in 0..rows {
                let mut acc = 0f32;
                for k in 0..cols {
                    acc += f16_to_f32(w_h[r * cols + k]) * f16_to_f32(x_h[t * cols + k]);
                }
                let g = f16_to_f32(got[t * rows + r]);
                mref = mref.max(acc.abs());
                mdiff = mdiff.max((g - acc).abs());
            }
        }
        let rel = mdiff / mref.max(1e-30);
        assert!(rel < 2e-3, "F16 smallm tok={tok}: rel={rel:.3e}");
    }
}
