//! **FP8（e4m3）块缩放 W8A16 GEMM 门**（2026-12-04）
//!
//! 判据（Qwen4 expert 权重形态 = `weight` e4m3 + 128×128 `weight_scale_inv`）：
//!
//! 1. **数值门**：tokens=37（残行）/ rows=256（2 个 r-block）/ cols=512
//!    （4 个 k-block）—— 对 CPU f32 参考（逐元素 `e4m3 × block scale`）
//!    有限容差；scale **逐块不同** ⇒ 证明取的是 `(r/128, k/128)` 而不是
//!    某个常量 / per-row。
//! 2. **M 分块门**：tokens=64 ≡ 两次 tokens=32（逐位相等；grid.y 的 M 边界
//!    不串行）。
//! 3. **越界门**：tokens=5 时 5..63 行必须是预灌的 NaN（核不许写出去）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels --features device \
//!   --test gemm_f8w_a16_tc_mt -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use owl_kernels::device::Exec;

const ROWS: usize = 256;
const COLS: usize = 512;
const NKB: usize = COLS / 128;

/// e4m3 位模式 → f32（与核对拍用的**独立**实现；含 subnormal 与 NaN）。
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else if e == 15 && (b & 0x7) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// 线性正规 density FP8 解码（`encode_fp8_linear` 同式；dense block-FP8 用）。
fn e4m3_lin_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
}

/// 生成 e4m3 字节：多数落在 2^-3..2^4，掺 subnormal 与大值（覆盖三支转换）。
fn lcg_f8(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            let pick = (x >> 24) % 100;
            let sign = ((x >> 16) & 1) as u8;
            let m = ((x >> 8) & 0x7) as u8;
            let e = if pick < 85 {
                4 + ((x >> 4) % 8) as u8 // 2^-3 .. 2^4
            } else if pick < 95 {
                0 // subnormal
            } else {
                15 // 大值（m<7 ⇒ 非 NaN）
            };
            // 0x7F/0xFF 是 e4m3 的 NaN ⇒ 合成数据里必须避掉（否则参考与
            // 核输出都是 NaN，`f32::max` 会把整行比较静默吞掉）。
            let m = if e == 15 && m == 7 { 6 } else { m };
            (sign << 7) | (e << 3) | m
        })
        .collect()
}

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

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// 非均匀块缩放：r-block 与 k-block 两个下标都参与 ⇒ 取错下标必被数值门抓。
fn scales() -> Vec<f32> {
    let nrb = ROWS.div_ceil(128);
    let mut s = Vec::with_capacity(nrb * NKB);
    for rb in 0..nrb {
        for kb in 0..NKB {
            s.push(0.001 * (1.0 + 0.37 * rb as f32 + 0.11 * kb as f32));
        }
    }
    s
}

/// 生产同一条发射路（样板由 `launch_aot!` 收口；本探针要逐位对拍 ⇒ 同步变体）。
fn fire(res: &mut TestRes, exec: &mut Exec, tokens: usize, ptrs: [u64; 4]) {
    use owl_kernels::contract::LaunchVal;
    let src = <owl_kernels::ops::elems::GemmF8wA16TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
    owl_macros::launch_aot!(
        res,
        exec,
        "owl_gemm_f8w_a16_tc_mt_f16",
        src,
        owl_kernels::driver::elems::gemm_f8w_a16_tc_mt_f16(ROWS, COLS, tokens),
        [
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::Ptr(ptrs[2]),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tokens as i32),
            LaunchVal::I32(NKB as i32),
            LaunchVal::Ptr(ptrs[3]),
        ]
    );
}

/// 门 1：逐元素 `e4m3 × block scale × x` 的 f32 参考。
#[owl_test(gpu)]
fn f8w_matches_cpu_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let tok: usize = 37;
    let w_h = lcg_f8(ROWS * COLS, 41);
    let s_h = scales();
    let x_h = lcg_f16(tok * COLS, 43);

    let w = res.upload(&w_h);
    let s = res.upload(&f32s(&s_h));
    let x = res.upload(&f16s(&x_h));
    let y = res.zeros(64 * ROWS * 2);

    let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
    fire(&mut res, &mut exec, tok, [pw, ps, px, py]);

    let got = res.take_u16(y.id);

    // CPU f32 参考（不做任何量化近似：e4m3 解码 + 块缩放 + f16 激活）
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for t in 0..tok {
        for r in 0..ROWS {
            let mut acc = 0f32;
            for k in 0..COLS {
                let wv = e4m3_to_f32(w_h[r * COLS + k]) * s_h[(r / 128) * NKB + k / 128];
                acc += wv * f16_to_f32(x_h[t * COLS + k]);
            }
            let g = f16_to_f32(got[t * ROWS + r]);
            max_ref = max_ref.max(acc.abs());
            max_diff = max_diff.max((g - acc).abs());
        }
    }
    let rel = max_diff / max_ref.max(1e-30);
    println!(
        "[f8w] tok={tok} rows={ROWS} cols={COLS}: max|ref|={max_ref:.4e} \
         max|Δ|={max_diff:.4e} rel={rel:.3e}"
    );
    assert!(
        rel < 2e-3,
        "FP8 W8A16 相对误差 {rel:.3e} 超门（f16 激活 + f16 落盘的理论量级 ~5e-4）"
    );
}

/// 门 2：tokens=64 ≡ 两次 tokens=32（M 分块边界不串行，逐位）。
#[owl_test(gpu)]
fn f8w_m_tiles_are_bitwise_independent() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let w = res.upload(&lcg_f8(ROWS * COLS, 47));
    let s = res.upload(&f32s(&scales()));
    let x_h = lcg_f16(64 * COLS, 53);
    let x = res.upload(&f16s(&x_h));
    let x0 = res.upload(&f16s(&x_h[..32 * COLS]));
    let x1 = res.upload(&f16s(&x_h[32 * COLS..]));

    let y64 = res.zeros(64 * ROWS * 2);
    let y0 = res.zeros(32 * ROWS * 2);
    let y1 = res.zeros(32 * ROWS * 2);

    let (pw, ps) = (res.ptr(w.id), res.ptr(s.id));
    let (p64, p0, p1) = (res.ptr(x.id), res.ptr(x0.id), res.ptr(x1.id));
    let (py64, py0, py1) = (res.ptr(y64.id), res.ptr(y0.id), res.ptr(y1.id));
    fire(&mut res, &mut exec, 64, [pw, ps, p64, py64]);
    fire(&mut res, &mut exec, 32, [pw, ps, p0, py0]);
    fire(&mut res, &mut exec, 32, [pw, ps, p1, py1]);

    let (a64, a0, a1) = (
        res.take_u16(y64.id),
        res.take_u16(y0.id),
        res.take_u16(y1.id),
    );
    let ne_lo = a64[..32 * ROWS]
        .iter()
        .zip(&a0)
        .filter(|(x, y)| x != y)
        .count();
    let ne_hi = a64[32 * ROWS..]
        .iter()
        .zip(&a1)
        .filter(|(x, y)| x != y)
        .count();
    println!("[f8w] tok64 vs 2×tok32: 不等 lo={ne_lo} hi={ne_hi}");
    assert_eq!(ne_lo, 0, "tok64 的上 32 行必须与独立 tok32 逐位相同");
    assert_eq!(ne_hi, 0, "tok64 的下 32 行必须与独立 tok32 逐位相同");
}

/// 门 3：tokens=5（< BM=64）—— 5..63 行不许被写（预灌 NaN 哨兵）。
#[owl_test(gpu)]
fn f8w_does_not_write_past_tokens() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let tok: usize = 5;
    let w = res.upload(&lcg_f8(ROWS * COLS, 59));
    let s = res.upload(&f32s(&scales()));
    let x = res.upload(&f16s(&lcg_f16(tok * COLS, 61)));

    // 整块灌 f16 NaN（0x7E00）⇒ 任何越界写都会当场暴露。
    let n_out = 64 * ROWS * 2;
    let mut yy = vec![0u8; n_out];
    for i in (0..n_out).step_by(2) {
        yy[i] = 0x00;
        yy[i + 1] = 0x7E;
    }
    let y = res.upload(&yy);

    let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
    fire(&mut res, &mut exec, tok, [pw, ps, px, py]);

    let out = res.take_u16(y.id);
    let tail_nan = out[tok * ROWS..]
        .iter()
        .all(|b| *b == 0x7E00 || *b == 0xFE00);
    let head_nan = out[..tok * ROWS]
        .iter()
        .filter(|b| **b == 0x7E00 || **b == 0xFE00)
        .count();
    println!("[f8w] tok={tok}: 尾部 NaN 保持={tail_nan} 头部 NaN 数={head_nan}");
    assert!(tail_nan, "tokens 之后的行必须保持未写（毒值）");
    assert_eq!(head_nan, 0, "有效 token 行必须被真实写入");
}

/// 门 4：**decode 形态 GEMV**（tokens=1 与 3）与同一 CPU 参考对拍。
#[owl_test(gpu)]
fn f8w_gemv_matches_cpu_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    for tok in [1usize, 3] {
        let w_h = lcg_f8(ROWS * COLS, 79);
        let s_h = scales();
        let x_h = lcg_f16(tok * COLS, 83);

        let w = res.upload(&w_h);
        let s = res.upload(&f32s(&s_h));
        let x = res.upload(&f16s(&x_h));
        let y = res.zeros(tok * ROWS * 2);

        let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
        use owl_kernels::contract::LaunchVal;
        let src = <owl_kernels::ops::elems::GemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
        // 这一档 pick 的 smem 非 0（正好验证宏传 smem 的修复）
        let _ = owl_macros::launch_aot!(
            &mut res,
            exec,
            "owl_gemv_f8w_f16",
            src,
            owl_kernels::driver::elems::gemv_f8w_f16(ROWS, COLS, tok),
            [
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(ps),
                LaunchVal::Ptr(px),
                LaunchVal::I32(ROWS as i32),
                LaunchVal::I32(COLS as i32),
                LaunchVal::I32(tok as i32),
                LaunchVal::I32(NKB as i32),
                LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(COLS) as i32),
                LaunchVal::Ptr(py),
            ]
        );
        let got = res.take_u16(y.id);

        let mut max_ref = 0f32;
        let mut max_diff = 0f32;
        for t in 0..tok {
            for r in 0..ROWS {
                let mut acc = 0f32;
                for k in 0..COLS {
                    let wv = e4m3_to_f32(w_h[r * COLS + k]) * s_h[(r / 128) * NKB + k / 128];
                    acc += wv * f16_to_f32(x_h[t * COLS + k]);
                }
                let g = f16_to_f32(got[t * ROWS + r]);
                max_ref = max_ref.max(acc.abs());
                max_diff = max_diff.max((g - acc).abs());
            }
        }
        let rel = max_diff / max_ref.max(1e-30);
        println!(
            "[f8w-gemv] tok={tok}: max|ref|={max_ref:.4e} max|Δ|={max_diff:.4e} rel={rel:.3e}"
        );
        assert!(rel < 2e-3, "GEMV 相对误差 {rel:.3e} 超门");
    }
}

/// 门 5：**GEMV-multi（2..=8 token 共用权重读）** 与 CPU 参考对拍 + 与
/// 逐 token 单发 GEMV 同阶（防块缩放/pad 寻址错）。
#[owl_test(gpu)]
fn f8w_gemv_multi_matches_cpu_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let tok: usize = 5;
    let w_h = lcg_f8(ROWS * COLS, 91);
    let s_h = scales();
    let x_h = lcg_f16(tok * COLS, 97);
    let w = res.upload(&w_h);
    let s = res.upload(&f32s(&s_h));
    let x = res.upload(&f16s(&x_h));
    let y = res.zeros(tok * ROWS * 2);
    let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
    use owl_kernels::contract::LaunchVal;
    let src = <owl_kernels::ops::elems::GemvF8wF16Multi as owl_kernels::spec::KernelSpec>::SRC;
    let _ = owl_macros::launch_aot!(
        &mut res,
        exec,
        "owl_gemv_f8w_f16_multi",
        src,
        owl_kernels::driver::elems::gemv_f8w_f16_multi(ROWS, COLS, tok),
        [
            LaunchVal::Ptr(pw),
            LaunchVal::Ptr(ps),
            LaunchVal::Ptr(px),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tok as i32),
            LaunchVal::I32(NKB as i32),
            LaunchVal::Ptr(py),
        ]
    );
    let got = res.take_u16(y.id);
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for t in 0..tok {
        for r in 0..ROWS {
            let mut acc = 0f32;
            for k in 0..COLS {
                let wv = e4m3_lin_to_f32(w_h[r * COLS + k]) * s_h[(r / 128) * NKB + k / 128];
                acc += wv * f16_to_f32(x_h[t * COLS + k]);
            }
            let g = f16_to_f32(got[t * ROWS + r]);
            max_ref = max_ref.max(acc.abs());
            max_diff = max_diff.max((g - acc).abs());
        }
    }
    let rel = max_diff / max_ref.max(1e-30);
    println!("[f8w-gemv-multi] tok={tok}: max|ref|={max_ref:.4e} max|Δ|={max_diff:.4e} rel={rel:.3e}");
    assert!(rel < 2e-3, "GEMV-multi 相对误差 {rel:.3e} 超门");
}

/// 门 6：小 m 张量核（tokens 1..=8，BN32/Ksplit4）与 CPU 参考对拍。
#[owl_test(gpu)]
fn f8w_smallm_matches_cpu_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let tok: usize = 5;
    let w_h = lcg_f8(ROWS * COLS, 191);
    let s_h = scales();
    let x_h = lcg_f16(tok * COLS, 197);
    let w = res.upload(&w_h);
    let s = res.upload(&f32s(&s_h));
    let x = res.upload(&f16s(&x_h));
    let y = res.zeros(tok * ROWS * 2);
    let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
    use owl_kernels::contract::LaunchVal;
    let src = <owl_kernels::ops::elems::GemmF8wA16TcSmallmF16 as owl_kernels::spec::KernelSpec>::SRC;
    let _ = owl_macros::launch_aot!(
        &mut res,
        exec,
        "owl_gemm_f8w_a16_tc_smallm_f16",
        src,
        owl_kernels::driver::elems::gemm_f8w_a16_tc_smallm_f16(ROWS, COLS, tok),
        [
            LaunchVal::Ptr(pw),
            LaunchVal::Ptr(ps),
            LaunchVal::Ptr(px),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tok as i32),
            LaunchVal::I32(NKB as i32),
            LaunchVal::Ptr(py),
        ]
    );
    let got = res.take_u16(y.id);
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for t in 0..tok {
        for r in 0..ROWS {
            let mut acc = 0f32;
            for k in 0..COLS {
                let wv = e4m3_lin_to_f32(w_h[r * COLS + k]) * s_h[(r / 128) * NKB + k / 128];
                acc += wv * f16_to_f32(x_h[t * COLS + k]);
            }
            let g = f16_to_f32(got[t * ROWS + r]);
            max_ref = max_ref.max(acc.abs());
            max_diff = max_diff.max((g - acc).abs());
        }
    }
    let rel = max_diff / max_ref.max(1e-30);
    println!("[f8w-smallm] tok={tok}: max|ref|={max_ref:.4e} max|Δ|={max_diff:.4e} rel={rel:.3e}");
    assert!(rel < 2e-3, "FP8 smallm 相对误差 {rel:.3e} 超门");
}


/// 线性正规编码的 dense MT/GEMV 入口（production prefill/decode m=1）对拍。
#[owl_test(gpu)]
fn f8w_lin_mt_and_gemv_match_cpu_reference() {
    use owl_kernels::contract::LaunchVal;
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let w_h = lcg_f8(ROWS * COLS, 211);
    let s_h = scales();
    let w = res.upload(&w_h);
    let s = res.upload(&f32s(&s_h));
    let src = <owl_kernels::ops::elems::GemmF8wLinA16TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
    // mt lin (tokens=5)
    let tok: usize = 5;
    let x_h = lcg_f16(tok * COLS, 223);
    let x = res.upload(&f16s(&x_h));
    let y = res.zeros(tok * ROWS * 2);
    let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
    let pick = owl_kernels::driver::elems::gemm_f8w_lin_a16_tc_mt_f16(ROWS, COLS, tok);
    let _ = owl_macros::launch_aot!(&mut res, exec, pick.name, src, pick, [
        LaunchVal::Ptr(pw), LaunchVal::Ptr(ps), LaunchVal::Ptr(px),
        LaunchVal::I32(ROWS as i32), LaunchVal::I32(COLS as i32),
        LaunchVal::I32(tok as i32), LaunchVal::I32(NKB as i32), LaunchVal::Ptr(py)]);
    let got = res.take_u16(y.id);
    let mut mref = 0f32; let mut mdiff = 0f32;
    for t in 0..tok { for r in 0..ROWS {
        let mut acc = 0f32;
        for k in 0..COLS {
            acc += e4m3_lin_to_f32(w_h[r*COLS+k]) * s_h[(r/128)*NKB + k/128] * f16_to_f32(x_h[t*COLS+k]);
        }
        let g = f16_to_f32(got[t*ROWS+r]);
        mref = mref.max(acc.abs()); mdiff = mdiff.max((g-acc).abs());
    }}
    assert!(mdiff / mref.max(1e-30) < 2e-3, "lin MT 误差超门");
    // gemv lin (token=1)
    let x1 = res.upload(&f16s(&x_h[..COLS]));
    let y1 = res.zeros(ROWS * 2);
    let (px1, py1) = (res.ptr(x1.id), res.ptr(y1.id));
    let srcg = <owl_kernels::ops::elems::GemvF8wLinF16 as owl_kernels::spec::KernelSpec>::SRC;
    let pickg = owl_kernels::driver::elems::gemv_f8w_lin_f16(ROWS, COLS, 1);
    let _ = owl_macros::launch_aot!(&mut res, exec, pickg.name, srcg, pickg, [
        LaunchVal::Ptr(pw), LaunchVal::Ptr(ps), LaunchVal::Ptr(px1),
        LaunchVal::I32(ROWS as i32), LaunchVal::I32(COLS as i32),
        LaunchVal::I32(1), LaunchVal::I32(NKB as i32),
        LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(COLS) as i32), LaunchVal::Ptr(py1)]);
    let got1 = res.take_u16(y1.id);
    let mut mref1 = 0f32; let mut mdiff1 = 0f32;
    for r in 0..ROWS {
        let mut acc = 0f32;
        for k in 0..COLS {
            acc += e4m3_lin_to_f32(w_h[r*COLS+k]) * s_h[(r/128)*NKB + k/128] * f16_to_f32(x_h[k]);
        }
        let g = f16_to_f32(got1[r]);
        mref1 = mref1.max(acc.abs()); mdiff1 = mdiff1.max((g-acc).abs());
    }
    assert!(mdiff1 / mref1.max(1e-30) < 2e-3, "lin GEMV 误差超门");
}

/// smallm 几何分档（b8 / g8）与 CPU 参考对拍 + pick 名分派。
#[owl_test(gpu)]
fn f8w_smallm_dispatch_variants_match_cpu_reference() {
    use owl_kernels::contract::LaunchVal;
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let tok = 5usize;
    for (rows, cols, want) in [
        (512usize, 1024usize, "owl_gemm_f8w_a16_tc_smallm_f16_b8"),
        (1152, 1024, "owl_gemm_f8w_a16_tc_smallm_f16_g8"),
        (2304, 1024, "owl_gemm_f8w_a16_tc_smallm_f16"),
    ] {
        let nkb = cols / 128;
        let w_h = lcg_f8(rows * cols, 307);
        let x_h = lcg_f16(tok * cols, 311);
        let s_h: Vec<f32> = vec![0.001; rows.div_ceil(128) * nkb];
        let w = res.upload(&w_h);
        let s = res.upload(&f32s(&s_h));
        let x = res.upload(&f16s(&x_h));
        let y = res.zeros(tok * rows * 2);
        let (pw, ps, px, py) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id), res.ptr(y.id));
        let pick = owl_kernels::driver::elems::gemm_f8w_a16_tc_smallm_f16(rows, cols, tok);
        assert_eq!(pick.name, want);
        let src = <owl_kernels::ops::elems::GemmF8wA16TcSmallmF16 as owl_kernels::spec::KernelSpec>::SRC;
        let _ = owl_macros::launch_aot!(&mut res, exec, pick.name, src, pick, [
            LaunchVal::Ptr(pw), LaunchVal::Ptr(ps), LaunchVal::Ptr(px),
            LaunchVal::I32(rows as i32), LaunchVal::I32(cols as i32),
            LaunchVal::I32(tok as i32), LaunchVal::I32(nkb as i32), LaunchVal::Ptr(py)]);
        let got = res.take_u16(y.id);
        let mut mref = 0f32; let mut mdiff = 0f32;
        for t in 0..tok { for r in 0..rows {
            let mut acc = 0f32;
            for k in 0..cols {
                acc += e4m3_lin_to_f32(w_h[r*cols+k]) * s_h[(r/128)*nkb + k/128] * f16_to_f32(x_h[t*cols+k]);
            }
            let g = f16_to_f32(got[t*rows+r]);
            mref = mref.max(acc.abs()); mdiff = mdiff.max((g-acc).abs());
        }}
        assert!(mdiff / mref.max(1e-30) < 2e-3, "{want} 误差超门");
    }
}
