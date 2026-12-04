//! **W8A16 MT（M 分块）GEMM 门**（2026-12-04）
//!
//! 判据三条，全部是「同一套算术、不同分块」⇒ 期望**逐位相等**（不是误差内）：
//!
//! 1. `tokens=16`：MT（BM=64，只用 mt0）≡ 单块核（M=16）—— 证明 MT 的
//!    累加序与 K_TILE 变化无关（两版 K_TILE 分别是 64/128）。
//! 2. `tokens=64` ≡ 两次 `tokens=32`（同一段数据拆两次发）—— 证明 grid.y
//!    的 M 分块边界不串行（每个 CTA 只写自己那段 token 行）。
//! 3. `tokens=37`（非 64 整倍 + 残 k 非 64 整倍）：对 CPU f32 参考有限容差，
//!    并检查 37..63 行**未被写入**（越界污染门）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=42:00.0 cargo test --release -p owl-kernels --features device \
//!   --test gemm_i8w_a16_tc_mt -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use owl_kernels::device::Exec;

const ROWS: usize = 256; // 64 行/块 ⇒ 4 个 N 块
const COLS: usize = 272; // 16 对齐、非 64 整倍 ⇒ 覆盖残 k 与零填充

fn lcg_u8(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            ((x % 255) as i32 - 127) as i8 as u8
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

/// 发射一次 MT 核（生产同一条路：`load_aot` + `launch`；几何取 driver）。
fn fire_mt(res: &mut TestRes, exec: &mut Exec, tokens: usize, ptrs: [u64; 4]) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemm_i8w_a16_tc_mt_f16";
    let src = <owl_kernels::ops::elems::GemmI8wA16TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::gemm_i8w_a16_tc_mt_f16(ROWS, COLS, tokens);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        0,
        &[
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::Ptr(ptrs[2]),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tokens as i32),
            LaunchVal::Ptr(ptrs[3]),
        ],
    )
    .expect("发射");
    res.stream.synchronize().expect("sync");
}

/// 发射单块核（M=16 上限；作为 MT 的逐位参照）。
fn fire_single(res: &mut TestRes, exec: &mut Exec, tokens: usize, ptrs: [u64; 4]) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemm_i8w_a16_tc_f16";
    let src = <owl_kernels::ops::elems::GemmI8wA16TcF16 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::gemm_i8w_a16_tc_f16(ROWS, COLS, tokens);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        0,
        &[
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::Ptr(ptrs[2]),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tokens as i32),
            LaunchVal::Ptr(ptrs[3]),
        ],
    )
    .expect("发射");
    res.stream.synchronize().expect("sync");
}

fn max_abs(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (f16_to_f32(*x) - f16_to_f32(*y)).abs())
        .fold(0f32, f32::max)
}

fn count_ne(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

/// 门 1：tokens=16 时 MT ≡ 单块（同一套算术 + 同累计序 ⇒ 逐位）。
#[owl_test(gpu)]
fn mt_tok16_bitwise_matches_single() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let w_h = lcg_u8(ROWS * COLS, 7);
    let w = res.upload(&w_h);
    let sw_h: Vec<f32> = (0..ROWS).map(|i| 0.001 + (i as f32) * 1e-6).collect();
    let sw = res.upload(&f32s(&sw_h));
    let x_h = lcg_f16(16 * COLS, 11);
    let x = res.upload(&f16s(&x_h));

    let y_mt = res.zeros(16 * ROWS * 2);
    let y_single = res.zeros(16 * ROWS * 2);

    let (pw, psw, px) = (res.ptr(w.id), res.ptr(sw.id), res.ptr(x.id));
    let (p_mt, p_single) = (res.ptr(y_mt.id), res.ptr(y_single.id));
    fire_mt(&mut res, &mut exec, 16, [pw, psw, px, p_mt]);
    fire_single(&mut res, &mut exec, 16, [pw, psw, px, p_single]);

    let (a_mt, a_single) = (res.take_u16(y_mt.id), res.take_u16(y_single.id));
    let ne = count_ne(&a_mt, &a_single);
    println!(
        "[mt] tok16 vs 单块: 不等={ne} max|差|={:.3e}",
        max_abs(&a_mt, &a_single)
    );
    assert_eq!(ne, 0, "MT（mt0）必须与单块核逐位相同");
}

/// 门 2：tokens=64 ≡ 两次 tokens=32（grid.y 的 M 分块边界不串行）。
#[owl_test(gpu)]
fn mt_tok64_equals_two_halves() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let w = res.upload(&lcg_u8(ROWS * COLS, 13));
    let sw_h: Vec<f32> = (0..ROWS).map(|i| 0.0005 + (i as f32) * 2e-6).collect();
    let sw = res.upload(&f32s(&sw_h));
    let x_h = lcg_f16(64 * COLS, 17);
    let x = res.upload(&f16s(&x_h));
    let x0 = res.upload(&f16s(&x_h[..32 * COLS]));
    let x1 = res.upload(&f16s(&x_h[32 * COLS..]));

    let y64 = res.zeros(64 * ROWS * 2);
    let y0 = res.zeros(32 * ROWS * 2);
    let y1 = res.zeros(32 * ROWS * 2);

    let (pw, psw) = (res.ptr(w.id), res.ptr(sw.id));
    let (p64, p0, p1) = (res.ptr(x.id), res.ptr(x0.id), res.ptr(x1.id));
    let (py64, py0, py1) = (res.ptr(y64.id), res.ptr(y0.id), res.ptr(y1.id));
    fire_mt(&mut res, &mut exec, 64, [pw, psw, p64, py64]);
    fire_mt(&mut res, &mut exec, 32, [pw, psw, p0, py0]);
    fire_mt(&mut res, &mut exec, 32, [pw, psw, p1, py1]);

    let (a64, a0, a1) = (
        res.take_u16(y64.id),
        res.take_u16(y0.id),
        res.take_u16(y1.id),
    );
    let (lo, hi) = (&a64[..32 * ROWS], &a64[32 * ROWS..]);
    let d_lo = count_ne(lo, &a0);
    let d_hi = count_ne(hi, &a1);
    println!(
        "[mt] tok64 上 32 行 vs tok32: 不等={d_lo} max|差|={:.3e}",
        max_abs(lo, &a0)
    );
    println!(
        "[mt] tok64 下 32 行 vs tok32: 不等={d_hi} max|差|={:.3e}",
        max_abs(hi, &a1)
    );
    assert_eq!(d_lo, 0, "MT tok64 的上 32 行必须与独立 tok32 逐位相同");
    assert_eq!(d_hi, 0, "MT tok64 的下 32 行必须与独立 tok32 逐位相同");
}

/// 门 3：tokens=37（残行 + 残 k）—— CPU f32 参考容差 + 越界行不被写。
#[owl_test(gpu)]
fn mt_tail_rows_match_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let tok: usize = 37;
    let w_h = lcg_u8(ROWS * COLS, 23);
    let sw_h: Vec<f32> = (0..ROWS).map(|i| 0.0003 + (i as f32) * 3e-6).collect();
    let x_h = lcg_f16(tok * COLS, 29);

    let w = res.upload(&w_h);
    let sw = res.upload(&f32s(&sw_h));
    let x = res.upload(&f16s(&x_h));
    // 整个 buffer 先灌毒值（f16 NaN = 0x7E00），越界写入会当场暴露。
    let n_out = 64 * ROWS * 2;
    let mut yy = vec![0u8; n_out];
    for i in (0..n_out).step_by(2) {
        yy[i] = 0x00;
        yy[i + 1] = 0x7E;
    }
    let y = res.upload(&yy);

    let (pw, psw, px, py) = (res.ptr(w.id), res.ptr(sw.id), res.ptr(x.id), res.ptr(y.id));
    fire_mt(&mut res, &mut exec, tok, [pw, psw, px, py]);

    let out = res.take_u16(y.id);
    let mut worst = 0f32;
    let mut worst_idx = (0usize, 0usize);
    for t in 0..tok {
        for n in 0..ROWS {
            let mut acc = 0f32;
            for k in 0..COLS {
                let wv = w_h[n * COLS + k] as i8 as f32;
                let xv = f16_to_f32(x_h[t * COLS + k]);
                acc += wv * xv;
            }
            let want = acc * sw_h[n];
            let got = f16_to_f32(out[t * ROWS + n]);
            assert!(
                got.is_finite(),
                "tok37 输出非有限：t={t} n={n} bits=0x{:04X}",
                out[t * ROWS + n]
            );
            let d = (got - want).abs();
            if d > worst {
                worst = d;
                worst_idx = (t, n);
            }
        }
    }
    // 越界行必须保持 NaN（核不写它们）
    let mut leaked = 0usize;
    for t in tok..64 {
        for n in 0..ROWS {
            if out[t * ROWS + n] != 0x7E00 {
                leaked += 1;
            }
        }
    }
    println!(
        "[mt] tok37 参考 max|差|={:.3e}（t={}, n={}）· 越界泄露={leaked}",
        worst, worst_idx.0, worst_idx.1
    );
    let scale = out
        .iter()
        .take(tok * ROWS)
        .map(|v| f16_to_f32(*v).abs())
        .fold(0f32, f32::max);
    assert!(
        worst <= 2e-2f32.max(scale * 2e-3),
        "tok37 与 f32 参考偏差超限（max|差|={worst:.3e}, 输出量级={scale:.3e}）"
    );
    assert_eq!(leaked, 0, "{leaked} 个越界行被写入（应保持 NaN 毒值）");
}
