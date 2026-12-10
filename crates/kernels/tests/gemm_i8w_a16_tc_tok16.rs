//! **W8A16 TC GEMM 的 16 行门**（2026-11-27）：`tokens=16` 必须与
//! 「拆成两个 `tokens=8`」**逐位相同**。
//!
//! 为什么：该核的 MMA 是 `m16n8k16`，M=16 行全部在累加器里（`c[0..1]` = row g，
//! `c[2..3]` = row g+8）。旧实现只落 row 0..7 ⇒ 资格被限成 `2..=8`，
//! 于是批 verify 的 T=16 掉到 GEMV 多头臂（CUPTI 实测 6.0ms/发 vs 本核 1.5ms）。
//! 现在补落 row 8..15，本门就是那半边的判据：
//!
//! - `tokens=16` 的 row 0..7  ≡ `tokens=8` 跑上半（**旧路径**，回归保护）
//! - `tokens=16` 的 row 8..15 ≡ `tokens=8` 跑下半（**新路径**）
//!
//! 同一核、同一 k 累加序 ⇒ 期望**逐位相等**（不是"误差内"）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=42:00.0 cargo test --release -p owl-kernels --features device \
//!   --test gemm_i8w_a16_tc_tok16 -- --test-threads=1 --nocapture`
#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes, f16s, f32s, lcg_f16, lcg_u8};
use owl_macros::owl_test;

use owl_kernels::device::Exec;

const ROWS: usize = 256; // 64 行/块 ⇒ 4 块
const COLS: usize = 272; // 16 对齐且非 128 整倍 ⇒ 覆盖最后一片的残 k 与零填充

fn fire(res: &mut TestRes, exec: &mut Exec, tokens: usize, ptrs: [u64; 4]) {
    use owl_kernels::contract::LaunchVal;
    let src =
        <owl_kernels::ops::elems::GemmI8wA16TcF16 as owl_kernels::spec::KernelSpec>::SRC;
    // 槽序 = `.cu` 签名顺序（装载/发射/sync 的样板由宏收口）
    owl_macros::launch_aot!(
        res,
        exec,
        "owl_gemm_i8w_a16_tc_f16",
        src,
        owl_kernels::driver::elems::gemm_i8w_a16_tc_f16(ROWS, COLS, tokens),
        [
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::Ptr(ptrs[2]),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tokens as i32),
            LaunchVal::Ptr(ptrs[3]),
        ]
    );
}

#[owl_test(gpu)]
fn tok16_matches_two_tok8() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let w = res.upload(&lcg_u8(ROWS * COLS, 7));
    let sw_h: Vec<f32> = (0..ROWS).map(|i| 0.001 + (i as f32) * 1e-6).collect();
    let sw = res.upload(&f32s(&sw_h));
    let x_h = lcg_f16(16 * COLS, 11);
    let x16 = res.upload(&f16s(&x_h));
    let x0 = res.upload(&f16s(&x_h[..8 * COLS]));
    let x1 = res.upload(&f16s(&x_h[8 * COLS..]));

    let y16 = res.zeros(16 * ROWS * 2);
    let y0 = res.zeros(8 * ROWS * 2);
    let y1 = res.zeros(8 * ROWS * 2);

    // 指针先取（`take_*` 会借 res，发射又要 &mut ⇒ 分两步）
    let (pw, psw) = (res.ptr(w.id), res.ptr(sw.id));
    let (p16, p0, p1) = (res.ptr(x16.id), res.ptr(x0.id), res.ptr(x1.id));
    let (py16, py0, py1) = (res.ptr(y16.id), res.ptr(y0.id), res.ptr(y1.id));
    fire(&mut res, &mut exec, 16, [pw, psw, p16, py16]);
    fire(&mut res, &mut exec, 8, [pw, psw, p0, py0]);
    fire(&mut res, &mut exec, 8, [pw, psw, p1, py1]);

    let (a16, a0, a1) = (
        res.take_u16(y16.id),
        res.take_u16(y0.id),
        res.take_u16(y1.id),
    );
    let (lo, hi) = (&a16[..8 * ROWS], &a16[8 * ROWS..]);
    let d_lo = lo.iter().zip(a0.iter()).filter(|(x, y)| x != y).count();
    let d_hi = hi.iter().zip(a1.iter()).filter(|(x, y)| x != y).count();
    let mx = |u: &[u16], v: &[u16]| {
        u.iter()
            .zip(v.iter())
            .map(|(a, b)| (f16_to_f32(*a) - f16_to_f32(*b)).abs())
            .fold(0f32, f32::max)
    };
    println!(
        "[tok16] 前 8 行(旧路径) 不等={d_lo} max|差|={:.3e}",
        mx(lo, &a0)
    );
    println!(
        "[tok16] 后 8 行(新路径) 不等={d_hi} max|差|={:.3e}",
        mx(hi, &a1)
    );
    assert_eq!(d_lo, 0, "tokens=16 的前 8 行必须与 tokens=8 逐位相同(回归)");
    assert_eq!(
        d_hi, 0,
        "tokens=16 的后 8 行必须与 tokens=8 逐位相同(新补的 row 8..15)"
    );
    let _ = (y16, y0, y1);
}
