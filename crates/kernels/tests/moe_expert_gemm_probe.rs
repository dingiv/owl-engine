//! **MoE grouped expert GEMM / GEMV 门**（2026-12-04 深夜）
//!
//! 判据（两条入口对**同一份** CPU 参考）：
//!
//! 1. `owl_moe_expert_gemm_f8w_f16`（prefill 形态）：`grid.y = expert`，
//!    逐 expert 用 `off[e]..off[e+1]` 拿 token 段，块内按 BM=64 循环。
//! 2. `owl_moe_expert_gemv_f8w_f16`（decode 形态）：`block.y = dispatch 行`，
//!    expert 由 `off[]` 二分查出。
//!
//! 分布刻意做坏：含 **空 expert**、**1 个 token 的 expert**、**> BM 的 expert**
//! （70 个 token ⇒ 触发块内 m 循环），且 scale 按 `(expert, r-block, k-block)`
//! 三者都不同 —— 取错 expert 偏移或取错 k-block 都会被数值门当场抓住。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels \
//!   --features device --test moe_expert_gemm_probe -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
use owl_kernels::device::Exec;

const E: usize = 6;
const ROWS: usize = 256; // 2 个 scale 行块
const COLS: usize = 512; // 4 个 scale 列块
const NKB: usize = COLS / 128;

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
                4 + ((x >> 4) % 8) as u8
            } else if pick < 95 {
                0
            } else {
                15
            };
            // 0x7F/0xFF 是 e4m3 的 NaN ⇒ 合成数据里必须避掉（否则参考与
            // 核输出都是 NaN，比较会被 f32::max 静默吞掉）。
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

/// 故意做坏的 expert 分布：空 / 1 个 / > BM(64) / 小尾巴。
const COUNTS: [usize; E] = [0, 1, 70, 5, 2, 3];

fn offsets() -> (Vec<f32>, usize) {
    let mut off = vec![0f32; E + 1];
    for i in 0..E {
        off[i + 1] = off[i] + COUNTS[i] as f32;
    }
    let n = COUNTS.iter().sum();
    (off, n)
}

/// scale 三个下标都不同 ⇒ 取错 expert / r-block / k-block 都会被抓住。
fn scales() -> Vec<f32> {
    let mut v = Vec::with_capacity(E * ROWS / 128 * NKB);
    for e in 0..E {
        for rb in 0..ROWS / 128 {
            for kb in 0..NKB {
                v.push(0.0007 * (1.0 + 0.31 * e as f32 + 0.17 * rb as f32 + 0.09 * kb as f32));
            }
        }
    }
    v
}

fn cpu_reference(w_h: &[u8], s_h: &[f32], xe_h: &[u16], off: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0f32; n * ROWS];
    for r in 0..n {
        // expert = 满足 off[e] <= r < off[e+1]
        let mut e = 0;
        while e + 1 < off.len() && (off[e + 1] as usize) <= r {
            e += 1;
        }
        for row in 0..ROWS {
            let mut acc = 0f32;
            for k in 0..COLS {
                let bank_row = e * ROWS + row;
                let wv =
                    e4m3_to_f32(w_h[bank_row * COLS + k]) * s_h[((bank_row / 128) * NKB) + k / 128];
                acc += wv * f16_to_f32(xe_h[r * COLS + k]);
            }
            y[r * ROWS + row] = acc;
        }
    }
    y
}

fn compare(got: &[u16], want: &[f32], tag: &str) {
    // NaN 会让 `f32::max` 静默忽略整行 ⇒ 参考/输出都必须有限（合成数据里
    // 0x7F/0xFF 是 e4m3 的 NaN，生成器已避；这里再兜一道）。
    assert!(
        want.iter().all(|v| v.is_finite()),
        "{tag}: 参考里出现 NaN/Inf（fixture 生成了 e4m3 NaN？）"
    );
    assert!(
        got.iter().all(|b| {
            let f = f16_to_f32(*b);
            f.is_finite()
        }),
        "{tag}: 核输出里出现 NaN/Inf（Law::OutputFinite）"
    );
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for (g, w) in got.iter().zip(want) {
        max_ref = max_ref.max(w.abs());
        max_diff = max_diff.max((f16_to_f32(*g) - w).abs());
    }
    let rel = max_diff / max_ref.max(1e-30);
    println!("[{tag}] max|ref|={max_ref:.4e} max|Δ|={max_diff:.4e} rel={rel:.3e}");
    assert!(rel < 2e-3, "{tag}: 相对误差 {rel:.3e} 超门");
}

#[owl_test(gpu)]
fn moe_expert_gemm_and_gemv_match_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let (off_h, n) = offsets();
    let w_h = lcg_f8(E * ROWS * COLS, 101);
    let s_h = scales();
    let xe_h = lcg_f16(n * COLS, 103);

    let off = res.upload(&f32s(&off_h));
    let w = res.upload(&w_h);
    let s = res.upload(&f32s(&s_h));
    let xe = res.upload(&f16s(&xe_h));
    let ye_g = res.zeros(n * ROWS * 2);
    let ye_v = res.zeros(n * ROWS * 2);
    let (p_off, p_w, p_s, p_xe, p_yg, p_yv) = (
        res.ptr(off.id),
        res.ptr(w.id),
        res.ptr(s.id),
        res.ptr(xe.id),
        res.ptr(ye_g.id),
        res.ptr(ye_v.id),
    );

    // ① grouped GEMM（prefill 形态）
    {
        let entry = "owl_moe_expert_gemm_f8w_f16";
        let src =
            <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
        let f = exec
            .load_aot(
                &mut res,
                src,
                entry,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
            )
            .expect("资产装载");
        let pick = owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(n, ROWS, COLS, E);
        exec.launch(
            &mut res,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
            &f,
            entry,
            pick.shape.grid,
            pick.shape.block,
            0,
            &[
                LaunchVal::Ptr(p_xe),
                LaunchVal::Ptr(p_off),
                LaunchVal::Ptr(p_w),
                LaunchVal::Ptr(p_s),
                LaunchVal::I32(n as i32),
                LaunchVal::I32(ROWS as i32),
                LaunchVal::I32(COLS as i32),
                LaunchVal::I32(NKB as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::Ptr(p_yg),
            ],
        )
        .expect("发射");
        res.stream.synchronize().expect("sync");
    }

    // ② expert GEMV（decode 形态）
    {
        let entry = "owl_moe_expert_gemv_f8w_f16";
        let src =
            <owl_kernels::ops::elems::MoeExpertGemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
        let f = exec
            .load_aot(
                &mut res,
                src,
                entry,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
            )
            .expect("资产装载");
        let pick = owl_kernels::driver::elems::moe_expert_gemv_f8w_f16(n, ROWS, COLS);
        exec.launch(
            &mut res,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
            &f,
            entry,
            pick.shape.grid,
            pick.shape.block,
            pick.shape.smem,
            &[
                LaunchVal::Ptr(p_xe),
                LaunchVal::Ptr(p_off),
                LaunchVal::Ptr(p_w),
                LaunchVal::Ptr(p_s),
                LaunchVal::I32(n as i32),
                LaunchVal::I32(ROWS as i32),
                LaunchVal::I32(COLS as i32),
                LaunchVal::I32(NKB as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(COLS) as i32),
                LaunchVal::Ptr(p_yv),
            ],
        )
        .expect("发射");
        res.stream.synchronize().expect("sync");
    }

    let want = cpu_reference(&w_h, &s_h, &xe_h, &off_h, n);
    let g = res.take_u16(ye_g.id);
    let v = res.take_u16(ye_v.id);
    compare(&g, &want, "moe_expert_gemm");
    compare(&v, &want, "moe_expert_gemv");
    println!("[moe] n={n} E={E} rows={ROWS} cols={COLS} counts={COUNTS:?}");
}
