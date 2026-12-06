//! **真权重 MoE bank 门**（2026-12-04 深夜）
//!
//! 合成数据门（`moe_expert_gemm_probe`）证明算术；本门证明**真 checkpoint 的
//! bank 布局 + 128×128 块缩放网格**与核一致 —— 例如 `weight_scale_inv` 若被
//! 转置、或 expert 拼接顺序与 loader 不一致，合成数据永远抓不到。
//!
//! fixture 由 `crates/models/src/layers/moe/dump_bank.py` 生成：
//!
//! ```bash
//! cd packages/owl/tools/awq-forge
//! .venv/bin/python ../../../owl-worktrees/qwen4-35b-a3b/crates/models/src/layers/moe/dump_bank.py \
//!   --ckpt ../../../../models/Qwen/Qwen4-35B-A3B-FP8 --layer 0 --experts 4 --out /tmp/qwen4_bank
//!
//! OWL_MOE_BANK_DIR=/tmp/qwen4_bank OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 \
//!   cargo test -p owl-kernels --features device --test moe_expert_real_bank_probe \
//!   -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
use owl_kernels::device::Exec;

const TOKENS_PER_EXPERT: usize = 3;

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

fn read_f32s(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("读 {}: {e}", path.display()))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn lcg_f16(n: usize, seed: u32, amp: f32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0 * amp).to_bits()
        })
        .collect()
}

fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// CPU 参考：`y[t,r] = Σ_k e4m3(w[e·rows+r, k])·scale[e·rows+r, k]·x[t,k]`，
/// `e = t / tokens_per_expert`（dispatch 序，与 `off` 一致）。
fn reference(w: &[u8], s: &[f32], x: &[u16], n: usize, rows: usize, cols: usize) -> Vec<f32> {
    let nkb = cols / 128;
    let mut y = vec![0f32; n * rows];
    for t in 0..n {
        let e = t / TOKENS_PER_EXPERT;
        for r in 0..rows {
            let bank_row = e * rows + r;
            let srow = (bank_row / 128) * nkb;
            let mut acc = 0f32;
            for k in 0..cols {
                let wv = e4m3_to_f32(w[bank_row * cols + k]) * s[srow + k / 128];
                acc += wv * f16_to_f32(x[t * cols + k]);
            }
            y[t * rows + r] = acc;
        }
    }
    y
}

fn compare(got: &[u16], want: &[f32], tag: &str) {
    assert!(
        want.iter().all(|v| v.is_finite()),
        "{tag}: 参考出现 NaN/Inf"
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
fn real_checkpoint_bank_matches_reference() {
    let Ok(dir) = std::env::var("OWL_MOE_BANK_DIR") else {
        println!("skip: OWL_MOE_BANK_DIR 未设（先跑 dump_bank.py）");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).expect("meta"))
            .expect("meta json");
    let e = meta["experts"].as_u64().expect("experts") as usize;
    let h = meta["hidden"].as_u64().expect("hidden") as usize;
    let i = meta["intermediate"].as_u64().expect("intermediate") as usize;
    let n = e * TOKENS_PER_EXPERT;
    println!("[real-bank] dir={} E={e} H={h} I={i} n={n}", dir.display());

    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    // dispatch：每 expert TOKENS_PER_EXPERT 个 token（off 单调）
    let off: Vec<f32> = (0..=e).map(|x| (x * TOKENS_PER_EXPERT) as f32).collect();
    let off_t = res.upload(&f32s(&off));
    let p_off = res.ptr(off_t.id);

    for (proj, rows, cols) in [("gate", i, h), ("down", h, i)] {
        let w_h = std::fs::read(dir.join(format!("{proj}.bin"))).expect("w bin");
        let s_h = read_f32s(&dir.join(format!("{proj}_scale.bin")));
        assert_eq!(w_h.len(), e * rows * cols, "{proj} bank 字节数");
        assert_eq!(
            s_h.len(),
            (e * rows / 128) * (cols / 128),
            "{proj} scale 个数"
        );

        let x_h = lcg_f16(n * cols, 7, 1.0);
        let w = res.upload(&w_h);
        let s = res.upload(&f32s(&s_h));
        let x = res.upload(&f16s(&x_h));
        let y_gemm = res.zeros(n * rows * 2);
        let y_gemv = res.zeros(n * rows * 2);
        let (pw, ps, px) = (res.ptr(w.id), res.ptr(s.id), res.ptr(x.id));
        let (pgy, pvy) = (res.ptr(y_gemm.id), res.ptr(y_gemv.id));

        // grouped GEMM
        {
            let entry = "owl_moe_expert_gemm_f8w_f16";
            let src = <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
            let f = exec
                .load_aot(
                    &mut res,
                    src,
                    entry,
                    owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
                )
                .expect("资产装载");
            let pick = owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(n, rows, cols, e);
            exec.launch(
                &mut res,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
                &f,
                entry,
                pick.shape.grid,
                pick.shape.block,
                0,
                &[
                    LaunchVal::Ptr(px),
                    LaunchVal::Ptr(p_off),
                    LaunchVal::Ptr(pw),
                    LaunchVal::Ptr(ps),
                    LaunchVal::I32(n as i32),
                    LaunchVal::I32(rows as i32),
                    LaunchVal::I32(cols as i32),
                    LaunchVal::I32((cols / 128) as i32),
                    LaunchVal::I32(e as i32),
                    LaunchVal::Ptr(pgy),
                ],
            )
            .expect("发射");
            res.stream.synchronize().expect("sync");
        }
        // expert GEMV
        {
            let entry = "owl_moe_expert_gemv_f8w_f16";
            let src = <owl_kernels::ops::elems::MoeExpertGemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
            let f = exec
                .load_aot(
                    &mut res,
                    src,
                    entry,
                    owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
                )
                .expect("资产装载");
            let pick = owl_kernels::driver::elems::moe_expert_gemv_f8w_f16(n, rows, cols);
            exec.launch(
                &mut res,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
                &f,
                entry,
                pick.shape.grid,
                pick.shape.block,
                pick.shape.smem,
                &[
                    LaunchVal::Ptr(px),
                    LaunchVal::Ptr(p_off),
                    LaunchVal::Ptr(pw),
                    LaunchVal::Ptr(ps),
                    LaunchVal::I32(n as i32),
                    LaunchVal::I32(rows as i32),
                    LaunchVal::I32(cols as i32),
                    LaunchVal::I32((cols / 128) as i32),
                    LaunchVal::I32(e as i32),
                    LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(cols) as i32),
                    LaunchVal::Ptr(pvy),
                ],
            )
            .expect("发射");
            res.stream.synchronize().expect("sync");
        }

        let want = reference(&w_h, &s_h, &x_h, n, rows, cols);
        let got_g = res.take_u16(y_gemm.id);
        compare(&got_g, &want, &format!("real {proj} gemm"));
        compare(
            &res.take_u16(y_gemv.id),
            &want,
            &format!("real {proj} gemv"),
        );

        drop(w);
        drop(s);
        drop(x);
    }
}
