//! **列栈核门**（`owl_concat_cols_f16` / `owl_concat_cols_v8_f16`，2026-12-04/05）
//!
//! PLE 注入前把 4 条 `[T,H]` HC 残差流拼成 `[T, C]`（C = hc·H）。判据：
//! 逐元素等于 `out[t, j·H+c] = in_j[t,c]`（CPU 参考），并覆盖
//! `T=1`（decode）与 `T=5`（残差行），两档核（单元素 / 16 B 向量）逐位同值。
//!
//! `OWL_TEST_DEVICE=01:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels \
//!   --features device --test concat_cols_probe -- --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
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

/// 一档一跑：`entry` + 每线程单元数（单元素 1 / 向量 8）。
fn run_tier(res: &mut TestRes, exec: &mut Exec, n: usize, t: usize, h: usize, per: usize) -> usize {
    let parts: Vec<Vec<u16>> = (0..n).map(|j| lcg_f16(t * h, 11 + j as u32)).collect();
    let ins: Vec<_> = parts.iter().map(|p| res.upload(&f16s(p))).collect();
    let out = res.zeros(t * n * h * 2);
    let ptrs: Vec<u64> = ins.iter().map(|b| res.ptr(b.id)).collect();
    let p_out = res.ptr(out.id);

    let entry = match per {
        1 => "owl_concat_cols_f16",
        8 => "owl_concat_cols_v8_f16",
        _ => unreachable!(),
    };
    let src: &'static str = match per {
        1 => <owl_kernels::ops::elems::ConcatColsF16 as owl_kernels::spec::KernelSpec>::SRC,
        8 => <owl_kernels::ops::elems::ConcatColsV8F16 as owl_kernels::spec::KernelSpec>::SRC,
        _ => unreachable!(),
    };
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    // 16 槽：n<16 时多余槽重复首块（核内防读）
    let mut args = Vec::new();
    for i in 0..16 {
        args.push(LaunchVal::Ptr(ptrs[i.min(n - 1)]));
    }
    args.push(LaunchVal::U64(n as u64));
    args.push(LaunchVal::U64(t as u64));
    args.push(LaunchVal::U64(h as u64));
    args.push(LaunchVal::Ptr(p_out));
    // 生产由 driver 铺 grid；探针自己按每线程单元数算。
    let units = (t * n * (h / per)) as u32;
    let grid = (units.div_ceil(256).max(1), 1, 1);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        grid,
        (256, 1, 1),
        0,
        &args,
    )
    .expect("发射");
    res.stream.synchronize().expect("sync");

    let got = res.take_u16(out.id);
    let mut bad = 0usize;
    for ti in 0..t {
        for j in 0..n {
            for c in 0..h {
                let want = parts[j][ti * h + c];
                if got[(ti * n + j) * h + c] != want {
                    bad += 1;
                }
            }
        }
    }
    println!("[concat-cols] {entry} T={t} n={n} H={h}: 不等={bad}");
    bad
}

#[owl_test(gpu)]
fn concat_cols_matches_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let n = 4usize; // hc=4
    let mut bad = 0usize;
    for t in [1usize, 5] {
        for h in [32usize, 40] {
            for per in [1usize, 8] {
                bad += run_tier(&mut res, &mut exec, n, t, h, per);
            }
        }
        // 非 8 倍数宽只有单元素档（驱动会回落，这里直接跑该档）
        bad += run_tier(&mut res, &mut exec, n, t, 33, 1);
    }
    // 驱动选档：d=2048 ⇒ 向量档；d=33 ⇒ 单元素档
    use owl_kernels::driver::DType;
    for (d, want) in [
        (2048i64, "owl_concat_cols_v8_f16"),
        (33, "owl_concat_cols_f16"),
    ] {
        let scalars = [n as i64, 5i64, d];
        let pick = owl_kernels::driver::elems::concat_cols(DType::F16, &scalars);
        assert_eq!(pick.name, want, "driver 选档 d={d}");
    }
    assert_eq!(bad, 0, "列栈必须与 CPU 参考逐位相同");
}

/// 生产形状微基准（T=1024, n=4, d=2048 = 16.8 MB）：单元素档 vs 16 B 向量档。
/// 2026-12-05 nsys 于 3080 实测单元素档 1.77 ms/发（19 GB/s）。
#[owl_test(gpu)]
fn concat_cols_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let (n, t, h) = (4usize, 1024usize, 2048usize);
    let parts: Vec<Vec<u16>> = (0..n).map(|j| lcg_f16(t * h, 7 + j as u32)).collect();
    let ins: Vec<_> = parts.iter().map(|p| res.upload(&f16s(p))).collect();
    let out = res.zeros(t * n * h * 2);
    let ptrs: Vec<u64> = ins.iter().map(|b| res.ptr(b.id)).collect();
    let p_out = res.ptr(out.id);
    for per in [1usize, 8] {
        let entry = if per == 1 {
            "owl_concat_cols_f16"
        } else {
            "owl_concat_cols_v8_f16"
        };
        let src: &'static str = if per == 1 {
            <owl_kernels::ops::elems::ConcatColsF16 as owl_kernels::spec::KernelSpec>::SRC
        } else {
            <owl_kernels::ops::elems::ConcatColsV8F16 as owl_kernels::spec::KernelSpec>::SRC
        };
        let f = exec
            .load_aot(
                &mut res,
                src,
                entry,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
            )
            .expect("装载");
        let mut args = Vec::new();
        for i in 0..16 {
            args.push(LaunchVal::Ptr(ptrs[i.min(n - 1)]));
        }
        args.push(LaunchVal::U64(n as u64));
        args.push(LaunchVal::U64(t as u64));
        args.push(LaunchVal::U64(h as u64));
        args.push(LaunchVal::Ptr(p_out));
        let units = (t * n * (h / per)) as u32;
        let grid = (units.div_ceil(256).max(1), 1, 1);
        let mut best = f64::MAX;
        for _ in 0..12 {
            let t0 = std::time::Instant::now();
            exec.launch(
                &mut res,
                owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
                &f,
                entry,
                grid,
                (256, 1, 1),
                0,
                &args,
            )
            .expect("发射");
            res.stream.synchronize().expect("sync");
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "[concat-cols-bench] {entry}: {best:.3} ms/发 ({:.1} GB/s 读+写)",
            2.0 * (t * n * h * 2) as f64 / best / 1e6
        );
    }
}
