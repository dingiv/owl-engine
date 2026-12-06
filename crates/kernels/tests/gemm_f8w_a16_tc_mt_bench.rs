//! **FP8 块缩放 W8A16 MT GEMM 单算子台**（2026-12-04）
//!
//! 真实形状取自 Qwen4-35B-A3B 的 routed expert（TP2 前）：
//! - `gate|up` 拼接：`[rows=1024, cols=2048]`
//! - `down`：`[rows=2048, cols=512]`
//!
//! 对照臂 = 同分块的 `gemm_i8w_a16_tc_mt_f16`（int8 权重 + per-row scale，
//! 已调优过的基线）⇒ 直接读出 "e4m3 位转换 + 块缩放" 的代价。
//!
//! 报 `TFLOPS` 与有效带宽（权重 + 激活 + 输出）。
//!
//! 跑法：
//! ```bash
//! OWL_TEST_DEVICE=41:00.0 cargo test --release -p owl-kernels --features device \
//!   --test gemm_f8w_a16_tc_mt_bench -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

fn lcg_u8(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            (x % 0x7E) as u8 // e4m3 非 NaN 区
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

fn fire_f8(
    res: &mut TestRes,
    exec: &mut owl_kernels::device::Exec,
    rows: usize,
    cols: usize,
    m: usize,
    ptrs: [u64; 4],
) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemm_f8w_a16_tc_mt_f16";
    let src = <owl_kernels::ops::elems::GemmF8wA16TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::gemm_f8w_a16_tc_mt_f16(rows, cols, m);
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
            LaunchVal::I32(rows as i32),
            LaunchVal::I32(cols as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32((cols / 128) as i32),
            LaunchVal::Ptr(ptrs[3]),
        ],
    )
    .expect("发射");
}

fn fire_i8(
    res: &mut TestRes,
    exec: &mut owl_kernels::device::Exec,
    rows: usize,
    cols: usize,
    m: usize,
    ptrs: [u64; 4],
) {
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
    let pick = owl_kernels::driver::elems::gemm_i8w_a16_tc_mt_f16(rows, cols, m);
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
            LaunchVal::I32(rows as i32),
            LaunchVal::I32(cols as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::Ptr(ptrs[3]),
        ],
    )
    .expect("发射");
}

fn fire_gemv(
    res: &mut TestRes,
    exec: &mut owl_kernels::device::Exec,
    rows: usize,
    cols: usize,
    m: usize,
    ptrs: [u64; 4],
) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemv_f8w_f16";
    let src = <owl_kernels::ops::elems::GemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::gemv_f8w_f16(rows, cols, m);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        pick.shape.smem,
        &[
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::Ptr(ptrs[2]),
            LaunchVal::I32(rows as i32),
            LaunchVal::I32(cols as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32((cols / 128) as i32),
            LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(cols) as i32),
            LaunchVal::Ptr(ptrs[3]),
        ],
    )
    .expect("发射");
}

fn bench_shape(res: &mut TestRes, exec: &mut owl_kernels::device::Exec, rows: usize, cols: usize) {
    let w = res.upload(&lcg_u8(rows * cols, 7));
    let s = res.upload(&f32s(&vec![0.0015f32; (rows / 128) * (cols / 128)]));
    let sw = res.upload(&f32s(&vec![0.0015f32; rows]));
    let (pw, ps, psw) = (res.ptr(w.id), res.ptr(s.id), res.ptr(sw.id));

    for &m in &[1usize, 8, 16, 64, 128, 512, 2048] {
        let x = res.upload(&f16s(&lcg_f16(m * cols, 11)));
        let y = res.zeros(m * rows * 2);
        let (px, py) = (res.ptr(x.id), res.ptr(y.id));

        for _ in 0..3 {
            fire_f8(res, exec, rows, cols, m, [pw, ps, px, py]);
        }
        res.stream.synchronize().expect("sync");
        let iters = if m >= 512 { 20 } else { 50 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            fire_f8(res, exec, rows, cols, m, [pw, ps, px, py]);
        }
        res.stream.synchronize().expect("sync");
        let dt = t0.elapsed().as_secs_f64() / iters as f64;

        let i8_ok = m >= 2; // int8 基线核要求 tokens >= 2（FP8 核支持 m=1）
        if i8_ok {
            for _ in 0..3 {
                fire_i8(res, exec, rows, cols, m, [pw, psw, px, py]);
            }
            res.stream.synchronize().expect("sync");
        }
        let t0 = std::time::Instant::now();
        if i8_ok {
            for _ in 0..iters {
                fire_i8(res, exec, rows, cols, m, [pw, psw, px, py]);
            }
            res.stream.synchronize().expect("sync");
        }
        let dt8 = if i8_ok {
            t0.elapsed().as_secs_f64() / iters as f64
        } else {
            f64::NAN
        };

        for _ in 0..3 {
            fire_gemv(res, exec, rows, cols, m, [pw, ps, px, py]);
        }
        res.stream.synchronize().expect("sync");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            fire_gemv(res, exec, rows, cols, m, [pw, ps, px, py]);
        }
        res.stream.synchronize().expect("sync");
        let dtg = t0.elapsed().as_secs_f64() / iters as f64;

        let flop = 2.0 * m as f64 * rows as f64 * cols as f64;
        let bytes = (rows * cols) as f64 + (m * cols * 2) as f64 + (m * rows * 2) as f64;
        println!(
            "[{rows}x{cols}] m={m:5}  fp8 {:7.1} us {:6.1} TFLOPS {:6.0} GB/s | i8 {:7.1} us {:6.1} TFLOPS | 比 {:.2}x",
            dt * 1e6,
            flop / dt / 1e12,
            bytes / dt / 1e9,
            dt8 * 1e6,
            flop / dt8 / 1e12,
            dt / dt8
        );
        println!(
            "[{rows}x{cols}] m={m:5}  gemv {:7.1} us {:6.1} TFLOPS {:6.0} GB/s",
            dtg * 1e6,
            flop / dtg / 1e12,
            bytes / dtg / 1e9
        );
    }
}

#[owl_test(gpu)]
fn f8w_gemm_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = owl_kernels::device::Exec::new();
    bench_shape(&mut res, &mut exec, 1024, 2048); // gate|up
    bench_shape(&mut res, &mut exec, 2048, 512); // down
    bench_shape(&mut res, &mut exec, 8192, 2048); // 纯带宽标定（8× 数据）
}
