//! **W8A16 MT GEMM 单算子台**（`owl_gemm_i8w_a16_tc_mt_f16`）—— 离线调优用，
//! 不起 server、不碰 engine。
//!
//! 真实形状取自 Spark-X2.6-4B 的 `out_proj`：`[rows=2560, cols=4096]`，
//! prefill chunk=1024 ⇒ `tokens ∈ {512, 1024, 2048}`。
//!
//! 报两个数：
//! - **TFLOPS** = 2·m·n·k / t（int8 权重 × f16 激活 → f32 累加）
//! - **有效带宽** = (int8 权重 + f16 激活 + f16 输出) / t（判"是不是带宽墙"）
//!
//! 跑法：
//! ```bash
//! OWL_TEST_DEVICE=81:00.0 cargo test --release -p owl-kernels --features device,arch-sm89 \
//!   --test gemm_i8w_a16_tc_mt_bench -- --nocapture --test-threads=1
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

/// 单发一次（生产同一条路：`load_aot` + `launch`）
fn fire(res: &mut TestRes, exec: &mut owl_kernels::device::Exec, tokens: usize, ptrs: [u64; 4]) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemm_i8w_a16_tc_mt_f16";
    let src =
        <owl_kernels::ops::elems::GemmI8wA16TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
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
}

const ROWS: usize = 2560;
const COLS: usize = 4096;

/// W8A8 臂（int8 激活 × int8 权重；引信 = 已量化 q + per-token sx）
fn fire_a8(res: &mut TestRes, exec: &mut owl_kernels::device::Exec, tokens: usize, ptrs: [u64; 6]) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_gemm_i8w_a8_tc_mt_f16";
    let src = <owl_kernels::ops::elems::GemmI8wA8TcMtF16 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::gemm_i8w_a8_tc_mt_f16(ROWS, COLS, tokens);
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
            LaunchVal::Ptr(ptrs[3]),
            LaunchVal::I32(ROWS as i32),
            LaunchVal::I32(COLS as i32),
            LaunchVal::I32(tokens as i32),
            LaunchVal::Ptr(ptrs[4]),
        ],
    )
    .expect("发射");
}

#[owl_test(gpu)]
fn mt_gemm_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = owl_kernels::device::Exec::new();

    let w = res.upload(&lcg_u8(ROWS * COLS, 7));
    let sw_h: Vec<f32> = (0..ROWS).map(|i| 0.001 + (i as f32) * 1e-6).collect();
    let sw = res.upload(&f32s(&sw_h));

    // W8A8 臂：q/sx 同形体
    let sx_h: Vec<f32> = (0..4096).map(|i| 0.01 + (i as f32) * 1e-7).collect();
    let sx = res.upload(&f32s(&sx_h));
    let (pw2, psw2, psx) = (res.ptr(w.id), res.ptr(sw.id), res.ptr(sx.id));

    for &m in &[256usize, 512, 1024, 2048] {
        let x = res.upload(&f16s(&lcg_f16(m * COLS, 11)));
        let y = res.zeros(m * ROWS * 2);
        let (pw, psw, px, py) = (res.ptr(w.id), res.ptr(sw.id), res.ptr(x.id), res.ptr(y.id));

        // warmup
        for _ in 0..5 {
            fire(&mut res, &mut exec, m, [pw, psw, px, py]);
        }
        res.stream.synchronize().expect("sync");

        let iters = if m >= 2048 { 20 } else { 40 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            fire(&mut res, &mut exec, m, [pw, psw, px, py]);
        }
        res.stream.synchronize().expect("sync");
        let dt = t0.elapsed().as_secs_f64() / iters as f64;

        let flop = 2.0 * m as f64 * ROWS as f64 * COLS as f64;
        let bytes = (ROWS * COLS) as f64            // int8 权重
            + (m * COLS * 2) as f64                  // f16 激活
            + (m * ROWS * 2) as f64; // f16 输出
        println!(
            "[mt-gemm a16] m={m:5}  {:.1} us   {:7.1} TFLOPS   {:6.0} GB/s",
            dt * 1e6,
            flop / dt / 1e12,
            bytes / dt / 1e9
        );

        // ---- W8A8 臂（同一形状、同一权重）----
        let q = res.upload(&lcg_u8(m * COLS, 13));
        let (pq, pqo) = (res.ptr(q.id), res.ptr(y.id));
        for _ in 0..5 {
            fire_a8(&mut res, &mut exec, m, [pw2, psw2, pq, psx, pqo, 0]);
        }
        res.stream.synchronize().expect("sync");
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            fire_a8(&mut res, &mut exec, m, [pw2, psw2, pq, psx, pqo, 0]);
        }
        res.stream.synchronize().expect("sync");
        let dt8 = t0.elapsed().as_secs_f64() / iters as f64;
        println!(
            "[mt-gemm a8 ] m={m:5}  {:.1} us   {:7.1} TFLOPS   {:6.0} GB/s",
            dt8 * 1e6,
            flop / dt8 / 1e12,
            bytes / dt8 / 1e9
        );
    }
}
