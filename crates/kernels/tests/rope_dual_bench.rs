//! **q/k 双路 rope 台子**（2026-12-13，先单算子）
//!
//! 目标：Qwen4 每个全层 q/k rope 两发（20 发/轮，4.8µs/发）→ 一发。
//! 对照：A) 两次 `owl_rope_half_partial_f16`；B) 一次 `owl_rope_half_partial_dual_f16`。
//! 门：两臂的 q/k 输出**逐字节相同**；计时 L2 冲刷 + 暖机。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test rope_dual_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/elems/rope_f32.cu");

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn f16s(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            half::f16::from_f32(((x % 2001) as f32 - 1000.0) / 1000.0).to_bits()
        })
        .collect()
}

const T: usize = 5;
const HQ: usize = 16;
const HK: usize = 2;
const HD: usize = 256;
const HALF: usize = 32;
const MAXPOS: usize = 64;

#[test]
fn rope_dual_vs_two_launches() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[rope2] device = {}", ctx.name().unwrap_or_default());

    let f_one = compile(&ctx, "owl_rope_half_partial_f16");
    let f_dual = compile(&ctx, "owl_rope_half_partial_dual_f16");

    let q = f16s(T * HQ * HD, 0x11);
    let k = f16s(T * HK * HD, 0x22);
    let cos = f16s(MAXPOS * HALF, 0x33);
    let sin = f16s(MAXPOS * HALF, 0x44);
    let pos: Vec<f32> = (0..T).map(|i| (i * 3) as f32).collect();

    let d_q = stream.memcpy_stod(&q).unwrap();
    let d_k = stream.memcpy_stod(&k).unwrap();
    let d_cos = stream.memcpy_stod(&cos).unwrap();
    let d_sin = stream.memcpy_stod(&sin).unwrap();
    let d_pos = stream.memcpy_stod(&pos).unwrap();
    let mut oq1 = stream.alloc_zeros::<u16>(T * HQ * HD).unwrap();
    let mut ok1 = stream.alloc_zeros::<u16>(T * HK * HD).unwrap();
    let mut oq2 = stream.alloc_zeros::<u16>(T * HQ * HD).unwrap();
    let mut ok2 = stream.alloc_zeros::<u16>(T * HK * HD).unwrap();

    let cfg = LaunchConfig {
        grid_dim: (T as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let run_two =
        |oq: &mut cudarc::driver::CudaSlice<u16>, ok: &mut cudarc::driver::CudaSlice<u16>| unsafe {
            stream
                .launch_builder(&f_one)
                .arg(&d_q)
                .arg(&d_cos)
                .arg(&d_sin)
                .arg(&d_pos)
                .arg(&HQ)
                .arg(&HD)
                .arg(&HALF)
                .arg(oq)
                .launch(cfg)
                .unwrap();
            stream
                .launch_builder(&f_one)
                .arg(&d_k)
                .arg(&d_cos)
                .arg(&d_sin)
                .arg(&d_pos)
                .arg(&HK)
                .arg(&HD)
                .arg(&HALF)
                .arg(ok)
                .launch(cfg)
                .unwrap();
        };
    let run_dual =
        |oq: &mut cudarc::driver::CudaSlice<u16>, ok: &mut cudarc::driver::CudaSlice<u16>| unsafe {
            stream
                .launch_builder(&f_dual)
                .arg(&d_q)
                .arg(&d_k)
                .arg(&d_cos)
                .arg(&d_sin)
                .arg(&d_pos)
                .arg(&HQ)
                .arg(&HK)
                .arg(&HD)
                .arg(&HALF)
                .arg(oq)
                .arg(ok)
                .launch(cfg)
                .unwrap();
        };

    run_two(&mut oq1, &mut ok1);
    run_dual(&mut oq2, &mut ok2);
    stream.synchronize().unwrap();
    assert_eq!(
        stream.memcpy_dtov(&oq1).unwrap(),
        stream.memcpy_dtov(&oq2).unwrap(),
        "q 逐字节不等"
    );
    assert_eq!(
        stream.memcpy_dtov(&ok1).unwrap(),
        stream.memcpy_dtov(&ok2).unwrap(),
        "k 逐字节不等"
    );
    eprintln!(
        "[rope2] 逐字节门通过（q {} / k {} elems）",
        T * HQ * HD,
        T * HK * HD
    );

    let flush = vec![0u8; 32 << 20];
    let mut d_flush = stream.memcpy_stod(&flush).unwrap();
    let mut flush_l2 = || {
        stream.memcpy_htod(&flush, &mut d_flush).unwrap();
    };
    let mut bench = |name: &str, f: &mut dyn FnMut()| -> f64 {
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 300 {
            for _ in 0..50 {
                f();
            }
            stream.synchronize().unwrap();
        }
        let mut ts = Vec::new();
        for _ in 0..7 {
            flush_l2();
            stream.synchronize().unwrap();
            let t = Instant::now();
            f();
            stream.synchronize().unwrap();
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("[rope2] {name:>18} {:7.4} ms", ts[ts.len() / 2]);
        ts[ts.len() / 2]
    };

    let ms2 = bench("A: 2 发", &mut || run_two(&mut oq1, &mut ok1));
    let ms1 = bench("B: 1 发 dual", &mut || run_dual(&mut oq2, &mut ok2));
    eprintln!(
        "[rope2] 判决: 2 发 {ms2:.4} → 1 发 {ms1:.4} ms（{:+.1}%）；10 层折算 −{:.0} µs/轮",
        (ms1 / ms2 - 1.0) * 100.0,
        (ms2 - ms1) * 10.0 * 1e3
    );
    assert!(ms1 < ms2, "dual 没有更快（{ms2:.4} → {ms1:.4}）");
}
