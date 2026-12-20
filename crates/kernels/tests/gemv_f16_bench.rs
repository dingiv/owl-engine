//! **小 m F16 matvec 台子**（2026-12-14 刀 A1）：`owl_gemv_f16` vs host f32 金标 + 计时。
//!
//! 用途：MTP 草稿层的 F16 稠密件（m ≤ 4）原本走 cuBLAS `matmul_nt`，实测 95 µs/步；
//! 本核按字节地板（k=n=2048 ⇒ 8 MB ⇒ ~9 µs）写。门：**数值对 host f32 金标
//! 相对误差 ≤ 2e-2**（f16 域，float 累加）且**非零**（防空跑）。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels --test gemv_f16_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    let src = include_str!("../cu/elems/gemv_f16.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function("owl_gemv_f16")
        .expect("fn")
}

#[test]
fn gemv_f16_matches_host() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx);

    const K: usize = 2048;
    const N: usize = 2048;
    for &m in &[1usize, 2, 4] {
        // 伪随机 f16（±0.05，模拟激活/权重尺度）
        let mk = |len: usize, seed: usize| -> Vec<u16> {
            (0..len)
                .map(|i| {
                    let v = (((i * 37 + seed * 11) % 101) as f32 / 101.0 - 0.5) * 0.1;
                    half::f16::from_f32(v).to_bits()
                })
                .collect()
        };
        let x = mk(m * K, 1);
        let w = mk(N * K, 2);

        // host 金标（f32）
        let mut want = vec![0f32; m * N];
        for r in 0..m {
            for o in 0..N {
                let mut acc = 0f32;
                for c in 0..K {
                    acc += half::f16::from_bits(x[r * K + c]).to_f32()
                        * half::f16::from_bits(w[o * K + c]).to_f32();
                }
                want[r * N + o] = acc;
            }
        }

        let mut dx = unsafe { stream.alloc::<u16>(m * K) }.unwrap();
        let mut dw = unsafe { stream.alloc::<u16>(N * K) }.unwrap();
        let dy = unsafe { stream.alloc::<u16>(m * N) }.unwrap();
        stream.memcpy_htod(&x, &mut dx).unwrap();
        stream.memcpy_htod(&w, &mut dw).unwrap();
        let (xp, _) = dx.device_ptr(&stream);
        let (wp, _) = dw.device_ptr(&stream);
        let (yp, _) = dy.device_ptr(&stream);
        let (mi, ki, ni) = (m as i32, K as i32, N as i32);
        let run = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&wp)
                .arg(&yp)
                .arg(&mi)
                .arg(&ki)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: ((N as u32).div_ceil(8), m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("gemv");
        };
        for _ in 0..5 {
            run();
        }
        stream.synchronize().unwrap();
        let mut got = vec![0u16; m * N];
        stream.memcpy_dtoh(&dy, &mut got).unwrap();

        let mut worst = 0f32;
        let mut nonzero = 0usize;
        for i in 0..m * N {
            let g = half::f16::from_bits(got[i]).to_f32();
            if g != 0.0 {
                nonzero += 1;
            }
            let rel = (g - want[i]).abs() / want[i].abs().max(1e-3);
            worst = worst.max(rel);
        }

        let mut best = f64::MAX;
        for _ in 0..50 {
            let t0 = std::time::Instant::now();
            run();
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let us = best * 1e6;
        let gbs = (m * K * 2 + N * K * 2) as f64 / (us * 1e-6) / 1e9;
        eprintln!(
            "[gemv-f16] m={m} k={K} n={N} → {us:.1} µs · {gbs:.0} GB/s · max rel Δ={worst:.2e} · 非零 {nonzero}"
        );
        assert!(nonzero > m * N / 2, "m={m}: 输出大面积为 0，台子无效");
        assert!(worst < 2e-2, "m={m}: 与 host 金标偏差过大 {worst}");
    }
}

#[test]
fn gemv_f16_multi_matches_host() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let src = include_str!("../cu/elems/gemv_f16.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    let f = ctx
        .load_module(ptx)
        .expect("mod")
        .load_function("owl_gemv_f16_multi")
        .expect("fn");
    const K: usize = 2048;
    const N: usize = 2048;
    let m = 5usize;
    let mk = |len: usize, seed: usize| -> Vec<u16> {
        (0..len)
            .map(|i| {
                let v = (((i * 37 + seed * 11) % 101) as f32 / 101.0 - 0.5) * 0.1;
                half::f16::from_f32(v).to_bits()
            })
            .collect()
    };
    let x = mk(m * K, 1);
    let w = mk(N * K, 2);
    let mut want = vec![0f32; m * N];
    for r in 0..m {
        for o in 0..N {
            let mut acc = 0f32;
            for c in 0..K {
                acc += half::f16::from_bits(x[r * K + c]).to_f32()
                    * half::f16::from_bits(w[o * K + c]).to_f32();
            }
            want[r * N + o] = acc;
        }
    }
    let dx = stream.clone_htod(&x).unwrap();
    let dw = stream.clone_htod(&w).unwrap();
    let dy = stream.clone_htod(&vec![0u16; m * N]).unwrap();
    let (xp, _) = dx.device_ptr(&stream);
    let (wp, _) = dw.device_ptr(&stream);
    let (yp, _) = dy.device_ptr(&stream);
    let (mi, ki, ni) = (m as i32, K as i32, N as i32);
    let run = || unsafe {
        stream
            .launch_builder(&f)
            .arg(&xp)
            .arg(&wp)
            .arg(&yp)
            .arg(&mi)
            .arg(&ki)
            .arg(&ni)
            .launch(LaunchConfig {
                grid_dim: ((N as u32).div_ceil(16), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (m * 576 * 2) as u32,
            })
            .expect("launch");
    };
    for _ in 0..2000 {
        run();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..100 {
        let t0 = std::time::Instant::now();
        run();
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    eprintln!("[gemv-f16-multi] n={N} k={K} m={m} -> {:.1} us weight_eff={:.0} GB/s", best*1e6, (N*K*2) as f64/best/1e9);
    let mut got = vec![0u16; m * N];
    stream.memcpy_dtoh(&dy, &mut got).unwrap();
    let mut worst = 0f32;
    for i in 0..m * N {
        let g = half::f16::from_bits(got[i]).to_f32();
        let rel = (g - want[i]).abs() / want[i].abs().max(1e-3);
        worst = worst.max(rel);
    }
    eprintln!("[gemv-f16-multi] m={m} k={K} n={N} max rel Δ={worst:.2e}");
    assert!(worst < 2e-2, "与 host 金标偏差过大 {worst}");
}
