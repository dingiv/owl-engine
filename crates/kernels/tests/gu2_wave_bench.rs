//! **专家 gate|up 的波量化台**（2026-12-14）：扫 `GU2_BN` / 线程数，看它是不是「波不满 ⇒ 延迟界」。
//!
//! 背景（我们自己的 ncu，写在内核注释里）：`gu2_body` 生产内 DRAM **47.6%** / occupancy **25.9%** /
//! 118 regs ⇒ 4 CTA/SM ⇒ **延迟受限**。而 grid = (rows/BN, E=256) 里只有「有 entry 的专家」干活：
//! T=3 时 ≈ 8 个专家 × (1024/32=32) 瓦片 = **256 个 CTA**，而 82 SM × 4 = **328 个槽** ⇒
//! **不足一波**，尾部就是全部 ⇒ 带宽只有 ~380 GB/s（Strata 同位 766 GB/s）。
//!
//! 判据：同一份算术（逐 bit 相同）下，找到能把有效带宽抬上去的几何；
//! 台子直接报 µs / GB/s / 换算波数。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels --test gu2_wave_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>, opts: &[&str]) -> CudaFunction {
    let src = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");
    let mut extra: Vec<String> = Vec::new();
    extra.extend(opts.iter().map(|s| s.to_string()));
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            options: extra,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("nvrtc {opts:?}: {e}"));
    ctx.load_module(ptx)
        .expect("mod")
        .load_function("owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16")
        .expect("fn")
}

#[test]
fn gu2_wave_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    const ROWS: usize = 1024; // gate|up 合并 bank 的行数（2·n_ff）
    const COLS: usize = 2048;
    const GROUPS: usize = COLS / 32;
    const E: usize = 256;
    const NE: usize = 8; // 本轮用到的专家数（T=3 典型）
    const PER: usize = 3; // 每个专家 3 个 entry
    let n = NE * PER;

    let wl = E * ROWS * (COLS / 2);
    let w: Vec<u8> = (0..wl).map(|i| ((i * 7 + 13) % 251) as u8).collect();
    let sl = E * ROWS * GROUPS;
    let s: Vec<u16> = (0..sl)
        .map(|i| half::f16::from_f32(0.001 + ((i % 97) as f32) * 0.0001).to_bits())
        .collect();
    let zl = E * (ROWS / 8) * GROUPS;
    let zp: Vec<u32> = (0..zl).map(|i| ((i * 5) % 0x9999_9999) as u32).collect();
    let mut off = vec![0f32; E + 1];
    for e in 0..E {
        off[e + 1] = off[e] + if e < NE { PER as f32 } else { 0.0 };
    }
    let x: Vec<u16> = (0..n * COLS)
        .map(|i| half::f16::from_f32(((i * 13 % 101) as f32 / 101.0) - 0.5).to_bits())
        .collect();
    let src_row: Vec<f32> = (0..n).map(|i| i as f32).collect();

    let mut dw = unsafe { stream.alloc::<u8>(wl) }.unwrap();
    let mut ds = unsafe { stream.alloc::<u16>(sl) }.unwrap();
    let mut dz = unsafe { stream.alloc::<u32>(zl) }.unwrap();
    let mut doff = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
    let mut dx = unsafe { stream.alloc::<u16>(n * COLS) }.unwrap();
    let mut dsrc = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let dy = unsafe { stream.alloc::<u16>(n * (ROWS / 2)) }.unwrap();
    stream.memcpy_htod(&w, &mut dw).unwrap();
    stream.memcpy_htod(&s, &mut ds).unwrap();
    stream.memcpy_htod(&zp, &mut dz).unwrap();
    stream.memcpy_htod(&off, &mut doff).unwrap();
    stream.memcpy_htod(&x, &mut dx).unwrap();
    stream.memcpy_htod(&src_row, &mut dsrc).unwrap();
    let (wp, _) = dw.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (zp_, _) = dz.device_ptr(&stream);
    let (offp, _) = doff.device_ptr(&stream);
    let (xp, _) = dx.device_ptr(&stream);
    let (srcp, _) = dsrc.device_ptr(&stream);
    let (yp, _) = dy.device_ptr(&stream);
    let (ni, ri, ci, gi, ei) = (n as i32, ROWS as i32, COLS as i32, GROUPS as i32, E as i32);

    // 有效字节 = **每个有 entry 的专家读一次 gate+up 的整块**（内核按 expert 去重）
    let bytes = (NE * ROWS * (COLS / 2)) as f64;
    for (tag, opts, bn, threads) in [
        ("基线 BN32/T128", vec![], 32u32, 128u32),
        ("BN16/T128", vec!["-DGU2_BN=16"], 16, 128),
        (
            "BN64/T256",
            vec!["-DGU2_BN=64", "-DGU2_THREADS=256"],
            64,
            256,
        ),
        ("BN16/T64", vec!["-DGU2_BN=16", "-DGU2_THREADS=64"], 16, 64),
    ] {
        let f = compile(&ctx, &opts);
        let run = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&offp)
                .arg(&srcp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&ni)
                .arg(&ri)
                .arg(&ci)
                .arg(&gi)
                .arg(&ei)
                .arg(&yp)
                .launch(LaunchConfig {
                    grid_dim: ((ROWS as u32).div_ceil(bn), NE as u32, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("gu2");
        };
        for _ in 0..3 {
            run();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..30 {
            let t0 = std::time::Instant::now();
            run();
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let us = best * 1e6;
        let ctas = (ROWS as f64 / bn as f64) * NE as f64;
        let waves = ctas / (82.0 * 4.0);
        eprintln!(
            "[gu2-wave] {tag:14} → {us:7.1} µs · {:.0} GB/s · CTA {ctas:.0} · 波 {waves:.2}",
            bytes / (us * 1e-6) / 1e9
        );
    }
}
