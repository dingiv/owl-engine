//! QSA indexer operator bench: production-like G=512, T=8, D=128.
//!
//! Compares block=128 (old) vs block=1024 (new parallel scoring) on the same
//! input, checks selection is identical, and prints µs/launch.
//!
//! `OWL_TEST_DEVICE=3 cargo test -p owl-kernels --test qsa_indexer_bench -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use std::time::Instant;

#[test]
fn qsa_indexer_paged_block_bench() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        eprintln!("OWL_TEST_DEVICE 未设 ⇒ skip");
        return;
    };
    let t = 8usize;
    let hq = 4usize;
    let d = 128usize;
    let compress = 4usize;
    let g = 512usize;
    let budget = 2048usize;
    let states = 4usize;
    let w = budget + compress - 1;
    let gb = budget / compress;
    let pages = g.div_ceil(states);

    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = if let Ok(path) = std::env::var("QSA_CUBIN") {
        ctx.load_module(cudarc::nvrtc::Ptx::from_file(path))
            .expect("cubin module")
            .load_function("owl_qsa_indexer_select_paged_f16")
            .expect("fn")
    } else {
        let src = include_str!("../cu/attn/qsa_indexer.cu");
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
            .expect("module")
            .load_function("owl_qsa_indexer_select_paged_f16")
            .expect("fn")
    };

    let q: Vec<u16> = (0..t * hq * d)
        .map(|i| half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 0.1).to_bits())
        .collect();
    let kc: Vec<u16> = (0..pages * states * d)
        .map(|i| half::f16::from_f32(((i * 53 % 89) as f32 / 89.0 - 0.5) * 0.2).to_bits())
        .collect();
    let bt: Vec<i32> = (0..pages as i32).collect();
    let req = vec![0i32; t];
    let vis = vec![g as i32; t];
    let pos = vec![(budget - 1) as i32; t];

    let mut dq = unsafe { stream.alloc::<u16>(q.len()).unwrap() };
    let mut dk = unsafe { stream.alloc::<u16>(kc.len()).unwrap() };
    let mut dbt = unsafe { stream.alloc::<i32>(bt.len()).unwrap() };
    let mut drq = unsafe { stream.alloc::<i32>(t).unwrap() };
    let mut dv = unsafe { stream.alloc::<i32>(t).unwrap() };
    let mut dp = unsafe { stream.alloc::<i32>(t).unwrap() };
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&kc, &mut dk).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&req, &mut drq).unwrap();
    stream.memcpy_htod(&vis, &mut dv).unwrap();
    stream.memcpy_htod(&pos, &mut dp).unwrap();

    let mut dsel = unsafe { stream.alloc::<i32>(t * w).unwrap() };
    let mut dval = unsafe { stream.alloc::<i32>(t).unwrap() };
    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (pp, _) = dp.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (ti, gi, hqi, di) = (t as i32, g as i32, hq as i32, d as i32);
    let (bi, ci, wi) = (budget as i32, compress as i32, w as i32);
    let (si, mpi) = (states as i32, pages as i32);
    let smem = (4 * (2 * g + d + gb)) as u32;

    let launch = |block: u32,
                  out: &mut cudarc::driver::CudaSlice<i32>,
                  valid: &mut cudarc::driver::CudaSlice<i32>| {
        stream.memset_zeros(out).unwrap();
        stream.memset_zeros(valid).unwrap();
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&qp)
                .arg(&kp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&vp)
                .arg(&pp)
                .arg(&ti)
                .arg(&gi)
                .arg(&hqi)
                .arg(&di)
                .arg(&bi)
                .arg(&ci)
                .arg(&wi)
                .arg(&si)
                .arg(&mpi)
                .arg(&sp)
                .arg(&valp)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("launch");
        }
        stream.synchronize().unwrap();
    };

    launch(128, &mut dsel, &mut dval);
    let mut old = vec![0i32; t * w];
    stream.memcpy_dtoh(&dsel, &mut old).unwrap();
    launch(1024, &mut dsel, &mut dval);
    let mut new = vec![0i32; t * w];
    stream.memcpy_dtoh(&dsel, &mut new).unwrap();
    assert_eq!(old, new, "block 128 vs 1024 selection 必须逐位一致");
    // **选择指纹**（改核前后必须一致：只允许改"何时取数"，不许改算术）
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in &new {
        h = (h ^ (v as u32 as u64)).wrapping_mul(0x100_0000_01b3);
    }
    println!("[qsa-indexer-bench] G={g} T={t} W={w} selection exact; 指纹={h:016x}");

    // **块大小 × T 扫描**（2026-12-08）：生产档把 block 钉在 D=128，而核的
    // 打分/名次都可任意 blockDim ⇒ 量清楚最优点（选择结果已证逐位一致）。
    for block in [128u32, 256, 512, 1024] {
        for tt in [t, 5usize] {
            let ti2 = tt as i32;
            let mut l = |out: &mut cudarc::driver::CudaSlice<i32>,
                         valid: &mut cudarc::driver::CudaSlice<i32>| unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&btp)
                    .arg(&rqp)
                    .arg(&vp)
                    .arg(&pp)
                    .arg(&ti2)
                    .arg(&gi)
                    .arg(&hqi)
                    .arg(&di)
                    .arg(&bi)
                    .arg(&ci)
                    .arg(&wi)
                    .arg(&si)
                    .arg(&mpi)
                    .arg(out)
                    .arg(valid)
                    .launch(LaunchConfig {
                        grid_dim: (tt as u32, 1, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: smem,
                    })
                    .expect("launch");
            };
            for _ in 0..5 {
                l(&mut dsel, &mut dval);
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..50 {
                    l(&mut dsel, &mut dval);
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            println!(
                "[qsa-indexer-bench] block={block:5} T={tt} ⇒ {:7.1} µs/launch",
                best * 1e6 / 50.0
            );
        }
    }

    for block in [128u32, 1024u32] {
        launch(block, &mut dsel, &mut dval);
        let t0 = Instant::now();
        for _ in 0..50 {
            launch(block, &mut dsel, &mut dval);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        println!("[qsa-indexer-bench] block={block:<4} {us:8.1} µs/launch");
    }
}
