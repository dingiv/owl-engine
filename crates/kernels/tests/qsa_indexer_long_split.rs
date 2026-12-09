//! 长上下文 decode indexer：多 CTA split（全局 scores + radix）vs big 核逐位对拍/计时。
//! G=65536（262K ctx）、T=5、budget=2048（gb=512）。
//! 跑法：CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!   -p owl-kernels --no-default-features --features device,arch-sm86 \
//!   --test qsa_indexer_long_split -- --nocapture

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const T: usize = 5;
const HQ: usize = 4;
const D: usize = 128;
const COMPRESS: usize = 4;
const BUDGET: usize = 2048;
const W: usize = BUDGET + COMPRESS - 1;
const GB: usize = BUDGET / COMPRESS;
const STATES: usize = 32;
const BLOCKS: usize = 2048;
const GMAX: usize = BLOCKS * STATES; // 65536
const SPLITS: usize = {
    let s = 64 / T;
    if s < 12 {
        s
    } else {
        12
    }
};

fn compile(ctx: &Arc<CudaContext>) -> (CudaFunction, CudaFunction) {
    let src = include_str!("../cu/attn/qsa_indexer.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_indexer)");
    let module = ctx.load_module(ptx).expect("module");
    (
        module
            .load_function("owl_qsa_indexer_select_paged_big_f16")
            .expect("big"),
        module
            .load_function("owl_qsa_indexer_select_paged_split_f16")
            .expect("split"),
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_big(
    stream: &Arc<cudarc::driver::CudaStream>,
    f: &CudaFunction,
    q: &cudarc::driver::CudaSlice<u16>,
    k: &cudarc::driver::CudaSlice<u16>,
    bt: &cudarc::driver::CudaSlice<i32>,
    t2r: &cudarc::driver::CudaSlice<i32>,
    vis: &cudarc::driver::CudaSlice<i32>,
    pos: &cudarc::driver::CudaSlice<i32>,
    sel: &mut cudarc::driver::CudaSlice<i32>,
    val: &mut cudarc::driver::CudaSlice<i32>,
) {
    let (qp, _) = q.device_ptr(stream);
    let (kp, _) = k.device_ptr(stream);
    let (btp, _) = bt.device_ptr(stream);
    let (t2rp, _) = t2r.device_ptr(stream);
    let (visp, _) = vis.device_ptr(stream);
    let (posp, _) = pos.device_ptr(stream);
    let (selp, _) = sel.device_ptr(stream);
    let (valp, _) = val.device_ptr(stream);
    unsafe {
        stream
            .launch_builder(f)
            .arg(&qp)
            .arg(&kp)
            .arg(&btp)
            .arg(&t2rp)
            .arg(&visp)
            .arg(&posp)
            .arg(&(T as i32))
            .arg(&(GMAX as i32))
            .arg(&(HQ as i32))
            .arg(&(D as i32))
            .arg(&(BUDGET as i32))
            .arg(&(COMPRESS as i32))
            .arg(&(W as i32))
            .arg(&(STATES as i32))
            .arg(&(BLOCKS as i32))
            .arg(&selp)
            .arg(&valp)
            .launch(LaunchConfig {
                grid_dim: (T as u32, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 73744,
            })
            .expect("launch big");
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_split(
    stream: &Arc<cudarc::driver::CudaStream>,
    f: &CudaFunction,
    q: &cudarc::driver::CudaSlice<u16>,
    k: &cudarc::driver::CudaSlice<u16>,
    bt: &cudarc::driver::CudaSlice<i32>,
    t2r: &cudarc::driver::CudaSlice<i32>,
    vis: &cudarc::driver::CudaSlice<i32>,
    pos: &cudarc::driver::CudaSlice<i32>,
    scores: &mut cudarc::driver::CudaSlice<f32>,
    sel: &mut cudarc::driver::CudaSlice<i32>,
    ctr: &mut cudarc::driver::CudaSlice<u32>,
    out: &mut cudarc::driver::CudaSlice<i32>,
    val: &mut cudarc::driver::CudaSlice<i32>,
) {
    stream.memset_zeros(ctr).unwrap();
    let (qp, _) = q.device_ptr(stream);
    let (kp, _) = k.device_ptr(stream);
    let (btp, _) = bt.device_ptr(stream);
    let (t2rp, _) = t2r.device_ptr(stream);
    let (visp, _) = vis.device_ptr(stream);
    let (posp, _) = pos.device_ptr(stream);
    let (sp, _) = scores.device_ptr(stream);
    let (selp, _) = sel.device_ptr(stream);
    let (ctrp, _) = ctr.device_ptr(stream);
    let (op, _) = out.device_ptr(stream);
    let (vp, _) = val.device_ptr(stream);
    unsafe {
        stream
            .launch_builder(f)
            .arg(&qp)
            .arg(&kp)
            .arg(&btp)
            .arg(&t2rp)
            .arg(&visp)
            .arg(&posp)
            .arg(&(T as i32))
            .arg(&(GMAX as i32))
            .arg(&(HQ as i32))
            .arg(&(D as i32))
            .arg(&(BUDGET as i32))
            .arg(&(COMPRESS as i32))
            .arg(&(W as i32))
            .arg(&(STATES as i32))
            .arg(&(BLOCKS as i32))
            .arg(&sp)
            .arg(&selp)
            .arg(&ctrp)
            .arg(&op)
            .arg(&vp)
            .launch(LaunchConfig {
                grid_dim: (T as u32, SPLITS as u32, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: (HQ * D * 4) as u32,
            })
            .expect("launch split");
    }
}

fn lcg_half(n: usize, seed: u32) -> Vec<u16> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            half::f16::from_f32(((x >> 8) as f32 / 16777216.0 - 0.5) * 0.3).to_bits()
        })
        .collect()
}

#[test]
fn long_split_matches_big() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (fb, fs) = compile(&ctx);
    fb.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        73744,
    ).expect("opt-in big smem");

    let qh = lcg_half(T * HQ * D, 91);
    let kh = lcg_half(GMAX * D, 97);
    let bt: Vec<i32> = (0..BLOCKS as i32).collect();
    let t2r = vec![0i32; T];
    let vis = vec![GMAX as i32; T];
    let pos = vec![(GMAX * COMPRESS - 1) as i32; T];
    let mut dq = unsafe { stream.alloc::<u16>(qh.len()) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u16>(kh.len()) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<i32>(bt.len()) }.unwrap();
    let mut dt2r = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dvis = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dpos = unsafe { stream.alloc::<i32>(T) }.unwrap();
    stream.memcpy_htod(&qh, &mut dq).unwrap();
    stream.memcpy_htod(&kh, &mut dk).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&t2r, &mut dt2r).unwrap();
    stream.memcpy_htod(&vis, &mut dvis).unwrap();
    stream.memcpy_htod(&pos, &mut dpos).unwrap();

    let mut out_b = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut val_b = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut out_s = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut val_s = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut scores = unsafe { stream.alloc::<f32>(T * GMAX) }.unwrap();
    let mut sel = unsafe { stream.alloc::<i32>(T * GB) }.unwrap();
    let mut ctr = unsafe { stream.alloc::<u32>(T) }.unwrap();

    launch_big(
        &stream, &fb, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_b, &mut val_b,
    );
    launch_split(
        &stream,
        &fs,
        &dq,
        &dk,
        &dbt,
        &dt2r,
        &dvis,
        &dpos,
        &mut scores,
        &mut sel,
        &mut ctr,
        &mut out_s,
        &mut val_s,
    );
    stream.synchronize().unwrap();
    let mut b = vec![0i32; T * W];
    let mut s = vec![0i32; T * W];
    let mut vb = vec![0i32; T];
    let mut vs = vec![0i32; T];
    stream.memcpy_dtoh(&out_b, &mut b).unwrap();
    stream.memcpy_dtoh(&out_s, &mut s).unwrap();
    stream.memcpy_dtoh(&val_b, &mut vb).unwrap();
    stream.memcpy_dtoh(&val_s, &mut vs).unwrap();
    assert_eq!(vb, vs, "big/split valid 不同");
    assert_eq!(b, s, "big/split selection 必须逐位一致");

    let iters = 10;
    let t0 = Instant::now();
    for _ in 0..iters {
        launch_big(
            &stream, &fb, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_b, &mut val_b,
        );
    }
    stream.synchronize().unwrap();
    let big_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let t1 = Instant::now();
    for _ in 0..iters {
        launch_split(
            &stream,
            &fs,
            &dq,
            &dk,
            &dbt,
            &dt2r,
            &dvis,
            &dpos,
            &mut scores,
            &mut sel,
            &mut ctr,
            &mut out_s,
            &mut val_s,
        );
    }
    stream.synchronize().unwrap();
    let split_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!("[qsa-long-split] G={GMAX} T={T} S={SPLITS}: big {big_us:.1} µs · split {split_us:.1} µs ⇒ {:.2}×",
              big_us / split_us);
}
