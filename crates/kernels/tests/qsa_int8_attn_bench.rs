//! **QSA int8 分页注意力（prefill 档）单元基准**（2026-12-09）
//!
//! 为什么要它：该核在引擎里是第二大项（248 ms / 1066 ms），但之前只能从
//! nsys 看"每发多少"，改一次要起整机 3 分钟。本台子按**生产几何**直发该核：
//!   T=1024（一个 chunk）、Hq=16、Hkv=2、D=256、page=32、W（selection 宽）
//!   可扫、每 token 的 valid 可扫 —— 用 raw launch + 设备同步计时，并可挂 ncu。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --features device --test qsa_int8_attn_bench -- --nocapture`
//! ncu：`... ncu_cli --set basic --kernel-name regex:qsa_sparse_attention_paged_warp_int8 \
//!        ./target/release/deps/qsa_int8_attn_bench-<hash> --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/attn/qsa_sparse_attention.cu");
const ENTRY: &str = "owl_qsa_sparse_attention_paged_warp_int8";
/// 张量核 prefill 版（同 ABI，grid=(T,1)）
const SRC_MMA: &str = include_str!("../cu/attn/qsa_prefill_attn_mma.cu");
const ENTRY_MMA: &str = "owl_qsa_prefill_attn_int8_mma_f16";
const SRC_S8: &str = include_str!("../cu/attn/qsa_prefill_attn_mma_s8.cu");
const ENTRY_S8: &str = "owl_qsa_prefill_attn_int8_mma_s8_f16";

fn compile_s8(ctx: &Arc<CudaContext>) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC_S8,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc s8");
    ctx.load_module(ptx)
        .expect("mod s8")
        .load_function(ENTRY_S8)
        .expect("fn s8")
}

fn compile_mma(ctx: &Arc<CudaContext>) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC_MMA,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc mma");
    ctx.load_module(ptx)
        .expect("mod mma")
        .load_function(ENTRY_MMA)
        .expect("fn mma")
}

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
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
        .load_function(ENTRY)
        .expect("fn")
}

/// 生产几何的一次发射：T/Hq/Hkv/D/page 固定，`w` 与 `valid_len` 可扫。
#[allow(clippy::too_many_arguments)] // benchmark 形状参数显式展开
fn run(
    ctx: &Arc<CudaContext>,
    f: &CudaFunction,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    page: usize,
    w: usize,
    valid_len: usize,
    mma: bool,
) -> f64 {
    let stream = ctx.default_stream();
    let n_pages = t.div_ceil(page) + 2;
    // ---- K/V 池（int8）+ scale 面 ----
    let nb = n_pages;
    let kpool: Vec<i8> = (0..nb * page * hkv * d)
        .map(|i| (((i * 13 + 7) % 255) as i32 - 127) as i8)
        .collect();
    let vpool: Vec<i8> = (0..nb * page * hkv * d)
        .map(|i| (((i * 29 + 5) % 255) as i32 - 127) as i8)
        .collect();
    let ksc: Vec<u16> = (0..nb * page * hkv * 8)
        .map(|i| half::f16::from_f32(0.004 + (i % 7) as f32 * 0.001).to_bits())
        .collect();
    let vsc: Vec<u16> = (0..nb * page * hkv)
        .map(|i| half::f16::from_f32(0.004 + (i % 5) as f32 * 0.001).to_bits())
        .collect();
    // ---- q/gate（f16）----
    let q: Vec<u16> = (0..t * hq * d)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0 - 0.5) * 0.8).to_bits())
        .collect();
    let gate: Vec<u16> = vec![half::f16::from_f32(0.5).to_bits(); t * hq * d];
    // ---- selection / valid / 页表 / token→req ----
    let npool = nb * page;
    let sel: Vec<i32> = (0..t * w)
        .map(|i| {
            let (tt, j) = (i / w, i % w);
            if j < valid_len {
                ((tt * 3 + j * 17) % npool) as i32
            } else {
                -1
            }
        })
        .collect();
    let valid: Vec<u32> = vec![valid_len as u32; t];
    let bt: Vec<f32> = (0..n_pages).map(|i| i as f32).collect();
    let t2r: Vec<u32> = vec![0; t];
    let dep: Vec<u32> = vec![0; 1];

    let mut dk = unsafe { stream.alloc::<i8>(kpool.len()) }.unwrap();
    let mut dv = unsafe { stream.alloc::<i8>(vpool.len()) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(ksc.len()) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(vsc.len()) }.unwrap();
    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gate.len()) }.unwrap();
    let mut ds = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<u32>(t) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(bt.len()) }.unwrap();
    let mut dt2r = unsafe { stream.alloc::<u32>(t) }.unwrap();
    let mut ddep = unsafe { stream.alloc::<u32>(1) }.unwrap();
    let dout = unsafe { stream.alloc::<u16>(t * hq * d) }.unwrap();
    stream.memcpy_htod(&kpool, &mut dk).unwrap();
    stream.memcpy_htod(&vpool, &mut dv).unwrap();
    stream.memcpy_htod(&ksc, &mut dks).unwrap();
    stream.memcpy_htod(&vsc, &mut dvs).unwrap();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&gate, &mut dg).unwrap();
    stream.memcpy_htod(&sel, &mut ds).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&t2r, &mut dt2r).unwrap();
    stream.memcpy_htod(&dep, &mut ddep).unwrap();

    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (t2rp, _) = dt2r.device_ptr(&stream);
    let (depp, _) = ddep.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, n_pages as i32);
    let cfg = LaunchConfig {
        grid_dim: if mma {
            (t as u32, 1, 1)
        } else {
            (t as u32, hq.div_ceil(8) as u32, 1)
        },
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let launch = || unsafe {
        stream
            .launch_builder(f)
            .arg(&qp)
            .arg(&kp)
            .arg(&ksp)
            .arg(&vp)
            .arg(&vsp)
            .arg(&gp)
            .arg(&sp)
            .arg(&valp)
            .arg(&btp)
            .arg(&t2rp)
            .arg(&depp)
            .arg(&ti)
            .arg(&hqi)
            .arg(&hkvi)
            .arg(&di)
            .arg(&wi)
            .arg(&pi)
            .arg(&mpi)
            .arg(&op)
            .launch(cfg)
            .expect("launch");
    };
    for _ in 0..3 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best * 1e6 / 20.0
}

#[test]
fn qsa_int8_prefill_shape() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let f = compile(&ctx);
    let fm = compile_mma(&ctx);
    let fs8 = compile_s8(&ctx);
    eprintln!("[qsa-attn] device = {}", ctx.name().unwrap_or_default());
    // 生产：T=1024 chunk、W=ctx/compress（ctx 4096 ⇒ 1024；8192 ⇒ 2048）
    for (w, valid) in [(1024usize, 1024usize), (2048, 2048), (512, 512)] {
        let us = run(&ctx, &f, 1024, 16, 2, 256, 32, w, valid, false);
        let usm = run(&ctx, &fm, 1024, 16, 2, 256, 32, w, valid, true);
        let us8 = run(&ctx, &fs8, 1024, 16, 2, 256, 32, w, valid, true);
        let items = 1024.0 * 16.0 * valid as f64;
        eprintln!(
            "[qsa-attn] T=1024 W={w:5} valid={valid:5}: 标量核 {us:8.1} µs ({:5.2} G item/s) |              mma-f16 {usm:8.1} µs ({:5.2} G item/s, {:.2}×) | **mma-s8 {us8:8.1} µs ({:5.2} G item/s, {:.2}×)**",
            items / (us * 1e-6) / 1e9,
            items / (usm * 1e-6) / 1e9,
            us / usm,
            items / (us8 * 1e-6) / 1e9,
            us / us8
        );
    }
}
