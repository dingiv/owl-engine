//! **QSA 稀疏注意力：按 cell 分块核（自写）—— 单元基准 + 对拍**（2026-12-08）。
//!
//! 被测：`owl_qsa_attn_chunk_int8` + `owl_qsa_attn_merge_int8`
//! （`cu/attn/qsa_sparse_attention.cu`；形态 = 一 block 64 cells，一次 K/V 读供
//! G 个 head，跨 chunk 归并）。
//! 对照：现有 `owl_qsa_sparse_attention_paged_warp_int8`（同输入、同池）。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test -p owl-kernels --test qsa_chunk_attn_bench -- --nocapture`

//!
//! 4080 测量纪律：
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID   # 否则 OWL_TEST_DEVICE=3 可能是 3080
//!   OWL_TEST_DEVICE=3
//!   QSA_CUBIN=/tmp/qsa_sparse_attention_sm89.cubin
//! cubin 由 `nvcc -cubin -O3 -arch=sm_89 .../qsa_sparse_attention.cu` 生成；
//! NVRTC compute_86 会模拟 FP8 cvt，FP8 数字会虚高约 2×。

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    if let Ok(path) = std::env::var("QSA_CUBIN") {
        return ctx
            .load_module(cudarc::nvrtc::Ptx::from_file(path))
            .expect("cubin module")
            .load_function(entry)
            .expect("cubin fn");
    }
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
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
        .load_function(entry)
        .expect("fn")
}

#[test]
fn qsa_chunk_attn_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_chunk = compile(&ctx, "owl_qsa_attn_chunk_int8");
    let f_merge = compile(&ctx, "owl_qsa_attn_merge_int8");
    let f_ref = compile(&ctx, "owl_qsa_sparse_attention_paged_warp_int8");

    // Qwen4 decode 几何（与 qsa_attn_vis_scaling_bench 同尺）
    const T: usize = 8;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const D: usize = 256;
    const PAGE: usize = 32;
    const W: usize = 2048;
    const NB: usize = 8192;
    let g = HQ / HKV;
    let n_chunks = W.div_ceil(64);
    let smem = (4 * (g * D + g * 64) + 8 * 64) as u32; // sq + sp + srow

    let mut dq = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dgate = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dk = unsafe { stream.alloc::<i8>(NB * PAGE * HKV * D) }.unwrap();
    let mut dv = unsafe { stream.alloc::<i8>(NB * PAGE * HKV * D) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(NB * PAGE * HKV * 8) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(NB * PAGE * HKV) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(NB) }.unwrap();
    let mut dreq = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dpart = unsafe { stream.alloc::<f32>(T * n_chunks * HKV * g * (D + 2)) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dout_ref = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();

    // 数据（数值对拍用：q/gate 小随机；K/V int8 随机；scale 0.01）
    let qv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
        .collect();
    let gv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 53 % 89) as f32 / 89.0 - 0.5) * 2.0).to_bits())
        .collect();
    let kv: Vec<i8> = (0..NB * PAGE * HKV * D)
        .map(|i| ((i * 13 % 255) as i32 - 127) as i8)
        .collect();
    let vv: Vec<i8> = (0..NB * PAGE * HKV * D)
        .map(|i| ((i * 17 % 255) as i32 - 127) as i8)
        .collect();
    let ksv: Vec<u16> = (0..NB * PAGE * HKV * 8)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let vsv: Vec<u16> = (0..NB * PAGE * HKV)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let btv: Vec<f32> = (0..NB).map(|i| i as f32).collect();
    stream.memcpy_htod(&qv, &mut dq).unwrap();
    stream.memcpy_htod(&gv, &mut dgate).unwrap();
    stream.memcpy_htod(&kv, &mut dk).unwrap();
    stream.memcpy_htod(&vv, &mut dv).unwrap();
    stream.memcpy_htod(&ksv, &mut dks).unwrap();
    stream.memcpy_htod(&vsv, &mut dvs).unwrap();
    stream.memcpy_htod(&btv, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; T], &mut dreq).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dgate.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = dreq.device_ptr(&stream);
    let (selp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (partp, _) = dpart.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (orp, _) = dout_ref.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (T as i32, HQ as i32, HKV as i32, D as i32, W as i32);
    let (pi, mpi, nci) = (PAGE as i32, NB as i32, n_chunks as i32);

    for &nvis in &[25usize, 128, 512, 2048] {
        let mut sel = vec![-1i32; T * W];
        for ti in 0..T {
            for j in 0..nvis.min(W) {
                sel[ti * W + j] = j as i32;
            }
        }
        let val = vec![nvis.min(W) as i32; T];
        stream.memcpy_htod(&sel, &mut dsel).unwrap();
        stream.memcpy_htod(&val, &mut dval).unwrap();

        let run_new = || unsafe {
            stream
                .launch_builder(&f_chunk)
                .arg(&qp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&vp)
                .arg(&vsp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&nci)
                .arg(&partp)
                .launch(LaunchConfig {
                    grid_dim: (n_chunks as u32, HKV as u32, T as u32),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("chunk");
            stream
                .launch_builder(&f_merge)
                .arg(&partp)
                .arg(&gp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&nci)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("merge");
        };
        let run_ref = || unsafe {
            stream
                .launch_builder(&f_ref)
                .arg(&qp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&vp)
                .arg(&vsp)
                .arg(&gp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&selp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&orp)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("ref");
        };
        for _ in 0..5 {
            run_new();
            run_ref();
        }
        stream.synchronize().unwrap();
        // 对拍
        let mut a = vec![0u16; T * HQ * D];
        let mut b = vec![0u16; T * HQ * D];
        stream.memcpy_dtoh(&dout, &mut a).unwrap();
        stream.memcpy_dtoh(&dout_ref, &mut b).unwrap();
        let mut worst = 0.0f32;
        for (x, y) in a.iter().zip(&b) {
            let fx = half::f16::from_bits(*x).to_f32();
            let fy = half::f16::from_bits(*y).to_f32();
            if fx.is_finite() && fy.is_finite() {
                worst = worst.max((fx - fy).abs());
            }
        }
        let bench = |f: &dyn Fn()| {
            let mut best = f64::MAX;
            for _ in 0..50 {
                let t0 = std::time::Instant::now();
                f();
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best * 1e6
        };
        let us_new = bench(&run_new);
        let us_ref = bench(&run_ref);
        eprintln!(
            "[qsa-chunk] vis={nvis:5} → 新(chunk+merge) {us_new:8.2} µs | 现有 warp 核 {us_ref:8.2} µs | max|Δ|={worst:.2e}"
        );
    }
}
