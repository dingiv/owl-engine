//! **dense g32 split-K GEMM**（2026-12-11，小形状 Marlin 替代）。
//!
//! 被测：`cu/elems/moe_expert_w4a16_v2.cu`
//!   - `owl_dense_gemm_w4a16_g32_ksplit_f16`（K 切分，F32 部分和）
//!   - `owl_dense_gemm_w4a16_g32_ksplit_reduce_f16`（按 split 升序归约；
//!     mode=1 挂 HC down 的 scale·silu）
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 \
//!        cargo test --release -p owl-kernels --features device,marlin \
//!        --test dense_g32_ksplit_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");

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
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

fn mk_w(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    (0..rows * (cols / 2))
        .map(|i| ((i as u32).wrapping_mul(seed) >> 13) as u8)
        .collect()
}
fn mk_s(rows: usize, cols: usize) -> Vec<u16> {
    let groups = cols / 32;
    (0..rows * groups)
        .map(|i| half::f16::from_f32(0.002 + (i % 13) as f32 * 1e-4).to_bits())
        .collect()
}
fn mk_z(rows: usize, cols: usize) -> Vec<u32> {
    let groups = cols / 32;
    (0..rows.div_ceil(8) * groups)
        .map(|i| ((i as u32).wrapping_mul(0x9E37_79B1)) & 0x8888_8888)
        .collect()
}
fn cpu_ref(
    w: &[u8],
    s: &[u16],
    z: &[u32],
    x: &[u16],
    rows: usize,
    cols: usize,
    m: usize,
) -> Vec<f32> {
    let groups = cols / 32;
    let mut y = vec![0f32; m * rows];
    for t in 0..m {
        for r in 0..rows {
            let mut acc = 0f32;
            for k in 0..cols {
                let byte = w[r * (cols / 2) + k / 2];
                let q = if k % 2 == 0 { byte & 0xF } else { byte >> 4 } as i32;
                let zp = ((z[(r >> 3) * groups + k / 32] >> (4 * (r & 7))) & 0xF) as i32;
                let sc = half::f16::from_bits(s[r * groups + k / 32]).to_f32();
                let wf = half::f16::from_f32((q - zp) as f32 * sc).to_f32();
                let xf = half::f16::from_bits(x[t * cols + k]).to_f32();
                acc += wf * xf;
            }
            y[t * rows + r] = half::f16::from_f32(acc).to_f32();
        }
    }
    y
}

#[allow(clippy::too_many_arguments)] // 探针参数显式展开几何/计时配置
fn run_ksplit(
    ctx: &Arc<CudaContext>,
    stream: &Arc<cudarc::driver::CudaStream>,
    rows: usize,
    cols: usize,
    m: usize,
    ksplit: usize,
    silu: bool,
    escale: f32,
) -> (Vec<u16>, f64) {
    let groups = cols / 32;
    let w = mk_w(rows, cols, 0x0BB6_7AE1);
    let s = mk_s(rows, cols);
    let z = mk_z(rows, cols);
    let x: Vec<u16> = (0..m * cols)
        .map(|i| half::f16::from_f32(((i as f32) * 0.017).sin() * 0.5).to_bits())
        .collect();
    let mut d_w = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(z.len()) }.unwrap();
    let mut d_x = unsafe { stream.alloc::<u16>(x.len()) }.unwrap();
    let d_p = unsafe { stream.alloc::<f32>(ksplit * m * rows) }.unwrap();
    let d_y = unsafe { stream.alloc::<u16>(m * rows) }.unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&z, &mut d_z).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    let (wp, _) = d_w.device_ptr(stream);
    let (sp, _) = d_s.device_ptr(stream);
    let (zp, _) = d_z.device_ptr(stream);
    let (xp, _) = d_x.device_ptr(stream);
    let (pp, _) = d_p.device_ptr(stream);
    let (yp, _) = d_y.device_ptr(stream);
    let fk = compile(ctx, "owl_dense_gemm_w4a16_g32_ksplit_f16");
    let fr = compile(ctx, "owl_dense_gemm_w4a16_g32_ksplit_reduce_f16");
    let (rows_i, cols_i, m_i, groups_i, ks_i, mode_i) = (
        rows as i32,
        cols as i32,
        m as i32,
        groups as i32,
        ksplit as i32,
        if silu { 1i32 } else { 0i32 },
    );
    let fire = || unsafe {
        stream
            .launch_builder(&fk)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&m_i)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&groups_i)
            .arg(&ks_i)
            .arg(&pp)
            .launch(LaunchConfig {
                grid_dim: ((rows / 32) as u32, ksplit as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&fr)
            .arg(&pp)
            .arg(&m_i)
            .arg(&rows_i)
            .arg(&ks_i)
            .arg(&mode_i)
            .arg(&escale)
            .arg(&yp)
            .launch(LaunchConfig {
                grid_dim: ((m * rows).div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    };
    for _ in 0..5 {
        fire();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = ctx
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap();
        let end = ctx
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap();
        start.record(stream).unwrap();
        for _ in 0..100 {
            fire();
        }
        end.record(stream).unwrap();
        best = best.min(start.elapsed_ms(&end).unwrap() as f64 * 1e3 / 100.0);
    }
    let mut got = vec![0u16; m * rows];
    stream.memcpy_dtoh(&d_y, &mut got).unwrap();
    (got, best)
}

#[test]
fn dense_g32_ksplit_parity() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (rows, cols, m, ksplit) = (64usize, 2048usize, 5usize, 4usize);
    let _groups = cols / 32;
    let w = mk_w(rows, cols, 0x0BB6_7AE1);
    let s = mk_s(rows, cols);
    let z = mk_z(rows, cols);
    let x: Vec<u16> = (0..m * cols)
        .map(|i| half::f16::from_f32(((i as f32) * 0.017).sin() * 0.5).to_bits())
        .collect();
    let want = cpu_ref(&w, &s, &z, &x, rows, cols, m);
    let (got, _) = run_ksplit(&ctx, &stream, rows, cols, m, ksplit, false, 0.0);
    let got: Vec<f32> = got
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    let d = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    eprintln!("[g32-ksplit parity] max|Δ|={d:.3e} rel={:.2e}", d / scale);
    assert!(d / scale < 2e-3, "g32 ksplit 数值门失败");
}

#[test]
fn dense_g32_ksplit_devtime() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let shapes: &[(usize, usize, &str)] = &[(1024, 2048, "shared gate_up"), (256, 8192, "hc down")];
    for &(rows, cols, tag) in shapes {
        let bytes = (rows * cols / 2 + rows * (cols / 32) * 2) as f64;
        let ksplit = if cols >= 8192 { 16 } else { 8 };
        let (_, us) = run_ksplit(&ctx, &stream, rows, cols, 5, ksplit, false, 0.0);
        let gbs = bytes / (us * 1e-6) / 1e9;
        eprintln!(
            "{tag:>16} ksplit{ksplit} {us:7.2} {gbs:9.1} {:8.1}%",
            100.0 * gbs / 1008.0
        );
        if tag == "hc down" {
            let (_, us) = run_ksplit(&ctx, &stream, rows, cols, 5, ksplit, true, 0.25);
            let gbs = bytes / (us * 1e-6) / 1e9;
            eprintln!(
                "{tag:>16} ksplit{ksplit} {us:7.2} {gbs:9.1} {:8.1}% silu",
                100.0 * gbs / 1008.0
            );
        }
    }
}
