//! **QSA indexer：8k ctx 档 small vs big 逐位 A/B**（2026-12-10）
//!
//! 背景：生产在 `gmax > BIG_GMAX` 时切 `owl_qsa_indexer_select_paged_big_f16`
//! （bitonic 流式 top-k）；8k ctx 的 `gmax=2048` 原来走 O(G²) 小核。
//! 本台子把同一份 T=5 / G=2048 / budget=2048 数据喂两个核：
//!   - selection/valid 必须逐位一致；
//!   - 量单发 µs，决定 `BIG_GMAX` 是否该下调到 2047。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --features device,arch-sm86 \
//!    --test qsa_indexer_big_compare -- --nocapture`
//!
//! `OWL_TEST_DEVICE` 走 **CUDA 序号**（测试面统一约定）。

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
const BLOCKS: usize = 64;
const GMAX: usize = BLOCKS * STATES; // 2048
const POS: i32 = (GMAX * COMPRESS - 1) as i32;

fn compile(ctx: &Arc<CudaContext>) -> (CudaFunction, CudaFunction, CudaFunction) {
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
            .load_function("owl_qsa_indexer_select_paged_f16")
            .expect("small"),
        module
            .load_function("owl_qsa_indexer_select_paged_big_f16")
            .expect("big"),
        module
            .load_function("owl_qsa_indexer_select_paged_split_f16")
            .expect("split"),
    )
}

#[allow(clippy::too_many_arguments)]
fn launch(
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
    smem: u32,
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
                // big 核 `__launch_bounds__(1024)` 且 73.7KB 动态 smem：
                // 1024 线程档在 nvrtc 下会占 65 regs/线程 ⇒ 65×1024 > 64K 寄存器
                // ⇒ CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES（2026-12-19 修，之前这条门**发不出去**）。
                // 512 线程档同语义（核内全部 loop 都按 blockDim 跨步），门从此真跑。
                block_dim: (512, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("launch qsa indexer");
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
    let splits = ((64 / T).min(10)).max(1) as u32;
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
                grid_dim: (T as u32, splits, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: (HQ * D * 4) as u32,
            })
            .expect("launch split");
    }
}

#[test]
fn qsa_indexer_big_matches_small_2048() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (fs, fb, fp) = compile(&ctx);
    // big 核 2026-12-12 起 smem = (4·CAP + TILE)·4 + 16 = 73744 B > 48K ⇒ opt-in
    fb.set_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        73744,
    )
    .expect("opt-in big smem");

    // 确定性数据：q/k 都是 f16 位型；k_cache 是 group keys。
    let qh: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
        .collect();
    let kh: Vec<u16> = (0..GMAX * D)
        .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0 - 0.5) * 0.3).to_bits())
        .collect();
    let bt: Vec<i32> = (0..BLOCKS as i32).collect();
    let t2r = vec![0i32; T];
    let vis_n = std::env::var("OWL_QSA_VIS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(GMAX)
        .min(GMAX);
    let vis = vec![vis_n as i32; T];
    let pos = vec![(vis_n * COMPRESS - 1) as i32; T];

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

    let mut out_s = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut out_b = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut val_s = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut val_b = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut out_p = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut val_p = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut scores = unsafe { stream.alloc::<f32>(T * GMAX) }.unwrap();
    let mut sel = unsafe { stream.alloc::<i32>(T * GB) }.unwrap();
    let mut ctr = unsafe { stream.alloc::<u32>(T) }.unwrap();
    let smem_s = (4 * (2 * GMAX + D + GB + HQ * D)) as u32;
    let smem_b = ((4 * 4096 + 2048) * 4 + 16) as u32;

    for _ in 0..5 {
        launch(
            &stream, &fs, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_s, &mut val_s, smem_s,
        );
        launch(
            &stream, &fb, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_b, &mut val_b, smem_b,
        );
        stream.memset_zeros(&mut ctr).unwrap();
        launch_split(
            &stream,
            &fp,
            &dq,
            &dk,
            &dbt,
            &dt2r,
            &dvis,
            &dpos,
            &mut scores,
            &mut sel,
            &mut ctr,
            &mut out_p,
            &mut val_p,
        );
    }
    stream.synchronize().unwrap();
    let mut s = vec![0i32; T * W];
    let mut b = vec![0i32; T * W];
    let mut vs = vec![0i32; T];
    let mut vb = vec![0i32; T];
    stream.memcpy_dtoh(&out_s, &mut s).unwrap();
    stream.memcpy_dtoh(&out_b, &mut b).unwrap();
    stream.memcpy_dtoh(&val_s, &mut vs).unwrap();
    stream.memcpy_dtoh(&val_b, &mut vb).unwrap();
    let mut p = vec![0i32; T * W];
    let mut vp = vec![0i32; T];
    stream.memcpy_dtoh(&out_p, &mut p).unwrap();
    stream.memcpy_dtoh(&val_p, &mut vp).unwrap();
    assert_eq!(vs, vb, "small/big valid 不同");
    assert_eq!(s, b, "small/big selection 必须逐位一致");
    assert_eq!(vs, vp, "small/split valid 不同");
    assert_eq!(s, p, "small/split selection 必须逐位一致");

    let mut best_s = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..20 {
            launch(
                &stream, &fs, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_s, &mut val_s, smem_s,
            );
        }
        stream.synchronize().unwrap();
        best_s = best_s.min(t0.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
    let mut best_b = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..20 {
            launch(
                &stream, &fb, &dq, &dk, &dbt, &dt2r, &dvis, &dpos, &mut out_b, &mut val_b, smem_b,
            );
        }
        stream.synchronize().unwrap();
        best_b = best_b.min(t0.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
    let mut best_p = f64::MAX;
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..20 {
            stream.memset_zeros(&mut ctr).unwrap();
            launch_split(
                &stream,
                &fp,
                &dq,
                &dk,
                &dbt,
                &dt2r,
                &dvis,
                &dpos,
                &mut scores,
                &mut sel,
                &mut ctr,
                &mut out_p,
                &mut val_p,
            );
        }
        stream.synchronize().unwrap();
        best_p = best_p.min(t0.elapsed().as_secs_f64() * 1e6 / 20.0);
    }
    eprintln!(
        "[qsa-indexer-big] T={T} G={GMAX} vis={vis_n} W={W}: small {best_s:8.1} µs · big {best_b:8.1} µs ⇒ {:.2}× · split {best_p:8.1} µs ⇒ {:.2}×",
        best_s / best_b,
        best_s / best_p
    );
}
