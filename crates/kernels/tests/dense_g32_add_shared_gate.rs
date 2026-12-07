//! **F2b 门**（2026-12-10）：`owl_dense_gemm_w4a16_g32_add_shared_f16` 对
//! 旧链 `owl_dense_gemm_w4a16_g32_f16` → `owl_add_shared_gated_f16`
//! **逐字节**对拍。
//!
//! 门为什么是逐字节：融合核按 `.cu` 的 `gud_epi` 逐式复现旧链的三次 f16
//! 舍入（`f16(sg)` / `f16(acc)` / `f16(sh/(1+exp(-g)))` / `f16(routed+term)`），
//! 任何一处漏铸或多铸都会在 f16 末位上现形。两种 body 都要覆盖：
//!   - `cols != 256` ⇒ 通用 `gud_body`（生产 shared down = 2048×512）
//!   - `cols == 256` ⇒ 单级 k 的 `gud_body_dense`
//!
//! 顺带计时（一发 vs 两发）——判据是**每步 µs**，不是节点数。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!    -p owl-kernels --test dense_g32_add_shared_gate -- --nocapture`
//! （`OWL_TEST_DEVICE` 走 **CUDA 序号**，测试面须配 `CUDA_DEVICE_ORDER=PCI_BUS_ID`）

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_GEMM: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_ASG: &str = include_str!("../cu/elems/add_shared_gated.cu");
const ENTRY_GEMM: &str = "owl_dense_gemm_w4a16_g32_f16";
const ENTRY_FUSED: &str = "owl_dense_gemm_w4a16_g32_add_shared_f16";
const ENTRY_ASG: &str = "owl_add_shared_gated_f16";

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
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
        .load_function(entry)
        .expect("fn")
}

struct Out {
    bad: usize,
    maxd: f32,
    old_us: f64,
    new_us: f64,
}

/// 一次「旧链 vs 融合」对拍 + 计时。
fn check(
    ctx: &Arc<CudaContext>,
    rows: usize,
    cols: usize,
    n: usize,
    sg_stride: usize,
    sg_col: usize,
) -> Out {
    let stream = ctx.default_stream();
    let f_gemm = compile(ctx, SRC_GEMM, ENTRY_GEMM);
    let f_fused = compile(ctx, SRC_GEMM, ENTRY_FUSED);
    let f_asg = compile(ctx, SRC_ASG, ENTRY_ASG);
    let groups = cols / 32;

    // 权重：随机 nibble（同一行 8 个 k 一字节，LSB = 偶 k）
    let w: Vec<u8> = (0..rows * cols / 2)
        .map(|i| (i as u8).wrapping_mul(37) ^ 0x5A)
        .collect();
    // dense g32 bank 的 scale = **f16 位型**（装载面 `pack_scales_into` 的口径）
    let s: Vec<u16> = (0..rows * groups)
        .map(|i| half::f16::from_f32(0.003 + (i % 17) as f32 * 0.0007).to_bits())
        .collect();
    let zp: Vec<u32> = (0..rows.div_ceil(8) * groups)
        .map(|i| (i as u32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let x: Vec<u16> = (0..n * cols)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0) - 0.5).to_bits())
        .collect();
    // routed：非平凡 f16（含负数/小数）
    let routed: Vec<u16> = (0..n * rows)
        .map(|i| half::f16::from_f32(((i % 37) as f32 / 37.0) - 0.5).to_bits())
        .collect();
    // sg：真实 logit 量级的一行 `[n, sg_stride]`（col = sg_col 才是本层 gate）
    let sg: Vec<f32> = (0..n * sg_stride)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.31)
        .collect();

    let mut d_x = unsafe { stream.alloc::<u16>(n * cols) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(rows * cols / 2) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(rows.div_ceil(8) * groups) }.unwrap();
    let mut d_r = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_g = unsafe { stream.alloc::<f32>(n * sg_stride) }.unwrap();
    // 旧链：shared（GEMM 落盘）→ ref（add_shared 输出）
    let mut d_sh = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_ref = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_new = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_z).unwrap();
    stream.memcpy_htod(&routed, &mut d_r).unwrap();
    stream.memcpy_htod(&sg, &mut d_g).unwrap();

    let (xp, _) = d_x.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp_, _) = d_z.device_ptr(&stream);
    let (rp, _) = d_r.device_ptr(&stream);
    let (gp, _) = d_g.device_ptr(&stream);
    let (shp, _) = d_sh.device_ptr(&stream);
    let (refp, _) = d_ref.device_ptr(&stream);
    let (newp, _) = d_new.device_ptr(&stream);

    let (ni, ri, ci, gi) = (n as i32, rows as i32, cols as i32, groups as i32);
    let (sgi, sgc) = (sg_stride as i32, sg_col as i32);
    let (tok, hid) = (n as u64, rows as u64);
    let cfg = LaunchConfig {
        grid_dim: ((rows / 32) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    // add_shared_gated 的 grid = ceil(n·H / (256·VEC=8))
    let asg_cfg = LaunchConfig {
        grid_dim: ((n * rows).div_ceil(256 * 8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut launch_old = || unsafe {
        stream
            .launch_builder(&f_gemm)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&shp)
            .launch(cfg)
            .expect("gemm");
        stream
            .launch_builder(&f_asg)
            .arg(&rp)
            .arg(&shp)
            .arg(&gp)
            .arg(&sgi)
            .arg(&sgc)
            .arg(&tok)
            .arg(&hid)
            .arg(&refp)
            .launch(asg_cfg)
            .expect("asg");
    };
    let mut launch_new = || unsafe {
        stream
            .launch_builder(&f_fused)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&rp)
            .arg(&gp)
            .arg(&sgi)
            .arg(&sgc)
            .arg(&newp)
            .launch(cfg)
            .expect("fused");
    };
    launch_old();
    launch_new();
    stream.synchronize().unwrap();

    let mut g_ref = vec![0u16; n * rows];
    let mut g_new = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_ref, &mut g_ref).unwrap();
    stream.memcpy_dtoh(&d_new, &mut g_new).unwrap();
    stream.synchronize().unwrap();
    let mut bad = 0usize;
    let mut maxd = 0f32;
    for (a, b) in g_ref.iter().zip(g_new.iter()) {
        if a != b {
            bad += 1;
            let (fa, fb) = (
                half::f16::from_bits(*a).to_f32(),
                half::f16::from_bits(*b).to_f32(),
            );
            maxd = maxd.max((fa - fb).abs());
        }
    }

    let mut time = |f: &mut dyn FnMut()| -> f64 {
        for _ in 0..5 {
            f();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                f();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 200.0
    };
    let old_us = time(&mut launch_old);
    let new_us = time(&mut launch_new);
    Out {
        bad,
        maxd,
        old_us,
        new_us,
    }
}

#[test]
fn add_shared_epilogue_matches_chain_bitwise() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    eprintln!("[asg] device = {}", ctx.name().unwrap_or_default());
    // (rows=out, cols=in, n, sg_stride, sg_col, 标签)
    // 生产：shared down 2048×512；路由合流档 sg = `[T, E+1]` 末列（这里取 E+1=33）
    let cases: &[(usize, usize, usize, usize, usize, &str)] = &[
        (2048, 512, 5, 1, 0, "shared down 生产(T=5, sg 连续)"),
        (2048, 512, 5, 33, 32, "shared down 生产(T=5, sg 合流末列)"),
        (2048, 512, 1, 1, 0, "shared down T=1"),
        (2048, 512, 8, 33, 32, "shared down T=8"),
        (2048, 256, 5, 33, 32, "cols==256 单级 k body"),
        (2048, 1024, 8, 1, 0, "cols=1024 两段 k"),
    ];
    for &(rows, cols, n, stride, col, tag) in cases {
        let o = check(&ctx, rows, cols, n, stride, col);
        eprintln!(
            "[asg] {tag:36} rows={rows} cols={cols} n={n}: 不同 {}/{} 元素, max|Δ|={:.3e}, \
             旧链 {:.2} µs → 融合 {:.2} µs",
            o.bad,
            n * rows,
            o.maxd,
            o.old_us,
            o.new_us
        );
        assert_eq!(
            o.bad, 0,
            "{tag}: 融合 epilogue 与 旧链(gemm→add_shared_gated) 不逐字节同"
        );
    }
}
