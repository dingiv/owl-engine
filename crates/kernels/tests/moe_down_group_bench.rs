//! **专家 down：分组复用权重 vs 现役逐 entry**（2026-12-14 刀 C 的判据台）。
//!
//! 被测：`owl_moe_expert_down_group_f16`（一个 CTA 服务一个专家的全部 entry，
//! 权重一行只读一次喂 ≤4 个 entry —— 形态照抄 Strata `native_down_lds_kernel`）。
//! 参照：`owl_moe_expert_gemv_w4a16_gsrc_f16`（现役；grid.y = entry ⇒ 权重按 entry 重读）。
//!
//! 生产形状：rows=2048（hidden）· cols=512（n_ff）· groups=16 · E=256，
//! n=24 个 entry 落在 8 个不同专家上（T=3、K=8 的典型分布）。
//!
//! 判据：①输出**逐 bit** 相同（同一部分和序 / 同一 shuffle 树）；
//!       ②分组版 ≥1.6× 快，否则不接线。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels --test moe_down_group_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("nvrtc {entry}: {e}"));
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn cfg(gx: u32, gy: u32, block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (gx, gy, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: smem,
    }
}

#[test]
fn down_group_matches_and_beats_entry_parallel() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_new = compile(
        &ctx,
        include_str!("../cu/elems/moe_expert_down_group.cu"),
        "owl_moe_expert_down_group_f16",
    );
    let f_old = compile(
        &ctx,
        include_str!("../cu/elems/moe_expert_gemv_w4a16.cu"),
        "owl_moe_expert_gemv_w4a16_gsrc_f16",
    );

    const ROWS: usize = 2048;
    const COLS: usize = 512;
    const GROUPS: usize = COLS / 32;
    const E: usize = 256;
    const PER_EXP: usize = 3; // 每个专家 3 个 entry
    const NEXP: usize = 8; // 本轮用到的专家数
    let n = PER_EXP * NEXP;

    // 权重：E 个专家的 bank（E*ROWS*COLS/2 = 128 MiB，远大于 L2）
    let wl = E * ROWS * (COLS / 2);
    let w: Vec<u8> = (0..wl).map(|i| ((i * 7 + 13) % 251) as u8).collect();
    let sl = E * ROWS * GROUPS;
    let s: Vec<u16> = (0..sl)
        .map(|i| half::f16::from_f32(0.001 + ((i % 97) as f32) * 0.0001).to_bits())
        .collect();
    let zl = E * (ROWS / 8) * GROUPS;
    let zp: Vec<u32> = (0..zl).map(|i| ((i * 5) % 0x9999_9999) as u32).collect();
    // off：前 NEXP 个专家各 PER_EXP 个 entry，其余 0
    let mut off = vec![0f32; E + 1];
    for e in 0..E {
        off[e + 1] = off[e] + if e < NEXP { PER_EXP as f32 } else { 0.0 };
    }
    let x: Vec<u16> = (0..n * COLS)
        .map(|i| half::f16::from_f32(((i * 13 % 101) as f32 / 101.0) - 0.5).to_bits())
        .collect();
    let src_row: Vec<f32> = (0..n).map(|i| i as f32).collect();

    let mut dw = unsafe { stream.alloc::<u8>(wl) }.unwrap();
    let mut ds = unsafe { stream.alloc::<u16>(sl) }.unwrap();
    let mut dzp = unsafe { stream.alloc::<u32>(zl) }.unwrap();
    let mut doff = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
    let mut dx = unsafe { stream.alloc::<u16>(n * COLS) }.unwrap();
    let mut dsrc = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let dy_new = unsafe { stream.alloc::<u16>(n * ROWS) }.unwrap();
    let dy_old = unsafe { stream.alloc::<u16>(n * ROWS) }.unwrap();
    stream.memcpy_htod(&w, &mut dw).unwrap();
    stream.memcpy_htod(&s, &mut ds).unwrap();
    stream.memcpy_htod(&zp, &mut dzp).unwrap();
    stream.memcpy_htod(&off, &mut doff).unwrap();
    stream.memcpy_htod(&x, &mut dx).unwrap();
    stream.memcpy_htod(&src_row, &mut dsrc).unwrap();

    let (wp, _) = dw.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (zp_, _) = dzp.device_ptr(&stream);
    let (offp, _) = doff.device_ptr(&stream);
    let (xp, _) = dx.device_ptr(&stream);
    let (srcp, _) = dsrc.device_ptr(&stream);
    let (ynp, _) = dy_new.device_ptr(&stream);
    let (yop, _) = dy_old.device_ptr(&stream);

    let (ni, ri, ci, gi, ei) = (n as i32, ROWS as i32, COLS as i32, GROUPS as i32, E as i32);
    let (rpw, qsplit) = (1i32, 1i32);
    let run_new = || unsafe {
        stream
            .launch_builder(&f_new)
            .arg(&xp)
            .arg(&offp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&rpw)
            .arg(&ynp)
            .launch(cfg(
                (ROWS as u32).div_ceil(4),
                n as u32,
                128,
                ((COLS + 16) * 4 * 2) as u32,
            ))
            .expect("new");
    };
    let run_old = || unsafe {
        stream
            .launch_builder(&f_old)
            .arg(&xp)
            .arg(&offp)
            .arg(&srcp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&qsplit)
            .arg(&rpw)
            .arg(&yop)
            .launch(cfg(
                (ROWS as u32).div_ceil(4),
                n as u32,
                128,
                ((COLS + 16) * 2) as u32,
            ))
            .expect("old");
    };
    for _ in 0..3 {
        run_new();
        run_old();
    }
    stream.synchronize().unwrap();

    let mut a = vec![0u16; n * ROWS];
    let mut b = vec![0u16; n * ROWS];
    stream.memcpy_dtoh(&dy_new, &mut a).unwrap();
    stream.memcpy_dtoh(&dy_old, &mut b).unwrap();
    let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    let nz = a.iter().filter(|v| **v != 0).count();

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
    let us_old = bench(&run_old);
    let bytes = (NEXP * ROWS * COLS / 2) as f64; // 理想：每个专家权重只读一次
    eprintln!(
        "[down-group] n={n} entries / {NEXP} experts, rows={ROWS} cols={COLS} → 新 {us_new:.1} µs ({:.0} GB/s) | 旧 {us_old:.1} µs ({:.0} GB/s) | 加速 {:.2}× | 逐bit差 {diff} / {} | 非零 {nz}",
        bytes / (us_new * 1e-6) / 1e9,
        bytes / (us_old * 1e-6) / 1e9,
        us_old / us_new,
        n * ROWS
    );
    assert!(nz > n * ROWS / 2, "输出大面积为 0，台子无效");
    assert_eq!(diff, 0, "分组版与逐 entry 版不是逐 bit 相同");
    assert!(
        us_old / us_new >= 1.6,
        "加速 {:.2}× < 1.6× ⇒ 不接线",
        us_old / us_new
    );
}
