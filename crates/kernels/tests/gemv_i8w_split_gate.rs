//! `owl_gemv_i8w_split_*` 的判据台（2026-12-12）
//!
//! **抄作对象**：`repos/Strata/engine/src/q4lite/q4_gemv.cu:16`
//! `k_s8_split<WPR,UNR,NT>` —— WPR 个 warp 共担一行沿 K 的 superblock 切、
//! 部分和按固定顺序经 smem 合并、NT 个 token 共享同一份权重读、grid = rows 级。
//!
//! # 三条门（缺一不算完）
//!
//! 1. **数值（对 host f64 参考）**：同一份 int8 权重 + per-row f32 尺度 + f16 激活，
//!    相对误差（以 `max|ref|` 为尺度）≤ **2e-3** —— 上限由 f16 输出粒度定
//!    （`y` 是 f16，末次舍入 ~5e-4 相对；留 4×）。
//! 2. **与现役核的差**：≤ **1e-3 × max|ref|**。本核**不是逐位门**：k 分段求和
//!    顺序变了（Strata 自述 "differs only by the float summation order"），
//!    所以判据是"只允许舍入级差异"，不是 0。
//! 3. **计时**（µs/发，old vs split）：只打印，不设线（判据在服务端 perf-dump）。
//!
//! # 跑法
//!
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=42:00.0 \
//!   cargo test --release -p owl-kernels --features device \
//!   --test gemv_i8w_split_gate -- --nocapture --test-threads=1
//! ```
//!
//! 覆盖的形状 = 生产在用的窄-宽谱：hc down 256×8192（wpr=4）、k/v 512×2048（wpr=2）、
//! 1024 列（wpr=2 下界）、512 列（`nsb<4` ⇒ 回落旧核，仅作对照）；token 面
//! 1/3/5/7/8（decode m=1 · verify T=5 · propose T=7 · mt8 上界）。
#![allow(clippy::needless_range_loop)]

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// 现役核（m=1 线性 + mt8 多 token）
const SRC_OLD: &str = include_str!("../cu/elems/gemv_i8w_f16.cu");
/// 本刀（k 切分档）
const SRC_NEW: &str = include_str!("../cu/elems/gemv_i8w_split.cu");

fn compile(ctx: &Arc<CudaContext>, body: &'static str, entry: &str) -> CudaFunction {
    let src: &str = Box::leak(body.to_string().into_boxed_str());
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("nvrtc({entry}): {e}"));
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .unwrap_or_else(|e| panic!("load_function({entry}): {e}"))
}

/// 确定性 int8 权重（[-127,127]，含 0 与界值）
fn mk_w(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols)
        .map(|i| {
            let x = (i as u32).wrapping_mul(0x9E37_79B9) >> 9;
            ((x % 255) as i32 - 127) as i8 as u8
        })
        .collect()
}

/// per-row 对称尺度（装载器同式：absmax/127 量级）
fn mk_scale(rows: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| 2.0e-4 + (r % 17) as f32 * 3.0e-5)
        .collect()
}

/// f16 激活（|x| ≤ 0.5）
fn mk_x(tokens: usize, cols: usize) -> Vec<u16> {
    (0..tokens * cols)
        .map(|i| {
            let v = ((i as f32) * 0.017).sin() * 0.5 + ((i % 7) as f32) * 1e-3;
            half::f16::from_f32(v).to_bits()
        })
        .collect()
}

/// **host f64 参考**（与核同语义：`y[t,r] = scale[r] · Σ (int8)w·x`；末次 f16 舍入）
fn cpu_ref(w: &[u8], scale: &[f32], x: &[u16], rows: usize, cols: usize, tokens: usize) -> Vec<f32> {
    let xf: Vec<f32> = x.iter().map(|b| half::f16::from_bits(*b).to_f32()).collect();
    let mut y = vec![0f32; tokens * rows];
    for t in 0..tokens {
        for r in 0..rows {
            let mut acc = 0f64;
            for k in 0..cols {
                let q = w[r * cols + k] as i8 as f64;
                acc += q * xf[t * cols + k] as f64;
            }
            y[t * rows + r] = half::f16::from_f32((acc as f32) * scale[r]).to_f32();
        }
    }
    y
}

/// `.cu` 头注的几何常量（照 `q4_gemv.cu:93` 的 `launch<>` 选档规则）
fn split_geom(rows: usize, cols: usize, tokens: usize) -> (u32, u32, u32, u32, u32) {
    let nsb = cols >> 8;
    let wpr = if nsb >= 16 {
        4usize
    } else if nsb >= 4 {
        2
    } else {
        panic!("cols={cols} 的 nsb={nsb} < 4 ⇒ 本核不接管（driver 回落旧核）")
    };
    let nt = if tokens == 1 { 1 } else { 8 };
    let rpb = 4 / wpr;
    (
        rows.div_ceil(rpb) as u32,
        tokens.div_ceil(nt) as u32,
        wpr as u32,
        nt as u32,
        4 * nt as u32 * 4,
    )
}

fn split_entry(dtype: &str, wpr: u32, nt: u32) -> String {
    format!("owl_gemv_i8w_split_w{wpr}_nt{nt}_{dtype}")
}

/// 一档：跑 old + split，出三条判据。
fn case(ctx: &Arc<CudaContext>, stream: &Arc<cudarc::driver::CudaStream>, rows: usize, cols: usize, tokens: usize) {

    let w = mk_w(rows, cols);
    let scale = mk_scale(rows);
    let x = mk_x(tokens, cols);
    let want = cpu_ref(&w, &scale, &x, rows, cols, tokens);

    let mut d_w = unsafe { stream.alloc::<u8>(rows * cols) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<f32>(rows) }.unwrap();
    let mut d_x = unsafe { stream.alloc::<u16>(tokens * cols) }.unwrap();
    let mut d_y = unsafe { stream.alloc::<u16>(tokens * rows) }.unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&scale, &mut d_s).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (xp, _) = d_x.device_ptr(&stream);
    let (yp, _) = d_y.device_ptr(&stream);
    let (rows_i, cols_i, tok_i) = (rows as i32, cols as i32, tokens as i32);
    let max_ref = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-6);

    // ---- 现役核 ----
    let (old_entry, old_grid, old_block, old_smem) = if tokens == 1 {
        (
            "owl_gemv_i8w_f16".to_string(),
            (rows.div_ceil(8) as u32, 1u32, 1u32),
            (256u32, 1u32, 1u32),
            (cols * 2) as u32,
        )
    } else {
        (
            "owl_gemv_i8w_mt_f16".to_string(),
            (rows.div_ceil(32) as u32, tokens.div_ceil(8) as u32, 1u32),
            (256u32, 1u32, 1u32),
            (8 * (512 + 32) * 4) as u32,
        )
    };
    assert!(
        tokens == 1 || rows.is_multiple_of(32),
        "旧 mt 核要求 rows % 32 == 0"
    );
    let f_old = compile(ctx, SRC_OLD, &old_entry);
    let fire_old = || unsafe {
        let mut b = stream.launch_builder(&f_old);
        b.arg(&wp).arg(&sp).arg(&xp).arg(&rows_i).arg(&cols_i);
        if tokens > 1 {
            b.arg(&tok_i);
        }
        b.arg(&yp)
            .launch(LaunchConfig {
                grid_dim: old_grid,
                block_dim: old_block,
                shared_mem_bytes: old_smem,
            })
            .expect("old launch");
    };
    fire_old();
    stream.synchronize().unwrap();
    let mut got_old = vec![0u16; tokens * rows];
    stream.memcpy_dtoh(&d_y, &mut got_old).unwrap();

    // ---- 本核 ----
    let (gx, gy, wpr, nt, smem) = split_geom(rows, cols, tokens);
    let entry = split_entry("f16", wpr, nt);
    let f_new = compile(ctx, SRC_NEW, &entry);
    let mut d_y2 = unsafe { stream.alloc::<u16>(tokens * rows) }.unwrap();
    let (yp2, _) = d_y2.device_ptr(&stream);
    let fire_new = || unsafe {
        stream
            .launch_builder(&f_new)
            .arg(&wp)
            .arg(&sp)
            .arg(&xp)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&tok_i)
            .arg(&yp2)
            .launch(LaunchConfig {
                grid_dim: (gx, gy, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("split launch");
    };
    fire_new();
    stream.synchronize().unwrap();
    let mut got_new = vec![0u16; tokens * rows];
    stream.memcpy_dtoh(&d_y2, &mut got_new).unwrap();

    // ---- 判据 ----
    let mut worst_ref = 0f32;
    let mut worst_old = 0f32;
    let mut bits = 0usize;
    for i in 0..tokens * rows {
        let n = half::f16::from_bits(got_new[i]).to_f32();
        let o = half::f16::from_bits(got_old[i]).to_f32();
        worst_ref = worst_ref.max((n - want[i]).abs() / max_ref);
        worst_old = worst_old.max((n - o).abs() / max_ref);
        if got_new[i] != got_old[i] {
            bits += 1;
        }
    }
    let wbytes = (rows * cols) as f64;
    let time = |fire: &dyn Fn()| {
        for _ in 0..3 {
            fire();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                fire();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 20.0
    };
    let us_old = time(&fire_old);
    let us_new = time(&fire_new);
    println!(
        "  {rows:>6}×{cols:<5} tok={tokens}  old {us_old:>7.2} µs({:>6.1} GB/s) · \
         split {us_new:>7.2} µs({:>6.1} GB/s)  ×{:.2}  |Δref| {worst_ref:.2e} |Δold| {worst_old:.2e} \
         bits {bits}/{}",
        wbytes / (us_old * 1e-6) / 1e9,
        wbytes / (us_new * 1e-6) / 1e9,
        us_old / us_new,
        tokens * rows
    );
    assert!(
        worst_ref <= 2e-3,
        "相对 host f64 参考越界: {rows}×{cols} tok={tokens} max|Δ|/max|ref|={worst_ref:.3e}"
    );
    assert!(
        worst_old <= 1e-3,
        "与现役核差越界(只允许舍入级): {rows}×{cols} tok={tokens} max|Δ|/max|ref|={worst_old:.3e}"
    );
}

/// **前缀行数上限的逐位不变性**（2026-12-14，`[spec] mtp_head_rows` 的判据门）。
///
/// 主张：同一份 int8 头，把 `rows` 从 R 降到 N（前缀）后，**前 N 行输出逐位不变**。
/// 为什么必须成立：草稿步的打分头用 `rows = N` 省掉 (R−N)/R 的权重读，而
/// `argmax` 的下标要**直接当 token id** 用（id 序前缀）—— 只要前缀行差一个 bit，
/// 草稿就可能指向别的 token（数值没错但语义错，最难查的那一类）。
///
/// 为什么结构上应当成立：`grid.x = ceil(rows/RPB)`，每个 CTA 只算自己那
/// `RPB` 行（`row < rows` 守门），行内 k 求和顺序与 rows 无关；`tokens = 1`
/// 时输出行 stride = rows 也只影响单行地址。
///
/// 判据：0 个 bit 差 + 非零（防空跑通过）。
#[test]
fn gemv_i8w_prefix_cap_bit_identical() {
    if owl_shared::env_reader::parse::<String>("OWL_TEST_DEVICE").is_none() {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    }
    let Some(ord) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    println!("\n═══ 前缀行数上限（rows=R → N，前 N 行必须逐位同）");
    // 生产头形状量级缩小：k = 2048（nsb=8 ⇒ wpr=2），R = 8192、N = 2048/4096
    let (cols, rows) = (2048usize, 8192usize);
    for cap in [2048usize, 4096, 8190] {
        let w = mk_w(rows, cols);
        let scale = mk_scale(rows);
        let x = mk_x(1, cols);
        let mut d_w = unsafe { stream.alloc::<u8>(rows * cols) }.unwrap();
        let mut d_s = unsafe { stream.alloc::<f32>(rows) }.unwrap();
        let mut d_x = unsafe { stream.alloc::<u16>(cols) }.unwrap();
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        stream.memcpy_htod(&scale, &mut d_s).unwrap();
        stream.memcpy_htod(&x, &mut d_x).unwrap();
        let (wp, _) = d_w.device_ptr(&stream);
        let (sp, _) = d_s.device_ptr(&stream);
        let (xp, _) = d_x.device_ptr(&stream);
        let n_one = 1i32;
        let cols_i = cols as i32;
        let (_gx, _, wpr, nt, smem) = split_geom(rows, cols, 1);
        let f = compile(&ctx, SRC_NEW, &split_entry("f16", wpr, nt));

        let run = |rows_run: usize| -> Vec<u16> {
            let mut d_y = unsafe { stream.alloc::<u16>(rows_run) }.unwrap();
            let (yp, _) = d_y.device_ptr(&stream);
            let rows_i = rows_run as i32;
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&xp)
                    .arg(&rows_i)
                    .arg(&cols_i)
                    .arg(&n_one)
                    .arg(&yp)
                    .launch(LaunchConfig {
                        grid_dim: (
                            rows_run.div_ceil(4 / wpr as usize) as u32,
                            1,
                            1,
                        ),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: smem,
                    })
                    .expect("cap launch");
            }
            stream.synchronize().unwrap();
            let mut got = vec![0u16; rows_run];
            stream.memcpy_dtoh(&d_y, &mut got).unwrap();
            got
        };
        let full = run(rows);
        let capped = run(cap);
        let mut bits = 0usize;
        let mut nonzero = 0usize;
        for i in 0..cap {
            if capped[i] != full[i] {
                if bits < 4 {
                    println!(
                        "    row {i}: cap {:#06x} ≠ full {:#06x}",
                        capped[i], full[i]
                    );
                }
                bits += 1;
            }
            if half::f16::from_bits(capped[i]).to_f32().abs() > 0.0 {
                nonzero += 1;
            }
        }
        println!(
            "  rows {rows} → {cap}（{}% 行字节）: 前 {cap} 行 bit 差 {bits}，非零 {nonzero}/{cap}",
            100 * cap / rows
        );
        assert_eq!(bits, 0, "cap={cap}: 前缀行必须逐位同（grid 只影响行数，不影响行内求和）");
        assert!(nonzero > cap / 2, "cap={cap}: 输出几乎全零（空跑？）");
    }
}

#[test]
fn gemv_i8w_split_gate() {
    if owl_shared::env_reader::parse::<String>("OWL_TEST_DEVICE").is_none() {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    }
    let Some(ord) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    println!("\n═══ owl_gemv_i8w_split_*（抄 q4_gemv.cu:16 k_s8_split；WPR+NT）");
    // 窄 rows × 深 K：hc down 的形状族（wpr=4）
    case(&ctx, &stream, 256, 8192, 1);
    case(&ctx, &stream, 256, 8192, 3);
    // 中宽：k/v 形状（wpr=2）
    case(&ctx, &stream, 512, 2048, 1);
    case(&ctx, &stream, 512, 2048, 5);
    case(&ctx, &stream, 512, 2048, 7);
    case(&ctx, &stream, 512, 2048, 8);
    // 下界：nsb=4（wpr=2）
    case(&ctx, &stream, 1024, 1024, 1);
    case(&ctx, &stream, 1024, 1024, 4);
    // 大 rows（词表/头形状，量级缩小 8×）
    case(&ctx, &stream, 20480, 2048, 1);
    case(&ctx, &stream, 20480, 2048, 5);
    // 深 K + 大 rows
    case(&ctx, &stream, 4096, 5120, 1);
}
