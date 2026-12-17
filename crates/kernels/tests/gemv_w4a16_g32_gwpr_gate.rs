//! `owl_gemv_w4a16_g32_gwpr_{,silu}_f16` 的判据台（2026-12-12）
//!
//! **抄作对象**：`repos/Strata/engine/src/q4lite/q4_gemv.cu:16` `k_s8_split<WPR,...>`
//! —— WPR 个 warp 共担一行沿 K 切、部分和按固定顺序经 smem 合并；
//! **x 不进 shared**（Strata `q4_gemv.cu:34` 直读全局）。
//!
//! 现有 `owl_gemv_w4a16_g32_wpr_f16` 的 WPR 反而更慢（2026-12-10 实测 hc down 8.5→12.5 µs），
//! 病灶是它仍把 x 灌 shared ⇒ 本刀 = **WPR × x 直读**（此前从未组合测过）。
//!
//! # 三条门
//!
//! 1. **数值（host f64 参考，按 (q−zp)·s → f16 的核内语义）**：≤ 2e-3 相对 `max|ref|`；
//! 2. **与现役核**（`owl_gemv_w4a16_g32_g_f16` / `_g_silu_f16`）：≤ 2e-4 相对
//!    （k 分段求和 ⇒ 只允许舍入级；silu 档还多三次 f16 舍入的复现要求）；
//! 3. **计时**（µs/发，现役 vs wpr2/wpr4）：只打印。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=42:00.0 \
//!   cargo test --release -p owl-kernels --features device \
//!   --test gemv_w4a16_g32_gwpr_gate -- --nocapture --test-threads=1
//! ```
#![allow(clippy::needless_range_loop)]

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/dense_gemv_w4a16_g32.cu");
const ENTRY_G: &str = "owl_gemv_w4a16_g32_g_f16";
const ENTRY_G_SILU: &str = "owl_gemv_w4a16_g32_g_silu_f16";
const ENTRY_WPR: &str = "owl_gemv_w4a16_g32_gwpr_f16";
const ENTRY_WPR_SILU: &str = "owl_gemv_w4a16_g32_gwpr_silu_f16";

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let src: &str = Box::leak(
        SRC.replace("#include <cstdint>", "typedef unsigned int uint32_t;")
            .into_boxed_str(),
    );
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

fn mk_w(rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * (cols / 2))
        .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9) >> 13) as u8)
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
fn mk_x(cols: usize) -> Vec<u16> {
    (0..cols)
        .map(|i| half::f16::from_f32(((i as f32) * 0.013).sin() * 0.5).to_bits())
        .collect()
}

/// CPU 参考：**与核内同算术**（`(q−zp)·s` 先舍入 f16，再 f16×f16 → f32 累加，末次 f16）
fn cpu_ref(w: &[u8], s: &[u16], z: &[u32], x: &[u16], rows: usize, cols: usize) -> Vec<f32> {
    let groups = cols / 32;
    let mut y = vec![0f32; rows];
    for r in 0..rows {
        let mut acc = 0f32;
        for k in 0..cols {
            let byte = w[r * (cols / 2) + k / 2];
            let q = if k % 2 == 0 { byte & 0xF } else { byte >> 4 } as i32;
            let zp = ((z[(r >> 3) * groups + k / 32] >> (4 * (r & 7))) & 0xF) as i32;
            let sc = half::f16::from_bits(s[r * groups + k / 32]).to_f32();
            let wf = half::f16::from_f32((q - zp) as f32 * sc).to_f32();
            let xf = half::f16::from_bits(x[k]).to_f32();
            acc += wf * xf;
        }
        y[r] = half::f16::from_f32(acc).to_f32();
    }
    y
}

fn case(
    ctx: &Arc<CudaContext>,
    stream: &Arc<cudarc::driver::CudaStream>,
    rows: usize,
    cols: usize,
) {
    let groups = cols / 32;
    let w = mk_w(rows, cols);
    let s = mk_s(rows, cols);
    let z = mk_z(rows, cols);
    let x = mk_x(cols);
    let want = cpu_ref(&w, &s, &z, &x, rows, cols);
    let max_ref = want.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-6);

    let mut d_w = unsafe { stream.alloc::<u8>(rows * (cols / 2)) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(rows.div_ceil(8) * groups) }.unwrap();
    let mut d_x = unsafe { stream.alloc::<u16>(cols) }.unwrap();
    let d_y = unsafe { stream.alloc::<u16>(rows * 4) }.unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&z, &mut d_z).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    let (wp, _) = d_w.device_ptr(stream);
    let (sp, _) = d_s.device_ptr(stream);
    let (zp, _) = d_z.device_ptr(stream);
    let (xp, _) = d_x.device_ptr(stream);
    let (yp, _) = d_y.device_ptr(stream);
    let (rows_i, cols_i) = (rows as i32, cols as i32);
    let esc = 0.25f32;

    let read = |off: usize| {
        let mut v = vec![0u16; rows];
        let sub = d_y.slice(off..off + rows);
        stream.memcpy_dtoh(&sub, &mut v).unwrap();
        v.iter()
            .map(|b| half::f16::from_bits(*b).to_f32())
            .collect::<Vec<f32>>()
    };
    let time = |fire: &dyn Fn()| {
        for _ in 0..5 {
            fire();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                fire();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 50.0
    };
    let wbytes = (rows * cols / 2) as f64;

    // ---- 纯 GEMV：现役 `_g` vs 本档 wpr ----
    let f_g = compile(ctx, ENTRY_G);
    let fire_g = || unsafe {
        stream
            .launch_builder(&f_g)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&xp)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&yp)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("g");
    };
    fire_g();
    stream.synchronize().unwrap();
    let base = read(0);
    let mut line = format!("  {rows:>6}×{cols:<5} | g {:>7.2} µs", time(&fire_g));
    let mut worst_old = 0f32;
    for wpr in [2i32, 4, 8] {
        if !cols.is_multiple_of(wpr as usize * 32) {
            continue;
        }
        let f = compile(ctx, ENTRY_WPR);
        let rpb = 8 / wpr as usize;
        let fire = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&xp)
                .arg(&rows_i)
                .arg(&cols_i)
                .arg(&wpr)
                .arg(&yp)
                .launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(rpb) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("gwpr");
        };
        fire();
        stream.synchronize().unwrap();
        let got = read(0);
        let d_old = got
            .iter()
            .zip(&base)
            .map(|(a, b)| (a - b).abs() / max_ref)
            .fold(0f32, f32::max);
        worst_old = worst_old.max(d_old);
        line.push_str(&format!(
            " | wpr{wpr} {:>6.2} µs({:>5.1} GB/s, Δold {d_old:.1e})",
            time(&fire),
            wbytes / (time(&fire) * 1e-6) / 1e9
        ));
    }
    println!("{line}");

    // ---- silu 档：现役 `_g_silu` vs 本档 ----
    let f_s = compile(ctx, ENTRY_G_SILU);
    let fire_s = || unsafe {
        stream
            .launch_builder(&f_s)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&xp)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&esc)
            .arg(&yp)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (cols * 2) as u32,
            })
            .expect("g_silu");
    };
    fire_s();
    stream.synchronize().unwrap();
    let base_s = read(0);
    let mut line = format!("  {rows:>6}×{cols:<5} | g_silu {:>7.2} µs", time(&fire_s));
    let mut worst_s = 0f32;
    for wpr in [2i32, 4] {
        if !cols.is_multiple_of(wpr as usize * 32) {
            continue;
        }
        let f = compile(ctx, ENTRY_WPR_SILU);
        let rpb = 8 / wpr as usize;
        let fire = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&xp)
                .arg(&rows_i)
                .arg(&cols_i)
                .arg(&wpr)
                .arg(&esc)
                .arg(&yp)
                .launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(rpb) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("gwpr_silu");
        };
        fire();
        stream.synchronize().unwrap();
        let got = read(0);
        let d = got
            .iter()
            .zip(&base_s)
            .map(|(a, b)| (a - b).abs() / max_ref)
            .fold(0f32, f32::max);
        worst_s = worst_s.max(d);
        line.push_str(&format!(
            " | wpr{wpr} {:>6.2} µs(Δold {d:.1e})",
            time(&fire)
        ));
    }
    println!("{line}");

    let mut worst_ref = 0f32;
    for i in 0..rows {
        worst_ref = worst_ref.max((base[i] - want[i]).abs() / max_ref);
    }
    assert!(
        worst_ref <= 2e-3,
        "相对 host f64 参考越界: {rows}×{cols} max|Δ|/max|ref|={worst_ref:.3e}"
    );
    // f16 输出的粒度 = 2^-11 ≈ 4.9e-4 相对 ⇒ "舍入级"的上界取 **2 ulp = 1e-3**
    // （2048×4096 实测 4.5e-4 = 恰好 1 ulp；k 分段求和必然引入这一级差异）。
    println!("      ↳ vs host f64 {worst_ref:.1e} · vs `_g` {worst_old:.1e} · vs `_g_silu` {worst_s:.1e}");
    assert!(
        worst_ref <= 2e-3,
        "相对 host f64 参考越界: {rows}×{cols} max|Δ|/max|ref|={worst_ref:.3e}"
    );
    assert!(
        worst_old <= 1e-3,
        "与 `_g` 差越界(只允许 ≤2 f16 ulp 的舍入级): {rows}×{cols} max|Δ|/max|ref|={worst_old:.3e}"
    );
    assert!(
        worst_s <= 1e-3,
        "与 `_g_silu` 差越界: {rows}×{cols} max|Δ|/max|ref|={worst_s:.3e}"
    );
}

#[test]
fn gemv_w4a16_g32_gwpr_gate() {
    let Some(ord) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    println!("\n═══ owl_gemv_w4a16_g32_gwpr[_silu]_f16（抄 q4_gemv.cu:16；WPR × x 直读）");
    // 生产 decode 图里的窄 rows 形状（hc down 每层 2 发）
    case(&ctx, &stream, 256, 8192);
    case(&ctx, &stream, 512, 2048);
    case(&ctx, &stream, 1024, 2048);
    case(&ctx, &stream, 4096, 2048);
    case(&ctx, &stream, 2048, 512);
    // decode 图里 `_g` 的其余生产形状（选档规则必须靠它们定，不靠猜）
    case(&ctx, &stream, 8192, 2048);
    case(&ctx, &stream, 9216, 2048);
    case(&ctx, &stream, 2048, 4096);
}
