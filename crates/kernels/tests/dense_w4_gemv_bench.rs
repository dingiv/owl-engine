//! **W4A16 g32 的 m≤8 专用档 vs marlin** —— 单元台子（2026-12-10）。
//!
//! 被测：`cu/elems/dense_gemv_w4a16_g32.cu`
//!   - `owl_gemv_w4a16_g32_f16`（m=1：一行一 warp）
//!   - `owl_gemm_w4a16_g32_mt{7,8}_f16`（verify 8 / propose 7：权重读一遍服务多 token）
//! 对照：`marlin` auto（`gemm_v2_awq_raw`，g32+zp，与生产同口径）。
//!
//! 三段输出：
//!   ① **数值门**（rows=64/cols=512/m=1,2,7,8）：本核 vs CPU 参考（按 (q−zp)·s
//!      的 f16 舍入语义算），判据 max|Δ| ≤ 2e-3（f16 输出粒度 ~5e-4）；
//!   ② **生产形状 µs/发**（m=1/5/7/8）× 每步发数 ⇒ ms/步；
//!   ③ 与 marlin 同形状**同 harness** 对照（同一台子同一个计时法）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=41:00.0 \
//!        cargo test --release -p owl-kernels --features device,marlin \
//!        --test dense_w4_gemv_bench -- --nocapture`

mod fi_support;

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/dense_gemv_w4a16_g32.cu");
const ENTRY_M1: &str = "owl_gemv_w4a16_g32_f16";
const ENTRY_MT8: &str = "owl_gemm_w4a16_g32_mt8_f16";
const ENTRY_MT7: &str = "owl_gemm_w4a16_g32_mt7_f16";
// 现有 g32 GEMM 档（`moe_expert_w4a16_v2.cu::owl_dense_gemm_w4a16_g32_f16`）
const SRC_GEMM: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const ENTRY_GEMM: &str = "owl_dense_gemm_w4a16_g32_f16";
const ENTRY_WPR: &str = "owl_gemv_w4a16_g32_wpr_f16";
const ENTRY_G: &str = "owl_gemv_w4a16_g32_g_f16";
const G: usize = 32; // AWQ 组大小
const PEAK_GBS: f64 = 1008.0;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let body = if entry == ENTRY_GEMM { SRC_GEMM } else { SRC };
    let src: &str = Box::leak(
        body.replace("#include <cstdint>", "typedef unsigned int uint32_t;")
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
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

/// 权重位型（垃圾态可计时；数值门另用确定性小值）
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

/// CPU 参考：**与核内同算术**（(q−zp)·s 先舍入 f16，再 f16×f16 → f32 累加）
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

#[test]
fn dense_w4_gemv_parity() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_m1 = compile(&ctx, ENTRY_M1);
    let f_mt8 = compile(&ctx, ENTRY_MT8);
    let f_mt7 = compile(&ctx, ENTRY_MT7);

    let (rows, cols) = (64usize, 512usize);
    let groups = cols / 32;
    let w = mk_w(rows, cols, 0x0BB6_7AE1);
    let s = mk_s(rows, cols);
    let z = mk_z(rows, cols);
    for m in [1usize, 2, 7, 8] {
        let x: Vec<u16> = (0..m * cols)
            .map(|i| half::f16::from_f32(((i as f32) * 0.013).sin() * 0.5).to_bits())
            .collect();
        let want = cpu_ref(&w, &s, &z, &x, rows, cols, m);
        let mut d_w = unsafe { stream.alloc::<u8>(rows * (cols / 2)) }.unwrap();
        let mut d_s = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
        let mut d_z = unsafe { stream.alloc::<u32>(rows.div_ceil(8) * groups) }.unwrap();
        let mut d_x = unsafe { stream.alloc::<u16>(m * cols) }.unwrap();
        let mut d_y = unsafe { stream.alloc::<u16>(m * rows) }.unwrap();
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        stream.memcpy_htod(&s, &mut d_s).unwrap();
        stream.memcpy_htod(&z, &mut d_z).unwrap();
        stream.memcpy_htod(&x, &mut d_x).unwrap();
        let (wp, _) = d_w.device_ptr(&stream);
        let (sp, _) = d_s.device_ptr(&stream);
        let (zp, _) = d_z.device_ptr(&stream);
        let (xp, _) = d_x.device_ptr(&stream);
        let (yp, _) = d_y.device_ptr(&stream);
        let (rows_i, cols_i, m_i) = (rows as i32, cols as i32, m as i32);
        if m == 1 {
            unsafe {
                stream
                    .launch_builder(&f_m1)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&xp)
                    .arg(&rows_i)
                    .arg(&cols_i)
                    .arg(&yp)
                    .launch(LaunchConfig {
                        grid_dim: ((rows.div_ceil(8)) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (cols * 2) as u32,
                    })
                    .expect("gemv m1");
            }
        } else {
            let (f, tok) = if m <= 7 {
                (&f_mt7, 7usize)
            } else {
                (&f_mt8, 8usize)
            };
            unsafe {
                stream
                    .launch_builder(f)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&xp)
                    .arg(&rows_i)
                    .arg(&cols_i)
                    .arg(&m_i)
                    .arg(&yp)
                    .launch(LaunchConfig {
                        grid_dim: ((rows / 32) as u32, m.div_ceil(tok) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (tok * (512 + 32) * 4) as u32,
                    })
                    .expect("gemv mt");
            }
        }
        stream.synchronize().unwrap();
        // 诊断：m=1 也走一次 MT8（定位"MT body 本身"vs"token 维"）
        if m == 1 {
            unsafe {
                stream
                    .launch_builder(&f_mt8)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&xp)
                    .arg(&rows_i)
                    .arg(&cols_i)
                    .arg(&m_i)
                    .arg(&yp)
                    .launch(LaunchConfig {
                        grid_dim: ((rows / 32) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (8 * (512 + 32) * 4) as u32,
                    })
                    .expect("mt8 tok1");
            }
            stream.synchronize().unwrap();
            let mut g1 = vec![0u16; rows];
            stream.memcpy_dtoh(&d_y, &mut g1).unwrap();
            let g1: Vec<f32> = g1
                .iter()
                .map(|b| half::f16::from_bits(*b).to_f32())
                .collect();
            let d1 = want
                .iter()
                .zip(&g1)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("[w4g-parity] 诊断 MT8(tok=1): max|Δ|={d1:.3e}");
        }
        let mut got = vec![0u16; m * rows];
        stream.memcpy_dtoh(&d_y, &mut got).unwrap();
        let got: Vec<f32> = got
            .iter()
            .map(|b| half::f16::from_bits(*b).to_f32())
            .collect();
        let maxd = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let mut per_t = vec![0f32; m];
        for t in 0..m {
            for r in 0..rows {
                let d = (want[t * rows + r] - got[t * rows + r]).abs();
                per_t[t] = per_t[t].max(d);
            }
        }
        let mut per_half = vec![0f32; 2];
        for t in 0..m {
            for r in 0..rows {
                let d = (want[t * rows + r] - got[t * rows + r]).abs();
                per_half[(r * 2) / rows] = per_half[(r * 2) / rows].max(d);
            }
        }
        eprintln!(
            "[w4g-parity] m={m}: max|Δ|={maxd:.3e} | 相对 {:.2e} | per-token {per_t:?} | per-row-half {per_half:?}",
            maxd / scale
        );
        assert!(maxd / scale < 2e-3, "m={m} 数值门失败: {maxd} / {scale}");
    }
}

#[test]
fn dense_w4_gemv_vs_marlin() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_m1 = compile(&ctx, ENTRY_M1);
    let f_mt8 = compile(&ctx, ENTRY_MT8);
    let f_mt7 = compile(&ctx, ENTRY_MT7);

    // (n=rows, k=cols, 发/步, tag) —— Qwen4 decode 生产清单（m≤8 的三条路共用）
    let shapes: &[(usize, usize, usize, &str)] = &[
        (8192, 2048, 30, "in_proj_qkv"),
        (8192, 2048, 10, "qkv_proj"),
        (4096, 2048, 30, "in_proj_z"),
        (2048, 4096, 40, "o/out_proj"),
        (1024, 2048, 40, "shared gate_up"),
        (2048, 512, 40, "shared down"),
        (512, 2048, 20, "k/v"),
        (256, 8192, 80, "hc down"),
    ];
    eprintln!(
        "{:>15} {:>3} {:>10} {:>8} {:>8} {:>8} {:>6} {:>8}",
        "shape", "m", "GEMVµs", "GB/s", "%peak", "marlinµs", "g32GEMMµs", "发/步"
    );
    for &(rows, cols, per_step, tag) in shapes {
        let groups = cols / 32;
        for m in [1usize, 5, 7, 8] {
            let w = mk_w(rows, cols, 0x0BB6_7AE1);
            let s = mk_s(rows, cols);
            let z = mk_z(rows, cols);
            let x: Vec<u16> = (0..m * cols)
                .map(|i| half::f16::from_f32(((i as f32) * 0.017).sin() * 0.5).to_bits())
                .collect();
            let mut d_w = unsafe { stream.alloc::<u8>(rows * (cols / 2)) }.unwrap();
            let mut d_s = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
            let mut d_z = unsafe { stream.alloc::<u32>(rows.div_ceil(8) * groups) }.unwrap();
            let mut d_x = unsafe { stream.alloc::<u16>(m * cols) }.unwrap();
            let mut d_y = unsafe { stream.alloc::<u16>(m * rows) }.unwrap();
            stream.memcpy_htod(&w, &mut d_w).unwrap();
            stream.memcpy_htod(&s, &mut d_s).unwrap();
            stream.memcpy_htod(&z, &mut d_z).unwrap();
            stream.memcpy_htod(&x, &mut d_x).unwrap();
            let (wp, _) = d_w.device_ptr(&stream);
            let (sp, _) = d_s.device_ptr(&stream);
            let (zp, _) = d_z.device_ptr(&stream);
            let (xp, _) = d_x.device_ptr(&stream);
            let (yp, _) = d_y.device_ptr(&stream);
            let (rows_i, cols_i, m_i) = (rows as i32, cols as i32, m as i32);
            let launch = || {
                if m == 1 {
                    unsafe {
                        stream
                            .launch_builder(&f_m1)
                            .arg(&wp)
                            .arg(&sp)
                            .arg(&zp)
                            .arg(&xp)
                            .arg(&rows_i)
                            .arg(&cols_i)
                            .arg(&yp)
                            .launch(LaunchConfig {
                                grid_dim: ((rows.div_ceil(8)) as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: (cols * 2) as u32,
                            })
                            .expect("gemv m1");
                    }
                } else {
                    let (f, tok) = if m <= 7 {
                        (&f_mt7, 7usize)
                    } else {
                        (&f_mt8, 8usize)
                    };
                    unsafe {
                        stream
                            .launch_builder(f)
                            .arg(&wp)
                            .arg(&sp)
                            .arg(&zp)
                            .arg(&xp)
                            .arg(&rows_i)
                            .arg(&cols_i)
                            .arg(&m_i)
                            .arg(&yp)
                            .launch(LaunchConfig {
                                grid_dim: ((rows / 32) as u32, m.div_ceil(tok) as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: (tok * (512 + 32) * 4) as u32,
                            })
                            .expect("gemv mt");
                    }
                }
            };
            for _ in 0..5 {
                launch();
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    launch();
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 100.0;
            let bytes = (rows * cols / 2) as f64; // nibble 主体（scale/zp 约 1/16）
            let gbs = bytes / (us * 1e-6) / 1e9;
            let mar = marlin_us(rows, cols, m);
            // warp 级 k 切分扫档（仅 m=1 有意义）
            let mut wpr_txt = String::new();
            if m == 1 {
                let f_g = compile(&ctx, ENTRY_G);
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
                        .expect("g-ver");
                };
                for _ in 0..5 {
                    fire_g();
                }
                stream.synchronize().unwrap();
                let mut bg = f64::MAX;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..100 {
                        fire_g();
                    }
                    stream.synchronize().unwrap();
                    bg = bg.min(t0.elapsed().as_secs_f64());
                }
                wpr_txt.push_str(&format!(" x-global={:.2}", bg * 1e6 / 100.0));
                let f_w = compile(&ctx, ENTRY_WPR);
                let (wpr_i, rows_i2, cols_i2) = (0i32, rows as i32, cols as i32);
                for wpr in [2i32, 4, 8] {
                    if cols % (wpr as usize * 32) != 0 {
                        continue;
                    }
                    let rpb = 8 / wpr as usize;
                    let fire = |wpr: i32| unsafe {
                        stream
                            .launch_builder(&f_w)
                            .arg(&wp)
                            .arg(&sp)
                            .arg(&zp)
                            .arg(&xp)
                            .arg(&rows_i2)
                            .arg(&cols_i2)
                            .arg(&wpr)
                            .arg(&yp)
                            .launch(LaunchConfig {
                                grid_dim: (rows.div_ceil(rpb) as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: (cols * 2) as u32,
                            })
                            .expect("wpr");
                    };
                    let _ = wpr_i;
                    for _ in 0..5 {
                        fire(wpr);
                    }
                    stream.synchronize().unwrap();
                    let mut b3 = f64::MAX;
                    for _ in 0..5 {
                        let t0 = std::time::Instant::now();
                        for _ in 0..100 {
                            fire(wpr);
                        }
                        stream.synchronize().unwrap();
                        b3 = b3.min(t0.elapsed().as_secs_f64());
                    }
                    wpr_txt.push_str(&format!(" wpr{wpr}={:.2}", b3 * 1e6 / 100.0));
                }
            }
            // 现有 g32 GEMM 档（同 bank，权重先展开进 smem）
            let f_gemm = compile(&ctx, ENTRY_GEMM);
            let gemm_us = {
                let fire = || unsafe {
                    stream
                        .launch_builder(&f_gemm)
                        .arg(&xp)
                        .arg(&wp)
                        .arg(&sp)
                        .arg(&zp)
                        .arg(&m_i)
                        .arg(&rows_i)
                        .arg(&cols_i)
                        .arg(&(groups as i32))
                        .arg(&yp)
                        .launch(LaunchConfig {
                            grid_dim: ((rows / 32) as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .expect("g32 gemm");
                };
                for _ in 0..5 {
                    fire();
                }
                stream.synchronize().unwrap();
                let mut b2 = f64::MAX;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..100 {
                        fire();
                    }
                    stream.synchronize().unwrap();
                    b2 = b2.min(t0.elapsed().as_secs_f64());
                }
                b2 * 1e6 / 100.0
            };
            let mar_txt = fi_support::fmt_metric(mar, 8, 2);
            println!(
                "{tag:>15} {m:3} {us:10.2} {gbs:8.1} {:7.1}% {mar_txt} {gemm_us:9.2} {per_step:6}{wpr_txt}",
                100.0 * gbs / PEAK_GBS
            );
        }
    }
}

/// marlin auto 同形状（同 harness 计时；口径 = g32+zp）
fn marlin_us(rows: usize, cols: usize, m: usize) -> f64 {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        return f64::NAN;
    };
    use cudarc::driver::DevicePtr as _;
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let groups = cols / 32;
    let a_h: Vec<u16> = vec![0x3C00u16; m * cols];
    let b_h: Vec<i32> = vec![0x2222_2222i32; (cols / 8) * rows];
    let s_h: Vec<u16> = vec![0x3C00u16; groups * rows];
    let z_h: Vec<i32> = vec![0i32; groups * rows.div_ceil(8) + 16];
    let ws_h: Vec<i32> = vec![0i32; owl_kernels::family::marlin::v2_workspace_len(rows)];
    let tmp_h: Vec<u8> = vec![0u8; 64 << 20];
    let (mut a, mut b, mut c, mut s, mut z, mut ws, mut tmp);
    unsafe {
        a = stream.alloc::<u16>(a_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c = stream.alloc::<u16>(m * rows).unwrap();
        s = stream.alloc::<u16>(s_h.len()).unwrap();
        z = stream.alloc::<i32>(z_h.len()).unwrap();
        ws = stream.alloc::<i32>(ws_h.len()).unwrap();
        tmp = stream.alloc::<u8>(tmp_h.len()).unwrap();
    }
    stream.memcpy_htod(&a_h, &mut a).unwrap();
    stream.memcpy_htod(&b_h, &mut b).unwrap();
    stream.memcpy_htod(&s_h, &mut s).unwrap();
    stream.memcpy_htod(&z_h, &mut z).unwrap();
    stream.memcpy_htod(&ws_h, &mut ws).unwrap();
    let (ap, _) = a.device_ptr(&stream);
    let (bp, _) = b.device_ptr(&stream);
    let (cp, _) = c.device_ptr(&stream);
    let (sp, _) = s.device_ptr(&stream);
    let (zp, _) = z.device_ptr(&stream);
    let (wsp, _) = ws.device_ptr(&stream);
    let (tp, _) = tmp.device_ptr(&stream);
    let cu = stream.cu_stream() as usize;
    let launch = || unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_raw(
            ap as *const u16,
            bp as *const i32,
            cp as *mut u16,
            sp as *const u16,
            zp as *const i32,
            tp as *const std::ffi::c_void,
            m as i32,
            rows as i32,
            cols as i32,
            wsp as *mut i32,
            32,
            ord as i32,
            cu,
        )
        .expect("marlin")
    };
    for _ in 0..5 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best * 1e6 / 100.0
}
