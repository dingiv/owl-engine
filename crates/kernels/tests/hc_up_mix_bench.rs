//! **F3 台子 + 质量门**（2026-12-10）：`owl_hc_up_mix_f16`（up+mix 单核）
//! 对旧链 `dense_gemm_w4a16_g32_f16`(up) → `owl_hc_mix_gate_inject_f16` **逐字节**，
//! 并给出发数/µs 对比。
//!
//! 生产几何（Qwen4）：H=2048、hc=4、hc_lowrank=256、T=1（decode）/5（verify）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test hc_up_mix_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_V2: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_HC: &str = include_str!("../cu/elems/hc_inject_f16.cu");
const SRC_UM: &str = include_str!("../cu/elems/hc_up_mix.cu");
const SRC_UM2: &str = include_str!("../cu/elems/hc_up_mix_v2.cu");
const SRC_UM3: &str = include_str!("../cu/elems/hc_up_mix_v3.cu");
// v4 已升为生产实现（同一个 .cu），台子里单独编译一份用于 A/B 计时
const SRC_UM4: &str = include_str!("../cu/elems/hc_up_mix.cu");

const H: usize = 2048;
const HC: usize = 4;
const K: usize = 256;

fn compile_defs(ctx: &Arc<CudaContext>, src: &str, entry: &str, defs: &[&str]) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86".into()),
            include_paths: vec!["/usr/local/cuda/include".into()],
            options: defs.iter().map(|d| format!("-D{d}")).collect(),
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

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

fn nibbles(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xFF) as u8
        })
        .collect()
}

fn time_us(stream: &Arc<cudarc::driver::CudaStream>, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            f();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best * 1e6 / 100.0
}

/// 每轮先 L2 冲刷再计时（减掉冲刷本身的基线）。生产图里 HC up 的权重每轮都是
/// 冷读（80 块 × 1 MB 穿过 6 MB L2），热态台子会低估时间。
fn time_us_flush(
    stream: &Arc<cudarc::driver::CudaStream>,
    flush: &mut impl FnMut(),
    mut f: impl FnMut(),
) -> f64 {
    let base = time_us(stream, || flush());
    for _ in 0..10 {
        flush();
        f();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            flush();
            f();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    (best * 1e6 / 100.0) - base
}

#[test]
fn hc_up_mix_gate_and_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[f3] device = {}", ctx.name().unwrap_or_default());

    let rows = HC * H; // up 输出行数（4H）
    let groups = K / 32; // 8
    let w = nibbles(rows * K / 2, 0x1234);
    // **非平凡 scale**（2026-12-10：金标发现常数 scale 掩盖行索引错——台子必须变化）
    let s: Vec<u16> = (0..rows * groups)
        .map(|i| {
            let f = 0.002 + ((i % 37) as f32) * 0.0009;
            half::f16::from_f32(f).to_bits()
        })
        .collect();
    let zp = nibbles(rows.div_ceil(8) * groups, 0x5678)
        .iter()
        .map(|&b| b as u32)
        .collect::<Vec<u32>>();
    let winj = nibbles(0, 0); // 占位（inject 用下面单独构造）
    let _ = winj;

    let mut d_w = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(zp.len()) }.unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_z).unwrap();

    let f_gemm = compile(&ctx, SRC_V2, "owl_dense_gemm_w4a16_g32_f16");
    let f_mix = compile(&ctx, SRC_HC, "owl_hc_mix_gate_inject_f16");
    let f_inj = compile(&ctx, SRC_HC, "owl_hc_inject_f16");
    let f_um16 = compile_defs(&ctx, SRC_UM, "owl_hc_up_mix_f16", &["HUM_BN=16"]);
    let f_new = compile(&ctx, SRC_UM, "owl_hc_up_mix_f16");
    let f_v2 = compile(&ctx, SRC_UM2, "owl_hc_up_mix2_f16");
    let f_v3 = compile(&ctx, SRC_UM3, "owl_hc_up_mix3_f16");
    let f_v4 = compile(&ctx, SRC_UM4, "owl_hc_up_mix4_f16");
    // 拆件：GEMM 段单独 / inject 段单独 / 空核（量本台子的发射底噪）
    let f_v2g = compile_defs(&ctx, SRC_UM2, "owl_hc_up_mix2_f16", &["HUM2_NO_INJ"]);
    let f_v2i = compile_defs(&ctx, SRC_UM2, "owl_hc_up_mix2_f16", &["HUM2_NO_GEMM"]);
    let f_probe = compile_defs(
        &ctx,
        SRC_UM2,
        "owl_hc_up_mix2_f16",
        &["HUM2_PROBE", "HUM2_NO_INJ"],
    );
    let f_v3p = compile_defs(&ctx, SRC_UM3, "owl_hc_up_mix3_f16", &["HUM3_PROBE"]);
    let f_v4p = compile_defs(
        &ctx,
        SRC_UM4,
        "owl_hc_up_mix4_f16",
        &["HUM4_PROBE", "HUM4_NO_INJ"],
    );
    let f_nop = compile(
        &ctx,
        "extern \"C\" __global__ void owl_bench_nop() {}",
        "owl_bench_nop",
    );
    // L2 冲刷缓冲（32 MB > 6 MB L2）
    let mut d_flush = unsafe { stream.alloc::<u8>(32 << 20) }.unwrap();
    let (flp, _) = d_flush.device_ptr(&stream);
    eprintln!("[f3] L2 冲刷缓冲 @ {flp:#x}");

    for &t in &[5usize, 1usize] {
        let low: Vec<u16> = (0..t * K)
            .map(|i| half::f16::from_f32(((i % 83) as f32 / 83.0) - 0.5).to_bits())
            .collect();
        let xn: Vec<u16> = (0..t * rows)
            .map(|i| half::f16::from_f32(((i * 7 % 89) as f32 / 89.0) - 0.5).to_bits())
            .collect();
        // inject 权重 [HC, HC*H]，量级 ~0.02
        let wj: Vec<u16> = (0..HC * rows)
            .map(|i| half::f16::from_f32(((i % 17) as f32 - 8.0) * 0.0025).to_bits())
            .collect();

        let mut d_low = unsafe { stream.alloc::<u16>(t * K) }.unwrap();
        let mut d_xn = unsafe { stream.alloc::<u16>(t * rows) }.unwrap();
        let mut d_wj = unsafe { stream.alloc::<u16>(HC * rows) }.unwrap();
        let mut d_up = unsafe { stream.alloc::<u16>(t * rows) }.unwrap();
        let mut d_out_ref = unsafe { stream.alloc::<u16>(t * H) }.unwrap();
        let mut d_out_new = unsafe { stream.alloc::<u16>(t * H) }.unwrap();
        let mut d_inj1 = unsafe { stream.alloc::<u16>(HC * t) }.unwrap();
        let mut d_inj2 = unsafe { stream.alloc::<u16>(HC * t) }.unwrap();
        let mut d_out_v4 = unsafe { stream.alloc::<u16>(t * H) }.unwrap();
        let mut d_inj_v4 = unsafe { stream.alloc::<u16>(HC * t) }.unwrap();
        let mut d_out_v3 = unsafe { stream.alloc::<u16>(t * H) }.unwrap();
        let mut d_inj_v3 = unsafe { stream.alloc::<u16>(HC * t) }.unwrap();
        let mut d_probe = unsafe { stream.alloc::<u32>(64) }.unwrap();
        let (prp, _) = d_probe.device_ptr(&stream);
        let (v3p, _) = d_out_v3.device_ptr(&stream);
        let (i3p, _) = d_inj_v3.device_ptr(&stream);
        let (v4p, _) = d_out_v4.device_ptr(&stream);
        let (i4p, _) = d_inj_v4.device_ptr(&stream);
        stream.memcpy_htod(&low, &mut d_low).unwrap();
        stream.memcpy_htod(&xn, &mut d_xn).unwrap();
        stream.memcpy_htod(&wj, &mut d_wj).unwrap();

        let (lp, _) = d_low.device_ptr(&stream);
        let (xp, _) = d_xn.device_ptr(&stream);
        let (wjp, _) = d_wj.device_ptr(&stream);
        let (up, _) = d_up.device_ptr(&stream);
        let (rp, _) = d_out_ref.device_ptr(&stream);
        let (np, _) = d_out_new.device_ptr(&stream);
        let (i1p, _) = d_inj1.device_ptr(&stream);
        let (i2p, _) = d_inj2.device_ptr(&stream);
        let (wp, _) = d_w.device_ptr(&stream);
        let (sp, _) = d_s.device_ptr(&stream);
        let (zpp, _) = d_z.device_ptr(&stream);

        let (ti, hi, rows_i, gi) = (t as i32, H as i32, rows as i32, groups as i32);
        let cfg_gemm = LaunchConfig {
            grid_dim: ((rows / 32) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // t ≤ 16 的 mix 列宽是 HC_MIX_INJ_COL = 256（不是 512；旧台子按 512 起 grid
        // ⇒ 一半列从未写过，逐字节门误报 5120/10240）
        let mix_col = if t > 16 { 512usize } else { 256usize };
        let cfg_mix = LaunchConfig {
            grid_dim: (t as u32, (H as f32 / mix_col as f32).ceil() as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_inj = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_new = LaunchConfig {
            grid_dim: ((H / 32) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let hcu = HC as u64;
        let hu = H as u64;
        let tu = t as u64;

        // 分件计时
        let gemm_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_gemm)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&ti)
                .arg(&rows_i)
                .arg(&(K as i32))
                .arg(&gi)
                .arg(&up)
                .launch(cfg_gemm)
                .expect("up gemm t");
        });
        let mix_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_mix)
                .arg(&xp)
                .arg(&up)
                .arg(&wjp)
                .arg(&i1p)
                .arg(&tu)
                .arg(&hu)
                .arg(&hcu)
                .arg(&rp)
                .launch(cfg_mix)
                .expect("mix t");
        });
        let cfg_um16 = LaunchConfig {
            grid_dim: ((H / 16) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_v2 = LaunchConfig {
            grid_dim: ((H / 32) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let v2_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_v2)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_v2)
                .expect("up_mix2 t");
        });
        // 阶段时钟探针（1 发，写进 d_up 当 u32 槽；t=5 时 d_up = 5*8192*2B 足够）
        unsafe {
            stream
                .launch_builder(&f_probe)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&prp)
                .arg(&np)
                .launch(cfg_v2)
                .expect("probe");
        }
        {
            let mut stamps = vec![0u32; 64];
            stream.memcpy_dtoh(&d_probe, &mut stamps).unwrap();
            stream.synchronize().unwrap();
            let names = [
                "①权重发射",
                "②low→smem",
                "②bar",
                "c0 dequant",
                "c0 mma",
                "c1 dequant",
                "c1 mma",
                "c2 dequant",
                "c2 mma",
                "c3 dequant",
                "c3 mma",
                "mix",
                "总计",
                "-",
            ];
            let total: u32 = stamps[12];
            eprint!("[f3] t={t} 探针(cycles)：");
            for (i, n) in names.iter().enumerate() {
                if i <= 12 {
                    eprint!("{n}={} ", stamps[i]);
                }
            }
            // 1.86 GHz 折算
            eprintln!("⇒ 总计 {:.2} µs @1.86GHz", total as f64 / 1860.0);
        }

        let mut flush_fn = || unsafe {
            stream.memset_zeros(&mut d_flush).expect("flush");
        };
        let cfg_v3p = LaunchConfig {
            grid_dim: ((H / 32 + 4 * t) as u32, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // v3 阶段探针
        unsafe {
            stream
                .launch_builder(&f_v3p)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&prp)
                .arg(&np)
                .launch(cfg_v3p)
                .expect("v3 probe");
        }
        {
            let mut stamps = vec![0u32; 64];
            stream.memcpy_dtoh(&d_probe, &mut stamps).unwrap();
            stream.synchronize().unwrap();
            eprint!("[f3] t={t} v3 探针(cycles)：");
            let names = [
                "①low发射",
                "②qd解包",
                "③bar",
                "tok0",
                "tok1",
                "tok2",
                "tok3",
                "tok4",
                "tok5",
                "tok6",
                "tok7",
                "④tok完",
                "⑤mix",
            ];
            for (i, n) in names.iter().enumerate() {
                eprint!("{n}={} ", stamps[i]);
            }
            let mhz = if stamps[14] > 0 {
                stamps[13] as f64 / stamps[14] as f64 * 1000.0
            } else {
                0.0
            };
            eprintln!(
                "总计={} cycles / {} ns ⇒ {:.2} µs，实测 SM 时钟 {:.0} MHz",
                stamps[13],
                stamps[14],
                stamps[13] as f64 / mhz / 1000.0,
                mhz
            );
        }

        // v3：GEMV 体（grid = h/32 + 4t）
        let cfg_v3 = LaunchConfig {
            grid_dim: ((H / 32 + 4 * t) as u32, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        let v3_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_v3)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i3p)
                .arg(&v3p)
                .launch(cfg_v3)
                .expect("up_mix3 t");
        });
        let v3_flush_us = time_us_flush(&stream, &mut flush_fn, || unsafe {
            stream
                .launch_builder(&f_v3)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i3p)
                .arg(&v3p)
                .launch(cfg_v3)
                .expect("up_mix3 tf");
        });
        let cfg_v4 = LaunchConfig {
            grid_dim: ((H / 32 + 4 * t) as u32, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // v4 阶段探针
        unsafe {
            stream
                .launch_builder(&f_v4p)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&prp)
                .arg(&np)
                .launch(cfg_v4)
                .expect("v4 probe");
        }
        {
            let mut stamps = vec![0u32; 64];
            stream.memcpy_dtoh(&d_probe, &mut stamps).unwrap();
            stream.synchronize().unwrap();
            eprintln!(
                "[f3] t={t} v4 探针(cycles)：①LDG发={} ②bar+low={} ③两half(dequant+mma)={} ④bar={} ⑤up落smem={} ⑥mix={} · 总={}",
                stamps[0], stamps[1], stamps[3], stamps[4], stamps[5], stamps[6], stamps[13]
            );
        }

        // v4：16 warp / 512 线程 + f16 dequant(LUT)。grid = h/32 + 4t
        let v4_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_v4)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i4p)
                .arg(&v4p)
                .launch(cfg_v4)
                .expect("up_mix4 t");
        });
        let v4_flush_us = time_us_flush(&stream, &mut flush_fn, || unsafe {
            stream
                .launch_builder(&f_v4)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i4p)
                .arg(&v4p)
                .launch(cfg_v4)
                .expect("up_mix4 tf");
        });
        let nop_us = time_us(&stream, || unsafe {
            stream.launch_builder(&f_nop).launch(cfg_v2).expect("nop t");
        });
        // 发射底噪标定：同核连发 2 / 4 次 ⇒ 斜率 = 每发真实成本，截距 = 固定间隙
        let nop2_us = time_us(&stream, || unsafe {
            stream.launch_builder(&f_nop).launch(cfg_v2).expect("nop2");
            stream.launch_builder(&f_nop).launch(cfg_v2).expect("nop2");
        });
        let nop4_us = time_us(&stream, || unsafe {
            for _ in 0..4 {
                stream.launch_builder(&f_nop).launch(cfg_v2).expect("nop4");
            }
        });
        let v3x2_us = time_us(&stream, || unsafe {
            for _ in 0..2 {
                stream
                    .launch_builder(&f_v3)
                    .arg(&lp)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zpp)
                    .arg(&xp)
                    .arg(&wjp)
                    .arg(&ti)
                    .arg(&hi)
                    .arg(&i3p)
                    .arg(&v3p)
                    .launch(cfg_v3)
                    .expect("v3x2");
            }
        });
        eprintln!(
            "[f3] t={t} 发射标定：nop×1 {nop_us:.2} · ×2 {nop2_us:.2} · ×4 {nop4_us:.2} µs              ⇒ 斜率 {:.2}/发、截距 {:.2} | v3×2 {v3x2_us:.2}（单发 {v3_us:.2}）",
            (nop4_us - nop2_us) / 2.0,
            nop2_us - (nop4_us - nop2_us) / 2.0,
        );
        let v2g_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_v2g)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_v2)
                .expect("v2 gemm-only");
        });
        let v2i_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_v2i)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_v2)
                .expect("v2 inj-only");
        });
        let v2_flush_us = time_us_flush(&stream, &mut flush_fn, || unsafe {
            stream
                .launch_builder(&f_v2)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_v2)
                .expect("up_mix2 tf");
        });
        let v1_flush_us = time_us_flush(&stream, &mut flush_fn, || unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_new)
                .expect("up_mix tf");
        });
        let um16_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_um16)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_um16)
                .expect("up_mix16 t");
        });
        let um_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_new)
                .expect("up_mix t");
        });
        let inj_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_inj)
                .arg(&xp)
                .arg(&wjp)
                .arg(&tu)
                .arg(&hu)
                .arg(&hcu)
                .arg(&i2p)
                .launch(cfg_inj)
                .expect("inject t");
        });
        eprintln!("[f3] t={t} 分件: up_gemm {gemm_us:.2} + mix_inject {mix_us:.2} = {:.2} | up_mix+inject 单发 {um_us:.2}（inject 单独 {inj_us:.2}）· **BN16 {um16_us:.2}** · **v2 {v2_us:.2}（冲刷 {v2_flush_us:.2} vs v1 冲刷 {v1_flush_us:.2}）** · nop {nop_us:.2} · v2 拆件 gemm {v2g_us:.2} / inj {v2i_us:.2} · v3 {v3_us:.2} · **v4 {v4_us:.2}（冲刷 {v4_flush_us:.2}）**",gemm_us + mix_us);
        // 旧链
        let old_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_gemm)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&ti)
                .arg(&rows_i)
                .arg(&(K as i32))
                .arg(&gi)
                .arg(&up)
                .launch(cfg_gemm)
                .expect("up gemm");
            stream
                .launch_builder(&f_mix)
                .arg(&xp)
                .arg(&up)
                .arg(&wjp)
                .arg(&i1p)
                .arg(&tu)
                .arg(&hu)
                .arg(&hcu)
                .arg(&rp)
                .launch(cfg_mix)
                .expect("mix_inject");
        });
        // 新链（**单发**：up+mix 与 inject 并发在两个 warp 组）
        let new_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_new)
                .expect("up_mix");
        });
        stream.synchronize().unwrap();

        // v2 与旧链：mixed 逐字节 + inj 逐字节（v2 的 inj 走 (c,token) 任务，归约树同 v1）
        // 重跑一次 v2（后面的 v1/BN16 计时会把 d_out_new/d_inj2 覆盖）
        unsafe {
            stream
                .launch_builder(&f_v2)
                .arg(&lp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&xp)
                .arg(&wjp)
                .arg(&ti)
                .arg(&hi)
                .arg(&i2p)
                .arg(&np)
                .launch(cfg_v2)
                .expect("up_mix2 gate");
        }
        let mut a2 = vec![0u16; t * H];
        let mut c3 = vec![0u16; HC * t];
        stream.memcpy_dtoh(&d_out_new, &mut a2).unwrap();
        stream.memcpy_dtoh(&d_inj2, &mut c3).unwrap();
        stream.synchronize().unwrap();

        // 质量门：mixed 与 inj 都要逐字节
        let mut a = vec![0u16; t * H];
        let mut b = vec![0u16; t * H];
        let mut c1 = vec![0u16; HC * t];
        let mut c2 = vec![0u16; HC * t];
        stream.memcpy_dtoh(&d_out_ref, &mut a).unwrap();
        stream.memcpy_dtoh(&d_out_new, &mut b).unwrap();
        stream.memcpy_dtoh(&d_inj1, &mut c1).unwrap();
        stream.memcpy_dtoh(&d_inj2, &mut c2).unwrap();
        stream.synchronize().unwrap();
        let bad_mix = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        let bad_inj = c1.iter().zip(c2.iter()).filter(|(x, y)| x != y).count();
        eprintln!(
            "[f3] t={t}: mixed 不同 {bad_mix}/{} · inj 不同 {bad_inj}/{} · \
             旧链 {old_us:6.2} µs → 新链 {new_us:6.2} µs（Δ {:+.2}，×40 层 {:+.1} µs/步）",
            t * H,
            HC * t,
            new_us - old_us,
            (new_us - old_us) * 40.0
        );
        assert_eq!(bad_mix, 0, "F3 mixed 与旧链不逐字节同（t={t}）");
        assert_eq!(bad_inj, 0, "F3 inject 与旧链不逐字节同（t={t}）");

        // v2 门（先跑 v2 再比：上面 d_out_new/d_inj2 已被 v2 覆盖）
        let bad_mix2 = a.iter().zip(a2.iter()).filter(|(x, y)| x != y).count();
        let bad_inj2 = c1.iter().zip(c3.iter()).filter(|(x, y)| x != y).count();
        let ulp_max = a
            .iter()
            .zip(a2.iter())
            .map(|(x, y)| {
                let (fx, fy) = (
                    half::f16::from_bits(*x).to_f32(),
                    half::f16::from_bits(*y).to_f32(),
                );
                (fx - fy).abs()
            })
            .fold(0.0f32, f32::max);
        eprintln!("[f3] t={t}: **v2** mixed 不同 {bad_mix2}/{} · inj 不同 {bad_inj2}/{} · max|Δ| {ulp_max:.3e}",
                  t * H, HC * t);
        assert_eq!(bad_inj2, 0, "F3b inject 与旧链不逐字节同（t={t}）");
        assert_eq!(bad_mix2, 0, "F3b mixed 与旧链不逐字节同（t={t}）");

        // v3 门（GEMV 体：up 的 k 求和顺序变了 ⇒ 逐字节不可能，按 ULP/相对误差判）
        let mut a3 = vec![0u16; t * H];
        let mut c4 = vec![0u16; HC * t];
        stream.memcpy_dtoh(&d_out_v3, &mut a3).unwrap();
        stream.memcpy_dtoh(&d_inj_v3, &mut c4).unwrap();
        stream.synchronize().unwrap();
        let bad_inj3 = c1.iter().zip(c4.iter()).filter(|(x, y)| x != y).count();
        let mut diff = 0usize;
        let mut over1ulp = 0usize;
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (x, y) in a.iter().zip(a3.iter()) {
            if x == y {
                continue;
            }
            diff += 1;
            let (fx, fy) = (
                half::f16::from_bits(*x).to_f32(),
                half::f16::from_bits(*y).to_f32(),
            );
            let d = (fx - fy).abs();
            let ulp = (fx.abs() * (1.0 / 1024.0)).max(5.96e-8);
            if d > 1.5 * ulp {
                over1ulp += 1;
            }
            max_abs = max_abs.max(d);
            if fx.abs() > 1e-3 {
                max_rel = max_rel.max(d / fx.abs());
            }
        }
        eprintln!("[f3] t={t}: **v3** mixed 差 {diff}/{}（>1ULP {over1ulp}）· max|Δ| {max_abs:.3e} · max rel {max_rel:.3e} · inj 不同 {bad_inj3}/{}",
                  t * H, HC * t);
        // v3 是**结构性对照实验**（GEMV 体，未接线）：inject 逐字节必须同；
        // mixed 只报 ULP 直方图（f32 求和顺序不同 ⇒ 逐字节不可能），不设硬门。
        assert_eq!(bad_inj3, 0, "F3c inject 与旧链不逐字节同（t={t}）");

        // v4 门：与旧链**逐字节**（dequant 走 f16 但舍入点相同；mma/mix 同序）
        let mut a4 = vec![0u16; t * H];
        let mut c5 = vec![0u16; HC * t];
        stream.memcpy_dtoh(&d_out_v4, &mut a4).unwrap();
        stream.memcpy_dtoh(&d_inj_v4, &mut c5).unwrap();
        stream.synchronize().unwrap();
        let bad_mix4 = a.iter().zip(a4.iter()).filter(|(x, y)| x != y).count();
        let bad_inj4 = c1.iter().zip(c5.iter()).filter(|(x, y)| x != y).count();
        eprintln!(
            "[f3] t={t}: **v4** mixed 不同 {bad_mix4}/{} · inj 不同 {bad_inj4}/{}",
            t * H,
            HC * t
        );
        assert_eq!(bad_mix4, 0, "F3d mixed 与旧链不逐字节同（t={t}）");
        assert_eq!(bad_inj4, 0, "F3d inject 与旧链不逐字节同（t={t}）");
        eprintln!("[f3] t={t}: v3 结构性对照（超 1.5×ULP 的 {over1ulp} 个）");
    }
}
