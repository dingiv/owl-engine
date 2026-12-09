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

const H: usize = 2048;
const HC: usize = 4;
const K: usize = 256;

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
    let f_new = compile(&ctx, SRC_UM, "owl_hc_up_mix_f16");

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
        // driver 几何：t<=16 时 col=256（B 6c 的一列一线程路径），不是 512。
        let mix_col = if t <= 16 { 256usize } else { 512usize };
        let cfg_mix = LaunchConfig {
            grid_dim: (t as u32, H.div_ceil(mix_col) as u32, 1),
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
        eprintln!("[f3] t={t} 分件: up_gemm {gemm_us:.2} + mix_inject {mix_us:.2} = {:.2} | up_mix+inject 单发 {um_us:.2}（inject 单独 {inj_us:.2}）",
                  gemm_us + mix_us);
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
    }
}
