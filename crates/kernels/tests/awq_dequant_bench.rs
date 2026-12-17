//! **AWQ(int4 g32) → f16 反量化：CPU vs GPU 台子**（2026-12-19）
//!
//! 背景（装载速度实测）：Qwen4-AWQ 41 档 `eval_load` 12.6 s 里
//! `load.mat.f16` 占 **7.3 s / 301 个键** —— 全是 `awq_build::dequant_u4_awq_f16_bytes`
//! 在 CPU 上把 dense 件的 int4 packed 反解成 f16。
//! 本台子把同一份算术写成 `owl_awq_dequant_u4_g32_f16`（GPU）：
//!   - **逐位一致**（f16 转换 = `__float2half_rn` = CPU `half::f16::from_f32`）；
//!   - 量两端墙钟，判"该不该接到装载路径"。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!    -p owl-kernels --features device,arch-sm86 --test awq_dequant_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

/// CPU 参考（与 `awq_build::dequant_u4_awq_f16_bytes` **同一公式**，单线程版）
fn cpu_ref(packed: &[u32], zp: &[u32], scales: &[f32], out: usize, k: usize) -> Vec<u16> {
    let groups = k / 32;
    let mut dst = vec![0u16; out * k];
    for o in 0..out {
        for g in 0..groups {
            let z = (zp[(o / 8) * groups + g] >> (4 * (o % 8))) & 0xF;
            let s = scales[o * groups + g];
            for j in 0..32 {
                let i = g * 32 + j;
                let q = (packed[o * (k / 8) + i / 8] >> (4 * (i % 8))) & 0xF;
                let w = (q as f32 - z as f32) * s;
                dst[o * k + i] = half::f16::from_f32(w).to_bits();
            }
        }
    }
    dst
}

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    let src = include_str!("../cu/elems/awq_dequant.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(awq_dequant)");
    let module = ctx.load_module(ptx).expect("module");
    module
        .load_function("owl_awq_dequant_u4_g32_f16")
        .expect("owl_awq_dequant_u4_g32_f16")
}

fn run_shape(ctx: &Arc<CudaContext>, f: &CudaFunction, out: usize, k: usize) {
    let stream = ctx.default_stream();
    let groups = k / 32;
    // 确定性数据：packed/zp 用 xor 序列，scales 小正数
    let packed: Vec<u32> = (0..out * (k / 8))
        .map(|i| (i as u32).wrapping_mul(2654435761))
        .collect();
    let zp: Vec<u32> = (0..(out / 8) * groups)
        .map(|i| i as u32)
        .collect();
    let scales: Vec<f32> = (0..out * groups)
        .map(|i| 1e-3 * ((i % 97) as f32 + 1.0))
        .collect();

    // CPU 参考 + 计时
    let t0 = Instant::now();
    let want = cpu_ref(&packed, &zp, &scales, out, k);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;

    // GPU
    let d_packed = stream.clone_htod(&packed).expect("packed");
    let d_zp = stream.clone_htod(&zp).expect("zp");
    let d_scales = stream.clone_htod(&scales).expect("scales");
    let d_out = stream.alloc_zeros::<u16>(out * k).expect("out");
    let words = (out * (k / 8)) as u32;
    let launch = || {
        let (p, _) = d_packed.device_ptr(&stream);
        let (z, _) = d_zp.device_ptr(&stream);
        let (s, _) = d_scales.device_ptr(&stream);
        let (o, _) = d_out.device_ptr(&stream);
        unsafe {
            stream
                .launch_builder(f)
                .arg(&p)
                .arg(&s)
                .arg(&z)
                .arg(&(out as i32))
                .arg(&(k as i32))
                .arg(&o)
                .launch(LaunchConfig {
                    grid_dim: (words.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch awq_dequant");
        }
    };
    launch(); // 暖机
    stream.synchronize().expect("sync");
    // 3 次取 min
    let mut gpu_ms = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        launch();
        stream.synchronize().expect("sync");
        gpu_ms = gpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
    }
    let got = stream.clone_dtoh(&d_out).expect("dtoh");
    assert_eq!(got.len(), want.len());
    let diff = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
    let bytes = (out * k * 2) as f64;
    println!(
        "[awq-dequant] out={out:>5} k={k:>5}: CPU {:>8.1} ms · GPU {:>6.2} ms ({:>6.1} GB/s 写) · 逐位差 {diff}",
        cpu_ms,
        gpu_ms,
        bytes / 1e9 / (gpu_ms / 1e3),
    );
    assert_eq!(diff, 0, "GPU 与 CPU 参考必须逐位相同（out={out}, k={k}）");
}

#[test]
fn awq_dequant_matches_cpu_and_timing() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let f = compile(&ctx);
    // Qwen4 生产形状（每层 dense 件）：qkv 8192×2048 / out 2048×4096 / shared down 2048×512
    for (out, k) in [
        (8192usize, 2048usize),
        (2048, 4096),
        (2048, 512),
        (512, 2048),
    ] {
        run_shape(&ctx, &f, out, k);
    }
}
