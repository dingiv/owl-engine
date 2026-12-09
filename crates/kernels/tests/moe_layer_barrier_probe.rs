//! 持久化 grid + 软件跨 CTA 栅栏的**地基台子**：正确性（不死锁/不丢轮）+ 每轮 µs。
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = include_str!("../cu/elems/moe_layer_barrier.cu");

#[test]
fn barrier_probe() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).unwrap();
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86".into()),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let f = ctx
        .load_module(ptx)
        .unwrap()
        .load_function("owl_moe_layer_barrier_probe")
        .unwrap();
    let ncta: u32 = owl_shared::env_reader::parse("OWL_BARRIER_GRID").unwrap_or(84u32);
    let mut d_out = unsafe { stream.alloc::<f32>(ncta as usize) }.unwrap();
    let mut d_cnt = unsafe { stream.alloc::<i32>(1) }.unwrap();
    let mut d_sen = unsafe { stream.alloc::<i32>(1) }.unwrap();
    eprintln!(
        "[barrier] device={} grid={ncta}",
        ctx.name().unwrap_or_default()
    );
    for &iters in &[1i32, 10, 100] {
        stream.memset_zeros(&mut d_out).unwrap();
        stream.memset_zeros(&mut d_cnt).unwrap();
        stream.memset_zeros(&mut d_sen).unwrap();
        let (op, _) = d_out.device_ptr(&stream);
        let (cp, _) = d_cnt.device_ptr(&stream);
        let (sp, _) = d_sen.device_ptr(&stream);
        let cfg = LaunchConfig {
            grid_dim: (ncta, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&op)
                .arg(&cp)
                .arg(&sp)
                .arg(&ncta)
                .arg(&iters)
                .launch(cfg)
                .unwrap();
        };
        launch();
        stream.synchronize().unwrap();
        let mut out = vec![0f32; ncta as usize];
        stream.memcpy_dtoh(&d_out, &mut out).unwrap();
        stream.synchronize().unwrap();
        let bad = out.iter().filter(|v| **v != iters as f32).count();
        assert_eq!(bad, 0, "iters={iters}: {bad} 个 CTA 掉轮");
        for _ in 0..5 {
            launch();
        }
        stream.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..20 {
            launch();
        }
        stream.synchronize().unwrap();
        eprintln!(
            "[barrier] iters={iters:3} ok · 每轮 {:.2} µs（含 {ncta} CTA 的栅栏）",
            t0.elapsed().as_secs_f64() * 1e6 / 20.0 / iters as f64
        );
    }
}
