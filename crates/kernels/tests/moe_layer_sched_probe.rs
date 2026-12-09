//! 持久化工作队列 + per-expert 标志的台子：正确性（不死锁/全覆盖）+ 每层 µs。
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
const SRC: &str = include_str!("../cu/elems/moe_layer_sched.cu");

#[test]
fn sched_probe() {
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
        .load_function("owl_moe_layer_sched_probe")
        .unwrap();
    let (experts, gu_tiles) = (24i32, 16i32);
    let total = experts * gu_tiles;
    let ncta = owl_shared::env_reader::parse("OWL_SCHED_GRID").unwrap_or(336u32);
    let mut d_out = unsafe { stream.alloc::<f32>(total as usize) }.unwrap();
    let mut d_out2 = unsafe { stream.alloc::<f32>(experts as usize) }.unwrap();
    let mut d_next = unsafe { stream.alloc::<i32>(1) }.unwrap();
    let mut d_done = unsafe { stream.alloc::<i32>(experts as usize) }.unwrap();
    let mut d_epoch = unsafe { stream.alloc::<i32>(1) }.unwrap();
    stream.memset_zeros(&mut d_epoch).unwrap();
    let (o, _) = d_out.device_ptr(&stream);
    let (o2, _) = d_out2.device_ptr(&stream);
    let (nx, _) = d_next.device_ptr(&stream);
    let (dn, _) = d_done.device_ptr(&stream);
    let (ep, _) = d_epoch.device_ptr(&stream);
    let mut gen: i32 = 0;
    let cfg = LaunchConfig {
        grid_dim: (ncta, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut one = |d_out: &mut cudarc::driver::CudaSlice<f32>,
                   d_out2: &mut cudarc::driver::CudaSlice<f32>,
                   d_next: &mut cudarc::driver::CudaSlice<i32>,
                   d_done: &mut cudarc::driver::CudaSlice<i32>| {
        stream.memset_zeros(d_out).unwrap();
        stream.memset_zeros(d_out2).unwrap();
        gen += 1;
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&o)
                .arg(&o2)
                .arg(&nx)
                .arg(&dn)
                .arg(&ep)
                .arg(&experts)
                .arg(&gu_tiles)
                .arg(&total)
                .arg(&gen)
                .launch(cfg)
                .unwrap();
        }
        stream.synchronize().unwrap();
    };
    one(&mut d_out, &mut d_out2, &mut d_next, &mut d_done);
    let (mut a, mut b) = (vec![0f32; total as usize], vec![0f32; experts as usize]);
    stream.memcpy_dtoh(&d_out, &mut a).unwrap();
    stream.memcpy_dtoh(&d_out2, &mut b).unwrap();
    stream.synchronize().unwrap();
    let miss = a.iter().filter(|v| **v == 0.0).count() + b.iter().filter(|v| **v == 0.0).count();
    assert_eq!(miss, 0, "有 tile/专家没跑到（{miss}）");
    for _ in 0..5 {
        one(&mut d_out, &mut d_out2, &mut d_next, &mut d_done);
    }
    let t0 = std::time::Instant::now();
    for _ in 0..50 {
        gen += 1;
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&o)
                .arg(&o2)
                .arg(&nx)
                .arg(&dn)
                .arg(&ep)
                .arg(&experts)
                .arg(&gu_tiles)
                .arg(&total)
                .arg(&gen)
                .launch(cfg)
                .unwrap();
        }
        stream.synchronize().unwrap();
    }
    eprintln!(
        "[sched] grid={ncta} experts={experts} gu_tiles={gu_tiles} 每层 {:.2} µs",
        t0.elapsed().as_secs_f64() * 1e6 / 50.0
    );
}
