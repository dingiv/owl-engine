//! 最小几何定位（E=1, rows=32, cols=32, groups=1, n=1）：
//! x=1、q=1、zp=0、s=1 ⇒ 期望 dot = 32（32 个 k 全为 1）。
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
const SRC: &str = include_str!("../cu/elems/moe_down_rowwarp.cu");
#[test]
fn min() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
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
        .load_function("owl_moe_down_rowwarp8_f16")
        .unwrap();
    let (e, rows, cols, groups, n) = (1i32, 32i32, 32i32, 1i32, 1i32);
    let w: Vec<u8> = vec![0x11; (e * rows * cols / 2) as usize]; // 每 nibble = 1
    let s: Vec<u16> = vec![0x3F80; (e * rows * groups) as usize]; // bf16 1.0
    let z: Vec<u32> = vec![0; (e * ((rows + 7) / 8) * groups) as usize];
    let x: Vec<u16> = vec![half::f16::from_f32(1.0).to_bits(); (n * cols) as usize];
    let off: Vec<f32> = vec![0.0, 1.0];
    let mut dw = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut ds = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut dz = unsafe { stream.alloc::<u32>(z.len()) }.unwrap();
    let mut dx = unsafe { stream.alloc::<u16>(x.len()) }.unwrap();
    let mut dof = unsafe { stream.alloc::<f32>(2) }.unwrap();
    let mut dy = unsafe { stream.alloc::<u16>((n * rows) as usize) }.unwrap();
    stream.memcpy_htod(&w, &mut dw).unwrap();
    stream.memcpy_htod(&s, &mut ds).unwrap();
    stream.memcpy_htod(&z, &mut dz).unwrap();
    stream.memcpy_htod(&x, &mut dx).unwrap();
    stream.memcpy_htod(&off, &mut dof).unwrap();
    let (wp, _) = dw.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (zp, _) = dz.device_ptr(&stream);
    let (xp, _) = dx.device_ptr(&stream);
    let (op, _) = dof.device_ptr(&stream);
    let (yp, _) = dy.device_ptr(&stream);
    let cfg = LaunchConfig {
        grid_dim: ((rows / 4) as u32, e as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let zero_i = 0i32;
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&xp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&n)
            .arg(&rows)
            .arg(&cols)
            .arg(&groups)
            .arg(&e)
            .arg(&op)
            .arg(&zero_i)
            .arg(&yp)
            .launch(cfg)
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut got = vec![0u16; (n * rows) as usize];
    stream.memcpy_dtoh(&dy, &mut got).unwrap();
    stream.synchronize().unwrap();
    let vals: Vec<f32> = got
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    eprintln!("[min] y[0..8] = {:?}（期望全 32）", &vals[..8]);
    assert!(vals.iter().all(|v| (*v - 32.0).abs() < 1e-3), "最小例错");
}
