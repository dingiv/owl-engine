//! Marlin scale_silu epilogue 逐位门（feat/marlin-epi）：
//! 旧 `gemm_v2_awq_raw` + `owl_scale_silu_f16` vs 新
//! `gemm_v2_awq_scale_silu_raw`（最终 C 写回 epilogue）。
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SILU_SRC: &str = include_str!("../cu/elems/scale_silu.cu");

#[test]
fn marlin_scale_silu_epi_matches_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SILU_SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    let f_silu = ctx
        .load_module(ptx)
        .expect("mod")
        .load_function("owl_scale_silu_f16")
        .expect("fn");

    const M: usize = 5;
    const N: usize = 256;
    const K: usize = 8192;
    const G: usize = 32;
    const SCALE: f32 = 0.25;
    let a_h: Vec<u16> = (0..M * K)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0) - 0.5).to_bits())
        .collect();
    let b_h: Vec<i32> = (0..(K / 8) * N)
        .map(|i| (i as i32).wrapping_mul(0x2222_2222))
        .collect();
    let s_h: Vec<u16> = (0..(K / G) * N)
        .map(|i| half::f16::from_f32(0.002 + (i % 17) as f32 * 1e-4).to_bits())
        .collect();
    let z_h: Vec<i32> = (0..(K / G) * (N / 8) + 16)
        .map(|i| (i as i32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let ws_len = owl_kernels::family::marlin::v2_workspace_len(N);
    let ws_h = vec![0i32; ws_len];
    let tmp_h = vec![0u8; 64 << 20];
    let (mut a, mut b, mut c0, mut c1, mut s, mut z, mut ws, tmp);
    unsafe {
        a = stream.alloc::<u16>(a_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c0 = stream.alloc::<u16>(M * N).unwrap();
        c1 = stream.alloc::<u16>(M * N).unwrap();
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
    let (c0p, _) = c0.device_ptr(&stream);
    let (c1p, _) = c1.device_ptr(&stream);
    let (sp, _) = s.device_ptr(&stream);
    let (zp, _) = z.device_ptr(&stream);
    let (wsp, _) = ws.device_ptr(&stream);
    let (tmpp, _) = tmp.device_ptr(&stream);
    let cu = stream.cu_stream() as usize;
    let dev = ord as i32;
    unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_raw(
            ap as *const u16,
            bp as *const i32,
            c0p as *mut u16,
            sp as *const u16,
            zp as *const i32,
            tmpp as *const std::ffi::c_void,
            M as i32,
            N as i32,
            K as i32,
            wsp as *mut i32,
            G as i32,
            dev,
            cu,
        )
        .expect("old marlin");
        stream
            .launch_builder(&f_silu)
            .arg(&c0p)
            .arg(&((M * N) as i32))
            .arg(&SCALE)
            .arg(&c1p)
            .launch(LaunchConfig {
                grid_dim: (((M * N).div_ceil(256 * 8)) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("scale_silu");
        owl_kernels::family::marlin::gemm_v2_awq_scale_silu_raw(
            ap as *const u16,
            bp as *const i32,
            c0p as *mut u16,
            sp as *const u16,
            zp as *const i32,
            tmpp as *const std::ffi::c_void,
            M as i32,
            N as i32,
            K as i32,
            wsp as *mut i32,
            G as i32,
            dev,
            cu,
            SCALE,
        )
        .expect("epi marlin");
    }
    stream.synchronize().unwrap();
    let mut refv = vec![0u16; M * N];
    let mut got = vec![0u16; M * N];
    stream.memcpy_dtoh(&c1, &mut refv).unwrap();
    stream.memcpy_dtoh(&c0, &mut got).unwrap();
    stream.synchronize().unwrap();
    let bad = refv.iter().zip(&got).filter(|(a, b)| a != b).count();
    eprintln!("[marlin-epi] scale_silu 不同 {bad}/{} 元素", refv.len());
    for i in [0usize, 1, 2, 255, 256, 257, 1023, 1279] {
        eprintln!(
            "[marlin-epi]   i={i} ref={:.6} got={:.6}",
            half::f16::from_bits(refv[i]).to_f32(),
            half::f16::from_bits(got[i]).to_f32()
        );
    }
    assert_eq!(bad, 0, "Marlin scale_silu epilogue 与旧链不逐位一致");
}
