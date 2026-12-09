//! F2 第一片逐位门：shared down（W4A16 g32）epilogue `add_shared`
//! vs 旧 `owl_dense_gemm_w4a16_g32_f16` + `owl_add_shared_gated_f16`。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!    -p owl-kernels --features device,arch-sm86 \
//!    --test dense_g32_add_shared_parity -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const G32_SRC: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const ASG_SRC: &str = include_str!("../cu/elems/add_shared_gated.cu");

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
        .expect("module")
        .load_function(entry)
        .expect("function")
}

#[test]
fn dense_g32_add_shared_matches_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_old = compile(&ctx, G32_SRC, "owl_dense_gemm_w4a16_g32_f16");
    let f_add = compile(&ctx, ASG_SRC, "owl_add_shared_gated_f16");
    let f_new = compile(&ctx, G32_SRC, "owl_dense_gemm_w4a16_g32_add_shared_f16");

    const T: usize = 5;
    const ROWS: usize = 2048;
    const COLS: usize = 512;
    const GROUPS: usize = COLS / 32;
    const E: usize = 256; // 生产 router 合流档：sg = [T, E+1] 的末列
    const SG_STRIDE: usize = E + 1;
    const SG_COL: usize = E;

    let w: Vec<u8> = (0..ROWS * COLS / 2)
        .map(|i| (i as u8).wrapping_mul(37) ^ 0x5A)
        .collect();
    let s: Vec<u16> = (0..ROWS * GROUPS)
        .map(|i| half::f16::from_f32(0.002 + (i % 17) as f32 * 1e-4).to_bits())
        .collect();
    let zp: Vec<u32> = (0..ROWS.div_ceil(8) * GROUPS)
        .map(|i| (i as u32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let x: Vec<u16> = (0..T * COLS)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0) - 0.5).to_bits())
        .collect();
    let routed: Vec<u16> = (0..T * ROWS)
        .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0) - 0.5).to_bits())
        .collect();
    let mut sg = vec![0.0f32; T * SG_STRIDE];
    for i in 0..T {
        sg[i * SG_STRIDE + SG_COL] = (i as f32 * 0.7).sin() * 2.0;
    }

    let (mut dw, mut ds, mut dz, mut dx, mut dr, mut dsg);
    let (mut dshared, mut dref, mut dnew);
    unsafe {
        dw = stream.alloc::<u8>(w.len()).unwrap();
        ds = stream.alloc::<u16>(s.len()).unwrap();
        dz = stream.alloc::<u32>(zp.len()).unwrap();
        dx = stream.alloc::<u16>(x.len()).unwrap();
        dr = stream.alloc::<u16>(routed.len()).unwrap();
        dsg = stream.alloc::<f32>(sg.len()).unwrap();
        dshared = stream.alloc::<u16>(T * ROWS).unwrap();
        dref = stream.alloc::<u16>(T * ROWS).unwrap();
        dnew = stream.alloc::<u16>(T * ROWS).unwrap();
    }
    stream.memcpy_htod(&w, &mut dw).unwrap();
    stream.memcpy_htod(&s, &mut ds).unwrap();
    stream.memcpy_htod(&zp, &mut dz).unwrap();
    stream.memcpy_htod(&x, &mut dx).unwrap();
    stream.memcpy_htod(&routed, &mut dr).unwrap();
    stream.memcpy_htod(&sg, &mut dsg).unwrap();

    let (wp, _) = dw.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (zp_, _) = dz.device_ptr(&stream);
    let (xp, _) = dx.device_ptr(&stream);
    let (rp, _) = dr.device_ptr(&stream);
    let (sgp, _) = dsg.device_ptr(&stream);
    let (shp, _) = dshared.device_ptr(&stream);
    let (refp, _) = dref.device_ptr(&stream);
    let (newp, _) = dnew.device_ptr(&stream);
    let (n, rows, cols, groups) = (T as i32, ROWS as i32, COLS as i32, GROUPS as i32);
    let cfg = LaunchConfig {
        grid_dim: ((ROWS / 32) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&f_old)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&n)
            .arg(&rows)
            .arg(&cols)
            .arg(&groups)
            .arg(&shp)
            .launch(cfg)
            .expect("old dense");
        stream
            .launch_builder(&f_add)
            .arg(&rp)
            .arg(&shp)
            .arg(&sgp)
            .arg(&(SG_STRIDE as i32))
            .arg(&(SG_COL as i32))
            .arg(&T)
            .arg(&ROWS)
            .arg(&refp)
            .launch(LaunchConfig {
                grid_dim: (((T * ROWS).div_ceil(256 * 8)) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("add_shared");
        stream
            .launch_builder(&f_new)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&n)
            .arg(&rows)
            .arg(&cols)
            .arg(&groups)
            .arg(&rp)
            .arg(&sgp)
            .arg(&(SG_STRIDE as i32))
            .arg(&(SG_COL as i32))
            .arg(&newp)
            .launch(cfg)
            .expect("fused");
    }
    stream.synchronize().unwrap();
    let mut a = vec![0u16; T * ROWS];
    let mut b = vec![0u16; T * ROWS];
    stream.memcpy_dtoh(&dref, &mut a).unwrap();
    stream.memcpy_dtoh(&dnew, &mut b).unwrap();
    stream.synchronize().unwrap();
    let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    eprintln!("[F2 down+add] 不同 {bad}/{} 元素", a.len());
    if bad != 0 {
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            if x != y {
                eprintln!(
                    "first diff i={i}: old={} new={}",
                    half::f16::from_bits(*x).to_f32(),
                    half::f16::from_bits(*y).to_f32()
                );
                break;
            }
        }
    }
    assert_eq!(bad, 0, "F2 down+add_shared 与旧链不逐位一致");
}
