//! **`owl_gdn_conv_fwd_f16` 块宽扫**（2026-12-08）。
//!
//! 动机（nsys，10 步窗口）：decode 档（d=2048、len=5、batch=1、tiles=1）该核
//! `grid=(8,1,1)` 只有 8 个 CTA（82 SM 用 10%），每发 **2.85 µs** × 180 发/步
//! = 0.51 ms/步 ⇒ 纯**发射地板**。核的线程映射是
//! `channel_idx = blockIdx.x·blockDim.x + threadIdx.x` ⇒ **与块宽无关**：
//! 把 block 从 256 降到 128/64 就能让 gridX ×2/×4。
//!
//! 本基准用 nvrtc 现场编同一份 `.cu`（不依赖 `family::cubins` 资产），
//! 扫块宽 + **逐位对拍**（同算术、不同 channel→线程映射 ⇒ 必须逐位一致）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --test gdn_conv_block_bench -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = include_str!("../cu/gdn/gdn_conv_fwd.cu");

#[test]
fn gdn_conv_fwd_block_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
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
    .expect("nvrtc");
    let f = ctx
        .load_module(ptx)
        .expect("mod")
        .load_function("owl_gdn_conv_fwd_f16")
        .expect("fn");

    // decode 档 + prefill 对照：d=2048/4096、len=5/512
    for (d, len) in [(2048usize, 5usize), (4096, 5), (2048, 512)] {
        let mut dx = unsafe { stream.alloc::<u16>(len * d) }.unwrap();
        let mut dw = unsafe { stream.alloc::<u16>(d * 4) }.unwrap();
        let mut dst = unsafe { stream.alloc::<f32>(d * 3) }.unwrap();
        let mut dout = unsafe { stream.alloc::<u16>(len * d) }.unwrap();
        let dslots = stream.clone_htod(&[0.0f32]).unwrap();
        let dcu = stream.clone_htod(&[0.0f32, len as f32]).unwrap();
        let xv: Vec<u16> = (0..len * d)
            .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0) - 0.5).to_bits())
            .collect();
        let wv: Vec<u16> = (0..d * 4)
            .map(|i| half::f16::from_f32(0.1 + (i % 7) as f32 * 0.05).to_bits())
            .collect();
        stream.memcpy_htod(&xv, &mut dx).unwrap();
        stream.memcpy_htod(&wv, &mut dw).unwrap();
        let (px, _) = dx.device_ptr(&stream);
        let (pw, _) = dw.device_ptr(&stream);
        let (pst, _) = dst.device_ptr(&stream);
        let (po, _) = dout.device_ptr(&stream);
        let (psl, _) = dslots.device_ptr(&stream);
        let (pcu, _) = dcu.device_ptr(&stream);
        let (b_i, d_i, s_i) = (1i32, d as i32, 1i32);
        let tiles = len.div_ceil(32).max(1) as u32;

        let mut ref_out: Option<Vec<u16>> = None;
        for blk in [256u32, 128, 64, 32] {
            let fire = || unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&px)
                    .arg(&pw)
                    .arg(&pst)
                    .arg(&pst)
                    .arg(&psl)
                    .arg(&pcu)
                    .arg(&b_i)
                    .arg(&d_i)
                    .arg(&s_i)
                    .arg(&po)
                    .launch(LaunchConfig {
                        grid_dim: ((d as u32).div_ceil(blk), tiles, 1),
                        block_dim: (blk, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .expect("launch");
            };
            for _ in 0..20 {
                fire();
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..200 {
                    fire();
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 200.0;
            let mut got = vec![0u16; len * d];
            stream.memcpy_dtoh(&dout, &mut got).unwrap();
            let same = match &ref_out {
                None => {
                    ref_out = Some(got.clone());
                    true
                }
                Some(r) => r == &got,
            };
            let gx = (d as u32).div_ceil(blk);
            eprintln!(
                "[conv-blk] d={d:4} len={len:3} tiles={tiles:2} block={blk:3} grid.x={gx:3} \
                 ⇒ {us:6.2} µs/发 | 与 block=256 逐位一致: {same}"
            );
            assert!(same, "块宽改动必须逐位一致");
        }
    }
}
