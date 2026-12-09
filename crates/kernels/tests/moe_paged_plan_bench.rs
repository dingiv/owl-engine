//! `owl_moe_paged_plan_f32` 单核台：E=256/K=128/n=8，all-hit 与 1-miss 两档，
//! 直接扫 blockDim 64/128/256/512/1024。用来判“plan 19µs/层”是核内计算还是
//! 单 block 1024 线程的 barrier/发射固定成本。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!   -p owl-kernels --test moe_paged_plan_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/elems/moe_paged.cu");
const E: usize = 256;
const K: usize = 128;
const N: usize = 8;

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    let src = SRC.replace(
        "#include <cstdint>",
        "typedef unsigned int uint32_t; typedef int int32_t; typedef unsigned long long uintptr_t;",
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
        .expect("mod")
        .load_function("owl_moe_paged_plan_f32")
        .expect("fn")
}

#[test]
fn plan_block_scan() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[plan] device = {}", ctx.name().unwrap_or_default());
    let f = compile(&ctx);

    let mut res_slot_v = vec![u32::MAX; E];
    let mut res_expert_v = vec![0u32; K];
    for s in 0..K {
        res_slot_v[s] = s as u32;
        res_expert_v[s] = s as u32;
    }
    let mut d_res_slot = stream.memcpy_stod(&res_slot_v).unwrap();
    let mut d_res_expert = stream.memcpy_stod(&res_expert_v).unwrap();
    let mut d_lastuse = stream.alloc_zeros::<u32>(K).unwrap();
    let mut d_step = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_waves = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_step_slot = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_plan = stream.alloc_zeros::<u32>(2 * K).unwrap();
    let mut d_plan_count = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_hits = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_page = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_stat = stream.alloc_zeros::<u32>(16 + E).unwrap();

    let d_hit_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 7.])
        .unwrap();
    let d_miss_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 200.])
        .unwrap();

    let mut flush = stream.memcpy_stod(&vec![0u8; 64 << 20]).unwrap();
    let mut flush_l2 = || {
        stream
            .memcpy_htod(&vec![0u8; 64 << 20], &mut flush)
            .unwrap();
    };

    for (label, ids) in [("all-hit", &d_hit_ids), ("1-miss", &d_miss_ids)] {
        for block in [32usize, 64, 128, 256, 512, 1024] {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = || unsafe {
                stream
                    .launch_builder(&f)
                    .arg(ids)
                    .arg(&mut d_res_slot)
                    .arg(&mut d_res_expert)
                    .arg(&mut d_lastuse)
                    .arg(&mut d_step)
                    .arg(&mut d_waves)
                    .arg(&mut d_step_slot)
                    .arg(&mut d_plan)
                    .arg(&mut d_plan_count)
                    .arg(&mut d_hits)
                    .arg(&mut d_page)
                    .arg(&mut d_stat)
                    .arg(&(N as i32))
                    .arg(&(E as i32))
                    .arg(&(K as i32))
                    .arg(&0i32)
                    .launch(cfg)
                    .unwrap();
            };
            // warm
            for _ in 0..32 {
                launch();
            }
            stream.synchronize().unwrap();
            let mut ts = Vec::new();
            for _ in 0..11 {
                flush_l2();
                stream.synchronize().unwrap();
                let t = Instant::now();
                launch();
                stream.synchronize().unwrap();
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "[plan] {label:>7} block={block:<4} p50={:8.3} µs",
                ts[ts.len() / 2] * 1e3
            );
        }
    }
}
