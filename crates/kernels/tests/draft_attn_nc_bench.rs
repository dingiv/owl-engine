//! **草稿塔注意力 `owl_naive_attn_nc_tiled_bf16` 基准**（2026-12-08）。
//!
//! 为什么要它：生产 nsys 上这一发 **120 µs、grid=(t,hkv)=(5,2)=10 CTA**、5 发/步
//! （≈0.60 ms/步）。本核按 (查询 token, kvh) 切 CTA，而 **t 个查询共享同一份
//! KV** ⇒ 前缀 KV 被读 t 遍。判据就在这张表里：
//!   - 若 `t=1` 与 `t=5` 耗时**相同** ⇒ 时间由 KV 前缀读量决定 ⇒ **把 t 折进 CTA
//!     （+ page 段 split/merge）是纯赚**（同样时间算 5 个 token，读量 ÷5）；
//!   - 若耗时 ∝ t ⇒ 是查询侧算力受限，折叠只会更慢。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --test draft_attn_nc_bench -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = include_str!("../cu/attn/naive_attn_nc.cu");
const ENTRY: &str = "owl_naive_attn_nc_tiled_bf16";

#[test]
fn draft_attn_nc_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    // nvrtc:本文件带 `#ifdef __CUDACC_RTC__` 的自给 typedef
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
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
        .load_function(ENTRY)
        .expect("fn");
    let ptx2 = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc split");
    let m2 = ctx.load_module(ptx2).expect("mod2");
    let f_sp = m2
        .load_function("owl_naive_attn_nc_split_bf16")
        .expect("split");
    let f_mg = m2
        .load_function("owl_naive_attn_nc_split_merge_bf16")
        .expect("merge");

    // DFlash2 草稿几何（生产档）：hd=128、hkv=2、group=8（hq=16）、page=8
    const HD: usize = 128;
    const HKV: usize = 2;
    const HQ: usize = 16;
    const PAGE: usize = 8;
    let group = HQ / HKV;
    const MAXCTX: usize = 4096;
    let pages = MAXCTX / PAGE;

    let mut dq = unsafe { stream.alloc::<u16>(8 * HQ * HD) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(8 * HKV * HD) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(8 * HKV * HD) }.unwrap();
    let mut dkc = unsafe { stream.alloc::<u16>(pages * HKV * HD) }.unwrap();
    let mut dvc = unsafe { stream.alloc::<u16>(pages * HKV * HD) }.unwrap();
    let mut dkl = unsafe { stream.alloc::<f32>(1) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(8 * HQ * HD) }.unwrap();
    let q: Vec<u16> = (0..8 * HQ * HD)
        .map(|i| half::bf16::from_f32(((i % 37) as f32 / 37.0) - 0.5).to_bits())
        .collect();
    let kv: Vec<u16> = (0..pages * HKV * HD)
        .map(|i| half::bf16::from_f32(((i % 41) as f32 / 41.0) - 0.5).to_bits())
        .collect();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&q[..8 * HKV * HD], &mut dks).unwrap();
    stream.memcpy_htod(&q[..8 * HKV * HD], &mut dvs).unwrap();
    stream.memcpy_htod(&kv, &mut dkc).unwrap();
    stream.memcpy_htod(&kv, &mut dvc).unwrap();
    let (qp, _) = dq.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (kcp, _) = dkc.device_ptr(&stream);
    let (vcp, _) = dvc.device_ptr(&stream);
    let (klp, _) = dkl.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);

    let nwarp = 4 * (HD / 32); // block = 4·hd
    let smem = 2 * PAGE * HD * 2 + nwarp * (HD + 2) * 4;
    eprintln!(
        "[draft-nc] block={} smem={} B；几何 hd={HD} hkv={HKV} group={group} page={PAGE}",
        nwarp * 32,
        smem
    );
    for ctx_len in [512usize, 2048] {
        // kv_len = prefix + t_rows（自块 t 行恒可见）
        for t in [1usize, 5] {
            let kv_len = (ctx_len + t) as f32;
            stream.memcpy_htod(&[kv_len], &mut dkl).unwrap();
            let (hq, hkv, hd, page, xx, ring) =
                (HQ as i32, HKV as i32, HD as i32, PAGE as i32, 1i32, 0i32);
            let mut l = || unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&qp)
                    .arg(&ksp)
                    .arg(&vsp)
                    .arg(&kcp)
                    .arg(&vcp)
                    .arg(&klp)
                    .arg(&hq)
                    .arg(&hkv)
                    .arg(&hd)
                    .arg(&page)
                    .arg(&xx)
                    .arg(&ring)
                    .arg(&op)
                    .launch(LaunchConfig {
                        grid_dim: (t as u32, HKV as u32, 1),
                        block_dim: ((nwarp * 32) as u32, 1, 1),
                        shared_mem_bytes: smem as u32,
                    })
                    .expect("launch");
            };
            for _ in 0..5 {
                l();
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..50 {
                    l();
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 50.0;
            // ── 分段版（partial + merge）同形状对比 + 容差对拍 ──
            let mut dpart_ =
                unsafe { stream.alloc::<f32>(8 * 48 * HKV * group * (HD + 2)) }.unwrap();
            let mut dsp = unsafe { stream.alloc::<u16>(8 * HQ * HD) }.unwrap();
            let (pp_, _) = dpart_.device_ptr(&stream);
            let (spp, _) = dsp.device_ptr(&stream);
            for nsplit in [16i32, 32, 40] {
                // t 折叠后寄存器吃紧 ⇒ split 路径 block 定 256（nwarp2 = 8）
                let nwarp2 = 8usize;
                let smem2 = 2 * PAGE * HD * 2 + nwarp2 * (HD + 2) * 4;
                let (tr, ns) = (t as i32, nsplit);
                let mut l2 = || unsafe {
                    stream
                        .launch_builder(&f_sp)
                        .arg(&qp)
                        .arg(&ksp)
                        .arg(&vsp)
                        .arg(&kcp)
                        .arg(&vcp)
                        .arg(&klp)
                        .arg(&hq)
                        .arg(&hkv)
                        .arg(&hd)
                        .arg(&page)
                        .arg(&xx)
                        .arg(&ring)
                        .arg(&tr)
                        .arg(&ns)
                        .arg(&pp_)
                        .launch(LaunchConfig {
                            grid_dim: (ns as u32, HKV as u32, 1),
                            block_dim: ((nwarp2 * 32) as u32, 1, 1),
                            shared_mem_bytes: smem2 as u32,
                        })
                        .expect("partial");
                    stream
                        .launch_builder(&f_mg)
                        .arg(&pp_)
                        .arg(&tr)
                        .arg(&hq)
                        .arg(&hkv)
                        .arg(&hd)
                        .arg(&ns)
                        .arg(&spp)
                        .launch(LaunchConfig {
                            grid_dim: (t as u32, HQ as u32, 1),
                            block_dim: (HD as u32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .expect("merge");
                };
                for _ in 0..5 {
                    l2();
                }
                stream.synchronize().unwrap();
                let mut best2 = f64::MAX;
                for _ in 0..5 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..50 {
                        l2();
                    }
                    stream.synchronize().unwrap();
                    best2 = best2.min(t0.elapsed().as_secs_f64());
                }
                let us2 = best2 * 1e6 / 50.0;
                // 容差对拍（归并序变了 ⇒ 不是逐位；bf16 量级 5e-3）
                l();
                stream.synchronize().unwrap();
                let mut a = vec![0u16; 8 * HQ * HD];
                let mut b = vec![0u16; 8 * HQ * HD];
                stream.memcpy_dtoh(&dout, &mut a).unwrap();
                stream.memcpy_dtoh(&dsp, &mut b).unwrap();
                let mut worst = 0f32;
                for (x, y) in a.iter().zip(b.iter()) {
                    worst = worst.max(
                        (half::bf16::from_bits(*x).to_f32() - half::bf16::from_bits(*y).to_f32())
                            .abs(),
                    );
                }
                eprintln!(
                    "[draft-nc]   ctx={ctx_len:4} t={t} nsplit={ns:2} ⇒ partial+merge {us2:7.1} µs \
                     | 旧核 {us:7.1} µs | {:.1}× | max|Δ|={worst:.2e}",
                    us / us2
                );
                assert!(worst <= 5e-3, "split 与旧核偏差 {worst}");
            }
            // 前缀 KV 唯一字节（每 token 都要读一遍的底账）
            let kv_bytes = (ctx_len * HD * 2 * 2 * HKV) as f64; // K+V × hkv
            eprintln!(
                "[draft-nc] ctx={ctx_len:4} t={t} grid=({t},{HKV}) ⇒ {us:7.1} µs/发 | \
                 唯一 KV {:.0} KB ⇒ t=1 口径 {:5.1} GB/s、实读放大 ×{t} ⇒ 有效 {:5.1} GB/s",
                kv_bytes / 1e3,
                kv_bytes / (us * 1e-6) / 1e9,
                kv_bytes * t as f64 / (us * 1e-6) / 1e9
            );
        }
    }
}
