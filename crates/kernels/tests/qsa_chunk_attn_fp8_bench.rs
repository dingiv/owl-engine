//! **QSA FP8 稀疏注意力：cell-chunk 核 vs 现有 warp 核**（2026-12-08）。
//!
//! 纯算子基准，不启引擎。被测：
//!   `owl_qsa_attn_chunk_fp8` + `owl_qsa_attn_merge_int8`
//! 对照：
//!   `owl_qsa_sparse_attention_paged_warp_fp8`
//!
//! 跑法：
//!   `OWL_TEST_DEVICE=3 cargo test -p owl-kernels --test qsa_chunk_attn_fp8_bench -- --nocapture`

//!
//! 4080 测量纪律：
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID   # 否则 OWL_TEST_DEVICE=3 可能是 3080
//!   OWL_TEST_DEVICE=3
//!   QSA_CUBIN=/tmp/qsa_sparse_attention_sm89.cubin
//! cubin 由 `nvcc -cubin -O3 -arch=sm_89 .../qsa_sparse_attention.cu` 生成；
//! NVRTC compute_86 会模拟 FP8 cvt，FP8 数字会虚高约 2×。

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    if let Ok(path) = std::env::var("QSA_CUBIN") {
        return ctx
            .load_module(cudarc::nvrtc::Ptx::from_file(path))
            .expect("cubin module")
            .load_function(entry)
            .expect("cubin fn");
    }
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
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
        .expect("fn")
}

#[test]
fn qsa_chunk_attn_fp8_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_chunk = compile(&ctx, "owl_qsa_attn_chunk_fp8");
    let f_merge = compile(&ctx, "owl_qsa_attn_merge_int8");
    let f_ref = compile(&ctx, "owl_qsa_sparse_attention_paged_warp_fp8");

    // Qwen4 decode 几何
    const T: usize = 8;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const D: usize = 256;
    const PAGE: usize = 32;
    const W: usize = 2048;
    const NB: usize = 8192;
    let g = HQ / HKV;
    let n_chunks = W.div_ceil(64);
    let smem = ((g * D + g * 64) * 4 + 64 * 8) as u32;

    let mut dq = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dgate = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dk = unsafe { stream.alloc::<u32>((NB * PAGE * HKV * D + 3) / 4) }.unwrap();
    let mut dv = unsafe { stream.alloc::<u32>((NB * PAGE * HKV * D + 3) / 4) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(NB) }.unwrap();
    let mut dreq = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dpart = unsafe { stream.alloc::<f32>(T * n_chunks * HKV * g * (D + 2)) }.unwrap();
    let mut dout = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dref = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();

    let qv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
        .collect();
    let gv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 53 % 89) as f32 / 89.0 - 0.5) * 2.0).to_bits())
        .collect();
    let nbytes = NB * PAGE * HKV * D;
    let mut kbytes = vec![0u8; nbytes];
    let mut vbytes = vec![0u8; nbytes];
    for i in 0..nbytes {
        // 0x00..0x7e = finite positive E4M3；避开 0x7f(NaN)
        kbytes[i] = 0x30 + ((i * 13) % 16) as u8; // E4M3 0.5..1.875
        vbytes[i] = 0x30 + ((i * 17) % 16) as u8;
    }
    let mut kwords = vec![0u32; (nbytes + 3) / 4];
    let mut vwords = vec![0u32; (nbytes + 3) / 4];
    for (w, c) in kwords.iter_mut().zip(kbytes.chunks(4)) {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        *w = u32::from_le_bytes(b);
    }
    for (w, c) in vwords.iter_mut().zip(vbytes.chunks(4)) {
        let mut b = [0u8; 4];
        b[..c.len()].copy_from_slice(c);
        *w = u32::from_le_bytes(b);
    }
    let btv: Vec<f32> = (0..NB).map(|i| i as f32).collect();
    stream.memcpy_htod(&qv, &mut dq).unwrap();
    stream.memcpy_htod(&gv, &mut dgate).unwrap();
    stream.memcpy_htod(&kwords, &mut dk).unwrap();
    stream.memcpy_htod(&vwords, &mut dv).unwrap();
    stream.memcpy_htod(&btv, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; T], &mut dreq).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dgate.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = dreq.device_ptr(&stream);
    let (selp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (partp, _) = dpart.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (orp, _) = dref.device_ptr(&stream);

    let (ti, hqi, hkvi, di, wi) = (T as i32, HQ as i32, HKV as i32, D as i32, W as i32);
    let (pi, mpi, nci) = (PAGE as i32, NB as i32, n_chunks as i32);

    let only = std::env::var("QSA_BENCH_ONLY").is_ok();
    let vis_list: &[usize] = if only { &[2048] } else { &[25, 128, 512, 2048] };
    for &nvis in vis_list {
        let mut sel = vec![-1i32; T * W];
        for ti in 0..T {
            for j in 0..nvis.min(W) {
                sel[ti * W + j] = j as i32;
            }
        }
        let val = vec![nvis.min(W) as i32; T];
        stream.memcpy_htod(&sel, &mut dsel).unwrap();
        stream.memcpy_htod(&val, &mut dval).unwrap();

        let run_new = || unsafe {
            stream
                .launch_builder(&f_chunk)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&nci)
                .arg(&partp)
                .launch(LaunchConfig {
                    grid_dim: (n_chunks as u32, HKV as u32, T as u32),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("launch chunk");
            stream
                .launch_builder(&f_merge)
                .arg(&partp)
                .arg(&gp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&nci)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch merge");
        };
        let run_chunk = || unsafe {
            stream
                .launch_builder(&f_chunk)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&nci)
                .arg(&partp)
                .launch(LaunchConfig {
                    grid_dim: (n_chunks as u32, HKV as u32, T as u32),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("launch chunk-only");
        };
        let run_merge = || unsafe {
            stream
                .launch_builder(&f_merge)
                .arg(&partp)
                .arg(&gp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&nci)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch merge-only");
        };
        let run_ref = || unsafe {
            stream
                .launch_builder(&f_ref)
                .arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&selp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&orp)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, (HQ as u32).div_ceil(8), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch ref");
        };

        run_new();
        run_ref();
        stream.synchronize().unwrap();
        let mut got = vec![0u16; T * HQ * D];
        let mut want = vec![0u16; T * HQ * D];
        stream.memcpy_dtoh(&dout, &mut got).unwrap();
        stream.memcpy_dtoh(&dref, &mut want).unwrap();
        let mut md = 0.0f32;
        for (a, b) in got.iter().zip(&want) {
            let fa = half::f16::from_bits(*a).to_f32();
            let fb = half::f16::from_bits(*b).to_f32();
            md = md.max((fa - fb).abs());
        }
        for ti in 0..T {
            let mut mt = 0.0f32;
            for i in ti * HQ * D..(ti + 1) * HQ * D {
                let fa = half::f16::from_bits(got[i]).to_f32();
                let fb = half::f16::from_bits(want[i]).to_f32();
                mt = mt.max((fa - fb).abs());
            }
            eprintln!("[qsa-chunk-fp8] vis={nvis} token={ti} max|Δ|={mt:.3e}");
        }

        // 批量发射、一次 sync：去掉每次 launch+sync 的主机往返，测 GPU 稳态。
        let batch = |run: &dyn Fn()| {
            for _ in 0..10 {
                run();
            }
            stream.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..100 {
                run();
            }
            stream.synchronize().unwrap();
            t0.elapsed().as_secs_f64() * 1e6 / 100.0
        };
        if only {
            run_new();
            stream.synchronize().unwrap();
            run_ref();
            stream.synchronize().unwrap();
            eprintln!("[qsa-chunk-fp8] ncu-only vis={nvis} max|Δ|={md:.2e}");
            return;
        }
        let us_chunk = batch(&run_chunk);
        let us_merge = batch(&run_merge);
        let us_new = batch(&run_new);
        let us_ref = batch(&run_ref);
        eprintln!(
            "[qsa-chunk-fp8] vis={nvis:5} → chunk {us_chunk:7.1} + merge {us_merge:6.1} = {us_new:7.1} µs | \
             warp {us_ref:7.1} µs | {:.2}x | max|Δ|={md:.2e}",
            us_ref / us_new
        );
        assert!(md <= 5.0e-3, "f16 chunk 与 warp 超差: {md}");
    }
}
