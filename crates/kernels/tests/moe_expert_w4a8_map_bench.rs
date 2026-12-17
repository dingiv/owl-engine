//! **MoE W4A8 map GEMM BM 扫描**（2026-12-20）：ring/prefill 的 bounds+slot_map 版
//! 在每专家 ~106 行时 BM=32 要读 4 遍权重；模板化 BM=64/128 减半/单遍。
//! 判据：逐位对拍（同算术次序）+ p50 时间。
//!
//! 跑法：`OWL_TEST_DEVICE=41:00.0 cargo test --release -p owl-kernels \
//!        --features device --test moe_expert_w4a8_map_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_RAW: &str = include_str!("../cu/elems/moe_expert_w4a8_v2.cu");

fn nvrtc_ready(src: &str) -> String {
    src.replace(
        "#include <cstdint>",
        "typedef signed char int8_t; typedef unsigned char uint8_t; \
         typedef unsigned int uint32_t; typedef unsigned long long uint64_t; \
         typedef unsigned short uint16_t;",
    )
}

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
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn run_case(
    ctx: &Arc<CudaContext>,
    fns: &[(&str, &CudaFunction)],
    rows: usize,
    cols: usize,
    e: usize,
    n: usize,
    slot_rows: &[usize],
) {
    let stream = ctx.default_stream();
    let groups = cols / 32;
    let slots = slot_rows.len();
    let mut bounds = Vec::with_capacity(2 * slots);
    let mut slot_map = Vec::with_capacity(slots);
    let mut off = 0usize;
    for (i, &r) in slot_rows.iter().enumerate() {
        bounds.push(off as f32);
        off += r;
        bounds.push(off as f32);
        slot_map.push((i % e) as u32);
    }
    assert_eq!(off, n);
    let a: Vec<i8> = (0..n * cols)
        .map(|i| ((i * 13 + 7) % 7) as i32 as i8 - 3)
        .collect();
    let a_s: Vec<f32> = (0..n).map(|i| 0.02 + (i % 37) as f32 * 0.001).collect();
    let w: Vec<u8> = (0..rows * cols / 2 * e)
        .map(|i| ((i * 7 + 3) % 256) as u8)
        .collect();
    let s: Vec<u16> = (0..rows * groups * e)
        .map(|i| half::bf16::from_f32(0.001 + (i % 11) as f32 * 0.0002).to_bits())
        .collect();
    let zp: Vec<u32> = (0..rows.div_ceil(8) * groups * e)
        .map(|i| (i as u32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let dummy_u: Vec<u32> = vec![0; n];
    let dummy_f: Vec<f32> = vec![0.0; n];

    let dev = |v: &[u8]| -> cudarc::driver::CudaSlice<u8> {
        let mut d = unsafe { stream.alloc::<u8>(v.len().max(1)) }.unwrap();
        if !v.is_empty() {
            stream.memcpy_htod(v, &mut d).unwrap();
        }
        d
    };
    let bytes_i8 = |v: &[i8]| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) }.to_vec()
    };
    let bytes_u16 = |v: &[u16]| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }.to_vec()
    };
    let bytes_u32 = |v: &[u32]| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec()
    };
    let bytes_f32 = |v: &[f32]| -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec()
    };

    let d_a = dev(&bytes_i8(&a));
    let d_as = dev(&bytes_f32(&a_s));
    let d_b = dev(&bytes_f32(&bounds));
    let d_w = dev(&w);
    let d_s = dev(&bytes_u16(&s));
    let d_zp = dev(&bytes_u32(&zp));
    let d_sl = dev(&bytes_u32(&slot_map));
    let d_rm = dev(&bytes_u32(&dummy_u));
    let d_sr = dev(&bytes_f32(&dummy_f));
    let mut d_y: Vec<cudarc::driver::CudaSlice<u8>> = (0..fns.len())
        .map(|_| dev(&bytes_u16(&vec![0x7E00u16; n * rows])))
        .collect();

    let (ap, _) = d_a.device_ptr(&stream);
    let (asp, _) = d_as.device_ptr(&stream);
    let (bp, _) = d_b.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zpp, _) = d_zp.device_ptr(&stream);
    let (slp, _) = d_sl.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (ni, ri, ci, gi, ei) = (n as i32, rows as i32, cols as i32, groups as i32, e as i32);
    let zero = 0i32;

    for (k, (name, f)) in fns.iter().enumerate() {
        let (yp, _) = d_y[k].device_ptr(&stream);
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(32) as u32, slots as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch = |y: u64| unsafe {
            stream
                .launch_builder(f)
                .arg(&ap)
                .arg(&asp)
                .arg(&bp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&slp)
                .arg(&ni)
                .arg(&ri)
                .arg(&ci)
                .arg(&gi)
                .arg(&ei)
                .arg(&rmp)
                .arg(&srp)
                .arg(&y)
                .arg(&zero)
                .arg(&zero)
                .launch(cfg)
                .expect(name);
        };
        let yy = yp;
        for _ in 0..3 {
            launch(yy);
        }
        stream.synchronize().unwrap();
        let mut times = Vec::new();
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                launch(yy);
            }
            stream.synchronize().unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1e6 / 20.0);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = times[2];
        let wbytes = (rows * cols / 2 * slots) as f64;
        eprintln!(
            "[map-bench] rows={rows} cols={cols} slots={slots} n={n} avg_rows={:.1} {name}: p50 {p50:8.1} µs ({:5.0} GB/s) min {:.1}",
            n as f64 / slots as f64,
            wbytes / (p50 * 1e-6) / 1e9,
            times[0]
        );
    }
    // 逐位对拍：以第一个为基线
    let mut host_y: Vec<Vec<u8>> = Vec::new();
    for d in &mut d_y {
        let mut v = vec![0u8; n * rows * 2];
        stream.memcpy_dtoh(d, &mut v).unwrap();
        host_y.push(v);
    }
    for k in 1..host_y.len() {
        let diff = host_y[0]
            .iter()
            .zip(host_y[k].iter())
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "[map-bench] {} vs {}: diff_bytes={diff}",
            fns[0].0, fns[k].0
        );
        assert_eq!(diff, 0, "map BM 变体必须逐位一致");
    }
}

#[test]
fn moe_expert_w4a8_map_bm_sweep() {
    let Some(_bdf) = owl_shared::env_reader::parse::<String>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    // BDF → index 由 cudarc 需要索引；本机 41:00.0 = index 1
    let ctx = CudaContext::new(1).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    eprintln!("[map-bench] device = {}", ctx.name().unwrap_or_default());
    let src = nvrtc_ready(SRC_RAW);
    let f32k = compile(&ctx, &src, "owl_moe_expert_gemm_w4a8_map_f16");
    let fnew = compile(&ctx, &src, "owl_moe_expert_gemm_w4a8_map_kout_f16");
    let fns = [("bm32", &f32k), ("kout", &fnew)];

    const E: usize = 256;
    // 76 GPU 专家（K=64 + G=12），8192 entries ≈ 107.8 行/专家（生产 ring prefill）
    let mk_rows = |slots: usize, n: usize| -> Vec<usize> {
        let base = n / slots;
        let rem = n % slots;
        (0..slots)
            .map(|i| base + if i < rem { 1 } else { 0 })
            .collect()
    };
    let rows_76 = mk_rows(76, 8192);
    run_case(&ctx, &fns, 512, 2048, E, 8192, &rows_76);
    run_case(&ctx, &fns, 2048, 512, E, 8192, &rows_76);
    // 小 batch：每专家 ≤32 行（单遍），验证 BM64 不退化
    let rows_256 = mk_rows(256, 8192);
    run_case(&ctx, &fns, 512, 2048, E, 8192, &rows_256);
    // 生产形状混合档 A：40×140 + 20×90 + 10×60 + 6×~51（和 8192）
    let mut mixed = Vec::new();
    mixed.extend(std::iter::repeat_n(140usize, 40));
    mixed.extend(std::iter::repeat_n(90, 20));
    mixed.extend(std::iter::repeat_n(60, 10));
    let s0: usize = mixed.iter().sum();
    let rem = 8192 - s0;
    for i in 0..6 {
        mixed.push(rem / 6 + if i < rem % 6 { 1 } else { 0 });
    }
    run_case(&ctx, &fns, 512, 2048, E, 8192, &mixed);
    run_case(&ctx, &fns, 2048, 512, E, 8192, &mixed);
    // 生产形状混合档 B：20×300 + 30×50 + 26×~40
    let mut mixed2 = Vec::new();
    mixed2.extend(std::iter::repeat_n(300usize, 20));
    mixed2.extend(std::iter::repeat_n(50, 30));
    let s1: usize = mixed2.iter().sum();
    let rem2 = 8192 - s1;
    for i in 0..26 {
        mixed2.push(rem2 / 26 + if i < rem2 % 26 { 1 } else { 0 });
    }
    run_case(&ctx, &fns, 512, 2048, E, 8192, &mixed2);
    // 小 chunk：n=4096 / 2048（76 槽，均摊 54 / 27 行）
    let r4 = mk_rows(76, 4096);
    run_case(&ctx, &fns, 512, 2048, E, 4096, &r4);
    let r2 = mk_rows(76, 2048);
    run_case(&ctx, &fns, 512, 2048, E, 2048, &r2);
}
