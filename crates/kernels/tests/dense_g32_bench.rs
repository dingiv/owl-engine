//! **dense g32 GEMM 门 + 基准**（2026-12-08）：`owl_dense_gemm_w4a16_g32_f16`
//! 对 `owl_moe_expert_gemm_w4a16_v2_f16`（E=1）**逐位对拍**。
//!
//! 为什么这么对拍是决定性的：两个入口共用 `.cu` 里的同一份 `gud_body`
//! （编译期内联 ⇒ 同一套算术），**唯一**差异是 scale 的解码口径
//! （专家 bank = bf16 位型，dense g32 bank = f16 位型）与三个协议面
//! （`off`/`row_map`/`src_row` 换成直通）。所以把 scale 取**同一个数值**
//! 1.0（f16 = 0x3C00、bf16 = 0x3F80）⇒ 两核输出必须**逐位相同**；
//! 差一位就是 f16 解码或 dense 入口接错。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --test dense_g32_bench -- --nocapture`
//! （`OWL_TEST_DEVICE` 走 **CUDA 序号**，测试面须配 `CUDA_DEVICE_ORDER=PCI_BUS_ID`）

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const ENTRY_EXPERT: &str = "owl_moe_expert_gemm_w4a16_v2_f16";
const ENTRY_DENSE: &str = "owl_dense_gemm_w4a16_g32_f16";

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

/// 一次「同数据、两核」对拍 + 计时。返回 (max|Δ|, 不同元素数, dense µs)。
fn check_shape(ctx: &Arc<CudaContext>, rows: usize, cols: usize, n: usize) -> (f32, usize, f64) {
    let stream = ctx.default_stream();
    let f_exp = compile(ctx, SRC, ENTRY_EXPERT);
    let f_den = compile(ctx, SRC, ENTRY_DENSE);
    let groups = cols / 32;

    // 数据：随机 nibble（同一行 8 个 k 一字节，LSB = 偶 k）
    let w: Vec<u8> = (0..rows * cols / 2)
        .map(|i| (i as u8).wrapping_mul(37) ^ 0x5A)
        .collect();
    // scale = 1.0（两种编码**同值** ⇒ 解码口径差异会被逐位对拍抓住）
    let s_exp: Vec<u16> = vec![0x3F80u16; rows * groups]; // bf16 1.0
    let s_den: Vec<u16> = vec![0x3C00u16; rows * groups]; // f16 1.0
    // zp：混合值（0..15），检验 nibble 抽取
    let zp: Vec<u32> = (0..rows.div_ceil(8) * groups)
        .map(|i| (i as u32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let x: Vec<u16> = (0..n * cols)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0) - 0.5).to_bits())
        .collect();
    let off = vec![0f32, n as f32];

    let mut d_x = unsafe { stream.alloc::<u16>(n * cols) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(rows * cols / 2) }.unwrap();
    let mut d_se = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
    let mut d_sd = unsafe { stream.alloc::<u16>(rows * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(rows.div_ceil(8) * groups) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(2) }.unwrap();
    let mut d_rm = unsafe { stream.alloc::<u32>(n.max(1)) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(n.max(1)) }.unwrap();
    let mut d_ye = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_yd = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s_exp, &mut d_se).unwrap();
    stream.memcpy_htod(&s_den, &mut d_sd).unwrap();
    stream.memcpy_htod(&zp, &mut d_z).unwrap();
    stream.memcpy_htod(&off, &mut d_off).unwrap();
    stream.memcpy_htod(&vec![0u32; n.max(1)], &mut d_rm).unwrap();
    stream.memcpy_htod(&vec![0f32; n.max(1)], &mut d_sr).unwrap();

    let (xp, _) = d_x.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sep, _) = d_se.device_ptr(&stream);
    let (sdp, _) = d_sd.device_ptr(&stream);
    let (zp_, _) = d_z.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (yep, _) = d_ye.device_ptr(&stream);
    let (ydp, _) = d_yd.device_ptr(&stream);

    let (ni, ri, ci, gi) = (n as i32, rows as i32, cols as i32, groups as i32);
    let cfg = LaunchConfig {
        grid_dim: ((rows / 32) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&f_exp)
            .arg(&xp)
            .arg(&op)
            .arg(&wp)
            .arg(&sep)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&1i32)
            .arg(&rmp)
            .arg(&srp)
            .arg(&yep)
            .arg(&0i32)
            .arg(&0i32)
            .launch(cfg)
            .expect("expert launch");
        stream
            .launch_builder(&f_den)
            .arg(&xp)
            .arg(&wp)
            .arg(&sdp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ydp)
            .launch(cfg)
            .expect("dense launch");
    }
    stream.synchronize().unwrap();

    let mut ge = vec![0u16; n * rows];
    let mut gd = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_ye, &mut ge).unwrap();
    stream.memcpy_dtoh(&d_yd, &mut gd).unwrap();
    stream.synchronize().unwrap();
    let mut maxd = 0f32;
    let mut bad = 0usize;
    for (a, b) in ge.iter().zip(gd.iter()) {
        if a != b {
            bad += 1;
            let (fa, fb) = (
                half::f16::from_bits(*a).to_f32(),
                half::f16::from_bits(*b).to_f32(),
            );
            maxd = maxd.max((fa - fb).abs());
        }
    }

    // dense 入口计时（raw launch，设备同步）
    let mut launch_dense = || unsafe {
        stream
            .launch_builder(&f_den)
            .arg(&xp)
            .arg(&wp)
            .arg(&sdp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ydp)
            .launch(cfg)
            .expect("dense launch");
    };
    for _ in 0..5 {
        launch_dense();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            launch_dense();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    (maxd, bad, best * 1e6 / 200.0)
}

#[test]
fn dense_g32_matches_expert_entry_bitwise() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    eprintln!("[dense-g32] device = {}", ctx.name().unwrap_or_default());
    // (rows=out, cols=in, n=A 行)：① hc up 生产形状 ② 同族另一档 ③ T=1 与 T=8 边界
    let cases: &[(usize, usize, usize, &str)] = &[
        (8192, 256, 5, "hc up 生产(T=5)"),
        (8192, 256, 1, "hc up T=1"),
        (8192, 256, 8, "hc up T=8（A tile 满）"),
        (8192, 256, 64, "hc up prefill chunk 64"),
        (8192, 256, 256, "hc up prefill chunk 256"),
        (8192, 256, 1024, "hc up prefill chunk 1024"),
        (2048, 256, 5, "hc up 旧估"),
        (2048, 512, 5, "shared down 形状（非白名单，仅口径检验）"),
    ];
    for &(rows, cols, n, tag) in cases {
        let (maxd, bad, us) = check_shape(&ctx, rows, cols, n);
        eprintln!(
            "[dense-g32] {tag:28} rows={rows:4} cols={cols:4} n={n}: 不同 {bad}/{} 元素, max|Δ|={maxd:.3e}, dense {us:.2} µs",
            n * rows
        );
        assert_eq!(bad, 0, "{tag}: dense 入口与专家入口不逐位同（f16/bf16 scale 解码或接线错）");
    }
}
