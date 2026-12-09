//! **MoE expert W4A8 v1 vs v2 逐位对拍 + 单元基准**（2026-12-09）
//!
//! v1 = `owl_moe_expert_gemm_w4a8_f16`（BN=128 / BK=64，权重每行 32 B），
//! v2 = `owl_moe_expert_gemm_w4a8_v2_f16`（BN=32 / BK=256，每行 128 B 整
//! cache line + 寄存器预取 + BM=32）。
//!
//! 判据：**逐位相同**（算术不变：组内 int32 精确 + 按 k32 组升序的 f32 收尾）。
//! 形状 = 生产 prefill：E=256、T=1024 tokens × top-8 ⇒ 每专家 ~32 行。
//!
//! 跑法：`OWL_TEST_DEVICE=41:00.0 cargo test --release -p owl-kernels \
//!        --features device --test moe_expert_w4a8_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_V1_RAW: &str = include_str!("../cu/elems/moe_expert_w4a8.cu");
const SRC_V2_RAW: &str = include_str!("../cu/elems/moe_expert_w4a8_v2.cu");

/// NVRTC 的 include 面没有 `<cstdint>`（生产走 nvcc，原文可用）⇒ 台子上剥掉、
/// 补等价 typedef。**只改宏/头，不动核体**。
fn nvrtc_ready(src: &str) -> String {
    src.replace(
        "#include <cstdint>",
        "typedef signed char int8_t; typedef unsigned char uint8_t; \
         typedef unsigned int uint32_t; typedef unsigned long long uint64_t; \
         typedef unsigned short uint16_t;",
    )
}
const E_V1: &str = "owl_moe_expert_gemm_w4a8_f16";
/// A16 v2 骨架（与 A8 v2 同几何；用于「A 侧用 f16 而不是 int8」的对照）
const SRC_A16: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const E_A16: &str = "owl_moe_expert_gemm_w4a16_v2_f16";
const E_V2: &str = "owl_moe_expert_gemm_w4a8_v2_f16";
const G: usize = 32;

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

/// 一个生产形状：跑两核、逐位对拍、各自计时。
fn run_shape(
    ctx: &Arc<CudaContext>,
    f1: &CudaFunction,
    f2: &CudaFunction,
    rows: usize,
    cols: usize,
    e: usize,
    n: usize,
    per_expert: usize,
) {
    let stream = ctx.default_stream();
    let groups = cols / G;
    // 每个专家 per_expert 行（行 = (token, slot) 对）
    let off: Vec<f32> = (0..=e).map(|i| (i * per_expert) as f32).collect();
    // 幅值取"小整数档"（同 `marlin_bw_bench` 的 A8 口径）：|a| ≤ 3、scale ~1e-2、
    // bf16 scale ~1e-3 ⇒ 结果 O(1)，不会把 f16 打爆成 inf（那样比较无意义）。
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
    let rm: Vec<u32> = (0..n as u32).collect();
    let src_row: Vec<f32> = (0..n).map(|i| i as f32).collect();

    let mut d_a = unsafe { stream.alloc::<i8>(a.len()) }.unwrap();
    let mut d_as = unsafe { stream.alloc::<f32>(a_s.len()) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(off.len()) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_zp = unsafe { stream.alloc::<u32>(zp.len()) }.unwrap();
    let mut d_rm = unsafe { stream.alloc::<u32>(n) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let mut d_y1 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_y2 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&a_s, &mut d_as).unwrap();
    stream.memcpy_htod(&off, &mut d_off).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_zp).unwrap();
    // 输出先填哨兵（0x7E00 = f16 大数）：区分「v2 没写」与「v2 算出 0」
    stream
        .memcpy_htod(&vec![0x7E00u16; n * rows], &mut d_y1)
        .unwrap();
    stream
        .memcpy_htod(&vec![0x7E00u16; n * rows], &mut d_y2)
        .unwrap();
    stream.memcpy_htod(&rm, &mut d_rm).unwrap();
    stream.memcpy_htod(&src_row, &mut d_sr).unwrap();

    let (ap, _) = d_a.device_ptr(&stream);
    let (asp, _) = d_as.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp_, _) = d_zp.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (y1p, _) = d_y1.device_ptr(&stream);
    let (y2p, _) = d_y2.device_ptr(&stream);

    let (ni, ri, ci, gi, ei) = (n as i32, rows as i32, cols as i32, groups as i32, e as i32);
    let zero = 0i32;
    let one = 1i32;
    let cfg1 = LaunchConfig {
        grid_dim: (rows.div_ceil(128) as u32, e as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg2 = LaunchConfig {
        grid_dim: (rows.div_ceil(32) as u32, e as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch1 = |y: u64, sc: i32, gs: i32| unsafe {
        stream
            .launch_builder(f1)
            .arg(&ap)
            .arg(&asp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&rmp)
            .arg(&srp)
            .arg(&y)
            .arg(&sc)
            .arg(&gs)
            .launch(cfg1)
            .expect("v1 launch");
    };
    let mut launch2 = |y: u64, sc: i32, gs: i32| unsafe {
        stream
            .launch_builder(f2)
            .arg(&ap)
            .arg(&asp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&rmp)
            .arg(&srp)
            .arg(&y)
            .arg(&sc)
            .arg(&gs)
            .launch(cfg2)
            .expect("v2 launch");
    };
    launch1(y1p as u64, zero, zero);
    launch2(y2p as u64, zero, zero);
    stream.synchronize().unwrap();
    let mut g1 = vec![0u16; n * rows];
    let mut g2 = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_y1, &mut g1).unwrap();
    stream.memcpy_dtoh(&d_y2, &mut g2).unwrap();
    stream.synchronize().unwrap();
    let bad = g1.iter().zip(&g2).filter(|(a, b)| a != b).count();

    let time = |f: &CudaFunction, cfg: LaunchConfig, y: u64| -> f64 {
        let mut lg = |yy: u64| unsafe {
            stream
                .launch_builder(f)
                .arg(&ap)
                .arg(&asp)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&ni)
                .arg(&ri)
                .arg(&ci)
                .arg(&gi)
                .arg(&ei)
                .arg(&rmp)
                .arg(&srp)
                .arg(&yy)
                .arg(&zero)
                .arg(&zero)
                .launch(cfg)
                .expect("timing launch");
        };
        for _ in 0..5 {
            lg(y);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                lg(y);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 50.0
    };
    // v2 自比（确定性/竞态检查）：再跑一遍到 y1 并比对
    stream
        .memcpy_htod(&vec![0x7E00u16; n * rows], &mut d_y1)
        .unwrap();
    launch2(y1p as u64, zero, zero);
    stream.synchronize().unwrap();
    let mut g3 = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_y1, &mut g3).unwrap();
    stream.synchronize().unwrap();
    let selfbad = g3.iter().zip(&g2).filter(|(a, b)| a != b).count();
    eprintln!("[w4a8-v2] v2 自比不同 = {selfbad}");
    let t1 = time(f1, cfg1, y1p as u64);
    let t2 = time(f2, cfg2, y2p as u64);
    let bytes = rows * cols / 2 * e; // 每个专家一份 bank（e 个都在场）
    eprintln!(
        "[w4a8-v2] rows={rows:4} cols={cols:4} E={e:3} 每专家 {per_expert:3} 行: \
         v1 {t1:8.1} µs ({:5.0} GB/s) | v2 {t2:8.1} µs ({:5.0} GB/s) | 倍率 {:.2}× | 不同 {bad}/{}",
        bytes as f64 / (t1 * 1e-6) / 1e9,
        bytes as f64 / (t2 * 1e-6) / 1e9,
        t1 / t2,
        n * rows
    );
    if bad != 0 {
        // 定位：按 (行%32, 列%32) 统计分布 + 打前几个样本
        let mut hist = vec![0usize; 32 * 32];
        let mut samples = 0;
        for r in 0..n {
            for c in 0..rows {
                let i = r * rows + c;
                if g1[i] != g2[i] {
                    hist[(r % 32) * 32 + (c % 32)] += 1;
                    if samples < 5 {
                        eprintln!(
                            "  diff @ row={r} col={c}: v1={} v2={} (row%32={} col%32={} col/8={})",
                            half::f16::from_bits(g1[i]).to_f32(),
                            half::f16::from_bits(g2[i]).to_f32(),
                            r % 32,
                            c % 32,
                            c / 8
                        );
                        samples += 1;
                    }
                }
            }
        }
        let hot: Vec<(usize, usize)> = hist
            .iter()
            .enumerate()
            .filter(|(_, v)| **v > 0)
            .map(|(i, v)| (i, *v))
            .collect();
        eprintln!(
            "[w4a8-v2] 差异格数 = {}（前 10: {:?}）",
            hot.len(),
            &hot[..hot.len().min(10)]
        );
        let mut rows_bad: Vec<usize> = (0..n)
            .filter(|&r| (0..rows).any(|c| g1[r * rows + c] != g2[r * rows + c]))
            .collect();
        let lo = rows_bad.first().copied().unwrap_or(0);
        let hi = rows_bad.last().copied().unwrap_or(0);
        rows_bad.truncate(8);
        // 第 0 行的列掩码（'X' = 未写，即仍是哨兵 0x7E00）
        let mask: String = (0..rows.min(64))
            .map(|c| if g2[c] == 0x7E00 { 'X' } else { '.' })
            .collect();
        let mask1: String = (0..rows.min(64))
            .map(|c| if g1[c] == 0x7E00 { 'X' } else { '.' })
            .collect();
        eprintln!("[w4a8-v2] row0 掩码 v1={mask1} v2={mask}");
        eprintln!("[w4a8-v2] 坏 token 行数 = {rows_bad:?}… 范围 [{lo}, {hi}]（n={n}）");
    }
    assert_eq!(bad, 0, "v2 与 v1 不逐位同（算术次序/布局错）");
}

/// 微型定位用例：rows=32 / cols=256 / E=1 / n=32，打印「未写」掩码。
#[test]
fn moe_expert_w4a8_v2_debug_mask() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let f1 = compile(&ctx, &nvrtc_ready(SRC_V1_RAW), E_V1);
    let f2 = compile(&ctx, &nvrtc_ready(SRC_V2_RAW), E_V2);
    run_shape(&ctx, &f1, &f2, 32, 256, 1, 32, 32); // 1 个 k-tile
    run_shape(&ctx, &f1, &f2, 32, 512, 1, 32, 32); // 2 个 k-tile
    run_shape(&ctx, &f1, &f2, 32, 2048, 1, 32, 32); // 8 个 k-tile、单 CTA
    run_shape(&ctx, &f1, &f2, 512, 2048, 1, 32, 32); // 8 k-tile × 16 列块
    run_shape(&ctx, &f1, &f2, 512, 2048, 1, 1024, 1024); // 同上、n 大
}

/// 纯 CPU 参考：tiny 形状逐元素复算（判「谁对」而不是「谁像谁」）。
#[test]
fn moe_expert_w4a8_v2_cpu_reference() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let (rows, cols, e, n) = (32usize, 256usize, 1usize, 4usize);
    let groups = cols / G;
    let off: Vec<f32> = (0..=e).map(|i| (i * n / e) as f32).collect();
    let a: Vec<i8> = (0..n * cols)
        .map(|i| (((i * 29 + 5) % 251) as i32 - 125) as i8)
        .collect();
    let a_s: Vec<f32> = (0..n).map(|i| 0.01 + i as f32 * 0.003).collect();
    let nib: Vec<u8> = (0..rows * cols)
        .map(|i| ((i * 11 + 3) % 16) as u8)
        .collect();
    let zpv: Vec<u8> = (0..rows * groups)
        .map(|i| ((i * 7 + 1) % 16) as u8)
        .collect();
    let sf: Vec<f32> = (0..rows * groups)
        .map(|i| 0.004 + (i % 9) as f32 * 0.002)
        .collect();
    // 打包成生产布局
    let mut w = vec![0u8; rows * cols / 2];
    for r in 0..rows {
        for k in 0..cols {
            let byte = r * (cols / 2) + k / 2;
            let v = nib[r * cols + k] & 0xF;
            if k % 2 == 0 {
                w[byte] |= v;
            } else {
                w[byte] |= v << 4;
            }
        }
    }
    let mut zp = vec![0u32; rows.div_ceil(8) * groups];
    for r in 0..rows {
        for g in 0..groups {
            let v = (zpv[r * groups + g] & 0xF) as u32;
            zp[(r / 8) * groups + g] |= v << (4 * (r % 8));
        }
    }
    let s: Vec<u16> = sf
        .iter()
        .map(|v| half::bf16::from_f32(*v).to_bits())
        .collect();
    // CPU 参考（与语义式逐字同）
    let mut want = vec![0f32; n * rows];
    for t in 0..n {
        for r in 0..rows {
            let mut acc = 0f64;
            for g in 0..groups {
                let mut gi = 0i64;
                for k in g * 32..(g + 1) * 32 {
                    let q = nib[r * cols + k] as i64 - zpv[r * groups + g] as i64;
                    gi += q * a[t * cols + k] as i64;
                }
                acc += half::bf16::from_bits(s[r * groups + g]).to_f32() as f64 * gi as f64;
            }
            want[t * rows + r] = (acc as f32 * a_s[t] as f64 as f32) as f32;
        }
    }
    // 两核
    let f1 = compile(&ctx, &nvrtc_ready(SRC_V1_RAW), E_V1);
    let f2 = compile(&ctx, &nvrtc_ready(SRC_V2_RAW), E_V2);
    let mut d_a = unsafe { stream.alloc::<i8>(a.len()) }.unwrap();
    let mut d_as = unsafe { stream.alloc::<f32>(a_s.len()) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(off.len()) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_zp = unsafe { stream.alloc::<u32>(zp.len()) }.unwrap();
    let mut d_rm = unsafe { stream.alloc::<u32>(n) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let mut d_y1 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    let mut d_y2 = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&a_s, &mut d_as).unwrap();
    stream.memcpy_htod(&off, &mut d_off).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_zp).unwrap();
    stream.memcpy_htod(&vec![0u32; n], &mut d_rm).unwrap();
    let sr: Vec<f32> = (0..n).map(|i| i as f32).collect();
    stream.memcpy_htod(&sr, &mut d_sr).unwrap();
    let (ap, _) = d_a.device_ptr(&stream);
    let (asp, _) = d_as.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp_, _) = d_zp.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (y1p, _) = d_y1.device_ptr(&stream);
    let (y2p, _) = d_y2.device_ptr(&stream);
    let (ni, ri, ci, gi, ei) = (n as i32, rows as i32, cols as i32, groups as i32, e as i32);
    let zero = 0i32;
    let one = 1i32;
    unsafe {
        stream
            .launch_builder(&f1)
            .arg(&ap)
            .arg(&asp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&rmp)
            .arg(&srp)
            .arg(&y1p)
            .arg(&zero)
            .arg(&zero)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(128) as u32, e as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        stream
            .launch_builder(&f2)
            .arg(&ap)
            .arg(&asp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp_)
            .arg(&ni)
            .arg(&ri)
            .arg(&ci)
            .arg(&gi)
            .arg(&ei)
            .arg(&rmp)
            .arg(&srp)
            .arg(&y2p)
            .arg(&zero)
            .arg(&zero)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(32) as u32, e as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mut g1 = vec![0u16; n * rows];
    let mut g2 = vec![0u16; n * rows];
    stream.memcpy_dtoh(&d_y1, &mut g1).unwrap();
    stream.memcpy_dtoh(&d_y2, &mut g2).unwrap();
    stream.synchronize().unwrap();
    let mut e1 = 0f64;
    let mut e2 = 0f64;
    for i in 0..n * rows {
        let wv = want[i] as f64;
        e1 = e1.max(((half::f16::from_bits(g1[i]).to_f32() as f64) - wv).abs());
        e2 = e2.max(((half::f16::from_bits(g2[i]).to_f32() as f64) - wv).abs());
    }
    eprintln!("[cpu-ref] 形状 {rows}x{cols} n={n}: v1 max|Δ| = {e1:.3e} | v2 max|Δ| = {e2:.3e}");
    let mut shown = 0;
    for i in 0..n * rows {
        let d2 = (half::f16::from_bits(g2[i]).to_f32() as f64 - want[i] as f64).abs();
        if d2 > 1e-2 && shown < 8 {
            eprintln!(
                "  miss i={i} (t={} r={}): want={:.6} v1={:.6} v2={:.6}",
                i / rows,
                i % rows,
                want[i],
                half::f16::from_bits(g1[i]).to_f32(),
                half::f16::from_bits(g2[i]).to_f32()
            );
            shown += 1;
        }
    }
}

/// **A8 vs A16 同形状对照**（2026-12-09）：同一份权重 bank / 同一 off，
/// A 侧分别用 int8（+per-token 尺度）与 f16 ⇒ 看"专家档该用哪个激活精度"。
#[test]
fn moe_expert_a8_vs_a16_prefill() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f8 = compile(&ctx, &nvrtc_ready(SRC_V2_RAW), E_V2);
    let f16k = compile(&ctx, &nvrtc_ready(SRC_A16), E_A16);
    let (rows, cols, e, per_expert) = (512usize, 2048usize, 256usize, 32usize);
    let n = e * per_expert;
    let groups = cols / G;
    let off: Vec<f32> = (0..=e).map(|i| (i * per_expert) as f32).collect();
    let a8: Vec<i8> = (0..n * cols)
        .map(|i| ((i * 13 + 7) % 7) as i32 as i8 - 3)
        .collect();
    let a16: Vec<u16> = (0..n * cols)
        .map(|i| half::f16::from_f32((((i * 13 + 7) % 7) as f32 - 3.0) * 0.01).to_bits())
        .collect();
    let a_s: Vec<f32> = vec![0.01; n];
    let w: Vec<u32> = (0..rows * cols / 8 * e)
        .map(|i| (i as u32).wrapping_mul(2654435761))
        .collect();
    let s: Vec<u16> = (0..rows * groups * e)
        .map(|i| half::bf16::from_f32(0.001 + (i % 11) as f32 * 0.0002).to_bits())
        .collect();
    let zp: Vec<u32> = (0..rows.div_ceil(8) * groups * e)
        .map(|i| (i as u32).wrapping_mul(0x1111_1111) ^ 0x0707_0707)
        .collect();
    let rm: Vec<u32> = (0..n as u32).collect();
    let sr: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let mut d_a8 = unsafe { stream.alloc::<i8>(a8.len()) }.unwrap();
    let mut d_a16 = unsafe { stream.alloc::<u16>(a16.len()) }.unwrap();
    let mut d_as = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(off.len()) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u32>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_zp = unsafe { stream.alloc::<u32>(zp.len()) }.unwrap();
    let mut d_rm = unsafe { stream.alloc::<u32>(n) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(n) }.unwrap();
    let mut d_y = unsafe { stream.alloc::<u16>(n * rows) }.unwrap();
    stream.memcpy_htod(&a8, &mut d_a8).unwrap();
    stream.memcpy_htod(&a16, &mut d_a16).unwrap();
    stream.memcpy_htod(&a_s, &mut d_as).unwrap();
    stream.memcpy_htod(&off, &mut d_off).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_zp).unwrap();
    stream.memcpy_htod(&rm, &mut d_rm).unwrap();
    stream.memcpy_htod(&sr, &mut d_sr).unwrap();
    let (a8p, _) = d_a8.device_ptr(&stream);
    let (a16p, _) = d_a16.device_ptr(&stream);
    let (asp, _) = d_as.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp_, _) = d_zp.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (yp, _) = d_y.device_ptr(&stream);
    let (ni, ri, ci, gi, ei) = (n as i32, rows as i32, cols as i32, groups as i32, e as i32);
    let zero = 0i32;
    let cfg8 = LaunchConfig {
        grid_dim: (rows.div_ceil(32) as u32, e as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg16 = LaunchConfig {
        grid_dim: (rows.div_ceil(32) as u32, e as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let time8 = |yy: u64| {
        let mut lg = |y: u64| unsafe {
            stream
                .launch_builder(&f8)
                .arg(&a8p)
                .arg(&asp)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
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
                .launch(cfg8)
                .expect("a8");
        };
        for _ in 0..3 {
            lg(yy);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                lg(yy);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 20.0
    };
    let time16 = |yy: u64| {
        let mut lg = |y: u64| unsafe {
            stream
                .launch_builder(&f16k)
                .arg(&a16p)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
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
                .launch(cfg16)
                .expect("a16");
        };
        for _ in 0..3 {
            lg(yy);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                lg(yy);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        best * 1e6 / 20.0
    };
    let t8 = time8(yp as u64);
    let t16 = time16(yp as u64);
    let wbytes = (rows * cols / 2 * e) as f64;
    eprintln!(
        "[a8-vs-a16] gate/up rows={rows} cols={cols} E={e} 每专家 {per_expert} 行:          A8 {t8:8.1} µs ({:5.0} GB/s) | A16 {t16:8.1} µs ({:5.0} GB/s) | A16/A8 = {:.2}×",
        wbytes / (t8 * 1e-6) / 1e9,
        wbytes / (t16 * 1e-6) / 1e9,
        t8 / t16
    );
}

#[test]
fn moe_expert_w4a8_v2_matches_v1() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    eprintln!("[w4a8-v2] device = {}", ctx.name().unwrap_or_default());
    let s1 = nvrtc_ready(SRC_V1_RAW);
    let s2 = nvrtc_ready(SRC_V2_RAW);
    let f1 = compile(&ctx, &s1, E_V1);
    let f2 = compile(&ctx, &s2, E_V2);
    // 生产 prefill 形状：T=1024 × top-8 ⇒ 8192 行摊到 256 专家 = 32 行/专家
    // prefill：T=1024 × top-8 ⇒ 8192 gathered rows / 256 专家 = 32 行/专家
    run_shape(&ctx, &f1, &f2, 512, 2048, 256, 8192, 32); // gate/up
    run_shape(&ctx, &f1, &f2, 2048, 512, 256, 8192, 32); // down
                                                         // decode：T=5 × D=34 entries（每专家 1 行）
    run_shape(&ctx, &f1, &f2, 512, 2048, 34, 34, 1);
    run_shape(&ctx, &f1, &f2, 2048, 512, 34, 34, 1);
}
