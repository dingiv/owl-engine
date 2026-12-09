//! **MoE down 投影（expert grouped W4A16 GEMM）—— v1 vs v2 单元基准**（2026-12-08）。
//!
//! 被测：`owl_moe_expert_gemm_w4a16_f16`（`cu/elems/moe_expert_w4a16.cu`，BN=128/BK=64）
//!    vs `owl_moe_expert_gemm_w4a16_v2_f16`（`cu/elems/moe_expert_w4a16_v2.cu`，BN=32/BK=256）。
//! Qwen4 down 形状：rows=2048（H 输出）、cols=512（I 输入）、E=256、T=5（每专家 1~2 entries）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels \
//!        --test moe_expert_down_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_V1: &str = include_str!("../cu/elems/moe_expert_w4a16.cu");
const ENTRY_V1: &str = "owl_moe_expert_gemm_w4a16_f16";
const SRC_V2: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_FAM: &str = include_str!("../cu/elems/w4a16_mm.cu");
const ENTRY_V2: &str = "owl_moe_expert_gemm_w4a16_v2_f16";

fn compile_defs(
    ctx: &Arc<CudaContext>,
    src: &'static str,
    entry: &str,
    defs: &[&str],
) -> CudaFunction {
    let src: &str = Box::leak(
        src.replace("#include <cstdint>", "typedef unsigned int uint32_t;")
            .into_boxed_str(),
    );
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86".into()),
            include_paths: vec!["/usr/local/cuda/include".into()],
            options: defs.iter().map(|d| format!("-D{d}")).collect(),
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

fn compile(ctx: &Arc<CudaContext>, src: &'static str, entry: &str) -> CudaFunction {
    let src: &str = Box::leak(
        src.replace("#include <cstdint>", "typedef unsigned int uint32_t;")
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
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

/// **dense 小矩阵形状对拍**（2026-12-08）：把 Qwen4 dense 主干里的**小** W4A16 矩阵
/// （shared expert / HC 低秩）按本核的 tile 走一遍，量「每发 µs」，与 marlin 同形状
/// （`marlin_bw_bench::marlin_bandwidth_qwen4_dense`，m=5）并排看。
/// 判据：若本核 ≤ marlin/2，则「小矩阵改道」立项成立（需装载面保留 g32 bank）。
#[test]
fn moe_expert_down_dense_shapes() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx, SRC_V2, ENTRY_V2);
    // (rows=out, cols=in, tag, marlin 同形状 µs/发 @m=5)
    let shapes: &[(usize, usize, &str, f64)] = &[
        // **真实 HC 形状**（2026-12-08 更正）：down 吃拼接后的 normed[T, hc·H]=8192
        (8192, 256, "hc up(真实)", 9.0),
        (256, 8192, "hc down(真实)", 16.1),
        (2048, 256, "hc up(旧估)", 5.0),
        (256, 2048, "hc down(旧估)", 16.1),
        (512, 2048, "shared gate|up", 10.0),
        (2048, 512, "shared down", 5.3),
    ];
    eprintln!("[dense-w4] 每发 µs：本核(v2 down 骨架, T=5) vs marlin 同形状(m=5)");
    for &(rows, cols, tag, marlin_us) in shapes {
        let groups = cols / 32;
        let mut d_x = unsafe { stream.alloc::<u16>(8 * cols) }.unwrap();
        let mut d_off = unsafe { stream.alloc::<f32>(2) }.unwrap();
        let mut d_w = unsafe { stream.alloc::<u8>((rows * cols / 2).max(16)) }.unwrap();
        let mut d_s = unsafe { stream.alloc::<u16>((rows * groups).max(16)) }.unwrap();
        let mut d_z = unsafe { stream.alloc::<u32>((rows.div_ceil(8) * groups).max(16)) }.unwrap();
        let mut d_rm = unsafe { stream.alloc::<u32>(8) }.unwrap();
        let mut d_sr = unsafe { stream.alloc::<f32>(8) }.unwrap();
        let mut d_y = unsafe { stream.alloc::<u16>(8 * rows) }.unwrap();
        let w = vec![0xA5u8; rows * cols / 2];
        let sc = vec![half::bf16::from_f32(0.01).to_bits(); rows * groups];
        let z = vec![0x7070_7070u32; rows.div_ceil(8) * groups];
        let x = vec![half::f16::from_f32(0.25).to_bits(); 8 * cols];
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        stream.memcpy_htod(&sc, &mut d_s).unwrap();
        stream.memcpy_htod(&z, &mut d_z).unwrap();
        stream.memcpy_htod(&x, &mut d_x).unwrap();
        stream.memcpy_htod(&[0f32, 5f32], &mut d_off).unwrap();
        stream.memcpy_htod(&vec![0u32; 8], &mut d_rm).unwrap();
        stream.memcpy_htod(&vec![0f32; 8], &mut d_sr).unwrap();
        let (xp, _) = d_x.device_ptr(&stream);
        let (op, _) = d_off.device_ptr(&stream);
        let (wp, _) = d_w.device_ptr(&stream);
        let (sp, _) = d_s.device_ptr(&stream);
        let (zp, _) = d_z.device_ptr(&stream);
        let (rmp, _) = d_rm.device_ptr(&stream);
        let (srp, _) = d_sr.device_ptr(&stream);
        let (yp, _) = d_y.device_ptr(&stream);
        let mut launch = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&5i32)
                .arg(&(rows as i32))
                .arg(&(cols as i32))
                .arg(&(groups as i32))
                .arg(&1i32)
                .arg(&rmp)
                .arg(&srp)
                .arg(&yp)
                .arg(&0i32)
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: ((rows / 32) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        };
        for _ in 0..5 {
            launch();
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                launch();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let us = best * 1e6 / 200.0;
        eprintln!(
            "[dense-w4] {tag:16} {rows:4}x{cols:<4} ⇒ 本核 {us:6.2} µs | marlin {marlin_us:5.1} µs | \
             倍率 {:.1}× | 本核有效带宽 {:6.1} GB/s",
            marlin_us / us,
            (rows * cols / 2) as f64 / (us * 1e-6) / 1e9
        );
    }
}

#[test]
fn moe_expert_down_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[moe-down] device = {}", ctx.name().unwrap_or_default());

    const H: usize = 2048; // rows（输出）
    const I: usize = 512; // cols（K）
    const E: usize = 256;
    let groups = I / 32;

    let mut d_x = unsafe { stream.alloc::<u16>(64 * I) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(E * H * (I / 2)) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(E * H * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(E * (H / 8) * groups) }.unwrap();
    let mut d_rmap = unsafe { stream.alloc::<u32>(64) }.unwrap();
    let mut d_src = unsafe { stream.alloc::<f32>(64) }.unwrap();
    let mut d_y = unsafe { stream.alloc::<u16>(64 * H) }.unwrap();

    let w: Vec<u8> = (0..E * H * (I / 2)).map(|i| (i as u8) ^ 0xA5).collect();
    let s: Vec<u16> = (0..E * H * groups)
        .map(|i| half::bf16::from_f32(0.01 + (i % 7) as f32 * 1e-4).to_bits())
        .collect();
    let z: Vec<u32> = vec![0x7070_7070u32; E * (H / 8) * groups];
    let x: Vec<u16> = (0..64 * I)
        .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0) - 0.5).to_bits())
        .collect();
    // 恒等行映射（验证 scatter/gather 两臂与直通逐位同）
    let rmap: Vec<u32> = (0..64u32).collect();
    let srcv: Vec<f32> = (0..64).map(|i| i as f32).collect();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&z, &mut d_z).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&rmap, &mut d_rmap).unwrap();
    stream.memcpy_htod(&srcv, &mut d_src).unwrap();

    let (xp, _) = d_x.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp, _) = d_z.device_ptr(&stream);
    let (rmp, _) = d_rmap.device_ptr(&stream);
    let (scp, _) = d_src.device_ptr(&stream);
    let (yp, _) = d_y.device_ptr(&stream);

    let mut set_off = |stream: &Arc<cudarc::driver::CudaStream>, d: usize, n: usize| {
        let mut off = vec![0f32; E + 1];
        let mut acc = 0usize;
        for e in 0..E {
            if e < d {
                acc += n / d + if e < n % d { 1 } else { 0 };
            }
            off[e + 1] = acc as f32;
        }
        stream.memcpy_htod(&off, &mut d_off).unwrap();
    };

    let variants = [
        ("v1 BN=128/BK=64", SRC_V1, ENTRY_V1, 128usize, 256u32),
        ("v2 BN=32/BK=256", SRC_V2, ENTRY_V2, 32, 128),
    ];
    let mut out_by_variant: Vec<(String, Vec<u16>)> = Vec::new();
    for (label, src, entry, bn, threads) in variants {
        let f = compile(&ctx, src, entry);
        let occ = f
            .occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)
            .unwrap_or(0);
        let gx = (H / bn) as u32;
        let launch = |n: i32, e: i32, scatter: i32, gsrc: i32| unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&n)
                .arg(&(H as i32))
                .arg(&(I as i32))
                .arg(&(groups as i32))
                .arg(&e)
                .arg(&rmp)
                .arg(&scp)
                .arg(&yp)
                .arg(&scatter)
                .arg(&gsrc)
                .launch(LaunchConfig {
                    grid_dim: (gx, e as u32, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        };
        let timed = |n: i32, e: i32| -> f64 {
            for _ in 0..5 {
                launch(n, e, 0, 0);
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    launch(n, e, 0, 0);
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best * 1e6 / 100.0
        };
        for (t, d) in [(5usize, 34usize)] {
            let n = t * 8;
            set_off(&stream, d, n);
            let us = timed(n as i32, d as i32);
            let bytes = d as f64 * (H * I / 2) as f64;
            eprintln!(
                "[moe-down] {label} CTA/SM={occ} T={t} entries={n} D={d}: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%)",
                bytes / (us * 1e-6) / 1e9,
                bytes / (us * 1e-6) / 936e9 * 100.0
            );
            let mut got = vec![0u16; 64 * H];
            stream.memcpy_dtoh(&d_y, &mut got).unwrap();
            got.truncate(n * H);
            out_by_variant.push((label.to_string(), got.clone()));

            // scatter/gather 两臂（恒等映射）也必须逐位同
            for (sc, gs) in [(1i32, 0i32), (0, 1), (1, 1)] {
                launch(n as i32, d as i32, sc, gs);
                stream.synchronize().unwrap();
                let mut got2 = vec![0u16; 64 * H];
                stream.memcpy_dtoh(&d_y, &mut got2).unwrap();
                got2.truncate(n * H);
                let diff = got.iter().zip(got2.iter()).filter(|(a, b)| a != b).count();
                eprintln!("[moe-down]   {label} scatter={sc} gsrc={gs}: 恒等映射不同 {diff} 元素");
                assert_eq!(diff, 0, "{label}: 恒等 row_map/src_row 必须逐位同直通");
            }
        }
    }
    // ── 家族核（w4a16_mm.cu）：NT 个列 tile/CTA，dequant 落 smem + f16 位型技巧 ──
    {
        let v2_out = out_by_variant[1].1.clone();
        let mut fam_out: Vec<(usize, Vec<u16>, f64)> = Vec::new();
        let fam_smem = |bk: usize| ((32 * (bk + 8) + 8 * (bk + 8)) * 2) as u32;
        for (nt, defs, bk) in [
            (1usize, &[] as &[&str], 256usize),
            (2, &[], 256),
            (1, &["FAM_BK=128"], 128),
            (2, &["FAM_BK=128"], 128),
        ] {
            let f = compile_defs(&ctx, SRC_FAM, "owl_w4a16_mm_grouped_f16", defs);
            let smem = fam_smem(bk);
            let gx = (H / (32 * nt)) as u32;
            let launch = |n: i32, e: i32| unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&n)
                    .arg(&(H as i32))
                    .arg(&(I as i32))
                    .arg(&(groups as i32))
                    .arg(&e)
                    .arg(&scp)
                    .arg(&0u64) // src_row=scp（恒等），ids=null ⇒ 用 blockIdx.y
                    .arg(&yp)
                    .arg(&(nt as i32))
                    .launch(LaunchConfig {
                        grid_dim: (gx, e as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: smem,
                    })
                    .expect("launch fam");
            };
            let n = 5usize * 8;
            set_off(&stream, 34, n);
            // ids = nullptr 语义：用 blockIdx.y 当 expert ⇒ 传 rmp 会错，改为传零指针
            for _ in 0..5 {
                launch(n as i32, 34);
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    launch(n as i32, 34);
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 100.0;
            let bytes = 34.0 * (H * I / 2) as f64;
            let mut got = vec![0u16; 64 * H];
            stream.memcpy_dtoh(&d_y, &mut got).unwrap();
            got.truncate(n * H);
            let diff = v2_out
                .iter()
                .zip(got.iter())
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "[moe-down] fam NT={nt} BK={bk} grid={gx}×34: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%) · 对 v2 不同 {diff}/{}",
                bytes / (us * 1e-6) / 1e9,
                bytes / (us * 1e-6) / 936e9 * 100.0,
                v2_out.len()
            );
            fam_out.push((nt, got, us));
        }
        for (nt, got, _) in &fam_out {
            let diff = v2_out
                .iter()
                .zip(got.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(diff, 0, "fam NT={nt} 必须与 v2 逐字节同");
        }
    }
    // ── v2 几何扫参（down 形状 k=512）：BN × BK × threads ──
    {
        let v2_out = out_by_variant[1].1.clone();
        // ⚠ BN/THREADS 不能扫：body 的 warp 映射写死 4 warp × 8 行（BN=32）
        let sweep: [(&str, &[&str], usize, usize, u32); 6] = [
            ("BK256", &[], 32, 128, 128),
            ("BK256/MIN8", &["GUD_MINBLOCKS=8"], 32, 128, 128),
            ("BK256/MIN10", &["GUD_MINBLOCKS=10"], 32, 128, 128),
            ("BK256/MIN12", &["GUD_MINBLOCKS=12"], 32, 128, 128),
            ("BK128", &["GUD_BK=128"], 32, 128, 128),
            (
                "BK128/MIN12",
                &["GUD_BK=128", "GUD_MINBLOCKS=12"],
                32,
                128,
                128,
            ),
        ];
        for (label, defs, bn, threads, block) in sweep {
            let f = compile_defs(&ctx, SRC_V2, ENTRY_V2, defs);
            let occ = f
                .occupancy_max_active_blocks_per_multiprocessor(block, 0, None)
                .unwrap_or(0);
            let gx = (H / bn) as u32;
            let launch = |n: i32, e: i32| unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&n)
                    .arg(&(H as i32))
                    .arg(&(I as i32))
                    .arg(&(groups as i32))
                    .arg(&e)
                    .arg(&rmp)
                    .arg(&scp)
                    .arg(&yp)
                    .arg(&0i32)
                    .arg(&1i32)
                    .launch(LaunchConfig {
                        grid_dim: (gx, e as u32, 1),
                        block_dim: (block, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .expect("launch sweep");
            };
            let n = 40usize;
            set_off(&stream, 34, n);
            for _ in 0..5 {
                launch(n as i32, 34);
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    launch(n as i32, 34);
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let us = best * 1e6 / 100.0;
            let bytes = 34.0 * (H * I / 2) as f64;
            let mut got = vec![0u16; 64 * H];
            stream.memcpy_dtoh(&d_y, &mut got).unwrap();
            got.truncate(n * H);
            let diff = v2_out
                .iter()
                .zip(got.iter())
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "[moe-down] sweep {label} CTA/SM={occ} grid={gx:3}×34: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%) · 差 {diff}",
                bytes / (us * 1e-6) / 1e9,
                bytes / (us * 1e-6) / 936e9 * 100.0
            );
            let _ = threads;
        }
    }
    if out_by_variant.len() == 2 {
        let (ta, a) = &out_by_variant[0];
        let (tb, b) = &out_by_variant[1];
        let mut diff = 0usize;
        let mut worst = 0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            if x != y {
                diff += 1;
                worst = worst.max(
                    (half::f16::from_bits(*x).to_f32() - half::f16::from_bits(*y).to_f32()).abs(),
                );
            }
        }
        eprintln!(
            "[moe-down] 对拍 {ta} vs {tb}: 不同 {diff}/{} 元素, max|Δ|={worst:.3e}",
            a.len()
        );
        assert_eq!(diff, 0, "v2 必须与 v1 逐位一致（同一 k 序、同一 f16 舍入）");
    }
}

/// **gate/up 形状 v2 单核探针**（2026-12-10）：rows=512(I)、cols=2048(H)、
/// E=256、T=5/Top8=40 entries、D=34 active experts。生产 verify 里
/// `owl_moe_expert_gemm_w4a16_v2_f16` 80 发/轮就是这个形状（gate 与 up 各一发）。
#[test]
fn moe_v2_gu_shape_probe() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let bn16 = std::env::var("MOE_BN16").ok().as_deref() == Some("1");
    let bk = std::env::var("MOE_BK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256);
    let src: &'static str = if bn16 || bk != 256 {
        let mut src = SRC_V2.to_string();
        if bn16 {
            src = src
                .replace("#define GUD_BN 32", "#define GUD_BN 16")
                .replace("#define GUD_THREADS 128", "#define GUD_THREADS 64");
        }
        src = src.replace("#define GUD_BK 256", &format!("#define GUD_BK {bk}"));
        Box::leak(src.into_boxed_str())
    } else {
        SRC_V2
    };
    let f = compile(&ctx, src, ENTRY_V2);

    const ROWS: usize = 512;
    const COLS: usize = 2048;
    const E: usize = 256;
    const GROUPS: usize = COLS / 32;
    const N: usize = 40;
    const D: usize = 34;

    let x: Vec<u16> = (0..N * COLS)
        .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0) - 0.5).to_bits())
        .collect();
    let w: Vec<u8> = (0..E * ROWS * (COLS / 2))
        .map(|i| (i as u8) ^ 0xA5)
        .collect();
    let s: Vec<u16> = (0..E * ROWS * GROUPS)
        .map(|i| half::bf16::from_f32(0.01 + (i % 7) as f32 * 1e-4).to_bits())
        .collect();
    let z = vec![0x7070_7070u32; E * (ROWS / 8) * GROUPS];
    let mut off_h = vec![0f32; E + 1];
    let mut acc = 0usize;
    for e in 0..E {
        if e < D {
            acc += N / D + if e < N % D { 1 } else { 0 };
        }
        off_h[e + 1] = acc as f32;
    }
    let mut d_x = unsafe { stream.alloc::<u16>(x.len()) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(off_h.len()) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(w.len()) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(z.len()) }.unwrap();
    let mut d_rm = unsafe { stream.alloc::<u32>(64) }.unwrap();
    let mut d_sr = unsafe { stream.alloc::<f32>(64) }.unwrap();
    let mut d_y = unsafe { stream.alloc::<u16>(64 * ROWS) }.unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&off_h, &mut d_off).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&z, &mut d_z).unwrap();
    stream.memcpy_htod(&vec![0u32; 64], &mut d_rm).unwrap();
    stream.memcpy_htod(&vec![0f32; 64], &mut d_sr).unwrap();
    let (xp, _) = d_x.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp, _) = d_z.device_ptr(&stream);
    let (rmp, _) = d_rm.device_ptr(&stream);
    let (srp, _) = d_sr.device_ptr(&stream);
    let (yp, _) = d_y.device_ptr(&stream);
    let launch = || unsafe {
        stream
            .launch_builder(&f)
            .arg(&xp)
            .arg(&op)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&(N as i32))
            .arg(&(ROWS as i32))
            .arg(&(COLS as i32))
            .arg(&(GROUPS as i32))
            .arg(&(D as i32))
            .arg(&rmp)
            .arg(&srp)
            .arg(&yp)
            .arg(&0i32)
            .arg(&0i32)
            .launch(LaunchConfig {
                grid_dim: ((ROWS / if bn16 { 16 } else { 32 }) as u32, D as u32, 1),
                block_dim: (if bn16 { 64 } else { 128 }, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch");
    };
    for _ in 0..5 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let us = best * 1e6 / 100.0;
    eprintln!(
        "[moe-gu] v2 rows={ROWS} cols={COLS} E={E} T=5/D={D}: {us:.2} µs/发; \
         字节 {:.2} MB ⇒ {:.1} GB/s",
        D as f64 * (ROWS * COLS / 2) as f64 / 1e6,
        D as f64 * (ROWS * COLS / 2) as f64 / (us * 1e-6) / 1e9
    );
}
