//! **W4A16 权重流算子家族 vs 现役 dense g32 —— 稠密投影形状台子**（2026-12-13）
//!
//! 被测：
//!   A = `owl_dense_gemm_w4a16_g32_f16`（`cu/elems/moe_expert_w4a16_v2.cu`，现役 dense body）
//!   B = `owl_w4a16_mm_grouped_f16`（`cu/elems/w4a16_mm.cu`，家族 body：dequant 落 smem +
//!       f16 位型技巧 + E=1/affine 行来源 + f16 scale 档 `nt|=16`）
//!
//! 形状取 Qwen4 主干稠密投影量级（marlin 现役 14.6 µs / 575 GB/s @ 8192×2048 m=5）：
//!   rows(N)=8192、cols(K)=2048、m=5、f16 scale（装载面 `pack_scales_into` 产物）。
//!
//! 判据：**逐字节**（k 升序 + 同一 f16 舍入点）+ GB/s；接线线 ≥520 GB/s，冲刺 ≥800。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels \
//!        --test w4a16_fam_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_V2: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const ENTRY_DENSE: &str = "owl_dense_gemm_w4a16_g32_f16";
const SRC_FAM: &str = include_str!("../cu/elems/w4a16_mm.cu");
const ENTRY_FAM: &str = "owl_w4a16_mm_grouped_f16";
const ENTRY_DTC: &str = "owl_w4a16_mm_dense_tc_f16";
const ENTRY_SUMZ: &str = "owl_w4a16_mm_sumz_f32";
const ENTRY_GU2: &str = "owl_w4a16_mm_gu2_f16";
const ENTRY_FIN: &str = "owl_w4a16_mm_gu2_finish_f32";
const ENTRY_DENSE2: &str = "owl_dense_gemm_w4a16_g32_f16";
const SRC_SILU: &str = include_str!("../cu/ln/silu_and_mul.cu");
const ENTRY_SILU: &str = "owl_silu_and_mul_f16";
const ENTRY_SILU_M: &str = "owl_silu_and_mul_merged_f16";

fn dtc_smem_unused(_bm: usize) -> u32 {
    0
}

fn __f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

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

fn time_us(stream: &Arc<cudarc::driver::CudaStream>, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            f();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    best * 1e6 / 100.0
}

#[test]
fn dense_family_vs_g32() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[fam] device = {}", ctx.name().unwrap_or_default());

    const N: usize = 8192; // 输出行（= in_proj_qkv 的 n 量级）
    const K: usize = 2048; // 输入（长 K ⇒ 8 个 BK=256 chunk）
    const M: usize = 5;
    let groups = K / 32;

    let mut d_x = unsafe { stream.alloc::<u16>(M * K) }.unwrap();
    let mut d_w = unsafe { stream.alloc::<u8>(N * (K / 2)) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(N * groups) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(N.div_ceil(8) * groups) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(2) }.unwrap();
    let mut d_ya = unsafe { stream.alloc::<u16>(M * N) }.unwrap();
    let mut d_yb = unsafe { stream.alloc::<u16>(M * N) }.unwrap();

    // 非平凡数据（常数会掩盖行/组索引错）
    let w: Vec<u8> = (0..N * (K / 2)).map(|i| ((i * 37) as u8) ^ 0x5A).collect();
    // **f16** scale（dense bank 口径）
    let s: Vec<u16> = (0..N * groups)
        .map(|i| half::f16::from_f32(0.002 + (i % 29) as f32 * 0.0011).to_bits())
        .collect();
    let z: Vec<u32> = (0..N.div_ceil(8) * groups)
        .map(|i| ((i * 2654435761usize) & 0xFFFF_FFFF) as u32)
        .collect();
    let x: Vec<u16> = (0..M * K)
        .map(|i| half::f16::from_f32(((i % 83) as f32 / 83.0) - 0.5).to_bits())
        .collect();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&z, &mut d_z).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&[0f32, M as f32], &mut d_off).unwrap();

    let (xp, _) = d_x.device_ptr(&stream);
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp, _) = d_z.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (yap, _) = d_ya.device_ptr(&stream);
    let (ybp, _) = d_yb.device_ptr(&stream);
    let bytes = (N * (K / 2)) as f64;

    // ── A：现役 dense g32（grid = rows/32，block 128）──
    let fa = compile_defs(&ctx, SRC_V2, ENTRY_DENSE, &[]);
    let gx_a = (N / 32) as u32;
    let launch_a = || unsafe {
        stream
            .launch_builder(&fa)
            .arg(&xp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zp)
            .arg(&(M as i32))
            .arg(&(N as i32))
            .arg(&(K as i32))
            .arg(&(groups as i32))
            .arg(&yap)
            .launch(LaunchConfig {
                grid_dim: (gx_a, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch A");
    };
    let us_a = time_us(&stream, launch_a);

    // ── B：家族 body（E=1、affine、f16 scale= nt|=16）──
    let fb = compile_defs(&ctx, SRC_FAM, ENTRY_FAM, &[]);
    let smem = ((32 * 264 + 8 * 264) * 2) as u32;
    let mut out_b: Vec<(usize, f64, Vec<u16>)> = Vec::new();
    for nt in [1usize, 2, 4] {
        let gx = (N / (32 * nt)) as u32;
        let launch_b = || unsafe {
            stream
                .launch_builder(&fb)
                .arg(&xp)
                .arg(&op)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&(M as i32))
                .arg(&(N as i32))
                .arg(&(K as i32))
                .arg(&(groups as i32))
                .arg(&1i32) // E = 1
                .arg(&0u64) // src_row = null（affine）
                .arg(&0u64) // ids = null
                .arg(&ybp)
                .arg(&((nt | 16) as i32)) // NT + f16-scale 位
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("launch B");
        };
        let us = time_us(&stream, launch_b);
        let mut got = vec![0u16; M * N];
        stream.memcpy_dtoh(&d_yb, &mut got).unwrap();
        out_b.push((nt, us, got));
    }

    // ── C：家族稠密 TC 臂（cp.async 2 级 + K 切分 nz + 线程数扫参）──
    let fs = compile_defs(&ctx, SRC_FAM, ENTRY_SUMZ, &[]);
    let mut d_part = unsafe { stream.alloc::<f32>(8 * M * N) }.unwrap();
    let (pp, _) = d_part.device_ptr(&stream);
    let mut out_c: Vec<(usize, usize, usize, f64, Vec<u16>)> = Vec::new();
    for (threads, bk, stages, defs) in [
        (128usize, 128usize, 2usize, vec!["DTC_THREADS=128"]),
        (128, 256, 2, vec!["DTC_THREADS=128", "DTC_BK=256"]),
        (
            128,
            256,
            4,
            vec!["DTC_THREADS=128", "DTC_BK=256", "DTC_STAGES=4"],
        ),
        (
            128,
            256,
            6,
            vec!["DTC_THREADS=128", "DTC_BK=256", "DTC_STAGES=6"],
        ),
        (
            256,
            256,
            4,
            vec!["DTC_THREADS=256", "DTC_BK=256", "DTC_STAGES=4"],
        ),
        (128, 128, 4, vec!["DTC_THREADS=128", "DTC_STAGES=4"]),
    ] {
        let fc = compile_defs(&ctx, SRC_FAM, ENTRY_DTC, &defs);
        let bm = (threads / 32) * 8;
        let _ = dtc_smem_unused(bm);
        for nz in [1usize, 2] {
            let per = (K / bk) / nz;
            let gx = (N / bm) as u32;
            let launch_c = || unsafe {
                stream
                    .launch_builder(&fc)
                    .arg(&xp)
                    .arg(&wp)
                    .arg(&sp)
                    .arg(&zp)
                    .arg(&(N as i32))
                    .arg(&(K as i32))
                    .arg(&(groups as i32))
                    .arg(&(M as i32))
                    .arg(&(per as i32))
                    .arg(&(if nz > 1 { pp } else { 0u64 }))
                    .arg(&ybp)
                    .launch(LaunchConfig {
                        grid_dim: (gx, 1, nz as u32),
                        block_dim: (threads as u32, 1, 1),
                        shared_mem_bytes: 0, // DTC 的 smem 全是静态声明
                    })
                    .expect("launch C");
            };
            let mut run = || {
                launch_c();
                if nz > 1 {
                    unsafe {
                        stream
                            .launch_builder(&fs)
                            .arg(&pp)
                            .arg(&(nz as i32))
                            .arg(&(M * N))
                            .arg(&(M as i32))
                            .arg(&(N as i32))
                            .arg(&ybp)
                            .launch(LaunchConfig {
                                grid_dim: (((M * N) as u32).div_ceil(256), 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                            .expect("launch sumz");
                    }
                }
            };
            let us = time_us(&stream, &mut run);
            let mut got = vec![0u16; M * N];
            stream.memcpy_dtoh(&d_yb, &mut got).unwrap();
            out_c.push((threads * 1000000 + bk * 1000 + stages, bm, nz, us, got));
        }
    }

    let mut ref_a = vec![0u16; M * N];
    stream.memcpy_dtoh(&d_ya, &mut ref_a).unwrap();
    stream.synchronize().unwrap();
    eprintln!(
        "[fam] N={N} K={K} m={M}: A 现役 dense g32 {us_a:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%)",
        bytes / (us_a * 1e-6) / 1e9,
        bytes / (us_a * 1e-6) / 936e9 * 100.0
    );
    for (nt, us, got) in &out_b {
        let diff = ref_a.iter().zip(got.iter()).filter(|(a, b)| a != b).count();
        let worst = ref_a
            .iter()
            .zip(got.iter())
            .filter(|(a, b)| a != b)
            .map(|(a, b)| {
                (half::f16::from_bits(*a).to_f32() - half::f16::from_bits(*b).to_f32()).abs()
            })
            .fold(0.0f32, f32::max);
        eprintln!(
            "[fam]   B 家族 NT={nt}: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%) · 对 A 不同 {diff}/{} max|Δ| {worst:.3e}",
            bytes / (us * 1e-6) / 1e9,
            bytes / (us * 1e-6) / 936e9 * 100.0,
            M * N
        );
        assert_eq!(
            diff, 0,
            "家族 body 必须与现役 dense g32 逐字节同（NT={nt}）"
        );
    }
    for (thr, bm, nz, us, got) in &out_c {
        let diff = ref_a.iter().zip(got.iter()).filter(|(a, b)| a != b).count();
        let worst = ref_a
            .iter()
            .zip(got.iter())
            .filter(|(a, b)| a != b)
            .map(|(a, b)| {
                (half::f16::from_bits(*a).to_f32() - half::f16::from_bits(*b).to_f32()).abs()
            })
            .fold(0.0f32, f32::max);
        eprintln!(
            "[fam]   C T={} BK={} S={} BM={bm} nz={nz}: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%) · 对 A 不同 {diff}/{} max|Δ| {worst:.3e}",
            thr / 1000000, (thr / 1000) % 1000, thr % 1000,
            bytes / (us * 1e-6) / 1e9,
            bytes / (us * 1e-6) / 936e9 * 100.0,
            M * N
        );
        if *nz == 1 {
            assert_eq!(diff, 0, "nz=1 必须逐字节同（T={thr}）");
        }
    }
}

/// **小矩阵臂：gate⊕up 两矩阵单发 + swiglu**（2026-12-13，S1'）
/// 生产形状：shared expert gate/up 各 512 行 × 2048；m=5。
/// 参照链 = 现役 dense g32 两发（写进 [m, 2*rows] 的 gate/up 两半）+ `silu_and_mul_merged` 一发。
#[test]
fn gu2_family_vs_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    const ROWS: usize = 512;
    const K: usize = 2048;
    const M: usize = 5;
    let groups = K / 32;

    let mut d_x = unsafe { stream.alloc::<u16>(M * K) }.unwrap();
    let mut d_wg = unsafe { stream.alloc::<u8>(ROWS * (K / 2)) }.unwrap();
    let mut d_wu = unsafe { stream.alloc::<u8>(ROWS * (K / 2)) }.unwrap();
    let mut d_sg = unsafe { stream.alloc::<u16>(ROWS * groups) }.unwrap();
    let mut d_su = unsafe { stream.alloc::<u16>(ROWS * groups) }.unwrap();
    let mut d_zg = unsafe { stream.alloc::<u32>(ROWS.div_ceil(8) * groups) }.unwrap();
    let mut d_zu = unsafe { stream.alloc::<u32>(ROWS.div_ceil(8) * groups) }.unwrap();
    let mut d_gbuf = unsafe { stream.alloc::<u16>(M * ROWS) }.unwrap();
    let mut d_ubuf = unsafe { stream.alloc::<u16>(M * ROWS) }.unwrap();
    let mut d_ref = unsafe { stream.alloc::<u16>(M * ROWS) }.unwrap();
    let mut d_out = unsafe { stream.alloc::<u16>(M * ROWS) }.unwrap();
    let mut d_part = unsafe { stream.alloc::<f32>(2 * 8 * M * ROWS) }.unwrap();

    let wgen = |seed: u64| -> Vec<u8> {
        let mut x = seed | 1;
        (0..ROWS * (K / 2))
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x & 0xFF) as u8
            })
            .collect()
    };
    let sgen = |seed: usize| -> Vec<u16> {
        (0..ROWS * groups)
            .map(|i| half::f16::from_f32(0.002 + ((i + seed) % 31) as f32 * 0.0009).to_bits())
            .collect()
    };
    let zgen = |seed: usize| -> Vec<u32> {
        (0..ROWS.div_ceil(8) * groups)
            .map(|i| ((i * 2654435761usize + seed) & 0xFFFF_FFFF) as u32)
            .collect()
    };
    let x: Vec<u16> = (0..M * K)
        .map(|i| half::f16::from_f32(((i % 83) as f32 / 83.0) - 0.5).to_bits())
        .collect();
    stream.memcpy_htod(&wgen(0x1234), &mut d_wg).unwrap();
    stream.memcpy_htod(&wgen(0x9E37), &mut d_wu).unwrap();
    stream.memcpy_htod(&sgen(0), &mut d_sg).unwrap();
    stream.memcpy_htod(&sgen(7), &mut d_su).unwrap();
    stream.memcpy_htod(&zgen(0), &mut d_zg).unwrap();
    stream.memcpy_htod(&zgen(11), &mut d_zu).unwrap();
    stream.memcpy_htod(&x, &mut d_x).unwrap();

    let (xp, _) = d_x.device_ptr(&stream);
    let (wgp, _) = d_wg.device_ptr(&stream);
    let (wup, _) = d_wu.device_ptr(&stream);
    let (sgp, _) = d_sg.device_ptr(&stream);
    let (sup, _) = d_su.device_ptr(&stream);
    let (zgp, _) = d_zg.device_ptr(&stream);
    let (zup, _) = d_zu.device_ptr(&stream);
    let (mb, _) = d_gbuf.device_ptr(&stream);
    let (ub, _) = d_ubuf.device_ptr(&stream);
    let (rp, _) = d_ref.device_ptr(&stream);
    let (op, _) = d_out.device_ptr(&stream);
    let (pp, _) = d_part.device_ptr(&stream);

    // 参照链：dense g32 ×2（写进 merge 的两半）+ silu_and_mul_merged
    let fd = compile_defs(&ctx, SRC_V2, ENTRY_DENSE2, &[]);
    let fs = compile_defs(&ctx, SRC_SILU, ENTRY_SILU, &[]);
    let gx = (ROWS / 32) as u32;
    let launch_ref = || unsafe {
        stream
            .launch_builder(&fd)
            .arg(&xp)
            .arg(&wgp)
            .arg(&sgp)
            .arg(&zgp)
            .arg(&(M as i32))
            .arg(&(ROWS as i32))
            .arg(&(K as i32))
            .arg(&(groups as i32))
            .arg(&mb)
            .launch(LaunchConfig {
                grid_dim: (gx, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("ref g");
        stream
            .launch_builder(&fd)
            .arg(&xp)
            .arg(&wup)
            .arg(&sup)
            .arg(&zup)
            .arg(&(M as i32))
            .arg(&(ROWS as i32))
            .arg(&(K as i32))
            .arg(&(groups as i32))
            .arg(&ub)
            .launch(LaunchConfig {
                grid_dim: (gx, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("ref u");
        stream
            .launch_builder(&fs)
            .arg(&mb)
            .arg(&ub)
            .arg(&((M * ROWS) as u64))
            .arg(&rp)
            .launch(LaunchConfig {
                grid_dim: (((M * ROWS / 2) as u32).div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("ref silu");
    };
    let _ = launch_ref;

    // 合并 bank（生产 `gate_up_proj [2I,H]`）：gate 行 [0,I)、up 行 [I,2I)
    let mut d_merge2 = unsafe { stream.alloc::<u16>(M * 2 * ROWS) }.unwrap();
    let mut d_wm = unsafe { stream.alloc::<u8>(2 * ROWS * (K / 2)) }.unwrap();
    let mut d_sm = unsafe { stream.alloc::<u16>(2 * ROWS * groups) }.unwrap();
    let mut d_zm = unsafe { stream.alloc::<u32>((2 * ROWS).div_ceil(8) * groups) }.unwrap();
    let (mp2, _) = d_merge2.device_ptr(&stream);
    let (wmp, _) = d_wm.device_ptr(&stream);
    let (smp, _) = d_sm.device_ptr(&stream);
    let (zmp, _) = d_zm.device_ptr(&stream);
    let mut wm = wgen(0x1234);
    wm.extend(wgen(0x9E37));
    stream.memcpy_htod(&wm, &mut d_wm).unwrap();
    let sm2: Vec<u16> = (0..2 * ROWS * groups)
        .map(|i| half::f16::from_f32(0.002 + (i % 31) as f32 * 0.0009).to_bits())
        .collect();
    let zm2: Vec<u32> = (0..(2 * ROWS).div_ceil(8) * groups)
        .map(|i| ((i * 2654435761usize) & 0xFFFF_FFFF) as u32)
        .collect();
    stream.memcpy_htod(&sm2, &mut d_sm).unwrap();
    stream.memcpy_htod(&zm2, &mut d_zm).unwrap();

    let fsm = compile_defs(&ctx, SRC_SILU, ENTRY_SILU_M, &[]);
    let gx2 = ((2 * ROWS) / 32) as u32;
    let mut prod_us = f64::MAX;
    for nz in [1usize, 2, 4] {
        let mut run = || unsafe {
            stream
                .launch_builder(&fd)
                .arg(&xp)
                .arg(&wmp)
                .arg(&smp)
                .arg(&zmp)
                .arg(&(M as i32))
                .arg(&((2 * ROWS) as i32))
                .arg(&(K as i32))
                .arg(&(groups as i32))
                .arg(&mp2)
                .launch(LaunchConfig {
                    grid_dim: (gx2, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("prod gemm");
            stream
                .launch_builder(&fsm)
                .arg(&mp2)
                .arg(&(M as u64))
                .arg(&(ROWS as u64))
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (((M * ROWS) as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("prod silu");
            let _ = nz;
        };
        let us = time_us(&stream, &mut run);
        prod_us = prod_us.min(us);
    }
    eprintln!(
        "[fam] 生产真基线（merged 1024 行 dense + silu_merged，2 发/层）最佳 {prod_us:.2} µs/层"
    );
    // 基线结果留作 gu2 的参照（同一 merged bank、同一 scale）
    let mut ref_prod = vec![0u16; M * ROWS];
    stream.memcpy_dtoh(&d_out, &mut ref_prod).unwrap();

    // B：家族 gu2 + finish
    let fg = compile_defs(&ctx, SRC_FAM, ENTRY_GU2, &["DTC_THREADS=128"]);
    let ff = compile_defs(&ctx, SRC_FAM, ENTRY_FIN, &[]);
    let mut fam_us = f64::MAX;
    for nz in [1usize, 2, 4, 8] {
        // 走 driver 的 pick：几何必须与台子手写的一致（接线面门）
        {
            let pick = owl_kernels::driver::elems::w4a16_mm_gu2_f16(M, 2 * ROWS, K, groups, nz);
            let sh = pick.shape;
            assert_eq!(sh.grid, (gx, 1, nz as u32), "gu2 driver grid 不一致");
            assert_eq!(sh.grid.0, ((2 * ROWS) / 64) as u32);
            assert_eq!(sh.block, (128, 1, 1), "gu2 driver block 不一致");
            let fp = owl_kernels::driver::elems::w4a16_mm_gu2_finish_f32(M, ROWS, nz).shape;
            assert_eq!(fp.block, (256, 1, 1), "finish block 不一致");
            assert_eq!(
                fp.grid.0,
                (((M * ROWS) as u32).div_ceil(256)),
                "finish grid 不一致"
            );
        }
        let per = (K / 128) / nz; // 核内 DTC_BK=128
        let launch_b = |stream: &Arc<cudarc::driver::CudaStream>| unsafe {
            stream
                .launch_builder(&fg)
                .arg(&xp)
                .arg(&wmp)
                .arg(&smp)
                .arg(&zmp)
                .arg(&((2 * ROWS) as i32))
                .arg(&(K as i32))
                .arg(&(groups as i32))
                .arg(&(M as i32))
                .arg(&(per as i32))
                .arg(&pp)
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, nz as u32),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("fam gu2");
            stream
                .launch_builder(&ff)
                .arg(&pp)
                .arg(&(nz as i32))
                .arg(&(M * ROWS))
                .arg(&(M as i32))
                .arg(&(ROWS as i32))
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (((M * ROWS) as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("fam fin");
        };
        let mut run = || launch_b(&stream);
        let us = time_us(&stream, &mut run);
        // 拆件：只 GEMM（不跑 finish）
        let mut run_gemm = || unsafe {
            stream
                .launch_builder(&fg)
                .arg(&xp)
                .arg(&wmp)
                .arg(&smp)
                .arg(&zmp)
                .arg(&((2 * ROWS) as i32))
                .arg(&(K as i32))
                .arg(&(groups as i32))
                .arg(&(M as i32))
                .arg(&(per as i32))
                .arg(&pp)
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, nz as u32),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("fam gu2 only");
        };
        let us_gemm = time_us(&stream, &mut run_gemm);
        let mut got = vec![0u16; M * ROWS];
        stream.memcpy_dtoh(&d_out, &mut got).unwrap();
        let rf = &ref_prod;
        let diff = rf.iter().zip(got.iter()).filter(|(a, b)| a != b).count();
        if nz == 1 && diff > 0 {
            let mut par = vec![0f32; 2 * 8 * M * ROWS];
            stream.memcpy_dtoh(&d_part, &mut par).unwrap();
            let mut base = vec![0u16; M * 2 * ROWS];
            stream.memcpy_dtoh(&d_merge2, &mut base).unwrap();
            let mut dg = 0;
            let mut du = 0;
            for t in 0..M {
                for c in 0..ROWS {
                    let g_gu2 = half::f16::from_f32(par[t * ROWS + c]).to_bits();
                    if g_gu2 != base[t * 2 * ROWS + c] {
                        dg += 1;
                    }
                    let u_gu2 = half::f16::from_f32(par[M * ROWS + t * ROWS + c]).to_bits();
                    if u_gu2 != base[t * 2 * ROWS + ROWS + c] {
                        du += 1;
                    }
                }
            }
            eprintln!(
                "[fam]   诊断 gu2 vs baseline 半区: gate 不同 {dg}/{} · up 不同 {du}/{}",
                M * ROWS,
                M * ROWS
            );
            let miss: Vec<(usize, usize)> = (0..M * ROWS)
                .filter(|&i| {
                    half::f16::from_f32(par[i]).to_bits() != base[(i / ROWS) * 2 * ROWS + i % ROWS]
                })
                .take(8)
                .map(|i| (i / ROWS, i % ROWS))
                .collect();
            eprintln!("[fam]   gate 前 8 个错点 (tok,col): {miss:?}");
            let good_cols: Vec<usize> = (0..ROWS)
                .filter(|&c| half::f16::from_f32(par[c]).to_bits() == base[c])
                .take(4)
                .collect();
            eprintln!("[fam]   tok0 里对得上的 col 样本: {good_cols:?}");
        }
        // 诊断：单独看 g / u 哪个半区错
        {
            let mut par = vec![0f32; 2 * 8 * M * ROWS];
            stream.memcpy_dtoh(&d_part, &mut par).unwrap();
            let mut rg = vec![0u16; M * ROWS];
            stream.memcpy_dtoh(&d_gbuf, &mut rg).unwrap();
            let mut ru = vec![0u16; M * ROWS];
            stream.memcpy_dtoh(&d_ubuf, &mut ru).unwrap();
            let dg = (0..M * ROWS).filter(|&i| __f16(par[i]) != rg[i]).count();
            let du = (0..M * ROWS)
                .filter(|&i| __f16(par[nz * M * ROWS + i]) != ru[i])
                .count();
            eprintln!(
                "[fam]   诊断 nz={nz}: g 半区不同 {dg}/{} · u 半区不同 {du}/{}",
                M * ROWS,
                M * ROWS
            );
            let idxs: Vec<usize> = (0..M * ROWS)
                .filter(|&i| __f16(par[i]) != rg[i])
                .take(6)
                .collect();
            for i in &idxs {
                eprintln!(
                    "[fam]     i={i} tok={} col={} par={:.6} ref={:.6}",
                    i / ROWS,
                    i % ROWS,
                    par[*i],
                    half::f16::from_bits(rg[*i]).to_f32()
                );
            }
            let cols: Vec<usize> = (0..ROWS)
                .filter(|&c| __f16(par[c]) != rg[c])
                .take(6)
                .collect();
            eprintln!("[fam]     首 token 的错列样本: {cols:?}");
        }
        let bytes = (2 * ROWS * (K / 2)) as f64;
        eprintln!(
            "[fam] gu2 nz={nz} grid=({gx},1,{nz}) [GEMM 单独 {us_gemm:6.2} · finish {:4.2}]: {us:6.2} µs ⇒ {:5.1} GB/s ({:4.1}%) · 对参照链 不同 {diff}/{} \
             （marlin 参照：2×6.79+1.15 = 14.7 µs）",
            us - us_gemm,
            bytes / (us * 1e-6) / 1e9,
            bytes / (us * 1e-6) / 936e9 * 100.0,
            M * ROWS
        );
        if nz == 1 {
            assert_eq!(diff, 0, "gu2 nz=1 必须与参照链逐字节同");
        }
        fam_us = fam_us.min(us);
    }
    eprintln!(
        "[fam] gu2 最佳 {fam_us:.2} µs / 层 ⇒ 40 层 {:.2} ms/步（marlin 0.59 ms/步）",
        fam_us * 40.0 / 1000.0
    );
}
