//! **算子级台子**（2026-12-10）：F6 —— `gate+up+SiLU` 单核 vs 旧三发。
//!
//! 生产几何（Qwen4-35B-A3B）：hidden=2048、moe_intermediate=512、E=256、top_k=8
//! ⇒ verify(T=5) entries=40、decode(T=1) entries=8。
//!
//! 旧链：`owl_moe_expert_gemm_w4a16_v2_f16`(gsrc, gate)
//!      + `owl_moe_expert_gemm_w4a16_v2_f16`(gsrc, up)
//!      + `owl_silu_and_mul_f16`
//! 新档：`owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16`（一发）
//!
//! 台子自带 **质量门**：旧链输出 vs 融合输出逐字节（不同 = 0 才继续）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test moe_expert_fused_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_GU: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");
const SRC_V2: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_SILU: &str = include_str!("../cu/ln/silu_and_mul.cu");

const H: usize = 2048; // hidden
const I: usize = 512; // moe intermediate
const E: usize = 256; // experts
const K: usize = 8; // top_k

fn compile_with(ctx: &Arc<CudaContext>, src: &str, entry: &str, defs: &[&str]) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            options: defs.iter().map(|d| format!("-D{d}")).collect(),
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
    compile_with(ctx, src, entry, &[])
}

fn nibbles(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xFF) as u8
        })
        .collect()
}

/// 最好一批的 µs：warm 10 + 5 批 × 每批 100 发。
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

struct Lay {
    off: Vec<f32>,
    src_row: Vec<f32>,
    /// 非空专家数（字节账用：每专家 gate+up = 2·I·H·0.5 B）
    active: usize,
}

/// **生产路由形状**（2026-12-12 修）：t 个 token × top_k=8 个**不同**专家
/// ⇒ entries = t·K 摊在 ~t·K 个专家上（每个专家 1 行）。
///
/// 旧实现把 `t` 行堆在同一个专家上（`cnt[pos/t]` ⇒ t=5 时只有 **8 个**专家、每个 5 行），
/// 权重只读 8 MB/发，比生产少 5× ⇒ 台子报 21 µs，而图内实测 46.3 µs（42 MB ⇒ 907 GB/s）。
/// 台子必须复现生产的路由分布，否则 MoE 每一项都会被误判。
fn lay(t: usize) -> Lay {
    let n = t * K;
    let mut per: Vec<Vec<usize>> = vec![Vec::new(); E];   // 专家 → token 列表
    for j in 0..t {
        for s in 0..K {
            let e = (j * K + s) % E;
            per[e].push(j);
        }
    }
    let mut off = vec![0f32; E + 1];
    let mut src_row = Vec::with_capacity(n);
    let mut acc = 0usize;
    for e in 0..E {
        off[e] = acc as f32;
        for &tok in &per[e] {
            src_row.push(tok as f32);
        }
        acc += per[e].len();
    }
    off[E] = acc as f32;
    let active = per.iter().filter(|v| !v.is_empty()).count();
    assert_eq!(acc, n, "路由条目数 {acc} ≠ t·K = {n}");
    Lay { off, src_row, active }
}

#[test]
fn gate_up_silu_kernel_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[bench] device = {}", ctx.name().unwrap_or_default());

    let groups = H / 32;
    let wg = nibbles(E * I * H / 2, 0x1111);
    let wu = nibbles(E * I * H / 2, 0x2222);
    let sg = vec![0x3A00u16; E * I * groups];
    let su = vec![0x3B00u16; E * I * groups];
    let zg = nibbles(E * I.div_ceil(8) * groups, 0x4444)
        .iter()
        .map(|&b| b as u32)
        .collect::<Vec<u32>>();
    let zu = nibbles(E * I.div_ceil(8) * groups, 0x5555)
        .iter()
        .map(|&b| b as u32)
        .collect::<Vec<u32>>();

    let mut d_wg = unsafe { stream.alloc::<u8>(wg.len()) }.unwrap();
    let mut d_wu = unsafe { stream.alloc::<u8>(wu.len()) }.unwrap();
    let mut d_sg = unsafe { stream.alloc::<u16>(sg.len()) }.unwrap();
    let mut d_su = unsafe { stream.alloc::<u16>(su.len()) }.unwrap();
    let mut d_zg = unsafe { stream.alloc::<u32>(zg.len()) }.unwrap();
    let mut d_zu = unsafe { stream.alloc::<u32>(zu.len()) }.unwrap();
    stream.memcpy_htod(&wg, &mut d_wg).unwrap();
    stream.memcpy_htod(&wu, &mut d_wu).unwrap();
    stream.memcpy_htod(&sg, &mut d_sg).unwrap();
    stream.memcpy_htod(&su, &mut d_su).unwrap();
    stream.memcpy_htod(&zg, &mut d_zg).unwrap();
    stream.memcpy_htod(&zu, &mut d_zu).unwrap();

    let f_old = compile(&ctx, SRC_V2, "owl_moe_expert_gemm_w4a16_v2_f16");
    let f_new = compile(
        &ctx,
        SRC_GU,
        "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16",
    );
    let f_silu = compile(&ctx, SRC_SILU, "owl_silu_and_mul_f16");

    for &t in &[5usize, 1usize] {
        let n = t * K;
        let l = lay(t);
        let mut d_x = unsafe { stream.alloc::<u16>(t * H) }.unwrap();
        let mut d_off = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
        let mut d_sr = unsafe { stream.alloc::<f32>(n) }.unwrap();
        let mut d_gate = unsafe { stream.alloc::<u16>(n * I) }.unwrap();
        let mut d_up = unsafe { stream.alloc::<u16>(n * I) }.unwrap();
        let mut d_act = unsafe { stream.alloc::<u16>(n * I) }.unwrap();
        let mut d_new = unsafe { stream.alloc::<u16>(n * I) }.unwrap();
        let x: Vec<u16> = (0..t * H)
            .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0) - 0.5).to_bits())
            .collect();
        stream.memcpy_htod(&x, &mut d_x).unwrap();
        stream.memcpy_htod(&l.off, &mut d_off).unwrap();
        stream.memcpy_htod(&l.src_row, &mut d_sr).unwrap();

        let (xp, _) = d_x.device_ptr(&stream);
        let (ofp, _) = d_off.device_ptr(&stream);
        let (srp, _) = d_sr.device_ptr(&stream);
        let (gp, _) = d_gate.device_ptr(&stream);
        let (up_, _) = d_up.device_ptr(&stream);
        let (ap, _) = d_act.device_ptr(&stream);
        let (np, _) = d_new.device_ptr(&stream);
        let (wgp, _) = d_wg.device_ptr(&stream);
        let (wup, _) = d_wu.device_ptr(&stream);
        let (sgp, _) = d_sg.device_ptr(&stream);
        let (sup, _) = d_su.device_ptr(&stream);
        let (zgp, _) = d_zg.device_ptr(&stream);
        let (zup, _) = d_zu.device_ptr(&stream);

        let (nn, rows_gu, cols_gu) = (n as i32, I as i32, H as i32);
        let (ggroups, ei) = (groups as i32, E as i32);
        let (si, zi) = (0i32, 1i32);
        let act_elems = (n * I) as u64;
        let cfg_gu = LaunchConfig {
            grid_dim: ((I / 32) as u32, E as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_silu = LaunchConfig {
            grid_dim: ((act_elems as usize).div_ceil(512) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        let launch_old = |f: &CudaFunction| unsafe {
            stream
                .launch_builder(f)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&gp) // row_map（scatter=0 不读）
                .arg(&srp) // src_row
                .arg(&gp) // 占位 ye（真值在下一行 args 覆盖）
                .arg(&si)
                .arg(&zi)
                .launch(cfg_gu)
                .expect("gu gate");
        };
        // ① 旧链（3 发）
        unsafe {
            stream
                .launch_builder(&f_old)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&gp)
                .arg(&srp)
                .arg(&gp)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_gu)
                .expect("gate");
            stream
                .launch_builder(&f_old)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wup)
                .arg(&sup)
                .arg(&zup)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&gp)
                .arg(&srp)
                .arg(&up_)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_gu)
                .expect("up");
            stream
                .launch_builder(&f_silu)
                .arg(&gp)
                .arg(&up_)
                .arg(&act_elems)
                .arg(&ap)
                .launch(cfg_silu)
                .expect("silu");
            // ② 新档（1 发）
            stream
                .launch_builder(&f_new)
                .arg(&xp)
                .arg(&ofp)
                .arg(&srp)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&wup)
                .arg(&sup)
                .arg(&zup)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&np)
                .launch(cfg_gu)
                .expect("fused");
            stream.synchronize().unwrap();
        }
        // 质量门
        {
            let mut va = vec![0u16; n * I];
            let mut vb = vec![0u16; n * I];
            stream.memcpy_dtoh(&d_act, &mut va).unwrap();
            stream.memcpy_dtoh(&d_new, &mut vb).unwrap();
            stream.synchronize().unwrap();
            let bad = va.iter().zip(vb.iter()).filter(|(a, b)| a != b).count();
            eprintln!("[check] t={t} 旧链 vs 融合: 不同 {bad}/{}", n * I);
            assert_eq!(bad, 0, "F6 融合核与旧链不逐字节同（t={t}）");
        }
        let _ = launch_old; // 保留签名示意（真发在下面 time_us 里）

        let old_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_old)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&gp)
                .arg(&srp)
                .arg(&gp)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_gu)
                .expect("gate");
            stream
                .launch_builder(&f_old)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wup)
                .arg(&sup)
                .arg(&zup)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&gp)
                .arg(&srp)
                .arg(&up_)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_gu)
                .expect("up");
            stream
                .launch_builder(&f_silu)
                .arg(&gp)
                .arg(&up_)
                .arg(&act_elems)
                .arg(&ap)
                .launch(cfg_silu)
                .expect("silu");
        });
        let new_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&xp)
                .arg(&ofp)
                .arg(&srp)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&wup)
                .arg(&sup)
                .arg(&zup)
                .arg(&nn)
                .arg(&rows_gu)
                .arg(&cols_gu)
                .arg(&ggroups)
                .arg(&ei)
                .arg(&np)
                .launch(cfg_gu)
                .expect("fused");
        });
        // 非零门：路由没生效（off 全 0 / 早退）时输出全 0 ⇒ 台子会量到"空转 21 µs"
        {
            let mut probe = vec![0u16; (n * I).min(4096)];
            let sub = d_new.slice(0..probe.len());
            stream.memcpy_dtoh(&sub, &mut probe).unwrap();
            let nz = probe.iter().filter(|v| **v != 0).count();
            eprintln!("[check] t={t} 输出非零 {nz}/{}（前 4 KiB）· 活跃专家 {}/{}",
                      probe.len(), l.active, E);
            assert!(nz > 0, "t={t}: 融合核输出全 0 —— off/src_row 没生效，台子会误判");
        }
        // 字节账：每活跃专家 gate+up = 2 · I · H · 0.5 B（4bit）
        let bytes = (l.active * 2 * I * H / 2) as f64;
        eprintln!(
            "[bench] t={t} entries={n}（专家 {}）: gate/up/silu {old_us:7.2} → {new_us:7.2} µs \
             [{:.0} GB/s]（每层 Δ {:+.2} µs ⇒ 40 层/步 {:+.1} µs）",
            l.active,
            bytes / (new_us * 1e-6) / 1e9,
            new_us - old_us,
            (new_us - old_us) * 40.0
        );

        // ── 编译期开关扫描（t=5）──
        if t == 5 {
            for &(tag, defs) in &[
                ("DEQ_H2 默认", &[][..]),
                ("DEQ_H2=0", &["OWL_GU2_DEQ_H2=0"][..]),
                ("MIN_CTA=2", &["GU2_MIN_CTA=2"][..]),
                ("MIN_CTA=6", &["GU2_MIN_CTA=6"][..]),
                ("A_GLOBAL=1", &["OWL_GU2_A_GLOBAL=1"][..]),
            ] {
                let f = compile_with(
                    &ctx,
                    SRC_GU,
                    "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16",
                    defs,
                );
                let us = time_us(&stream, || unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&xp)
                        .arg(&ofp)
                        .arg(&srp)
                        .arg(&wgp)
                        .arg(&sgp)
                        .arg(&zgp)
                        .arg(&wup)
                        .arg(&sup)
                        .arg(&zup)
                        .arg(&nn)
                        .arg(&rows_gu)
                        .arg(&cols_gu)
                        .arg(&ggroups)
                        .arg(&ei)
                        .arg(&np)
                        .launch(cfg_gu)
                        .expect("gu sweep");
                });
                eprintln!("[sweep] {tag:14} {us:7.2} µs");
            }
        }
    }
}
