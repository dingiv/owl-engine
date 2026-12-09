//! **MoE verify（T>1）expert gate/up 融合核 —— 单元基准**（2026-12-08）。
//!
//! 被测：`owl_moe_expert_gate_up_silu_w4a16_f16`（`cu/elems/moe_expert_gate_up_w4a16.cu`）
//! 契约：grid=(rows/32, E)、block 128、静态 smem（BK=128 时 21.5 KB）。
//!
//! 三件事分开量（报**有效带宽** = 真读的权重字节 / 设备时间，936 GB/s 定标）：
//!   1. `grid.y=256`（生产：E 个专家全发 CTA）vs 压到活跃数 D —— 量“空 CTA”成本；
//!   2. T=1（8 entries/8 专家）对照 —— 多行时核的效率；
//!   3. **BK 变体**（128 / 64 / 32）—— 同一份数据只改 tile，量占用率对带宽的影响
//!      （smem：128→21.5 KB / 64→11.6 KB / 32→7.4 KB ⇒ 2 / 4 / 6 CTA/SM）。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels --test moe_expert_gu_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// v1 生产核（参数化旋钮由 nvrtc 源码替换注入）
const SRC_V1: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16.cu");
const ENTRY: &str = "owl_moe_expert_gate_up_silu_w4a16_f16";
/// v2（单级 smem + 寄存器预取 + BK=256 整 cache line 行）
const SRC_V2: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");
const ENTRY_V2: &str = "owl_moe_expert_gate_up_silu_w4a16_v2_f16";

/// 编译期旋钮（全部通过 nvrtc 源码替换；生产头文件缺省值不变）。
#[derive(Clone, Copy, Debug)]
struct Knobs {
    bk: usize,
    nw: usize,
    stages: usize,
    stub_deq: bool,
    a_global: bool,
    warps: usize,
    v2: bool,
    v2_ag: bool,
    v2_h2: bool,
    v2_cta: usize,
    nomma: bool,
    nob: bool,
    noa: bool,
}

impl Default for Knobs {
    fn default() -> Self {
        Self {
            bk: 128,
            nw: 1,
            warps: 4,
            v2: false,
            v2_ag: false,
            v2_h2: false,
            v2_cta: 4,
            stages: 2,
            stub_deq: false,
            a_global: false,
            nomma: false,
            nob: false,
            noa: false,
        }
    }
}

fn compile_kernel(
    ctx: &Arc<CudaContext>,
    src: &'static str,
    entry: &str,
    k: Knobs,
) -> CudaFunction {
    // nvrtc 找不到 libstdc++ 头：本核只需要 uint32_t，去掉 <cstdint> 后自给
    let src: &str = Box::leak(
        src.replace("#include <cstdint>", "typedef unsigned int uint32_t;")
            .replace(
                "#define OWL_GU_BK 128",
                &format!("#define OWL_GU_BK {}", k.bk),
            )
            .replace(
                "#define OWL_GU_NW 1",
                &format!("#define OWL_GU_NW {}", k.nw),
            )
            .replace(
                "#define OWL_GU_STAGES 2",
                &format!("#define OWL_GU_STAGES {}", k.stages),
            )
            .replace(
                "#define OWL_GU_A_GLOBAL 0",
                if k.a_global {
                    "#define OWL_GU_A_GLOBAL 1"
                } else {
                    "#define OWL_GU_A_GLOBAL 0"
                },
            )
            .replace(
                "#define OWL_GU_NOMMA 0",
                if k.nomma {
                    "#define OWL_GU_NOMMA 1"
                } else {
                    "#define OWL_GU_NOMMA 0"
                },
            )
            .replace(
                "#define OWL_GU_NOB 0",
                if k.nob {
                    "#define OWL_GU_NOB 1"
                } else {
                    "#define OWL_GU_NOB 0"
                },
            )
            .replace(
                "#define GU2_MIN_CTA 4",
                &format!("#define GU2_MIN_CTA {}", k.v2_cta),
            )
            .replace(
                "#define OWL_GU2_A_GLOBAL 0",
                if k.v2_ag {
                    "#define OWL_GU2_A_GLOBAL 1"
                } else {
                    "#define OWL_GU2_A_GLOBAL 0"
                },
            )
            .replace(
                "#define OWL_GU2_DEQ_H2 0",
                if k.v2_h2 {
                    "#define OWL_GU2_DEQ_H2 1"
                } else {
                    "#define OWL_GU2_DEQ_H2 0"
                },
            )
            .replace(
                "#define OWL_GU_WARPS 4",
                &format!("#define OWL_GU_WARPS {}", k.warps),
            )
            .replace(
                "#define OWL_GU_NOA 0",
                if k.noa {
                    "#define OWL_GU_NOA 1"
                } else {
                    "#define OWL_GU_NOA 0"
                },
            )
            .replace(
                "    const int b = (int)(*p);",
                if k.stub_deq {
                    "    return 0x3c003c00u; (void)s; (void)zp; const int b = (int)(*p);"
                } else {
                    "    const int b = (int)(*p);"
                },
            )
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

#[test]
fn moe_expert_gu_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!(
        "[moe-gu] device ordinal {ord} = {}",
        ctx.name().unwrap_or_default()
    );
    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    let groups = H / 32;

    let mut d_xe = unsafe { stream.alloc::<u16>(64 * H) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
    let mut d_wg = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut d_wu = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut d_sg = unsafe { stream.alloc::<u16>(E * I * groups) }.unwrap();
    let mut d_su = unsafe { stream.alloc::<u16>(E * I * groups) }.unwrap();
    let mut d_zg = unsafe { stream.alloc::<u32>(E * (I / 8) * groups) }.unwrap();
    let mut d_zu = unsafe { stream.alloc::<u32>(E * (I / 8) * groups) }.unwrap();
    let mut d_y = unsafe { stream.alloc::<u16>(64 * I) }.unwrap();
    let mut d_src = unsafe { stream.alloc::<f32>(1) }.unwrap();

    let wg: Vec<u8> = (0..E * I * (H / 2)).map(|i| (i as u8) ^ 0x5A).collect();
    let sg: Vec<u16> = (0..E * I * groups)
        .map(|i| half::bf16::from_f32(0.01 + (i % 7) as f32 * 1e-4).to_bits())
        .collect();
    let zg: Vec<u32> = vec![0x8888_8888u32; E * (I / 8) * groups];
    let xv: Vec<u16> = (0..64 * H)
        .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0) - 0.5).to_bits())
        .collect();
    stream.memcpy_htod(&wg, &mut d_wg).unwrap();
    stream.memcpy_htod(&wg, &mut d_wu).unwrap();
    stream.memcpy_htod(&sg, &mut d_sg).unwrap();
    stream.memcpy_htod(&sg, &mut d_su).unwrap();
    stream.memcpy_htod(&zg, &mut d_zg).unwrap();
    stream.memcpy_htod(&zg, &mut d_zu).unwrap();
    stream.memcpy_htod(&xv, &mut d_xe).unwrap();

    let (xp, _) = d_xe.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wgp, _) = d_wg.device_ptr(&stream);
    let (wup, _) = d_wu.device_ptr(&stream);
    let (sgp, _) = d_sg.device_ptr(&stream);
    let (sup, _) = d_su.device_ptr(&stream);
    let (zgp, _) = d_zg.device_ptr(&stream);
    let (zup, _) = d_zu.device_ptr(&stream);
    let (yp, _) = d_y.device_ptr(&stream);
    let (srcp, _) = d_src.device_ptr(&stream);

    // 把 n 个 entry 均摊到前 d 个专家 ⇒ off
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

    eprintln!("[moe-gu] Qwen4 形状 I=512 H=2048 E=256；带宽按 936 GB/s 定标");
    if std::env::var("OWL_GU_PROFILE").ok().as_deref() == Some("1") {
        // ncu 专用：BK=128 + T=5/entries=40/D=34 的单发（grid.y=256 生产形状）
        let f = compile_kernel(
            &ctx,
            SRC_V1,
            ENTRY,
            Knobs {
                a_global: true,
                ..Default::default()
            },
        );
        set_off(&stream, 34, 40);
        let gx = (I / 32) as u32;
        let (n, e) = (40i32, E as i32);
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&op)
                .arg(&wgp)
                .arg(&sgp)
                .arg(&zgp)
                .arg(&wup)
                .arg(&sup)
                .arg(&zup)
                .arg(&n)
                .arg(&(I as i32))
                .arg(&(H as i32))
                .arg(&(groups as i32))
                .arg(&e)
                .arg(&yp)
                .launch(LaunchConfig {
                    grid_dim: (gx, e as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        }
        stream.synchronize().unwrap();
        eprintln!("[moe-gu] profile 单发完成（ncu 抓这一发）");
        return;
    }

    // ── 变体矩阵 ──────────────────────────────────────────────────
    // 目标是拆开“mma 主导 / 装载主导”：NW 翻倍同时把 mma 数与 B 字节翻倍、A 字节不变；
    // NOMMA 只抽掉张量核；NOB 只抽掉权重字节。
    let variants: &[(String, Knobs)] = &[
        ("baseline v1 BK=128".into(), Knobs::default()),
        (
            "v2 单级+预取 BK=256".into(),
            Knobs {
                v2: true,
                bk: 256,
                ..Default::default()
            },
        ),
        (
            "v2 +minCTA=5".into(),
            Knobs {
                v2: true,
                v2_cta: 5,
                ..Default::default()
            },
        ),
        (
            "v2 +minCTA=6".into(),
            Knobs {
                v2: true,
                v2_cta: 6,
                ..Default::default()
            },
        ),
        (
            "v2 +minCTA=8".into(),
            Knobs {
                v2: true,
                v2_cta: 8,
                ..Default::default()
            },
        ),
        (
            "BK=256 +A_global".into(),
            Knobs {
                bk: 256,
                a_global: true,
                ..Default::default()
            },
        ),
        (
            "BK=512 +A_global".into(),
            Knobs {
                bk: 512,
                a_global: true,
                ..Default::default()
            },
        ),
        (
            "BK=256 +A_global s3".into(),
            Knobs {
                bk: 256,
                a_global: true,
                stages: 3,
                ..Default::default()
            },
        ),
        (
            "NW=2 (BN=64) BK=128".into(),
            Knobs {
                nw: 2,
                ..Default::default()
            },
        ),
        (
            "NW=2 (BN=64) BK=64".into(),
            Knobs {
                nw: 2,
                bk: 64,
                ..Default::default()
            },
        ),
        (
            "NW=4 (BN=128) BK=64".into(),
            Knobs {
                nw: 4,
                bk: 64,
                ..Default::default()
            },
        ),
        (
            "W=8 NW=1 (BN=64)".into(),
            Knobs {
                warps: 8,
                ..Default::default()
            },
        ),
        (
            "W=4 NW=1 BK=256".into(),
            Knobs {
                bk: 256,
                ..Default::default()
            },
        ),
        (
            "NW=1 no-mma".into(),
            Knobs {
                nomma: true,
                ..Default::default()
            },
        ),
        (
            "NW=1 no-B".into(),
            Knobs {
                nob: true,
                ..Default::default()
            },
        ),
        (
            "NW=1 no-A".into(),
            Knobs {
                noa: true,
                ..Default::default()
            },
        ),
        (
            "NW=1 stub-deq".into(),
            Knobs {
                stub_deq: true,
                ..Default::default()
            },
        ),
    ];
    let mut out_by_variant: Vec<(String, Vec<u16>)> = Vec::new();
    for (label, k) in variants {
        let (src, entry) = if k.v2 {
            (SRC_V2, ENTRY_V2)
        } else {
            (SRC_V1, ENTRY)
        };
        let f = compile_kernel(&ctx, src, entry, *k);
        let bn = if k.v2 { 32 } else { 8 * k.nw * k.warps };
        let nthreads = 32 * k.warps;
        let occ = f
            .occupancy_max_active_blocks_per_multiprocessor(nthreads as u32, 0, None)
            .unwrap_or(0);
        let gx = (I / bn) as u32;
        let launch = |n: i32, e: i32| unsafe {
            let cfg = LaunchConfig {
                grid_dim: (gx, e as u32, 1),
                block_dim: (nthreads as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            if k.v2 {
                stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&wgp)
                    .arg(&sgp)
                    .arg(&zgp)
                    .arg(&wup)
                    .arg(&sup)
                    .arg(&zup)
                    .arg(&n)
                    .arg(&(I as i32))
                    .arg(&(H as i32))
                    .arg(&(groups as i32))
                    .arg(&e)
                    .arg(&srcp)
                    .arg(&0i32)
                    .arg(&yp)
                    .launch(cfg)
                    .expect("launch");
            } else {
                stream
                    .launch_builder(&f)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&wgp)
                    .arg(&sgp)
                    .arg(&zgp)
                    .arg(&wup)
                    .arg(&sup)
                    .arg(&zup)
                    .arg(&n)
                    .arg(&(I as i32))
                    .arg(&(H as i32))
                    .arg(&(groups as i32))
                    .arg(&e)
                    .arg(&yp)
                    .launch(cfg)
                    .expect("launch");
            }
        };
        let timed = |n: i32, e: i32| -> f64 {
            for _ in 0..5 {
                launch(n, e);
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..100 {
                    launch(n, e);
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best * 1e6 / 100.0
        };

        // CTA 数扫（逃生舱：看波形台阶 ⇒ 同时读出 CTA/SM 与“带宽饱和 or 延迟受限”）
        if std::env::var("OWL_GU_SWEEP").ok().as_deref() == Some("1") {
            let mut row = format!("[moe-gu] {label:22} CTA/SM={occ} | CTA 扫:");
            for d in [1usize, 4, 8, 17, 34] {
                let n = 40i32;
                set_off(&stream, d, n as usize);
                let us = timed(n, d as i32);
                row.push_str(&format!(" {d:2}E({:3}CTA) {us:6.1}µs |", d * (I / bn)));
            }
            eprintln!("{row}");
        }

        for (t, d) in [(5usize, 34usize)] {
            let n = t * 8;
            set_off(&stream, d, n);
            let us_wide = timed(n as i32, E as i32);
            let us_pack = timed(n as i32, d as i32);
            let bytes = 2.0 * d as f64 * (I * H / 2) as f64;
            let bw = bytes / (us_pack * 1e-6) / 1e9;
            eprintln!(
                "[moe-gu] {label:22} CTA/SM={occ} T={t} entries={n:2} D={d:2}: grid.y={E} {us_wide:7.2} µs | \
                 grid.y={d:2} {us_pack:7.2} µs ⇒ {bw:5.1} GB/s ({:4.1}%) | 空 CTA {:4.1}%",
                bw / 936.0 * 100.0,
                (us_wide - us_pack) / us_wide * 100.0
            );
            // 对拍：回读 y（算术保真的变体才参与；NW 变体必须逐位同基线）
            let mut got = vec![0u16; 64 * I];
            stream.memcpy_dtoh(&d_y, &mut got).unwrap();
            got.truncate(n * I);
            if !k.nomma && !k.nob && !k.stub_deq && !k.noa {
                out_by_variant.push((label.clone(), got));
            }
        }
    }
    if out_by_variant.len() >= 2 {
        let (ta, a) = &out_by_variant[0];
        for (tb, b) in out_by_variant.iter().skip(1) {
            let mut diff = 0usize;
            let mut worst = 0f32;
            for (x, y) in a.iter().zip(b.iter()) {
                if x != y {
                    diff += 1;
                    let fx = half::f16::from_bits(*x).to_f32();
                    let fy = half::f16::from_bits(*y).to_f32();
                    worst = worst.max((fx - fy).abs());
                }
            }
            eprintln!(
                "[moe-gu] 对拍 {ta} vs {tb}: 不同 {diff}/{} 元素, max|Δ|={worst:.3e}",
                a.len()
            );
            assert_eq!(
                diff, 0,
                "变体必须与基线逐位一致（同一 k 序、同一 f16 舍入）"
            );
        }
    }
}

// ============================================================================
// **dp4a 全整数探针**（2026-12-08）：学 llama.cpp MMVQ / Strata `qdot.cuh`
//
// 形态：一 warp 一行 out（o），lane 每 chunk 吃 4 字节 q（= 8 个 nibble，k=8l..8l+7），
//       两条 `dp4a`（低 nibble / 高 nibble）对 x 的**偶/奇分裂序**（x_even/x_odd，
//       装载期一次性重排）求点积；组缩放与 zp 在 f32 里事后折：
//         y[t,o] = dx_t · Σ_g s[o,g]·( Σ q·xq − zp[o,g]·Σ xq )
//       其中 Σ xq 由 `dp4a(0x01010101, xq)` 得（同一 xq，全 o 共用）。
//
// 探针只量 gate+up 两个 bank 的膨胀与点积（合成权重/激活），与 MMA 核同形状同 D。
// ============================================================================
#[test]
fn moe_expert_gu_dp4a_probe() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    const SRC: &str = r#"
#include <cuda_fp16.h>
// 一 warp 一行 out；4 warps/CTA。q: [E*rows][cols/2] 字节（lo=偶 k, hi=奇 k）
// xe/xo: 激活的偶/奇分裂序 int8 [n][cols/2]（各 4 字节=4 个 k）
extern "C" __global__ void owl_gu_dp4a_probe(
    const unsigned char* __restrict__ q0,   // gate
    const unsigned char* __restrict__ q1,   // up
    const unsigned short* __restrict__ s0,  // bf16 [E*rows][groups]
    const unsigned short* __restrict__ s1,
    const unsigned char* __restrict__ z0,   // u8 zp（探针简化）[E*rows][groups]
    const unsigned char* __restrict__ z1,
    const signed char* __restrict__ xe,     // [n][cols/2]
    const signed char* __restrict__ xo,     // [n][cols/2]
    const float* __restrict__ dx,           // [n] per-row 激活 scale
    const int* __restrict__ sumx,           // [n][groups] Σ xq（每行每组）
    const int* __restrict__ off,            // [E+1]
    int rows, int cols, int groups, int e, __half* __restrict__ y) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int ex = (int)blockIdx.y;
    const int o = (int)blockIdx.x * (blockDim.x >> 5) + warp;
    if (ex >= e || o >= rows) return;
    const int t0 = off[ex], t1 = off[ex + 1];
    if (t0 >= t1) return;
    const int chunks = cols >> 8;               // 256 k / chunk
    const size_t wrow = (size_t)ex * rows + o;
    const unsigned char* p0 = q0 + wrow * (size_t)(cols >> 1);
    const unsigned char* p1 = q1 + wrow * (size_t)(cols >> 1);
    float acc0[8], acc1[8];
    for (int t = 0; t < 8; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    const int m = t1 - t0;
    for (int c = 0; c < chunks; ++c) {
        const unsigned qv0 = *reinterpret_cast<const unsigned*>(p0 + c * 128 + lane * 4);
        const unsigned qv1 = *reinterpret_cast<const unsigned*>(p1 + c * 128 + lane * 4);
        const unsigned lo0 = qv0 & 0x0F0F0F0Fu, hi0 = (qv0 >> 4) & 0x0F0F0F0Fu;
        const unsigned lo1 = qv1 & 0x0F0F0F0Fu, hi1 = (qv1 >> 4) & 0x0F0F0F0Fu;
        // 本 chunk 覆盖 k = 256c + 8*lane .. +7 ⇒ 属于 group (256c)/32 = 8c + lane/4
        const int g = (c << 3) + (lane >> 2);
        for (int t = 0; t < 8; ++t) {
            if (t >= m) break;
            const int row = t0 + t;
            const int xe4 = *reinterpret_cast<const int*>(xe + (size_t)row * (cols >> 1) + c * 128 + lane * 4);
            const int xo4 = *reinterpret_cast<const int*>(xo + (size_t)row * (cols >> 1) + c * 128 + lane * 4);
            int d0 = __dp4a((int)lo0, xe4, 0) + __dp4a((int)hi0, xo4, 0);
            int d1 = __dp4a((int)lo1, xe4, 0) + __dp4a((int)hi1, xo4, 0);
            // 组内 8 个 k，lane/4 决定 group；warp 归约时按 lane 分组，这里先只累加裸点积
            acc0[t] += (float)d0;
            acc1[t] += (float)d1;
        }
    }
    // 简化 epilogue（探针只量主体）：warp 归约 + 写 y
    for (int t = 0; t < 8; ++t) {
        if (t >= m) break;
        float a = acc0[t], b = acc1[t];
        #pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) { a += __shfl_down_sync(0xffffffffu, a, o2); b += __shfl_down_sync(0xffffffffu, b, o2); }
        if (lane == 0) {
            const float dxt = dx[t0 + t];
            y[(size_t)(t0 + t) * rows + o] = __float2half(dxt * (a + b));
        }
    }
}
"#;
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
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
        .load_function("owl_gu_dp4a_probe")
        .expect("fn");

    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const D: usize = 34;
    const T: usize = 5;
    let groups = H / 32;
    let mut q0 = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut q1 = unsafe { stream.alloc::<u8>(E * I * (H / 2)) }.unwrap();
    let mut s0 = unsafe { stream.alloc::<u16>(E * I * groups) }.unwrap();
    let mut s1 = unsafe { stream.alloc::<u16>(E * I * groups) }.unwrap();
    let mut z0 = unsafe { stream.alloc::<u8>(E * I * groups) }.unwrap();
    let mut z1 = unsafe { stream.alloc::<u8>(E * I * groups) }.unwrap();
    let mut xe = unsafe { stream.alloc::<i8>(T * I * (H / 2)) }.unwrap();
    let mut xo = unsafe { stream.alloc::<i8>(T * I * (H / 2)) }.unwrap();
    let mut dx = unsafe { stream.alloc::<f32>(T) }.unwrap();
    let mut sumx = unsafe { stream.alloc::<i32>(T * groups) }.unwrap();
    let mut off = unsafe { stream.alloc::<i32>(E + 1) }.unwrap();
    let mut y = unsafe { stream.alloc::<u16>(T * I) }.unwrap();
    let w: Vec<u8> = (0..E * I * (H / 2)).map(|i| (i as u8) ^ 0x5A).collect();
    let sc: Vec<u16> = (0..E * I * groups)
        .map(|i| half::bf16::from_f32(0.01 + (i % 7) as f32 * 1e-4).to_bits())
        .collect();
    stream.memcpy_htod(&w, &mut q0).unwrap();
    stream.memcpy_htod(&w, &mut q1).unwrap();
    stream.memcpy_htod(&sc, &mut s0).unwrap();
    stream.memcpy_htod(&sc, &mut s1).unwrap();
    stream
        .memcpy_htod(&vec![8u8; E * I * groups], &mut z0)
        .unwrap();
    stream
        .memcpy_htod(&vec![8u8; E * I * groups], &mut z1)
        .unwrap();
    stream
        .memcpy_htod(&vec![7i8; T * I * (H / 2)], &mut xe)
        .unwrap();
    stream
        .memcpy_htod(&vec![5i8; T * I * (H / 2)], &mut xo)
        .unwrap();
    stream.memcpy_htod(&vec![0.01f32; T], &mut dx).unwrap();
    stream
        .memcpy_htod(&vec![0i32; T * groups], &mut sumx)
        .unwrap();
    let mut offv = vec![0i32; E + 1];
    for e in 0..E {
        offv[e + 1] = (e < D) as i32 * T as i32;
    }
    stream.memcpy_htod(&offv, &mut off).unwrap();
    let (qp0, _) = q0.device_ptr(&stream);
    let (qp1, _) = q1.device_ptr(&stream);
    let (sp0, _) = s0.device_ptr(&stream);
    let (sp1, _) = s1.device_ptr(&stream);
    let (zp0, _) = z0.device_ptr(&stream);
    let (zp1, _) = z1.device_ptr(&stream);
    let (xep, _) = xe.device_ptr(&stream);
    let (xop, _) = xo.device_ptr(&stream);
    let (dxp, _) = dx.device_ptr(&stream);
    let (sxp, _) = sumx.device_ptr(&stream);
    let (ofp, _) = off.device_ptr(&stream);
    let (yp, _) = y.device_ptr(&stream);
    let launch = || unsafe {
        stream
            .launch_builder(&f)
            .arg(&qp0)
            .arg(&qp1)
            .arg(&sp0)
            .arg(&sp1)
            .arg(&zp0)
            .arg(&zp1)
            .arg(&xep)
            .arg(&xop)
            .arg(&dxp)
            .arg(&sxp)
            .arg(&ofp)
            .arg(&(I as i32))
            .arg(&(H as i32))
            .arg(&(groups as i32))
            .arg(&(E as i32))
            .arg(&yp)
            .launch(LaunchConfig {
                grid_dim: ((I / 4) as u32, E as u32, 1),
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
        for _ in 0..100 {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let us = best * 1e6 / 100.0;
    let bytes = 2.0 * D as f64 * (I * H / 2) as f64;
    eprintln!(
        "[gu-dp4a] T={T} D={D}: {us:7.2} µs ⇒ {:.1} GB/s（{:.1}%）| MMA 核同形状 90 µs，DRAM 地板 {:.0} µs",
        bytes / (us * 1e-6) / 1e9,
        bytes / (us * 1e-6) / 936e9 * 100.0,
        bytes / 936e9 * 1e6
    );
}
