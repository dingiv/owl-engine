//! **GGUF 专家 GEMM 单算子台子**（W0，2026-12-13）。
//!
//! 被测：`cu/gguf/gguf_expert.cu`
//!   - grouped 档：`owl_gguf_expert_gemm_{iq4xs,q4k}`（grid.y = **槽数**）
//!   - per-entry 档：`owl_gguf_expert_gemm_entry_{iq4xs,q4k}`（grid.y = **entries**）
//!
//! 为什么要有这个台子：`llm_speedtest` 的端到端只能告诉我们"专家段 4.36 ms/步"，
//! 说不了"每发的 µs 里有多少是空 CTA、多少是行宽不足、多少是带宽"。本台子把
//! 生产形状（Qwen4 UD-IQ4_XS：gate/up = IQ4_XS rows=512 k=2048；down = Q4_K
//! rows=2048 k=512；slots=256，decode entries=8）钉在一个 harness 里，
//! 给出 **µs/发 + 有效带宽 GB/s**，并做四组对照：
//!
//!   ① 生产形状 × {grouped, entry} 两档；
//!   ② **交叉形状**（iq4xs@k512 / q4k@k2048）—— 把"格式"与"每行字节数"两个
//!      变量拆开，验证"短 k（每 warp 只读 288 B）才是慢的原因"这个假设；
//!   ③ 空槽代价：grouped 档把 slots 从 256 降到 8（= 只有活跃槽）看差多少；
//!   ④ entries 扫描 1/4/8/16/32（decode top_k 与本仓 chunk 形）。
//!
//! 权重字节是**垃圾态**（计时不需要真值）；数值正误由既有门负责：
//! `gpu_gguf_expert_gemm_matches_per_expert_dense`（逐位 0）、
//! `gpu_gguf_moe_layer_matches_cpu_reference`。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=01:00.0 \
//!   cargo test --release -p owl-kernels --features device --test gguf_expert_bench -- --nocapture
//! ```
//! （`OWL_BENCH_ARCH` 可覆盖 nvrtc 目标，缺省 `compute_86`；4080 用 `compute_89`。）

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

mod fi_support;
use fi_support::time_us_amortized_reps;

const SRC: &str = include_str!("../cu/gguf/gguf_expert.cu");
/// `gguf.cuh` 自带 `#include<stdint.h>`（nvrtc 无 host 头搜索路径）⇒ 台子写一份
/// **只把 stdint 换成 typedef 的副本** 到临时 include 目录（原文件一字不改）。
const GGUF_CUH: &str = include_str!("../cu/gguf/gguf.cuh");
const TYPES: &str = "\
typedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\n\
typedef unsigned int uint32_t;\ntypedef unsigned long long uint64_t;\n\
typedef signed char int8_t;\ntypedef short int16_t;\ntypedef int int32_t;\n\
typedef long long int64_t;\n";
const N_WARPS: usize = 4; // == family::gguf::N_WARPS

// GGML 块几何（与 `gguf.cuh` 的 static_assert 同源）
const QK_K: usize = 256;
const BYTES_Q4K: usize = 144; // 2·half + 3·QK/64 + QK/2
const BYTES_IQ4XS: usize = 136; // 2·half + 2 + QK/64 + QK/2
const BYTES_Q8_1: usize = 36; // 2·half(d,s) + 32·int8

#[derive(Clone, Copy, PartialEq)]
enum Ty {
    Iq4Xs,
    Q4K,
}

impl Ty {
    fn block_bytes(self) -> usize {
        match self {
            Ty::Iq4Xs => BYTES_IQ4XS,
            Ty::Q4K => BYTES_Q4K,
        }
    }
    fn entry_grouped(self) -> &'static str {
        match self {
            Ty::Iq4Xs => "owl_gguf_expert_gemm_iq4xs",
            Ty::Q4K => "owl_gguf_expert_gemm_q4k",
        }
    }
    fn entry_per_entry(self) -> &'static str {
        match self {
            Ty::Iq4Xs => "owl_gguf_expert_gemm_entry_iq4xs",
            Ty::Q4K => "owl_gguf_expert_gemm_entry_q4k",
        }
    }
    /// **两行/流水档**（M5-k）：同参表，grid = (rows/(n_warps*2), entries)
    fn entry2(self) -> &'static str {
        match self {
            Ty::Iq4Xs => "owl_gguf_expert_gemm_entry2_iq4xs",
            Ty::Q4K => "owl_gguf_expert_gemm_entry2_q4k",
        }
    }
    fn name(self) -> &'static str {
        match self {
            Ty::Iq4Xs => "iq4xs",
            Ty::Q4K => "q4k",
        }
    }
}

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let arch = std::env::var("OWL_BENCH_ARCH").unwrap_or_else(|_| "compute_86".into());
    let dir = format!("{}/cu/gguf", env!("CARGO_MANIFEST_DIR"));
    // ① 先写一份 "可用 nvrtc 编译" 的 `gguf.cuh` 副本（只替换 stdint.h 的行）
    let inc = std::env::temp_dir().join("owl_gguf_bench_inc");
    std::fs::create_dir_all(&inc).expect("mkdir inc");
    let patched_cuh = GGUF_CUH
        .replace("#include<stdint.h>", TYPES)
        .replace("#include <stdint.h>", TYPES);
    std::fs::write(inc.join("gguf.cuh"), patched_cuh).expect("write patched gguf.cuh");
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some(Box::leak(arch.into_boxed_str())),
        include_paths: vec![
            "/usr/local/cuda/include".into(),
            inc.to_string_lossy().into_owned(),
            dir,
        ],
        ..Default::default()
    };
    let patched = SRC
        .replace("#include<stdint.h>", TYPES)
        .replace("#include <stdint.h>", TYPES);
    let src = Box::leak(patched.into_boxed_str());
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts).expect("nvrtc gguf_expert.cu");
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

// 墙钟计时：warmup + N 发，取 3 轮最小值（全在 default stream 上串行）

/// **冷权重计时**（2026-12-16 M5-f）：每次 launch 换一组专家 ⇒ 不靠 L2 复用。
///
/// 为什么必须有：`time_us` 把**同一个 launch** 连发 100 次，而 route 只映射到
/// 8 个槽（`e % 8`）⇒ 8×590 KB ≈ 4.7 MB 全落在 40 MB L2 里 ⇒ 量到的是 **L2 带宽**，
/// 不是 HBM。engine 每层换权重（冷）却被拿来和这个数比，会造出"engine 慢 1.7×"的假象。
fn time_us_rot(
    stream: &Arc<cudarc::driver::CudaStream>,
    iters: usize,
    n_rot: usize,
    mut launch: impl FnMut(usize),
) -> f64 {
    for i in 0..10 {
        launch(i % n_rot);
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for i in 0..iters {
            launch(i % n_rot);
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    best
}

struct Case {
    tag: &'static str,
    ty: Ty,
    rows: usize,
    k: usize,
}

#[test]
fn gguf_expert_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    let f = |ty: Ty, per_entry: bool| {
        compile(
            &ctx,
            if per_entry {
                ty.entry_per_entry()
            } else {
                ty.entry_grouped()
            },
        )
    };
    let (gu_g, gu_e) = (f(Ty::Iq4Xs, false), f(Ty::Iq4Xs, true));
    let (gu_e2, dn_e2) = (
        compile(&ctx, Ty::Iq4Xs.entry2()),
        compile(&ctx, Ty::Q4K.entry2()),
    );
    let (dn_g, dn_e) = (f(Ty::Q4K, false), f(Ty::Q4K, true));

    eprintln!(
        "\n{:<28} {:>6} {:>6} {:>6} {:>9} {:>9} {:>9} {:>9} {:>8} {:>16} {:>7} {:>7}",
        "case",
        "rows",
        "k",
        "ent",
        "groupedµs",
        "entryµs",
        "entry_coldµs",
        "entry2_coldµs",
        "GB/s_cold",
        "nw2/4/8",
        "GB/s_g",
        "GB/s_e"
    );

    let cases = [
        // ① 生产形状
        Case {
            tag: "gate/up (prod)",
            ty: Ty::Iq4Xs,
            rows: 512,
            k: 2048,
        },
        Case {
            tag: "down    (prod)",
            ty: Ty::Q4K,
            rows: 2048,
            k: 512,
        },
        // ② 交叉形状（拆开"格式"与"每行字节数"）
        Case {
            tag: "cross iq4xs@k512",
            ty: Ty::Iq4Xs,
            rows: 2048,
            k: 512,
        },
        Case {
            tag: "cross q4k@k2048",
            ty: Ty::Q4K,
            rows: 512,
            k: 2048,
        },
        // ③ 长 k 参考（看带宽上限）
        Case {
            tag: "ref iq4xs@k8192",
            ty: Ty::Iq4Xs,
            rows: 512,
            k: 8192,
        },
    ];

    let slots = 256usize; // Qwen4 = 256 experts（全驻留 ⇒ 槽号 == 专家号）

    for case in &cases {
        let blocks_per_row = case.k / QK_K;
        let row_bytes = blocks_per_row * case.ty.block_bytes();
        let bank_bytes = slots * case.rows * row_bytes;
        // 垃圾权重（任意字节都是合法块位型）
        let w = vec![0xA5u8; bank_bytes];
        let mut d_w = unsafe { stream.alloc::<u8>(bank_bytes) }.unwrap();
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        let (wp, _) = d_w.device_ptr(&stream);

        let mut d_off = unsafe { stream.alloc::<f32>(slots + 1) }.unwrap();
        let mut d_route = unsafe { stream.alloc::<f32>(64) }.unwrap();
        let mut d_src = unsafe { stream.alloc::<f32>(64) }.unwrap();
        let src_row = vec![0f32; 64];
        stream.memcpy_htod(&src_row, &mut d_src).unwrap();
        let (sp, _) = d_src.device_ptr(&stream);

        let k_padded = case.k; // Qwen4 的 k 均为 32 整倍
        let xq_per_row = k_padded / 32 * BYTES_Q8_1;
        let mut d_xq = unsafe { stream.alloc::<u8>(64 * xq_per_row) }.unwrap();
        let xq = vec![0x11u8; 64 * xq_per_row];
        stream.memcpy_htod(&xq, &mut d_xq).unwrap();
        let (xp, _) = d_xq.device_ptr(&stream);

        let out_ld = case.rows;
        let d_out = unsafe { stream.alloc::<u16>(64 * out_ld) }.unwrap();
        let (yp, _) = d_out.device_ptr(&stream);

        for &entries in &[1usize, 8, 16, 32] {
            // dispatch 序：每条 entry 一个专家，专家号轮转（全驻留 ⇒ 槽号 == 专家号）
            let route: Vec<f32> = (0..entries).map(|e| (e % 8) as f32).collect();
            stream.memcpy_htod(&route, &mut d_route).unwrap();
            let (rp, _) = d_route.device_ptr(&stream);

            // grouped 档的区间表：off[slot] = 落在该槽的 entry 数前缀和
            let mut off = vec![0f32; slots + 1];
            for e in 0..entries {
                off[(e % 8) + 1] += 1.0;
            }
            for s in 1..=slots {
                off[s] += off[s - 1];
            }
            stream.memcpy_htod(&off, &mut d_off).unwrap();
            let (op, _) = d_off.device_ptr(&stream);

            let (rows_i, k_i, kp_i, ld_i) = (
                case.rows as i32,
                case.k as i32,
                k_padded as i32,
                out_ld as i32,
            );
            let (entries_i, slots_i, zero_i) = (entries as i32, slots as i32, 0i32);

            let g_grid = ((case.rows.div_ceil(N_WARPS)) as u32, slots as u32, 1);
            let e_grid = ((case.rows.div_ceil(N_WARPS)) as u32, entries as u32, 1);
            let block = (32u32, N_WARPS as u32, 1);

            let (fg, fe) = match case.ty {
                Ty::Iq4Xs => (&gu_g, &gu_e),
                Ty::Q4K => (&dn_g, &dn_e),
            };

            let t_grouped = time_us_amortized_reps(&stream, 3, 100, || unsafe {
                stream
                    .launch_builder(fg)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&sp)
                    .arg(&yp)
                    .arg(&slots_i)
                    .arg(&entries_i)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&kp_i)
                    .arg(&zero_i) // out_off
                    .arg(&ld_i) // out_ld
                    .arg(&zero_i) // gsrc
                    .launch(LaunchConfig {
                        grid_dim: g_grid,
                        block_dim: block,
                        shared_mem_bytes: 0,
                    })
                    .expect("grouped");
            });
            // **冷权重对照**：ROT 组 route 轮转覆盖整个 256 槽 bank（每组 entries 个不同专家）
            const ROT: usize = 16;
            let mut rot_dev: Vec<cudarc::driver::CudaSlice<f32>> = Vec::with_capacity(ROT);
            for r in 0..ROT {
                let v: Vec<f32> = (0..entries)
                    .map(|e| ((r * entries + e) % slots) as f32)
                    .collect();
                let mut d = unsafe { stream.alloc::<f32>(entries) }.unwrap();
                stream.memcpy_htod(&v, &mut d).unwrap();
                rot_dev.push(d);
            }
            let rot_ptrs: Vec<_> = rot_dev.iter().map(|d| d.device_ptr(&stream).0).collect();
            let t_entry_cold = time_us_rot(&stream, 100, ROT, |i| unsafe {
                stream
                    .launch_builder(fe)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&rot_ptrs[i])
                    .arg(&sp)
                    .arg(&yp)
                    .arg(&entries_i)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&kp_i)
                    .arg(&zero_i)
                    .arg(&ld_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: e_grid,
                        block_dim: block,
                        shared_mem_bytes: 0,
                    })
                    .expect("entry-cold");
            });
            // 冷档每个 entry 都是**不同专家** ⇒ 有效字节 = entries × 单专家字节
            let cold_bytes = (entries.min(slots)) * case.rows * row_bytes;
            let gbs_cold = cold_bytes as f64 / (t_entry_cold * 1e3);
            // **n_warps 扫**（2026-12-16 M5-j）：短 k（down 288 B/行）时每 warp 只有
            // 288 B 在飞 ⇒ 提高 block.y 让每 CTA 的 outstanding 读更多。核里
            // n_warps = blockDim.y 是**动态**的 ⇒ 改几何即可，不用改核。
            let mut warp_sweep: Vec<(u32, f64)> = Vec::new();
            for nw in [2u32, 4, 8] {
                let g = ((case.rows.div_ceil(nw as usize)) as u32, entries as u32, 1);
                let blk = (32u32, nw, 1);
                let t = time_us_rot(&stream, 60, ROT, |i| unsafe {
                    stream
                        .launch_builder(fe)
                        .arg(&wp)
                        .arg(&xp)
                        .arg(&rot_ptrs[i])
                        .arg(&sp)
                        .arg(&yp)
                        .arg(&entries_i)
                        .arg(&rows_i)
                        .arg(&k_i)
                        .arg(&kp_i)
                        .arg(&zero_i)
                        .arg(&ld_i)
                        .arg(&zero_i)
                        .launch(LaunchConfig {
                            grid_dim: g,
                            block_dim: blk,
                            shared_mem_bytes: 0,
                        })
                        .expect("entry-nw");
                });
                warp_sweep.push((nw, t));
            }
            // **两行/流水档冷计时**（M5-k）：grid.x 减半、每 warp 吃相邻两行
            let (fe2, e2_grid) = match case.ty {
                Ty::Iq4Xs => (
                    &gu_e2,
                    ((case.rows.div_ceil(2 * N_WARPS)) as u32, entries as u32, 1),
                ),
                Ty::Q4K => (
                    &dn_e2,
                    ((case.rows.div_ceil(2 * N_WARPS)) as u32, entries as u32, 1),
                ),
            };
            let t_entry2_cold = time_us_rot(&stream, 60, ROT, |i| unsafe {
                stream
                    .launch_builder(fe2)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&rot_ptrs[i])
                    .arg(&sp)
                    .arg(&yp)
                    .arg(&entries_i)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&kp_i)
                    .arg(&zero_i)
                    .arg(&ld_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: e2_grid,
                        block_dim: block,
                        shared_mem_bytes: 0,
                    })
                    .expect("entry2-cold");
            });
            let t_entry = time_us_amortized_reps(&stream, 3, 100, || unsafe {
                stream
                    .launch_builder(fe)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&rp)
                    .arg(&sp)
                    .arg(&yp)
                    .arg(&entries_i)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&kp_i)
                    .arg(&zero_i)
                    .arg(&ld_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: e_grid,
                        block_dim: block,
                        shared_mem_bytes: 0,
                    })
                    .expect("entry");
            });

            // 有效字节 = **触达的不同槽** × 该专家权重字节
            // （decode route = e%8 ⇒ 至多 8 个；prefill 档传 route = e%E ⇒ entries 个都不同）
            let active_bytes = entries.min(8) * case.rows * row_bytes;
            let gbs = |us: f64| active_bytes as f64 / (us * 1e3); // B/µs = GB/s
            eprintln!(
                "{:<28} {:>6} {:>6} {:>6} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.0} {:>16} {:>7.0} {:>7.0}",
                case.tag,
                case.rows,
                case.k,
                entries,
                t_grouped,
                t_entry,
                t_entry_cold,
                t_entry2_cold,
                gbs_cold,
                // 备查：n_warps 扫（2/4/8）
                format!(
                    "{:.1}/{:.1}/{:.1}",
                    warp_sweep[0].1, warp_sweep[1].1, warp_sweep[2].1
                ),
                gbs(t_grouped),
                gbs(t_entry)
            );
        }
        eprintln!(
            "  └ slot 块 {:>4} B/行 · 活跃权重 {:.1} MB(×8 entry) · bank {:.1} MB",
            row_bytes,
            8.0 * (case.rows * row_bytes) as f64 / 1e6,
            bank_bytes as f64 / 1e6
        );
        let _ = (case.ty.name(), Ty::Q4K.entry_grouped());
    }
}

/// **prefill 档专家 GEMM 台子**（2026-12-13 W3）。
///
/// 生产 prefill 的形状：`entries = T·top_k`（T=2048、top_k=8 ⇒ 16384），
/// 槽数 256，**走 grouped 档**（`entries > slots`）。每槽的 entry 连续 ⇒
/// 一列 CTA 顺序吃自己那 64 条 entry，权重行在 L1/L2 里"应该"能复用。
///
/// 输出：µs/发、折算的 **TFLOPS**（2·entries·rows·k / t）与有效权重带宽。
#[test]
fn gguf_expert_prefill_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let slots = 256usize;
    let f_iq = compile(&ctx, Ty::Iq4Xs.entry_grouped());
    let f_q4 = compile(&ctx, Ty::Q4K.entry_grouped());

    eprintln!(
        "\n{:<22}{:>6}{:>6}{:>9}{:>10}{:>9}{:>8}{:>10}",
        "case", "rows", "k", "entries", "µs/发", "GB/s(w)", "TFLOPS", "ms/步"
    );
    for &(tag, ty, rows, k) in &[
        ("gate/up (prod)", Ty::Iq4Xs, 512usize, 2048usize),
        ("down    (prod)", Ty::Q4K, 2048, 512),
    ] {
        let (be, bb) = (ty.block_bytes(), 0);
        let _ = bb;
        let row_bytes = k / QK_K
            * (if be == BYTES_IQ4XS {
                BYTES_IQ4XS
            } else {
                BYTES_Q4K
            });
        let bank_bytes = slots * rows * row_bytes;
        let w = vec![0xA5u8; bank_bytes];
        let mut d_w = unsafe { stream.alloc::<u8>(bank_bytes) }.unwrap();
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        let (wp, _) = d_w.device_ptr(&stream);
        let mut d_off = unsafe { stream.alloc::<f32>(slots + 1) }.unwrap();
        let mut d_route = unsafe { stream.alloc::<f32>(65536) }.unwrap();
        let route = vec![0f32; 65536];
        stream.memcpy_htod(&route, &mut d_route).unwrap();
        let (rp, _) = d_route.device_ptr(&stream);
        let mut d_src = unsafe { stream.alloc::<f32>(1) }.unwrap();
        let z1 = vec![0f32; 1];
        stream.memcpy_htod(&z1, &mut d_src).unwrap();
        let (sp, _) = d_src.device_ptr(&stream);
        let d_xq = unsafe { stream.alloc::<u8>(65536 * (k / 32 * BYTES_Q8_1)) }.unwrap();
        let (xp, _) = d_xq.device_ptr(&stream);
        let d_out = unsafe { stream.alloc::<u16>(65536 * rows) }.unwrap();
        let (yp, _) = d_out.device_ptr(&stream);

        for &entries in &[512usize, 2048, 16384] {
            // 均匀分布到 256 槽（= prefill 的真实形态：每槽 entries/256 条）
            let mut off = vec![0f32; slots + 1];
            for e in 0..entries {
                off[(e * slots / entries) + 1] += 1.0;
            }
            for i in 1..=slots {
                off[i] += off[i - 1];
            }
            stream.memcpy_htod(&off, &mut d_off).unwrap();
            let (op, _) = d_off.device_ptr(&stream);
            let (rows_i, k_i, ld_i) = (rows as i32, k as i32, rows as i32);
            let (entries_i, slots_i, zero_i) = (entries as i32, slots as i32, 0i32);
            let grid = ((rows.div_ceil(N_WARPS)) as u32, slots as u32, 1u32);
            let block = (32u32, N_WARPS as u32, 1u32);
            let f = if ty == Ty::Iq4Xs { &f_iq } else { &f_q4 };
            let iters = if entries >= 16384 { 5 } else { 20 };
            let us = time_us_amortized_reps(&stream, 3, iters, || unsafe {
                stream
                    .launch_builder(f)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&op)
                    .arg(&sp)
                    .arg(&yp)
                    .arg(&slots_i)
                    .arg(&entries_i)
                    .arg(&rows_i)
                    .arg(&k_i)
                    .arg(&k_i)
                    .arg(&zero_i)
                    .arg(&ld_i)
                    .arg(&zero_i)
                    .launch(LaunchConfig {
                        grid_dim: grid,
                        block_dim: block,
                        shared_mem_bytes: 0,
                    })
                    .expect("grouped prefill");
            });
            let distinct = entries.min(slots);
            let wbytes = distinct * rows * row_bytes;
            let tflops = 2.0 * (entries * rows * k) as f64 / (us * 1e6);
            let per_step = if ty == Ty::Iq4Xs { 2.0 } else { 1.0 };
            eprintln!(
                "{:<22}{:>6}{:>6}{:>9}{:>10.1}{:>9.0}{:>8.1}{:>10.2}",
                format!("{tag} [{}]", ty.name()),
                rows,
                k,
                entries,
                us,
                wbytes as f64 / (us * 1e3),
                tflops,
                us * per_step * 40.0 / 1000.0
            );
            let _ = (&rp, &route);
        }
    }
}
