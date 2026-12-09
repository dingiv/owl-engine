//! **GGUF 稠密 GEMM 单算子台子**（W2，2026-12-13）。
//!
//! 被测：`cu/gguf/gguf_gemm.cu` 的 MMVQ 族（decode 生产档）：
//! `owl_gguf_gemm_{q8_0,q5k,q6k,q4k,...}` —— `grid=(ceil(n/4), m)`、`block=(32,4)`。
//!
//! 目的：把 decode 每步那 ~310 发 q8_0 + 60 发 q5k + 81 发 q6k 拆成
//! **每形状的 µs 与有效带宽**，回答两个问题：
//!   ① 哪些形状已经贴带宽墙（⇒ 只能减字节或减发射）；
//!   ② 哪些是**并行度不足**（⇒ 换调度：row-per-CTA / 宽 K / 多矩阵合一发）。
//!
//! 形状 = Qwen4 UD-IQ4_XS 实文件（40 层 × 每层清单；见 `[dense]` 输出）。
//! 权重字节 = 文件真实块几何（QK_K/QK8_0 块 + 块头），不是估算。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 \
//!   cargo test --release -p owl-kernels --features device --test gguf_dense_bench -- --nocapture
//! ```
//! `OWL_BENCH_SHAPE=<tag 子串>` 只跑匹配的形状。

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/gguf/gguf_gemm.cu");
const GGUF_CUH: &str = include_str!("../cu/gguf/gguf.cuh");
const TYPES: &str = "\
typedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\n\
typedef unsigned int uint32_t;\ntypedef unsigned long long uint64_t;\n\
typedef signed char int8_t;\ntypedef short int16_t;\ntypedef int int32_t;\n\
typedef long long int64_t;\n";

const N_WARPS: usize = 4; // == family::gguf::N_WARPS
const BYTES_Q8_1: usize = 36;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ty {
    Q8_0,
    Q5K,
    Q6K,
    Q4K,
    /// 2026-12-13 W15c：**量化档对照**用（专家就是 IQ4_XS；稠密主干不是）
    Iq4Xs,
}

impl Ty {
    /// (每块元素, 每块字节, 入口名)
    fn geom(self) -> (usize, usize, &'static str) {
        match self {
            Ty::Q8_0 => (32, 34, "owl_gguf_gemm_q8_0"),
            Ty::Q5K => (256, 176, "owl_gguf_gemm_q5k"),
            Ty::Q6K => (256, 210, "owl_gguf_gemm_q6k"),
            Ty::Q4K => (256, 144, "owl_gguf_gemm_q4k"),
            Ty::Iq4Xs => (256, 136, "owl_gguf_gemm_iq4xs"),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Ty::Q8_0 => "q8_0",
            Ty::Q5K => "q5k",
            Ty::Q6K => "q6k",
            Ty::Q4K => "q4k",
            Ty::Iq4Xs => "iq4xs",
        }
    }

    /// `owl_gguf_mmvq_body` 的模板实参（多矩阵包装核**复用同一份 body**，
    /// 靠这几行字面量保持与生产入口同实例）。
    fn inst(self) -> &'static str {
        match self {
            Ty::Q8_0 => {
                "QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1"
            }
            Ty::Q5K => "QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1",
            Ty::Q6K => "QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1",
            Ty::Q4K => "QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1",
            Ty::Iq4Xs => {
                "QK_IQ4_XS, QI_IQ4_XS, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1"
            }
        }
    }
}

/// 多矩阵包装核（追加在 `gguf_gemm.cu` 之后；**body 是同一份**，逐位同源）。
///
/// 层放 `blockIdx.z`：与「(matrix,row-tile) 展平成一维 grid.x」**CTA 数相同**
/// （核内 `row` 仍由 `blockIdx.x` 算，不需要任何表/除法解码，省一次访存）；
/// 这正是 Strata `gdn_step_commit_layers_kernel` 的做法（`blockIdx.z` = 层，
/// 基址 = `base + z·stride`，无指针表）。`gridDim.y` 留给 tile-y 轴。
fn layers_src(ty: Ty) -> String {
    format!(
        r#"
extern "C" __global__ void owl_gguf_gemm_layers_{name}(
    const void * __restrict__ weights, long long w_stride,
    const void * __restrict__ xq,
    __half * __restrict__ out, long long o_stride,
    int m, int n, int k, int k_padded, int out_off, int out_ld) {{
    const long long z = (long long) blockIdx.z;
    owl_gguf_mmvq_body<{inst}>(
        (const char *) weights + z * w_stride, xq,
        (__half *) ((char *) out + z * o_stride * (long long) sizeof(__half)),
        m, n, k, k_padded, out_off, out_ld);
}}
"#,
        name = ty.name(),
        inst = ty.inst()
    )
}

fn compile_from(ctx: &Arc<CudaContext>, body: &'static str, tag: &str, entry: &str) -> CudaFunction {
    compile_with(ctx, body, tag, entry, "")
}

fn compile_with(
    ctx: &Arc<CudaContext>,
    body: &'static str,
    tag: &str,
    entry: &str,
    extra: &str,
) -> CudaFunction {
    let arch = std::env::var("OWL_BENCH_ARCH").unwrap_or_else(|_| "compute_86".into());
    let dir = format!("{}/cu/gguf", env!("CARGO_MANIFEST_DIR"));
    let inc = std::env::temp_dir().join("owl_gguf_bench_inc");
    std::fs::create_dir_all(&inc).expect("mkdir inc");
    let patched = GGUF_CUH
        .replace("#include<stdint.h>", TYPES)
        .replace("#include <stdint.h>", TYPES);
    std::fs::write(inc.join("gguf.cuh"), patched).expect("write patched gguf.cuh");
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some(Box::leak(arch.into_boxed_str())),
        include_paths: vec![
            "/usr/local/cuda/include".into(),
            inc.to_string_lossy().into_owned(),
            dir,
        ],
        ..Default::default()
    };
    let mut patched = body
        .replace("#include<stdint.h>", TYPES)
        .replace("#include <stdint.h>", TYPES);
    patched.push_str(extra);
    let src = Box::leak(patched.into_boxed_str());
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
        .unwrap_or_else(|e| panic!("nvrtc {tag}: {e:?}"));
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

fn time_us(stream: &Arc<cudarc::driver::CudaStream>, iters: usize, mut launch: impl FnMut()) -> f64 {
    for _ in 0..10 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    best
}

#[test]
fn gguf_dense_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    // (tag, 型, out=n 行, in=k, 发/步) —— Qwen4 UD-IQ4_XS 实文件口径（40 层）
    let shapes: &[(&str, Ty, usize, usize, usize)] = &[
        // ⚠ 方向以**实文件**为准：GGML dims = (ne0=in, ne1=out) ⇒ n(out)=ne1、k=ne0
        // hc_*_up: (256, 8192) = in 256 → out 8192（短 k！）
        ("hc_up (hc_attn/ffn_up)", Ty::Q6K, 8192, 256, 80),
        ("attn_q (QSA)", Ty::Q8_0, 8192, 2048, 10),
        ("attn_output (QSA)", Ty::Q8_0, 2048, 4096, 10),
        ("ssm_out (GDN)", Ty::Q8_0, 2048, 4096, 30),
        ("shexp gate|up", Ty::Q8_0, 512, 2048, 80),
        ("shexp down", Ty::Q8_0, 2048, 512, 40),
        ("ssm_beta_alpha (GDN)", Ty::Q8_0, 64, 2048, 30),
        ("attn_qkv_gate (GDN)", Ty::Q5K, 12288, 2048, 60),
        ("attn_k|v (QSA)", Ty::Q8_0, 512, 2048, 20),
        // hc_*_down_inject: (8192, 260) = in 8192 → out 260（长 k、窄 n）
        ("hc_down_inject", Ty::Q8_0, 260, 8192, 80),
        ("lm_head output", Ty::Q6K, 248320, 2048, 1),
    ];
    let filter = std::env::var("OWL_BENCH_SHAPE").ok();
    let fns: Vec<Option<CudaFunction>> = [Ty::Q8_0, Ty::Q5K, Ty::Q6K, Ty::Q4K, Ty::Iq4Xs]
        .iter()
        .map(|t| {
            let needed = shapes.iter().any(|s| s.1 == *t);
            needed.then(|| compile_from(&ctx, SRC, "gguf_gemm.cu", t.geom().2))
        })
        .collect();
    let pick = |t: Ty| -> &CudaFunction {
        let i = match t {
            Ty::Q8_0 => 0,
            Ty::Q5K => 1,
            Ty::Q6K => 2,
            Ty::Q4K => 3,
            Ty::Iq4Xs => 4,
        };
        fns[i].as_ref().expect("fn")
    };

    eprintln!(
        "\n{:<26}{:>6}{:>7}{:>9}{:>10}{:>9}{:>9}{:>10}{:>9}{:>8}{:>8}",
        "shape", "n(out)", "k(in)", "发/步", "MMVQµs", "GB/s", "%peakh", "ms/步", "变体µs", "变体", "变体 ms"
    );
    // **量化档对照**（2026-12-13 W15c）：同 n/k 换成 IQ4_XS 的 µs 与字节 ⇒ 直接回答
    // "把稠密主干从 q8_0/q5k/q6k 换成 IQ4_XS 能省多少 decode 时间"。
    let iq_ff = if shapes.iter().any(|s| s.1 != Ty::Iq4Xs) {
        Some(compile_from(&ctx, SRC, "gguf_gemm.cu", Ty::Iq4Xs.geom().2))
    } else {
        None
    };
    let mut tot_ms = 0f64;
    for &(tag, ty, n, k, per_step) in shapes {
        if let Some(f) = &filter {
            if !tag.contains(f.as_str()) {
                continue;
            }
        }
        let (be, bb, _entry) = ty.geom();
        let row_bytes = k / be * bb;
        let wbytes = n * row_bytes;
        let w = vec![0xA5u8; wbytes];
        let mut d_w = unsafe { stream.alloc::<u8>(wbytes) }.unwrap();
        stream.memcpy_htod(&w, &mut d_w).unwrap();
        let (wp, _) = d_w.device_ptr(&stream);
        let xq_row = k / 32 * BYTES_Q8_1;
        let mut d_xq = unsafe { stream.alloc::<u8>(xq_row) }.unwrap();
        let xq = vec![0x11u8; xq_row];
        stream.memcpy_htod(&xq, &mut d_xq).unwrap();
        let (xp, _) = d_xq.device_ptr(&stream);
        let mut d_out = unsafe { stream.alloc::<u16>(n) }.unwrap();
        let (yp, _) = d_out.device_ptr(&stream);
        let (n_i, k_i) = (n as i32, k as i32);
        let (m_i, zero_i) = (1i32, 0i32);
        let grid = ((n.div_ceil(N_WARPS)) as u32, 1u32, 1u32);
        let block = (32u32, N_WARPS as u32, 1u32);
        let f = pick(ty);
        let us = time_us(&stream, 200, || unsafe {
            stream
                .launch_builder(f)
                .arg(&wp)
                .arg(&xp)
                .arg(&yp)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&k_i)
                .arg(&zero_i)
                .arg(&n_i)
                .launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: block,
                    shared_mem_bytes: 0,
                })
                .expect("gemm");
        });
        let gbs = wbytes as f64 / (us * 1e3);
        let ms = us * per_step as f64 / 1000.0;
        tot_ms += ms;
        if let Some(f) = &iq_ff {
            let i_nw = std::env::var("OWL_BENCH_NWARPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(N_WARPS);
            let ig = ((n.div_ceil(i_nw)) as u32, 1u32, 1u32);
            let (ibe, ibb, _) = Ty::Iq4Xs.geom();
            let i_row = k / ibe * ibb;
            let i_wbytes = n * i_row;
            let mut d_iw = unsafe { stream.alloc::<u8>(i_wbytes) }.unwrap();
            stream.memcpy_htod(&vec![0x5Au8; i_wbytes], &mut d_iw).unwrap();
            let (iwp, _) = d_iw.device_ptr(&stream);
            let mut d_io = unsafe { stream.alloc::<u16>(n) }.unwrap();
            let (iyp, _) = d_io.device_ptr(&stream);
            let iq_us = time_us(&stream, 200, || unsafe {
                stream
                    .launch_builder(f)
                    .arg(&iwp)
                    .arg(&xp)
                    .arg(&iyp)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&k_i)
                    .arg(&zero_i)
                    .arg(&n_i)
                    .launch(LaunchConfig {
                        grid_dim: ig,
                        block_dim: (32, i_nw as u32, 1),
                        shared_mem_bytes: 0,
                    })
                    .expect("launch iq4xs");
            });
            eprintln!(
                "     ↳ 换 IQ4_XS: {iq_us:6.2} µs/发（{:.0}→{:.0} MB/发，省 {:+.2} ms/步）",
                wbytes as f64 / 1e6,
                i_wbytes as f64 / 1e6,
                (us - iq_us) * per_step as f64 / 1000.0
            );
        }
        eprintln!(
            "{:<26}{:>6}{:>7}{:>9}{:>10.2}{:>9.0}{:>9.0}{:>10.3}{:>9.2}{:>8}{:>8.3}",
            format!("{tag} [{}]", ty.name()),
            n,
            k,
            per_step,
            us,
            gbs,
            gbs / 7.60,
            ms,
            "-",
            "-",
            ms
        );
    }
    eprintln!("合计（本表覆盖的段）: {tot_ms:.2} ms/步\n");
}

// ===========================================================================
// **40 层同形状批量台子**（2026-12-13 裁决第二步：≥520 GB/s 才接线）
//
// 问题：decode 每步把同一形状的投影发射 30~80 次（每层/每臂一发）。逐形状账
// 里 `hc_up` 302 GB/s、`shexp gate|up` 273、`hc_down_inject` 367 —— 都是
// 1.7~2.3 MB 的小形状，单发跑不出带宽。本台子只回答一件事：
// **把 40 层同形状矩阵并成一发，聚合 GB/s 能不能过 520。**
//
// 对照臂：
//   A) 40 发 `owl_gguf_gemm_<ty>`（= 生产形态，逐层一发）
//   B) 1 发 `owl_gguf_gemm_layers_<ty>`（`blockIdx.z` = 层，`w_stride`/`o_stride` 算基址）
//
// 两臂逐字节同源（同一份 `owl_gguf_mmvq_body`）⇒ 输出必须逐位相同（台子自带门）。
// 权重每层**独立缓冲**（不许别名：别名会被 L2 吃掉，量出来的 GB/s 是假的），
// 每轮用 128 MB `memset_zeros` 冲 L2（4080 L2 = 64 MB）。
//
// 跑法同上；`OWL_BENCH_LAYERS=<n>` 改层数（默认 40）。
// ===========================================================================

#[test]
fn gguf_dense_layers_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let layers = std::env::var("OWL_BENCH_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40usize);

    // (tag, 型, n(out 行), k(in), 每步发数) —— 与 `gguf_dense_bench` 同口径
    let shapes: &[(&str, Ty, usize, usize, usize)] = &[
        ("hc_up", Ty::Q6K, 8192, 256, 80),
        ("hc_down_inject", Ty::Q8_0, 260, 8192, 80),
        ("shexp gate|up", Ty::Q8_0, 512, 2048, 80),
        ("shexp down", Ty::Q8_0, 2048, 512, 40),
        ("ssm_beta_alpha", Ty::Q8_0, 64, 2048, 30),
        ("attn_qkv_gate", Ty::Q5K, 12288, 2048, 60),
        // 已经 87% 墙的形状作对照（合并应当**没有**增益）
        ("attn_q (对照)", Ty::Q8_0, 8192, 2048, 10),
    ];
    let filter = std::env::var("OWL_BENCH_SHAPE").ok();

    eprintln!(
        "\n[layers] 设备 = {}，层数 = {layers}",
        ctx.name().unwrap_or_default()
    );
    eprintln!(
        "{:<22}{:>6}{:>7}{:>8}{:>11}{:>9}{:>11}{:>9}{:>8}",
        "shape", "n(out)", "k(in)", "MB/层", "A:40发µs", "A GB/s", "B:1发µs", "B GB/s", "增益"
    );

    // L2 冲刷缓冲（≥2×L2）
    let mut d_flush = unsafe { stream.alloc::<u8>(128 << 20) }.expect("flush");
    let mut tot_a = 0f64;
    let mut tot_b = 0f64;
    let mut tot_bytes = 0f64;

    for &(tag, ty, n, k, _per_step) in shapes {
        if let Some(f) = &filter {
            if !tag.contains(f.as_str()) {
                continue;
            }
        }
        let (be, bb, entry) = ty.geom();
        let row_bytes = k / be * bb;
        let wbytes = n * row_bytes;

        let f_one = compile_from(&ctx, SRC, "gguf_gemm.cu", entry);
        let extra = layers_src(ty);
        let f_lay = compile_with(
            &ctx,
            SRC,
            "gguf_gemm.cu+layers",
            &format!("owl_gguf_gemm_layers_{}", ty.name()),
            &extra,
        );

        // 每层独立权重（独立地址 ⇒ 不会被 L2 复用成假带宽）
        let total_w = layers * wbytes;
        let w = vec![0xA5u8; total_w];
        let mut d_w = unsafe { stream.alloc::<u8>(total_w) }.expect("w");
        stream.memcpy_htod(&w, &mut d_w).expect("up w");
        let (wp, _) = d_w.device_ptr(&stream);

        let xq_row = (k / 32) * BYTES_Q8_1;
        let mut d_xq = unsafe { stream.alloc::<u8>(xq_row) }.expect("xq");
        stream
            .memcpy_htod(&vec![0x11u8; xq_row], &mut d_xq)
            .expect("up xq");
        let (xp, _) = d_xq.device_ptr(&stream);

        let mut d_out = unsafe { stream.alloc::<u16>(layers * n) }.expect("out");
        stream.memset_zeros(&mut d_out).expect("zero");
        let (yp, _) = d_out.device_ptr(&stream);

        let (n_i, k_i) = (n as i32, k as i32);
        let (m_i, zero_i) = (1i32, 0i32);
        let gx = n.div_ceil(N_WARPS) as u32;
        let w_stride = wbytes as i64;
        let o_stride = n as i64;

        // A 臂：40 发（逐层指针偏移 = 生产形态）
        let cfg_one = LaunchConfig {
            grid_dim: (gx, 1, 1),
            block_dim: (32, N_WARPS as u32, 1),
            shared_mem_bytes: 0,
        };
        let run_a = |w_off: u64, y_off: u64| unsafe {
            stream
                .launch_builder(&f_one)
                .arg(&(wp + w_off))
                .arg(&xp)
                .arg(&(yp + y_off))
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&k_i)
                .arg(&zero_i)
                .arg(&n_i)
                .launch(cfg_one)
                .expect("gemm one");
        };
        // B 臂：1 发，层在 blockIdx.z
        let cfg_lay = LaunchConfig {
            grid_dim: (gx, 1, layers as u32),
            block_dim: (32, N_WARPS as u32, 1),
            shared_mem_bytes: 0,
        };
        let run_b = || unsafe {
            stream
                .launch_builder(&f_lay)
                .arg(&wp)
                .arg(&w_stride)
                .arg(&xp)
                .arg(&yp)
                .arg(&o_stride)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&k_i)
                .arg(&zero_i)
                .arg(&n_i)
                .launch(cfg_lay)
                .expect("gemm layers");
        };

        // 逐位门：A 臂输出（逐层）== B 臂输出
        run_b();
        let y_b = stream.memcpy_dtov(&d_out).expect("d2h b");
        stream.memset_zeros(&mut d_out).expect("zero");
        for z in 0..layers {
            run_a((z * wbytes) as u64, (z * n * 2) as u64);
        }
        let y_a = stream.memcpy_dtov(&d_out).expect("d2h a");
        stream.synchronize().expect("sync");
        assert_eq!(y_a, y_b, "{tag}: 两臂输出不是逐位相同");
        assert!(y_a.iter().any(|v| *v != 0), "{tag}: 全 0（漏写）");

        // 计时：暖机 300 ms（GPU 空闲会掉到 210 MHz）→ 7 轮，每轮先冲 L2
        let mut bench = |run: &mut dyn FnMut()| -> f64 {
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_millis() < 300 {
                for _ in 0..4 {
                    run();
                }
                stream.synchronize().expect("sync");
            }
            let mut ts = Vec::new();
            for _ in 0..7 {
                stream.memset_zeros(&mut d_flush).expect("flush");
                stream.synchronize().expect("sync");
                let t = std::time::Instant::now();
                run();
                stream.synchronize().expect("sync");
                ts.push(t.elapsed().as_secs_f64() * 1e6);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ts[ts.len() / 2]
        };

        let us_a = bench(&mut || {
            for z in 0..layers {
                run_a((z * wbytes) as u64, (z * n * 2) as u64);
            }
        });
        let us_b = bench(&mut || run_b());

        let total_bytes = (layers * wbytes) as f64;
        let gbs_a = total_bytes / (us_a * 1e3);
        let gbs_b = total_bytes / (us_b * 1e3);
        tot_a += us_a / 1000.0;
        tot_b += us_b / 1000.0;
        tot_bytes += total_bytes;
        eprintln!(
            "{:<22}{:>6}{:>7}{:>8.2}{:>11.1}{:>9.0}{:>11.1}{:>9.0}{:>7.1}%",
            format!("{tag} [{}]", ty.name()),
            n,
            k,
            wbytes as f64 / 1e6,
            us_a,
            gbs_a,
            us_b,
            gbs_b,
            (gbs_b / gbs_a - 1.0) * 100.0
        );
    }

    let gb_a = tot_bytes / (tot_a * 1e6);
    let gb_b = tot_bytes / (tot_b * 1e6);
    eprintln!(
        "[layers] 聚合（{:.0} MB）：A {tot_a:.3} ms → {gb_a:.0} GB/s ｜ B {tot_b:.3} ms → {gb_b:.0} GB/s",
        tot_bytes / 1e6
    );
    if tot_bytes > 0.0 {
        eprintln!(
            "[layers] 判决：{}（接线线 = ≥520 GB/s）",
            if gb_b >= 520.0 {
                "过线 ⇒ 可写正式多矩阵核并接线"
            } else {
                "未过线 ⇒ 多矩阵一发**不够**，要换 body（marlin 级 tile / cp.async 多级）"
            }
        );
    }
}

// ===========================================================================
// **层内独立组台子**（2026-12-13 裁决第三步：可调度的组批才谈接线）
//
// 40 层同形状批量证明「body 的渐近速率 = 430~490」，但跨层组批**不可调度**
// （层是数据依赖链）。真正能并成 1 发的只有**同一层内互不依赖的矩阵**：
// 它们读同一份激活 x，彼此无依赖，只是形状/型不同。
//
// GDN 层的读 x 组（4 个，按实文件）：
//   attn_qkv_gate  q5k  12288×2048   (qkv ⊕ z 两段，out_off 分段)
//   ffn_gate_shexp q8_0   512×2048
//   ffn_up_shexp   q8_0   512×2048
//   ssm_beta_alpha q8_0    64×2048
//
// 对照臂：
//   A) 4 发/层（今天生产形态）
//   B) 1 发/层，**扁平一维 grid**：CTA 表在设备上（`cta_mat`/`cta_row`），
//      核内按型 switch（q8_0/q5k/q6k 共用 `owl_gguf_mmvq_rows_body`）
//   C) 1 发吃下 40 层（**不可调度**，只作上限参照）
//
// 判据仍是**聚合 GB/s**：B 臂 ≥520 才谈接线；同时看小形状（beta_alpha/shexp）
// 能否靠「搭 qkv 的顺风车」把 55/261 GB/s 拉到组内水平。
//
// `OWL_BENCH_LAYERS=<n>` 改层数（默认 40）。
// ===========================================================================

/// 扁平异构入口（追加在 `gguf_gemm.cu` 之后；body 同一份，逐位同源）。
const FLAT_SRC: &str = r#"
extern "C" __global__ void owl_gguf_gemm_flat(
    const void * const * w_tab, const void * const * xq_tab,
    __half * const * y_tab,
    const int * n_tab, const int * k_tab, const int * ty_tab,
    const int * cta_mat, const int * cta_row, int m) {
    const int g = (int) blockIdx.x;
    const int mi = cta_mat[g];
    const int row = cta_row[g] + (int) threadIdx.y;
    const int m_idx = (int) blockIdx.y;
    const int n = n_tab[mi], k = k_tab[mi];
    switch (ty_tab[mi]) {
        case 0:
            owl_gguf_mmvq_rows_body<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ,
                                    vec_dot_q8_0_q8_1>(
                w_tab[mi], xq_tab[mi], y_tab[mi], m, n, k, k, 0, n, row, m_idx);
            break;
        case 1:
            owl_gguf_mmvq_rows_body<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ,
                                    vec_dot_q5_K_q8_1>(
                w_tab[mi], xq_tab[mi], y_tab[mi], m, n, k, k, 0, n, row, m_idx);
            break;
        default:
            owl_gguf_mmvq_rows_body<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ,
                                    vec_dot_q6_K_q8_1>(
                w_tab[mi], xq_tab[mi], y_tab[mi], m, n, k, k, 0, n, row, m_idx);
            break;
    }
}
"#;

/// 型 id（与 `FLAT_SRC` 的 switch 一致）
fn ty_id(t: Ty) -> i32 {
    match t {
        Ty::Q8_0 => 0,
        Ty::Q5K => 1,
        Ty::Q6K => 2,
        other => panic!("flat 入口未实例化 {other:?}"),
    }
}

#[test]
fn gguf_dense_group_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let layers = std::env::var("OWL_BENCH_LAYERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40usize);

    // GDN 层「读 x」组：同一份激活、彼此无依赖
    let group: &[(&str, Ty, usize, usize)] = &[
        ("attn_qkv_gate", Ty::Q5K, 12288, 2048),
        ("ffn_gate_shexp", Ty::Q8_0, 512, 2048),
        ("ffn_up_shexp", Ty::Q8_0, 512, 2048),
        ("ssm_beta_alpha", Ty::Q8_0, 64, 2048),
    ];
    let k0 = group[0].3;
    assert!(group.iter().all(|g| g.3 == k0), "组内 k 必须相同（同一份激活）");

    let f_flat = compile_with(&ctx, SRC, "gguf_gemm.cu+flat", "owl_gguf_gemm_flat", FLAT_SRC);
    let f_one: Vec<CudaFunction> = [Ty::Q8_0, Ty::Q5K, Ty::Q6K]
        .iter()
        .map(|t| compile_from(&ctx, SRC, "gguf_gemm.cu", t.geom().2))
        .collect();
    let pick = |t: Ty| -> &CudaFunction {
        match t {
            Ty::Q8_0 => &f_one[0],
            Ty::Q5K => &f_one[1],
            Ty::Q6K => &f_one[2],
            _ => unreachable!(),
        }
    };

    // ---- 每层每矩阵一块独立权重（40 层 × 4 矩阵），指针表在 host 里攒
    let mut w_ptrs: Vec<u64> = Vec::new();
    let mut y_ptrs: Vec<u64> = Vec::new();
    let mut n_tab: Vec<i32> = Vec::new();
    let mut k_tab: Vec<i32> = Vec::new();
    let mut ty_tab: Vec<i32> = Vec::new();
    let mut keep: Vec<(cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<u16>)> = Vec::new();
    // 单层字节（只在第一层累加：`wbytes` 与层无关）
    let bytes_per_layer: usize = group
        .iter()
        .map(|&(_, ty, n, k)| {
            let (be, bb, _) = ty.geom();
            n * (k / be) * bb
        })
        .sum();
    for _ in 0..layers {
        for &(_, ty, n, k) in group {
            let (be, bb, _) = ty.geom();
            let wbytes = n * (k / be) * bb;
            let mut d_w = unsafe { stream.alloc::<u8>(wbytes) }.expect("w");
            stream
                .memcpy_htod(&vec![0xA5u8; wbytes], &mut d_w)
                .expect("up w");
            let mut d_y = unsafe { stream.alloc::<u16>(n) }.expect("y");
            stream.memset_zeros(&mut d_y).expect("zero");
            w_ptrs.push(d_w.device_ptr(&stream).0);
            y_ptrs.push(d_y.device_ptr(&stream).0);
            n_tab.push(n as i32);
            k_tab.push(k as i32);
            ty_tab.push(ty_id(ty));
            keep.push((d_w, d_y));
        }
    }
    let n_mats = w_ptrs.len();
    // 激活：组内共用一份（同一份 x），q8_1 行宽由 k 定（内容与带宽无关）
    let xq_row = (k0 / 32) * BYTES_Q8_1;
    let mut d_xq = unsafe { stream.alloc::<u8>(xq_row) }.expect("xq");
    stream
        .memcpy_htod(&vec![0x11u8; xq_row], &mut d_xq)
        .expect("up xq");
    let xp = d_xq.device_ptr(&stream).0;
    let xq_ptrs = vec![xp; n_mats];

    // ---- CTA 表：每个 CTA 一条 (matrix, row 基)，层主序 × 组内序（与 w_ptrs 同序）
    let mut cta_mat: Vec<i32> = Vec::new();
    let mut cta_row: Vec<i32> = Vec::new();
    let mut cta_begin: Vec<usize> = Vec::new();
    let mut acc = 0usize;
    for l in 0..layers {
        cta_begin.push(acc);
        for (j, &(_, _, n, _)) in group.iter().enumerate() {
            let blocks = n.div_ceil(N_WARPS);
            for b in 0..blocks {
                cta_mat.push((l * group.len() + j) as i32);
                cta_row.push((b * N_WARPS) as i32);
            }
        }
        acc += group.iter().map(|g| g.2.div_ceil(N_WARPS)).sum::<usize>();
    }
    cta_begin.push(acc);
    let total_ctas = acc;
    eprintln!(
        "\n[group] 设备 = {}，层数 = {layers}，组 = {} 矩阵/层，CTA/层 = {}，总 CTA = {total_ctas}",
        ctx.name().unwrap_or_default(),
        group.len(),
        cta_begin[1] - cta_begin[0]
    );

    let d_w_tab = stream.memcpy_stod(&w_ptrs).expect("w tab");
    let d_x_tab = stream.memcpy_stod(&xq_ptrs).expect("x tab");
    let d_y_tab = stream.memcpy_stod(&y_ptrs).expect("y tab");
    let d_n = stream.memcpy_stod(&n_tab).expect("n");
    let d_k = stream.memcpy_stod(&k_tab).expect("k");
    let d_ty = stream.memcpy_stod(&ty_tab).expect("ty");
    let d_cm = stream.memcpy_stod(&cta_mat).expect("cta mat");
    let d_cr = stream.memcpy_stod(&cta_row).expect("cta row");

    let m_i = 1i32;
    let zero_i = 0i32;
    let cfg1 = |gx: u32| LaunchConfig {
        grid_dim: (gx, 1, 1),
        block_dim: (32, N_WARPS as u32, 1),
        shared_mem_bytes: 0,
    };

    // A 臂：4 发/层
    let run_a = |w: u64, y: u64, n: i32, k: i32, ty: Ty| unsafe {
        stream
            .launch_builder(pick(ty))
            .arg(&w)
            .arg(&xp)
            .arg(&y)
            .arg(&m_i)
            .arg(&n)
            .arg(&k)
            .arg(&k)
            .arg(&zero_i)
            .arg(&n)
            .launch(cfg1((n as usize).div_ceil(N_WARPS) as u32))
            .expect("one");
    };
    let run_a_layer = |l: usize| {
        for (j, &(_, ty, n, k)) in group.iter().enumerate() {
            let i = l * group.len() + j;
            let _ = (n, k);
            run_a(w_ptrs[i], y_ptrs[i], n_tab[i], k_tab[i], ty);
        }
    };
    // B 臂：1 发/层（扁平 CTA 表切片）
    let run_b_layer = |l: usize| {
        let base = cta_begin[l] as u64;
        let cm = d_cm.device_ptr(&stream).0 + base * 4;
        let cr = d_cr.device_ptr(&stream).0 + base * 4;
        let gx = (cta_begin[l + 1] - cta_begin[l]) as u32;
        unsafe {
            stream
                .launch_builder(&f_flat)
                .arg(&d_w_tab)
                .arg(&d_x_tab)
                .arg(&d_y_tab)
                .arg(&d_n)
                .arg(&d_k)
                .arg(&d_ty)
                .arg(&cm)
                .arg(&cr)
                .arg(&m_i)
                .launch(LaunchConfig {
                    grid_dim: (gx, 1, 1),
                    block_dim: (32, N_WARPS as u32, 1),
                    shared_mem_bytes: 0,
                })
                .expect("flat layer");
        }
    };
    // C 臂：1 发吃 40 层（不可调度，仅作上限）
    let mut run_c = || unsafe {
        stream
            .launch_builder(&f_flat)
            .arg(&d_w_tab)
            .arg(&d_x_tab)
            .arg(&d_y_tab)
            .arg(&d_n)
            .arg(&d_k)
            .arg(&d_ty)
            .arg(&d_cm)
            .arg(&d_cr)
            .arg(&m_i)
            .launch(LaunchConfig {
                grid_dim: (total_ctas as u32, 1, 1),
                block_dim: (32, N_WARPS as u32, 1),
                shared_mem_bytes: 0,
            })
            .expect("flat all");
    };

    // 逐位门：A（逐矩阵）vs B（扁平）vs C（全部一发）
    let read_all = |keep: &Vec<(cudarc::driver::CudaSlice<u8>, cudarc::driver::CudaSlice<u16>)>| -> Vec<u16> {
        let mut v = Vec::new();
        for (_, d_y) in keep.iter() {
            v.extend(stream.memcpy_dtov(d_y).expect("d2h"));
        }
        v
    };
    for l in 0..layers {
        run_a_layer(l);
    }
    let y_a = read_all(&keep);
    for (_, d_y) in keep.iter_mut() {
        stream.memset_zeros(d_y).expect("zero");
    }
    for l in 0..layers {
        run_b_layer(l);
    }
    let y_b = read_all(&keep);
    for (_, d_y) in keep.iter_mut() {
        stream.memset_zeros(d_y).expect("zero");
    }
    run_c();
    let y_c = read_all(&keep);
    stream.synchronize().expect("sync");
    assert_eq!(y_a, y_b, "A(逐矩阵) vs B(扁平一发) 不是逐位相同");
    assert_eq!(y_a, y_c, "A(逐矩阵) vs C(全部一发) 不是逐位相同");
    assert!(y_a.iter().any(|v| *v != 0), "全 0（漏写）");

    // 计时（L2 冲刷 + p50）
    let mut d_flush = unsafe { stream.alloc::<u8>(128 << 20) }.expect("flush");
    let mut bench = |run: &mut dyn FnMut()| -> f64 {
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_millis() < 300 {
            run();
            stream.synchronize().expect("sync");
        }
        let mut ts = Vec::new();
        for _ in 0..7 {
            stream.memset_zeros(&mut d_flush).expect("flush");
            stream.synchronize().expect("sync");
            let t = std::time::Instant::now();
            run();
            stream.synchronize().expect("sync");
            ts.push(t.elapsed().as_secs_f64() * 1e6);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[ts.len() / 2]
    };

    let us_a = bench(&mut || {
        for l in 0..layers {
            run_a_layer(l);
        }
    });
    let us_b = bench(&mut || {
        for l in 0..layers {
            run_b_layer(l);
        }
    });
    let us_c = bench(&mut run_c);

    let total = (layers * bytes_per_layer) as f64;
    let gb = |us: f64| total / (us * 1e3);
    eprintln!(
        "[group] 字节/层 = {:.2} MB，合计 {:.2} GB",
        bytes_per_layer as f64 / 1e6,
        total / 1e9
    );
    eprintln!(
        "[group] A 4发/层×{layers}: {us_a:8.1} µs → {:3.0} GB/s（{:5.2} µs/层）",
        gb(us_a),
        us_a / layers as f64
    );
    eprintln!(
        "[group] B 1发/层×{layers}: {us_b:8.1} µs → {:3.0} GB/s（{:5.2} µs/层，{:+.1}%）",
        gb(us_b),
        us_b / layers as f64,
        (us_b / us_a - 1.0) * 100.0
    );
    eprintln!(
        "[group] C 1发×全部(不可调度): {us_c:8.1} µs → {:3.0} GB/s（{:5.2} µs/层）",
        gb(us_c),
        us_c / layers as f64
    );
    eprintln!(
        "[group] 判决：B = {:.0} GB/s {} 接线线 520（组批{}可调度）",
        gb(us_b),
        if gb(us_b) >= 520.0 { "过" } else { "未过" },
        ""
    );

    // 单形状参照（组内小矩阵能否搭顺风车）
    eprintln!("\n[group] 逐矩阵单发参照：");
    for (j, &(tag, ty, n, k)) in group.iter().enumerate() {
        let (be, bb, _) = ty.geom();
        let wbytes = n * (k / be) * bb;
        let us = bench(&mut || run_a(w_ptrs[j], y_ptrs[j], n_tab[j], k_tab[j], ty));
        eprintln!(
            "  {tag:<16} [{}] {n:>6}×{k:<5} {:>6.2} MB  {us:7.2} µs  {:4.0} GB/s",
            ty.name(),
            wbytes as f64 / 1e6,
            wbytes as f64 / (us * 1e3)
        );
    }
}
