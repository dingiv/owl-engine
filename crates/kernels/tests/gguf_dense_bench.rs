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

#[derive(Clone, Copy, PartialEq)]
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
}

fn compile_from(ctx: &Arc<CudaContext>, body: &'static str, tag: &str, entry: &str) -> CudaFunction {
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
    let src = Box::leak(
        body.replace("#include<stdint.h>", TYPES)
            .replace("#include <stdint.h>", TYPES)
            .into_boxed_str(),
    );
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
