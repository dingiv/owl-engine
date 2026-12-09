//! **`owl_hc_mix_gate_f16` 单元门 + 基准**（2026-12-08）。
//!
//! 语义（纯函数）:
//!   out[t,d] = (1/hc) · Σ_{c<hc} xn[t,c·H+d] · sigmoid(up[t,c·H+d])
//!
//! 2026-12-08 改动：①grid 从 (T,1) 改为 (T, ceil(H/512))（每 token 4~8 个 CTA，
//! 旧形态 Qwen4 decode 只有 T=5 个 CTA ⇒ 77/82 SM 空转）；②4 路 xn/up 载入
//! 改成**先并发发出再累加**（旧 `for c < hc` 是运行期界 ⇒ 4 次串行依赖载入）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --test hc_mix_gate_bench -- --nocapture`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const SRC: &str = include_str!("../cu/elems/hc_inject_f16.cu");

#[test]
fn hc_mix_gate_gate_and_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let src: &str = Box::leak(
        SRC.replace(
            "#include <cstdint>",
            "typedef unsigned int uint32_t; typedef unsigned long long uint64_t;",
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
    let f = ctx
        .load_module(ptx)
        .expect("mod")
        .load_function("owl_hc_mix_gate_f16")
        .expect("fn");

    const T: usize = 5;
    const H: usize = 2048;
    const HC: usize = 4;
    let mut xn = unsafe { stream.alloc::<u16>(T * HC * H) }.unwrap();
    let mut up = unsafe { stream.alloc::<u16>(T * HC * H) }.unwrap();
    let mut out = unsafe { stream.alloc::<u16>(T * H) }.unwrap();
    let xv: Vec<u16> = (0..T * HC * H)
        .map(|i| half::f16::from_f32(((i % 71) as f32 / 71.0) - 0.4).to_bits())
        .collect();
    let uv: Vec<u16> = (0..T * HC * H)
        .map(|i| half::f16::from_f32(((i % 53) as f32 / 53.0) - 0.3).to_bits())
        .collect();
    stream.memcpy_htod(&xv, &mut xn).unwrap();
    stream.memcpy_htod(&uv, &mut up).unwrap();
    let (xp, _) = xn.device_ptr(&stream);
    let (up_, _) = up.device_ptr(&stream);
    let (op, _) = out.device_ptr(&stream);
    let (ti, hi, hci) = (T as u64, H as u64, HC as u64);

    // 逐段版（新的生产形态）与整行版（旧形态 d0=0、单块）都要跑，且逐位相同
    for (tag, col, block) in [("列段512×4", 512usize, 128u32), ("整行(旧)", H, 128u32)] {
        let gx = (H.div_ceil(col)) as u32;
        let mut l = || unsafe {
            stream
                .launch_builder(&f)
                .arg(&xp)
                .arg(&up_)
                .arg(&ti)
                .arg(&hi)
                .arg(&hci)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, gx, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch");
        };
        for _ in 0..5 {
            l();
        }
        stream.synchronize().unwrap();
        let mut got = vec![0u16; T * H];
        stream.memcpy_dtoh(&out, &mut got).unwrap();
        // host 参考（与核同序：c 升序、sigmoid 在乘前、最后乘 1/hc）
        let mut worst = 0f32;
        for t in 0..T {
            for d in 0..H {
                let mut acc = 0f32;
                for c in 0..HC {
                    let x = half::f16::from_bits(xv[t * HC * H + c * H + d]).to_f32();
                    let u = half::f16::from_bits(uv[t * HC * H + c * H + d]).to_f32();
                    acc += x * (1.0f32 / (1.0f32 + (-u).exp()));
                }
                let want = half::f16::from_f32(acc / HC as f32).to_bits();
                let g = got[t * H + d];
                if g != want {
                    worst = worst.max(
                        (half::f16::from_bits(g).to_f32() - half::f16::from_bits(want).to_f32())
                            .abs(),
                    );
                }
            }
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..200 {
                l();
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let us = best * 1e6 / 200.0;
        let bytes = (T * HC * H * 2 * 2 + T * H * 2) as f64;
        eprintln!(
            "[hc-mix] {tag:10} grid=({T},{gx}) block={block} ⇒ {us:6.2} µs/发、{:5.1} GB/s、与 host 参考 max|Δ|={worst:.3e}",
            bytes / (us * 1e-6) / 1e9
        );
        assert!(worst <= 1e-3, "{tag}: 与 host 参考偏差 {worst}");
    }
}
