//! **`owl_hc_norm_concat_f16` 边界/数值门（A6 排查，2026-12-15）**
//!
//! 背景：A6（单发 prefill 跨进程不确定）的 `compute-sanitizer --tool memcheck`
//! 只把 `owl_hc_norm_concat_f16` 点成"16B 读越过分配"，报的"最近分配"是
//! **2,883,584 B = 704 行 × 4096 B**，而 prefill 的 T = 706 —— 差 2 行，正好是
//! `floor(T/32)*32`。本台子用**精确 `cudaMalloc`**（不走 slab）复现：
//!   - T 取 706 / 704 / 512 三档（706 = 生产那一发；704 = memcheck 报的行数）；
//!   - 四条 stream 各一块 `[T,H]` f16（**不共享底层**）、`alpha[hc*H]`、
//!     输出 `[T, hc*H]`；
//!   - 与 CPU 参考逐元素比（rms(x)·(1+α) ⇒ 判据放宽到 f16 舍入 3e-3）；
//!   - 台子本身不断言"越界"（设备侧看不到缓冲大小），越界由**外部 memcheck** 判：
//!     `compute-sanitizer --tool memcheck ./target/release/deps/hc_norm_concat_bounds-*`
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release -p owl-kernels \
//!    --features device,arch-sm86 --test hc_norm_concat_bounds -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const H: usize = 2048;
const HC: usize = 4;
const EPS: f32 = 1e-6;

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    let src = include_str!("../cu/elems/hc_fused.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(hc_fused)");
    let module = ctx.load_module(ptx).expect("module");
    module
        .load_function("owl_hc_norm_concat_f16")
        .expect("fn(hc_norm_concat)")
}

fn pseudo(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

/// CPU 参考：每 (t,c) 行做 rms(x)·(1+α[c])（与核的 group RMSNorm 同式）。
fn cpu_reference(s: &[Vec<f32>], alpha: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * HC * H];
    for c in 0..HC {
        for row in 0..t {
            let src = &s[c][row * H..(row + 1) * H];
            let ms: f32 = src.iter().map(|v| v * v).sum::<f32>() / H as f32;
            let inv = 1.0 / (ms + EPS).sqrt();
            for col in 0..H {
                out[row * HC * H + c * H + col] = src[col] * inv * (1.0 + alpha[c * H + col]);
            }
        }
    }
    out
}

fn run_t(ctx: &Arc<CudaContext>, f: &CudaFunction, t: usize) {
    let stream = ctx.default_stream();
    let s_f = (0..HC)
        .map(|c| pseudo(0x51ed + c as u64, t * H))
        .collect::<Vec<_>>();
    let alpha_f = pseudo(0xa1fa, HC * H);
    let s_h: Vec<Vec<u16>> = s_f
        .iter()
        .map(|v| {
            v.iter()
                .map(|x| half::f16::from_f32(*x).to_bits())
                .collect()
        })
        .collect();
    let alpha_h: Vec<u16> = alpha_f
        .iter()
        .map(|x| half::f16::from_f32(*x * 0.1).to_bits())
        .collect();

    // **精确分配**：四条 stream 各自一块，输出一块（没有任何共享/slab）。
    let devs: Vec<_> = s_h
        .iter()
        .map(|v| {
            let mut d = unsafe { stream.alloc::<u16>(t * H) }.expect("alloc s");
            stream.memcpy_htod(v, &mut d).expect("htod s");
            d
        })
        .collect();
    let mut da = unsafe { stream.alloc::<u16>(HC * H) }.expect("alloc alpha");
    stream.memcpy_htod(&alpha_h, &mut da).expect("htod alpha");
    let mut dout = unsafe { stream.alloc::<u16>(t * HC * H) }.expect("alloc out");
    // 输出先毒化：核只写到 `[t, hc*H)`，毒值残留会被下面抓住。
    stream.memset_zeros(&mut dout).expect("memset out");

    let (p0, _) = devs[0].device_ptr(&stream);
    let (p1, _) = devs[1].device_ptr(&stream);
    let (p2, _) = devs[2].device_ptr(&stream);
    let (p3, _) = devs[3].device_ptr(&stream);
    let (pa, _) = da.device_ptr(&stream);
    let (po, _) = dout.device_ptr(&stream);
    unsafe {
        stream
            .launch_builder(f)
            .arg(&p0)
            .arg(&p1)
            .arg(&p2)
            .arg(&p3)
            .arg(&pa)
            .arg(&(t as i32))
            .arg(&(H as i32))
            .arg(&(HC as i32))
            .arg(&EPS)
            .arg(&po)
            .launch(LaunchConfig {
                grid_dim: (t as u32, HC as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: (256 / 32 * 4) as u32,
            })
            .expect("launch hc_norm_concat");
    }
    stream.synchronize().expect("sync");

    let mut got = vec![0u16; t * HC * H];
    stream.memcpy_dtoh(&dout, &mut got).expect("dtoh");
    let got_f: Vec<f32> = got
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    // alpha 用 f16 版参与参考（与设备输入一致）
    let alpha_used: Vec<f32> = alpha_h
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    let want = cpu_reference(&s_f, &alpha_used, t);
    let maxdiff = got_f
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let zeros = got.iter().filter(|&&b| b == 0).count();
    eprintln!(
        "[hc-norm] T={t} max|Δ|={maxdiff:.3e} 零元素={zeros}/{}",
        t * HC * H
    );
    assert!(
        maxdiff <= 3e-3,
        "T={t}: 与 CPU 参考差 {maxdiff:.3e}（> 3e-3）⇒ 行跨距/边界可疑"
    );
    assert_eq!(zeros, 0, "T={t}: 输出有 {zeros} 个零元素（未被写满）");
}

#[test]
fn hc_norm_concat_bounds_and_numerics() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let f = compile(&ctx);
    for t in [706usize, 704, 512, 1] {
        run_t(&ctx, &f, t);
    }
}
