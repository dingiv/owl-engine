//! **F1a 台子 + 门**（2026-12-10）：`owl_hc_combine_norm_f16`（combine4+norm 单核）
//! 对旧两发 `owl_hc_combine4_f16` → `owl_hc_norm_concat_f16` **逐字节**。
//!
//! 生产几何（Qwen4）：H=2048、hc=4、T=1（decode）/5（verify）/8。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test hc_combine_norm_gate -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/hc_fused.cu");
const H: usize = 2048;
const HC: usize = 4;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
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

fn vals(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let f = ((x % 2001) as f32 - 1000.0) / 2000.0 + (i % 7) as f32 * 0.001;
            half::f16::from_f32(f).to_bits()
        })
        .collect()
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
fn combine_norm_matches_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[f1a] device = {}", ctx.name().unwrap_or_default());

    let f_cmb = compile(&ctx, "owl_hc_combine4_f16");
    let f_norm = compile(&ctx, "owl_hc_norm_concat_f16");
    let f_new = compile(&ctx, "owl_hc_combine_norm_f16");

    for &t in &[5usize, 1usize, 8usize] {
        let plane = t * H;
        let s: Vec<Vec<u16>> = (0..HC)
            .map(|c| vals(plane, 0x1000 + c as u64 * 7))
            .collect();
        let bo = vals(plane, 0xBEEF);
        let inj = vals(HC * t, 0xCAFE);
        let alpha = vals(HC * H, 0x5150);

        let mut d_s = Vec::new();
        for c in 0..HC {
            let mut d = unsafe { stream.alloc::<u16>(plane) }.unwrap();
            stream.memcpy_htod(&s[c], &mut d).unwrap();
            d_s.push(d);
        }
        let mut d_bo = unsafe { stream.alloc::<u16>(plane) }.unwrap();
        let mut d_inj = unsafe { stream.alloc::<u16>(HC * t) }.unwrap();
        let mut d_al = unsafe { stream.alloc::<u16>(HC * H) }.unwrap();
        stream.memcpy_htod(&bo, &mut d_bo).unwrap();
        stream.memcpy_htod(&inj, &mut d_inj).unwrap();
        stream.memcpy_htod(&alpha, &mut d_al).unwrap();

        let mut d_res_o = unsafe { stream.alloc::<u16>(HC * plane) }.unwrap();
        let mut d_norm_o = unsafe { stream.alloc::<u16>(t * HC * H) }.unwrap();
        let mut d_res_n = unsafe { stream.alloc::<u16>(HC * plane) }.unwrap();
        let mut d_norm_n = unsafe { stream.alloc::<u16>(t * HC * H) }.unwrap();

        let p = |d: &cudarc::driver::CudaSlice<u16>| d.device_ptr(&stream).0;
        let (s0, s1, s2, s3) = (p(&d_s[0]), p(&d_s[1]), p(&d_s[2]), p(&d_s[3]));
        let (bop, injp, alp) = (p(&d_bo), p(&d_inj), p(&d_al));
        let (ro, no, rn, nn) = (p(&d_res_o), p(&d_norm_o), p(&d_res_n), p(&d_norm_n));
        // ⚠️ cudarc 的 `.arg(&临时值)` 会留悬垂引用（临时在语句尾就死了/被复用）
        // ⇒ 同一指针的不同偏移必须落成**具名局部变量**（本门第一次踩到）。
        // 注意：设备地址是**字节**，元素偏移要 ×2（f16）
        let base = (t * H) as u64 * 2;
        let (r1, r2, r3) = (ro + base, ro + 2 * base, ro + 3 * base);
        let (ti, hi, hci) = (t as i32, H as i32, HC as i32);
        let eps = 1e-6f32;
        let cfg_cmb = LaunchConfig {
            grid_dim: (plane.div_ceil(512) as u32, HC as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_norm = LaunchConfig {
            grid_dim: (t as u32, HC as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 32,
        };
        let cfg_new = LaunchConfig {
            grid_dim: (t as u32, HC as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 32,
        };

        let old_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_cmb)
                .arg(&s0)
                .arg(&s1)
                .arg(&s2)
                .arg(&s3)
                .arg(&bop)
                .arg(&injp)
                .arg(&ti)
                .arg(&hi)
                .arg(&hci)
                .arg(&ro)
                .launch(cfg_cmb)
                .expect("combine4");
            stream
                .launch_builder(&f_norm)
                .arg(&ro)
                .arg(&r1)
                .arg(&r2)
                .arg(&r3)
                .arg(&alp)
                .arg(&ti)
                .arg(&hi)
                .arg(&hci)
                .arg(&eps)
                .arg(&no)
                .launch(cfg_norm)
                .expect("norm_concat");
        });
        let new_us = time_us(&stream, || unsafe {
            stream
                .launch_builder(&f_new)
                .arg(&s0)
                .arg(&s1)
                .arg(&s2)
                .arg(&s3)
                .arg(&bop)
                .arg(&injp)
                .arg(&alp)
                .arg(&ti)
                .arg(&hi)
                .arg(&hci)
                .arg(&eps)
                .arg(&rn)
                .arg(&nn)
                .launch(cfg_new)
                .expect("combine_norm");
        });
        stream.synchronize().unwrap();

        let mut ro_h = vec![0u16; HC * plane];
        let mut rn_h = vec![0u16; HC * plane];
        let mut no_h = vec![0u16; t * HC * H];
        let mut nn_h = vec![0u16; t * HC * H];
        stream.memcpy_dtoh(&d_res_o, &mut ro_h).unwrap();
        stream.memcpy_dtoh(&d_res_n, &mut rn_h).unwrap();
        stream.memcpy_dtoh(&d_norm_o, &mut no_h).unwrap();
        stream.memcpy_dtoh(&d_norm_n, &mut nn_h).unwrap();
        stream.synchronize().unwrap();
        let bad_res = ro_h.iter().zip(&rn_h).filter(|(a, b)| a != b).count();
        let bad_norm = no_h.iter().zip(&nn_h).filter(|(a, b)| a != b).count();
        if t == 1 {
            let f = |v: u16| half::f16::from_bits(v).to_f32();
            for c in 0..HC {
                let rb = c * plane;
                let nb = c * H;
                let sum: f32 = (0..H)
                    .map(|i| {
                        let v = f(ro_h[rb + i]);
                        v * v
                    })
                    .sum();
                let inv = 1.0f32 / (sum / H as f32 + 1e-6).sqrt();
                let mut hit = 0usize;
                for i in 0..H {
                    let want = f(no_h[nb + i]);
                    let got = half::f16::from_f32(f(ro_h[rb + i]) * inv * (1.0 + f(alpha[nb + i])))
                        .to_f32();
                    if (want - got).abs() < 1e-3 {
                        hit += 1;
                    }
                }
                eprintln!("[f1a-ck] c={c}: 旧路自洽 {hit}/{H}");
                if c == 1 {
                    for i in (0..3).into_iter().chain(1024..1027).chain(2045..2048) {
                        eprintln!(
                            "[f1a-ck]   i={i} res={:.5} out={:.5} 比值={:.4} inv*(1+a)={:.4}",
                            f(ro_h[rb + i]),
                            f(no_h[nb + i]),
                            f(no_h[nb + i]) / f(ro_h[rb + i]),
                            inv * (1.0 + f(alpha[nb + i]))
                        );
                    }
                }
            }
            for c in 0..2 {
                let rb = c * plane;
                let nb = c * H;
                eprintln!(
                    "[f1a-dbg] c={c}: res_old={:?} res_new={:?}",
                    (0..3).map(|i| f(ro_h[rb + i])).collect::<Vec<_>>(),
                    (0..3).map(|i| f(rn_h[rb + i])).collect::<Vec<_>>()
                );
                eprintln!(
                    "[f1a-dbg] c={c}: norm_old={:?} norm_new={:?} alpha={:?}",
                    (0..3).map(|i| f(no_h[nb + i])).collect::<Vec<_>>(),
                    (0..3).map(|i| f(nn_h[nb + i])).collect::<Vec<_>>(),
                    (0..3).map(|i| f(alpha[nb + i])).collect::<Vec<_>>()
                );
            }
        }
        for c in 0..HC {
            for tt in 0..t {
                let base = tt * HC * H + c * H;
                let d = (0..H).filter(|i| no_h[base + i] != nn_h[base + i]).count();
                if d > 0 && tt == 0 {
                    // 自洽检查：用 new 的 res 反推 inv，看 new 的 normed 是不是
                    // 「自己的 res × inv × (1+α)」
                    let f = |v: u16| half::f16::from_bits(v).to_f32();
                    let sum: f32 = (0..H)
                        .map(|i| {
                            let v = f(rn_h[base + i]);
                            v * v
                        })
                        .sum();
                    let inv = 1.0f32 / (sum / H as f32 + 1e-6).sqrt();
                    let mut hit = 0usize;
                    for i in 0..H {
                        let want = f(nn_h[base + i]);
                        let got = half::f16::from_f32(
                            f(rn_h[base + i]) * inv * (1.0 + f(alpha[c * H + i])),
                        )
                        .to_f32();
                        if (want - got).abs() < 1e-3 {
                            hit += 1;
                        }
                    }
                    eprintln!("[f1a]   t={tt} c={c}: 自洽 {hit}/{H}（inv 由 new res 反推）");
                    let f = |v: u16| half::f16::from_bits(v).to_f32();
                    eprintln!(
                        "[f1a]   t={tt} c={c}: 不同 {d}/{H}  old[0..4]={:?} new[0..4]={:?}",
                        (0..4).map(|i| f(no_h[base + i])).collect::<Vec<_>>(),
                        (0..4).map(|i| f(nn_h[base + i])).collect::<Vec<_>>()
                    );
                }
            }
        }
        eprintln!(
            "[f1a] t={t}: res 不同 {bad_res}/{} · normed 不同 {bad_norm}/{} · \
             旧链 {old_us:5.2} µs → 新 {new_us:5.2} µs（每层 2 边界 ⇒ {:+.1} µs/层）",
            HC * plane,
            t * HC * H,
            (new_us - old_us) * 2.0
        );
        assert_eq!(bad_res, 0, "F1a res 与旧链不逐字节同（t={t}）");
        assert_eq!(bad_norm, 0, "F1a normed 与旧链不逐字节同（t={t}）");
    }
}
