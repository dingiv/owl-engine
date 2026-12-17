//! Sliding-window chunked-prefill probe (Spark-X2.6 long-context path).
//! Host f32 reference, classic KV layout, T=576 / window=512 / hq=16 / hkv=4.
//! The point: q positions 512..575 have a window whose first 1-2 pages are
//! fully masked; the kernel must skip them without NaN and without shifting
//! the softmax.

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use owl_macros::owl_test;

const PAGE: usize = 32;
const X: usize = 8;
const NUM_HEADS: usize = 16;
const NUM_KV_HEADS: usize = 4;
const NUM_BLOCKS: usize = 18;
const T: usize = 576;
const SEQ_LEN: usize = 576;
const WINDOW: usize = 512;

fn half_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let man = (bits >> 13) & 0x3FF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp as u16) << 10) | man as u16
}
fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f32;
    if e == 0 {
        return s * m * 2f32.powi(-24);
    }
    s * (1.0 + m / 1024.0) * 2f32.powi(e - 15)
}
fn lcg(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half_bits(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 4.0)
        })
        .collect()
}

fn host_ref(q: &[u16], k: &[u16], v: &[u16], hd: usize) -> Vec<f32> {
    let mut out = vec![0f32; T * NUM_HEADS * hd];
    let kbs = NUM_KV_HEADS * hd * PAGE;
    let khs = hd * PAGE;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut qk = [0f32; SEQ_LEN];
    for t in 0..T {
        for h in 0..NUM_HEADS {
            let kvh = h / (NUM_HEADS / NUM_KV_HEADS);
            let start = if WINDOW > 0 && WINDOW <= t {
                t + 1 - WINDOW
            } else {
                0
            };
            for (b, slot) in qk.iter_mut().enumerate().take(t + 1).skip(start) {
                let pb = b / PAGE;
                let bb = b % PAGE;
                let mut s = 0f32;
                for d in 0..hd {
                    let gy = d / X;
                    let gx = d % X;
                    let kidx = pb * kbs + kvh * khs + bb * X + gy * (PAGE * X) + gx;
                    s += f16_to_f32(q[(t * NUM_HEADS + h) * hd + d]) * f16_to_f32(k[kidx]);
                }
                *slot = s * scale;
            }
            let m = qk[start..=t]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = qk[start..=t].iter().map(|&x| (x - m).exp()).sum();
            for d in 0..hd {
                let mut acc = 0f32;
                for (b, &qkb) in qk.iter().enumerate().take(t + 1).skip(start) {
                    let pb = b / PAGE;
                    let bb = b % PAGE;
                    let vidx = pb * kbs + kvh * khs + d * PAGE + bb;
                    acc += (qkb - m).exp() * f16_to_f32(v[vidx]);
                }
                out[(t * NUM_HEADS + h) * hd + d] = acc / l;
            }
        }
    }
    out
}

#[owl_test(gpu)]
fn chunked_prefill_sliding_matches_host() {
    let ctx = CudaContext::new(0).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        owl_kernels::cu_sig::cu_text(owl_kernels::ops::source(
            "vllm_chunked_prefill_paged_attn_opt_f16_hd256",
        ))
        .as_str(),
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    let m = ctx.load_module(ptx).expect("module");
    let f = m
        .load_function("vllm_chunked_prefill_paged_attn_opt_f16_hd256")
        .unwrap();
    let hd = 256usize;
    let pool = NUM_BLOCKS * NUM_KV_HEADS * hd * PAGE;
    let k = lcg(pool, 11);
    let v = lcg(pool, 22);
    let q = lcg(T * NUM_HEADS * hd, 33);
    let dev = |x: &[u16]| {
        let mut d = unsafe { stream.alloc::<u16>(x.len()) }.unwrap();
        stream.memcpy_htod(x, &mut d).unwrap();
        d
    };
    let devf = |x: &[f32]| {
        let mut d = unsafe { stream.alloc::<f32>(x.len()) }.unwrap();
        stream.memcpy_htod(x, &mut d).unwrap();
        d
    };
    let dq = dev(&q);
    let dk = dev(&k);
    let dv = dev(&v);
    let dbt = devf(&(0..NUM_BLOCKS).map(|i| i as f32).collect::<Vec<_>>());
    let dlens = devf(&[SEQ_LEN as f32]);
    let dqsl = devf(&[0f32, T as f32]);
    let dummy = devf(&[0f32]);
    let mut out = vec![0u16; T * NUM_HEADS * hd];
    let dout = dev(&out);
    let (nkv, scale, bts, ns, nqh, nqt) = (
        NUM_KV_HEADS as i32,
        1f32 / (hd as f32).sqrt(),
        1i32,
        1i32,
        NUM_HEADS as i32,
        T as i32,
    );
    let (ss, ost, sw, tnb, kbs, khs, ua, us) = (
        1f32,
        (NUM_HEADS * hd) as i32,
        WINDOW as i32,
        NUM_BLOCKS as i32,
        (NUM_KV_HEADS * hd * PAGE) as i32,
        (hd * PAGE) as i32,
        0i32,
        0i32,
    );
    let q_p = dq.device_ptr(&stream).0;
    let k_p = dk.device_ptr(&stream).0;
    let v_p = dv.device_ptr(&stream).0;
    let bt_p = dbt.device_ptr(&stream).0;
    let ln_p = dlens.device_ptr(&stream).0;
    let qsl_p = dqsl.device_ptr(&stream).0;
    let d_p = dummy.device_ptr(&stream).0;
    let o_p = dout.device_ptr(&stream).0;
    let mut b = stream.launch_builder(&f);
    b.arg(&q_p)
        .arg(&k_p)
        .arg(&v_p)
        .arg(&bt_p)
        .arg(&ln_p)
        .arg(&qsl_p)
        .arg(&d_p)
        .arg(&d_p)
        .arg(&nkv)
        .arg(&scale)
        .arg(&bts)
        .arg(&ns)
        .arg(&nqh)
        .arg(&nqt)
        .arg(&ss)
        .arg(&ost)
        .arg(&sw)
        .arg(&tnb)
        .arg(&kbs)
        .arg(&khs)
        .arg(&ua)
        .arg(&us)
        .arg(&o_p);
    let cfg = LaunchConfig {
        grid_dim: (
            (NUM_HEADS / NUM_KV_HEADS) as u32,
            NUM_KV_HEADS as u32,
            T.div_ceil(256) as u32,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: (64 + 2 * hd * PAGE * 2) as u32,
    };
    unsafe { b.launch(cfg) }.expect("launch");
    stream.synchronize().expect("sync");
    stream.memcpy_dtoh(&dout, &mut out).unwrap();
    let got: Vec<f32> = out.iter().map(|&x| f16_to_f32(x)).collect();
    let want = host_ref(&q, &k, &v, hd);
    let mut mx = 0f32;
    let mut at = 0usize;
    let mut sum = 0f32;
    for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
        let d = (a - b).abs();
        sum += d;
        if d > mx {
            mx = d;
            at = i;
        }
    }
    println!(
        "SLIDING hd{hd} T{T} W{WINDOW}: mean={:.3e} max={mx:.3e} @ {at}",
        sum / got.len() as f32
    );
    assert!(
        mx < 2e-2,
        "sliding chunked prefill mismatch: max {mx} @ {at}"
    );
}
