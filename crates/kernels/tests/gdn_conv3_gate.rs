//! **F8a 门**（2026-12-10）：`owl_gdn_conv3_f16`（q|k|v 三段 conv 单发）
//! 对旧链 `owl_gdn_conv_l2_f16`(q) + `owl_gdn_conv_l2_f16`(k) + `owl_gdn_conv_fwd_f16`(v)
//! **逐字节**（含三段 conv state 写回）。
//!
//! 生产几何（Qwen4）：nk=16 / kd=128 / nv=32 / vd=128、tokens=5、batch=1、
//! x 行宽 stride = 2·kd + vd = 384（qkv 拼接）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test gdn_conv3_gate -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_L2: &str = include_str!("../cu/gdn/gdn_conv_l2.cu");
const SRC_FWD: &str = include_str!("../cu/gdn/gdn_conv_fwd.cu");

const NK: usize = 16;
const KD: usize = 128;
const NV: usize = 32;
const VD: usize = 128;
const TOK: usize = 5;
const STRIDE: usize = 2 * NK * KD + NV * VD;

fn compile(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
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
        .expect("mod")
        .load_function(entry)
        .expect("fn")
}

fn f16s(len: usize, seed: u64) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x % 2001) as f32 - 1000.0) / 1400.0 + (i % 5) as f32 * 0.01;
            half::f16::from_f32(v).to_bits()
        })
        .collect()
}

fn f32s(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % 2001) as f32 - 1000.0) / 2000.0
        })
        .collect()
}

#[test]
fn conv3_matches_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[f8a] device = {}", ctx.name().unwrap_or_default());

    let f_l2 = compile(&ctx, SRC_L2, "owl_gdn_conv_l2_f16");
    let f_fwd = compile(&ctx, SRC_FWD, "owl_gdn_conv_fwd_f16");
    let f_new = compile(&ctx, SRC_L2, "owl_gdn_conv3_f16");

    let conv_dim = 2 * NK * KD + NV * VD;
    let w = f16s(conv_dim * 4, 0x1111); // conv1d 权重 [conv_dim, 4]
    let x_base = f16s(TOK * STRIDE, 0x2222); // qkv 基址 [TOK, stride]
                                             // 旧链吃的是**各段连续**视图（narrow 物化后的结果）
    let seg_q = f16s(TOK * KD, 0x2222); // 占位（下面按 x_base 切）
    let _ = seg_q;
    // 段总宽 = heads×dim（q/k = 2048，v = 4096），不是单 head 宽
    let kdim = NK * KD;
    let vdim = NV * VD;
    let mut xq = vec![0u16; TOK * kdim];
    let mut xk = vec![0u16; TOK * kdim];
    let mut xv = vec![0u16; TOK * vdim];
    for t in 0..TOK {
        for c in 0..kdim {
            xq[t * kdim + c] = x_base[t * STRIDE + c];
            xk[t * kdim + c] = x_base[t * STRIDE + kdim + c];
        }
        for c in 0..vdim {
            xv[t * vdim + c] = x_base[t * STRIDE + 2 * kdim + c];
        }
    }
    let slots = vec![3.0f32];
    let cu = vec![0.0f32, TOK as f32];
    let stq0 = f32s(8 * NK * KD * 3, 0x3333); // [slots=8, nk*kd, 3]
    let stk0 = f32s(8 * NK * KD * 3, 0x4444);
    let stv0 = f32s(8 * NV * VD * 3, 0x5555);

    let alloc_h = |v: &Vec<u16>| unsafe { stream.alloc::<u16>(v.len()).unwrap() };
    let alloc_f = |v: &Vec<f32>| unsafe { stream.alloc::<f32>(v.len()).unwrap() };
    let mut d_xq = alloc_h(&xq);
    let mut d_xk = alloc_h(&xk);
    let mut d_xv = alloc_h(&xv);
    let mut d_xb = alloc_h(&x_base);
    let mut d_w = alloc_h(&w);
    stream.memcpy_htod(&xq, &mut d_xq).unwrap();
    stream.memcpy_htod(&xk, &mut d_xk).unwrap();
    stream.memcpy_htod(&xv, &mut d_xv).unwrap();
    stream.memcpy_htod(&x_base, &mut d_xb).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    let mut d_slots = alloc_f(&slots);
    let mut d_cu = alloc_f(&cu);
    stream.memcpy_htod(&slots, &mut d_slots).unwrap();
    stream.memcpy_htod(&cu, &mut d_cu).unwrap();

    // 旧链与 新 各一套 state（同初值）
    let mut o_stq = alloc_f(&stq0);
    let mut o_stk = alloc_f(&stk0);
    let mut o_stv = alloc_f(&stv0);
    let mut n_stq = alloc_f(&stq0);
    let mut n_stk = alloc_f(&stk0);
    let mut n_stv = alloc_f(&stv0);
    for (d, v) in [
        (&mut o_stq, &stq0),
        (&mut o_stk, &stk0),
        (&mut o_stv, &stv0),
        (&mut n_stq, &stq0),
        (&mut n_stk, &stk0),
        (&mut n_stv, &stv0),
    ] {
        stream.memcpy_htod(v, d).unwrap();
    }
    let mut o_q = unsafe { stream.alloc::<u16>(TOK * NK * KD) }.unwrap();
    let mut o_k = unsafe { stream.alloc::<u16>(TOK * NK * KD) }.unwrap();
    let mut o_v = unsafe { stream.alloc::<u16>(TOK * NV * VD) }.unwrap();
    // 新核 = **三段各自缓冲**
    let mut n_q = unsafe { stream.alloc::<u16>(TOK * NK * KD) }.unwrap();
    let mut n_k = unsafe { stream.alloc::<u16>(TOK * NK * KD) }.unwrap();
    let mut n_v = unsafe { stream.alloc::<u16>(TOK * NV * VD) }.unwrap();

    let p16 = |d: &cudarc::driver::CudaSlice<u16>| d.device_ptr(&stream).0;
    let p32 = |d: &cudarc::driver::CudaSlice<f32>| d.device_ptr(&stream).0;
    let (xqp, xkp, xvp, xbp, wp) = (p16(&d_xq), p16(&d_xk), p16(&d_xv), p16(&d_xb), p16(&d_w));
    let (slp, cup) = (p32(&d_slots), p32(&d_cu));
    let (oqp, okp, ovp) = (p16(&o_q), p16(&o_k), p16(&o_v));
    let (nqp, nkp, nvp) = (p16(&n_q), p16(&n_k), p16(&n_v));
    let (osqp, oskp, osvp) = (p32(&o_stq), p32(&o_stk), p32(&o_stv));
    let (nsqp, nskp, nsvp) = (p32(&n_stq), p32(&n_stk), p32(&n_stv));

    let (batch, tokens) = (1i32, TOK as i32);
    let (nk, kd, nv, vd, eps) = (NK as i32, KD as i32, NV as i32, VD as i32, 1e-6f32);
    let cfg_l2 = LaunchConfig {
        grid_dim: ((TOK * NK).div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_fwd = LaunchConfig {
        grid_dim: (((NV * VD).div_ceil(256)) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_new = LaunchConfig {
        grid_dim: ((TOK * NV).div_ceil(8) as u32, 3, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let vdim = (NV * VD) as i32; // conv_fwd 吃的是**段宽**（v 视图行宽）
                                 // ⚠️ 设备地址加法必须落成**具名局部**（临时引用会在语句尾被复用）
    let wq_off = wp;
    let wk_off = wp + (NK * KD) as u64 * 8;
    let wv_off = wp + (2 * NK * KD) as u64 * 8;
    unsafe {
        // 旧链：q / k 各一发 conv_l2（权重段行偏移 0 / kd），v 一发 conv_fwd（2kd）
        for (seg, xp, op, st, sto, woff) in [
            (0i32, xqp, oqp, osqp, osqp, wq_off),
            (1, xkp, okp, oskp, oskp, wk_off),
        ] {
            let _ = seg;
            stream
                .launch_builder(&f_l2)
                .arg(&xp)
                .arg(&woff)
                .arg(&st)
                .arg(&sto)
                .arg(&slp)
                .arg(&cup)
                .arg(&batch)
                .arg(&tokens)
                .arg(&nk)
                .arg(&kd)
                .arg(&eps)
                .arg(&1i32)
                .arg(&op)
                .launch(cfg_l2)
                .expect("conv_l2");
        }
        stream
            .launch_builder(&f_fwd)
            .arg(&xvp)
            .arg(&wv_off)
            .arg(&osvp)
            .arg(&osvp)
            .arg(&slp)
            .arg(&cup)
            .arg(&batch)
            .arg(&vdim)
            .arg(&1i32)
            .arg(&ovp)
            .launch(cfg_fwd)
            .expect("conv_fwd");
        // 新：三段单发
        stream
            .launch_builder(&f_new)
            .arg(&xbp)
            .arg(&wp)
            .arg(&nsqp)
            .arg(&nsqp)
            .arg(&nskp)
            .arg(&nskp)
            .arg(&nsvp)
            .arg(&nsvp)
            .arg(&slp)
            .arg(&cup)
            .arg(&batch)
            .arg(&tokens)
            .arg(&nk)
            .arg(&kd)
            .arg(&nv)
            .arg(&vd)
            .arg(&(STRIDE as i32))
            .arg(&eps)
            .arg(&nqp)
            .arg(&nkp)
            .arg(&nvp)
            .launch(cfg_new)
            .expect("conv3");
    }
    stream.synchronize().unwrap();

    let mut a = vec![0u16; TOK * NK * KD];
    let mut b = vec![0u16; TOK * NK * KD];
    let mut av = vec![0u16; TOK * NV * VD];
    let mut bv = vec![0u16; TOK * NV * VD];
    let vseg = 2 * TOK * NK * KD;
    let mut oq_new = vec![0u16; TOK * NK * KD];
    let mut ok_new = vec![0u16; TOK * NK * KD];
    let mut ov_new = vec![0u16; TOK * NV * VD];
    stream.memcpy_dtoh(&o_q, &mut a).unwrap();
    stream.memcpy_dtoh(&o_k, &mut b).unwrap();
    stream.memcpy_dtoh(&o_v, &mut av).unwrap();
    stream.memcpy_dtoh(&n_q, &mut oq_new).unwrap();
    stream.memcpy_dtoh(&n_k, &mut ok_new).unwrap();
    stream.memcpy_dtoh(&n_v, &mut ov_new).unwrap();
    let mut c = vec![0f32; 8 * NK * KD * 3];
    let mut d = vec![0f32; 8 * NK * KD * 3];
    let mut ev = vec![0f32; 8 * NV * VD * 3];
    let mut fv = vec![0f32; 8 * NV * VD * 3];
    let mut oq = vec![0f32; 8 * NK * KD * 3];
    let mut ok = vec![0f32; 8 * NK * KD * 3];
    let mut ov = vec![0f32; 8 * NV * VD * 3];
    let mut nq = vec![0f32; 8 * NK * KD * 3];
    let mut nk2 = vec![0f32; 8 * NK * KD * 3];
    let mut nv2 = vec![0f32; 8 * NV * VD * 3];
    stream.memcpy_dtoh(&o_stq, &mut oq).unwrap();
    stream.memcpy_dtoh(&o_stk, &mut ok).unwrap();
    stream.memcpy_dtoh(&o_stv, &mut ov).unwrap();
    stream.memcpy_dtoh(&n_stq, &mut nq).unwrap();
    stream.memcpy_dtoh(&n_stk, &mut nk2).unwrap();
    stream.memcpy_dtoh(&n_stv, &mut nv2).unwrap();
    stream.synchronize().unwrap();
    // **host 金标**：conv（4 抽头，state 前 3 输入）+ L2，按核内同序算一遍，
    // 先判"旧链对不对"，再判"新核 vs 旧链"。t=0..4、slot=3 的历史全 0（
    // cu_seqlens 从 0 起、slot 的 state 初值是**随机 f32**，所以这里只判 t>=1
    // 的行：它们的 history 全来自 x_base 自身）。
    let f = |v: u16| half::f16::from_bits(v).to_f32();
    let wf = |i: usize| f(w[i]);
    let mut host = vec![0f32; TOK * NK * KD];
    for t in 1..TOK {
        for h in 0..NK {
            let ch0 = h * KD;
            let mut yv = vec![0f32; KD];
            for c in 0..KD {
                let xt = f(x_base[t * STRIDE + ch0 + c]);
                let mut sum = xt * wf((ch0 + c) * 4 + 3);
                for k in 0..3usize {
                    let pos = t as isize - 3 + k as isize;
                    if pos >= 0 {
                        let hv = f(x_base[(pos as usize) * STRIDE + ch0 + c]);
                        sum = sum.mul_add(wf((ch0 + c) * 4 + k), 1.0); // 占位,下面重写
                        sum = {
                            // fma(hv, w_k, xt*w3)
                            let base = xt * wf((ch0 + c) * 4 + 3);
                            let mut acc = base;
                            for kk in 0..3usize {
                                let pp = t as isize - 3 + kk as isize;
                                let hh = if pp >= 0 {
                                    f(x_base[(pp as usize) * STRIDE + ch0 + c])
                                } else {
                                    0.0
                                };
                                acc = hh.mul_add(wf((ch0 + c) * 4 + kk), acc);
                            }
                            acc
                        };
                    }
                }
                yv[c] = half::f16::from_f32(sum).to_f32();
            }
            let sumsq: f32 = yv.iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (sumsq.max(0.0) + 1e-6).sqrt();
            for c in 0..KD {
                host[t * NK * KD + ch0 + c] = half::f16::from_f32(yv[c] * inv).to_f32();
            }
        }
    }
    let close = |a: &[u16], label: &str| {
        let mut hit = 0usize;
        let mut n = 0usize;
        for t in 1..TOK {
            for i in t * NK * KD..(t + 1) * NK * KD {
                n += 1;
                if (f(a[i]) - host[i]).abs() < 2e-3 {
                    hit += 1;
                }
            }
        }
        eprintln!("[f8a] {label} vs host 金标: {hit}/{n}");
    };
    close(&a, "旧链 q");
    close(&oq_new, "新核 q");
    let bad = |x: &[u16], y: &[u16]| x.iter().zip(y).filter(|(a, b)| a != b).count();
    let badq = bad(&a, &oq_new);
    let badk = bad(&b, &ok_new);
    let badv = bad(&av, &ov_new);
    let badsq = oq
        .iter()
        .zip(&nq)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let badsk = ok
        .iter()
        .zip(&nk2)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    let badsv = ov
        .iter()
        .zip(&nv2)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    eprintln!(
        "[f8a] q 不同 {badq}/{} · k 不同 {badk}/{} · v 不同 {badv}/{} · state(q/k/v) 不同 {badsq}/{badsk}/{badsv}",
        TOK * NK * KD,
        TOK * NK * KD,
        TOK * NV * VD,
    );
    let _ = (&mut c, &mut d, &mut ev, &mut fv, &mut ok, &mut ov);
    assert_eq!(badq, 0, "F8a q 与旧链不逐字节同");
    assert_eq!(badk, 0, "F8a k 与旧链不逐字节同");
    assert_eq!(badv, 0, "F8a v 与旧链不逐字节同");
    assert_eq!(badsq, 0, "F8a conv state(q) 与旧链不逐字节同");
    assert_eq!(badsk, 0, "F8a conv state(k) 与旧链不逐字节同");
    assert_eq!(badsv, 0, "F8a conv state(v) 与旧链不逐字节同");
}
