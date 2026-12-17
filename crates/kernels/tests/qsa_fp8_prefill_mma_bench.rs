//! **QSA fp8 prefill：张量核档 vs warp 档**（2026-12-13 W4）。
//!
//! 被测：`cu/attn/qsa_prefill_attn_mma_fp8.cu::owl_qsa_prefill_attn_fp8_mma_f16`
//! 对照：`cu/attn/qsa_sparse_attention.cu::owl_qsa_sparse_attention_paged_warp_fp8`
//!       （现役生产档）
//!
//! 两段输出：
//!   ① **数值门**：同输入下两条核的 `out` 相对差（判据 3e-3 —— 两者算术等价，
//!      只差累加序与 mma 的 f16 中间精度）；
//!   ② 生产几何（T=128/512、W=1024）的 µs 对比。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 \
//!        cargo test --release -p owl-kernels --features device --test qsa_fp8_prefill_mma_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_MMA: &str = include_str!("../cu/attn/qsa_prefill_attn_mma_fp8.cu");
const SRC_WARP: &str = include_str!("../cu/attn/qsa_sparse_attention.cu");

fn compile_with(
    ctx: &Arc<CudaContext>,
    body: &'static str,
    entry: &str,
    bt: usize,
) -> CudaFunction {
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some("compute_86"),
        include_paths: vec!["/usr/local/cuda/include".into()],
        ..Default::default()
    };
    let patched = body.replace("#define QP_BT 16", &format!("#define QP_BT {bt}"));
    let src = Box::leak(patched.into_boxed_str());
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
        .unwrap_or_else(|e| panic!("nvrtc {entry} bt={bt}: {e:?}"));
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

fn compile(ctx: &Arc<CudaContext>, body: &'static str, entry: &str) -> CudaFunction {
    compile_with(ctx, body, entry, 16)
}

/// e4m3 位型：用 half→fp8 的简单近似（本台子只要求两核吃同一份字节）
fn mk_fp8(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // e4m3 的有限值域：跳过 NaN(0x7f/0xff) 与指数全 1 的极端
            let b = (s & 0x7e) as u8; // 限幅到较小指数，避免 inf/NaN
            if b == 0x7e {
                0x3c
            } else {
                b | ((s >> 8) as u8 & 0x80)
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)] // benchmark 形状/对照参数显式展开
fn run(
    ctx: &Arc<CudaContext>,
    f: &CudaFunction,
    mma: bool,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    page: usize,
    w: usize,
    valid_len: usize,
    reps: usize,
) -> (f64, Vec<f32>) {
    let stream = ctx.default_stream();
    let nb = t.div_ceil(page) + 2;
    let npool = nb * page;
    let kpool = mk_fp8(nb * page * hkv * d, 0x1234);
    let vpool = mk_fp8(nb * page * hkv * d, 0x5678);
    let q: Vec<u16> = (0..t * hq * d)
        .map(|i| half::f16::from_f32(((i % 61) as f32 / 61.0 - 0.5) * 0.8).to_bits())
        .collect();
    let gate: Vec<u16> = vec![half::f16::from_f32(0.5).to_bits(); t * hq * d];
    let sel: Vec<i32> = (0..t * w)
        .map(|i| {
            let (tt, j) = (i / w, i % w);
            if j < valid_len {
                ((tt * 3 + j * 17) % npool) as i32
            } else {
                -1
            }
        })
        .collect();
    let valid: Vec<u32> = vec![valid_len as u32; t];
    let bt: Vec<f32> = (0..nb).map(|i| i as f32).collect();
    let t2r: Vec<u32> = vec![0; t];
    let dep: Vec<u32> = vec![0; 1];

    let mut dk = unsafe { stream.alloc::<u8>(kpool.len()) }.unwrap();
    let mut dv = unsafe { stream.alloc::<u8>(vpool.len()) }.unwrap();
    let mut dq = unsafe { stream.alloc::<u16>(q.len()) }.unwrap();
    let mut dg = unsafe { stream.alloc::<u16>(gate.len()) }.unwrap();
    let mut ds = unsafe { stream.alloc::<i32>(sel.len()) }.unwrap();
    let mut dval = unsafe { stream.alloc::<u32>(t) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(bt.len()) }.unwrap();
    let mut dt2r = unsafe { stream.alloc::<u32>(t) }.unwrap();
    let mut ddep = unsafe { stream.alloc::<u32>(1) }.unwrap();
    let dout = unsafe { stream.alloc::<u16>(t * hq * d) }.unwrap();
    stream.memcpy_htod(&kpool, &mut dk).unwrap();
    stream.memcpy_htod(&vpool, &mut dv).unwrap();
    stream.memcpy_htod(&q, &mut dq).unwrap();
    stream.memcpy_htod(&gate, &mut dg).unwrap();
    stream.memcpy_htod(&sel, &mut ds).unwrap();
    stream.memcpy_htod(&valid, &mut dval).unwrap();
    stream.memcpy_htod(&bt, &mut dbt).unwrap();
    stream.memcpy_htod(&t2r, &mut dt2r).unwrap();
    stream.memcpy_htod(&dep, &mut ddep).unwrap();
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (t2rp, _) = dt2r.device_ptr(&stream);
    let (depp, _) = ddep.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (t_i, hq_i, hkv_i, d_i, w_i, pg_i, mp_i) = (
        t as i32,
        hq as i32,
        hkv as i32,
        d as i32,
        w as i32,
        page as i32,
        nb as i32,
    );
    // ⚠️ 两档的 grid **不同**：warp 档一 warp 一头、`grid.y = ceil(Hq/8)`；
    // mma 档一 CTA 一 token、`grid = (T,1)`。用同一个 grid 会让 warp 档只算一半头
    // （台子上表现为"全错"，实测过）。
    let gy = if mma { 1 } else { (hq.div_ceil(8)) as u32 };
    let cfg = LaunchConfig {
        grid_dim: (t as u32, gy, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let launch = || {
        let mut b = stream.launch_builder(f);
        unsafe {
            b.arg(&qp)
                .arg(&kp)
                .arg(&vp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&t2rp)
                .arg(&depp)
                .arg(&t_i)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&d_i)
                .arg(&w_i)
                .arg(&pg_i)
                .arg(&mp_i)
                .arg(&op)
                .launch(cfg)
                .expect("launch");
        }
    };
    let _ = mma;
    for _ in 0..5 {
        launch();
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            launch();
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
    }
    let mut out = vec![0u16; t * hq * d];
    stream.memcpy_dtoh(&dout, &mut out).unwrap();
    let vals: Vec<f32> = out
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    (best, vals)
}

#[test]
fn qsa_fp8_prefill_mma_matches_warp_and_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let f_mma = compile(&ctx, SRC_MMA, "owl_qsa_prefill_attn_fp8_mma_f16");
    let f_warp = compile(&ctx, SRC_WARP, "owl_qsa_sparse_attention_paged_warp_fp8");

    // ① 数值门（T=32 够覆盖 tile 边界；W=1024 与生产同）
    let (_, a) = run(&ctx, &f_warp, false, 32, 16, 2, 256, 32, 1024, 600, 5);
    let (_, b) = run(&ctx, &f_mma, true, 32, 16, 2, 256, 32, 1024, 600, 5);
    let md = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let mx = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    eprintln!(
        "[qsa-fp8-mma] T=32 W=1024 vs warp: max|Δ|/max = {:.3e}",
        md / mx
    );
    assert!(md / mx < 3e-3, "fp8 mma 与 warp 档差 {:.3e}", md / mx);

    // ② 台子（生产几何）
    for t in [128usize, 512] {
        let (w, _) = run(&ctx, &f_warp, false, t, 16, 2, 256, 32, 1024, 600, 20);
        let (m, _) = run(&ctx, &f_mma, true, t, 16, 2, 256, 32, 1024, 600, 20);
        eprintln!(
            "[qsa-fp8-mma] T={t}: warp {w:.1} µs → mma {m:.1} µs（×{:.2}）",
            w / m
        );
    }
}

/// **QP_VT_PAD 扫描**（2026-12-13 W10）：`s_vt[d][item]` 的行填充，影响 smem
/// bank 冲突。逐位必须一致（只改布局，不改算术）。
#[test]
fn qsa_fp8_prefill_mma_vt_pad_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let compile_pad = |pad: usize| -> CudaFunction {
        let body = SRC_MMA.replace("#define QP_VT_PAD 2", &format!("#define QP_VT_PAD {pad}"));
        let src = Box::leak(body.into_boxed_str());
        let opts = cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
            .unwrap_or_else(|e| panic!("nvrtc pad={pad}: {e:?}"));
        ctx.load_module(ptx)
            .expect("module")
            .load_function("owl_qsa_prefill_attn_fp8_mma_f16")
            .expect("fn")
    };
    let (_, base) = run(
        &ctx,
        &compile_pad(2),
        true,
        32,
        16,
        2,
        256,
        32,
        1024,
        600,
        5,
    );
    for pad in [2usize, 4, 6, 8] {
        let f = compile_pad(pad);
        let (_, v) = run(&ctx, &f, true, 32, 16, 2, 256, 32, 1024, 600, 5);
        let md = base
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let mut best = f64::MAX;
        for (w, valid) in [(1024usize, 600usize), (512, 512)] {
            let (us, _) = run(&ctx, &f, true, 512, 16, 2, 256, 32, w, valid, 20);
            eprintln!("[qsa-pad] pad={pad} W={w}: {us:.1} µs");
            best = best.min(us);
        }
        eprintln!("[qsa-pad] pad={pad}: 与 pad=2 的 max|Δ| = {md:.3e}（best {best:.1} µs）");
        assert_eq!(md, 0.0, "pad={pad} 改动算术了");
    }
}

/// **QP_D_PAD 扫描**（2026-12-13 W13）：`s_q`/`s_kd` 的行填充。无填充时行距
/// 256 halfs = 128 words ≡ 0 (mod 32) ⇒ score 的 8 个 `g` 同 bank 组 = 8 路冲突；
/// 264 halfs = 132 words ≡ 4 (mod 32) ⇒ 覆盖 32 bank。只改布局，算术必须逐位一致。
#[test]
fn qsa_fp8_prefill_mma_qk_pad_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let compile_pad = |pad: usize| -> CudaFunction {
        let body = SRC_MMA.replace("#define QP_D_PAD 8", &format!("#define QP_D_PAD {pad}"));
        let src = Box::leak(body.into_boxed_str());
        let opts = cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
            .unwrap_or_else(|e| panic!("nvrtc d_pad={pad}: {e:?}"));
        ctx.load_module(ptx)
            .expect("module")
            .load_function("owl_qsa_prefill_attn_fp8_mma_f16")
            .expect("fn")
    };
    let (_, base) = run(
        &ctx,
        &compile_pad(0),
        true,
        32,
        16,
        2,
        256,
        32,
        1024,
        600,
        5,
    );
    for pad in [0usize, 8, 16, 24] {
        let f = compile_pad(pad);
        let (_, v) = run(&ctx, &f, true, 32, 16, 2, 256, 32, 1024, 600, 5);
        let md = base
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let mut best = f64::MAX;
        for (w, valid) in [(1024usize, 600usize), (512, 512)] {
            let (us, _) = run(&ctx, &f, true, 512, 16, 2, 256, 32, w, valid, 20);
            eprintln!("[qsa-dpad] pad={pad} W={w}: {us:.1} µs");
            best = best.min(us);
        }
        eprintln!("[qsa-dpad] pad={pad}: 与 pad=0 的 max|Δ| = {md:.3e}（best {best:.1} µs）");
        assert_eq!(md, 0.0, "pad={pad} 改动算术了");
    }
}

/// **QP_SPLIT 扫描**（2026-12-13 W13）：score 的 k 切分数 = 参与 score 的 warp 数。
/// 4 ⇒ 一半 warp 在 score 阶段空转；8 ⇒ 用满 CTA（s_sc 从 4 份变 8 份）。
/// 注意：改切分只改 f32 部分和的累加序 ⇒ 不是逐位，判据仍是与 warp 档 3e-3。
#[test]
fn qsa_fp8_prefill_mma_split_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let compile_split = |sp: usize| -> CudaFunction {
        let body = SRC_MMA.replace("#define QP_SPLIT 4", &format!("#define QP_SPLIT {sp}"));
        let src = Box::leak(body.into_boxed_str());
        let opts = cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(src, opts)
            .unwrap_or_else(|e| panic!("nvrtc split={sp}: {e:?}"));
        ctx.load_module(ptx)
            .expect("module")
            .load_function("owl_qsa_prefill_attn_fp8_mma_f16")
            .expect("fn")
    };
    let f_warp = compile(&ctx, SRC_WARP, "owl_qsa_sparse_attention_paged_warp_fp8");
    let (_, ref_out) = run(&ctx, &f_warp, false, 32, 16, 2, 256, 32, 1024, 600, 5);
    let mx = ref_out
        .iter()
        .map(|v| v.abs())
        .fold(0f32, f32::max)
        .max(1e-6);
    for sp in [4usize, 8] {
        let f = compile_split(sp);
        let (_, v) = run(&ctx, &f, true, 32, 16, 2, 256, 32, 1024, 600, 5);
        let md = ref_out
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let (us, _) = run(&ctx, &f, true, 512, 16, 2, 256, 32, 1024, 600, 20);
        let (us2, _) = run(&ctx, &f, true, 512, 16, 2, 256, 32, 512, 512, 20);
        eprintln!("[qsa-split] split={sp}: W1024 {us:.1} µs / W512 {us2:.1} µs · vs warp max|Δ|/max = {:.3e}", md / mx);
        assert!(md / mx < 3e-3, "split={sp} 与 warp 档差 {:.3e}", md / mx);
    }
}
