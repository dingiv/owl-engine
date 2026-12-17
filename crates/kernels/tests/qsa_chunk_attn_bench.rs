//! **QSA 稀疏注意力：按 cell 分块核（自写）—— 单元基准 + 对拍**（2026-12-08）。
//!
//! 被测：`owl_qsa_attn_chunk_int8` + `owl_qsa_attn_merge_int8`
//! （`cu/attn/qsa_sparse_attention.cu`；形态 = 一 block 64 cells，一次 K/V 读供
//! G 个 head，跨 chunk 归并）。
//! 对照：现有 `owl_qsa_sparse_attention_paged_warp_int8`（同输入、同池）。
//!
//! 跑法：`OWL_TEST_DEVICE=1 cargo test -p owl-kernels --test qsa_chunk_attn_bench -- --nocapture`

//!
//! 4080 测量纪律：
//!   CUDA_DEVICE_ORDER=PCI_BUS_ID   # 否则 OWL_TEST_DEVICE=3 可能是 3080
//!   OWL_TEST_DEVICE=3
//!   QSA_CUBIN=/tmp/qsa_sparse_attention_sm89.cubin
//! cubin 由 `nvcc -cubin -O3 -arch=sm_89 .../qsa_sparse_attention.cu` 生成；
//! NVRTC compute_86 会模拟 FP8 cvt，FP8 数字会虚高约 2×。

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    if let Ok(path) = std::env::var("QSA_CUBIN") {
        return ctx
            .load_module(cudarc::nvrtc::Ptx::from_file(path))
            .expect("cubin module")
            .load_function(entry)
            .expect("cubin fn");
    }
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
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
fn qsa_chunk_attn_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_chunk = compile(&ctx, "owl_qsa_attn_chunk_int8");
    let f_merge = compile(&ctx, "owl_qsa_attn_merge_int8");
    let f_ref = compile(&ctx, "owl_qsa_sparse_attention_paged_warp_int8");

    // Qwen4 decode 几何（与 qsa_attn_vis_scaling_bench 同尺）
    const T: usize = 8;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const D: usize = 256;
    const PAGE: usize = 32;
    const W: usize = 2048;
    const NB: usize = 8192;
    let g = HQ / HKV;
    let n_chunks = W.div_ceil(64);
    let smem = (4 * (g * D + g * 64) + 8 * 64) as u32; // sq + sp + srow

    let mut dq = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dgate = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let mut dk = unsafe { stream.alloc::<i8>(NB * PAGE * HKV * D) }.unwrap();
    let mut dv = unsafe { stream.alloc::<i8>(NB * PAGE * HKV * D) }.unwrap();
    let mut dks = unsafe { stream.alloc::<u16>(NB * PAGE * HKV * 8) }.unwrap();
    let mut dvs = unsafe { stream.alloc::<u16>(NB * PAGE * HKV) }.unwrap();
    let mut dbt = unsafe { stream.alloc::<f32>(NB) }.unwrap();
    let mut dreq = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let mut dsel = unsafe { stream.alloc::<i32>(T * W) }.unwrap();
    let mut dval = unsafe { stream.alloc::<i32>(T) }.unwrap();
    let dpart = unsafe { stream.alloc::<f32>(T * n_chunks * HKV * g * (D + 2)) }.unwrap();
    let dout = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();
    let dout_ref = unsafe { stream.alloc::<u16>(T * HQ * D) }.unwrap();

    // 数据（数值对拍用：q/gate 小随机；K/V int8 随机；scale 0.01）
    let qv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 0.2).to_bits())
        .collect();
    let gv: Vec<u16> = (0..T * HQ * D)
        .map(|i| half::f16::from_f32(((i * 53 % 89) as f32 / 89.0 - 0.5) * 2.0).to_bits())
        .collect();
    let kv: Vec<i8> = (0..NB * PAGE * HKV * D)
        .map(|i| ((i * 13 % 255) as i32 - 127) as i8)
        .collect();
    let vv: Vec<i8> = (0..NB * PAGE * HKV * D)
        .map(|i| ((i * 17 % 255) as i32 - 127) as i8)
        .collect();
    let ksv: Vec<u16> = (0..NB * PAGE * HKV * 8)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let vsv: Vec<u16> = (0..NB * PAGE * HKV)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let btv: Vec<f32> = (0..NB).map(|i| i as f32).collect();
    stream.memcpy_htod(&qv, &mut dq).unwrap();
    stream.memcpy_htod(&gv, &mut dgate).unwrap();
    stream.memcpy_htod(&kv, &mut dk).unwrap();
    stream.memcpy_htod(&vv, &mut dv).unwrap();
    stream.memcpy_htod(&ksv, &mut dks).unwrap();
    stream.memcpy_htod(&vsv, &mut dvs).unwrap();
    stream.memcpy_htod(&btv, &mut dbt).unwrap();
    stream.memcpy_htod(&vec![0i32; T], &mut dreq).unwrap();

    let (qp, _) = dq.device_ptr(&stream);
    let (gp, _) = dgate.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = dreq.device_ptr(&stream);
    let (selp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (partp, _) = dpart.device_ptr(&stream);
    let (op, _) = dout.device_ptr(&stream);
    let (orp, _) = dout_ref.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (T as i32, HQ as i32, HKV as i32, D as i32, W as i32);
    let (pi, mpi, nci) = (PAGE as i32, NB as i32, n_chunks as i32);
    // merge 的 gate 取址标量（2026-12-14 刀3 ABI）：紧排 = (D, 0)。
    let (gsi, gofi) = (di, 0i32);

    for &nvis in &[25usize, 128, 512, 2048] {
        let mut sel = vec![-1i32; T * W];
        for ti in 0..T {
            for j in 0..nvis.min(W) {
                sel[ti * W + j] = j as i32;
            }
        }
        let val = vec![nvis.min(W) as i32; T];
        stream.memcpy_htod(&sel, &mut dsel).unwrap();
        stream.memcpy_htod(&val, &mut dval).unwrap();

        let run_new = || unsafe {
            stream
                .launch_builder(&f_chunk)
                .arg(&qp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&vp)
                .arg(&vsp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&nci)
                .arg(&partp)
                .launch(LaunchConfig {
                    grid_dim: (n_chunks as u32, HKV as u32, T as u32),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: smem,
                })
                .expect("chunk");
            stream
                .launch_builder(&f_merge)
                .arg(&partp)
                .arg(&gp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&nci)
                .arg(&gsi)
                .arg(&gofi)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("merge");
        };
        let run_ref = || unsafe {
            stream
                .launch_builder(&f_ref)
                .arg(&qp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&vp)
                .arg(&vsp)
                .arg(&gp)
                .arg(&selp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&selp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&orp)
                .launch(LaunchConfig {
                    grid_dim: (T as u32, HQ as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("ref");
        };
        for _ in 0..5 {
            run_new();
            run_ref();
        }
        stream.synchronize().unwrap();
        // 对拍
        let mut a = vec![0u16; T * HQ * D];
        let mut b = vec![0u16; T * HQ * D];
        stream.memcpy_dtoh(&dout, &mut a).unwrap();
        stream.memcpy_dtoh(&dout_ref, &mut b).unwrap();
        let mut worst = 0.0f32;
        for (x, y) in a.iter().zip(&b) {
            let fx = half::f16::from_bits(*x).to_f32();
            let fy = half::f16::from_bits(*y).to_f32();
            if fx.is_finite() && fy.is_finite() {
                worst = worst.max((fx - fy).abs());
            }
        }
        let bench = |f: &dyn Fn()| {
            let mut best = f64::MAX;
            for _ in 0..50 {
                let t0 = std::time::Instant::now();
                f();
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            best * 1e6
        };
        let us_new = bench(&run_new);
        let us_ref = bench(&run_ref);
        eprintln!(
            "[qsa-chunk] vis={nvis:5} → 新(chunk+merge) {us_new:8.2} µs | 现有 warp 核 {us_ref:8.2} µs | max|Δ|={worst:.2e}"
        );
    }
}

/// **gate 布局逐位对拍**（2026-12-14 刀3 S0 —— 先把取址口径钉死，再开站点快路）。
///
/// 只测归并半 `owl_qsa_attn_merge_int8`（不触 KV 池）：同一份 `part` + 同一份
/// gate **数值**，两种摆法：
///   A 紧排 `[T,Hq,D]`   → (gstride, gof) = (D, 0)      ← 现役生产
///   B 打包 `[T,Hq,2D]`  → (2D, D)                       ← 刀3 目标（直读 q_raw）
/// 判据：A / B 输出 **逐 bit 相同**；C（打包缓冲却传紧排标量）必须**不同**，
/// 否则本台子是空门。背景：站点改直读后 e2e 逐字节门从 `851afb49…` 变成
/// `b1b8f699…`，需要区分「取址口径错」与「图/视图生命周期错」。
#[test]
fn qsa_merge_gate_layout_parity() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_merge = compile(&ctx, "owl_qsa_attn_merge_int8");

    // 生产几何：Hq=16 / Hkv=2 ⇒ G=8；W=2048 ⇒ n_chunks=32。
    const HQ: usize = 16;
    const HKV: usize = 2;
    const D: usize = 256;
    const W: usize = 2048;
    let g = HQ / HKV;
    let n_chunks = W.div_ceil(64);
    let (hqi, hkvi, di, nci) = (HQ as i32, HKV as i32, D as i32, n_chunks as i32);

    let mut checked = 0usize;
    for &t in &[3usize, 8] {
        let ti = t as i32;
        // part 数值：伪随机 + 合法的 (mx, l)，保证 inv 有意义、输出有限。
        let mut part = vec![0f32; t * n_chunks * HKV * g * (D + 2)];
        for slot in 0..(t * n_chunks * HKV) {
            for gg in 0..g {
                let base = (slot * g + gg) * (D + 2);
                for d in 0..D {
                    part[base + d] = (((d * 29 + slot * 17 + gg) % 101) as f32 - 50.0) * 0.01;
                }
                part[base + D] = (((slot * 7 + gg) % 13) as f32 - 6.0) * 0.25;
                part[base + D + 1] = (((slot * 5 + gg) % 7) as f32 + 1.0) * 0.5;
            }
        }
        // 同一份 gate 数值，两种摆法。
        let mut tight = vec![0u16; t * HQ * D];
        for (i, slot) in tight.iter_mut().enumerate() {
            *slot = half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 4.0).to_bits();
        }
        let mut packed = vec![0u16; t * HQ * 2 * D];
        for th in 0..(t * HQ) {
            for d in 0..D {
                // 前半段（q 半）填毒值：取址错位时一定会被算进 gate。
                packed[th * 2 * D + d] = half::f16::from_f32(-9.0).to_bits();
                packed[th * 2 * D + D + d] = tight[th * D + d];
            }
        }

        let mut dpart = unsafe { stream.alloc::<f32>(part.len()) }.unwrap();
        let mut dgate_tight = unsafe { stream.alloc::<u16>(tight.len()) }.unwrap();
        let mut dgate_packed = unsafe { stream.alloc::<u16>(packed.len()) }.unwrap();
        let dout_a = unsafe { stream.alloc::<u16>(t * HQ * D) }.unwrap();
        let dout_b = unsafe { stream.alloc::<u16>(t * HQ * D) }.unwrap();
        let dout_c = unsafe { stream.alloc::<u16>(t * HQ * D) }.unwrap();
        let dout_d = unsafe { stream.alloc::<u16>(t * HQ * D) }.unwrap();
        // 合并 qkv 输出形态：`[t, N]`，N = qw(=HQ·2D) + 2·kv·D；gate 在
        // `h·2D + D + d`（q 段内逐 head 交错），k/v 段填噪声（门读不到它们）。
        let qw = HQ * 2 * D;
        let kvw = HKV * D;
        let stride_n = qw + 2 * kvw;
        let mut merged = vec![0u16; t * stride_n];
        for row in 0..t {
            for i in 0..stride_n {
                merged[row * stride_n + i] = half::f16::from_f32(-5.0).to_bits();
            }
            for hh in 0..HQ {
                for d in 0..D {
                    merged[row * stride_n + hh * 2 * D + D + d] = tight[row * HQ * D + hh * D + d];
                }
            }
        }
        let mut dgate_merged = unsafe { stream.alloc::<u16>(merged.len()) }.unwrap();
        stream.memcpy_htod(&part, &mut dpart).unwrap();
        stream.memcpy_htod(&tight, &mut dgate_tight).unwrap();
        stream.memcpy_htod(&packed, &mut dgate_packed).unwrap();
        stream.memcpy_htod(&merged, &mut dgate_merged).unwrap();

        let (partp, _) = dpart.device_ptr(&stream);
        let (gtp, _) = dgate_tight.device_ptr(&stream);
        let (gpp, _) = dgate_packed.device_ptr(&stream);
        let (oap, _) = dout_a.device_ptr(&stream);
        let (obp, _) = dout_b.device_ptr(&stream);
        let (ocp, _) = dout_c.device_ptr(&stream);
        let (odp, _) = dout_d.device_ptr(&stream);
        let (gmp, _) = dgate_merged.device_ptr(&stream);

        let (gs_tight, gof_tight) = (D as i32, 0i32);
        let (gs_pack, gof_pack) = (2 * D as i32, D as i32);
        // 三级：token 跨距 = 合并全宽
        let (gtok_merged, gof_merged) = (stride_n as i32, D as i32);
        let launch = |gate_p, gtok: &i32, gs: &i32, gof: &i32, out_p| unsafe {
            stream
                .launch_builder(&f_merge)
                .arg(&partp)
                .arg(gate_p)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&nci)
                .arg(gs)
                .arg(gof)
                .arg(gtok)
                .arg(out_p)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, HQ as u32, 1),
                    block_dim: (D as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("merge");
        };
        let (zero_tok, t2i) = (0i32, t as i32);
        let _ = t2i;
        launch(&gtp, &zero_tok, &gs_tight, &gof_tight, &oap);
        launch(&gpp, &zero_tok, &gs_pack, &gof_pack, &obp);
        launch(&gpp, &zero_tok, &gs_tight, &gof_tight, &ocp);
        launch(&gmp, &gtok_merged, &gs_pack, &gof_merged, &odp);
        stream.synchronize().unwrap();

        let mut a = vec![0u16; t * HQ * D];
        let mut b = vec![0u16; t * HQ * D];
        let mut c = vec![0u16; t * HQ * D];
        let mut d = vec![0u16; t * HQ * D];
        stream.memcpy_dtoh(&dout_a, &mut a).unwrap();
        stream.memcpy_dtoh(&dout_b, &mut b).unwrap();
        stream.memcpy_dtoh(&dout_c, &mut c).unwrap();
        stream.memcpy_dtoh(&dout_d, &mut d).unwrap();

        let nx = |x: &[u16], y: &[u16]| x.iter().zip(y).filter(|(p, q)| p != q).count();
        let (ab, ac, ad) = (nx(&a, &b), nx(&a, &c), nx(&a, &d));
        let nonzero = a.iter().filter(|v| **v != 0).count();
        let mut all_finite = true;
        for v in a.iter() {
            let f = half::f16::from_bits(*v).to_f32();
            if !f.is_finite() {
                all_finite = false;
            }
        }
        eprintln!(
            "[qsa-merge] T={t} → 紧排 vs 打包 {ab} / {}；紧排 vs 合并qkv直读 {ad}；错位摆法 {ac}；非零 {nonzero}；有限 {all_finite}",
            a.len()
        );
        assert!(nonzero > a.len() / 2, "T={t}: 输出大面积为 0，台子无效");
        assert!(all_finite, "T={t}: 输出出现非有限值");
        assert_eq!(
            ab, 0,
            "T={t}: 打包 gate 与紧排 gate 不是逐 bit 相同 ⇒ 取址口径错"
        );
        assert_eq!(
            ad, 0,
            "T={t}: 合并 qkv 直读（三级寻址）与紧排不是逐 bit 相同 ⇒ gtok_stride 口径错"
        );
        assert!(ac > 0, "T={t}: 错位摆法也没差异 ⇒ 本台子对取址不敏感");
        checked += 1;
    }
    assert_eq!(checked, 2);
}
