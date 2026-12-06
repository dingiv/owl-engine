//! Qwen4 QSA paged-KV D2 prepare 核验收（2026-12-04）。
//!
//! 覆盖：
//!   owl_qsa_prepare_raw_f16       raw K → ring slot
//!   owl_qsa_prepare_compress_f16  跨 chunk group compress（carry 右对齐）
//!   owl_qsa_carry_update_f16      chunk 末尾 → 下一 carry
//!
//! 运行：
//! `OWL_TEST_DEVICE=0 cargo test -p owl-kernels --test qsa_prepare_probe`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const D: usize = 128;
const R: usize = 64;

fn compile(ctx: &std::sync::Arc<CudaContext>) -> std::sync::Arc<cudarc::driver::CudaModule> {
    let src = include_str!("../cu/attn/qsa_prepare.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(qsa_prepare)");
    ctx.load_module(ptx).expect("module(qsa_prepare)")
}

fn f16b(v: &[f32]) -> Vec<u16> {
    v.iter()
        .map(|x| half::f16::from_f32(*x).to_bits())
        .collect()
}

fn f16v(v: &[u16]) -> Vec<f32> {
    v.iter()
        .map(|x| half::f16::from_bits(*x).to_f32())
        .collect()
}

fn cpu_compress(keys: &[Vec<f32>], w: &[f32], cos: &[f32], sin: &[f32], eps: f32) -> Vec<f32> {
    // keys = 4 × [D]；w [D]；cos/sin [R]
    let mut mean = vec![0.0f32; D];
    for row in keys {
        for d in 0..D {
            mean[d] += row[d];
        }
    }
    for v in &mut mean {
        *v *= 0.25;
    }
    let ms = mean.iter().map(|v| v * v).sum::<f32>() / D as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    let mut x: Vec<f32> = mean
        .iter()
        .enumerate()
        .map(|(d, v)| v * inv * (1.0 + w[d]))
        .collect();
    let half = R / 2;
    for d in 0..half {
        let x1 = x[d];
        let x2 = x[d + half];
        x[d] = x1 * cos[d] - x2 * sin[d];
        x[d + half] = x2 * cos[d + half] + x1 * sin[d + half];
    }
    x
}

#[test]
fn prepare_op_tables_match_cu_signature() {
    let raw = owl_kernels::ops::meta("owl_qsa_prepare_raw_f16").expect("raw meta");
    let names: Vec<&str> = raw.params.iter().map(|p| p.name).collect();
    assert_eq!(names, ["k", "ring_slots", "T", "D", "ring"]);
    let comp = owl_kernels::ops::meta("owl_qsa_prepare_compress_f16").expect("compress meta");
    let names: Vec<&str> = comp.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "k",
            "carry",
            "carry_len",
            "k_norm",
            "group_cos",
            "group_sin",
            "work_seq",
            "work_group",
            "work_slot",
            "seq_base",
            "query_start",
            "dep",
            "T",
            "D",
            "R",
            "W",
            "eps",
            "compressed"
        ]
    );
    let carry = owl_kernels::ops::meta("owl_qsa_carry_update_f16").expect("carry meta");
    let names: Vec<&str> = carry.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "k",
            "query_start",
            "seq_base",
            "carry_in",
            "carry_len_in",
            "dep",
            "S",
            "D",
            "T",
            "carry_out",
            "carry_len_out"
        ]
    );
}

#[test]
fn prepare_kernels_match_host() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let module = compile(&ctx);
    let raw = module
        .load_function("owl_qsa_prepare_raw_f16")
        .expect("fn prepare_raw");
    let compress = module
        .load_function("owl_qsa_prepare_compress_f16")
        .expect("fn prepare_compress");
    let carry = module
        .load_function("owl_qsa_carry_update_f16")
        .expect("fn carry_update");

    // ---- raw store ----
    let t_raw = 4usize;
    let k_raw: Vec<f32> = (0..t_raw * D)
        .map(|i| ((i as f32 * 0.013) - 2.0).sin())
        .collect();
    let k_raw_bits = f16b(&k_raw);
    let slots = [2i32, 0, 3, 1];
    let ring_slots = 8usize;
    let mut dk = unsafe { stream.alloc::<u16>(k_raw_bits.len()) }.expect("alloc k");
    let mut ds = unsafe { stream.alloc::<i32>(slots.len()) }.expect("alloc slots");
    let mut dring = unsafe { stream.alloc::<u16>(ring_slots * D) }.expect("alloc ring");
    stream.memcpy_htod(&k_raw_bits, &mut dk).expect("htod k");
    stream.memcpy_htod(&slots, &mut ds).expect("htod slots");
    stream.memset_zeros(&mut dring).expect("zero ring");
    let (kp, _) = dk.device_ptr(&stream);
    let (sp, _) = ds.device_ptr(&stream);
    let (rp, _) = dring.device_ptr(&stream);
    let (ti, di) = (t_raw as i32, D as i32);
    unsafe {
        stream
            .launch_builder(&raw)
            .arg(&kp)
            .arg(&sp)
            .arg(&ti)
            .arg(&di)
            .arg(&rp)
            .launch(LaunchConfig {
                grid_dim: (t_raw as u32, 1, 1),
                block_dim: (D as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch raw");
    }
    let mut ring = vec![0u16; ring_slots * D];
    stream.memcpy_dtoh(&dring, &mut ring).expect("dtoh ring");
    for t in 0..t_raw {
        let s = slots[t] as usize;
        for d in 0..D {
            assert_eq!(
                ring[s * D + d],
                k_raw_bits[t * D + d],
                "raw store slot {s} row {t} d {d}"
            );
        }
    }

    // ---- compress：group 0 跨 chunk（2 carry + 2 current） ----
    let w: Vec<f32> = (0..D)
        .map(|i| ((i as f32 * 0.07) - 0.6).cos() * 0.3)
        .collect();
    let keys: Vec<Vec<f32>> = (0..6)
        .map(|g| {
            (0..D)
                .map(|d| ((g * 17 + d) as f32 * 0.019 - 1.0).sin() * 1.5)
                .collect()
        })
        .collect();
    // 逻辑位置：0,1 在 carry；2,3 在当前 chunk（base=2）
    let k_cur: Vec<f32> = keys[2..6].concat();
    let carry_buf: Vec<f32> = {
        let mut v = vec![0.0f32; 3 * D];
        v[D..2 * D].copy_from_slice(&keys[0]);
        v[2 * D..3 * D].copy_from_slice(&keys[1]);
        v
    };
    let (cos, sin) = qsa_ref_rope_row(0);
    let group_cos = f16b(&cos);
    let group_sin = f16b(&sin);
    let k_cur_bits = f16b(&k_cur);
    let carry_bits = f16b(&carry_buf);
    let w_bits = f16b(&w);
    let mut dkc = unsafe { stream.alloc::<u16>(k_cur_bits.len()) }.expect("alloc kc");
    let mut dcar = unsafe { stream.alloc::<u16>(carry_bits.len()) }.expect("alloc carry");
    let mut dcl = unsafe { stream.alloc::<i32>(1) }.expect("alloc clen");
    let mut dwn = unsafe { stream.alloc::<u16>(w_bits.len()) }.expect("alloc w");
    let mut dgc = unsafe { stream.alloc::<u16>(group_cos.len()) }.expect("alloc gcos");
    let mut dgs = unsafe { stream.alloc::<u16>(group_sin.len()) }.expect("alloc gsin");
    let mut dws = unsafe { stream.alloc::<i32>(1) }.expect("alloc work_seq");
    let mut dwg = unsafe { stream.alloc::<i32>(1) }.expect("alloc work_group");
    let mut dwslot = unsafe { stream.alloc::<i32>(1) }.expect("alloc work_slot");
    let mut dbase = unsafe { stream.alloc::<i32>(1) }.expect("alloc base");
    let mut dqs_c = unsafe { stream.alloc::<i32>(2) }.expect("alloc qstart compress");
    let mut dcomp = unsafe { stream.alloc::<f32>(8 * D) }.expect("alloc comp");
    stream.memcpy_htod(&k_cur_bits, &mut dkc).expect("htod kc");
    stream
        .memcpy_htod(&carry_bits, &mut dcar)
        .expect("htod carry");
    stream.memcpy_htod(&[2i32], &mut dcl).expect("htod clen");
    stream.memcpy_htod(&w_bits, &mut dwn).expect("htod w");
    stream.memcpy_htod(&group_cos, &mut dgc).expect("htod gcos");
    stream.memcpy_htod(&group_sin, &mut dgs).expect("htod gsin");
    stream
        .memcpy_htod(&[0i32], &mut dws)
        .expect("htod work_seq");
    stream
        .memcpy_htod(&[0i32], &mut dwg)
        .expect("htod work_group");
    stream
        .memcpy_htod(&[5i32], &mut dwslot)
        .expect("htod work_slot");
    stream.memcpy_htod(&[2i32], &mut dbase).expect("htod base");
    // 单请求 chunk：packed 段 [0,4)；group 0 的前两键在 carry
    stream
        .memcpy_htod(&[0i32, 4], &mut dqs_c)
        .expect("htod qstart compress");
    stream.memset_zeros(&mut dcomp).expect("zero comp");
    let (kcp, _) = dkc.device_ptr(&stream);
    let (carp, _) = dcar.device_ptr(&stream);
    let (clp, _) = dcl.device_ptr(&stream);
    let (wnp, _) = dwn.device_ptr(&stream);
    let (gcp, _) = dgc.device_ptr(&stream);
    let (gsp, _) = dgs.device_ptr(&stream);
    let (wsp, _) = dws.device_ptr(&stream);
    let (wgp, _) = dwg.device_ptr(&stream);
    let (wslotp, _) = dwslot.device_ptr(&stream);
    let (basep, _) = dbase.device_ptr(&stream);
    let (qscp, _) = dqs_c.device_ptr(&stream);
    let (compp, _) = dcomp.device_ptr(&stream);
    let eps = 1e-6f32;
    let (ti2, di2, ri2, wi2) = (4i32, D as i32, R as i32, 1i32);
    unsafe {
        stream
            .launch_builder(&compress)
            .arg(&kcp)
            .arg(&carp)
            .arg(&clp)
            .arg(&wnp)
            .arg(&gcp)
            .arg(&gsp)
            .arg(&wsp)
            .arg(&wgp)
            .arg(&wslotp)
            .arg(&basep)
            .arg(&qscp)
            .arg(&kcp)
            .arg(&ti2)
            .arg(&di2)
            .arg(&ri2)
            .arg(&wi2)
            .arg(&eps)
            .arg(&compp)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (D as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch compress");
    }
    let mut comp = vec![0.0f32; 8 * D];
    stream.memcpy_dtoh(&dcomp, &mut comp).expect("dtoh comp");
    let keys_r: Vec<Vec<f32>> = keys.iter().map(|r| f16v(&f16b(r))).collect();
    let w_r = f16v(&w_bits);
    let cos_r = f16v(&group_cos);
    let sin_r = f16v(&group_sin);
    let want = cpu_compress(&keys_r[..4], &w_r, &cos_r, &sin_r, eps);
    let mut max_err = 0.0f32;
    for d in 0..D {
        max_err = max_err.max((comp[5 * D + d] - want[d]).abs());
    }
    assert!(max_err < 1e-4, "compress 超差: {max_err:.3e}");

    // ---- compress f16 输出（生产 cache 档）：同输入、末位输出块换 f16 ----
    let compress16 = module
        .load_function("owl_qsa_prepare_compress_f16out")
        .expect("fn prepare_compress_f16out");
    let mut dcomp16 = unsafe { stream.alloc::<u16>(8 * D) }.expect("alloc comp16");
    stream.memset_zeros(&mut dcomp16).expect("zero comp16");
    let (comp16p, _) = dcomp16.device_ptr(&stream);
    unsafe {
        stream
            .launch_builder(&compress16)
            .arg(&kcp)
            .arg(&carp)
            .arg(&clp)
            .arg(&wnp)
            .arg(&gcp)
            .arg(&gsp)
            .arg(&wsp)
            .arg(&wgp)
            .arg(&wslotp)
            .arg(&basep)
            .arg(&qscp)
            .arg(&kcp)
            .arg(&ti2)
            .arg(&di2)
            .arg(&ri2)
            .arg(&wi2)
            .arg(&eps)
            .arg(&comp16p)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (D as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch compress f16out");
    }
    let mut comp16 = vec![0u16; 8 * D];
    stream
        .memcpy_dtoh(&dcomp16, &mut comp16)
        .expect("dtoh comp16");
    let comp16f = f16v(&comp16);
    let mut max_err16 = 0.0f32;
    for d in 0..D {
        max_err16 = max_err16.max((comp16f[5 * D + d] - want[d]).abs());
    }
    assert!(max_err16 < 2e-3, "compress f16out 超差: {max_err16:.3e}");
    eprintln!("[qsa_prepare_compress] f32 max_err={max_err:.3e} / f16 max_err={max_err16:.3e} OK");

    // ---- carry update：qlen=1，carry 2 行 → 新 carry 3 行 ----
    let qstart = [0i32, 1];
    let base = [10i32];
    let k_one: Vec<f32> = (0..D).map(|d| (d as f32 * 0.031 - 0.7).cos()).collect();
    let k_one_bits = f16b(&k_one);
    let mut dk1 = unsafe { stream.alloc::<u16>(k_one_bits.len()) }.expect("alloc k1");
    let mut dqs = unsafe { stream.alloc::<i32>(2) }.expect("alloc qstart");
    let mut db = unsafe { stream.alloc::<i32>(1) }.expect("alloc base");
    let mut dci = unsafe { stream.alloc::<u16>(carry_bits.len()) }.expect("alloc carry in");
    let mut dcli = unsafe { stream.alloc::<i32>(1) }.expect("alloc clen in");
    let mut dco = unsafe { stream.alloc::<u16>(3 * D) }.expect("alloc carry out");
    let dclo = unsafe { stream.alloc::<i32>(1) }.expect("alloc clen out");
    stream.memcpy_htod(&k_one_bits, &mut dk1).expect("htod k1");
    stream.memcpy_htod(&qstart, &mut dqs).expect("htod qstart");
    stream.memcpy_htod(&base, &mut db).expect("htod base");
    stream
        .memcpy_htod(&carry_bits, &mut dci)
        .expect("htod carry in");
    stream
        .memcpy_htod(&[2i32], &mut dcli)
        .expect("htod clen in");
    stream.memset_zeros(&mut dco).expect("zero carry out");
    let (k1p, _) = dk1.device_ptr(&stream);
    let (qsp, _) = dqs.device_ptr(&stream);
    let (bp, _) = db.device_ptr(&stream);
    let (cip, _) = dci.device_ptr(&stream);
    let (clip, _) = dcli.device_ptr(&stream);
    let (cop, _) = dco.device_ptr(&stream);
    let (clop, _) = dclo.device_ptr(&stream);
    let (s1, d1, t1) = (1i32, D as i32, 1i32);
    unsafe {
        stream
            .launch_builder(&carry)
            .arg(&k1p)
            .arg(&qsp)
            .arg(&bp)
            .arg(&cip)
            .arg(&clip)
            .arg(&k1p)
            .arg(&s1)
            .arg(&d1)
            .arg(&t1)
            .arg(&cop)
            .arg(&clop)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (D as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch carry");
    }
    let mut co = vec![0u16; 3 * D];
    let mut clo = [0i32; 1];
    stream.memcpy_dtoh(&dco, &mut co).expect("dtoh carry");
    stream.memcpy_dtoh(&dclo, &mut clo).expect("dtoh clen");
    assert_eq!(clo[0], 3, "carry len");
    let co = f16v(&co);
    let keys01 = f16v(&carry_bits);
    let want0 = &keys01[D..2 * D]; // pos 8
    let want1 = &keys01[2 * D..3 * D]; // pos 9
    let want2 = &f16v(&k_one_bits); // pos 10
    for d in 0..D {
        assert!((co[d] - want0[d]).abs() < 1e-6, "carry[0][{d}]");
        assert!((co[D + d] - want1[d]).abs() < 1e-6, "carry[1][{d}]");
        assert!((co[2 * D + d] - want2[d]).abs() < 1e-6, "carry[2][{d}]");
    }
}

/// 1D NeoX RoPE 的 group 首 token 行（cos/sin 各 R）。
fn qsa_ref_rope_row(pos: usize) -> (Vec<f32>, Vec<f32>) {
    let theta = 1e6f32;
    let half = R / 2;
    let mut cos = vec![0.0f32; R];
    let mut sin = vec![0.0f32; R];
    for j in 0..half {
        let angle = pos as f32 * theta.powf(-2.0 * j as f32 / R as f32);
        let c = angle.cos();
        let s = angle.sin();
        cos[j] = c;
        cos[j + half] = c;
        sin[j] = s;
        sin[j + half] = s;
    }
    (cos, sin)
}
