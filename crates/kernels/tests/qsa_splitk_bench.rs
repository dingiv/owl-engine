//! QSA int8 split-K + LSE merge: scaling bench (no server).
//! `OWL_TEST_DEVICE=3 cargo test -p owl-kernels --test qsa_splitk_bench -- --nocapture`
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};
use std::time::Instant;

#[test]
fn qsa_int8_splitk_merge() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        return;
    };
    let (t, hq, hkv, d, page, w) = (8usize, 32usize, 8usize, 256usize, 32usize, 2051usize);
    let g = hq / hkv;
    let cap = 2048usize;
    let nb = cap.div_ceil(page);
    let ctx = CudaContext::new(ord).unwrap();
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let src = include_str!("../cu/attn/qsa_sparse_attention.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .unwrap();
    let m = ctx.load_module(ptx).unwrap();
    let fs = m
        .load_function("owl_qsa_sparse_attention_paged_int8_split")
        .unwrap();
    let fm = m
        .load_function("owl_qsa_sparse_attention_paged_int8_merge")
        .unwrap();
    let q: Vec<u16> = (0..t * hq * d)
        .map(|i| half::f16::from_f32(((i * 37 % 97) as f32 / 97.0 - 0.5) * 0.1).to_bits())
        .collect();
    let k: Vec<i8> = (0..nb * page * hkv * d)
        .map(|i| ((i * 13 % 255) as i32 - 127) as i8)
        .collect();
    let v: Vec<i8> = (0..nb * page * hkv * d)
        .map(|i| ((i * 17 % 255) as i32 - 127) as i8)
        .collect();
    let ks: Vec<u16> = (0..nb * page * hkv * 8)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let vs: Vec<u16> = (0..nb * page * hkv)
        .map(|_| half::f16::from_f32(0.01).to_bits())
        .collect();
    let gate: Vec<u16> = (0..t * hq * d)
        .map(|i| half::f16::from_f32(((i * 29 % 89) as f32 / 89.0 - 0.5) * 0.2).to_bits())
        .collect();
    let bt: Vec<f32> = (0..nb).map(|i| i as f32).collect();
    let req = vec![0i32; t];
    let valid = vec![cap as i32; t];
    let mut sel = vec![-1i32; t * w];
    for ti in 0..t {
        for j in 0..cap {
            sel[ti * w + j] = j as i32;
        }
    }
    macro_rules! up {
        ($v:expr) => {{
            let mut d = unsafe { stream.alloc::<_>($v.len()).unwrap() };
            stream.memcpy_htod(&$v, &mut d).unwrap();
            d
        }};
    }
    let mut dq = up!(q);
    let mut dk = up!(k);
    let mut dv = up!(v);
    let mut dks = up!(ks);
    let mut dvs = up!(vs);
    let mut dg = up!(gate);
    let mut dsel = up!(sel);
    let mut dval = up!(valid);
    let mut dbt = up!(bt);
    let mut drq = up!(req);
    let (qp, _) = dq.device_ptr(&stream);
    let (kp, _) = dk.device_ptr(&stream);
    let (vp, _) = dv.device_ptr(&stream);
    let (ksp, _) = dks.device_ptr(&stream);
    let (vsp, _) = dvs.device_ptr(&stream);
    let (gp, _) = dg.device_ptr(&stream);
    let (sp, _) = dsel.device_ptr(&stream);
    let (valp, _) = dval.device_ptr(&stream);
    let (btp, _) = dbt.device_ptr(&stream);
    let (rqp, _) = drq.device_ptr(&stream);
    let (ti, hqi, hkvi, di, wi) = (t as i32, hq as i32, hkv as i32, d as i32, w as i32);
    let (pi, mpi) = (page as i32, nb as i32);

    let mut outs = vec![];
    for splits in [1usize, 2, 4, 8] {
        let chunk = (w + splits - 1) / splits;
        let smem = (4 * (g * chunk + 2 * g * d + g * 8 + g)) as u32;
        let mut dpart = unsafe { stream.alloc::<f32>(splits * t * hkv * g * (d + 2)).unwrap() };
        let mut dout = unsafe { stream.alloc::<u16>(t * hq * d).unwrap() };
        let (pp, _) = dpart.device_ptr(&stream);
        let (op, _) = dout.device_ptr(&stream);
        let si = splits as i32;
        let launch = || unsafe {
            stream
                .launch_builder(&fs)
                .arg(&qp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&vp)
                .arg(&vsp)
                .arg(&gp)
                .arg(&sp)
                .arg(&valp)
                .arg(&btp)
                .arg(&rqp)
                .arg(&sp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&wi)
                .arg(&pi)
                .arg(&mpi)
                .arg(&si)
                .arg(&pp)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, hkv as u32, splits as u32),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem,
                })
                .unwrap();
            stream
                .launch_builder(&fm)
                .arg(&pp)
                .arg(&gp)
                .arg(&ti)
                .arg(&hqi)
                .arg(&hkvi)
                .arg(&di)
                .arg(&si)
                .arg(&op)
                .launch(LaunchConfig {
                    grid_dim: (t as u32, hkv as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            stream.synchronize().unwrap();
        };
        launch();
        let t0 = Instant::now();
        for _ in 0..20 {
            launch();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
        let mut bits = vec![0u16; t * hq * d];
        stream.memcpy_dtoh(&dout, &mut bits).unwrap();
        let vals: Vec<f32> = bits
            .iter()
            .map(|x| half::f16::from_bits(*x).to_f32())
            .collect();
        println!("[qsa-splitk] splits={splits:<2} {us:8.1} µs/launch");
        outs.push(vals);
    }
    let mut md = 0f32;
    for a in &outs[0] {
        for b in outs.iter() {}
    } // keep first
    for (i, x) in outs[0].iter().enumerate() {
        for o in &outs[1..] {
            md = md.max((x - o[i]).abs());
        }
    }
    println!("[qsa-splitk] splits=1 vs 2/4/8 f16 max|Δ|={md:.3e}");
}
