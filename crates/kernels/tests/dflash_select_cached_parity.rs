//! `owl_dflash_select_bf16` shared-codebook 缓存版：
//! 与旧版（ref_dflash_select_legacy.cu）逐位对拍 + 同形状台子。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!        -p owl-kernels --test dflash_select_cached_parity -- --nocapture`
use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const NEW_SRC: &str = include_str!("../cu/dflash/dflash_select.cu");
const OLD_SRC: &str = include_str!("ref_dflash_select_legacy.cu");

fn bf16_bits(v: f32) -> u16 {
    half::bf16::from_f32(v).to_bits()
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}

#[test]
fn dflash_select_cached_matches_legacy() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    let ptx_new = cudarc::nvrtc::compile_ptx_with_opts(
        NEW_SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc new");
    let ptx_old = cudarc::nvrtc::compile_ptx_with_opts(
        OLD_SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc old");
    let m_new = ctx.load_module(ptx_new).expect("mod new");
    let m_old = ctx.load_module(ptx_old).expect("mod old");
    let f_new = m_new
        .load_function("owl_dflash_select_bf16")
        .expect("new fn");
    let f_old = m_old
        .load_function("owl_dflash_select_bf16")
        .expect("old fn");

    const S: usize = 7;
    const K: usize = 16;
    const R: usize = 256;
    const V: usize = 64;
    const N: usize = S * (K * K + 1);

    let mut seed = 0x1234_5678_9abc_def0u64;
    let cand: Vec<f32> = (0..S * K)
        .map(|_| (lcg(&mut seed) % V as u64) as f32)
        .collect();
    let unary: Vec<f32> = (0..S * K)
        .map(|_| ((lcg(&mut seed) % 2000) as f32 - 1000.0) / 1000.0)
        .collect();
    let proj: Vec<u16> = (0..S * R)
        .map(|_| bf16_bits(((lcg(&mut seed) % 2000) as f32 - 1000.0) / 1000.0))
        .collect();
    let anchor = vec![(V / 2) as f32];
    let a_tab: Vec<u16> = (0..V * R)
        .map(|_| bf16_bits(((lcg(&mut seed) % 2000) as f32 - 1000.0) / 1000.0))
        .collect();
    let b_tab: Vec<u16> = (0..V * R)
        .map(|_| bf16_bits(((lcg(&mut seed) % 2000) as f32 - 1000.0) / 1000.0))
        .collect();

    let (mut d_cand, mut d_unary, mut d_proj, mut d_anchor, mut d_a, mut d_b);
    let (mut d_new, mut d_old);
    unsafe {
        d_cand = stream.alloc::<f32>(cand.len()).unwrap();
        d_unary = stream.alloc::<f32>(unary.len()).unwrap();
        d_proj = stream.alloc::<u16>(proj.len()).unwrap();
        d_anchor = stream.alloc::<f32>(1).unwrap();
        d_a = stream.alloc::<u16>(a_tab.len()).unwrap();
        d_b = stream.alloc::<u16>(b_tab.len()).unwrap();
        d_new = stream.alloc::<f32>(N).unwrap();
        d_old = stream.alloc::<f32>(N).unwrap();
    }
    stream.memcpy_htod(&cand, &mut d_cand).unwrap();
    stream.memcpy_htod(&unary, &mut d_unary).unwrap();
    stream.memcpy_htod(&proj, &mut d_proj).unwrap();
    stream.memcpy_htod(&anchor, &mut d_anchor).unwrap();
    stream.memcpy_htod(&a_tab, &mut d_a).unwrap();
    stream.memcpy_htod(&b_tab, &mut d_b).unwrap();
    let (cp, _) = d_cand.device_ptr(&stream);
    let (up, _) = d_unary.device_ptr(&stream);
    let (pp, _) = d_proj.device_ptr(&stream);
    let (ap, _) = d_anchor.device_ptr(&stream);
    let (atp, _) = d_a.device_ptr(&stream);
    let (btp, _) = d_b.device_ptr(&stream);
    let (np, _) = d_new.device_ptr(&stream);
    let (op, _) = d_old.device_ptr(&stream);

    let launch = |f: &cudarc::driver::CudaFunction, out: u64| unsafe {
        stream
            .launch_builder(f)
            .arg(&cp)
            .arg(&up)
            .arg(&pp)
            .arg(&ap)
            .arg(&atp)
            .arg(&btp)
            .arg(&(S as i32))
            .arg(&(K as i32))
            .arg(&(R as i32))
            .arg(&out)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch");
    };

    launch(&f_new, np);
    launch(&f_old, op);
    stream.synchronize().unwrap();

    let mut got = vec![0f32; N];
    let mut want = vec![0f32; N];
    stream.memcpy_dtoh(&d_new, &mut got).unwrap();
    stream.memcpy_dtoh(&d_old, &mut want).unwrap();
    stream.synchronize().unwrap();
    let bad = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("[dflash-select] 逐位不同 {bad}/{N}，worst|Δ|={worst:e}");

    // 同形状台子：单发耗时（200 发取最优窗口）。
    let bench = |f: &cudarc::driver::CudaFunction, out: u64| -> f64 {
        for _ in 0..10 {
            launch(f, out);
        }
        stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..100 {
                launch(f, out);
            }
            stream.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 100.0);
        }
        best
    };
    let t_new = bench(&f_new, np);
    let t_old = bench(&f_old, op);
    eprintln!(
        "[dflash-select] 新 shared={t_new:.1} µs | 旧 global={t_old:.1} µs | {:.2}x",
        t_old / t_new
    );

    assert_eq!(bad, 0, "shared 缓存版与旧版不是逐位一致");
}
