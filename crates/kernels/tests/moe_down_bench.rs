//! **down 专家 GEMM 台子**（2026-12-12）：生产几何 k=I=512 的 grouped W4A16 down，
//! 扫 `GUD_BK`（256 两级 / 512 单级）与路由形状（t=3/5 ⇒ 24/40 entries）。
//!
//! 质量门：两个 BK 档输出**逐字节**相同（k 升序、mma 步序不变）。
//! 字节账：权重 = 活跃专家 × H×I×0.5 B；A = entries × I × 2 B × (rows/32)（每 CTA 重读）。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!        -p owl-kernels --test moe_down_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_RW: &str = include_str!("../cu/elems/moe_down_rowwarp.cu");
const H: usize = 2048; // rows（输出）
const I: usize = 512; // cols（k）
const E: usize = 256;
const K: usize = 8;

fn compile(ctx: &Arc<CudaContext>, defs: &[&str]) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86".into()),
            include_paths: vec!["/usr/local/cuda/include".into()],
            options: defs.iter().map(|d| format!("-D{d}")).collect(),
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function("owl_moe_expert_gemm_w4a16_v2_f16")
        .expect("fn")
}

fn nibbles(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xFF) as u8
        })
        .collect()
}

/// L2 冲刷核（写满一块 ≥ L2 的缓冲；生产是每层冷 DRAM，台子必须模拟）。
const FLUSH_SRC: &str = r#"
extern "C" __global__ void l2_flush(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 1.0f;
}
"#;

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

/// 生产路由形状：t 个 token × K 个不同专家（每专家 1 行）。
fn lay(t: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let n = t * K;
    let mut off = vec![0f32; E + 1];
    let mut src = Vec::with_capacity(n);
    let mut acc = 0usize;
    let mut active = 0usize;
    for e in 0..E {
        off[e] = acc as f32;
        let mut rows = Vec::new();
        for j in 0..t {
            for s in 0..K {
                if (j * K + s) % E == e {
                    rows.push(j);
                }
            }
        }
        if !rows.is_empty() {
            active += 1;
        }
        for r in rows {
            src.push(r as f32);
        }
        acc = src.len();
    }
    off[E] = acc as f32;
    assert_eq!(acc, n);
    (off, src, active)
}

#[test]
fn down_bk_sweep() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[bench] device = {}", ctx.name().unwrap_or_default());

    // 权重：所有 E 个专家（核按 ex 直接索引）
    let wlen = E * H * I / 2;
    let w = nibbles(wlen, 0x1111);
    let groups = I / 32; // 16
    let s: Vec<u16> = (0..E * H * groups)
        .map(|i| 0x3C00u16 ^ (i as u16 & 0x3F))
        .collect();
    let zp: Vec<u32> = nibbles(E * H.div_ceil(8) * groups, 0x2222)
        .iter()
        .map(|&b| b as u32)
        .collect();

    let mut d_w = unsafe { stream.alloc::<u8>(wlen) }.unwrap();
    let mut d_s = unsafe { stream.alloc::<u16>(s.len()) }.unwrap();
    let mut d_z = unsafe { stream.alloc::<u32>(zp.len()) }.unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_z).unwrap();

    eprintln!("[bench] compile BK256 ...");
    let f256 = compile(&ctx, &[]);
    eprintln!("[bench] compile BK256 ok");
    eprintln!("[bench] compile BK512 ...");
    let f512 = compile(&ctx, &["GUD_BK=512"]);
    let fcm = compile(&ctx, &["GUD_COMPACT=1"]);
    let frw = {
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            SRC_RW,
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_86".into()),
                include_paths: vec!["/usr/local/cuda/include".into()],
                ..Default::default()
            },
        )
        .expect("nvrtc rw");
        ctx.load_module(ptx)
            .expect("mod rw")
            .load_function("owl_moe_down_rowwarp8_f16")
            .expect("rw")
    };
    let idsfn = {
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            SRC,
            cudarc::nvrtc::CompileOptions {
                arch: Some("compute_86".into()),
                include_paths: vec!["/usr/local/cuda/include".into()],
                options: vec!["-DGUD_COMPACT=2".into()],
                ..Default::default()
            },
        )
        .expect("nvrtc ids");
        ctx.load_module(ptx)
            .expect("mod ids")
            .load_function("owl_moe_expert_gemm_w4a16_v2_ids_f16")
            .expect("fn ids")
    };
    eprintln!("[bench] compile BK512 ok");
    let (wp, _) = d_w.device_ptr(&stream);
    let (sp, _) = d_s.device_ptr(&stream);
    let (zp_, _) = d_z.device_ptr(&stream);

    for &t in &[3usize, 5usize] {
        let n = t * K;
        // **散列路由**（贴近生产）：第 y 个 entry 的专家 = (y*97+13)%E
        let ids: Vec<u32> = (0..t * K).map(|y| ((y * 97 + 13) % E) as u32).collect();
        let mut off = vec![0f32; E + 1];
        let mut src = vec![0f32; 0];
        for e in 0..E {
            off[e] = src.len() as f32;
            for (y, &id) in ids.iter().enumerate() {
                if id as usize == e {
                    src.push((y / K) as f32);
                }
            }
        }
        off[E] = src.len() as f32;
        let active = ids.iter().collect::<std::collections::HashSet<_>>().len();
        eprintln!(
            "[dbg] t={t} n={} ids0..4={:?} off[ids0]={:?} src0..4={:?}",
            t * K,
            &ids[..4.min(ids.len())],
            ids[..4.min(ids.len())]
                .iter()
                .map(|&i| (off[i as usize], off[i as usize + 1]))
                .collect::<Vec<_>>(),
            &src[..4.min(src.len())]
        );
        let mut d_x = unsafe { stream.alloc::<u16>(t * I) }.unwrap();
        let mut d_off = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
        let mut d_src = unsafe { stream.alloc::<f32>(n) }.unwrap();
        let mut d_y1 = unsafe { stream.alloc::<u16>(n * H) }.unwrap();
        let mut d_y2 = unsafe { stream.alloc::<u16>(n * H) }.unwrap();
        // 核内按 **f32** 读 ids（router 的 ids 就是整数 f32）；u32 上传会被当
        // 1.8e-44 的小数 ⇒ (int)=0 ⇒ ex=0 ⇒ 全早退（本台子自纠的坑）。
        let ids_f: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
        let mut d_ids = unsafe { stream.alloc::<f32>(n) }.unwrap();
        stream.memcpy_htod(&ids_f, &mut d_ids).unwrap();
        let (idp, _) = d_ids.device_ptr(&stream);
        let x: Vec<u16> = (0..t * I)
            .map(|i| half::f16::from_f32(((i % 89) as f32 / 89.0) - 0.5).to_bits())
            .collect();
        stream.memcpy_htod(&x, &mut d_x).unwrap();
        stream.memcpy_htod(&off, &mut d_off).unwrap();
        stream.memcpy_htod(&src, &mut d_src).unwrap();
        let (xp, _) = d_x.device_ptr(&stream);
        let (ofp, _) = d_off.device_ptr(&stream);
        let (srp, _) = d_src.device_ptr(&stream);
        let (y1p, _) = d_y1.device_ptr(&stream);
        let (y2p, _) = d_y2.device_ptr(&stream);
        let (nn, rows, cols, gps, ee) = (n as i32, H as i32, I as i32, groups as i32, E as i32);
        let cfg = LaunchConfig {
            grid_dim: ((H / 32) as u32, E as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (si, zi) = (0i32, 1i32);
        let launch = |f: &CudaFunction, yp: &u64| unsafe {
            stream
                .launch_builder(f)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(&srp)
                .arg(&srp)
                .arg(yp)
                .arg(&si)
                .arg(&zi)
                .launch(cfg)
                .expect("down");
        };
        // 两档都先跑一遍 + 逐字节门
        launch(&f256, &y1p);
        launch(&f512, &y2p);
        stream.synchronize().unwrap();
        let mut a = vec![0u16; n * H];
        let mut b = vec![0u16; n * H];
        stream.memcpy_dtoh(&d_y1, &mut a).unwrap();
        stream.memcpy_dtoh(&d_y2, &mut b).unwrap();
        stream.synchronize().unwrap();
        let bad = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
        eprintln!("[check] t={t} BK256 vs BK512 不同 {bad}/{}", n * H);
        assert_eq!(bad, 0, "BK 档输出不逐字节同（t={t}）");

        let u256 = time_us(&stream, || launch(&f256, &y1p));
        let u512 = time_us(&stream, || launch(&f512, &y2p));
        // **空 CTA 税**：生产 grid.y = E = 256，但活跃专家只有 n 个（本台子活跃者
        // 恰为 0..n-1）⇒ 用 grid.y = n 直接量"少调度 (E-n) 行"的收益。
        let cfg_n = LaunchConfig {
            grid_dim: ((H / 32) as u32, n as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch_n = |f: &CudaFunction, yp: &u64| unsafe {
            stream
                .launch_builder(f)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(&srp)
                .arg(&srp)
                .arg(yp)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_n)
                .expect("down n-grid");
        };
        launch_n(&f256, &y1p);
        stream.synchronize().unwrap();
        let unm = time_us(&stream, || launch_n(&f256, &y1p));
        // 紧凑档（grid.y = n + 核内"第 y 个非空专家"扫描）：生产可用的形态
        launch_n(&fcm, &y2p);
        stream.synchronize().unwrap();
        {
            let mut a = vec![0u16; n * H];
            let mut b = vec![0u16; n * H];
            stream.memcpy_dtoh(&d_y1, &mut a).unwrap();
            stream.memcpy_dtoh(&d_y2, &mut b).unwrap();
            stream.synchronize().unwrap();
            let bad = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            eprintln!("[check] t={t} compact vs 全 grid 不同 {bad}/{}", n * H);
            assert_eq!(bad, 0, "compact 档输出不逐字节同（t={t}）");
        }
        let ucm = time_us(&stream, || launch_n(&fcm, &y2p));
        let cfg_ids = LaunchConfig {
            grid_dim: ((H / 32) as u32, n as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch_ids = |yp: &u64| unsafe {
            stream
                .launch_builder(&idsfn)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(&srp)
                .arg(&srp)
                .arg(&idp)
                .arg(yp)
                .arg(&si)
                .arg(&zi)
                .launch(cfg_ids)
                .expect("ids");
        };
        launch(&f256, &y1p);
        // **先清零 y2**（否则 y2 里是 BK512 的逐位同值 ⇒ 0 diffs 假阳性）
        stream.memset_zeros(&mut d_y2).unwrap();
        launch_ids(&y2p);
        stream.synchronize().unwrap();
        {
            let mut a = vec![0u16; n * H];
            let mut b = vec![0u16; n * H];
            stream.memcpy_dtoh(&d_y1, &mut a).unwrap();
            stream.memcpy_dtoh(&d_y2, &mut b).unwrap();
            stream.synchronize().unwrap();
            let bad = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            let nz = b.iter().filter(|v| **v != 0).count();
            eprintln!("[check] t={t} ids-map vs 全 grid 不同 {bad}/{} · ids 输出非零 {nz}（活跃专家 {active}）", n * H);
            assert!(nz > 0, "t={t}: ids 档输出全 0（早退）⇒ 台子无效");
            assert_eq!(bad, 0, "ids 档输出不逐字节同（t={t}）");
        }
        let cfg_rw = LaunchConfig {
            grid_dim: ((H / 4) as u32, n as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let one_i = 1i32;
        let launch_rw = |yp: &u64| unsafe {
            stream
                .launch_builder(&frw)
                .arg(&xp)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(yp)
                .launch(cfg_rw)
                .expect("rw");
        };
        // 统一口径：**entry 序 A**（生产 down 的 act 就是 dispatch 序）——
        // 按 src_row 把 token 序广播成 [n, I]，两个核都吃同一份（gsrc=0）。
        let mut xe = vec![0u16; n * I];
        for m in 0..n {
            let r = src[m] as usize;
            xe[m * I..(m + 1) * I].copy_from_slice(&x[r * I..(r + 1) * I]);
        }
        let mut d_xe = unsafe { stream.alloc::<u16>(n * I) }.unwrap();
        stream.memcpy_htod(&xe, &mut d_xe).unwrap();
        let (xep, _) = d_xe.device_ptr(&stream);
        let cfg_e = LaunchConfig {
            grid_dim: ((H / 32) as u32, E as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let launch_e = |f: &CudaFunction, yp: &u64| unsafe {
            stream
                .launch_builder(f)
                .arg(&xep)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(&srp)
                .arg(&srp)
                .arg(yp)
                .arg(&si)
                .arg(&si)
                .launch(cfg_e)
                .expect("e");
        };
        let launch_rw2 = |yp: &u64| unsafe {
            stream
                .launch_builder(&frw)
                .arg(&xep)
                .arg(&ofp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp_)
                .arg(&nn)
                .arg(&rows)
                .arg(&cols)
                .arg(&gps)
                .arg(&ee)
                .arg(&idp)
                .arg(&one_i)
                .arg(yp)
                .launch(cfg_rw)
                .expect("rw");
        };
        stream.memset_zeros(&mut d_y2).unwrap();
        launch_e(&f256, &y1p);
        launch_rw2(&y2p);
        stream.synchronize().unwrap();
        let mut a = vec![0u16; n * H];
        let mut b = vec![0u16; n * H];
        stream.memcpy_dtoh(&d_y1, &mut a).unwrap();
        stream.memcpy_dtoh(&d_y2, &mut b).unwrap();
        stream.synchronize().unwrap();
        let nz = b.iter().filter(|v| **v != 0).count();
        let (mut worst, mut amax) = (0.0f32, 1e-9f32);
        for (x, y) in a.iter().zip(b.iter()) {
            let fx = half::f16::from_bits(*x).to_f32();
            let fy = half::f16::from_bits(*y).to_f32();
            worst = worst.max((fx - fy).abs());
            amax = amax.max(fx.abs());
        }
        eprintln!(
            "[rw] t={t} 非零 {nz}/{} | max|diff| {worst:.3e}（max|y| {amax:.3e}）",
            n * H
        );
        assert!(nz > 0, "rowwarp 输出全 0");
        assert!(
            worst < 1e-2 * amax.max(1.0),
            "rowwarp 与 gud_body 差过大: {worst}"
        );
        let urw = time_us(&stream, || launch_rw2(&y2p));
        eprintln!("[rw] t={t} rowwarp {urw:6.2} µs（grid {}x{}）", H / 4, E);
        let uids = time_us(&stream, || launch_ids(&y2p));
        // **冷态口径**：每次发射前冲刷 L2（写 48MB），并用"纯冲刷"时间减账。
        let mut flap = {
            let ptx = cudarc::nvrtc::compile_ptx(FLUSH_SRC).expect("nvrtc flush");
            ctx.load_module(ptx)
                .expect("mod flush")
                .load_function("l2_flush")
                .expect("fn flush")
        };
        let mut d_fl = unsafe { stream.alloc::<f32>(12_000_000) }.unwrap(); // 48 MB
        let (flp, _) = d_fl.device_ptr(&stream);
        let fn_ = 12_000_000i32;
        let fcfg = LaunchConfig {
            grid_dim: ((12_000_000usize).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let flush = |f: &mut cudarc::driver::CudaFunction| unsafe {
            stream
                .launch_builder(f)
                .arg(&flp)
                .arg(&fn_)
                .launch(fcfg)
                .expect("flush");
        };
        let flush_us = time_us(&stream, || flush(&mut flap));
        let cold_old = time_us(&stream, || {
            flush(&mut flap);
            launch(&f256, &y1p);
        }) - flush_us;
        let cold_ids = time_us(&stream, || {
            flush(&mut flap);
            launch_ids(&y2p);
        }) - flush_us;
        eprintln!(
            "[cold] t={t} flush={flush_us:6.2} µs | 现状 {cold_old:6.2} µs | ids {cold_ids:6.2} µs"
        );
        let wbytes = (active * H * I / 2) as f64;
        let abytes = (n * I * 2 * (H / 32)) as f64; // 每 CTA 重读整份 A
        for (tag, us) in [
            ("BK256 gy=E", u256),
            ("BK512 gy=E", u512),
            ("BK256 gy=n", unm),
            ("compact gy=n", ucm),
            ("ids gy=n", uids),
        ] {
            eprintln!(
                "[bench] t={t} {tag}: {us:6.2} µs | 权重 {:.1} MB + A {:.1} MB = {:.1} MB ⇒ {:.0} GB/s（权重口径 {:.0}）",
                wbytes / 1e6,
                abytes / 1e6,
                (wbytes + abytes) / 1e6,
                (wbytes + abytes) / (us * 1e-6) / 1e9,
                wbytes / (us * 1e-6) / 1e9
            );
        }
    }
}
