//! **gu v2 vs v3（两级寄存器预取 ping-pong）单元台子**（2026-12-14）
//!
//! 被测（同一份 `cu/elems/moe_expert_gate_up_w4a16_v2.cu`，两个入口）：
//!   ① `owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16` —— 生产现役（1 级预取）
//!   ② `owl_moe_expert_gate_up_silu_w4a16_v3_gsrc_f16` —— 2 级 ping-pong 预取
//!
//! 判据（权威总账 §7 第 1 条）：**v3 ≥ 800 GB/s** 且与 v2 **逐字节相同**。
//! 生产几何：I=512 行（gate/up 各 32 行/CTA）、H=2048、E=256、grid=(16,256)。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release -p owl-kernels \
//!   --test gu3_pp_bench -- --nocapture
//! ```

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/elems/moe_expert_gate_up_w4a16_v2.cu");

fn compile_src(ctx: &Arc<CudaContext>, src: &str, entry: &str) -> CudaFunction {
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

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    compile_src(ctx, SRC, entry)
}

/// 消融：砍掉 up 那一半（1 个 mma + 一半 dequant）——量「计算曝光」值多少
fn ablate_up(src: &str) -> String {
    src.replace("gu2_pair_h2(p10[0], p10[4], s2u[qg], z2u[qg], u00, u01);",
                "u00 = 0; u01 = 0;")
        .replace(
            "asm volatile(\n                    \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n                    \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n\"\n                    : \"+f\"(c1[0]), \"+f\"(c1[1]), \"+f\"(c1[2]), \"+f\"(c1[3])\n                    : \"r\"(a0), \"r\"(a0), \"r\"(a2), \"r\"(a2), \"r\"(u00), \"r\"(u01));",
            "c1[0] += 0.f;")
}

/// 消融：把 scale/zp 的地址钉死到基址（结果错，只为量「这 6 条 load 的延迟值多少」）
fn ablate_sz(src: &str) -> String {
    // 只钉死 v2 体里那 6 条 load 的地址（整行替换，避免踩到 v3 宏里的 `q0i_`）
    src.replace(
        "const uint4 gv = *reinterpret_cast<const uint4*>(sge + (size_t)wn * groups + q0i);",
        "const uint4 gv = make_uint4(0x3c003c00u,0x3c003c00u,0x3c003c00u,0x3c003c00u);",
    )
    .replace(
        "const uint4 uv = *reinterpret_cast<const uint4*>(sue + (size_t)wn * groups + q0i);",
        "const uint4 uv = make_uint4(0x3c003c00u,0x3c003c00u,0x3c003c00u,0x3c003c00u);",
    )
    .replace(
        "const size_t zi = (size_t)(wn >> 3) * groups + q0i;",
        "const size_t zi = 0;",
    )
}

#[test]
fn gu_v3_pp_vs_v2() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();

    const H: usize = 2048;
    const I: usize = 512;
    const E: usize = 256;
    const GROUPS: usize = H / 32;
    const TMAX: usize = 64;

    let wg: Vec<u8> = (0..E * I * (H / 2)).map(|i| (i as u8) ^ 0x5A).collect();
    let sg: Vec<u16> = (0..E * I * GROUPS)
        .map(|i| half::bf16::from_f32(0.01 + (i % 7) as f32 * 1e-4).to_bits())
        .collect();
    let zg: Vec<u32> = vec![0x8888_8888u32; E * (I / 8) * GROUPS];
    let xv: Vec<u16> = (0..TMAX * H)
        .map(|i| half::f16::from_f32(((i % 97) as f32 / 97.0) - 0.5).to_bits())
        .collect();

    let mut d_xe = unsafe { stream.alloc::<u16>(TMAX * H) }.unwrap();
    let mut d_off = unsafe { stream.alloc::<f32>(E + 1) }.unwrap();
    let mut d_wg = unsafe { stream.alloc::<u8>(wg.len()) }.unwrap();
    let mut d_sg = unsafe { stream.alloc::<u16>(sg.len()) }.unwrap();
    let mut d_zg = unsafe { stream.alloc::<u32>(zg.len()) }.unwrap();
    let mut d_src = unsafe { stream.alloc::<f32>(TMAX) }.unwrap();
    let mut d_y2 = unsafe { stream.alloc::<u16>(TMAX * I) }.unwrap();
    let mut d_y3 = unsafe { stream.alloc::<u16>(TMAX * I) }.unwrap();

    stream.memcpy_htod(&xv, &mut d_xe).unwrap();
    stream.memcpy_htod(&wg, &mut d_wg).unwrap();
    stream.memcpy_htod(&sg, &mut d_sg).unwrap();
    stream.memcpy_htod(&zg, &mut d_zg).unwrap();
    let src_h: Vec<f32> = (0..TMAX).map(|i| i as f32).collect();
    stream.memcpy_htod(&src_h, &mut d_src).unwrap();
    stream
        .memcpy_htod(&vec![0u16; TMAX * I], &mut d_y2)
        .unwrap();
    stream
        .memcpy_htod(&vec![0u16; TMAX * I], &mut d_y3)
        .unwrap();

    let f2 = compile(&ctx, "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16");
    let f3 = compile(&ctx, "owl_moe_expert_gate_up_silu_w4a16_v3_gsrc_f16");
    let f4 = compile(&ctx, "owl_moe_expert_gate_up_silu_w4a16_v4_gsrc_f16");
    let mut d_y4 = unsafe { stream.alloc::<u16>(TMAX * I) }.unwrap();
    stream
        .memcpy_htod(&vec![0u16; TMAX * I], &mut d_y4)
        .unwrap();
    let (y4p, _) = d_y4.device_ptr(&stream);
    let abl = ablate_sz(SRC);
    let f2a = compile_src(&ctx, &abl, "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16");
    let abl2 = ablate_up(SRC);
    let f2b = compile_src(&ctx, &abl2, "owl_moe_expert_gate_up_silu_w4a16_v2_gsrc_f16");

    let (xp, _) = d_xe.device_ptr(&stream);
    let (op, _) = d_off.device_ptr(&stream);
    let (wp, _) = d_wg.device_ptr(&stream);
    let (sp, _) = d_sg.device_ptr(&stream);
    let (zp, _) = d_zg.device_ptr(&stream);
    let (srp, _) = d_src.device_ptr(&stream);
    let (y2p, _) = d_y2.device_ptr(&stream);
    let (y3p, _) = d_y3.device_ptr(&stream);

    // (n entries, d 活跃专家)：T=3 生产档 / T=5 对照档
    for (n, d) in [(24usize, 21usize), (40, 34)] {
        let mut off = vec![0f32; E + 1];
        let mut acc = 0usize;
        for e in 0..E {
            if e < d {
                acc += n / d + usize::from(e < n % d);
            }
            off[e + 1] = acc as f32;
        }
        stream.memcpy_htod(&off, &mut d_off).unwrap();
        let nz = n as i32;
        let (rows, cols, groups, e) = (I as i32, H as i32, GROUPS as i32, E as i32);
        let grid = ((I / 32) as u32, E as u32, 1);
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        let run2 = || unsafe {
            stream
                .launch_builder(&f2)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y2p)
                .launch(cfg)
                .expect("launch v2");
        };
        let run3 = || unsafe {
            stream
                .launch_builder(&f3)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y3p)
                .launch(cfg)
                .expect("launch v3");
        };

        run2();
        run3();
        stream.synchronize().unwrap();
        let mut y2 = vec![0u16; TMAX * I];
        let mut y3 = vec![0u16; TMAX * I];
        stream.memcpy_dtoh(&d_y2, &mut y2).unwrap();
        stream.memcpy_dtoh(&d_y3, &mut y3).unwrap();
        let diff = y2.iter().zip(&y3).filter(|(a, b)| a != b).count();
        let nz_cnt = y2.iter().filter(|v| **v != 0).count();

        let bench = |f: &dyn Fn()| -> f64 {
            for _ in 0..10 {
                f();
            }
            stream.synchronize().unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..50 {
                    f();
                }
                stream.synchronize().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() / 50.0);
            }
            best * 1e6
        };
        // 第三臂：**紧凑网格**（grid.y = d，只有活跃专家；台子里活跃专家 = 0..d-1）
        let run2c = || unsafe {
            stream
                .launch_builder(&f2)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&(d as i32))
                .arg(&y2p)
                .launch(LaunchConfig {
                    grid_dim: ((I / 32) as u32, d as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("launch v2 compact");
        };
        let run4 = || unsafe {
            stream
                .launch_builder(&f4)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y4p)
                .launch(cfg)
                .expect("launch v4");
        };
        let run2a = || unsafe {
            stream
                .launch_builder(&f2a)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y2p)
                .launch(cfg)
                .expect("launch v2-ablate-sz");
        };
        let bytes = d as f64 * (I * H) as f64; // 每专家 gate+up 的 nibble 字节
        let us2 = bench(&run2);
        let us3 = bench(&run3);
        let us2c = bench(&run2c);
        run4();
        stream.synchronize().unwrap();
        let mut y4 = vec![0u16; TMAX * I];
        stream.memcpy_dtoh(&d_y4, &mut y4).unwrap();
        let diff4 = y2.iter().zip(&y4).filter(|(a, b)| a != b).count();
        let us4 = bench(&run4);
        eprintln!(
            "[gu-pp] n={n} D={d}: **v4(scale/zp 进 smem)** {us4:6.2} µs = {:5.1} GB/s | 相对 v2 {:.3}× | 逐字节差 {diff4}",
            bytes / (us4 * 1e-6) / 1e9,
            us2 / us4
        );
        assert_eq!(diff4, 0, "v4 与 v2 不逐字节相同");
        let us2a = bench(&run2a);
        let run2b = || unsafe {
            stream
                .launch_builder(&f2b)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y2p)
                .launch(cfg)
                .expect("launch v2-ablate-up");
        };
        let us2b = bench(&run2b);
        eprintln!(
            "[gu-pp] n={n} D={d}: 消融 砍掉 up 半支 {us2b:6.2} µs = {:5.1} GB/s | 相对 v2 {:.3}×",
            bytes / (us2b * 1e-6) / 1e9,
            us2 / us2b
        );
        eprintln!(
            "[gu-pp] n={n} D={d}: 消融 scale/zp 地址固定 {us2a:6.2} µs = {:5.1} GB/s | 相对 v2 {:.3}×",
            bytes / (us2a * 1e-6) / 1e9,
            us2 / us2a
        );
        eprintln!(
            "[gu-pp] n={n} D={d}: 紧凑网格(grid.y=D) {us2c:6.2} µs = {:5.1} GB/s | \
             相对 grid.y=E {:.3}×",
            bytes / (us2c * 1e-6) / 1e9,
            us2 / us2c
        );
        let _run4 = || unsafe {
            stream
                .launch_builder(&f4)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y4p)
                .launch(cfg)
                .expect("launch v4");
        };
        let _run2a = || unsafe {
            stream
                .launch_builder(&f2a)
                .arg(&xp)
                .arg(&op)
                .arg(&srp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zp)
                .arg(&nz)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&y2p)
                .launch(cfg)
                .expect("launch v2-ablate-sz");
        };
        let bytes = d as f64 * (I * H) as f64; // 每专家 gate+up 的 nibble 字节
        eprintln!(
            "[gu-pp] n={n} D={d}: v2 {us2:6.2} µs = {:5.1} GB/s | v3 {us3:6.2} µs = {:5.1} GB/s \
             | 加速 {:.3}× | 逐字节差 {diff} / {} | 非零 {nz_cnt}",
            bytes / (us2 * 1e-6) / 1e9,
            bytes / (us3 * 1e-6) / 1e9,
            us2 / us3,
            y2.len()
        );
        assert_eq!(diff, 0, "v3 与 v2 不逐字节相同（n={n}, D={d}）");
        assert!(nz_cnt > 0, "输出全零 ⇒ 台子本身没跑起来");
    }
}
