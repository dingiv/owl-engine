//! **MoE 控制面基线台子**（2026-12-13，先单算子/先基线）
//!
//! 目标：把现役四发链在新几何上钉出基线，作为 ticket 融合核的对照：
//!   ① owl_moe_router_sg_f16（logits [T, E+1]）
//!   ② owl_moe_router_f32（top-k/softmax/renorm → [2·T·K]）
//!   ③ owl_moe_offsets_f32（每 expert 计数 + 前缀）
//!   ④ owl_moe_dispatch_f32（expert 主序铺平）
//! 生产几何：T=3（MTP d2 verify）、E=256、K=8、n=24。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test moe_route_plan_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

/// `owl_moe_offsets_f32` 的 `skip` 实参：本台子无哨兵（-1）。
const MINUS1: i32 = -1;

const SRC_R: &str = include_str!("../cu/elems/router_matmul.cu");
const SRC_T: &str = include_str!("../cu/elems/moe_router.cu");
const SRC_D: &str = include_str!("../cu/elems/moe_dispatch.cu");
const SRC_P: &str = include_str!("../cu/elems/moe_route_plan.cu");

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
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            half::f16::from_f32(((x % 2001) as f32 - 1000.0) / 1000.0).to_bits()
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
            ((x % 2001) as f32 - 1000.0) / 1000.0
        })
        .collect()
}

const T: usize = 3;
const E: usize = 256;
const K: usize = 8;
const HID: usize = 2048;
const N: usize = T * K;

#[test]
fn moe_route_plan_baseline() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[moe-rp] device = {}", ctx.name().unwrap_or_default());

    // NVRTC 没有 host C++ 标准库：把 `<cstdint>` 换成内置整型 typedef
    let fix = |src: &str| -> String {
        src.replace(
            "#include <cstdint>",
            "typedef unsigned int uint32_t; typedef int int32_t;\n#define INFINITY (__int_as_float(0x7f800000))",
        )
    };
    let src_r = fix(SRC_R);
    let src_t = fix(SRC_T);
    let src_d = fix(SRC_D);
    let f_lg = compile(&ctx, &src_r, "owl_moe_router_sg_f16");
    let f_tk = compile(&ctx, &src_t, "owl_moe_router_f32");
    let f_of = compile(&ctx, &src_d, "owl_moe_offsets_f32");
    let f_dp = compile(&ctx, &src_d, "owl_moe_dispatch_f32");
    let src_p = SRC_P.replace("INFINITY", "(__int_as_float(0x7f800000))");
    let f_rp = compile(&ctx, &src_p, "owl_moe_route_plan_f32");

    let x = f16s(T * HID, 0x11);
    let wr = f32s(E * HID, 0x22);
    let wsg = f32s(HID, 0x33);
    let d_x = stream.memcpy_stod(&x).unwrap();
    let d_wr = stream.memcpy_stod(&wr).unwrap();
    let d_wsg = stream.memcpy_stod(&wsg).unwrap();
    let mut d_lg = stream.alloc_zeros::<f32>(T * (E + 1)).unwrap();
    let mut d_tk = stream.alloc_zeros::<f32>(2 * N + E + 1).unwrap();
    let mut d_sc = stream.alloc_zeros::<f32>(E + 1).unwrap();
    let mut d_off = stream.alloc_zeros::<f32>(E + 1).unwrap();
    let mut d_out = stream.alloc_zeros::<f32>(3 * N).unwrap();
    let mut d_inv = stream.alloc_zeros::<u32>(N).unwrap();

    let cfg_lg = LaunchConfig {
        grid_dim: (((E + 1 + 7) / 8) as u32, T as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_tk = LaunchConfig {
        grid_dim: (T as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_of = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_dp = LaunchConfig {
        grid_dim: (E as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let run = |use_scratch: i32,
               sc: &mut cudarc::driver::CudaSlice<f32>,
               lg: &mut cudarc::driver::CudaSlice<f32>,
               tk: &mut cudarc::driver::CudaSlice<f32>,
               off: &mut cudarc::driver::CudaSlice<f32>,
               out: &mut cudarc::driver::CudaSlice<f32>,
               inv: &mut cudarc::driver::CudaSlice<u32>| {
        unsafe {
            stream
                .launch_builder(&f_lg)
                .arg(&d_x)
                .arg(&d_wr)
                .arg(&d_wsg)
                .arg(&mut *lg)
                .arg(&(T as i32))
                .arg(&(HID as i32))
                .arg(&(E as i32))
                .launch(cfg_lg)
                .unwrap();
            stream
                .launch_builder(&f_tk)
                .arg(&*lg)
                .arg(&mut *sc)
                .arg(&mut *tk)
                .arg(&(T as i32))
                .arg(&(E as i32))
                .arg(&((E + 1) as i32))
                .arg(&(K as i32))
                .arg(&1i32)
                .arg(&use_scratch)
                .launch(cfg_tk)
                .unwrap();
            // top-k 输出布局：[0, N) 权重 | [N, 2N) ids（同块两个视图）
            let ids_view = tk.slice(N..2 * N);
            if use_scratch == 0 {
                stream
                    .launch_builder(&f_of)
                    .arg(&ids_view)
                    .arg(&mut *off)
                    .arg(&(N as i32))
                    .arg(&(E as i32))
                    .arg(&MINUS1) // skip：无哨兵
                    .launch(cfg_of)
                    .unwrap();
            }
            stream
                .launch_builder(&f_dp)
                .arg(&ids_view)
                .arg(&*tk)
                .arg(&mut *off)
                .arg(&mut *out)
                .arg(&mut *inv)
                .arg(&(N as i32))
                .arg(&(E as i32))
                .arg(&(K as i32))
                .launch(cfg_dp)
                .unwrap();
        }
    };

    // 先跑一遍看覆盖（off[E] == N；ids 全在 [0,E)）
    run(
        0, &mut d_sc, &mut d_lg, &mut d_tk, &mut d_off, &mut d_out, &mut d_inv,
    );
    stream.synchronize().unwrap();
    let off = stream.memcpy_dtov(&d_off).unwrap();
    eprintln!("[moe-rp] off[E]={} (期望 {})", off[E], N);
    assert_eq!(off[E] as usize, N, "offsets 覆盖不对");

    let flush = vec![0u8; 64 << 20];
    let mut d_flush = stream.memcpy_stod(&flush).unwrap();
    let mut flush_l2 = || {
        stream.memcpy_htod(&flush, &mut d_flush).unwrap();
    };
    let mut bench = |name: &str, f: &mut dyn FnMut()| -> f64 {
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 300 {
            for _ in 0..20 {
                f();
            }
            stream.synchronize().unwrap();
        }
        let mut ts = Vec::new();
        for _ in 0..11 {
            flush_l2();
            stream.synchronize().unwrap();
            let t = Instant::now();
            f();
            stream.synchronize().unwrap();
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("[moe-rp] {name:>18} {:7.4} ms", ts[ts.len() / 2]);
        ts[ts.len() / 2]
    };

    // 旧链：use=0 + offsets
    let ms_old = bench("旧链(use0+offsets)", &mut || {
        run(
            0, &mut d_sc, &mut d_lg, &mut d_tk, &mut d_off, &mut d_out, &mut d_inv,
        )
    });
    // ticket：use=1，off 由 router 写；对比逐字节
    run(
        1, &mut d_sc, &mut d_lg, &mut d_tk, &mut d_off, &mut d_out, &mut d_inv,
    );
    stream.synchronize().unwrap();
    let off_ticket = stream
        .memcpy_dtov(&d_tk.slice(2 * N..2 * N + E + 1))
        .unwrap();
    let off_old = stream.memcpy_dtov(&d_off).unwrap();
    assert_eq!(off_ticket, off_old, "ticket off 与 offsets 核不逐字节");
    // ── 融合核：topk + off + 铺平 一发（对照 = router+offsets+dispatch 三发）──
    let mut d_fw = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_fi = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_fd = stream.alloc_zeros::<f32>(3 * N).unwrap();
    let mut d_fv = stream.alloc_zeros::<u32>(N).unwrap();
    let mut d_fo = stream.alloc_zeros::<f32>(E + 1).unwrap();
    let mut d_sc2 = stream.alloc_zeros::<f32>(E + 1).unwrap();
    let cfg_rp = LaunchConfig {
        grid_dim: (T as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    stream.memcpy_htod(&vec![0f32; E + 1], &mut d_sc2).unwrap();
    // 先跑一次融合 + 一次旧链，比较五件
    unsafe {
        stream
            .launch_builder(&f_rp)
            .arg(&d_lg)
            .arg(&mut d_fw)
            .arg(&mut d_fi)
            .arg(&mut d_fd)
            .arg(&mut d_fv)
            .arg(&d_sc2)
            .arg(&mut d_fo)
            .arg(&(T as i32))
            .arg(&(E as i32))
            .arg(&((E + 1) as i32))
            .arg(&(K as i32))
            .arg(&1i32)
            .launch(cfg_rp)
            .unwrap();
    }
    run(
        0, &mut d_sc, &mut d_lg, &mut d_tk, &mut d_off, &mut d_out, &mut d_inv,
    );
    stream.synchronize().unwrap();
    assert_eq!(
        stream.memcpy_dtov(&d_fw).unwrap(),
        stream.memcpy_dtov(&d_tk.slice(0..N)).unwrap(),
        "weights 不等"
    );
    assert_eq!(
        stream.memcpy_dtov(&d_fi).unwrap(),
        stream.memcpy_dtov(&d_tk.slice(N..2 * N)).unwrap(),
        "ids 不等"
    );
    assert_eq!(
        stream.memcpy_dtov(&d_fo).unwrap(),
        stream.memcpy_dtov(&d_off).unwrap(),
        "off 不等"
    );
    assert_eq!(
        stream.memcpy_dtov(&d_fd).unwrap(),
        stream.memcpy_dtov(&d_out).unwrap(),
        "disp 不等"
    );
    assert_eq!(
        stream.memcpy_dtov(&d_fv).unwrap(),
        stream.memcpy_dtov(&d_inv).unwrap(),
        "inv 不等"
    );
    eprintln!("[moe-rp] 融合核五件逐字节通过");

    let ms_rp = bench("融合(1 发 tail)", &mut || unsafe {
        stream
            .launch_builder(&f_rp)
            .arg(&d_lg)
            .arg(&mut d_fw)
            .arg(&mut d_fi)
            .arg(&mut d_fd)
            .arg(&mut d_fv)
            .arg(&d_sc2)
            .arg(&mut d_fo)
            .arg(&(T as i32))
            .arg(&(E as i32))
            .arg(&((E + 1) as i32))
            .arg(&(K as i32))
            .arg(&1i32)
            .launch(cfg_rp)
            .unwrap();
    });
    let ms_tail = bench("三发 tail", &mut || unsafe {
        stream
            .launch_builder(&f_tk)
            .arg(&d_lg)
            .arg(&mut d_sc)
            .arg(&mut d_tk)
            .arg(&(T as i32))
            .arg(&(E as i32))
            .arg(&((E + 1) as i32))
            .arg(&(K as i32))
            .arg(&1i32)
            .arg(&0i32)
            .launch(cfg_tk)
            .unwrap();
        let ids_view = d_tk.slice(N..2 * N);
        stream
            .launch_builder(&f_of)
            .arg(&ids_view)
            .arg(&mut d_off)
            .arg(&(N as i32))
            .arg(&(E as i32))
            .arg(&MINUS1) // skip：无哨兵
            .launch(cfg_of)
            .unwrap();
        stream
            .launch_builder(&f_dp)
            .arg(&ids_view)
            .arg(&d_tk)
            .arg(&mut d_off)
            .arg(&mut d_out)
            .arg(&mut d_inv)
            .arg(&(N as i32))
            .arg(&(E as i32))
            .arg(&(K as i32))
            .launch(cfg_dp)
            .unwrap();
    });
    eprintln!(
        "[moe-rp] 控制面 tail: 三发 {:.2} → 融合 {:.2} µs/层（{:+.1}%）",
        ms_tail * 1e3,
        ms_rp * 1e3,
        (ms_rp / ms_tail - 1.0) * 100.0
    );

    let ms = bench("ticket(use1)", &mut || {
        run(
            1, &mut d_sc, &mut d_lg, &mut d_tk, &mut d_off, &mut d_out, &mut d_inv,
        )
    });
    eprintln!(
        "[moe-rp] ticket vs 旧链: {:.2} → {:.2} µs/层（{:+.1}%）",
        ms_old * 1e3,
        ms * 1e3,
        (ms / ms_old - 1.0) * 100.0
    );
    eprintln!(
        "[moe-rp] 基线 = {:.2} µs/层（40 层 ≈ {:.2} ms/轮）；ticket 融合目标 ≤ 9 µs/层",
        ms * 1e3,
        ms * 40.0
    );
}
