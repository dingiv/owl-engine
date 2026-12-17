//! marlin W4A16-AWQ 带宽微基准(2026-10-08,E5 性能会战)。
//! 真实 27B 形状(gate/up 合并 / down / GDN qkvz),m ∈ {1, 8},
//! 事件计时 50 发取均值,报有效带宽 vs HBM 峰值(3090 Ti ~1008GB/s)。
//! 目的:判定 verify 轮 marlin 16.93ms(56% 占比)是核本体效率还是
//! 图内空隙 —— 微基准脱离图/发射器,单核直测。
//! 垃圾位型:qweight/zeros 全 0x某常数(nibble 定值,dequant 数值
//! 不发散即可;计时与数值无关)。无 GPU 跳过(OWL_TEST_DEVICE)。
//!
//! ⚠️ 编译门(2026-10-13):本文件引 `family::marlin`,该模块受
//! `marlin` feature 门控 —— 缺此 `cfg` 则默认 `cargo test -p owl-kernels`
//! (features = [])在**编译期**报 E0433(与 `#[ignore]` 无关:ignore 只跳
//! 运行,不跳编译)。同 `ops_*_isolation` 的 `feature = "device"` 先例。
#![cfg(feature = "marlin")]

use cudarc::driver::{CudaContext, DevicePtr};

const G: i32 = 32; // AWQ groupsize
const PEAK_GBS: f64 = 1008.0; // 3090 Ti HBM 峰值(规格)

fn f16_one() -> u16 {
    0x3C00
}

/// 单形状单 m 计时(µs/发;50 发事件均值,5 发暖机)
fn bench_shape(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    k: usize,
    m: usize,
) -> (f64, f64) {
    // 分配(垃圾位型;计时与数值无关)
    let a_h: Vec<u16> = vec![f16_one(); m * k]; // A f16 全 1.0
    let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n]; // qweight nibble=2
    let c_h: Vec<u16> = vec![0u16; m * n];
    let s_h: Vec<u16> = vec![f16_one(); (k / G as usize) * n]; // scales 全 1.0
    let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16]; // zp=0 位型
    let ws_len = owl_kernels::family::marlin::v2_workspace_len(n);
    let ws_h: Vec<i32> = vec![0_i32; ws_len];
    let tmp_h: Vec<u8> = vec![0u8; 64 << 20]; // c_tmp 64MB(上游 par 归约余量)

    let (mut a, mut b, mut c, mut s, mut z, mut ws, tmp);
    unsafe {
        a = stream.alloc::<u16>(a_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c = stream.alloc::<u16>(c_h.len()).unwrap();
        s = stream.alloc::<u16>(s_h.len()).unwrap();
        z = stream.alloc::<i32>(z_h.len()).unwrap();
        ws = stream.alloc::<i32>(ws_h.len()).unwrap();
        tmp = stream.alloc::<u8>(tmp_h.len()).unwrap();
    }
    stream.memcpy_htod(&a_h, &mut a).unwrap();
    stream.memcpy_htod(&b_h, &mut b).unwrap();
    stream.memcpy_htod(&c_h, &mut c).unwrap();
    stream.memcpy_htod(&s_h, &mut s).unwrap();
    stream.memcpy_htod(&z_h, &mut z).unwrap();
    stream.memcpy_htod(&ws_h, &mut ws).unwrap();

    let (a_p, _) = a.device_ptr(stream);
    let (b_p, _) = b.device_ptr(stream);
    let (c_p, _) = c.device_ptr(stream);
    let (s_p, _) = s.device_ptr(stream);
    let (z_p, _) = z.device_ptr(stream);
    let (ws_p, _) = ws.device_ptr(stream);
    let (tmp_p, _) = tmp.device_ptr(stream);
    let cu_stream = stream.cu_stream() as usize;

    let launch = |a_p, b_p, c_p, s_p, z_p, ws_p, tmp_p| unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_raw(
            a_p as *const u16,
            b_p as *const i32,
            c_p as *mut u16,
            s_p as *const u16,
            z_p as *const i32,
            tmp_p as *const std::ffi::c_void,
            m as i32,
            n as i32,
            k as i32,
            ws_p as *mut i32,
            G,
            ctx.ordinal() as i32,
            cu_stream,
        )
        .expect("marlin awq launch")
    };

    // 暖机 5 发 + sync
    for _ in 0..5 {
        launch(a_p, b_p, c_p, s_p, z_p, ws_p, tmp_p);
    }
    stream.synchronize().unwrap();

    // 墙钟计时 50 发(批粒度;单发 >50µs,发射开销占比可忽略)
    const ITERS: usize = 50;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        launch(a_p, b_p, c_p, s_p, z_p, ws_p, tmp_p);
    }
    stream.synchronize().unwrap();
    let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

    // 有效带宽:int4 权重 + scales(f16)
    let bytes = (n * k / 2 + (k / G as usize) * n * 2 + m * k * 2 + m * n * 2) as f64;
    let gbs = bytes / (us * 1e-6) / 1e9;
    (us, gbs)
}

/// **W4A8 臂**单形状计时(与 a16 臂同几何、同 B/scales 分配量;差异 = A 换 int8 +
/// 多一个 a_scales 块,且 **c_tmp 由 C 侧流序自管**(计时含每发一次
/// stream-ordered malloc/free —— 那是生产姿势,如实计入)。
///
/// 垃圾位型取"小整数"档(scale 位型 0x0100 = i16 256、nibble=2、a=1):
/// int16 尺度被**当整数**乘进 int32 累加器(见 marlin_template.h kS8 分支),
/// 用 0x3C00(=15360)会在 m×k 大形状上把 int32 打爆 → 数值垃圾(计时不受影响,
/// 但没必要引入)。返回 (µs/发, GB/s, TFLOPS)。
fn bench_shape_a8(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    k: usize,
    m: usize,
    w4a8_m8: bool,
) -> (f64, f64, f64) {
    let a_h: Vec<i8> = vec![1i8; m * k]; // A int8
    let as_h: Vec<f32> = vec![1.0f32; m]; // per-token 尺度
    let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
    let c_h: Vec<u16> = vec![0u16; m * n];
    let s_h: Vec<u16> = vec![0x0100u16; (k / G as usize) * n]; // int16 位型 256
    let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
    let ws_len = owl_kernels::family::marlin::v2_workspace_len(n);
    let ws_h: Vec<i32> = vec![0_i32; ws_len];

    let (mut a, mut asd, mut b, mut c, mut s, mut z, mut ws);
    unsafe {
        a = stream.alloc::<i8>(a_h.len()).unwrap();
        asd = stream.alloc::<f32>(as_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c = stream.alloc::<u16>(c_h.len()).unwrap();
        s = stream.alloc::<u16>(s_h.len()).unwrap();
        z = stream.alloc::<i32>(z_h.len()).unwrap();
        ws = stream.alloc::<i32>(ws_h.len()).unwrap();
    }
    stream.memcpy_htod(&a_h, &mut a).unwrap();
    stream.memcpy_htod(&as_h, &mut asd).unwrap();
    stream.memcpy_htod(&b_h, &mut b).unwrap();
    stream.memcpy_htod(&c_h, &mut c).unwrap();
    stream.memcpy_htod(&s_h, &mut s).unwrap();
    stream.memcpy_htod(&z_h, &mut z).unwrap();
    stream.memcpy_htod(&ws_h, &mut ws).unwrap();

    let (a_p, _) = a.device_ptr(stream);
    let (as_p, _) = asd.device_ptr(stream);
    let (b_p, _) = b.device_ptr(stream);
    let (c_p, _) = c.device_ptr(stream);
    let (s_p, _) = s.device_ptr(stream);
    let (z_p, _) = z.device_ptr(stream);
    let (ws_p, _) = ws.device_ptr(stream);
    let cu_stream = stream.cu_stream() as usize;

    let launch = |a_p, as_p, b_p, c_p, s_p, z_p, ws_p| unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_w4a8_raw(
            a_p as *const i8,
            b_p as *const i32,
            c_p as *mut u16,
            s_p as *const u16,
            z_p as *const i32,
            as_p as *const f32,
            std::ptr::null(), // c_tmp:C 侧自管
            m as i32,
            n as i32,
            k as i32,
            ws_p as *mut i32,
            G,
            ctx.ordinal() as i32,
            cu_stream,
            w4a8_m8,
        )
        .expect("marlin w4a8 launch")
    };

    for _ in 0..5 {
        launch(a_p, as_p, b_p, c_p, s_p, z_p, ws_p);
    }
    stream.synchronize().unwrap();

    const ITERS: usize = 50;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        launch(a_p, as_p, b_p, c_p, s_p, z_p, ws_p);
    }
    stream.synchronize().unwrap();
    let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

    let bytes = (n * k / 2 + (k / G as usize) * n * 2 + m * k + m * 4 + m * n * 2) as f64;
    let gbs = bytes / (us * 1e-6) / 1e9;
    let tflops = 2.0 * m as f64 * n as f64 * k as f64 / (us * 1e-6) / 1e12;
    (us, gbs, tflops)
}

/// **W4A8 vs W4A16 杠杆实测**(2026-10-16;27B 真实形状 × prefill/decode 两端 m)
///
/// 唯一目的:回答"权威 +27~30% 在**本机 3080** 能不能复现"——bench 全线的
/// 前置判据(W4A8 只在 prefill 有杠杆:decode m=1 是权重带宽墙,int8 激活不减权重流量)。
#[ignore = "bench: marlin W4A8 vs W4A16 杠杆(bench 全线前置判据)"]
#[test]
fn marlin_w4a8_vs_w4a16_lever() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    println!(
        "[device] ordinal={dev} name={:?} total_mem={} MiB",
        ctx.name().unwrap_or_default(),
        ctx.total_mem().unwrap_or(0) / (1 << 20)
    );

    let shapes: &[(usize, usize, &str)] = &[
        (34816, 5120, "mlp gate+up"),
        (5120, 17408, "mlp down"),
        (16384, 5120, "gdn in_qkvz"),
        (5120, 6144, "gdn out_proj"),
    ];
    println!(
        "{:>14} {:>6} {:>11} {:>11} {:>9} {:>11} {:>11}",
        "shape", "m", "a16 µs", "a8 µs", "Δus", "a16 TF", "a8 TF"
    );
    for &(n, k, _tag) in shapes {
        for m in [1usize, 7, 8, 512, 2048, 4096] {
            let (us16, _gbs16) = bench_shape(&ctx, &stream, n, k, m);
            let (us8, _gbs8, tf8) = bench_shape_a8(&ctx, &stream, n, k, m, false);
            let tf16 = 2.0 * m as f64 * n as f64 * k as f64 / (us16 * 1e-6) / 1e12;
            println!(
                "{:>14} {:>6} {:>11.1} {:>11.1} {:>8.1}% {:>11.3} {:>11.3}",
                format!("{n}x{k}"),
                m,
                us16,
                us8,
                (us8 - us16) / us16 * 100.0,
                tf16,
                tf8
            );
        }
    }
}

#[ignore = "bench: marlin 带宽微基准(E5 性能会战)"]
#[test]
fn marlin_bandwidth_27b_shapes() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();

    // 27B 真实形状:(n, k) — gate/up 合并 / down / GDN qkvz / attn o_proj
    let shapes: &[(usize, usize, &str)] = &[
        (34816, 5120, "mlp gate+up"),
        (5120, 17408, "mlp down"),
        (16384, 5120, "gdn in_qkvz"),
        (5120, 6144, "gdn out_proj"),
    ];
    println!(
        "{:>7} {:>6} {:>10} {:>10} {:>10}",
        "shape", "m", "µs/launch", "GB/s", "%peak"
    );
    for &(n, k, _tag) in shapes {
        for m in [1usize, 8] {
            let (us, gbs) = bench_shape(&ctx, &stream, n, k, m);
            println!(
                "{:>7} {:>6} {:>10.1} {:>10.1} {:>9.1}%",
                format!("{n}x{k}"),
                m,
                us,
                gbs,
                gbs / PEAK_GBS * 100.0
            );
        }
    }
}

/// **Qwen4-35B-A3B dense 主干形状**（2026-12-08）：生产档 `dense_quant=w4a16` 走 marlin，
/// nsys 上 435 发/步、4.35 ms/步（占设备 28%）。本基准脱离图/发射器单核直测，
/// 判定它到底是「核本体效率」还是「每发的固定成本」。
#[ignore = "bench: Qwen4 dense 形状 marlin 带宽"]
#[test]
fn marlin_bandwidth_qwen4_dense() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    // (n=out, k=in, tag, 每步发数)
    let shapes: &[(usize, usize, &str, usize)] = &[
        (4096, 2048, "attn q_proj", 10),
        (2048, 4096, "attn o_proj", 10),
        (512, 2048, "shared gate/up", 80),
        (2048, 512, "shared down", 40),
        (2048, 256, "hc lowrank up", 40),
        (256, 2048, "hc lowrank down", 40),
    ];
    println!(
        "{:>18} {:>4} {:>11} {:>11} {:>8} {:>9} {:>7}",
        "shape", "m", "µs/launch", "GB/s", "%peak", "MB/发", "By/发"
    );
    for &(n, k, tag, per_step) in shapes {
        for m in [1usize, 5] {
            let (us, gbs) = bench_shape(&ctx, &stream, n, k, m);
            let mb = (n * k) as f64 / 2.0 / 1e6; // W4 = 0.5 B/param
            println!(
                "{:>18} {:>4} {:>11.1} {:>11.1} {:>7.1}% {:>9.1} ({} 发/步 ⇒ {:.2} ms/步)",
                tag,
                m,
                us,
                gbs,
                gbs / PEAK_GBS * 100.0,
                mb,
                per_step,
                us * per_step as f64 / 1000.0
            );
        }
    }
}

/// **Qwen4 dense 生产形状 × marlin 档位的设备时间判决台**（2026-12-10）。
///
/// 为什么必须用 **event 计时**而不是 50 发墙钟：m=1 的小形状（n=512/256）
/// 单发墙钟含 ~5 µs 主机发射开销，会把 4.3 µs 的核时读成 9.4 µs
/// （`marlin_merged_qkv_probe` 早前就踩了这个坑）。图内只付设备时间 ⇒ 本台子
/// 按 `ctx.new_event()` 逐发测 **device time**，与 nsys 同口径。
///
/// 判据 = **有效带宽 / 峰值**：大的 54–65%、小的 6–15%（引擎实测聚合 265 GB/s
/// = 26% 峰值）。本台子回答两件事：
/// ① 生产形状的 auto 档离峰值多远（= 还有多少油水）；
/// ② 显式档（thread_k/thread_n/threads）里有没有比 auto 更配的
///    （selector 只在 `small_batch_m8_thread_configs` 里按优先级挑一档，
///    而 m8 的 `{64,128,128}` 快路在 nsys 里**没被选中**：实跑是 128 线程档）。
///
/// 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=41:00.0 \
///        cargo test --release -p owl-kernels --features device,marlin \
///        --test marlin_bw_bench marlin_qwen4_dense_devtime -- --nocapture`
#[test]
fn marlin_qwen4_dense_devtime() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    // (n, k, 发/步, tag) —— 生产 decode 清单（merged 臂）
    let shapes: &[(usize, usize, usize, &str)] = &[
        (8192, 2048, 30, "in_proj_qkv"),
        (8192, 2048, 10, "qkv_proj"),
        (4096, 2048, 30, "in_proj_z"),
        (2048, 4096, 40, "o/out_proj"),
        (1024, 2048, 40, "shared gate_up"),
        (2048, 512, 40, "shared down"),
        (512, 2048, 20, "k/v"),
        (256, 8192, 80, "hc down"),
    ];
    let m: usize = std::env::var("MARLIN_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let only = std::env::var("MARLIN_ONLY").unwrap_or_default();
    let mut acc_us = 0.0f64;
    println!(
        "{:>16} {:>6} {:>9} {:>9} {:>6} {:>9} {:>8}",
        "shape", "µs/发", "GB/s", "%peak", "发/步", "ms/步", "档位"
    );
    for &(n, k, per_step, tag) in shapes {
        if !only.is_empty() && !tag.contains(&only) {
            continue;
        }
        let a_h: Vec<u16> = vec![f16_one(); m * k];
        let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
        let c_h: Vec<u16> = vec![0u16; m * n];
        let s_h: Vec<u16> = vec![f16_one(); (k / G as usize) * n];
        let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
        let ws_h: Vec<i32> = vec![0_i32; owl_kernels::family::marlin::v2_workspace_len(n)];
        let tmp_h: Vec<u8> = vec![0u8; 64 << 20];
        let (mut a, mut b, mut c, mut s, mut z, mut ws, tmp);
        unsafe {
            a = stream.alloc::<u16>(a_h.len()).unwrap();
            b = stream.alloc::<i32>(b_h.len()).unwrap();
            c = stream.alloc::<u16>(c_h.len()).unwrap();
            s = stream.alloc::<u16>(s_h.len()).unwrap();
            z = stream.alloc::<i32>(z_h.len()).unwrap();
            ws = stream.alloc::<i32>(ws_h.len()).unwrap();
            tmp = stream.alloc::<u8>(tmp_h.len()).unwrap();
        }
        stream.memcpy_htod(&a_h, &mut a).unwrap();
        stream.memcpy_htod(&b_h, &mut b).unwrap();
        stream.memcpy_htod(&c_h, &mut c).unwrap();
        stream.memcpy_htod(&s_h, &mut s).unwrap();
        stream.memcpy_htod(&z_h, &mut z).unwrap();
        stream.memcpy_htod(&ws_h, &mut ws).unwrap();
        let (a_p, _) = a.device_ptr(&stream);
        let (b_p, _) = b.device_ptr(&stream);
        let (c_p, _) = c.device_ptr(&stream);
        let (s_p, _) = s.device_ptr(&stream);
        let (z_p, _) = z.device_ptr(&stream);
        let (ws_p, _) = ws.device_ptr(&stream);
        let (_tmp_p, _) = tmp.device_ptr(&stream);
        let cu = stream.cu_stream() as usize;
        let launch = |tk: i32, tn: i32| unsafe {
            owl_kernels::family::marlin::gemm_v2_awq_raw_cfg(
                a_p as *const u16,
                b_p as *const i32,
                c_p as *mut u16,
                s_p as *const u16,
                z_p as *const i32,
                m as i32,
                n as i32,
                k as i32,
                ws_p as *mut i32,
                G,
                dev as i32,
                cu,
                tk,
                tn,
            )
        };
        let measure = |tk: i32, tn: i32, threads: &str, tag2: &str| -> Option<f64> {
            std::env::set_var("MARLIN_THREADS", threads);
            if launch(tk, tn).is_err() {
                return None;
            }
            for _ in 0..3 {
                launch(tk, tn).ok()?;
            }
            stream.synchronize().unwrap();
            // 墙钟（200 发；含 ~host 发射常数）—— 与既有 `marlin_tile_sweep`
            // 同法：**同一形状跨档位比较**有效（host 常数近似相同），绝对值偏大。
            const N: usize = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..N {
                launch(tk, tn).expect("launch");
            }
            stream.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;
            let bytes = (n * k / 2 + (k / G as usize) * n * 2 + m * k * 2 + m * n * 2) as f64;
            let gbs = bytes / (us * 1e-6) / 1e9;
            println!(
                "{tag:>16} {us:9.2} {gbs:9.1} {:6.1}% {per_step:9} {:8.2}  {tag2}",
                100.0 * gbs / PEAK_GBS,
                us * per_step as f64 / 1000.0
            );
            Some(us)
        };
        // auto（生产路径）
        if let Some(us) = measure(-1, -1, "256", "auto") {
            acc_us += us * per_step as f64;
        }
        // 显式档（已实例化子集；auto 已选中的那档会重复出现，作对照）
        for (tk, tn, th) in [
            (128, 128, "256"),
            (64, 128, "128"),
            (128, 64, "128"),
            (64, 256, "256"),
            (128, 256, "256"),
        ] {
            let _ = measure(tk, tn, th, &format!("k{tk}n{tn}t{th}"));
        }
    }
    println!(
        "[qwen4-dense] auto 合计 = {:.2} ms/步（m=1，spec off；引擎实测 2.97 ⇒ 差额=发射/图内间隙）",
        acc_us / 1000.0
    );
}

/// **q|k|v 合并 bank 的核级 A/B**（2026-12-10）：Qwen4 QSA 单卡 decode 档
/// 把 `q_proj(8192) ⊕ k_proj(512) ⊕ v_proj(512)` 拼成一条 `n=9216` bank
/// （`qkv_proj`）—— 装载期 n 维拼接 ⇒ 每层 **1 发** marlin 取代 3 发。
///
/// 本台子回答的是"**每发成本**到底省不省"：同一 m 下对比
/// `n=8192 + 512 + 512`（三发）与 `n=9216`（一发）。
///
/// 实测（3090 Ti，`OWL_TEST_DEVICE=41:00.0`）：m=1 三发 14.7 + 9.4 + 9.4
/// = 33.5 µs → 单发 16.2 µs（**省 17.3 µs/层**）；m=5 同形（34.9 → 16.4）。
/// ⇒ 串行发射几何下合并是硬赚。
///
/// ⚠️ **但引擎级 A/B 看不到这笔收益**（2026-12-10 定谳）：
/// ① 本台子走 `gemm_v2_awq_raw`(g128 对称/kU4)，而生产 Qwen4 是 **g32+zp**
///    → 引擎里 k/v 单发只 4.3 µs（不是这里 9.4 µs），可省 ≈7.6 µs/层；
/// ② 引擎 decode 图的**核时之和 > 步跨度**（≈10.0 vs 9.44 ms/步）⇒ 多流
///    重叠已把这部分小发的成本藏起来了，合并只换来"发数 −20/步"，设备
///    时间不动（nsys 同窗口 A/B：9.443 → 9.452 ms/步；端到端 96.05 → 96.74 t/s，
///    都在噪声内）。
/// ⇒ 结论：q|k|v 合并**不是** decode 的杠杆（前提"发射税"不成立）；真正的
/// 账在 `marlin` 的**大流带宽**（64% 峰值）与 HC 六件/专家 GEMV 上。
///
/// 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=41:00.0 \
///        cargo test --release -p owl-kernels --features device,marlin \
///        --test marlin_bw_bench marlin_merged_qkv_probe -- --nocapture`
#[test]
fn marlin_merged_qkv_probe() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    const K: usize = 2048;
    let (q, k, v) = (8192usize, 512usize, 512usize);
    println!(
        "{:>26} {:>3} {:>11} {:>9} {:>8}",
        "shape", "m", "µs/launch", "GB/s", "%peak"
    );
    for m in [1usize, 5] {
        let mut sum = 0.0;
        for (n, tag) in [(q, "q_proj"), (k, "k_proj"), (v, "v_proj")] {
            let (us, gbs) = bench_shape(&ctx, &stream, n, K, m);
            sum += us;
            println!(
                "{:>26} {:>3} {:>11.2} {:>9.1} {:>7.1}%",
                format!("{tag} n={n}"),
                m,
                us,
                gbs,
                gbs / PEAK_GBS * 100.0
            );
        }
        let (us, gbs) = bench_shape(&ctx, &stream, q + k + v, K, m);
        println!(
            "{:>26} {:>3} {:>11.2} {:>9.1} {:>7.1}%  ⇒ 三发和 {sum:.2} µs → 合并 {us:.2} µs \
             (省 {:.2} µs/层 × 10 层 = {:.0} µs/步)",
            format!("qkv_proj n={}", q + k + v),
            m,
            us,
            gbs,
            gbs / PEAK_GBS * 100.0,
            sum - us,
            (sum - us) * 10.0
        );
    }
}

///
/// **W4A8 int8 8-row 对拍**(2026-10-22;famp-marlin port 的硬门)。
///
/// 同一组随机数据跑两次:
/// 1. `w4a8_m8=true`(kS8 grouped,m8 8-row);
/// 2. `w4a8_m8=false`(旧 16-row 路)。 两次都与 host 显式反量化参考比;再把 m8 与 16-row 直接比。 形状取 m=8(g32, n=256, k=512)—— 正好命中 spec verify 的 m8 档。
#[test]
fn marlin_w4a8_m8_parity() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let (m, n, k, g) = (8usize, 256usize, 512usize, G as usize);
    let groups = k / g;

    // 非退化数据:A 有正负、q∈[8,15]、zp∈[0,7]、s 幅值真实。
    let a_i8: Vec<i8> = (0..m * k)
        .map(|i| (((i * 13 + 7) % 255) as i32 - 127) as i8)
        .collect();
    let a_s: Vec<f32> = (0..m).map(|i| 0.02 + i as f32 * 0.0031).collect();
    let q: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 3) % 8 + 8) as u8).collect();
    let s: Vec<f32> = (0..n * groups)
        .map(|i| 0.02 + ((i * 13) % 13) as f32 * 0.004)
        .collect();
    let zp: Vec<u8> = (0..n * groups).map(|i| ((i * 5 + 2) % 8) as u8).collect();

    let b_packed = owl_kernels::family::marlin::repack::pack_marlin_b_a8(&q, k, n);
    let (s_bits, factor) = owl_kernels::family::marlin::repack::pack_marlin_s_a8(&s, n, groups);
    let z_packed = owl_kernels::family::marlin::repack::pack_marlin_z_a8(&zp, n, groups);
    let a_scales: Vec<f32> = a_s.iter().map(|x| x * factor).collect();
    let ws_len = owl_kernels::family::marlin::v2_workspace_len(n);
    let ws = vec![0i32; ws_len];
    let zero = vec![0u16; m * n];

    let (mut da, mut das, mut db, mut ds, mut dz, mut dws, mut dc);
    unsafe {
        da = stream.alloc::<i8>(m * k).unwrap();
        das = stream.alloc::<f32>(m).unwrap();
        db = stream.alloc::<i32>(b_packed.len()).unwrap();
        ds = stream.alloc::<u16>(s_bits.len()).unwrap();
        dz = stream.alloc::<i32>(z_packed.len()).unwrap();
        dws = stream.alloc::<i32>(ws.len()).unwrap();
        dc = stream.alloc::<u16>(m * n).unwrap();
    }
    stream.memcpy_htod(&a_i8, &mut da).unwrap();
    stream.memcpy_htod(&a_scales, &mut das).unwrap();
    stream.memcpy_htod(&b_packed, &mut db).unwrap();
    stream.memcpy_htod(&s_bits, &mut ds).unwrap();
    stream.memcpy_htod(&z_packed, &mut dz).unwrap();
    stream.memcpy_htod(&ws, &mut dws).unwrap();
    stream.memcpy_htod(&zero, &mut dc).unwrap();
    let (a_p, _) = da.device_ptr(&stream);
    let (as_p, _) = das.device_ptr(&stream);
    let (b_p, _) = db.device_ptr(&stream);
    let (c_p, _) = dc.device_ptr(&stream);
    let (s_p, _) = ds.device_ptr(&stream);
    let (z_p, _) = dz.device_ptr(&stream);
    let (ws_p, _) = dws.device_ptr(&stream);
    let cu_stream = stream.cu_stream() as usize;

    let launch = |w4a8_m8: bool| unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_w4a8_raw(
            a_p as *const i8,
            b_p as *const i32,
            c_p as *mut u16,
            s_p as *const u16,
            z_p as *const i32,
            as_p as *const f32,
            std::ptr::null(),
            m as i32,
            n as i32,
            k as i32,
            ws_p as *mut i32,
            G,
            dev as i32,
            cu_stream,
            w4a8_m8,
        )
        .expect("marlin w4a8 launch")
    };
    let run = |w4a8_m8: bool| {
        launch(w4a8_m8);
        stream.synchronize().unwrap();
        let mut buf = vec![0u16; m * n];
        stream.memcpy_dtoh(&dc, &mut buf).unwrap();
        buf.into_iter()
            .map(|b| half::f16::from_bits(b).to_f32())
            .collect::<Vec<f32>>()
    };

    let got_m8 = run(true);
    let got_16 = run(false);

    // host 参考:与 oracle 同一式(原始 q/s/zp + 折因子后的 a_scale)
    let mut want = vec![0f32; m * n];
    for r in 0..m {
        for nn in 0..n {
            let mut acc = 0f32;
            for kk in 0..k {
                let qv = q[nn * k + kk] as f32;
                let zv = zp[nn * groups + kk / g] as f32;
                acc += a_i8[r * k + kk] as f32 * (qv - zv) * s[nn * groups + kk / g];
            }
            // kernel 出口 = a_s × (q−zp) × s(s_bits 已按 max 归一);
            // a_scales 里折的 factor 与 s_bits 的 1/factor 抵消 ⇒ host 用原始 a_s。
            want[r * n + nn] = acc * a_s[r];
        }
    }

    let stat = |got: &[f32]| {
        let mut max_abs = 0.0f32;
        let mut max_ref = 0.0f32;
        for (x, w) in got.iter().zip(&want) {
            max_abs = max_abs.max((x - w).abs());
            max_ref = max_ref.max(w.abs());
        }
        max_abs / max_ref.max(1e-6)
    };
    let e8 = stat(&got_m8);
    let e16 = stat(&got_16);
    let mut diff = 0.0f32;
    for (x, y) in got_m8.iter().zip(&got_16) {
        diff = diff.max((x - y).abs());
    }
    let ref_max = want.iter().fold(0.0f32, |a, b| a.max(b.abs())).max(1e-6);
    println!(
        "[w4a8-m8] m={m} n={n} k={k} g={g}: m8 rel={e8:.3e} · 16row rel={e16:.3e} · m8-vs-16 max|Δ|/max={:.3e}",
        diff / ref_max
    );
    assert!(e8 < 2e-2, "W4A8 m8 与 host 参考偏差过大:{e8}");
    assert!(e16 < 2e-2, "W4A8 16-row 与 host 参考偏差过大:{e16}");
    assert!(
        diff / ref_max < 2e-2,
        "W4A8 m8 与 16-row 偏差过大:{:.3e}",
        diff / ref_max
    );
}

/// **MLP gate+up 合并 A/B**(2026-10-23 verify 算子优化):
/// 当前 Mlp 是 two × 17408×5120;合并后 one × 34816×5120。
/// 字节相同，测的是小批 m=7/8 的 tile/发射效率是否更好。
#[ignore = "bench: mlp gate+up 合并 A/B"]
#[test]
fn marlin_mlp_merge_ab() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    println!(
        "[device] ordinal={dev} name={:?}",
        ctx.name().unwrap_or_default()
    );
    for m in [1usize, 7, 8] {
        let (u1, _g1) = bench_shape(&ctx, &stream, 17408, 5120, m);
        let (u2, _g2) = bench_shape(&ctx, &stream, 34816, 5120, m);
        println!(
            "[mlp-merge] m={m} two×17408={:.1}µs merged={:.1}µs Δ={:+.1}µs ({:+.1}%)",
            u1 * 2.0,
            u2,
            u2 - u1 * 2.0,
            (u2 / (u1 * 2.0) - 1.0) * 100.0
        );
    }
}

/// **W4A16 AWQ 小批 tile sweep**(2026-10-23):m=7/8,真实 MLP/GDN 形状。
/// 显式 cfg 口只给台子用；threads 由 `MARLIN_THREADS` 注入（selector 实例表）。
#[ignore = "bench: W4A16 AWQ m7/m8 tile sweep"]
#[test]
fn marlin_tile_sweep() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let m: usize = owl_shared::env_reader::parse_or("OWL_TILE_M", 8usize);
    // Qwen4-35B-A3B dense 形状（2026-12-08 加）：k=2048、m=5、n ∈ {512 shared gate/up, 4096 attn q}
    let q4: usize = owl_shared::env_reader::parse_or("OWL_TILE_Q4", 1usize);
    let (k, shapes): (usize, Vec<usize>) = if q4 == 1 {
        (2048, vec![512usize, 4096])
    } else {
        (5120, vec![17408usize, 5120])
    };
    for n in shapes {
        let a_h: Vec<u16> = vec![f16_one(); m * k];
        let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
        let c_h: Vec<u16> = vec![0u16; m * n];
        let s_h: Vec<u16> = vec![f16_one(); (k / G as usize) * n];
        let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
        let ws_len = owl_kernels::family::marlin::v2_workspace_len(n);
        let ws_h: Vec<i32> = vec![0_i32; ws_len];
        let (mut a, mut b, mut c, mut s, mut z, mut ws);
        unsafe {
            a = stream.alloc::<u16>(a_h.len()).unwrap();
            b = stream.alloc::<i32>(b_h.len()).unwrap();
            c = stream.alloc::<u16>(c_h.len()).unwrap();
            s = stream.alloc::<u16>(s_h.len()).unwrap();
            z = stream.alloc::<i32>(z_h.len()).unwrap();
            ws = stream.alloc::<i32>(ws_h.len()).unwrap();
        }
        stream.memcpy_htod(&a_h, &mut a).unwrap();
        stream.memcpy_htod(&b_h, &mut b).unwrap();
        stream.memcpy_htod(&c_h, &mut c).unwrap();
        stream.memcpy_htod(&s_h, &mut s).unwrap();
        stream.memcpy_htod(&z_h, &mut z).unwrap();
        stream.memcpy_htod(&ws_h, &mut ws).unwrap();
        let (a_p, _) = a.device_ptr(&stream);
        let (b_p, _) = b.device_ptr(&stream);
        let (c_p, _) = c.device_ptr(&stream);
        let (s_p, _) = s.device_ptr(&stream);
        let (z_p, _) = z.device_ptr(&stream);
        let (ws_p, _) = ws.device_ptr(&stream);
        let cu = stream.cu_stream() as usize;
        let run = |tk: i32, tn: i32, th: &str| -> Option<f64> {
            std::env::set_var("MARLIN_THREADS", th);
            // 先探一发：error 3 = 该档未实例化/形状不合 ⇒ 记 n/a（不 panic）
            {
                let probe = unsafe {
                    owl_kernels::family::marlin::gemm_v2_awq_raw_cfg(
                        a_p as *const u16,
                        b_p as *const i32,
                        c_p as *mut u16,
                        s_p as *const u16,
                        z_p as *const i32,
                        m as i32,
                        n as i32,
                        k as i32,
                        ws_p as *mut i32,
                        G,
                        dev as i32,
                        cu,
                        tk,
                        tn,
                    )
                };
                if probe.is_err() {
                    return None;
                }
            }
            let launch = || unsafe {
                owl_kernels::family::marlin::gemm_v2_awq_raw_cfg(
                    a_p as *const u16,
                    b_p as *const i32,
                    c_p as *mut u16,
                    s_p as *const u16,
                    z_p as *const i32,
                    m as i32,
                    n as i32,
                    k as i32,
                    ws_p as *mut i32,
                    G,
                    dev as i32,
                    cu,
                    tk,
                    tn,
                )
                .expect("tile launch")
            };
            for _ in 0..5 {
                launch();
            }
            stream.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                launch();
            }
            stream.synchronize().unwrap();
            Some(t0.elapsed().as_secs_f64() * 1e6 / 50.0)
        };
        let fmt = |v: Option<f64>| match v {
            Some(x) => format!("{x:.1}"),
            None => "n/a".to_string(),
        };
        let auto = run(-1, -1, "256");
        let c1 = run(128, 128, "256");
        let c2 = run(64, 128, "128");
        let c3 = run(128, 64, "128");
        let c4 = run(64, 256, "256");
        let c5 = run(128, 256, "256");
        println!(
            "[tile-sweep] n={n} m={m} auto={} | k128n128t256={} k64n128t128={} \
             k128n64t128={} k64n256t256={} k128n256t256={}",
            fmt(auto),
            fmt(c1),
            fmt(c2),
            fmt(c3),
            fmt(c4),
            fmt(c5)
        );
    }
}

// ============================================================================
// **W4A8 tile 扫档台**(2026-11-01;"marlin 还有没有油水"的判决器)
// ============================================================================
//
// 判据不是"比上一版快",而是**离 int8 张量核墙有多远**:
//   - 3080(GA102 全卡 68 SM)int8 dense ≈ 237 TOPS(4-bit 无硬件 ⇒ 吃 int8 MMA);
//   - 3090 Ti(84 SM)≈ 320 TOPS。
// 同时算 **B 流量下界** `round_up(m/64) × n×k/2` —— marlin 的 CTA 是
// 64 行 × tile_n 列,同一份 B 切片会被 m/64 个 m-block 各读一遍 ⇒ m 越大越
// 易从"带宽墙"转"算力墙",这是 thread_m_blocks 之外唯一的物理约束。
//
// 扫的是**已实例化**的档(selector 只有 stages=4):(thread_k, thread_n) ∈
// {(64,256),(64,128),(128,64),(128,128)};auto 档同时打印作对照。

/// 单档计时(µs/发)+ TFLOPS + B 有效带宽
// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
fn bench_w4a8_cfg(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    k: usize,
    m: usize,
    thread_k: i32,
    thread_n: i32,
    threads: i32,
) -> Result<(f64, f64, f64), i32> {
    // 显式档要同时给 threads:`MARLIN_THREADS` 只在 thread_k/n 都给出时被读
    // (C 侧诊断口;selector 的实例化表里 tmb=4 的 tn=128/tk=128 档恒配 128 线程)。
    if threads > 0 {
        std::env::set_var("MARLIN_THREADS", threads.to_string());
    } else {
        std::env::remove_var("MARLIN_THREADS");
    }
    let a_h: Vec<i8> = vec![1i8; m * k];
    let as_h: Vec<f32> = vec![1.0f32; m];
    let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
    let c_h: Vec<u16> = vec![0u16; m * n];
    let s_h: Vec<u16> = vec![0x0100u16; (k / G as usize) * n];
    let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
    let ws_h: Vec<i32> = vec![0_i32; owl_kernels::family::marlin::v2_workspace_len(n)];

    let (mut a, mut asd, mut b, c, mut s, mut z, mut ws);
    unsafe {
        a = stream.alloc::<i8>(a_h.len()).unwrap();
        asd = stream.alloc::<f32>(as_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c = stream.alloc::<u16>(c_h.len()).unwrap();
        s = stream.alloc::<u16>(s_h.len()).unwrap();
        z = stream.alloc::<i32>(z_h.len()).unwrap();
        ws = stream.alloc::<i32>(ws_h.len()).unwrap();
    }
    stream.memcpy_htod(&a_h, &mut a).unwrap();
    stream.memcpy_htod(&as_h, &mut asd).unwrap();
    stream.memcpy_htod(&b_h, &mut b).unwrap();
    stream.memcpy_htod(&s_h, &mut s).unwrap();
    stream.memcpy_htod(&z_h, &mut z).unwrap();
    stream.memcpy_htod(&ws_h, &mut ws).unwrap();

    let (a_p, _) = a.device_ptr(stream);
    let (as_p, _) = asd.device_ptr(stream);
    let (b_p, _) = b.device_ptr(stream);
    let (c_p, _) = c.device_ptr(stream);
    let (s_p, _) = s.device_ptr(stream);
    let (z_p, _) = z.device_ptr(stream);
    let (ws_p, _) = ws.device_ptr(stream);
    let cu_stream = stream.cu_stream() as usize;
    let dev = ctx.ordinal() as i32;

    let launch = || unsafe {
        owl_kernels::family::marlin::gemm_v2_awq_w4a8_cfg_raw(
            a_p as *const i8,
            b_p as *const i32,
            c_p as *mut u16,
            s_p as *const u16,
            z_p as *const i32,
            as_p as *const f32,
            m as i32,
            n as i32,
            k as i32,
            ws_p as *mut i32,
            G,
            dev,
            cu_stream,
            thread_k,
            thread_n,
        )
    };
    // 该档未实例化 ⇒ selector 返回 3;先探一发,失败直接报 n/a(不污染计时)
    launch()?;
    for _ in 0..4 {
        let _ = launch();
    }
    stream.synchronize().unwrap();
    const ITERS: usize = 30;
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        let _ = launch();
    }
    stream.synchronize().unwrap();
    let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
    let tf = 2.0 * m as f64 * n as f64 * k as f64 / (us * 1e-6) / 1e12;
    // B 流量下界:每个 64 行 m-block 各读一遍完整权重
    let b_bytes = (m.div_ceil(64) * n * k / 2) as f64;
    let b_gbs = b_bytes / (us * 1e-6) / 1e9;
    Ok((us, tf, b_gbs))
}

/// **W4A8 tile 扫档**(真实 27B 形状 × prefill m;auto vs 四个实例化档)。
///
/// 只回答一个问题:auto 挑的档离"物理墙"多远,换档有没有 ≥3% 的油水。
#[ignore = "bench: marlin W4A8 tile 扫档(还有没有油水的判决器)"]
#[test]
fn marlin_w4a8_tile_sweep() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    println!(
        "[device] ordinal={dev} name={:?} sms=?",
        ctx.name().unwrap_or_default()
    );

    // TP2 每 rank 的 n(行并行切 n;k 不切)
    let shapes: &[(usize, usize, &str)] = &[
        (17408, 5120, "gate+up /2"),
        (2560, 17408, "down /2"),
        (4096, 5120, "attn qkv /2"),
        (8192, 5120, "gdn qkvz /2"),
        (2560, 6144, "gdn o /2"),
    ];
    // (thread_k, thread_n, threads);-1 = auto。已实例化表(kS8×kU4,tmb=4)只有三档:
    // {64,256,256} / {64,128,128} / {128,64,128}。
    let cfgs: &[(i32, i32, i32)] = &[(-1, -1, -1), (64, 256, 256), (64, 128, 128), (128, 64, 128)];
    println!(
        "{:>14} {:>6} {:>10} {:>9} {:>9} {:>10}",
        "shape", "m", "cfg(k,n)", "µs", "TFLOPS", "B GB/s"
    );
    for &(n, k, _t) in shapes {
        for m in [512usize, 2048] {
            for &(tk, tn, th) in cfgs {
                let label = if tk < 0 {
                    "auto".to_string()
                } else {
                    format!("{tk},{tn}/{th}")
                };
                match bench_w4a8_cfg(&ctx, &stream, n, k, m, tk, tn, th) {
                    Ok((us, tf, gbs)) => println!(
                        "{:>14} {:>6} {:>10} {:>9.1} {:>9.1} {:>10.1}",
                        format!("{n}x{k}"),
                        m,
                        label,
                        us,
                        tf,
                        gbs
                    ),
                    Err(e) => println!(
                        "{:>14} {:>6} {:>10}   n/a(err {e})",
                        format!("{n}x{k}"),
                        m,
                        label
                    ),
                }
            }
        }
    }
}

/// **窄 n 档细扫**(down_proj / gdn-o 的 n≤2560 形状;2026-11-01)。
///
/// 目的:auto 的兜底 override(`n/tn × ceil(m/tmb) × 4 ≤ sms` → {128,64,128})
/// 只覆盖"极小 m";这里找 **n 窄 × m 中等** 时 {64,128,128} 的赢面边界,
/// 判"生产要不要加一条形状条件"。
#[ignore = "bench: marlin W4A8 窄 n 细扫(形状条件判决)"]
#[test]
fn marlin_w4a8_narrow_n_sweep() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let shapes: &[(usize, usize)] = &[(2560, 17408), (2560, 6144), (4096, 5120)];
    let cfgs: &[(i32, i32, i32)] = &[(-1, -1, -1), (64, 128, 128), (128, 64, 128)];
    println!(
        "{:>14} {:>6} {:>13} {:>9} {:>9}",
        "shape", "m", "cfg", "µs", "TFLOPS"
    );
    for &(n, k) in shapes {
        for m in [128usize, 256, 384, 512, 768, 1024] {
            for &(tk, tn, th) in cfgs {
                let label = if tk < 0 {
                    "auto=64,256".to_string()
                } else {
                    format!("{tk},{tn}/{th}")
                };
                match bench_w4a8_cfg(&ctx, &stream, n, k, m, tk, tn, th) {
                    Ok((us, tf, _)) => println!(
                        "{:>14} {:>6} {:>13} {:>9.1} {:>9.1}",
                        format!("{n}x{k}"),
                        m,
                        label,
                        us,
                        tf
                    ),
                    Err(e) => println!(
                        "{:>14} {:>6} {:>13}  n/a({e})",
                        format!("{n}x{k}"),
                        m,
                        label
                    ),
                }
            }
        }
    }
}

/// **W4A8 M-split 尾部一致性**（2026-11-04，1k 质量门定位）：
/// 同一份 A 用 m=1040 跑（host 会拆 1024+16）与只跑尾部 16 行，
/// 应逐位一致；同时 m=1040 的前 1024 行应与 m=1024 单发一致。
/// 若不一致，根因在 host 的 M-split 指针/c_tmp 复用，而非 prefill 核。
/// **W4A8 prefill M 扫描**（2026-12-09）：引擎在 `model.quant=w4a8` +
/// `prefill_chunk > 256` 时 ILLEGAL_ADDRESS（f16 KV 则正常）。本门把 marlin
/// 单独按生产形状扫 m，判「崩不崩在 marlin 自己」。
#[test]
fn marlin_w4a8_m_prefill_sweep() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    for (n, k) in [(4096usize, 2048usize), (2048, 512), (2048, 2048)] {
        for m in [8usize, 64, 256, 288, 320, 512, 1024] {
            let (us, gbs, _t) = bench_shape_a8(&ctx, &stream, n, k, m, false);
            eprintln!("[m-sweep] n={n:5} k={k:5} m={m:5}: {us:8.1} µs {gbs:6.0} GB/s");
        }
    }
}

#[test]
fn marlin_w4a8_m_split_tail_parity() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    let (m_full, m_head, m_tail) = (1040usize, 1024usize, 16usize);
    let (n, k) = (1024usize, 5120usize);
    let g = G as usize;
    let groups = k / g;

    let a_i8: Vec<i8> = (0..m_full * k)
        .map(|i| (((i * 13 + 7) % 255) as i32 - 127) as i8)
        .collect();
    let a_s: Vec<f32> = (0..m_full)
        .map(|i| 0.02 + (i % 37) as f32 * 0.001)
        .collect();
    let q: Vec<u8> = (0..n * k).map(|i| ((i * 7 + 3) % 8 + 8) as u8).collect();
    let s: Vec<f32> = (0..n * groups)
        .map(|i| 0.02 + ((i * 13) % 13) as f32 * 0.004)
        .collect();
    let zp: Vec<u8> = (0..n * groups).map(|i| ((i * 5 + 2) % 8) as u8).collect();

    let b_packed = owl_kernels::family::marlin::repack::pack_marlin_b_a8(&q, k, n);
    let (s_bits, factor) = owl_kernels::family::marlin::repack::pack_marlin_s_a8(&s, n, groups);
    let z_packed = owl_kernels::family::marlin::repack::pack_marlin_z_a8(&zp, n, groups);
    let ws = vec![0i32; owl_kernels::family::marlin::v2_workspace_len(n)];

    // 三份 A / a_s / C：full=1040、head=1024、tail=16（tail 取全量的 1024..1039）
    let a_head = &a_i8[..m_head * k];
    let a_tail = &a_i8[m_head * k..];
    let as_head: Vec<f32> = a_s[..m_head].iter().map(|x| x * factor).collect();
    let as_tail: Vec<f32> = a_s[m_head..].iter().map(|x| x * factor).collect();
    let as_full: Vec<f32> = a_s.iter().map(|x| x * factor).collect();

    unsafe {
        let mut da_full = stream.alloc::<i8>(m_full * k).unwrap();
        let mut das_full = stream.alloc::<f32>(m_full).unwrap();
        let mut dc_full = stream.alloc::<u16>(m_full * n).unwrap();
        let mut da_head = stream.alloc::<i8>(m_head * k).unwrap();
        let mut das_head = stream.alloc::<f32>(m_head).unwrap();
        let mut dc_head = stream.alloc::<u16>(m_head * n).unwrap();
        let mut da_tail = stream.alloc::<i8>(m_tail * k).unwrap();
        let mut das_tail = stream.alloc::<f32>(m_tail).unwrap();
        let mut dc_tail = stream.alloc::<u16>(m_tail * n).unwrap();
        let m_small = 64usize;
        let mut da_small = stream.alloc::<i8>(m_small * k).unwrap();
        let mut das_small = stream.alloc::<f32>(m_small).unwrap();
        let mut dc_small = stream.alloc::<u16>(m_small * n).unwrap();
        let mut db = stream.alloc::<i32>(b_packed.len()).unwrap();
        let mut ds = stream.alloc::<u16>(s_bits.len()).unwrap();
        let mut dz = stream.alloc::<i32>(z_packed.len()).unwrap();
        let mut dws = stream.alloc::<i32>(ws.len()).unwrap();
        stream.memcpy_htod(&a_i8, &mut da_full).unwrap();
        stream.memcpy_htod(&as_full, &mut das_full).unwrap();
        stream
            .memcpy_htod(&vec![0u16; m_full * n], &mut dc_full)
            .unwrap();
        stream.memcpy_htod(a_head, &mut da_head).unwrap();
        stream.memcpy_htod(&as_head, &mut das_head).unwrap();
        stream
            .memcpy_htod(&vec![0u16; m_head * n], &mut dc_head)
            .unwrap();
        stream.memcpy_htod(a_tail, &mut da_tail).unwrap();
        stream.memcpy_htod(&as_tail, &mut das_tail).unwrap();
        stream
            .memcpy_htod(&vec![0u16; m_tail * n], &mut dc_tail)
            .unwrap();
        stream
            .memcpy_htod(&a_i8[..m_small * k], &mut da_small)
            .unwrap();
        stream
            .memcpy_htod(&as_full[..m_small], &mut das_small)
            .unwrap();
        stream
            .memcpy_htod(&vec![0u16; m_small * n], &mut dc_small)
            .unwrap();
        stream.memcpy_htod(&b_packed, &mut db).unwrap();
        stream.memcpy_htod(&s_bits, &mut ds).unwrap();
        stream.memcpy_htod(&z_packed, &mut dz).unwrap();
        stream.memcpy_htod(&ws, &mut dws).unwrap();

        let (b_p, _) = db.device_ptr(&stream);
        let (s_p, _) = ds.device_ptr(&stream);
        let (z_p, _) = dz.device_ptr(&stream);
        let (ws_p, _) = dws.device_ptr(&stream);
        let cu_stream = stream.cu_stream() as usize;
        let run = |a: &cudarc::driver::CudaSlice<i8>,
                   a_s: &cudarc::driver::CudaSlice<f32>,
                   c: &mut cudarc::driver::CudaSlice<u16>,
                   m: usize| {
            let (a_p, _) = a.device_ptr(&stream);
            let (as_p, _) = a_s.device_ptr(&stream);
            let (c_p, _) = c.device_ptr(&stream);
            owl_kernels::family::marlin::gemm_v2_awq_w4a8_raw(
                a_p as *const i8,
                b_p as *const i32,
                c_p as *mut u16,
                s_p as *const u16,
                z_p as *const i32,
                as_p as *const f32,
                std::ptr::null(),
                m as i32,
                n as i32,
                k as i32,
                ws_p as *mut i32,
                G,
                dev as i32,
                cu_stream,
                false,
            )
            .expect("marlin w4a8 launch");
        };
        run(&da_full, &das_full, &mut dc_full, m_full);
        run(&da_head, &das_head, &mut dc_head, m_head);
        run(&da_tail, &das_tail, &mut dc_tail, m_tail);
        run(&da_small, &das_small, &mut dc_small, m_small);
        stream.synchronize().unwrap();

        let mut c_full = vec![0u16; m_full * n];
        let mut c_head = vec![0u16; m_head * n];
        let mut c_tail = vec![0u16; m_tail * n];
        let mut c_small = vec![0u16; m_small * n];
        stream.memcpy_dtoh(&dc_full, &mut c_full).unwrap();
        stream.memcpy_dtoh(&dc_head, &mut c_head).unwrap();
        stream.memcpy_dtoh(&dc_tail, &mut c_tail).unwrap();
        stream.memcpy_dtoh(&dc_small, &mut c_small).unwrap();

        // 1) full 的前 1024 行 vs 单发 head
        let d_head = c_full[..m_head * n]
            .iter()
            .zip(&c_head)
            .filter(|(a, b)| a != b)
            .count();
        // 2) full 的尾 16 行 vs 单发 tail
        let d_tail = c_full[m_head * n..]
            .iter()
            .zip(&c_tail)
            .filter(|(a, b)| a != b)
            .count();
        let d_small = c_full[..m_small * n]
            .iter()
            .zip(&c_small)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "[w4a8-msplit] full={m_full} n={n} k={k}: head_diff_bits={d_head}/{} tail_diff_bits={d_tail}/{} m64_diff_bits={d_small}/{}",
            m_head * n,
            m_tail * n,
            m_small * n
        );
        assert_eq!(d_head, 0, "m=1040 的前 1024 行与 m=1024 单发不逐位一致");
        assert_eq!(d_tail, 0, "m=1040 的尾 16 行与 m=16 单发不逐位一致");
        assert_eq!(d_small, 0, "m=1040 的前 64 行与 m=64 单发不逐位一致");
    }
}

/// **decode 形状逐核带宽(2026-11-27)**:TP2 每 rank 的真实 n/k,m=8/16。
/// 判据:若单核能跑 ~800GB/s,则 verify 慢在图内空隙;若只有 ~300GB/s,
/// 则核本体就是瓶颈。
#[ignore = "bench: marlin A8 decode 形状带宽"]
#[test]
fn marlin_a8_decode_shapes_bandwidth() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();
    println!(
        "\n{:>14} {:>3} {:>10} {:>9} {:>10} {:>9}",
        "shape(n,k)", "m", "a8 µs", "GB/s", "%peak", "a16 µs"
    );
    let shapes: &[(usize, usize, &str)] = &[
        (17408, 5120, "mlp gate+up/rank"),
        (5120, 8704, "mlp down/rank"),
        (4096, 5120, "attn qkv/rank"),
        (5120, 3072, "attn o/rank"),
        (8192, 5120, "gdn in/rank"),
        (5120, 6144, "gdn out/rank"),
        (248320, 5120, "lm head(full)"),
    ];
    for &(n, k, tag) in shapes {
        for m in [8usize, 16, 32] {
            let (us8, gbs8, _tf8) = bench_shape_a8(&ctx, &stream, n, k, m, false);
            let (us16, _gbs16) = bench_shape(&ctx, &stream, n, k, m);
            println!(
                "{:>14} {:>3} {:>10.1} {:>9.1} {:>9.1}% {:>9.1}  {}",
                format!("{n}x{k}"),
                m,
                us8,
                gbs8,
                gbs8 / PEAK_GBS * 100.0,
                us16,
                tag
            );
        }
    }
}

/// **线程档扫描（2026-12-17）**：27B 四形状 × m=7 × (thread_k, thread_n) 组合。
///
/// 动机：nsys 上 verify 每轮 marlin 11.43ms（≈604 GB/s = 3080 峰的 79%），
/// 而 `marlin_bandwidth_27b_shapes` 单核冷态显示 n 小的形状只有 73%（5120×6144）、
/// 大的 87%（34816×5120）。怀疑是 **thread_n=128 ⇒ n/thread_n=40 CTA < 68 SM**
/// 的波量化。本台子用 `gemm_v2_awq_w4a8_cfg_raw` 显式扫档，给生产侧选档提供判据。
#[ignore = "bench: marlin W4A8 thread 档扫描（27B 形状）"]
#[test]
fn marlin_27b_thread_cfg_sweep() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    let stream = ctx.default_stream();

    let shapes: &[(usize, usize, &str)] = &[
        (34816, 5120, "mlp gate+up"),
        (5120, 17408, "mlp down"),
        (16384, 5120, "gdn in_qkvz"),
        (5120, 6144, "gdn out_proj"),
    ];
    // (thread_k, thread_n, num_threads) —— 合法组合按 host 侧表 + 实例化表
    let cfgs: &[(i32, i32, usize)] = &[
        (-1, -1, 0), // auto（生产口径）
        (64, 128, 128),
        (128, 128, 256),
        (128, 64, 128),
        (64, 64, 128),
    ];
    const M: usize = 7;
    let gbs_peak = 760.0f64; // 3080 HBM 规格峰值
    println!(
        "{:>15} {:>10} {:>10} {:>12} {:>9} {:>7}",
        "shape", "th_k", "th_n", "µs/launch", "GB/s", "%760"
    );
    for &(n, k, tag) in shapes {
        for &(tk, tn, threads) in cfgs {
            let (us, gbs) = bench_shape_a8_cfg(&ctx, &stream, n, k, M, tk, tn, threads);
            println!(
                "{:>15} {:>10} {:>10} {:>12.1} {:>9.1} {:>6.1}%",
                tag,
                tk,
                tn,
                us,
                gbs,
                gbs / gbs_peak * 100.0
            );
        }
    }
}

/// 单形状单 m 计时（显式 thread 档；事件计时 ITERS 发取均值）
#[allow(clippy::too_many_arguments)] // benchmark 逐维度参数显式展开
fn bench_shape_a8_cfg(
    ctx: &std::sync::Arc<CudaContext>,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    k: usize,
    m: usize,
    thread_k: i32,
    thread_n: i32,
    num_threads: usize,
) -> (f64, f64) {
    let _ = num_threads; // 档表由 host 侧按 (thread_k, thread_n) 反查，不在此入参
    let a_h: Vec<i8> = vec![1i8; m * k];
    let as_h: Vec<f32> = vec![1.0f32; m];
    let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
    let c_h: Vec<u16> = vec![0u16; m * n];
    let s_h: Vec<u16> = vec![0x0100u16; (k / G as usize) * n];
    let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
    let ws_len = owl_kernels::family::marlin::v2_workspace_len(n);
    let ws_h: Vec<i32> = vec![0_i32; ws_len];

    let (mut a, mut asd, mut b, mut c, mut s, mut z, mut ws);
    unsafe {
        a = stream.alloc::<i8>(a_h.len()).unwrap();
        asd = stream.alloc::<f32>(as_h.len()).unwrap();
        b = stream.alloc::<i32>(b_h.len()).unwrap();
        c = stream.alloc::<u16>(c_h.len()).unwrap();
        s = stream.alloc::<u16>(s_h.len()).unwrap();
        z = stream.alloc::<i32>(z_h.len()).unwrap();
        ws = stream.alloc::<i32>(ws_h.len()).unwrap();
    }
    stream.memcpy_htod(&a_h, &mut a).unwrap();
    stream.memcpy_htod(&as_h, &mut asd).unwrap();
    stream.memcpy_htod(&b_h, &mut b).unwrap();
    stream.memcpy_htod(&c_h, &mut c).unwrap();
    stream.memcpy_htod(&s_h, &mut s).unwrap();
    stream.memcpy_htod(&z_h, &mut z).unwrap();
    stream.memcpy_htod(&ws_h, &mut ws).unwrap();

    let (a_p, _) = a.device_ptr(stream);
    let (as_p, _) = asd.device_ptr(stream);
    let (b_p, _) = b.device_ptr(stream);
    let (c_p, _) = c.device_ptr(stream);
    let (s_p, _) = s.device_ptr(stream);
    let (z_p, _) = z.device_ptr(stream);
    let (ws_p, _) = ws.device_ptr(stream);
    let cu_stream = stream.cu_stream() as usize;

    let launch = |a_p, as_p, b_p, c_p, s_p, z_p, ws_p| unsafe {
        let e = owl_kernels::family::marlin::gemm_v2_awq_w4a8_cfg_raw(
            a_p as *const i8,
            b_p as *const i32,
            c_p as *mut u16,
            s_p as *const u16,
            z_p as *const i32,
            as_p as *const f32,
            m as i32,
            n as i32,
            k as i32,
            ws_p as *mut i32,
            G,
            ctx.ordinal() as i32,
            cu_stream,
            thread_k,
            thread_n,
        );
        if let Err(c) = e {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| println!("  [cfg err] th=({thread_k},{thread_n}) → err {c}"));
        }
    };
    const ITERS: usize = 30;
    for _ in 0..5 {
        launch(a_p, as_p, b_p, c_p, s_p, z_p, ws_p);
    }
    stream.synchronize().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..ITERS {
        launch(a_p, as_p, b_p, c_p, s_p, z_p, ws_p);
    }
    stream.synchronize().unwrap();
    let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
    let bytes = (n * k / 2 + (k / G as usize) * n * 2 + m * k + m * n * 2) as f64;
    (us, bytes / (us * 1e-6) / 1e9)
}
