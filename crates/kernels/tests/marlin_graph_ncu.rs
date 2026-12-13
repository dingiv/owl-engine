//! **图内 marlin W4A8 的 NCU 口径台子**（2026-12-21）。
//!
//! 为什么单独写：生产 verify 的 marlin 全在 **CUDA Graph 节点**里，而 `ncu` 直接跟
//! server 会崩（本档 `malloc(): unaligned tcache chunk`，见
//! roadmap.local/2026-12-17-27B双3080-nsys逐核与d6档.md §4）⇒ 用**同形状、同 stream、
//! 同样背靠背**的图把核复现出来，再对本进程跑 `--graph-profiling node`。
//!
//! 形状 = verify 轮（m=7）在生产上的真实 4 个 dense 矩阵（27B TP2 每 rank 切 n）：
//!   gate+up 17408×5120 · down 5120×17408 · gdn_in 16384×5120 · gdn_out 5120×6144
//!
//! 跑法：
//! ```text
//! OWL_TEST_DEVICE=0000:01:00.0 cargo test -p owl-kernels --release --features marlin \
//!   --test marlin_graph_ncu -- --nocapture
//! # NCU（图内节点）：
//! ncu_cli --graph-profiling node --kernel-name regex:marlin --launch-skip 8 \
//!   --launch-count 4 --set full ./target/release/deps/marlin_graph_ncu-*
//! ```
#![cfg(feature = "marlin")]

use cudarc::driver::{CudaContext, DevicePtr};

const G: i32 = 32;

struct Tensors {
    a: cudarc::driver::CudaSlice<i8>,
    asd: cudarc::driver::CudaSlice<f32>,
    b: cudarc::driver::CudaSlice<i32>,
    c: cudarc::driver::CudaSlice<u16>,
    s: cudarc::driver::CudaSlice<u16>,
    z: cudarc::driver::CudaSlice<i32>,
    ws: cudarc::driver::CudaSlice<i32>,
}

fn alloc(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    n: usize,
    k: usize,
    m: usize,
) -> Tensors {
    let a_h: Vec<i8> = vec![1i8; m * k];
    let as_h: Vec<f32> = vec![1.0f32; m];
    let b_h: Vec<i32> = vec![0x2222_2222_i32; (k / 8) * n];
    let c_h: Vec<u16> = vec![0u16; m * n];
    let s_h: Vec<u16> = vec![0x0100u16; (k / G as usize) * n];
    let z_h: Vec<i32> = vec![0_i32; (k / G as usize) * (n / 8) + 16];
    let ws_h: Vec<i32> = vec![0_i32; owl_kernels::family::marlin::v2_workspace_len(n)];
    let mut t;
    unsafe {
        t = Tensors {
            a: stream.alloc::<i8>(a_h.len()).unwrap(),
            asd: stream.alloc::<f32>(as_h.len()).unwrap(),
            b: stream.alloc::<i32>(b_h.len()).unwrap(),
            c: stream.alloc::<u16>(c_h.len()).unwrap(),
            s: stream.alloc::<u16>(s_h.len()).unwrap(),
            z: stream.alloc::<i32>(z_h.len()).unwrap(),
            ws: stream.alloc::<i32>(ws_h.len()).unwrap(),
        };
    }
    stream.memcpy_htod(&a_h, &mut t.a).unwrap();
    stream.memcpy_htod(&as_h, &mut t.asd).unwrap();
    stream.memcpy_htod(&b_h, &mut t.b).unwrap();
    stream.memcpy_htod(&c_h, &mut t.c).unwrap();
    stream.memcpy_htod(&s_h, &mut t.s).unwrap();
    stream.memcpy_htod(&z_h, &mut t.z).unwrap();
    stream.memcpy_htod(&ws_h, &mut t.ws).unwrap();
    t
}

#[test]
fn marlin_graph_ncu() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(dev).expect("ctx");
    ctx.bind_to_thread().unwrap();
    // 捕获必须非缺省流（legacy default stream 不支持 capture）
    let stream = ctx.new_stream().expect("stream");
    let cu_stream = stream.cu_stream() as usize;
    // verify 轮 m=7（d6 档 = 7 行）
    const M: usize = 7;
    let shapes: &[(usize, usize, &str)] = &[
        (17408, 5120, "mlp gate+up"),
        (5120, 17408, "mlp down"),
        (16384, 5120, "gdn in_qkvz"),
        (5120, 6144, "gdn out_proj"),
    ];
    let only = std::env::var("OWL_NCU_SHAPE").ok();
    for &(n, k, tag) in shapes {
        if let Some(w) = only.as_deref() {
            if !tag.contains(w) {
                continue;
            }
        }
        let t = alloc(&stream, n, k, M);
        let (a_p, _) = t.a.device_ptr(&stream);
        let (as_p, _) = t.asd.device_ptr(&stream);
        let (b_p, _) = t.b.device_ptr(&stream);
        let (c_p, _) = t.c.device_ptr(&stream);
        let (s_p, _) = t.s.device_ptr(&stream);
        let (z_p, _) = t.z.device_ptr(&stream);
        let (ws_p, _) = t.ws.device_ptr(&stream);
        let launch = || unsafe {
            owl_kernels::family::marlin::gemm_v2_awq_w4a8_raw(
                a_p as *const i8,
                b_p as *const i32,
                c_p as *mut u16,
                s_p as *const u16,
                z_p as *const i32,
                as_p as *const f32,
                std::ptr::null(),
                M as i32,
                n as i32,
                k as i32,
                ws_p as *mut i32,
                G,
                ctx.ordinal() as i32,
                cu_stream,
                false,
            )
            .expect("marlin launch")
        };
        // 暖机（同生产：图外先跑几发）
        for _ in 0..3 {
            launch();
        }
        stream.synchronize().unwrap();
        // 图：16 发背靠背（生产图内相邻 marlin 也是背靠背）
        const REPS: usize = 16;
        stream
            .begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL)
            .expect("begin capture");
        for _ in 0..REPS {
            launch();
        }
        let graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
            .expect("end capture")
            .expect("graph");
        const REPLAY: usize = 8;
        let t0 = std::time::Instant::now();
        for _ in 0..REPLAY {
            unsafe { graph.launch() }.expect("graph launch");
        }
        stream.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / (REPLAY * REPS) as f64;
        let bytes = (n * k / 2 + (k / G as usize) * n * 2 + M * k + M * 4 + M * n * 2) as f64;
        let gbs = bytes / (us * 1e-6) / 1e9;
        println!(
            "[graph-marlin] {tag:<14} n={n:<6} k={k:<6} m={M}  {us:7.2} µs/发  {gbs:6.1} GB/s  ({pct:.1}% of 760)",
            pct = gbs / 760.0 * 100.0
        );
        // 让 ncu 有干净的匹配窗口：再 replay 几次
        for _ in 0..4 {
            unsafe { graph.launch() }.expect("graph launch");
        }
        stream.synchronize().unwrap();
    }
}
