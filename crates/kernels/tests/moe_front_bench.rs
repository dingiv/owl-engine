//! **MoE 前奏三合一单算子台子**（2026-12-13 W16，decode 发射结构第一刀）。
//!
//! 被测：
//!   - 三发链：`owl_moe_router_f32` → `owl_moe_offsets_f32` → `owl_moe_dispatch_f32`
//!   - 一发档：`owl_moe_front_f32`（route + offsets + dispatch，单 CTA，t == 1）
//!
//! 为什么要有这个台子：decode 每步 1975 发、单发固定成本 ≈2.3 µs（核内 ramp/
//! drain），前奏这 5 发每层 15.7 µs 里绝大部分是**发射**而不是算术。台子把
//! 生产形状（Qwen4：E=256、K=8、logits `[1, E+1]` 来自 router+sg 合流）钉住，
//! 给出「三发链 µs」vs「一发档 µs」以及**逐位一致性**（weights/ids/off/disp）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=01:00.0 \
//!   cargo test --release -p owl-kernels --features device --test moe_front_bench -- --nocapture
//! ```
//! （`OWL_BENCH_ARCH` 可覆盖 nvrtc 目标，缺省 `compute_86`；4080 用 `compute_89`。）

mod fi_support;
use fi_support::time_us_amortized_reps;

/// `owl_moe_offsets_f32` 的 `skip` 实参：本台子无哨兵（-1）。
const MINUS1: i32 = -1;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;

const SRC_ROUTER: &str = include_str!("../cu/elems/moe_router.cu");
const SRC_DISPATCH: &str = include_str!("../cu/elems/moe_dispatch.cu");
const SRC_FRONT: &str = include_str!("../cu/elems/moe_front.cu");
/// nvrtc 没有 host 头搜索路径 ⇒ `#include <cstdint>` 换成 typedef 副本。
const TYPES: &str = "\
typedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\n\
typedef unsigned int uint32_t;\ntypedef unsigned long long uint64_t;\n\
typedef signed char int8_t;\ntypedef short int16_t;\ntypedef int int32_t;\n\
typedef long long int64_t;\n";

fn compile(ctx: &Arc<CudaContext>, src: &'static str, entry: &str) -> CudaFunction {
    let arch = std::env::var("OWL_BENCH_ARCH").unwrap_or_else(|_| "compute_86".into());
    let patched = src
        .replace("#include<cstdint>", TYPES)
        .replace("#include <cstdint>", TYPES)
        .replace("#include<stdint.h>", TYPES)
        .replace("#include <stdint.h>", TYPES)
        // nvrtc 无 `<math.h>`：`INFINITY` 用位型内建替身（语义相同）
        .replace("-INFINITY", "__int_as_float(0xff800000)")
        .replace("INFINITY", "__int_as_float(0x7f800000)");
    let leaked = Box::leak(patched.into_boxed_str());
    let opts = cudarc::nvrtc::CompileOptions {
        arch: Some(Box::leak(arch.into_boxed_str())),
        include_paths: vec!["/usr/local/cuda/include".into()],
        ..Default::default()
    };
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(leaked, opts).expect("nvrtc");
    ctx.load_module(ptx)
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

// **图回放计时**（唯一可信口径）：把 R 发放进一张 CUDA 图，再整图回放 N 次。
//
// 为什么不直接数 launch：decode 生产档是**图内回放**（节点间空隙 0.03 µs），
// 而 host 侧逐发提交（cudarc `launch_builder` + 本机 load>5）单发就要几微秒
// ⇒ 直接计时量到的是**主机提交**，不是设备。台子第一版就踩了这个坑
// （三发链 11.1 µs 全是 CPU 价）。

/// 把 `launch` 重复 `reps` 次捕获成一张图（之后按图计时/回放）。
fn capture(
    stream: &Arc<cudarc::driver::CudaStream>,
    reps: usize,
    launch: impl Fn(&Arc<cudarc::driver::CudaStream>),
) -> cudarc::driver::CudaGraph {
    stream
        .begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL)
        .expect("begin capture");
    for _ in 0..reps {
        launch(stream);
    }
    stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
        .expect("end capture")
        .expect("graph")
}

/// 确定性伪随机（LCG；只为让 top-k 有区分度，不需要统计性质）。
fn lcg(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 16777216.0) * 8.0 - 4.0
        })
        .collect()
}

#[test]
fn moe_front_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    // 非默认流：legacy default stream 不支持 capture（CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED）
    let stream = ctx.new_stream().expect("stream");

    let f_route = compile(&ctx, SRC_ROUTER, "owl_moe_router_f32");
    let f_off = compile(&ctx, SRC_DISPATCH, "owl_moe_offsets_f32");
    let f_disp = compile(&ctx, SRC_DISPATCH, "owl_moe_dispatch_f32");
    let f_front = compile(&ctx, SRC_FRONT, "owl_moe_front_f32");
    // **空核地板**（单 block）：launch 本身值多少 µs —— 判"该减发射还是该减算术"的分水岭
    const EMPTY: &str = "extern \"C\" __global__ void owl_bench_empty(float* o) { if (blockIdx.x == 0xffffffffu) o[0] = 0.0f; }";
    let f_empty32 = compile(&ctx, EMPTY, "owl_bench_empty");
    let f_empty256 = f_empty32.clone();
    // 共享内存假设：同样的空核 + 5KB shared（router/front 的声明量级）
    const EMPTY_SH: &str = "extern \"C\" __global__ void owl_bench_empty_sh(float* o) { __shared__ float s[1024]; __shared__ unsigned char c[1024]; if (blockIdx.x == 0xffffffffu) { o[0] = s[threadIdx.x & 1023]; c[0] = 1; } }";
    let f_esh = compile(&ctx, EMPTY_SH, "owl_bench_empty_sh");
    // **全局读一趟**：判"每核 2 µs 的固定成本"是不是访存冷启（1KB 读 + 归约）
    const RD1: &str = "extern \"C\" __global__ void owl_bench_read1(const float* x, float* o) { float m = -1e30f; for (int i = (int)threadIdx.x; i < 257; i += (int)blockDim.x) m = fmaxf(m, x[i]); for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off)); __shared__ float r[8]; if ((threadIdx.x & 31) == 0) r[threadIdx.x >> 5] = m; __syncthreads(); if (threadIdx.x == 0xffffffffu) o[0] = r[0] + m; }";
    let f_rd1 = compile(&ctx, RD1, "owl_bench_read1");
    // ② 真用 5KB shared（上面那条被 DCE 掉了，不能作证）+ ③ 真写 256 float
    const SH_REAL: &str = "extern \"C\" __global__ void owl_bench_sh_real(const float* x, float* o) { __shared__ float s[1024]; __shared__ unsigned char c[1024]; const int i = (int)threadIdx.x; s[i] = x[i]; c[i] = (unsigned char)i; __syncthreads(); if (i == 0) o[0] = s[1] + (float)c[2]; }";
    const WR_REAL: &str = "extern \"C\" __global__ void owl_bench_wr_real(const float* x, float* o) { const int i = (int)threadIdx.x; o[i] = x[i] + 1.0f; }";
    let f_shr = compile(&ctx, SH_REAL, "owl_bench_sh_real");
    let f_wrr = compile(&ctx, WR_REAL, "owl_bench_wr_real");

    // 生产形状（Qwen4-35B-A3B：E=256、top_k=8、logits = router+sg 合流 [1,E+1]）
    let (e, k, lstride) = (256usize, 8usize, 257usize);
    let slots = k;
    let logits = lcg(lstride, 0x5eed_1234);

    let mut d_logits: CudaSlice<f32> = unsafe { stream.alloc::<f32>(lstride) }.unwrap();
    stream.memcpy_htod(&logits, &mut d_logits).unwrap();

    // 三发链的输出块：route 的 [2K | E+1] + dispatch 的 [3K] + inv [K]
    let d_r3: CudaSlice<f32> = unsafe { stream.alloc::<f32>(2 * slots + e + 1) }.unwrap();
    let d_off3: CudaSlice<f32> = unsafe { stream.alloc::<f32>(e + 1) }.unwrap();
    let d_disp3: CudaSlice<f32> = unsafe { stream.alloc::<f32>(3 * slots) }.unwrap();
    let d_inv: CudaSlice<u32> = unsafe { stream.alloc::<u32>(slots) }.unwrap();
    // 一发档
    let total = 2 * slots + (e + 1) + 3 * slots;
    let d_front: CudaSlice<f32> = unsafe { stream.alloc::<f32>(total) }.unwrap();
    // **router 的 scratch 面**（`cnt[E] | ticket[E]`；`use_scratch=0` 档不用它，
    // 但 ABI 必须递一个合法指针 —— 缺这一对参数 = `CUDA_ERROR_INVALID_VALUE`，
    // 本台子 2026-12-16 就是因为路由核涨价到 9 参而整体失效的）。
    let d_scratch: CudaSlice<i32> = unsafe { stream.alloc::<i32>(2 * e) }.unwrap();

    let (e_i, ls_i, k_i, slots_i, t_i, one_i, zero_i) = (
        e as i32,
        lstride as i32,
        k as i32,
        slots as i32,
        1i32,
        1i32,
        0i32,
    );

    // 设备指针一次取好（`device_ptr` 的 guard 活到 test 结束），launch 只递
    // u64 指针 —— 避免 CudaSlice/CudaView 的借用纠缠（台子内无别名风险：
    // route 的输出块被 dispatch 当输入读，与生产同一布局）。
    let (p_logits, _g0) = d_logits.device_ptr(&stream);
    let (p_r3, _g1) = d_r3.device_ptr(&stream);
    let (p_off3, _g2) = d_off3.device_ptr(&stream);
    let (p_disp3, _g3) = d_disp3.device_ptr(&stream);
    let (p_inv, _g4) = d_inv.device_ptr(&stream);
    let (p_front, _g5) = d_front.device_ptr(&stream);
    let (p_scratch, _g6) = d_scratch.device_ptr(&stream);
    let p_ids = p_r3;
    let p_w = p_r3 + (slots * 4) as u64;

    let chain = |stream: &Arc<cudarc::driver::CudaStream>| unsafe {
        stream
            .launch_builder(&f_route)
            .arg(&p_logits)
            .arg(&p_scratch)
            .arg(&p_r3)
            .arg(&t_i)
            .arg(&e_i)
            .arg(&ls_i)
            .arg(&k_i)
            .arg(&one_i)
            .arg(&zero_i)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("route");
        stream
            .launch_builder(&f_off)
            .arg(&p_ids)
            .arg(&p_off3)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&MINUS1) // skip：无哨兵
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("offsets");
        stream
            .launch_builder(&f_disp)
            .arg(&p_ids)
            .arg(&p_w)
            .arg(&p_off3)
            .arg(&p_disp3)
            .arg(&p_inv)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&k_i)
            .launch(LaunchConfig {
                grid_dim: (e as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("dispatch");
    };

    let fused = |stream: &Arc<cudarc::driver::CudaStream>| unsafe {
        stream
            .launch_builder(&f_front)
            .arg(&p_logits)
            .arg(&p_front)
            .arg(&e_i)
            .arg(&ls_i)
            .arg(&k_i)
            .arg(&one_i)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("front");
    };

    // ── 计时（图回放，R=20 发/图 × N=200 次回放）────────────────────────────
    const REPS: usize = 20;
    let g_chain = capture(&stream, REPS, |st| chain(st));
    let g_front = capture(&stream, REPS, |st| fused(st));
    // **代码/发射 vs 数据**：同一个前奏核在 e=8 与 e=256 下的图内价。
    // 若两者相当 ⇒ 成本在**发射**（含每次 launch 作废的 i-cache 冷启 + ramp），
    // 不在数据/循环；若差很多 ⇒ 在循环体。
    let mut front_scan: Vec<(usize, usize, f64)> = Vec::new();
    for (fe, fk) in [(8usize, 2usize), (256, 8), (1024, 8)] {
        let mut d_l: CudaSlice<f32> = unsafe { stream.alloc::<f32>(fe + 1) }.unwrap();
        let lg = lcg(fe + 1, 0xdef_0001);
        stream.memcpy_htod(&lg, &mut d_l).unwrap();
        let ftotal = 2 * fk + (fe + 1) + 3 * fk;
        let d_o: CudaSlice<f32> = unsafe { stream.alloc::<f32>(ftotal) }.unwrap();
        let (pl, _gl) = d_l.device_ptr(&stream);
        let (po, _go) = d_o.device_ptr(&stream);
        let (fei, fki) = (fe as i32, fk as i32);
        let g = capture(&stream, REPS, |st| unsafe {
            st.launch_builder(&f_front)
                .arg(&pl)
                .arg(&po)
                .arg(&fei)
                .arg(&fei)
                .arg(&fki)
                .arg(&one_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("front-scan");
        });
        let t =
            time_us_amortized_reps(&stream, 3, 200, || g.launch().expect("replay")) / REPS as f64;
        front_scan.push((fe, fk, t));
    }
    g_chain.upload().expect("upload");
    g_front.upload().expect("upload");
    // **时钟预热**（关键）：这些核只有几 µs，冷机时 GPU 停在低功耗档
    // （实测 210 MHz ⇒ 时间虚高 ~10×）。先连续回放 ~0.3 s 把 SM 时钟拉满，
    // 再开始计时；否则量到的是"怠速"而不是 decode 稳态。
    for _ in 0..10_000 {
        g_chain.launch().expect("warm");
    }
    stream.synchronize().unwrap();
    let clk = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=clocks.sm,clocks.max.sm",
            "--format=csv,noheader",
            "-i",
            &ord.to_string(),
        ])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    eprintln!("[clocks] {}", clk.trim());
    // 单发档也量一下（只作参照：host 提交价 vs 图内价）
    let t_route = time_us_amortized_reps(&stream, 3, 200, || unsafe {
        stream
            .launch_builder(&f_route)
            .arg(&p_logits)
            .arg(&p_scratch)
            .arg(&p_r3)
            .arg(&t_i)
            .arg(&e_i)
            .arg(&ls_i)
            .arg(&k_i)
            .arg(&one_i)
            .arg(&zero_i)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("route");
    });
    let t_off = time_us_amortized_reps(&stream, 3, 200, || unsafe {
        stream
            .launch_builder(&f_off)
            .arg(&p_ids)
            .arg(&p_off3)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&MINUS1) // skip：无哨兵
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("offsets");
    });
    let t_disp = time_us_amortized_reps(&stream, 3, 200, || unsafe {
        stream
            .launch_builder(&f_disp)
            .arg(&p_ids)
            .arg(&p_w)
            .arg(&p_off3)
            .arg(&p_disp3)
            .arg(&p_inv)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&k_i)
            .launch(LaunchConfig {
                grid_dim: (e as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("dispatch");
    });

    // 逐核也各捕一张图（图内单核 = 该核真正的设备价，含自身 ramp）
    let launch_route = |st: &Arc<cudarc::driver::CudaStream>| unsafe {
        st.launch_builder(&f_route)
            .arg(&p_logits)
            .arg(&p_scratch)
            .arg(&p_r3)
            .arg(&t_i)
            .arg(&e_i)
            .arg(&ls_i)
            .arg(&k_i)
            .arg(&one_i)
            .arg(&zero_i)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("route");
    };
    let launch_off = |st: &Arc<cudarc::driver::CudaStream>| unsafe {
        st.launch_builder(&f_off)
            .arg(&p_ids)
            .arg(&p_off3)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&MINUS1) // skip：无哨兵
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("offsets");
    };
    let launch_disp = |st: &Arc<cudarc::driver::CudaStream>| unsafe {
        st.launch_builder(&f_disp)
            .arg(&p_ids)
            .arg(&p_w)
            .arg(&p_off3)
            .arg(&p_disp3)
            .arg(&p_inv)
            .arg(&slots_i)
            .arg(&e_i)
            .arg(&k_i)
            .launch(LaunchConfig {
                grid_dim: (e as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("dispatch");
    };
    // route 的 e/k 扫描：分离"固定成本"与"每轮 top-k 成本"
    // （scratch 面按最大 E 一次性备好：扫描里 `use_scratch=0`，只需合法指针）
    let d_scan_scratch: CudaSlice<i32> = unsafe { stream.alloc::<i32>(2 * 1024) }.unwrap();
    let (p_scan_scratch, _gs) = d_scan_scratch.device_ptr(&stream);
    let mut scan: Vec<(usize, usize, f64)> = Vec::new();
    for (se, sk) in [(8usize, 2usize), (256, 1), (256, 8), (1024, 8)] {
        let mut d_l: CudaSlice<f32> = unsafe { stream.alloc::<f32>(se + 1) }.unwrap();
        let lg = lcg(se + 1, 0xabc_0001);
        stream.memcpy_htod(&lg, &mut d_l).unwrap();
        let d_o: CudaSlice<f32> = unsafe { stream.alloc::<f32>(2 * sk + se + 1) }.unwrap();
        let (pl, _gl) = d_l.device_ptr(&stream);
        let (po, _go) = d_o.device_ptr(&stream);
        let (sei, ski) = (se as i32, sk as i32);
        let g = capture(&stream, REPS, |st| unsafe {
            st.launch_builder(&f_route)
                .arg(&pl)
                .arg(&p_scan_scratch)
                .arg(&po)
                .arg(&t_i)
                .arg(&sei)
                .arg(&sei) // lstride = e（合流档是 e+1，见生产档）
                .arg(&ski)
                .arg(&one_i)
                .arg(&zero_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .expect("route-scan");
        });
        let t =
            time_us_amortized_reps(&stream, 3, 200, || g.launch().expect("replay")) / REPS as f64;
        scan.push((se, sk, t));
    }
    let g_route = capture(&stream, REPS, launch_route);
    let g_off = capture(&stream, REPS, launch_off);
    let g_disp = capture(&stream, REPS, launch_disp);
    let g_e32 = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_empty32)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("empty32");
    });
    let g_e256 = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_empty256)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("empty256");
    });
    let g_esh = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_esh)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("empty_sh");
    });
    let g_rd1 = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_rd1)
            .arg(&p_logits)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("read1");
    });
    let t_rd1 =
        time_us_amortized_reps(&stream, 3, 200, || g_rd1.launch().expect("replay")) / REPS as f64;
    let g_shr = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_shr)
            .arg(&p_logits)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("sh_real");
    });
    let g_wrr = capture(&stream, REPS, |st| unsafe {
        st.launch_builder(&f_wrr)
            .arg(&p_logits)
            .arg(&p_front)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("wr_real");
    });
    let t_shr =
        time_us_amortized_reps(&stream, 3, 200, || g_shr.launch().expect("replay")) / REPS as f64;
    let t_wrr =
        time_us_amortized_reps(&stream, 3, 200, || g_wrr.launch().expect("replay")) / REPS as f64;
    let t_esh =
        time_us_amortized_reps(&stream, 3, 200, || g_esh.launch().expect("replay")) / REPS as f64;
    let t_e32 =
        time_us_amortized_reps(&stream, 3, 200, || g_e32.launch().expect("replay")) / REPS as f64;
    let t_e256 =
        time_us_amortized_reps(&stream, 3, 200, || g_e256.launch().expect("replay")) / REPS as f64;
    let t_route_g =
        time_us_amortized_reps(&stream, 3, 200, || g_route.launch().expect("replay")) / REPS as f64;
    let t_off_g =
        time_us_amortized_reps(&stream, 3, 200, || g_off.launch().expect("replay")) / REPS as f64;
    let t_disp_g =
        time_us_amortized_reps(&stream, 3, 200, || g_disp.launch().expect("replay")) / REPS as f64;
    let t_chain =
        time_us_amortized_reps(&stream, 3, 200, || g_chain.launch().expect("replay")) / REPS as f64;
    let t_front =
        time_us_amortized_reps(&stream, 3, 200, || g_front.launch().expect("replay")) / REPS as f64;

    eprintln!("\n=== MoE 前奏（E={e}, K={k}, logits [1,{lstride}]）===");
    eprintln!("host 逐发（含提交价，仅参照）：route {t_route:.3} / offsets {t_off:.3} / dispatch {t_disp:.3} µs");
    for (se, sk, t) in &scan {
        eprintln!("图内 route(e={se},k={sk}) = {t:.3} µs");
    }
    for (fe, fk, t) in &front_scan {
        eprintln!("图内 front(e={fe},k={fk}) = {t:.3} µs");
    }
    eprintln!("图内 空核地板：32 线程 {t_e32:.3} / 256 线程 {t_e256:.3} / 256 线程+5KB shared {t_esh:.3} µs（单 block）");
    eprintln!("图内 读 1KB + 归约（单 block 256 线程）= {t_rd1:.3} µs");
    eprintln!("图内 真用 5KB shared = {t_shr:.3} µs / 真写 256 float = {t_wrr:.3} µs");
    eprintln!("图内 单核：route {t_route_g:.3} / offsets {t_off_g:.3} / dispatch {t_disp_g:.3} µs");
    eprintln!("图内 三发链  {t_chain:8.3} µs（每发 {:.3}）", t_chain / 3.0);
    eprintln!("图内 一发档  {t_front:8.3} µs");
    eprintln!(
        "⇒ 省 {:.3} µs/层（{:.0}%），×40 层 = {:.1} µs/token（8.25 ms/token 的 {:.1}%）",
        t_chain - t_front,
        100.0 * (t_chain - t_front) / t_chain,
        (t_chain - t_front) * 40.0,
        100.0 * (t_chain - t_front) * 40.0 / 8250.0
    );
}
