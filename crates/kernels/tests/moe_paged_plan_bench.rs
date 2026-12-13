//! `owl_moe_paged_plan_f32` 单核台：E=256/K=128/n=8，all-hit 与 1-miss 两档，
//! 直接扫 blockDim 64/128/256/512/1024。用来判“plan 19µs/层”是核内计算还是
//! 单 block 1024 线程的 barrier/发射固定成本。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!   -p owl-kernels --test moe_paged_plan_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/elems/moe_paged.cu");
const E: usize = 256;
const K: usize = 128;
const N: usize = 8;

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    let src = SRC.replace(
        "#include <cstdint>",
        "typedef unsigned int uint32_t; typedef int int32_t; typedef unsigned long long uintptr_t;",
    );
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
        .load_function("owl_moe_paged_plan_f32")
        .expect("fn")
}

#[test]
fn plan_block_scan() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[plan] device = {}", ctx.name().unwrap_or_default());
    let f = compile(&ctx);

    let mut res_slot_v = vec![u32::MAX; E];
    let mut res_expert_v = vec![0u32; K];
    for s in 0..K {
        res_slot_v[s] = s as u32;
        res_expert_v[s] = s as u32;
    }
    let mut d_res_slot = stream.memcpy_stod(&res_slot_v).unwrap();
    let mut d_res_expert = stream.memcpy_stod(&res_expert_v).unwrap();
    let mut d_lastuse = stream.alloc_zeros::<u32>(K).unwrap();
    let mut d_step = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_waves = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_step_slot = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_plan = stream.alloc_zeros::<u32>(2 * K).unwrap();
    let mut d_plan_count = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_hits = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_page = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_stat = stream.alloc_zeros::<u32>(16 + E).unwrap();

    let d_hit_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 7.])
        .unwrap();
    let d_miss_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 200.])
        .unwrap();

    let mut flush = stream.memcpy_stod(&vec![0u8; 64 << 20]).unwrap();
    let mut flush_l2 = || {
        stream
            .memcpy_htod(&vec![0u8; 64 << 20], &mut flush)
            .unwrap();
    };

    for (label, ids) in [("all-hit", &d_hit_ids), ("1-miss", &d_miss_ids)] {
        for block in [32usize, 64, 128, 256, 512, 1024] {
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = || unsafe {
                stream
                    .launch_builder(&f)
                    .arg(ids)
                    .arg(&mut d_res_slot)
                    .arg(&mut d_res_expert)
                    .arg(&mut d_lastuse)
                    .arg(&mut d_step)
                    .arg(&mut d_waves)
                    .arg(&mut d_step_slot)
                    .arg(&mut d_plan)
                    .arg(&mut d_plan_count)
                    .arg(&mut d_hits)
                    .arg(&mut d_page)
                    .arg(&mut d_stat)
                    .arg(&(N as i32))
                    .arg(&(E as i32))
                    .arg(&(K as i32))
                    .arg(&0i32)
                    .launch(cfg)
                    .unwrap();
            };
            // warm
            for _ in 0..32 {
                launch();
            }
            stream.synchronize().unwrap();
            let mut ts = Vec::new();
            for _ in 0..11 {
                flush_l2();
                stream.synchronize().unwrap();
                let t = Instant::now();
                launch();
                stream.synchronize().unwrap();
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "[plan] {label:>7} block={block:<4} p50={:8.3} µs",
                ts[ts.len() / 2] * 1e3
            );
        }
    }
}

/// **换页事件环的独立门**（2026-12-11 审计）：`owl_moe_paged_plan_f32` 驱逐时
/// 必须往 host 声明的环里写 `(step, in, out, out_lastuse, kind)`，且：
/// ① 全命中不写（游标不动）；② 单波 LRU 一条（kind=1，out_lastuse 是真值）；
/// ③ 多波一次 128 条（kind=2）⇒ 游标按真实条数涨，环只留最新容量条（覆盖不报错）。
///
/// 布局与 `crates/models/src/layers/qwen4/moe/paged.rs::PagedStat` 同源（本 crate 不能
/// 依赖 models，故按同一公式展开）：`base = 16 + E`；
/// `stat[base+0]=累计条数, [base+1]=容量, [base+2]=步长, [base+3+i*stride+{0..4}]`。
///
/// 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=3 cargo test --release \
///   -p owl-kernels --test moe_paged_plan_bench plan_evict_ring -- --nocapture`
#[test]
fn plan_evict_ring() {
    const CAP: usize = 64;
    const STRIDE: usize = 5;
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx);

    let base = 16 + E;
    let words = base + 3 + CAP * STRIDE;
    // 环头由 host 声明（容量/步长）；真实路径在 `PagedStat::init_ring`。
    let mut stat = vec![0u32; words];
    stat[base + 1] = CAP as u32;
    stat[base + 2] = STRIDE as u32;

    let mut res_slot_v = vec![u32::MAX; E];
    let mut res_expert_v = vec![0u32; K];
    for s in 0..K {
        res_slot_v[s] = s as u32;
        res_expert_v[s] = s as u32;
    }
    let mut d_res_slot = stream.memcpy_stod(&res_slot_v).unwrap();
    let mut d_res_expert = stream.memcpy_stod(&res_expert_v).unwrap();
    let mut d_lastuse = stream.alloc_zeros::<u32>(K).unwrap();
    let mut d_step = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_waves = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_step_slot = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_plan = stream.alloc_zeros::<u32>(2 * K).unwrap();
    let mut d_plan_count = stream.alloc_zeros::<u32>(1).unwrap();
    let mut d_hits = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_page = stream.alloc_zeros::<u32>(E).unwrap();
    let mut d_stat = stream.memcpy_stod(&stat).unwrap();

    // 用 macro 而不是闭包：闭包会把 `d_stat` 等可变借用攥到作用域结束，
    // 之后就没法 `memcpy_dtoh` 读它了。
    macro_rules! launch {
        ($ids:expr, $n:expr) => {{
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&mut $ids)
                    .arg(&mut d_res_slot)
                    .arg(&mut d_res_expert)
                    .arg(&mut d_lastuse)
                    .arg(&mut d_step)
                    .arg(&mut d_waves)
                    .arg(&mut d_step_slot)
                    .arg(&mut d_plan)
                    .arg(&mut d_plan_count)
                    .arg(&mut d_hits)
                    .arg(&mut d_page)
                    .arg(&mut d_stat)
                    .arg(&($n as i32))
                    .arg(&(E as i32))
                    .arg(&(K as i32))
                    .arg(&0i32) // policy = LRU
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
        }};
    }

    // ① 全命中：不写环（游标必须还是 0）。
    let mut hit_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 7.])
        .unwrap();
    launch!(hit_ids, N);
    stream.synchronize().unwrap();
    let mut host = vec![0u32; words];
    stream.memcpy_dtoh(&d_stat, &mut host).unwrap();
    assert_eq!(host[base], 0, "全命中不得写换页事件");

    // ② 单波 LRU 一条：ids 0..6 命中（占槽 0..6）；槽 7 在上一步被命中过
    //    （lastuse=1），所以 LRU 选**槽 8**（lastuse=0，槽号最小）⇒ 顶出 expert 8。
    let mut miss_ids = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 200.])
        .unwrap();
    launch!(miss_ids, N);
    stream.synchronize().unwrap();
    stream.memcpy_dtoh(&d_stat, &mut host).unwrap();
    assert_eq!(host[base], 1, "一次单波驱逐 ⇒ 一条事件");
    let r = &host[base + 3..base + 3 + STRIDE];
    assert_eq!(r[0], 2, "step = 第 2 次发射的 ns");
    assert_eq!(r[1], 200, "in = 200");
    assert_eq!(r[2], 8, "out = 8（槽 0..7 本步命中/上步刚用过，LRU 取最小 lastuse 槽）");
    assert_eq!(r[3], 0, "被顶者末次 = 0（初始 lastuse）");
    assert_eq!(r[4], 1, "kind = 1（单波 LRU）");

    // ③ 多波：300 条 entry 路由全 256 个 expert（need > K=128）⇒ 128 条覆盖事件
    //    （所有槽都在本步被路由 ⇒ 没有空闲槽改嫁），环只留最新 64 条。
    let ids: Vec<f32> = (0..300).map(|i| (i % E) as f32).collect();
    let mut wide = stream.memcpy_stod(&ids).unwrap();
    let before = host[base];
    launch!(wide, ids.len());
    stream.synchronize().unwrap();
    stream.memcpy_dtoh(&d_stat, &mut host).unwrap();
    assert_eq!(
        host[base] - before,
        128,
        "多波一轮 = E−K = 128 条驱逐（prefill 一次搬满）"
    );
    let newest = ((host[base] - 1) as usize) % CAP;
    let r = &host[base + 3 + newest * STRIDE..base + 3 + newest * STRIDE + STRIDE];
    assert_eq!(r[0], 3, "step = 第 3 次发射");
    assert_eq!(r[4], 2, "kind = 2（多波覆盖）");
    assert!(
        (r[2] as usize) < E && (r[1] as usize) < E,
        "事件里的专家号必须在界内: in={} out={}",
        r[1],
        r[2]
    );
    eprintln!(
        "[plan] 换页事件环门通过：全命中不写 / 单波 1 条 / 多波 128 条（环容量 {CAP}，游标 {}）",
        host[base]
    );

    // ④ **代价**：事件写在驱逐路径上（每事件 6 个 u32 写到 host 映射）。
    // 同一形状 1-miss 档，环开/关各 400 发，比单发均值（含 sync 一次）。
    let mut stat_off = vec![0u32; words];
    stat_off[base + 1] = 0; // 环关
    let mut d_stat_off = stream.memcpy_stod(&stat_off).unwrap();
    let mut probe = stream
        .memcpy_stod(&[0f32, 1., 2., 3., 4., 5., 6., 200.])
        .unwrap();
    for (label, stat_on) in [("events", true), ("off", false)] {
        let n = 400usize;
        for _ in 0..32 {
            // warm
            if stat_on {
                launch!(probe, N);
            } else {
                unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&mut probe)
                        .arg(&mut d_res_slot)
                        .arg(&mut d_res_expert)
                        .arg(&mut d_lastuse)
                        .arg(&mut d_step)
                        .arg(&mut d_waves)
                        .arg(&mut d_step_slot)
                        .arg(&mut d_plan)
                        .arg(&mut d_plan_count)
                        .arg(&mut d_hits)
                        .arg(&mut d_page)
                        .arg(&mut d_stat_off)
                        .arg(&(N as i32))
                        .arg(&(E as i32))
                        .arg(&(K as i32))
                        .arg(&0i32)
                        .launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .unwrap();
                }
            }
        }
        stream.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..n {
            if stat_on {
                launch!(probe, N);
            } else {
                unsafe {
                    stream
                        .launch_builder(&f)
                        .arg(&mut probe)
                        .arg(&mut d_res_slot)
                        .arg(&mut d_res_expert)
                        .arg(&mut d_lastuse)
                        .arg(&mut d_step)
                        .arg(&mut d_waves)
                        .arg(&mut d_step_slot)
                        .arg(&mut d_plan)
                        .arg(&mut d_plan_count)
                        .arg(&mut d_hits)
                        .arg(&mut d_page)
                        .arg(&mut d_stat_off)
                        .arg(&(N as i32))
                        .arg(&(E as i32))
                        .arg(&(K as i32))
                        .arg(&0i32)
                        .launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .unwrap();
                }
            }
        }
        stream.synchronize().unwrap();
        eprintln!(
            "[plan] 事件写代价 {label:>6}: {:.3} µs/发（400 发含 1 次 sync）",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }
}
