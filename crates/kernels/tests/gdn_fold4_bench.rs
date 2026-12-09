//! **GDN fold 4 层一组台子**（2026-12-13，用户裁决：先单元/单算子，不先端到端）
//!
//! 目标：fold 的 recurrence 现在 30 发/轮（10.7µs/层，384 CTA 级），合并成
//! **4 层一发**（grid.z=4，512 CTA）后，波次从 1.5 波变 6 波，尾效应摊掉。
//!
//! 对照臂：
//!   A) 4 发 `owl_gdn_recurrence_varlen_gqa_f16`（逐层，write_state=1）
//!   B) 1 发 `owl_gdn_recurrence_varlen_gqa4_f16`（生产入口，同 body，blockIdx.z 选层）
//!
//! 门：两臂的 **state_out 与 out 逐字节相同**；计时用 L2 冲刷 + 充分暖机。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test gdn_fold4_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/gdn/gdn_recurrence.cu");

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

fn f16s(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x % 2001) as f32 - 1000.0) / 1000.0 * scale;
            half::f16::from_f32(v).to_bits()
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
            ((x % 2001) as f32 - 1000.0) / 2000.0
        })
        .collect()
}

const T: usize = 3; // m1 = 3（MTP d2 的 fold 行数上限）
const NK: usize = 16;
const NV: usize = 32;
const KD: usize = 128;
const VD: usize = 128;

struct Group {
    q: cudarc::driver::CudaSlice<u16>,
    k: cudarc::driver::CudaSlice<u16>,
    v: cudarc::driver::CudaSlice<u16>,
    g: cudarc::driver::CudaSlice<u16>,
    b: cudarc::driver::CudaSlice<u16>,
    st: cudarc::driver::CudaSlice<f32>,
    so: cudarc::driver::CudaSlice<f32>,
    o: cudarc::driver::CudaSlice<u16>,
}

#[test]
fn gdn_fold4_vs_four_launches() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[fold4] device = {}", ctx.name().unwrap_or_default());

    let src = SRC.to_string();
    let f_one = compile(&ctx, &src, "owl_gdn_recurrence_varlen_gqa_f16");
    let f_four = compile(&ctx, &src, "owl_gdn_recurrence_varlen_gqa4_f16");

    let slots = vec![0.0f32];
    let cu = vec![0.0f32, T as f32];
    let d_slots = stream.memcpy_stod(&slots).unwrap();
    let d_cu = stream.memcpy_stod(&cu).unwrap();

    let mut groups = Vec::new();
    for gi in 0..4 {
        let q = f16s(T * NK * KD, 0x100 + gi, 0.5);
        let k = f16s(T * NK * KD, 0x200 + gi, 0.5);
        let v = f16s(T * NV * VD, 0x300 + gi, 0.5);
        let g = f16s(T * NV, 0x400 + gi, 0.1);
        let b = f16s(T * NV, 0x500 + gi, 0.5);
        let st = f32s(NV * KD * VD, 0x600 + gi);
        groups.push(Group {
            q: stream.memcpy_stod(&q).unwrap(),
            k: stream.memcpy_stod(&k).unwrap(),
            v: stream.memcpy_stod(&v).unwrap(),
            g: stream.memcpy_stod(&g).unwrap(),
            b: stream.memcpy_stod(&b).unwrap(),
            st: stream.memcpy_stod(&st).unwrap(),
            so: stream.alloc_zeros::<f32>(NV * KD * VD).unwrap(),
            o: stream.alloc_zeros::<u16>(T * NV * VD).unwrap(),
        });
    }
    // B 臂的独立输出/出态（输入/状态只读，与 A 臂共享）
    let outs_b: Vec<(
        cudarc::driver::CudaSlice<f32>,
        cudarc::driver::CudaSlice<u16>,
    )> = (0..4)
        .map(|_| {
            (
                stream.alloc_zeros::<f32>(NV * KD * VD).unwrap(),
                stream.alloc_zeros::<u16>(T * NV * VD).unwrap(),
            )
        })
        .collect();

    let cfg_one = LaunchConfig {
        grid_dim: ((VD / 32) as u32, (NV) as u32, 1), // 4 × 32
        block_dim: (32, 4, 1),
        shared_mem_bytes: ((4 * KD + 4) * 4) as u32,
    };
    let cfg_four = LaunchConfig {
        grid_dim: ((VD / 32) as u32, (NV) as u32, 4),
        block_dim: (32, 4, 1),
        shared_mem_bytes: ((4 * KD + 4) * 4) as u32,
    };

    let q_scale = 1.0f32 / (KD as f32).sqrt();
    let run_one = |gs: &Vec<Group>, which: usize| {
        let g = &gs[which];
        unsafe {
            let mut b = stream.launch_builder(&f_one);
            b.arg(&g.q)
                .arg(&g.k)
                .arg(&g.v)
                .arg(&g.g)
                .arg(&g.b)
                .arg(&g.st)
                .arg(&g.so)
                .arg(&d_slots)
                .arg(&d_cu)
                .arg(&1usize)
                .arg(&NV)
                .arg(&NK)
                .arg(&KD)
                .arg(&VD)
                .arg(&q_scale)
                .arg(&1i32)
                .arg(&g.o)
                .launch(cfg_one)
                .unwrap();
        }
    };
    let run_four = |gs: &Vec<Group>,
                    outs: &Vec<(
        cudarc::driver::CudaSlice<f32>,
        cudarc::driver::CudaSlice<u16>,
    )>| {
        unsafe {
            let mut b = stream.launch_builder(&f_four);
            for (i, g) in gs.iter().enumerate() {
                b.arg(&g.q)
                    .arg(&g.k)
                    .arg(&g.v)
                    .arg(&g.g)
                    .arg(&g.b)
                    .arg(&g.st)
                    .arg(&outs[i].0)
                    .arg(&outs[i].1);
            }
            b.arg(&d_slots)
                .arg(&d_cu)
                .arg(&1usize)
                .arg(&NV)
                .arg(&NK)
                .arg(&KD)
                .arg(&VD)
                .arg(&q_scale)
                .arg(&4i32)
                .launch(cfg_four)
                .unwrap();
        }
    };

    // 逐字节门
    for i in 0..4 {
        run_one(&groups, i);
    }
    run_four(&groups, &outs_b);
    stream.synchronize().unwrap();
    for i in 0..4 {
        let a_so = stream.memcpy_dtov(&groups[i].so).unwrap();
        let b_so = stream.memcpy_dtov(&outs_b[i].0).unwrap();
        assert_eq!(a_so, b_so, "层 {i} state_out 逐字节不等");
        let a_o = stream.memcpy_dtov(&groups[i].o).unwrap();
        let b_o = stream.memcpy_dtov(&outs_b[i].1).unwrap();
        assert_eq!(a_o, b_o, "层 {i} out 逐字节不等");
    }

    // 计时：4 层 state 共 16MB；L2 冲刷 + 300ms 暖机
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
        let mut times = Vec::new();
        for _ in 0..7 {
            flush_l2();
            stream.synchronize().unwrap();
            let t = Instant::now();
            f();
            stream.synchronize().unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        let bytes =
            4 * (T * NK * KD * 2 * 2 + T * NV * VD * 2 + T * NV * 2 * 2 + NV * KD * VD * 4 * 2);
        eprintln!(
            "[fold4] {name:>22} {med:7.3} ms  {:7.1} GB/s",
            bytes as f64 / (med * 1e6)
        );
        med
    };

    let ms4 = bench("A: 4 发逐层", &mut || {
        for i in 0..4 {
            run_one(&groups, i);
        }
    });
    let ms1 = bench("B: 1 发 4 层", &mut || run_four(&groups, &outs_b));

    eprintln!(
        "[fold4] 判决: 4 发 {ms4:.3} ms → 1 发 {ms1:.3} ms（{:+.1}%）；\
         fold 30 层折算 {:.0} → {:.0} µs/轮",
        (ms1 / ms4 - 1.0) * 100.0,
        ms4 / 4.0 * 30.0 * 1e3,
        ms1 / 4.0 * 30.0 * 1e3
    );
    assert!(ms1 < ms4, "4 层合并没有变快（{ms4:.3} → {ms1:.3} ms）");
}
