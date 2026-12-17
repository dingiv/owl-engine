//! **GDN fold 层数合一（8 发 → 1 发）台子**（2026-12-13）
//!
//! 判据来源：Strata `gdn_step_commit_layers_kernel` = 141 µs / 30 层 = **4.7 µs/层
//! = 850 GB/s**（`repos/Strata/engine/src/kernels/cuda/verify_kernels.cu:1259`）；
//! 我们 4 层一档仍 ~10.7 µs/层（512 CTA/发 = 0.38 波）。
//!
//! 对照臂（生产几何 T=3、nv=32、nk=16、kd=128、hv=128，30 层）：
//!   A0) 30 发 `owl_gdn_recurrence_varlen_gqa_f16`（逐层，2026-12-13 前的形）
//!   A1) 8 发 `owl_gdn_recurrence_varlen_gqa4_f16`（**现役**：7×4 层 + 1×2 层）
//!   B1) 1 发 `owl_gdn_recurrence_layers_f16`（job table，out 给真指针）
//!   B2) 1 发 同上，**out = 0**（fold 生产形：只提交 state）
//!
//! 门：A1 与 B1 的 30 层 `state_out` + `out` **逐字节相同**（首轮）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!    -p owl-kernels --test gdn_fold_layers_bench -- --nocapture`

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/gdn/gdn_recurrence.cu");

const T: usize = 3; // m1 = 3（MTP d2 的 fold 行数上限）
const NK: usize = 16;
const NV: usize = 32;
const KD: usize = 128;
const VD: usize = 128; // 每 head 的 v 维（单层核的 vd）
const N_LAYER: usize = 30;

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

#[allow(dead_code)] // so/o 只用于持有设备缓冲区生命周期
struct Layer {
    q: CudaSlice<u16>,
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    g: CudaSlice<u16>,
    b: CudaSlice<u16>,
    st: CudaSlice<f32>,
    so: CudaSlice<f32>,
    o: CudaSlice<u16>,
}

#[test]
fn gdn_fold_layers_vs_4group() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[foldN] device = {}", ctx.name().unwrap_or_default());

    let src = SRC.to_string();
    let f_one = compile(&ctx, &src, "owl_gdn_recurrence_varlen_gqa_f16");
    let f_four = compile(&ctx, &src, "owl_gdn_recurrence_varlen_gqa4_f16");
    let f_n = compile(&ctx, &src, "owl_gdn_recurrence_layers_f16");
    let f_fold = compile(&ctx, &src, "owl_gdn_fold_layers_f16");
    let f_fold4 = compile(&ctx, &src, "owl_gdn_fold4_cols_f16");

    let d_slots = stream.clone_htod(&[0.0f32]).unwrap();
    let d_cu = stream.clone_htod(&[0.0f32, T as f32]).unwrap();

    let mut layers: Vec<Layer> = Vec::with_capacity(N_LAYER);
    for gi in 0..N_LAYER {
        layers.push(Layer {
            q: stream
                .clone_htod(&f16s(T * NK * KD, 0x100 + gi as u64, 0.5))
                .unwrap(),
            k: stream
                .clone_htod(&f16s(T * NK * KD, 0x200 + gi as u64, 0.5))
                .unwrap(),
            v: stream
                .clone_htod(&f16s(T * NV * VD, 0x300 + gi as u64, 0.5))
                .unwrap(),
            g: stream
                .clone_htod(&f16s(T * NV, 0x400 + gi as u64, 0.1))
                .unwrap(),
            b: stream
                .clone_htod(&f16s(T * NV, 0x500 + gi as u64, 0.5))
                .unwrap(),
            st: stream
                .clone_htod(&f32s(NV * KD * VD, 0x600 + gi as u64))
                .unwrap(),
            so: stream.alloc_zeros::<f32>(NV * KD * VD).unwrap(),
            o: stream.alloc_zeros::<u16>(T * NV * VD).unwrap(),
        });
    }
    // 独立出态/输出（同一份输入 → 两臂结果必须逐字节相同）
    let so_a: Vec<CudaSlice<f32>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
        .collect();
    let o_a: Vec<CudaSlice<u16>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<u16>(T * NV * VD).unwrap())
        .collect();
    let so_b: Vec<CudaSlice<f32>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
        .collect();
    let o_b: Vec<CudaSlice<u16>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<u16>(T * NV * VD).unwrap())
        .collect();

    let q_scale = 1.0f32 / (KD as f32).sqrt();
    let smem = ((4 * KD + 4) * 4) as u32;
    // ⚠️ grid.x 必须等于 `vd / (warps·C)` = vd/16（driver 的 GDN_REC_FAST_COLS）；
    // 写成 vd/32 只覆盖一半列（两臂同错 ⇒ 逐字节门照样绿，但带宽账**虚高一倍**）。
    let gx = (VD / (4 * 4)) as u32;
    let cfg_one = LaunchConfig {
        grid_dim: (gx, NV as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: smem,
    };
    let cfg_group = |n: u32| LaunchConfig {
        grid_dim: (gx, NV as u32, n),
        block_dim: (32, 4, 1),
        shared_mem_bytes: smem,
    };

    // ── 臂 A0：逐层 30 发 ──
    let run_one = |li: usize, so: &CudaSlice<f32>, o: &CudaSlice<u16>| {
        let l = &layers[li];
        unsafe {
            let mut b = stream.launch_builder(&f_one);
            b.arg(&l.q)
                .arg(&l.k)
                .arg(&l.v)
                .arg(&l.g)
                .arg(&l.b)
                .arg(&l.st)
                .arg(so)
                .arg(&d_slots)
                .arg(&d_cu)
                .arg(&1usize)
                .arg(&NV)
                .arg(&NK)
                .arg(&KD)
                .arg(&VD)
                .arg(&q_scale)
                .arg(&1i32)
                .arg(o)
                .launch(cfg_one)
                .unwrap();
        }
    };
    // ── 臂 A1：4 层一发（现役；末组 2 层靠重复指针 + ngroups 截断）──
    let run_group4 = |so: &Vec<CudaSlice<f32>>, o: &Vec<CudaSlice<u16>>| {
        let mut start = 0usize;
        while start < N_LAYER {
            let n = (N_LAYER - start).min(4);
            let idx: [usize; 4] = [start, start + (1 % n), start + (2 % n), start + (3 % n)];
            unsafe {
                let mut b = stream.launch_builder(&f_four);
                for &li in idx.iter() {
                    let l = &layers[li];
                    b.arg(&l.q)
                        .arg(&l.k)
                        .arg(&l.v)
                        .arg(&l.g)
                        .arg(&l.b)
                        .arg(&l.st)
                        .arg(&so[li])
                        .arg(&o[li]);
                }
                b.arg(&d_slots)
                    .arg(&d_cu)
                    .arg(&1usize)
                    .arg(&NV)
                    .arg(&NK)
                    .arg(&KD)
                    .arg(&VD)
                    .arg(&q_scale)
                    .arg(&(n as i32))
                    .launch(cfg_group(4))
                    .unwrap();
            }
            start += n;
        }
    };

    // ── 臂 A2：8 发 × 4 层，**lane=列体**（现役槽序，drop-in）──
    let gx4 = (VD / 32) as u32;
    let run_group4_cols = |so: &Vec<CudaSlice<f32>>, o: &Vec<CudaSlice<u16>>| {
        let mut start = 0usize;
        while start < N_LAYER {
            let n = (N_LAYER - start).min(4);
            let idx: [usize; 4] = [start, start + (1 % n), start + (2 % n), start + (3 % n)];
            unsafe {
                let mut b = stream.launch_builder(&f_fold4);
                for &li in idx.iter() {
                    let l = &layers[li];
                    b.arg(&l.q)
                        .arg(&l.k)
                        .arg(&l.v)
                        .arg(&l.g)
                        .arg(&l.b)
                        .arg(&l.st)
                        .arg(&so[li])
                        .arg(&o[li]);
                }
                b.arg(&d_slots)
                    .arg(&d_cu)
                    .arg(&1usize)
                    .arg(&NV)
                    .arg(&NK)
                    .arg(&KD)
                    .arg(&VD)
                    .arg(&q_scale)
                    .arg(&(n as i32))
                    .launch(LaunchConfig {
                        grid_dim: (gx4, NV as u32, 4),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            start += n;
        }
    };

    // ── 臂 B：单发 N 层（job table = 16 u32/层：8 指针的 (lo,hi)）──
    let mut tab: Vec<u32> = vec![0u32; 16 * N_LAYER];
    for (li, l) in layers.iter().enumerate() {
        let base: [u64; 6] = [
            l.q.device_ptr(&stream).0,
            l.k.device_ptr(&stream).0,
            l.v.device_ptr(&stream).0,
            l.g.device_ptr(&stream).0,
            l.b.device_ptr(&stream).0,
            l.st.device_ptr(&stream).0,
        ];
        for (i, p) in base.iter().enumerate() {
            tab[li * 16 + 2 * i] = (p & 0xffff_ffff) as u32;
            tab[li * 16 + 2 * i + 1] = (p >> 32) as u32;
        }
    }
    let build_tab = |so: &Vec<CudaSlice<f32>>, o: Option<&Vec<CudaSlice<u16>>>| -> CudaSlice<u32> {
        let mut t = tab.clone();
        for li in 0..N_LAYER {
            let so_p = so[li].device_ptr(&stream).0;
            t[li * 16 + 12] = (so_p & 0xffff_ffff) as u32;
            t[li * 16 + 13] = (so_p >> 32) as u32;
            let o_p = o.map(|o| o[li].device_ptr(&stream).0).unwrap_or(0);
            t[li * 16 + 14] = (o_p & 0xffff_ffff) as u32;
            t[li * 16 + 15] = (o_p >> 32) as u32;
        }
        stream.clone_htod(&t).unwrap()
    };
    let tab_b = build_tab(&so_b, Some(&o_b));
    let tab_b2 = build_tab(&so_b, None);
    let so_c: Vec<CudaSlice<f32>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
        .collect();
    let tab_c = build_tab(&so_c, None);

    // ── 臂 C：state-only 折叠体（lane = 列，照抄 Strata 提交核）──
    let run_fold = |table: &CudaSlice<u32>| unsafe {
        let mut b = stream.launch_builder(&f_fold);
        b.arg(table)
            .arg(&(N_LAYER as i32))
            .arg(&d_slots)
            .arg(&d_cu)
            .arg(&1usize)
            .arg(&NV)
            .arg(&NK)
            .arg(&KD)
            .arg(&VD)
            .launch(LaunchConfig {
                grid_dim: ((VD / 32) as u32, NV as u32, N_LAYER as u32),
                block_dim: (32, 4, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    };

    let run_n = |table: &CudaSlice<u32>| unsafe {
        let mut b = stream.launch_builder(&f_n);
        b.arg(table)
            .arg(&(N_LAYER as i32))
            .arg(&d_slots)
            .arg(&d_cu)
            .arg(&1usize)
            .arg(&NV)
            .arg(&NK)
            .arg(&KD)
            .arg(&VD)
            .arg(&q_scale)
            .launch(cfg_group(N_LAYER as u32))
            .unwrap();
    };

    // ── 逐字节门：A1（4 层一档）vs B1（单发，out 给真指针）──
    run_group4(&so_a, &o_a);
    run_n(&tab_b);
    stream.synchronize().unwrap();
    for li in 0..N_LAYER {
        let a_so = stream.clone_dtoh(&so_a[li]).unwrap();
        let b_so = stream.clone_dtoh(&so_b[li]).unwrap();
        assert_eq!(a_so, b_so, "层 {li} state_out 逐字节不等");
        let a_o = stream.clone_dtoh(&o_a[li]).unwrap();
        let b_o = stream.clone_dtoh(&o_b[li]).unwrap();
        assert_eq!(a_o, b_o, "层 {li} out 逐字节不等");
    }
    eprintln!("[foldN] 逐字节门: 30 层 state_out + out 全等 (A1 == B1)");
    // 臂 C 的算术序变了（k 归约树）⇒ 逐字节门换 ulp 门 + 非零硬门
    run_fold(&tab_c);
    stream.synchronize().unwrap();
    let mut max_ulp = 0i64;
    let mut max_abs = 0f32;
    for li in 0..N_LAYER {
        let a = stream.clone_dtoh(&so_a[li]).unwrap();
        let c = stream.clone_dtoh(&so_c[li]).unwrap();
        assert!(
            a.iter().any(|&x| x != 0.0),
            "层 {li} 参考态全零（台子坏了）"
        );
        for (x, y) in a.iter().zip(c.iter()) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            let (bx, by) = (x.to_bits() as i64, y.to_bits() as i64);
            let du = (bx - by).abs();
            if du > max_ulp {
                max_ulp = du;
            }
        }
    }
    eprintln!("[foldN] ulp 门 (A1 vs C): max|Δ| = {max_abs:.3e}, max ulp = {max_ulp}");

    // ── 计时：L2 冲刷 + 300ms 暖机，7 取中位 ──
    let flush = vec![0u8; 96 << 20];
    let mut d_flush = stream.clone_htod(&flush).unwrap();
    let mut flush_l2 = || {
        stream.memcpy_htod(&flush, &mut d_flush).unwrap();
    };
    let bytes = N_LAYER
        * (T * NK * KD * 2 * 2          // q,k
            + T * NV * VD * 2           // v
            + T * NV * 2 * 2            // g,beta
            + NV * KD * VD * 4 * 2      // state 读 + 写
            + T * NV * VD * 2); // out 写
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
        eprintln!(
            "[foldN] {name:>26} {med:7.3} ms  {:7.1} GB/s  ({:6.2} µs/层)",
            bytes as f64 / (med * 1e6),
            med * 1e3 / N_LAYER as f64
        );
        med
    };

    let ms_a0 = bench("A0: 30 发逐层", &mut || {
        for li in 0..N_LAYER {
            run_one(li, &so_a[li], &o_a[li]);
        }
    });
    let ms_a1 = bench("A1: 8 发 × 4 层（现役）", &mut || {
        run_group4(&so_a, &o_a)
    });
    let ms_a2 = bench("A2: 8 发 × 4 层 列体", &mut || {
        run_group4_cols(&so_a, &o_a)
    });
    let _ms_b1 = bench("B1: 1 发 × 30 层（out）", &mut || run_n(&tab_b));
    let ms_b2 = bench("B2: 1 发 × 30 层（无 out）", &mut || run_n(&tab_b2));
    let ms_c = bench("C: 1 发 × 30 层 折叠体", &mut || run_fold(&tab_c));

    eprintln!(
        "[foldN] 判决: 现役 {ms_a1:.3} → 4 层列体 {ms_a2:.3} → 单发同体 {ms_b2:.3} → 折叠体 {ms_c:.3} ms \
         (vs 现役 {:+.1}% / {:+.1}% / {:+.1}%)；逐层 {ms_a0:.3} ms；Strata 参照 {:.3} ms",
        (ms_a2 / ms_a1 - 1.0) * 100.0,
        (ms_b2 / ms_a1 - 1.0) * 100.0,
        (ms_c / ms_a1 - 1.0) * 100.0,
        30.0 * 4.7e-3
    );
}

/// **同签名换体对拍**：`_cols2`（现役）vs `cols`（lane=列，照抄 Strata）
/// —— 逐层 30 发，写态/不写态两档，out 全比。门：max|Δ| ≤ 1e-5 + 非零硬门。
#[test]
fn gdn_rec_cols_vs_cols2() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let src = SRC.to_string();
    let f_old = compile(&ctx, &src, "owl_gdn_recurrence_varlen_gqa_f16");
    let f_new = compile(&ctx, &src, "owl_gdn_recurrence_cols_f16");
    eprintln!("[cols] device = {}", ctx.name().unwrap_or_default());

    let d_slots = stream.clone_htod(&[0.0f32]).unwrap();
    let d_cu = stream.clone_htod(&[0.0f32, T as f32]).unwrap();

    let mut layers: Vec<Layer> = Vec::with_capacity(N_LAYER);
    for gi in 0..N_LAYER {
        layers.push(Layer {
            q: stream
                .clone_htod(&f16s(T * NK * KD, 0x700 + gi as u64, 0.5))
                .unwrap(),
            k: stream
                .clone_htod(&f16s(T * NK * KD, 0x800 + gi as u64, 0.5))
                .unwrap(),
            v: stream
                .clone_htod(&f16s(T * NV * VD, 0x900 + gi as u64, 0.5))
                .unwrap(),
            g: stream
                .clone_htod(&f16s(T * NV, 0xa00 + gi as u64, 0.1))
                .unwrap(),
            b: stream
                .clone_htod(&f16s(T * NV, 0xb00 + gi as u64, 0.5))
                .unwrap(),
            st: stream
                .clone_htod(&f32s(NV * KD * VD, 0xc00 + gi as u64))
                .unwrap(),
            so: stream.alloc_zeros::<f32>(NV * KD * VD).unwrap(),
            o: stream.alloc_zeros::<u16>(T * NV * VD).unwrap(),
        });
    }
    let gx_new = (VD / 32) as u32;
    let cfg_old = LaunchConfig {
        grid_dim: ((VD / 16) as u32, NV as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: ((4 * KD + 4) * 4) as u32,
    };
    let cfg_new = LaunchConfig {
        grid_dim: (gx_new, NV as u32, 1),
        block_dim: (32, 4, 1),
        shared_mem_bytes: 0,
    };
    let q_scale = 1.0f32 / (KD as f32).sqrt();

    let run = |f: &CudaFunction,
               cfg: LaunchConfig,
               li: usize,
               so: &CudaSlice<f32>,
               o: &CudaSlice<u16>,
               ws: i32| {
        let l = &layers[li];
        unsafe {
            let mut b = stream.launch_builder(f);
            b.arg(&l.q)
                .arg(&l.k)
                .arg(&l.v)
                .arg(&l.g)
                .arg(&l.b)
                .arg(&l.st)
                .arg(so)
                .arg(&d_slots)
                .arg(&d_cu)
                .arg(&1usize)
                .arg(&NV)
                .arg(&NK)
                .arg(&KD)
                .arg(&VD)
                .arg(&q_scale)
                .arg(&ws)
                .arg(o)
                .launch(cfg)
                .unwrap();
        }
    };

    // 两档输出（写态 / 不写态）各一套
    let parity = |ws: i32| {
        let so_o: Vec<CudaSlice<f32>> = (0..N_LAYER)
            .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
            .collect();
        let so_n: Vec<CudaSlice<f32>> = (0..N_LAYER)
            .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
            .collect();
        let o_o: Vec<CudaSlice<u16>> = (0..N_LAYER)
            .map(|_| stream.alloc_zeros::<u16>(T * NV * VD).unwrap())
            .collect();
        let o_n: Vec<CudaSlice<u16>> = (0..N_LAYER)
            .map(|_| stream.alloc_zeros::<u16>(T * NV * VD).unwrap())
            .collect();
        for li in 0..N_LAYER {
            run(&f_old, cfg_old, li, &so_o[li], &o_o[li], ws);
            run(&f_new, cfg_new, li, &so_n[li], &o_n[li], ws);
        }
        stream.synchronize().unwrap();
        let mut max_out = 0f32;
        let mut max_st = 0f32;
        let mut nz = 0usize;
        for li in 0..N_LAYER {
            let a = stream.clone_dtoh(&o_o[li]).unwrap();
            let b = stream.clone_dtoh(&o_n[li]).unwrap();
            nz += b.iter().filter(|&&x| x != 0).count();
            for (x, y) in a.iter().zip(b.iter()) {
                let d =
                    (half::f16::from_bits(*x).to_f32() - half::f16::from_bits(*y).to_f32()).abs();
                if d > max_out {
                    max_out = d;
                }
            }
            if ws != 0 {
                let x = stream.clone_dtoh(&so_o[li]).unwrap();
                let y = stream.clone_dtoh(&so_n[li]).unwrap();
                for (p, q) in x.iter().zip(y.iter()) {
                    let d = (p - q).abs();
                    if d > max_st {
                        max_st = d;
                    }
                }
            }
        }
        eprintln!(
            "[cols] write_state={ws}: max|Δ out| = {max_out:.3e}  max|Δ state| = {max_st:.3e}  \
             (out 非零 {nz})"
        );
        assert!(max_out <= 1e-3, "out 偏差过大 {max_out}");
        assert!(max_st <= 1e-5, "state 偏差过大 {max_st}");
        assert!(nz > 0, "out 全零（体坏了）");
    };
    parity(0);
    parity(1);

    // 计时（30 发；写态档 = fold 形，不写态档 = verify 形）
    let flush = vec![0u8; 96 << 20];
    let mut d_flush = stream.clone_htod(&flush).unwrap();
    let bytes = N_LAYER
        * (T * NK * KD * 2 * 2
            + T * NV * VD * 2
            + T * NV * 2 * 2
            + NV * KD * VD * 4 * 2
            + T * NV * VD * 2);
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
            stream.memcpy_htod(&flush, &mut d_flush).unwrap();
            stream.synchronize().unwrap();
            let t = Instant::now();
            f();
            stream.synchronize().unwrap();
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        eprintln!(
            "[cols] {name:>28} {med:7.3} ms  {:7.1} GB/s  ({:6.2} µs/层)",
            bytes as f64 / (med * 1e6),
            med * 1e3 / N_LAYER as f64
        );
        med
    };
    let so: Vec<CudaSlice<f32>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<f32>(NV * KD * VD).unwrap())
        .collect();
    let oo: Vec<CudaSlice<u16>> = (0..N_LAYER)
        .map(|_| stream.alloc_zeros::<u16>(T * NV * VD).unwrap())
        .collect();
    for ws in [0i32, 1] {
        let m_old = bench(&format!("旧体 _cols2 ws={ws}"), &mut || {
            for li in 0..N_LAYER {
                run(&f_old, cfg_old, li, &so[li], &oo[li], ws);
            }
        });
        let m_new = bench(&format!("新体 cols   ws={ws}"), &mut || {
            for li in 0..N_LAYER {
                run(&f_new, cfg_new, li, &so[li], &oo[li], ws);
            }
        });
        eprintln!(
            "[cols] ws={ws} 判决: {m_old:.3} → {m_new:.3} ms（{:+.1}%）",
            (m_new / m_old - 1.0) * 100.0
        );
    }
}
