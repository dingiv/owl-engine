//! **稠密多矩阵单发台子**（2026-12-13 用户裁决：先台子，≥520 GB/s 才接线）
//!
//! 问题：owl 的稠密投影走 **marlin 220 发/轮**（每层 5~6 发），
//! 实测聚合 ~363 GB/s（0.78 GB / 2.24 ms），而 Strata 把每层稠密打包成
//! 1~2 发、聚合 ~2.2 ms 里同字节。本台子只回答一件事：
//! **把一层（GDN 层）的 6 个稠密矩阵放进一次 launch，能不能比 6 发快。**
//!
//! 对照臂：
//!   A) 6 发 `owl_dense_gemm_w4a16_g32_f16`（owl 自己的 dense g32 单矩阵核）
//!   B) 1 发 `owl_dense_multimat_g32_f16`（同一 tile body，网格加一维矩阵表）
//!
//! 注意：生产 A 臂是 marlin（本台子不链接 FFI），所以台子判决用
//! **聚合 GB/s**：≥ 520 GB/s 才值得回去和 marlin 做端到端 A/B。
//!
//! 形状 = Qwen4 GDN 层（m=5，hidden 2048）：
//!   qkv  N=8192 K=2048 | z N=4096 K=2048 | out N=2048 K=4096
//!   sg   N=512  K=2048 | su N=512 K=2048 | sd  N=2048 K=512
//! 权重字节 = 18.4 MB（+ scale/zp ~1.5 MB）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test dense_multimat_bench -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const SRC: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");

/// 追加在源文件末尾：矩阵表版入口（同一 `gud_body`，grid.y = 矩阵下标）。
const FUSED: &str = r#"
extern "C" __global__ void __launch_bounds__(GUD_THREADS)
owl_dense_multimat_g32_f16(
    const __half* const* a_tab,
    const unsigned int* const* w_tab,
    const unsigned short* const* s_tab,
    const unsigned int* const* z_tab,
    const int* n_tab, const int* rows_tab, const int* cols_tab, const int* grp_tab,
    __half* const* y_tab, int nmats) {
    const int mi = (int)blockIdx.y;
    if (mi >= nmats) return;
    const int rows = rows_tab[mi];
    if ((int)blockIdx.x * GUD_BN >= rows) return;   // 本矩阵的尾 tile
    gud_body<1, 0>(a_tab[mi], (const unsigned char*)w_tab[mi], s_tab[mi], z_tab[mi],
                   n_tab[mi], rows, cols_tab[mi], grp_tab[mi], 0, n_tab[mi],
                   nullptr, nullptr, nullptr, nullptr, 0, 0, y_tab[mi],
                   0, cols_tab[mi], nullptr);   // k_begin/k_end/part（2026-12-13 签名）
}
"#;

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

/// (N, K)：N = 输出列数（权重行），K = 输入宽
const MATS: [(usize, usize); 6] = [
    (8192, 2048), // qkv
    (4096, 2048), // z
    (2048, 4096), // out
    (512, 2048),  // shared gate
    (512, 2048),  // shared up
    (2048, 512),  // shared down
];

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

fn u32s(len: usize, seed: u64) -> Vec<u32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        })
        .collect()
}

struct Mat {
    n: usize,
    k: usize,
    groups: usize,
    d_a: cudarc::driver::CudaSlice<u16>,
    d_w: cudarc::driver::CudaSlice<u32>,
    d_s: cudarc::driver::CudaSlice<u16>,
    d_z: cudarc::driver::CudaSlice<u32>,
    d_y: cudarc::driver::CudaSlice<u16>,
}

#[test]
fn dense_multimat_vs_six_launches() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[multimat] device = {}", ctx.name().unwrap_or_default());

    let src = format!("{SRC}\n{FUSED}");
    let f_one = compile(&ctx, &src, "owl_dense_gemm_w4a16_g32_f16");
    let f_many = compile(&ctx, &src, "owl_dense_multimat_g32_f16");

    let m = 5usize; // verify 行数
    let mut mats = Vec::new();
    for (i, &(n, k)) in MATS.iter().enumerate() {
        let groups = k / 32;
        assert_eq!(k % 256, 0, "K must be %256");
        assert_eq!(groups % 8, 0, "groups must be %8");
        // A：每个矩阵独立一个输入（生产里 qkv/z/sg/su 共享 x，out/down 各吃前一级输出；
        // 台子只比字节/发射，不共享 A 缓存，口径更保守）
        let a = f16s(m * k, 0x1000 + i as u64, 0.5);
        // 权重：nibble 行 [n, k/2] 字节（cudarc 按 u32 上传 ⇒ k/8 个 u32/行）
        let w = u32s(n * (k / 8), 0x2000 + i as u64);
        let s = f16s(n * groups, 0x3000 + i as u64, 0.02);
        let z = u32s(((n + 7) / 8) * groups, 0x4000 + i as u64);
        mats.push(Mat {
            n,
            k,
            groups,
            d_a: stream.memcpy_stod(&a).unwrap(),
            d_w: stream.memcpy_stod(&w).unwrap(),
            d_s: stream.memcpy_stod(&s).unwrap(),
            d_z: stream.memcpy_stod(&z).unwrap(),
            d_y: stream.alloc_zeros::<u16>(m * n).unwrap(),
        });
    }

    // 指针表（u64）
    let (mut a_ptrs, mut w_ptrs, mut s_ptrs, mut z_ptrs, mut y_ptrs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for mt in &mats {
        let (pa, _) = mt.d_a.device_ptr(&stream);
        let (pw, _) = mt.d_w.device_ptr(&stream);
        let (ps, _) = mt.d_s.device_ptr(&stream);
        let (pz, _) = mt.d_z.device_ptr(&stream);
        let (py, _) = mt.d_y.device_ptr(&stream);
        a_ptrs.push(pa);
        w_ptrs.push(pw);
        s_ptrs.push(ps);
        z_ptrs.push(pz);
        y_ptrs.push(py);
    }
    let d_a_tab = stream.memcpy_stod(&a_ptrs).unwrap();
    let d_w_tab = stream.memcpy_stod(&w_ptrs).unwrap();
    let d_s_tab = stream.memcpy_stod(&s_ptrs).unwrap();
    let d_z_tab = stream.memcpy_stod(&z_ptrs).unwrap();
    let d_y_tab = stream.memcpy_stod(&y_ptrs).unwrap();
    let n_tab: Vec<i32> = mats.iter().map(|_| m as i32).collect();
    let rows_tab: Vec<i32> = mats.iter().map(|x| x.n as i32).collect();
    let cols_tab: Vec<i32> = mats.iter().map(|x| x.k as i32).collect();
    let grp_tab: Vec<i32> = mats.iter().map(|x| x.groups as i32).collect();
    let (d_n, d_rows, d_cols, d_grp) = (
        stream.memcpy_stod(&n_tab).unwrap(),
        stream.memcpy_stod(&rows_tab).unwrap(),
        stream.memcpy_stod(&cols_tab).unwrap(),
        stream.memcpy_stod(&grp_tab).unwrap(),
    );

    let total_bytes: usize = mats
        .iter()
        .map(|x| x.n * (x.k / 2) + x.n * x.groups * 2 + ((x.n + 7) / 8) * x.groups * 4)
        .sum();
    eprintln!(
        "[multimat] 一层 GDN: 6 矩阵 / 权重+scale+zp = {:.2} MB",
        total_bytes as f64 / 1e6
    );

    // A 臂：6 发
    let run_six = |out: &mut [Vec<u16>]| {
        for (i, mt) in mats.iter().enumerate() {
            let cfg = LaunchConfig {
                grid_dim: ((mt.n / 32) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&f_one)
                    .arg(&mt.d_a)
                    .arg(&mt.d_w)
                    .arg(&mt.d_s)
                    .arg(&mt.d_z)
                    .arg(&(m as i32))
                    .arg(&(mt.n as i32))
                    .arg(&(mt.k as i32))
                    .arg(&(mt.groups as i32))
                    .arg(&mt.d_y)
                    .launch(cfg)
                    .unwrap();
            }
            out[i] = stream.memcpy_dtov(&mt.d_y).unwrap();
        }
    };
    // 逐矩阵基线（找慢形状；台子排障用）
    for (i, mt) in mats.iter().enumerate() {
        let cfg = LaunchConfig {
            grid_dim: ((mt.n / 32) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let run = || unsafe {
            stream
                .launch_builder(&f_one)
                .arg(&mt.d_a)
                .arg(&mt.d_w)
                .arg(&mt.d_s)
                .arg(&mt.d_z)
                .arg(&(m as i32))
                .arg(&(mt.n as i32))
                .arg(&(mt.k as i32))
                .arg(&(mt.groups as i32))
                .arg(&mt.d_y)
                .launch(cfg)
                .unwrap();
        };
        for _ in 0..50 {
            run();
        }
        stream.synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..20 {
            run();
        }
        stream.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / 20.0;
        let bytes = mt.n * (mt.k / 2) + mt.n * mt.groups * 2 + ((mt.n + 7) / 8) * mt.groups * 4;
        eprintln!(
            "[multimat]   矩阵{i} N={:5} K={:4}  {:6.1} us  {:6.1} GB/s",
            mt.n,
            mt.k,
            us,
            bytes as f64 / (us * 1e3)
        );
    }

    let max_tiles = mats.iter().map(|x| x.n.div_ceil(32)).max().unwrap();
    let run_many = |out: &mut [Vec<u16>]| {
        let cfg = LaunchConfig {
            grid_dim: (max_tiles as u32, mats.len() as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&f_many)
                .arg(&d_a_tab)
                .arg(&d_w_tab)
                .arg(&d_s_tab)
                .arg(&d_z_tab)
                .arg(&d_n)
                .arg(&d_rows)
                .arg(&d_cols)
                .arg(&d_grp)
                .arg(&d_y_tab)
                .arg(&(mats.len() as i32))
                .launch(cfg)
                .unwrap();
        }
        for (i, mt) in mats.iter().enumerate() {
            out[i] = stream.memcpy_dtov(&mt.d_y).unwrap();
        }
    };

    // 逐位门：两臂同一输入 ⇒ 输出必须逐字节相同
    let mut y6 = vec![Vec::new(); mats.len()];
    let mut y1 = vec![Vec::new(); mats.len()];
    run_six(&mut y6);
    run_many(&mut y1);
    stream.synchronize().unwrap();
    for i in 0..mats.len() {
        assert_eq!(
            y6[i], y1[i],
            "矩阵 {i} 逐字节不等（N={} K={}）",
            mats[i].n, mats[i].k
        );
        assert!(y6[i].iter().any(|v| *v != 0), "矩阵 {i} 全 0（漏写）");
    }

    // L2 冲刷（≥ L2 的 4 倍；3090 Ti L2=6MB）
    let flush = vec![0u8; 64 << 20];
    let mut d_flush = stream.memcpy_stod(&flush).unwrap();
    let mut flush_l2 = || {
        stream.memcpy_htod(&flush, &mut d_flush).unwrap();
    };

    let mut bench = |name: &str, f: &mut dyn FnMut()| -> f64 {
        // 充分暖机：GPU 空闲时会掉到 210MHz，短跑会把绝对带宽测成 1/8。
        // 先连跑 ~300ms 让 boost 拉满，再开始计时。
        let t0 = Instant::now();
        while t0.elapsed().as_millis() < 300 {
            for _ in 0..20 {
                f();
            }
            stream.synchronize().unwrap();
        }
        eprintln!(
            "[multimat] {name} 暖机后 clock = {}",
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=clocks.sm", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .unwrap_or_default()
                .replace('\n', " ")
        );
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
            "[multimat] {name:>24} {med:7.3} ms  {:7.1} GB/s",
            total_bytes as f64 / (med * 1e6)
        );
        med
    };

    let ms6 = bench("A: 6 发单矩阵", &mut || {
        let mut o = vec![Vec::new(); mats.len()];
        run_six(&mut o);
    });
    let ms1 = bench("B: 1 发矩阵表", &mut || {
        let mut o = vec![Vec::new(); mats.len()];
        run_many(&mut o);
    });

    let gbs6 = total_bytes as f64 / (ms6 * 1e6);
    let gbs1 = total_bytes as f64 / (ms1 * 1e6);
    eprintln!(
        "[multimat] 判决: 6 发 {gbs6:.1} GB/s → 1 发 {gbs1:.1} GB/s ({:+.1}%)；接线线 = ≥520 GB/s",
        (gbs1 / gbs6 - 1.0) * 100.0
    );
    // 接线线 = 520 GB/s；本核未过 ⇒ 只记判决，不让套件红（负结果也是结果）。
    assert!(
        gbs1 >= gbs6 * 1.1,
        "合并发射没有 ≥10% 的形状增益（{gbs6:.1} → {gbs1:.1} GB/s）"
    );
    if gbs1 < 520.0 {
        eprintln!(
            "[multimat] 判决: 未过 520 GB/s 接线线（{gbs1:.1}）⇒ **不接线**；\
             要走这条路需 marlin 级小 m 多矩阵核（cp.async 多级/split-K）"
        );
    }
}
