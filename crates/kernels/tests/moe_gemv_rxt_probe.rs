//! **tqLLM R×T / 行块实验台**（2026-12-11）：`owl_moe_expert_gemv_w4a16_gsrc_f16`
//! 的「每 CTA 行数 R」与「每 warp 串行行数 rpw」扫描。
//!
//! # 为什么
//!
//! 复盘 `repos/tqllm` 的 `qwen4exp_gemv.cuh::fn_gemv_bf16_tiles_k<R,T>`：
//! 一个 block 做 **R 行 × T token**，x 只读一次服务 R 行，并把多条权重 load
//! 放进飞行（`#pragma unroll 4`）、同权重 block 聚簇吃 L2（`TF` 档）。
//! owl 的专家 GEMV 已经是「block = 若干 warp 行组 × rpw 行」，R 由
//! `(4/qsplit)·blockDim.y·rpw` 决定 —— 本台子把 R 从 4 扫到 256，量
//! µs/发 与**有效权重带宽**（权重字节 ÷ 时间），并给 down（窄 cols=512）一档。
//!
//! # 契约
//!
//! 变体只改 **(blockDim.y, rpw, grid.x)** 三件调度参数 ⇒ 每行算术完全不变
//! ⇒ 判据 = 所有变体的 `ye` 与基线**逐字节相同**（本台子直接落盘/比对）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=2 cargo test --release \
//!   -p owl-kernels --test moe_gemv_rxt_probe -- --nocapture
//! ```

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};

const SRC: &str = include_str!("../cu/elems/moe_expert_gemv_w4a16.cu");

// 生产几何（Qwen4-35B-A3B：hidden 2048 / moe_intermediate 512 / E 256 / top8）
const COLS: usize = 2048; // gate|up 的 in 维
const ROWS: usize = 1024; // gate|up 的 out 维（2×512）
const ROWS_DOWN: usize = 2048; // down 的 out 维（hidden）
const COLS_DOWN: usize = 512; // down 的 in 维（moe_intermediate）
const E: usize = 64; // 权重足迹 64 MB ≫ L2（6 MB），台子无需 256 份
const T: usize = 5; // verify 档 token 数

fn compile(ctx: &Arc<CudaContext>) -> CudaFunction {
    compile_pf(ctx, 2)
}

/// `pf` = 在飞权重块数（OWL_W4G_PF；2 现役 / 3 两块在飞）
fn compile_pf(ctx: &Arc<CudaContext>, pf: usize) -> CudaFunction {
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        SRC,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            use_fast_math: Some(true),
            options: vec![format!("-DOWL_W4G_PF={pf}")],
            ..Default::default()
        },
    )
    .expect("nvrtc");
    ctx.load_module(ptx)
        .expect("mod")
        .load_function("owl_moe_expert_gemv_w4a16_gsrc_f16")
        .expect("fn")
}

fn up8(stream: &Arc<CudaStream>, d: &[u8]) -> CudaSlice<u8> {
    let mut s = unsafe { stream.alloc::<u8>(d.len().max(1)) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}
fn up16(stream: &Arc<CudaStream>, d: &[u16]) -> CudaSlice<u16> {
    let mut s = unsafe { stream.alloc::<u16>(d.len().max(1)) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}
fn up32(stream: &Arc<CudaStream>, d: &[f32]) -> CudaSlice<f32> {
    let mut s = unsafe { stream.alloc::<f32>(d.len().max(1)) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}
fn upu32(stream: &Arc<CudaStream>, d: &[u32]) -> CudaSlice<u32> {
    let mut s = unsafe { stream.alloc::<u32>(d.len().max(1)) }.unwrap();
    stream.memcpy_htod(d, &mut s).unwrap();
    s
}

struct Case {
    label: &'static str,
    n: usize,
    rows: usize,
    cols: usize,
    groups: usize,
    // 权重足迹 = n_unique_experts × rows × cols/2
    uniq_e: usize,
    xe: CudaSlice<u16>,
    off: CudaSlice<f32>,
    src_row: CudaSlice<f32>,
    w: CudaSlice<u8>,
    s: CudaSlice<u16>,
    zp: CudaSlice<u32>,
    ye: CudaSlice<u16>,
}

fn xorshift(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

impl Case {
    fn new(
        stream: &Arc<CudaStream>,
        label: &'static str,
        n: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        let groups = cols / 32;
        // 权重 = 确定性伪随机 nibble（解包路径与真权重同；值不影响时延）
        let wbytes = E * rows * cols / 2;
        let mut seed = 0x1234_5678u64;
        let mut w = vec![0u8; wbytes];
        for b in w.iter_mut() {
            *b = (xorshift(&mut seed) & 0xFF) as u8;
        }
        // s = [E*rows, groups] bf16（每行一组一个 scale）；zp = [E*ceil(rows/8), groups] u32
        let scales = vec![0x3c00u16; E * rows * groups]; // bf16 1.0
        let zpw = vec![0x8888_8888u32; E * rows.div_ceil(8) * groups];
        // 40 个 dispatch 行（token·expert），前 40 个专家各一行
        let mut off = vec![0f32; E + 1];
        for (e, v) in off.iter_mut().enumerate() {
            *v = (e.min(n)) as f32;
        }
        let src_row: Vec<f32> = (0..n).map(|i| (i % T) as f32).collect();
        let xe = vec![0x3c00u16; T * cols];
        Self {
            label,
            n,
            rows,
            cols,
            groups,
            uniq_e: n.min(E),
            xe: up16(stream, &xe),
            off: up32(stream, &off),
            src_row: up32(stream, &src_row),
            w: up8(stream, &w),
            s: up16(stream, &scales),
            zp: upu32(stream, &zpw),
            ye: unsafe { stream.alloc::<u16>(n * rows) }.unwrap(),
        }
    }

    /// (blockDim.y, rpw) → 每 CTA 行数 R = 4/qsplit · Y · rpw（qsplit=1 恒真）
    fn fire(&self, stream: &Arc<CudaStream>, f: &CudaFunction, y: usize, rpw: usize) {
        let r = 4 * y * rpw;
        let cfg = LaunchConfig {
            grid_dim: ((self.rows.div_ceil(r)) as u32, self.n as u32, 1),
            block_dim: (128, y as u32, 1),
            shared_mem_bytes: ((self.cols + 2 * (self.cols / 32) + 2) * 2) as u32,
        };
        let (n, rows, cols, groups, e) = (
            self.n as i32,
            self.rows as i32,
            self.cols as i32,
            self.groups as i32,
            E as i32,
        );
        let qsplit = 1i32;
        let rpw_i = rpw as i32;
        let (xep, offp, srcp) = (
            self.xe.device_ptr(stream).0,
            self.off.device_ptr(stream).0,
            self.src_row.device_ptr(stream).0,
        );
        let (wp, sp, zpp, yep) = (
            self.w.device_ptr(stream).0,
            self.s.device_ptr(stream).0,
            self.zp.device_ptr(stream).0,
            self.ye.device_ptr(stream).0,
        );
        unsafe {
            stream
                .launch_builder(f)
                .arg(&xep)
                .arg(&offp)
                .arg(&srcp)
                .arg(&wp)
                .arg(&sp)
                .arg(&zpp)
                .arg(&n)
                .arg(&rows)
                .arg(&cols)
                .arg(&groups)
                .arg(&e)
                .arg(&qsplit)
                .arg(&rpw_i)
                .arg(&yep)
                .launch(cfg)
                .expect("launch");
        }
    }

    fn read(&self, stream: &Arc<CudaStream>) -> Vec<u8> {
        let mut o = vec![0u16; self.n * self.rows];
        stream.memcpy_dtoh(&self.ye, &mut o).unwrap();
        o.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

fn time_us(
    stream: &Arc<CudaStream>,
    c: &Case,
    f: &CudaFunction,
    y: usize,
    rpw: usize,
    m: usize,
) -> f64 {
    for _ in 0..4 {
        c.fire(stream, f, y, rpw);
    }
    stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        for _ in 0..m {
            c.fire(stream, f, y, rpw);
        }
        stream.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / m as f64);
    }
    best
}

#[test]
fn moe_gemv_r_sweep() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx);
    eprintln!("[rxt] device = {}", ctx.name().unwrap_or_default());

    // (Y, rpw) 组合：R = 4·Y·rpw
    let variants = [
        (4usize, 2usize), // 生产现状 R=32
        (4, 4),           // R=64
        (4, 8),           // R=128
        (4, 12),          // R=192
        (4, 16),          // R=256
        (2, 8),           // R=64
        (2, 16),          // R=128
    ];

    for (label, n, rows, cols) in [
        ("gate|up", 40usize, ROWS, COLS),
        ("gate|up", 8, ROWS, COLS),
        ("down", 40, ROWS_DOWN, COLS_DOWN),
        ("down", 8, ROWS_DOWN, COLS_DOWN),
    ] {
        let case = Case::new(&stream, label, n, rows, cols);
        // 基线 = 生产现状 R=32
        case.fire(&stream, &f, 4, 2);
        stream.synchronize().unwrap();
        let refb = case.read(&stream);
        let wbytes = (case.uniq_e * rows * cols / 2) as f64;
        println!(
            "\n═══ {label}  rows={rows} cols={cols} groups={} n={} 权重 {:.1} MB/发",
            case.groups,
            n,
            wbytes / 1e6
        );
        println!(
            "{:<12} {:>10} {:>10} {:>10} {:>12} {:>8}",
            "Y×rpw (R)", "grid", "µs/发", "GB/s", "CTA/波", "逐位"
        );
        for (y, rpw) in variants {
            let r = 4 * y * rpw;
            let gx = rows.div_ceil(r);
            let g = (gx * n) as f64;
            let us = time_us(&stream, &case, &f, y, rpw, 32);
            // 基线单发已跑过一次；这里逐位比对
            case.fire(&stream, &f, y, rpw);
            stream.synchronize().unwrap();
            let got = case.read(&stream);
            println!(
                "{:<12} {:>10} {:>10} {:>10.2} {:>10.1} {:>12.1} {:>8}",
                format!("{}×{} ({})", y, rpw, r),
                gx,
                gx * n,
                us,
                wbytes / (us * 1e3),
                g / 84.0,
                if got == refb {
                    "✓ 全等"
                } else {
                    "✗ 不同"
                }
            );
        }
    }
}

/// **在飞深度对照**（生产几何 + 生产 rpw）：pf=2（现役） vs pf=3（两块在飞）。
#[test]
fn moe_gemv_pf_compare() {
    let Some(ord) = owl_shared::env_reader::parse::<usize>("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    println!("[pf] device = {}", ctx.name().unwrap_or_default());
    let f2 = compile_pf(&ctx, 2);
    let f3 = compile_pf(&ctx, 3);
    for (label, n, rows, cols) in [
        ("gate|up", 40usize, ROWS, COLS),
        ("gate|up", 8, ROWS, COLS),
        ("down", 40, ROWS_DOWN, COLS_DOWN),
        ("down", 8, ROWS_DOWN, COLS_DOWN),
    ] {
        let case = Case::new(&stream, label, n, rows, cols);
        let wbytes = (case.uniq_e * rows * cols / 2) as f64;
        // 生产 rpw 规则（n>=8、rows/R>=8）：wide→4、narrow→8
        let (y, rpw) = if cols <= 512 {
            (4usize, 8usize)
        } else {
            (4, 4)
        };
        let mut row = format!("  {label:<8} n={n:<3} R={:<3}", 4 * y * rpw);
        let mut ok = true;
        for (tag, f) in [("pf2", &f2), ("pf3", &f3)] {
            case.fire(&stream, f, y, rpw);
            stream.synchronize().unwrap();
            let got = case.read(&stream);
            if tag == "pf2" {
                case.fire(&stream, f, y, rpw);
                stream.synchronize().unwrap();
            }
            let _ = got;
            let us = time_us(&stream, &case, f, y, rpw, 32);
            row.push_str(&format!(
                "  {tag} {us:>7.2} µs / {:>5.0} GB/s",
                wbytes / (us * 1e3)
            ));
        }
        // 逐位：pf2 与 pf3 各跑一次，比较 ye
        case.fire(&stream, &f2, y, rpw);
        stream.synchronize().unwrap();
        let a = case.read(&stream);
        case.fire(&stream, &f3, y, rpw);
        stream.synchronize().unwrap();
        let b = case.read(&stream);
        if a != b {
            ok = false;
        }
        row.push_str(if ok {
            "  ✓ 逐字节同"
        } else {
            "  ✗ 不同"
        });
        println!("{row}");
    }
}
