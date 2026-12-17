//! **A 现算 silu 门**（2026-12-15）：`owl_dense_gemm_w4a16_g32_add_shared_silu_f16`
//! 必须与旧链「`owl_silu_and_mul_merged_f16` → `owl_dense_gemm_w4a16_g32_add_shared_f16`」
//! **逐字节相同**（含 add_shared epilogue 的三次 f16 舍入）。
//!
//! 生产几何（Qwen4 shared expert）：down = [rows=2048, cols=512]（I=512）、
//! n = 3 行（verify T=3）、groups = 16、sg 走 `[T, E+1]` 末列（E=256）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test dense_g32_add_shared_silu_gate -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_GEMM: &str = include_str!("../cu/elems/moe_expert_w4a16_v2.cu");
const SRC_SILU: &str = include_str!("../cu/ln/silu_and_mul.cu");

const ROWS: usize = 2048; // down 的 out_dim（= hidden）
const COLS: usize = 512; // down 的 k（= inter）
const GROUPS: usize = COLS / 32;
const N: usize = 3; // verify 行数
const E: usize = 256;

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
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x % 2001) as f32 - 1000.0) / 900.0 + (i % 7) as f32 * 0.003;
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

fn f32s(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 1001) as f32 / 1000.0
        })
        .collect()
}

#[test]
fn add_shared_silu_matches_chain() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!("[asg-silu] device = {}", ctx.name().unwrap_or_default());

    let f_gemm = compile(&ctx, SRC_GEMM, "owl_dense_gemm_w4a16_g32_add_shared_f16");
    let f_silu = compile(&ctx, SRC_SILU, "owl_silu_and_mul_merged_f16");
    let f_fold = compile(
        &ctx,
        SRC_GEMM,
        "owl_dense_gemm_w4a16_g32_add_shared_silu_f16",
    );

    // A：gate_up 打包输出 [N, 2*COLS]（gate 半区在前）
    let both = f16s(N * 2 * COLS, 0x2222);
    // 权重 nibble bank：[ROWS, COLS/8] 字节 = COLS/2 B/行
    // nibble bank: 每行 cols/2 字节 ⇒ 总字节 = rows*cols/2（u32 数 = /4）
    let w = u32s(ROWS * (COLS / 2) / 4, 0x3333);
    let s = f16s(ROWS * GROUPS, 0x4444);
    let zp = u32s(ROWS.div_ceil(8) * GROUPS, 0x5555);
    let routed = f16s(N * ROWS, 0x6666);
    let sg_stride = E + 1;
    let sg_col = E;
    let sg = f32s(N * sg_stride, 0x7777);

    let alloc_h = |v: &Vec<u16>| unsafe { stream.alloc::<u16>(v.len()).unwrap() };
    let alloc_u = |v: &Vec<u32>| unsafe { stream.alloc::<u32>(v.len()).unwrap() };
    let alloc_f = |v: &Vec<f32>| unsafe { stream.alloc::<f32>(v.len()).unwrap() };

    let mut d_both = alloc_h(&both);
    let mut d_w = alloc_u(&w);
    let mut d_s = alloc_h(&s);
    let mut d_zp = alloc_u(&zp);
    let mut d_routed = alloc_h(&routed);
    let mut d_sg = alloc_f(&sg);
    let d_a = unsafe { stream.alloc::<u16>(N * COLS) }.unwrap(); // 旧链的 silu 输出
    let d_chain = unsafe { stream.alloc::<u16>(N * ROWS) }.unwrap();
    let d_fold = unsafe { stream.alloc::<u16>(N * ROWS) }.unwrap();
    stream.memcpy_htod(&both, &mut d_both).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    stream.memcpy_htod(&s, &mut d_s).unwrap();
    stream.memcpy_htod(&zp, &mut d_zp).unwrap();
    stream.memcpy_htod(&routed, &mut d_routed).unwrap();
    stream.memcpy_htod(&sg, &mut d_sg).unwrap();

    let (bp, wp, sp, zpp, rp) = (
        d_both.device_ptr(&stream).0,
        d_w.device_ptr(&stream).0,
        d_s.device_ptr(&stream).0,
        d_zp.device_ptr(&stream).0,
        d_routed.device_ptr(&stream).0,
    );
    let sgp = d_sg.device_ptr(&stream).0;
    let ap = d_a.device_ptr(&stream).0;
    let cp = d_chain.device_ptr(&stream).0;
    let fp = d_fold.device_ptr(&stream).0;

    let (n, rows, cols, groups) = (N as i32, ROWS as i32, COLS as i32, GROUPS as i32);
    let (sg_stride_i, sg_col_i) = (sg_stride as i32, sg_col as i32);
    let cfg_gemm = LaunchConfig {
        grid_dim: ((ROWS / 32) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let silu_n = (N * COLS) as u32;
    let cfg_silu = LaunchConfig {
        grid_dim: (silu_n.div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let (rows_s, inter_s) = (N as u64, COLS as u64);
    unsafe {
        // 旧链：silu_and_mul_merged([N,2C] → [N,C]) + add_shared
        stream
            .launch_builder(&f_silu)
            .arg(&bp)
            .arg(&rows_s)
            .arg(&inter_s)
            .arg(&ap)
            .launch(cfg_silu)
            .expect("silu");
        stream
            .launch_builder(&f_gemm)
            .arg(&ap)
            .arg(&wp)
            .arg(&sp)
            .arg(&zpp)
            .arg(&n)
            .arg(&rows)
            .arg(&cols)
            .arg(&groups)
            .arg(&rp)
            .arg(&sgp)
            .arg(&sg_stride_i)
            .arg(&sg_col_i)
            .arg(&cp)
            .launch(cfg_gemm)
            .expect("add_shared");
        // 新：A staging 现算 silu（同一次发射）
        stream
            .launch_builder(&f_fold)
            .arg(&bp)
            .arg(&wp)
            .arg(&sp)
            .arg(&zpp)
            .arg(&n)
            .arg(&rows)
            .arg(&cols)
            .arg(&groups)
            .arg(&rp)
            .arg(&sgp)
            .arg(&sg_stride_i)
            .arg(&sg_col_i)
            .arg(&fp)
            .launch(cfg_gemm)
            .expect("fold");
    }
    stream.synchronize().unwrap();

    // ① 先验 A：silu 核输出 vs host 同式（确认「现算公式」与核一致）
    let mut ah = vec![0u16; N * COLS];
    stream.memcpy_dtoh(&d_a, &mut ah).unwrap();
    let mut a_bad = 0usize;
    for r in 0..N {
        for c in 0..COLS {
            let gf = half::f16::from_bits(both[r * 2 * COLS + c]).to_f32();
            let uf = half::f16::from_bits(both[r * 2 * COLS + COLS + c]).to_f32();
            let want = half::f16::from_f32((gf / (1.0f32 + (-gf).exp())) * uf).to_bits();
            if ah[r * COLS + c] != want {
                a_bad += 1;
                if a_bad <= 5 {
                    eprintln!(
                        "[asg-silu] A 不符 r{r} c{c}: kernel={} host={}",
                        half::f16::from_bits(ah[r * COLS + c]).to_f32(),
                        half::f16::from_bits(want).to_f32()
                    );
                }
            }
        }
    }
    eprintln!(
        "[asg-silu] A 校验: silu 核 vs host 同式 差异 {a_bad}/{}",
        N * COLS
    );

    let mut ch = vec![0u16; N * ROWS];
    let mut fh = vec![0u16; N * ROWS];
    stream.memcpy_dtoh(&d_chain, &mut ch).unwrap();
    stream.memcpy_dtoh(&d_fold, &mut fh).unwrap();
    let nonzero = ch.iter().filter(|b| **b != 0).count();
    assert!(nonzero > N * ROWS / 4, "旧链输出几乎全零（{nonzero}）");
    let diff = ch.iter().zip(fh.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(diff, 0, "A 现算 silu 与旧链有 {diff} 个字节差异");
    eprintln!(
        "[asg-silu] {N}×{ROWS}×{COLS} ✓ 逐字节相同（非零 {nonzero}/{})",
        N * ROWS
    );
}
