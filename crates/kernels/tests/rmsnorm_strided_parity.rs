//! **strided 源 rmsnorm 与紧排 rmsnorm 的逐 bit 对拍**（2026-12-14 刀 narrow②）。
//!
//! 被测：`owl_rmsnorm_strided_f16`（`cu/ln/rmsnorm.cu`）
//! 参照：`owl_rmsnorm_f16`（同一文件；生产热核，绝不能改它的 ABI）
//!
//! 判据：**同一份数值**，紧排喂法（先 narrow 成紧凑行 + 旧核）与打包喂法
//! （带 `src_stride/src_off` 直读）必须**逐 bit 相同**。QSA 的 q / indexer-q
//! 靠这条把每层一发 `owl_narrow_strided_f16` 物化拷贝删掉；一旦不逐位，
//! 投机接受率与逐字节门都会漂。
//!
//! 覆盖：VEC 路（n=256 紧排/打包、off=0 与 off=n）、标量路（n=250 不整除 8）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=1 cargo test --release \
//!   -p owl-kernels --test rmsnorm_strided_parity -- --nocapture
//! ```

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

fn compile(ctx: &Arc<CudaContext>, entry: &str) -> CudaFunction {
    let src = include_str!("../cu/ln/rmsnorm.cu");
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
        .expect("module")
        .load_function(entry)
        .expect("fn")
}

/// 一行一次对拍：`n` 宽、`stride` 跨距、`off` 列偏移、`rows` 行数。
#[allow(clippy::too_many_arguments)]
fn parity_one(
    stream: &Arc<cudarc::driver::CudaStream>,
    f_tight: &CudaFunction,
    f_strided: &CudaFunction,
    rows: usize,
    n: usize,
    grp: usize,
    tok_stride: usize,
    head_stride: usize,
    off: usize,
) -> (usize, usize) {
    // 源缓冲要装得下最后一行：长度取「最大行基址 + n」。
    let t_last = (rows - 1) / grp;
    let h_last = (rows - 1) % grp;
    let total = t_last * tok_stride + h_last * head_stride + off + n;
    // 源：整块打包缓冲（每个元素都填非零伪随机，前/后段数值不同 ⇒ 读错段一定暴露）
    let src: Vec<u16> = (0..total)
        .map(|i| {
            let v = ((i * 37 % 101) as f32 / 101.0 - 0.5) * 2.0;
            half::f16::from_f32(v).to_bits()
        })
        .collect();
    // 紧排参照：按两级几何把每行 `[base, base+n)` 抄成紧凑块
    // （等价于生产里的 `narrow_strided` 物化拷贝）。
    let mut tight = vec![0u16; rows * n];
    for r in 0..rows {
        let base = (r / grp) * tok_stride + (r % grp) * head_stride + off;
        tight[r * n..(r + 1) * n].copy_from_slice(&src[base..base + n]);
    }
    let alpha: Vec<u16> = (0..n)
        .map(|i| half::f16::from_f32(0.5 + ((i * 7 % 23) as f32) * 0.1).to_bits())
        .collect();

    let mut dsrc = unsafe { stream.alloc::<u16>(total) }.unwrap();
    let mut dtight = unsafe { stream.alloc::<u16>(rows * n) }.unwrap();
    let mut dalpha = unsafe { stream.alloc::<u16>(n) }.unwrap();
    let dout_tight = unsafe { stream.alloc::<u16>(rows * n) }.unwrap();
    let dout_strided = unsafe { stream.alloc::<u16>(rows * n) }.unwrap();
    stream.memcpy_htod(&src, &mut dsrc).unwrap();
    stream.memcpy_htod(&tight, &mut dtight).unwrap();
    stream.memcpy_htod(&alpha, &mut dalpha).unwrap();

    let (sp, _) = dsrc.device_ptr(stream);
    let (tp, _) = dtight.device_ptr(stream);
    let (ap, _) = dalpha.device_ptr(stream);
    let (otp, _) = dout_tight.device_ptr(stream);
    let (osp, _) = dout_strided.device_ptr(stream);

    let (ni, toki, headi, offi, grpi, eps, w_off) = (
        n as i32,
        tok_stride as i32,
        head_stride as i32,
        off as i32,
        grp as i32,
        1e-6f32,
        1i32,
    );
    let block: u32 = 512;
    let smem: u32 = block.div_ceil(32) * 4;
    unsafe {
        stream
            .launch_builder(f_tight)
            .arg(&tp)
            .arg(&ap)
            .arg(&otp)
            .arg(&ni)
            .arg(&eps)
            .arg(&w_off)
            .launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("tight");
        stream
            .launch_builder(f_strided)
            .arg(&sp)
            .arg(&ap)
            .arg(&osp)
            .arg(&ni)
            .arg(&toki)
            .arg(&headi)
            .arg(&offi)
            .arg(&grpi)
            .arg(&eps)
            .arg(&w_off)
            .launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: smem,
            })
            .expect("strided");
    }
    stream.synchronize().unwrap();
    let mut a = vec![0u16; rows * n];
    let mut b = vec![0u16; rows * n];
    stream.memcpy_dtoh(&dout_tight, &mut a).unwrap();
    stream.memcpy_dtoh(&dout_strided, &mut b).unwrap();
    let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    let nonzero = a.iter().filter(|v| **v != 0).count();
    (diff, nonzero)
}

#[test]
fn rmsnorm_strided_bitwise_matches_tight() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f_tight = compile(&ctx, "owl_rmsnorm_f16");
    let f_strided = compile(&ctx, "owl_rmsnorm_strided_f16");

    // (rows, n, grp, tok_stride, head_stride, off)
    //  · q 直读打包 q_raw       = (tokens·hq, 256, 1, 512, 0, 0)
    //  · k 直读合并 qkv [.,9216] = (tokens·hkv, 256, hkv=2, 9216, 256, 8192)
    //  · indexer q 段            = (tokens·40, 128, 40, 640, 128, 0)
    //  · 标量支（n%8≠0）
    let cases: [(usize, usize, usize, usize, usize, usize); 5] = [
        (48, 256, 1, 512, 0, 0),
        (6, 256, 2, 9216, 256, 8192),
        (12, 128, 4, 640, 128, 0),
        (3, 256, 1, 512, 256, 0),
        (5, 250, 5, 250 * 5, 250, 0),
    ];
    for (rows, n, grp, tok_stride, head_stride, off) in cases {
        let (diff, nonzero) = parity_one(
            &stream,
            &f_tight,
            &f_strided,
            rows,
            n,
            grp,
            tok_stride,
            head_stride,
            off,
        );
        eprintln!(
            "[rmsnorm-strided] rows={rows} n={n} grp={grp} tok={tok_stride} head={head_stride} off={off} → 差异 {diff} / {}（非零 {nonzero}）",
            rows * n
        );
        assert!(
            nonzero > (rows * n) / 2,
            "rows={rows} n={n} grp={grp} off={off}: 输出大面积为 0，台子无效"
        );
        assert_eq!(
            diff, 0,
            "rows={rows} n={n} grp={grp} tok={tok_stride} head={head_stride} off={off}: 不是逐 bit 相同"
        );
    }
}
