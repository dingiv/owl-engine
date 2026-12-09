//! **fp8 cuBLASLt 端到端探针**（临时；2026-12-11 排障）。
//!
//! 全 1 数据（e4m3 0x38 = 1.0）⇒ y 应为 alpha·k；用于区分「封装错」与
//! 「模型侧铸/接线错」。
//!
//! 跑法：`CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=3 cargo test --release
//!        -p owl-kernels --features device,cublas --test fp8_lt_probe -- --nocapture`
use cudarc::driver::{CudaContext, DevicePtr};

#[test]
fn fp8_lt_all_ones() {
    let ord: usize = std::env::var("OWL_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let ctx = CudaContext::new(ord).expect("ctx");
    let stream = ctx.default_stream();
    let feats = 32usize;
    let k = 128usize;
    let toks = 64usize;
    // e4m3 0x38 = 1.0
    let ones = vec![0x38u8; feats * k];
    let w = stream.memcpy_stod(&ones).unwrap();
    let a = stream.memcpy_stod(&vec![0x38u8; toks * k]).unwrap();
    let bias = stream.alloc_zeros::<u8>(feats * 2).unwrap();
    let out = stream.alloc_zeros::<u8>(feats * toks * 2).unwrap();
    let ws = stream.alloc_zeros::<u8>(32 << 20).unwrap();
    let (wp, _) = w.device_ptr(&stream);
    let (ap, _) = a.device_ptr(&stream);
    let (bp, _) = bias.device_ptr(&stream);
    let (op, _) = out.device_ptr(&stream);
    let (wsp, _) = ws.device_ptr(&stream);
    let raw = stream.cu_stream() as usize as u64;
    let mut lt = owl_kernels::family::cublas::CublasLt::new(raw).expect("lt");
    // A = 权重 [feats,k]；B = 激活 [toks,k]；alpha=0.5 ⇒ y = 0.5·k = 64
    let r = lt.gemm_fp8_bias(wp, ap, bp, op, feats, k, toks, 0.5, false, wsp, 32 << 20);
    eprintln!("gemm: {r:?}");
    let host = stream.memcpy_dtov(&out).unwrap();
    let vals: Vec<f32> = host
        .chunks_exact(2)
        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect();
    eprintln!("y[0..8]={:?} 期望 64", &vals[..8]);
    for (i, v) in vals.iter().enumerate() {
        assert!(
            (v - 64.0).abs() < 1e-3,
            "y[{i}]={v} ≠ 64（e4m3 全 1 × k=128 × alpha=0.5）"
        );
    }
    let _ = ctx.synchronize();
}
