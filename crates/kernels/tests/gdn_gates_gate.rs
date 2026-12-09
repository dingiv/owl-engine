//! **GDN gates 合发门**（2026-12-13）：`owl_gdn_gates_f16`（g 臂 + beta 合发）
//! 对旧两发 `owl_gdn_gating_g_f16` + `owl_sigmoid_f16` **逐字节**。
//!
//! g 臂的 softplus 分支/f16 舍入与旧核逐字同；beta 臂与 `owl_sigmoid_f16`
//! 同式（`1/(1+expf(-x))`，float 计算再铸 f16）。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test gdn_gates_gate -- --nocapture`
//! （OWL_TEST_DEVICE 是 CUDA 数字序号；models 侧门才用 BDF）

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC_GATING: &str = include_str!("../cu/gdn/gdn_gating.cu");
const SRC_SIGMOID: &str = include_str!("../cu/elems/sigmoid.cu");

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
            let v = ((x % 2001) as f32 - 1000.0) / 1400.0 + (i % 5) as f32 * 0.01;
            half::f16::from_f32(v).to_bits()
        })
        .collect()
}

fn run_case(heads: usize, tokens: usize, seed: u64) {
    let total = tokens * heads;
    let a_log = f16s(heads, seed);
    let dt_bias = f16s(heads, seed ^ 0x9e37);
    let a = f16s(total, seed ^ 0x1234);
    let b = f16s(total, seed ^ 0xbeef);

    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    eprintln!(
        "[gates] device={} heads={heads} tokens={tokens}",
        ctx.name().unwrap_or_default()
    );

    let f_gate = compile(&ctx, SRC_GATING, "owl_gdn_gating_g_f16");
    let f_fused = compile(&ctx, SRC_GATING, "owl_gdn_gates_f16");
    let f_packed = compile(&ctx, SRC_GATING, "owl_gdn_gates_packed_f16");
    let f_sig = compile(&ctx, SRC_SIGMOID, "owl_sigmoid_f16");

    let d = |v: &[u16]| stream.memcpy_stod(v).expect("htod");
    let d_log = d(&a_log);
    let d_dt = d(&dt_bias);
    let d_a = d(&a);
    let d_b = d(&b);
    let mut d_g_ref = stream.alloc_zeros::<u16>(total).expect("alloc");
    let mut d_beta_ref = stream.alloc_zeros::<u16>(total).expect("alloc");
    let mut d_g_new = stream.alloc_zeros::<u16>(total).expect("alloc");
    let mut d_beta_new = stream.alloc_zeros::<u16>(total).expect("alloc");
    let zero = vec![0u16; total];
    let mut d_sig = stream.memcpy_stod(&zero).expect("sig out");
    // **打包档**：模拟 `GemvDual` 的 `ba [T, 2H]`（前半 = b、后半 = a），
    // 打包 gates 必须产出与"两次 narrow + 合发"完全相同的 g/beta。
    let mut ba_host = vec![0u16; tokens * 2 * heads];
    for t in 0..tokens {
        for h in 0..heads {
            ba_host[t * 2 * heads + h] = b[t * heads + h];
            ba_host[t * 2 * heads + heads + h] = a[t * heads + h];
        }
    }
    let d_ba = stream.memcpy_stod(&ba_host).expect("ba htod");
    let mut d_g_pk = stream.alloc_zeros::<u16>(total).expect("alloc");
    let mut d_beta_pk = stream.alloc_zeros::<u16>(total).expect("alloc");

    let cfg = LaunchConfig {
        grid_dim: (total.div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // 旧两发：gating_g + sigmoid
    unsafe {
        stream
            .launch_builder(&f_gate)
            .arg(&d_log)
            .arg(&d_a)
            .arg(&d_dt)
            .arg(&total)
            .arg(&heads)
            .arg(&mut d_g_ref)
            .launch(cfg)
            .expect("gating_g");
        stream
            .launch_builder(&f_sig)
            .arg(&d_b)
            .arg(&mut d_sig)
            .arg(&total)
            .launch(cfg)
            .expect("sigmoid");
        // 合发
        stream
            .launch_builder(&f_fused)
            .arg(&d_log)
            .arg(&d_a)
            .arg(&d_dt)
            .arg(&d_b)
            .arg(&total)
            .arg(&heads)
            .arg(&mut d_g_new)
            .arg(&mut d_beta_new)
            .launch(cfg)
            .expect("gates");
        // 打包档（与合发同几何、同 total/heads）
        stream
            .launch_builder(&f_packed)
            .arg(&d_log)
            .arg(&d_ba)
            .arg(&d_dt)
            .arg(&total)
            .arg(&heads)
            .arg(&mut d_g_pk)
            .arg(&mut d_beta_pk)
            .launch(cfg)
            .expect("gates_packed");
    }
    stream.synchronize().expect("sync");

    let g_ref = stream.memcpy_dtov(&d_g_ref).expect("dtoh g ref");
    let g_new = stream.memcpy_dtov(&d_g_new).expect("dtoh g new");
    let beta_ref = stream.memcpy_dtov(&d_sig).expect("dtoh beta ref");
    let beta_new = stream.memcpy_dtov(&d_beta_new).expect("dtoh beta new");
    assert_eq!(
        g_ref, g_new,
        "g 臂不是逐字节相同（heads={heads} tokens={tokens}）"
    );
    assert_eq!(
        beta_ref, beta_new,
        "beta 臂不是逐字节相同（heads={heads} tokens={tokens}）"
    );
    // 非平凡门：输出不许全 0（合发漏写会静默通过位型比较）
    assert!(g_new.iter().any(|v| *v != 0), "g 全 0");
    assert!(beta_new.iter().any(|v| *v != 0), "beta 全 0");
    // 打包档必须与合发档逐字节相同（同一算术、不同输入布局）
    let g_pk = stream.memcpy_dtov(&d_g_pk).expect("dtoh g pk");
    let beta_pk = stream.memcpy_dtov(&d_beta_pk).expect("dtoh beta pk");
    assert_eq!(
        g_new, g_pk,
        "打包档 g 与合发档不是逐字节相同（heads={heads} tokens={tokens}）"
    );
    assert_eq!(
        beta_new, beta_pk,
        "打包档 beta 与合发档不是逐字节相同（heads={heads} tokens={tokens}）"
    );
}

#[test]
fn gates_matches_two_launch() {
    // 生产几何：Qwen4 nv=32；另跑一拍小 heads（覆盖 h 取模）
    run_case(32, 5, 0x51ed);
    run_case(4, 7, 0x7a11);
}
