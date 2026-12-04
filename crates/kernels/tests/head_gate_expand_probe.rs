//! `owl_head_gate_expand_f16` 真机 parity 探针（Spark-X2.6）
//!
//! 输入 gate [T,hq]（每 head 一个标量）→ 输出 [T,hq*hd]：
//! `out[t,h,d] = gate[t,h]`。本门逐位比较 f16 位型，防止广播错位。
//!
//! 运行：`OWL_TEST_DEVICE=0 CUDA_VISIBLE_DEVICES=<UUID> cargo test \
//!        -p owl-kernels --test head_gate_expand_probe --features arch-sm89`

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const T: usize = 3;
const HQ: usize = 4;
const HD: usize = 5;

fn compile(ctx: &std::sync::Arc<CudaContext>) -> cudarc::driver::CudaFunction {
    let src = include_str!("../cu/elems/head_gate_expand_f16.cu");
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src,
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc(head_gate_expand)");
    ctx.load_module(ptx)
        .expect("module(head_gate_expand)")
        .load_function("owl_head_gate_expand_f16")
        .expect("fn(head_gate_expand)")
}

#[test]
fn head_gate_expand_matches_host() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设（需一张空闲卡）");
        return;
    };
    let ctx = CudaContext::new(ord).expect("建上下文");
    ctx.bind_to_thread().expect("bind");
    let stream = ctx.default_stream();
    let f = compile(&ctx);

    let gate: Vec<u16> = (0..T * HQ)
        .map(|i| half::f16::from_f32(i as f32 * 0.25 - 1.0).to_bits())
        .collect();
    let n = T * HQ * HD;
    let mut d_gate = unsafe { stream.alloc::<u16>(gate.len()) }.expect("alloc gate");
    stream.memcpy_htod(&gate, &mut d_gate).expect("htod gate");
    let mut d_out = unsafe { stream.alloc::<u16>(n) }.expect("alloc out");
    stream.memset_zeros(&mut d_out).expect("zero out");

    let (gp, _) = d_gate.device_ptr(&stream);
    let (op, _) = d_out.device_ptr(&stream);
    let (n_arg, hd_arg) = (n as u64, HD as u64);
    unsafe {
        stream
            .launch_builder(&f)
            .arg(&gp)
            .arg(&n_arg)
            .arg(&hd_arg)
            .arg(&op)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .expect("launch");
    }

    let mut got = vec![0u16; n];
    stream.memcpy_dtoh(&d_out, &mut got).expect("dtoh");
    for t in 0..T {
        for h in 0..HQ {
            let want = gate[t * HQ + h];
            for d in 0..HD {
                let off = (t * HQ + h) * HD + d;
                assert_eq!(got[off], want, "out[{t},{h},{d}] 广播错位");
            }
        }
    }
    eprintln!("[head_gate_expand] T={T} hq={HQ} hd={HD} bitwise OK");
}
