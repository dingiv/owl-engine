//! **fold replay3 打包输入门**（2026-12-15）：`owl_gdn_conv_replay3_f16` 的
//! 「打包基址 + 行跨距/段偏移」（`xs`/`xo_q|k|v`）必须与旧语义
//! 「三段各自连续 [T, dim]、`xs = dim`、`xo = 0`」**逐字节相同**
//! （q 段输出 + 三段 conv state 写回）。
//!
//! 生产几何（Qwen4）：nk=32 / kd=128 / nv=32 / vd=128（key_dim = value_dim = 4096，
//! 打包行宽 12288）、tokens=5、单序列；另加 batch=2（第二序列 slot<0 = 全跳）
//! 覆盖「跳过整段」路径。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=0 cargo test --release \
//!    -p owl-kernels --test gdn_replay3_gate -- --nocapture`

use cudarc::driver::{CudaContext, CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const SRC: &str = include_str!("../cu/gdn/gdn_conv_replay3.cu");

const NK: usize = 32;
const KD: usize = 128;
const NV: usize = 32;
const VD: usize = 128;
const KEY_DIM: usize = NK * KD;
const VAL_DIM: usize = NV * VD;
const PACKED_W: usize = 2 * KEY_DIM + VAL_DIM;
const TOK: usize = 5;
const SLOTS: usize = 8;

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

/// 打包行 → 三段连续视图（旧语义的输入形态）。
fn unpack(packed: &[u16], tokens: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let mut q = vec![0u16; tokens * KEY_DIM];
    let mut k = vec![0u16; tokens * KEY_DIM];
    let mut v = vec![0u16; tokens * VAL_DIM];
    for t in 0..tokens {
        for c in 0..KEY_DIM {
            q[t * KEY_DIM + c] = packed[t * PACKED_W + c];
            k[t * KEY_DIM + c] = packed[t * PACKED_W + KEY_DIM + c];
        }
        for c in 0..VAL_DIM {
            v[t * VAL_DIM + c] = packed[t * PACKED_W + 2 * KEY_DIM + c];
        }
    }
    (q, k, v)
}

fn run_case(
    ctx: &Arc<CudaContext>,
    f: &CudaFunction,
    batch: usize,
    cu_host: &[f32],
    slots: &[f32],
) {
    let stream = ctx.default_stream();
    let tokens: usize = (cu_host[batch] - cu_host[0]) as usize;
    assert_eq!(tokens, batch * TOK, "本门固定总 token 数");
    let rows = batch * TOK;
    let packed = f16s(rows * PACKED_W, 0x2222);
    let (xq, xk, xv) = unpack(&packed, rows);
    let w = f16s(PACKED_W * 4, 0x1111); // conv1d 权重 [2K+V, 4]（行序 = q|k|v）
    let stq0 = f32s(SLOTS * KEY_DIM * 3, 0x3333); // [slots, key_dim, 3]
    let stk0 = f32s(SLOTS * KEY_DIM * 3, 0x4444);
    let stv0 = f32s(SLOTS * VAL_DIM * 3, 0x5555);

    let alloc_h = |v: &Vec<u16>| unsafe { stream.alloc::<u16>(v.len()).unwrap() };
    let alloc_f = |v: &Vec<f32>| unsafe { stream.alloc::<f32>(v.len()).unwrap() };

    let mut d_packed = alloc_h(&packed);
    let mut d_xq = alloc_h(&xq);
    let mut d_xk = alloc_h(&xk);
    let mut d_xv = alloc_h(&xv);
    let mut d_w = alloc_h(&w);
    stream.memcpy_htod(&packed, &mut d_packed).unwrap();
    stream.memcpy_htod(&xq, &mut d_xq).unwrap();
    stream.memcpy_htod(&xk, &mut d_xk).unwrap();
    stream.memcpy_htod(&xv, &mut d_xv).unwrap();
    stream.memcpy_htod(&w, &mut d_w).unwrap();
    let cu = cu_host.to_vec();
    let sl = slots.to_vec();
    let mut d_slots = alloc_f(&sl);
    let mut d_cu = alloc_f(&cu);
    stream.memcpy_htod(&sl, &mut d_slots).unwrap();
    stream.memcpy_htod(&cu, &mut d_cu).unwrap();

    // 旧臂（三段连续、xs=dim、xo=0）与 新臂（打包、xs=PACKED_W、xo=段偏移）
    let mut o_stq = alloc_f(&stq0);
    let mut o_stk = alloc_f(&stk0);
    let mut o_stv = alloc_f(&stv0);
    let mut n_stq = alloc_f(&stq0);
    let mut n_stk = alloc_f(&stk0);
    let mut n_stv = alloc_f(&stv0);
    for (d, v) in [
        (&mut o_stq, &stq0),
        (&mut o_stk, &stk0),
        (&mut o_stv, &stv0),
        (&mut n_stq, &stq0),
        (&mut n_stk, &stk0),
        (&mut n_stv, &stv0),
    ] {
        stream.memcpy_htod(v, d).unwrap();
    }
    let o_out = unsafe { stream.alloc::<u16>(rows * KEY_DIM) }.unwrap();
    let n_out = unsafe { stream.alloc::<u16>(rows * KEY_DIM) }.unwrap();

    let ctas = KEY_DIM.div_ceil(256).max(VAL_DIM.div_ceil(256)).max(1) as u32;
    let cfg = LaunchConfig {
        grid_dim: (ctas, batch as u32, 3),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let b = batch as i32;
    let dq = KEY_DIM as i32;
    let dk = KEY_DIM as i32;
    let dv = VAL_DIM as i32;
    let silu = 1i32;
    for pass in 0..2 {
        let (xq_p, xk_p, xv_p, xs, xoq, xok, xov, stq, stk, stv, out) = if pass == 0 {
            (
                d_xq.device_ptr(&stream).0,
                d_xk.device_ptr(&stream).0,
                d_xv.device_ptr(&stream).0,
                dq,
                0i32,
                0i32,
                0i32,
                o_stq.device_ptr(&stream).0,
                o_stk.device_ptr(&stream).0,
                o_stv.device_ptr(&stream).0,
                o_out.device_ptr(&stream).0,
            )
        } else {
            let p = d_packed.device_ptr(&stream).0;
            (
                p,
                p,
                p,
                PACKED_W as i32,
                0,
                dq,
                2 * dq,
                n_stq.device_ptr(&stream).0,
                n_stk.device_ptr(&stream).0,
                n_stv.device_ptr(&stream).0,
                n_out.device_ptr(&stream).0,
            )
        };
        let slp = d_slots.device_ptr(&stream).0;
        let cup = d_cu.device_ptr(&stream).0;
        let wp = d_w.device_ptr(&stream).0;
        let wq_off = wp;
        let wk_off = wp + KEY_DIM as u64 * 8;
        let wv_off = wp + 2 * KEY_DIM as u64 * 8;
        unsafe {
            stream
                .launch_builder(f)
                .arg(&xq_p)
                .arg(&xk_p)
                .arg(&xv_p)
                .arg(&wq_off)
                .arg(&wk_off)
                .arg(&wv_off)
                .arg(&stq)
                .arg(&stk)
                .arg(&stv)
                .arg(&stq) // state_out（原地律，与 fold 生产同）
                .arg(&stk)
                .arg(&stv)
                .arg(&slp)
                .arg(&cup)
                .arg(&b)
                .arg(&dq)
                .arg(&dk)
                .arg(&dv)
                .arg(&silu)
                .arg(&xs)
                .arg(&xoq)
                .arg(&xok)
                .arg(&xov)
                .arg(&out)
                .launch(cfg)
                .expect("replay3");
        }
    }
    stream.synchronize().unwrap();

    let mut oh = vec![0u16; rows * KEY_DIM];
    let mut nh = vec![0u16; rows * KEY_DIM];
    stream.memcpy_dtoh(&o_out, &mut oh).unwrap();
    stream.memcpy_dtoh(&n_out, &mut nh).unwrap();
    assert_eq!(oh, nh, "batch={batch}: q 段输出不一致");
    let nonzero = oh.iter().filter(|b| **b != 0).count();
    assert!(nonzero > 0, "batch={batch}: 输出全零（核没跑？）");

    for (name, a, bch) in [
        ("st_q", &mut o_stq, &mut n_stq),
        ("st_k", &mut o_stk, &mut n_stk),
        ("st_v", &mut o_stv, &mut n_stv),
    ] {
        let n: usize = a.len();
        let mut ah = vec![0f32; n];
        let mut bh = vec![0f32; n];
        stream.memcpy_dtoh(a, &mut ah).unwrap();
        stream.memcpy_dtoh(bch, &mut bh).unwrap();
        let diff = ah
            .iter()
            .zip(bh.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(diff, 0, "batch={batch}: conv state {name} 有 {diff} 个差异");
    }
    eprintln!("[replay3-gate] batch={batch} cu={cu_host:?} slots={slots:?} ✓ 逐字节相同");
}

#[test]
fn replay3_packed_input_bit_identical() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let ctx = CudaContext::new(ord).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    eprintln!("[replay3-gate] device = {}", ctx.name().unwrap_or_default());
    let f = compile(&ctx, SRC, "owl_gdn_conv_replay3_f16");

    // 单序列（生产形）
    run_case(&ctx, &f, 1, &[0.0, TOK as f32], &[3.0]);
    // 双序列：第二序列 slot<0 ⇒ 只跳 state（conv 仍逐行累加）
    run_case(
        &ctx,
        &f,
        2,
        &[0.0, TOK as f32, 2.0 * TOK as f32],
        &[3.0, -1.0],
    );
}
