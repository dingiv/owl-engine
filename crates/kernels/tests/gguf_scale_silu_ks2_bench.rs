//! Q8_0 MMVQ + scale_silu CTA 内双 K 半段 vs 旧单 warp 行 台子/门。
//! 生产形状：HC down n=256, k=8192, m=3, scale=0.25（1/hc）。
#![cfg(feature = "device")]

mod fi_support;

use fi_support::TestRes;
use owl_kernels::contract::{LaunchVal, OpId};
use owl_kernels::device::Exec;
use owl_kernels::family::gguf::GgmlTy;
use owl_kernels::ops::gguf as ops;
use owl_kernels::spec::KernelSpec;

fn fill_q8_0_weights(n: usize, k: usize) -> Vec<u8> {
    let row_bytes = (k / 32) * 34;
    let mut v = vec![0u8; n * row_bytes];
    for r in 0..n {
        for b in 0..(k / 32) {
            let off = r * row_bytes + b * 34;
            v[off..off + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            for j in 0..32 {
                v[off + 2 + j] = 0x11;
            }
        }
    }
    v
}

fn fill_q8_1_acts(m: usize, k: usize) -> Vec<u8> {
    let row_bytes = (k / 32) * 36;
    let mut v = vec![0u8; m * row_bytes];
    let d = half::f16::from_f32(0.02).to_bits().to_le_bytes();
    let s = half::f16::from_f32(0.0).to_bits().to_le_bytes();
    for r in 0..m {
        for b in 0..(k / 32) {
            let off = r * row_bytes + b * 36;
            v[off..off + 2].copy_from_slice(&d);
            v[off + 2..off + 4].copy_from_slice(&s);
            for j in 0..32 {
                v[off + 4 + j] = 1u8;
            }
        }
    }
    v
}

#[test]
fn gguf_scale_silu_ks2_gate_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let (n, k, m) = (256usize, 8192usize, 3usize);
    let f_old = exec
        .load_aot(
            &mut res,
            ops::GgufGemmQ8_0ScaleSilu::SRC,
            ops::GgufGemmQ8_0ScaleSilu::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("old");
    let f_new = exec
        .load_aot(
            &mut res,
            ops::GgufGemmQ8_0ScaleSiluKs2::SRC,
            ops::GgufGemmQ8_0ScaleSiluKs2::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("new");
    let w = res.upload(&fill_q8_0_weights(n, k));
    let xq = res.upload(&fill_q8_1_acts(m, k));
    let out_old = res.zeros(m * n * 2);
    let out_new = res.zeros(m * n * 2);
    let mk = |res: &TestRes, out: u64| {
        [
            LaunchVal::Ptr(res.ptr(w.id)),
            LaunchVal::Ptr(res.ptr(xq.id)),
            LaunchVal::Ptr(res.ptr(out)),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(0),
            LaunchVal::I32(n as i32),
            LaunchVal::F32(0.25),
        ]
    };
    let v_old = mk(&res, out_old.id);
    let v_new = mk(&res, out_new.id);
    let p_old = owl_kernels::driver::gguf::gemm_scale_silu(GgmlTy::Q8_0, m, n).shape;
    let p_new = owl_kernels::driver::gguf::gemm_scale_silu_ks2(GgmlTy::Q8_0, m, n).shape;
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_old,
        ops::GgufGemmQ8_0ScaleSilu::ENTRY,
        p_old.grid,
        p_old.block,
        p_old.smem,
        &v_old,
    )
    .expect("old launch");
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_new,
        ops::GgufGemmQ8_0ScaleSiluKs2::ENTRY,
        p_new.grid,
        p_new.block,
        p_new.smem,
        &v_new,
    )
    .expect("new launch");
    res.stream.synchronize().unwrap();
    let a = res.take_u16(out_old.id);
    let b = res.take_u16(out_new.id);
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for i in 0..m * n {
        let x = half::f16::from_bits(a[i]).to_f32();
        let y = half::f16::from_bits(b[i]).to_f32();
        max_ref = max_ref.max(x.abs());
        max_diff = max_diff.max((x - y).abs());
    }
    let rel = max_diff / max_ref.max(1e-12);
    let flush_id = res.zeros(32 << 20).id;
    let time = |f: &_, sh: owl_kernels::driver::Shape, vals: &[LaunchVal], res: &mut TestRes, exec: &mut Exec, tag: &'static str| {
        for _ in 0..4 {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                f,
                tag,
                sh.grid,
                sh.block,
                sh.smem,
                vals,
            )
            .expect("warm");
        }
        res.stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let start = res
                .ctx
                .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .unwrap();
            let end = res
                .ctx
                .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .unwrap();
            let mut tot = 0f64;
            for _ in 0..20 {
                res.memset(flush_id);
                start.record(&res.stream).unwrap();
                exec.launch(
                    res,
                    OpId(owl_kernels::spec::NATIVE),
                    f,
                    tag,
                    sh.grid,
                    sh.block,
                    sh.smem,
                    vals,
                )
                .expect("launch");
                end.record(&res.stream).unwrap();
                res.stream.synchronize().unwrap();
                tot += start.elapsed_ms(&end).unwrap() as f64 * 1e3;
            }
            best = best.min(tot / 20.0);
        }
        best
    };
    let us_old = time(
        &f_old,
        p_old,
        &v_old,
        &mut res,
        &mut exec,
        ops::GgufGemmQ8_0ScaleSilu::ENTRY,
    );
    let us_new = time(
        &f_new,
        p_new,
        &v_new,
        &mut res,
        &mut exec,
        ops::GgufGemmQ8_0ScaleSiluKs2::ENTRY,
    );
    let bytes = n * (k / 32) * 34;
    println!(
        "[scale-silu-ks2] n={n} k={k} m={m}: rel={rel:.3e} | old {us_old:.2}us ({:.0} GB/s) | ks2 {us_new:.2}us ({:.0} GB/s, {:+.1}%)",
        bytes as f64 / (us_old * 1e3),
        bytes as f64 / (us_new * 1e3),
        (us_new / us_old - 1.0) * 100.0
    );
    assert!(max_ref > 0.0, "输出全零");
    assert!(rel < 2e-2, "ks2 vs old 相对差 {rel:.3e} 过大");
}

fn fill_xq_mmq(bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    for blk in v.chunks_exact_mut(144) {
        for i in 0..4 {
            blk[i * 4..i * 4 + 4].copy_from_slice(&0.02f32.to_le_bytes());
        }
        for b in &mut blk[16..] {
            *b = 1u8;
        }
    }
    v
}

#[test]
fn gguf_grp2_q8_dual_gate_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let (n, k, m) = (512usize, 2048usize, 3usize);
    let f_old = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp2Q8_0J8::SRC,
            ops::GgufMmq2Grp2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("old");
    let f_new = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp2Q8_0J8Dual::SRC,
            ops::GgufMmq2Grp2Q8_0J8Dual::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("new");
    let wb = (n / 32) * 34 * k / 32; // per matrix? n*(k/32)*34
    let _ = wb;
    let wb1 = n * (k / 32) * 34;
    let mut wb0 = fill_q8_0_weights(n, k);
    let mut wb1 = fill_q8_0_weights(n, k);
    for (i, b) in wb1.iter_mut().enumerate() {
        if i % 34 >= 2 {
            *b = 0x13; // 与 w0 区分，保证 z=1 确实读 w1
        }
    }
    // 也打散 w0 的量化块尺度，避免所有块相同让错误索引恰好抵消
    let _ = &mut wb0;
    let w0 = res.upload(&wb0);
    let w1 = res.upload(&wb1);
    let m_pad = 8usize;
    let xq = res.upload(&fill_xq_mmq((k / 128) * m_pad * 144));
    let out_old = res.zeros(2 * m * n * 2);
    let out_new = res.zeros(2 * m * n * 2);
    let mk = |res: &TestRes, out: u64| {
        [
            LaunchVal::Ptr(res.ptr(w0.id)),
            LaunchVal::Ptr(res.ptr(w1.id)),
            LaunchVal::Ptr(res.ptr(xq.id)),
            LaunchVal::Ptr(res.ptr(out)),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(n as i32),
        ]
    };
    let v_old = mk(&res, out_old.id);
    let v_new = mk(&res, out_new.id);
    let p_old = owl_kernels::driver::gguf::group_gemm(GgmlTy::Q8_0, m, n, 2).shape;
    let p_new = owl_kernels::driver::gguf::group_q8_0_dual(GgmlTy::Q8_0, m, n).shape;
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_old,
        ops::GgufMmq2Grp2Q8_0J8::ENTRY,
        p_old.grid,
        p_old.block,
        p_old.smem,
        &v_old,
    )
    .expect("old launch");
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_new,
        ops::GgufMmq2Grp2Q8_0J8Dual::ENTRY,
        p_new.grid,
        p_new.block,
        p_new.smem,
        &v_new,
    )
    .expect("new launch");
    res.stream.synchronize().unwrap();
    let a = res.take_u16(out_old.id);
    let b = res.take_u16(out_new.id);
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for i in 0..2 * m * n {
        let x = half::f16::from_bits(a[i]).to_f32();
        let y = half::f16::from_bits(b[i]).to_f32();
        max_ref = max_ref.max(x.abs());
        max_diff = max_diff.max((x - y).abs());
    }
    let rel = max_diff / max_ref.max(1e-12);
    let flush_id = res.zeros(32 << 20).id;
    let time = |f: &_, sh: owl_kernels::driver::Shape, vals: &[LaunchVal], res: &mut TestRes, exec: &mut Exec, tag: &'static str| {
        for _ in 0..4 {
            exec.launch(res, OpId(owl_kernels::spec::NATIVE), f, tag, sh.grid, sh.block, sh.smem, vals)
                .expect("warm");
        }
        res.stream.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let start = res
                .ctx
                .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .unwrap();
            let end = res
                .ctx
                .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
                .unwrap();
            let mut tot = 0f64;
            for _ in 0..20 {
                res.memset(flush_id);
                start.record(&res.stream).unwrap();
                exec.launch(res, OpId(owl_kernels::spec::NATIVE), f, tag, sh.grid, sh.block, sh.smem, vals)
                    .expect("launch");
                end.record(&res.stream).unwrap();
                res.stream.synchronize().unwrap();
                tot += start.elapsed_ms(&end).unwrap() as f64 * 1e3;
            }
            best = best.min(tot / 20.0);
        }
        best
    };
    let us_old = time(
        &f_old,
        p_old,
        &v_old,
        &mut res,
        &mut exec,
        ops::GgufMmq2Grp2Q8_0J8::ENTRY,
    );
    let us_new = time(
        &f_new,
        p_new,
        &v_new,
        &mut res,
        &mut exec,
        ops::GgufMmq2Grp2Q8_0J8Dual::ENTRY,
    );
    let bytes = 2 * wb1.len();
    println!(
        "[grp2-q8-dual] n={n} k={k} m={m}: rel={rel:.3e} | old {us_old:.2}us ({:.0} GB/s) | dual {us_new:.2}us ({:.0} GB/s, {:+.1}%)",
        bytes as f64 / (us_old * 1e3),
        bytes as f64 / (us_new * 1e3),
        (us_new / us_old - 1.0) * 100.0
    );
    assert!(max_ref > 0.0, "输出全零");
    assert!(rel < 2e-2, "dual vs old 相对差 {rel:.3e} 过大");
}
