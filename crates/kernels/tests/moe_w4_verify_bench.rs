//! **Qwen4 verify T=8 MoE W4 单层算子台**（2026-12-05）
//!
//! 只量算子，不跑端到端。真几何：
//!   E=256, active K=8, H=2048, I=512, T=8（每个 active expert 1 token）
//!
//! 两发：
//!   owl_moe_expert_gate_up_silu_w4a16_f16
//!   owl_moe_expert_gemm_w4a16_f16（down）
//!
//! 跑法（4080 = nvidia-smi 3，CUDA 序可能不同，测试台用 UUID 更稳）：
//! `OWL_TEST_DEVICE=3 CUDA_DEVICE_ORDER=PCI_BUS_ID cargo test --release -p owl-kernels \
//!   --features device --test moe_w4_verify_bench -- --nocapture --test-threads=1`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
use owl_kernels::device::Exec;

const E: usize = 256;
const K: usize = 8;
const H: usize = 2048;
const I: usize = 512;
const T: usize = 8;
const SLOTS: usize = T * K; // 8 token × top-8 = 64 dispatch 行
const ACTIVE: usize = 64; // 64 个不同 expert（每 expert 1 行）
const LAYERS: usize = 40;

fn fire(
    res: &mut TestRes,
    exec: &mut Exec,
    entry: &'static str,
    src: &'static str,
    pick: &owl_kernels::driver::KernelPick,
    args: &[LaunchVal],
) {
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        pick.shape.smem,
        args,
    )
    .expect("发射");
}

#[owl_test(gpu)]
fn moe_w4_verify_t8_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    // AWQ pack-quantized 布局：U8 [E*I, H/2], BF16 [E*I, H/32], U32 [E*ceil(I/8), H/32]
    let gu_w = res.zeros(E * I * (H / 2));
    let gu_s = res.zeros(E * I * (H / 32) * 2);
    let gu_z = res.zeros(E * (I / 8) * (H / 32) * 4);
    let dn_w = res.zeros(E * H * (I / 2));
    let dn_s = res.zeros(E * H * (I / 32) * 2);
    let dn_z = res.zeros(E * (H / 8) * (I / 32) * 4);

    // 64 个 active expert，各 1 个 dispatch 行：off = [0,1,...,64,64...]
    let mut off_h = vec![0f32; E + 1];
    for e in 0..E {
        off_h[e + 1] = if e < ACTIVE {
            (e + 1) as f32
        } else {
            SLOTS as f32
        };
    }
    let off = res.upload(&{
        let mut b = Vec::new();
        for x in &off_h {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    });
    let x = res.zeros(SLOTS * H * 2);
    let gu = res.zeros(SLOTS * I * 2);
    let ye = res.zeros(SLOTS * H * 2);
    let row_map = res.zeros(SLOTS * 4);
    let src_row = res.zeros(SLOTS * 4);

    let iters = 50usize;
    let (po, px, pgu, pye) = (
        res.ptr(off.id),
        res.ptr(x.id),
        res.ptr(gu.id),
        res.ptr(ye.id),
    );
    let (p_gu_w, p_gu_s, p_gu_z) = (res.ptr(gu_w.id), res.ptr(gu_s.id), res.ptr(gu_z.id));
    let (p_dn_w, p_dn_s, p_dn_z) = (res.ptr(dn_w.id), res.ptr(dn_s.id), res.ptr(dn_z.id));
    let (prm, psr) = (res.ptr(row_map.id), res.ptr(src_row.id));

    let gu_pick =
        owl_kernels::driver::elems::moe_expert_gate_up_silu_w4a16_f16(SLOTS, I, H, H / 32, ACTIVE);
    let dn_pick =
        owl_kernels::driver::elems::moe_expert_gemm_w4a16_f16(SLOTS, H, I, I / 32, ACTIVE);

    // warmup
    for _ in 0..5 {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gate_up_silu_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGateUpSiluW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &gu_pick,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_gu_w),
                LaunchVal::Ptr(p_gu_s),
                LaunchVal::Ptr(p_gu_z),
                LaunchVal::Ptr(p_gu_w),
                LaunchVal::Ptr(p_gu_s),
                LaunchVal::Ptr(p_gu_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32((H / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::Ptr(pgu),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gate_up_silu_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGateUpSiluW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &gu_pick,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_gu_w),
                LaunchVal::Ptr(p_gu_s),
                LaunchVal::Ptr(p_gu_z),
                LaunchVal::Ptr(p_gu_w),
                LaunchVal::Ptr(p_gu_s),
                LaunchVal::Ptr(p_gu_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32((H / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::Ptr(pgu),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let gu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    for _ in 0..5 {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemm_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemmW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_dn_w),
                LaunchVal::Ptr(p_dn_s),
                LaunchVal::Ptr(p_dn_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::Ptr(prm),
                LaunchVal::Ptr(psr),
                LaunchVal::Ptr(pye),
                LaunchVal::I32(0),
                LaunchVal::I32(0),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemm_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemmW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_dn_w),
                LaunchVal::Ptr(p_dn_s),
                LaunchVal::Ptr(p_dn_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::Ptr(prm),
                LaunchVal::Ptr(psr),
                LaunchVal::Ptr(pye),
                LaunchVal::I32(0),
                LaunchVal::I32(0),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let dn_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // down GEMV：同一 bank / 同一 A 行序；每个 dispatch 行一次 GEMV。
    let dn_gemv_pick =
        owl_kernels::driver::elems::moe_expert_gemv_w4a16_f16(SLOTS, H, I, I / 32, ACTIVE);
    let qsplit = owl_kernels::driver::elems::gemv_w4a16_qsplit(I);
    let rpw = owl_kernels::driver::elems::gemv_w4a16_rpw(I, 40, H);
    for _ in 0..5 {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_gemv_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_dn_w),
                LaunchVal::Ptr(p_dn_s),
                LaunchVal::Ptr(p_dn_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::I32(qsplit as i32),
                LaunchVal::I32(rpw as i32),
                LaunchVal::Ptr(pye),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let t2 = std::time::Instant::now();
    for _ in 0..iters {
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_gemv_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(p_dn_w),
                LaunchVal::Ptr(p_dn_s),
                LaunchVal::Ptr(p_dn_z),
                LaunchVal::I32(SLOTS as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(ACTIVE as i32),
                LaunchVal::I32(qsplit as i32),
                LaunchVal::I32(rpw as i32),
                LaunchVal::Ptr(pye),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let dn_gemv_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    println!(
        "[moe-w4-t8] gate/up {:.1} µs/layer ×{LAYERS} = {:.3} ms/round | down {:.1} µs ×{LAYERS} = {:.3} ms/round | down-gemv {:.1} µs ×{LAYERS} = {:.3} ms/round | total {:.3} ms/round",
        gu_us,
        gu_us * LAYERS as f64 / 1e3,
        dn_us,
        dn_us * LAYERS as f64 / 1e3,
        dn_gemv_us,
        dn_gemv_us * LAYERS as f64 / 1e3,
        (gu_us + dn_gemv_us) * LAYERS as f64 / 1e3
    );
}
