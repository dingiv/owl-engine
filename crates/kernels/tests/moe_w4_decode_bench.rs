//! **Qwen4 T=1 decode MoE W4A16 直接发射台**（2026-12-08）。
//!
//! 与 `moe_w4_verify_bench` 的 T=8/64-expert 区分：decode 是
//! `n = 1 token × top_k 8 = 8` 个 dispatch 行、8 个 active expert。
//! 只量核本身（直接 `Exec::launch`），避开 `eval_ops` 的 host 路径。
//!
//! 跑法：
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=81:00.0 cargo test --release \
//!   -p owl-kernels --features device --test moe_w4_decode_bench -- \
//!   --nocapture --test-threads=1`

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
const N: usize = K; // 1 token × top_k
const ACTIVE: usize = K;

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
fn moe_w4_decode_t1_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let gu_w = res.zeros(E * I * (H / 2));
    let gu_s = res.zeros(E * I * (H / 32) * 2);
    let gu_z = res.zeros(E * (I / 8) * (H / 32) * 4);
    let dn_w = res.zeros(E * H * (I / 2));
    let dn_s = res.zeros(E * H * (I / 32) * 2);
    let dn_z = res.zeros(E * (H / 8) * (I / 32) * 4);

    // 8 个 entry 各落 expert 0..7；每轮通过**权重指针偏移**换一组
    // 8 个 expert（32 组覆盖 256 个），避免反复打同一组被 L2 缓存。
    let mut off_h = vec![0f32; E + 1];
    for e in 0..E {
        off_h[e + 1] = if e < ACTIVE { (e + 1) as f32 } else { N as f32 };
    }
    let off = res.upload(&{
        let mut b = Vec::new();
        for x in &off_h {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    });
    let po = res.ptr(off.id);
    let x = res.zeros(N * H * 2);
    let gu = res.zeros(N * I * 2);
    let dn = res.zeros(N * H * 2);

    let (px, pgu, pdn) = (res.ptr(x.id), res.ptr(gu.id), res.ptr(dn.id));
    let p_gu_w = res.ptr(gu_w.id);
    let p_gu_s = res.ptr(gu_s.id);
    let p_gu_z = res.ptr(gu_z.id);
    let p_dn_w = res.ptr(dn_w.id);
    let p_dn_s = res.ptr(dn_s.id);
    let p_dn_z = res.ptr(dn_z.id);
    // 32 组 ×8 expert；每组权重指针偏移，覆盖整张 bank。
    let gu_ptrs: Vec<(u64, u64, u64)> = (0..(E / ACTIVE))
        .map(|g| {
            (
                p_gu_w + (g * ACTIVE * I * (H / 2)) as u64,
                p_gu_s + (g * ACTIVE * I * (H / 32) * 2) as u64,
                p_gu_z + (g * ACTIVE * (I / 8) * (H / 32) * 4) as u64,
            )
        })
        .collect();
    let dn_ptrs: Vec<(u64, u64, u64)> = (0..(E / ACTIVE))
        .map(|g| {
            (
                p_dn_w + (g * ACTIVE * H * (I / 2)) as u64,
                p_dn_s + (g * ACTIVE * H * (I / 32) * 2) as u64,
                p_dn_z + (g * ACTIVE * (H / 8) * (I / 32) * 4) as u64,
            )
        })
        .collect();
    let rpw_gu = owl_kernels::driver::elems::gemv_w4a16_rpw(H, 8, H);
    let rpw_dn = owl_kernels::driver::elems::gemv_w4a16_rpw(I, 8, H);

    let gu_pick = owl_kernels::driver::elems::moe_expert_gemv_w4a16_f16(N, I, H, H / 32, E);
    let dn_pick = owl_kernels::driver::elems::moe_expert_gemv_w4a16_f16(N, H, I, I / 32, E);
    let iters = 200usize;

    // gate（up 同形，几何一致；只量一发代表）
    for it in 0..5 {
        let (pw, ps, pz) = gu_ptrs[it % gu_ptrs.len()];
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &gu_pick,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(ps),
                LaunchVal::Ptr(pz),
                LaunchVal::I32(N as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32((H / 32) as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::I32(1),
                LaunchVal::I32(rpw_gu as i32),
                LaunchVal::Ptr(pgu),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for it in 0..iters {
        let (pw, ps, pz) = gu_ptrs[it % gu_ptrs.len()];
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &gu_pick,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(ps),
                LaunchVal::Ptr(pz),
                LaunchVal::I32(N as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32((H / 32) as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::I32(1),
                LaunchVal::I32(rpw_gu as i32),
                LaunchVal::Ptr(pgu),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let gate_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // down
    for it in 0..5 {
        let (pw, ps, pz) = dn_ptrs[it % dn_ptrs.len()];
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(ps),
                LaunchVal::Ptr(pz),
                LaunchVal::I32(N as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::I32(1),
                LaunchVal::I32(rpw_dn as i32),
                LaunchVal::Ptr(pdn),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let t0 = std::time::Instant::now();
    for it in 0..iters {
        let (pw, ps, pz) = dn_ptrs[it % dn_ptrs.len()];
        fire(
            &mut res,
            &mut exec,
            "owl_moe_expert_gemv_w4a16_f16",
            <owl_kernels::ops::elems::MoeExpertGemvW4a16F16 as owl_kernels::spec::KernelSpec>::SRC,
            &dn_pick,
            &[
                LaunchVal::Ptr(pgu),
                LaunchVal::Ptr(po),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(ps),
                LaunchVal::Ptr(pz),
                LaunchVal::I32(N as i32),
                LaunchVal::I32(H as i32),
                LaunchVal::I32(I as i32),
                LaunchVal::I32((I / 32) as i32),
                LaunchVal::I32(E as i32),
                LaunchVal::I32(1),
                LaunchVal::I32(rpw_dn as i32),
                LaunchVal::Ptr(pdn),
            ],
        );
    }
    res.stream.synchronize().expect("sync");
    let down_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    // 权重字节：每 expert 的 nibble + scale + zp（gate 一发）
    let gu_mib =
        (ACTIVE * I * (H / 2) + ACTIVE * I * (H / 32) * 2 + ACTIVE * (I / 8) * (H / 32) * 4) as f64
            / (1024.0 * 1024.0);
    let dn_mib =
        (ACTIVE * H * (I / 2) + ACTIVE * H * (I / 32) * 2 + ACTIVE * (H / 8) * (I / 32) * 4) as f64
            / (1024.0 * 1024.0);
    eprintln!(
        "[decode-moe] T=1 K=8 active={ACTIVE}/{E} gate {gate_us:.2}us ({gu_mib:.2}MiB ⇒ {:.0}GB/s) | down {down_us:.2}us ({dn_mib:.2}MiB ⇒ {:.0}GB/s) | gate+up+down ~{:.2}us",
        gu_mib * 1024.0 * 1024.0 / (gate_us * 1e-6) / 1e9,
        dn_mib * 1024.0 * 1024.0 / (down_us * 1e-6) / 1e9,
        gate_us * 2.0 + down_us
    );
}
