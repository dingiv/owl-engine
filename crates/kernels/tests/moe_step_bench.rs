//! **Qwen4 MoE 单层算子台**（2026-12-04 深夜）
//!
//! 真几何（`E=256 / K=8 / H=2048 / I=512`）下量一层 MoE 的**专家段**成本：
//!
//! ```text
//! gate/up grouped GEMM（或 decode 的 expert GEMV）
//!   → silu(g)·u
//!   → down grouped GEMM
//! ```
//!
//! 不变式：权重 bank 用 `zeros`（数值不参与，只看带宽/发射）；`off` 给两种
//! 分布 —— **decode**（T=1 ⇒ 8 个 expert 各 1 token）与 **prefill**（T=2048
//! ⇒ 16384 槽，每 expert 64 token）。数字可直接乘 40 层得单 token 预算。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test --release -p owl-kernels \
//!   --features device --test moe_step_bench -- --nocapture --test-threads=1`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
use owl_kernels::device::Exec;

const E: usize = 256; // experts
const K: usize = 8; // top-k
const H: usize = 2048; // hidden
const I: usize = 512; // moe intermediate
const LAYERS: usize = 40;

fn lcg_f16(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.2).to_bits()
        })
        .collect()
}
fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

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
fn moe_layer_step_bench() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    // ---- bank（数值无关；per-expert 行数 = I(gate/up) / H(down)）----
    let gate = res.zeros(E * I * H); // e4m3 1B
    let up = res.zeros(E * I * H);
    let down = res.zeros(E * H * I);
    let gate_s = res.zeros(E * I / 128 * (H / 128) * 4);
    let up_s = res.zeros(E * I / 128 * (H / 128) * 4);
    let down_s = res.zeros(E * H / 128 * (I / 128) * 4);
    println!(
        "[moe-step] bank: {:.0} MB（gate+up+down，F8）",
        (E * I * H * 2 + E * H * I) as f64 / 1e6
    );

    // decode: T=1,K=8 ⇒ **8 个槽落在 8 个不同 expert**（其余 expert 空）；
    // prefill: T=2048,K=8 ⇒ 16384 槽、每 expert 平均 64。
    for (mode, tokens) in [("decode", 1usize), ("prefill", 2048usize)] {
        let slots = tokens * K;
        let mut off_h = vec![0f32; E + 1];
        for e in 0..E {
            let here = if mode == "decode" {
                // 前 8 个 expert 各 1 个 token
                if e < K {
                    1
                } else {
                    0
                }
            } else {
                slots / E
            };
            off_h[e + 1] = off_h[e] + here as f32;
        }
        let n_slots = off_h[E] as usize;
        let off = res.upload(&f32s(&off_h));

        let x = res.upload(&f16s(&lcg_f16(n_slots * H, 11)));
        let gu = res.zeros(n_slots * 2 * I * 2);
        let act = res.zeros(n_slots * I * 2);
        let ye = res.zeros(n_slots * H * 2);
        let (p_off, p_x, p_gu, p_act, p_ye) = (
            res.ptr(off.id),
            res.ptr(x.id),
            res.ptr(gu.id),
            res.ptr(act.id),
            res.ptr(ye.id),
        );
        let (pg, pu, pd) = (res.ptr(gate.id), res.ptr(up.id), res.ptr(down.id));
        let (pgs, pus, pds) = (res.ptr(gate_s.id), res.ptr(up_s.id), res.ptr(down_s.id));

        let iters = if mode == "decode" { 200 } else { 10 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            if mode == "decode" {
                // 每 dispatch 行一次 GEMV
                let pgk = owl_kernels::driver::elems::moe_expert_gemv_f8w_f16(n_slots, I, H);
                fire(&mut res, &mut exec, "owl_moe_expert_gemv_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pgk,
                     &[LaunchVal::Ptr(p_x), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pg),
                       LaunchVal::Ptr(pgs), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(I as i32), LaunchVal::I32(H as i32),
                       LaunchVal::I32((H / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(H) as i32),
                       LaunchVal::Ptr(p_gu)]);
                // up → 写到 +I 列（同一 bank 维度：[n,2I] 的右半）
                // 简化：up 也写到 [n,2I] 的右半（用同一 GEMM 的列偏移不做，
                // 这里只把 up 当独立 [n,I] 计算再叠加时间；数值不参与）
                fire(&mut res, &mut exec, "owl_moe_expert_gemv_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pgk,
                     &[LaunchVal::Ptr(p_x), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pu),
                       LaunchVal::Ptr(pus), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(I as i32), LaunchVal::I32(H as i32),
                       LaunchVal::I32((H / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(H) as i32),
                       LaunchVal::Ptr(p_gu)]);
            } else {
                let pick = owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(n_slots, I, H, E);
                fire(&mut res, &mut exec, "owl_moe_expert_gemm_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pick,
                     &[LaunchVal::Ptr(p_x), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pg),
                       LaunchVal::Ptr(pgs), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(I as i32), LaunchVal::I32(H as i32),
                       LaunchVal::I32((H / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::Ptr(p_gu)]);
                fire(&mut res, &mut exec, "owl_moe_expert_gemm_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pick,
                     &[LaunchVal::Ptr(p_x), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pu),
                       LaunchVal::Ptr(pus), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(I as i32), LaunchVal::I32(H as i32),
                       LaunchVal::I32((H / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::Ptr(p_gu)]);
            }
            // silu(g)·u：[n,2I] → [n,I]
            fire(
                &mut res,
                &mut exec,
                "owl_silu_and_mul_merged_f16",
                <owl_kernels::ops::ln::SiluAndMulMergedF16 as owl_kernels::spec::KernelSpec>::SRC,
                &owl_kernels::driver::mlp::silu_and_mul_merged(
                    owl_kernels::driver::DType::F16,
                    n_slots,
                    I,
                ),
                &[
                    LaunchVal::Ptr(p_gu),
                    LaunchVal::U64(n_slots as u64),
                    LaunchVal::U64(I as u64),
                    LaunchVal::Ptr(p_act),
                ],
            );
            // down
            if mode == "decode" {
                let pdk = owl_kernels::driver::elems::moe_expert_gemv_f8w_f16(n_slots, H, I);
                fire(&mut res, &mut exec, "owl_moe_expert_gemv_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemvF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pdk,
                     &[LaunchVal::Ptr(p_act), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pd),
                       LaunchVal::Ptr(pds), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(H as i32), LaunchVal::I32(I as i32),
                       LaunchVal::I32((I / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::I32(owl_kernels::driver::elems::gemv_f8w_qsplit(I) as i32),
                       LaunchVal::Ptr(p_ye)]);
            } else {
                let pick = owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(n_slots, H, I, E);
                fire(&mut res, &mut exec, "owl_moe_expert_gemm_f8w_f16",
                     <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
                     &pick,
                     &[LaunchVal::Ptr(p_act), LaunchVal::Ptr(p_off), LaunchVal::Ptr(pd),
                       LaunchVal::Ptr(pds), LaunchVal::I32(n_slots as i32),
                       LaunchVal::I32(H as i32), LaunchVal::I32(I as i32),
                       LaunchVal::I32((I / 128) as i32), LaunchVal::I32(E as i32),
                       LaunchVal::Ptr(p_ye)]);
            }
        }
        res.stream.synchronize().expect("sync");
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        println!(
            "[moe-step] {mode:7} T={tokens:4} slots={n_slots:5}  {:.1} µs/层  ×{LAYERS} 层 = {:.2} ms",
            dt * 1e6,
            dt * 1e3 * LAYERS as f64
        );
        if mode == "decode" {
            println!(
                "[moe-step] decode 预算: {:.2} ms/token（专家段，40 层合计）",
                dt * 1e3 * LAYERS as f64
            );
        } else {
            println!(
                "[moe-step] prefill 吞吐: {:.1} ktok/s（专家段，40 层合计；{:.2} ms / {tokens} token）",
                tokens as f64 / (dt * LAYERS as f64) / 1e3,
                dt * 1e3 * LAYERS as f64
            );
        }
        drop(x);
        drop(gu);
        drop(act);
        drop(ye);
        drop(off);
    }
}
