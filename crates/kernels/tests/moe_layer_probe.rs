//! **整层 MoE 端到端门**（2026-12-04 深夜）
//!
//! 把 MoE 的六个环节按生产顺序串起来，对照**同一个 CPU 参考**：
//!
//! ```text
//! logits [T,E] ──router──▶ ids/w [T,2K]
//!        ──offsets──▶ off [E+1] ──dispatch──▶ disp [3n]
//!        ──gather(embed_f16)──▶ xe [n,H]
//!        ──expert GEMM(bank gate|up)──▶ gu [n,2I]
//!        ──silu_and_mul_merged──▶ a [n,I]
//!        ──expert GEMM(bank down)──▶ ye [n,H]
//!        ──combine──▶ y [T,H]
//! ```
//!
//! 与 §8 的「MoE 门」对应：route/dispatch/combine/专家 GEMM 各自的门已在
//! 别的测试文件；本门只证明**串起来**仍然对得上（含 f16 落盘的舍入）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels \
//!   --features device --test moe_layer_probe -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use owl_kernels::contract::LaunchVal;
use owl_kernels::device::Exec;

const H: usize = 256; // hidden
const I: usize = 128; // moe intermediate
const E: usize = 8; // experts
const T: usize = 4; // tokens
const K: usize = 2; // top-k
const N: usize = T * K; // dispatch 槽数

fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as f32;
    if e == 0 {
        sign * (m / 8.0) * 2f32.powi(-6)
    } else if e == 15 && (b & 0x7) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

fn lcg_f8(n: usize, seed: u32) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            let pick = (x >> 24) % 100;
            let sign = ((x >> 16) & 1) as u8;
            let mut m = ((x >> 8) & 0x7) as u8;
            let e = if pick < 85 {
                4 + ((x >> 4) % 8) as u8
            } else if pick < 95 {
                0
            } else {
                15
            };
            if e == 15 && m == 7 {
                m = 6; // e4m3 的 NaN 不能进 fixture
            }
            (sign << 7) | (e << 3) | m
        })
        .collect()
}

fn lcg_f16(n: usize, seed: u32, amp: f32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            half::f16::from_f32(((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0 * amp).to_bits()
        })
        .collect()
}

fn lcg_f32(n: usize, seed: u32, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            ((x & 0xFFFF) as f32 / 65535.0 - 0.5) * 2.0 * amp
        })
        .collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// 每个 expert 的 (r-block, k-block) 都不同 ⇒ expert 偏移取错必被抓住。
fn bank_scales(slots: usize, nkb: usize, seed: f32) -> Vec<f32> {
    let mut v = Vec::with_capacity(slots * nkb);
    for s in 0..slots {
        for kb in 0..nkb {
            v.push(0.0012 * (1.0 + seed * s as f32 + 0.13 * kb as f32));
        }
    }
    v
}

fn fire(
    res: &mut TestRes,
    exec: &mut Exec,
    entry: &'static str,
    src: &'static str,
    pick: owl_kernels::driver::KernelPick,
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
    res.stream.synchronize().expect("sync");
}

/// CPU 参考：router → dispatch → 逐槽两段 GEMM → combine。
#[allow(clippy::too_many_arguments)]
fn reference(
    logits: &[f32],
    x: &[u16],
    gu_w: &[u8],
    gu_s: &[f32],
    d_w: &[u8],
    d_s: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    // ① router（stable top-k：值降序，同值小索引）
    let mut w_out = vec![0f32; T * K];
    let mut ids_out = vec![0usize; T * K];
    for t in 0..T {
        let row = &logits[t * E..(t + 1) * E];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
        let mut idx: Vec<usize> = (0..E).collect();
        idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).expect("finite").then(a.cmp(&b)));
        let denom: f32 = idx[..K].iter().map(|&i| p[i]).sum();
        for j in 0..K {
            ids_out[t * K + j] = idx[j];
            w_out[t * K + j] = p[idx[j]] / denom;
        }
    }
    // ② dispatch（按 expert 稳定分组：组内槽号升序）
    let mut off = vec![0usize; E + 1];
    for &id in &ids_out {
        off[id + 1] += 1;
    }
    for e in 0..E {
        off[e + 1] += off[e];
    }
    let mut cursor = off.clone();
    let mut order = [0usize; N]; // pos → slot
    let mut pos_of = [0usize; N]; // slot → pos
    for slot in 0..N {
        let p = cursor[ids_out[slot]];
        order[p] = slot;
        pos_of[slot] = p;
        cursor[ids_out[slot]] += 1;
    }
    // ③ 逐槽：gate|up GEMM → silu(g)*u → down GEMM
    let mut ye = vec![0f32; N * H];
    for pos in 0..N {
        let token = order[pos] / K;
        // expert = 满足 off[e] <= pos < off[e+1]
        let mut e = 0;
        while e + 1 < E && off[e + 1] <= pos {
            e += 1;
        }
        let mut gu = vec![0f32; 2 * I];
        for (r, slot) in gu.iter_mut().enumerate() {
            let bank_row = e * 2 * I + r;
            let mut acc = 0f32;
            for k in 0..H {
                let wv = e4m3_to_f32(gu_w[bank_row * H + k])
                    * gu_s[(bank_row / 128) * (H / 128) + k / 128];
                acc += wv * f16_to_f32(x[token * H + k]);
            }
            *slot = acc;
        }
        let mut a = vec![0f32; I];
        for r in 0..I {
            let g = gu[r];
            a[r] = (g / (1.0 + (-g).exp())) * gu[I + r];
        }
        for r in 0..H {
            let bank_row = e * H + r;
            let mut acc = 0f32;
            for k in 0..I {
                let wv = e4m3_to_f32(d_w[bank_row * I + k]) * d_s[(bank_row / 128) * (I / 128)];
                acc += wv * a[k];
            }
            ye[pos * H + r] = acc;
        }
    }
    // ④ combine：按 slot 0..K-1 固定序
    let mut y = vec![0f32; T * H];
    for t in 0..T {
        for c in 0..H {
            let mut acc = 0f32;
            for j in 0..K {
                let slot = t * K + j;
                acc += w_out[slot] * ye[pos_of[slot] * H + c];
            }
            y[t * H + c] = acc;
        }
    }
    (y, w_out, ids_out.iter().map(|v| *v as f32).collect())
}

#[owl_test(gpu)]
fn moe_layer_end_to_end_matches_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let logits_h = lcg_f32(T * E, 211, 3.0);
    let x_h = lcg_f16(T * H, 213, 1.0);
    let gu_w_h = lcg_f8(E * 2 * I * H, 217);
    let d_w_h = lcg_f8(E * H * I, 219);
    let gu_s_h = bank_scales(E * 2 * I / 128, H / 128, 0.07);
    let d_s_h = bank_scales(E * H / 128, I / 128, 0.11);

    let logits = res.upload(&f32s(&logits_h));
    let x = res.upload(&f16s(&x_h));
    let gu_w = res.upload(&gu_w_h);
    let gu_s = res.upload(&f32s(&gu_s_h));
    let d_w = res.upload(&d_w_h);
    let d_s = res.upload(&f32s(&d_s_h));

    let rw = res.zeros(2 * N * 4); // router: [2, T*K] f32（平面：权重区 ‖ 下标区）
    let off = res.zeros((E + 1) * 4);
    let disp = res.zeros(3 * N * 4);
    let inv = res.zeros(N * 4);
    let xe = res.zeros(N * H * 2);
    let gu = res.zeros(N * 2 * I * 2);
    let act = res.zeros(N * I * 2);
    let ye = res.zeros(N * H * 2);
    let y = res.zeros(T * H * 2);

    let p = |res: &TestRes, n: u64| res.ptr(n);
    let (p_logits, p_rw, p_off, p_disp, p_inv, p_x, p_xe, p_gu, p_act, p_ye, p_y) = (
        p(&res, logits.id),
        p(&res, rw.id),
        p(&res, off.id),
        p(&res, disp.id),
        p(&res, inv.id),
        p(&res, x.id),
        p(&res, xe.id),
        p(&res, gu.id),
        p(&res, act.id),
        p(&res, ye.id),
        p(&res, y.id),
    );
    let (p_guw, p_gus, p_dw, p_ds) = (
        p(&res, gu_w.id),
        p(&res, gu_s.id),
        p(&res, d_w.id),
        p(&res, d_s.id),
    );

    // ① router
    fire(
        &mut res,
        &mut exec,
        "owl_moe_router_f32",
        <owl_kernels::ops::elems::MoeRouterF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_router_f32(T, E, K),
        &[
            LaunchVal::Ptr(p_logits),
            LaunchVal::Ptr(p_rw),
            LaunchVal::I32(T as i32),
            LaunchVal::I32(E as i32),
            LaunchVal::I32(K as i32),
            LaunchVal::I32(1),
        ],
    );
    // ② offsets（ids 在半区：+T*K）
    fire(
        &mut res,
        &mut exec,
        "owl_moe_offsets_f32",
        <owl_kernels::ops::elems::MoeOffsetsF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_offsets_f32(E),
        &[
            LaunchVal::Ptr(p_rw + (N * 4) as u64),
            LaunchVal::Ptr(p_off),
            LaunchVal::I32(N as i32),
            LaunchVal::I32(E as i32),
            LaunchVal::I32(-1), // skip：无哨兵
        ],
    );
    // ③ dispatch
    fire(
        &mut res,
        &mut exec,
        "owl_moe_dispatch_f32",
        <owl_kernels::ops::elems::MoeDispatchF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_dispatch_f32(E, N, K),
        &[
            LaunchVal::Ptr(p_rw + (N * 4) as u64),
            LaunchVal::Ptr(p_rw),
            LaunchVal::Ptr(p_off),
            LaunchVal::Ptr(p_disp),
            LaunchVal::Ptr(p_inv),
            LaunchVal::I32(N as i32),
            LaunchVal::I32(E as i32),
            LaunchVal::I32(K as i32),
        ],
    );
    // ④ gather：x 行按 disp[0..n]（token 号）重排
    fire(
        &mut res,
        &mut exec,
        "owl_embed_f16",
        <owl_kernels::ops::elems::EmbedF16 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::embed(owl_kernels::driver::DType::F16, N),
        &[
            LaunchVal::Ptr(p_x),
            LaunchVal::Ptr(p_disp),
            LaunchVal::U64(H as u64),
            LaunchVal::Ptr(p_xe),
        ],
    );
    // ⑤ gate|up grouped GEMM
    fire(
        &mut res,
        &mut exec,
        "owl_moe_expert_gemm_f8w_f16",
        <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(N, 2 * I, H, E),
        &[
            LaunchVal::Ptr(p_xe),
            LaunchVal::Ptr(p_off),
            LaunchVal::Ptr(p_guw),
            LaunchVal::Ptr(p_gus),
            LaunchVal::I32(N as i32),
            LaunchVal::I32((2 * I) as i32),
            LaunchVal::I32(H as i32),
            LaunchVal::I32((H / 128) as i32),
            LaunchVal::I32(E as i32),
            LaunchVal::Ptr(p_gu),
        ],
    );
    // ⑥ silu(gate) * up
    fire(
        &mut res,
        &mut exec,
        "owl_silu_and_mul_merged_f16",
        <owl_kernels::ops::ln::SiluAndMulMergedF16 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::mlp::silu_and_mul_merged(owl_kernels::driver::DType::F16, N, I),
        &[
            LaunchVal::Ptr(p_gu),
            LaunchVal::U64(N as u64),
            LaunchVal::U64(I as u64),
            LaunchVal::Ptr(p_act),
        ],
    );
    // ⑦ down grouped GEMM
    fire(
        &mut res,
        &mut exec,
        "owl_moe_expert_gemm_f8w_f16",
        <owl_kernels::ops::elems::MoeExpertGemmF8wF16 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_expert_gemm_f8w_f16(N, H, I, E),
        &[
            LaunchVal::Ptr(p_act),
            LaunchVal::Ptr(p_off),
            LaunchVal::Ptr(p_dw),
            LaunchVal::Ptr(p_ds),
            LaunchVal::I32(N as i32),
            LaunchVal::I32(H as i32),
            LaunchVal::I32(I as i32),
            LaunchVal::I32((I / 128) as i32),
            LaunchVal::I32(E as i32),
            LaunchVal::Ptr(p_ye),
        ],
    );
    // ⑧ combine
    fire(
        &mut res,
        &mut exec,
        "owl_moe_combine_f16",
        <owl_kernels::ops::elems::MoeCombineF16 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_combine_f16(T, K, H),
        &[
            LaunchVal::Ptr(p_ye),
            LaunchVal::Ptr(p_disp),
            LaunchVal::Ptr(p_y),
            LaunchVal::I32(T as i32),
            LaunchVal::I32(K as i32),
            LaunchVal::I32(H as i32),
        ],
    );

    let got = res.take_u16(y.id);
    let (want, w_ref, ids_ref) = reference(&logits_h, &x_h, &gu_w_h, &gu_s_h, &d_w_h, &d_s_h);
    let rw_got = res.take_f32(rw.id);
    for t in 0..T {
        for j in 0..K {
            assert_eq!(
                rw_got[N + t * K + j] as usize,
                ids_ref[t * K + j] as usize,
                "router ids 不符"
            );
            assert!((rw_got[t * K + j] - w_ref[t * K + j]).abs() < 1e-6);
        }
    }
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for (g, w) in got.iter().zip(&want) {
        max_ref = max_ref.max(w.abs());
        max_diff = max_diff.max((f16_to_f32(*g) - w).abs());
    }
    let rel = max_diff / max_ref.max(1e-30);
    println!(
        "[moe-layer] T={T} K={K} E={E} H={H} I={I}: max|ref|={max_ref:.4e} \
         max|Δ|={max_diff:.4e} rel={rel:.3e}"
    );
    assert!(
        rel < 5e-3,
        "整层 MoE 相对误差 {rel:.3e} 超门（两段 GEMM 各 ~5e-4）"
    );
}
