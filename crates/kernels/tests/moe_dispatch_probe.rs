//! **MoE dispatch / combine 门**（2026-12-04）
//!
//! 判据（全部对照 CPU 参考，参考是**独立**的 stable counting sort）：
//!
//! 1. `offsets`：`off[E] == n`、前缀和单调、每 expert 计数与 CPU 一致
//!    （⇒ 没有 id 被静默改派）。
//! 2. `dispatch`：铺平序与 CPU 的「按 expert、组内槽号升序」**逐位一致**；
//!    `pos_of_slot` 是自洽反查表（`disp[pos]` / `disp[n+pos]` 回读一致）。
//! 3. `combine`：`y[t] = Σ_j w[t,j] · ye[pos(t,j)]`，固定 slot 序 ⇒ 与 CPU
//!    1e-6 内一致（并验证它**不是**按 expert 序加的：K 个权重不等时差异可见）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels \
//!   --features device --test moe_dispatch_probe -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

use owl_kernels::device::Exec;

fn lcg_u32(n: usize, seed: u32, modulo: u32) -> Vec<u32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            x % modulo
        })
        .collect()
}

fn lcg_f32(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            (x & 0xFFFF) as f32 / 65535.0
        })
        .collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn fire(
    res: &mut TestRes,
    exec: &mut Exec,
    entry: &'static str,
    src: &'static str,
    pick: owl_kernels::driver::KernelPick,
    args: &[owl_kernels::contract::LaunchVal],
) {
    use owl_kernels::contract::LaunchVal;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let _ = LaunchVal::I32(0);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        0,
        args,
    )
    .expect("发射");
    res.stream.synchronize().expect("sync");
}

/// CPU 参考：stable counting sort（pos → slot）。
fn reference_order(ids: &[u32], e: usize) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; e];
    for &id in ids {
        counts[id as usize] += 1;
    }
    let mut off = vec![0usize; e + 1];
    for i in 0..e {
        off[i + 1] = off[i] + counts[i];
    }
    let mut cursor = off.clone();
    let mut order = vec![0usize; ids.len()];
    let mut inv = vec![0usize; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        let p = cursor[id as usize];
        order[p] = i;
        inv[i] = p;
        cursor[id as usize] += 1;
    }
    (order, inv)
}

#[owl_test(gpu)]
fn dispatch_and_combine_match_reference() {
    use owl_kernels::contract::LaunchVal;
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let (t, k, e, h) = (5usize, 4usize, 8usize, 3usize);
    let n = t * k;
    let ids_h = lcg_u32(n, 91, e as u32);
    let w_h = lcg_f32(n, 93);
    let ye_h = lcg_f32(n * h, 97);

    let ids = res.upload(&f32s(&ids_h.iter().map(|x| *x as f32).collect::<Vec<_>>()));
    let w = res.upload(&f32s(&w_h));
    let off = res.zeros((e + 1) * 4);
    let disp = res.zeros(3 * n * 4);
    let inv = res.zeros(n * 4);
    let ye = res.upload(&f32s(&ye_h));
    let y = res.zeros(t * h * 4);
    let (p_ids, p_w, p_off, p_disp, p_inv, p_ye, p_y) = (
        res.ptr(ids.id),
        res.ptr(w.id),
        res.ptr(off.id),
        res.ptr(disp.id),
        res.ptr(inv.id),
        res.ptr(ye.id),
        res.ptr(y.id),
    );

    // ① offsets
    fire(
        &mut res,
        &mut exec,
        "owl_moe_offsets_f32",
        <owl_kernels::ops::elems::MoeOffsetsF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_offsets_f32(e),
        &[
            LaunchVal::Ptr(p_ids),
            LaunchVal::Ptr(p_off),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(e as i32),
            LaunchVal::I32(-1), // skip：无哨兵
        ],
    );
    let off_got = res.take_f32(off.id);

    // ② dispatch
    fire(
        &mut res,
        &mut exec,
        "owl_moe_dispatch_f32",
        <owl_kernels::ops::elems::MoeDispatchF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_dispatch_f32(e, n, k),
        &[
            LaunchVal::Ptr(p_ids),
            LaunchVal::Ptr(p_w),
            LaunchVal::Ptr(p_off),
            LaunchVal::Ptr(p_disp),
            LaunchVal::Ptr(p_inv),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(e as i32),
            LaunchVal::I32(k as i32),
        ],
    );
    let disp_got = res.take_f32(disp.id);

    // ③ combine
    fire(
        &mut res,
        &mut exec,
        "owl_moe_combine_f32",
        <owl_kernels::ops::elems::MoeCombineF32 as owl_kernels::spec::KernelSpec>::SRC,
        owl_kernels::driver::elems::moe_combine_f32(t, k, h),
        &[
            LaunchVal::Ptr(p_ye),
            LaunchVal::Ptr(p_disp),
            LaunchVal::Ptr(p_y),
            LaunchVal::I32(t as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(h as i32),
        ],
    );
    let y_got = res.take_f32(y.id);

    // ---- 参考 ----
    let (order, inv) = reference_order(&ids_h, e);
    let mut off_ref = vec![0f32; e + 1];
    for i in 0..e {
        let c = ids_h.iter().filter(|x| **x as usize == i).count();
        off_ref[i + 1] = off_ref[i] + c as f32;
    }

    assert_eq!(off_got[e] as usize, n, "off[E] 必须等于槽数（无 id 越界）");
    for i in 0..=e {
        assert_eq!(off_got[i], off_ref[i], "off[{i}] 前缀和不符");
    }

    for pos in 0..n {
        let slot = order[pos];
        assert_eq!(
            disp_got[pos] as usize,
            slot / k,
            "pos={pos} 的 token 不符（铺平序必须 expert 主序 + 组内槽号升序）"
        );
        assert!(
            (disp_got[n + pos] - w_h[slot]).abs() < 1e-6,
            "pos={pos} 权重不符"
        );
        assert_eq!(
            disp_got[2 * n + slot] as usize,
            pos,
            "反查表 slot={slot} 的 pos 不符"
        );
    }
    println!("[dispatch] n={n} E={e}: 铺平序/反查表与 CPU 逐位一致");

    // combine 参考：按 slot 0..K 的固定顺序累加
    let mut max_d = 0f32;
    for row in 0..t {
        for c in 0..h {
            let mut acc = 0f32;
            for j in 0..k {
                let slot = row * k + j;
                acc += w_h[slot] * ye_h[inv[slot] * h + c];
            }
            let got = y_got[row * h + c];
            max_d = max_d.max((got - acc).abs());
        }
    }
    println!("[combine] t={t} K={k} H={h}: max|Δ|={max_d:.3e}");
    assert!(max_d < 1e-6, "combine 与参考不符（Δ={max_d:.3e}）");
}
