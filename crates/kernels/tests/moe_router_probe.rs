//! **MoE router 门**（2026-12-04）：softmax → stable top-k → renormalize。
//!
//! 判据（与 HF/vLLM 的 `topk(softmax(logits))` 口径对拍）：
//!
//! 1. **稳态门**：T=7 / E=256 / K=8 —— ids 逐个相等、权重 1e-6 内；
//!    `norm_topk=1` 时权重和 = 1。
//! 2. **同值门**：人为造两个 `logit` 完全相等的 expert ⇒ **小索引排前**
//!    （torch.topk 的稳定口径；也是"不静默换 expert"的最小证据）。
//! 3. **不归一档**：`norm_topk=0` ⇒ 权重 = `p_j / Σ_all p`（分母是全词表）。
//!
//! 跑法：
//! `OWL_TEST_DEVICE=41:00.0 GDN_TRITON_BUILD=0 cargo test -p owl-kernels \
//!   --features device --test moe_router_probe -- --test-threads=1 --nocapture`

#![cfg(feature = "device")]

mod fi_support;
use fi_support::TestRes;
use owl_macros::owl_test;

use owl_kernels::device::Exec;

fn lcg_f32(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = seed
                .wrapping_mul(0x9E37_79B9)
                .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B));
            (((x & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// CPU 参考：softmax → 按 (值降序, 索引升序) 取前 K → 归一或全词表分母。
fn reference(logits: &[f32], t: usize, e: usize, k: usize, norm: bool) -> Vec<f32> {
    let n = t * k;
    let mut out = vec![0f32; 2 * n];
    for r in 0..t {
        let row = &logits[r * e..(r + 1) * e];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
        let total: f32 = p.iter().sum();
        let mut idx: Vec<usize> = (0..e).collect();
        idx.sort_by(|&a, &b| {
            p[b].partial_cmp(&p[a]).expect("finite").then(a.cmp(&b)) // 同值取小索引
        });
        let denom = if norm {
            idx[..k].iter().map(|&i| p[i]).sum::<f32>()
        } else {
            total
        };
        for j in 0..k {
            out[r * k + j] = p[idx[j]] / denom;
            out[n + r * k + j] = idx[j] as f32;
        }
    }
    out
}

fn fire(
    res: &mut TestRes,
    exec: &mut Exec,
    t: usize,
    e: usize,
    k: usize,
    norm: bool,
    ptrs: [u64; 2],
) {
    use owl_kernels::contract::LaunchVal;
    let entry = "owl_moe_router_f32";
    let src = <owl_kernels::ops::elems::MoeRouterF32 as owl_kernels::spec::KernelSpec>::SRC;
    let f = exec
        .load_aot(
            res,
            src,
            entry,
            owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        )
        .expect("资产装载");
    let pick = owl_kernels::driver::elems::moe_router_f32(t, e, k);
    exec.launch(
        res,
        owl_kernels::contract::OpId(owl_kernels::spec::NATIVE),
        &f,
        entry,
        pick.shape.grid,
        pick.shape.block,
        0,
        &[
            LaunchVal::Ptr(ptrs[0]),
            LaunchVal::Ptr(ptrs[1]),
            LaunchVal::I32(t as i32),
            LaunchVal::I32(e as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(if norm { 1 } else { 0 }),
        ],
    )
    .expect("发射");
    res.stream.synchronize().expect("sync");
}

/// 门 1 + 3：ids 逐个相等、权重容差、归一和不变量（两种 norm 档）。
#[owl_test(gpu)]
fn router_matches_cpu_reference() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let (t, e, k) = (7usize, 256usize, 8usize);
    let logits = lcg_f32(t * e, 71, 3.0);

    for norm in [true, false] {
        let lg = res.upload(&f32s(&logits));
        let out = res.zeros(2 * t * k * 4);
        let (pl, po) = (res.ptr(lg.id), res.ptr(out.id));
        fire(&mut res, &mut exec, t, e, k, norm, [pl, po]);
        let got = res.take_f32(out.id);
        let want = reference(&logits, t, e, k, norm);

        let mut max_w = 0f32;
        let n = t * k;
        for r in 0..t {
            let mut row_sum = 0f32;
            for j in 0..k {
                let g_id = got[n + r * k + j];
                let w_id = want[n + r * k + j];
                assert_eq!(
                    g_id as usize, w_id as usize,
                    "r={r} j={j} 的 expert 下标不符（norm={norm}）"
                );
                let dw = (got[r * k + j] - want[r * k + j]).abs();
                max_w = max_w.max(dw);
                row_sum += got[r * k + j];
            }
            if norm {
                assert!(
                    (row_sum - 1.0).abs() < 1e-5,
                    "norm_topk=1 时每行权重和必须为 1，得 {row_sum}"
                );
            }
        }
        println!("[router] norm={norm}: ids 全等，max|Δw|={max_w:.3e}");
        assert!(max_w < 1e-6, "权重误差 {max_w:.3e} 超门");
    }
}

/// 门 2：同值 ⇒ 小索引排前（不静默换 expert）。
#[owl_test(gpu)]
fn router_ties_break_by_smaller_index() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let (t, e, k) = (1usize, 256usize, 8usize);
    let mut logits = lcg_f32(t * e, 73, 1.0);
    // expert 3 与 expert 5 完全相等，且都是全场最大值 ⇒ 必须按 3,5 排序。
    logits[3] = 7.5;
    logits[5] = 7.5;
    for v in logits.iter_mut() {
        *v = v.min(6.0);
    }
    logits[3] = 7.5;
    logits[5] = 7.5;

    let lg = res.upload(&f32s(&logits));
    let out = res.zeros(2 * t * k * 4);
    let (pl, po) = (res.ptr(lg.id), res.ptr(out.id));
    fire(&mut res, &mut exec, t, e, k, true, [pl, po]);
    let got = res.take_f32(out.id);

    let ids: Vec<usize> = (0..k).map(|j| got[t * k + j] as usize).collect();
    println!("[router] tie ids = {ids:?}");
    assert_eq!(ids[0], 3, "同值时必须取小索引 3");
    assert_eq!(ids[1], 5, "次名次才是 5");
    assert!((got[0] - got[1]).abs() < 1e-9, "同值两项的归一权重必须相等");
}
