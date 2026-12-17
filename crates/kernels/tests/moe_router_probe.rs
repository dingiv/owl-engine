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
            LaunchVal::I32(e as i32), // lstride = e（连续档）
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

/// **算子级计时**（2026-12-10）：router+sg 合流 vs 两发 `matmul_nt`。
///
/// 服务端 decode 是 CUDA graph 回放 ⇒ host 发射税≈0，只有设备侧每节点
/// 1~2µs；这一刀赚不赚必须在设备上直接量：裸发射 N 次 + 一次 sync。
#[owl_test(gpu)]
fn router_sg_launch_cost() {
    use owl_kernels::contract::OpId;
    use owl_kernels::spec::NATIVE;
    let (t, e, k) = (1usize, 256usize, 2048usize);
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let x = res.upload(&f32s(&lcg_f32(t * k, 7, 1.0)));
    let w = res.upload(&f32s(&lcg_f32(e * k, 11, 0.1)));
    let w_sg = res.upload(&f32s(&lcg_f32(k, 13, 0.1)));
    let out = res.upload(&vec![0u8; t * (e + 1) * 4]);
    let (px, pw, pwsg, pout) = (
        res.ptr(x.id),
        res.ptr(w.id),
        res.ptr(w_sg.id),
        res.ptr(out.id),
    );

    let f_router = exec
        .load_aot(
            &mut res,
            <owl_kernels::ops::elems::MoeRouterF32 as owl_kernels::spec::KernelSpec>::SRC,
            "owl_moe_router_f32",
            OpId(NATIVE),
        )
        .expect("router 资产");
    let f_mm = exec
        .load_aot(
            &mut res,
            <owl_kernels::ops::elems::MatmulNtF32 as owl_kernels::spec::KernelSpec>::SRC,
            "owl_matmul_nt_f32",
            OpId(NATIVE),
        )
        .expect("mm 资产");
    let f_fused = exec
        .load_aot(
            &mut res,
            <owl_kernels::ops::elems::RouterSgLogitsF32 as owl_kernels::spec::KernelSpec>::SRC,
            "owl_moe_router_sg_f32",
            OpId(NATIVE),
        )
        .expect("fused 资产");

    let pick_r = owl_kernels::driver::elems::moe_router_f32(t, e, 8);
    let pick_f = owl_kernels::driver::elems::router_sg_logits_f32(t, k, e);

    #[allow(clippy::too_many_arguments)] // 探针发射参数显式展开
    fn fire_router(
        res: &mut TestRes,
        exec: &mut Exec,
        f: &std::sync::Arc<cudarc::driver::CudaFunction>,
        g: (u32, u32, u32),
        b: (u32, u32, u32),
        px: u64,
        pout: u64,
        t: i32,
        e: i32,
    ) {
        use owl_kernels::contract::{LaunchVal, OpId};
        use owl_kernels::spec::NATIVE;
        exec.launch(
            res,
            OpId(NATIVE),
            f,
            "owl_moe_router_f32",
            g,
            b,
            0,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(pout),
                LaunchVal::I32(t),
                LaunchVal::I32(e),
                LaunchVal::I32(e),
                LaunchVal::I32(8),
                LaunchVal::I32(1),
            ],
        )
        .expect("发射");
    }
    #[allow(clippy::too_many_arguments)] // 探针发射参数显式展开
    fn fire_mm(
        res: &mut TestRes,
        exec: &mut Exec,
        f: &std::sync::Arc<cudarc::driver::CudaFunction>,
        px: u64,
        pw: u64,
        pout: u64,
        t: i32,
        k: i32,
        n: i32,
    ) {
        use owl_kernels::contract::{LaunchVal, OpId};
        use owl_kernels::spec::NATIVE;
        let grid = ((n as u32).div_ceil(8), t as u32, 1);
        exec.launch(
            res,
            OpId(NATIVE),
            f,
            "owl_matmul_nt_f32",
            grid,
            (256, 1, 1),
            0,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(pout),
                LaunchVal::I32(t),
                LaunchVal::I32(k),
                LaunchVal::I32(n),
            ],
        )
        .expect("发射");
    }
    #[allow(clippy::too_many_arguments)] // 探针发射参数显式展开
    fn fire_fused(
        res: &mut TestRes,
        exec: &mut Exec,
        f: &std::sync::Arc<cudarc::driver::CudaFunction>,
        g: (u32, u32, u32),
        b: (u32, u32, u32),
        px: u64,
        pw: u64,
        pwsg: u64,
        pout: u64,
        t: i32,
        k: i32,
        e: i32,
    ) {
        use owl_kernels::contract::{LaunchVal, OpId};
        use owl_kernels::spec::NATIVE;
        exec.launch(
            res,
            OpId(NATIVE),
            f,
            "owl_moe_router_sg_f32",
            g,
            b,
            0,
            &[
                LaunchVal::Ptr(px),
                LaunchVal::Ptr(pw),
                LaunchVal::Ptr(pwsg),
                LaunchVal::Ptr(pout),
                LaunchVal::I32(t),
                LaunchVal::I32(k),
                LaunchVal::I32(e),
            ],
        )
        .expect("发射");
    }

    const N: usize = 400;
    let bench = |name: &str, res: &mut TestRes, exec: &mut Exec, which: u8| -> f64 {
        let once = |res: &mut TestRes, exec: &mut Exec| match which {
            0 => fire_router(
                res,
                exec,
                &f_router,
                pick_r.shape.grid,
                pick_r.shape.block,
                px,
                pout,
                t as i32,
                e as i32,
            ),
            1 => fire_mm(res, exec, &f_mm, px, pwsg, pout, t as i32, k as i32, 1),
            2 => fire_fused(
                res,
                exec,
                &f_fused,
                pick_f.shape.grid,
                pick_f.shape.block,
                px,
                pw,
                pwsg,
                pout,
                t as i32,
                k as i32,
                e as i32,
            ),
            3 => fire_mm(res, exec, &f_mm, px, pw, pout, t as i32, k as i32, e as i32),
            _ => unreachable!(),
        };
        for _ in 0..20 {
            once(res, exec);
        }
        res.stream.synchronize().expect("sync");
        let t0 = std::time::Instant::now();
        for _ in 0..N {
            once(res, exec);
        }
        res.stream.synchronize().expect("sync");
        let us = t0.elapsed().as_secs_f64() * 1e6 / N as f64;
        println!("[router-cost] {name}: {us:.2} µs/发（{N} 发均值）");
        us
    };
    let a = bench("router logits matmul(n=256)", &mut res, &mut exec, 3);
    let b = bench("sg matmul(n=1)", &mut res, &mut exec, 1);
    let r = bench("route softmax+topk", &mut res, &mut exec, 0);
    let d = bench("合流 logits(n=257)", &mut res, &mut exec, 2);
    println!("[router-cost] 两发 logits={:.2} µs vs 合流={:.2} µs ⇒ {:+.2} µs/层 / {:+.1}%（route 另计 {:.2} µs）", a + b, d, a + b - d, ((a + b) / d - 1.0) * 100.0, r);
}

/// **重复发射门（2026-12-16，A6 回归）**：同输入连发 N 次必须**逐位相同**。
///
/// 为什么需要：② 把 `red[]`（求 max 的归约暂存）**复用**成 p_total 的归约
/// 暂存。缺一条屏障时，某个晚到的 warp 会读到已经变成 `p_total`（10~300 量级）
/// 的 `red[0]` 当 `row_max` ⇒ 它负责的 32 个 expert 的 `exp(logit - p_total)`
/// 下溢成 0 ⇒ 该 token 的 top-k **换人**（重归一化后 8 个权重整体偏移、
/// 专家计数 ±1、routed 输出整行错）。生产症状 = A6：一轮 prefill 里
/// 「单层单 token」的 logits 漂 0.1~1.0，且每次 prefill 抽一次。
///
/// 形状取生产 prefill（T=704 / E=256 / K=8）；命中率靠条数堆（200 发）。
/// 这条门的意义：`DETERMINISM: Deterministic` 是声明，这里把它**验**一次。
#[owl_test(gpu)]
fn router_repeat_launches_identical() {
    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();

    let (t, e, k) = (704usize, 256usize, 8usize);
    let logits = lcg_f32(t * e, 79, 4.0);
    let lg = res.upload(&f32s(&logits));
    let out = res.zeros(2 * t * k * 4);
    let (pl, po) = (res.ptr(lg.id), res.ptr(out.id));

    let mut base: Option<Vec<f32>> = None;
    for it in 0..200 {
        fire(&mut res, &mut exec, t, e, k, true, [pl, po]);
        let got = res.take_f32(out.id);
        match &base {
            None => base = Some(got),
            Some(b) => {
                if b != &got {
                    let n = t * k;
                    let ids: Vec<usize> = (0..n).filter(|&i| b[n + i] != got[n + i]).collect();
                    panic!(
                        "第 {it} 次发射与首次不逐位相同（换人的 entry={:?}；\
                         说明 router 的归约/选择仍依赖线程调度）",
                        &ids[..ids.len().min(8)]
                    );
                }
            }
        }
    }
    println!("[router] 200 发逐位相同（T={t} E={e} K={k}）");
}
