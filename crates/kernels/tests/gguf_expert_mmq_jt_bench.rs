//! **GGUF 专家 MMA（列内循环版 P7）单算子台子**（2026-12-13 W14）
//!
//! 为什么要有：nsys 设备账里专家段 = 122 ms / 422 ms（29%，头号），但生产
//! 数字把「权重流」「dispatch 间接」「空槽」混在一起，说不了它离带宽地板多远。
//! 本台子把**生产形状**钉死在 harness 里，给出 µs/发 + **有效权重带宽 GB/s**
//! + 等效 TFLOPS，并扫 entries（= chunk 大小）与 J 档，回答三个问题：
//!
//! ① 每发到底流了多少权重字节（= `slots × rows × row_bytes`，每 chunk 把整库
//! 过一遍），有效带宽是多少？（4080 SUPER 峰值 736 GB/s）
//! ② 代价随 entries 怎么变？——若 J 覆盖全部行，**权重流不变、mma 增**；
//! 若几乎不变 ⇒ 瓶颈在权重装载路径而非计算（那就该找 128 行 × k 的
//! 装载效率，而不是 "单 CTA 双 tile 共享 A"）。
//! ③ ncu 挂上去看 DRAM% / occupancy / stall（本 bench 的每发都自己退出，
//! 可以安全 profile：`--launch-skip 4 --launch-count 1`）。
//!
//! 形状（Qwen4-35B-A3B UD-IQ4_XS）：
//!   - gate / up：IQ4_XS `rows=512`（intermediate）`k=2048`（hidden）
//!   - down     ：Q4_K   `rows=2048`（hidden）      `k=512`（intermediate）
//!   - slots = 256（K = E 全驻留），entries = 8 × tokens
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=3 \
//!   cargo test --release -p owl-kernels --features device,arch-sm89 \
//!   --test gguf_expert_mmq_jt_bench -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "device")]

mod fi_support;
use fi_support::time_us_amortized_reps;

use fi_support::TestRes;
use owl_kernels::contract::{LaunchVal, OpId};
use owl_kernels::device::Exec;
use owl_kernels::spec::KernelSpec;

const QK: usize = 256;
const SLOTS: usize = 256;

/// GGML 块字节（`gguf.cuh` 的 block 结构体 size）
const BYTES_Q4K: usize = 144;
const BYTES_IQ4XS: usize = 136;
/// 4080 SUPER HBM 峰值（GB/s，用于口径对照）
const HBM_PEAK_4080: f64 = 736.0;

fn row_bytes(k: usize, blk: usize) -> usize {
    k / QK * blk
}

/// 均匀专家负载：每个槽 `est = entries / slots` 行。
fn uniform_bounds(entries: usize, slots: usize) -> Vec<u32> {
    let est = entries / slots;
    (0..=slots).map(|i| (i * est) as u32).collect()
}

/// **真实 router 的偏斜**（2026-12-13 W14）：top-8 路由下每专家计数 ≈ 二项分布
/// （均值 `entries/slots`、std≈√(mean·(1-8/slots))）。偏斜的要害不是"多算"，而是
/// **热专家的列窗越过 J ⇒ 多一次 jt 迭代 ⇒ 该专家的权重 tile 被重读一遍**。
/// 本函数按正态抖动造 count（确定性 LCG），返回 (bounds, 期望流量倍数)。
fn skewed_bounds(entries: usize, slots: usize) -> (Vec<u32>, f64, usize) {
    let mean = entries / slots;
    let sd = ((mean as f64) * (1.0 - 8.0 / slots as f64)).sqrt();
    let mut s: u64 = 0x20261213;
    let mut counts: Vec<usize> = (0..slots)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f64) / ((1u64 << 31) as f64); // [0,1)
                                                                // 三点近似正态（省得引 rand_distr）：u1+u2+u3-1.5 ⇒ 均值 0、var 0.25
            let z = (u - 0.5) * 3.4641;
            (mean as f64 + z * sd).max(0.0).round() as usize
        })
        .collect();
    // 归一到 entries（保持分布形状）
    let tot: usize = counts.iter().sum();
    for c in counts.iter_mut() {
        *c = (*c * entries) / tot.max(1);
    }
    let mut acc = 0u32;
    let mut bounds = vec![0u32];
    let mut tiles = 0usize;
    let mut j_ref = 0usize;
    for &c in &counts {
        acc += c as u32;
        bounds.push(acc);
    }
    // tiles / j_ref 由调用方按所选 J 计算
    let _ = (&mut tiles, &mut j_ref);
    let maxc = *counts.iter().max().unwrap();
    (bounds, 0.0, maxc)
}

#[allow(clippy::too_many_arguments)]
fn bench_case<T: KernelSpec>(
    res: &mut TestRes,
    exec: &mut Exec,
    tag: &str,
    ty: owl_kernels::family::gguf::GgmlTy,
    rows: usize,
    k: usize,
    blk: usize,
    entries: usize,
    iters: usize,
    bounds_host: &[u32],
    j_override: Option<usize>,
) {
    use owl_kernels::family::gguf as famg;
    let j = j_override.unwrap_or_else(|| famg::expert_mmq_jt_j(entries, SLOTS));
    let m_pad = famg::expert_mmq_m_pad(entries, j);
    let pick = owl_kernels::driver::gguf::expert_mmq_jt(ty, rows, m_pad, SLOTS, j);
    assert_eq!(pick.name, T::ENTRY, "{tag}: J={j} 走错实例");
    let f = exec
        .load_aot(res, T::SRC, T::ENTRY, OpId(owl_kernels::spec::NATIVE))
        .expect("资产装载");

    let rb = row_bytes(k, blk);
    // 权重槽 bank：slots × rows 行 × row_bytes（生产 = 整库驻留；这里只占实际字节）
    let bank = res.zeros(SLOTS * rows * rb);
    // 激活 q8_1_mmq：每 32 元素 36 B（d/s 两个 half + 32 int8）
    let xq = res.zeros(k / 32 * m_pad * 36);
    let bounds = res.upload(&by_u32(bounds_host));
    let ids_host: Vec<u32> = (0..m_pad as u32).collect();
    let ids = res.upload(&by_u32(&ids_host));
    let out = res.zeros(m_pad * rows * 2);

    let (bank_p, xq_p, bounds_p, ids_p, out_p) = (
        res.ptr(bank.id),
        res.ptr(xq.id),
        res.ptr(bounds.id),
        res.ptr(ids.id),
        res.ptr(out.id),
    );
    let vals = [
        LaunchVal::Ptr(bank_p),
        LaunchVal::Ptr(xq_p),
        LaunchVal::Ptr(bounds_p),
        LaunchVal::Ptr(ids_p),
        LaunchVal::Ptr(out_p),
        LaunchVal::I32(SLOTS as i32),
        LaunchVal::I32(rows as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(m_pad as i32),
    ];
    let shape = pick.shape;
    let name = T::ENTRY;
    let stream = res.stream.clone();
    let us = time_us_amortized_reps(&stream, 5, iters, || {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f,
            name,
            shape.grid,
            shape.block,
            shape.smem,
            &vals,
        )
        .expect("发射");
    });

    // 口径：每发流过的权重字节（占满 256 槽）= 整库一层的 gate（或 up/down）
    // **实际权重流倍数** = Σ_z ceil(count_z / J) / slots：jt 循环每多跑一轮，
    // 该专家的权重 tile 就重读一遍（本核的结构性税）。
    let tiles: usize = window_bounds(bounds_host)
        .map(|c| (c as usize).div_ceil(j))
        .sum();
    let wbytes = (tiles * rows * rb) as f64;
    let wbytes_min = (SLOTS * rows * rb) as f64;
    let gbs = wbytes / (us * 1e3);
    let flops = 2.0 * (entries as f64) * (rows as f64) * (k as f64);
    let tflops = flops / (us * 1e3) / 1e3;
    println!(
        "[mmq-jt] {tag:<22} rows={rows:<5} k={k:<5} entries={entries:<6} j={j:<4} m_pad={m_pad:<6} \
         tiles={:<4} | {us:>8.1} µs | {:>6.1} GB/s ({:>4.0}% peak) | {tflops:>5.1} TFLOPS | 理想@peak {:.1} µs",
        tiles,
        gbs,
        100.0 * gbs / HBM_PEAK_4080,
        wbytes_min / (HBM_PEAK_4080 * 1e9) * 1e6,
    );
}

/// 逐槽计数 = bounds 差分（与核里的 col_diff 同口径）
fn window_bounds(bounds: &[u32]) -> impl Iterator<Item = u32> + '_ {
    bounds.windows(2).map(|w| w[1].saturating_sub(w[0]))
}

/// **P8 多 J 分档**（核内选 72/136/208）—— 与 P7 单 J 同输入对照。
#[allow(clippy::too_many_arguments)]
fn bench_jtb<T: KernelSpec>(
    res: &mut TestRes,
    exec: &mut Exec,
    tag: &str,
    ty: owl_kernels::family::gguf::GgmlTy,
    rows: usize,
    k: usize,
    blk: usize,
    entries: usize,
    iters: usize,
    bounds_host: &[u32],
) {
    use owl_kernels::family::gguf as famg;
    let m_pad = famg::expert_mmq_m_pad(entries, famg::EXPERT_MMQ_JTB_J_MAX);
    let pick = owl_kernels::driver::gguf::expert_mmq_jtb(ty, rows, SLOTS);
    assert_eq!(pick.name, T::ENTRY, "{tag}: 走错实例");
    let f = exec
        .load_aot(res, T::SRC, T::ENTRY, OpId(owl_kernels::spec::NATIVE))
        .expect("资产装载");
    let rb = row_bytes(k, blk);
    let bank = res.zeros(SLOTS * rows * rb);
    let xq = res.zeros(k / 32 * m_pad * 36);
    let bounds_host_v: Vec<u32> = bounds_host.to_vec();
    let bounds = res.upload(&by_u32(&bounds_host_v));
    let ids_host: Vec<u32> = (0..m_pad as u32).collect();
    let ids = res.upload(&by_u32(&ids_host));
    let out = res.zeros(m_pad * rows * 2);
    let (bank_p, xq_p, bounds_p, ids_p, out_p) = (
        res.ptr(bank.id),
        res.ptr(xq.id),
        res.ptr(bounds.id),
        res.ptr(ids.id),
        res.ptr(out.id),
    );
    let vals = [
        LaunchVal::Ptr(bank_p),
        LaunchVal::Ptr(xq_p),
        LaunchVal::Ptr(bounds_p),
        LaunchVal::Ptr(ids_p),
        LaunchVal::Ptr(out_p),
        LaunchVal::I32(SLOTS as i32),
        LaunchVal::I32(rows as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(m_pad as i32),
    ];
    let shape = pick.shape;
    let name = T::ENTRY;
    let stream = res.stream.clone();
    let us = time_us_amortized_reps(&stream, 5, iters, || {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f,
            name,
            shape.grid,
            shape.block,
            shape.smem,
            &vals,
        )
        .expect("发射");
    });
    // 分档后的期望：traffic = Σ(1 若 c≤136 否则 ceil(c/208))；compute = Σ J_z/72
    let mut traffic = 0usize;
    let mut compute = 0.0f64;
    for c in window_bounds(bounds_host) {
        let c = c as usize;
        let j = if c <= 72 {
            72
        } else if c <= 136 {
            136
        } else {
            208
        };
        traffic += if c <= 136 { 1 } else { c.div_ceil(208) };
        compute += j as f64 / 72.0;
    }
    let wbytes = (traffic * rows * rb) as f64;
    let gbs = wbytes / (us * 1e3);
    let tflops = 2.0 * (entries as f64) * (rows as f64) * (k as f64) / (us * 1e3) / 1e3;
    println!(
        "[mmq-jtb] {tag:<22} entries={entries:<6} m_pad={m_pad:<6} tiles={traffic:<4}          compute={compute:>5.2}× | {us:>8.1} µs | {gbs:>6.1} GB/s | {tflops:>5.1} TFLOPS"
    );
}

fn by_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn gguf_expert_mmq_jt_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    use owl_kernels::family::gguf::GgmlTy;
    use owl_kernels::ops::gguf as ops;

    println!("\n== ① 均匀负载（理论下限：每专家恰 1 个 jt 迭代）==");
    for entries in [4096usize, 8192, 16384] {
        let b = uniform_bounds(entries, SLOTS);
        bench_case::<ops::GgufExpertMmqJtIq4XsJ72>(
            &mut res,
            &mut exec,
            "gate|up IQ4XS J=72",
            GgmlTy::Iq4Xs,
            512,
            2048,
            BYTES_IQ4XS,
            entries,
            20,
            &b,
            None,
        );
        bench_case::<ops::GgufExpertMmqJtQ4KJ72>(
            &mut res,
            &mut exec,
            "down Q4K J=72",
            GgmlTy::Q4K,
            2048,
            512,
            BYTES_Q4K,
            entries,
            20,
            &b,
            None,
        );
    }

    println!("\n== ② 真实 router 偏斜（top-8 二项抖动）—— J=72 vs J=208 vs P8 多档 ==");
    {
        let entries = 16384usize;
        let (b, _, _) = skewed_bounds(entries, SLOTS);
        bench_jtb::<ops::GgufExpertMmqJtbIq4Xs>(
            &mut res,
            &mut exec,
            "gate|up IQ4XS P8",
            GgmlTy::Iq4Xs,
            512,
            2048,
            BYTES_IQ4XS,
            entries,
            20,
            &b,
        );
        bench_jtb::<ops::GgufExpertMmqJtbQ4K>(
            &mut res,
            &mut exec,
            "down Q4K P8",
            GgmlTy::Q4K,
            2048,
            512,
            BYTES_Q4K,
            entries,
            20,
            &b,
        );
    }
    for entries in [16384usize, 32768] {
        let (b, _, maxc) = skewed_bounds(entries, SLOTS);
        let tiles72: usize = window_bounds(&b).map(|c| (c as usize).div_ceil(72)).sum();
        let tiles208: usize = window_bounds(&b).map(|c| (c as usize).div_ceil(208)).sum();
        println!(
            "  [skew] entries={entries} max_count={maxc} ⇒ tiles(J=72)={tiles72} tiles(J=208)={tiles208}（下限 {SLOTS}）"
        );
        if entries == 16384 {
            bench_case::<ops::GgufExpertMmqJtIq4XsJ72>(
                &mut res,
                &mut exec,
                "gate|up IQ4XS J=72",
                GgmlTy::Iq4Xs,
                512,
                2048,
                BYTES_IQ4XS,
                entries,
                20,
                &b,
                None,
            );
            bench_case::<ops::GgufExpertMmqJtIq4Xs>(
                &mut res,
                &mut exec,
                "gate|up IQ4XS J=208",
                GgmlTy::Iq4Xs,
                512,
                2048,
                BYTES_IQ4XS,
                entries,
                20,
                &b,
                Some(208),
            );
            bench_case::<ops::GgufExpertMmqJtQ4KJ72>(
                &mut res,
                &mut exec,
                "down Q4K J=72",
                GgmlTy::Q4K,
                2048,
                512,
                BYTES_Q4K,
                entries,
                20,
                &b,
                None,
            );
            bench_case::<ops::GgufExpertMmqJtQ4K>(
                &mut res,
                &mut exec,
                "down Q4K J=208",
                GgmlTy::Q4K,
                2048,
                512,
                BYTES_Q4K,
                entries,
                20,
                &b,
                Some(208),
            );
        } else {
            bench_case::<ops::GgufExpertMmqJtIq4Xs>(
                &mut res,
                &mut exec,
                "gate|up IQ4XS J=208",
                GgmlTy::Iq4Xs,
                512,
                2048,
                BYTES_IQ4XS,
                entries,
                20,
                &b,
                Some(208),
            );
            bench_case::<ops::GgufExpertMmqJtQ4K>(
                &mut res,
                &mut exec,
                "down Q4K J=208",
                GgmlTy::Q4K,
                2048,
                512,
                BYTES_Q4K,
                entries,
                20,
                &b,
                Some(208),
            );
        }
    }
}
