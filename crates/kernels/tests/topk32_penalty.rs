//! `owl_topk32_split_f16` 设备端全局惩罚门(2026-12-18)。
//!
//! 语义 = vLLM `penalties.py`:
//! - repetition: prompt ∪ output ∪ 本轮 draft 前缀中出现过的每个 distinct
//!   token 罚一次（正 logit 除、负 logit 乘）；
//! - presence/frequency: 只统计 output ∪ draft 前缀，logit -= presence + freq·count；
//! - 所有惩罚必须在 top-32 选择**之前**施加（被罚 token 可能掉出前 32，原第 33
//!   名必须补位）；
//! - spec verify 行 r 的 draft 前缀 = drafts[..r]（行 0 为空）。
//!
//! 运行:`OWL_TEST_DEVICE=2 cargo test --release -p owl-kernels \
//!        --test topk32_penalty -- --test-threads=1 --nocapture`

use owl_macros::owl_test;
use std::sync::Arc;

use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg};

const ROWS: usize = 3;
const VOCAB: usize = 4096;
const NPARTS: usize = 4;
const K: usize = 32;

fn f16_bits(v: f32) -> u16 {
    half::f16::from_f32(v).to_bits()
}

fn f16_to_f32(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}

#[derive(Clone)]
struct PenTables {
    rep_bits: Vec<u32>,
    out_bits: Vec<u32>,
    out_counts: Vec<u32>,
}

impl PenTables {
    fn new(vocab_total: usize) -> Self {
        let bits = vocab_total.div_ceil(32).max(1);
        Self {
            rep_bits: vec![0; bits],
            out_bits: vec![0; bits],
            out_counts: vec![0; vocab_total.max(1)],
        }
    }
    fn set_bit(table: &mut [u32], t: u32) {
        table[(t as usize) >> 5] |= 1u32 << (t & 31);
    }
    fn rep(&mut self, toks: &[u32]) {
        for &t in toks {
            Self::set_bit(&mut self.rep_bits, t);
        }
    }
    fn out(&mut self, toks: &[u32]) {
        for &t in toks {
            Self::set_bit(&mut self.out_bits, t);
            self.out_counts[t as usize] += 1;
        }
    }
    fn bits(table: &[u32], gid: u32) -> bool {
        ((table[(gid as usize) >> 5] >> (gid & 31)) & 1) != 0
    }
}

/// host 参考 = vLLM 惩罚 → (值降,局部索引升) top-32。
#[allow(clippy::too_many_arguments)]
fn host_topk(
    x: &[u16],
    rows: usize,
    vocab: usize,
    tab: &PenTables,
    rep: f32,
    pres: f32,
    freq: f32,
    drafts: &[u32],
    n_drafts: usize,
    offset: usize,
) -> (Vec<f32>, Vec<u32>) {
    let mut out_v = Vec::with_capacity(rows * K);
    let mut out_i = Vec::with_capacity(rows * K);
    for r in 0..rows {
        let nd = if n_drafts > 0 { r.min(n_drafts) } else { 0 };
        let mut cand: Vec<(f32, u32)> = (0..vocab)
            .map(|i| {
                let mut v = f16_to_f32(x[r * vocab + i]);
                let gid = offset as u32 + i as u32;
                let use_rep = rep != 1.0;
                let use_freq = freq != 0.0;
                let mut in_rep = use_rep && PenTables::bits(&tab.rep_bits, gid);
                let mut cnt = 0u32;
                let mut seen = false;
                if use_freq {
                    cnt = tab.out_counts[gid as usize];
                    seen = cnt > 0;
                } else if pres != 0.0 {
                    seen = PenTables::bits(&tab.out_bits, gid);
                }
                for &d in drafts.iter().take(nd) {
                    if d == gid {
                        if use_rep {
                            in_rep = true;
                        }
                        seen = true;
                        if use_freq {
                            cnt += 1;
                        }
                    }
                }
                if in_rep {
                    v = if v > 0.0 { v / rep } else { v * rep };
                }
                if seen {
                    v -= pres + freq * (cnt as f32);
                }
                (v, i as u32)
            })
            .collect();
        cand.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        for &(v, i) in cand.iter().take(K) {
            out_v.push(v);
            out_i.push(i);
        }
    }
    (out_v, out_i)
}

fn dev_index() -> usize {
    owl_shared::env_reader::str("OWL_TEST_DEVICE")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
}

fn make_random(seed: u32) -> Vec<u16> {
    let mut st = seed;
    (0..ROWS * VOCAB)
        .map(|_| {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            f16_bits(((st >> 8) as f32 / 16777215.0 - 0.5) * 16.0)
        })
        .collect()
}

/// 惩罚把 token 5 从第 1 名踢出前 32;旧 top-32 之外的第一名 token 37
/// 应补进来(38 仍是第 33 名,不补)。
fn promotion_case() -> Vec<u16> {
    let mut x = vec![f16_bits(-100.0); ROWS * VOCAB];
    for r in 0..ROWS {
        x[r * VOCAB + 5] = f16_bits(10.0);
        for t in 6..=38 {
            x[r * VOCAB + t] = f16_bits(9.0);
        }
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    ctx: &Arc<CudaContext>,
    f_split: &cudarc::driver::CudaFunction,
    f_merge: &cudarc::driver::CudaFunction,
    x: &[u16],
    tab: &PenTables,
    rep: f32,
    pres: f32,
    freq: f32,
    drafts: &[u32],
    n_drafts: usize,
    offset: usize,
    label: &str,
) {
    let stream = ctx.default_stream();
    let (want_v, want_i) = host_topk(
        x, ROWS, VOCAB, tab, rep, pres, freq, drafts, n_drafts, offset,
    );

    let mut d_x = unsafe { stream.alloc::<u16>(x.len()) }.unwrap();
    stream.memcpy_htod(x, &mut d_x).unwrap();
    let mut d_rb = unsafe { stream.alloc::<u32>(tab.rep_bits.len()) }.unwrap();
    stream.memcpy_htod(&tab.rep_bits, &mut d_rb).unwrap();
    let mut d_ob = unsafe { stream.alloc::<u32>(tab.out_bits.len()) }.unwrap();
    stream.memcpy_htod(&tab.out_bits, &mut d_ob).unwrap();
    let mut d_oc = unsafe { stream.alloc::<u32>(tab.out_counts.len()) }.unwrap();
    stream.memcpy_htod(&tab.out_counts, &mut d_oc).unwrap();
    let mut d_sc = unsafe { stream.alloc::<f32>(3) }.unwrap();
    stream.memcpy_htod(&[rep, pres, freq], &mut d_sc).unwrap();
    let dl = n_drafts.max(1);
    let mut dv = vec![0u32; dl];
    for (i, &t) in drafts.iter().take(n_drafts).enumerate() {
        dv[i] = t;
    }
    let mut d_dr = unsafe { stream.alloc::<u32>(dl) }.unwrap();
    stream.memcpy_htod(&dv, &mut d_dr).unwrap();
    let d_tmp = unsafe { stream.alloc::<f32>(2 * ROWS * NPARTS * K) }.unwrap();
    let d_out = unsafe { stream.alloc::<f32>(2 * ROWS * K) }.unwrap();

    let (xp, rbp, obp, ocp, scp, drp, tp, op) = (
        d_x.device_ptr(&stream).0,
        d_rb.device_ptr(&stream).0,
        d_ob.device_ptr(&stream).0,
        d_oc.device_ptr(&stream).0,
        d_sc.device_ptr(&stream).0,
        d_dr.device_ptr(&stream).0,
        d_tmp.device_ptr(&stream).0,
        d_out.device_ptr(&stream).0,
    );
    let (vocab_i, nparts_i, rows_i, off_i, nd_i) = (
        VOCAB as i32,
        NPARTS as i32,
        ROWS as i32,
        offset as i32,
        n_drafts as i32,
    );

    let cfg_split = LaunchConfig {
        grid_dim: ((ROWS * NPARTS) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(f_split);
    b.arg(&xp)
        .arg(&rbp)
        .arg(&obp)
        .arg(&ocp)
        .arg(&scp)
        .arg(&drp)
        .arg(&vocab_i)
        .arg(&nparts_i)
        .arg(&rows_i)
        .arg(&off_i)
        .arg(&nd_i)
        .arg(&tp);
    unsafe { b.launch(cfg_split) }.expect("split launch");

    let cfg_merge = LaunchConfig {
        grid_dim: (ROWS as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = stream.launch_builder(f_merge);
    b.arg(&tp)
        .arg(&nparts_i)
        .arg(&rows_i)
        .arg(&vocab_i)
        .arg(&op);
    unsafe { b.launch(cfg_merge) }.expect("merge launch");
    stream.synchronize().expect("sync");

    let mut got = vec![0f32; 2 * ROWS * K];
    stream.memcpy_dtoh(&d_out, &mut got).unwrap();
    let got_v = &got[..ROWS * K];
    let got_i: Vec<u32> = got[ROWS * K..].iter().map(|&v| v as u32).collect();

    let v_ok = got_v
        .iter()
        .zip(want_v.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let i_ok = got_i == want_i;
    println!(
        "{label}: rep={rep} pres={pres} freq={freq} offset={offset} 值逐位 {} / id 逐位 {}",
        if v_ok { "✓" } else { "✗" },
        if i_ok { "✓" } else { "✗" }
    );
    if !v_ok || !i_ok {
        for r in 0..ROWS {
            println!("  row {r} got_v={:?}", &got_v[r * K..(r + 1) * K]);
            println!("  row {r} want_v={:?}", &want_v[r * K..(r + 1) * K]);
            println!("  row {r} got_i={:?}", &got_i[r * K..(r + 1) * K]);
            println!("  row {r} want_i={:?}", &want_i[r * K..(r + 1) * K]);
        }
    }
    assert!(v_ok, "{label}: 候选值不是逐位相同");
    assert!(i_ok, "{label}: 候选 id 不是逐位相同");
}

#[owl_test(gpu)]
fn topk32_device_global_penalty_matches_host() {
    let ctx = CudaContext::new(dev_index()).expect("ctx");
    ctx.bind_to_thread().expect("bind");
    let src = owl_kernels::cu_sig::cu_text(owl_kernels::ops::source("owl_topk32_split_f16"));
    let ptx = cudarc::nvrtc::compile_ptx_with_opts(
        src.as_str(),
        cudarc::nvrtc::CompileOptions {
            arch: Some("compute_86"),
            include_paths: vec!["/usr/local/cuda/include".into()],
            ..Default::default()
        },
    )
    .expect("nvrtc compile");
    let module = ctx.load_module(ptx).expect("module");
    let f_split = module
        .load_function("owl_topk32_split_f16")
        .expect("split fn");
    let f_merge = module
        .load_function("owl_topk32_merge_f16")
        .expect("merge fn");

    let random = make_random(7);
    let empty = PenTables::new(2 * VOCAB);
    let no_drafts: [u32; 0] = [];

    // 1) 全中性:与无惩罚旧实现逐位一致。
    run_case(
        &ctx, &f_split, &f_merge, &random, &empty, 1.0, 0.0, 0.0,
        &no_drafts, 0, 0, "neutral",
    );

    // 2) rep:prompt∪output 命中若干 id。
    let mut t = empty.clone();
    t.rep(&[5, 9, 33, 100, 4095]);
    run_case(
        &ctx, &f_split, &f_merge, &random, &t, 1.5, 0.0, 0.0,
        &no_drafts, 0, 0, "rep-hit",
    );

    // 3) rank1 offset:全局 id = 4096+local;局部 5 本身不命中。
    let mut t = empty.clone();
    t.rep(&[4096 + 5, 4096 + 9, 4096 + 33]);
    run_case(
        &ctx, &f_split, &f_merge, &random, &t, 1.5, 0.0, 0.0,
        &no_drafts, 0, VOCAB, "rank1-offset",
    );

    // 4) presence-only 快路(out_bits)。
    let mut t = empty.clone();
    t.out(&[3, 7, 42, 1000]);
    run_case(
        &ctx, &f_split, &f_merge, &random, &t, 1.0, 1.5, 0.0,
        &no_drafts, 0, 0, "presence-only",
    );

    // 5) frequency:out_counts 精确计数,presence 同时生效;out_bits 故意留空。
    let mut t = empty.clone();
    t.out(&[7, 7, 7, 9, 9, 100]);
    // out_counts 已计;out_bits 清掉以证明 freq!=0 走 counts。
    t.out_bits.fill(0);
    run_case(
        &ctx, &f_split, &f_merge, &random, &t, 1.0, 0.5, 1.25,
        &no_drafts, 0, 0, "frequency-counts",
    );

    // 6) spec 行前缀:行 r 吃 drafts[..r];drafts 参与 rep 与 presence/freq。
    let mut t = empty.clone();
    t.rep(&[1000, 2000]);
    t.out(&[3, 7, 7]);
    let drafts = [7u32, 2000, 55];
    run_case(
        &ctx, &f_split, &f_merge, &random, &t, 1.3, 0.7, 0.9,
        &drafts, 3, 0, "draft-prefix",
    );

    // 7) 第 33 名补位(rep 把原第 1 名踢出 top-32)。
    let promo = promotion_case();
    let mut t = empty.clone();
    t.rep(&[5]);
    let (want_v, want_i) = host_topk(
        &promo, ROWS, VOCAB, &t, 1.5, 0.0, 0.0, &no_drafts, 0, 0,
    );
    assert!(!want_i.contains(&5), "参考: token 5 已被罚出 top-32");
    assert!(want_i.contains(&37), "参考: 旧 top-32 之外的第一名(37)补位");
    assert!(!want_i.contains(&38), "参考: 下一名(38)仍不补位");
    run_case(
        &ctx, &f_split, &f_merge, &promo, &t, 1.5, 0.0, 0.0,
        &no_drafts, 0, 0, "33rd-promotion",
    );
    let _ = want_v;
}
