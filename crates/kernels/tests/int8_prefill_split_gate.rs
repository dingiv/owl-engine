//! INT8 prefill split-KV 正确性 / 边界 / nparts 微基准门（2026-12-19）。
//!
//! 覆盖面：
//! - `owl_int8_prefill_paged_split` + `owl_int8_prefill_reduce` 对 host 参考；
//! - 多形状：T 尾块/非 64 倍数、L 非 32 倍数、base_pos 尾块、`Hq/Hkv` GQA；
//! - 页表乱序（物理页 permutation，防“顺排掩盖地址错”）；
//! - `nparts` 1..34..68（含 > key_blocks 的空分片）；
//! - 与未分片核 `owl_int8_prefill_paged` 在 145k 生产形状逐值对拍；
//! - `page != 32` 显式早退契约（不写输出）。
//!
//! 运行：`OWL_TEST_DEVICE=01:00.0 cargo test --release -p owl-kernels \
//!        --features device --test int8_prefill_split_gate -- --nocapture --test-threads=1`
#![cfg(feature = "device")]
#![allow(clippy::needless_range_loop, clippy::manual_div_ceil)]

mod fi_support;

use owl_kernels::bootcheck::CheckRunner;
use owl_kernels::contract::{Bytes, LaunchVal};
use owl_kernels::device::Exec;
use owl_kernels::server::selfcheck::Runner;

const D: usize = 256;
const PAGE: usize = 32;
const ENTRY_SPLIT: &str = "owl_int8_prefill_paged_split";
const ENTRY_REDUCE: &str = "owl_int8_prefill_reduce";
const ENTRY_UNSPLIT: &str = "owl_int8_prefill_paged";
const SRC_SPLIT: &str = "cu/attn/int8_prefill_split.cu";
const SRC_UNSPLIT: &str = "cu/attn/int8_prefill.cu";
// Q 16K + K 8K + V(dim-major b16) 8K + P32 8K + Kscale 1K + Vscale 128B
// + token-major V staging 8K。
const SMEM: u32 = (16384 + 8192 + 8192 + 2048 + 1024 + 128 + 8192) as u32;
const BLOCK: u32 = 128;
const REDUCE_BLOCK: u32 = 256;

fn hround(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

fn lcg_u32(i: usize, seed: u32) -> u32 {
    (seed as u32)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add((i as u32).wrapping_mul(0x85EB_CA6B))
        ^ ((i as u32).rotate_left(13).wrapping_mul(0xC2B2_AE35))
}

fn rand_i8(i: usize, seed: u32) -> i8 {
    // 避开 -128 这一唯一不可取绝对值点；仍覆盖 [-127,127] 全带。
    let u = (lcg_u32(i, seed) >> 16) as i32 % 255;
    (u - 127) as i8
}

fn rand_scale(i: usize, seed: u32, base: f32, span: f32) -> f32 {
    let u = (lcg_u32(i, seed) >> 8) as f32 / ((1u32 << 24) - 1) as f32;
    base + u * span
}

fn bytes_i8(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_f16(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
        .collect()
}

fn bytes_f32_from_usize(v: &[usize]) -> Vec<u8> {
    v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect()
}

fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// 一个完整测试用例的 host 数据 + 布局（block_table 为逻辑页→物理页）。
struct HostCase {
    t: usize,
    l: usize,
    base: usize,
    hq: usize,
    hkv: usize,
    /// q[t, hq, d] i8
    q: Vec<i8>,
    /// qscale[t, hq, 8] f32
    qs: Vec<f32>,
    /// k/v 都按 [phys_page, PAGE, hkv, D] 扁平存放；逻辑 key 经 bt 寻址。
    k: Vec<i8>,
    ks: Vec<f32>, // f16-rounded logical physical-token scales
    v: Vec<i8>,
    vs: Vec<f32>,
    bt: Vec<usize>,
}

impl HostCase {
    fn new(t: usize, l: usize, base: usize, hq: usize, hkv: usize, shuffle: bool) -> Self {
        assert!(hq % hkv == 0);
        let nb = l.div_ceil(PAGE);
        let phys_tokens = nb * PAGE;
        let q: Vec<i8> = (0..t * hq * D)
            .map(|i| rand_i8(i, 0x1111_2222))
            .collect();
        let qs: Vec<f32> = (0..t * hq * 8)
            .map(|i| rand_scale(i, 0x3333_4444, 0.0015, 0.0035))
            .collect();
        let k: Vec<i8> = (0..phys_tokens * hkv * D)
            .map(|i| rand_i8(i, 0x5555_6666))
            .collect();
        let v: Vec<i8> = (0..phys_tokens * hkv * D)
            .map(|i| rand_i8(i, 0x7777_8888))
            .collect();
        let ks: Vec<f32> = (0..phys_tokens * hkv * 8)
            .map(|i| hround(rand_scale(i, 0x9999_AAAA, 0.0015, 0.0035)))
            .collect();
        let vs: Vec<f32> = (0..phys_tokens * hkv)
            .map(|i| hround(rand_scale(i, 0xBBBB_CCCC, 0.0020, 0.0040)))
            .collect();
        let mut bt: Vec<usize> = (0..nb).collect();
        if shuffle {
            // 确定性 Fisher-Yates；每页只换位、不重号。
            let mut s = 0x1357_9BDFu32;
            for i in (1..nb).rev() {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let j = (s as usize) % (i + 1);
                bt.swap(i, j);
            }
        }
        Self {
            t,
            l,
            base,
            hq,
            hkv,
            q,
            qs,
            k,
            ks,
            v,
            vs,
            bt,
        }
    }

    fn phys_token(&self, key: usize) -> usize {
        self.bt[key / PAGE] * PAGE + (key % PAGE)
    }

    fn qidx(&self, row: usize, head: usize, d: usize) -> usize {
        (row * self.hq + head) * D + d
    }

    fn kidx(&self, key: usize, kh: usize, d: usize) -> usize {
        (self.phys_token(key) * self.hkv + kh) * D + d
    }

    fn host_ref(&self, rows: &[usize], heads: &[usize]) -> Vec<(usize, usize, Vec<f32>)> {
        let mut out = Vec::new();
        for &row in rows {
            let qabs = self.base + row;
            let last_key = qabs.min(self.l.saturating_sub(1));
            for &head in heads {
                let kh = head / (self.hq / self.hkv);
                let mut scores = Vec::with_capacity(last_key + 1);
                let mut max = f32::NEG_INFINITY;
                for key in 0..=last_key {
                    let pt = self.phys_token(key);
                    let ks_base = (pt * self.hkv + kh) * 8;
                    let mut dot = 0f32;
                    for d in 0..D {
                        let qv = self.q[self.qidx(row, head, d)] as f32
                            * self.qs[(row * self.hq + head) * 8 + d / 32];
                        let kv = self.k[self.kidx(key, kh, d)] as f32
                            * self.ks[ks_base + d / 32];
                        dot += qv * kv;
                    }
                    let sc = dot * (1.0 / 16.0);
                    max = max.max(sc);
                    scores.push(sc);
                }
                let mut sum = 0f32;
                for v in &mut scores {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                let mut y = vec![0f32; D];
                for (key, p) in scores.iter().enumerate() {
                    let pt = self.phys_token(key);
                    let vsc = self.vs[pt * self.hkv + kh];
                    if *p == 0.0 {
                        continue;
                    }
                    for d in 0..D {
                        y[d] += *p * (self.v[self.kidx(key, kh, d)] as f32 * vsc);
                    }
                }
                for d in 0..D {
                    y[d] *= inv;
                }
                out.push((row, head, y));
            }
        }
        out
    }
}

struct DevBufs {
    q: Bytes,
    qs: Bytes,
    k: Bytes,
    ks: Bytes,
    v: Bytes,
    vs: Bytes,
    bt: Bytes,
    partial: Bytes,
    out: Bytes,
    out_unsplit: Bytes,
    max_parts: usize,
}

fn upload_case(res: &mut fi_support::TestRes, c: &HostCase, max_parts: usize) -> DevBufs {
    let partial_elems = max_parts * c.t * c.hq * (D + 2);
    let out_elems = c.t * c.hq * D;
    DevBufs {
        q: res.upload(&bytes_i8(&c.q)),
        qs: res.upload(&bytes_f32(&c.qs)),
        k: res.upload(&bytes_i8(&c.k)),
        ks: res.upload(&bytes_f16(&c.ks)),
        v: res.upload(&bytes_i8(&c.v)),
        vs: res.upload(&bytes_f16(&c.vs)),
        bt: res.upload(&bytes_f32_from_usize(&c.bt)),
        partial: res.zeros(partial_elems * 4),
        out: res.zeros(out_elems * 2),
        out_unsplit: res.zeros(out_elems * 2),
        max_parts,
    }
}

fn launch_split(
    res: &mut fi_support::TestRes,
    exec: &mut Exec,
    c: &HostCase,
    b: &DevBufs,
    nparts: usize,
    page: usize,
) {
    assert!(nparts <= b.max_parts);
    let vals = [
        LaunchVal::Ptr(res.ptr(b.q.id)),
        LaunchVal::Ptr(res.ptr(b.qs.id)),
        LaunchVal::Ptr(res.ptr(b.k.id)),
        LaunchVal::Ptr(res.ptr(b.ks.id)),
        LaunchVal::Ptr(res.ptr(b.v.id)),
        LaunchVal::Ptr(res.ptr(b.vs.id)),
        LaunchVal::Ptr(res.ptr(b.bt.id)),
        LaunchVal::Ptr(res.ptr(b.partial.id)),
        LaunchVal::I32(c.t as i32),
        LaunchVal::I32(c.l as i32),
        LaunchVal::I32(c.hq as i32),
        LaunchVal::I32(c.hkv as i32),
        LaunchVal::I32(page as i32),
        LaunchVal::I32(c.base as i32),
        LaunchVal::I32(nparts as i32),
        LaunchVal::Ptr(res.ptr(b.out.id)), // dep_k 占位（核内不读）
        LaunchVal::Ptr(res.ptr(b.out.id)), // dep_v 占位
    ];
    let grid = (c.t.div_ceil(64) as u32, c.hq as u32, nparts as u32);
    let mut r = Runner {
        res,
        exec,
        registry: None,
    };
    r.launch_aot(ENTRY_SPLIT, SRC_SPLIT, grid, (BLOCK, 1, 1), SMEM, &vals)
        .expect("split launch");
}

fn launch_reduce(
    res: &mut fi_support::TestRes,
    exec: &mut Exec,
    c: &HostCase,
    b: &DevBufs,
    nparts: usize,
) {
    let vals = [
        LaunchVal::Ptr(res.ptr(b.partial.id)),
        LaunchVal::Ptr(res.ptr(b.out.id)),
        LaunchVal::I32(c.t as i32),
        LaunchVal::I32(c.hq as i32),
        LaunchVal::I32(nparts as i32),
    ];
    let mut r = Runner {
        res,
        exec,
        registry: None,
    };
    r.launch_aot(
        ENTRY_REDUCE,
        SRC_SPLIT,
        ((c.t * c.hq) as u32, 1, 1),
        (REDUCE_BLOCK, 1, 1),
        0,
        &vals,
    )
    .expect("reduce launch");
}

fn run_split_pair(
    res: &mut fi_support::TestRes,
    exec: &mut Exec,
    c: &HostCase,
    b: &DevBufs,
    nparts: usize,
) -> Vec<f32> {
    launch_split(res, exec, c, b, nparts, PAGE);
    launch_reduce(res, exec, c, b, nparts);
    {
        let mut r = Runner {
            res,
            exec,
            registry: None,
        };
        r.sync().expect("sync split+reduce");
    }
    res.take_u16(b.out.id)
        .into_iter()
        .map(f16_to_f32)
        .collect()
}

fn launch_unsplit(
    res: &mut fi_support::TestRes,
    exec: &mut Exec,
    c: &HostCase,
    b: &DevBufs,
) {
    let vals = [
        LaunchVal::Ptr(res.ptr(b.q.id)),
        LaunchVal::Ptr(res.ptr(b.qs.id)),
        LaunchVal::Ptr(res.ptr(b.k.id)),
        LaunchVal::Ptr(res.ptr(b.ks.id)),
        LaunchVal::Ptr(res.ptr(b.v.id)),
        LaunchVal::Ptr(res.ptr(b.vs.id)),
        LaunchVal::Ptr(res.ptr(b.bt.id)),
        LaunchVal::Ptr(res.ptr(b.out_unsplit.id)),
        LaunchVal::I32(c.t as i32),
        LaunchVal::I32(c.l as i32),
        LaunchVal::I32(c.hq as i32),
        LaunchVal::I32(c.hkv as i32),
        LaunchVal::I32(PAGE as i32),
        LaunchVal::I32(c.base as i32),
        LaunchVal::Ptr(res.ptr(b.out_unsplit.id)),
        LaunchVal::Ptr(res.ptr(b.out_unsplit.id)),
    ];
    let grid = (c.t.div_ceil(64) as u32, c.hq as u32, 1);
    let mut r = Runner {
        res,
        exec,
        registry: None,
    };
    r.launch_aot(ENTRY_UNSPLIT, SRC_UNSPLIT, grid, (BLOCK, 1, 1), SMEM, &vals)
        .expect("unsplit launch");
    r.sync().expect("sync unsplit");
}

fn check_against_host(
    tag: &str,
    got: &[f32],
    c: &HostCase,
    rows: &[usize],
    heads: &[usize],
    want: &[(usize, usize, Vec<f32>)],
) {
    let mut worst = 0f32;
    let mut worst_at = (0usize, 0usize, 0usize);
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut finite = true;
    for &(row, head, ref y) in want {
        for d in 0..D {
            let g = got[(row * c.hq + head) * D + d];
            if !g.is_finite() {
                finite = false;
            }
            let df = (g - y[d]).abs();
            if df > worst {
                worst = df;
                worst_at = (row, head, d);
            }
            dot += g as f64 * y[d] as f64;
            na += (g as f64) * (g as f64);
            nb += (y[d] as f64) * (y[d] as f64);
        }
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    eprintln!(
        "[split-host] {tag} rows={} heads={} cos={cos:.9} max|d|={worst:.3e} at={worst_at:?} finite={finite}",
        rows.len(),
        heads.len()
    );
    if finite && cos <= 0.9999 {
        let (r, h, _) = worst_at;
        eprintln!(
            "[split-host][DIAG] {tag} worst_row={r} head={h} got[..6]={:?} want[..6]={:?} got_nz={}",
            &got[(r * c.hq + h) * D..(r * c.hq + h) * D + 6],
            &want.iter().find(|(rr, hh, _)| *rr == r && *hh == h).map(|x| &x.2[..6]),
            got.iter().filter(|x| x.abs() > 1e-6).count()
        );
    }
    assert!(finite, "{tag}: 非有限输出");
    assert!(cos > 0.9999, "{tag}: cos={cos}");
    assert!(worst < 2e-2, "{tag}: max|d|={worst} at={worst_at:?}");
    // 输出必须非全零（避免 ABI/页表全 0 假绿）。
    assert!(
        got.iter().any(|x| x.abs() > 1e-6),
        "{tag}: 输出全零（地址/参数错位？）"
    );
    let _ = (rows, heads);
}

/// ndarray 输出对拍 + 指标（split+reduce vs unsplit 参考核）。
fn compare_split_unsplit(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    let mut worst = 0f32;
    let mut worst_at = 0usize;
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut finite = true;
    let mut nz = 0usize;
    for i in 0..got.len() {
        let g = got[i];
        let w = want[i];
        if !g.is_finite() || !w.is_finite() {
            finite = false;
        }
        if g.abs() > 1e-7 {
            nz += 1;
        }
        let df = (g - w).abs();
        if df > worst {
            worst = df;
            worst_at = i;
        }
        dot += g as f64 * w as f64;
        na += (g as f64) * (g as f64);
        nb += (w as f64) * (w as f64);
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    };
    eprintln!(
        "[split-vs-unsplit] {tag} n={} cos={cos:.9} max|d|={worst:.3e} at={worst_at} finite={finite} nz={nz}",
        got.len()
    );
    assert!(finite, "{tag}: 非有限输出");
    assert!(cos > 0.9999, "{tag}: cos={cos}");
    assert!(worst < 2e-2, "{tag}: max|d|={worst} at={worst_at}");
}


/// **小形状 sanitizer 专用门**（memcheck/racecheck 用；避免跑全矩阵）。
#[test]
fn split_small_guard_for_sanitizer() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = fi_support::TestRes::new(dev);
    let mut exec = Exec::new();
    for (t, l, base, nps) in [
        (7usize, 33usize, 0usize, &[3usize][..]),
        (69, 1093, 1024, &[4usize][..]),
    ] {
        let c = HostCase::new(t, l, base, 4, 2, true);
        let rows: Vec<usize> = if t > 16 {
            vec![0, 31, 32, 63, 64, t - 1]
        } else {
            (0..t).collect()
        };
        let heads: Vec<usize> = (0..4).collect();
        let want = c.host_ref(&rows, &heads);
        let max_parts = *nps.iter().max().unwrap();
        let b = upload_case(&mut res, &c, max_parts);
        for &np in nps {
            let got = run_split_pair(&mut res, &mut exec, &c, &b, np);
            check_against_host(
                &format!("sanitizer T={t} L={l} base={base} np={np}"),
                &got,
                &c,
                &rows,
                &heads,
                &want,
            );
        }
    }
}

/// **主机金标门**：形状/页表/尾块/nparts 逐格对拍。
#[test]
fn split_matches_host_reference_matrix() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = fi_support::TestRes::new(dev);
    let mut exec = Exec::new();

    // (T, L, base, Hq, Hkv, shuffle, nparts-list)
    let cases: &[(usize, usize, usize, usize, usize, bool, &[usize])] = &[
        (1, 32, 0, 2, 1, true, &[1, 2, 34]),
        (7, 33, 0, 4, 2, true, &[1, 3, 7, 17]),
        (32, 64, 0, 4, 2, true, &[1, 2, 5]),
        (63, 95, 0, 4, 2, true, &[1, 2, 4, 9]),
        (64, 95, 0, 4, 2, true, &[1, 3]),
        (65, 95, 0, 4, 2, true, &[1, 2, 7, 17]),
        (69, 1093, 1024, 12, 2, true, &[1, 2, 3, 4, 9, 34]),
        (12, 257, 192, 12, 2, true, &[1, 2, 9, 34, 68]),
        (129, 257, 0, 4, 2, true, &[1, 2, 5, 9, 17]),
        (320, 1024, 704, 12, 2, false, &[1, 4, 9, 18]),
        (1024, 1024, 0, 12, 2, false, &[1, 4, 7]),
    ];

    for &(t, l, base, hq, hkv, shuffle, nps) in cases {
        let c = HostCase::new(t, l, base, hq, hkv, shuffle);
        // 主机参考一次算全量（小形状）/必要时按采样行简化成本。
        let all_rows: Vec<usize> = (0..t).collect();
        let all_heads: Vec<usize> = (0..hq).collect();
        // T=69/L1093/Hq12 全量约 232M MAC；采样非边界外的行仍覆盖尾块，
        // 但保留最后 8 行 + 首/中/64 边界以及全部 heads。
        let (rows, heads): (Vec<usize>, Vec<usize>) = if t * hq * l > 40_000_000 {
            let mut rs = Vec::new();
            for r in [0usize, 1, 31, 32, 63, 64, t - 2, t - 1] {
                if r < t && !rs.contains(&r) {
                    rs.push(r);
                }
            }
            rs.sort_unstable();
            (rs, all_heads)
        } else {
            (all_rows, all_heads)
        };
        let want = c.host_ref(&rows, &heads);
        let max_parts = *nps.iter().max().unwrap();
        let b = upload_case(&mut res, &c, max_parts);
        for &np in nps {
            let got = run_split_pair(&mut res, &mut exec, &c, &b, np);
            check_against_host(
                &format!("T={t} L={l} base={base} Hq={hq} Hkv={hkv} np={np}"),
                &got,
                &c,
                &rows,
                &heads,
                &want,
            );
        }
        // `page != 32` 契约：核内显式 return，不写输出（以哨兵值确认）。
        if t == 1 {
            // 重填输出为已知非零哨兵，再以 page=64 发射，验证字节不变。
            let out_bytes = bytes_f32(&vec![3.25f32; t * hq * D]);
            let sentinel = res.upload(&out_bytes);
            let b2 = DevBufs {
                q: res.upload(&bytes_i8(&c.q)),
                qs: res.upload(&bytes_f32(&c.qs)),
                k: res.upload(&bytes_i8(&c.k)),
                ks: res.upload(&bytes_f16(&c.ks)),
                v: res.upload(&bytes_i8(&c.v)),
                vs: res.upload(&bytes_f16(&c.vs)),
                bt: res.upload(&bytes_f32_from_usize(&c.bt)),
                partial: res.zeros(t * hq * (D + 2) * 4),
                out: sentinel,
                out_unsplit: res.zeros(t * hq * D * 2),
                max_parts: 1,
            };
            launch_split(&mut res, &mut exec, &c, &b2, 1, 64);
            {
                let mut r = Runner {
                    res: &mut res,
                    exec: &mut exec,
                    registry: None,
                };
                r.sync().expect("sync page64");
            }
            let got = res.take_bytes(b2.out.id);
            assert!(
                got.chunks_exact(4)
                    .all(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]) == 3.25),
                "page!=32 核应显式早退、不得改输出"
            );
            eprintln!("[split-page-guard] page=64 早退且输出未改 ✓");
        }
    }
    eprintln!("[split-host] 全矩阵绿 ✓");
}

/// **145k 生产形状对拍门**：split+reduce vs 未分片核（独立实现），
/// 覆盖 T=12/320/864/1024/2048 与动态 nparts 附近。
#[test]
fn split_matches_unsplit_at_145k_shapes() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = fi_support::TestRes::new(dev);
    let mut exec = Exec::new();

    // 145k 上下文：L=146240 = 32×4570；base=L-T 时为最大尾部形状。
    let cases: &[(usize, usize, &[usize])] = &[
        (12, 146240, &[1, 2, 4, 17, 34, 68]),
        (320, 146240, &[1, 2, 4, 9, 18, 34]),
        (864, 146240, &[1, 2, 4, 7, 9]),
        (1024, 146240, &[1, 4, 7, 16]),
    ];
    for &(t, l, nps) in cases {
        let base = l - t;
        let c = HostCase::new(t, l, base, 12, 2, false);
        let max_parts = *nps.iter().max().unwrap();
        let b = upload_case(&mut res, &c, max_parts);
        launch_unsplit(&mut res, &mut exec, &c, &b);
        let want: Vec<f32> = res
            .take_u16(b.out_unsplit.id)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        for &np in nps {
            let got = run_split_pair(&mut res, &mut exec, &c, &b, np);
            compare_split_unsplit(&format!("T={t} L={l} base={base} np={np}"), &got, &want);
        }
    }

    // 中等长上下文 + T=2048（最大 chunk 上限）。
    for &(t, l, nps) in &[(2048usize, 8192usize, &[1usize, 2, 4, 7][..])] {
        let base = l / 2;
        let c = HostCase::new(t, l, base, 12, 2, true);
        let max_parts = *nps.iter().max().unwrap();
        let b = upload_case(&mut res, &c, max_parts);
        launch_unsplit(&mut res, &mut exec, &c, &b);
        let want: Vec<f32> = res
            .take_u16(b.out_unsplit.id)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        for &np in nps {
            let got = run_split_pair(&mut res, &mut exec, &c, &b, np);
            compare_split_unsplit(&format!("T={t} L={l} base={base} np={np}"), &got, &want);
        }
    }
    eprintln!("[split-vs-unsplit] 145k 生产形状全绿 ✓");
}

fn p50(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// **nparts 微基准**（显式 ignored；需手动跑）：5 轮 × 3 迭代，报 split /
/// split+reduce p50，用于和 picker 的波量化预测对帐。
#[test]
#[ignore = "microbench; run explicitly with --ignored --nocapture"]
fn split_bench_nparts_current() {
    let Some(dev) = owl_cuda::test_device_ordinal_opt() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = fi_support::TestRes::new(dev);
    let mut exec = Exec::new();
    let cases: &[(usize, usize, &[usize])] = &[
        (12, 146240, &[1, 4, 9, 17, 34, 68]),
        (320, 146240, &[1, 2, 4, 7, 9, 13, 18, 34]),
        (864, 146240, &[1, 2, 4, 7, 9, 16]),
        (1024, 146240, &[1, 2, 4, 7, 9, 16]),
    ];
    for &(t, l, nps) in cases {
        let base = l - t;
        let c = HostCase::new(t, l, base, 12, 2, false);
        let max_parts = *nps.iter().max().unwrap();
        let b = upload_case(&mut res, &c, max_parts);
        // Warmup / 页缓存暖机。
        for _ in 0..2 {
            launch_split(&mut res, &mut exec, &c, &b, *nps.last().unwrap(), PAGE);
            launch_reduce(&mut res, &mut exec, &c, &b, *nps.last().unwrap());
        }
        {
            let mut r = Runner {
                res: &mut res,
                exec: &mut exec,
                registry: None,
            };
            r.sync().expect("warm sync");
        }
        for &np in nps {
            let mut split_ms = Vec::new();
            let mut both_ms = Vec::new();
            for _rep in 0..5 {
                // split only
                let t0 = std::time::Instant::now();
                for _ in 0..3 {
                    launch_split(&mut res, &mut exec, &c, &b, np, PAGE);
                }
                {
                    let mut r = Runner {
                        res: &mut res,
                        exec: &mut exec,
                        registry: None,
                    };
                    r.sync().expect("bench sync split");
                }
                split_ms.push(t0.elapsed().as_secs_f64() * 1e3 / 3.0);
                // split + reduce
                let t1 = std::time::Instant::now();
                for _ in 0..3 {
                    launch_split(&mut res, &mut exec, &c, &b, np, PAGE);
                    launch_reduce(&mut res, &mut exec, &c, &b, np);
                }
                {
                    let mut r = Runner {
                        res: &mut res,
                        exec: &mut exec,
                        registry: None,
                    };
                    r.sync().expect("bench sync both");
                }
                both_ms.push(t1.elapsed().as_secs_f64() * 1e3 / 3.0);
            }
            let sp = p50(split_ms);
            let bo = p50(both_ms);
            eprintln!(
                "[split-bench] T={t} L={l} np={np:>2} split_p50={sp:.3}ms both_p50={bo:.3}ms reduce≈{:.3}ms",
                (bo - sp).max(0.0)
            );
        }
    }
}

