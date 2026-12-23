//! **CPU 行并行池台**（2026-12-13）。
//!
//! 只测 CPU 腿：真 Qwen4 几何 H=2048 / I=512，4 个冷 expert，23 workers。
//! 把 bridge 的 T=1 两相原样搬出来，分别计时 gate/up、act 量化、down，
//! 并和「单线程串行」对照，回答：
//!
//! 1. 一层的 CPU 腿到底花在算还是花在调度；
//! 2. 行并行池的聚合带宽离 Strata 的 73.7GB/s 还有多远；
//! 3. 改 claim/同步前后是否真的变快（同一台机器同一天 A/B）。
//!
//! 跑法：
//! ```bash
//! taskset -c 0-22 cargo run --release -p owl-models --example cpu_row_pool_bench
//! ```

use owl_models::layers::qwen4::moe::cpu_row_pool::{
    CpuRowPool, ExpertDesc, ExpertMlpDesc, RowBatch, RowSlot, RowTask,
};
use owl_models::layers::qwen4::moe::paged_cpu::{AwqExpert, QuantAct};
use std::time::Instant;

fn nibbles(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let lo = ((i * 7 + seed * 13) % 16) as u8;
            let hi = ((i * 5 + seed * 3 + 1) % 16) as u8;
            lo | (hi << 4)
        })
        .collect()
}

fn bf16s(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()
}

fn zpw(rows: usize, groups: usize, seed: usize) -> Vec<u32> {
    let mut out = vec![0u32; (rows / 8) * groups];
    for (w, slot) in out.iter_mut().enumerate() {
        let mut v = 0u32;
        for j in 0..8 {
            v |= (((w * 3 + j * 5 + seed) % 16) as u32) << (4 * j);
        }
        *slot = v;
    }
    out
}

struct Expert {
    gw: Vec<u8>,
    gs: Vec<u16>,
    gz: Vec<u32>,
    uw: Vec<u8>,
    us: Vec<u16>,
    uz: Vec<u32>,
    dw: Vec<u8>,
    ds: Vec<u16>,
    dz: Vec<u32>,
}

impl Expert {
    fn new(seed: usize, inter: usize, hidden: usize) -> Self {
        let g = hidden / 32;
        let dg = inter / 32;
        let gs = bf16s(
            &(0..inter * g)
                .map(|i| 0.004 + (i % 7) as f32 * 0.001)
                .collect::<Vec<_>>(),
        );
        let gz = zpw(inter, g, seed);
        Self {
            gw: nibbles(inter * (hidden / 2), seed),
            gs,
            gz,
            uw: nibbles(inter * (hidden / 2), seed + 1),
            us: bf16s(
                &(0..inter * g)
                    .map(|i| 0.003 + (i % 5) as f32 * 0.001)
                    .collect::<Vec<_>>(),
            ),
            uz: zpw(inter, g, seed + 2),
            dw: nibbles(hidden * (inter / 2), seed + 3),
            ds: bf16s(
                &(0..hidden * dg)
                    .map(|i| 0.005 + (i % 9) as f32 * 0.001)
                    .collect::<Vec<_>>(),
            ),
            dz: zpw(hidden, dg, seed + 4),
        }
    }
}

struct Work<'a> {
    gate: AwqExpert<'a>,
    up: AwqExpert<'a>,
    down: AwqExpert<'a>,
    g: Vec<f32>,
    u: Vec<f32>,
    act: Vec<f32>,
    y: Vec<f32>,
}

/// 建一相的 batch：每 expert 一个 slot（单行对照），任务按 (expert, 行段) 发射。
#[allow(clippy::too_many_arguments)] // 显式参数按契约展开
fn build_batch(
    works: &mut [Work<'_>],
    phase: u8,
    inter: usize,
    hidden: usize,
    chunk_gu: usize,
    chunk_d: usize,
    xq: &QuantAct,
    qas: &[Option<QuantAct>],
) -> RowBatch {
    let mut slots = Vec::with_capacity(works.len());
    let xqd = xq.desc();
    for w in works.iter() {
        slots.push(RowSlot {
            xq: Some(xqd),
            qa: qas.first().and_then(|q| q.as_ref()).map(|q| q.desc()),
            g: w.g.as_ptr() as usize,
            u: w.u.as_ptr() as usize,
            act: w.act.as_ptr() as usize,
            y: w.y.as_ptr() as usize,
        });
    }
    let mut tasks = Vec::new();
    let mut groups = Vec::with_capacity(works.len());
    let (rows, chunk) = if phase == 0 {
        (inter, chunk_gu)
    } else {
        (hidden, chunk_d)
    };
    for (wi, w) in works.iter().enumerate() {
        groups.push(ExpertMlpDesc {
            gate: ExpertDesc::new(&w.gate),
            up: ExpertDesc::new(&w.up),
            down: ExpertDesc::new(&w.down),
        });
        for r0 in (0..rows).step_by(chunk) {
            let r1 = (r0 + chunk).min(rows);
            tasks.push(RowTask {
                phase,
                group: wi,
                r0,
                r1,
                slot0: wi,
                nslots: 1,
            });
        }
    }
    RowBatch::new(tasks, slots, groups)
}

/// **verify 形状台子**（2026-12-19）：4 个 expert × 5 个激活行，真几何
/// H=2048 / I=512 —— 与投机 verify 的 CPU 腿同形。
///
/// 为什么要有它：e2e 单臂在本机被邻卡噪声吃到 ±70%（同一份代码 0.33~0.56 ms/层），
/// 调核必须在这里迭代（秒级、无 GPU、无邻卡），再回 e2e 验一次。
///
/// 跑法：`cargo run --release -p owl-models --example cpu_row_pool_bench -- verify`
fn verify_shape_bench(threads: usize, reps: usize) {
    shape_bench(threads, reps, 4, 5, 32, 128);
}

fn shape_bench(
    threads: usize,
    reps: usize,
    nexpert: usize,
    m: usize,
    chunk_gu: usize,
    chunk_d: usize,
) {
    let (hidden, inter) = (2048usize, 512usize);
    let owners: Vec<Expert> = (0..nexpert)
        .map(|e| Expert::new(e * 31 + 7, inter, hidden))
        .collect();
    let mut works: Vec<Work<'_>> = owners
        .iter()
        .map(|o| Work {
            gate: AwqExpert {
                w: &o.gw,
                scale: &o.gs,
                zp: &o.gz,
                rows: inter,
                cols: hidden,
            },
            up: AwqExpert {
                w: &o.uw,
                scale: &o.us,
                zp: &o.uz,
                rows: inter,
                cols: hidden,
            },
            down: AwqExpert {
                w: &o.dw,
                scale: &o.ds,
                zp: &o.dz,
                rows: hidden,
                cols: inter,
            },
            g: vec![0.0; inter],
            u: vec![0.0; inter],
            act: vec![0.0; inter],
            y: vec![0.0; hidden],
        })
        .collect();
    // m 个激活行（同一个 expert 的 m 个 token 行）
    let xq: Vec<QuantAct> = (0..m)
        .map(|r| {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i + r * 13) as f32) * 0.017).sin())
                .collect();
            QuantAct::quantize(&[x.as_slice()], hidden).expect("xq")
        })
        .collect();
    let qa: Vec<QuantAct> = (0..m)
        .map(|_| QuantAct::zeroed(inter).expect("qa"))
        .collect();

    // slot 布局：每 expert 的 m 行各占一段
    let per = 3 * inter + hidden;
    let mut buf = vec![0.0f32; nexpert * m * per];
    let base = buf.as_mut_ptr() as usize;
    let mut slots = Vec::with_capacity(nexpert * m);
    for e in 0..nexpert {
        for a in 0..m {
            let off = (e * m + a) * per;
            slots.push(RowSlot {
                xq: Some(xq[a].desc()),
                qa: Some(qa[a].desc()),
                g: base + off * 4,
                u: base + (off + inter) * 4,
                act: base + (off + 2 * inter) * 4,
                y: base + (off + 3 * inter) * 4,
            });
        }
    }
    let groups: Vec<ExpertMlpDesc> = works
        .iter()
        .take(nexpert)
        .map(|w| ExpertMlpDesc {
            gate: ExpertDesc::new(&w.gate),
            up: ExpertDesc::new(&w.up),
            down: ExpertDesc::new(&w.down),
        })
        .collect();
    let build = |phase: u8, chunk: usize| -> Vec<RowTask> {
        let rows = if phase == 0 { inter } else { hidden };
        let mut tasks = Vec::new();
        for e in 0..nexpert {
            for r0 in (0..rows).step_by(chunk) {
                tasks.push(RowTask {
                    phase,
                    group: e,
                    r0,
                    r1: (r0 + chunk).min(rows),
                    slot0: e * m,
                    nslots: m,
                });
            }
        }
        tasks
    };
    let unique_mb = nexpert as f64
        * (inter as f64 * hidden as f64 / 2.0
            + inter as f64 * hidden as f64 / 2.0
            + hidden as f64 * inter as f64 / 2.0)
        / 1e6;
    let pool = CpuRowPool::new(threads).expect("pool");
    for it in 0..3 {
        let (mut p0, mut p1) = (0.0f64, 0.0f64);
        for _ in 0..reps {
            let t0 = Instant::now();
            let b0 = build_batch_verify(&build, 0, chunk_gu, &slots, &groups);
            pool.run(&b0).expect("p0");
            let t1 = Instant::now();
            let b1 = build_batch_verify(&build, 1, chunk_d, &slots, &groups);
            pool.run(&b1).expect("p1");
            let t2 = Instant::now();
            p0 += (t1 - t0).as_secs_f64();
            p1 += (t2 - t1).as_secs_f64();
        }
        let tot = p0 + p1;
        eprintln!(
            "[shape] e={nexpert} m={m} it{it} th={threads} gu={chunk_gu} d={chunk_d} p0={:6.1} p1={:6.1} total={:6.1} µs/层  {:.1} GB/s（权重唯一字节）",
            p0 * 1e6 / reps as f64,
            p1 * 1e6 / reps as f64,
            tot * 1e6 / reps as f64,
            unique_mb / 1e3 / (tot / reps as f64)
        );
    }
    let _ = &mut works;
    let _ = &mut buf;
}

fn build_batch_verify(
    build: &dyn Fn(u8, usize) -> Vec<RowTask>,
    phase: u8,
    chunk: usize,
    slots: &[RowSlot],
    groups: &[ExpertMlpDesc],
) -> RowBatch {
    RowBatch::new(build(phase, chunk), slots.to_vec(), groups.to_vec())
}

/// 真实 verify 形状的 dataflow 台子：每层 4 个不同 expert（m=[2,2,1,1] ⇒ entries=6）、
/// 在 200-expert 池上轮转（>L3，冷 DRAM）；只计时 `pool.run()`（对应生产 p0）。
/// `order`: 0=现役 tasks0 全段在前 / 1=按组交错（phase0+phase1）/ 2=组相序但 phase1 前置?
fn flow_bench(threads: usize, reps: usize, pool: usize, order: i32, chunk_d_n1: usize, chunk_d_n2: usize) {
    let (hidden, inter) = (2048usize, 512usize);
    let owners: Vec<Expert> = (0..pool)
        .map(|e| Expert::new(e * 17 + 3, inter, hidden))
        .collect();
    let mlps: Vec<ExpertMlpDesc> = owners
        .iter()
        .map(|o| ExpertMlpDesc {
            gate: ExpertDesc::new(&AwqExpert { w: &o.gw, scale: &o.gs, zp: &o.gz, rows: inter, cols: hidden }),
            up: ExpertDesc::new(&AwqExpert { w: &o.uw, scale: &o.us, zp: &o.uz, rows: inter, cols: hidden }),
            down: ExpertDesc::new(&AwqExpert { w: &o.dw, scale: &o.ds, zp: &o.dz, rows: hidden, cols: inter }),
        })
        .collect();
    let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.013).sin() * 0.1).collect();
    let xq: Vec<QuantAct> = (0..8)
        .map(|_| QuantAct::quantize(&[xr.as_slice()], hidden).expect("xq"))
        .collect();
    let qa: Vec<QuantAct> = (0..8)
        .map(|_| QuantAct::zeroed(inter).expect("qa"))
        .collect();
    let per = 3 * inter + hidden;
    let mut buf = vec![0.0f32; 8 * per];
    let base_ptr = buf.as_mut_ptr() as usize;
    let mvals = [2usize, 2, 1, 1];
    let poolp = CpuRowPool::new(threads).expect("pool");
    let uniq_mb = 4.0 * (3.0 * hidden as f64 * inter as f64 / 2.0) / 1e6;
    for it in 0..3 {
        let mut total = 0.0f64;
        for rep in 0..reps {
            let base = (rep * 4) % (pool - 4);
            let mut slots = Vec::new();
            let mut groups = Vec::new();
            let mut expect = Vec::new();
            let mut tasks = Vec::new();
            let mut slot_base = 0usize;
            let mut phase1_by_group: Vec<Vec<RowTask>> = Vec::new();
            for (gi, &m) in mvals.iter().enumerate() {
                let off = slot_base * per;
                for a in 0..m {
                    slots.push(RowSlot {
                        xq: Some(xq[slot_base + a].desc()),
                        qa: Some(qa[slot_base + a].desc()),
                        g: base_ptr + (off + a * per) * 4,
                        u: base_ptr + (off + a * per + inter) * 4,
                        act: base_ptr + (off + a * per + 2 * inter) * 4,
                        y: base_ptr + (off + a * per + 3 * inter) * 4,
                    });
                }
                groups.push(mlps[base + gi]);
                let mut exp = 0u32;
                let mut t0 = Vec::new();
                for r0 in (0..inter).step_by(32) {
                    t0.push(RowTask { phase: 0, group: gi, r0, r1: (r0 + 32).min(inter), slot0: slot_base, nslots: m });
                    exp += 1;
                }
                expect.push(exp);
                let chunk = match m { 1 => chunk_d_n1, 2 => chunk_d_n2, _ => 128 };
                let mut t1 = Vec::new();
                for r0 in (0..hidden).step_by(chunk) {
                    t1.push(RowTask { phase: 1, group: gi, r0, r1: (r0 + chunk).min(hidden), slot0: slot_base, nslots: m });
                }
                if order == 1 {
                    tasks.extend(t0);
                    tasks.extend(t1);
                } else {
                    tasks.extend(t0);
                    phase1_by_group.push(t1);
                }
                slot_base += m;
            }
            if order != 1 {
                for t1 in phase1_by_group {
                    tasks.extend(t1);
                }
            }
            let b = RowBatch::new_flow(tasks, slots, groups, expect);
            let t0 = Instant::now();
            poolp.run(&b).expect("flow");
            total += t0.elapsed().as_secs_f64();
        }
        let us = total * 1e6 / reps as f64;
        eprintln!(
            "[flow] it{it} th={threads} pool={pool} ord={order} n1_d={chunk_d_n1} n2_d={chunk_d_n2} order={:?} -> {us:6.1} µs/层  {:.1} GB/s（权重唯一）",
            mvals, uniq_mb / 1e3 / (total / reps as f64)
        );
    }
    let _ = &mut buf;
}

/// **micro 尺子**（2026-12-19 §29 的下一步）：**无池、无访存噪声**，单线程直接
/// 打 C 核 `rows_m`，量得「一次 512×2048×m=5 的 µs」⇒ 换算 GMAC/s。
///
/// 为什么要它：池的线程扩展是 6.8×/20（共享瓶颈），消融差异又被台子 ±12% 噪声
/// 吃掉 ⇒ 改内循环需要在**固定 L1/L2 热数据 + 无线程**的口径下 A/B。
///
/// 跑法：`cargo run --release -p owl-models --example cpu_row_pool_bench -- micro [reps]`
fn micro_bench(reps: usize, m: usize) {
    let (hidden, inter) = (2048usize, 512usize);
    let o = Expert::new(7, inter, hidden);
    let ex = AwqExpert {
        w: &o.gw,
        scale: &o.gs,
        zp: &o.gz,
        rows: inter,
        cols: hidden,
    };
    let xq: Vec<QuantAct> = (0..m)
        .map(|r| {
            let x: Vec<f32> = (0..hidden)
                .map(|i| (((i + r * 13) as f32) * 0.017).sin())
                .collect();
            QuantAct::quantize(&[x.as_slice()], hidden).expect("xq")
        })
        .collect();
    let mut ys: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; inter]).collect();
    let yp: Vec<*mut f32> = ys.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let acts: Vec<_> = xq.iter().map(|q| q.view()).collect();
    let macs = (inter * hidden * m) as f64;
    // 预热 ×3，再取 min-of-5（台子有 ±12% 的偶发，用 min 判改动）
    for _ in 0..3 {
        let _ = unsafe { ex.gemv_i8_rows_m(&acts, 0, inter, &yp) };
    }
    // **min-of-15**（2026-12-19）：本机有别的 lane 在编 Rust/跑 server，单块 30 发
    // 的 min-of-5 两次能差 7%（215↔233 µs）⇒ 块数加到 15 并同时打 p50/max，
    // 用「跨块最小」判改动，用 p50/min 的比值判当轮噪声。
    let (blocks, per) = (15usize, reps.max(1));
    let mut all: Vec<f64> = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let t0 = Instant::now();
        for _ in 0..per {
            let _ = unsafe { ex.gemv_i8_rows_m(&acts, 0, inter, &yp) };
        }
        all.push(t0.elapsed().as_secs_f64() * 1e6 / per as f64);
    }
    all.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let best = all[0];
    let p50 = all[blocks / 2];
    eprintln!(
        "[micro] 512×2048 × m={m}（gate）: **{best:.1} µs/发** · {:.1} GMAC/s 单线程 · 名义 {:.2} MAC/cycle @2.9GHz · p50 {p50:.1} / max {:.1}",
        macs / (best * 1e-6) / 1e9,
        macs / (best * 1e-6) / 2.9e9,
        all[blocks - 1]
    );
    // 权重唯一字节 512×2048/2 = 0.5 MiB ⇒ 每发带宽
    eprintln!(
        "[micro] 权重唯一 {:.2} MiB / {best:.1} µs = {:.2} GB/s（单线程；纯读参考 50 GB/s）",
        (inter * hidden / 2) as f64 / 1e6,
        (inter * hidden / 2) as f64 / (best * 1e-6) / 1e9
    );
    let _ = (&mut ys, &yp);
}

/// **激活量化台子**（2026-12-20）：桥日志 `[cpu-bridge] xq=` = t 行 × hidden 的
/// `QuantAct::requantize`。这是 CPU lane 串行链第三大项（p0/p1 之后），改成 AVX2
/// 后要一个固定口径的读数：单线程、无线程池、min-of-15。
///
/// 跑法：`cargo run --release -p owl-models --example cpu_row_pool_bench -- quant [t] [reps]`
fn quant_bench(t: usize, reps: usize) {
    let cols = 2048usize;
    let rows: Vec<Vec<f32>> = (0..t)
        .map(|r| {
            (0..cols)
                .map(|i| (((i + r * 37) as f32) * 0.011).sin() * 0.5)
                .collect()
        })
        .collect();
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let mut q = QuantAct::quantize(&refs, cols).expect("xq");
    for _ in 0..3 {
        let _ = q.requantize(&refs, cols);
    }
    let (blocks, per) = (15usize, reps.max(1));
    let mut all: Vec<f64> = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let t0 = Instant::now();
        for _ in 0..per {
            q.requantize(&refs, cols).expect("xq");
        }
        all.push(t0.elapsed().as_secs_f64() * 1e6 / per as f64);
    }
    all.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    eprintln!(
        "[quant] t={t} rows × {cols} 列: **{:.2} µs**（min-of-{blocks}）· p50 {:.2} · max {:.2}",
        all[0],
        all[blocks / 2],
        all[blocks - 1]
    );
}

fn main() {
    if std::env::args().any(|a| a == "flow") {
        let nums: Vec<usize> = std::env::args()
            .skip(2)
            .filter_map(|a| a.parse().ok())
            .collect();
        let th = nums.first().copied().unwrap_or(22);
        let reps = nums.get(1).copied().unwrap_or(40);
        let pool = nums.get(2).copied().unwrap_or(200);
        let ord = nums.get(3).copied().unwrap_or(0) as i32;
        let d1 = nums.get(4).copied().unwrap_or(512);
        let d2 = nums.get(5).copied().unwrap_or(256);
        flow_bench(th, reps, pool, ord, d1, d2);
        return;
    }
    if std::env::args().any(|a| a == "micro") {
        let nums: Vec<usize> = std::env::args()
            .skip(2)
            .filter_map(|a| a.parse().ok())
            .collect();
        let reps = nums.first().copied().unwrap_or(20);
        let ms: Vec<usize> = if nums.len() > 1 {
            nums[1..].to_vec()
        } else {
            vec![5]
        };
        for m in ms {
            micro_bench(reps, m);
        }
        return;
    }
    if std::env::args().any(|a| a == "quant") {
        let nums: Vec<usize> = std::env::args()
            .skip(2)
            .filter_map(|a| a.parse().ok())
            .collect();
        let t = nums.first().copied().unwrap_or(5);
        let reps = nums.get(1).copied().unwrap_or(20);
        quant_bench(t, reps);
        return;
    }
    if std::env::args().any(|a| a == "prod") {
        let nums: Vec<usize> = std::env::args()
            .skip(2)
            .filter_map(|a| a.parse().ok())
            .collect();
        let th = nums.first().copied().unwrap_or(20);
        let ne = nums.get(1).copied().unwrap_or(2);
        let m = nums.get(2).copied().unwrap_or(1);
        let reps = nums.get(3).copied().unwrap_or(200);
        let cgu = nums.get(4).copied().unwrap_or(32);
        let cd = nums.get(5).copied().unwrap_or(128);
        shape_bench(th, reps, ne, m, cgu, cd);
        return;
    }
    if std::env::args().any(|a| a == "verify") {
        let th: Vec<usize> = std::env::args()
            .skip(2)
            .filter_map(|a| a.parse().ok())
            .collect();
        for t in if th.is_empty() { vec![20] } else { th } {
            verify_shape_bench(t, 50);
        }
        return;
    }
    let (hidden, inter, nexpert, _threads, reps) = (2048usize, 512usize, 8usize, 23usize, 100usize);
    let owners: Vec<Expert> = (0..nexpert)
        .map(|e| Expert::new(e * 17 + 1, inter, hidden))
        .collect();
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i as f32) * 0.013).sin() * 0.1)
        .collect();
    let mut works: Vec<Work<'_>> = owners
        .iter()
        .map(|o| Work {
            gate: AwqExpert {
                w: &o.gw,
                scale: &o.gs,
                zp: &o.gz,
                rows: inter,
                cols: hidden,
            },
            up: AwqExpert {
                w: &o.uw,
                scale: &o.us,
                zp: &o.uz,
                rows: inter,
                cols: hidden,
            },
            down: AwqExpert {
                w: &o.dw,
                scale: &o.ds,
                zp: &o.dz,
                rows: hidden,
                cols: inter,
            },
            g: vec![0.0; inter],
            u: vec![0.0; inter],
            act: vec![0.0; inter],
            y: vec![0.0; hidden],
        })
        .collect();

    // 单线程串行对照：4 个 expert × 三件套。
    let xq = QuantAct::quantize(&[&x], hidden).expect("quantize");
    let serial_start = Instant::now();
    for w in works.iter_mut() {
        w.gate.gemv_i8_serial(&xq, 0, &mut w.g).expect("gate");
        w.up.gemv_i8_serial(&xq, 0, &mut w.u).expect("up");
        for r in 0..inter {
            let gi = w.g[r];
            w.act[r] = (gi / (1.0 + (-gi).exp())) * w.u[r];
        }
        let qa = QuantAct::quantize(&[w.act.as_slice()], inter).expect("qa");
        w.down.gemv_i8_serial(&qa, 0, &mut w.y).expect("down");
    }
    let _serial = serial_start.elapsed().as_secs_f64();

    let bytes = 3.0 * hidden as f64 * inter as f64 * nexpert as f64 / 2.0;
    for threads in [8usize, 12, 16, 20, 23, 24, 32, 40, 47] {
        let pool = CpuRowPool::new(threads).expect("pool");
        for (chunk_gu, chunk_d) in [
            (8, 16),
            (8, 32),
            (16, 32),
            (16, 64),
            (32, 128),
            (64, 256),
            (128, 512),
            (512, 2048),
        ] {
            let mut p0 = 0.0f64;
            let mut quant = 0.0f64;
            let mut p1 = 0.0f64;
            for _ in 0..reps {
                let t0 = Instant::now();
                let xq = QuantAct::quantize(&[&x], hidden).expect("xq");
                let b0 = build_batch(&mut works, 0, inter, hidden, chunk_gu, chunk_d, &xq, &[]);
                pool.run(&b0).expect("p0");
                let t1 = Instant::now();

                let mut qas = Vec::with_capacity(works.len());
                for w in works.iter_mut() {
                    for r in 0..inter {
                        let gi = w.g[r];
                        w.act[r] = (gi / (1.0 + (-gi).exp())) * w.u[r];
                    }
                    qas.push(Some(
                        QuantAct::quantize(&[w.act.as_slice()], inter).expect("qa"),
                    ));
                }
                let t2 = Instant::now();

                let b1 = build_batch(&mut works, 1, inter, hidden, chunk_gu, chunk_d, &xq, &qas);
                pool.run(&b1).expect("p1");
                let t3 = Instant::now();
                p0 += (t1 - t0).as_secs_f64();
                quant += (t2 - t1).as_secs_f64();
                p1 += (t3 - t2).as_secs_f64();
            }
            let n = reps as f64;
            let total = p0 + quant + p1;
            eprintln!(
            "[cpu-row] th={threads:<2} gu={chunk_gu:<2} d={chunk_d:<3} p0={:6.3} quant={:6.3} p1={:6.3} total={:6.3}ms  {:5.1} GB/s",
            p0 / n * 1e3,
            quant / n * 1e3,
            p1 / n * 1e3,
            total / n * 1e3,
            bytes * n / total / 1e9
        );
        }
    }

    // Pure sequential-read ceiling: same 23 workers, same total bytes, no
    // nibble decode.  If this is near the kernel's 40 GB/s, the kernel is
    // memory/latency bound; if it is much higher, the decode is the cost.
    let mut flat: Vec<&[u8]> = Vec::new();
    for o in &owners {
        flat.push(&o.gw);
        flat.push(&o.uw);
        flat.push(&o.dw);
    }
    let total_bytes: usize = flat.iter().map(|b| b.len()).sum();
    for nthread in [1usize, 8, 16, 23] {
        let reps_read = 100usize;
        let t0 = Instant::now();
        std::thread::scope(|sc| {
            for tid in 0..nthread {
                let flat = &flat;
                sc.spawn(move || {
                    let mut acc = 0u64;
                    for _ in 0..reps_read {
                        for b in flat.iter() {
                            let chunk = b.len() / nthread;
                            let lo = tid * chunk;
                            let hi = if tid + 1 == nthread {
                                b.len()
                            } else {
                                lo + chunk
                            };
                            let s = &b[lo..hi];
                            let mut i = 0;
                            while i + 8 <= s.len() {
                                acc = acc.wrapping_add(u64::from_le_bytes(
                                    s[i..i + 8].try_into().unwrap(),
                                ));
                                i += 8;
                            }
                        }
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[cpu-read] threads={nthread:<2} {:5.1} GB/s",
            total_bytes as f64 * reps_read as f64 / dt / 1e9
        );
    }
}
