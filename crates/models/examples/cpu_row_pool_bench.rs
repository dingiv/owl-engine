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

use owl_models::layers::qwen4::moe::cpu_row_pool::{CpuRowPool, ExpertDesc, RowBatch, RowTask};
use owl_models::layers::qwen4::moe::paged_cpu::{AwqExpert, QuantAct};
use std::sync::Arc;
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

fn build_tasks(
    works: &mut [Work<'_>],
    phase: u8,
    inter: usize,
    hidden: usize,
    chunk_gu: usize,
    chunk_d: usize,
) -> Vec<RowTask> {
    let mut tasks = Vec::new();
    for (wi, w) in works.iter_mut().enumerate() {
        let gate = ExpertDesc::new(&w.gate);
        let up = ExpertDesc::new(&w.up);
        let down = ExpertDesc::new(&w.down);
        let (rows, chunk, g, u, y) = if phase == 0 {
            (
                inter,
                chunk_gu,
                w.g.as_mut_ptr(),
                w.u.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        } else {
            (
                hidden,
                chunk_d,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                w.y.as_mut_ptr(),
            )
        };
        for r0 in (0..rows).step_by(chunk) {
            let r1 = (r0 + chunk).min(rows);
            tasks.push(RowTask {
                phase,
                expert: wi,
                gate,
                up,
                down,
                r0,
                r1,
                g: unsafe { g.add(r0) } as usize,
                u: unsafe { u.add(r0) } as usize,
                y: unsafe { y.add(r0) } as usize,
            });
        }
    }
    tasks
}

fn main() {
    let (hidden, inter, nexpert, threads, reps) = (2048usize, 512usize, 8usize, 23usize, 100usize);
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
                let tasks = build_tasks(&mut works, 0, inter, hidden, chunk_gu, chunk_d);
                let mut b0 = RowBatch::new(tasks);
                b0.xq = Some(QuantAct::quantize(&[&x], hidden).expect("xq"));
                pool.run(Arc::new(b0)).expect("p0");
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

                let tasks = build_tasks(&mut works, 1, inter, hidden, chunk_gu, chunk_d);
                let mut b1 = RowBatch::new(tasks);
                b1.qa = qas;
                pool.run(Arc::new(b1)).expect("p1");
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
