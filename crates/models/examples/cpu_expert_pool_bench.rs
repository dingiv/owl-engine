//! **CPU expert pool 基准**（2026-12-08，P0）。
//!
//! 只测 CPU 腿：一 worker 一 expert、单线程 AVX2 核、pinned host bank 视图。
//! 目的是回答两个问题：
//!
//! 1. 单 expert 的 serial 核在 1/8/32 行上多少 ms；
//! 2. 1/8/23 个 expert 并发时，pool 是否真的铺开（wall vs 进程 CPU 时间）。
//!
//! 跑法：
//! ```bash
//! cargo run --release -p owl-models --example cpu_expert_pool_bench
//! ```
//!
//! 不做 GPU、不启 server；真 Qwen4 几何 H=2048 / I=512，AWQ-INT4 g32 合成权重。

use owl_models::layers::qwen4::moe::cpu_pool::{CpuExpertMath, CpuJob, CpuPool};
use owl_models::layers::qwen4::moe::paged_cpu::{
    awq_expert_forward, awq_expert_forward_serial, AwqHostPtrs, HostRegion,
};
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

/// 进程累计 CPU 时间（user+sys，秒）；无 libc 读取失败则 0。
fn cpu_seconds() -> f64 {
    #[cfg(unix)]
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
            return tv(ru.ru_utime) + tv(ru.ru_stime);
        }
    }
    0.0
}

fn main() {
    let (hidden, inter, experts) = (2048usize, 512usize, 23usize);
    let threads = 23usize;
    let mk = |rows: usize, cols: usize, seed: usize| {
        let g = cols / 32;
        (
            nibbles(rows * (cols / 2), seed),
            bf16s(
                &(0..rows * g)
                    .map(|i| 0.004 + (i % 7) as f32 * 0.001)
                    .collect::<Vec<_>>(),
            ),
            zpw(rows, g, seed),
        )
    };
    let (gw, gs, gz) = mk(experts * inter, hidden, 1);
    let (uw, us, uz) = mk(experts * inter, hidden, 2);
    let (dw, ds, dz) = mk(experts * hidden, inter, 3);
    let ptrs = AwqHostPtrs {
        gate: HostRegion {
            ptr: gw.as_ptr() as usize,
            bytes: gw.len(),
        },
        up: HostRegion {
            ptr: uw.as_ptr() as usize,
            bytes: uw.len(),
        },
        down: HostRegion {
            ptr: dw.as_ptr() as usize,
            bytes: dw.len(),
        },
        gate_scale: HostRegion {
            ptr: gs.as_ptr() as usize,
            bytes: gs.len() * 2,
        },
        up_scale: HostRegion {
            ptr: us.as_ptr() as usize,
            bytes: us.len() * 2,
        },
        down_scale: HostRegion {
            ptr: ds.as_ptr() as usize,
            bytes: ds.len() * 2,
        },
        gate_zp: HostRegion {
            ptr: gz.as_ptr() as usize,
            bytes: gz.len() * 4,
        },
        up_zp: HostRegion {
            ptr: uz.as_ptr() as usize,
            bytes: uz.len() * 4,
        },
        down_zp: HostRegion {
            ptr: dz.as_ptr() as usize,
            bytes: dz.len() * 4,
        },
        experts,
        hidden,
        intermediate: inter,
    };

    eprintln!(
        "[cpu-pool] H={hidden} I={inter} E={experts} threads={threads} • 权重 {:.2} MiB",
        (gw.len()
            + uw.len()
            + dw.len()
            + gs.len()
            + us.len()
            + ds.len()
            + gz.len()
            + uz.len()
            + dz.len()) as f64
            / (1u64 << 20) as f64
    );

    // 口径门：pool 的 serial 结果必须与单线程参考一致（不是容差门 —— 同一核
    // 同一算术，差异只可能是 bug）。顺便对拍 Rayon 版，确认行级语义相同。
    let nrows = 8usize;
    let xs: Arc<Vec<f32>> = Arc::new(
        (0..nrows * hidden)
            .map(|i| ((i as f32) * 0.013).sin())
            .collect(),
    );
    let rows: Vec<usize> = (0..nrows).collect();
    let views: Vec<&[f32]> = rows
        .iter()
        .map(|&r| &xs[r * hidden..(r + 1) * hidden])
        .collect();
    let (gate, up, down) = ptrs.expert_mlp(0).expect("expert 0 view");
    let want_serial = awq_expert_forward_serial(gate, up, down, &views).expect("serial ref");
    let want_parallel = awq_expert_forward(gate, up, down, &views).expect("rayon ref");

    let pool = CpuPool::new(threads).expect("pool");
    let job = CpuJob::new(0, 0, ptrs, Arc::clone(&xs), rows.clone()).expect("job");
    pool.submit(vec![job]).expect("submit");
    let got = pool.wait().expect("wait");
    assert_eq!(got.len(), 1);
    let mut max_d = 0.0f32;
    for (r, row) in got[0].out.chunks_exact(hidden).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            max_d = max_d.max((v - want_serial[r][c]).abs());
            max_d = max_d.max((v - want_parallel[r][c]).abs());
        }
    }
    eprintln!("[cpu-pool] 口径门 max|Δ| = {max_d:.3e}（serial / rayon 双参考）");
    assert!(max_d == 0.0, "pool 与参考不逐位一致：{max_d}");
    drop(pool);

    // 只测 serial 单 expert（pool=1）的基线；避免 pool 结果被线程数混淆。
    let one = CpuPool::new(1).expect("pool1");
    for n in [1usize, 8, 32] {
        let x: Arc<Vec<f32>> = Arc::new(
            (0..n * hidden)
                .map(|i| ((i as f32) * 0.011).cos())
                .collect(),
        );
        let rows: Vec<usize> = (0..n).collect();
        let warm = CpuJob::new(0, 0, ptrs, Arc::clone(&x), rows.clone()).unwrap();
        one.submit(vec![warm]).unwrap();
        let _ = one.wait().unwrap();
        let reps = 3;
        let t = Instant::now();
        for _ in 0..reps {
            let j = CpuJob::new(0, 0, ptrs, Arc::clone(&x), rows.clone()).unwrap();
            one.submit(vec![j]).unwrap();
            let _ = one.wait().unwrap();
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        let macs = 3.0 * (hidden * inter) as f64 * n as f64;
        eprintln!(
            "[cpu-pool] serial rows={n:<3} {:8.3} ms/expert | {:6.1} GFLOPS | per-row {:6.3} ms",
            dt * 1e3,
            macs * 2.0 / dt / 1e9,
            dt * 1e3 / n as f64
        );
    }
    drop(one);

    // 并发：n 个 expert 同时算 nrows 行；wall 与进程 CPU 时间比 = 实际铺开度。
    let pool = CpuPool::new(threads).expect("pool");
    for n in [1usize, 8, 23] {
        if n > experts {
            continue;
        }
        for nrows in [1usize, 8, 32] {
            let x: Arc<Vec<f32>> = Arc::new(
                (0..nrows * hidden)
                    .map(|i| ((i as f32) * 0.017).sin())
                    .collect(),
            );
            let rows: Vec<usize> = (0..nrows).collect();
            let make_jobs = || {
                (0..n)
                    .map(|e| CpuJob::new(0, e, ptrs, Arc::clone(&x), rows.clone()).unwrap())
                    .collect::<Vec<_>>()
            };
            // warmup
            pool.submit(make_jobs()).unwrap();
            let _ = pool.wait().unwrap();
            let reps = 3;
            let c0 = cpu_seconds();
            let t = Instant::now();
            for _ in 0..reps {
                pool.submit(make_jobs()).unwrap();
                let _ = pool.wait().unwrap();
            }
            let wall = t.elapsed().as_secs_f64() / reps as f64;
            let cpu = (cpu_seconds() - c0) / reps as f64;
            let total_macs = n as f64 * nrows as f64 * 3.0 * (hidden * inter) as f64;
            eprintln!(
                "[cpu-pool] experts={n:<2} rows={nrows:<3} wall {:8.3} ms | {:7.1} GFLOPS | cpu/wall {:.2}× | per-expert {:6.3} ms",
                wall * 1e3,
                total_macs * 2.0 / wall / 1e9,
                if wall > 0.0 { cpu / wall } else { 0.0 },
                wall * 1e3 / n as f64
            );
        }
    }

    // P3：per-group int8 的 pool 吞吐（同 23 worker；只报速度，精度门槛
    // 由 `cpu_expert_int8_bench` 单独给）。
    let pool = CpuPool::new_with_math(threads, CpuExpertMath::I8).expect("pool i8");
    for nrows in [1usize, 8, 32] {
        let x: Arc<Vec<f32>> = Arc::new(
            (0..nrows * hidden)
                .map(|i| ((i as f32) * 0.019).sin())
                .collect(),
        );
        let rows: Vec<usize> = (0..nrows).collect();
        let make_jobs = || {
            (0..experts)
                .map(|e| CpuJob::new(0, e, ptrs, Arc::clone(&x), rows.clone()).unwrap())
                .collect::<Vec<_>>()
        };
        pool.submit(make_jobs()).unwrap();
        let _ = pool.wait().unwrap();
        let reps = 3;
        let t = Instant::now();
        for _ in 0..reps {
            pool.submit(make_jobs()).unwrap();
            let _ = pool.wait().unwrap();
        }
        let wall = t.elapsed().as_secs_f64() / reps as f64;
        let total_macs = experts as f64 * nrows as f64 * 3.0 * (hidden * inter) as f64;
        eprintln!(
            "[cpu-pool-i8] experts={experts} rows={nrows:<3} wall {:8.3} ms | {:7.1} GFLOPS | per-expert {:6.3} ms",
            wall * 1e3,
            total_macs * 2.0 / wall / 1e9,
            wall * 1e3 / experts as f64
        );
    }
}
