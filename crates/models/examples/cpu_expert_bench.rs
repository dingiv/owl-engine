//! **CPU 冷专家前向台**（2026-12-08；对标 Strata CPU pool 的 `native_gu_rows`/`native_down_rows`）。
//!
//! 只测 CPU 腿，不启 server、不碰 GPU：
//!   `paged_cpu::awq_expert_forward` = gate/up → SiLU·mul → down
//!   真 Qwen4 几何 H=2048 / I=512，AWQ-INT4 g32 合成权重。
//!
//! 目的：拿到「一个冷专家在 n 行激活上要多少 ms」，用它定 CPU share 的
//! rows_max 门槛（Strata 的 32-token 门就是按这个账算的）。
//!
//! 跑法：
//!   `cargo run --release -p owl-models --example cpu_expert_bench`

use owl_models::layers::qwen4::moe::paged_cpu::{awq_expert_forward, AwqExpert};
use rayon::prelude::*;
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

fn main() {
    let (hidden, inter) = (2048usize, 512usize);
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
    let (gw, gs, gz) = mk(inter, hidden, 1);
    let (uw, us, uz) = mk(inter, hidden, 2);
    let (dw, ds, dz) = mk(hidden, inter, 3);
    let gate = AwqExpert {
        w: &gw,
        scale: &gs,
        zp: &gz,
        rows: inter,
        cols: hidden,
    };
    let up = AwqExpert {
        w: &uw,
        scale: &us,
        zp: &uz,
        rows: inter,
        cols: hidden,
    };
    let down = AwqExpert {
        w: &dw,
        scale: &ds,
        zp: &dz,
        rows: hidden,
        cols: inter,
    };

    eprintln!(
        "[cpu-moe] rayon threads={} · 单专家 nibble+scale+zp = {:.2} MiB",
        rayon::current_num_threads(),
        (3 * hidden * inter / 2) as f64 / (1u64 << 20) as f64
    );
    for nrows in [1usize, 4, 8, 16, 32, 64] {
        let xs: Vec<Vec<f32>> = (0..nrows)
            .map(|r| {
                (0..hidden)
                    .map(|i| ((i + r) as f32 * 0.013).sin())
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        // warmup
        let _ = awq_expert_forward(gate, up, down, &refs).expect("forward");
        let reps = 5;
        let t = Instant::now();
        for _ in 0..reps {
            let _ = awq_expert_forward(gate, up, down, &refs).expect("forward");
        }
        let dt = t.elapsed().as_secs_f64() / reps as f64;
        let macs = 3.0 * (hidden * inter) as f64 * nrows as f64;
        eprintln!(
            "[cpu-moe] rows={nrows:<3} {:8.3} ms/专家 | {:6.1} GFLOPS | per-row {:7.3} ms",
            dt * 1e3,
            macs * 2.0 / dt / 1e9,
            dt * 1e3 / nrows as f64
        );
    }
    // keep rayon linked even if the loop is optimized in an empty build
    let _ = (0..1).into_par_iter().sum::<i32>();
}
