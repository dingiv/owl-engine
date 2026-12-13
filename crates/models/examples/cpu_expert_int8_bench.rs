//! **CPU 专家 int8 基准**（P3；2026-12-08）。
//!
//! 对比同一份 AWQ 权重下的 f32 AVX2 与 per-group int8 AVX2：
//! - 速度：ms/expert、GFLOPS；
//! - 精度：max|Δ| / max|ref|（int8 的量化误差，不是实现误差）。
//!
//! 跑法：
//! ```bash
//! cargo run --release -p owl-models --example cpu_expert_int8_bench
//! ```

use owl_models::layers::qwen4::moe::paged_cpu::{
    awq_expert_forward_i8_serial, awq_expert_forward_serial, AwqExpert,
};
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

    eprintln!("[cpu-i8] H={hidden} I={inter} · per-group int8");
    for nrows in [1usize, 8, 32] {
        let xs: Vec<Vec<f32>> = (0..nrows)
            .map(|r| {
                (0..hidden)
                    .map(|i| ((i + r * 17) as f32 * 0.013).sin())
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let f32_out = awq_expert_forward_serial(gate, up, down, &refs).expect("f32");
        let i8_out = awq_expert_forward_i8_serial(gate, up, down, &refs).expect("int8");
        let (mut worst, mut max_ref) = (0.0f32, 0.0f32);
        for (a, b) in f32_out.iter().zip(&i8_out) {
            for (x, y) in a.iter().zip(b) {
                worst = worst.max((x - y).abs());
                max_ref = max_ref.max(x.abs());
                assert!(y.is_finite(), "int8 输出非有限");
            }
        }
        let time = |f: &dyn Fn() -> Vec<Vec<f32>>| {
            let _ = f(); // warmup
            let reps = 3;
            let t = Instant::now();
            for _ in 0..reps {
                let _ = f();
            }
            t.elapsed().as_secs_f64() / reps as f64
        };
        let tf = time(&|| awq_expert_forward_serial(gate, up, down, &refs).unwrap());
        let ti = time(&|| awq_expert_forward_i8_serial(gate, up, down, &refs).unwrap());
        let macs = 3.0 * (hidden * inter) as f64 * nrows as f64;
        eprintln!(
            "[cpu-i8] rows={nrows:<3} f32 {:.3} ms ({:5.1} GF) | i8 {:.3} ms ({:5.1} GF, {:.2}×) | max|Δ| {worst:.3e} ({:.2}% ref {max_ref:.3e})",
            tf * 1e3,
            macs * 2.0 / tf / 1e9,
            ti * 1e3,
            macs * 2.0 / ti / 1e9,
            tf / ti,
            worst / max_ref * 100.0,
        );
    }
}
