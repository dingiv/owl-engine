//! **FI(FlashInfer FA2)f16 prefill × 滑窗 × 环形页表** 探针（2026-12-03 M0）。
//!
//! 为什么单开一道门：Spark-X2.6-4B 的 27 个滑窗层（window=512）当前落 native
//! chunked，M1 要切到 FI。切之前必须先钉死三件事，而这三点**现有探针一个都不覆盖**
//! （`fi_prefill_probe` 只测 window=−1 + 线性页表）：
//!
//! ```text
//! ① 窗口边界：FI 的 `window_left` 是“可见 token 数 − 1”（上游语义），
//!    与 native 的 `self.window`（512）差一；差一 = 每行多/少一个 token，
//!    ctx=513/545 这类边界档会直接显形。
//! ② 越窗空瓦片：plan 用 `effective_kv_len = min(window_left+cta_tile_q, kv_len)`
//!    收缩瓦片数；`chunk_start` 会被 clamp 到 kv_len ⇒ 空 partial。若 plan 与
//!    run 的窗口不同源，merge 会吃掉陈旧/未初始化 partial（静默错值）。
//! ③ 环页表：生产 SWA 池是 53 页逻辑环，`indices[i] = i % ring`，**页号会别名**
//!    （i 与 i+ring 指向同一物理页）。窗口外别名页只能靠掩码不读；窗口内
//!    必须恰好落在 ring 里那一段。
//! ```
//!
//! 形状 = Spark 生产几何（hq 16 / hkv 4 / hd 256 / page 32 / kNHD f16 池）。
//! 判据 = 与 host f32 参考 `max|Δ| ≤ gate`（默认 1e-2；half 累加档 2e-2）。
//!
//! 运行：
//! `OWL_TEST_DEVICE=<nvidia-smi 序> cargo test --release -p owl-kernels \
//!  --features device,flashinfer,arch-sm89 --test fi_window_probe -- --test-threads=1 --nocapture`
//!
//! 可选：`FI_WIN_ONLY=1025` 只跑该 ctx；`FI_WIN_GATE=…` 覆写数值门；
//! `FI_WIN_ITERS=n` 改计时轮数；`FI_SPLIT_KV=0` 关 split-kv（适配器读 env）。

#![cfg(feature = "device")]

mod fi_support;

use fi_support::{f16_to_f32, TestRes};
use owl_macros::owl_test;

use std::time::Instant;

use owl_kernels::contract::{Arg, Dtype, KernelSource, LaunchMsg};
use owl_kernels::device::Exec;

// ============================================================================
// 几何（Spark-X2.6-4B 生产档；与 `config.json` 同源）
// ============================================================================
const PAGE: usize = 32;
const HQ: usize = 16; // num_attention_heads
const HKV: usize = 4; // num_key_value_heads（GQA 4）
const HD: usize = 256;
/// Spark 的滑窗（HF `sliding_window`）；0 = 全窗对照臂。
const WINDOW: usize = 512;

// ============================================================================
// 数据与 host 参考
// ============================================================================
fn lcg_f16(n: usize, seed: u32) -> Vec<u16> {
    let mut x = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            // 与 fi_prefill_probe 同分布：±0.5 内的小量级（softmax 不饱和）
            let f = ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5;
            half::f16::from_f32(f * 0.5).to_bits()
        })
        .collect()
}

/// 可见区间（FI 语义：`window_left = window − 1` ⇒ 保留最后 `window` 个 token）。
fn visible_lo(pos: usize, window: usize) -> usize {
    if window == 0 {
        0
    } else {
        (pos + 1).saturating_sub(window)
    }
}

/// host f32 参考：kNHD + **逻辑环页表** `page = (i / PAGE) % ring`。
///
/// 行 s 的绝对位置 = `ctx − t + s`（chunked prefill 因果尾对齐）；
/// 可见 `[max(0, pos+1−window), pos]`（window=0 ⇒ 全前缀）。
fn host_ref_ring(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    t: usize,
    ctx: usize,
    window: usize,
    ring: usize,
) -> Vec<f32> {
    let qf: Vec<f32> = q.iter().map(|&b| f16_to_f32(b)).collect();
    let kf: Vec<f32> = k.iter().map(|&b| f16_to_f32(b)).collect();
    let vf: Vec<f32> = v.iter().map(|&b| f16_to_f32(b)).collect();
    let kbs = HKV * HD * PAGE;
    let scale = 1.0 / (HD as f32).sqrt();
    let mut out = vec![0f32; t * HQ * HD];
    for s in 0..t {
        let pos = ctx - t + s;
        let lo = visible_lo(pos, window);
        let len = pos - lo + 1;
        for h in 0..HQ {
            let kvh = h / (HQ / HKV);
            let mut qk = vec![0f32; len];
            for (j, b) in (lo..=pos).enumerate() {
                let page = (b / PAGE) % ring;
                let row = b % PAGE;
                let mut acc = 0f32;
                for d in 0..HD {
                    let kidx = page * kbs + row * (HKV * HD) + kvh * HD + d;
                    acc += qf[(s * HQ + h) * HD + d] * kf[kidx];
                }
                qk[j] = acc * scale;
            }
            let m = qk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = qk.iter().map(|&x| (x - m).exp()).sum();
            for d in 0..HD {
                let mut acc = 0f32;
                for (j, b) in (lo..=pos).enumerate() {
                    let page = (b / PAGE) % ring;
                    let row = b % PAGE;
                    let vidx = page * kbs + row * (HKV * HD) + kvh * HD + d;
                    acc += (qk[j] - m).exp() * vf[vidx];
                }
                out[(s * HQ + h) * HD + d] = acc / l;
            }
        }
    }
    out
}

// ============================================================================
// 一次发射 + 对拍
// ============================================================================
struct Case {
    t: usize,
    ctx: usize,
    window: usize,
    tag: &'static str,
    /// false = 只量时间（长 ctx 全窗的 host 参考是 O(ctx²)，不在探针里烧）
    host_check: bool,
}

/// 边界族必须齐（差一/对齐/越窗三类各来一条）：
/// - `ctx=513`：窗口恰好吞掉首 token（`lo=1`）——差一即错；
/// - `ctx=544`：`window + page`，窗口起点落在页边界；
/// - `ctx=1024`：窗口起点**页对齐**（旧 v2 分区 bug 的假绿点，这里也放一条）；
/// - `ctx=1025/1536/4096`：非对齐/多页越窗/长 ctx；
/// - `t=512 × ctx=1024/1536`：chunked prefill 的**逐行**窗口（q 行位置不同）；
/// - `window=0 × ctx=1025`：对照臂（全窗前缀必须与 FI 关窗路径一致）。
const CASES: &[Case] = &[
    Case {
        t: 1,
        ctx: 512,
        window: WINDOW,
        tag: "t1-ctx512-w512",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 513,
        window: WINDOW,
        tag: "t1-ctx513-w512(lo=1)",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 544,
        window: WINDOW,
        tag: "t1-ctx544-w512(页边界)",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 1024,
        window: WINDOW,
        tag: "t1-ctx1024-w512(对齐)",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 1025,
        window: WINDOW,
        tag: "t1-ctx1025-w512",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 1536,
        window: WINDOW,
        tag: "t1-ctx1536-w512",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 4096,
        window: WINDOW,
        tag: "t1-ctx4096-w512",
        host_check: true,
    },
    Case {
        t: 512,
        ctx: 1024,
        window: WINDOW,
        tag: "t512-ctx1024-w512",
        host_check: true,
    },
    Case {
        t: 512,
        ctx: 1536,
        window: WINDOW,
        tag: "t512-ctx1536-w512",
        host_check: true,
    },
    Case {
        t: 1,
        ctx: 1025,
        window: 0,
        tag: "t1-ctx1025-w0(对照)",
        host_check: true,
    },
    // ── 长 ctx：窗口的**收益面**（数值门靠上面的边界族；这两档看时间）──
    Case {
        t: 512,
        ctx: 32768,
        window: WINDOW,
        tag: "t512-ctx32k-w512",
        host_check: true,
    },
    Case {
        t: 512,
        ctx: 32768,
        window: 0,
        tag: "t512-ctx32k-w0(对照)",
        host_check: false,
    },
    Case {
        t: 512,
        ctx: 131072,
        window: WINDOW,
        tag: "t512-ctx128k-w512",
        host_check: true,
    },
    Case {
        t: 512,
        ctx: 131072,
        window: 0,
        tag: "t512-ctx128k-w0(对照)",
        host_check: false,
    },
    // Spark 生产 chunk（prefill_chunk=1024）× 32k：环页数 50 ≤ 生产 53（窗口+chunk+tail）。
    Case {
        t: 1024,
        ctx: 32768,
        window: WINDOW,
        tag: "t1024-ctx32k-w512(生产chunk)",
        host_check: true,
    },
];

fn run_case(c: &Case) -> f64 {
    let t = c.t;
    let ctx = c.ctx;
    let nb = ctx.div_ceil(PAGE);
    // 环页数：窗口 + 本 chunk 必须**无别名**地装进环（生产 SWA 池同构：
    // ring 只要覆盖「窗口 + chunk」即可；窗口外的逻辑页指向别名页，靠掩码不读）。
    let ring = if c.window == 0 {
        nb
    } else {
        (c.window + t).div_ceil(PAGE) + 2
    };
    let pool_pages = ring.min(nb);

    let mut res = TestRes::new(owl_cuda::test_device_ordinal());
    let mut exec = Exec::new();
    let active: &[&str] = &[
        owl_kernels::family::flashinfer::PREFILL_FI,
        "vllm_reshape_and_cache_f16_knhd",
    ];
    let mut reg = owl_kernels::registry::OpRegistry::init_all_with(
        owl_kernels::server::family_factories(),
        &mut res,
        &mut exec,
        Some(active),
    )
    .expect("注册表装配");

    let pool = pool_pages * PAGE * HKV * HD;
    let q = lcg_f16(t * HQ * HD, 0x51A7 ^ ctx as u32);
    let k = lcg_f16(pool, 0x9E37 ^ ctx as u32);
    let v = lcg_f16(pool, 0x7F4A ^ ctx as u32);

    let q_b = res.upload(&q.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let k_b = res.upload(&k.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let v_b = res.upload(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());

    let q_cu = res.upload(
        &[0u32, t as u32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    // **逻辑环页表**：值 = 逻辑页 `i % ring`（生产 `write_bt` 同式）。
    let indices: Vec<u32> = (0..nb as u32).map(|i| i % ring as u32).collect();
    let idx_b = res.upload(
        &indices
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let indptr = res.upload(
        &[0u32, nb as u32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let last_len = ctx - (nb - 1) * PAGE;
    let ll_b = res.upload(&(last_len as u32).to_le_bytes());
    let wr_b = res.zeros(8);
    let out_b = res.zeros(t * HQ * HD * 2);

    let window_left = if c.window == 0 {
        -1i32
    } else {
        c.window as i32 - 1
    };
    let msg = LaunchMsg {
        kernel: KernelSource {
            name: owl_kernels::client::flashinfer::PREFILL_FI.to_string(),
            source: String::new(),
        },
        args: vec![
            Arg::Block {
                id: q_b.id,
                dtype: Dtype::F16,
                rank: 2,
            },
            Arg::Block {
                id: k_b.id,
                dtype: Dtype::F16,
                rank: 1,
            },
            Arg::Block {
                id: v_b.id,
                dtype: Dtype::F16,
                rank: 1,
            },
            Arg::Block {
                id: q_cu.id,
                dtype: Dtype::U32,
                rank: 1,
            },
            Arg::Block {
                id: idx_b.id,
                dtype: Dtype::U32,
                rank: 1,
            },
            Arg::Block {
                id: indptr.id,
                dtype: Dtype::U32,
                rank: 1,
            },
            Arg::Block {
                id: ll_b.id,
                dtype: Dtype::U32,
                rank: 1,
            },
            Arg::Block {
                id: wr_b.id,
                dtype: Dtype::F16,
                rank: 1,
            },
            Arg::Block {
                id: out_b.id,
                dtype: Dtype::F16,
                rank: 2,
            },
            Arg::U64(t as u64),    // total_rows
            Arg::U64(ctx as u64),  // ctx_total(plan 面)
            Arg::U64(t as u64),    // T
            Arg::U64(HQ as u64),   // hq
            Arg::U64(HKV as u64),  // hkv
            Arg::U64(HD as u64),   // hd
            Arg::U64(PAGE as u64), // page
            Arg::U64(((1.0f32 / (HD as f32).sqrt()).to_bits()) as u64), // sm_scale
            Arg::I32(window_left), // window_left
        ],
        grid: (0, 0, 0),
        block: (0, 0, 0),
        shared_mem: 0,
        out_elems: t * HQ * HD,
    };
    reg.execute(&msg, &mut res, &mut exec)
        .expect("FI window run");
    res.stream.synchronize().expect("sync");

    let iters = owl_shared::env_reader::parse::<usize>("FI_WIN_ITERS").unwrap_or(20);
    let mut bench = |n: usize| -> f64 {
        for _ in 0..3 {
            reg.execute(&msg, &mut res, &mut exec).expect("FI warm");
        }
        res.stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..n {
            reg.execute(&msg, &mut res, &mut exec).expect("FI bench");
        }
        res.stream.synchronize().unwrap();
        t0.elapsed().as_secs_f64() * 1e3 / n as f64
    };
    let ms = bench(iters);

    let o = res.take_u16(out_b.id);
    let fx: Vec<f32> = o.iter().map(|&h| f16_to_f32(h)).collect();
    if !c.host_check {
        println!(
            "=== {tag} (t={t} ctx={ctx} nb={nb} ring={ring} window={window}) ===\n               FI {ms:7.3} ms/call · host=off(长 ctx 全窗对照,只量时间)",
            tag = c.tag,
            window = c.window
        );
        return ms;
    }
    let host = host_ref_ring(&q, &k, &v, t, ctx, c.window, ring);
    let max_d = fx
        .iter()
        .zip(host.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    // 相对均方误差：环页表若整体错位（读到别名页），max|Δ| 会爆而这项也会爆；
    // 只差边界一个 token 时 max|Δ| 显形、rms 相对温和 —— 两者一起看。
    let num: f64 = fx
        .iter()
        .zip(host.iter())
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = host.iter().map(|b| (*b as f64).powi(2)).sum();
    let rel = (num / den.max(1e-12)).sqrt();

    let gate = owl_shared::env_reader::parse::<f32>("FI_WIN_GATE").unwrap_or(
        if cfg!(feature = "fi-fp16acc") || cfg!(feature = "fi-fp16pv") {
            2e-2
        } else {
            1e-2
        },
    );
    // 逐行诊断(只在超门时打):定位是"个别边界行"还是"整段错位"。
    if max_d > 1e-3 {
        let mut rows: Vec<(f32, usize, f32)> = (0..t)
            .map(|s| {
                let d = (0..HQ * HD)
                    .map(|i| (fx[s * HQ * HD + i] - host[s * HQ * HD + i]).abs())
                    .fold(0f32, f32::max);
                let pos = ctx - t + s;
                (d, s, pos as f32)
            })
            .collect();
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        println!("  [worst rows] {:?}", &rows[..rows.len().min(6)]);
    }
    println!(
        "=== {tag} (t={t} ctx={ctx} nb={nb} ring={ring} pool={pool_pages} \
         window={window} window_left={window_left}) ===\n  \
         FI {ms:7.3} ms/call · max|Δ|={max_d:.4e} rel_rms={rel:.3e} gate={gate:.1e}",
        tag = c.tag,
        window = c.window,
    );
    assert!(
        max_d <= gate,
        "{}: max|Δ| = {max_d:.4e} > gate {gate:.1e}（rel_rms={rel:.3e}）—— \
         窗口边界/环页表/空瓦片三者之一失守",
        c.tag
    );
    ms
}

#[owl_test]
fn fi_window_matches_host() {
    let only = owl_shared::env_reader::parse::<usize>("FI_WIN_ONLY");
    let cases: Vec<&Case> = CASES
        .iter()
        .filter(|c| only.map_or(true, |v| v == c.ctx))
        .collect();
    assert!(!cases.is_empty(), "FI_WIN_ONLY 过滤后无用例");
    for c in cases {
        run_case(c);
    }
}
