//! **MMQ2 稠密 GEMM 单算子台子**（2026-12-13；verify 优化第一刀）
//!
//! 为什么要有：MTP verify 的 nsys 设备账里 `owl_mmq2_q8_0_j8` 一发 **4.40 ms/轮**
//! （35%，头号），比裸 decode 的同族 MMVQ 段（1.77 ms）贵 2.5× —— 而权重字节**一样**
//! （m 列共用一遍权重）。本台子把同一批**生产形状**钉死在 harness 里，给出
//! µs/发 + 有效权重带宽 GB/s，并扫 **m（verify 的行数）**与 **J（tile 的 token 宽）**，
//! 回答三个问题：
//!
//!   ① m=1→2→4→8 时时间涨多少？**纯带宽的话应≈不涨**（权重只读一遍）；
//!      涨 ⇒ 是计算/指令面（mma 的 M 维空转：`mma.m16` 只填 J 行）。
//!   ② J=8 vs J=16 vs J=64 同 m 谁快？J 决定 pad 行数（m=4 走 J=8 ⇒ 一半空转）。
//!   ③ 离 4080 SUPER 的 736 GB/s 有多远（判"到墙没有"的分母）。
//!
//! 跑法：
//! ```bash
//! CUDA_DEVICE_ORDER=PCI_BUS_ID OWL_TEST_DEVICE=3 \
//!   cargo test --release -p owl-kernels --features device,arch-sm89 \
//!   --test gguf_mmq2_dense_bench -- --nocapture --test-threads=1
//! ```
//! `OWL_BENCH_SHAPE=<tag 子串>` 只跑匹配形状；`OWL_BENCH_M=1,2,4,8` 改 m 列表。
//!
//! ⚠️ 台子自己退出、每发只跑一个核 ⇒ **可以直接挂 ncu**
//! （`ncu_cli --launch-skip 4 --launch-count 1 --set detailed ./target/release/deps/...`）。

#![cfg(feature = "device")]

mod fi_support;

use fi_support::TestRes;
use owl_kernels::contract::{LaunchVal, OpId};
use owl_kernels::device::Exec;
use owl_kernels::family::gguf::GgmlTy;
use owl_kernels::ops::gguf as ops;
use owl_kernels::spec::KernelSpec;

/// 3090 Ti 标称 HBM 峰值（GB/s，口径分母；本台子现跑 42:00 3090 Ti）
const HBM_PEAK_3090TI: f64 = 936.0;

/// **冷态**计时：每次发射前先冲 L2（4080 = 64 MB）。
///
/// 为什么必须冲：同一块权重背面靠背重跑会被 L2 吸住（实测 `attn_q 8192×2048`
/// 冲到 **1264 GB/s = 172% 标称峰**），而生产里每轮只读权重一遍、整轮 >L2 ⇒
/// 真实形态是**冷读**。不冲的数字会把“L2 带宽”当成“HBM 带宽”，结论会反。
fn time_us_flush(
    res: &mut TestRes,
    flush_id: u64,
    iters: usize,
    mut f: impl FnMut(&mut TestRes),
) -> f64 {
    for _ in 0..4 {
        f(res);
    }
    res.stream.synchronize().unwrap();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut tot = 0f64;
        let start = res
            .ctx
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap();
        let end = res
            .ctx
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap();
        for _ in 0..iters {
            // memset 与 start/kernel/end 同流排队：大 memset 还在跑时 host 已把
            // 后面的 start/kernel/end 入队 ⇒ event 差只包核时（不含 host launch 税）。
            res.memset(flush_id);
            start.record(&res.stream).unwrap();
            f(res);
            end.record(&res.stream).unwrap();
            res.stream.synchronize().unwrap();
            tot += start.elapsed_ms(&end).unwrap() as f64 * 1e3;
        }
        best = best.min(tot / iters as f64);
    }
    best
}

/// **可用的假数据**（2026-12-13 定谳：全 0x11 填充会让 `block_q8_1_mmq` 的
/// float32 scale = 5.7e-29 ⇒ 点积恒 0，台子假绿）。
/// q8_0 权重块 = {f16 d; int8 qs[32]}；q8_1_mmq 激活块 = {f32 d4[4]; int8 qs[128]}。
fn fill_q8_0_weights(bytes: usize) -> Vec<u8> {
    let mut v = vec![0u8; bytes];
    for blk in v.chunks_exact_mut(34) {
        blk[..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
        for b in &mut blk[2..] {
            *b = 0x11; // q = 17
        }
    }
    v
}

fn fill_xq_mmq(bytes: usize) -> Vec<u8> {
    const BLK: usize = 144; // block_q8_1_mmq
    let mut v = vec![0u8; bytes];
    for blk in v.chunks_exact_mut(BLK) {
        for i in 0..4 {
            blk[i * 4..i * 4 + 4].copy_from_slice(&0.02f32.to_le_bytes());
        }
        for b in &mut blk[16..] {
            *b = 1u8; // q = 1
        }
    }
    v
}

/// 一块 [n, k] 的 GGUF 权重字节（块几何）
fn weight_bytes(ty: GgmlTy, n: usize, k: usize) -> usize {
    let (qk, blk) = match ty {
        GgmlTy::Q8_0 => (32usize, 34usize),
        GgmlTy::Q5K | GgmlTy::Q6K | GgmlTy::Q4K | GgmlTy::Q2K | GgmlTy::Q3K => (256, 0),
        other => panic!("台子未覆盖 {other:?}"),
    };
    let blk = if blk == 0 {
        match ty {
            GgmlTy::Q5K => 176,
            GgmlTy::Q6K => 210,
            GgmlTy::Q4K => 144,
            GgmlTy::Q2K => 84,
            GgmlTy::Q3K => 110,
            _ => unreachable!(),
        }
    } else {
        blk
    };
    n * (k / qk) * blk
}

/// 一次测量：`pick` 由 driver 按 (ty, m, n) 选臂（与生产同一产地），
/// `j_override` 只用于 J 扫描（绕过 picker，单核隔离）。
#[allow(clippy::too_many_arguments)]
fn bench_case<T: KernelSpec>(
    res: &mut TestRes,
    exec: &mut Exec,
    tag: &str,
    ty: GgmlTy,
    n: usize,
    k: usize,
    m: usize,
    iters: usize,
    j_override: Option<usize>,
    sym: &str,
    flush_id: u64,
) {
    use owl_kernels::family::gguf as famg;
    let j = j_override.unwrap_or_else(|| famg::mmq2_j_for(ty, m));
    let (grid, block, smem) = if j_override.is_some() {
        // J 扫描：几何按覆盖的 J 算（smem 逐型）
        let (g, b, _) = famg::mmq2_geom(m, n, j);
        (g, b, famg::mmq2_smem_for(ty, j) as u32)
    } else {
        let pick = owl_kernels::driver::gguf::mmq2(ty, m, n);
        (pick.shape.grid, pick.shape.block, pick.shape.smem)
    };
    let entry = match j_override {
        Some(_) => match (ty, j) {
            (GgmlTy::Q8_0, 8) => famg::MMQ2_Q8_0_J8,
            (GgmlTy::Q8_0, 16) => famg::MMQ2_Q8_0_J16,
            (GgmlTy::Q8_0, 64) => famg::MMQ2_Q8_0_J64,
            (GgmlTy::Q5K, 8) => famg::MMQ2_Q5K_J8,
            (GgmlTy::Q5K, 16) => famg::MMQ2_Q5K_J16,
            (GgmlTy::Q6K, 8) => famg::MMQ2_Q6K_J8,
            (GgmlTy::Q6K, 16) => famg::MMQ2_Q6K_J16,
            other => panic!("J 扫描未覆盖 {other:?}"),
        },
        None => famg::mmq2_entry_for(ty, m).expect("mmq2 入口"),
    };
    assert_eq!(entry, T::ENTRY, "{tag}: 实例不匹配（J={j}）");

    let f = exec
        .load_aot(res, T::SRC, T::ENTRY, OpId(owl_kernels::spec::NATIVE))
        .expect("资产装载");

    let wb = weight_bytes(ty, n, k);
    // 非零权重/激活：全 0 会让"有没有写"看不出来（台子第一版就这样假绿过）
    let bank = res.upload(&fill_q8_0_weights(wb));
    let xq = res.upload(&fill_xq_mmq(famg::mmq2_xq_bytes(m, k)));
    let out = res.zeros(famg::mmq2_xq_tokens(m) * n * 2);
    let (bank_p, xq_p, out_p) = (res.ptr(bank.id), res.ptr(xq.id), res.ptr(out.id));
    let vals = [
        LaunchVal::Ptr(bank_p),
        LaunchVal::Ptr(xq_p),
        LaunchVal::Ptr(out_p),
        LaunchVal::I32(n as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
    ];
    let (name, _stream) = (T::ENTRY, res.stream.clone());
    let us = time_us_flush(res, flush_id, iters, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f,
            name,
            grid,
            block,
            smem,
            &vals,
        )
        .expect("发射");
    });
    let gbs = wb as f64 / (us * 1e3);
    // waves：CTA 数 / (80 SM × 每 SM 可驻 CTA 数)。smem ≤ 48KB 时每 SM 2 块。
    let waves = grid.0 as f64 / 160.0;
    println!(
        "{:<26} {:>5}×{:<5} m={:<2} J={:<3} CTA={:<5} wave={:<4.2} {:>8.2} µs  {:>6.0} GB/s  {:>4.0}%峰 {}",
        tag,
        n,
        k,
        m,
        j,
        grid.0,
        waves,
        us,
        gbs,
        100.0 * gbs / HBM_PEAK_3090TI,
        sym
    );
}

fn m_list() -> Vec<usize> {
    owl_shared::env_reader::parse::<String>("OWL_BENCH_M")
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4, 8])
}

#[test]
fn gguf_mmq2_dense_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    // L2 冲刷块：128 MB（4080 L2 = 64 MB）；`block()` 拿可变句柄做 memset
    let flush_id = res.zeros(128 << 20).id;
    let filter = owl_shared::env_reader::parse::<String>("OWL_BENCH_SHAPE");
    let keep = |tag: &str| filter.as_deref().is_none_or(|f| tag.contains(f));

    println!("\n== MMQ2 稠密：m 扫描（权重字节固定，m 只加 A/mma 行）==");
    for &m in &m_list() {
        if keep("ssm_out") {
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "ssm_out q8_0",
                GgmlTy::Q8_0,
                2048,
                4096,
                m,
                20,
                None,
                "",
                flush_id,
            );
        }
        if keep("attn_q") {
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "attn_q q8_0",
                GgmlTy::Q8_0,
                8192,
                2048,
                m,
                20,
                None,
                "",
                flush_id,
            );
        }
        if keep("shexp") {
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "shexp gate|up q8_0",
                GgmlTy::Q8_0,
                512,
                2048,
                m,
                40,
                None,
                "",
                flush_id,
            );
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "shexp down q8_0",
                GgmlTy::Q8_0,
                2048,
                512,
                m,
                40,
                None,
                "",
                flush_id,
            );
        }
        if keep("qkv") {
            bench_case::<ops::GgufMmq2Q5KJ8>(
                &mut res,
                &mut exec,
                "attn_qkv_gate q5k",
                GgmlTy::Q5K,
                12288,
                2048,
                m,
                10,
                None,
                "",
                flush_id,
            );
        }
        if keep("hc_up") {
            bench_case::<ops::GgufMmq2Q6KJ8>(
                &mut res,
                &mut exec,
                "hc_up q6k",
                GgmlTy::Q6K,
                8192,
                256,
                m,
                40,
                None,
                "",
                flush_id,
            );
        }
    }

    println!("\n== J 扫描（同 m=4：J 越小 pad 行越少，mma 的 M 维空转越少）==");
    {
        let &j = &8usize;
        if keep("ssm_out") {
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "ssm_out q8_0",
                GgmlTy::Q8_0,
                2048,
                4096,
                4,
                20,
                Some(j),
                "",
                flush_id,
            );
        }
        if keep("attn_q") {
            bench_case::<ops::GgufMmq2Q8_0J8>(
                &mut res,
                &mut exec,
                "attn_q q8_0",
                GgmlTy::Q8_0,
                8192,
                2048,
                4,
                20,
                Some(j),
                "",
                flush_id,
            );
        }
    }

    println!("\n== m=8（depth=7 的老 verify 形态，J=8 零空转）作对照 ==");
    if keep("ssm_out") {
        bench_case::<ops::GgufMmq2Q8_0J8>(
            &mut res,
            &mut exec,
            "ssm_out q8_0",
            GgmlTy::Q8_0,
            2048,
            4096,
            8,
            20,
            None,
            "",
            flush_id,
        );
    }
}

// ===========================================================================
// **多矩阵一发 A/B**（2026-12-13 W22；本刀的前后对比）
//
// 组 = GDN 层里**互不依赖**、同为 q8_0 的 5 张矩阵（生产 verify 的形状）：
//   shexp gate 512×2048 | shexp up 512×2048 | ssm_beta_alpha 64×2048
//   ssm_out 2048×4096 | shexp down 2048×512
// A 臂 = 5 发（今天的生产形态，逐形状）→ 5 次 ramp，CTA 各 8/8/1/32/32
// B 臂 = 1 发（`grid=(32,1,5)`，每张的 n/k/指针从设备表取）→ 160 CTA
// 读数 = 组总 µs 与 **组有效带宽**（Σ 权重字节 / 组时间）。
// ===========================================================================
// ===========================================================================
// **多矩阵一发 A/B**（照 basalt `prefill::mmq::Product` 的配方）
//
// 组 = **同形状、同型、互不依赖**的 4 张矩阵（生产里 QSA 层的真实分组：
// `attn_k`、`attn_v`、`ffn_gate_shexp`、`ffn_up_shexp` — 全 512×2048 q8_0，读同一份 x）。
//
//   A 臂 = 4 发（今天的生产形态，每发 8 CTA / wave 0.05 ⇒ 9% 峰）
//   B 臂 = 1 发（`grid=(8,1,4)`=32 CTA；权重指针表 `x_ptrs[blockIdx.z]`，
//           `ids` 把每张矩阵的 m 行映射到同一块输出 arena，`bounds` 每对都写 `[0,m)`）
//
// 判据：组总 µs、组有效带宽、以及**逐位门**（B 必须与 A 逐字节相同）。
// ===========================================================================
#[test]
fn gguf_mmq2_multimat_ab() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = owl_shared::env_reader::parse::<usize>("OWL_BENCH_M").unwrap_or(4);
    let (n, k) = (512usize, 2048usize);
    let nmats = owl_shared::env_reader::parse::<usize>("OWL_BENCH_NMATS").unwrap_or(4);

    let wb = weight_bytes(GgmlTy::Q8_0, n, k);
    let xq_bytes = owl_kernels::family::gguf::mmq2_xq_bytes(m, k);
    let mut w_ids = Vec::new();
    for _ in 0..nmats {
        w_ids.push(res.upload(&fill_q8_0_weights(wb)).id);
    }
    // xq 按矩阵**分段**（MoE 分支的语义：第 z 张吃 [bounds[z], bounds[z+1]) 行）
    let mut xq_host = Vec::with_capacity(xq_bytes * nmats);
    for _ in 0..nmats {
        xq_host.extend_from_slice(&fill_xq_mmq(xq_bytes));
    }
    let xq_id = res.upload(&xq_host).id;
    let out_id = res.zeros(n * m * 2 * nmats).id; // 一块 arena，n_mats × [m, n]
    let w_tab = res
        .upload(
            &w_ids
                .iter()
                .map(|id| res.ptr(*id))
                .flat_map(|p| p.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .id;
    // ids[z*m + j] = z*m + j（每张矩阵落在 arena 的第 z 段）
    let ids: Vec<i32> = (0..(nmats * m) as i32).collect();
    let ids_b = res
        .upload(
            &ids.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .id;
    // bounds 每对 = [0, m]（所有矩阵读同一份 x）
    // ⚠️ `expert_bounds` 是 **n+1 个边界**（bounds[z] = 第 z 张的起始行，bounds[n] = 末行）
    let mut bounds: Vec<i32> = (0..=nmats).map(|z| (z * m) as i32).collect();
    let _ = &mut bounds;
    let bounds_b = res
        .upload(
            &bounds
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .id;
    let flush_id = res.zeros(128 << 20).id;

    use owl_kernels::ops::gguf as ops;
    let f_one = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8::SRC,
            ops::GgufMmq2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("单矩阵资产");
    let sh = owl_kernels::driver::gguf::mmq2(GgmlTy::Q8_0, m, n).shape;
    let pick_mm = owl_kernels::driver::gguf::mmq2_mm(GgmlTy::Q8_0, m, n, nmats);
    let f_mm = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2MmQ8_0J8::SRC,
            ops::GgufMmq2MmQ8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("多矩阵资产");

    let xq_p = res.ptr(xq_id);
    let out_p = res.ptr(out_id);
    let one_vals: Vec<[LaunchVal; 6]> = (0..nmats)
        .map(|z| {
            [
                LaunchVal::Ptr(res.ptr(w_ids[z])),
                LaunchVal::Ptr(xq_p + (z * xq_bytes) as u64),
                // 单矩阵档输出按 [m, n] 紧排，这里让第 z 张写到 arena 的第 z 段
                LaunchVal::Ptr(out_p + (z * n * m * 2) as u64),
                LaunchVal::I32(n as i32),
                LaunchVal::I32(m as i32),
                LaunchVal::I32(k as i32),
            ]
        })
        .collect();
    let mm_vals = [
        LaunchVal::Ptr(res.ptr(w_tab)),
        LaunchVal::Ptr(xq_p),
        LaunchVal::Ptr(out_p),
        LaunchVal::Ptr(res.ptr(ids_b)),
        LaunchVal::Ptr(res.ptr(bounds_b)),
        LaunchVal::I32(nmats as i32),
        LaunchVal::I32(n as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(n as i32), // ld_dst = 行宽（ids 已是「arena 行号」⇒ 步长就是 n）
    ];

    let run_a = |exec: &mut Exec, res: &mut TestRes| {
        for args in one_vals.iter().take(nmats) {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &f_one,
                ops::GgufMmq2Q8_0J8::ENTRY,
                sh.grid,
                sh.block,
                sh.smem,
                args,
            )
            .expect("A 发射");
        }
    };
    let run_b = |exec: &mut Exec, res: &mut TestRes| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_mm,
            ops::GgufMmq2MmQ8_0J8::ENTRY,
            pick_mm.shape.grid,
            pick_mm.shape.block,
            pick_mm.shape.smem,
            &mm_vals,
        )
        .expect("B 发射");
    };

    // ---- 逐位门
    res.memset(out_id);
    run_a(&mut exec, &mut res);
    res.stream.synchronize().expect("A 同步");
    let y_a = res.take_u16(out_id);
    res.memset(out_id);
    run_b(&mut exec, &mut res);
    res.stream.synchronize().expect("B 同步");
    let y_b = res.take_u16(out_id);
    for z in 0..nmats {
        let seg = n * m;
        let a = &y_a[z * seg..(z + 1) * seg];
        let b = &y_b[z * seg..(z + 1) * seg];
        println!(
            "[ab] 矩阵{z}: A 非零 {}/{} B 非零 {}/{} 相等={} A[0..3]={:?} B[0..3]={:?}",
            a.iter().filter(|v| **v != 0).count(),
            seg,
            b.iter().filter(|v| **v != 0).count(),
            seg,
            a == b,
            &a[..3],
            &b[..3]
        );
    }
    if y_a != y_b {
        let diff = y_a.iter().zip(y_b.iter()).filter(|(a, b)| a != b).count();
        let first = y_a
            .iter()
            .zip(y_b.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "多矩阵臂与逐形状臂输出不同：{diff}/{} 个元素不等，首个差异下标 {first}",
            y_a.len()
        );
    }
    let nz = y_a.iter().filter(|v| **v != 0).count();
    println!(
        "[ab] A 臂非零元素 {nz}/{}，前 8 = {:?}",
        y_a.len(),
        &y_a[..8.min(y_a.len())]
    );
    let nz_b = y_b.iter().filter(|v| **v != 0).count();
    println!(
        "[ab] B 臂非零元素 {nz_b}/{}，前 8 = {:?}",
        y_b.len(),
        &y_b[..8.min(y_b.len())]
    );
    assert!(nz > 0, "输出全 0（假绿）");
    println!(
        "[ab] 逐位门通过（{} 张矩阵：逐发 vs 一发，逐字节相同）",
        nmats
    );

    let gbs = |us: f64| (nmats * wb) as f64 / (us * 1e3);
    let us_a = time_us_flush(&mut res, flush_id, 30, |res| run_a(&mut exec, res));
    let us_b = time_us_flush(&mut res, flush_id, 30, |res| run_b(&mut exec, res));
    println!(
        "\n== 多矩阵 A/B（{} 张 {}×{} q8_0，{:.2} MB，m={m}）==",
        nmats,
        n,
        k,
        (nmats * wb) as f64 / 1e6
    );
    println!(
        "A 逐发（{nmats} 发，CTA {}/发）: {us_a:8.2} µs → {:5.0} GB/s",
        sh.grid.0,
        gbs(us_a)
    );
    println!(
        "B 一发（grid=({},1,{nmats})={} CTA）: {us_b:8.2} µs → {:5.0} GB/s   时间 {:+.1}%",
        pick_mm.shape.grid.0,
        pick_mm.shape.grid.0 * nmats as u32,
        gbs(us_b),
        (us_b / us_a - 1.0) * 100.0
    );
}

// ===========================================================================
// **同输入组批**（2026-12-13 W24）：`owl_mmq2_grp{2,4}_*_j8`
//
// 与上面的多矩阵（MoE 配方）不同：本档的 N 张矩阵**读同一份 xq**（生产里
// k/v、gate/up 就是这样），权重走核参数（无指针表），输出按 z 写 arena 段。
//
// 判据两条：
//   ① **逐位门**：组批一发 == 逐张单发（同 xq、同 arena 段布局）；
//   ② 冷态时间：组总 µs 与有效带宽（Σ 权重字节 / 组时间）。
// ===========================================================================
#[test]
fn gguf_mmq2_group_parity() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = owl_shared::env_reader::parse::<usize>("OWL_BENCH_M").unwrap_or(4);
    let nmats = owl_shared::env_reader::parse::<usize>("OWL_BENCH_NMATS").unwrap_or(2);
    let (n, k) = (512usize, 2048usize); // 生产：attn_k/attn_v/ffn_gate_shexp/ffn_up_shexp
    let ty = GgmlTy::Q8_0;
    let wb = weight_bytes(ty, n, k);
    let xq_bytes = owl_kernels::family::gguf::mmq2_xq_bytes(m, k);

    let w_ids: Vec<u64> = (0..nmats)
        .map(|_| res.upload(&fill_q8_0_weights(wb)).id)
        .collect();
    // **一份** xq（组批的关键：激活不分段）
    let xq_id = res.upload(&fill_xq_mmq(xq_bytes)).id;
    let out_id = res.zeros(n * m * 2 * nmats).id; // arena = N × [m, n]
    let flush_id = res.zeros(128 << 20).id;

    use owl_kernels::ops::gguf as ops;
    let f_one = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8::SRC,
            ops::GgufMmq2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("单矩阵资产");
    assert_eq!(nmats, 2, "本台子只覆盖 N=2（N=4 无生产调用者）");
    let f_grp = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp2Q8_0J8::SRC,
            ops::GgufMmq2Grp2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("组批资产");

    let sh = owl_kernels::driver::gguf::mmq2(ty, m, n).shape;
    let pick_grp = owl_kernels::driver::gguf::group_gemm(ty, m, n, nmats);
    let xq_p = res.ptr(xq_id);
    let out_p = res.ptr(out_id);
    let one_vals: Vec<[LaunchVal; 6]> = (0..nmats)
        .map(|z| {
            [
                LaunchVal::Ptr(res.ptr(w_ids[z])),
                LaunchVal::Ptr(xq_p),
                LaunchVal::Ptr(out_p + (z * n * m * 2) as u64),
                LaunchVal::I32(n as i32),
                LaunchVal::I32(m as i32),
                LaunchVal::I32(k as i32),
            ]
        })
        .collect();
    let grp_vals = [
        LaunchVal::Ptr(res.ptr(w_ids[0])),
        LaunchVal::Ptr(res.ptr(w_ids[1])),
        LaunchVal::Ptr(xq_p),
        LaunchVal::Ptr(out_p),
        LaunchVal::I32(n as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(n as i32), // ld_dst
    ];

    let run_a = |exec: &mut Exec, res: &mut TestRes| {
        for v in &one_vals {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &f_one,
                ops::GgufMmq2Q8_0J8::ENTRY,
                sh.grid,
                sh.block,
                sh.smem,
                v,
            )
            .expect("A 发射");
        }
    };
    let run_b = |exec: &mut Exec, res: &mut TestRes| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_grp,
            ops::GgufMmq2Grp2Q8_0J8::ENTRY,
            pick_grp.shape.grid,
            pick_grp.shape.block,
            pick_grp.shape.smem,
            &grp_vals,
        )
        .expect("B 发射");
    };

    res.memset(out_id);
    run_a(&mut exec, &mut res);
    res.stream.synchronize().expect("A 同步");
    let y_a = res.take_u16(out_id);
    res.memset(out_id);
    run_b(&mut exec, &mut res);
    res.stream.synchronize().expect("B 同步");
    let y_b = res.take_u16(out_id);
    let nz = y_a.iter().filter(|v| **v != 0).count();
    println!(
        "[grp] 非零 A {nz}/{} B {}/{}；前 6 A={:?} B={:?}",
        y_a.len(),
        y_b.iter().filter(|v| **v != 0).count(),
        y_a.len(),
        &y_a[..6.min(y_a.len())],
        &y_b[..6.min(y_b.len())]
    );
    assert!(nz > 0, "输出全 0（假绿）");
    assert_eq!(y_a, y_b, "组批与逐张单发输出不同（必须逐位）");
    println!("[grp] 逐位门通过（{nmats} 张同输入，一发 == 逐发）");

    let gbs = |us: f64| (nmats * wb) as f64 / (us * 1e3);
    let us_a = time_us_flush(&mut res, flush_id, 40, |res| run_a(&mut exec, res));
    let us_b = time_us_flush(&mut res, flush_id, 40, |res| run_b(&mut exec, res));
    println!(
        "\n== 同输入组批 A/B（{nmats} 张 {n}×{k} q8_0，m={m}）==\n\
         A 逐发（{nmats} 发，CTA {}/发）: {us_a:8.2} µs → {:5.0} GB/s\n\
         B 组批（grid=({},1,{nmats})={} CTA）: {us_b:8.2} µs → {:5.0} GB/s   时间 {:+.1}%",
        sh.grid.0,
        gbs(us_a),
        pick_grp.shape.grid.0,
        pick_grp.shape.grid.0 * nmats as u32,
        gbs(us_b),
        (us_b / us_a - 1.0) * 100.0
    );
}

/// **本族签名门**（2026-12-13 W24）：新入口的 `PARAMS` ⇔ `.cu` 实签名逐参一致。
///
/// 为什么单开一条：全局 `tests/op_tables.rs` 当前有**历史红灯**（别的族：
/// `owl_int8_decode_paged` 的 O 槽位置、`owl_v_append_int8_paged` 的形参名、
/// R1 未声明符号）—— 那几张不在本刀范围，但本刀新增的 9 个入口必须自己钉住。
#[test]
fn gguf_mmq2_grp_signatures_match_cu() {
    use owl_kernels::family::gguf as fam;
    let mut checked = 0usize;
    for entry in [
        fam::MMQ2_MM_Q8_0_J8,
        fam::MMQ2_Q8_0_J8_DUAL,
        fam::MMQ2_GRP2_Q8_0_J8_MMVQ,
        "owl_gguf_q8_0_pair_m4_f32",
        fam::MMQ2_MM_Q5K_J8,
        fam::MMQ2_MM_Q6K_J8,
        fam::MMQ2_GRP2_Q8_0_J8,
        fam::MMQ2_GRP2_Q5K_J8,
        fam::MMQ2_GRP2_Q6K_J8,
        fam::MMQ2_GRP4_Q8_0_J8,
        fam::MMQ2_GRP4_Q5K_J8,
        fam::MMQ2_GRP4_Q6K_J8,
    ] {
        let meta = owl_kernels::ops::meta(entry)
            .unwrap_or_else(|| panic!("{entry}: 没有 KernelSpec 声明（R1 会红）"));
        let text = owl_kernels::cu_sig::cu_text(meta.src);
        let actual = owl_kernels::cu_sig::parse_cu_sig(&text, entry)
            .unwrap_or_else(|| panic!("{entry}: 源码里找不到同名入口"));
        let normalized = meta.args_str().replace('O', "T");
        assert_eq!(
            normalized,
            actual,
            "{entry}: 声明表 ⇔ .cu 形参不符\n  表: {}\n  cu: {actual}",
            meta.args_str()
        );
        checked += 1;
    }
    println!("[grp] 本族签名门通过（{checked} 个入口逐参一致）");
}

/// **异构组批**（2026-12-13 W26）：同 (型,k) 同激活、n 各不同（QSA q|k|v）。
/// 判据：① 逐位门 vs 逐张单发（arena 段偏移 = Σ m·n_z）；② 冷态时间。
#[test]
fn gguf_mmq2_group_hetero() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = owl_shared::env_reader::parse::<usize>("OWL_BENCH_M").unwrap_or(4);
    let (k, ns) = (2048usize, [2048usize, 512, 512]); // 生产 QSA：q/k/v
    let ty = GgmlTy::Q8_0;
    assert!(owl_kernels::family::gguf::mmq2_grp4h_ok(ty, m, k, &ns));
    let xq_bytes = owl_kernels::family::gguf::mmq2_xq_bytes(m, k);
    let xq_id = res.upload(&fill_xq_mmq(xq_bytes)).id;
    let mut offs = Vec::new();
    let mut acc = 0usize;
    for n in &ns {
        offs.push(acc);
        acc += m * n;
    }
    let arena = res.zeros(acc * 2).id;
    let w_ids: Vec<u64> = ns
        .iter()
        .map(|n| res.upload(&fill_q8_0_weights(weight_bytes(ty, *n, k))).id)
        .collect();
    let flush_id = res.zeros(128 << 20).id;

    use owl_kernels::ops::gguf as ops;
    let f_one = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8::SRC,
            ops::GgufMmq2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("单");
    let f_h = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp4hQ8_0J8::SRC,
            ops::GgufMmq2Grp4hQ8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("h");

    let xq_p = res.ptr(xq_id);
    let out_p = res.ptr(arena);
    let singles: Vec<[LaunchVal; 6]> = (0..3)
        .map(|z| {
            [
                LaunchVal::Ptr(res.ptr(w_ids[z])),
                LaunchVal::Ptr(xq_p),
                LaunchVal::Ptr(out_p + (offs[z] * 2) as u64),
                LaunchVal::I32(ns[z] as i32),
                LaunchVal::I32(m as i32),
                LaunchVal::I32(k as i32),
            ]
        })
        .collect();
    let mut hv: Vec<LaunchVal> = Vec::new();
    for &id in w_ids.iter().take(3) {
        hv.push(LaunchVal::Ptr(res.ptr(id)));
    }
    hv.push(LaunchVal::Ptr(res.ptr(w_ids[0]))); // 第 4 槽占位（n3=0 ⇒ 全退场）
    hv.push(LaunchVal::Ptr(xq_p));
    hv.push(LaunchVal::Ptr(out_p));
    for &n in ns.iter().take(3) {
        hv.push(LaunchVal::I32(n as i32));
    }
    hv.push(LaunchVal::I32(0));
    for &off in offs.iter().take(3) {
        hv.push(LaunchVal::I32(off as i32));
    }
    hv.push(LaunchVal::I32(0));
    hv.push(LaunchVal::I32(m as i32));
    hv.push(LaunchVal::I32(k as i32));
    hv.push(LaunchVal::I32(3));

    let sh1s: Vec<_> = ns
        .iter()
        .map(|n| owl_kernels::driver::gguf::mmq2(ty, m, *n).shape)
        .collect();
    let max_n = *ns.iter().max().unwrap();
    let shh = owl_kernels::driver::gguf::group_hetero(ty, m, k, max_n, 3).shape;
    let run_a = |exec: &mut Exec, res: &mut TestRes| {
        for (z, v) in singles.iter().enumerate() {
            let sh = sh1s[z];
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &f_one,
                ops::GgufMmq2Q8_0J8::ENTRY,
                sh.grid,
                sh.block,
                sh.smem,
                v,
            )
            .expect("A");
        }
    };
    let run_b = |exec: &mut Exec, res: &mut TestRes| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_h,
            ops::GgufMmq2Grp4hQ8_0J8::ENTRY,
            shh.grid,
            shh.block,
            shh.smem,
            &hv,
        )
        .expect("B");
    };
    res.memset(arena);
    run_a(&mut exec, &mut res);
    res.stream.synchronize().expect("A");
    let ya = res.take_u16(arena);
    res.memset(arena);
    run_b(&mut exec, &mut res);
    res.stream.synchronize().expect("B");
    let yb = res.take_u16(arena);
    let nz = ya.iter().filter(|v| **v != 0).count();
    assert!(nz > 0, "全 0（假绿）");
    // 注意：单发档的 stride_col_dst = n_z，与异构档一致；但第 2/3 段在 arena 里
    // 紧排 ⇒ 单发要按自己的 n 写，故两者应逐位相同。
    if ya != yb {
        let diff = ya.iter().zip(&yb).filter(|(a, b)| a != b).count();
        println!(
            "[h] DIFF {diff}/{} ; ya[0..8]={:?} yb[0..8]={:?}",
            ya.len(),
            &ya[..8],
            &yb[..8]
        );
        let seg0 = m * ns[0];
        println!(
            "[h] seg0 diffs={}",
            ya[..seg0]
                .iter()
                .zip(&yb[..seg0])
                .filter(|(a, b)| a != b)
                .count()
        );
        let idx: Vec<usize> = (0..ya.len())
            .filter(|i| ya[*i] != yb[*i])
            .take(20)
            .collect();
        println!("[h] 首批差异下标 = {idx:?}");
        println!(
            "[h] ya@idx={:?}\n[h] yb@idx={:?}",
            idx.iter().map(|i| ya[*i]).collect::<Vec<_>>(),
            idx.iter().map(|i| yb[*i]).collect::<Vec<_>>()
        );
        panic!("异构组批与逐张单发输出不同");
    }
    println!("[h] 逐位门通过（3 张 n={ns:?}，一发 == 逐发）");
    let gbs = |us: f64| (ns.iter().sum::<usize>() * (k / 32 * 34)) as f64 / (us * 1e3);
    let us_a = time_us_flush(&mut res, flush_id, 40, |res| run_a(&mut exec, res));
    let us_b = time_us_flush(&mut res, flush_id, 40, |res| run_b(&mut exec, res));
    println!(
        "== 异构组批（q|k|v n={ns:?} k={k} m={m}）==\n\
         逐发 3 发: {us_a:8.2} µs → {:5.0} GB/s\n\
         异构 1 发（grid=({},1,3)={} CTA）: {us_b:8.2} µs → {:5.0} GB/s   时间 {:+.1}%",
        gbs(us_a),
        shh.grid.0,
        shh.grid.0 * 3,
        gbs(us_b),
        (us_b / us_a - 1.0) * 100.0
    );
}

// ===========================================================================
// **"n 小 ⇒ tile 臂 CTA 饥饿" A/B**（2026-12-13 W27 立案）
//
// 生产事实（nsys + ncu，权威总账 §1.4）：`hc_{attn,ffn}_down_inject` 的
// `input_mix_weight_down` 段 = **n=256, k=8192, q8_0**，每层 2 发 × 40 层
// ⇒ **80 发/轮**；每发 `grid = n / mmq2_i(m) = 4` CTA、**78 GB/s**、
// 29.64 µs/发 = **2.371 ms/轮（19.8%）**。ncu：DRAM 9.9%、占用 8.2%、waves 0.03。
//
// A 臂 = 现役 `mmq2_q8_0_j8`（1 CTA / 64 行 ⇒ 4 CTA）
// B 臂 = MMVQ `owl_gguf_gemm_q8_0`（一 warp 一行，`grid=(n/8, m)` = 32×4 = **128 CTA**；
//       权重按 token 重读 m 遍 ⇒ 字节 ×m，但 78 GB/s 的基座离带宽墙还差 10 倍）
// 判据：**单发 µs**（生产里这些发逐层串行 ⇒ 单发时间就是成本），冷 L2。
// ===========================================================================
#[test]
fn gguf_mmq2_starved_n_ab() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    use owl_kernels::family::gguf as famg;
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let flush_id = res.zeros(128 << 20).id;

    // (n, k, m) 扫描：target = 生产那 80 发的形状；control = 已经在地板上的形状
    let cases: &[(usize, usize, usize, &str)] = &[
        (256, 8192, 1, "target hc_down_inject"),
        (256, 8192, 2, "target hc_down_inject"),
        (256, 8192, 4, "target hc_down_inject"),
        (256, 8192, 8, "target hc_down_inject"),
        (512, 2048, 4, "control attn_k|v"),
        (2048, 4096, 4, "control ssm_out/attn_output"),
        (4096, 2048, 4, "control shexp gate|up merged"),
        (2048, 512, 4, "control shexp down"),
        (8192, 2048, 4, "control attn_q"),
    ];
    for &(n, k, m, tag) in cases {
        let ty = GgmlTy::Q8_0;
        // ---- A 臂：mmq2 j8 ----
        let pick = owl_kernels::driver::gguf::mmq2(ty, m, n);
        let fa = exec
            .load_aot(
                &mut res,
                ops::GgufMmq2Q8_0J8::SRC,
                ops::GgufMmq2Q8_0J8::ENTRY,
                OpId(owl_kernels::spec::NATIVE),
            )
            .expect("载 A");
        let wb = weight_bytes(ty, n, k);
        let bank = res.upload(&fill_q8_0_weights(wb));
        let xq_a = res.upload(&fill_xq_mmq(famg::mmq2_xq_bytes(m, k)));
        let out_a = res.zeros(famg::mmq2_xq_tokens(m) * n * 2);
        let (bp, xp, op) = (res.ptr(bank.id), res.ptr(xq_a.id), res.ptr(out_a.id));
        let vals_a = [
            LaunchVal::Ptr(bp),
            LaunchVal::Ptr(xp),
            LaunchVal::Ptr(op),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        let (g_a, b_a, s_a) = (pick.shape.grid, pick.shape.block, pick.shape.smem);
        let us_a = time_us_flush(&mut res, flush_id, 20, |res| {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &fa,
                ops::GgufMmq2Q8_0J8::ENTRY,
                g_a,
                b_a,
                s_a,
                &vals_a,
            )
            .expect("发 A");
        });

        // ---- B 臂：MMVQ（一 warp 一行；grid.y = m）----
        let fb = exec
            .load_aot(
                &mut res,
                ops::GgufGemmQ8_0::SRC,
                ops::GgufGemmQ8_0::ENTRY,
                OpId(owl_kernels::spec::NATIVE),
            )
            .expect("载 B");
        let (g_b, b_b) = famg::gemm_geom(m, n);
        let xq_row = k / 32 * 36;
        let xq_b = res.upload(&fill_xq_mmq(m * xq_row));
        let out_b = res.zeros(m * n * 2);
        let (xp2, op2) = (res.ptr(xq_b.id), res.ptr(out_b.id));
        let vals_b = [
            LaunchVal::Ptr(bp),
            LaunchVal::Ptr(xp2),
            LaunchVal::Ptr(op2),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(k as i32),
            LaunchVal::I32(0),
            LaunchVal::I32(n as i32),
        ];
        let us_b = time_us_flush(&mut res, flush_id, 20, |res| {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &fb,
                ops::GgufGemmQ8_0::ENTRY,
                g_b,
                b_b,
                0,
                &vals_b,
            )
            .expect("发 B");
        });

        let gw = |us: f64| wb as f64 / (us * 1e3);
        let gb = |us: f64| (wb * m) as f64 / (us * 1e3);
        println!(
            "{tag:<24} n={n:<5} k={k:<5} m={m:<2} | \
             A mmq2 CTA={:<4} {:>7.2} µs {:>5.0} GB/s | \
             B mmvq CTA={:<4} {:>7.2} µs {:>5.0} GB/s（读 {m} 遍）| {:+.1}%",
            g_a.0,
            us_a,
            gw(us_a),
            g_b.0 * g_b.1,
            us_b,
            gb(us_b),
            (us_b / us_a - 1.0) * 100.0
        );
    }
}

// ===========================================================================
// **算子级正确性门（m=4 生产形状）**
//
// 为什么必须单开：`kernel_gate::gpu_gguf_mmq2_matches_cublas` 只覆盖 m=64/128/512，
// `gpu_gguf_mmq2_small_m` 也只从 m=8 起；verify 实际走的是 m=4 / J=8，且后面所有
// 性能改动都以"输出不变"为前提。本门用**确定性非零权重 + f16 激活**直接对 CPU
// f32 参考（Q8_0 解量化 × f16 激活）做相对误差门，不依赖 MMVQ/cuBLAS 路径。
// ===========================================================================
fn fill_q8_0_weights_varied(n: usize, k: usize) -> Vec<u8> {
    const QK: usize = 32;
    let row_bytes = (k / QK) * 34;
    let mut v = vec![0u8; n * row_bytes];
    for r in 0..n {
        for b in 0..(k / QK) {
            let off = r * row_bytes + b * 34;
            let d = 0.004 + (((r * 13 + b * 7) % 19) as f32) * 0.0005;
            v[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for j in 0..QK {
                let q = (((r * 31 + b * 17 + j * 11) % 33) as i32) - 16;
                v[off + 2 + j] = (q as i8) as u8;
            }
        }
    }
    v
}

fn fill_x_f16_varied(m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| {
            let v = ((i as f32) * 0.0137).sin() * 1.3 + ((i as f32) * 0.0031).cos() * 0.2;
            half::f16::from_f32(v).to_f32()
        })
        .collect()
}

#[test]
fn gguf_mmq2_q8_0_m4_matches_cpu_reference() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    use owl_kernels::family::gguf as famg;
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = 4usize;
    let j = famg::mmq2_j_for(GgmlTy::Q8_0, m);
    assert_eq!(j, 8, "m=4 应走 J=8");
    let f_q = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2QuantD4::SRC,
            ops::GgufMmq2QuantD4::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("载 mmq2 quant");
    let f_g = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8::SRC,
            ops::GgufMmq2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("载 mmq2 q8_0_j8");

    for &(n, k) in &[
        (2048usize, 4096usize), // ssm_out
        (8192, 2048),           // QSA q / o_proj
        (2048, 512),            // shexp down
        (512, 2048),            // QSA k/v
    ] {
        let w_host = fill_q8_0_weights_varied(n, k);
        let x_host = fill_x_f16_varied(m, k);
        let x_bytes: Vec<u8> = x_host
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let w_id = res.upload(&w_host).id;
        let x_id = res.upload(&x_bytes).id;
        let m_pad = famg::mmq2_xq_tokens(m);
        let xq_id = res.zeros(famg::mmq2_xq_bytes(m, k)).id;
        let out_id = res.zeros(m_pad * n * 2).id;

        let qvals = [
            LaunchVal::Ptr(res.ptr(x_id)),
            LaunchVal::Ptr(res.ptr(xq_id)),
            LaunchVal::I32(m_pad as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        let (qg, qb) = famg::mmq2_quant_geom(m, k);
        exec.launch(
            &mut res,
            OpId(owl_kernels::spec::NATIVE),
            &f_q,
            ops::GgufMmq2QuantD4::ENTRY,
            qg,
            qb,
            0,
            &qvals,
        )
        .expect("quant 发射");

        let pick = owl_kernels::driver::gguf::mmq2(GgmlTy::Q8_0, m, n);
        let gvals = [
            LaunchVal::Ptr(res.ptr(w_id)),
            LaunchVal::Ptr(res.ptr(xq_id)),
            LaunchVal::Ptr(res.ptr(out_id)),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        exec.launch(
            &mut res,
            OpId(owl_kernels::spec::NATIVE),
            &f_g,
            ops::GgufMmq2Q8_0J8::ENTRY,
            pick.shape.grid,
            pick.shape.block,
            pick.shape.smem,
            &gvals,
        )
        .expect("mmq2 发射");

        // 双组 split-K（若该形状走它）：同一 CPU 参考再验一遍
        let dual_ok = famg::mmq2_q8_0_dual_ok(GgmlTy::Q8_0, m, n, k);
        let mut out_dual = Vec::new();
        if dual_ok {
            let f_d = exec
                .load_aot(
                    &mut res,
                    ops::GgufMmq2Q8_0J8Dual::SRC,
                    ops::GgufMmq2Q8_0J8Dual::ENTRY,
                    OpId(owl_kernels::spec::NATIVE),
                )
                .expect("载 dual");
            let out_dual_id = res.zeros(m_pad * n * 2).id;
            let dvals = [
                LaunchVal::Ptr(res.ptr(w_id)),
                LaunchVal::Ptr(res.ptr(xq_id)),
                LaunchVal::Ptr(res.ptr(out_dual_id)),
                LaunchVal::I32(n as i32),
                LaunchVal::I32(m as i32),
                LaunchVal::I32(k as i32),
            ];
            let dsh = owl_kernels::driver::gguf::mmq2_q8_0_j8_dual(GgmlTy::Q8_0, m, n).shape;
            exec.launch(
                &mut res,
                OpId(owl_kernels::spec::NATIVE),
                &f_d,
                ops::GgufMmq2Q8_0J8Dual::ENTRY,
                dsh.grid,
                dsh.block,
                dsh.smem,
                &dvals,
            )
            .expect("dual 发射");
            res.stream.synchronize().expect("同步");
            out_dual = res.take_u16(out_dual_id);
        } else {
            res.stream.synchronize().expect("同步");
        }
        let out = res.take_u16(out_id);
        let mut h = 0xcbf29ce484222325u64;
        for &b in &out[..m * n] {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        println!("[mmq2-ref] n={n} k={k} m={m}: out_hash={h:016x} dual_ok={dual_ok}");

        // CPU 参考：Q8_0 解量化 × f16 激活（f32 累加）
        let qk = 32usize;
        let row_bytes = (k / qk) * 34;
        let mut max_ref = 0f32;
        let mut max_diff = 0f32;
        let mut max_diff_dual = 0f32;
        let mut worst = (0usize, 0usize);
        for r in 0..n {
            let row = &w_host[r * row_bytes..(r + 1) * row_bytes];
            for t in 0..m {
                let mut acc = 0f32;
                for b in 0..(k / qk) {
                    let off = b * 34;
                    let d = half::f16::from_bits(u16::from_le_bytes([
                        row[off],
                        row[off + 1],
                    ]))
                    .to_f32();
                    for jj in 0..qk {
                        let q = row[off + 2 + jj] as i8 as f32;
                        acc += x_host[t * k + b * qk + jj] * d * q;
                    }
                }
                let got = half::f16::from_bits(out[t * n + r]).to_f32();
                let diff = (got - acc).abs();
                if acc.abs() > max_ref {
                    max_ref = acc.abs();
                }
                if diff > max_diff {
                    max_diff = diff;
                    worst = (t, r);
                }
                if dual_ok {
                    let got_d = half::f16::from_bits(out_dual[t * n + r]).to_f32();
                    max_diff_dual = max_diff_dual.max((got_d - acc).abs());
                }
            }
        }
        let rel = max_diff / max_ref.max(1e-12);
        let rel_dual = if dual_ok {
            max_diff_dual / max_ref.max(1e-12)
        } else {
            0.0
        };
        println!("[mmq2-ref] n={n} k={k} m={m}: dual max|Δ|/max = {rel_dual:.3e}");
        println!(
            "[mmq2-ref] n={n} k={k} m={m}: max|Δ|/max = {rel:.3e} worst(t={},r={}) ref={max_ref:.3}",
            worst.0,
            worst.1
        );
        assert!(max_ref > 1e-3, "参考全零，测试数据无效");
        assert!(
            rel < 2e-2,
            "n={n} k={k} m={m}: MMQ2 与 CPU 参考相对误差 {rel:.3e} > 2e-2"
        );
        assert!(
            rel_dual < 2e-2,
            "n={n} k={k} m={m}: MMQ2 dual 与 CPU 参考相对误差 {rel_dual:.3e} > 2e-2"
        );
    }
}

// ===========================================================================
// **Q8_0 J=8 双组 split-K 台子**（I=32 × 2 K 半段 × 2 warp/组 = 4 warp/CTA）
// 基线 = driver 现役单发（I=64 / 128 线程，config）；dual = 新入口（同一 driver 几何）。
// 判据：① 输出对基线 <5e-3（分段 f32 求和改变加法序）；② 冷态 µs/GB/s。
// ===========================================================================
#[test]
fn gguf_mmq2_q8_0_dual_cta_ab() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    use owl_kernels::family::gguf as famg;
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = 4usize;
    let f_q = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2QuantD4::SRC,
            ops::GgufMmq2QuantD4::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("quant");
    let f_base = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8::SRC,
            ops::GgufMmq2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("base");
    let f_dual = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q8_0J8Dual::SRC,
            ops::GgufMmq2Q8_0J8Dual::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("i32");
    let flush_id = res.zeros(128 << 20).id;
    let m_pad = famg::mmq2_xq_tokens(m);

    for &(n, k) in &[
        (2048usize, 4096usize),
        (8192, 2048),
        (2048, 512),
        (512, 2048),
        (4096, 2048),
    ] {
        let wb = weight_bytes(GgmlTy::Q8_0, n, k);
        let w_host = fill_q8_0_weights_varied(n, k);
        let x_host = fill_x_f16_varied(m, k);
        let x_bytes: Vec<u8> = x_host
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let w_id = res.upload(&w_host).id;
        let x_id = res.upload(&x_bytes).id;
        let xq_id = res.zeros(famg::mmq2_xq_bytes(m, k)).id;
        let qvals = [
            LaunchVal::Ptr(res.ptr(x_id)),
            LaunchVal::Ptr(res.ptr(xq_id)),
            LaunchVal::I32(m_pad as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        let (qg, qb) = famg::mmq2_quant_geom(m, k);
        exec.launch(
            &mut res,
            OpId(owl_kernels::spec::NATIVE),
            &f_q,
            ops::GgufMmq2QuantD4::ENTRY,
            qg,
            qb,
            0,
            &qvals,
        )
        .expect("quant");
        res.stream.synchronize().unwrap();

        let base_out = res.zeros(m_pad * n * 2).id;
        let pick = owl_kernels::driver::gguf::mmq2(GgmlTy::Q8_0, m, n);
        let bvals = [
            LaunchVal::Ptr(res.ptr(w_id)),
            LaunchVal::Ptr(res.ptr(xq_id)),
            LaunchVal::Ptr(res.ptr(base_out)),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        exec.launch(
            &mut res,
            OpId(owl_kernels::spec::NATIVE),
            &f_base,
            ops::GgufMmq2Q8_0J8::ENTRY,
            pick.shape.grid,
            pick.shape.block,
            pick.shape.smem,
            &bvals,
        )
        .expect("base");
        res.stream.synchronize().unwrap();
        let y_base = res.take_u16(base_out);

        let i32_out = res.zeros(m_pad * n * 2).id;
        let dvals = [
            LaunchVal::Ptr(res.ptr(w_id)),
            LaunchVal::Ptr(res.ptr(xq_id)),
            LaunchVal::Ptr(res.ptr(i32_out)),
            LaunchVal::I32(n as i32),
            LaunchVal::I32(m as i32),
            LaunchVal::I32(k as i32),
        ];
        let dsh = owl_kernels::driver::gguf::mmq2_q8_0_j8_dual(GgmlTy::Q8_0, m, n).shape;
        exec.launch(
            &mut res,
            OpId(owl_kernels::spec::NATIVE),
            &f_dual,
            ops::GgufMmq2Q8_0J8Dual::ENTRY,
            dsh.grid,
            dsh.block,
            dsh.smem,
            &dvals,
        )
        .expect("i32");
        res.stream.synchronize().unwrap();
        let y_dual = res.take_u16(i32_out);
        let mut max_ref = 0f32;
        let mut max_diff = 0f32;
        for i in 0..m * n {
            let a = half::f16::from_bits(y_base[i]).to_f32();
            let b = half::f16::from_bits(y_dual[i]).to_f32();
            max_ref = max_ref.max(a.abs());
            max_diff = max_diff.max((a - b).abs());
        }
        let rel = max_diff / max_ref.max(1e-12);
        println!("[dual] n={n} k={k}: rel_base_diff={rel:.3e}");
        assert!(max_ref > 1e-3, "输出全零");
        assert!(rel < 5e-3, "dual vs base 相对差 {rel:.3e} > 5e-3");

        let us_base = time_us_flush(&mut res, flush_id, 20, |res| {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &f_base,
                ops::GgufMmq2Q8_0J8::ENTRY,
                pick.shape.grid,
                pick.shape.block,
                pick.shape.smem,
                &bvals,
            )
            .expect("base");
        });
        let us_dual = time_us_flush(&mut res, flush_id, 20, |res| {
            exec.launch(
                res,
                OpId(owl_kernels::spec::NATIVE),
                &f_dual,
                ops::GgufMmq2Q8_0J8Dual::ENTRY,
                dsh.grid,
                dsh.block,
                dsh.smem,
                &dvals,
            )
            .expect("i32");
        });
        println!(
            "[dual] n={n} k={k}: base {:>6.2} µs ({:>4.0} GB/s) | i32 {:>6.2} µs ({:>4.0} GB/s) time {:+.1}%",
            us_base,
            wb as f64 / (us_base * 1e3),
            us_dual,
            wb as f64 / (us_dual * 1e3),
            (us_dual / us_base - 1.0) * 100.0
        );
    }
}

// ===========================================================================
// **Strata PAIR MMVQ 原型台子**（2026-12-22）
//
// 目标 = 生产 shared gate/up 的 `owl_mmq2_grp2_q8_0_j8`（n=512,k=2048,m=4，
// 两张同形矩阵读同一份激活；生产 40 发/轮，nsys avg 10.5µs）。
// A 臂 = 现役 owl MMQ2 group2（int8-MMA, mma.m16n8k16）；
// B 臂 = 照抄 Strata `native_mmvq_pair`（Q8_0 dp4a MMVQ：grid=2*n_out，每块 1 行
//        权重 × 4 token 列，4 warp 归约，f32 输出）。
// 判据：① 输出对 A 的相对误差（激活量化布局不同，允许 int8 噪声）；
//       ② 冷态单发 µs 与聚合 GB/s。
// ===========================================================================
#[test]
fn gguf_mmvq_pair_proto_ab() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    use owl_kernels::family::gguf as famg;
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = 4usize;
    let (n, k) = (512usize, 2048usize);
    let wb = weight_bytes(GgmlTy::Q8_0, n, k);
    let w_host = fill_q8_0_weights_varied(n, k);
    let x_host = fill_x_f16_varied(m, k);
    let x_bytes: Vec<u8> = x_host
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect();
    let w0 = res.upload(&w_host).id;
    let w1 = res.upload(&w_host).id; // 同形状第二张（值相同足够对拍/计时）
    let x_id = res.upload(&x_bytes).id;
    let flush_id = res.zeros(128 << 20).id;

    // ---- 激活量化：两套布局 ----
    // A: MMQ2 D4 布局（block_q8_1_mmq）
    let m_pad = famg::mmq2_xq_tokens(m);
    let xq_mmq = res.zeros(famg::mmq2_xq_bytes(m, k)).id;
    // B: MMVQ q8_1 布局（block_q8_1，36B/32 值，[token][kblock]）
    let q8_bytes = m * (k / 32) * 36;
    let xq_q8 = res.zeros(q8_bytes).id;

    let f_q_mmq = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2QuantD4::SRC,
            ops::GgufMmq2QuantD4::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("mmq2 quant");
    let f_q_act = exec
        .load_aot(
            &mut res,
            ops::GgufQuantActF16::SRC,
            ops::GgufQuantActF16::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("quant_act_f16");

    let qm_vals = [
        LaunchVal::Ptr(res.ptr(x_id)),
        LaunchVal::Ptr(res.ptr(xq_mmq)),
        LaunchVal::I32(m_pad as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
    ];
    let (qmg, qmb) = famg::mmq2_quant_geom(m, k);
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_q_mmq,
        ops::GgufMmq2QuantD4::ENTRY,
        qmg,
        qmb,
        0,
        &qm_vals,
    )
    .expect("mmq2 quant");

    let qa_vals = [
        LaunchVal::Ptr(res.ptr(x_id)),
        LaunchVal::Ptr(res.ptr(xq_q8)),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(k as i32),
    ];
    let (qag, qab) = famg::quant_act_geom(m, k);
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_q_act,
        ops::GgufQuantActF16::ENTRY,
        qag,
        qab,
        0,
        &qa_vals,
    )
    .expect("quant_act_f16");
    res.stream.synchronize().unwrap();

    // ---- A 臂：owl MMQ2 group2 ----
    let f_grp = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp2Q8_0J8::SRC,
            ops::GgufMmq2Grp2Q8_0J8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("owl grp2");
    let out_arena = res.zeros(2 * m * n * 2).id;
    let gvals = [
        LaunchVal::Ptr(res.ptr(w0)),
        LaunchVal::Ptr(res.ptr(w1)),
        LaunchVal::Ptr(res.ptr(xq_mmq)),
        LaunchVal::Ptr(res.ptr(out_arena)),
        LaunchVal::I32(n as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(n as i32),
    ];
    let gsh = owl_kernels::driver::gguf::group_gemm(GgmlTy::Q8_0, m, n, 2).shape;
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_grp,
        ops::GgufMmq2Grp2Q8_0J8::ENTRY,
        gsh.grid,
        gsh.block,
        gsh.smem,
        &gvals,
    )
    .expect("grp2");
    res.stream.synchronize().unwrap();
    let y_base = res.take_u16(out_arena);

    // ---- B 臂：Strata PAIR MMVQ ----
    let f_pair = exec
        .load_aot(
            &mut res,
            ops::GgufQ8_0PairM4F32::SRC,
            ops::GgufQ8_0PairM4F32::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("pair");
    let y0_id = res.zeros(m * n * 4).id;
    let y1_id = res.zeros(m * n * 4).id;
    let pvals = [
        LaunchVal::Ptr(res.ptr(w0)),
        LaunchVal::Ptr(res.ptr(w1)),
        LaunchVal::Ptr(res.ptr(xq_q8)),
        LaunchVal::Ptr(res.ptr(y0_id)),
        LaunchVal::Ptr(res.ptr(y1_id)),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(n as i32),
    ];
    let pgrid = (2 * n as u32, 1, 1);
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_pair,
        ops::GgufQ8_0PairM4F32::ENTRY,
        pgrid,
        (32, 4, 1),
        0,
        &pvals,
    )
    .expect("pair");
    res.stream.synchronize().unwrap();
    let y0_f32 = res.take_f32(y0_id);
    let y1_f32 = res.take_f32(y1_id);

    // 对拍：arena 第 z 段 [m,n] f16 vs pair 第 z 张 [m,n] f32
    let mut max_ref = 0f32;
    let mut max_diff = 0f32;
    for z in 0..2 {
        let seg = &y_base[z * m * n..(z + 1) * m * n];
        let yf = if z == 0 { &y0_f32 } else { &y1_f32 };
        for (idx, &bits) in seg.iter().enumerate() {
            let a = half::f16::from_bits(bits).to_f32();
            let b = yf[idx];
            max_ref = max_ref.max(a.abs());
            max_diff = max_diff.max((a - b).abs());
        }
    }
    let rel = max_diff / max_ref.max(1e-12);
    println!("[pair] rel_diff vs owl grp2 = {rel:.3e} (max_ref={max_ref:.3})");
    assert!(max_ref > 1e-3, "参考全零");
    assert!(rel < 5e-2, "pair vs grp2 相对差 {rel:.3e} > 5e-2");

    // ---- 生产入口：PAIR f16 arena（同 owl grp2 参数/输出布局）----
    let f_pair16 = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Grp2Q8_0J8Mmvq::SRC,
            ops::GgufMmq2Grp2Q8_0J8Mmvq::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("pair_f16");
    let out16 = res.zeros(2 * m * n * 2).id;
    let p16_vals = [
        LaunchVal::Ptr(res.ptr(w0)),
        LaunchVal::Ptr(res.ptr(w1)),
        LaunchVal::Ptr(res.ptr(xq_q8)),
        LaunchVal::Ptr(res.ptr(out16)),
        LaunchVal::I32(n as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
        LaunchVal::I32(n as i32),
    ];
    let p16_sh =
        owl_kernels::driver::gguf::group_pair_q8_0(GgmlTy::Q8_0, m, n, 2).shape;
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_pair16,
        ops::GgufMmq2Grp2Q8_0J8Mmvq::ENTRY,
        p16_sh.grid,
        p16_sh.block,
        p16_sh.smem,
        &p16_vals,
    )
    .expect("pair_f16");
    res.stream.synchronize().unwrap();
    let y16 = res.take_u16(out16);
    let mut md16 = 0f32;
    for i in 0..2 * m * n {
        let a = half::f16::from_bits(y_base[i]).to_f32();
        let b = half::f16::from_bits(y16[i]).to_f32();
        md16 = md16.max((a - b).abs());
    }
    let rel16 = md16 / max_ref.max(1e-12);
    println!("[pair] f16 arena rel_diff vs owl grp2 = {rel16:.3e}");
    assert!(rel16 < 5e-2, "pair_f16 vs grp2 相对差 {rel16:.3e} > 5e-2");

    let us_grp = time_us_flush(&mut res, flush_id, 40, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_grp,
            ops::GgufMmq2Grp2Q8_0J8::ENTRY,
            gsh.grid,
            gsh.block,
            gsh.smem,
            &gvals,
        )
        .expect("grp2");
    });
    let us_pair = time_us_flush(&mut res, flush_id, 40, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_pair,
            ops::GgufQ8_0PairM4F32::ENTRY,
            pgrid,
            (32, 4, 1),
            0,
            &pvals,
        )
        .expect("pair");
    });
    let us_pair16 = time_us_flush(&mut res, flush_id, 40, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_pair16,
            ops::GgufMmq2Grp2Q8_0J8Mmvq::ENTRY,
            p16_sh.grid,
            p16_sh.block,
            p16_sh.smem,
            &p16_vals,
        )
        .expect("pair_f16");
    });
    let gbs = |us: f64| (2 * wb) as f64 / (us * 1e3);
    println!(
        "[pair] A owl grp2: {:>7.2} µs ({:>4.0} GB/s) | B Strata pair f32: {:>7.2} µs ({:>4.0} GB/s, {:+.1}%) | B2 f16 arena: {:>7.2} µs ({:>4.0} GB/s, {:+.1}%)",
        us_grp,
        gbs(us_grp),
        us_pair,
        gbs(us_pair),
        (us_pair / us_grp - 1.0) * 100.0,
        us_pair16,
        gbs(us_pair16),
        (us_pair16 / us_grp - 1.0) * 100.0
    );
}

// ===========================================================================
// **Q5_K J=8 双矩阵单发（qkv n1=8192 + z n2=4096）对拍 + 冷态台子**（2026-12-23）
// 判据：① 与旧两发逐位相同（每 CTA 同一算术）；② 合并 grid 192 vs 两发 128+64。
// ===========================================================================
#[test]
fn gguf_mmq2_q5k_pair_gate_bench() {
    let Some(ord) = owl_shared::env_reader::parse("OWL_TEST_DEVICE") else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    use owl_kernels::family::gguf as famg;
    let mut res = TestRes::new(ord);
    let mut exec = Exec::new();
    let m = 4usize;
    let f_old = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q5KJ8::SRC,
            ops::GgufMmq2Q5KJ8::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("载 q5k_j8");
    let f_pair = exec
        .load_aot(
            &mut res,
            ops::GgufMmq2Q5KPairLd::SRC,
            ops::GgufMmq2Q5KPairLd::ENTRY,
            OpId(owl_kernels::spec::NATIVE),
        )
        .expect("载 q5k_pair");
    let flush_id = res.zeros(64 << 20).id;
    let (n1, n2, k) = (8192usize, 4096usize, 2048usize);
    let wb1 = weight_bytes(GgmlTy::Q5K, n1, k);
    let wb2 = weight_bytes(GgmlTy::Q5K, n2, k);
    let w1 = res.upload(&fill_q8_0_weights(wb1));
    let w2 = res.upload(&fill_q8_0_weights(wb2));
    let xq = res.upload(&fill_xq_mmq(famg::mmq2_xq_bytes(m, k)));
    let out_old = res.zeros(famg::mmq2_xq_tokens(m) * (n1 + n2) * 2);
    let out_pair = res.zeros(famg::mmq2_xq_tokens(m) * (n1 + n2) * 2);
    // 旧链两发：分别写 out_old 的 [0..n1) 与 [n1..n1+n2)
    let mut v1 = [
        LaunchVal::Ptr(res.ptr(w1.id)),
        LaunchVal::Ptr(res.ptr(xq.id)),
        LaunchVal::Ptr(res.ptr(out_old.id)),
        LaunchVal::I32(n1 as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
    ];
    let off2 = (n1 * 2) as u64;
    let mut v2 = [
        LaunchVal::Ptr(res.ptr(w2.id)),
        LaunchVal::Ptr(res.ptr(xq.id)),
        LaunchVal::Ptr(res.ptr(out_old.id) + off2),
        LaunchVal::I32(n2 as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
    ];
    let p_old = owl_kernels::driver::gguf::mmq2(GgmlTy::Q5K, m, n1).shape;
    let p_pair = owl_kernels::driver::gguf::mmq2_q5k_pair_ld(GgmlTy::Q5K, m, n1, n2).shape;
    let v_pair = [
        LaunchVal::Ptr(res.ptr(w1.id)),
        LaunchVal::Ptr(res.ptr(w2.id)),
        LaunchVal::Ptr(res.ptr(xq.id)),
        LaunchVal::Ptr(res.ptr(out_pair.id)),
        LaunchVal::I32(n1 as i32),
        LaunchVal::I32(n2 as i32),
        LaunchVal::I32(m as i32),
        LaunchVal::I32(k as i32),
    ];
    // 参考：逐矩阵独立写连续缓冲（避免旧链按行 stride=n1 打包问题）
    let ref1 = res.zeros(famg::mmq2_xq_tokens(m) * n1 * 2);
    let ref2 = res.zeros(famg::mmq2_xq_tokens(m) * n2 * 2);
    v1[2] = LaunchVal::Ptr(res.ptr(ref1.id));
    v2[2] = LaunchVal::Ptr(res.ptr(ref2.id));
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_old,
        ops::GgufMmq2Q5KJ8::ENTRY,
        p_old.grid,
        p_old.block,
        p_old.smem,
        &v1,
    )
    .expect("old1");
    let p_old2 = owl_kernels::driver::gguf::mmq2(GgmlTy::Q5K, m, n2).shape;
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_old,
        ops::GgufMmq2Q5KJ8::ENTRY,
        p_old2.grid,
        p_old2.block,
        p_old2.smem,
        &v2,
    )
    .expect("old2");
    exec.launch(
        &mut res,
        OpId(owl_kernels::spec::NATIVE),
        &f_pair,
        ops::GgufMmq2Q5KPairLd::ENTRY,
        p_pair.grid,
        p_pair.block,
        p_pair.smem,
        &v_pair,
    )
    .expect("pair");
    res.stream.synchronize().unwrap();
    let a1 = res.take_u16(ref1.id);
    let a2 = res.take_u16(ref2.id);
    let b = res.take_u16(out_pair.id);
    let mut nbit = 0usize;
    for j in 0..m {
        for i in 0..n1 {
            let x = a1[j * n1 + i];
            let y = b[j * (n1 + n2) + i];
            if x != y {
                nbit += 1;
            }
        }
        for i in 0..n2 {
            let x = a2[j * n2 + i];
            let y = b[j * (n1 + n2) + n1 + i];
            if x != y {
                nbit += 1;
            }
        }
    }
    let us_old = time_us_flush(&mut res, flush_id, 20, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_old,
            ops::GgufMmq2Q5KJ8::ENTRY,
            p_old.grid,
            p_old.block,
            p_old.smem,
            &v1,
        )
        .expect("old1");
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_old,
            ops::GgufMmq2Q5KJ8::ENTRY,
            p_old2.grid,
            p_old2.block,
            p_old2.smem,
            &v2,
        )
        .expect("old2");
    });
    let us_pair = time_us_flush(&mut res, flush_id, 20, |res| {
        exec.launch(
            res,
            OpId(owl_kernels::spec::NATIVE),
            &f_pair,
            ops::GgufMmq2Q5KPairLd::ENTRY,
            p_pair.grid,
            p_pair.block,
            p_pair.smem,
            &v_pair,
        )
        .expect("pair");
    });
    println!(
        "[q5k-pair] n1={n1} n2={n2} k={k} m={m}: nbit_diff={nbit} | old two-launch {:.2}µs | pair {:.2}µs ({:+.1}%)",
        us_old,
        us_pair,
        (us_pair / us_old - 1.0) * 100.0
    );
    assert_eq!(nbit, 0, "pair vs old two-launch bit diff = {nbit}");
}
