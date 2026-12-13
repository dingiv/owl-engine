//! Qwen4 engine TP2 真机门（2026-12-04，P0）。
//!
//! 只跑**短上下文 eager prefill**：
//! - 两 rank 各装半份文本权重（rank0 18.95 GiB 已在模型层验证）；
//! - `TpEngine` 装配 + `submit_session` 一次 prefill；
//! - 判据 = turn 完成、token 非空、logits 有限（首 token 语义待 tokenizer
//!   官方编码器接入后再钉 oracle）。
//!
//! 跑法（两张空闲 3090 Ti 的 BDF）：
//! `OWL_QWEN4_FP8=<官方目录> OWL_QWEN4_TP_DEV_A=41:00.0 \
//!  OWL_QWEN4_TP_DEV_B=42:00.0 cargo test -p owl-engine --lib \
//!  gpu_qwen4_35b_tp2_prefill -- --nocapture`

use crate::engine::{EngineBuilder, EngineConfig, EngineKnobs};
use crate::parallel::tp::TpEngine;
use crate::running::Engine;
use crate::turn::TurnEvent;
use owl_iface::contract::DeviceClient;

fn dev(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .filter(|s| !s.is_empty())
        .map(|bdf| owl_cuda::resolve_ordinal_by_bdf(&bdf).unwrap_or_else(|e| panic!("{e}")))
}

#[test]
fn gpu_qwen4_35b_tp2_prefill() {
    let (Some(oa), Some(ob)) = (
        dev("OWL_QWEN4_TP_DEV_A").or_else(|| dev("OWL_GGUF_TP_DEV_A")),
        dev("OWL_QWEN4_TP_DEV_B").or_else(|| dev("OWL_GGUF_TP_DEV_B")),
    ) else {
        owl_shared::testkit::report::skip(
            "需 OWL_QWEN4_TP_DEV_A / OWL_QWEN4_TP_DEV_B(两张空闲 3090 Ti 的 BDF)",
        );
        return;
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
        return;
    };
    assert_ne!(oa, ob, "TP2 需要两张不同的卡");
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt")
                .block_on(body(std::path::PathBuf::from(dir), oa, ob))
        })
        .expect("起测试线程")
        .join()
        .expect("Qwen4 TP2 门失败");
}

/// **单卡（world=1）对照门**（2026-12-06，L4）。
///
/// 用途：把"模型接线 bug"与"TP 分片 bug"分开。TP2 出乱码时，先看 world=1
/// 是否正常 —— 正常 ⇒ 分片面（MoE expert 窗口 / QSA head 切分 / PLE 复制）；
/// 同样乱 ⇒ 单 rank 模型语义（QSA/GDN/HC/MoE/lm_head）。
///
/// `OWL_QWEN4_TP_DEV_A=41:00.0 OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_GEN=6 ///  cargo test -p owl-engine --lib gpu_qwen4_35b_tp1_prefill -- --nocapture`
#[test]
fn gpu_qwen4_35b_tp1_prefill() {
    let Some(oa) = dev("OWL_QWEN4_TP_DEV_A") else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_TP_DEV_A(单张空闲 3090 Ti 的 BDF)");
        return;
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
        return;
    };
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt")
                .block_on(body_tp1(std::path::PathBuf::from(dir), oa))
        })
        .expect("起测试线程")
        .join()
        .expect("Qwen4 TP1 门失败");
}

async fn body_tp1(dir: std::path::PathBuf, oa: usize) {
    let t0 = std::time::Instant::now();
    let ple = std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
    let mut e = EngineBuilder::new(cfg(oa)).expect("engine rank0");
    let loaded = e
        .loader()
        .slice(0, 1)
        .load_qwen4_with_ple(&dir, ple)
        .await
        .expect("单卡装载");
    eprintln!("[qwen4-tp1] 装载 {:.2}s", t0.elapsed().as_secs_f32());
    let mut running: Engine<_> = e.run(loaded).await.expect("run");
    let gen: usize = std::env::var("OWL_QWEN4_TP_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let prompt = std::env::var("OWL_QWEN4_PROMPT")
        .unwrap_or_else(|_| "The capital of France is".to_string());
    let (_, turn) = running
        .submit_session_ex(Some(1), prompt, gen, true)
        .expect("submit");
    let t_gen = std::time::Instant::now();
    let mut text = String::new();
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Token { turn: t, delta } if t == turn => text.push_str(&delta),
            TurnEvent::Completed { turn: t, .. } if t == turn => break,
            TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
            _ => {}
        }
    }
    eprintln!(
        "[qwen4-tp1] 完成 总 {:.2}s / 推理 {:.2}s · text={text:?}",
        t0.elapsed().as_secs_f32(),
        t_gen.elapsed().as_secs_f32()
    );
    running.shutdown_tp().await.expect("shutdown");
}

/// **质量金标门**（2026-12-06，质量线）。
///
/// 与 `gpu_qwen4_35b_tp2_prefill`（只验"跑通 + token 非空"）的分工：
/// 这里钉**语义**——同样的 prompt、同样的档（协议档 / greedy / effort=off），
/// 模型必须给出同样的正确答案。任何"数值面被改坏"（kernel 重写、融合、
/// 分片、协议编码）都会在这里**响亮红**，而不是靠人肉看日志。
///
/// 为什么用"答案片段"而不是 logits 逐位：跨分支/跨驱动的 logits 本就有
/// f16 累加序差异（实测 near-tie 会翻转），钉数值只会天天红；钉**语义**
/// 才是质量线的判据。日志里同时打完整输出，便于人工复核。
///
/// 重钉基线（确认新行为正确后）：`OWL_QWEN4_CANARY_REBASE=1`。
///
/// ```text
/// OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 OWL_QWEN4_TP_DEV_B=42:00.0 \
///   cargo test -p owl-engine --lib gpu_qwen4_quality_canary -- --nocapture
/// ```
#[test]
fn gpu_qwen4_quality_canary() {
    let (Some(oa), Some(ob)) = (dev("OWL_QWEN4_TP_DEV_A"), dev("OWL_QWEN4_TP_DEV_B")) else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_TP_DEV_A / B（两张空闲 3090 Ti）");
        return;
    };
    // **口径 = 生产（协议档）**，2026-12-06 定谳：
    // 本门量的是"用户真正拿到的那条路"（chat template + reasoning/effort）。
    // `raw_completion` 是诊断档（`OWL_QWEN4_RAW`）——裸续写在短 prompt 上
    // 本身就是高熵掷硬币：INT8 KV 的 ~2% logit 噪声就能把 17*23 的续写翻成
    // 另一种文风（实测 f16→"391"、int8→FAQ 页），而协议档 3/3 全对。
    // 要复跑旧 raw 口径：`OWL_QWEN4_CANARY_RAW=1`。
    let canary_raw = std::env::var("OWL_QWEN4_CANARY_RAW").ok().as_deref() == Some("1");
    // 思考档：本门量**直接作答**的语义（24 token 预算里跑不完 think 块）。
    // `admission` 目前直接读 env（FIXME 已在那边标记），故这里显式钉 off；
    // 外部显式设了 `OWL_QWEN4_REASONING` 则尊重外部。
    if std::env::var_os("OWL_QWEN4_REASONING").is_none() {
        std::env::set_var("OWL_QWEN4_REASONING", "off");
    }
    let mut cfg = move |ord: usize| {
        let mut c = cfg(ord);
        if !canary_raw {
            c.knobs.raw_completion = false;
        }
        c
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
        return;
    };
    // (prompt, 必须出现的答案片段) —— 语义金标，容忍措辞差异
    let cases: [(&str, &[&str]); 3] = [
        ("What is 17 * 23?", &["391"]),
        ("用一句话解释什么是梯度下降", &["梯度", "优化"]),
        ("The capital of France is", &["Paris"]),
    ];
    let dir = std::path::PathBuf::from(dir);
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt")
                .block_on(async move {
                    let mut e0 = EngineBuilder::new(cfg(oa)).expect("rank0");
                    let ledger0 = e0.ledger_cell();
                    let mut e1 =
                        EngineBuilder::new_with_ledger(cfg(ob), ledger0, 1).expect("rank1");
                    let l0 = e0
                        .loader()
                        .slice(0, 2)
                        .load_qwen4_with_ple(&dir, true)
                        .await
                        .expect("rank0 装载");
                    let l1 = e1
                        .loader()
                        .slice(1, 2)
                        .load_qwen4_with_ple(&dir, true)
                        .await
                        .expect("rank1 装载");
                    let tp = TpEngine::assemble(vec![e0, e1], vec![l0, l1])
                        .await
                        .expect("TP2 装配");
                    let mut running: Engine<_> = tp.run().await.expect("run");
                    let rebase =
                        std::env::var("OWL_QWEN4_CANARY_REBASE").ok().as_deref() == Some("1");
                    for (i, (prompt, needles)) in cases.iter().enumerate() {
                        let (_, turn) = running
                            // 真实使用口径 = 认 EOS（测试主门仍用 ignore_eos=true 暴露"停不下来"）
                            .submit_session_ex(Some((i + 1) as u64), *prompt, 24, false)
                            .expect("submit");
                        let mut text = String::new();
                        loop {
                            match running.pump().await.expect("pump") {
                                TurnEvent::Token { turn: t, delta } if t == turn => {
                                    text.push_str(&delta)
                                }
                                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                                TurnEvent::Failed { turn: t, err } => {
                                    panic!("t{t} 失败: {err}")
                                }
                                TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
                                _ => {}
                            }
                        }
                        eprintln!("[canary] prompt={prompt:?} → {text:?}");
                        if rebase {
                            for n in needles.iter() {
                                eprintln!("[canary][rebase] 期望片段 {n:?}");
                            }
                            continue;
                        }
                        for n in needles.iter() {
                            assert!(
                                text.contains(n),
                                "[canary] prompt={prompt:?} 的答案缺片段 {n:?}（实得 {text:?}）\
                                 —— 数值面/协议面被改坏；确认新行为正确后用 \
                                 OWL_QWEN4_CANARY_REBASE=1 重钉"
                            );
                        }
                    }
                    running.shutdown_tp().await.expect("shutdown");
                })
        })
        .expect("起测试线程")
        .join()
        .expect("质量金标门失败");
}

/// **单卡 FP8 KV 语义金标**（2026-12-06；40 系档 = 4080 SUPER / Ada）。
///
/// 为什么单卡 + AWQ：35B 的 FP8 检查点 35 GiB 单卡装不下，但 **AWQ-INT4**
/// （`pack-quantized`：routed/MTP experts 4 bit，其余留 FP8）只有 ~20 GiB，
/// 单张 32G 卡放得下 ⇒ FP8 KV 可以跑**全模型**而不是核级替身。
///
/// 口径与 `gpu_qwen4_quality_canary` 一致（生产协议档 + effort=off），
/// 金标片段同源；KV 档由 `OWL_QWEN4_KV=fp8|int8|f16` 决定。
///
/// ```text
/// OWL_QWEN4_AWQ=<AWQ 目录> OWL_QWEN4_TP_DEV_A=81:00.0 OWL_QWEN4_KV=fp8 ///   cargo test -p owl-engine --lib gpu_qwen4_awq_tp1_fp8kv_canary ///   --features owl-kernels/device,owl-kernels/cublas,owl-kernels/marlin -- \
///   --nocapture --test-threads=1
/// ```
#[test]
fn gpu_qwen4_awq_tp1_fp8kv_canary() {
    let Some(oa) = dev("OWL_QWEN4_TP_DEV_A") else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_TP_DEV_A（一张空闲卡，4080 = 81:00.0）");
        return;
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_AWQ") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_AWQ 未设（AWQ-INT4 目录）");
        return;
    };
    if std::env::var_os("OWL_QWEN4_REASONING").is_none() {
        std::env::set_var("OWL_QWEN4_REASONING", "off");
    }
    let cases: [(&str, &[&str]); 3] = [
        ("What is 17 * 23?", &["391"]),
        ("用一句话解释什么是梯度下降", &["梯度", "优化"]),
        ("The capital of France is", &["Paris"]),
    ];
    let dir = std::path::PathBuf::from(dir);
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt")
                .block_on(async move {
                    let mut c = cfg(oa);
                    c.knobs.raw_completion = false;
                    eprintln!(
                        "[canary-awq] kv_quant={:?} page={} pool_tokens={:?}",
                        c.knobs.env.kv.quant, c.knobs.env.kv.page, c.knobs.pool_tokens
                    );
                    let mut e = EngineBuilder::new(c).expect("engine");
                    // `OWL_QWEN4_PLE=0` = 关 PLE（消融：Qwen4 的 PLE 是 n-gram 记忆注入，
                    // 关掉后输出**不是官方语义** —— 用来 A/B 定位"是 PLE 缺还是主干错"）。
                    let ple_on = std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
                    let loaded = e
                        .loader()
                        .slice(0, 1)
                        .ple_table(owl_shared::config::PleTableTier::Mmap)
                        .load_qwen4_paged(
                            &dir,
                            ple_on,
                            64,
                            None, // residency
                            // `OWL_QWEN4_PAGED_QUANT=w4a8` = 专家侧 int8 张量核；
                            // 缺省 w4a16（旧档基线）。
                            match std::env::var("OWL_QWEN4_PAGED_QUANT").ok().as_deref() {
                                Some("w4a8") => {
                                    owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32A8
                                }
                                _ => owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                            },
                            owl_shared::config::MoeEvict::Lru,
                            "",
                            "",
                        )
                        .await
                        .expect("AWQ 装载(单卡)");
                    let mut running: Engine<_> = e.run(loaded).await.expect("run");
                    // **prefill 计时档**（`OWL_QWEN4_BENCH_PROMPT`）：只跑给定
                    // prompt、gen=1、不做金标断言 —— 用来 A/B W4A16 vs W4A8 的
                    // 前填成本（权重 resident，纯 GEMM 面）。
                    if let Ok(bp) = std::env::var("OWL_QWEN4_BENCH_PROMPT") {
                        let t0 = std::time::Instant::now();
                        let (_, turn) = running
                            .submit_session_ex(Some(99), bp, 1, true)
                            .expect("submit bench");
                        loop {
                            match running.pump().await.expect("pump") {
                                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                                TurnEvent::Failed { turn: t, err } => {
                                    panic!("bench t{t} 失败: {err}")
                                }
                                TurnEvent::Idle => panic!("bench turn 丢失"),
                                _ => {}
                            }
                        }
                        eprintln!(
                            "[bench-prefill] quant={:?} 首 token {:.3}s",
                            std::env::var("OWL_QWEN4_PAGED_QUANT")
                                .unwrap_or_else(|_| "w4a16".into()),
                            t0.elapsed().as_secs_f64()
                        );
                        return;
                    }
                    // 生成长度：金标默认 24；`OWL_QWEN4_CANARY_GEN` 可拉长做速度 A/B。
                    let gen: usize = std::env::var("OWL_QWEN4_CANARY_GEN")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(24);
                    let t_all = std::time::Instant::now();
                    for (i, (prompt, needles)) in cases.iter().enumerate() {
                        let (_, turn) = running
                            .submit_session_ex(Some((i + 1) as u64), *prompt, gen, false)
                            .expect("submit");
                        let mut text = String::new();
                        loop {
                            match running.pump().await.expect("pump") {
                                TurnEvent::Token { turn: t, delta } if t == turn => {
                                    text.push_str(&delta)
                                }
                                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                                TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
                                TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
                                _ => {}
                            }
                        }
                        eprintln!("[canary-awq] gen={gen} prompt={prompt:?} → {text:?}");
                        for n in needles.iter() {
                            assert!(
                                text.contains(n),
                                "[canary-awq] prompt={prompt:?} 缺片段 {n:?}（实得 {text:?}）"
                            );
                        }
                    }
                    eprintln!(
                        "[canary-awq] 三 prompt 合计 {:.2}s（gen={gen}）",
                        t_all.elapsed().as_secs_f32()
                    );
                })
        })
        .expect("起测试线程")
        .join()
        .expect("AWQ/FP8 金标门失败");
}

/// **Qwen4 GGUF 点火门**（2026-12-13）：单卡 + 专家 K=E 全驻留 + PLE off。
///
/// 这是 GGUF 线第一次真机前向：权重 = GGUF 块字节（零解量化），专家 GEMM =
/// `gguf.expert_gemm`（槽间接 MMVQ）。金标片段与 AWQ/FP8 档同源。
///
/// ```text
/// OWL_QWEN4_GGUF_DIR=<.../UD-IQ4_XS> OWL_QWEN4_TP_DEV_A=41:00.0 \
///   GDN_TRITON_PY=<...> cargo test -p owl-engine --lib gpu_qwen4_gguf_canary -- --nocapture
/// ```
#[test]
fn gpu_qwen4_gguf_canary() {
    let Some(oa) = dev("OWL_QWEN4_TP_DEV_A") else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_TP_DEV_A（一张空闲卡）");
        return;
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_GGUF_DIR") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_GGUF_DIR 未设（GGUF 档目录）");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    // 首片（`*-00001-of-*`）；单文件档直接用目录里唯一的 .gguf
    let first = std::fs::read_dir(&dir)
        .expect("读 GGUF 目录")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "gguf").unwrap_or(false))
        .min_by_key(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default()
        })
        .expect("GGUF 目录里没有 .gguf");
    if std::env::var_os("OWL_QWEN4_REASONING").is_none() {
        std::env::set_var("OWL_QWEN4_REASONING", "off");
    }
    let cases: [(&str, &[&str]); 3] = [
        ("What is 17 * 23?", &["391"]),
        ("用一句话解释什么是梯度下降", &["梯度", "优化"]),
        ("The capital of France is", &["Paris"]),
    ];
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt")
                .block_on(async move {
                    let mut c = cfg(oa);
                    c.knobs.raw_completion = false;
                    let t0 = std::time::Instant::now();
                    let mut e = EngineBuilder::new(c).expect("engine");
                    // PLE 默认开（GGUF 内嵌 IQ4_NL 表已接）；`OWL_QWEN4_PLE=0` 消融。
                    let ple_on =
                        std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
                    let loaded = e
                        .loader()
                        .slice(0, 1)
                        .ple_table(owl_shared::config::PleTableTier::Mmap)
                        .load_qwen4_gguf(&first, ple_on)
                        .await
                        .expect("GGUF 装载");
                    eprintln!(
                        "[gguf-boot] 装载+就绪 {:.1}s（first={}）",
                        t0.elapsed().as_secs_f32(),
                        first.file_name().unwrap_or_default().to_string_lossy()
                    );
                    let mut running: Engine<_> = e.run(loaded).await.expect("run");
                    let gen: usize = std::env::var("OWL_QWEN4_CANARY_GEN")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(24);
                    // **测速档**（`OWL_QWEN4_GGUF_BENCH=1`）：只跑一条 prompt、
                    // 不判金标片段，打印 decode 速度与全文（核是否在解码路径上
                    // 的现场证据 = nsys 的 `owl_gguf_expert_gemm_*` 计数）。
                    if std::env::var("OWL_QWEN4_GGUF_BENCH").ok().as_deref() == Some("1") {
                        let prompt = std::env::var("OWL_QWEN4_PROMPT")
                            .unwrap_or_else(|_| "The capital of France is".into());
                        let t1 = std::time::Instant::now();
                        let (_, turn) = running
                            .submit_session_ex(Some(7), prompt, gen, true)
                            .expect("submit bench");
                        let mut text = String::new();
                        let mut ntok = 0usize;
                        let mut t_first = None;
                        loop {
                            match running.pump().await.expect("pump") {
                                TurnEvent::Token { turn: t, delta } if t == turn => {
                                    if t_first.is_none() {
                                        t_first = Some(t1.elapsed().as_secs_f64());
                                    }
                                    ntok += 1;
                                    text.push_str(&delta)
                                }
                                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                                TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
                                TurnEvent::Idle => panic!("bench turn 丢失"),
                                _ => {}
                            }
                        }
                        let ttft = t_first.unwrap_or(0.0);
                        let total = t1.elapsed().as_secs_f64();
                        let dec = if ntok > 1 { (ntok - 1) as f64 / (total - ttft) } else { 0.0 };
                        eprintln!(
                            "[gguf-bench] gen={ntok} TTFT={ttft:.3}s 总={total:.2}s ⇒ decode **{dec:.1} tok/s**"
                        );
                        eprintln!("[gguf-bench] text={text:?}");
                        running.shutdown_tp().await.ok();
                        return;
                    }
                    for (i, (prompt, needles)) in cases.iter().enumerate() {
                        let (_, turn) = running
                            .submit_session_ex(Some((i + 1) as u64), *prompt, gen, false)
                            .expect("submit");
                        let mut text = String::new();
                        loop {
                            match running.pump().await.expect("pump") {
                                TurnEvent::Token { turn: t, delta } if t == turn => {
                                    text.push_str(&delta)
                                }
                                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                                TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
                                TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
                                _ => {}
                            }
                        }
                        eprintln!("[gguf-canary] prompt={prompt:?} → {text:?}");
                        for n in needles.iter() {
                            assert!(
                                text.contains(n),
                                "[gguf-canary] prompt={prompt:?} 缺片段 {n:?}（实得 {text:?}）"
                            );
                        }
                    }
                    eprintln!(
                        "[gguf-canary] 三 prompt 合计 {:.2}s（gen={gen}，含装载）",
                        t0.elapsed().as_secs_f32()
                    );
                })
        })
        .expect("起测试线程")
        .join()
        .expect("GGUF 点火门失败");
}

fn cfg(ordinal: usize) -> EngineConfig {
    // L4 诊断：`OWL_QWEN4_RAW=0` 关掉裸续写，让提交走**协议档**
    // （`try_encode_chat` + `OWL_QWEN4_REASONING`），否则 raw_completion
    // 会让协议分支整条短路 —— 思考档 env 设了也不生效（2026-12-06 发现）。
    let raw = std::env::var("OWL_QWEN4_RAW").ok().as_deref() != Some("0");
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        raw_completion: raw,
        no_graph: true,
        ..Default::default()
    };
    // L4：同步点掩码（`owl_shared::config::sync_bit` 的位或；0 = 生产基线）
    if let Ok(m) = std::env::var("OWL_QWEN4_SYNC") {
        if let Ok(v) = u32::from_str_radix(m.trim_start_matches("0x"), 16) {
            knobs.cuda.sync_mask = v;
        }
    }
    // L4：装载校验（整块回读 vs host 暂存校验和）。装载路径若存在竞态/串块，
    // 这里会直接报失配 —— 用来把「装载错」与「算子接线错」分开。
    if std::env::var("OWL_QWEN4_LOAD_VERIFY").ok().as_deref() == Some("1") {
        knobs.load.verify = true;
    }
    // 装载逐键分相（`[load]` 探针 → stderr）
    if std::env::var("OWL_QWEN4_LOAD_TAP").ok().as_deref() == Some("1") {
        knobs.load.debug_tap = true;
    }
    // L4：首 token 的 top-K logits 落盘（`[probes] logit_dump` 的测试入口）
    knobs.logit_dump = std::env::var("OWL_QWEN4_LOGIT_DUMP").unwrap_or_default();
    // 主 KV 池格式：`OWL_QWEN4_KV=int8`（30 系档）/ `fp8`（40 系档 = Ada
    // e4m3）/ 缺省 f16。三档各自对应 QSA 的一条臂。
    match std::env::var("OWL_QWEN4_KV").ok().as_deref() {
        Some("int8") => knobs.env.kv.quant = owl_models::env::KvQuant::Int8,
        Some("fp8") => knobs.env.kv.quant = owl_models::env::KvQuant::Fp8E4M3,
        _ => {}
    }
    // 视觉塔按 grid 捕获 CUDA 图（缺省 = EngineKnobs::default() 的 true；
    // 环境变量只用于 A/B 关闭：`OWL_QWEN4_VIS_GRAPH=0`）
    if let Ok(v) = std::env::var("OWL_QWEN4_VIS_GRAPH") {
        knobs.vision_graph = v != "0";
    }
    // 视觉塔线性层 GEMM 档（生产走 `[vision] gemm`；这里只是测试夹具）：
    // `OWL_QWEN4_VIS_GEMM=int8` ⇒ CUTLASS int8（需 feature `cutlass-i8`）。
    match std::env::var("OWL_QWEN4_VIS_GEMM").ok().as_deref() {
        Some("int8") => knobs.vision_gemm = owl_shared::config::VisionGemm::Int8,
        Some("fp8") => knobs.vision_gemm = owl_shared::config::VisionGemm::Fp8,
        _ => {}
    }
    knobs.pool_tokens = Some(4096);
    knobs.gdn_slots = 1;
    knobs.ram_pool_size = 32;
    knobs.snap_device_slots = 0;
    // 本门是**纯解码/金标**档，不跑 prefix reuse；而 `prefix_cache = true`（缺省）
    // 在混合模型上与 `snap_device_slots = 0` 互斥 —— boot 会按设计响亮拒
    // （`[store] prefix_cache … 需要 snap_device_slots > 0`，见 `00becd8e`）。
    // 复用面另有 E2E 门（`qwen4-gguf` HTTP `reuse`），此处显式关掉以避免门互撞。
    knobs.prefix_cache = false;
    if let Ok(p) = std::env::var("OWL_LOGIT_DUMP") {
        knobs.logit_dump = p;
    }
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 4096,
        prefill_chunk: 64,
        knobs,
    }
}

async fn body(dir: std::path::PathBuf, oa: usize, ob: usize) {
    let t0 = std::time::Instant::now();
    let mut e0 = EngineBuilder::new(cfg(oa)).expect("engine rank0");
    let ledger0 = e0.ledger_cell();
    // rank1 的账本必须在装载前接过（装载即发事件）；生产 boot 也是先建
    // 两个 builder，再双线程并行 load。
    let mut e1 = EngineBuilder::new_with_ledger(cfg(ob), ledger0, 1).expect("engine rank1");
    let parallel = std::env::var("OWL_QWEN4_TP_PARALLEL").ok().as_deref() != Some("0");
    // PLE：默认**开**（官方语义）；`OWL_QWEN4_PLE=0` 退回 P0 smoke。
    // 开启时 boot 会把 19 GiB F8 表灌进 pinned host 段（多花 ~20-40s）。
    let ple = std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
    // `OWL_QWEN4_PAGED=<K>` = Paged Experts 档（每层 K 槽）；未设 = 全驻留。
    let paged: Option<usize> = std::env::var("OWL_QWEN4_PAGED")
        .ok()
        .and_then(|s| s.parse().ok());
    // PLE 表落地（`OWL_QWEN4_PLE_TABLE=mmap` 走文件映射；缺省 pinned）。
    // **缺省 mmap**（2026-12-06 装载性能）：pinned 档要把 19 GiB 表灌进
    // pinned 段（实测 assemble 相 +23s），而 mmap 档零拷贝（首次 gather 缺页）。
    // 要 steady-state 最快（GPU 核直读 host）仍可显式 `OWL_QWEN4_PLE_TABLE=pinned`。
    let ple_table = match std::env::var("OWL_QWEN4_PLE_TABLE").ok().as_deref() {
        Some("pinned") => owl_shared::config::PleTableTier::Pinned,
        _ => owl_shared::config::PleTableTier::Mmap,
    };
    // 量化格式由检查点 config 定（AWQ 档 = pack-quantized）。
    let paged_quant = owl_models::formats::qwen4::Qwen4Cfg::from_path(&dir.join("config.json"))
        .map(|c| match c.quant.as_ref().map(|q| q.method.as_str()) {
            Some("pack-quantized") => {
                match std::env::var("OWL_QWEN4_PAGED_QUANT").ok().as_deref() {
                    Some("w4a8") => owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32A8,
                    _ => owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                }
            }
            _ => owl_models::layers::qwen4::moe::paged::PagedQuant::Fp8,
        })
        .unwrap_or(owl_models::layers::qwen4::moe::paged::PagedQuant::Fp8);
    let (l0, l1) = if parallel {
        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("rank0 loader rt");
                let t = std::time::Instant::now();
                let out = rt.block_on(async {
                    match paged {
                        Some(k) => {
                            e0.loader()
                                .slice(0, 2)
                                .ple_table(ple_table)
                                .load_qwen4_paged(
                                    &dir,
                                    ple,
                                    k,
                                    None, // residency（P2：None = 不设驻留比）
                                    paged_quant,
                                    owl_shared::config::MoeEvict::Lru,
                                    "",
                                    "",
                                )
                                .await
                        }
                        None => {
                            e0.loader()
                                .slice(0, 2)
                                .ple_table(ple_table)
                                .load_qwen4_with_ple(&dir, ple)
                                .await
                        }
                    }
                });
                eprintln!("[qwen4-tp2] rank0 装载 {:.2}s", t.elapsed().as_secs_f32());
                out
            });
            let h1 = scope.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("rank1 loader rt");
                let t = std::time::Instant::now();
                let out = rt.block_on(async {
                    match paged {
                        Some(k) => {
                            e1.loader()
                                .slice(1, 2)
                                .ple_table(ple_table)
                                .load_qwen4_paged(
                                    &dir,
                                    ple,
                                    k,
                                    None, // residency（P2：None = 不设驻留比）
                                    paged_quant,
                                    owl_shared::config::MoeEvict::Lru,
                                    "",
                                    "",
                                )
                                .await
                        }
                        None => {
                            e1.loader()
                                .slice(1, 2)
                                .ple_table(ple_table)
                                .load_qwen4_with_ple(&dir, ple)
                                .await
                        }
                    }
                });
                eprintln!("[qwen4-tp2] rank1 装载 {:.2}s", t.elapsed().as_secs_f32());
                out
            });
            (
                h0.join().expect("rank0 线程"),
                h1.join().expect("rank1 线程"),
            )
        })
    } else {
        let t = std::time::Instant::now();
        let l0 = match paged {
            Some(k) => e0
                .loader()
                .slice(0, 2)
                .ple_table(ple_table)
                .load_qwen4_paged(
                    &dir,
                    ple,
                    k,
                    None, // residency
                    paged_quant,
                    owl_shared::config::MoeEvict::Lru,
                    "",
                    "",
                )
                .await
                .expect("rank0 装载"),
            None => e0
                .loader()
                .slice(0, 2)
                .load_qwen4_with_ple(&dir, ple)
                .await
                .expect("rank0 装载"),
        };
        eprintln!("[qwen4-tp2] rank0 装载 {:.2}s", t.elapsed().as_secs_f32());
        let t = std::time::Instant::now();
        let l1 = match paged {
            Some(k) => e1
                .loader()
                .slice(1, 2)
                .ple_table(ple_table)
                .load_qwen4_paged(
                    &dir,
                    ple,
                    k,
                    None, // residency
                    paged_quant,
                    owl_shared::config::MoeEvict::Lru,
                    "",
                    "",
                )
                .await
                .expect("rank1 装载"),
            None => e1
                .loader()
                .slice(1, 2)
                .load_qwen4_with_ple(&dir, ple)
                .await
                .expect("rank1 装载"),
        };
        eprintln!("[qwen4-tp2] rank1 装载 {:.2}s", t.elapsed().as_secs_f32());
        (Ok(l0), Ok(l1))
    };
    let l0 = l0.expect("rank0 装载");
    let l1 = l1.expect("rank1 装载");
    let raw = std::env::var("OWL_QWEN4_RAW").ok().as_deref() != Some("0");
    let effort = std::env::var("OWL_QWEN4_REASONING").unwrap_or_else(|_| "high".into());
    eprintln!(
        "[qwen4-tp2] 装载 {:.2}s · layers {}/{} · parallel={parallel} · raw={raw} · effort={effort}",
        t0.elapsed().as_secs_f32(),
        l0.model.num_layers(),
        l1.model.num_layers()
    );
    assert_eq!(l0.model.num_layers(), 40);
    assert_eq!(l1.model.num_layers(), 40);

    // **端到端装载分相**（2026-12-06 性能面）：从「开始装载」到「server 可服务」。
    // 判据 = `load`（两 rank 权重+表）/ `assemble`（TP 汇合）/ `run`（池+图捕获，
    // 之后才收请求）三段；`to_serve` = 三者之和。
    let t_load_end = std::time::Instant::now();
    let tp = TpEngine::assemble(vec![e0, e1], vec![l0, l1])
        .await
        .expect("TP2 装配");
    let t_asm = t_load_end.elapsed();
    let t_run0 = std::time::Instant::now();
    let mut running: Engine<_> = tp.run().await.expect("run");
    let t_run = t_run0.elapsed();
    eprintln!(
        "[boot-e2e] to_serve={:.2}s（load+assemble 至 {:.2}s · assemble {:.2}s · run {:.2}s）",
        t0.elapsed().as_secs_f32(),
        t_load_end.duration_since(t0).as_secs_f32(),
        t_asm.as_secs_f32(),
        t_run.as_secs_f32()
    );
    // 生成长度：默认 1（P0 纯 prefill 门）；`OWL_QWEN4_TP_GEN=4` 等 = **连 decode**
    // 一起验（QSA 的 paged decode 步表走 `phases/batch.rs`）。
    let gen: usize = std::env::var("OWL_QWEN4_TP_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    // 多 prompt 诊断（L4）：`OWL_QWEN4_PROMPTS="a||b||c"`，每项一个新会话。
    let prompts: Vec<String> = std::env::var("OWL_QWEN4_PROMPTS")
        .map(|s| s.split("||").map(|x| x.to_string()).collect())
        .unwrap_or_else(|_| {
            vec![std::env::var("OWL_QWEN4_PROMPT")
                .unwrap_or_else(|_| "The capital of France is".to_string())]
        });
    let mut any = false;
    for (i, prompt) in prompts.into_iter().enumerate() {
        let sid = (i + 1) as u64;
        let (_, turn) = running
            .submit_session_ex(
                Some(sid),
                prompt.clone(),
                gen,
                // `OWL_QWEN4_IGNORE_EOS=0` = 认 EOS（判"答完会不会自己停"）；
                // 缺省 1 保持历史口径（强制续写，用来暴露"停不下来"的病）。
                std::env::var("OWL_QWEN4_IGNORE_EOS").ok().as_deref() != Some("0"),
            )
            .expect("submit");
        let t_gen = std::time::Instant::now();
        let mut text = String::new();
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Token { turn: t, delta } if t == turn => text.push_str(&delta),
                TurnEvent::Completed { turn: t, .. } if t == turn => break,
                TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
                _ => {}
            }
        }
        any |= !text.is_empty();
        eprintln!(
            "[qwen4-tp2] prompt={prompt:?} → text={text:?} · 总 {:.2}s / 推理 {:.2}s",
            t0.elapsed().as_secs_f32(),
            t_gen.elapsed().as_secs_f32()
        );
    }
    assert!(any, "prefill 没有产出 token");
    // **AR 健康检查**（L4）：推理期若 AR 超时/校验失败，核会置 err 并放弃，
    // 此前无人读 ⇒ 半份 reduce 被当成正确结果。这里让它响亮。
    {
        let peer = running.device.peer.as_ref().expect("TP 对端");
        crate::parallel::tp::check_staging_health(&running.device.dev, peer)
            .await
            .expect("TP AR 健康检查");
    }
    running.shutdown_tp().await.expect("shutdown");
}

// ============================================================================
// **Qwen4 视觉端到端门**（2026-12-07）：合成纯色图 → 塔 → embed 散射 →
// m-RoPE → LM。判据 = 颜色词命中率（视觉通路存在性 + 方向性），并跑一条
// 纯文本对照确认"答案来自图，不是先验"。
//
// 像素布局 = `[rows, C·T·P·P]`（C 外层；T=2 两帧同色），归一化口径 =
// `preprocessor_config.json`（mean/std = 0.5）⇒ 纯红 = (1,-1,-1)。
//
// ```text
// OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 [OWL_QWEN4_TP_DEV_B=42:00.0] \
//   OWL_QWEN4_PAGED=64 OWL_QWEN4_PAGED_QUANT=fp8 \
//   cargo test -p owl-engine --lib gpu_qwen4_vision_e2e -- --nocapture
// ```
// ============================================================================

/// 合成纯色图（`grid = (t,h,w)`；每 patch 内 C 外层展平，T 帧同色）。
fn solid_image(rgb: [f32; 3], grid: (usize, usize, usize)) -> owl_models::vlm::VlmImage {
    let (t, h, w) = grid;
    let rows = t * h * w;
    let per = 2 * 16 * 16; // temporal × patch²
    let mut px = Vec::with_capacity(rows * 3 * per);
    for _ in 0..rows {
        for c in rgb {
            for _ in 0..per {
                px.push(c);
            }
        }
    }
    owl_models::vlm::VlmImage {
        pixel_values: px.into(),
        grid,
    }
}

/// 合成**左右/上下分半**图（验证空间布局：patch 序 = t → merge-block 行 →
/// merge-block 列 → 块内行 → 块内列，与 `VisionTables::build` 同序）。
///
/// `split` = 分界轴（0 = 左右，1 = 上下）；前半个轴用 `a` 色，后半个用 `b` 色。
fn split_image(
    a: [f32; 3],
    b: [f32; 3],
    grid: (usize, usize, usize),
    split: usize,
) -> owl_models::vlm::VlmImage {
    let (t, h, w) = grid;
    let merge = 2usize;
    let (bh, bw) = (h / merge, w / merge);
    let per = 2 * 16 * 16;
    let mut px = Vec::with_capacity(t * h * w * 3 * per);
    for _frame in 0..t {
        for br in 0..bh {
            for bc in 0..bw {
                for ir in 0..merge {
                    for ic in 0..merge {
                        let row = br * merge + ir;
                        let col = bc * merge + ic;
                        let first = if split == 0 { col < w / 2 } else { row < h / 2 };
                        let rgb = if first { a } else { b };
                        for c in rgb {
                            for _ in 0..per {
                                px.push(c);
                            }
                        }
                    }
                }
            }
        }
    }
    owl_models::vlm::VlmImage {
        pixel_values: px.into(),
        grid,
    }
}

#[test]
fn gpu_qwen4_vision_e2e() {
    let Some(oa) = dev("OWL_QWEN4_TP_DEV_A") else {
        owl_shared::testkit::report::skip("需 OWL_QWEN4_TP_DEV_A（空闲卡的 BDF；TP2 另设 _B）");
        return;
    };
    let ob = dev("OWL_QWEN4_TP_DEV_B");
    assert_ne!(Some(oa), ob, "TP2 需要两张不同的卡");
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        owl_shared::testkit::report::skip("OWL_QWEN4_FP8 未设");
        return;
    };
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt")
                .block_on(body_vision(std::path::PathBuf::from(dir), oa, ob))
        })
        .expect("起测试线程")
        .join()
        .expect("Qwen4 视觉端到端门失败");
}

async fn body_vision(dir: std::path::PathBuf, oa: usize, ob: Option<usize>) {
    use crate::turn::TurnOpts;
    use owl_models::layers::qwen4::moe::paged::PagedQuant;

    let t0 = std::time::Instant::now();
    // 性能框架落账（塔耗时 `vlm.tower`；未 init 时 with_metrics_store 静默跳过）
    let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
    let world = if ob.is_some() { 2 } else { 1 };
    let ple = std::env::var("OWL_QWEN4_PLE").ok().as_deref() != Some("0");
    let paged: Option<usize> = std::env::var("OWL_QWEN4_PAGED")
        .ok()
        .and_then(|s| s.parse().ok());
    let ple_table = match std::env::var("OWL_QWEN4_PLE_TABLE").ok().as_deref() {
        Some("pinned") => owl_shared::config::PleTableTier::Pinned,
        _ => owl_shared::config::PleTableTier::Mmap,
    };
    // 量化族由检查点 config 定（与 body() 同一条规则）。
    let quant = owl_models::formats::qwen4::Qwen4Cfg::from_path(&dir.join("config.json"))
        .map(|c| match c.quant.as_ref().map(|q| q.method.as_str()) {
            Some("pack-quantized") => {
                match std::env::var("OWL_QWEN4_PAGED_QUANT").ok().as_deref() {
                    Some("w4a8") => PagedQuant::AwqG32A8,
                    _ => PagedQuant::AwqG32,
                }
            }
            _ => PagedQuant::Fp8,
        })
        .expect("Qwen4 config.json");
    if paged.is_none() && quant != PagedQuant::Fp8 {
        panic!("AWQ 档只走 paged：[store.moe] enabled + OWL_QWEN4_PAGED");
    }
    if world == 1 && paged.is_none() {
        eprintln!(
            "[qwen4-vis] 警告：TP1 全驻留 FP8（18.95 GiB）+ 池在 24G 卡上会撞 vram_budget\
             （HEAD 既有）；建议 OWL_QWEN4_PAGED=64"
        );
    }

    let vision_cfg = |ord: usize| {
        let mut c = cfg(ord);
        c.knobs.vision = true;
        c
    };
    let mut e0 = EngineBuilder::new(vision_cfg(oa)).expect("engine rank0");
    let ledger0 = e0.ledger_cell();
    let mut e1 = ob
        .map(|b| EngineBuilder::new_with_ledger(vision_cfg(b), ledger0, 1).expect("engine rank1"));

    let load0 = {
        let mut l = e0.loader().slice(0, world).ple_table(ple_table);
        match paged {
            Some(k) => {
                l.load_qwen4_paged(
                    &dir,
                    ple,
                    k,
                    None, // residency
                    quant,
                    owl_shared::config::MoeEvict::Lru,
                    "",
                    "",
                )
                .await
            }
            None => l.load_qwen4_with_ple(&dir, ple).await,
        }
        .expect("rank0 装载")
    };
    eprintln!("[qwen4-vis] rank0 装载 {:.2}s", t0.elapsed().as_secs_f32());
    let load1 = match e1.as_mut() {
        None => None,
        Some(e1) => {
            let mut l = e1.loader().slice(1, 2).ple_table(ple_table);
            let out = match paged {
                Some(k) => {
                    l.load_qwen4_paged(
                        &dir,
                        ple,
                        k,
                        None, // residency
                        quant,
                        owl_shared::config::MoeEvict::Lru,
                        "",
                        "",
                    )
                    .await
                }
                None => l.load_qwen4_with_ple(&dir, ple).await,
            }
            .expect("rank1 装载");
            eprintln!("[qwen4-vis] rank1 装载 {:.2}s", t0.elapsed().as_secs_f32());
            Some(out)
        }
    };

    let mut running: Engine<_> = match (e1, load1) {
        (Some(e1), Some(l1)) => TpEngine::assemble(vec![e0, e1], vec![load0, l1])
            .await
            .expect("TP2 装配")
            .run()
            .await
            .expect("run"),
        (None, None) => e0.run(load0).await.expect("run"),
        _ => unreachable!("rank1 不对称"),
    };
    {
        let vlm = running
            .device
            .dev
            .boot
            .vlm
            .as_ref()
            .expect("[vision] enabled 必须装出视觉塔");
        assert!(vlm.tower().is_loaded(), "塔权重必须装齐");
        eprintln!(
            "[qwen4-vis] 装配完成 world={world} paged={paged:?} ple={ple} · image_token={} · merge={} · {:.1}s",
            vlm.cfg().image_token,
            vlm.cfg().vision.merge,
            t0.elapsed().as_secs_f32()
        );
    }

    // 图像网格：缺省 4×4 patch = 64×64 px（merged 4 行）；`OWL_QWEN4_VIS_GRID=44x80`
    // 可换真实截图量级（1280×704，merged 880 行）做 TTFT 分相。
    let (gh, gw) = match std::env::var("OWL_QWEN4_VIS_GRID").ok().as_deref() {
        Some(spec) => {
            let (h, w) = spec.split_once('x').expect("OWL_QWEN4_VIS_GRID=hxw");
            (
                h.parse::<usize>().expect("grid h"),
                w.parse::<usize>().expect("grid w"),
            )
        }
        None => (4, 4),
    };
    assert!(gh % 2 == 0 && gw % 2 == 0, "grid 必须是 merge=2 的整倍");
    let l_img = (gh / 2) * (gw / 2);
    let question = "What is the dominant color of this image? Answer with exactly one word.";
    let prompt = running.boot.tok.chat_wrap(&format!(
        "<|vision_start|>{}<|vision_end|>{question}",
        "<|image_pad|>".repeat(l_img)
    ));
    // 自检：image_pad 必须映射到引擎的 image_token（词表/协议漂移会在此红）。
    let pad = running
        .boot
        .tok
        .try_encode("<|image_pad|>")
        .expect("encode <|image_pad|>");
    let want_tok = running
        .device
        .dev
        .boot
        .vlm
        .as_ref()
        .unwrap()
        .cfg()
        .image_token;
    assert_eq!(pad, vec![want_tok], "<|image_pad|> 必须 = image_token");
    let vs = running.boot.tok.try_encode("<|vision_start|>").expect("vs");
    assert_eq!(vs.len(), 1, "<|vision_start|> 须恰 1 token");

    // 8 个纯色 = 8 个自动可判的"图里有啥"事实（同义/中文都算命中）。
    let cases: [(&str, [f32; 3], &[&str]); 8] = [
        ("red", [1.0, -1.0, -1.0], &["red", "红"]),
        ("green", [-1.0, 1.0, -1.0], &["green", "绿"]),
        ("blue", [-1.0, -1.0, 1.0], &["blue", "蓝"]),
        ("yellow", [1.0, 1.0, -1.0], &["yellow", "黄"]),
        // 同义/十六进制也算命中：INT8 KV 档实测会答 "#aqua"/"#FFFFFF"
        // （语义对、词形不同）—— 判据量的是"看对了没有"，不是词表。
        (
            "magenta",
            [1.0, -1.0, 1.0],
            &[
                "magenta", "purple", "pink", "fuchsia", "紫", "品红", "ff00ff",
            ],
        ),
        (
            "cyan",
            [-1.0, 1.0, 1.0],
            &["cyan", "teal", "turquoise", "aqua", "青", "00ffff"],
        ),
        ("white", [1.0, 1.0, 1.0], &["white", "白", "ffffff"]),
        ("black", [-1.0, -1.0, -1.0], &["black", "黑", "000000"]),
    ];
    let mut hits = 0usize;
    let mut logs: Vec<(String, String, bool)> = Vec::new();
    for (i, (name, rgb, keys)) in cases.iter().enumerate() {
        let img = solid_image(*rgb, (1, gh, gw));
        let (_, t) = running
            .submit_session_opts(
                Some(0x7E00 + i as u64),
                prompt.clone(),
                24,
                TurnOpts {
                    images: vec![img.into()],
                    ..Default::default()
                },
            )
            .expect("submit(带图)");
        let mut text = String::new();
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Token { turn, delta } if turn == t => text.push_str(&delta),
                TurnEvent::Completed { turn, .. } if turn == t => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {t} 队列丢失"),
                _ => {}
            }
        }
        let low = text.to_lowercase();
        let hit = keys.iter().any(|k| low.contains(&k.to_lowercase()));
        hits += hit as usize;
        eprintln!(
            "[qwen4-vis] img={name} → {:?} · {}",
            text.trim(),
            if hit { "HIT" } else { "MISS" }
        );
        logs.push(((*name).to_string(), text, hit));
    }
    // **双图**（跨度/多 run/m-RoPE 分段）：红 + 蓝，按序各一词。
    {
        let p2 = running.boot.tok.chat_wrap(&format!(
            "<|vision_start|>{}<|vision_end|><|vision_start|>{}<|vision_end|>\
             List the colors of the two images in order, one word each.",
            "<|image_pad|>".repeat(l_img),
            "<|image_pad|>".repeat(l_img)
        ));
        let (_, t) = running
            .submit_session_opts(
                Some(0x7E10),
                p2,
                24,
                TurnOpts {
                    images: vec![
                        solid_image([1.0, -1.0, -1.0], (1, gh, gw)).into(),
                        solid_image([-1.0, -1.0, 1.0], (1, gh, gw)).into(),
                    ],
                    ..Default::default()
                },
            )
            .expect("submit(双图)");
        let mut text = String::new();
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Token { turn, delta } if turn == t => text.push_str(&delta),
                TurnEvent::Completed { turn, .. } if turn == t => break,
                TurnEvent::Failed { turn, err } => panic!("双图 t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("双图 turn {t} 队列丢失"),
                _ => {}
            }
        }
        let low = text.to_lowercase();
        let ok = low.contains("red") && low.contains("blue");
        eprintln!(
            "[qwen4-vis] 双图(红+蓝) → {:?} · {}",
            text.trim(),
            if ok { "HIT" } else { "MISS" }
        );
        assert!(ok, "双图必须按序命名 red/blue，实得 {text:?}");
    }

    // **空间布局**（8×8 patch = 128×128 px；两张分半图 × 4 问）：
    // 纯色只能证明"看到了颜色"，证明不了 patch 空间映射；这里问半图的颜色。
    {
        let red = [1.0, -1.0, -1.0];
        let blue = [-1.0, -1.0, 1.0];
        let (gh2, gw2) = (8usize, 8usize);
        let l2 = (gh2 / 2) * (gw2 / 2);
        let ask = |q: &str| {
            running.boot.tok.chat_wrap(&format!(
                "<|vision_start|>{}<|vision_end|>{q} Answer with exactly one word.",
                "<|image_pad|>".repeat(l2)
            ))
        };
        // (图: 左红右蓝 / 上红下蓝, 问题, 期望)
        let spatial: [(&str, owl_models::vlm::VlmImage, String, &str); 4] = [
            (
                "lr-left",
                split_image(red, blue, (1, gh2, gw2), 0),
                ask("What is the color of the LEFT half of this image?"),
                "red",
            ),
            (
                "lr-right",
                split_image(red, blue, (1, gh2, gw2), 0),
                ask("What is the color of the RIGHT half of this image?"),
                "blue",
            ),
            (
                "tb-top",
                split_image(red, blue, (1, gh2, gw2), 1),
                ask("What is the color of the TOP half of this image?"),
                "red",
            ),
            (
                "tb-bottom",
                split_image(red, blue, (1, gh2, gw2), 1),
                ask("What is the color of the BOTTOM half of this image?"),
                "blue",
            ),
        ];
        let mut s_hits = 0usize;
        for (i, (name, img, prompt, want)) in spatial.into_iter().enumerate() {
            let (_, t) = running
                .submit_session_opts(
                    Some(0x7F00 + i as u64),
                    prompt,
                    24,
                    TurnOpts {
                        images: vec![img.into()],
                        ..Default::default()
                    },
                )
                .expect("submit(空间)");
            let mut text = String::new();
            loop {
                match running.pump().await.expect("pump") {
                    TurnEvent::Token { turn, delta } if turn == t => text.push_str(&delta),
                    TurnEvent::Completed { turn, .. } if turn == t => break,
                    TurnEvent::Failed { turn, err } => panic!("空间 t{turn} 失败: {err}"),
                    TurnEvent::Idle => panic!("空间 turn {t} 队列丢失"),
                    _ => {}
                }
            }
            let low = text.to_lowercase();
            let hit = low.contains(want);
            s_hits += hit as usize;
            eprintln!(
                "[qwen4-vis] 空间 {name} (want {want}) → {:?} · {}",
                text.trim(),
                if hit { "HIT" } else { "MISS" }
            );
        }
        eprintln!("[qwen4-vis] 空间命中 {s_hits}/4");
        assert!(
            s_hits >= 3,
            "空间布局命中 {s_hits}/4（patch 序/pos-embed/axial rope 错位会在此红）"
        );
    }

    // 对照：同一问题、无图（预期不命名颜色；只打印，不设判据）。
    {
        let (_, t) = running
            .submit_session_opts(
                Some(0x7EF0),
                running.boot.tok.chat_wrap(&format!(
                    "What is the dominant color of this image? Answer with exactly one word."
                )),
                16,
                TurnOpts::default(),
            )
            .expect("submit(无图)");
        let mut text = String::new();
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Token { turn, delta } if turn == t => text.push_str(&delta),
                TurnEvent::Completed { turn, .. } if turn == t => break,
                TurnEvent::Failed { turn, err } => panic!("无图 t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("无图 turn {t} 队列丢失"),
                _ => {}
            }
        }
        eprintln!("[qwen4-vis] 对照(无图) → {:?}", text.trim());
    }
    // 塔耗时（性能框架：每个**新图**一次；缓存命中不计）
    if let Some(rep) = owl_shared::metrics::query_metrics(
        &owl_shared::metrics::MetricsFilter::new()
            .tag("vlm.tower")
            .min_count(1),
    )
    .into_iter()
    .next()
    {
        eprintln!(
            "[qwen4-vis] 塔耗时 n={} avg={:.1}ms p50={:.1}ms max={:.1}ms",
            rep.count,
            rep.avg.as_secs_f64() * 1e3,
            rep.p50.as_secs_f64() * 1e3,
            rep.max.as_secs_f64() * 1e3
        );
    }
    eprintln!(
        "[qwen4-vis] 颜色命中 {hits}/{} · 总 {:.1}s",
        cases.len(),
        t0.elapsed().as_secs_f32()
    );
    for (n, t, h) in &logs {
        assert!(t.trim().len() >= 2, "{n}: 输出为空/过短");
        let _ = h;
    }
    // 判据：纯色命名 ≥ 6/8（通路死 = 0~1；通道错乱/塔没装箱 ≈ 2~4）。
    assert!(
        hits >= 6,
        "视觉端到端命中 {hits}/{}（阈值 6；实际逐条见上）",
        cases.len()
    );
    if world == 2 {
        let peer = running.device.peer.as_ref().expect("TP 对端");
        crate::parallel::tp::check_staging_health(&running.device.dev, peer)
            .await
            .expect("TP AR 健康检查");
        running.shutdown_tp().await.expect("shutdown");
    } else {
        // 单卡无 peer 束：`shutdown_tp` 会响亮拒（单卡请走 Drop）。
        drop(running);
    }
}

// 让泛型 `Engine<_>` 具体化（read_output_f32 在 DeviceClient 上）。
#[allow(dead_code)]
fn _assert_device<D: DeviceClient>() {}
