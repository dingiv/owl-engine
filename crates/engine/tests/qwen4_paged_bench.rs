//! **Qwen4 性能台**（paged 缺省；`OWL_QWEN4_BENCH_FULL=1` = 全驻留对照）。
//!
//! 一次运行给三组数：
//! ```text
//! load     两 rank paged 装载（host store + K 槽 + seed）
//! first    提交 → 首个 token（prefill + 首步）
//! total    提交 → 完成（prefill + decode）
//! tok/s    生成 token / (total - first)（decode 段近似）
//! ```
//!
//! ```text
//! OWL_QWEN4_PAGED=64 OWL_QWEN4_TP_GEN=32 \
//! OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 OWL_QWEN4_TP_DEV_B=42:00.0 \
//!   cargo test -p owl-engine --test qwen4_paged_bench -- --nocapture --test-threads=1
//!
//! 旋钮：`OWL_QWEN4_BENCH_FULL=1` 全驻留 / `OWL_QWEN4_GRAPH=1` 图捕获 /
//! `OWL_QWEN4_PERF=host|off` 性能框架 / `OWL_QWEN4_PROMPTS="a||b"` 多 prompt。
//! ```

use owl_engine::{EngineBuilder, EngineConfig, EngineKnobs};

/// 性能框架开关：`host` 缺省；`off` = 仪表税对照臂。
fn init_perf() {
    let _ = owl_shared::metrics::init_metrics(owl_shared::metrics::MetricsStore::new());
    let level = match std::env::var("OWL_QWEN4_PERF").ok().as_deref() {
        Some("off") => owl_shared::metrics::level::OFF,
        Some("counters") => owl_shared::metrics::level::COUNTERS,
        Some("gpu") => owl_shared::metrics::level::GPU,
        _ => owl_shared::metrics::level::HOST,
    };
    owl_shared::metrics::set_level(level);
    eprintln!("[perf] level={}", owl_shared::metrics::level_name());
}

/// 打一份本轮的 self 热点（只打前缀；`off` 下为空）。
fn perf_report(label: &str, prefix: &str, limit: usize) {
    let Some(reports) = owl_shared::metrics::with_metrics_store(|s| {
        let filter = owl_shared::metrics::MetricsFilter {
            tag_prefix: Some(prefix.to_string()),
            sort: owl_shared::metrics::MetricsSort::SelfDesc,
            min_count: Some(1),
            limit: Some(limit),
            ..Default::default()
        };
        s.collect_since_epoch(filter)
    }) else {
        return;
    };
    if reports.is_empty() {
        eprintln!("[perf] {label}: (无样本)");
        return;
    }
    eprintln!("[perf] {label} top{limit} by self:");
    for r in reports {
        eprintln!(
            "  {:<52} n={:<6} self={:>9.2}ms total={:>9.2}ms avg={:>8.2}ms p50={:>8.2}ms",
            r.tag,
            r.count,
            r.self_total.as_secs_f64() * 1e3,
            r.total.as_secs_f64() * 1e3,
            r.avg.as_secs_f64() * 1e3,
            r.p50.as_secs_f64() * 1e3,
        );
    }
}

fn dev(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .filter(|s| !s.is_empty())
        .map(|bdf| owl_cuda::resolve_ordinal_by_bdf(&bdf).expect("BDF"))
}

fn cfg(ordinal: usize) -> EngineConfig {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        raw_completion: true,
        // `OWL_QWEN4_GRAPH=1` = 捕获回放臂（Qwen4 图捕获面验证）；
        // 缺省 eager，保持与既有数字同口径。
        no_graph: std::env::var("OWL_QWEN4_GRAPH").ok().as_deref() != Some("1"),
        ..Default::default()
    };
    knobs.pool_tokens = Some(4096);
    knobs.gdn_slots = 1;
    knobs.ram_pool_size = 32;
    knobs.snap_device_slots = 0;
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 4096,
        // Paged 档生产建议大 chunk（搬页摊薄）；短 prompt 不影响结果。
        prefill_chunk: 2048,
        knobs,
    }
}

#[test]
fn paged_bench() {
    let (Some(oa), Some(ob)) = (
        dev("OWL_QWEN4_TP_DEV_A").or_else(|| dev("OWL_GGUF_TP_DEV_A")),
        dev("OWL_QWEN4_TP_DEV_B").or_else(|| dev("OWL_GGUF_TP_DEV_B")),
    ) else {
        eprintln!("skip: 需 OWL_QWEN4_TP_DEV_A / OWL_QWEN4_TP_DEV_B");
        return;
    };
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        eprintln!("skip: OWL_QWEN4_FP8 未设");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let full = std::env::var_os("OWL_QWEN4_BENCH_FULL").is_some();
    let slots: usize = std::env::var("OWL_QWEN4_PAGED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let gen: usize = std::env::var("OWL_QWEN4_TP_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let prompts: Vec<String> = std::env::var("OWL_QWEN4_PROMPTS")
        .map(|s| s.split("||").map(|x| x.to_string()).collect())
        .unwrap_or_else(|_| {
            vec![std::env::var("OWL_QWEN4_PROMPT")
                .unwrap_or_else(|_| "The capital of France is".to_string())]
        });

    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt")
                .block_on(async {
                    let _ = owl_shared::log::init_logger(owl_shared::log::LogConfig {
                        level: owl_shared::log::LVL_INFO,
                        ..Default::default()
                    });
                    init_perf();
                    let t_load = std::time::Instant::now();
                    let mut e0 = EngineBuilder::new(cfg(oa)).expect("rank0 builder");
                    let ledger0 = e0.ledger_cell();
                    let mut e1 = EngineBuilder::new_with_ledger(cfg(ob), ledger0, 1)
                        .expect("rank1 builder");
                    let (l0, l1) = std::thread::scope(|scope| {
                        let h0 = scope.spawn(|| {
                            let rt = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                                .expect("rank0 rt");
                            rt.block_on(async {
                                if full {
                                    e0.loader()
                                        .slice(0, 2)
                                        .load_qwen4_with_ple(&dir, false)
                                        .await
                                } else {
                                    e0.loader()
                                        .slice(0, 2)
                                        .load_qwen4_paged(
                                            &dir,
                                            false,
                                            slots,
                                            None,
                                            owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                                            owl_shared::config::MoeEvict::Lru,
                                            "",
                                            "",
                                        )
                                        .await
                                }
                            })
                        });
                        let h1 = scope.spawn(|| {
                            let rt = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                                .expect("rank1 rt");
                            rt.block_on(async {
                                if full {
                                    e1.loader()
                                        .slice(1, 2)
                                        .load_qwen4_with_ple(&dir, false)
                                        .await
                                } else {
                                    e1.loader()
                                        .slice(1, 2)
                                        .load_qwen4_paged(
                                            &dir,
                                            false,
                                            slots,
                                            None,
                                            owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                                            owl_shared::config::MoeEvict::Lru,
                                            "",
                                            "",
                                        )
                                        .await
                                }
                            })
                        });
                        (
                            h0.join().expect("rank0 thread"),
                            h1.join().expect("rank1 thread"),
                        )
                    });
                    let l0 = l0.expect("rank0 load");
                    let l1 = l1.expect("rank1 load");
                    let load_s = t_load.elapsed().as_secs_f32();

                    let ar = std::env::var("OWL_QWEN4_TP_AR").unwrap_or_else(|_| "v1".into());
                    let tp_opts = owl_engine::TpOpts {
                        ar_f8: false,
                        ar_fused: ar == "fused",
                        ar2: ar == "ar2",
                        ar2_push: false,
                        ..Default::default()
                    };
                    eprintln!("[paged-bench] tp_ar={ar}");
                    let tp = owl_engine::TpEngine::assemble_with(
                        vec![e0, e1],
                        vec![l0, l1],
                        tp_opts,
                    )
                    .await
                    .expect("TP2 assemble");
                    let mut running: owl_engine::Engine<_> = tp.run().await.expect("run");
                    for (pi, prompt) in prompts.iter().enumerate() {
                        let sid = (pi + 1) as u64;
                        let _ = owl_shared::metrics::with_metrics_store(|s| s.mark_epoch());
                        let t_submit = std::time::Instant::now();
                        let (_, turn) = running
                            .submit_session_ex(Some(sid), prompt, gen, true)
                            .expect("submit");
                        let mut first_s = None;
                        let mut text = String::new();
                        let mut n_tok = 0usize;
                        loop {
                            match running.pump().await.expect("pump") {
                                owl_engine::TurnEvent::Token { turn: t, delta } if t == turn => {
                                    if first_s.is_none() {
                                        first_s = Some(t_submit.elapsed().as_secs_f32());
                                    }
                                    n_tok += 1;
                                    text.push_str(&delta);
                                }
                                owl_engine::TurnEvent::Completed { turn: t, .. } if t == turn => {
                                    break
                                }
                                owl_engine::TurnEvent::Failed { turn: t, err } => {
                                    panic!("t{t} 失败: {err}")
                                }
                                owl_engine::TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
                                _ => {}
                            }
                        }
                        let total_s = t_submit.elapsed().as_secs_f32();
                        let first_s = first_s.unwrap_or(total_s);
                        let decode_s = (total_s - first_s).max(1e-6);
                        // 首个 token 是 prefill 产物；decode 间隔数 = n_tok-1。
                        let decode_steps = n_tok.saturating_sub(1).max(1) as f32;
                        eprintln!(
                            "[paged-bench] mode={} K={slots} prompt#{pi} gen={gen} load={load_s:.2}s first={first_s:.2}s total={total_s:.2}s tok={n_tok} decode_tok/s={:.2} step_ms={:.2} text={text:?}",
                            if full { "full" } else { "paged" },
                            decode_steps / decode_s,
                            decode_s * 1e3 / decode_steps,
                        );
                        perf_report("decode.nodes", "interp.host.node.decode", 30);
                        perf_report("decode.segments", "interp.host.seg", 12);
                        perf_report("engine", "engine.phase", 8);
                        perf_report("decode", "decode.", 12);
                    }
                    running.shutdown_tp().await.expect("shutdown");
                });
        })
        .expect("测试线程")
        .join()
        .expect("paged bench 失败");
}
