//! **Paged Experts × 全驻留：真权重 greedy 逐位门**（2026-12-06）。
//!
//! 同一检查点、同一 prompt、同一采样档（greedy / raw completion）：
//!
//! ```text
//! load full  → prefill+decode → text_full
//! shutdown
//! load paged(K=64) → prefill+decode → text_paged
//! assert text_full == text_paged
//! ```
//!
//! 两个模式**顺序**跑：full 的 19 GiB/rank 显存与 paged 的 30 GiB pinned
//! host store 不同时在场，避免把“内存不够”误判成“paged 语义错”。
//!
//! ```text
//! OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 OWL_QWEN4_TP_DEV_B=42:00.0 \
//!   cargo test -p owl-engine --test qwen4_paged_bitexact -- --nocapture --test-threads=1
//! ```

use owl_engine::{EngineBuilder, EngineConfig, EngineKnobs};

const PROMPT: &str = "The capital of France is";
const MAX_NEW: usize = 8;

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
        // 与性能台同口径：`OWL_QWEN4_GRAPH=1` = 捕获回放臂。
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
        prefill_chunk: 64,
        knobs,
    }
}

async fn run_mode(
    dir: &std::path::Path,
    oa: usize,
    ob: usize,
    paged_slots: Option<usize>,
) -> String {
    let mut e0 = EngineBuilder::new(cfg(oa)).expect("rank0 builder");
    let ledger0 = e0.ledger_cell();
    let mut e1 = EngineBuilder::new_with_ledger(cfg(ob), ledger0, 1).expect("rank1 builder");

    // 顺序装载：full 与 paged 不共存（显存 vs 30GiB pinned host）——
    // 本门要测语义，不把内存压力混进来。
    let t_load = std::time::Instant::now();
    let l0 = match paged_slots {
        Some(k) => e0
            .loader()
            .slice(0, 2)
            .load_qwen4_paged(
                dir,
                false,
                k,
                None,
                owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                owl_shared::config::MoeEvict::Lru,
                "",
                "",
            )
            .await
            .expect("rank0 paged 装载"),
        None => e0
            .loader()
            .slice(0, 2)
            .load_qwen4_with_ple(dir, false)
            .await
            .expect("rank0 full 装载"),
    };
    eprintln!(
        "[paged-bitexact] rank0 load {:.2}s (paged={paged_slots:?})",
        t_load.elapsed().as_secs_f32()
    );
    let t_load = std::time::Instant::now();
    let l1 = match paged_slots {
        Some(k) => e1
            .loader()
            .slice(1, 2)
            .load_qwen4_paged(
                dir,
                false,
                k,
                None,
                owl_models::layers::qwen4::moe::paged::PagedQuant::AwqG32,
                owl_shared::config::MoeEvict::Lru,
                "",
                "",
            )
            .await
            .expect("rank1 paged 装载"),
        None => e1
            .loader()
            .slice(1, 2)
            .load_qwen4_with_ple(dir, false)
            .await
            .expect("rank1 full 装载"),
    };

    eprintln!(
        "[paged-bitexact] rank1 load {:.2}s (paged={paged_slots:?})",
        t_load.elapsed().as_secs_f32()
    );
    let tp = owl_engine::TpEngine::assemble(vec![e0, e1], vec![l0, l1])
        .await
        .expect("TP2 装配");
    let mut running: owl_engine::Engine<_> = tp.run().await.expect("run");
    let (_, turn) = running
        .submit_session_ex(Some(1), PROMPT, MAX_NEW, true)
        .expect("submit");
    let mut text = String::new();
    loop {
        match running.pump().await.expect("pump") {
            owl_engine::TurnEvent::Token { turn: t, delta } if t == turn => text.push_str(&delta),
            owl_engine::TurnEvent::Completed { turn: t, .. } if t == turn => break,
            owl_engine::TurnEvent::Failed { turn: t, err } => panic!("t{t} 失败: {err}"),
            owl_engine::TurnEvent::Idle => panic!("turn {turn} 队列丢失"),
            _ => {}
        }
    }
    running.shutdown_tp().await.expect("shutdown");
    text
}

#[test]
fn paged_matches_full_greedy() {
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
    let slots: usize = std::env::var("OWL_QWEN4_PAGED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);

    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt")
                .block_on(async {
                    let full = run_mode(&dir, oa, ob, None).await;
                    eprintln!("[paged-bitexact] full  = {full:?}");
                    let paged = run_mode(&dir, oa, ob, Some(slots)).await;
                    eprintln!("[paged-bitexact] paged = {paged:?} (K={slots})");
                    assert!(!full.is_empty(), "full 没有 token");
                    assert_eq!(paged, full, "Paged Experts 与全驻留 greedy 不一致");
                });
        })
        .expect("测试线程")
        .join()
        .expect("paged bitexact 失败");
}
