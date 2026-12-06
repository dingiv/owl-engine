//! Qwen4 TP2 **装载并行度**门（仅装载，不跑 prefill）。
//!
//! 与引擎 `service::boot` 同形：先建两个 `EngineBuilder`（rank1 先接
//! rank0 账本），再双线程各跑一个 current-thread runtime 并行 `load`。
//! `OWL_QWEN4_TP_PARALLEL=0` 可切回顺序装载做对照。
//!
//! ```text
//! OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=41:00.0 OWL_QWEN4_TP_DEV_B=42:00.0 \
//!   cargo test -p owl-engine --test qwen4_tp_load_parallel -- --nocapture
//! ```

use owl_engine::{EngineBuilder, EngineConfig, EngineKnobs};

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
        no_graph: true,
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

#[test]
fn qwen4_tp2_load_parallel() {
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
    let parallel = std::env::var("OWL_QWEN4_TP_PARALLEL").ok().as_deref() != Some("0");
    let t0 = std::time::Instant::now();
    let mut e0 = EngineBuilder::new(cfg(oa)).expect("rank0 builder");
    let ledger0 = e0.ledger_cell();
    let mut e1 = EngineBuilder::new_with_ledger(cfg(ob), ledger0, 1).expect("rank1 builder");

    let (l0, l1) = if parallel {
        std::thread::scope(|scope| {
            let h0 = scope.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("rank0 rt");
                let t = std::time::Instant::now();
                let out = rt.block_on(async {
                    e0.loader()
                        .slice(0, 2)
                        .load_qwen4_with_ple(&dir, false)
                        .await
                });
                eprintln!("[qwen4-load] rank0 {:.2}s", t.elapsed().as_secs_f32());
                out
            });
            let h1 = scope.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("rank1 rt");
                let t = std::time::Instant::now();
                let out = rt.block_on(async {
                    e1.loader()
                        .slice(1, 2)
                        .load_qwen4_with_ple(&dir, false)
                        .await
                });
                eprintln!("[qwen4-load] rank1 {:.2}s", t.elapsed().as_secs_f32());
                out
            });
            (
                h0.join().expect("rank0 thread"),
                h1.join().expect("rank1 thread"),
            )
        })
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("loader rt");
        let t = std::time::Instant::now();
        let l0 = rt
            .block_on(async {
                e0.loader()
                    .slice(0, 2)
                    .load_qwen4_with_ple(&dir, false)
                    .await
            })
            .expect("rank0 load");
        eprintln!("[qwen4-load] rank0 {:.2}s", t.elapsed().as_secs_f32());
        let t = std::time::Instant::now();
        let l1 = rt
            .block_on(async {
                e1.loader()
                    .slice(1, 2)
                    .load_qwen4_with_ple(&dir, false)
                    .await
            })
            .expect("rank1 load");
        eprintln!("[qwen4-load] rank1 {:.2}s", t.elapsed().as_secs_f32());
        (Ok(l0), Ok(l1))
    };
    let l0 = l0.expect("rank0 load");
    let l1 = l1.expect("rank1 load");
    eprintln!(
        "[qwen4-load] total {:.2}s parallel={parallel}",
        t0.elapsed().as_secs_f32()
    );
    drop(l0);
    drop(l1);
}
