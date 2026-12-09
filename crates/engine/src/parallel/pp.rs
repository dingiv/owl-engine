//! **Layer Split / 流水线并行装配**（2026-12-13 M2；v1 只 2 段）。
//!
//! 与 TP 的差别（形状层面）：
//! - **不建 staging / 不握手**（无 all-reduce；段间只有 4 条 HC 流走 pinned host）；
//! - 两段的模型是**不同层区间**（`ModelLoader::stage`），池各一本（nb 取 min）；
//! - 主位 = **末段**（head/采样/step 输入表都在 `dev`），首段放 `peer`。
//!
//! 顺序有语义：`engines/loadeds` 都是 `[last, first]`。

use owl_iface::contract::{DeviceClient, ModelError};
use owl_iface::handle::DeviceHandle;
use owl_models::layers::qwen4::StageRole;

use crate::engine::{boot_rank, into_running, EngineBuilder, EngineConfig, TpPoolShare};
use crate::exec::join2;
use crate::loader::LoadedModel;
use crate::parallel::link::StageLink;
use crate::running::Engine;

type Result<T> = std::result::Result<T, ModelError>;

/// **两段装配**：`loadeds = [末段, 首段]`（顺序有语义）。
pub(crate) async fn assemble<D: DeviceClient + 'static>(
    engines: Vec<EngineBuilder<D>>,
    loadeds: Vec<LoadedModel>,
    // `[parallel] stage_wait_ms`（引擎配置不带 `[parallel]`，由服务层传）。
    wait_ms: u64,
) -> Result<Engine<DeviceHandle<D>>> {
    if engines.len() != 2 || loadeds.len() != 2 {
        return Err(ModelError::Msg(format!(
            "layer split v1 只接 2 段（engines={} loadeds={}）",
            engines.len(),
            loadeds.len()
        )));
    }
    let t_boot = std::time::Instant::now();
    let boot_last = engines[0].boot_vram();
    let boot_first = engines[1].boot_vram();
    let mut engines = engines.into_iter();
    let (face_last, mut cfg_last, ledger, _b) = engines.next().expect("已守门").into_parts();
    let (face_first, mut cfg_first, _l1, _b1) = engines.next().expect("已守门").into_parts();
    // 首段的草稿面必须关（草稿/verify/fold 全在末段）。
    cfg_first.knobs.draft.depth = 0;

    let mut loadeds = loadeds.into_iter();
    let (rm_last, tokenizer) = loadeds.next().expect("已守门").into_parts();
    let (rm_first, tok_first) = loadeds.next().expect("已守门").into_parts();
    drop(tok_first);

    // **段间载荷几何**（在模型被移进 boot 前取）：
    // hc = Qwen4 的流条数；hidden = 段间行宽；cap_rows = max(chunk, depth+1)。
    let (hc, hidden) = rm_last
        .model
        .as_any()
        .downcast_ref::<owl_models::layers::qwen4::Qwen4Model>()
        .map(|m| (m.hc(), m.hidden()))
        .ok_or_else(|| ModelError::Msg("layer split: 主模型不是 Qwen4（v1 边界）".into()))?;
    // **单次 hand-off 的最大行数**：prefill 一侧不是 `prefill_chunk`，而是
    // `prefill_chunk + 尾块合并上限`（`prefill_step_chunk_msg` 会把 ≤ chunk+tail
    // 的余量一次吃掉；chunk=512 时实测 608 行）。按 chunk 定尺会让长 prompt
    // 的最后一块直接撞「载荷超缓冲」——2026-12-14 实测（M3 起手第一刀）。
    let prefill_rows = cfg_last
        .prefill_chunk
        .saturating_add(crate::sched::scheduler::prefill_tail_merge_for(
            cfg_last.prefill_chunk,
        ));
    let cap_rows = prefill_rows
        .max(cfg_last.knobs.draft.depth.saturating_add(1))
        .max(1);
    let link = StageLink::new(hc, hidden, cap_rows, wait_ms);

    // **nb 等化**：两段各 plan_nb → 交换取 min → alloc_nb（块号共享）。
    let (nb_last, nb_first) = TpPoolShare::pair();
    // 池前 live 基线（per-device；与 `EngineBuilder::run` 同口径）。
    let base_last = face_last.vram_snapshot().live;
    let base_first = face_first.vram_snapshot().live;
    let (r_last, r_first) = join2(
        boot_rank(
            face_last,
            &mut cfg_last,
            rm_last,
            Some(&tokenizer),
            None,
            base_last,
            None,
            None,
            t_boot,
            StageRole::Last,
            Some(nb_last),
        ),
        boot_rank(
            face_first,
            &mut cfg_first,
            rm_first,
            None,
            None,
            base_first,
            None,
            None,
            t_boot,
            StageRole::First,
            Some(nb_first),
        ),
    )
    .await;
    let dev_last = r_last?;
    let dev_first = r_first?;

    if dev_last.pool.geom.nb != dev_first.pool.geom.nb {
        return Err(ModelError::Msg(format!(
            "layer split: 两段 nb 不等（{} vs {}）—— nb 交换失败",
            dev_last.pool.geom.nb, dev_first.pool.geom.nb
        )));
    }
    let weights = {
        let w_last = base_last.saturating_sub(boot_last.live_at_new());
        let w_first = base_first.saturating_sub(boot_first.live_at_new());
        w_last.max(w_first)
    };
    // **主位 = 首段**（PLE 查表/step 输入表都在 dev 面；输出读面自适到末段）。
    let mut cfg_run = cfg_first;
    cfg_run.knobs.draft.depth = cfg_last.knobs.draft.depth;
    let mut running = into_running(
        cfg_run,
        tokenizer,
        boot_first,
        dev_first,
        Some(dev_last),
        ledger,
        weights,
        2,
        Some(link),
    )
    .await?;
    running.device.pp_p2p = p2p;
    if let Some(p) = running.device.pp_p2p.as_ref() {
        owl_shared::log_info!(
            "pp",
            "段间 hand-off = **P2P**（2 槽 × {} 流 × {} 行 × {} 列；游标各住自己一侧）",
            p.ready_own.first().map(|v| v.len()).unwrap_or(0),
            p.cap_rows,
            p.hidden
        );
    }
    owl_shared::log_info!(
        "boot",
        "layer split 装配完成（层切 {}/{}，段间 {} 流 × {} 列，装配 {:.2}s）",
        running.device.peer.as_ref().map(|p| p.boot.model.num_layers()).unwrap_or(0),
        running.device.dev.boot.model.num_layers(),
        hc,
        hidden,
        t_boot.elapsed().as_secs_f32()
    );
    Ok(running)
}
