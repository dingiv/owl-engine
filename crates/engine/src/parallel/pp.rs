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

use crate::engine::{boot_rank, into_running, EngineBuilder, TpPoolShare};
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
    // **首段保留 depth，但只持 spec 骨架**（2026-12-16 M5）：
    // 旧行为是 `cfg_first.knobs.draft.depth = 0` —— 它把"首段的草稿面关掉"这件事
    // 做过头了：调度/轮的决策面读的正是 `device.dev.spec_rt`（首段），
    // depth 归零 ⇒ `spec == 0` ⇒ **静默发普通 Decode**（实测 64 token 正常返回、
    // `spec.round` 一次不出现）。现在首段的 spec 面由 `SpecBootInput::staged_first`
    // 落成「有 depth、无草稿器」：verify 图照建（ids → 4 条 h），草稿/head/接受仍在末段。
    // 实际归属判定在 `spec_runtime`（`SpecMode::Mtp if inp.staged_first ⇒ drafter=None`）。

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
    let prefill_rows =
        cfg_last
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
    let mut dev_last = r_last?;
    let mut dev_first = r_first?;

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
    // ── **段间 P2P 资产**（2026-12-16；走 `DeviceClient` 的 peer 口，不碰具体实现）──
    //
    // 失败 = **告警 + 回退**（host bounce 两级档仍在），不静默：
    // 计数 `pp.p2p.unavailable` 留在 metrics 里，一眼能看出这一档跑的是哪条腿。
    let p2p = match pp_p2p_setup(&mut dev_first, &mut dev_last, hc, hidden, cap_rows).await {
        Ok(v) => Some(v),
        Err(e) => {
            owl_shared::log_warn!("pp", "段间 P2P 握手失败（回退 host bounce 两级档）: {e}");
            owl_shared::counter_inc!("pp.p2p.unavailable");
            None
        }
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
        None,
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
        running
            .device
            .peer
            .as_ref()
            .map(|p| p.boot.model.num_layers())
            .unwrap_or(0),
        running.device.dev.boot.model.num_layers(),
        hc,
        hidden,
        t_boot.elapsed().as_secs_f32()
    );
    // **M5-b 门（2026-12-16）**：草稿器只建在**末段**（首段 `draft.depth` 上面被清零），
    // 而调度/轮的决策面此刻仍读 `device.dev.spec_rt`（首段）⇒ 若配置要了 depth>0，
    // 现在的执行面会**静默跑普通 decode**（实测：`spec.round` 一次都不出现、
    // 请求照常返回）。这与「配置说了、执行面按 Off 跑」是同一种静默失配，
    // 在轮内两段接线（首段 verify → h → 末段 verify+接受）落地前必须响亮拒。
    if let Some(p) = running.device.peer.as_ref() {
        if p.spec_rt.drafter.is_some() && running.device.dev.spec_rt.depth() == 0 {
            return Err(ModelError::Msg(
                "[pp] 投机分卡（M5-b）未接线：末段已建草稿器，但决策/轮内两段执行面仍是首段\
                 （`device.dev.spec_rt`）。请把 [spec].depth 设为 0，或等 M5-b\
                 （首段 verify(m 行) → 段间 h → 末段 verify+接受/采样 → 接受数回传首段）"
                    .into(),
            ));
        }
    }
    Ok(running)
}

/// **段间 P2P 握手**（boot 期一次；2026-12-16）。
///
/// 方向固定为「**消费端拉**」：首段写**自己的**槽，末段经**只读别名**读 ——
/// 跨卡写在本机驱动上被拒（`CUDA_ERROR_INVALID_VALUE`），且游标也必须各住
/// 自己一侧（末段写首段的游标 = `ILLEGAL_ADDRESS`，两件都在台子上踩过）。
///
/// 形状：`2` 槽 × `hc` 条流（每条 `[cap_rows, hidden]` f16）+ 两个游标块
/// （ready 归首段、release 归末段）+ 两个 err 块。总量 = `2·hc·cap_rows·hidden·2B`
/// （chunk 512 时 ≈ 16 MiB，chunk 2048 时 ≈ 64 MiB）。
async fn pp_p2p_setup<D: DeviceClient + 'static>(
    first: &mut crate::engine::RankDev<D>,
    last: &mut crate::engine::RankDev<D>,
    hc: usize,
    hidden: usize,
    cap_rows: usize,
) -> Result<crate::running::PpP2p> {
    use owl_iface::contract::{Bytes, Dtype};
    let slot_bytes = cap_rows
        .checked_mul(hidden)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| ModelError::Msg("pp p2p: 槽字节溢出".into()))?;
    // uuid = **分配侧**（导入时告诉对端"这是谁的块"）
    // uuid 只用于导入侧声明"这是谁的块"（走 `DeviceClient::desc`）
    // 导入侧的对端 uuid 只作**映射标签/日志**（server 侧不校验，见
    // `server/peer.rs` 的用法）—— 这里给稳定的自描述标签，不伪造卡身份。
    let (uuid_first, uuid_last) = ("pp.stage.first".to_string(), "pp.stage.last".to_string());
    let mut ready_own: Vec<Vec<Bytes>> = Vec::with_capacity(2);
    let mut ready_alias: Vec<Vec<Bytes>> = Vec::with_capacity(2);
    for _slot in 0..4 {
        let mut own = Vec::with_capacity(hc);
        let mut alias = Vec::with_capacity(hc);
        for _s in 0..hc {
            let (b, cred) = first
                .graphs
                .session
                .face_mut()
                .peer_alloc(slot_bytes, "pp.ho.ready")
                .await?;
            let a = last
                .graphs
                .session
                .face_mut()
                .peer_import(cred, slot_bytes, &uuid_first, "pp.ho.ready@last")
                .await?;
            own.push(b);
            alias.push(a);
        }
        ready_own.push(own);
        ready_alias.push(alias);
    }
    // 游标块（各 4 KiB；只用前 2 个 u32）
    let (ready_flags_own, cred) = first
        .graphs
        .session
        .face_mut()
        .peer_alloc(4096, "pp.ho.ready.flags")
        .await?;
    let ready_flags_own = ready_flags_own.view(Dtype::U32, 1);
    let ready_flags_alias = last
        .graphs
        .session
        .face_mut()
        .peer_import(cred, 4096, &uuid_first, "pp.ho.ready.flags@last")
        .await?
        .view(Dtype::U32, 1);
    let (rel_own, cred) = last
        .graphs
        .session
        .face_mut()
        .peer_alloc(4096, "pp.ho.rel.flags")
        .await?;
    let rel_own = rel_own.view(Dtype::U32, 1);
    let rel_alias = first
        .graphs
        .session
        .face_mut()
        .peer_import(cred, 4096, &uuid_last, "pp.ho.rel.flags@first")
        .await?
        .view(Dtype::U32, 1);
    // err 块（超时写入；等待臂必须有个合法落点）
    let (err_first, _c0) = first
        .graphs
        .session
        .face_mut()
        .peer_alloc(4096, "pp.ho.err.first")
        .await?;
    let err_first = err_first.view(Dtype::U32, 1);
    let (err_last, _c1) = last
        .graphs
        .session
        .face_mut()
        .peer_alloc(4096, "pp.ho.err.last")
        .await?;
    let err_last = err_last.view(Dtype::U32, 1);
    Ok(crate::running::PpP2p {
        ready_own,
        ready_alias,
        ready_flags_own,
        ready_flags_alias,
        rel_own,
        rel_alias,
        err_first,
        err_last,
        cap_rows,
        hidden,
        seq: 0,
    })
}
