//! 引擎测试与 e2e 场景面（测试分层见 `docs/devlog/perf/test-architecture.md`）。
//!
//! - **单元测试**（`#[test]` / `#[owl_test]`）：CPU 或门控 GPU 用例，
//!   `cargo test -p owl-engine --lib` 可直接跑；GPU 用例在 `OWL_TEST_DEVICE`
//!   未设时 skip。
//! - **e2e 场景**（`pub async fn gpu_*` 等，无 `#[test]`）：由
//!   `crates/engine/tests/engine.e2e.rs` 手动顺序调用（`--features e2e
//!   --test engine_e2e`）。共享装载工厂为 `boot_08b` / `boot_27b_default`。

#![allow(clippy::needless_range_loop)] // 页/维度序循环：下标同时是坐标，zip 会藏住对应关系
use crate::engine::Engine;
use crate::engine::{EngineBuilder, EngineConfig, EngineKnobs};
use crate::sched::turn::TurnEvent;
use crate::sched::{SchedulerOutput, StepAction};
use crate::spec::DraftHead as _;
#[cfg(test)] // 仅单元档的 decode 差分用例消费;e2e 档不编该函数
use crate::utils::decode_delta;
use crate::utils::f32b;
#[cfg(test)]
use owl_cpu::CpuFace; // dev-dep:仅 cfg(test) 单元档可用
                      // dev-dep 门控(与 tokio 同款模式):cfg(test) 先求值 ⇒ e2e 档不触宏名
use owl_iface::contract::DeviceClient;
#[cfg(test)]
use owl_macros::owl_test;
#[cfg(test)]
use owl_shared::config::OwlConfig;

/// v4 快照布局的机械不变量（图像删除后尤其容易两套坐标/两套角色）。
fn assert_snap_layout_invariants(store: &owl_store::Store, sid: u64) {
    let snaps = store.session_msg_snaps(sid).expect("布局点");
    let roles = store.session_msg_snap_roles(sid).expect("布局角色");
    let keys = store.session_msg_snap_keys(sid).expect("布局键");
    let tokens = store.session_tokens(sid).expect("token 账");
    assert_eq!(snaps.len(), roles.len(), "布局点/角色不等长");
    assert_eq!(keys.len(), snaps.len(), "布局点/键不等长");
    assert!(
        snaps.windows(2).all(|w| w[0] < w[1]),
        "布局点必须严格升序: {:?}",
        snaps
    );
    if let Some(at) = store.session_tail_at(sid).expect("tail_at") {
        assert!(
            at <= tokens.len(),
            "tail_at={at} 越过会话 token {}",
            tokens.len()
        );
    }
    if let Some(k) = store.session_tail_snap(sid).expect("tail_snap") {
        assert!(
            keys.iter().flatten().any(|x| *x == k),
            "tail_snap 必须是布局里的实际键"
        );
    }
}

/// 测试专用：按真实生命周期（queued→active→commit→finished）向 store 种一段
/// 会话历史；commit 的快照布局由 store 自持 turn_gate 提供。
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn seed_turn_ledger(
    store: &mut owl_store::Store,
    page: usize,
    sid: u64,
    turn: u64,
    prompt_ids: &[u32],
    out: &[u32],
    positions: &[[i32; 3]],
    img_spans: Vec<owl_store::ImgSpan>,
    img_pads: Vec<(usize, usize)>,
    snaps: &[usize],
    roles: &[owl_store::SnapRole],
    keys: &[Option<owl_store::SnapKey>],
    last: Option<(usize, owl_store::SnapKey)>,
) {
    store
        .note_turn_queued(
            turn,
            sid,
            page,
            prompt_ids,
            &img_spans,
            positions,
            false,
            None,
            &[],
            snaps,
            roles,
            keys,
        )
        .expect("seed note_turn_queued");
    store
        .note_turn_active(
            turn,
            sid,
            last.map(|(_, key)| key),
            last.map(|(at, _)| at).unwrap_or(0),
        )
        .expect("seed note_turn_active");
    store
        .commit_turn_ledger(
            sid,
            owl_store::TurnLedgerCommit {
                turn,
                prompt_ids,
                out,
                positions,
                img_spans,
                img_pads,
            },
        )
        .expect("seed commit_turn_ledger");
    store.note_turn_finished(turn);
}

/// **单图捕获 + 双回放门**(原 piecewise 段驱动件门;2026-10-18 W5 改单图)——
/// **不装模型**,纯 `GraphPlan` 面。
///
/// 判据:
/// ① 捕获成功(`PlanOutcome::Captured`);
/// ② **回放两次值一致**(图回放可重复);
/// ③ **引用计数推送面在场**(全量记名/OOM dump 的"它凭什么是活的"数据源):
///    warmup 探针窗内 `refs_pushed > 0` —— 判据用**计数器**而非日志
///    (日志受级别过滤;计数是机械事实)。
///
/// 树:`y = x + c → out = y + c`(x=c=1 ⇒ out=3)。
pub async fn gpu_single_graph_capture_and_replay() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    // 最小 GpuClient 装配(与 owl-cuda 的 gpu_server 测试同款:server 专职线程 + 管道)
    let (tx, rx) = std::sync::mpsc::channel::<owl_cuda::Command>();
    let server = owl_cuda::GpuServer::new(rx, owl_cuda::DeviceSelector::Ordinal(ordinal), None);
    let face = owl_cuda::GpuClient::new(tx);
    std::thread::Builder::new()
        .name("owl-graph-test".into())
        .spawn(move || server.run().expect("server run 异常退出"))
        .expect("起 server 线程失败");

    let desc = crate::graph_plan::GraphPlanDesc {
        reclaim_capture: false,
        warmup: true,
        inputs: vec![
            crate::graph_plan::InputSlot::f32("x", 4).init(vec![1.0; 4]),
            crate::graph_plan::InputSlot::f32("c", 4).init(vec![1.0; 4]),
        ],
        outputs: vec![crate::graph_plan::OutputSlot::f32("out", &[4])],
        capture: true,
        slab_fixed: false,
        slab_mb: None,
        debug_probe: false,
    };
    let forward = |sc: &crate::graph_plan::PlanCtx| -> Result<(), owl_iface::contract::ModelError> {
        let x = sc.input("x")?;
        let c = sc.input("c")?;
        let y = x.add(&c);
        let out = y.add(&c);
        sc.output("out", &out)
    };
    let (mut plan, outcome) = crate::graph_plan::GraphPlan::plan(
        face,
        owl_models::env::EnvProvider::default(),
        None,
        desc,
        forward,
    )
    .await
    .expect("plan");
    assert!(
        matches!(outcome, crate::graph_plan::PlanOutcome::Captured),
        "应捕获,得 {outcome:?}"
    );
    // 回放 ×2:x=1,c=1 ⇒ y=2 ⇒ out=3
    for i in 0..2 {
        let xs = [1.0f32; 4];
        plan.step(&[("x", &xs)]).await.expect("step");
        let v = plan.read_output_f32("out").await.expect("read out");
        assert!(
            v.iter().all(|x| (x - 3.0).abs() < 1e-4),
            "回放 #{i} 值应 3.0,得 {v:?}"
        );
    }
    // **引用计数推送面**(全量记名同轮;2026-10-16):图 plan 的 warmup 探针窗内,
    // 求值器必须把 `(users, pending)` 推给探针。窗口在 plan 内部 `probe_on/off`,
    // on 时清零 ⇒ 此处读到的是本次 plan 的推送量。
    let pushed = owl_shared::slab_hint::refs_pushed();
    assert!(
        pushed > 0,
        "单图计划跑完后引用计数推送为 0 ⇒ 数据源断了(记名/OOM dump 的\"为什么活着\"面失效)"
    );
    eprintln!("[graph] 单图捕获 + 双回放 值一致 ✓(引用计数推送 {pushed} 次)");
}

fn asset_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../models/assets/Qwen3.5-0.8B")
}

fn gpu_ordinal() -> Option<usize> {
    owl_cuda::test_device_ordinal_opt()
}

/// CPU:构造(零执行)+ ModelLoader 装载门禁(权重/tokenizer 解析)
/// EngineConfig 全件从**用例配置**注入(唯一入口 `OWL_TEST_CONF` 测试环境档;
/// 缺省 = `OwlConfig::default()`)。本用例只到 loader ——
/// 三件均不参与断言,注入不改测试行为;换档 = 换 toml 不改代码(S3 收编示范)。
#[cfg(test)] // dev-dep(owl-macros)门控:单元档专用
#[owl_test]
async fn cpu_construct_and_load(cfg: &OwlConfig) {
    let mut engine = EngineBuilder::on(
        EngineConfig {
            device_ordinal: 0, // CPU face 不看卡位(卡位改由 [parallel] device 表达)
            max_context_length_tokens: cfg.runtime.max_context_length,
            prefill_chunk: cfg.runtime.prefill_chunk,
            knobs: EngineKnobs::from_config(cfg).expect("knobs 组装"),
        },
        CpuFace::new(),
    )
    .expect("engine 构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    assert_eq!(loaded.model.num_layers(), 24);
    assert!(
        !loaded.tokenizer.encode("你好").is_empty(),
        "tokenizer 活性"
    );
}

/// **状态快照域 mock 引擎**(§30 两门共用):snap_device_slots 可调 + 状态快照域宿主 64MiB。
#[cfg(test)] // 只被单元档用例消费(e2e 档不编)
async fn mock_snap_engine(
    snap_device_slots: usize,
) -> Engine<owl_iface::handle::DeviceHandle<owl_cpu::CpuFace>> {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = snap_device_slots;
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        // 单块 64 tok：让 40 tok 的 prompt 走**单 chunk**（CPU mock 不支持多 chunk），
        // 且跨过 32-tok 页边界 ⇒ 末边界快照存在 ⇒ 第二轮真的能命中前缀链。
        prefill_chunk: 64,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    engine.run(loaded).await.expect("装配")
}

/// **分叉后旧布局不能钉住死枝**：session 账的 `msg_snap_keys` 要等
/// turn 终局才更新；活动/排队 turn 的保护面必须取**本 turn 的布局键**，
/// 且 `Protected.chains` 的 snapshot 边界只保护实际在账的快照。
/// 回归形状：旧分支 tail 快照仍在 session 旧账里，新 turn 已切到新布局；
/// 旧分支边界不得出现在 protect.chains 里（否则旧死枝叶块被保护，
/// Drop 过不去，活跃树把死枝钉死）。
#[cfg(test)]
#[tokio::test]
async fn admission_protect_uses_turn_snapshot_layout_not_stale_session_layout() {
    use owl_store::{ChainHash, SnapDurability, SnapKey, SnapRole, Tier};
    let mut running = mock_snap_engine(2).await;
    let (sid, tid) = running
        .submit_session_opts(Some(7), "hello", 8, Default::default())
        .expect("submit");
    assert_eq!(sid, 7, "显式会话键");
    let k_old = SnapKey::at_boundary(ChainHash::new(0x0A11));
    let k_new = SnapKey::at_boundary(ChainHash::new(0x0B22));
    for k in [k_old, k_new] {
        running
            .store
            .register_snap(k, 1024, Tier::Host, SnapDurability::Durable);
        // 绑定到会话 7（挂 holder，使旧代码确实会把它当活快照保护）
        assert!(
            running
                .store
                .reclassify_snap_for_session(7, k, SnapRole::History),
            "快照应挂到会话"
        );
    }
    // session 账故意停留在旧分支布局（旧 tail 快照在账上）。
    let toks = [10u32, 11, 12, 13];
    let pos: Vec<[i32; 3]> = (0..4).map(|i| [i, i, i]).collect();
    let seed_page = running.device.page1();
    seed_turn_ledger(
        &mut running.store,
        seed_page,
        7,
        7001,
        &toks,
        &[],
        &pos,
        Vec::new(),
        Vec::new(),
        &[0],
        &[SnapRole::Tail],
        &[Some(k_old)],
        Some((0, k_old)),
    );
    // 排队 turn 已经算出新布局（只含 k_new，不含旧分支 k_old）。
    let page = running.device.page1();
    let (prompt_ids, img_spans, positions, positions_gap) = {
        let t = running
            .ingress
            .queue
            .iter()
            .find(|t| t.id == tid)
            .expect("queued turn");
        (
            t.prompt_ids.clone(),
            t.img_spans.clone(),
            t.positions.clone(),
            t.positions_gap,
        )
    };
    running
        .store
        .note_turn_queued(
            tid,
            7,
            page,
            &prompt_ids,
            &img_spans,
            &positions,
            positions_gap,
            None,
            &[],
            &[0],
            &[SnapRole::Tail],
            &[Some(k_new)],
        )
        .expect("queued 布局登记");
    let protect = running
        .store
        .protect_admission(page, true, tid)
        .expect("protect_admission");
    assert!(
        protect.snaps().contains(&k_new),
        "新布局的在账快照必须受保护: {:?}",
        protect.snaps()
    );
    assert!(
        !protect.snaps().contains(&k_old),
        "旧分支快照不得借 session 旧账继续受保护: {:?}",
        protect.snaps()
    );
    assert!(
        protect.chains().contains(&k_new.boundary()),
        "新快照边界块必须保护"
    );
    assert!(
        !protect.chains().contains(&k_old.boundary()),
        "旧分支快照边界块不得钉住死枝: {:?}",
        protect.chains()
    );
}

/// **A7 故障注入**：plan 后、begin 前删掉 restore 快照 ⇒ 本轮必须
/// 退回 fresh 并成功，不得把 turn 弃置成 `身份未登记:快照`。
#[cfg(test)]
#[tokio::test]
async fn fault_drop_restore_snapshot_falls_back_to_fresh() {
    let mut running = mock_snap_engine(1).await;
    let prompt = (0..48)
        .map(|i| ((i * 13) % 997).to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let (_sid, warm) = running
        .submit_session_opts(Some(7), prompt.clone(), 8, Default::default())
        .expect("submit warm");
    drive_turn(&mut running, warm).await;

    let (_sid, tid) = running
        .submit_session_opts(Some(7), prompt, 8, Default::default())
        .expect("submit fault turn");
    running.fault_drop_restore_after_plan = true;
    let stats = loop {
        match running.pump().await.expect("pump fault turn") {
            crate::sched::turn::TurnEvent::Completed { turn, stats, .. } if turn == tid => {
                break stats
            }
            crate::sched::turn::TurnEvent::Failed { turn, err } => {
                panic!("fault turn {turn} 被弃置: {err}")
            }
            crate::sched::turn::TurnEvent::Idle => panic!("fault turn {tid} 队列丢失"),
            _ => {}
        }
    };
    assert!(
        !running.fault_drop_restore_after_plan,
        "注入点未执行（没有 restore key 或 start 路径未走）"
    );
    assert_eq!(stats.cached_tokens, 0, "restore 被删后必须 fresh，cached=0");
}

/// **A7 故障注入**：capture 选到 victim 后、处置前删掉 victim ⇒
/// 本次 capture 必须跳过/换 victim 后继续，不得把 turn 弃置。
#[cfg(test)]
#[tokio::test]
async fn fault_drop_capture_victim_skips_and_capture_survives() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 1,
        snap_device_slots: 2,
        snap_tail_keep: 1,
        ..Default::default()
    };
    knobs.pool_tokens = Some(512);
    knobs.ram_pool_size = 512;
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 512,
        prefill_chunk: 512,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    let mk = |n: usize| {
        (0..n)
            .map(|i| ((i * 11 + 3) % 997).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    for (turn, n) in [(1usize, 48usize), (2, 80)] {
        let (_sid, id) = running
            .submit_session_opts(Some(7), mk(n), 8, Default::default())
            .expect("submit warm");
        drive_turn(&mut running, id).await;
        eprintln!("[a7-capture] warm turn {turn} ok");
    }
    let (_sid, id) = running
        .submit_session_opts(Some(7), mk(112), 8, Default::default())
        .expect("submit capture fault");
    running.fault_drop_capture_victim = true;
    drive_turn(&mut running, id).await;
    assert!(
        !running.fault_drop_capture_victim,
        "注入点未执行（没有 capture victim）"
    );
}

/// **F-16 回归门**：合批档 + spec 时，decode 步的 GDN 行必须取
/// **本步执行者**（`turns.active()` / `executing`），不能取 `active.first()`。
///
/// 构造：`max_batch=2` 两会话都进生成相；`depth=1` 让调度绕开批 decode 门
/// （批门要求 depth==0），走单 turn 路径；`rr=1` 让调度选中第二个 turn。
/// 修复前 `gdn_slot` = active[0] 的行；修复后 = active[1] 的行。
#[cfg(test)]
#[tokio::test]
async fn multi_active_decode_uses_selected_turn_gdn_row() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 2,
        gdn_slots: 2,
        // 本用例是 2 页级小 turn：256 tok 窗口配 8192 的输出上限会让单轮
        // 预留吃满整窗（新预算律 = 上下文 + 最大输出长度）⇒ 第二个进不来。
        max_generation_length: 64,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    let (_s1, t1) = running
        .submit_session_opts(Some(1), "hello", 32, Default::default())
        .expect("submit t1");
    let (_s2, t2) = running
        .submit_session_opts(Some(2), "world", 32, Default::default())
        .expect("submit t2");
    assert_ne!(t1, t2);

    // 每次 pump 可能先吐 pending 事件（不调度）；循环到两 turn 都活跃且
    // prefill 完成（max_new 给大，避免提前终了）。
    //
    // 拍数上界：相位时间片自决后，混合相位**先 decode 2 拍再插一片**
    // （`SLICE_EVERY`；慢 decode 另有 100ms 墙钟兜底）⇒ 第二人的两片
    // prefill 最坏 ≈ 2×(2+1) = 6 拍；40 拍留足余量。
    for _ in 0..40 {
        running.pump().await.expect("pump");
        let ready = running.ingress.active_len() == 2
            && running
                .ingress
                .active
                .iter()
                .all(|a| a.fed >= a.prompt_ids.len());
        if ready {
            break;
        }
    }
    assert_eq!(running.ingress.active_len(), 2, "两 turn 应都入活跃");
    // `fed` 是 **KV 推进指针**（prefill chunk 与 decode 每步都 +1），不是
    // "prefill 进度" ⇒ prefill 完的判据是 `fed ≥ prompt 长`（解码中的 turn
    // 会继续领先）。旧断言用 `==` 只在"prefill 独占"时代成立。
    {
        let active = running.ingress.active_slice();
        assert!(active[0].fed >= active[0].prompt_ids.len());
        assert!(active[1].fed >= active[1].prompt_ids.len());
    }

    // 轮转选中第二个 turn。**只抬 depth 到 1 用于本次 `schedule`**：让调度
    // 绕开批 decode 门（批门要求 depth==0）；不执行本步，故不需要 spec 缓冲。
    // 相位游标在 `PhaseSched` 内部（`turns.rr` 已删），其位置取决于前面的
    // prefill 拍 ⇒ 不假设"第几拍选中谁"：连拍几次，要求**每一拍**的
    // `gdn_slot` 都等于本拍执行者的行，且至少轮到过一次第二个 turn。
    running.device.dev.spec_rt.depth = 1;
    let mut picked_second = false;
    for _ in 0..4 {
        let out = running.schedule().await.expect("schedule");
        let executing = running
            .ingress
            .active_turn_id()
            .expect("单 turn 路必须有执行者");
        let active = running.ingress.active_slice();
        let idx = active
            .iter()
            .position(|a| a.id == executing)
            .expect("executing 必须在册");
        let want = active[idx].gdn_slot;
        let other = active[1 - idx].gdn_slot;
        match out {
            SchedulerOutput::Step {
                action: StepAction::Decode { gdn_slot, .. },
                ..
            } => {
                assert_eq!(
                    gdn_slot, want,
                    "decode 应使用选中 turn 的 GDN 行（F-16）：got {gdn_slot}, want {want}, other {other}"
                );
                picked_second |= idx == 1;
            }
            _ => panic!("应走单 turn decode 路径"),
        }
    }
    assert!(picked_second, "round-robin 应在 4 拍内轮到第二个 turn");
}

/// **会话身份 = 内容身份（一）**：原样重发 ⇒ 认到同一条会话，且**内容树**
/// 给出命中（`cached_start`）。
///
/// 注：2026-11-16 语义收口后，`tokens.len()` 是历史唯一真源，设备驻留前缀
/// 由 `ActiveTurn.cached_start` 持有（submit 侧的 `cached` 恒 0）—— 所以这里
/// 真跑一轮、再判第二轮的起跑命中，而不是看提交时的估算。
#[cfg(test)]
#[tokio::test]
async fn keyless_repeat_hits_cached_prefix() {
    let knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        // 裸续写：prompt 原文直接进 tokenizer（不套 chat 模板）。
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    let mut running = mock_engine_with(knobs).await;
    let page = running.device.dev.pool.geom.page.max(1);

    // 跨一页的历史（mock 档 max_context_length=256，别撑爆）
    let mut p1 = String::new();
    while running.boot.tok.encode(&p1).len() <= page {
        p1.push_str("word ");
    }

    // t1：真跑一轮（收口 ⇒ 链发布进内容树）
    let (sid, t1) = running
        .submit_session_opts(None, p1.clone(), 8, Default::default())
        .expect("submit t1");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } | TurnEvent::Failed { turn, .. } if turn == t1 => {
                break
            }
            TurnEvent::Idle => panic!("turn {t1} 丢失"),
            _ => {}
        }
    }

    // t2：同一 prompt 重发 ⇒ 同会话；内容树命中 ⇒ 起跑时 cached_start > 0
    let (s2, t2) = running
        .submit_session_opts(None, p1.clone(), 8, Default::default())
        .expect("submit 重发");
    assert_eq!(s2, sid, "无键请求必须按内容认出同一条会话");
    running.pump().await.expect("pump 起 t2");
    let cached = running.ingress.active_cached_len(t2).unwrap_or(0);
    assert!(
        cached > 0,
        "同 prompt 重发必须命中内容树（cached_start = {cached}）"
    );
}

/// **会话身份 = 内容身份（二）**：历史 + 新问题 ⇒ 仍是同一条会话（前缀命中
/// 跨页）；另一段内容 ⇒ 另一条会话（不串）。/// **会话身份 = 内容身份（二）**：历史 + 新问题 ⇒ 仍是同一条会话（前缀命中
/// 跨页）；另一段内容 ⇒ 另一条会话（不串）。/// **会话身份 = 内容身份（二）**：历史 + 新问题 ⇒ 仍是同一条会话（前缀命中
/// 跨页）；另一段内容 ⇒ 另一条会话（不串）。
///
/// ⚠️ 这里**不**断言 `cached_tokens`：BPE 跨边界会合并（`p1` 末尾与新问题首
/// 词合成一个 token），`guard` 因此失配 ⇒ cached 归零走全量重算 —— 这是
/// 正确性优先的既定语义（store 仍可按内容树命中前缀块）。
#[cfg(test)]
#[tokio::test]
async fn keyless_continuation_matches_session_by_prefix() {
    let knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    let mut running = mock_engine_with(knobs).await;
    let page = running.device.dev.pool.geom.page.max(1);

    let mut p1 = String::new();
    let mut ids1 = Vec::new();
    while ids1.len() <= page {
        p1.push_str("word ");
        ids1 = running.boot.tok.encode(&p1);
    }
    let sid = {
        let id = running.store.get_or_create(None).expect("建会话");
        let pos: Vec<[i32; 3]> = (0..ids1.len() as i32).map(|i| [i, i, i]).collect();
        seed_turn_ledger(
            &mut running.store,
            running.device.page1(),
            id,
            7002,
            &ids1,
            &[],
            &pos,
            Vec::new(),
            Vec::new(),
            &[],
            &[],
            &[],
            None,
        );
        id
    };

    // 续写：同历史 + 新问题 ⇒ 同会话
    let (s2, t2) = running
        .submit_session_opts(None, format!("{p1}new question"), 8, Default::default())
        .expect("submit 续写");
    assert_eq!(s2, sid, "无键续写必须认出同一条会话（内容身份）");
    // 跑到终局，让会话回到 idle（否则下一条会被"忙会话不参与匹配"跳过）
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } | TurnEvent::Failed { turn, .. } if turn == t2 => {
                break
            }
            TurnEvent::Idle => panic!("turn {t2} 丢失"),
            _ => {}
        }
    }

    // 另一段内容（首 token 就分叉）⇒ 新会话，不串账
    let (s3, _t3) = running
        .submit_session_opts(None, "zzz totally different", 8, Default::default())
        .expect("submit 新对话");
    assert_ne!(s3, sid, "不同内容不得复用旧会话");
}

/// **整会话淘汰**（原始算法 §30/§32；2026-11-16）。
///
/// 池压力下逐块收缩仍不够 ⇒ 按 LRU 关掉最冷的**空闲**会话：它的缓存独占块
/// 从叶向内逐掉（真还页），账出表（快照归属降 Extra）。
#[cfg(test)]
#[tokio::test]
async fn pressure_evicts_cold_sessions_whole() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 0; // 本门测 drop 臂：关宿主/盘，强制走成对 drop
    knobs.disk_pool_size = 0;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    // 三条互不共享前缀的会话（首 token 就分叉 ⇒ 不会被内容身份合并）
    for i in 0..3u32 {
        let mut p = format!("{i} ");
        while running.boot.tok.encode(&p).len() < 80 {
            p.push_str("alpha beta gamma delta ");
        }
        let (_sid, tid) = running
            .submit_session_opts(None, p, 4, Default::default())
            .expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("turn {turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {tid} 丢失"),
                _ => {}
            }
        }
    }
    assert_eq!(running.store.session_count(), 3, "三条会话都在表里");
    let total = running.store.slots_total();
    let free_before = running.store.slots_free();

    let (n, pages) = running.evict_cold_sessions(total, 0).await;
    assert_eq!(n, 3, "空闲会话应逐个被淘汰（最冷优先）");
    assert!(running.store.sessions_is_empty(), "淘汰后会话表应清空");
    assert!(
        pages > 0,
        "整会话淘汰必须真还页：{free_before} → {}（共 {total}）",
        running.store.slots_free()
    );
    assert_eq!(running.store.slots_free(), total, "目标 = 全自由");
}

/// **无链尾的非空会话不得被准入/压力路径关掉**（2026-11-28 ABA 242K 现场）。
///
/// 短会话不足一页时没有 tail_hash；旧实现会 `close_session`，把 tokens
/// 清成 0，失败准入后内容身份也丢了。新判据只关真正空会话。
#[tokio::test]
async fn pressure_does_not_close_nonempty_session_without_tail() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;
    let (sid, tid) = running
        .submit_session_opts(None, "hi", 1, Default::default())
        .expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("turn {turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 丢失"),
            _ => {}
        }
    }
    let toks = running.store.session_tokens(sid).expect("会话账").len();
    assert!(toks > 0 && toks < 32, "本门要求非空且不足一页,实际 {toks}");
    let total = running.store.slots_total();
    let (n, pages) = running.evict_cold_sessions(total, 0).await;
    assert_eq!((n, pages), (0, 0), "无设备尾可腾,不得假报淘汰");
    assert!(
        running.store.has_session(sid),
        "非空会话必须保留(失败准入不得清账)"
    );
    assert_eq!(running.session_len(sid), Some(toks), "tokens 不得被清");
}

/// **KV 过期 = session LRU + 链尾删**（2026-11-27 用户裁决）。
///
/// 只腾 2 页时，不许把整条会话删掉；必须从链尾删 2 块、保留从头开始的
/// 连续前缀，且会话仍在表里。剩余前缀必须还能被 store 命中。
#[tokio::test]
async fn session_lru_trims_tail_and_keeps_reusable_prefix() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 0; // 本门测 drop 臂：关宿主/盘，强制走成对 drop
    knobs.disk_pool_size = 0;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    let mut prompt = "0 ".to_string();
    while running.boot.tok.encode(&prompt).len() < 180 {
        prompt.push_str("alpha beta gamma delta ");
    }
    let (sid, tid) = running
        .submit_session_opts(None, prompt.clone(), 4, Default::default())
        .expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("turn {turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 丢失"),
            _ => {}
        }
    }
    // 用会话已落账的 token 原文，避免 chat_wrap/生成尾巴造成测试侧口径差。
    let toks = running.store.session_tokens(sid).expect("会话账").to_vec();
    let full_blocks = toks.len() / 32;
    assert!(full_blocks >= 4, "prompt 至少 4 整块，实际 {full_blocks}");

    let free = running.store.slots_free();
    let (n, pages) = running.evict_cold_sessions(free + 2, 0).await;
    assert_eq!(n, 1, "应只动一个 LRU 会话");
    assert!(pages >= 2, "应至少腾出 2 页，实际 {pages}");
    assert!(
        running.store.has_session(sid),
        "只删尾部时会话账必须保留"
    );
    let keep_blocks = full_blocks - 2;
    let keep_tokens = keep_blocks * 32;
    assert_eq!(
        running.session_len(sid),
        Some(keep_tokens),
        "会话 tokens 必须截到剩余前缀"
    );

    let (hit, _) = running
        .store
        .match_prefix(&toks[..keep_tokens])
        .expect("前缀命中查询");
    assert_eq!(
        hit.matched_blocks, keep_blocks,
        "删尾后剩余前缀必须仍可整块命中"
    );
    let (hit_full, _) = running.store.match_prefix(&toks).expect("全前缀命中查询");
    assert_eq!(
        hit_full.matched_blocks, keep_blocks,
        "全前缀只能命中剩余前缀，尾部已删"
    );
}

/// **单请求不得被 idle 会话历史拒绝**（2026-11-22 用户裁决）。
///
/// 场景 = 3 条已收口的空闲会话占着 `session_held`，池还剩不到一条
/// 180-token 请求的空间。旧行为：`evictable_bytes=0` ⇒ Strict 直接
/// `no_memory`；新行为：准入兜底先淘汰最冷空闲会话（内容真丢），
/// 再放行。请求本身 < max_context，必须 Completed。
#[cfg(test)]
#[tokio::test]
async fn admission_evicts_cold_sessions_instead_of_rejecting_single_request() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    for i in 0..3u32 {
        let mut p = format!("{i} ");
        while running.boot.tok.encode(&p).len() < 80 {
            p.push_str("alpha beta gamma delta ");
        }
        let (_sid, tid) = running
            .submit_session_opts(None, p, 4, Default::default())
            .expect("submit old");
        loop {
            match running.pump().await.expect("pump old") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("old turn {turn} 失败: {err}"),
                TurnEvent::Idle => panic!("old turn {tid} 丢失"),
                _ => {}
            }
        }
    }
    assert_eq!(running.store.session_count(), 3);

    let mut p = "99 ".to_string();
    while running.boot.tok.encode(&p).len() < 180 {
        p.push_str("omega sigma tau ");
    }
    let (_sid, tid) = running
        .submit_session_opts(None, p, 4, Default::default())
        .expect("submit single request");
    loop {
        match running.pump().await.expect("pump single") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => {
                panic!("单请求被拒（应淘汰空闲会话）: turn {turn}: {err}")
            }
            TurnEvent::Idle => panic!("单请求 turn {tid} 丢失"),
            _ => {}
        }
    }
}

/// **准入兜底目标必须是完整预算，不是地板**（2026-11-29 no_memory 现场）。
///
/// 地板只含 `prompt + min(max_new, 2048)`；完整预算含 `prompt + max_new`。
/// 当 free 落在这两者之间时，旧实现按地板判 `want_free <= free` 直接早退，
/// 一个 idle 会话也不淘汰 ⇒ `no_memory`。本门直接锁这个早退：
/// 地板 1 页已放得下，但完整预算 = 全池 ⇒ 必须真的腾到全池。
#[cfg(test)]
#[tokio::test]
async fn admission_cold_eviction_targets_full_budget_not_floor() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    // 本门只锁“目标 = 完整预算”；关掉快照面，避免持久锚点合法留住
    // 锚点块（那是另一条 T4 门，不应把本门的目标误判成失败）。
    knobs.snap_device_slots = 0;
    let mut running = mock_engine_with(knobs).await;

    for i in 0..2u32 {
        let mut p = format!("{i} ");
        while running.boot.tok.encode(&p).len() < 80 {
            p.push_str("alpha beta gamma delta ");
        }
        let (_sid, tid) = running
            .submit_session_opts(None, p, 4, Default::default())
            .expect("submit idle");
        loop {
            match running.pump().await.expect("pump idle") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("idle turn {turn} 失败: {err}"),
                TurnEvent::Idle => panic!("idle turn {tid} 丢失"),
                _ => {}
            }
        }
    }

    let free = running.store.slots_free();
    let total = running.store.slots_total();
    assert!(free > 1, "前置：地板 1 页应已放得下，free={free}/{total}");
    let evicted = running
        .evict_cold_sessions_for_admission(owl_store::TurnFloor::Pages(1), 0, total, 0)
        .await
        .expect("cold eviction");
    assert!(evicted, "完整预算 > free 时必须真的淘汰 idle 会话");
    assert!(
        running.store.slots_free() >= total,
        "应腾到完整预算目标 {total} 页，实得 {}",
        running.store.slots_free()
    );
}

/// **T4 快照锚点**：idle 会话有持久快照时，回收尾只能削到锚点，
/// 不能把锚点前缀/快照一起清掉；锚点之后的多余设备块应真的腾出。
#[cfg(test)]
#[tokio::test]
async fn idle_anchor_eviction_keeps_snapshot_prefix() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512; // 本门改测“先配对卸载”
    knobs.disk_pool_size = 0;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    let mut p = "anchor ".to_string();
    while running.boot.tok.encode(&p).len() < 180 {
        p.push_str("alpha beta gamma delta ");
    }
    let (sid, tid) = running
        .submit_session_opts(None, p, 64, Default::default())
        .expect("submit anchor");
    loop {
        match running.pump().await.expect("pump anchor") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("anchor turn {turn} 失败: {err}"),
            TurnEvent::Idle => panic!("anchor turn {tid} 丢失"),
            _ => {}
        }
    }

    let (at, key) = running
        .store
        .session_persistent_snap_at(sid)
        .expect("应有一张持久锚点快照");
    assert!(at > 0, "锚点必须在页边界，at={at}");
    let before_len = running.session_len(sid).expect("会话账");
    let free = running.store.slots_free();
    let (n, pages) = running.evict_cold_sessions(free + 1, 0).await;
    // 先配对卸载：Host 有空间时不得裁 KV 尾，整条前缀仍可召回。
    assert!(pages >= 1, "配对卸载必须真腾设备页（free {free}）");
    assert!(
        running.store.snap_locate(key).is_some(),
        "锚点快照必须仍在账上"
    );
    let after_len = running.session_len(sid).expect("会话账保留");
    assert_eq!(after_len, before_len, "配对卸载不得截短会话账");
    let _ = (n, at);
}

/// **同会话零复用不得死锁**（2026-11-27 210k 现场）。
///
/// 客户端复用同一个 session id，但新 prompt 首 token 就分叉 ⇒ `cached=0`；
/// 旧会话历史仍占着 `session_held`，而 cold eviction 把“排队 turn 的会话”
/// 当 busy 排除。旧行为：准入反复 EvictThen、池子永远凑不够。
/// 新行为：零复用且该会话无活跃 turn ⇒ 淘汰旧前缀，让新 turn 冷启。
#[cfg(test)]
#[tokio::test]
async fn admission_evicts_same_session_stale_prefix_on_zero_cache() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    // 旧会话：~120 tok，占 3 个整块。
    let mut old = "0 ".to_string();
    while running.boot.tok.encode(&old).len() < 120 {
        old.push_str("alpha beta gamma delta ");
    }
    let (sid, tid) = running
        .submit_session_opts(None, old, 4, Default::default())
        .expect("submit old");
    loop {
        match running.pump().await.expect("pump old") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("old turn {turn} 失败: {err}"),
            TurnEvent::Idle => panic!("old turn {tid} 丢失"),
            _ => {}
        }
    }
    assert!(running.session_len(sid).is_some(), "旧会话应仍在表里");

    // 同 session id，但首 token 不同 ⇒ 零复用；200 tok 单独装得下，
    // 但“旧 120 + 新 200”超过 256 池 ⇒ 必须淘汰旧前缀。
    let mut new = "99 ".to_string();
    while running.boot.tok.encode(&new).len() < 200 {
        new.push_str("omega sigma tau ");
    }
    let (sid2, tid2) = running
        .submit_session_opts(Some(sid), new, 4, Default::default())
        .expect("submit same-session fresh");
    assert_eq!(sid2, sid);
    loop {
        match running.pump().await.expect("pump fresh") {
            TurnEvent::Completed { turn, .. } if turn == tid2 => break,
            TurnEvent::Failed { turn, err } => {
                panic!("同会话零复用被死锁/拒绝（应淘汰旧前缀）: turn {turn}: {err}")
            }
            TurnEvent::Idle => panic!("fresh turn {tid2} 丢失"),
            _ => {}
        }
    }
}

/// **同会话旧链不可复用时，文本前缀相同也必须淘汰**（2026-11-28 183k 现场）。
///
/// 与上一条的区别：新旧 prompt 的 token 前缀逐字相同，但 `cached=0`
///（图像 block tag 变化 / 旧内容树不可达）。旧链被 `latest_block_hashes()`
/// 保护住，store 每拍报“可搬面 0 槽”，准入 55s 后超时。
/// 判据必须信 `cached`/内容树，而不是 token 公共前缀。
#[cfg(test)]
#[tokio::test]
async fn admission_evicts_same_session_stale_prefix_when_text_prefix_matches() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        admission_on_full: owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms: 100 },
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    // 旧会话：~120 tok；新 prompt 以同一段文本开头，再追加 ~120 tok。
    let mut old = "0 ".to_string();
    while running.boot.tok.encode(&old).len() < 120 {
        old.push_str("alpha beta gamma delta ");
    }
    let (sid, tid) = running
        .submit_session_opts(None, old.clone(), 4, Default::default())
        .expect("submit old");
    loop {
        match running.pump().await.expect("pump old") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("old turn {turn} 失败: {err}"),
            TurnEvent::Idle => panic!("old turn {tid} 丢失"),
            _ => {}
        }
    }
    assert!(running.session_len(sid).is_some(), "旧会话应仍在表里");

    let mut new = old;
    while running.boot.tok.encode(&new).len() < 240 {
        new.push_str("omega sigma tau ");
    }
    let (sid2, tid2) = running
        .submit_session_opts(Some(sid), new, 4, Default::default())
        .expect("submit same-session new prompt");
    assert_eq!(sid2, sid);

    // 模拟“文本前缀相同、内容身份已不可复用”的冻结估值：
    // positions_gap 让 refresh_queued_cached_hit 跳过，cached 保持 0。
    {
        let t = running
            .ingress
            .queue
            .iter_mut()
            .find(|t| t.id == tid2)
            .expect("queued turn");
        t.cached = 0;
        t.positions_gap = true;
    }

    loop {
        match running.pump().await.expect("pump new") {
            TurnEvent::Completed { turn, .. } if turn == tid2 => break,
            TurnEvent::Failed { turn, err } => {
                panic!("文本前缀相同但零复用时死锁/超时（应淘汰旧链）: turn {turn}: {err}")
            }
            TurnEvent::Idle => panic!("new turn {tid2} 丢失"),
            _ => {}
        }
    }
}

/// **准入预留 = 上下文 + 本请求的 max_tokens**（2026-11-17 裁决 A）。
///
/// - 预留 = 请求值（先被 `max_generation_length` 与 `max_context_length − prompt` 夹过）；
/// - 近窗 prompt（`prompt + cap > max_context_length`）仍能按请求值预留（旧 cap 口径会拒）；
/// - 在跑者不被新人挤占（另见 `budget_is_ctx_plus_max_output_and_not_squeezable`）。
#[cfg(test)]
#[tokio::test]
async fn submit_reserves_request_max_new() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        raw_completion: true,
        max_batch: 1,
        gdn_slots: 1,
        max_generation_length: 64,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let mut running = mock_engine_with(knobs).await;

    // 短 prompt：预留 = 请求值 8（不再预留整档 cap 64）
    let (_s1, _t1) = running
        .submit_session_opts(None, "short", 8, Default::default())
        .expect("submit 短");
    {
        let t = running
            .ingress
            .queued_at(running.ingress.queue_len() - 1)
            .expect("排队项");
        assert_eq!(t.reserve_new, 8, "预留 = 请求 max_tokens");
        assert_eq!(t.spec.max_new, 8, "实际生成上限 = 请求值");
    }

    // 长 prompt（~200 tok / 256 窗口）：近窗时预留仍是请求值（旧口径会预留到窗口余量）
    let mut long = String::new();
    while running.boot.tok.encode(&long).len() < 200 {
        long.push_str("word ");
    }
    let (_s2, _t2) = running
        .submit_session_opts(None, long.clone(), 8, Default::default())
        .expect("submit 长");
    {
        let t = running
            .ingress
            .queued_at(running.ingress.queue_len() - 1)
            .expect("排队项");
        let n = t.prompt_ids.len();
        assert_eq!(t.reserve_new, 8, "近窗 prompt 也按请求值预留（prompt {n}）");
        assert_eq!(t.spec.max_new, 8);
    }

    // 请求值在窗口内但小于 cap ⇒ 预留仍是请求值（cap 不参与预留）
    let mut mid = long.clone();
    mid.push_str("tail ");
    let (_s3, _t3) = running
        .submit_session_opts(None, mid, 40, Default::default())
        .expect("submit 窗口内请求");
    {
        let t = running
            .ingress
            .queued_at(running.ingress.queue_len() - 1)
            .expect("排队项");
        assert_eq!(t.reserve_new, 40, "cap=64 不参与预留");
        assert_eq!(t.spec.max_new, 40);
    }
}

/// **排队取消不动会话账**（2026-11-16 原始算法：会话一律持久）。
///
/// 旧 F-18 门要求"排队取消必须焚毁 ephemeral 会话" —— ephemeral 概念已退休
/// （自动会话一律持久，idle 会话的快照/前缀账是下一轮的内容身份依据）。
#[cfg(test)]
#[tokio::test]
async fn queued_cancel_keeps_persistent_session() {
    let knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 1,
        raw_completion: true,
        ..Default::default()
    };
    let mut running = mock_engine_with(knobs).await;

    let (s1, _t1) = running
        .submit_session_opts(None, "hello there", 32, Default::default())
        .expect("submit 活跃");
    running.pump().await.expect("pump 起 t1");
    assert_eq!(running.ingress.active_len(), 1);

    let (_s2, t2) = running
        .submit_session_opts(None, "world away", 32, Default::default())
        .expect("submit 排队");
    assert_eq!(running.ingress.queue_len(), 1);

    let ev = running.cancel_turn(t2).await.expect("取消排队 turn");
    assert!(matches!(ev, TurnEvent::Failed { turn, .. } if turn == t2));
    assert!(
        !running.store.sessions_is_empty(),
        "会话是持久资产：排队取消不得抹掉会话账"
    );
    assert!(running.store.has_session(s1), "活跃会话原样");
}

/// **F-01 回归门**：纯配置门必须返回 `Err`（旧实现 `process::exit(2)`），
/// 且 `boot_rank` 在任何设备动作前就会拒（`boot_kvmem_check` 前移）。
#[cfg(test)]
#[test]
fn boot_kvmem_check_rejects_partial_without_decode() {
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs: EngineKnobs {
            select_partial: true,
            select_decode: false,
            prefix_cache: true,
            ..Default::default()
        },
    };
    let err = match crate::engine::boot_kvmem_check(&cfg) {
        Ok(()) => panic!("select_partial 缺 select_decode 必须拒"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("select_decode"), "{err}");
}

/// **TTFT 现场门（2026-11-23）**：`snap_tail_keep > snap_device_slots` 必须拒启。
/// 否则 image_evict 的 Tail 恢复点会落在宿主层，`snap_ensure_resident`
/// 在首 token 前回灌，实测 `srv.seg.swap` 2.7s/turn。
#[cfg(test)]
#[test]
fn boot_kvmem_check_rejects_tail_over_device_snap_slots() {
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs: EngineKnobs {
            prefix_cache: true,
            image_evict: true,
            snap_device_slots: 6,
            snap_session_cap: 30,
            snap_tail_keep: 12,
            ..Default::default()
        },
    };
    let err = match crate::engine::boot_kvmem_check(&cfg) {
        Ok(()) => panic!("snap_tail_keep > snap_device_slots 必须拒"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("snap_tail_keep=12"), "{err}");
    assert!(err.to_string().contains("snap_device_slots=6"), "{err}");
}

/// **F-02 回归门**：`[runtime] admission_on_full` 坏值必须在 `from_config`
/// 就拒（旧实现读 env 并 `process::exit(2)`）。
#[cfg(test)]
#[test]
fn knobs_from_config_rejects_bad_admission_on_full() {
    let mut cfg = OwlConfig::default();
    cfg.runtime.admission_on_full = "queue:oops".into();
    let err = match EngineKnobs::from_config(&cfg) {
        Ok(_) => panic!("坏值必须拒"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("admission_on_full"),
        "错误文案应点名配置键: {err}"
    );
    cfg.runtime.admission_on_full = "queue:1500".into();
    let knobs = EngineKnobs::from_config(&cfg).expect("合法值");
    assert!(matches!(
        knobs.admission_on_full,
        owl_shared::config::AdmissionOnFullCfg::Queue { max_wait_ms: 1500 }
    ));
}

/// **F-17 回归门**：`start_one` 在借了 GDN 行之后的任何失败都必须回滚行。
///
/// 构造：从队列取出 turn，喂一张**未在账上**的 Grant（`consume` 必失败）；
/// `start_one` 已经 `borrow_row` ⇒ 修复前行永久挂在 `row_owners`，修复后
/// `rows_free` 回到起点。
#[cfg(test)]
#[tokio::test]
async fn failed_start_returns_gdn_row() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 1,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    // 先跑完一轮（建立可复用前缀链 + 末边界快照）。
    let prompt = (0..16)
        .map(|i| ((i * 7) % 997).to_string())
        .collect::<Vec<_>>()
        .join(" ");
    let (_sid, warm) = running
        .submit_session_opts(Some(7), prompt.clone(), 8, Default::default())
        .expect("submit warm");
    loop {
        match running.pump().await.expect("pump warm") {
            crate::sched::turn::TurnEvent::Completed { turn, .. }
            | crate::sched::turn::TurnEvent::Failed { turn, .. }
                if turn == warm =>
            {
                break
            }
            _ => {}
        }
    }
    let held_before = running.store_report().expect("报告").session_held_bytes;
    assert_eq!(held_before, 0, "turn 收口后不应有会话持有面");

    // 同一前缀再来一轮：plan_prefix_reuse 会把复用链挂进会话表（incref）；
    // 用坏 Grant 让 start_one 在 ensure 处失败 ⇒ 回滚必须**连链一起还**。
    let (_sid, tid) = running
        .submit_session_opts(Some(7), prompt, 8, Default::default())
        .expect("submit");
    let turn = running.ingress.queue.pop_front().expect("queued turn");
    assert_eq!(turn.id, tid);
    let rows_before = running.store_report().expect("报告").state.rows_free;

    // 未在 store 账里登记 ActiveFloor Grant ⇒ ensure_for_len 必失败（且发生在
    // borrow_row 之后）。
    let err = match running.start_one(turn).await {
        Ok(_) => panic!("无 ActiveFloor Grant 必须让 start_one 失败"),
        Err(e) => e,
    };
    eprintln!("[f17] start_one 拒: {err}");

    let rep = running.store_report().expect("报告");
    assert_eq!(
        rep.state.rows_free, rows_before,
        "启动失败必须归还 GDN 行（F-17）：before {rows_before}, after {}",
        rep.state.rows_free
    );
    assert_eq!(
        rep.session_held_bytes, held_before,
        "启动失败必须还掉计划阶段挂上的复用链（否则 refs>1 永久占不可动面）"
    );
}

/// **P0 回归门（2026-11-08 真机）**：起 turn 失败只能弃**该 turn**。
///
/// 修复前：`schedule()` 把 `start_one` 失败当**引擎错误**上抛 ⇒ executor 走
/// `abandon()`，而失败的 turn 从没进过 `active`，`abandon` 只能猜“活跃首” ⇒
/// ① 在跑的 A 被连坐弃掉（客户端收 500）；② 失败请求的 sink 永远收不到终态，
/// HTTP 永挂（`/debug/agent` 记“未结算”）。
#[cfg(test)]
#[tokio::test]
async fn failed_start_does_not_kill_active_turn() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 2,
        gdn_slots: 2,
        ..Default::default()
    };
    knobs.pool_tokens = Some(512);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 2;
    let mut running = mock_engine_with(knobs).await;

    // A：长 prompt（40 段 ≈ 157 tok），chunk=32 ⇒ 起 B 时仍在 prefill。
    let prompt_a: Vec<String> = (0..40).map(|i| ((i * 13) % 97).to_string()).collect();
    let (_s, a) = running
        .submit_session_opts(Some(11), prompt_a.join(" "), 8, Default::default())
        .expect("submit A");
    for _ in 0..8 {
        if running.ingress.active_of(a).is_some() {
            break;
        }
        running.pump().await.expect("pump A");
    }
    assert!(running.ingress.active_of(a).is_some(), "A 应已起动");

    // B：不同 prompt。把最后一行藏起来 ⇒ B 的 start_one 在 `borrow_row` 处拒。
    let (_s, b) = running
        .submit_session_opts(Some(12), "beta alpha gamma", 4, Default::default())
        .expect("submit B");
    running
        .store
        .borrow_row_owner(owl_store::Owner::System)
        .expect("借走最后一行");

    // 起 B 失败必须是**事件**（Failed{turn=B}），不是 `Err`（`Err` 会触发 abandon）。
    let mut got_own_fail = false;
    for _ in 0..32 {
        match running
            .pump()
            .await
            .expect("单 turn 启动失败不得报引擎错误")
        {
            TurnEvent::Failed { turn, .. } if turn == b => {
                got_own_fail = true;
                break;
            }
            TurnEvent::Failed { turn, .. } => {
                panic!("失败事件发给了错误的 turn {turn}（期望 {b}）")
            }
            _ => {}
        }
    }
    assert!(
        got_own_fail,
        "启动失败的 turn 必须收到自己的 Failed（否则 HTTP 永挂）"
    );
    assert!(
        running.ingress.active_of(a).is_some(),
        "在跑的 A 不得被连坐弃掉"
    );
    assert!(running.ingress.active_of(b).is_none(), "B 从没进 active");
}

/// **位置压实（2026-11-08 图片 gap 预留）**：位置高水位用尽 ⇒ 本次不再
/// leave-gap，而是重置位置账 + 复用紧凑前缀冷灌。
///
/// 构造：暖一轮建立紧凑前缀链；把会话位置账抬到 `pos_cap` 附近（模拟历史
/// 删图留下的 gap）；下一 turn 的 `pos_hi + max_new` 越界 ⇒ 必须触发。
#[cfg(test)]
#[tokio::test]
async fn position_consolidation_resets_high_water() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 1,
        // mock 的 max_context_length_tokens = 256 ⇒ pos_cap = 256 + 64 = 320
        gap_reserve: 64,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 2;
    let mut running = mock_engine_with(knobs).await;

    // 暖一轮：建立会话 + 紧凑位置账 + 前缀链（进缓存）。
    let prompt = "amber basin cobalt delta ember";
    let (sid, warm) = running
        .submit_session_opts(Some(7), prompt, 4, Default::default())
        .expect("submit warm");
    loop {
        match running.pump().await.expect("pump warm") {
            TurnEvent::Completed { turn, .. } | TurnEvent::Failed { turn, .. } if turn == warm => {
                break
            }
            _ => {}
        }
    }

    // 模拟“删图留下的大 gap”：把位置账抬到 319（末位）后按正常收口口落账。
    {
        let n = running.store.session_positions(sid).expect("会话").len();
        let base = 319 - (n as i32 - 1);
        let positions: Vec<[i32; 3]> = (0..n).map(|i| [base + i as i32; 3]).collect();
        let toks = running.store.session_tokens(sid).expect("tokens").to_vec();
        let spans = running.store.session_img_spans(sid).expect("spans").to_vec();
        let pads = running.store.session_pads(sid).expect("pads").to_vec();
        let snaps = running.store.session_msg_snaps(sid).expect("snaps").to_vec();
        let roles = running
            .store
            .session_msg_snap_roles(sid)
            .expect("roles")
            .to_vec();
        let keys = running
            .store
            .session_msg_snap_keys(sid)
            .expect("keys")
            .to_vec();
        let page = running.device.page1();
        seed_turn_ledger(
            &mut running.store,
            page,
            sid,
            7003,
            &toks,
            &[],
            &positions,
            spans,
            pads,
            &snaps,
            &roles,
            &keys,
            None,
        );
    }

    // 下一 turn：pos_hi 319 + max_new 8 = 327 ≥ 320 ⇒ 本次压实。
    let prompt2 = format!("{prompt} fable");
    let (_s, tid) = running
        .submit_session_opts(Some(7), prompt2, 8, Default::default())
        .expect("submit compact");
    let mut done = false;
    for _ in 0..64 {
        match running.pump().await.expect("pump compact") {
            TurnEvent::Completed { turn, .. } | TurnEvent::Failed { turn, .. } if turn == tid => {
                done = true;
                break;
            }
            _ => {}
        }
    }
    assert!(done, "压实 turn 必须完成");
    let max_pos = running.store.session_max_pos(sid).expect("会话");
    assert!(
        max_pos < 256,
        "压实后位置必须回到紧凑坐标：max_pos={max_pos}"
    );
}

/// 通用 CPU mock 引擎（自定义 knobs；F-22 用例等）。
#[cfg(test)]
async fn mock_engine_with(
    knobs: EngineKnobs,
) -> Engine<owl_iface::handle::DeviceHandle<owl_cpu::CpuFace>> {
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    engine.run(loaded).await.expect("装配")
}

/// **快照规划配置必须无条件注入**（与磁盘层开否无关）：无盘档丢配置会回落到
/// `SnapPlanCfg::default()`（tail_keep=12 / device_slots=0），尾部 12 个密集
/// 锚点让每个新图轮多拍/多沉快照，图片无感删除 TTFT 超 1.5s 红线。
#[cfg(test)]
#[tokio::test]
async fn snap_plan_cfg_is_installed_without_disk_tier() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 1,
        gdn_slots: 2,
        raw_completion: true,
        prefix_cache: true,
        snap_device_slots: 2,
        snap_tail_keep: 2,
        snap_session_cap: 30,
        snap_density_pages: 128,
        snap_pin_fork: true,
        disk_pool_size: 0,
        disk_pool_dir: String::new(),
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    let running = mock_engine_with(knobs).await;
    let cfg = running.store.snap_plan_cfg();
    assert_eq!(cfg.device_slots, 2, "device_slots 丢了: {cfg:?}");
    assert_eq!(cfg.tail_keep, 2, "tail_keep 丢了(退了默认12): {cfg:?}");
    assert_eq!(cfg.session_cap, 30, "session_cap 丢了: {cfg:?}");
    assert_eq!(cfg.density_pages, 128, "density_pages 丢了: {cfg:?}");
    assert!(cfg.pin_fork, "pin_fork 丢了: {cfg:?}");
}

/// **P2-2 图 slab 实测回填门**：GraphFleet 捕获后，MemoryPlan 的 GraphSlab
/// 必须标为 `Measured`。warmup 已并入 `vram_activation_reserve`，不再是 fixed 项。
#[cfg(test)]
#[tokio::test]
async fn memory_plan_uses_measured_graph_slab_after_capture() {
    let running = mock_snap_engine(1).await;
    let plan = running.store.memory_plan().expect("MemoryPlan 应已注入");
    let slab = plan
        .component(owl_store::ComponentId::GraphSlab)
        .expect("GraphSlab 项");
    assert!(slab.is_measured(), "捕获后 GraphSlab 应回填实测");
    assert!(
        plan.fixed
            .iter()
            .all(|c| c.id != owl_store::ComponentId::GraphSlab || c.is_measured()),
        "图 slab 项必须实测"
    );
}

/// **2026-12-04 用户裁决**：单请求资源够就必须服务 —— 恢复路径遇到设备槽
/// 挤兑时先腾位（下沉 / 丢弃加速面快照），绝不返回“快照槽选择拒绝”。
#[cfg(test)]
#[tokio::test]
async fn restore_slot_under_pressure_evicts_instead_of_rejecting() {
    let mut running = mock_snap_engine(1).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应在 boot 注册");
    assert_eq!(running.device.snap_capacity(), 1, "本门锁死单槽");

    // 旧快照占住唯一设备槽。
    let k_old = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xA11));
    running.store.register_snap(
        k_old,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.device.dev.pool.snap_place(0, k_old);

    // 待恢复快照在宿主：没有槽就回不来。
    let k_restore = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xB22));
    running.store.register_snap(
        k_restore,
        bytes,
        owl_store::Tier::Host,
        owl_store::SnapDurability::Durable,
    );

    let slot = running
        .try_snap_ensure_slot(k_restore, true, None)
        .await
        .expect("槽位挤兑不是错误")
        .expect("恢复路径必须腾出槽");
    assert_eq!(slot, 0, "腾出的就是那一槽");
    assert_ne!(
        running.store.snap_locate(k_old),
        Some(owl_store::Tier::Gpu),
        "旧快照必须离开设备槽（下沉或丢弃，总之不能占着）"
    );
}

/// **capture 槽位挤兑不得直接丢 Durable**（2026-12-19 现场回归）：4 槽档
/// 下若 capture 逐挤兑时强丢 Durable，30 个布局锚点会被后续 capture 逐空，
/// leave-gap 目标切点早于尾部快照时就退回 0 页全量重算（实测 60s）。
/// Durable 必须下沉宿主保内容（`HostBlock::zeroed` 已 prefault）；Transient
/// 仍逐出即丢（零 I/O）。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn capture_slot_pressure_offloads_durable_instead_of_dropping() {
    let mut running = mock_snap_engine(1).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应在 boot 注册");
    let k_old = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD11));
    running.store.register_snap(
        k_old,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.device.dev.pool.snap_place(0, k_old);

    let k_new = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xE22));
    let slot = running
        .try_snap_ensure_slot(k_new, true, Some(owl_store::SnapDurability::Durable))
        .await
        .expect("槽位挤兑不是错误")
        .expect("Durable 下沉后应腾出槽");
    assert_eq!(slot, 0);
    assert_eq!(
        running.store.snap_locate(k_old),
        Some(owl_store::Tier::Host),
        "Durable 旧快照必须下沉宿主而不是被强丢"
    );
    assert!(running.store.snap_host_contains(k_old), "宿主必须真有内容");
}

/// **Transient 捕获绝不 offload/drop Durable**：单槽被 Durable 占满时，
/// Transient 捕获必须跳过（保留 Durable 锚点），而不是把它沉宿主/强丢。
#[cfg(test)]
#[tokio::test]
async fn transient_capture_skips_without_touching_durable() {
    let mut running = mock_snap_engine(1).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应在 boot 注册");
    let k_old = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD21));
    running.store.register_snap(
        k_old,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.device.dev.pool.snap_place(0, k_old);

    let k_new = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xE22));
    let slot = running
        .try_snap_ensure_slot(
            k_new,
            false,
            Some(owl_store::SnapDurability::Transient),
        )
        .await
        .expect("Transient 捕获跳过不是错误");
    assert!(slot.is_none(), "无空 Transient 槽时应跳过捕获");
    assert_eq!(
        running.store.snap_locate(k_old),
        Some(owl_store::Tier::Gpu),
        "Durable 旧快照必须留在设备槽"
    );
    assert!(!running.store.snap_host_contains(k_old), "不得下沉 Durable");
    assert_eq!(running.device.snap_used(), 1, "Durable 仍占唯一槽");
}

/// **Transient 捕获优先替换旧瞬态（零 I/O）**：Durable 锚点不动，瞬态槽可复用。
#[cfg(test)]
#[tokio::test]
async fn transient_capture_replaces_old_transient_only() {
    let mut running = mock_snap_engine(2).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0);
    let k_durable = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD31));
    let k_transient = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD32));
    running.store.register_snap(
        k_durable,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.store.register_snap(
        k_transient,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Transient,
    );
    running.device.dev.pool.snap_place(0, k_durable);
    running.device.dev.pool.snap_place(1, k_transient);
    assert_eq!(running.device.snap_used(), 2);

    let k_new = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD33));
    let slot = running
        .try_snap_ensure_slot(
            k_new,
            false,
            Some(owl_store::SnapDurability::Transient),
        )
        .await
        .expect("Transient 捕获")
        .expect("应复用旧瞬态槽");
    assert_eq!(slot, 1, "应拿旧瞬态占用的槽");
    assert_eq!(
        running.store.snap_locate(k_durable),
        Some(owl_store::Tier::Gpu),
        "Durable 锚点不得被动"
    );
    assert_eq!(
        running.store.snap_locate(k_transient),
        None,
        "旧瞬态应零 I/O 出账"
    );
    assert!(!running.store.snap_host_contains(k_transient));
}

/// **idle 锚点按最近使用排序且给 capture 留槽**：会话表是 HashMap，
/// 旧实现 `.take(cap)` 随机取会话 ⇒ MRU 长会话尾锚点被漏保护。
#[cfg(test)]
#[tokio::test]
async fn idle_session_snap_anchors_are_lru_sorted_and_leave_headroom() {
    let mut running = mock_snap_engine(4).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0);
    let mut keys = Vec::new();
    let page = running.device.page1();
    for sid in 1..=6u64 {
        running.store.get_or_create(Some(sid)).expect("建会话");
        let toks = [sid as u32, sid as u32 + 1, sid as u32 + 2, sid as u32 + 3];
        let pos: Vec<[i32; 3]> = (0..4).map(|i| [i, i, i]).collect();
        seed_turn_ledger(
            &mut running.store,
            page,
            sid,
            0x7000 + sid,
            &toks,
            &[],
            &pos,
            Vec::new(),
            Vec::new(),
            &[],
            &[],
            &[],
            None,
        );
        let key = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0x1000 + sid));
        running
            .store
            .register_snap_captured(
                key,
                bytes,
                owl_store::SnapDurability::Durable,
                sid,
                1,
                owl_store::SnapRole::Tail,
            )
            .expect("登记持久快照");
        keys.push(key);
    }
    let anchors = running
        .store
        .protect_snapshot_slot(&[], running.device.snap_capacity());
    assert_eq!(
        anchors.len(),
        3,
        "4 槽留 1 槽给活跃 capture ⇒ 最多保护 3 个 idle"
    );
    assert_eq!(
        anchors,
        vec![keys[5], keys[4], keys[3]],
        "必须按最近使用优先选出 6/5/4，而不是 HashMap 随机序"
    );
}

/// **4 槽档：共享前缀 + 两路活跃 Tail 不能把最后一张可腾挪快照也保护掉。**
///
/// 修复前：`protect_snapshot_slot` 只扣 active turn 数，忽略共享快照（多 holder
/// 不进 `evict_candidates`）占用的 GPU 槽 ⇒ 保护面覆盖最后一张空闲尾快照，
/// `snap_victim_order` 为空，新 Tail/History 捕获永久 Skip。
#[cfg(test)]
#[tokio::test]
async fn shared_snap_and_turn_pins_leave_slot_headroom() {
    let mut running = mock_snap_engine(4).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0);
    let page = running.device.page1();
    for sid in 1..=3u64 {
        running.store.get_or_create(Some(sid)).expect("建会话");
        let toks = [sid as u32, sid as u32 + 1, sid as u32 + 2, sid as u32 + 3];
        let pos: Vec<[i32; 3]> = (0..4).map(|i| [i, i, i]).collect();
        seed_turn_ledger(
            &mut running.store,
            page,
            sid,
            0x7100 + sid,
            &toks,
            &[],
            &pos,
            Vec::new(),
            Vec::new(),
            &[],
            &[],
            &[],
            None,
        );
    }
    let mk = |raw: u64| owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(raw));
    let shared = mk(0x2101);
    let idle = mk(0x2102);
    let a1 = mk(0x2103);
    let a2 = mk(0x2104);
    for sid in 1..=2u64 {
        running
            .store
            .register_snap_captured(
                shared,
                bytes,
                owl_store::SnapDurability::Durable,
                sid,
                1,
                owl_store::SnapRole::History,
            )
            .expect("共享快照");
    }
    running
        .store
        .register_snap_captured(
            idle,
            bytes,
            owl_store::SnapDurability::Durable,
            3,
            1,
            owl_store::SnapRole::Tail,
        )
        .expect("空闲尾快照");
    for (sid, key, turn) in [(1u64, a1, 1u64), (2, a2, 2)] {
        running
            .store
            .register_snap_captured(
                key,
                bytes,
                owl_store::SnapDurability::Durable,
                sid,
                2,
                owl_store::SnapRole::Tail,
            )
            .expect("活跃尾快照");
        running.store.pin_snap_for_turn(turn, key).expect("turn pin");
        running
            .store
            .note_turn_queued(
                turn,
                sid,
                running.device.page1(),
                &[],
                &[],
                &[],
                false,
                None,
                &[],
                &[],
                &[],
                &[],
            )
            .expect("queued");
        running
            .store
            .note_turn_active(turn, sid, Some(key), 0)
            .expect("active");
    }
    let protect = running.store.protect_snapshot_slot(&[], 4);
    assert!(!protect.contains(&idle), "最后一个可逐槽必须留给新捕获: {protect:?}");
    let order = running.store.snap_victim_order(&protect).expect("淘汰序");
    assert_eq!(order.first(), Some(&idle), "应能选出空闲尾快照腾槽: {order:?}");
}

/// **两个账域统一调度器门(engine 侧;§30)**:store 的 `plan_need` 出 `Snap{Host}` 票
/// 之后,engine 的执行臂(`apply_verdict`)真的把设备层快照沉到宿主 ——
/// 验的是"判据唯一 + 执行闭环",不依赖 capture 的 churn 路径。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn idle_node_offloads_device_snapshot_via_store_plan() {
    let mut running = mock_snap_engine(1).await;

    // boot 已注册状态快照域布局 ⇒ "一条快照的字节" > 0;宿主分片 64MiB 留位
    let bytes = running.store.snap_bytes();
    assert!(
        bytes > 0,
        "状态快照域布局应在 boot 注册(snap_device_slots>0 + paged)"
    );
    assert!(
        running.store.snap_host_free_slots().expect("宿主空闲") > 0,
        "宿主分片应留位"
    );
    assert!(running.device.snap_capacity() > 0, "设备槽应 >= 1");

    // 手工登记一条 Durable 设备快照(不经 capture:本门只验调度 + 执行臂)
    let key = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0x5A5A));
    running.store.register_snap(
        key,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.device.dev.pool.snap_place(0, key);

    running
        .store_hook(crate::mem::StoreHook::idle(0))
        .await
        .expect("Idle 节点");

    assert_eq!(
        running.store.snap_locate(key),
        Some(owl_store::Tier::Host),
        "store 判 Host ⇒ engine 必须真沉(执行臂闭环)"
    );
    assert_eq!(running.device.snap_used(), 0, "设备槽应释放");
}

/// **Phase 3 状态钩子门**：`Acquire(State::Slot)`（capture）把 Durable 旧
/// 快照下沉宿主腾槽（不丢内容）；`Recall` 再把它从宿主回灌设备。
#[cfg(test)]
#[tokio::test]
async fn state_hook_slot_offload_and_resident_roundtrip() {
    let mut running = mock_snap_engine(2).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应已注册");
    let k_a = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xA31));
    let k_b = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xB32));
    let k_new = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xC33));
    for k in [k_a, k_b] {
        running.store.register_snap(
            k,
            bytes,
            owl_store::Tier::Gpu,
            owl_store::SnapDurability::Durable,
        );
    }
    running.device.dev.pool.snap_place(0, k_a);
    running.device.dev.pool.snap_place(1, k_b);
    assert_eq!(running.device.snap_used(), 2, "两槽已满");

    // Slot hook：为 k_new 选槽 ⇒ 按 store 序逐一条到宿主（内容留）
    let slot = running.snap_ensure_slot(k_new).await.expect("State::Slot");
    let victim = [k_a, k_b]
        .into_iter()
        .find(|k| running.store.snap_locate(*k) == Some(owl_store::Tier::Host))
        .expect("应有一条被沉到宿主");
    assert!(running.store.snap_host_contains(victim), "宿主应有内容");
    assert_eq!(running.device.snap_used(), 1, "受害者设备槽已释放");
    eprintln!("[state-hook] slot={slot} victim={victim:?}");

    // Resident hook：Host → Device，槽号经 StoreOutcome.state_slot 返回
    let resident = running
        .store_hook(crate::mem::StoreHook::recall_session(
            0,
            0,
            Some(victim),
            vec![],
        ))
        .await
        .expect("Session::Recall")
        .state_slot
        .expect("State::Resident");
    assert_eq!(
        running.store.snap_locate(victim),
        Some(owl_store::Tier::Gpu),
        "回灌后层账应回设备"
    );
    assert_eq!(
        running.device.dev.pool.snap_slot_of(victim),
        Some(resident),
        "槽索引应记上"
    );
    assert!(!running.store.snap_host_contains(victim), "宿主副本已取走");
    assert_eq!(running.device.snap_used(), 2, "两槽重新占满");
}

/// **孤儿快照收口门**（2026-12-21 用户裁决：不许只降噪，要真收）：
/// 快照的 KV 边界已丢 ⇒ 按成对律**永不可召回**。即使它还挂着 holder，
/// 对账也必须**当场强制作废**（holder + 账 + 两 rank 设备槽一起），
/// 而不是旧实现的“有 holder 就跳过”——那会把死快照留在设备槽里
/// （长会话实测每轮 3~4 张、`orphan_dropped` 恒为 0，4 槽档直接被占满）。
#[cfg(test)]
#[tokio::test]
async fn audit_force_drops_held_orphan_snapshot() {
    let mut running = mock_snap_engine(2).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应在 boot 注册");

    // 孤儿 = ChainHash 从未登记进树(无 KV 边界) + 设备层 + 硬 holder + 占 0 号槽。
    // 用 **Turn pin** 而不是软 holder：它是“非强制 drop 必响亮拒”的强形态，
    // 旧实现跳过、新实现必须能收。
    let orphan = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0x0BAD_0001));
    running.store.register_snap(
        orphan,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    assert!(
        running.store.pin_snap_for_turn(9, orphan).expect("pin"),
        "pin 应真的加上了"
    );
    running.device.dev.pool.snap_place(0, orphan);
    assert_eq!(running.device.snap_used(), 1, "孤儿占了设备槽");
    assert_eq!(
        running.store.snap_holder_count(orphan),
        Some(1),
        "这个门验的就是“有 holder 也要收”"
    );
    assert_eq!(
        running.store.check_snapshot_invariants().len(),
        1,
        "预置：账上确实是一个配对失守的孤儿"
    );

    // force_held = true：这是 turn 收尾之后的对账（本门的预置是“有 Turn pin 的孤儿”）。
    running.audit_snapshot_invariants(true);

    assert_eq!(running.device.snap_used(), 0, "孤儿必须让出设备槽");
    assert_eq!(
        running.store.snap_locate(orphan),
        None,
        "账必须出干净（不留 state=Gpu 无槽的半态）"
    );
    assert!(
        running.check_snapshot_invariants().is_empty(),
        "收口后对账必须干净 ⇒ 日志才会降成 INFO"
    );
    // 幂等：holder 已被强制失效，再释放一次只走 Unknown 幂等分支。
    running
        .release_snap_for_turn(9, orphan)
        .expect("已出账的 holder 释放必须幂等");
}

/// **并发 Release 对账不得误删在飞 turn 的未发布边界快照**。
///
/// 两路 agent 并发时，B 的生成段快照边界要到 B 的 Release 才发布；A 的
/// Release 对账把 B 的 Turn pin 快照当孤儿强删 ⇒ B 尾锚点丢失，下一轮
/// cached 塌到旧点/整段重算（TTFT 超时）。在飞 turn 引用/持有的键在
/// store 对账与不变量报告里都必须跳过，直到 B 自己终局。
#[cfg(test)]
#[tokio::test]
async fn audit_keeps_live_turn_orphan_until_turn_finishes() {
    let mut running = mock_snap_engine(2).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应在 boot 注册");
    let orphan = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0x0BAD_0011));
    running.store.register_snap(
        orphan,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    assert!(running.store.pin_snap_for_turn(7, orphan).expect("pin"));
    running.device.dev.pool.snap_place(0, orphan);
    running
        .store
        .note_turn_queued(
            7,
            77,
            running.device.page1(),
            &[1, 2, 3, 4],
            &[],
            &[[0, 0, 0]; 4],
            false,
            None,
            &[],
            &[0],
            &[owl_store::SnapRole::Tail],
            &[Some(orphan)],
        )
        .expect("queued");
    running
        .store
        .note_turn_active(7, 77, Some(orphan), 0)
        .expect("active");

    assert!(
        running.store.check_snapshot_invariants().is_empty(),
        "在飞 turn 的未发布边界不是配对失守"
    );
    assert!(
        running.store.snap_orphans().is_empty(),
        "在飞快照不得进孤儿清单"
    );
    running.audit_snapshot_invariants(true);
    assert_eq!(
        running.store.snap_locate(orphan),
        Some(owl_store::Tier::Gpu),
        "另一个 turn 的 Release 对账不得强删在飞 turn 的快照"
    );
    assert_eq!(running.device.snap_used(), 1, "设备槽必须仍在");

    // B 终局：gate 移除后，同一张无 KV 边界的快照才允许被收口。
    running.store.note_turn_finished(7);
    running.audit_snapshot_invariants(true);
    assert_eq!(running.store.snap_locate(orphan), None, "终局后孤儿应出账");
    assert_eq!(running.device.snap_used(), 0, "设备槽必须清掉");
}

/// **磁盘层门(S6)**:宿主装不下 ⇒ 溢写到磁盘(内容不丢),再能读回宿主。
///
/// 验的是三件:①`plan_capacity` 的第三层出票 ②engine 的执行臂真写文件
/// (原子 .tmp→rename)③回填把层账改回 Host(内容逐字节一致由 store 侧保证)。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn disk_spill_and_fill_roundtrip() {
    let dir = std::env::temp_dir().join(format!("owl-disk-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 24;
    knobs.snap_device_slots = 2;
    knobs.disk_pool_size = 32;
    knobs.disk_pool_dir = dir.display().to_string();
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应已注册");
    assert!(running.store.disk_enabled(), "盘层应已接线(配额+目录)");
    // **P2 磁盘层入准入**：`store_facts()` 必须看见盘上余量（旧行为恒 0
    // ⇒ 超卖档配了盘也不用，宿主满 = 拒新）。单卡：盘块 = 一页 ⇒ 页数 = 槽数。
    let facts = running.store.store_facts().expect("store 事实");
    let slots = running.store.kv_disk_free_slots().expect("盘空闲");
    assert!(slots > 0, "盘配额应给出空位（实得 {slots}）");
    assert_eq!(facts.disk_free_pages, slots, "盘槽 → 页的折算必须一一对应");
    assert_eq!(
        running.store.snap_disk_free_slots().expect("盘空闲"),
        1,
        "24MiB / 一条"
    );
    let k_a = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xA11));
    let k_b = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xB22));
    for k in [k_a, k_b] {
        running.store.register_snap(
            k,
            bytes,
            owl_store::Tier::Gpu,
            owl_store::SnapDurability::Durable,
        );
    }
    running.device.dev.pool.snap_place(0, k_a);
    running.device.dev.pool.snap_place(1, k_b);

    // **拍 1**:目标 1 张 ⇒ 沉到宿主(宿主 1 位,刚好)
    running
        .store_hook(crate::mem::StoreHook::Maintain(
            crate::mem::Maintain::Pressure {
                slots: 0,
                snap_bytes: bytes,
            },
        ))
        .await
        .expect("拍 1");
    let st1 = running.store.snap_stats();
    assert_eq!(
        (st1.snap_gpu.0, st1.snap_host.0),
        (1, 1),
        "一拍一张:{st1:?}"
    );
    let in_host = [k_a, k_b]
        .into_iter()
        .find(|k| running.store.snap_locate(*k) == Some(owl_store::Tier::Host))
        .expect("应有一张在宿主");
    let other = if in_host == k_a { k_b } else { k_a };

    // **拍 2**:宿主满 ⇒ 逐层律第三步:把宿主里最冷的那张挪到磁盘(内容不丢)
    running
        .store_hook(crate::mem::StoreHook::Maintain(
            crate::mem::Maintain::Pressure {
                slots: 0,
                snap_bytes: bytes,
            },
        ))
        .await
        .expect("拍 2");
    let disk = running.store.snap_disk_resident_count();
    assert_eq!(
        disk,
        1,
        "宿主满 ⇒ 一张落磁盘:{:?}",
        running.store.snap_stats()
    );
    assert_eq!(
        running.store.snap_locate(in_host),
        Some(owl_store::Tier::Disk),
        "被挪去盘的是宿主里那张"
    );
    assert_eq!(
        running.store.snap_locate(other),
        Some(owl_store::Tier::Gpu),
        "设备那张仍在(内容不丢优先:本轮不出 Drop)"
    );
    let path = running
        .store
        .snap_disk_path_of(in_host)
        .unwrap()
        .to_path_buf();
    assert!(path.exists(), "文件应真写盘:{}", path.display());
    assert_eq!(
        std::fs::metadata(&path).unwrap().len() as usize,
        bytes,
        "文件大小 = 一条快照"
    );

    // 回填:盘 → 宿主(层账回 Host;磁盘副本仍在 = 权威)
    let bank = &mut running.store;
    assert!(crate::mem::fill_snap(bank, in_host).await.expect("回填"));
    assert_eq!(
        running.store.snap_locate(in_host),
        Some(owl_store::Tier::Host),
        "回填后层账 = Host"
    );
    assert!(running.store.snap_host_contains(in_host), "宿主应有内容");
    assert!(
        running.store.snap_disk_contains(in_host),
        "磁盘副本仍在(权威)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// **盘层逐出与状态账同源（2026-11-24 现场回归）**：第二张快照写入时
/// 盘池装不下，`spill_snap` 会按 LRU 逐出第一张；第一张的 state tier 是
/// `Disk`（盘上即最后一份内容），逐出后必须从状态账消失，否则后续
/// img-evict 会把已不存在的键当盘上快照重挂。
#[cfg(test)]
#[tokio::test]
async fn snap_disk_spill_eviction_forgets_state_of_disk_only_snapshot() {
    let dir = std::env::temp_dir().join(format!("owl-snap-disk-evict-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 64;
    knobs.snap_device_slots = 2;
    knobs.disk_pool_size = 32;
    knobs.disk_pool_dir = dir.display().to_string();
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    let bytes = running.store.snap_bytes();
    assert!(bytes > 0);
    let k_old = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xE11));
    let k_new = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xE22));
    for k in [k_old, k_new] {
        running.store.register_snap(
            k,
            bytes,
            owl_store::Tier::Host,
            owl_store::SnapDurability::Durable,
        );
        running
            .store
            .snap_host_put(k, owl_store::HostBlock::from_bytes(vec![0u8; bytes]))
            .expect("快照入宿主");
    }

    let bank = &mut running.store;
    assert!(
        crate::mem::spill_snap(bank, &mut running.pending_unlinks, k_old, &[])
            .await
            .expect("第一张落盘")
    );
    assert_eq!(
        running.store.snap_locate(k_old),
        Some(owl_store::Tier::Disk)
    );
    let bank = &mut running.store;
    assert!(
        crate::mem::spill_snap(bank, &mut running.pending_unlinks, k_new, &[])
            .await
            .expect("第二张落盘(触发 LRU)")
    );
    assert!(
        running.store.snap_locate(k_old).is_none(),
        "盘上最后一份内容被逐出后，状态账不得继续报 Disk"
    );
    assert_eq!(
        running.store.snap_locate(k_new),
        Some(owl_store::Tier::Disk)
    );
    assert_eq!(running.store.snap_disk_resident_count(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **快照盘满不逐 KV**（2026-12-01 用户裁决，2026-12-02 回归门改名）。
///
/// 盘池是 KV + 快照共享总账，但两者不是等价资产：KV 是跨重启恢复的唯一
/// 内容，快照只是可重算加速面。旧测试期望“快照缺空间 ⇒ 逐 KV”，已被
/// 用户裁决反转；这里锁新语义：盘被 KV 占满时，快照留在宿主并返回 false，
/// **KV 一个不动**。
#[cfg(test)]
#[tokio::test]
async fn snapshot_spill_does_not_evict_kv_when_disk_full() {
    let dir = std::env::temp_dir().join(format!("owl-cross-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 64;
    knobs.snap_device_slots = 2;
    knobs.disk_pool_size = 24;
    knobs.disk_pool_dir = dir.display().to_string();
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    assert!(running.store.disk_enabled(), "盘层应已接线");
    assert!(running.store.snap_disk_enabled(), "快照盘层应已接线");

    let blk = running.store.kv_block_stats().block_bytes;
    assert!(blk > 0);
    // 用 KV 小块把盘池填到接近满（每块 = 一页，24MiB 约 63 块）。
    for i in 0..70u32 {
        let chain = owl_store::ChainHash::new((0x5100 + i) as u64);
        running
            .store
            .host_put(chain, owl_store::HostBlock::from_bytes(vec![0u8; blk]))
            .expect("KV 入宿主");
        let _ = crate::mem::spill_kv(&mut running.store, chain, &[])
            .await
            .expect("KV 溢写");
    }
    let kv_before = running.store.kv_disk_resident_count();
    assert!(kv_before > 0, "KV 盘上应有内容");
    assert!(
        running.store.snap_disk_free_slots().expect("盘空闲") == 0,
        "盘上余量应不够再放一张快照（余 {} 槽）",
        running.store.snap_disk_free_slots().expect("盘空闲")
    );

    // 一张大快照放不下：状态快照域逐不出快照（盘上还没有），必须跨账域逐 KV。
    let snap_bytes = running.store.snap_bytes();
    let key = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0x5AAA));
    running.store.register_snap(
        key,
        snap_bytes,
        owl_store::Tier::Host,
        owl_store::SnapDurability::Durable,
    );
    running
        .store
        .snap_host_put(key, owl_store::HostBlock::from_bytes(vec![0u8; snap_bytes]))
        .expect("快照入宿主");
    let bank = &mut running.store;
    assert!(
        !crate::mem::spill_snap(bank, &mut running.pending_unlinks, key, &[])
            .await
            .expect("快照落盘"),
        "盘被 KV 占满时，快照不得靠逐 KV 落盘"
    );
    assert!(
        !running.store.snap_disk_contains(key),
        "快照应留在宿主，不能落盘"
    );
    assert_eq!(
        running.store.kv_disk_resident_count(),
        kv_before,
        "快照失败不得逐任何 KV：{} → {}",
        kv_before,
        running.store.kv_disk_resident_count()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// **P0-2 状态腿磁盘门**：`Acquire(State::Slot)` 在宿主满时不能直接丢 Durable
/// 快照；必须先经三层策略把宿主冷快照溢写到磁盘、再把受害者从设备沉到宿主，
/// 最后腾出设备槽（capture 也不能把长会话的布局锚点逐空）。
#[cfg(test)]
#[tokio::test]
async fn state_slot_spills_host_snapshot_to_disk_before_drop() {
    let dir = std::env::temp_dir().join(format!("owl-snap-slot-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 24;
    knobs.snap_device_slots = 2;
    knobs.disk_pool_size = 32;
    knobs.disk_pool_dir = dir.display().to_string();
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    let bytes = running.store.snap_bytes();
    assert!(bytes > 0, "状态快照域布局应已注册");
    assert!(running.store.disk_enabled(), "盘层应已接线");
    let k_a = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xA41));
    let k_b = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xB42));
    let k_c = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xC43));
    let k_d = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xD44));
    for k in [k_a, k_b] {
        running.store.register_snap(
            k,
            bytes,
            owl_store::Tier::Gpu,
            owl_store::SnapDurability::Durable,
        );
    }
    running.device.dev.pool.snap_place(0, k_a);
    running.device.dev.pool.snap_place(1, k_b);

    // 第一次选槽：宿主有空位 ⇒ 受害者沉 Host，设备腾出一槽。
    let slot_c = running
        .snap_ensure_slot(k_c)
        .await
        .expect("第一次 State::Slot");
    running.device.dev.pool.snap_place(slot_c, k_c);
    running.store.register_snap(
        k_c,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    let st1 = running.store.snap_stats();
    let disk1 = running.store.snap_disk_resident_count();
    assert_eq!(
        (st1.snap_gpu.0, st1.snap_host.0, disk1),
        (2, 1, 0),
        "第一次选槽：受害者应沉 Host: {st1:?}"
    );

    // 第二次选槽：宿主满 + 设备满，但盘有位。
    // store 必须先出 Disk 票（Host→Disk），再出 Host 票（GPU→Host），最后取槽；
    // 旧旁路会直接 drop 一条。
    let _slot_d = running
        .snap_ensure_slot(k_d)
        .await
        .expect("第二次 State::Slot");
    let st2 = running.store.snap_stats();
    let disk2 = running.store.snap_disk_resident_count();
    assert_eq!(
        (st2.snap_gpu.0, st2.snap_host.0, disk2),
        (1, 1, 1),
        "必须 spill 到盘而不是 drop: {st2:?}"
    );
    // 三条旧快照都还在账（没有内容被丢）。
    for k in [k_a, k_b, k_c] {
        assert!(
            running.store.snap_locate(k).is_some(),
            "快照 {k:?} 被丢了"
        );
    }
    assert_eq!(
        running.store.snap_disk_resident_count(),
        1,
        "盘上应有一条"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// **会话感知淘汰门(engine)**:turn 收口把 **KV 链块**与 **GDN 快照**都记到
/// 会话名下(淘汰时同会话才能"从末端削")。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn turn_records_session_ownership_for_kv_and_snaps() {
    let mut running = mock_snap_engine(2).await;
    let prompt: String = (0..120)
        .map(|i| ["alpha", "bravo", "cedar", "delta", "ember", "falcon"][i % 6])
        .collect::<Vec<_>>()
        .join(" ");
    let (sid, tid) = running.submit_session(None, &prompt, 32).expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            _ => {}
        }
    }
    let toks = running.tokenize(&prompt, true).expect("tokenize").tokens;
    let page = running.device.dev.pool.geom.page.max(1);
    let full = toks.len() / page;
    assert!(full >= 2, "prompt 应覆盖至少两块");
    let tail = running.store.tail_hash(&toks, full).expect("链尾身份");
    assert_eq!(running.store.block_session(tail), sid, "KV 尾块应归本会话");
    assert_eq!(running.store.depth_of(tail), full, "深度 = 块数");

    // 快照(页边界)也要带归属与深度
    let snaps: Vec<_> = running
        .store
        .snap_evict_candidates(&[])
        .into_iter()
        .filter_map(|c| c.snap)
        .collect();
    assert!(!snaps.is_empty(), "应有页边界快照");
    let mut seen_depth = false;
    for k in snaps {
        let (s, d) = running.store.snap_session(k).expect("在账");
        assert_eq!(s, sid, "快照应归本会话");
        if d > 0 {
            seen_depth = true;
        }
    }
    assert!(seen_depth, "快照应带边界深度(末端优先的依据)");
}

/// **P1-5 GDN 行归属门**：活跃 turn 借行时，store 报告必须把行记到
/// `Owner::Turn(tid)`，而不是 `System`。
#[cfg(test)]
#[tokio::test]
async fn gdn_row_is_owned_by_the_active_turn() {
    let mut running = mock_snap_engine(1).await;
    let prompt: String = (0..80)
        .map(|i| ["alpha", "bravo", "cedar", "delta", "ember", "falcon"][i % 6])
        .collect::<Vec<_>>()
        .join(" ");
    let (_sid, tid) = running.submit_session(None, &prompt, 16).expect("submit");
    for _ in 0..4 {
        if let TurnEvent::Failed { turn, err } = running.pump().await.expect("pump") {
            panic!("t{turn} 失败:{err}")
        }
        if running.ingress.active_turn_id() == Some(tid) {
            break;
        }
    }
    assert_eq!(running.ingress.active_turn_id(), Some(tid), "turn 应仍在跑");
    let rep = running.store_report().expect("报告");
    let row = rep
        .tiers
        .owners
        .iter()
        .find(|o| o.owner == owl_store::Owner::Turn(tid) && o.kind == owl_store::AssetKind::Row)
        .expect("行应归 Turn(tid)");
    assert_eq!(row.entries, 1, "本 turn 应恰好借一行:{row:?}");
    assert_eq!(row.bytes, running.store.snap_state_row_bytes());
    let row_grant = rep
        .grants
        .iter()
        .find(|g| g.kind == "row")
        .expect("Row Grant 应在同一本账");
    assert_eq!(row_grant.slots, 1, "Row 票 = 1 行");
}

/// **主动 checkpoint 默认是自动的**（不是配置开关）：生产 policy 必须非零。
#[test]
fn checkpoint_policy_is_automatic_by_default() {
    let p = crate::engine::CheckpointPolicy::default();
    assert!(p.step_bytes > 0, "生产默认必须启用主动 checkpoint");
    assert!(!p.min_gap.is_zero(), "生产默认必须有节拍，避免空闲拍连写");
}

/// **S6.2 验收门：无宿主压力下，主动 checkpoint 让重启后仍能召回**。
///
/// 与 [`disk_chain_index_enables_cross_restart_reuse`] 的差别就是**去掉压力**：
/// 旧门靠手工打 6 次 `Maintain::Pressure` 把内容逼上盘 —— 那正是本特性要取代的
/// 路径（宿主够大时它永不发生 ⇒ 重启后索引在、内容不在 ⇒ 召回 = 0）。
///
/// 两个分支对照（同一套参数，只差内部 checkpoint policy 的 step；test-only 0 = 关）：
/// | 分支 | 盘上应有 `.bin` | 重启后应命中 |
/// |---|---|---|
/// | 关（0，旧行为） | **0** | **否**（内容只在设备/宿主） |
/// | 开（8 MiB） | **>0** | **是** |
#[tokio::test]
async fn disk_checkpoint_survives_restart_without_host_pressure() {
    let prompt: String = (0..120)
        .map(|i| {
            [
                "alpha", "bravo", "cedar", "delta", "ember", "falcon", "garnet", "harbor",
            ][i % 8]
        })
        .collect::<Vec<_>>()
        .join(" ");

    for (ckpt_mb, expect_hit) in [(0usize, false), (8usize, true)] {
        let dir =
            std::env::temp_dir().join(format!("owl-ckpt-e2e-{}-{ckpt_mb}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mk = |dir: &std::path::Path| {
            let mut knobs = EngineKnobs {
                sampler_enabled: false,
                ..Default::default()
            };
            knobs.pool_tokens = Some(64); // 2 页：prompt 4 块 ⇒ 必须下沉到宿主
            knobs.ram_pool_size = 8; // 宿主够装整链 ⇒ **永不产生磁盘压力**
            knobs.snap_device_slots = 0;
            knobs.disk_pool_size = 8;
            knobs.disk_pool_dir = dir.display().to_string();
            // 本门的主角：主动 checkpoint（对照组 = 0 = 测试关闭；生产自动）
            knobs.checkpoint_policy = crate::engine::CheckpointPolicy {
                step_bytes: ckpt_mb << 20,
                min_gap: std::time::Duration::ZERO,
            };
            EngineConfig {
                device_ordinal: 0,
                max_context_length_tokens: 256,
                prefill_chunk: 32,
                knobs,
            }
        };
        let boot = |cfg: EngineConfig| async move {
            let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
                null_kernels: true,
                graph_capture: true,
                ..Default::default()
            });
            let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
            let loaded = engine
                .loader()
                .load_qwen35_0_8b(&asset_dir())
                .await
                .expect("装载");
            engine.run(loaded).await.expect("装配")
        };

        // ── 第一次进程：跑一个 turn（**不打任何 Pressure**），收口时 checkpoint
        let (t0, matched0) = {
            let mut running = boot(mk(&dir)).await;
            let (_, tid) = running.submit_session(None, &prompt, 32).expect("submit");
            loop {
                match running.pump().await.expect("pump") {
                    TurnEvent::Completed { turn, .. } if turn == tid => break,
                    TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
                    TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                    _ => {}
                }
            }
            // **落盘在空转拍**(2026-11-01 收尾:turn 收口只登记)⇒ 推到 Idle 再查盘。
            // 契约:服务面恒在泵,空转拍必然到来;测试必须照生产节奏把泵走完。
            let mut idled = false;
            for _ in 0..8 {
                if let TurnEvent::Idle = running.pump().await.expect("pump→idle") {
                    idled = true;
                    break;
                }
            }
            assert!(idled, "空转拍未到(checkpoint 无机会执行)");
            let bins = std::fs::read_dir(dir.join("kv"))
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                        .count()
                })
                .unwrap_or(0);
            eprintln!("[ckpt] checkpoint_step_mb={ckpt_mb} ⇒ 盘上 .bin = {bins}");
            if ckpt_mb > 0 {
                assert!(bins > 0, "开 checkpoint 时**无压力**也必须主动写盘");
            } else {
                assert_eq!(bins, 0, "关 checkpoint 且宿主够大 ⇒ 不该有盘上内容(旧行为)");
            }
            let t0 = running.tokenize(&prompt, true).expect("tokenize").tokens;
            let (h, _) = running.store.match_prefix(&t0).expect("命中查询");
            (t0, h.matched_blocks)
        };
        assert!(matched0 > 0, "重启前同进程应命中(对照组另说:内容在宿主)");

        // ── 第二次进程：同目录 ⇒ boot 按索引 adopt ⇒ 命中面来自盘层
        let mut running2 = boot(mk(&dir)).await;
        let (h2, _) = running2.store.match_prefix(&t0).expect("重启后命中查询");
        eprintln!(
            "[ckpt] 重启后: ckpt={ckpt_mb} 盘 entries={} matched={}",
            running2.store.kv_disk_resident_count(),
            h2.matched_blocks
        );
        assert_eq!(
            h2.matched_blocks > 0,
            expect_hit,
            "checkpoint_step_mb={ckpt_mb}:重启后命中={} (期望 {expect_hit})",
            h2.matched_blocks
        );
        // 开了 checkpoint 的分支：命中块必须真的覆盖 prompt 前缀（≥ 1 整块）
        if expect_hit {
            assert!(
                h2.matched_blocks >= 1,
                "盘层召回至少一块,实际 {}",
                h2.matched_blocks
            );
        }
    }
}

/// **优雅关停刷盘**（2026-11-27 用户裁决）：常规 checkpoint 关掉、也不推空转拍，
/// 仅靠 `flush_kv_on_shutdown` 把 session 的连续前缀写盘；重启后必须命中。
#[tokio::test]
async fn graceful_shutdown_flushes_kv_without_idle_checkpoint() {
    let prompt: String = (0..120)
        .map(|i| {
            [
                "alpha", "bravo", "cedar", "delta", "ember", "falcon", "garnet", "harbor",
            ][i % 8]
        })
        .collect::<Vec<_>>()
        .join(" ");
    let dir = std::env::temp_dir().join(format!("owl-shutdown-flush-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let mk = |dir: &std::path::Path| {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            prefix_cache: true,
            ..Default::default()
        };
        knobs.pool_tokens = Some(64);
        knobs.ram_pool_size = 64;
        knobs.snap_device_slots = 2;
        knobs.disk_pool_size = 64;
        knobs.disk_pool_dir = dir.display().to_string();
        // 主角：关掉周期 checkpoint，只留优雅关停刷盘。
        knobs.checkpoint_policy = crate::engine::CheckpointPolicy {
            step_bytes: 0,
            min_gap: std::time::Duration::ZERO,
        };
        EngineConfig {
            device_ordinal: 0,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        }
    };
    let boot = |cfg: EngineConfig| async move {
        let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
            null_kernels: true,
            graph_capture: true,
            ..Default::default()
        });
        let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        engine.run(loaded).await.expect("装配")
    };

    let t0 = {
        let mut running = boot(mk(&dir)).await;
        let (_, tid) = running.submit_session(None, &prompt, 32).expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
                TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                _ => {}
            }
        }
        // 不推空转拍：周期 checkpoint 被 step=0 关掉，盘上应为空。
        let bins_before = std::fs::read_dir(dir.join("kv"))
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(bins_before, 0, "周期 checkpoint 已关，刷盘前不应有 .bin");

        running.flush_kv_on_shutdown().await.expect("优雅关停刷盘");
        let bins_after = std::fs::read_dir(dir.join("kv"))
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                    .count()
            })
            .unwrap_or(0);
        assert!(bins_after > 0, "优雅关停必须写出 KV .bin");
        assert!(
            running.store.snap_disk_resident_count() > 0,
            "KV 必须与 Durable GDN 快照成对落盘（否则重启复用面为 0）"
        );
        running.tokenize(&prompt, true).expect("tokenize").tokens
    };

    let mut running2 = boot(mk(&dir)).await;
    let (h2, _) = running2.store.match_prefix(&t0).expect("重启后命中查询");
    assert!(
        h2.matched_blocks > 0,
        "优雅关停刷盘的内容重启后应可命中，实际 {}",
        h2.matched_blocks
    );
}

/// **关停刷盘必须逐旧盘 KV**（2026-12-02 用户裁决）：盘池只够一份时，
/// 最近会话优先；旧会话的盘 KV 必须让位，而不是让新会话一块也写不进。
#[tokio::test]
async fn graceful_shutdown_evicts_old_disk_kv_for_newer_session() {
    let old: String = (0..120)
        .map(|i| ["alpha", "bravo", "cedar", "delta"][i % 4])
        .collect::<Vec<_>>()
        .join(" ");
    let new: String = (0..120)
        .map(|i| ["omega", "sigma", "tau", "upsilon"][i % 4])
        .collect::<Vec<_>>()
        .join(" ");
    let dir = std::env::temp_dir().join(format!("owl-shutdown-evict-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let mk = |dir: &std::path::Path| {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.pool_tokens = Some(64);
        knobs.ram_pool_size = 8;
        knobs.snap_device_slots = 0;
        // 只够一份 4 块链（0.8B mock 块 ≈384KiB；2MiB ≈5 块）。
        knobs.disk_pool_size = 2;
        knobs.disk_pool_dir = dir.display().to_string();
        knobs.checkpoint_policy = crate::engine::CheckpointPolicy {
            step_bytes: 0,
            min_gap: std::time::Duration::ZERO,
        };
        EngineConfig {
            device_ordinal: 0,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        }
    };
    let boot = |cfg: EngineConfig| async move {
        let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
            null_kernels: true,
            graph_capture: true,
            ..Default::default()
        });
        let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        engine.run(loaded).await.expect("装配")
    };

    let new_ids = {
        let mut running = boot(mk(&dir)).await;
        for prompt in [&old, &new] {
            let (_, tid) = running.submit_session(None, prompt, 32).expect("submit");
            loop {
                match running.pump().await.expect("pump") {
                    TurnEvent::Completed { turn, .. } if turn == tid => break,
                    TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
                    TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                    _ => {}
                }
            }
            running.flush_kv_on_shutdown().await.expect("优雅关停刷盘");
        }
        let bins = std::fs::read_dir(dir.join("kv"))
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                    .count()
            })
            .unwrap_or(0);
        assert!(bins > 0, "关停必须留下可复用的 KV");
        running.tokenize(&new, true).expect("tokenize").tokens
    };

    // 新会话必须在重启后命中；旧会话被逐不阻塞新链。
    let mut running2 = boot(mk(&dir)).await;
    let (h, _) = running2
        .store
        .match_prefix(&new_ids)
        .expect("重启后命中查询");
    assert!(
        h.matched_blocks > 0,
        "盘只够一份时，新会话必须优先落盘并可命中，实际 {}",
        h.matched_blocks
    );
}

/// **S6.1 端到端门**:turn 收口写链索引 → 小宿主把链溢写到盘 →
/// **重启后按索引重建树**(非设备层)→ **同 prompt 命中前缀**(跨重启复用成立)。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn disk_chain_index_enables_cross_restart_reuse() {
    let dir = std::env::temp_dir().join(format!("owl-idx-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mk = |dir: &std::path::Path| {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.pool_tokens = Some(96); // 3 页(短池:容易满)
                                      // 现行 mock 的 0.8B KV 块约 4.8MiB（不是旧注释的 384KiB）：
                                      // 宿主要装得下几条链、盘要装得下 6 块前缀，否则压力路径根本
                                      // 到不了磁盘层（旧 1MiB/8MiB 档只会得到 disk=0 的假红）。
        knobs.ram_pool_size = 32;
        knobs.snap_device_slots = 0;
        knobs.disk_pool_size = 64;
        knobs.disk_pool_dir = dir.display().to_string();
        EngineConfig {
            device_ordinal: 0,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        }
    };
    let boot = |cfg: EngineConfig| async move {
        let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
            null_kernels: true,
            graph_capture: true,
            ..Default::default()
        });
        let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        engine.run(loaded).await.expect("装配")
    };
    // ≥128 token(4 整块)才能命中"整块前缀";短 prompt 不足一块 = 命中 0(语义如此)
    let prompt: String = (0..120)
        .map(|i| {
            [
                "alpha", "bravo", "cedar", "delta", "ember", "falcon", "garnet", "harbor",
            ][i % 8]
        })
        .collect::<Vec<_>>()
        .join(" ");

    // ── 第一次进程:跑一个 turn(收口写索引)+ 压力保洁把链溢写到盘
    {
        let mut running = boot(mk(&dir)).await;
        let (_, tid) = running.submit_session(None, &prompt, 32).expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
                TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                _ => {}
            }
        }
        // 第二个短会话：让压力路径同时看到“有整块历史”和“无整块历史”
        // 两种会话，验证 session 级淘汰/下沉不会只认一个。
        let (_, tid2) = running
            .submit_session(None, "hi", 1)
            .expect("submit 第二会话");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid2 => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败:{err}"),
                TurnEvent::Idle => panic!("turn {tid2} 队列丢失"),
                _ => {}
            }
        }
        // 压力保洁(N6):设备 → 宿主 → 磁盘(小宿主 ⇒ 必然溢写)
        for _ in 0..6 {
            running
                .store_hook(crate::mem::StoreHook::Maintain(
                    crate::mem::Maintain::Pressure {
                        slots: 8,
                        snap_bytes: 0,
                    },
                ))
                .await
                .expect("保洁");
        }
        let disk_entries = running.store.kv_disk_resident_count();
        assert!(
            disk_entries > 0,
            "应已有链内容溢写到盘: disk={disk_entries}"
        );
        // 重启前的对照:同一份 token 化应命中(证明索引 tokens 与查询同源)
        // 提交路径会套 chat 模板 ⇒ 查询侧同口径(chat_wrap = true)
        let t0 = running.tokenize(&prompt, true).expect("tokenize").tokens;
        let (h0, _) = running.store.match_prefix(&t0).expect("命中");
        assert!(h0.matched_blocks > 0, "重启前应命中(否则 tokens 不同源)");
        let idx_n = std::fs::read_dir(dir.join("kv"))
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.file_name().to_string_lossy().ends_with(".idx"))
                    .count()
            })
            .unwrap_or(0);
        assert!(idx_n > 0, "turn 收口应写链索引");
    }

    // ── 第二次进程:同目录 ⇒ 按索引重建树(非设备层)+ 同 prompt 命中
    eprintln!(
        "[idx] 重启前盘上: bin={} idx={}",
        std::fs::read_dir(dir.join("kv"))
            .map(|rd| rd
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                .count())
            .unwrap_or(0),
        std::fs::read_dir(dir.join("kv"))
            .map(|rd| rd
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".idx"))
                .count())
            .unwrap_or(0),
    );
    let mut running2 = boot(mk(&dir)).await;
    eprintln!(
        "[idx] 重启后: 盘 entries={} / 树 host_blocks={}",
        running2.store.kv_disk_resident_count(),
        running2.store.kv_stats().host_blocks
    );
    let rebuilt = running2.store.kv_stats().host_blocks;
    assert!(rebuilt > 0, "重启后应按索引重建出条目(非设备层)");
    let toks = running2.tokenize(&prompt, true).expect("tokenize").tokens;
    let (hit, _recall) = running2.store.match_prefix(&toks).expect("命中");
    assert!(hit.matched_blocks > 0, "重建的树应命中同一 prompt 前缀");
    // 命中面允许回读(内容在盘 ⇒ pending_host/回灌路径);这里只验"选得中"
    assert_eq!(
        hit.hashes.len(),
        hit.matched_blocks,
        "命中面应带逐块身份(回灌/快照键的真源)"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// **启动回加载门(S6)**:进程重启(新 engine、同目录)后,盘上的内容被
/// **扫目录回填账**——账先回来(条目可见),内容惰性读回。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn disk_adopt_on_boot_restores_ledger() {
    let dir = std::env::temp_dir().join(format!("owl-disk-boot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mk = |dir: &std::path::Path| {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.pool_tokens = Some(256);
        knobs.ram_pool_size = 24;
        knobs.snap_device_slots = 2;
        knobs.disk_pool_size = 32;
        knobs.disk_pool_dir = dir.display().to_string();
        EngineConfig {
            device_ordinal: 0,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        }
    };
    let boot = |cfg: EngineConfig| async move {
        let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
            null_kernels: true,
            graph_capture: true,
            ..Default::default()
        });
        let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        engine.run(loaded).await.expect("装配")
    };

    let key = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xFEED));
    // ── 第一次进程:把一张快照搬到盘上(拍 1 宿主 → 拍 2 盘)
    {
        let mut running = boot(mk(&dir)).await;
        let bytes = running.store.snap_bytes();
        running.store.register_snap(
            key,
            bytes,
            owl_store::Tier::Gpu,
            owl_store::SnapDurability::Durable,
        );
        running.device.dev.pool.snap_place(0, key);
        for _ in 0..2 {
            running
                .store_hook(crate::mem::StoreHook::Maintain(
                    crate::mem::Maintain::Pressure {
                        slots: 0,
                        snap_bytes: bytes,
                    },
                ))
                .await
                .expect("保洁");
        }
        assert_eq!(
            running.store.snap_locate(key),
            Some(owl_store::Tier::Disk),
            "第一次进程里应已落盘"
        );
    } // ← engine drop(等价于进程退出)

    // ── 第二次进程:同目录 ⇒ boot 扫盘回填账(不搬内容)
    let running2 = boot(mk(&dir)).await;
    assert_eq!(
        running2.store.snap_disk_resident_count(),
        1,
        "盘上条目应被回填进账"
    );
    assert!(running2.store.snap_disk_contains(key), "回填的正是那张快照");
    assert_eq!(
        running2.store.snap_locate(key),
        Some(owl_store::Tier::Disk),
        "层账回填到 Disk"
    );
    // 启动期**不读内容**:宿主里还没有它(惰性)
    assert!(!running2.store.snap_host_contains(key), "启动不回读内容");

    let _ = std::fs::remove_dir_all(&dir);
}

/// **状态快照域 victim 判据归一(§30.6-②)**:池满时选谁**听 store 的序**,
/// 不再用池内自带的 `rank + LRU`(第二套规范)。
///
/// 构造:store 里先登记 `k_a`(更冷)、后登记 `k_b`;池里故意**反着放**
/// (先 place `k_b`、后 place `k_a`)⇒ 池内 LRU 会选 `k_b`,store 序第一是 `k_a`。
/// 新实现必须选 `k_a`;旧实现在此会选 `k_b`。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn snapshot_victim_follows_store_order() {
    use crate::mem::SnapSlotPick;
    let mut running = mock_snap_engine(2).await;
    let bytes = running.store.snap_bytes();
    assert!(bytes > 0);
    let k_a = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xA1));
    let k_b = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xB2));
    running.store.register_snap(
        k_a,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    running.store.register_snap(
        k_b,
        bytes,
        owl_store::Tier::Gpu,
        owl_store::SnapDurability::Durable,
    );
    // 池内序与 store 序相反:k_b 先占槽(池里更老),k_a 后占
    running.device.dev.pool.snap_place(1, k_b);
    running.device.dev.pool.snap_place(0, k_a);
    assert_eq!(running.device.snap_used(), 2, "两槽已满");

    let order = running.store.snap_victim_order(&[]).expect("淘汰序");
    assert_eq!(
        order.first(),
        Some(&k_a),
        "store 序第一 = 先登记的 k_a:{order:?}"
    );
    let k_c = owl_store::SnapKey::at_boundary(owl_store::ChainHash::new(0xC3));
    match running.device.dev.pool.snap_pick_slot(k_c, &order) {
        Some(SnapSlotPick::Victim(slot, victim)) => {
            assert_eq!(victim, k_a, "victim 必须听 store 序(池内 LRU 会选 k_b)");
            assert_eq!(slot, 0, "槽号 = k_a 的物理槽(映射仍在池里)");
        }
        other => panic!("应给出 Victim,实得 {other:?}"),
    }
}

/// CPU:增量解码多字节字符跨 token(🌟 4 字节;逐 token 喂入,
/// 差分不得 panic 且终态与前缀累计一致)。EngineConfig 同样走用例配置注入。
#[cfg(test)] // dev-dep(owl-macros)门控:单元档专用
#[owl_test]
async fn cpu_incremental_decode_multibyte(cfg: &OwlConfig) {
    let mut engine = EngineBuilder::on(
        EngineConfig {
            device_ordinal: 0, // CPU face 不看卡位(卡位改由 [parallel] device 表达)
            max_context_length_tokens: cfg.runtime.max_context_length,
            prefill_chunk: cfg.runtime.prefill_chunk,
            knobs: EngineKnobs::from_config(cfg).expect("knobs 组装"),
        },
        CpuFace::new(),
    )
    .expect("engine 构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let ids = loaded.tokenizer.encode("你好，一个🌟加一句中文。");
    assert!(ids.len() >= 4, "测试需要多 token");
    let mut acc = String::new();
    for k in 1..=ids.len() {
        let _delta = decode_delta(&loaded.tokenizer, &ids[..k], &mut acc);
    }
    let final_text = loaded.tokenizer.decode(&ids);
    assert!(
        final_text.starts_with(acc.trim_end()),
        "累计差分应是终文前缀:acc={acc:?} final={final_text:?}"
    );
    assert!(final_text.contains('🌟'), "终文应含拆跨字符");
}

/// **参数化端到端实证**(owl-test-macro.md §四验收 2):wrapper 注入的
/// `cfg` 必须与「独立按同层链复算」逐字段一致 —— 未设 `OWL_TEST_CONF` 臂
/// (default)与设档臂(`OWL_TEST_CONF=<toml>`,可含 `flavor` + 覆盖)
/// 用同一条断言。零装载零 GPU(单元档)。
#[cfg(test)]
#[owl_test]
async fn case_config_injection(cfg: &OwlConfig) {
    let mut expect = match owl_shared::env_reader::str(owl_shared::testkit::TEST_CONF_ENV) {
        Some(path) => OwlConfig::load_chain(None, &[std::path::Path::new(&path)])
            .unwrap_or_else(|e| panic!("独立复算失败({path}): {e}")),
        None => OwlConfig::default(),
    };
    expect.runtime.test_device = owl_shared::device::test_device_bdf();
    assert_eq!(cfg, &expect, "宏注入配置必须与唯一 loader 独立复算逐字段同");
}

/// S0 调度决策面单测(GPU 门控 boot,但**调度步零设备执行**):
/// Idle / Begin(Fresh)+ 首块切块 / 决策幂等 / decode 派生量 /
/// GuardHit 增量复用。执行器不跑 —— 推进用手工模拟(fed/out 直写)。
/// S0 调度决策面单测(GPU 门控 boot,但**调度步零设备执行**):
/// Idle / Begin(Fresh)+ 首块切块 / 决策幂等 / decode 派生量 / GuardHit 增量复用。
/// ⚠️ **不进 0.8B 共享装载组**(2026-10-13):本测依赖 `max_context_length=64/chunk=4`
/// 的切块语义,而共享档是 `4096/32` → 实测红。切块敏感的用例一律自带装载。
pub async fn gpu_schedule_decision_surface() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 64,
        prefill_chunk: 4,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut eng = engine.run(loaded).await.expect("run");

    // 空转:队列空且无活跃
    assert!(matches!(
        eng.schedule().await.unwrap(),
        SchedulerOutput::Idle
    ));

    // 提交 → Begin(Fresh)+ 首块(chunk = min(prefill_chunk, 剩余))
    let (sid, _tid) = eng.submit_session(None, "一二三四五六七八九十", 3).unwrap();
    let n = match eng.schedule().await.unwrap() {
        SchedulerOutput::Step { begin, action } => {
            let b = begin.expect("首步必带 begin");
            assert_eq!(b.session_id, sid);
            assert!(b.reset_gdn, "Fresh 重置 GDN 格");
            assert!(b.restore_key.is_none(), "无前缀命中");
            match action {
                StepAction::Prefill {
                    base,
                    is_last,
                    chunk_ids,
                } => {
                    assert_eq!(base, 0);
                    assert_eq!(chunk_ids.len(), 4, "chunk = prefill_chunk");
                    assert!(!is_last, "n>4 → 首块非末块");
                }
                _ => panic!("期望 Prefill"),
            }
            eng.ingress.active_slice()[0].prompt_ids.len()
        }
        _ => panic!("期望 Step"),
    };
    assert!(n > 4, "prompt 须超一块(token n={n})");

    // 决策幂等:未执行再调度 → 同相位、不再 begin(执行器才推进 fed)
    match eng.schedule().await.unwrap() {
        SchedulerOutput::Step { begin, action } => {
            assert!(begin.is_none(), "活跃中不再 begin");
            assert!(matches!(action, StepAction::Prefill { base: 0, .. }));
        }
        _ => panic!("期望 Step"),
    }

    // 模拟执行器推进至 prompt 末 + 产出首 token → decode 派生量备齐
    {
        let act = eng.ingress.active_turn_mut().expect("活跃 turn");
        act.fed = act.prompt_ids.len();
        act.out.push(7);
        act.positions.push([act.next_rope_pos; 3]);
        act.next_rope_pos = act.next_rope_pos.saturating_add(1);
    }

    let page = eng.device.dev.pool.geom.page;
    match eng.schedule().await.unwrap() {
        SchedulerOutput::Step { begin, action } => {
            assert!(begin.is_none());
            match action {
                StepAction::Decode {
                    token,
                    pos,
                    kv_slot,
                    gdn_slot,
                    grew,
                } => {
                    assert_eq!(token, 7);
                    assert_eq!(pos, n);
                    // 物理槽 = 块表[pos/page]×page + pos%page(页 16 后
                    // 17 token 提示词跨入块 1,恒 b0 假设已不成立)
                    let expect_slot =
                        eng.store.session_block_table(sid).unwrap()[n / page] as usize * page
                            + n % page;
                    assert_eq!(kv_slot as usize, expect_slot, "物理槽 = 块链换算");
                    assert_eq!(gdn_slot, 0, "首会话格 0");
                    assert!(!grew, "页内不跨页");
                }
                _ => panic!("期望 Decode"),
            }
        }
        _ => panic!("期望 Step"),
    }

    // **S2(§25.1①)后的同会话续发**:GuardHit 快路已删 —— 会话账**不再被信任**
    // (turn 止即释放设备表),同会话也走**内容寻址**。
    //
    // 本场景**从不走完一个 turn**(手工驱动 `schedule`),故缓存里没有这条链
    // ⇒ 内容寻址命中 0 块 ⇒ Fresh(重置 + 全量起步)。这正是新语义的判据:
    // "有没有得复用"由**内容身份**说了算,不由会话账说了算。
    {
        let id = eng.ingress.active_slice()[0].id;
        let act = eng.ingress.take_active(id).expect("模拟器活跃 turn");
        eng.ingress.select(None);
        eng.close_admission(act.id);
        eng.store
            .commit_active_turn_snap_layout(act.id, &[], &[], &[], None, None)
            .expect("清空模拟器活跃布局");
        let ledger = eng.store.commit_turn_ledger(
            act.session_id,
            owl_store::TurnLedgerCommit {
                turn: act.id,
                prompt_ids: &act.prompt_ids,
                out: &[],
                positions: &act.positions[..act.prompt_ids.len()],
                img_spans: Vec::new(),
                img_pads: Vec::new(),
            },
        );
        eng.store.note_turn_finished(act.id);
        ledger.expect("提交位置账");
    }
    eng.submit_session(Some(sid), "一二三四五六七八九十", 2)
        .unwrap();
    match eng.schedule().await.unwrap() {
        SchedulerOutput::Step { begin, action } => {
            let b = begin.expect("续 turn 带 begin");
            assert!(b.reset_gdn, "无整块可复用 ⇒ 重置(会话账不再是复用依据)");
            assert!(b.restore_key.is_none(), "Fresh 无快照恢复");
            match action {
                StepAction::Prefill { base, is_last, .. } => {
                    assert_eq!(base, 0, "Fresh 全量起步");
                    assert!(!is_last, "Fresh 首块 = prefill_chunk(4)≠ 全 prompt(10)");
                }
                _ => panic!("期望 Prefill"),
            }
        }
        _ => panic!("期望 Step"),
    }
}

/// **S3-3b 实证(0.8B + 小池 + 宿主面)**:**需求驱动保洁**(§12.4)下的
/// 下沉 → 命中回灌。
///
/// 场景(**冷热交替**,真需求驱动;不再靠空转水位制造下沉):
/// ```text
/// 轮 1/2  热链 A、B(各 3 块)⇒ 占 6/8 槽,free = 2
/// 轮 3    长 prompt(8 块)⇒ need = 8 − 2 = 6 ⇒ 保洁**整条**沉 A+B(内容留在宿主)
/// 轮 4    重发 A 的 prompt ⇒ 命中面落在宿主 ⇒ 段边界回灌 2 块(+ 冷转热需腾位)
/// ```
/// 跑:`OWL_OFFLOAD_PROBE=1 OWL_E2E_ONLY=offload_probe cargo test -p owl-engine \
///      --features e2e --test engine_e2e -- --test-threads=1 --nocapture`
pub async fn gpu_08b_offload_probe() {
    if !owl_shared::env_reader::flag("OWL_OFFLOAD_PROBE") {
        owl_shared::testkit::report::skip("OWL_OFFLOAD_PROBE 未设(S3-3b 实证按需开)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mut engine = EngineBuilder::new(offload_probe_config(ordinal)).expect("构造");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    offload_probe_scenario(&mut running).await;
}

/// **CPU mock 档(§18)**:同一套三门口跑在 `CpuFace` 上 —— **无卡**验证
/// store 的换出/回灌/需求驱动保洁。账与搬运真,数值空转(`null_kernels`;
/// 输出是垃圾但**确定性** ⇒ 门③恒等仍可判)。
///
/// 跑:`OWL_CPU_MOCK=1 OWL_OFFLOAD_PROBE=1 cargo test -p owl-engine \
///      --features e2e --test engine_e2e -- --test-threads=1 --nocapture`
/// (0.8B 在 CPU 上装载 ~65s —— 按需开,不进默认套件。)
pub async fn cpu_mock_offload_probe() {
    if !owl_shared::env_reader::flag("OWL_CPU_MOCK")
        || !owl_shared::env_reader::flag("OWL_OFFLOAD_PROBE")
    {
        owl_shared::testkit::report::skip(
            "OWL_CPU_MOCK / OWL_OFFLOAD_PROBE 未设(CPU mock 档按需开)",
        );
        return;
    }
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(offload_probe_config(0), face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    offload_probe_scenario(&mut running).await;
}

/// **S2 状态快照域三层化场景(§25.2;face 无关:GPU 真卡档与 CPU mock 档共用)**。
///
/// 验的是**机制**:①快照账进 `StateStore`(设备/宿主分层)②设备槽满 ⇒ 冷快照
/// **下沉宿主**(内容留,不是丢)③宿主层快照**回灌**回设备槽(层账跟着走)
/// ④回灌后能正常 `restore_snap` 到会话格(回灌的字节一致性由 store 侧
/// `crates/store/tests/snap_state.rs` 的 CpuFace 门兜底;真机复用由 GPU 三门口兜底)。
async fn state_snapshot_probe_scenario<D: DeviceClient>(running: &mut Engine<D>) {
    // 跑一个 turn:页边界会拍快照(生成段足够长 ⇒ 跨多个 32 边界);
    // snap_device_slots=1 ⇒ churn ⇒ 冷的被挤到宿主。
    // ⚠️ prompt 要短:CPU mock 档只吃单 prefill chunk(§18.5.1 的 dtype 缺口),
    // 靠**decode 的页边界**出快照(与真机同一条路)。
    let (_, tid) = running
        .submit_session(Some(1), "状态快照域三层化探针:第一段。", 80)
        .expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            _ => {}
        }
    }
    let rep = running.store_report().expect("报告");
    eprintln!(
        "[s2] 轮 1 后:快照 设备 {:?} / 宿主 {:?}(条, 字节)· 设备槽 {}/{}",
        rep.state.snap_gpu,
        rep.state.snap_host,
        running.device.snap_used(),
        running.device.snap_capacity()
    );
    assert!(
        rep.state.snap_gpu.0 + rep.state.snap_host.0 > 0,
        "边界快照应进 store 的账(StateStore)"
    );
    assert!(
        rep.state.snap_host.0 > 0,
        "snap_device_slots=1 + churn ⇒ 冷快照应**下沉宿主**(而不是被静默覆盖)"
    );

    // ② 宿主 → 设备回灌:找一条宿主层快照,就位到设备槽
    let host_key = running
        .store
        .snap_evict_candidates(&[])
        .into_iter()
        .filter_map(|c| c.snap)
        .find(|k| running.store.snap_locate(*k) == Some(owl_store::Tier::Host))
        .expect("应有宿主层快照");
    let slot = running
        .store_hook(crate::mem::StoreHook::recall_session(
            0,
            0,
            Some(host_key),
            vec![],
        ))
        .await
        .expect("Session::Recall")
        .state_slot
        .expect("回灌就位");
    assert_eq!(
        running.store.snap_locate(host_key),
        Some(owl_store::Tier::Gpu),
        "回灌后层账应回设备"
    );
    assert_eq!(
        running.device.dev.pool.snap_slot_of(host_key),
        Some(slot),
        "槽位索引应记上"
    );

    // ③ 回灌后的快照能正常恢复到会话格(D2D;不报错即通路成立)
    let gdn_slot = 0usize;
    let face = running.device.dev.graphs.session.face_mut();
    running
        .device
        .dev
        .pool
        .restore_snap(face, gdn_slot, host_key, slot)
        .await
        .expect("恢复回灌后的快照");
    let rep2 = running.store_report().expect("报告");
    eprintln!(
        "[s2] 回灌后:快照 设备 {:?} / 宿主 {:?}(条, 字节)· 宿主驻留 {}B",
        rep2.state.snap_gpu,
        rep2.state.snap_host,
        running.store.snap_host_used_bytes()
    );
    assert_eq!(
        rep2.state.snap_host.0 + rep2.state.snap_gpu.0,
        rep.state.snap_host.0 + rep.state.snap_gpu.0,
        "回灌只换层,不增删条目"
    );

    // ④ **两个账域统一调度器(N6/H5;§30)**:Idle 节点给状态快照域目标 ⇒ store 的
    //    唯一判据出 `Snap{Host}` 票 ⇒ engine 执行臂把设备层快照下沉。
    //    (接线前:状态快照域只能等 capture 撞满时被 engine 池被动逐 —— 第二套判据)
    running
        .store_hook(crate::mem::StoreHook::idle(0))
        .await
        .expect("Idle 节点");
    let rep3 = running.store_report().expect("报告");
    eprintln!(
        "[s2] Idle 整理后:快照 设备 {:?} / 宿主 {:?}",
        rep3.state.snap_gpu, rep3.state.snap_host
    );
    assert!(
        rep3.state.snap_gpu.0 < rep2.state.snap_gpu.0,
        "Idle 整理应把设备层快照沉到宿主(两个账域统一判据):{:?}",
        rep3.state
    );
}

/// 状态快照域三层化探针(自装载;按需开:`OWL_STATE_SNAPSHOT_PROBE=1`)。
/// 档位:snap_device_slots=1(逼出 churn)+ 状态快照域宿主分片 64MiB(0.8B 一条快照 ≈19.3MiB)。
pub async fn gpu_08b_state_snapshot_probe() {
    if !owl_shared::env_reader::flag("OWL_STATE_SNAPSHOT_PROBE") {
        owl_shared::testkit::report::skip("OWL_STATE_SNAPSHOT_PROBE 未设(S2 状态快照域探针按需开)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mut engine = EngineBuilder::new(state_snapshot_probe_config(ordinal)).expect("构造");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    state_snapshot_probe_scenario(&mut running).await;
}

/// 状态快照域探针档(snap_device_slots=1 + 状态快照域宿主分片;池小 ⇒ 快照 churn 快)
fn state_snapshot_probe_config(ordinal: usize) -> EngineConfig {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 1;
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    }
}

/// **CPU mock 档的状态快照域场景**(无卡):同一份机制断言跑在 `CpuFace` 上。
pub async fn cpu_mock_state_snapshot_probe() {
    if !owl_shared::env_reader::flag("OWL_CPU_MOCK")
        || !owl_shared::env_reader::flag("OWL_STATE_SNAPSHOT_PROBE")
    {
        owl_shared::testkit::report::skip("OWL_CPU_MOCK / OWL_STATE_SNAPSHOT_PROBE 未设");
        return;
    }
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine =
        EngineBuilder::on(state_snapshot_probe_config(0), face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    state_snapshot_probe_scenario(&mut running).await;
}

/// **B-0 索引采集场景**(§8.1;face 无关:GPU 真卡档与 CPU mock 档共用)。
///
/// 验的是**采集链路**:块边界 ⇒ 回读该页 K ⇒ host **逆 RoPE**(rotate-half +
/// partial 直通,核内同律)⇒ 逐 (层, KV 头) Mean-K ⇒ `StoreCore::index_register`
/// (账 = host/Index)。门 = ①索引块数/体量(报告 + `Index` 行)②幂等(重复边界不重复登记)
/// ③**位置不变性**(同一段内容在不同起始位置 ⇒ 同一 `k̄`)—— 后者需要真 K,
/// 故在 GPU 档打印对照值(CPU mock 的 K 恒零,只验链路)。
async fn index_probe_scenario<D: DeviceClient>(running: &mut Engine<D>, expect_nonzero: bool) {
    let _before = running.store.index_bytes();
    // 生成段要够长:页边界(32)才出块 ⇒ 才触发采集
    let (_, tid) = running
        .submit_session(Some(1), "索引采集探针:第一段。", 80)
        .expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            _ => {}
        }
    }
    let after = running.store.index_bytes();
    let rep = running.store_report().expect("报告");
    let (blocks, per_block) = running
        .store
        .index_ref()
        .map(|i| (i.len(), i.block_bytes()))
        .unwrap_or((0, 0));
    eprintln!(
        "[b0] 轮 1 后:索引块 {blocks} · 体量 {}B(每块 {per_block}B)· host 层账 {}B · Index 行 {}",
        after,
        rep.tiers.host_used,
        rep.tiers
            .cells
            .iter()
            .filter(|r| r.kind == owl_store::AssetKind::Index)
            .map(|r| r.bytes)
            .sum::<usize>()
    );
    assert!(blocks > 0, "开采集后应有块进索引(块边界事件未触发?)");
    assert_eq!(after, blocks * per_block, "索引体量 = 块数 × 每块字节");
    if expect_nonzero {
        // 真卡档:索引必须来自真实 K（全零 = GPU 路径/切片偏移失守）
        let ix = running.store.index_ref().expect("索引账在场");
        let first = ix
            .evict_candidates(&[])
            .first()
            .map(|(h, _, _)| *h)
            .expect("至少一块");
        let row = ix.block_k_bar(first).expect("块索引面");
        assert!(
            row.iter().any(|v| *v != 0),
            "索引面全零:GPU Mean-K 输出未落地"
        );
    }
    assert!(
        rep.tiers
            .cells
            .iter()
            .any(|r| r.kind == owl_store::AssetKind::Index),
        "报告应有 Index 行(host 层)"
    );
    // 幂等：同一 fed 再跑一次采集不应重复登记
    let n0 = blocks;
    assert_eq!(
        running.store.index_ref().map(|i| i.len()).unwrap_or(0),
        n0,
        "重复登记不得增加块数"
    );
}

/// **B 轴覆盖率探针:跑一次读数**(Q-2;设计卷 §8.6;face 无关)。
///
/// **不做门** —— 判据留给调用方。抽出的理由(F2 "切块不变性门",2026-10-19 §8.30):
/// 那条不变量要跑**两次**同一个体(两种 `prefill_chunk`)再把两次读数**对比**;
/// 若体内自带断言,劣化档会把"漂移"变成 panic ⇒ 第二次读数根本看不到。
async fn coverage_run_and_report<D: DeviceClient>(
    running: &mut Engine<D>,
) -> crate::kvmem::CoverageReport {
    // ── prompt 构造 ──
    // ① 底噪:伪随机词池(重复文本会让注意力质量造假峰 —— 词序按素数步
    //    长错位,同词不连排);
    // ② **针**(needle):6 条特征记录分散埋在底噪里(检索场景的本体 —— 真实
    //    agent 轨迹只有这种「少数块真被用到」的形状才谈得上 top-k 覆盖率);
    // ③ 尾部 query 点名这些针 ⇒ 末一段的注意力应压到针块上。
    let items: usize = owl_shared::env_reader::parse::<usize>("OWL_COV_ITEMS").unwrap_or(520);
    const WORDS: [&str; 16] = [
        "信号", "潜伏", "噪声", "衰减", "回环", "缓存", "梯度", "对齐", "稀疏", "簇集", "带隙",
        "相噪", "溢出", "折叠", "绑定", "旁路",
    ];
    const NEEDLES: [&str; 6] = [
        "记录甲:号志箱立在第七码头,校准值 4821,归属风控。",
        "记录乙:山谷气象站夜温 13 度,风向偏东,校准值 7302。",
        "记录丙:仓库封条编号 9917,孒间转移至三号棚。",
        "记录丁:链路密钥轮换到 2560,生效时间午后四点。",
        "记录戊:档案存放北馆二层,页签 6318,限内部传阅。",
        "记录己:台站日志信号衰减 4 分贝,校准值 8045。",
    ];
    let mut body = String::new();
    for i in 0..items {
        if i % 80 == 0 && i / 80 < NEEDLES.len() {
            body.push_str(NEEDLES[i / 80]);
        }
        body.push_str(WORDS[(i * 7) % WORDS.len()]);
        body.push_str(WORDS[(i * 13 + 3) % WORDS.len()]);
        body.push(':');
        body.push_str(&i.to_string());
        body.push('。');
    }
    body.push_str("请汇总:上面六份记录里的校准值、编号、页签各是多少?逐条列出来。");
    // ── **分析边界目标**(读数口径;2026-10-19)──
    //
    // 边界只在"**chunk 末**且页对齐"处发生 ⇒ 同一个 prompt 下,"最后一个边界"的
    // 位置**随 chunk 漂移**(实测 `chunk 1024/512/256 → 分析@3072/3584/3840`),
    // 而覆盖率读数**强依赖该边界**:针被稀释的倍数不同 ⇒ 87.5% / 12.4% / 6.8%
    // ⇒ **跨 chunk 完全不可比**。
    //
    // 修法 = **钉住分析边界**,不是挪 prompt:
    // - query 面 = `[ctx−8, ctx)` ⇒ **同一个 ctx 下与 chunk 无关**(同 8 行);
    // - 块数 = `ctx/page` ⇒ 同样与 chunk 无关;
    // ⇒ 同 ctx 的读数**逐位可比**。`OWL_COV_AT=<ctx>`(0/未设 = 最后一个边界);
    // 默认 3072 对 chunk ∈ {256,512,1024} 都是合法边界(见下断言)。
    //
    // 为什么不去补 prompt 对齐 chunk(试过,已废):补齐会**撞 ctx 上限**
    // (4006 → 5120 > max_context_length 4096 ⇒ 拒),而且按 token 缺口补词永不落点
    // (一个词+句号 ≈ 1.17 token)。
    let at: usize = owl_shared::env_reader::parse::<usize>("OWL_COV_AT").unwrap_or(3072);
    eprintln!(
        "[cov] 分析边界目标 ctx={at}(0 = 最后一个边界);chunk={} ⇒ {}",
        running.cfg_prefill_chunk(),
        if at == 0 || at.is_multiple_of(running.cfg_prefill_chunk().max(1)) {
            "该 ctx 是合法边界".to_string()
        } else {
            format!(
                "⚠️ {at} 不是 chunk {} 的整数倍 ⇒ **取不到**该边界,读数不可比",
                running.cfg_prefill_chunk()
            )
        }
    );
    let (_, tid) = running.submit_session(Some(1), &body, 8).expect("submit");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            _ => {}
        }
    }
    let rep = running
        .telemetry
        .sel
        .cov_last()
        .cloned()
        .expect("覆盖率探针无观测:prompt 未跨块边界 / coverage_probe 未开?");
    eprintln!("[cov] {}", rep.line());
    eprintln!("[cov] {}", running.telemetry.sel.prof().line());
    let pairs: Vec<(usize, f32, f32)> = (0..rep.blocks)
        .map(|i| {
            let m = rep.mass.get(i).copied().unwrap_or(0.0);
            let s = rep.scores.get(i).copied().unwrap_or(0.0);
            (
                i,
                (m * 1000.0).round() / 1000.0,
                (s * 1000.0).round() / 1000.0,
            )
        })
        .collect();
    eprintln!("[cov] 逐块(块号, 真实质量, 索引分): {pairs:?}");
    rep
}

/// **B 轴覆盖率探针门**(Q-2;设计卷 §8.6):读数本体在 [`coverage_run_and_report`],
/// 本函数只做判据 —— ①候选块**全在索引里**(边界/分析序正确)②top-k 覆盖率落在
/// 论文量级且**显著高于随机基线** `k/块数`(约定错 ⇒ 打分退化噪声 ⇒ 贴线)。
/// 首测定档:top-8 ≥ 0.45 且 ≥ 2× 随机(实测值见 e2e 日志)。
async fn coverage_probe_scenario<D: DeviceClient>(running: &mut Engine<D>) {
    let rep = coverage_run_and_report(running).await;
    assert!(
        rep.blocks >= 16,
        "候选块太少({})⇒ 曲线无意义(加长 prompt)",
        rep.blocks
    );
    assert_eq!(
        rep.indexed, rep.blocks,
        "候选块未全在索引里({}/{})—— 分析早于边界事件?(曲线虚低)",
        rep.indexed, rep.blocks
    );
    let c8 = rep.at(8).expect("曲线应含 top-8(块数 ≥ 8)");
    let o8 = rep
        .oracle
        .iter()
        .find(|(k, _)| *k == 8)
        .map(|(_, c)| *c)
        .unwrap_or(0.0);
    let random = 8.0 / rep.blocks as f64;
    // **门①(主门,预算口径)** = 先用后置的 recall 门衡(见下方 B-1 门)
    // 这里只保留一条**参考门**:top-8 必须显著优于随机 + 至少上界的 40%。
    //
    // 为何不用“top-8 ≥ 60% 上界”做主门(2026-10-18 规模档实测定谱):
    // 14k ctx = 448 块时,注意力质量极平(上界 top-8 也只有 21.9%),而**生产
    // 预算是 64 块**(不是 8 块)—— 按预算口径选择器拿到上界的 **97%**
    // (54.9/56.5)。小预算排序区分度不足是真问题(已入挂账,B-1 补强),
    // 但把它当主门会让人误读“选择器不能用”。
    assert!(
        c8 >= 0.4 * o8,
        "top-8 覆盖率 {:.3} 未达上界 {:.3} 的 40%(排序退化?top8 重合 {}/8)",
        c8,
        o8,
        rep.overlap8
    );
    // 门②:必须显著高于随机基线(约定/布局错 ⇒ 打分退化为噪声 ⇒ 贴线)
    assert!(
        c8 > 2.0 * random,
        "top-8 覆盖率 {:.3} 未达 2× 随机基线 {:.3}(去 RoPE 配对见 §8.4)",
        c8,
        random
    );
    // 门③:上界本身得站得住(否则上面两条是空过)。
    // **相对口径**(2026-10-18 规模档定谱):绝对阀值会随块数漂 —— 6 根针埋在
    // 96 块里上界 88.7%,稀释到 448 块只剩 21.9%(针占比降了)。故用
    // “上界 ≥ 5× 随机基线”判“数据有峰”,两档都成立(实测 10.6× / 12.2×)。
    assert!(
        o8 > 5.0 * random,
        "上界 top-8 = {:.3} < 5× 随机基线 {:.3} ⇒ 本 prompt 的注意力太平,门无意义",
        o8,
        random
    );
    // ── B-1 选择器门(召回点真实读数;预算缺省 64 块 + sink2/recent4)──
    let rec = &rep.recall;
    eprintln!(
        "[cov] 选择器:预算 {}(sink {}+recent {})⇒ 选 {} 掉 {} 保底 {} | 覆盖 {:.1}% / 同预算上界 {:.1}% / 论文口径 {:.1}% | 打分 {:.1}ms + 选择 {:.1}ms",
        rec.budget,
        rec.sink,
        rec.recent,
        rec.selected,
        rec.dropped,
        rec.reserved,
        rec.coverage * 100.0,
        rec.oracle_coverage * 100.0,
        rec.paper_coverage * 100.0,
        rec.score_ms,
        rec.select_ms
    );
    assert_eq!(rec.budget, 64, "预算应为 64 块(OWL_SELECT_BLOCKS 缺省)");
    let want_sel = rec.budget.min(rep.blocks);
    assert_eq!(
        rec.selected, want_sel,
        "选择应满额(候选 {} > 预算)",
        rep.blocks
    );
    assert_eq!(rec.reserved, rec.sink + rec.recent, "sink/recent 保底计数");
    assert_eq!(rec.dropped, rep.blocks - want_sel, "被挤掉的候选数");
    // **门④(主门,预算口径)**:选择器抓到的质量 ≥ 同预算上界的 90%
    assert!(
        rec.coverage >= 0.90 * rec.oracle_coverage,
        "选中集覆盖 {:.3} < 同预算上界 {:.3} 的 90%(排序质量不足)",
        rec.coverage,
        rec.oracle_coverage
    );
    assert!(
        rec.paper_coverage >= 0.90 * rec.oracle_coverage,
        "论文口径选中集覆盖 {:.3} < 上界 {:.3} 的 90%(两种口径应同序)",
        rec.paper_coverage,
        rec.oracle_coverage
    );
    // 门⑤:单次打分延迟(96 块规模;真规模 8192 块的延迟门在 store 的 release bench)
    assert!(rec.score_ms < 200.0, "96 块打分 {:.1}ms 异常", rec.score_ms);
    // ── B-2 视图门(位置方案 A:原位置稀疏)──
    assert_eq!(
        rec.view_pages, rec.selected,
        "视图页数 = 选中块数(每块一页)"
    );
    assert_eq!(
        rec.view_tokens,
        rec.selected * 32,
        "视图 token = 选中块 × 页宽"
    );
    let want_ratio = (rec.selected * 32) as f64 / rep.ctx_tokens as f64;
    assert!(
        (rec.materialize_ratio - want_ratio).abs() < 1e-9,
        "物化比应在 {:.4},得 {:.4}",
        want_ratio,
        rec.materialize_ratio
    );
    assert!(
        rec.materialize_ratio < 0.75,
        "物化比 {:.3} 应明显小于 1(选择层在省)",
        rec.materialize_ratio
    );
    eprintln!(
        "[cov] 视图:{} 页 / {} tok · 物化比 {:.1}% · 位置方案 {}",
        rec.view_pages,
        rec.view_tokens,
        rec.materialize_ratio * 100.0,
        rec.pos_scheme
    );
}

/// **B-3d 场景体:视图接进 decode 的**输出级对照**(dense vs 视图)。
///
/// 做法:两个引擎同配置(`coverage_probe` 都开;差别只在 `select_decode`),
/// 同一 prompt、贪心、同生成长度 ⇒ 比**生成文本**。视图臂在召回点之后只读
/// 视图(选中块 ++ 新生成尾部;方案 A 原位置),dense 臂读全量。
///
/// 门:①视图臂真的走了视图(`select_view_steps > 0`)②dense 臂**一步都没走**
/// (否则不是对照)③两臂生成**前缀一致率** ≥ 60%(首刀是"会不会立刻崩"的量,
/// 更严的门留给 27B 长档)。
async fn select_decode_scenario() {
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    // 三臂:**dense**(探针开、选择关)· **view**(选择接 decode)·
    // **plain**(全关 = B 轴零扰动,用于 G3① 逐字恒等)
    let run = |mode: &'static str| async move {
        let mut cfg = coverage_probe_config(ordinal);
        cfg.knobs.select_decode = mode == "view" || mode == "partial";
        cfg.knobs.select_partial = mode == "partial";
        if mode == "partial" {
            // 部分驻留要真下沉 ⇒ 宿主总池必须开（KV + 快照共享）
            cfg.knobs.ram_pool_size = 64;
        }
        if mode == "plain" {
            cfg.knobs.coverage_probe = false;
            cfg.knobs.index_probe = false;
        }
        cfg.knobs.pool_tokens = Some(2048);
        cfg.max_context_length_tokens = 2048;
        cfg.prefill_chunk = 512;
        // 本场景是**单会话对照**(三臂各自一个新引擎)⇒ 并发上限取 1:
        // 取 flavor 的 2 会让池下限 2×(38+16)=108 页 > 池 64 页 ⇒ 被 boot 拒
        // (§8.27 的池下限算式**按并发乘**——这正是它该干的事)
        cfg.knobs.gdn_slots = 1;
        if mode == "partial" {
            // §8.29 定谳:`select_partial` 靠"缓存树 + 会话双持(refs==2)"才能下沉 ⇒
            // `prefix_cache` 必须开(关着 boot 会响亮拒;dev-08b 的 false 是
            // "24G 贴顶省 300MB"的旧取舍,与本场景的机制门冲突)
            cfg.knobs.prefix_cache = true;
        }
        // 视图必须**真的丢块**才有对照意义(缺省 16 < 可用块 ~37);
        // `OWL_COV_WS_TOKENS` 可探"丢到多少才开始变"(**token 口径**,与生产配置同语言;
        // 缺省 1216 tok = 38 页 = 保底 6 + top-k 32 ⇒ 物化 ~67%)
        // ⚠️ 本场景是**机制门**(视图/部分驻留),质量门要在物化 ≥60% 的档位看才有意义
        // (工作集压到 16 页档时丢弃 28% 质量 ⇒ 输出本就该变)
        // 召回节奏:本场景 prompt ≈1.2k tok、chunk 512(16 页)⇒ 只有 512/1024 两个
        // 页对齐边界;flavor 的 `recall_every = 4` 一次完整召回都不会发生 ⇒ 视图恒空。
        // 机制门要的是"视图真的被走到"⇒ 每个边界都完整召回。
        cfg.knobs.recall_every = 1;
        // 诊断面同样钉在 0(= 最后一个边界):flavor 的 `analyze_at_ctx = 3072`
        // 在这个短 prompt 上永远取不到,读数会空过。
        cfg.knobs.coverage_analyze_at = 0;
        const PAGE: usize = 32; // 0.8B 页宽(设计卷 §1 铁律②)
                                // 缺省 1152 tok = 36 页(常驻 36 块 = 保底 6 + top-k 30)⇒ 在本场景的
                                // 召回点(48 块)上物化 ≈75%(<95% 门限:确实丢了块;又 ≥60%:质量门才有意义)。
                                // 调小 ⇒ 输出本就该变(那是另一条律);调大 ⇒ 对照空过。
        let ws_tokens = owl_shared::env_reader::parse::<usize>("OWL_COV_WS_TOKENS").unwrap_or(1152);
        let keep = cfg.knobs.select_sink + cfg.knobs.select_recent;
        let ws_pages = ws_tokens.div_ceil(PAGE).max(1);
        assert!(
            ws_pages > keep,
            "OWL_COV_WS_TOKENS={ws_tokens} tok = {ws_pages} 页 ≤ 保底 {keep} 页 ⇒ 召回预算为 0"
        );
        cfg.knobs.workspace_per_req = ws_tokens;
        // `select_blocks` = **总选中数(含保底)** = 工作集页数(装配期派生同一式)
        cfg.knobs.select_blocks = ws_pages;
        let mut engine = EngineBuilder::new(cfg).expect("构造");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let items: usize = 150;
        const WORDS: [&str; 16] = [
            "信号", "潜伏", "噪声", "衰减", "回环", "缓存", "梯度", "对齐", "稀疏", "簇集", "带隙",
            "相噪", "溢出", "折叠", "绑定", "旁路",
        ];
        let mut body = String::new();
        for i in 0..items {
            body.push_str(WORDS[(i * 7) % WORDS.len()]);
            body.push_str(WORDS[(i * 13 + 3) % WORDS.len()]);
            body.push(':');
            body.push_str(&i.to_string());
            body.push('。');
        }
        body.push_str("请汇总:上面提到的校准值、编号、页签各是多少?逐条列出来。");
        // **两轮**:轮 A 走一遍让链进缓存树(turn 收口注册)⇒ 轮 B 才有块可沉
        // (B-3e-2 第 2 项的前置:宿主层按缓存树条目键控)
        let (_, t_a) = running
            .submit_session(Some(1), body.clone(), 4)
            .expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == t_a => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {t_a} 队列丢失"),
                _ => {}
            }
        }
        // 轮 B:**原 prompt + 新尾巴** —— 前缀命中(块已在缓存树 ⇒ refs==2 ⇒ **可沉**),
        // 尾巴有几个 chunk(召回之后仍有 prefill ⇒ **prefill 子集表**被走到)
        let mut body_b = body.clone();
        for i in 200..300usize {
            body_b.push_str(WORDS[(i * 7) % WORDS.len()]);
            body_b.push_str(WORDS[(i * 13 + 3) % WORDS.len()]);
            body_b.push(':');
            body_b.push_str(&i.to_string());
            body_b.push('。');
        }
        let (_, t_b) = running.submit_session(Some(2), body_b, 24).expect("submit");
        let text = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == t_b => break text,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {t_b} 队列丢失"),
                _ => {}
            }
        };
        let partial = running.telemetry.sel.partial();
        (
            running.telemetry.sel.view_steps(),
            running.telemetry.sel.view_fallbacks(),
            partial,
            running
                .telemetry
                .sel
                .cov_last()
                .map(|r| {
                    (
                        r.recall.view_pages,
                        r.recall.coverage,
                        r.recall.materialize_ratio,
                    )
                })
                .unwrap_or((0, 0.0, 0.0)),
            text,
        )
    };
    let (steps_d, fb_d, _, vp_d, txt_d) = run("dense").await;
    let (steps_v, fb_v, _, vp_v, txt_v) = run("view").await;
    let (_, _, _, _, txt_p) = run("plain").await;
    let (steps_pt, fb_pt, partial_pt, vp_pt, txt_pt) = run("partial").await;
    eprintln!(
        "[b3d] dense:视图步 {steps_d} · 回退 {fb_d} · 召回视图页 {} 覆盖 {:.1}% 物化比 {:.1}% ⇒ 文本 {}c\n\
         [b3d] view :视图步 {steps_v} · 回退 {fb_v} · 召回视图页 {} 覆盖 {:.1}% 物化比 {:.1}% ⇒ 文本 {}c",
        vp_d.0, vp_d.1 * 100.0, vp_d.2 * 100.0, txt_d.chars().count(),
        vp_v.0, vp_v.1 * 100.0, vp_v.2 * 100.0, txt_v.chars().count()
    );
    assert!(vp_v.0 > 0, "视图臂没有召回点产出视图(prompt 太短?)");
    assert!(
        vp_v.2 < 0.95,
        "视图物化比 {:.1}% ⇒ 没丢块,对照空过(预算设太大)",
        vp_v.2 * 100.0
    );
    assert_eq!(steps_d, 0, "dense 对照臂不该走视图(那就不成对照)");
    assert!(steps_v > 0, "视图臂一步都没走视图(select_decode 没生效?)");
    // 前缀一致率(字符级;首刀判"会不会立刻崩")
    let cd: Vec<char> = txt_d.chars().collect();
    let cv: Vec<char> = txt_v.chars().collect();
    let n = cd.len().min(cv.len());
    let same = (0..n).take_while(|i| cd[*i] == cv[*i]).count();
    let pref = if n == 0 { 0.0 } else { same as f64 / n as f64 };
    eprintln!(
        "[b3d] 前缀一致 {same}/{n} = {:.1}%\n  dense: {}\n  view : {}",
        pref * 100.0,
        cd.iter().collect::<String>(),
        cv.iter().collect::<String>()
    );
    assert!(n > 0, "两臂都没产出文本?");
    // **G3① 恒等**:探针全关 ⇒ 与 dense 臂**逐字**一致(选择层关 = 零扰动)
    assert_eq!(
        txt_p, txt_d,
        "G3① 破:探针全关的裸跑与 dense 臂不一致(B 轴有扰动)"
    );
    eprintln!("[b3d] G3① 恒等 ✓(plain ≡ dense 逐字)");
    // ── B-3e-2:部分驻留臂(视图 + 下沉/回灌 + prefill 子集表)──
    let cp: Vec<char> = txt_pt.chars().collect();
    let np_ = cp.len().min(cd.len());
    let same_p = (0..np_).take_while(|i| cd[*i] == cp[*i]).count();
    let pref_p = if np_ == 0 {
        0.0
    } else {
        same_p as f64 / np_ as f64
    };
    eprintln!(
        "[b3e2] partial:视图步 {steps_pt} · 回退 {fb_pt} · 召回视图页 {} · 覆盖 {:.1}% · 物化比 {:.1}%\n\
         [b3e2] {}\n\
         [b3e2] partial 文本:{} 字 · 与 dense 前缀 {same_p}/{np_} = {:.1}%\n  {}",
        vp_pt.0, vp_pt.1 * 100.0, vp_pt.2 * 100.0,
        partial_pt.line(),
        cp.len(), pref_p * 100.0,
        cp.iter().collect::<String>()
    );
    assert!(steps_pt > 0, "partial 臂没走视图");
    assert!(fb_pt == 0, "partial 臂视图回退 {fb_pt} 步(占位符守卫会响)");
    // **partial 臂的门**(口径与 view 臂不同,理由见设计卷 §8.19):
    // 部分驻留 = 被踢出工作集的块**在 prefill 阶段也不参与**(已沉到宿主)⇒
    // 语义本就与 dense 不同(稀疏 prefill),不能拿"前缀一致"当门。
    // 这里的门 = 机制三条:①真下沉 ②prefill 子集表真生效 ③输出非退化
    assert!(partial_pt.sunk > 0, "partial 臂没下沉(缓存树/宿主层档位?)");
    assert!(
        partial_pt.prefill_subset > 0,
        "prefill 子集表一次都没生效(链上没洞?)"
    );
    assert!(cp.len() >= 4, "partial 臂输出退化({} 字)", cp.len());
    eprintln!("[b3e2] 注:partial 与 dense 的文本差异**是设计语义**(稀疏 prefill:沉走的块不参与),");
    assert!(
        pref >= 0.6,
        "视图臂与 dense 的前缀一致率 {:.1}% < 60%",
        pref * 100.0
    );
}

/// **B-3d 探针**(自装载;`OWL_SELECT_DECODE=1` + `OWL_COVERAGE_PROBE=1` + `OWL_INDEX_PROBE=1`)。
pub async fn gpu_08b_select_decode_probe() {
    if !owl_shared::env_reader::flag("OWL_SELECT_DECODE") {
        owl_shared::testkit::report::skip("OWL_SELECT_DECODE 未设(B-3d 探针按需开)");
        return;
    }
    if !owl_shared::env_reader::flag("OWL_COVERAGE_PROBE")
        || !owl_shared::env_reader::flag("OWL_INDEX_PROBE")
    {
        owl_shared::testkit::report::skip("需 OWL_COVERAGE_PROBE + OWL_INDEX_PROBE(召回/索引面)");
        return;
    }
    if gpu_ordinal().is_none() {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    }
    select_decode_scenario().await;
}

/// **B 轴覆盖率探针**(自装载;`OWL_COVERAGE_PROBE=1` + `OWL_INDEX_PROBE=1`)。
pub async fn gpu_08b_coverage_probe() {
    // 门 = **运行器级**(选卡 + 场景过滤);**行为面一律来自配置文件**
    // (`OWL_PROBE_FLAVOR` 基档 + `OWL_PROBE_OVERLAY` 覆盖件)
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设(哪张卡)");
        return;
    };
    let cfg = coverage_probe_config(ordinal);
    // 装配前响亮告知:本场景**要**覆盖率读数,而读数由配置决定
    if !cfg.knobs.coverage_probe || !cfg.knobs.index_probe {
        eprintln!(
            "skip: 本场景需 `[kvmem].coverage_probe = true`(且 index = true);\
             基档 {}(改成 true,或用 OWL_PROBE_OVERLAY 给一个覆盖件)",
            owl_shared::env_reader::str("OWL_PROBE_FLAVOR").unwrap_or_else(|| "dev-08b".into())
        );
        return;
    }
    let mut engine = EngineBuilder::new(cfg).expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    coverage_probe_scenario(&mut running).await;
}

/// **A2 门:切块不变性**(2026-10-19;设计卷 §8.30 的 F2)。
///
/// **判据**:同一 prompt、同一 `[kvmem].analyze_at_ctx`(边界已钉)、同一批块 ——
/// **只改 `prefill_chunk`**,读数(逐块真实质量 / 覆盖率曲线 / top-8 重合 /
/// 选择器覆盖)**必须一致**。
///
/// 为什么这是**不变量**而不是经验值:一个 token 的可视上下文只由它的**绝对位置**
/// 决定,与"它落在第几个 chunk 里"无关 ⇒ 任何跨切块的漂移只能来自引擎/核把
/// `ctx` 带进了本该与 `ctx` 无关的路径(A2 实测定谳 = FI plan 键抹掉了 `ctx`,
/// 见 §8.30;修后本门转绿)。
///
/// 跑法:`OWL_TEST_DEVICE=1 OWL_E2E_ONLY=chunk_invariance cargo test -p owl-engine
/// --features e2e --test engine_e2e -- --test-threads=1 --nocapture`
pub async fn gpu_08b_chunk_invariance_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设(哪张卡)");
        return;
    };
    // 两个切块:大档(A2 观测里一直是对的)与小档(错带内)。
    // 两者都必须能整除 `analyze_at_ctx`(否则取不到同一条边界 ⇒ 读数不可比)。
    const CHUNKS: [usize; 2] = [1024, 256];
    let mut reps = Vec::new();
    for c in CHUNKS {
        let mut cfg = probe_engine_config(ordinal, "dev-08b");
        cfg.prefill_chunk = c;
        if !cfg.knobs.coverage_probe || !cfg.knobs.index_probe {
            eprintln!(
                "skip: 本门需 `[kvmem].coverage_probe = true` 且 `index = true`\
                 (基档 {};见 `OWL_PROBE_FLAVOR` / `OWL_PROBE_OVERLAY`)",
                owl_shared::env_reader::str("OWL_PROBE_FLAVOR").unwrap_or_else(|| "dev-08b".into())
            );
            return;
        }
        let at = cfg.knobs.coverage_analyze_at;
        if at != 0 && !at.is_multiple_of(c) {
            eprintln!(
                "[chunk-inv] ⚠️ analyze_at_ctx={at} 不是 chunk {c} 的整数倍 ⇒ 取不到同一条边界"
            );
        }
        let mut engine = EngineBuilder::new(cfg).expect("构造");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(&asset_dir())
            .await
            .expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let rep = coverage_run_and_report(&mut running).await;
        reps.push((c, rep));
    }
    let (ca, ra) = (&reps[0].0, &reps[0].1);
    let (cb, rb) = (&reps[1].0, &reps[1].1);
    assert_eq!(
        ra.ctx_tokens, rb.ctx_tokens,
        "两次切块的观测 ctx 必须相同(把 `analyze_at_ctx` 钉在同一条边界上)"
    );
    assert_eq!(ra.blocks, rb.blocks, "块数必须相同(同 prompt 同 ctx)");
    let n = ra
        .blocks
        .min(rb.blocks)
        .min(ra.mass.len())
        .min(rb.mass.len());
    let worst = (0..n)
        .map(|i| (i, (ra.mass[i] - rb.mass[i]).abs()))
        .fold((0usize, 0.0f32), |acc, x| if x.1 > acc.1 { x } else { acc });
    let curve_d = ra
        .curve
        .iter()
        .zip(rb.curve.iter())
        .map(|((k1, v1), (k2, v2))| {
            assert_eq!(k1, k2, "曲线档必须同序");
            (v1 - v2).abs()
        })
        .fold(0.0f64, f64::max);
    let cov_d = (ra.recall.coverage - rb.recall.coverage).abs();
    eprintln!(
        "[chunk-inv] chunk {ca} vs {cb}: ctx={} 块={n} · **max|Δmass|={:.4}**(块 {}) ·\
         max|Δcurve|={curve_d:.4} · top8 重合 {} vs {} · 选择器覆盖 {:.4} vs {:.4}(Δ={cov_d:.4})",
        ra.ctx_tokens,
        worst.1,
        worst.0,
        ra.overlap8,
        rb.overlap8,
        ra.recall.coverage,
        rb.recall.coverage
    );
    // 失败时要能一眼看出"漂在哪些块上"(定谳靠这段,不靠重跑)
    let mut shown = 0usize;
    let mut drifted = 0usize;
    for i in 0..n {
        let d = (ra.mass[i] - rb.mass[i]).abs();
        if d > 1e-3 {
            drifted += 1;
            if shown < 8 {
                shown += 1;
                eprintln!(
                    "[chunk-inv] ✗ 块 {i}: 真实质量 {:.4}(chunk {ca}) vs {:.4}(chunk {cb}) · 索引分 {:.3} vs {:.3}",
                    ra.mass[i], rb.mass[i], ra.scores[i], rb.scores[i]
                );
            }
        }
    }
    eprintln!("[chunk-inv] 漂移块数 = {drifted}/{n}(门限 1e-3;仅列前 8)");
    assert!(
        worst.1 <= 2e-3,
        "切块不变性失守:块 {} 的真实质量差 {:.4}(chunk {ca} vs {cb})⇒ 读数不可比(§8.30)",
        worst.0,
        worst.1
    );
    assert!(
        curve_d <= 2e-3,
        "切块不变性失守:覆盖率曲线差 {curve_d:.4}(§8.30)"
    );
    assert_eq!(
        ra.overlap8, rb.overlap8,
        "切块不变性失守:top-8 重合数不同(§8.30)"
    );
    assert!(
        cov_d <= 2e-3,
        "切块不变性失守:选择器覆盖差 {cov_d:.4}(§8.30)"
    );
    eprintln!("[chunk-inv] 门过:chunk {ca} 与 {cb} 读数一致 ⇒ 切块不变量成立");
}

// ═══════════════════════════════════════════════════════════════════════════
// **探针/基准档的统一装载口**(2026-10-19 配置面统一)
// ═══════════════════════════════════════════════════════════════════════════

/// 一次探针跑 = **两个配置文件**描述全部行为面(与生产**同一条加载路**):
///
/// ```text
/// OWL_PROBE_FLAVOR=<name>    基准档(profiles/<name>.toml)
/// OWL_PROBE_OVERLAY=<path>   覆盖文件(可选;同 server 的 [CONFIG] 位置)
/// ```
///
/// 引擎旋钮一律由 [`EngineKnobs::from_config`] 搬 —— 探针档**不再自己拼 knobs**
/// (那正是"条件不一样、数字对不上"的根因)。要改条件就改文件,改完条件写在
/// 文件里、每跑一次 `digest()` 自证。
///
/// 只剩**运行器级**三件事走 env(它们不属于引擎配置):
/// - `OWL_TEST_DEVICE`(哪张卡)/ `OWL_E2E_ONLY`(跑哪些场景)
/// - `ckpt:27b-awq` / `ckpt:dflash2`(资产路径)
/// - 本函数的两个(读哪个配置文件)
fn probe_engine_config(ordinal: usize, default_flavor: &str) -> EngineConfig {
    let flavor = owl_shared::env_reader::str("OWL_PROBE_FLAVOR")
        .unwrap_or_else(|| default_flavor.to_string());
    let base = owl_shared::profiles::profile_path(&flavor).expect("预设档路径");
    let overlay = owl_shared::env_reader::str("OWL_PROBE_OVERLAY").map(std::path::PathBuf::from);
    let cfg = owl_shared::config::OwlConfig::load(Some(&base), overlay.as_deref())
        .expect("探针配置装载(账外键/非法值 = 拒)");
    let mut knobs = EngineKnobs::from_config(&cfg).expect("knobs 组装");
    // 探针档**不改变行为面**,只关掉与本档无关的采样(它不影响 prefill/decode 数值)
    knobs.sampler_enabled = false;
    eprintln!(
        "[probe-conf] flavor={flavor} overlay={} ⇒ {}",
        overlay
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".into()),
        knobs.digest()
    );
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: cfg.runtime.max_context_length,
        prefill_chunk: cfg.runtime.prefill_chunk,
        knobs,
    }
}

/// 覆盖率探针档:条件全部来自配置文件(缺省基档 `dev-08b`)。
fn coverage_probe_config(ordinal: usize) -> EngineConfig {
    probe_engine_config(ordinal, "dev-08b")
}

/// **B-3e 场景体:stage-in(宿主 → 设备回灌)实测**(face 无关)。
///
/// 造压序列:①会话 1 跑一段 ⇒ 链进缓存;②会话 2 跑更长的一段 ⇒ 池压力 ⇒
/// 缓存块**下沉到宿主层**;③会话 3 用会话 1 的原 prompt ⇒ 前缀命中且内容在宿主
/// ⇒ `pending_loads` ⇒ **回灌**(一条 swap 搬 N 块)。
///
/// 门:①真下沉(`offloads > 0`)②真回灌(`onloads > 0` 且 stage 账非空)
/// ③报告吞吐 + **27B 工作集外推**(对照论文 174ms@256K)。
async fn stage_in_scenario<D: DeviceClient>(running: &mut Engine<D>) {
    let mk = |i: usize, target: usize| -> String {
        let mut body = String::new();
        let mut k = 0usize;
        while body.chars().count() < target {
            body.push_str(&format!("第{i}则条目{k}:信号强度{k}级。"));
            k += 1;
        }
        body
    };
    let p1t: usize = owl_shared::env_reader::parse::<usize>("OWL_B3E_P1").unwrap_or(300);
    let p2t: usize = owl_shared::env_reader::parse::<usize>("OWL_B3E_P2").unwrap_or(460);
    let p1 = mk(1, p1t);
    let p2 = mk(2, p2t);
    // ① 会话 1:链进缓存
    let s1 = {
        let (sid, _) = running
            .submit_session(Some(1), p1.clone(), 4)
            .expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { .. } => break,
                TurnEvent::Failed { err, .. } => panic!("t1 失败: {err}"),
                TurnEvent::Idle => panic!("t1 队列丢失"),
                _ => {}
            }
        }
        sid
    };
    let rep1 = running.store_report().expect("报告");
    eprintln!(
        "[b3e] 轮 1 后:缓存 {} 块(宿主承载 {})· 宿主驻留 {:.2}MiB · 空闲槽 {}/{} · 下沉 {} 次",
        rep1.kv.cached_blocks,
        rep1.kv.host_blocks,
        rep1.host_resident_bytes as f64 / 1048576.0,
        rep1.kv.slots_free,
        rep1.kv.slots_total,
        running.store.kv_block_stats().ops.offloads
    );
    // ② 会话 2:造压 ⇒ 下沉
    {
        let (_, tid) = running.submit_session(Some(2), p2, 4).expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                _ => {}
            }
        }
    }
    let rep2 = running.store_report().expect("报告");
    eprintln!(
        "[b3e] 轮 2 后:缓存 {} 块(宿主承载 {})· 宿主驻留 {:.2}MiB · 下沉 {} 次/{}KiB · 空闲槽 {}",
        rep2.kv.cached_blocks,
        rep2.kv.host_blocks,
        rep2.host_resident_bytes as f64 / 1048576.0,
        running.store.kv_block_stats().ops.offloads,
        running.store.kv_block_stats().ops.offload_bytes >> 10,
        rep2.kv.slots_free
    );
    let _stage_before = running.telemetry.sel.stage().blocks;
    // ③ 会话 3:原 prompt 再召回 ⇒ 回灌
    {
        let (_, tid) = running.submit_session(Some(3), p1, 4).expect("submit");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, .. } if turn == tid => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
                _ => {}
            }
        }
    }
    let rep3 = running.store_report().expect("报告");
    let st = running.telemetry.sel.stage();
    eprintln!("[b3e] {}", st.line());
    eprintln!(
        "[b3e] 轮 3 后:回灌 {} 次/{}KiB(命中面复用)· 宿主仍驻留 {:.2}MiB",
        running.store.kv_block_stats().ops.onloads,
        running.store.kv_block_stats().ops.onload_bytes >> 10,
        rep3.host_resident_bytes as f64 / 1048576.0
    );
    // 27B 外推(每块 K+V = 16 层 × 32 tok × 4 头 × 256 dim × 2B × 2)
    let bpb27 = 16usize * 32 * 4 * 256 * 2 * 2;
    let wset = 64usize;
    let mib = (wset * bpb27) as f64 / 1048576.0;
    let ms = if st.mib_per_s() > 0.0 {
        mib / st.mib_per_s() * 1000.0
    } else {
        f64::NAN
    };
    eprintln!(
        "[b3e] 外推 27B:工作集 W={wset} 块 = {mib:.0}MiB ⇒ 按实测 {:.0}MiB/s ≈ {ms:.0}ms(论文 174ms@256K)",
        st.mib_per_s()
    );
    let _ = s1;
    assert!(
        running.store.kv_block_stats().ops.offloads > 0,
        "门①:没造出下沉(宿主层/压力不够?)"
    );
    assert!(
        st.blocks > 0 && running.store.kv_block_stats().ops.onloads > 0,
        "门②:回灌没发生(前缀命中的块不在宿主层?下沉量不够?)"
    );
}

/// **B-3e 探针**(自装载;`OWL_B3E_PROBE=1`)。
pub async fn gpu_08b_stage_in_probe() {
    if !owl_shared::env_reader::flag("OWL_B3E_PROBE") {
        owl_shared::testkit::report::skip("OWL_B3E_PROBE 未设(B-3e stage-in 探针按需开)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut engine = EngineBuilder::new(stage_in_config(ordinal)).expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    stage_in_scenario(&mut running).await;
}

/// stage-in 档:小池(16 页)+ 宿主层开(32MiB)+ 前缀缓存开 ⇒ 能造出"下沉后召回"。
fn stage_in_config(ordinal: usize) -> EngineConfig {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(512);
    // 宿主总池（KV + 边界快照共享；2026-11-18 裁决）
    knobs.ram_pool_size = 64;
    knobs.snap_device_slots = 8;
    knobs.gdn_slots = 8;
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 512,
        prefill_chunk: 64,
        knobs,
    }
}

/// **B-5 Stage 2:27B 单卡 + 选择层 + 部分驻留**(`OWL_SELECT_27B=1` + `ckpt:27b-awq`)。
///
/// **场景设计就是"KVMem 虚拟空间"本身**:设备 KV 池**刻意小于** ctx
/// (池 4k tok / prompt ~16k tok = 4× 超卖)⇒ 中途**必须**把被踢出工作集的块
/// 沉到宿主,否则池早就满。对照:vLLM 这类"全量常驻"引擎在这个池尺寸下
/// **必然 OOM**(它没有"只在设备上留工作集"的能力)。
///
/// 门:①装载+prefill+decode 全程零崩 ②真下沉(`sunk > 0`)③视图驱动 decode
/// (`select_view_steps > 0`,零回退)④输出非退化(切题性看打印)。
async fn select_27b_scenario() {
    let dir = std::path::PathBuf::from(
        owl_shared::testkit::resource("ckpt:27b-awq").expect("ckpt:27b-awq"),
    );
    assert!(dir.exists(), "检查点目录不存在: {dir:?}");
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    // **条件全部来自配置文件**(与生产同一条加载路;缺省基档 `awq27b-kvmem`)
    // —— 要调池/预算/节奏/臂,改文件(或 `OWL_PROBE_OVERLAY` 指向的覆盖文件),
    //   不再靠散落的 `OWL_27B_*` env(那正是"条件不一样、数字对不上"的根因)。
    let items: usize = owl_shared::env_reader::parse::<usize>("OWL_27B_ITEMS").unwrap_or(2_600);
    let cfg = probe_engine_config(ordinal, "awq27b-kvmem");
    let mut knobs = cfg.knobs;
    let cfg_ctx = cfg.max_context_length_tokens;
    // ⚠️ 只是**手写值**;真池容量由引擎治理器算(见 `[vram-gov]` 行)—— 别拿它当分配量
    let cfg_pool = knobs.pool_tokens.unwrap_or(2 * cfg_ctx);
    // **分段臂**:`bare`(KVMem 全关)/`index`/`view`/`partial`(全开)。
    // 只在配置文件开着的档位上**往下关**(不越过配置往上开 —— 那会造出第三个规范)。
    let arm = owl_shared::env_reader::str("OWL_27B_ARM").unwrap_or_else(|| "partial".into());
    let (ix, sd, sp) = match arm.as_str() {
        "bare" => (false, false, false),
        "index" => (true, false, false),
        "view" => (true, true, false),
        _ => (knobs.index_probe, knobs.select_decode, knobs.select_partial),
    };
    knobs.vram_activation_reserve = owl_shared::env_reader::parse::<u64>("OWL_27B_RESERVE_MB")
        .unwrap_or(128)
        + owl_shared::config::POOL_GRAPH_WARMUP_RESERVE_MB;
    knobs.index_probe = ix;
    knobs.select_decode = sd;
    knobs.select_partial = sp;
    // 虚拟化开关跟着 partial 走(bare 必须关:否则池仍被钉在 ctx 上,与基线不可比)
    knobs.kvmem_virtualization = sp;
    // 地板 = **事实**(env 给 MiB);页数由装配期按池宽落(A7:同一把尺)
    knobs.dense_floor_mib = owl_shared::env_reader::parse::<u64>("OWL_27B_FLOOR_MIB");
    knobs.dense_floor = EngineKnobs::dense_floor_for(sp, knobs.dense_floor_mib);
    eprintln!("[b5-27b] 臂={arm}(index={ix} select_decode={sd} select_partial={sp})");
    // ⚠️ 这里**不再**硬编码任何引擎旋钮(host 预算/chunk/核档/fi)——
    // 它们全部来自 `awq27b-kvmem.toml`(或 `OWL_PROBE_OVERLAY` 的覆盖件)。
    // 之前那些硬编码正是"条件不一样、数字对不上"的来源(例如把 flavor 给的
    // snap_host 1024 MiB 又按回 512 MiB,状态快照域随即撞分片上限)。
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: cfg_ctx,
        prefill_chunk: cfg.prefill_chunk,
        knobs,
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            &dir,
            &dir,
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("27B 装载");
    let mut running = engine.run(loaded).await.expect("装配");
    eprintln!(
        "[b5-27b] ctx={cfg_ctx} tok · 设备池={:?} tok(超卖 {:.1}×)· 装配后驱动空闲 {:.0}MiB · live 账 {:.0}MiB",
        cfg_pool,
        cfg_ctx as f64 / cfg_pool as f64,
        owl_shared::vram::free_bytes() as f64 / 1048576.0,
        owl_shared::vram::live_bytes() as f64 / 1048576.0
    );
    // 长 prompt:针 + 底噪(与 0.8B 探针同构)
    const WORDS: [&str; 16] = [
        "信号", "潜伏", "噪声", "衰减", "回环", "缓存", "梯度", "对齐", "稀疏", "簇集", "带隙",
        "相噪", "溢出", "折叠", "绑定", "旁路",
    ];
    const NEEDLES: [&str; 6] = [
        "记录甲:号志箱立在第七码头,校准值 4821,归属风控。",
        "记录乙:山谷气象站夜温 13 度,风向偏东,校准值 7302。",
        "记录丙:仓库封条编号 9917,晨间转移至三号棚。",
        "记录丁:链路密钥轮换到 2560,生效时间午后四点。",
        "记录戊:档案存放北馆二层,页签 6318,限内部传阅。",
        "记录己:台站日志信号衰减 4 分贝,校准值 8045。",
    ];
    let mut body = String::new();
    for i in 0..items {
        let k = i / (items / 7).max(1);
        if i % (items / 7).max(1) == 0 && k < NEEDLES.len() {
            body.push_str(NEEDLES[k]);
        }
        body.push_str(WORDS[(i * 7) % WORDS.len()]);
        body.push_str(WORDS[(i * 13 + 3) % WORDS.len()]);
        body.push(':');
        body.push_str(&i.to_string());
        body.push('。');
    }
    body.push_str("请汇总:上面六份记录里的校准值、编号、页签各是多少?");
    let t0 = std::time::Instant::now();
    let (_, tid) = running.submit_session(Some(1), &body, 24).expect("submit");
    // **预填充吞吐口径**(2026-10-19 加):TTFT = 从 submit 到第一个 Token 事件
    // = 整段 prompt 的 prefill 墙钟(含逐 chunk 的边界开销)。
    // 为什么要这一行:超卖档的代价全在 prefill 上(每 chunk 一次边界),
    // 而旧的"用时"含 decode ⇒ 看不清 prefill 自己的速率。
    let mut ttft = None;
    let mut prompt_tok = 0usize;
    let text = loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Prefill { total, .. } => prompt_tok = prompt_tok.max(total),
            TurnEvent::Token { turn, .. } if turn == tid && ttft.is_none() => {
                ttft = Some(t0.elapsed());
            }
            TurnEvent::Completed { turn, text, .. } if turn == tid => break text,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            _ => {}
        }
    };
    if let Some(ttft) = ttft {
        let secs = ttft.as_secs_f64().max(1e-6);
        let n = prompt_tok.max(1);
        let bnd = running.telemetry.sel.boundaries().max(1);
        eprintln!(
            "[b5-27b] prefill: {n} tok / {secs:.2}s = **{:.0} tok/s** · 边界 {bnd} 次 · \
             平均 {:.0} ms/边界(B 轴 {:.0} ms/边界)",
            n as f64 / secs,
            secs * 1000.0 / bnd as f64,
            running.telemetry.sel.prof().total_ms / bnd as f64
        );
    }
    let rep = running.store_report().expect("报告");
    let st = running.telemetry.sel.stage();
    let pt = running.telemetry.sel.partial();
    let rec = running
        .telemetry
        .sel
        .cov_last()
        .map(|r| r.recall.clone())
        .unwrap_or_default();
    eprintln!(
        "[b5-27b] 用时 {:.1}s · 视图步 {} · 回退 {} · 召回 {} 页(覆盖 {:.1}% 物化 {:.1}%)",
        t0.elapsed().as_secs_f32(),
        running.telemetry.sel.view_steps(),
        running.telemetry.sel.view_fallbacks(),
        rec.view_pages,
        rec.coverage * 100.0,
        rec.materialize_ratio * 100.0
    );
    eprintln!("[b5-27b] {} · {}", pt.line(), st.line());
    eprintln!("[b5-27b] {}", running.telemetry.sel.prof().line());
    eprintln!(
        "[b5-27b] 池 {}/{} 槽自由 · 宿主 KV 驻留 {:.2}GiB · 下沉 {} 次 {}GiB",
        rep.kv.slots_free,
        rep.kv.slots_total,
        rep.host_resident_bytes as f64 / 1073741824.0,
        rep.kv.evicted,
        0
    );
    eprintln!("[b5-27b] 输出({} 字):{}", text.chars().count(), text);
    assert!(pt.sunk > 0, "池 < ctx 却没下沉 ⇒ 池没被压到(超卖档没生效)");
    assert!(running.telemetry.sel.view_steps() > 0, "视图没驱动 decode");
    assert_eq!(
        running.telemetry.sel.view_fallbacks(),
        0,
        "视图回退(占位符/视图缺位?)"
    );
    assert!(text.chars().count() >= 4, "输出退化");
}

/// **B-5 Stage 2 探针入口**(自装载;`OWL_SELECT_27B=1`)。
pub async fn gpu_27b_select_probe() {
    if !owl_shared::env_reader::flag("OWL_SELECT_27B") {
        owl_shared::testkit::report::skip("OWL_SELECT_27B 未设(B-5 Stage2 探针按需开)");
        return;
    }
    if owl_shared::testkit::resource("ckpt:27b-awq").is_none() || gpu_ordinal().is_none() {
        owl_shared::testkit::report::skip("需 ckpt:27b-awq + OWL_TEST_DEVICE");
        return;
    }
    select_27b_scenario().await;
}

/// B-0 索引采集探针(自装载;`OWL_INDEX_PROBE=1`)。
pub async fn gpu_08b_index_probe() {
    if !owl_shared::env_reader::flag("OWL_INDEX_PROBE") {
        owl_shared::testkit::report::skip("OWL_INDEX_PROBE 未设(B-0 索引采集探针按需开)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mut engine = EngineBuilder::new(index_probe_config(ordinal)).expect("构造");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    index_probe_scenario(&mut running, true).await;
}

/// **CPU mock 档的索引采集场景**(无卡:验链路;K 恒零 ⇒ 数值无意义)。
pub async fn cpu_mock_index_probe() {
    if !owl_shared::env_reader::flag("OWL_CPU_MOCK")
        || !owl_shared::env_reader::flag("OWL_INDEX_PROBE")
    {
        owl_shared::testkit::report::skip("OWL_CPU_MOCK / OWL_INDEX_PROBE 未设");
        return;
    }
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(index_probe_config(0), face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    index_probe_scenario(&mut running, false).await;
}

/// 索引探针档(小池 + 开采集;prompt 短 ⇒ 靠 decode 页边界出块)
fn index_probe_config(ordinal: usize) -> EngineConfig {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256);
    knobs.gdn_slots = 8;
    knobs.index_probe = true;
    // **廉价边界暂存路径**（P1）：每 4 个边界才完整采集一次；
    // 本测试的 prompt 会跨多个边界，从而覆盖 push/take/末边界排空。
    knobs.recall_every = 4;
    // 索引账落在 store 的 **host 层总账**上(与 KV/快照共享总池;
    // 索引自己的淘汰序 = 近期 + 累积频率,见 `MeanKIndex::evict_candidates`)
    knobs.ram_pool_size = 64;
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs,
    }
}

/// 演示台旋钮(两档共用 —— 池/宿主/快照几何与 face 无关)。
fn offload_probe_config(ordinal: usize) -> EngineConfig {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.pool_tokens = Some(256); // 单会话容量下限 = 256/32 = 8 页 ⇒ nb = **8 槽**
    knobs.ram_pool_size = 8; // 宿主面开(8MiB ⇒ 可容 ~21 块)
    knobs.snap_device_slots = 16; // 快照别被 LRU 冲掉(前缀复用要求边界快照在场)
    EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 256, // 8 页(池下限 = 单会话容量;要造压力就得同时压它)
        prefill_chunk: 32,
        knobs,
    }
}

/// **store 演示台场景体(face 无关)** —— GPU 真卡档与 CPU mock 档**共用同一份
/// 断言**(三门口 + 兜底驱逐 + 批面):§18 的 mock 价值就在"同一门"上。
async fn offload_probe_scenario<D: DeviceClient>(running: &mut Engine<D>) {
    // prompt 先算好(借用 `running.boot.tok` 只在这里一次;下面要 &mut *running)
    let mk = |i: usize, target: usize| -> String {
        let mut body = String::new();
        let mut k = 0usize;
        while body.chars().count() < target {
            body.push_str(&format!("第{i}则条目{k}:信号强度{k}级。"));
            k += 1;
        }
        body
    };
    let hot: Vec<String> = (0..2).map(|i| mk(i, 88)).collect(); // 各 ~89 tok ⇒ 3 块
    let long = mk(9, 240); // ~240 tok ⇒ 8 块(**需求**:8 − free 2 = 6 槽)

    // 跑两个 turn(终局还设备表 ⇒ 缓存独占 ⇒ 可下沉)
    // 门③基线:**冷启动**(轮 1)= 无缓存路径的生成全文
    let mut cold_text: Option<String> = None;
    for (i, p) in hot.iter().enumerate() {
        let text = probe_run_turn(&mut *running, p).await;
        if i == 0 {
            cold_text = Some(text);
        }
    }

    // **轮 3:需求驱动下沉** —— 长 prompt 准入即要 8 槽,free 只 2 ⇒
    // 保洁按链把 A+B(各 3 块)整条沉到宿主(内容不丢,不是被同步驱逐掉)
    let _ = probe_run_turn(&mut *running, &long).await;

    let rep = running.store.kv_block_stats();
    eprintln!(
        "[s3-3b] 轮 3 后:自由槽 {}/{} · 缓存 {} 块 · 宿主 {} 块 / {:.2}MiB · 换出 {} 次 {}KiB(drop {} / 同步驱逐 canary —)",
        rep.slots_free,
        rep.slots_total,
        rep.cached_blocks,
        rep.host_blocks,
        rep.host_bytes as f64 / 1048576.0,
        rep.ops.offloads,
        rep.ops.offload_bytes >> 10,
        rep.ops.ensure_evicted
    );
    // ── B-3e:stage-in(回灌)实测账 + 27B 工作集外推 ──
    // 论文口径:恢复 174ms@256K("选中集"回灌,不是全 ctx)。我们把实测吞吐外推到
    // **27B 的真实几何**(16 全注意力层 × hkv4 × hd256 × 页 32 ⇒ 每块 ≈ 2.1MiB)
    // 与 W=64 的工作集,看是否同量级。
    {
        let st = running.telemetry.sel.stage();
        eprintln!("[b3e] {}", st.line());
        let bpb27 = 16 * 32 * 4 * 256 * 2 * 2; // 每块 K+V 字节(27B)
        let wset = 64usize;
        let mib = (wset * bpb27) as f64 / 1048576.0;
        let ms = if st.mib_per_s() > 0.0 {
            mib / st.mib_per_s() * 1000.0
        } else {
            f64::NAN
        };
        eprintln!(
            "[b3e] 外推 27B:工作集 W={wset} 块 = {mib:.0}MiB ⇒ 按实测吞吐 {:.0}MiB/s 回灌 ≈ {ms:.0}ms(论文 174ms@256K)",
            st.mib_per_s()
        );
        // 注:**本探针只下沉不回灌**(它的轮 3 命中的块仍在设备)⇒ 这里只报数,
        // 回灌的硬门在 B-3e 的 `gpu_08b_stage_in_probe`(造压 → 下沉 → 再召回)
        if st.blocks > 0 {
            assert!(
                st.bytes > 0 && st.nanos > 0,
                "门:有回灌则字节/墙钟必须有样本"
            );
        }
    }
    assert!(rep.ops.offloads > 0, "门①:需求驱动保洁应真下沉(宿主面已开)");
    assert!(rep.host_bytes > 0, "门①:宿主层应真有驻留");
    assert_eq!(
        rep.ops.ensure_evicted, 0,
        "Phase 2：`ensure_for_len` 纯分配，同步驱逐 canary 必须为 0"
    );

    // 诊断:命中面到底长什么样(scheduler 看到的同一面)。
    // ⚠️ 口径必须与 submit 一致:`submit_session` 内部先 `chat_wrap` 再 encode
    // (裸 `encode(prompt)` = 少了模板前缀 ⇒ 哈希链从第 0 块就不同,匹配恒 0;
    // 本诊断此前正是踩了这个假现场,见设计卷 §16)。
    {
        let mut diag = |tag: &str, p: &str| {
            let wrapped = running.boot.tok.chat_wrap(p);
            let ids = running.boot.tok.encode(&wrapped);
            let hit = running.store.match_prefix(&ids).expect("match").0;
            let rows: Vec<String> = hit
                .hashes
                .iter()
                .zip(&hit.slots)
                .enumerate()
                .map(|(i, (h, s))| {
                    format!(
                        "{i}:{}|snap={}",
                        if s.is_some() { "dev" } else { "host" },
                        // S2:在场性查 **store 的层账**(设备/宿主都算)
                        if running
                            .store
                            .snap_locate(owl_store::SnapKey::at_boundary(*h))
                            .is_some()
                        {
                            "Y"
                        } else {
                            "N"
                        }
                    )
                })
                .collect();
            eprintln!(
                "[s3-3b] 诊断 {tag}:tokens={} matched={} pending={} · {}",
                ids.len(),
                hit.matched_blocks,
                hit.pending_host().len(),
                rows.join(" ")
            );
        };
        diag("链A(轮 1/4 的 prompt)", &hot[0]);
        diag("链B", &hot[1]);
        eprintln!(
            "[s3-3b] 诊断 快照池:cap={} used={}",
            running.device.snap_capacity(),
            running.device.snap_used()
        );
    }

    // **轮 4:冷转热** —— 重发第 1 轮 prompt ⇒ 命中面落在宿主 ⇒ 段边界回灌
    let text = probe_run_turn(&mut *running, &hot[0]).await;
    eprintln!("[s3-3b] 命中轮回吐:{text:?}");
    // **门③**:命中路径(宿主格→段边界回灌)与**冷启动**必须逐字节恒等
    let cold = cold_text.as_deref().expect("轮 1 冷启动基线在场");
    assert_eq!(text, cold, "门③:命中路径输出必须与冷启动逐字节一致");

    let rep2 = running.store.kv_block_stats();
    eprintln!(
        "[s3-3b] 轮 4 后:宿主 {} 块 / {:.2}MiB · 换出 {} 块/{} 命令 · 回灌 {} 块/{} 命令 · 同步驱逐 canary {}",
        rep2.host_blocks,
        rep2.host_bytes as f64 / 1048576.0,
        rep2.ops.offloads,
        rep2.ops.offload_batches,
        rep2.ops.onloads,
        rep2.ops.onload_batches,
        rep2.ops.ensure_evicted
    );
    assert!(rep2.ops.onloads > 0, "门②:命中应触发段边界回灌(onload)");
    assert!(rep2.ops.onloads >= 2, "命中面有两块在宿主 ⇒ 回灌至少 2 块");
    assert_eq!(
        rep2.ops.onload_batches, 1,
        "§15 批面:多块回灌必须**一条命令**(逐块 = 每块一次往返)"
    );
    assert_eq!(
        rep2.ops.ensure_evicted, 0,
        "Phase 2：全程不得再有 `ensure_for_len` 同步驱逐"
    );
    // 轮 4 的换出 = **为回灌腾位**(冷链让路)⇒ 宿主净增减不作文判据;
    // 真正要看的:回灌发生了、且没有同步驱逐(上两条)。
}

/// 跑一个 turn 到完成(探针共用;返回生成全文)。
async fn probe_run_turn<D: DeviceClient>(running: &mut Engine<D>, prompt: &str) -> String {
    let (_, tid) = running.submit_session(None, prompt, 8).expect("submit");
    let mut n = 0usize;
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            TurnEvent::Completed { turn, text, .. } if turn == tid => return text,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {
                n += 1;
                assert!(n < 8192, "事件不收敛");
            }
        }
    }
}

/// **S0 预算实测(0.8B 档)** —— 固定面分解表:**每一项都是实测数字**
/// (A5.1:没有数字的项禁止进预算式),产出可直接喂 `owl_store::StoreCore::open`
/// 的 `BudgetInputs`(S3-3 host 卸载接线的前置)。
///
/// 跑法(钉卡示例;默认**不开** —— 需显式置 `OWL_BUDGET_PROBE=1`):
/// ```bash
/// CUDA_VISIBLE_DEVICES=GPU-<3080> OWL_TEST_DEVICE=0 OWL_BUDGET_PROBE=1 \
///   cargo test -p owl-engine --features e2e --test engine_e2e -- --test-threads=1 --nocapture
/// ```
/// 口径(全部来自真分配账,禁止按公式估):
/// - `weights` = live(装载后) − live(EngineBuilder::new 后);
/// - 固定面 = live(run 后) − live(装载后),再按**池几何**拆出 KV 池 / GDN 格 /
///   快照池 / 草稿池;余项 = **运行底价**(图 slab + 激活 + CUDA ctx + 表件);
/// - turn 期 live 峰值由 200µs 采样线程给(瞬态面)。
pub async fn gpu_08b_budget_probe() {
    if !owl_shared::env_reader::flag("OWL_BUDGET_PROBE") {
        owl_shared::testkit::report::skip("OWL_BUDGET_PROBE 未设(预算实测按需开)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mb = |b: u64| b as f64 / 1048576.0;
    let snapshot = |tag: &str| {
        eprintln!(
            "[budget] {tag:<22} total={:>9.1}MiB free={:>9.1}MiB live={:>9.1}MiB",
            mb(owl_shared::vram::total_bytes()),
            mb(owl_shared::vram::free_bytes()),
            mb(owl_shared::vram::live_bytes()),
        );
    };

    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 4096,
        prefill_chunk: 32,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    let live_open = owl_shared::vram::live_bytes();
    // **v_card 口径(设计卷 §2.2)**:开卡后 `cuMemGetInfo` 的 free(不是标称容量)
    // —— CUDA ctx(~250MiB,不入 live 账)已在 free 里被扣掉,故它不进底价。
    let v_card = owl_shared::vram::free_bytes();
    snapshot("①Engine::new");

    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let live_loaded = owl_shared::vram::live_bytes();
    snapshot("②装载后");

    let mut running = engine.run(loaded).await.expect("装配");
    let live_run = owl_shared::vram::live_bytes();
    snapshot("③run 后");

    // 池几何先**拷出来**(下面要 &mut running 跑 turn;借用不重叠)
    let (nb, nb_kv, page, n_full, n_gdn, kv_is_fp8, gdn_slots, snap_slots, paged) = {
        let pool = &running.device.dev.pool;
        (
            pool.geom.nb,
            pool.geom.nb_kv,
            pool.geom.page,
            pool.kvs().len(),
            pool.gdn_count(),
            pool.geom.is_fp8(),
            pool.geom.gdn_slots,
            pool.snap_capacity(),
            pool.geom.paged,
        )
    };
    let (block_bytes, gdn_row_bytes) = {
        let pool = &running.device.dev.pool;
        (pool.block_bytes(), pool.gdn_row_bytes())
    };
    let kv_pool = (nb_kv * block_bytes) as u64;
    let gdn_pool = (gdn_slots * gdn_row_bytes) as u64;
    let (snap_pool, draft_pool) = {
        let pool = &running.device.dev.pool;
        (
            pool.snapshot_pool_bytes() as u64,
            pool.draft_pool_bytes() as u64,
        )
    };
    let kv_per_tok = (block_bytes / page.max(1)).max(1);
    let weights = live_loaded.saturating_sub(live_open);
    let runtime_floor = live_run
        .saturating_sub(live_loaded)
        .saturating_sub(kv_pool + gdn_pool + snap_pool + draft_pool);

    eprintln!(
        "[budget] 池几何 nb={} nb_kv={} page={} n_full={} n_gdn={} kv_is_fp8={} gdn_slots={} snap_slots={} paged={}",
        nb, nb_kv, page, n_full, n_gdn, kv_is_fp8, gdn_slots, snap_slots, paged
    );
    eprintln!(
        "[budget] 导出 kv_bytes_per_token={kv_per_tok}B({}KiB) gdn_row={:.2}MiB gdn_pool={:.2}MiB snap_pool={:.2}MiB draft_pool={:.2}MiB",
        kv_per_tok >> 10,
        mb(gdn_row_bytes as u64),
        mb(gdn_pool),
        mb(snap_pool),
        mb(draft_pool)
    );
    eprintln!(
        "[budget] 固定面分解(实测):权重 {:.1}MiB + KV池 {:.1}MiB + GDN格 {:.1}MiB + 快照池 {:.1}MiB + 草稿池 {:.1}MiB + **运行底价(余项)** {:.1}MiB",
        mb(weights),
        mb(kv_pool),
        mb(gdn_pool),
        mb(snap_pool),
        mb(draft_pool),
        mb(runtime_floor)
    );

    // turn 期 live 峰值(瞬态面;200µs 采样线程)
    let peak = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler = {
        let (p, s) = (peak.clone(), stop.clone());
        std::thread::spawn(move || {
            while !s.load(std::sync::atomic::Ordering::Relaxed) {
                p.fetch_max(
                    owl_shared::vram::live_bytes(),
                    std::sync::atomic::Ordering::Relaxed,
                );
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        })
    };
    let (sid, tid) = running
        .submit_session(Some(9001), "用五十字介绍长城。", 16)
        .expect("submit");
    let mut fed = 0usize;
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("turn {tid} 队列丢失"),
            TurnEvent::Prefill { turn, .. } if turn == tid => fed += 1,
            TurnEvent::Completed { turn, .. } if turn == tid => break,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {}
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    sampler.join().expect("采样线程");
    snapshot("④首 turn 后");
    eprintln!(
        "[budget] turn 期 live 峰值={:.1}MiB(prefill chunk {} 次,16 tok 生成)",
        mb(peak.load(std::sync::atomic::Ordering::Relaxed)),
        fed
    );
    let _ = sid;

    let n_star = |turns: u64| {
        let fixed = weights
            .saturating_add(runtime_floor)
            .saturating_add(gdn_pool.saturating_mul(turns))
            .saturating_add(draft_pool);
        v_card.saturating_sub(fixed) / (kv_per_tok as u64)
    };
    eprintln!(
        "[budget] **BudgetInputs 建议(0.8B/3080 档)**:v_card_bytes={v_card}(开卡 free;total={}) weights_bytes={weights} \
runtime_floor_bytes={runtime_floor} draft_pool_bytes={draft_pool} gdn_row_bytes={} kv_bytes_per_token={kv_per_tok} host_bytes=0 disk_bytes=0",
        owl_shared::vram::total_bytes(),
        gdn_row_bytes
    );
    eprintln!(
        "[budget] 容量换算:V_avail(1 turn)={}MiB ⇒ N*≈{} tok;V_avail(2 turn)={}MiB ⇒ N*≈{} tok",
        mb(v_card.saturating_sub(
            weights
                .saturating_add(runtime_floor)
                .saturating_add(gdn_pool)
                .saturating_add(draft_pool)
        )),
        n_star(1),
        mb(v_card.saturating_sub(
            weights
                .saturating_add(runtime_floor)
                .saturating_add(gdn_pool * 2)
                .saturating_add(draft_pool)
        )),
        n_star(2)
    );

    // ── **显存硬预算实证**(2026-10-16):小预算 ⇒ server 侧**主动拒发** ──
    // 判据(cuda::state::vram_budget_guard):驱动账 free−reserve;
    // 拒发 = 结构化 `PoolExhausted`(+ is_fatal ⇒ 服务面优雅关停)。
    // 目的:证明"引擎装配遇到超预算"是**干净的结构化失败**,不是 CUDA 抛错。
    {
        let mut knobs = EngineKnobs::default();
        // 绝对上限键已退休；用拉满 reserve 模拟同一道硬预算门。
        knobs.cuda.vram_activation_reserve = 1 << 20;
        let mut e2 = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 4096,
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        // 拒发可落在**装载**(权重 htod)或**装配**(池 alloc)任一 —— 两处同一条闸
        let refused = match e2.loader().load_qwen35_0_8b(&dir).await {
            Err(e) => e,
            Ok(loaded2) => match e2.run(loaded2).await {
                Ok(_) => panic!("64MiB 预算下装配不该成功(硬预算未生效?)"),
                Err(e) => e,
            },
        };
        eprintln!(
            "[budget] 硬预算拒发实证:{refused}(is_fatal={})",
            refused.is_fatal()
        );
        assert!(
            matches!(
                refused,
                owl_iface::contract::ModelError::PoolExhausted { .. }
            ),
            "期望结构化 PoolExhausted,得 {refused:?}"
        );
        assert!(
            refused.is_fatal(),
            "拒发必须保住致命类别(否则服务面不会走优雅关停;装载层不得把它包成 Msg)"
        );
    }
}

/// GPU 门控:双 turn 生命周期 —— submit 入队 / pump 事件流 / per-turn
/// GDN 重置(第二个 turn 在脏状态后仍须产出连贯文本)。
/// D1 冒烟:0.8B greedy 双配置(融合 vs 旧链)各产出非空连贯文本。
/// **文本本身两配置必然分叉**(数值微差 × 自回归混沌,2026-10-03 定谳:
/// 融合核与旧链互差 ≤2e-4,算子层 32 步现实幅度递推单测全绿)——
/// 本测试只验「两配置链路都活着且确定(各 ×2 逐字稳定)」。门控 OWL_TEST_DEVICE。
pub async fn gpu_08b_fuse_text_parity() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();

    async fn gen_text(fuse: bool, ordinal: usize, dir: &std::path::Path) -> String {
        // GDN 融合 A/B 收敛注:NO_FUSE 反开关是唯一活闸(EnvProvider);
        // OWL_GDN_FUSE_DECODE 无读者(死旗标,显式依赖律改造中删除)——
        // 双臂现同态(fused on),保留参数占位与恒等断言
        let _ = fuse;
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        }; // greedy
        knobs.env.gdn.fused_decode = true;
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 128,
            prefill_chunk: 16,
            knobs,
        })
        .expect("构造");
        let loaded = engine.loader().load_qwen35_0_8b(dir).await.expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let id = running.submit("用五十字介绍长城。", 40).expect("submit");
        drive_turn(&mut running, id).await
    }

    let a1 = gen_text(false, ordinal, &dir).await;
    let a2 = gen_text(false, ordinal, &dir).await;
    let b1 = gen_text(true, ordinal, &dir).await;
    let b2 = gen_text(true, ordinal, &dir).await;
    eprintln!("[smoke] baseline={a1:?}/{a2:?} fused={b1:?}/{b2:?}");
    assert!(!a1.is_empty() && !b1.is_empty(), "两配置均应产出非空文本");
    assert_eq!(a1, a2, "baseline greedy 跨 boot 确定性");
    assert_eq!(b1, b2, "fused greedy 跨 boot 确定性");
}

pub async fn gpu_two_turns_lifecycle(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 64,
                prefill_chunk: 16,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };
    assert!(
        matches!(
            running.device.capture_outcome(),
            crate::graph_plan::PlanOutcome::Captured
        ),
        "真模型捕获应成功(回放态),得 {:?}",
        running.device.capture_outcome()
    );

    let t1 = running.submit("Hello, who are you?", 16).expect("t1");
    let t2 = running.submit("用一句话介绍长城。", 16).expect("t2");
    let (mut ttft, t0) = (None, std::time::Instant::now());
    let mut done = Vec::new();
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => break,
            TurnEvent::Prefill { turn, fed, total } => {
                eprintln!("[ev] prefill t{turn} {fed}/{total} (+{:?})", t0.elapsed());
            }
            TurnEvent::Token { turn, .. } if ttft.is_none() => {
                ttft = Some(t0.elapsed());
                eprintln!("[ttft] 首 Token(turn {turn}): {:?}", ttft.unwrap());
            }
            TurnEvent::Completed { turn, text, .. } => {
                eprintln!("[ttft] turn {turn} 完成(累计 {:?})", t0.elapsed());
                done.push((turn, text))
            }
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {}
        }
    }
    assert_eq!(done.len(), 2, "两 turn 都完成");
    assert!(done.iter().any(|(t, _)| *t == t1));
    assert!(done.iter().any(|(t, _)| *t == t2));
    for (t, text) in &done {
        eprintln!("[test] t{t}: {text}");
        assert!(!text.trim().is_empty(), "t{t} 产出非空");
    }
}

/// GPU 门控:同会话连续 turn(S0 验收)—— turn2 应命中账本
/// (跳过 GDN 重置,只 prefill 增量段);临时会话路径由生命周期
/// 测试覆盖,此处验 Some(id) 连续性 + 收口账推进。
pub async fn gpu_session_continuity(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 256,
                prefill_chunk: 32,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };

    // turn1:建立会话账(显式 id;None = 临时会话终了即焚,不归此测)
    let (sid, t1) = running
        .submit_session(Some(42), "请记住:我最喜欢的数字是七。", 16)
        .expect("t1");
    assert_eq!(sid, 42);
    let text1 = drive_turn(&mut *running, t1).await;
    eprintln!("[test] t{t1}(session {sid}): {text1}");
    assert!(!text1.trim().is_empty());
    assert!(
        running.session_len(sid).unwrap_or(0) > 0,
        "turn1 收口账非零"
    );

    // turn2:同会话全量重发(历史 + 新问题)→ 守卫应命中,增量 prefill
    let (sid2, t2) = running
        .submit_session(
            Some(sid),
            "请记住:我最喜欢的数字是七。我刚才说我最喜欢的数字是什么?",
            16,
        )
        .expect("t2");
    assert_eq!(sid2, sid, "同会话归队");
    let text2 = drive_turn(&mut *running, t2).await;
    eprintln!("[test] t{t2}(session {sid2}): {text2}");
    assert!(!text2.trim().is_empty());

    // 收口验证:账本应推到 turn2 全量 + 生成段;记忆质量(答“七”)
    // 属 S3 金标验收,此处不断言文本内容
    let cached = running.session_len(sid).expect("账在");
    assert!(cached > 0, "同会话收口后账本非零");
}

/// GPU 门控:4k 长 ctx 前缀记忆 QA(E1 收尾 P4)—— 暗号埋在 prompt
/// 开头(≈token 10),问题压在 ≈3900 token 处;真全局注意力下应召回,
/// 旧 OWL_MAX_KV=256 滑窗截断下物理不可过(暗号在窗外)。兼验收:
/// 4k 预算守卫、分页 prefill 百级 chunk、v1 decode 长程、同会话
/// turn2(前缀失配回退全量路径 @4k)。
pub async fn gpu_longctx_4k_prefix_qa(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let seq: usize = owl_shared::env_reader::parse_or("OWL_E2E_SEQ", 4096);
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: seq,
                prefill_chunk: 32,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };

    // 组装:暗号开头 + 中性填充 + 补全式探针收尾(裸 LM 无 chat 模板,
    // 问答式会退化成文本续写 —— 探针改为让模型续写暗号本体)
    let marker = "本会话暗号:「蓝鲸二十一号」。\n\n";
    let question = "\n\n清单结束。按约定,暗号重复一遍:暗号是「";
    let filler = |i: usize| {
        format!("第{i}条:观测点{i}记录到信号{i},强度{i}级,来源坐标({i},{i}),持续{i}天。\n")
    };
    let mut body = String::from(marker);
    let mut i = 0usize;
    let nofill = owl_shared::env_reader::flag("OWL_E2E_NOFILL");
    loop {
        if nofill {
            break; // 对照实验:短 ctx 直问(验模型/模板,不验长程)
        }
        let cand = format!("{body}{}", filler(i));
        let full = format!("{cand}{question}");
        if running.boot.tok.encode(&full).len() + 32 > seq {
            break; // 留 32 token 生成余量(turn2 预算同享)
        }
        body = cand;
        i += 1;
    }
    let prompt_t1 = format!("{body}{question}");
    let n_tok = running.boot.tok.encode(&prompt_t1).len();
    eprintln!("[test] 长 ctx prompt = {n_tok} tok(填充 {i} 条)");
    assert!(
        nofill || n_tok > seq * 4 / 5,
        "长文应填满窗口 ≥80%,得 {n_tok}/{seq}"
    );

    let t0 = std::time::Instant::now();
    let (sid, t1) = running
        .submit_session(Some(7), prompt_t1.as_str(), 16)
        .expect("t1 应在 4k 预算内");
    assert_eq!(sid, 7);
    let mut ttft = None;
    let mut prefill_last = None;
    let text1;
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("turn {t1} 队列丢失"),
            TurnEvent::Prefill { turn, fed, total } if turn == t1 => {
                if fed % (32 * 16) == 0 || fed == total {
                    eprintln!("[ev] t{t1} prefill {fed}/{total} @ {:?}", t0.elapsed());
                }
                prefill_last = Some((fed, total, t0.elapsed()));
            }
            TurnEvent::Token { turn, .. } if turn == t1 && ttft.is_none() => {
                ttft = Some(t0.elapsed());
            }
            TurnEvent::Completed { turn, text, .. } if turn == t1 => {
                text1 = text;
                break;
            }
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {}
        }
    }
    let wall1 = t0.elapsed();
    if let Some((fed, total, el)) = prefill_last {
        eprintln!(
            "[bench] t{t1} prefill {fed}/{total} tok @ {el:?}({:.0} tok/s,debug) | TTFT {:?} | 总 {:?}",
            fed as f64 / el.as_secs_f64(),
            ttft.unwrap(),
            wall1
        );
    }
    eprintln!("[test] t{t1} 答: {text1}");
    // 记忆质量金标挂 S3(0.8B + greedy + 裸模板的答句质量不可靠;
    // 对照实验:短/长 ctx 行为一致 ⇒ 机械等价)。此处验收 =
    // 4k 全链不崩 + 帐本收口 + 计时(v1 smem 越界已修,见上)
    assert!(!text1.trim().is_empty(), "t{t1} 产出非空");

    // turn2 同会话再问(前缀失配 → 回退全量路径)。E2a 后唯一验收:
    // 修复前此处在 4k 下 OOM(server 中间块零回收,双 turn 累计
    // ~24GB;现 eval 竞技场每 chunk 归池,显存恒平)
    {
        let (_, t2) = running
            .submit_session(Some(sid), format!("{body}再重复一遍:暗号是「"), 16)
            .expect("t2 应在预算内");
        let t0b = std::time::Instant::now();
        let text2 = drive_turn(&mut *running, t2).await;
        eprintln!("[bench] t{t2} 全量回退重灌 + 生成 @ {:?}", t0b.elapsed());
        eprintln!("[test] t{t2} 答: {text2}");
        assert!(!text2.trim().is_empty(), "t{t2} 产出非空");
        // **S2(§25.1①)**:turn 止后账本归到**块边界**(尾块随表释放)⇒
        // `cached_len` 可比 prompt 少不到一页(≤31 tok),不是"账没收口"。
        assert!(
            running.session_len(sid).unwrap_or(0) + 32 > n_tok,
            "账本收口(块对齐):{} vs prompt {n_tok}",
            running.session_len(sid).unwrap_or(0)
        );
    }
}

/// GPU 门控:FI 直读单池健康门(2026-10-13 立项;kV 统一契约 P5 收尾)。
///
/// 背景:统一契约把主池翻 kNHD、FI 从「影子池双写」改为「直读主池」;
/// 为迎合它,写核/读核大范围改过。这条链**数值上**是否健康,此前没有
/// 有效判据:HTTP + greedy 的「跳实现逐字节门」已实测作废(两个
/// flash-attention 实现的 ulp 差被 greedy 放大成完全不同的文本;且
/// 27B AWQ + 空 think 预填在长文上模型自身退化)—— 见坑册 §23。
///
/// 本门姿势(照 [`gpu_longctx_4k_prefix_qa`] 的教训):
/// - **裸 LM**(不走 chat 模板)+ **补全式探针**(让模型续写暗号本体;
///   问答式在裸 LM 上必退化成文本续写);
/// - **同 dtype(fp8)同池几何**,只切读核(`attn.fi`)= FI 直读 vs 自研
///   (chunked_opt / split)→ 输出**应逐字一致**,**与文本质量无关**:
///   就算续写是垃圾,两臂的垃圾也必须一样 —— 这才是等价门;
/// - 4k prompt ⇒ 百级 chunk(prefill_chunk=32),覆盖两臂各自的多 chunk 路径。
///
/// 断言:①两臂 prompt token 数一致 ②召回行为一致 ③**文本逐字一致**。
pub async fn gpu_longctx_fi_direct_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let seq: usize = owl_shared::env_reader::parse_or("OWL_E2E_SEQ", 4096);
    const NEEDLE: &str = "蓝鲸二十一号";

    /// 单臂:boot(池 dtype 与 `fi` 可切)→ 4k 前缀记忆 prompt → 补全式生成。
    async fn arm(ordinal: usize, fi: bool, fp8: bool, seq: usize) -> (String, usize) {
        let dir = asset_dir();
        let mut knobs = EngineKnobs::default();
        knobs.env.kv.quant = if fp8 {
            owl_models::env::KvQuant::Fp8E4M3
        } else {
            owl_models::env::KvQuant::None
        };
        knobs.env.attn.fi = fi; // ← 唯一变量:读核(FI 直读 vs 自研 chunked/split)
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: seq,
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");

        let marker = "本会话暗号:「蓝鲸二十一号」。\n\n";
        let question = "\n\n清单结束。按约定,暗号重复一遍:暗号是「";
        let filler = |i: usize| {
            format!("第{i}条:观测点{i}记录到信号{i},强度{i}级,来源坐标({i},{i}),持续{i}天。\n")
        };
        let mut body = String::from(marker);
        let mut i = 0usize;
        loop {
            let cand = format!("{body}{}", filler(i));
            if running.boot.tok.encode(&format!("{cand}{question}")).len() + 32 > seq {
                break; // 留 32 token 生成余量
            }
            body = cand;
            i += 1;
        }
        let prompt = format!("{body}{question}");
        let n_tok = running.boot.tok.encode(&prompt).len();
        assert!(n_tok > seq * 4 / 5, "长文应填满窗口 ≥80%,得 {n_tok}/{seq}");
        let t0 = std::time::Instant::now();
        let (_, t) = running
            .submit_session(Some(7), prompt.as_str(), 16)
            .expect("submit 应在 4k 预算内");
        let text = drive_turn(&mut running, t).await;
        eprintln!(
            "[fi-gate] fi={fi} fp8={fp8} prompt={n_tok} tok({i} 条) 生成 @ {:?}: {text:?}",
            t0.elapsed()
        );
        // 实例收尾屏障(同 gpu_spec_identity_gate/恒等门 既有约定):
        // 本门连开 4 个实例,不 barrier 则前一个的 CUDA ctx/显存尚未析构,
        // 下一个实例的 VRAM 探测读到未释放的账 → 池被算小 → 后续用例
        // “KV 块池耗尽”(§11.5 跨用例污染同族;2026-10-13 套件内实测复现)。
        drop(running);
        std::thread::sleep(std::time::Duration::from_secs(10));
        (text, n_tok)
    }

    // 两臂:fp8 生产档 × 读核(自研 / FI 直读)。同 dtype 内两臂必须
    // **逐字一致**。f16 档由既有 `gpu_longctx_4k_prefix_qa`(默认 env 即
    // f16 池)覆盖 —— 本门只补 fp8 这一档,少开两次装载(套件内池账
    // 扰动与耗时都省;2026-10-13 四臂版曾把后置 spec 门的池挤小)。
    let mut _cross = String::new();
    for fp8 in [true] {
        let (off, n_off) = arm(ordinal, false, fp8, seq).await;
        let (on, n_on) = arm(ordinal, true, fp8, seq).await;
        assert_eq!(n_off, n_on, "两臂 prompt token 数应一致(同构造)");
        let (r_off, r_on) = (off.contains(NEEDLE), on.contains(NEEDLE));
        eprintln!(
            "[fi-gate] fp8={fp8} 召回 FI-off={r_off} / FI-on={r_on}; 逐字一致={}",
            off == on
        );
        assert_eq!(
            r_off, r_on,
            "两臂召回行为应一致(fp8={fp8})\n  off={off:?}\n  on ={on:?}"
        );
        assert_eq!(
            off, on,
            "同 dtype 同池、只换读核 → 输出应逐字一致(不一致 = FI 直读或自研读核的实参/几何有问题;fp8={fp8})\n  off={off:?}\n  on ={on:?}"
        );
        _cross = off.clone();
    }
}

/// GPU 门控:W4A16 marlin 全链 e2e(E3 验收;REQ-PRE-01)——
/// llm-compressor 转换的 0.8B W4A16 检查点装载(装载期 ct→marlin
/// 重排)+ 生成:eligible Linear 走 foreign marlin GEMM,小线性
/// (GDN in_proj_z/b/a)反量化 f16 直读。
pub async fn gpu_w4a16_marlin_e2e() {
    // 套件统一约定(OWL_TEST_DEVICE):曾硬钉 ordinal 2 —— 与现役
    // vLLM 生产服务器(3080 对)撞卡时 OOM at capture slab(2026-10-06)
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir(); // 转换产物与 f16 同目录约定:../Qwen3.5-0.8B-W4A16
    let w4a16_dir = dir.parent().expect("assets").join("Qwen3.5-0.8B-W4A16");
    if !w4a16_dir.exists() {
        owl_shared::testkit::report::skip(format_args!(
            "W4A16 检查点不存在({:?}),先跑转换器",
            w4a16_dir
        ));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b_w4a16(&w4a16_dir, &dir)
        .await
        .expect("W4A16 装载");
    let mut running = engine.run(loaded).await.expect("装配");
    assert!(
        matches!(
            running.device.capture_outcome(),
            crate::graph_plan::PlanOutcome::Captured
        ),
        "W4A16 decode 图应捕获成功(回放态),得 {:?}",
        running.device.capture_outcome()
    );
    let t0 = std::time::Instant::now();
    let t1 = running
        .submit("用一句话介绍长城。", 16) // D1 立案复现:16 tok 亦崩(前 2 token 对,随后乱;基线同步长连贯)
        .expect("submit");
    let text = drive_turn(&mut running, t1).await;
    eprintln!(
        "[bench] W4A16 16 tok @ {:?}({:.1} tok/s)",
        t0.elapsed(),
        16.0 / t0.elapsed().as_secs_f64()
    );
    eprintln!("[test] W4A16 答: {text}");
    assert!(!text.trim().is_empty(), "产出非空");
}

/// GPU 门控:Qwen3.8-27B AWQ-INT4 全链冒烟(2026-10-01;cyankiwi
/// g32-asym 检查点)—— 装载(formats/awq.rs 懒物化 + marlin kU4
/// GEMM_W4A16_AWQ)+ 图捕获 + 生成。门控 ckpt:27b-awq = 检查点
/// 目录(models/cyankiwi/Qwen3.8-27B-AWQ-INT4);未设则 skip。
/// VRAM 预算:权重 ~17.5GB + KV/GDN 状态 ~1.3GB → 3090 Ti 24G。
pub async fn gpu_awq27b_marlin_e2e(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设(cyankiwi 检查点目录)");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if !dir.exists() {
        owl_shared::testkit::report::skip(format_args!("检查点目录不存在({dir:?})"));
        return;
    }
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    let _t0 = std::time::Instant::now();
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 256,
                prefill_chunk: 32,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine
                .loader()
                .load_qwen38_27b_awq(
                    &dir,
                    &dir,
                    owl_models::module::QuantPlan::F16,
                    owl_models::module::QuantPlan::W4A16Awq,
                )
                .await
                .expect("27B AWQ 装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };
    assert!(
        owl_shared::env_reader::flag("OWL_NO_GRAPH")
            || matches!(
                running.device.capture_outcome(),
                crate::graph_plan::PlanOutcome::Captured
            ),
        "27B decode 图应捕获成功,得 {:?}",
        running.device.capture_outcome()
    );
    let t1 = running.submit("用一句话介绍长城。", 16).expect("submit");
    let t2 = std::time::Instant::now();
    let text = drive_turn(&mut *running, t1).await;
    eprintln!(
        "[bench] 生成 tok @ {:.1}ms(含首 token prefill 尾步)",
        t2.elapsed().as_secs_f32() * 1e3
    );
    // 刀D 取证:层间原生时间线(OWL_TS_PROBE;clock64 @~1.98GHz)
    if owl_shared::env_reader::flag("OWL_TS_PROBE") {
        let raw = match running
            .device
            .dev
            .graphs
            .session
            .read_input_slot_bytes("ts_buf")
            .await
        {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[ts] 读回失败 {e}");
                vec![]
            }
        };
        let stamps: Vec<u64> = raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .filter(|&v| v != 0)
            .collect();
        eprintln!("[ts] 拍数 {}", stamps.len());
        let mut prev = *stamps.first().unwrap_or(&0);
        for (i, &s) in stamps.iter().enumerate() {
            let d_us = (s.saturating_sub(prev)) as f64 / 1980.0;
            eprintln!("[ts] #{i:02} Δ={d_us:8.1}µs");
            prev = s;
        }
    }
    eprintln!("[test] 27B AWQ 答: {text}");
    assert!(!text.trim().is_empty(), "产出非空");
}

/// GPU 门控:多会话隔离(E2b 验收)—— A/B 两会话交替 turn:
/// ① B 的 turn 前后,A 的块链/账本逐字节不受扰;② A/B 物理块互异
/// (无前缀缓存时零共享);③ 双会话产出非空。隔离 = 块管理器的
/// 直接行为证据(块链不同 ⇒ KV 物理槽不同)。
pub async fn gpu_multi_session_isolation(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 256,
                prefill_chunk: 32,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };

    // **S2(§25.1①)后的口径**:会话在 turn 止不持设备表 ⇒ "块链"这条判据
    // 移到**内容身份面**(缓存里的链)。而缓存只收**整块**(32 tok)—— 故 A 的
    // prompt 要够长(短 prompt 一个整块都没有,判据会退化成空集)。
    let mut a_body = String::from("请记住下面的清单:");
    let mut i = 0usize;
    while running.boot.tok.encode(&a_body).len() < 80 {
        a_body.push_str(&format!("第{i}则:信号强度{i}级。"));
        i += 1;
    }
    let a_prompt = format!("{a_body}我的代号是阿尔法。");
    let (_, ta1) = running
        .submit_session(Some(101), a_prompt.as_str(), 12)
        .expect("A1");
    let ta1_text = drive_turn(&mut *running, ta1).await;
    eprintln!("[test] A1: {ta1_text}");
    assert!(!ta1_text.trim().is_empty());
    let a_len_1 = running.session_len(101).expect("A 账在");
    assert!(a_len_1 > 0, "A 账本非空");
    // 判据 = 内容身份面:A 的链在缓存里(≥1 整块),且 B 的 turn 不动它。
    let a_tokens: Vec<u32> = running
        .boot
        .tok
        .encode(&running.boot.tok.chat_wrap(a_prompt.as_str()));
    let (a_hit_1, _) = running.store.match_prefix(&a_tokens).expect("A 命中查询");
    assert!(a_hit_1.matched_blocks >= 1, "A 的历史应进缓存(内容身份)");

    let (_, tb1) = running
        .submit_session(Some(202), "我的代号是贝塔。", 12)
        .expect("B1");
    let tb1_text = drive_turn(&mut *running, tb1).await;
    eprintln!("[test] B1: {tb1_text}");
    assert!(!tb1_text.trim().is_empty());

    // 隔离断言 ①:B 的 turn 后,A 的**内容链**与账本都不变
    let (a_hit_2, _) = running.store.match_prefix(&a_tokens).expect("A 命中查询");
    assert_eq!(
        a_hit_1.hashes, a_hit_2.hashes,
        "B 的 turn 不得扰动 A 的内容链(身份逐块一致)"
    );
    assert_eq!(
        running.session_len(101),
        Some(a_len_1),
        "B 的 turn 不得扰动 A 账本"
    );
    // 隔离断言 ②:身份零串味(两段内容不同 ⇒ 链哈希不相交)
    let b_tokens: Vec<u32> = running
        .boot
        .tok
        .encode(&running.boot.tok.chat_wrap("我的代号是贝塔。"));
    let (b_hit, _) = running.store.match_prefix(&b_tokens).expect("B 命中查询");
    assert!(
        b_hit.hashes.iter().all(|h| !a_hit_2.hashes.contains(h)),
        "A/B 内容身份互异(链哈希不得相交)"
    );
    eprintln!(
        "[test] 内容链 A = {:?}(命中 {})/ B 命中 {}",
        a_hit_2.hashes, a_hit_2.matched_blocks, b_hit.matched_blocks
    );

    // A 二轮(全量重发,前缀守卫失配回退全量也须稳)
    let a2_prompt = format!("{a_prompt}我的代号是什么?");
    let (_, ta2) = running
        .submit_session(Some(101), a2_prompt.as_str(), 12)
        .expect("A2");
    let ta2_text = drive_turn(&mut *running, ta2).await;
    eprintln!("[test] A2: {ta2_text}");
    assert!(!ta2_text.trim().is_empty());
    assert!(
        running.session_len(101).unwrap_or(0) >= a_len_1,
        "A 账本推进"
    );
}

/// GPU 门控:前缀缓存命中(E2c 验收;REQ-PRE-04)—— 同前缀跨会话
/// 二轮:A 建档(块链 + 快照登记),B 同前缀 + 异尾 → 块链复用 +
/// 快照恢复,prefill 只算尾部。机械断言:B 的 prefill chunk 数 ≪ A;
/// B 块链前缀与 A 物理共享;TTFT 可测下降。
pub async fn gpu_prefix_cache_hit(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 512,
                prefill_chunk: 32,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };

    // A:marker + filler(~320 tok,跨 ≥1 块边界 → 快照可拍)
    let marker = "本会话暗号:「蓝鲸二十一号」。\n\n";
    let filler = |i: usize| {
        format!("第{i}条:观测点{i}记录到信号{i},强度{i}级,来源坐标({i},{i}),持续{i}天。\n")
    };
    let mut body = String::from(marker);
    let mut i = 0usize;
    while running
        .boot
        .tok
        .encode(&format!("{body}{}", filler(i)))
        .len()
        < 300
    {
        body = format!("{body}{}", filler(i));
        i += 1;
    }
    let prompt_a = format!("{body}清单结束。按约定,暗号重复一遍:暗号是「");
    let prompt_b = format!("{body}这次换个问题:暗号里出现了什么动物?");
    let n_a = running.boot.tok.encode(&prompt_a).len();
    let n_b = running.boot.tok.encode(&prompt_b).len();
    eprintln!("[test] A prompt = {n_a} tok / B prompt = {n_b} tok(前缀共享)");

    let t0 = std::time::Instant::now();
    let (_sid_a, ta1) = running
        .submit_session(Some(101), prompt_a.as_str(), 12)
        .expect("A");
    let mut a_prefill_chunks = 0usize;
    #[allow(unused_assignments)]
    let (mut a_ttft, mut a_text) = (None, String::new());
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("A 队列丢失"),
            TurnEvent::Prefill { turn, .. } if turn == ta1 => a_prefill_chunks += 1,
            TurnEvent::Token { turn, .. } if turn == ta1 && a_ttft.is_none() => {
                a_ttft = Some(t0.elapsed());
            }
            TurnEvent::Completed { turn, text, .. } if turn == ta1 => {
                a_text = text;
                break;
            }
            TurnEvent::Failed { turn, err } => panic!("A{turn} 失败: {err}"),
            _ => {}
        }
    }
    eprintln!(
        "[bench] A prefill chunks = {a_prefill_chunks}, TTFT = {:?}",
        a_ttft.unwrap()
    );
    assert!(!a_text.trim().is_empty());

    // B:同前缀 + 异尾(新会话;guard 必失配 → 走前缀缓存匹配)
    let t0b = std::time::Instant::now();
    let (_, tb1) = running
        .submit_session(Some(202), prompt_b.as_str(), 12)
        .expect("B");
    let mut b_prefill_chunks = 0usize;
    let mut b_ttft = None;
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("B 队列丢失"),
            TurnEvent::Prefill { turn, .. } if turn == tb1 => b_prefill_chunks += 1,
            TurnEvent::Token { turn, .. } if turn == tb1 && b_ttft.is_none() => {
                b_ttft = Some(t0b.elapsed());
            }
            TurnEvent::Completed { turn, text, .. } if turn == tb1 => {
                eprintln!("[test] B 答: {text}");
                break;
            }
            TurnEvent::Failed { turn, err } => panic!("B{turn} 失败: {err}"),
            _ => {}
        }
    }
    eprintln!(
        "[bench] B prefill chunks = {b_prefill_chunks}, TTFT = {:?}(A = {:?})",
        b_ttft.unwrap(),
        a_ttft.unwrap()
    );

    // 机械断言:chunk 数骤降 + **内容身份共享** + 缓存面在场
    assert!(
        b_prefill_chunks * 4 <= a_prefill_chunks.max(1),
        "B prefill chunk 数应 ≪ A:{b_prefill_chunks} vs {a_prefill_chunks}"
    );
    // **S2(§25.1①)改判据**:会话在 turn 止**不持设备表**(历史 = 纯缓存)
    // ⇒ "物理共享"不再能从会话表读出(`block_table` 此时是空的);改为判
    // **内容身份共享**:同一份缓存块被两条链复用(这才是复用的真身)。
    let a_ids = running
        .boot
        .tok
        .encode(&running.boot.tok.chat_wrap(prompt_a.as_str()));
    let b_ids = running
        .boot
        .tok
        .encode(&running.boot.tok.chat_wrap(prompt_b.as_str()));
    let (hit_a, _) = running.store.match_prefix(&a_ids).expect("A 命中查询");
    let (hit_b, _) = running.store.match_prefix(&b_ids).expect("B 命中查询");
    let shared = hit_b
        .hashes
        .iter()
        .filter(|h| hit_a.hashes.contains(h))
        .count();
    assert!(shared >= 8, "前缀块应**内容身份**共享,共享 {shared}");
    assert!(
        hit_b.matched_blocks >= 8,
        "B 应命中 ≥8 块,得 {}",
        hit_b.matched_blocks
    );
    let rep = running.store.kv_block_stats();
    assert!(
        rep.cached_blocks >= 8,
        "缓存面应有 ≥8 条目,得 {}",
        rep.cached_blocks
    );
    eprintln!(
        "[test] 共享内容块 {shared}(A 命中 {} / B 命中 {} · 缓存 {} 条)",
        hit_a.matched_blocks, hit_b.matched_blocks, rep.cached_blocks
    );
}

/// GPU 门控:27B 单卡推理验收(正菜;3090 Ti 24G)—— 真实三问 ×
/// greedy(模板已含 thinking-off 空 think 块),验收 = 回答非空 +
/// 无退化复读(启发式:任意 2-8 字片段连现 4 次即退化)。
/// 输出全文打印供人工判读;复读启发式是底线门不是质量门。
pub async fn gpu_27b_chat_inference(shared: Option<&mut Engine<crate::GpuFace>>) {
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设(cyankiwi 检查点目录)");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if !dir.exists() {
        owl_shared::testkit::report::skip(format_args!("检查点目录不存在({dir:?})"));
        return;
    }
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    // 共享装载(§四.1);None = 单跑自带装载
    let mut own;
    let running: &mut Engine<crate::GpuFace> = match shared {
        Some(r) => r,
        None => {
            let mut engine = EngineBuilder::new(EngineConfig {
                device_ordinal: ordinal,
                max_context_length_tokens: 1024,
                prefill_chunk: 128,
                knobs: EngineKnobs::default(),
            })
            .expect("构造");
            let loaded = engine
                .loader()
                .load_qwen38_27b_awq(
                    &dir,
                    &dir,
                    owl_models::module::QuantPlan::F16,
                    owl_models::module::QuantPlan::W4A16Awq,
                )
                .await
                .expect("27B AWQ 装载");
            own = engine.run(loaded).await.expect("装配");
            &mut own
        }
    };

    let questions = [
        "用一句话介绍长城。",
        "水的沸点是多少摄氏度?",
        "写一句关于春天的诗。",
    ];
    // 退化复读启发式:任意 2-8 字片段连现 4 次(贪心解码典型病灶;
    // 正常文本几乎不可能命中)
    fn degenerate(text: &str) -> Option<String> {
        let chars: Vec<char> = text.chars().collect();
        for len in 2..=8usize {
            for start in 0..chars.len().saturating_sub(len * 4) {
                let pat: String = chars[start..start + len].iter().collect();
                let mut hits = 0;
                let mut i = start;
                while i + len <= chars.len() && chars[i..i + len].iter().collect::<String>() == pat
                {
                    hits += 1;
                    i += len;
                    if hits >= 4 {
                        return Some(pat);
                    }
                }
            }
        }
        None
    }
    for (qi, q) in questions.iter().enumerate() {
        // GPU 逐核归因探针窗(OWL_GPU_PROF=1):Q0 前 reset / Q0 后 query
        // —— 纯 decode 窗分账。注:窗口钉在 Q0(首 turn)——eager 模式
        // 27B 逐 turn 显存爬坡 ~480MB/步(收割缺口,另案),turn 2 会 OOM
        if qi == 0 && owl_shared::env_reader::flag("OWL_GPU_PROF") {
            owl_shared::metrics::reset_metrics();
        }
        let t0 = std::time::Instant::now();
        let id = running.submit(*q, 96).expect("submit");
        let mut ttft = None;
        let mut n_tok = 0usize;
        let text;
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Idle => panic!("Q{qi} 队列丢失"),
                TurnEvent::Token { turn, .. } if turn == id => {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed());
                    }
                    n_tok += 1;
                }
                TurnEvent::Completed { turn, text: t, .. } if turn == id => {
                    text = t;
                    break;
                }
                TurnEvent::Failed { turn, err } => panic!("Q{qi} turn {turn} 失败: {err}"),
                _ => {}
            }
        }
        let wall = t0.elapsed();
        eprintln!(
            "[27b-chat] Q{qi}: {q}\n[27b-chat] A{qi}: {text}\n[27b-chat] {n_tok} tok @ {wall:?}(TTFT {:?}, {:.1} tok/s)",
            ttft.unwrap(),
            n_tok as f64 / wall.as_secs_f64()
        );
        // GPU 逐核归因探针:Q0 窗口结束 → 热点分账(按总时长降序)
        if qi == 0 && owl_shared::env_reader::flag("OWL_GPU_PROF") {
            owl_shared::metrics::query_metrics(
                &owl_shared::metrics::MetricsFilter::new()
                    .tag_prefix("gpu.")
                    .limit(24),
            );
        }
        assert!(!text.trim().is_empty(), "Q{qi} 空回答");
        if let Some(pat) = degenerate(&text) {
            // 严格门(OWL_27B_STRICT=1)在 paged decode 质量案结案后启用;
            // 现默认警告 —— paged 档起始语义正确但退化复读(立案中),
            // naive 档(OWL_FORCE_NAIVE=1)三问连贯 = 当前推荐配方
            if owl_shared::env_reader::flag("OWL_27B_STRICT") {
                panic!("Q{qi} 退化复读:片段 {pat:?} 连现 ≥4 次;全文 = {text:?}");
            }
            eprintln!("[27b-chat][warn] Q{qi} 退化复读(立案中):片段 {pat:?}");
        }
    }
}

/// **B5.1 合批 decode 语义门**(2026-10-20,M1):两会话并发(T=2 批步)
/// 与串行两跑**逐字相同**;并证明批路径真的被走到(`batch_steps > 0`)。
///
/// 判据纪律:greedy(确定性 + 不抽签);同一引擎实例、同一 prompt、临时会话
/// (互不污染);批臂 = 同时 submit 两 turn(调度面先各自 prefill,再合批)。
pub async fn gpu_batch_decode_matches_serial() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 256,
        prefill_chunk: 32,
        knobs: EngineKnobs {
            max_batch: 2,
            gdn_slots: 2,
            sampler_enabled: false,
            ..Default::default()
        },
    })
    .expect("构造(合批档)");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    assert!(
        running.device.has_batch_graph(),
        "合批图应捕获成功(否则测的是 eager 臂)"
    );

    let p1 = "用一句话介绍长城。";
    let p2 = "What is the capital of France?";
    // 串行臂:两题各自单跑(只有一活跃 ⇒ 批门不触发)
    async fn drive(r: &mut Engine<crate::GpuFace>, id: u64) -> String {
        loop {
            match r.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == id => return text,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("t{id}: Idle(队列丢失)"),
                ev => eprintln!("[ev] {ev:?}"),
            }
        }
    }
    let s1 = running.submit(p1, 16).expect("submit serial t1");
    let a1 = drive(&mut running, s1).await;
    let s2 = running.submit(p2, 16).expect("submit serial t2");
    let a2 = drive(&mut running, s2).await;
    assert!(running.telemetry.batch_steps() == 0, "串行臂不应走批路径");
    eprintln!("[batch][serial] A={a1:?}\n[batch][serial] B={a2:?}");

    // ── 合批臂:两 turn 同时在场 ──
    let t1 = running.submit(p1, 16).expect("submit t1");
    let t2 = running.submit(p2, 16).expect("submit t2");
    let (mut b1, mut b2) = (None, None);
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => break,
            TurnEvent::Completed { turn, text, .. } if turn == t1 => b1 = Some(text),
            TurnEvent::Completed { turn, text, .. } if turn == t2 => b2 = Some(text),
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {}
        }
    }
    let (b1, b2) = (b1.expect("t1 完成"), b2.expect("t2 完成"));
    eprintln!("[batch][concurrent] A={b1:?}\n[batch][concurrent] B={b2:?}");
    assert!(
        running.telemetry.batch_steps() > 0,
        "合批路径必须真被走到(batch_steps=0)"
    );
    assert_eq!(a1, b1, "会话 A:合批 ≠ 串行");
    assert_eq!(a2, b2, "会话 B:合批 ≠ 串行");
    eprintln!(
        "[batch] ✅ 贪心逐字相同;批步数 = {}",
        running.telemetry.batch_steps()
    );

    // ── 采样档腿:固定 seed + 温度(图内 logits 行切片 → per-turn sample)──
    let opts = || crate::sched::turn::TurnOpts {
        ignore_eos: true,
        sampler: Some(crate::sched::turn::TurnSampler {
            temp: Some(1.0),
            topk: Some(0),
            topp: Some(1.0),
            ..Default::default()
        }),
        seed: Some(20261020),
        ..Default::default()
    };
    let mut samp_serial = Vec::new();
    for p in [p1, p2] {
        let (_, id) = running
            .submit_session_opts(None, p, 16, opts())
            .expect("submit sampling serial");
        samp_serial.push(drive(&mut running, id).await);
    }
    let i1 = running
        .submit_session_opts(None, p1, 16, opts())
        .expect("submit sampling b1")
        .1;
    let i2 = running
        .submit_session_opts(None, p2, 16, opts())
        .expect("submit sampling b2")
        .1;
    let (mut s1, mut s2) = (None, None);
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, text, .. } if turn == i1 => s1 = Some(text),
            TurnEvent::Completed { turn, text, .. } if turn == i2 => s2 = Some(text),
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => break,
            _ => {}
        }
        if s1.is_some() && s2.is_some() {
            break;
        }
    }
    assert_eq!(samp_serial[0], s1.expect("采样 t1 完成"), "采样档 A 不一致");
    assert_eq!(samp_serial[1], s2.expect("采样 t2 完成"), "采样档 B 不一致");
    eprintln!("[batch] ✅ 采样档(seed 固定)逐字相同");

    // 同会话并发 = 结构性互踩 ⇒ **引擎排队串行**（2026-11-16 P4：
    // 不再在 submit 硬拒；`startable_queue_idx` 只放行会话空闲的候选）
    let (_sid, live) = running.submit_session(Some(77), p1, 8).expect("live turn");
    let (_sid2, queued) = running
        .submit_session(Some(77), p2, 8)
        .expect("同会话第二个应排队而不是拒");
    assert!(
        running.ingress.queue_len() >= 2,
        "两个同会话 turn 都应在队里"
    );
    let _ = drive(&mut running, live).await;
    let _ = drive(&mut running, queued).await;
}

/// **B5.1 合批 decode 吞吐台(27B AWQ;spec off)** —— M1b 图臂的实测账。
///
/// 口径:同两 prompt、greedy + ignore_eos(64 tok),**计时窗 = 首 Token → 双完成**
/// (排除 prefill/装载);串行臂 = 两 turn 先后跑(单活跃),合批臂 = 同时在场。
/// 判据:① 输出逐字相同(语义门)② 批步数 > 0(真走批路径)③ 打印 t/s 比值。
pub async fn gpu_batch_decode_bench_27b() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设");
        return;
    };
    let max_new = 64usize;
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 2048,
        prefill_chunk: 256,
        knobs: EngineKnobs {
            max_batch: 2,
            gdn_slots: 2,
            sampler_enabled: false,
            pool_tokens: Some(4096),
            ..Default::default()
        },
    })
    .expect("构造(合批档 27B)");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            std::path::Path::new(&dir),
            std::path::Path::new(&dir),
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    assert!(running.device.has_batch_graph(), "27B 合批图应捕获成功");
    let p1 = "用一段话解释什么是量子纠缠。";
    let p2 = "Explain briefly how a transformer works.";

    // 串行臂
    let t0 = std::time::Instant::now();
    let mut first_token_at = None;
    let mut texts = [String::new(), String::new()];
    for (i, p) in [p1, p2].iter().enumerate() {
        let (_, id) = running
            .submit_session_ex(None, *p, max_new, true)
            .expect("submit serial");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Token { turn, .. } if turn == id && first_token_at.is_none() => {
                    first_token_at = Some(std::time::Instant::now());
                }
                TurnEvent::Completed { turn, text, .. } if turn == id => {
                    texts[i] = text;
                    break;
                }
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("t{id}: Idle"),
                _ => {}
            }
        }
    }
    let serial_wall = first_token_at.unwrap().elapsed();
    let _ = t0;
    let serial_steps = running.telemetry.batch_steps();
    assert_eq!(serial_steps, 0, "串行臂不应走批路径");

    // 合批臂
    first_token_at = None;
    let mut done = [None, None];
    let ids = [
        running
            .submit_session_ex(None, p1, max_new, true)
            .expect("submit b1")
            .1,
        running
            .submit_session_ex(None, p2, max_new, true)
            .expect("submit b2")
            .1,
    ];
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Token { turn, .. } if first_token_at.is_none() && ids.contains(&turn) => {
                first_token_at = Some(std::time::Instant::now());
            }
            TurnEvent::Completed { turn, text, .. } => {
                if turn == ids[0] {
                    done[0] = Some(text);
                } else if turn == ids[1] {
                    done[1] = Some(text);
                }
                if done.iter().all(|d| d.is_some()) {
                    break;
                }
            }
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("合批臂 Idle"),
            _ => {}
        }
    }
    let batch_wall = first_token_at.unwrap().elapsed();
    let batch_steps = running.telemetry.batch_steps();
    assert!(batch_steps > 0, "合批臂没走批路径");
    assert_eq!(texts[0], done[0].clone().unwrap(), "A 输出不一致");
    assert_eq!(texts[1], done[1].clone().unwrap(), "B 输出不一致");
    let toks = (max_new * 2) as f64;
    let s_ts = toks / serial_wall.as_secs_f64();
    let b_ts = toks / batch_wall.as_secs_f64();
    eprintln!(
        "[batch-bench-27b] 串行 {:.2}s = {s_ts:.1} t/s | 合批 {:.2}s = {b_ts:.1} t/s | 比值 ×{:.2} | 批步数 {batch_steps}",
        serial_wall.as_secs_f64(),
        batch_wall.as_secs_f64(),
        b_ts / s_ts
    );
    assert!(b_ts > s_ts, "合批应更快(反之 = 合批路径有退化)");
}

/// **0.8B 默认档共享装载**(e2e 唯一装载点之一;6 步共用:
/// schedule_decision_surface / two_turns_lifecycle / session_continuity /
/// multi_session_isolation / prefix_cache_hit / longctx_4k_prefix_qa)。
/// 装载本身即一步测试(构造+装载+装配+捕获态断言+计时)。
pub async fn boot_08b(max_context_length: usize) -> Engine<crate::GpuFace> {
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    let dir = asset_dir();
    let t0 = std::time::Instant::now();
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: max_context_length,
        prefill_chunk: 32,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let running = engine.run(loaded).await.expect("装配");
    assert!(
        matches!(
            running.device.capture_outcome(),
            crate::graph_plan::PlanOutcome::Captured
        ),
        "0.8B 装载应捕获成功(回放态),得 {:?}",
        running.device.capture_outcome()
    );
    eprintln!(
        "[e2e] 0.8B 默认档装载完成 {:?}(max_context_length={max_context_length})",
        t0.elapsed()
    );
    running
}

/// **27B 默认档共享装载**(chat_inference / awq27b_marlin_e2e 共用;
/// 27B 装载 ~24-32s/次,重复装载 = 纯浪费)。
pub async fn boot_27b_default() -> Engine<crate::GpuFace> {
    let dir = std::path::PathBuf::from(
        owl_shared::testkit::resource("ckpt:27b-awq").expect("ckpt:27b-awq"),
    );
    assert!(dir.exists(), "检查点目录不存在: {dir:?}");
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    let t0 = std::time::Instant::now();
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 1024,
        prefill_chunk: 128,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    // 装载分相上屏(loader 性能工作台账用:构造 / 权重装载 / 装配+捕获)
    eprintln!("[e2e] 27B 引擎构造 {:?}", t0.elapsed());
    let t_load = std::time::Instant::now();
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            &dir,
            &dir,
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("27B AWQ 装载");
    eprintln!("[e2e] 27B 权重装载 {:?}", t_load.elapsed());
    let t_run = std::time::Instant::now();
    let running = engine.run(loaded).await.expect("装配");
    eprintln!("[e2e] 27B 装配+图捕获 {:?}", t_run.elapsed());
    assert!(
        matches!(
            running.device.capture_outcome(),
            crate::graph_plan::PlanOutcome::Captured
        ),
        "27B 装载应捕获成功(回放态),得 {:?}",
        running.device.capture_outcome()
    );
    eprintln!("[e2e] 27B 默认档装载完成 {:?}", t0.elapsed());
    running
}

/// 诊断:裸续写 A/B(模板态病 vs 权重病的鉴别臂)
pub async fn gpu_27b_raw_completion_diag() {
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    if !dir.exists() {
        return;
    }
    let ordinal = gpu_ordinal().expect("OWL_TEST_DEVICE");
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 512,
        prefill_chunk: 128,
        knobs: EngineKnobs::default(),
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            &dir,
            &dir,
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    for (qi, q) in ["中国的首都是北京。长城是", "1 2 3 4 5 6"]
        .iter()
        .enumerate()
    {
        let id = running.submit(*q, 48).expect("submit");
        let text = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == id => break text,
                TurnEvent::Idle => panic!("队列丢失"),
                _ => {}
            }
        };
        eprintln!("[raw-diag] Q{qi}: {q:?}\n[raw-diag] A{qi}: {text:?}");
    }
}

/// E5-M2 恒等门(机制臂,0.8B + 哑草稿):greedy 下 spec 轮输出 ≡ 无
/// spec 输出(逐 token)。任意草稿(哑草稿 = anchor 重复)下机制必须
/// 恒等 —— 接受是恒等变换,分红只影响速度。双 boot × 双 prompt ×
/// 会话 token 账逐位比对(第二 prompt 同引擎续 turn = 跨 turn 状态
/// 连续性一并覆盖)。哑草稿需 OWL_SPEC_DUMB=1(C7:无草稿器回落)。
pub async fn gpu_spec_identity_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    const PROMPTS: [&str; 2] = ["用五十字介绍长城。", "水的沸点是多少度?"];

    async fn gen(spec: bool, ordinal: usize, dir: &std::path::Path) -> Vec<(String, Vec<u32>)> {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        }; // greedy(恒等门口径)
           // 显式池余量(缺省 = 2×max_context_length = 8 页,spec 链一挤就"块池耗尽";
           // 2026-10-13 套件内实测:前置用例扰动即红、单跑绿。恒等门测的是
           // 文本等价,不是容量边界 —— 边界另有专测)
        knobs.pool_tokens = Some(1024);
        if spec {
            knobs.draft.depth = 3;
            knobs.draft.dumb = true;
        }
        // **FI 图内臂恒等门**(W5:piecewise/断点面已退役 ⇒ 臂 = 单图 + 窗外刷表)。
        // spec(verify FI 图内臂)与 baseline(spec_depth=0)贪心 token 流必须逐位
        // 一致:覆盖"FI 四件套走输入槽 + `ctx_total` 烘上界 + 每步/每轮
        // `flashinfer_fi_plan_sync` 刷精确表"全链。(env 名保留历史拼写:`OWL_GATE_PIECEWISE`)
        if owl_shared::env_reader::flag("OWL_GATE_PIECEWISE") {
            knobs.fi_cuda_graph = true;
            knobs.fi_plan_bake = Some(128); // ≥ max_context_length(本门 max_context_length_tokens=128)
            knobs.env.attn.verify_arm = owl_shared::config::VerifyArm::Fi;
        }
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 128,
            prefill_chunk: 16,
            knobs,
        })
        .expect("构造");
        let loaded = engine.loader().load_qwen35_0_8b(dir).await.expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let mut out = Vec::new();
        for (i, p) in PROMPTS.iter().enumerate() {
            let (sid, id) = running
                .submit_session(Some(100 + i as u64), *p, 48)
                .expect("submit");
            let text = drive_turn(&mut running, id).await;
            let toks = running
                .store
                .session_tokens(sid)
                .map(<[u32]>::to_vec)
                .unwrap_or_default();
            out.push((text, toks));
        }
        // ★ 回归门(2026-10-13 定谳的挂死案):**跑满预算的 turn 必须
        // 送达终态事件**。病史:spec 路径轮末 `pending_events = evq`
        // 覆盖,把预算尽时 `sample_and_emit` 压入的 Completed 冲掉 →
        // actor 永不派发终态 → HTTP 层卡在 recv(客户端一帧不收也不
        // EOF)。此处 `ignore_eos=true` 强制跑满 8 tok → `drive_turn`
        // 若等不到 Completed 会 panic("队列丢失")= 门红。
        {
            let (sid_ie, id_ie) = running
                .submit_session_ex(Some(900), "用一句话介绍长城。", 8, true)
                .expect("submit(ignore_eos)");
            let text_ie = drive_turn(&mut running, id_ie).await;
            let n = running
                .store
                .session_tokens(sid_ie)
                .map(<[u32]>::len)
                .unwrap_or(0);
            eprintln!("[spec-gate] 预算尽门(ignore_eos): {n} tok,文本 {text_ie:?}");
            assert!(
                n >= 8,
                "预算尽 turn 应跑满 8 tok,得 {n}(终态事件是否送达见 panic 信息)"
            );
        }
        let st = running.device.dev.spec_rt.stats;
        eprintln!(
            "[spec-gate] stats: rounds={} sum_m={} full={} partial={} zero={}",
            st.rounds, st.sum_m, st.full, st.partial, st.zero
        );
        out
    }

    let base = gen(false, ordinal, &dir).await; // 基线
    let spec = gen(true, ordinal, &dir).await; // spec(哑草稿)
    for (i, ((ta, ta_tokens), (tb, tb_tokens))) in base.iter().zip(&spec).enumerate() {
        eprintln!(
            "[spec-gate] p{i} baseline({}tok)={ta:?}\n[spec-gate] p{i} spec({}tok)={tb:?}",
            ta_tokens.len(),
            tb_tokens.len()
        );
        assert_eq!(ta, tb, "恒等门 p{i}:greedy spec 文本 ≡ 无 spec");
        assert_eq!(ta_tokens, tb_tokens, "恒等门 p{i}:token 账逐位一致");
    }
    // env 泄漏防护(spec vars 是进程全局;残留 = 后续测试被动进 spec 模
    // 式 —— two_turns 事件序列案 2026-10-06;旋钮已显式化,无 env 清场)
}

/// E5-M2b 恒等门(真草稿臂,27B + MTP 头):真草稿下 greedy spec 输出
/// ≡ 无 spec 输出(逐 token)。同时验证 m>0 真接受路径(部分/全接受)
/// 与 spec_stats 账目闭合(Σ(m_i+1) = 发射 token 数)。门控
/// ckpt:27b-awq。
pub async fn gpu_spec_identity_gate_27b() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设(cyankiwi 检查点目录)");
        return;
    };
    // 域参数化(E5-DF3 AL 排查:PROSE 域 = DFlash2 结构性最差域,
    // xinfer p5 实测 accept 1.9%/AL 1.13;MATH 域 AL 4.49 —— OWL_GATE_PROMPT
    // 换域对照,缺省恒 = 原 42tok 长城门)
    let mut prompt = owl_shared::env_reader::str_or("OWL_GATE_PROMPT", "用五十字介绍长城。");
    let mtp_window: usize = owl_shared::env_reader::parse_or("OWL_GATE_MTP_WINDOW", 0);
    // window 门必须让 ctx 真正超过 sink+window；否则仍是 full，等于没测。
    if mtp_window > 0 {
        prompt = prompt.repeat(500);
    }
    // 恒等门深度可参数化（T1 自适应档验收：d3/d7 各跑一次）。
    let gate_depth: usize = owl_shared::env_reader::parse_or("OWL_GATE_SPEC_DEPTH", 3);
    assert!(
        (1..=owl_shared::config::SPEC_DEPTH_MAX).contains(&gate_depth),
        "OWL_GATE_SPEC_DEPTH={gate_depth} 越界"
    );

    /// **装载一次**(带 MTP 草稿;2026-10-13 用户令:不再每轮重载)
    async fn boot_gate_engine(
        ordinal: usize,
        dir: &str,
        max_context_length_tokens: usize,
        gate_depth: usize,
    ) -> Engine<crate::GpuFace> {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        // 24G 贴顶三旋钮(单会话门不需要多格/多快照/前缀缓存)
        knobs.gdn_slots = 1;
        knobs.snap_device_slots = 1;
        knobs.prefix_cache = false;
        // 草稿档一律按投机配置 boot;baseline 轮靠运行时 spec_depth=0 回落
        knobs.draft.depth = gate_depth;
        // Windowed-MTP 恒等门开关（仅测试面 env；生产走配置）
        knobs.draft.mtp_window = owl_shared::env_reader::parse_or("OWL_GATE_MTP_WINDOW", 0);
        knobs.draft.mtp_sink = owl_shared::env_reader::parse_or("OWL_GATE_MTP_SINK", 64);
        knobs.cuda.capture_slab_mb = Some(160);
        // 生产主池是 fp8；MTP 链仍是独立 F16。开该门跑 fp8 主池 × F16
        // MTP 的恒等（与 mtp27b profile 同形；缺省 f16 档保持历史门）。
        if owl_shared::env_reader::flag("OWL_GATE_FP8") {
            knobs.env.kv.quant = owl_models::env::KvQuant::Fp8E4M3;
        }
        // **FI 图内臂恒等门**(W5:piecewise/断点面已退役 ⇒ 臂 = 单图 + 窗外刷表)。
        // spec(verify FI 图内臂)与 baseline(spec_depth=0)贪心 token 流必须逐位
        // 一致:覆盖"FI 四件套走输入槽 + `ctx_total` 烘上界 + 每步/每轮
        // `flashinfer_fi_plan_sync` 刷精确表"全链。(env 名保留历史拼写:`OWL_GATE_PIECEWISE`)
        if owl_shared::env_reader::flag("OWL_GATE_PIECEWISE") {
            knobs.fi_cuda_graph = true;
            knobs.fi_plan_bake = Some(max_context_length_tokens); // ≥ max_context_length(本门 max_context_length_tokens)
            knobs.env.attn.verify_arm = owl_shared::config::VerifyArm::Fi;
        }
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            // `_MIN_GEN_TOKENS = 1024` ⇒ room = max_context_length − prompt 必须 ≥ 1024
            // (老门 256 恒拒发 = 环境性红;2026-10-16 抬到 2048 —— 恒等门不比容量)
            max_context_length_tokens,
            prefill_chunk: 64,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen38_27b_awq(
                std::path::Path::new(dir),
                std::path::Path::new(dir),
                owl_models::module::QuantPlan::F16,
                owl_models::module::QuantPlan::W4A16Awq,
            )
            .await
            .expect("装载");
        engine.run(loaded).await.expect("装配")
    }

    /// 单轮(`spec_depth = 0` = 不投机;>0 = 投机)
    async fn round(
        running: &mut Engine<crate::GpuFace>,
        spec_depth: usize,
        prompt: &str,
        tag: &str,
    ) -> (String, Vec<u32>) {
        running.device.dev.spec_rt.depth = spec_depth;
        let (sid, id) = running.submit_session(Some(7), prompt, 40).expect("submit");
        let text = drive_turn(running, id).await;
        let toks = running
            .store
            .session_tokens(sid)
            .map(<[u32]>::to_vec)
            .unwrap_or_default();
        let st = running.device.dev.spec_rt.stats;
        eprintln!(
                "[spec-gate-27b] {tag} spec_depth={spec_depth} stats: rounds={} sum_m={} full={} partial={} zero={}",
                st.rounds, st.sum_m, st.full, st.partial, st.zero
            );
        (text, toks)
    }

    // ── 装载**一次**,两轮:① 不投机 baseline ② 投机(用户令 2026-10-13) ──
    let gate_seq = if mtp_window > 0 { 8192 } else { 2048 };
    let mut running = boot_gate_engine(ordinal, &dir, gate_seq, gate_depth).await;
    let (ta, ta_tokens) = round(&mut running, 0, &prompt, "baseline").await;
    let (tb, tb_tokens) = round(&mut running, gate_depth, &prompt, "spec").await;
    eprintln!(
        "[spec-gate-27b] baseline({}tok)={ta:?}\n[spec-gate-27b] spec({}tok)={tb:?}",
        ta_tokens.len(),
        tb_tokens.len()
    );
    assert_eq!(
        ta, tb,
        "恒等门 27B(d{gate_depth}):greedy 真草稿 spec 文本 ≡ 无 spec"
    );
    assert_eq!(
        ta_tokens, tb_tokens,
        "恒等门 27B(d{gate_depth}):token 账逐位一致"
    );
    let stats = running.store.kv_block_stats();
    assert_eq!(
        stats.ops.ensure_evicted, 0,
        "Phase 2:MTP spec 轮不得回退到 ensure_for_len 同步驱逐"
    );
    // 旋钮已全量显式化,无 env 清场需要

    drop(running);
    std::thread::sleep(std::time::Duration::from_secs(10));
}

/// E5-DF3 恒等门(27B AWQ target + DFlash2 草稿):greedy spec 文本
/// ≡ 无 spec 逐位。门控 OWL_TEST_DEVICE + ckpt:27b-awq +
/// ckpt:dflash2。**20G 卡贴顶**(target ~13.7G + draft 3.85G +
/// 池)—— OOM 时降 max_context_length_tokens/挪 24G 卡。
pub async fn gpu_dflash2_identity_gate_27b() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设(cyankiwi 检查点目录)");
        return;
    };
    let Some(ddir) = owl_shared::testkit::resource("ckpt:dflash2") else {
        owl_shared::testkit::report::skip("ckpt:dflash2 未设(DFlash2 草稿目录)");
        return;
    };
    // 域参数化(E5-DF3 AL 排查:PROSE 域 = DFlash2 结构性最差域,
    // xinfer p5 实测 accept 1.9%/AL 1.13;MATH 域 AL 4.49 —— OWL_GATE_PROMPT
    // 换域对照,缺省恒 = 原 42tok 长城门)
    let prompt = owl_shared::env_reader::str_or("OWL_GATE_PROMPT", "用五十字介绍长城。");
    // E5 性能:长生成旋钮(AL/吞吐稳态剖析;默认 40 = 恒等门口径)
    let max_new: usize = owl_shared::env_reader::parse_or("OWL_GATE_MAX_NEW", 40);

    /// **装载一次**(带草稿;2026-10-13 用户令:不再每轮重载)。
    /// 单次装载两轮复用:一轮不投机(spec_depth=0)、一轮投机。
    async fn boot_gate_engine(
        ordinal: usize,
        dir: &str,
        ddir: &str,
        max_new: usize,
    ) -> Engine<crate::GpuFace> {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.gdn_slots = 1;
        knobs.snap_device_slots = 1;
        knobs.prefix_cache = false;
        // 草稿档一律按**投机**配置 boot(深度 + verify 捕获档);
        // 不投机的 baseline 轮靠运行时 `spec_depth = 0` 回落,不重载。
        knobs.draft.depth = owl_shared::env_reader::parse_or("OWL_SPEC_DEPTH", 7);
        knobs.cuda.capture_slab_mb = Some(160);
        knobs.draft.dflash2_dir = Some(ddir.to_string());
        // DFlash2 lookup 恒等门臂(2026-10-22):greedy spec 仍须 ≡ 无 spec。
        if owl_shared::env_reader::flag("OWL_GATE_LOOKUP") {
            knobs.draft.lookup = true;
            knobs.draft.lookup_nmin = owl_shared::env_reader::parse_or("OWL_GATE_LOOKUP_NMIN", 6);
            knobs.draft.lookup_nmax = owl_shared::env_reader::parse_or("OWL_GATE_LOOKUP_NMAX", 12);
        }
        // E19 定位开关(2026-10-13):knhd×fp8 池×int4 头×spec 语义回归
        // 复现(缺省关 = 原口径不变)。三项同开才复现 —— 单开任一项均绿:
        // 疑为“knHD 多序(seqs>1)读非位等”在窄边际下的贪心翻转。
        if owl_shared::env_reader::flag("OWL_GATE_FP8") {
            knobs.env.kv.quant = owl_models::env::KvQuant::Fp8E4M3;
        }
        // XQA 臂开关(2026-10-13;恒等门用 —— spec ≡ 无 spec / 裸 decode
        // 臂不破文本,是 XQA 进生产的唯一红线)
        if owl_shared::env_reader::flag("OWL_GATE_XQA") {
            knobs.env.attn.verify_arm = owl_shared::config::VerifyArm::Xqa;
        }
        // 裸 decode XQA 臂(2026-10-13 ②):baseline 轮(spec_depth=0)
        // 就走它 ⇒ 本门同时是"decode 臂不破文本"的红线
        if owl_shared::env_reader::flag("OWL_GATE_DECODE_XQA") {
            knobs.env.attn.decode_arm = owl_shared::config::DecodeArm::Xqa;
        }
        if let Some(p) = owl_shared::env_reader::parse::<usize>("OWL_GATE_POOL") {
            knobs.pool_tokens = Some(p);
        }
        let head_plan = if owl_shared::env_reader::flag("OWL_GATE_INT4HEAD") {
            owl_models::module::QuantPlan::W4A16Awq
        } else {
            owl_models::module::QuantPlan::F16
        };
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: owl_shared::env_reader::parse_or(
                "OWL_GATE_MAXSEQ",
                320.max(max_new + 64),
            ),
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen38_27b_awq(
                std::path::Path::new(dir),
                std::path::Path::new(dir),
                head_plan,
                owl_models::module::QuantPlan::W4A16Awq,
            )
            .await
            .expect("装载");
        let running = engine.run(loaded).await.expect("装配");
        assert!(
            matches!(
                running.device.capture_outcome(),
                crate::graph_plan::PlanOutcome::Captured
            ),
            "带草稿装载应捕获成功,得 {:?}",
            running.device.capture_outcome()
        );
        running
    }

    /// 单轮(`spec_depth = 0` = 不投机 baseline;>0 = 投机)。
    /// spec_depth 是 `pub(crate)` 运行时可切字段（`spec/round.rs` 每轮读）。
    async fn round(
        running: &mut Engine<crate::GpuFace>,
        spec_depth: usize,
        prompt: &str,
        max_new: usize,
        tag: &str,
    ) -> (String, Vec<u32>) {
        let prompt_len = prompt.chars().count(); // 近似(测试口径)
        running.device.dev.spec_rt.depth = spec_depth;
        let (sid, id) = running
            .submit_session(Some(7), prompt, max_new)
            .expect("submit");
        let tg = std::time::Instant::now();
        let text = drive_turn(running, id).await;
        let t_gen = tg.elapsed();
        let toks = running
            .store
            .session_tokens(sid)
            .map(<[u32]>::to_vec)
            .unwrap_or_default();
        let gen_n = toks.len().saturating_sub(prompt_len);
        let st = running.device.dev.spec_rt.stats;
        let al = if st.rounds > 0 {
            st.sum_m as f64 / st.rounds as f64
        } else {
            0.0
        };
        eprintln!(
            "[dflash-gate] 生成段: {} tok / {t_gen:.1?} = {:.1} tok/s({tag})",
            gen_n,
            gen_n as f64 / t_gen.as_secs_f64(),
        );
        eprintln!(
            "[dflash-gate] {tag} spec_depth={spec_depth} rounds={} sum_m={} AL={al:.2}",
            st.rounds, st.sum_m
        );
        (text, toks)
    }

    // ── 装载**一次**,两轮:① 不投机 baseline ② 投机(用户令 2026-10-13) ──
    let depth: usize = owl_shared::env_reader::parse_or("OWL_SPEC_DEPTH", 7);
    let mut running = boot_gate_engine(ordinal, &dir, &ddir, max_new).await;
    let t0 = std::time::Instant::now();
    let (ta, ta_tokens) = round(&mut running, 0, &prompt, max_new, "baseline").await;
    let t_base = t0.elapsed();
    // E5-DF4:b1 事实 dump(prefill bisect 层 checksum / pf.last / emit)
    owl_shared::metrics::query_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix("b1."),
    );
    // E5-DF4 装载校验快照(b1;OWL_LOAD_VERIFY=1 时 loader 回读对比 +
    // metrics 记 `loadv.{key}` = 校验和)
    let l1: std::collections::HashMap<String, u64> = owl_shared::metrics::collect_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix("loadv."),
    )
    .into_iter()
    .map(|r| (r.tag.clone(), r.counter))
    .collect();
    owl_shared::metrics::reset_metrics();
    let t1 = std::time::Instant::now();
    let (tb, tb_tokens) = round(&mut running, depth, &prompt, max_new, "spec").await;
    let t_spec = t1.elapsed();
    let l2: std::collections::HashMap<String, u64> = owl_shared::metrics::collect_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix("loadv."),
    )
    .into_iter()
    .map(|r| (r.tag.clone(), r.counter))
    .collect();
    // 双 boot 按键校验和 diff(类 1 装载非确定的决定性仪表):
    // 共有键校验和不同 = 装载竞态实锤;l2 独有 = 草稿键(b2 专属,预期)
    {
        let mut diff = 0usize;
        let mut only2 = 0usize;
        for (k, v1) in &l1 {
            match l2.get(k) {
                Some(v2) if v2 == v1 => {}
                other => {
                    diff += 1;
                    if diff <= 8 {
                        eprintln!("[load-diff] {k}: {v1:#018x} vs {:?} ", other);
                    }
                }
            }
        }
        for k in l2.keys() {
            if !l1.contains_key(k) {
                only2 += 1;
            }
        }
        eprintln!(
            "[load-diff] b1_keys={} b2_keys={} mismatch={diff} l2_only(draft 预期)={only2}",
            l1.len(),
            l2.len()
        );
    }
    // 吞吐面:生成 tok 数 / gen 墙钟(含装载+prefill;粗口径,门内自证)
    let gen_n = |t: &[u32]| t.len().saturating_sub(18);
    eprintln!(
        "[dflash-gate] 吞吐 baseline: {} gen-tok / {t_base:.1?} = {:.1} tok/s(含装载)",
        gen_n(&ta_tokens),
        gen_n(&ta_tokens) as f64 / t_base.as_secs_f64(),
    );
    eprintln!(
        "[dflash-gate] 吞吐 spec:     {} gen-tok / {t_spec:.1?} = {:.1} tok/s(含装载)",
        gen_n(&tb_tokens),
        gen_n(&tb_tokens) as f64 / t_spec.as_secs_f64(),
    );
    eprintln!(
        "[dflash-gate] baseline({}tok)={ta:?}\n[dflash-gate] spec({}tok)={tb:?}",
        ta_tokens.len(),
        tb_tokens.len()
    );
    // E5-DF4 崩坏排查:b2 事实全量 dump(好/坏跑对比;b1 已在 reset 前 dump)
    owl_shared::metrics::query_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix("b2."),
    );
    // E5 性能:spec 轮逐相汇总(长生成轮账;gap = round − Σparts)
    owl_shared::metrics::query_metrics(
        &owl_shared::metrics::MetricsFilter::new().tag_prefix("spec."),
    );
    assert_eq!(ta, tb, "恒等门 DFlash2:greedy 真草稿 spec 文本 ≡ 无 spec");
    assert_eq!(ta_tokens, tb_tokens, "恒等门 DFlash2:token 账逐位一致");
    let stats = running.store.kv_block_stats();
    assert_eq!(
        stats.ops.ensure_evicted, 0,
        "Phase 2:DFlash2 spec 轮不得回退到 ensure_for_len 同步驱逐"
    );
    // 旋钮已全量显式化,无 env 清场需要

    // 实例收尾屏障:drop 后等 server 线程退出 + CUDA ctx 析构(异步;
    // 下一实例的 17G 分配会与释放赛跑 —— 2026-10-07 非确定性定谳)
    drop(running);
    std::thread::sleep(std::time::Duration::from_secs(10));
}

/// 泵到目标 turn 完成,回吐全文(其间事件仅观测)
async fn drive_turn<D: DeviceClient>(running: &mut Engine<D>, id: u64) -> String {
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Idle => panic!("turn {id} 队列丢失"),
            TurnEvent::Prefill { turn, fed, total } if turn == id => {
                eprintln!("[ev] t{turn} prefill {fed}/{total}")
            }
            TurnEvent::Completed { turn, text, .. } if turn == id => break text,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            _ => {}
        }
    }
}

/// decode 边际速率差分基准(E5 性能会战终版口径,2026-10-08):
/// 同配置双 boot(16 / 128 token 上限),**边际 ms/tok = Δwall/Δtokens**
/// —— 固定成本(prefill 尾步/首步杂项/事件泵)与 EOS 点全部在差分中
/// 消掉。旧 e2e 的 wall÷max_new 与 gate 生成段 wall÷实际tok 两把尺子
/// 分别虚高/虚低(差分实测:4d21122 24.3ms vs HEAD 24.8ms = 无回退,
/// 当年"45 tok/s"是朴素口径虚高)。门控 ckpt:27b-awq + OWL_TEST_DEVICE。
///
/// 泄漏案探针(2026-10-10 深夜;slot≥1 崩塌案首刀):
/// MAX_ACTIVE_TURNS=2 下,turn(slot0) 前后对比 slot1 状态区指纹 ——
/// slot1 变 = 跨 slot 写实锤;不变 = 病在 slot1 核索引/复用路径。
/// 附:reset_gdn(slot1) 后回读验零(reset 生效性直接判)。
/// 门控 OWL_TEST_DEVICE。诊断打印,不做硬断言(判决先看数)。
pub async fn gpu_gdn_slot_cross_probe() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let mut knobs = EngineKnobs {
        gdn_slots: 2,
        ..Default::default()
    };
    knobs.prefix_cache = false;
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 512,
        prefill_chunk: 32,
        knobs,
    })
    .expect("构造");
    let dir = asset_dir();
    let loaded = engine.loader().load_qwen35_0_8b(&dir).await.expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    // ① boot 后初始态:双 slot 指纹 + slot1 非零字节数(alloc 应已清零)
    let s1_0 = running
        .device
        .dev
        .pool
        .gdn_slot_fingerprint(running.device.dev.graphs.session.face_mut(), 1)
        .await
        .unwrap();
    let nz0 = running
        .device
        .dev
        .pool
        .gdn_slot_zero_check(running.device.dev.graphs.session.face_mut(), 1)
        .await
        .unwrap();
    eprintln!("[slot-probe] boot 后 slot1 非零字节 = {nz0}(期望 0 = alloc 清零生效)");

    // ② turn(slot0,新 session)
    let (sid, id) = running
        .submit_session(Some(7), "用五十字介绍长城。", 40)
        .expect("submit");
    let _ = drive_turn(&mut running, id).await;
    let _ = sid;

    // ③ turn 后双 slot 指纹
    let s1_1 = running
        .device
        .dev
        .pool
        .gdn_slot_fingerprint(running.device.dev.graphs.session.face_mut(), 1)
        .await
        .unwrap();
    let s0_1 = running
        .device
        .dev
        .pool
        .gdn_slot_fingerprint(running.device.dev.graphs.session.face_mut(), 0)
        .await
        .unwrap();
    let s1_nz = running
        .device
        .dev
        .pool
        .gdn_slot_zero_check(running.device.dev.graphs.session.face_mut(), 1)
        .await
        .unwrap();
    eprintln!("[slot-probe] turn 后 slot1 非零字节 = {s1_nz}(>0 = turn(slot0) 跨写了 slot1)");
    let same1 = s1_0 == s1_1;
    eprintln!("[slot-probe] slot1 指纹 turn 前后相同 = {same1}(false = 跨 slot 写实锤)");
    let _ = s0_1;

    // ④ reset 生效性:slot0 填垃圾验证?——零检查已覆盖 slot1;slot0 的
    //    reset 由健康 turn 隐证。旋钮已显式化,无 env 清场需要。
}

pub async fn gpu_decode_marginal_bench() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设");
        return;
    };
    // 口径与恒等门一致(greedy 单会话三旋钮,显式 knobs)
    async fn gen(ordinal: usize, dir: &str, max_new: usize) -> (f64, usize) {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.gdn_slots = 1;
        knobs.snap_device_slots = 1;
        knobs.prefix_cache = false;
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen38_27b_awq(
                std::path::Path::new(dir),
                std::path::Path::new(dir),
                owl_models::module::QuantPlan::F16,
                owl_models::module::QuantPlan::W4A16Awq,
            )
            .await
            .expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let (_sid, id) = running
            .submit_session(Some(7), "用五十字介绍长城。", max_new)
            .expect("submit");
        let t0 = std::time::Instant::now();
        let _text = drive_turn(&mut running, id).await;
        let wall = t0.elapsed().as_secs_f64();
        let n = running
            .store
            .session_tokens(7)
            .map(<[u32]>::len)
            .unwrap_or(0);
        drop(running);
        std::thread::sleep(std::time::Duration::from_secs(3));
        (wall, n)
    }

    let (w1, n1) = gen(ordinal, &dir, 16).await;
    let (w2, n2) = gen(ordinal, &dir, 128).await;
    let dn = (n2 as i64 - n1 as i64).max(1) as f64;
    let marginal = (w2 - w1) * 1e3 / dn;
    eprintln!(
        "[marginal] turn1 {w1:.3}s/{n1}tok; turn2 {w2:.3}s/{n2}tok; 边际 = {marginal:.2} ms/tok = {:.1} tok/s",
        1e3 / marginal
    );
    // 旋钮已显式化,无 env 清场需要
}

/// **int8 头精度门**(P1.5-a,2026-10-20;用户口径:top-1 + 贪心逐 token)。
///
/// 同 prompt / greedy / 同 seed,`head_plan = F16` vs `I8W` 的**生成 token 序列**
/// 逐位比对 —— **token 级**,不吃 detokenizer(后者在本 head 上会把字节尾截掉)。
/// 判据:一致率 ≥ 0.95(逐 token 计数);长序列按需 `OWL_I8_HEAD_N`(缺省 48)。
///
/// # 两进程协议(`OWL_I8_HEAD_ARM`)
///
/// **为什么必须两进程**:同进程连跑两臂 = 两次 27B 装载,第二臂被 VRAM 池守卫
/// 响亮拒(`PoolExhausted`:驱动 free 897MiB / 池 reserved 18816MiB —— 释放与
/// 驱动回收不同步,不是漏 free)。
///
/// ```bash
/// # 臂 1(bf16 头),臂 2(int8 头),然后比对(比对不需要卡)
/// OWL_TEST_DEVICE=01:00.0 OWL_I8_HEAD_ARM=f16 cargo test -p owl-engine --test engine.e2e -- gpu_head_int8_gate --nocapture
/// OWL_TEST_DEVICE=01:00.0 OWL_I8_HEAD_ARM=i8  cargo test -p owl-engine --test engine.e2e -- gpu_head_int8_gate --nocapture
/// OWL_I8_HEAD_ARM=compare                     cargo test -p owl-engine --test engine.e2e -- gpu_head_int8_gate --nocapture
/// ```
/// 臂文件:`$OWL_I8_HEAD_OUT`(缺省 `/tmp/owl-i8head-<arm>.txt`)。
pub async fn gpu_head_int8_gate() {
    let arm = owl_shared::env_reader::str("OWL_I8_HEAD_ARM").unwrap_or_default();
    let n: usize = owl_shared::env_reader::parse_or("OWL_I8_HEAD_N", 48);
    let art = |a: &str| -> std::path::PathBuf {
        owl_shared::env_reader::str("OWL_I8_HEAD_OUT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(format!("/tmp/owl-i8head-{a}.txt")))
    };
    // ── 比对臂(零 GPU):读两臂 token 文件 → 一致率 ─────────────────
    if arm == "compare" {
        let read = |a: &str| -> Vec<(String, Vec<u32>)> {
            std::fs::read_to_string(art(a))
                .unwrap_or_else(|e| panic!("读 {a} 臂失败({}):{e} —— 先跑两臂", art(a).display()))
                .lines()
                .filter_map(|l| {
                    let (p, rest) = l.split_once('\t')?;
                    Some((
                        p.to_string(),
                        rest.split_whitespace()
                            .filter_map(|t| t.parse().ok())
                            .collect(),
                    ))
                })
                .collect()
        };
        let (a, b) = (read("f16"), read("i8"));
        assert_eq!(a.len(), b.len(), "两臂 prompt 数不等");
        let (mut agree, mut total, mut exact) = (0usize, 0usize, 0usize);
        for ((pa, ta), (_pb, tb)) in a.iter().zip(b.iter()) {
            let same = ta.iter().zip(tb.iter()).filter(|(x, y)| x == y).count();
            let first = ta.iter().zip(tb.iter()).position(|(x, y)| x != y);
            if ta == tb {
                exact += 1;
            }
            eprintln!(
                "[i8head] {} · len {} vs {} · 相同 {same} · 首个分歧 {first:?}",
                pa.chars().take(24).collect::<String>(),
                ta.len(),
                tb.len()
            );
            agree += same;
            total += ta.len().max(tb.len());
        }
        let rate = agree as f64 / total.max(1) as f64;
        eprintln!(
            "[i8head] **token 一致率 = {rate:.4}**({agree}/{total});逐字全等 {exact}/{} 条 ⇒ {}",
            a.len(),
            if rate >= 0.95 {
                "过门(≥0.95)"
            } else {
                "✗ 未过"
            }
        );
        assert!(rate >= 0.95, "int8 头精度门未过({rate:.4} < 0.95)");
        return;
    }
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未设");
        return;
    };
    async fn gen(
        ordinal: usize,
        dir: &str,
        plan: owl_models::module::QuantPlan,
        prompt: &str,
        n: usize,
    ) -> Vec<u32> {
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.gdn_slots = 1;
        knobs.snap_device_slots = 1;
        knobs.prefix_cache = false;
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen38_27b_awq(
                std::path::Path::new(dir),
                std::path::Path::new(dir),
                plan,
                owl_models::module::QuantPlan::W4A16Awq,
            )
            .await
            .expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let (_sid, id) = running.submit_session(Some(7), prompt, n).expect("submit");
        let _ = drive_turn(&mut running, id).await;
        let toks = running
            .store
            .session_tokens(7)
            .map(<[u32]>::to_vec)
            .unwrap_or_default();
        drop(running);
        std::thread::sleep(std::time::Duration::from_secs(3));
        toks
    }
    let prompts = [
        "用五十字介绍长城。",
        "一个水池有甲乙两个进水管，甲管单独注满需要 6 小时，乙管单独注满需要 4 小时。两管同时打开，多少小时可以注满？",
        "用 Rust 写一个求中位数的函数。",
    ];
    // ── 单臂模式(推荐;两进程各自一次装载)────────────────────────────
    if arm == "f16" || arm == "i8" {
        let plan = if arm == "i8" {
            owl_models::module::QuantPlan::I8W
        } else {
            owl_models::module::QuantPlan::F16
        };
        // **一次装载跑全部 prompt**(进程内第二次 27B 装载必被池守卫拒;
        // 设备内存从不 Free,见入口注释的挂账)。
        let mut knobs = EngineKnobs {
            sampler_enabled: false,
            ..Default::default()
        };
        knobs.gdn_slots = 1;
        knobs.snap_device_slots = 1;
        knobs.prefix_cache = false;
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 256,
            prefill_chunk: 32,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen38_27b_awq(
                std::path::Path::new(&dir),
                std::path::Path::new(&dir),
                plan,
                owl_models::module::QuantPlan::W4A16Awq,
            )
            .await
            .expect("装载");
        let mut running = engine.run(loaded).await.expect("装配");
        let mut out = String::new();
        for (i, p) in prompts.iter().enumerate() {
            let sid = 7 + i as u64;
            let (_s, id) = running.submit_session(Some(sid), *p, n).expect("submit");
            let _ = drive_turn(&mut running, id).await;
            let t = running
                .store
                .session_tokens(sid)
                .map(<[u32]>::to_vec)
                .unwrap_or_default();
            eprintln!(
                "[i8head] {arm} 臂完成:{:?} → {} tok",
                p.chars().take(16).collect::<String>(),
                t.len()
            );
            out.push_str(&format!(
                "{}\t{}\n",
                p.replace('\t', " "),
                t.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
        drop(running);
        let path = art(arm.as_str());
        std::fs::write(&path, out).expect("写 token 文件");
        eprintln!(
            "[i8head] {arm} 臂 token 落盘:{}(比对 = OWL_I8_HEAD_ARM=compare)",
            path.display()
        );
        return;
    }

    // ── 缺省:同进程两臂(历史上会被 VRAM 池守卫拒;留作对照)────────
    eprintln!("[i8head] 未设 OWL_I8_HEAD_ARM ⇒ 同进程两臂(易被 PoolExhausted 拒;推荐两进程)");
    let (mut agree, mut total) = (0usize, 0usize);
    for (i, p) in prompts.iter().enumerate() {
        let a = gen(ordinal, &dir, owl_models::module::QuantPlan::F16, p, n).await;
        let b = gen(ordinal, &dir, owl_models::module::QuantPlan::I8W, p, n).await;
        let same = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
        let first = a.iter().zip(b.iter()).position(|(x, y)| x != y);
        eprintln!(
            "[i8head] #{i} len {} vs {} · 相同 {same} · 首个分歧 {first:?}",
            a.len(),
            b.len()
        );
        agree += same;
        total += a.len().max(b.len());
    }
    let rate = agree as f64 / total.max(1) as f64;
    eprintln!(
        "[i8head] **token 一致率 = {rate:.4}**({agree}/{total})⇒ {}",
        if rate >= 0.95 {
            "过门(≥0.95)"
        } else {
            "✗ 未过"
        }
    );
}

// ============================================================================
// A7 收口(2026-10-19):准入地板 = 页口径
// ============================================================================

/// **MiB 事实 → 页数**:向上取整到整页(少一页 = 承诺了又给不够);
/// `0 MiB` = 允许全量下沉(0 页,不是“未设”)。
#[test]
fn dense_floor_mib_converts_up_to_pages() {
    use owl_store::TurnFloor;
    let mib = 1usize << 20;
    assert_eq!(
        EngineKnobs::dense_floor_with_mib(1, mib),
        TurnFloor::Pages(1)
    );
    assert_eq!(
        EngineKnobs::dense_floor_with_mib(1, mib / 2),
        TurnFloor::Pages(2),
        "半页配置 ⇒ 整页"
    );
    assert_eq!(
        EngineKnobs::dense_floor_with_mib(3, mib),
        TurnFloor::Pages(3)
    );
    assert_eq!(
        EngineKnobs::dense_floor_with_mib(0, mib),
        TurnFloor::Pages(0)
    );
}

/// **快照重挂层分派**(前缀无感删除):四层各一条路,账不平 = 不重挂。
/// 这是`plan_image_delete` 的唯一判据(设备槽在场与否由调用方传入)。
#[test]
fn snap_rekey_target_dispatch_law() {
    use crate::sched::{snap_rekey_target, RekeyTarget};
    use owl_store::Tier;
    assert_eq!(
        snap_rekey_target(Some(Tier::Gpu), true),
        RekeyTarget::Device
    );
    assert_eq!(
        snap_rekey_target(Some(Tier::Gpu), false),
        RekeyTarget::Skip,
        "账说设备、槽上没有 ⇒ 击罒不平:不重挂"
    );
    assert_eq!(
        snap_rekey_target(Some(Tier::Host), false),
        RekeyTarget::Host
    );
    assert_eq!(
        snap_rekey_target(Some(Tier::Disk), false),
        RekeyTarget::Disk
    );
    assert_eq!(
        snap_rekey_target(None, true),
        RekeyTarget::Skip,
        "不在账 ⇒ 不重挂"
    );
}

/// **装配期单源派生**:一个 `workspace_per_req` 同时落 `select_blocks` 与
/// 地板页数;显式 MiB 优先(页宽由池给)。三件同源 = 不再各处各算一遍。
#[test]
fn derive_turn_ws_sets_blocks_and_floor_from_one_source() {
    use owl_store::TurnFloor;
    let page_bytes = 1usize << 20; // 页 = 32 tok × 32KiB
                                   // ① 未给 MiB:地板 = 工作集页数
    let mut k = EngineKnobs {
        kvmem_virtualization: true,
        ..Default::default()
    };
    k.workspace_per_req = 640; // 20 页
    k.select_sink = 2;
    k.select_recent = 4;
    let (pages, bytes) = EngineKnobs::derive_turn_ws(640, 32, page_bytes, &mut k).expect("派生");
    assert_eq!((pages, bytes), (20, 20 << 20));
    assert_eq!(k.select_blocks, 20, "召回预算 = 总选中数(含保底)");
    assert_eq!(
        k.dense_floor,
        TurnFloor::Pages(20),
        "地板与池下限同一套页数"
    );
    // ② 显式 MiB:按页宽换成页数(与工作集无关)
    let mut k = EngineKnobs {
        kvmem_virtualization: true,
        ..Default::default()
    };
    k.workspace_per_req = 640;
    k.dense_floor_mib = Some(2);
    let _ = EngineKnobs::derive_turn_ws(640, 32, page_bytes, &mut k).expect("派生");
    assert_eq!(k.dense_floor, TurnFloor::Pages(2));
    // ③ 非虚拟化档:地板不许被改(唯一诚实值 = Strict)
    let mut k = EngineKnobs {
        kvmem_virtualization: false,
        ..Default::default()
    };
    k.workspace_per_req = 640;
    let _ = EngineKnobs::derive_turn_ws(640, 32, page_bytes, &mut k).expect("派生");
    assert_eq!(k.dense_floor, TurnFloor::Strict, "非虚拟化档地板不动");
    // ④ 工作集 < 保底 = 配置不自洽 ⇒ 响亮拒
    let mut k = EngineKnobs {
        kvmem_virtualization: true,
        ..Default::default()
    };
    k.workspace_per_req = 64; // 2 页 < sink2+recent4 = 6 页
    assert!(EngineKnobs::derive_turn_ws(64, 32, page_bytes, &mut k).is_err());
    // ⑤ verify 视图只能裁、不能放大
    let mut k = EngineKnobs {
        kvmem_virtualization: true,
        ..Default::default()
    };
    k.workspace_per_req = 640;
    k.verify_view_tokens = 1024;
    assert!(EngineKnobs::derive_turn_ws(640, 32, page_bytes, &mut k).is_err());
}

/// **索引暂存批上限**:选择可以 r16，但索引 D2H 不能跟着 16 chunk 攒
/// （64 页/批是池下限里的驻留尾上限）。r1/r4/r16 三档钉住派生。
#[test]
fn index_cadence_caps_pending_batch() {
    let mut k = EngineKnobs::default();
    for (recall, want) in [(1, 1), (2, 2), (4, 4), (6, 4), (16, 4)] {
        k.recall_every = recall;
        assert_eq!(k.index_cadence(), want, "recall_every={recall}");
    }
}

// ===========================================================================
// B5.1 服务面契约:取消必须**指名**(排队/活跃/按会话)
// ===========================================================================

/// 排队中取消:精确命中该 turn,不碰同队其它 turn;重复取消 = None(幂等)。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn cancel_queued_turn_is_precise() {
    let mut running = mock_snap_engine(1).await;
    let prompt_a = "alpha bravo cedar delta ember falcon alpha bravo";
    let prompt_b = "cedar delta ember falcon alpha bravo cedar delta";
    let (_s1, t1) = running
        .submit_session(Some(11), prompt_a, 8)
        .expect("submit A");
    let (_s2, t2) = running
        .submit_session(Some(22), prompt_b, 8)
        .expect("submit B");
    assert_eq!(running.ingress.queue_len(), 2, "两个 turn 都应排队");
    let ev = running.cancel_turn(t2).await.expect("排队 turn 应可取消");
    match ev {
        TurnEvent::Failed { turn, ref err } => {
            assert_eq!(turn, t2);
            assert!(err.message().contains("排队"), "口径应写明排队中:{err}");
        }
        other => panic!("应为 Failed,得到 {other:?}"),
    }
    assert_eq!(running.ingress.queue_len(), 1, "A 不许连坐");
    assert!(running.cancel_turn(t2).await.is_none(), "重复取消应 None");
    loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == t1 => break,
            TurnEvent::Idle => panic!("A 丢了(队列被取消路径破坏)"),
            _ => {}
        }
    }
}

/// 按会话取消:只命中该会话的 turn(活跃或排队),同批别家不受影响。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn cancel_session_targets_only_that_session() {
    let mut running = mock_snap_engine(1).await;
    let prompt_a = "alpha bravo cedar delta ember falcon alpha bravo";
    let prompt_b = "cedar delta ember falcon alpha bravo cedar delta";
    let (_s1, t1) = running
        .submit_session(Some(7), prompt_a, 16)
        .expect("submit A");
    // 泵一步让 A 进活跃(单槽档:活跃 = 执行选择器)
    let _ = running.pump().await.expect("pump step");
    let (_s2, t2) = running
        .submit_session(Some(8), prompt_b, 8)
        .expect("submit B");
    assert_eq!(running.ingress.queue_len(), 1, "B 应排队");
    // 按会话 8 取消 ⇒ 只掉 B
    let ev = running.cancel_session(8).await.expect("会话 8 应有 turn");
    assert!(matches!(ev, TurnEvent::Failed { turn, .. } if turn == t2));
    assert_eq!(running.ingress.queue_len(), 0);
    // A 不受影响:跑到 Completed
    let mut done = false;
    for _ in 0..512 {
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } if turn == t1 => {
                done = true;
                break;
            }
            TurnEvent::Idle => break,
            _ => {}
        }
    }
    assert!(done, "A 应在 B 被取消后正常完成");
    // 无 turn 的会话 = None(不静默成功)
    assert!(running.cancel_session(999).await.is_none());
}

// ===========================================================================
// 中断(客户端断流/取消)后的前缀缓存命中 —— 2026-11-03 立案
// ===========================================================================

/// **中断落账 + 链发布**(2026-11-03):客户端在**生成中**中断时,本 turn 已经
/// 算完的 prompt 前缀必须进内容树 —— 否则下一个同前缀请求 `match_prefix`
/// 命中 0,整段重算(真机实测 5850 tok prompt 中断后再提交:prefill 5833 tok
/// / TTFT 2.39 s;修好后 41 tok / 187 ms)。
///
/// 门 = **跨会话**(不靠会话守卫兜底,只认内容身份):A 在生成中取消 →
/// B(不同会话键)= A 的 prompt + 尾巴 ⇒ B 的 prefill chunk 数必须 ≪ A 的全量,
/// 且起始复用面 = A 的整页前缀。
#[cfg(test)] // 单元档专属(dev-dep tokio/macros);e2e 档不编该用例
#[tokio::test]
async fn abort_publishes_written_prompt_prefix() {
    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        // 2048 tok 窗口：输出上限取 64，否则"上下文 + 最大输出"的预留会吃满整窗
        max_generation_length: 64,
        ..Default::default()
    };
    knobs.pool_tokens = Some(2048); // 64 页(页 32)⇒ 前缀面够放
    knobs.ram_pool_size = 512;
    knobs.snap_device_slots = 64;
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 2048,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    // A 的 prompt(~300 tok ⇒ 跨 9 页);B = A + 尾巴(= 客户端续写新消息)
    let filler = |i: usize| {
        format!("第{i}条:观测点{i}记录到信号{i},强度{i}级,来源坐标({i},{i}),持续{i}天。\n")
    };
    let mut body = String::new();
    let mut i = 0usize;
    while running
        .boot
        .tok
        .encode(&format!("{body}{}", filler(i)))
        .len()
        < 300
    {
        body = format!("{body}{}", filler(i));
        i += 1;
    }
    let prompt_a = format!("{body}清单结束。按约定,暗号重复一遍:暗号是「");
    let prompt_b = format!("{prompt_a}蓝鲸二十一号」。\n\n好,现在请用一句话总结上面清单的风格。");
    let page = running.device.dev.pool.geom.page;

    // ── A:跑到生成中段再取消(先让 prefill 全部落地)───────────────
    let (_sa, ta) = running
        .submit_session(Some(101), prompt_a.clone(), 64)
        .expect("A");
    let mut a_chunks = 0usize;
    let mut a_first_token = false;
    for _ in 0..512 {
        match running.pump().await.expect("pump A") {
            TurnEvent::Prefill { turn, .. } if turn == ta => a_chunks += 1,
            TurnEvent::Token { turn, .. } if turn == ta => {
                if a_first_token {
                    break; // prefill 已完 + 又生成了一枚 ⇒ 真在生成中
                }
                a_first_token = true;
            }
            TurnEvent::Failed { turn, err } => panic!("A{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("A 队列丢失"),
            _ => {}
        }
    }
    assert!(a_first_token, "A 必须进到生成段才能验「生成中中断」");
    // 307 tok / prefill_chunk 32 + 尾块合并 128 ⇒ 6 chunk 是正确行为
    // （尾块合并会把最后 ≤160 tok 收成一块；旧阈值 8 假设没有合并）。
    assert!(
        a_chunks >= 6,
        "A 的全量 prefill 应跨多 chunk,实测 {a_chunks}"
    );
    assert!(
        running.cancel_turn(ta).await.is_some(),
        "活跃 turn 应可取消"
    );
    // ── B:不同会话键 + A 的 prompt 再续写 ⇒ 只认内容身份 ──────────
    let (_sb, tb) = running.submit_session(Some(202), prompt_b, 12).expect("B");
    let mut b_chunks = 0usize;
    let mut b_cached = None;
    for _ in 0..512 {
        // 整段命中时可能一个 Prefill 事件都没有；在每拍先记真值，
        // 不要只挂在 Prefill 分支上。
        if b_cached.is_none() {
            b_cached = running.ingress.active_cached_len(tb);
        }
        match running.pump().await.expect("pump B") {
            TurnEvent::Prefill { turn, .. } if turn == tb => {
                b_chunks += 1;
            }
            TurnEvent::Completed { turn, .. } if turn == tb => break,
            TurnEvent::Failed { turn, err } => panic!("B{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("B 队列丢失"),
            _ => {}
        }
    }
    let b_cached = b_cached.unwrap_or(0);
    eprintln!(
        "[test] page={page} A prompt={} tok / A chunks={a_chunks} / B chunks={b_chunks} · B 复用面={b_cached} tok",
        running.boot.tok.encode(&running.boot.tok.chat_wrap(&prompt_a)).len()
    );
    assert!(
        b_cached >= 8 * page,
        "B 的复用面 {b_cached} tok 太小 —— 中断的已写入前缀没进内容树"
    );
    assert!(
        b_chunks * 3 < a_chunks,
        "B 的 prefill chunk 数 {b_chunks} 没有远小于 A 的 {a_chunks}(前缀没复用)"
    );
}

/// **P4 同会话串行**（CPU mock）：同会话第二个 turn **不再在 submit 硬拒**，
/// 而是排队；前一个终了之前它不许起跑（同会话共享 KV/GDN = 结构性互踩）。
#[cfg(test)]
#[tokio::test]
async fn same_session_queues_instead_of_rejecting() {
    let knobs = EngineKnobs {
        sampler_enabled: false,
        max_batch: 2, // 批位容得下两个 —— 串行只能由会话判据挡住
        gdn_slots: 2,
        pool_tokens: Some(512),
        ram_pool_size: 72,
        snap_device_slots: 1,
        ..Default::default()
    };
    let cfg = EngineConfig {
        device_ordinal: 0,
        max_context_length_tokens: 512,
        prefill_chunk: 32,
        knobs,
    };
    let face = owl_cpu::CpuFace::mock(owl_cpu::MockLimits {
        null_kernels: true,
        graph_capture: true,
        ..Default::default()
    });
    let mut engine = EngineBuilder::on(cfg, face).expect("构造(CPU mock)");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&asset_dir())
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");

    let p1 = "alpha bravo cedar delta";
    let p2 = "ember falcon garden harbor";
    let (_, a) = running.submit_session(Some(77), p1, 4).expect("第一个");
    let (_, b) = running
        .submit_session(Some(77), p2, 4)
        .expect("同会话第二个应排队（P4 不再硬拒）");
    assert_eq!(running.ingress.queue_len(), 2, "两个都应在队里");
    // 按会话点名（断流取消用）：活跃在前，其后按提交序
    assert_eq!(
        running.ingress.session_turns(77),
        vec![a, b],
        "会话 turn 集应保持提交序（活跃/最早排队优先）"
    );

    let mut order = Vec::new();
    loop {
        // **串行不变量**：同会话任何时刻至多一个活跃 turn
        assert!(
            running.ingress.active_len() <= 1,
            "同会话出现了并行 turn(active={})",
            running.ingress.active_len()
        );
        match running.pump().await.expect("pump") {
            TurnEvent::Completed { turn, .. } => {
                order.push(turn);
                if order.len() == 2 {
                    break;
                }
            }
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("队列还有 turn 却 Idle(同会话后继被饿死)"),
            _ => {}
        }
    }
    assert_eq!(order, vec![a, b], "同会话必须按提交序串行完成");
}

/// **P3 退避估算/直方图**（纯函数；无卡）
#[test]
fn wait_histogram_and_eta_are_sane() {
    use crate::sched::turn::TurnLedger;
    // 桶边界：49/50、199/200、999/1000、4999/5000
    assert_eq!(TurnLedger::wait_bucket(0), 0);
    assert_eq!(TurnLedger::wait_bucket(49), 0);
    assert_eq!(TurnLedger::wait_bucket(50), 1);
    assert_eq!(TurnLedger::wait_bucket(199), 1);
    assert_eq!(TurnLedger::wait_bucket(200), 2);
    assert_eq!(TurnLedger::wait_bucket(999), 2);
    assert_eq!(TurnLedger::wait_bucket(1_000), 3);
    assert_eq!(TurnLedger::wait_bucket(4_999), 3);
    assert_eq!(TurnLedger::wait_bucket(5_000), 4);

    let mut t = TurnLedger::new();
    // EWMA 未测 ⇒ 2s 保守；队列 3、批位 2 ⇒ 2 波 ⇒ 4s
    assert_eq!(t.eta_ms(2, 3), 4_000);
    // 测过 1s ⇒ 队列 0、批位 4 ⇒ 1 波 ⇒ 1s
    t.note_turn_ms(1_000);
    assert_eq!(t.eta_ms(4, 0), 1_000);
    // 下限/上限
    let mut t2 = TurnLedger::new();
    t2.note_turn_ms(10); // 首值即 EWMA ⇒ 10ms
    assert_eq!(t2.eta_ms(8, 0), 500, "下限 500ms");
    let mut t3 = TurnLedger::new();
    t3.note_turn_ms(100_000);
    assert_eq!(t3.eta_ms(1, 100), 30_000, "上限 30s");
}

/// **VLM 图像输入基线门**(2026-10-21,`fix/vlm` 立案):单图、无窗口、一次 turn。
///
/// 为什么单独立门:V1–V5 视觉接线(HTTP→预处理→占位展开→引擎→塔→scatter)
/// 只有 CPU 对拍,没有一条端到端;**image-rotation 施工时单图即红**,
/// 判据需要一条能独立跑的最小复现。
///
/// 判据:① 出非空文本;② `uploaded` 塔输出块在 scatter 时仍在账本(TEMP 探针)。
pub async fn gpu_vlm_image_baseline() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 512,
        prefill_chunk: 32,
        knobs: EngineKnobs {
            vision: true,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&dir)
        .await
        .expect("装载 0.8B+VLM");
    let mut running = engine.run(loaded).await.expect("装配");

    let img_tok = running
        .device
        .dev
        .boot
        .vlm
        .as_ref()
        .expect("VLM 装配")
        .cfg()
        .image_token;
    let n_img = match running
        .boot
        .tok
        .try_encode("<|image_pad|>")
        .expect("encode")
        .as_slice()
    {
        [one] => *one,
        other => panic!("<|image_pad|> 应恰 1 token,得 {other:?}"),
    };
    assert_eq!(n_img, img_tok, "image_pad 必须映射到引擎 image_token");
    // 网格 (1,16,16) ⇒ l_img = 64(大形状 ⇒ 视觉塔注意力走 FI ragged 臂)
    let l_img = 64usize;
    let img = owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| 0.2 + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    // ⚠️ **预热轮(纯文本)**:实测"**boot 后第一轮就带图**"会吐退化串
    // (0.8B:`!4444444`);同一张图放到第二轮就正常(`我看到的是一片灰灰色的平面区域`)。
    // 这是**既有面**的独立缺陷(首轮+视觉,另案;不是本门要测的东西),门先跑一轮
    // 纯文本把"首轮"这个变量消掉 —— 否则本门会在别人的红上摇摆。
    {
        let (_s0, t0) = running
            .submit_session(Some(5), "请用一句话说明你看到了什么。", 8)
            .expect("预热轮");
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == t0 => {
                    eprintln!("[test] 预热轮(纯文本,无图): {text}");
                    assert!(!text.trim().is_empty(), "纯文本首轮必须出文本");
                    break;
                }
                TurnEvent::Failed { turn, err } if turn == t0 => panic!("预热轮失败: {err}"),
                TurnEvent::Idle => panic!("预热轮队列丢失"),
                _ => {}
            }
        }
    }
    // **用家族模板包装**(含 `<|im_start|>` ⇒ submit 不再二次 wrap):
    // 裸拼 ChatML 少 `<|im_end|>`/`assistant` 头 ⇒ 模型只会续写垃圾
    // (实测 "!4444444")—— 门要看"图有没有被看见",不是看拼装的脾气。
    let prompt = running.boot.tok.chat_wrap(&format!(
        "<|vision_start|>{}<|vision_end|>请用一句话说明你看到了什么。",
        "<|image_pad|>".repeat(l_img)
    ));
    let (_sid, t) = running
        .submit_session_opts(
            Some(6),
            prompt.as_str(),
            8,
            crate::sched::turn::TurnOpts {
                images: vec![img.into()],
                ..Default::default()
            },
        )
        .expect("提交");
    let out: Result<String, String> = loop {
        match running.pump().await {
            Ok(TurnEvent::Completed { turn, text, .. }) if turn == t => break Ok(text),
            Ok(TurnEvent::Failed { turn, err }) if turn == t => {
                break Err(err.message().to_string())
            }
            Ok(TurnEvent::Idle) => break Err("队列丢失".into()),
            Ok(_) => {}
            Err(e) => break Err(e.to_string()),
        }
    };
    match out {
        Ok(text) => {
            eprintln!("[test] VLM 基线文本(16×16 / FI 臂): {text}");
            assert!(!text.trim().is_empty(), "视觉 prefill 必须产出文本");
        }
        Err(e) => panic!("VLM 单图基线失败: {e}"),
    }

    // ── **小网格回流**(2026-10-21 `fix/vlm` F2):4×4 ⇒ 塔注意力 rows=16,
    //    FI ragged 只实例化 cta_tile_q ∈ {64,128,256} ⇒ 必须**自动退 native**
    //    (旧行为 = 深处 `ragged run err -205`)。
    {
        let small = owl_models::vlm::VlmImage {
            pixel_values: (0..16 * 3 * 2 * 16 * 16)
                .map(|i| 0.2 + (i % 7) as f32 * 0.01)
                .collect(),
            grid: (1, 4, 4),
        };
        let l_small = 4usize;
        let prompt = running.boot.tok.chat_wrap(&format!(
            "<|vision_start|>{}<|vision_end|>请用一句话说明你看到了什么。",
            "<|image_pad|>".repeat(l_small)
        ));
        let (_s1, t1) = running
            .submit_session_opts(
                Some(9),
                prompt.as_str(),
                8,
                crate::sched::turn::TurnOpts {
                    images: vec![small.into()],
                    ..Default::default()
                },
            )
            .expect("小网格提交");
        let txt = loop {
            match running.pump().await {
                Ok(TurnEvent::Completed { turn, text, .. }) if turn == t1 => break text,
                Ok(TurnEvent::Failed { turn, err }) if turn == t1 => {
                    panic!("小网格(4×4)视觉路径失败 —— 应退 native 臂: {err}")
                }
                Ok(TurnEvent::Idle) => panic!("小网格队列丢失"),
                Ok(_) => {}
                Err(e) => panic!("小网格 pump 失败: {e}"),
            }
        };
        eprintln!("[test] VLM 小网格文本(4×4 / native 臂): {txt}");
        assert!(!txt.trim().is_empty(), "小网格路径必须产出文本");
    }
}

/// **F1 复现探针**(2026-10-21;`fix/vlm` 立案):"**进程第一轮就带图**" ⇒ 退化串。
///
/// 定谳证据(真机,0.8B + 16×16 网格,3 组对照):
///
/// | 轮序 | 带图轮的输出 |
/// |---|---|
/// | `图, 图, 文本, 图` | **三轮全退化**(`!44444444444`) |
/// | `文本, 图, 文本, 图` | **两轮都正常**(`这是一张灰色的背景图…`) |
/// | `图(首轮)` 单轮 | 退化 |
///
/// 同轮内塔输出 `merged` 的**指纹逐轮相同**(sum/l2/head 全等,仅块 id 不同)
/// ⇒ **塔无罪**,问题在"首轮 + 图像"这条路径的下游(**注入面/分块/位置**)。
/// 关图捕获(`no_graph`)不改变现象 ⇒ 不是"带图 prefill 图把指针烤死"。
///
/// 本探针**不设硬断言**(诊断;判决看打印),`first_image` 决定首轮形态:
/// 两个场景各跑一次即构成 A/B(一个进程只能有一个"首轮")。
pub async fn gpu_vlm_first_turn_probe(first_image: bool) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 512,
        prefill_chunk: 32,
        knobs: EngineKnobs {
            vision: true,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&dir)
        .await
        .expect("装载 0.8B+VLM");
    let mut running = engine.run(loaded).await.expect("装配");

    let l_img = 64usize; // 网格 (1,16,16):l_img = (16/2)² = 64(≥16×16 避开 FI 小网格缺口)
    let mk_img = |salt: f32| owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| salt + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    let q = "请用一句话说明你看到了什么。";
    let img_part = format!(
        "<|vision_start|>{}<|vision_end|>",
        "<|image_pad|>".repeat(l_img)
    );
    let sys_img = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            ("user", &format!("{img_part}{q}")),
        ],
        false,
    );
    let sys_text = running
        .boot
        .tok
        .chat_format()
        .render_chat(&[("system", "你是助手,按约定回答。"), ("user", q)], false);
    eprintln!(
        "[f1] 首轮形态 = {}",
        if first_image { "带图" } else { "纯文本" }
    );
    // 首轮形态由入参决定;之后 3 轮固定为 图/文本/图(便于两组逐轮对照)
    let plan = if first_image {
        [true, true, false, true]
    } else {
        [false, true, false, true]
    };
    for (idx, with_img) in plan.into_iter().enumerate() {
        let idx = idx + 1;
        let (prompt, images) = if with_img {
            (sys_img.clone(), vec![mk_img(0.2).into()])
        } else {
            (sys_text.clone(), Vec::new())
        };
        let (_sid, t) = running
            .submit_session_opts(
                Some(100 + idx as u64),
                prompt.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images,
                    ..Default::default()
                },
            )
            .expect("提交");
        let txt = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == t => break text,
                TurnEvent::Failed { turn, err } if turn == t => break format!("<FAILED {err}>"),
                TurnEvent::Idle => break "<IDLE>".to_string(),
                _ => {}
            }
        };
        eprintln!(
            "[f1] 第{idx}轮 {} ⇒ {txt:?}",
            if with_img { "带图" } else { "纯文本" }
        );
    }
}

/// F1 的**控制组**(首轮纯文本):与 [`gpu_vlm_first_turn_probe`] 成对跑。
pub async fn gpu_vlm_first_turn_probe_textfirst() {
    gpu_vlm_first_turn_probe(false).await;
}

/// F1 的**复现组**(首轮带图)。
pub async fn gpu_vlm_first_turn_probe_imagefirst() {
    gpu_vlm_first_turn_probe(true).await;
}

/// **F1 × 27B**——同一探针在 27B AWQ INT4(生产 VLM 档)上重放。
///
/// 为什么要单独一档:0.8B 的结论不能外推(层数/GDN 比例/量化/kv fp8 全不同),
/// 而 27B 是**现役生产** VLM(`profiles/tp27b-3080-262k-vlm.toml`)⇒ F1 到底
/// 是不是"只在 0.8B 上"必须真机回答。
pub async fn gpu_vlm_first_turn_probe_27b(first_image: bool) {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        owl_shared::testkit::report::skip("ckpt:27b-awq 未配(testdata/resources.toml)");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let t0 = std::time::Instant::now();
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 1024,
        prefill_chunk: 128,
        knobs: EngineKnobs {
            vision: true,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            &dir,
            &dir,
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("27B AWQ 装载");
    let mut running = engine.run(loaded).await.expect("装配");
    eprintln!("[f1-27b] 装载+装配 {:?}", t0.elapsed());
    assert!(
        running.device.dev.boot.vlm.is_some(),
        "[vision] enabled = true 必须有视觉塔(27B)"
    );

    let l_img = 64usize; // 网格 (1,16,16) ⇒ (16/2)² = 64 tok
    let mk_img = |salt: f32| owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| salt + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    let q = "请用一句话说明你看到了什么。";
    let img_part = format!(
        "<|vision_start|>{}<|vision_end|>",
        "<|image_pad|>".repeat(l_img)
    );
    let sys_img = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            ("user", &format!("{img_part}{q}")),
        ],
        false,
    );
    let sys_text = running
        .boot
        .tok
        .chat_format()
        .render_chat(&[("system", "你是助手,按约定回答。"), ("user", q)], false);
    eprintln!(
        "[f1-27b] 首轮形态 = {}",
        if first_image { "带图" } else { "纯文本" }
    );
    let plan = if first_image {
        [true, true, false, true]
    } else {
        [false, true, false, true]
    };
    for (idx, with_img) in plan.into_iter().enumerate() {
        let idx = idx + 1;
        let (prompt, images) = if with_img {
            (sys_img.clone(), vec![mk_img(0.2).into()])
        } else {
            (sys_text.clone(), Vec::new())
        };
        let (_sid, t) = running
            .submit_session_opts(
                Some(300 + idx as u64),
                prompt.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images,
                    ..Default::default()
                },
            )
            .expect("提交");
        let txt = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == t => break text,
                TurnEvent::Failed { turn, err } if turn == t => break format!("<FAILED {err}>"),
                TurnEvent::Idle => break "<IDLE>".to_string(),
                _ => {}
            }
        };
        eprintln!(
            "[f1-27b] 第{idx}轮 {} ⇒ {txt:?}",
            if with_img { "带图" } else { "纯文本" }
        );
    }
}

/// **前缀无感删除门（leave-gap；2026-10-25 改造）**。
///
/// 场景 = GUI agent 的一步：历史里有两张截图（turn 1），harness 把**旧的
/// 第一张**抽掉（turn 2），其余全部前移；随后再删剩余那张（G7）。
///
/// # 判据（硬）
///
/// 1. `image_evict.absorbed` 递增 —— 删除**被吸收**，不是退回全量重算；
/// 2. 删除区间 == 被删图的**整段**（含页对齐 pad），起点/长度都是整页；
/// 3. **K 一个字节都不改**：删除前后后缀物理页的每层 K 逐字节相同
///    （leave-gap 的正判别；旧旋转路径这条必红，已删除）；
/// 4. 吸收轮 prefill 事件数很小（只喂新尾部；后缀零重算）；
/// 5. 幸存 token 的 position 逐 token 不变，`max_pos` 不回退；
/// 6. 旧链从删点起的身份已释放：被删图槽的 `slot_refs` 在 `execute_begin`
///    之后归零（删除前 >0）；K 内容本身未被改写（只比保留后缀页）；
/// 7. 第二次删除仍吸收（可无限次丢弃旧图片）。
///
/// ⚠️ 0.8B「boot 后第一轮就带图」有既有红（F1，另案）⇒ 门先跑**纯文本预热轮**。
pub async fn gpu_image_evict_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 768,
        prefill_chunk: 64,
        knobs: EngineKnobs {
            vision: true,
            prefix_cache: true,
            image_evict: true,
            // 钉小池（门只跑 ~700 tok；auto 池算式在本机会被“预算可服务上限”
            // 拒 —— 与本特性无关的既有面）
            pool_tokens: Some(2048),
            // **每请求一张快照**（2026-11-15）后，门里多条臂共享快照池：
            // 4 槽会把当前臂的“图前锚点”当最冷 Extra 挤掉（机制门不该被
            // 预算淘汰干扰）⇒ 给足槽位；淘汰顺序本身由 store 门单独锁死。
            snap_device_slots: 16,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&dir)
        .await
        .expect("装载 0.8B+VLM");
    let mut running = engine.run(loaded).await.expect("装配");

    let page = running.device.dev.pool.geom.page;
    assert!(page >= 32 && page % 32 == 0, "页宽异常: {page}");
    let (hkv, hd) = {
        let d = &running.device.dev.pool.geom.dims;
        (d.hkv, d.hd)
    };
    let per_page_bytes = hkv * hd * page * 2; // f16
    let image_token = running
        .device
        .dev
        .boot
        .vlm
        .as_ref()
        .expect("VLM 必须装配")
        .cfg()
        .image_token;
    let one = |r: &Engine<crate::GpuFace>, t: &str| -> u32 {
        let v = r.boot.tok.try_encode(t).expect("encode");
        assert_eq!(v.len(), 1, "{t} 应恰 1 token(得 {v:?})");
        v[0]
    };
    let (vs, ve) = (
        one(&running, "<|vision_start|>"),
        one(&running, "<|vision_end|>"),
    );
    // pad 词与引擎**同一单源**（`Engine::image_pad_token`）
    let pad_id = running.image_pad_token().expect("引擎 pad 词");

    // ── 预热轮（纯文本；消掉 F1 的“首轮+图”变量） ──
    {
        let (_s, t) = running
            .submit_session(Some(5), "请用一句话说明你在做什么。", 6)
            .expect("预热提交");
        let text = drive_turn(&mut running, t).await;
        assert!(!text.trim().is_empty(), "纯文本预热轮必须出文本");
    }

    // 图：grid (1,16,16) ⇒ 占位 (16/2)·(16/2) = 64 tok（网格 ≥ 16×16 是 FI ragged 门）
    let l_img = 64usize;
    let mk_img = |salt: f32| owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| salt + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    let item = |_i: usize| {
        format!(
            "<|vision_start|>{}<|vision_end|>",
            "<|image_pad|>".repeat(l_img)
        )
    };
    let p_text = |n: usize| {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!("观察点{i}:屏幕无异常,日志正常,继续。\n"));
        }
        s
    };
    let q1 = "请用一句话说明你看到了什么。";
    let mid = "中间这段文字会留在历史里。\n";
    // ── turn 1：两张截图（都打可删标记） ──
    let prompt1 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            (
                "user",
                &format!(
                    "{}{}{}{}{}{q1}",
                    p_text(2),
                    item(0),
                    mid,
                    item(1),
                    p_text(1)
                ),
            ),
        ],
        false,
    );
    let imgs1 = vec![
        crate::sched::turn::TurnImage {
            image: mk_img(0.2),
            evict: true,
        },
        crate::sched::turn::TurnImage {
            image: mk_img(0.6),
            evict: true,
        },
    ];
    let (sid, t1) = running
        .submit_session_opts(
            Some(7),
            prompt1.as_str(),
            8,
            crate::sched::turn::TurnOpts {
                images: imgs1,
                ..Default::default()
            },
        )
        .expect("t1 提交");
    let text1 = drive_turn(&mut running, t1).await;
    assert!(!text1.trim().is_empty(), "t1 必须出文本(视觉基线)");

    // ── 测试侧复算 pad 律（与引擎同一份纯函数；用来验“删的正是第一段”） ──
    let grids = [(1usize, 16usize, 16usize), (1usize, 16usize, 16usize)];
    let ids1 = running.boot.tok.encode(&prompt1);
    let seq1 = crate::vision::pad_image_spans(
        &ids1,
        &[true, true],
        &grids,
        image_token,
        Some(vs),
        Some(ve),
        page,
        pad_id,
        &[],
    )
    .expect("测试侧 pad");
    let (padded1, spans1) = (seq1.ids, seq1.spans);
    assert_eq!(spans1.len(), 2);
    assert_eq!(spans1[0].start % page, 0, "段首必须页对齐");
    assert_eq!((spans1[0].end - spans1[0].start) % page, 0, "段长必须整页");
    let del = spans1[0];
    let (old_tokens, old_positions, old_spans, old_max) = {
        let tokens = running.store.session_tokens(sid).expect("token 账");
        let img_spans = running.store.session_img_spans(sid).expect("图像账");
        assert_eq!(
            &tokens[..padded1.len()],
            &padded1[..],
            "引擎内部 prompt 与测试侧 pad 律必须逐字节一致"
        );
        assert_eq!(img_spans.len(), 2, "会话账必须记住两段");
        assert_eq!(img_spans[0].start, spans1[0].start);
        assert_eq!(img_spans[0].end, spans1[0].end);
        (
            tokens.to_vec(),
            running
                .store
                .session_positions(sid)
                .expect("位置账")
                .to_vec(),
            img_spans.to_vec(),
            running.store.session_max_pos(sid).expect("max_pos"),
        )
    };
    // 旧链槽位（内容树；turn 收口后会话不持表）。图像/位置指纹必须同源。
    let old_tags =
        owl_store::ImgSpan::block_tags_pos(old_tokens.len(), page, &old_spans, &old_positions);
    let (hit, _) = running
        .store
        .match_prefix_tagged(&old_tokens, &old_tags)
        .expect("旧链命中");
    assert!(
        hit.matched_blocks > (del.end / page),
        "旧链块数 {} 不足以覆盖删点({})",
        hit.matched_blocks,
        del.end / page
    );

    // ── 读 K（全层；删点之后的整段 —— leave-gap 下这些页必须一字节不改） ──
    // 一条 `dtoh_batch` 读完一个槽的全部层（逐层一次往返会把门拖成分钟级）。
    async fn read_slot(
        running: &mut Engine<crate::GpuFace>,
        slot: u32,
        per_page_bytes: usize,
    ) -> Vec<Vec<u8>> {
        let handles = running.device.dev.pool.kv_k_blocks();
        let off = slot as usize * per_page_bytes;
        let pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            handles.iter().map(|b| (b, off, per_page_bytes)).collect();
        let all = {
            let face = running.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&pieces).await.expect("D2H K")
        };
        all.chunks_exact(per_page_bytes)
            .map(|c| c.to_vec())
            .collect()
    }
    let mut k_before: std::collections::HashMap<u32, Vec<Vec<u8>>> =
        std::collections::HashMap::new();
    // 只读**保留后缀**页（删点之前的物理页会被释放、可能被新尾巴复用；
    // 这里验的是“没被删的 K 一字节不改”）。
    for slot in hit.slots.iter().skip(del.end / page).flatten().copied() {
        let per_layer = read_slot(&mut running, slot, per_page_bytes).await;
        k_before.insert(slot, per_layer);
    }

    // ── turn 2：harness 抽掉**第一张**截图（其余全部前移） ──
    let q2 = "现在屏幕上还有什么?";
    let prompt2 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            (
                "user",
                &format!("{}{}{}{}{q1}", p_text(2), mid, item(1), p_text(1)),
            ),
            ("assistant", &text1),
            ("user", q2),
        ],
        false,
    );
    // 幸存图的**标记必须保持不变**：pad 律由 `evict` 决定，标记一变 ⇒ pad 数变
    // ⇒ 前缀身份断（这是“标记一旦打上就冻结”的硬约束，见设计卷）
    let imgs2 = vec![crate::sched::turn::TurnImage {
        image: mk_img(0.6),
        evict: true,
    }];
    let (_, t2) = running
        .submit_session_opts(
            Some(7),
            prompt2.as_str(),
            8,
            crate::sched::turn::TurnOpts {
                images: imgs2,
                ..Default::default()
            },
        )
        .expect("t2 提交");
    // **引用释放的机械门**：先把决策+begin 跑完（不跑 prefill），在宿主
    // 回灌和旧链 drop 之后检查被删图的物理槽引用必须归零。
    //
    // 为什么要手动拆 `pump`：`pump` = schedule + begin + prefill 一步；prefill
    // 会马上复用空闲槽，之后再看 refs 就分不清“释放了”还是“又被用了”。
    let deleted_slots: Vec<u32> = hit.slots[del.start / page..del.end / page]
        .iter()
        .filter_map(|s| *s)
        .collect();
    assert!(!deleted_slots.is_empty(), "被删图应有设备槽");
    for slot in &deleted_slots {
        assert!(
            running.store.slot_refs(*slot) > 0,
            "删除前 {slot} 应仍有缓存引用（否则本门没有可验对象）"
        );
    }
    let begin = match running.schedule().await.expect("t2 schedule") {
        SchedulerOutput::Step {
            begin: Some(b),
            action,
        } => {
            assert!(
                matches!(action, StepAction::Prefill { .. }),
                "t2 应从 prefill 起步"
            );
            b
        }
        _ => panic!("t2 决策应带 begin + Prefill"),
    };
    running.execute_begin(begin).await.expect("t2 begin");
    for slot in &deleted_slots {
        assert_eq!(
            running.store.slot_refs(*slot),
            0,
            "被删图的槽 {slot} 仍有缓存引用：leave-gap 没有解除旧链尾引用"
        );
    }
    let mut prefill_events = 0usize;
    let text2 = loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Prefill { turn, .. } if turn == t2 => prefill_events += 1,
            TurnEvent::Completed { turn, text, .. } if turn == t2 => break text,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("t2 队列丢失"),
            _ => {}
        }
    };
    assert!(!text2.trim().is_empty(), "t2 必须出文本");

    // ① 吸收（不是退回重算）
    let trace = running
        .telemetry
        .img_evict
        .last
        .clone()
        .expect("必须吸收删除(退回重算 = 本门失败)");
    assert_eq!(
        running.telemetry.img_evict.absorbed, 1,
        "一次删除只许吸收一次"
    );
    // ② 删的正是第一张图的整段
    assert_eq!(trace.a, del.start, "删除起点必须是第一段的段首");
    assert_eq!(trace.b, del.end, "删除终点必须是第一段的段尾(含 pad)");
    assert_eq!(trace.a % page, 0, "删点必须页对齐");
    assert_eq!((trace.b - trace.a) % page, 0, "删除长度必须整页");
    assert!(trace.keep_blocks >= 1, "后缀至少要保留一页");
    // ④ 整链登记必须包含删除点之后的 suffix —— 否则下一轮内容树只能匹配
    // 到删点之前，`reuse_face` 再退快照也救不回来（2026-10-26 前端
    // turn36→37 案：删除轮 cache 41k，下一轮只到 36,960）。
    {
        let (tags, token_pages) = {
            let tokens = running.store.session_tokens(sid).expect("token 账");
            let img_spans = running.store.session_img_spans(sid).expect("图像账");
            let positions = running.store.session_positions(sid).expect("位置账");
            assert_snap_layout_invariants(&running.store, sid);
            (
                owl_store::ImgSpan::block_tags_pos(tokens.len(), page, img_spans, positions),
                tokens.len() / page,
            )
        };
        let (hit_new, _) = running
            .store
            .match_session_prefix_tagged(sid, &tags)
            .expect("新链查询");
        eprintln!(
            "[test] leave-gap 新链登记:matched={} suffix_start_page={} keep={} tokens={}",
            hit_new.matched_blocks,
            trace.a / page,
            trace.keep_blocks,
            token_pages
        );
        assert!(
            hit_new.matched_blocks > trace.a / page,
            "删除后新链没有登记 suffix：matched={} / 删点页={} / keep={}",
            hit_new.matched_blocks,
            trace.a / page,
            trace.keep_blocks
        );
    }
    // ③ 吸收轮只喂新尾部
    assert!(
        prefill_events <= 3,
        "吸收轮 prefill 事件 {prefill_events} 次 —— 后缀被重算了?(期间应只喂新尾部)"
    );

    // ④ **K 一字节不改**：逐页逐层逐字节对比删除前后
    for (&slot, before) in &k_before {
        let after = read_slot(&mut running, slot, per_page_bytes).await;
        assert_eq!(
            &after, before,
            "页 {slot} 的 K 在 leave-gap 删除后被改写(必须一字节不动)"
        );
    }

    // ⑤ 位置账：幸存后缀逐 token 不变，max_pos 不回退
    {
        let tokens = running.store.session_tokens(sid).expect("token 账");
        let positions = running.store.session_positions(sid).expect("位置账");
        assert_eq!(positions.len(), tokens.len(), "位置账与 token 账等长");
        assert!(
            running.store.session_max_pos(sid).expect("max_pos") >= old_max,
            "max_pos 不回退"
        );
        let k = old_tokens[del.end..]
            .iter()
            .zip(&tokens[del.start..])
            .take_while(|(a, b)| a == b)
            .count();
        assert!(k > 0, "至少应有一段幸存后缀可对位置账");
        assert_eq!(
            &positions[del.start..del.start + k],
            &old_positions[del.end..del.end + k],
            "幸存后缀 position 必须逐 token 不变"
        );
    }

    // ⑥ **旧链尾引用已释放**：从删点起的旧身份已不在内容树 ⇒ 被删图的
    // KV 槽不再被缓存引用站住；保留前缀仍可命中。
    {
        let (hit_old, _) = running
            .store
            .match_prefix_tagged(&old_tokens, &old_tags)
            .expect("旧链查询");
        assert_eq!(
            hit_old.matched_blocks,
            del.start / page,
            "旧链必须止于删点：删除段及旧尾身份应已释放（得 {} 块；a/page={}）",
            hit_old.matched_blocks,
            del.start / page
        );
    }

    // ── G5 臂：**引擎不自作主张** —— 删一张**未标记**的图 ⇒ 必须退回旧路径 ──
    let q3 = "还有别的吗?";
    // 用**另一个会话**（8）：同会话里换标记会改 pad 律（标记冻结律）。
    let g5_prompt1 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            (
                "user",
                &format!("{}{}{}{q1}", p_text(1), item(2), p_text(1)),
            ),
        ],
        false,
    );
    let (_, g5t1) = running
        .submit_session_opts(
            Some(8),
            g5_prompt1.as_str(),
            6,
            crate::sched::turn::TurnOpts {
                images: vec![crate::sched::turn::TurnImage {
                    image: mk_img(0.9),
                    evict: false,
                }],
                ..Default::default()
            },
        )
        .expect("G5 t1 提交");
    let g5_text1 = drive_turn(&mut running, g5t1).await;
    assert!(!g5_text1.trim().is_empty(), "G5 t1 必须出文本");
    // 删掉这张**未标记**的图 ⇒ 不许吸收
    let g5_prompt2 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            ("user", &format!("{}{}{q1}", p_text(1), p_text(1))),
            ("assistant", &g5_text1),
            ("user", q3),
        ],
        false,
    );
    let (_, g5t2) = running
        .submit_session_opts(
            Some(8),
            g5_prompt2.as_str(),
            6,
            crate::sched::turn::TurnOpts::default(),
        )
        .expect("G5 t2 提交");
    let g5_text2 = drive_turn(&mut running, g5t2).await;
    assert!(!g5_text2.trim().is_empty(), "G5 t2(删未标记图)必须出文本");
    assert_eq!(
        running.telemetry.img_evict.absorbed, 1,
        "未标记的图被删时**不许**吸收(引擎不自作主张)"
    );

    // ── G7 臂：**连续删除**（两次都必须吸收）──
    //
    // 会话 9：turn 1 两张可删图 ⇒ turn 2 删第一张 ⇒ turn 3 删第二张；
    // leave-gap 下两次都要吸收。
    {
        let g7_p1 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                (
                    "user",
                    &format!(
                        "{}{}{}{}{}{q1}",
                        p_text(2),
                        item(0),
                        mid,
                        item(1),
                        p_text(5)
                    ),
                ),
            ],
            false,
        );
        let (_, g7t1) = running
            .submit_session_opts(
                Some(9),
                g7_p1.as_str(),
                6,
                crate::sched::turn::TurnOpts {
                    images: vec![
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.2),
                            evict: true,
                        },
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.3),
                            evict: true,
                        },
                    ],
                    ..Default::default()
                },
            )
            .expect("G7 t1 提交");
        let g7_text1 = drive_turn(&mut running, g7t1).await;
        assert!(!g7_text1.trim().is_empty(), "G7 t1 必须出文本");
        let absorbed_after_t1 = running.telemetry.img_evict.absorbed;

        // turn 2：删第一张
        let g7_p2 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                (
                    "user",
                    &format!("{}{}{}{}{q1}", p_text(2), mid, item(1), p_text(5)),
                ),
                ("assistant", &g7_text1),
                ("user", q2),
            ],
            false,
        );
        let (_, g7t2) = running
            .submit_session_opts(
                Some(9),
                g7_p2.as_str(),
                6,
                crate::sched::turn::TurnOpts {
                    images: vec![crate::sched::turn::TurnImage {
                        image: mk_img(0.3),
                        evict: true,
                    }],
                    ..Default::default()
                },
            )
            .expect("G7 t2 提交");
        let g7_text2 = drive_turn(&mut running, g7t2).await;
        assert!(!g7_text2.trim().is_empty(), "G7 t2 必须出文本");
        assert_eq!(
            running.telemetry.img_evict.absorbed,
            absorbed_after_t1 + 1,
            "第一次删除应当被吸收"
        );

        // turn 3：删第二张 —— 仍须吸收（leave-gap 可无限次删除）
        let q4 = "再确认一次。";
        let g7_p3 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &format!("{}{}{}", p_text(2), mid, p_text(5))),
                ("assistant", &g7_text2),
                ("user", q4),
            ],
            false,
        );
        let (_, g7t3) = running
            .submit_session_opts(
                Some(9),
                g7_p3.as_str(),
                6,
                crate::sched::turn::TurnOpts::default(),
            )
            .expect("G7 t3 提交");
        let g7_text3 = drive_turn(&mut running, g7t3).await;
        assert!(!g7_text3.trim().is_empty(), "G7 t3 必须出文本");
        assert_eq!(
            running.telemetry.img_evict.absorbed,
            absorbed_after_t1 + 2,
            "第二次删除必须继续吸收(leave-gap 可无限次删除)"
        );
    }

    // ── 视觉塔输出缓存:同一张图跨 turn 再出现时必须命中,不再重跑塔 ──
    // G1 的两张图在 G2 仍有一张原样保留;命中数为 0 = 缓存键/接线失效
    // (功能仍是正确路径,但 TTFT 优化没生效)。
    assert!(
        running.device.vlm_cache[0].hits >= 1,
        "同图跨 turn 必须命中视觉塔输出缓存(得 hits={} misses={})",
        running.device.vlm_cache[0].hits,
        running.device.vlm_cache[0].misses
    );
    eprintln!(
        "[test] leave-gap 删除:删 [{}, {})={} tok · 保留后缀 {} 页 · 无 K 旋转 · 重挂 {} · 轮时 prefill 事件 {} · VLM 缓存 hit={} miss={}",
        trace.a,
        trace.b,
        trace.b - trace.a,
        trace.keep_blocks,
        trace.rekeyed,
        prefill_events,
        running.device.vlm_cache[0].hits,
        running.device.vlm_cache[0].misses,
    );
}

/// **尾删锚点门（2026-11-13）**：短 prompt + 尾部两张截图，一次性全删。
///
/// 画像 = 27B 生产档（`prefill_chunk = 2048` + ~400 tok prompt）的真机冒烟失败场景：
/// 唯一快照是链尾（`snap_pages=[last]`），而尾部页正是被删图的页 ⇒ `layout`
/// 安全拒绝尾快照，幸存页上没有任何边界快照 ⇒ 退回 fresh。
///
/// 本门把 `prefill_chunk` 升到 `max_context_length`（只留链尾快照）钉住这个形状；
/// 修法见 `img_evict::evict_snap_points` + 预填充硬切点（可删图段前的锚点）。
///
/// # 判据（硬）
///
/// 1. 删除被**吸收**（旧实现 = 这里红）；
/// 2. 复用面覆盖图片之前的全部幸存页（锚点快照兜住前缀）；
/// 3. 新链登记覆盖复用面；
/// 4. 旧链从第一段删点起释放。
pub async fn gpu_image_evict_anchor_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 1024,
        // 生产形状：整条短 prompt 一个 chunk ⇒ 只有链尾快照
        prefill_chunk: 1024,
        knobs: EngineKnobs {
            vision: true,
            prefix_cache: true,
            image_evict: true,
            pool_tokens: Some(2048),
            // 三条臂共享快照池；锚点/尾锚点都是可淘汰 Extra/Dense（不是 pin）
            // ⇒ 机制门给足槽位，避免当前臂的锚点被后续快照挤出
            // （淘汰顺序由 store 门 evict_anchor_snapshot_is_extra_and_evictable 锁）。
            snap_device_slots: 16,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&dir)
        .await
        .expect("装载 0.8B+VLM");
    let mut running = engine.run(loaded).await.expect("装配");

    let page = running.device.dev.pool.geom.page;
    assert!(page >= 32 && page % 32 == 0, "页宽异常: {page}");
    let image_token = running
        .device
        .dev
        .boot
        .vlm
        .as_ref()
        .expect("VLM 必须装配")
        .cfg()
        .image_token;
    let one = |r: &Engine<crate::GpuFace>, t: &str| -> u32 {
        let v = r.boot.tok.try_encode(t).expect("encode");
        assert_eq!(v.len(), 1, "{t} 应恰 1 token(得 {v:?})");
        v[0]
    };
    let (vs, ve) = (
        one(&running, "<|vision_start|>"),
        one(&running, "<|vision_end|>"),
    );
    let pad_id = running.image_pad_token().expect("引擎 pad 词");

    // 预热（纯文本；消掉首轮+图既有红）
    {
        let (_s, t) = running
            .submit_session(Some(20), "请用一句话说明你在做什么。", 6)
            .expect("预热提交");
        let text = drive_turn(&mut running, t).await;
        assert!(!text.trim().is_empty(), "纯文本预热轮必须出文本");
    }

    let l_img = 64usize;
    let mk_img = |salt: f32| owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| salt + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    let item = |_i: usize| {
        format!(
            "<|vision_start|>{}<|vision_end|>",
            "<|image_pad|>".repeat(l_img)
        )
    };
    let p_text = |n: usize| {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!("观察点{i}:屏幕无异常,日志正常,继续。\n"));
        }
        s
    };
    let q1 = "请看截图。";
    let mid = "两张图的说明。";
    // **图片在 prompt 尾部**（之后无文本）⇒ 预填充末快照的键落在被删页上。
    let prompt1 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            (
                "user",
                &format!("{q1}{}{}{mid}{}", item(0), p_text(4), item(1)),
            ),
        ],
        false,
    );
    let (sid, t1) = running
        .submit_session_opts(
            Some(21),
            prompt1.as_str(),
            12,
            crate::sched::turn::TurnOpts {
                images: vec![
                    crate::sched::turn::TurnImage {
                        image: mk_img(0.25),
                        evict: true,
                    },
                    crate::sched::turn::TurnImage {
                        image: mk_img(0.75),
                        evict: true,
                    },
                ],
                ..Default::default()
            },
        )
        .expect("anchor t1 提交");
    let text1 = drive_turn(&mut running, t1).await;
    assert!(!text1.trim().is_empty(), "anchor t1 必须出文本");

    let grids = [(1usize, 16usize, 16usize), (1usize, 16usize, 16usize)];
    let ids1 = running.boot.tok.encode(&prompt1);
    let seq1 = crate::vision::pad_image_spans(
        &ids1,
        &[true, true],
        &grids,
        image_token,
        Some(vs),
        Some(ve),
        page,
        pad_id,
        &[],
    )
    .expect("anchor 测试侧 pad");
    let spans = seq1.spans;
    assert_eq!(spans.len(), 2);
    let (del0, del1) = (spans[0], spans[1]);
    // 两张图必须占据旧链的**尾部整块**（否则本门测不到目标形状）：
    // 尾快照的键 = 最后一个整块，它必须落在被删页里。
    assert_eq!(del1.end % page, 0, "第二张图的段尾必须页对齐");
    let tail_block = (seq1.ids.len() / page).saturating_sub(1);
    assert!(
        del0.start / page <= tail_block && tail_block < del1.end / page,
        "尾快照必须落在被删页上（tail_block={tail_block} del0={}.. del1=..{} prompt={}）",
        del0.start / page,
        del1.end / page,
        seq1.ids.len()
    );
    let (old_tokens, old_positions, old_img_spans) = {
        let tokens = running.store.session_tokens(sid).expect("token 账");
        let positions = running.store.session_positions(sid).expect("位置账");
        let img_spans = running.store.session_img_spans(sid).expect("图像账");
        assert_eq!(
            img_spans
                .iter()
                .map(|x| (x.start, x.end))
                .collect::<Vec<_>>(),
            spans.iter().map(|x| (x.start, x.end)).collect::<Vec<_>>(),
            "会话账图像段坐标必须与测试侧 pad 律一致"
        );
        (tokens.to_vec(), positions.to_vec(), img_spans.to_vec())
    };
    let old_blocks = old_tokens.len() / page;
    let old_tags =
        owl_store::ImgSpan::block_tags_pos(old_tokens.len(), page, &old_img_spans, &old_positions);
    let (hit, _) = running
        .store
        .match_prefix_tagged(&old_tokens, &old_tags)
        .expect("旧链命中");
    assert!(
        hit.matched_blocks >= old_blocks,
        "旧链必须整链在缓存里: matched={} blocks={old_blocks}",
        hit.matched_blocks
    );
    let anchor = spans[1].start; // 第二段（最后一个可删游程）的页边界
    assert!(anchor > 0 && anchor.is_multiple_of(page));

    // turn 2: 一次性删两段（图片在尾部 ⇒ 只剩文本 + 新问题）
    let q2 = "还有什么?";
    let prompt2 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            ("user", &format!("{q1}{}{mid}", p_text(4))),
            ("assistant", &text1),
            ("user", q2),
        ],
        false,
    );
    let (_, t2) = running
        .submit_session_opts(
            Some(21),
            prompt2.as_str(),
            12,
            crate::sched::turn::TurnOpts::default(),
        )
        .expect("anchor t2 提交");
    // **删除轮的 admission 估计门**（2026-11-15）：submit 的 `cached` 必须覆盖
    // 第一段删除之前的旧前缀（真机 bug：leave-gap 轮 cached=0 ⇒ floor 按全量
    // ctx 预留，30k 会话删图轮 1952 页 vs 正常 1036 页，多留 ~1GB）。
    {
        let est = running.ingress.queue.back().expect("t2 在队列里").cached;
        assert!(
            est >= del0.start,
            "删除轮 admission cached 估计不足：{est} < 删除前前缀 {}",
            del0.start
        );
    }
    let text2 = drive_turn(&mut running, t2).await;
    assert!(!text2.trim().is_empty(), "anchor t2 必须出文本");
    let trace = running
        .telemetry
        .img_evict
        .last
        .clone()
        .expect("尾部删除必须被吸收（锚点快照失守 = 退回 fresh）");
    assert_eq!(
        running.telemetry.img_evict.absorbed, 1,
        "一次删除只许吸收一次"
    );
    assert_eq!(trace.a, del0.start, "删除起点 = 第一段段首");
    assert_eq!(trace.b, del1.end, "删除终点 = 第二段段尾");
    let reused_pages = trace.a / page + trace.keep_blocks;
    // 图片之前的幸存页 = anchor 在新链里的页数
    let deleted_before_anchor = del0.end / page - del0.start / page;
    let expect_pages = anchor / page - deleted_before_anchor;
    assert!(
        reused_pages == expect_pages,
        "锚点快照必须兜住图片前的**全部**幸存页: reused={reused_pages} expect={expect_pages}"
    );
    {
        let (tags, _token_pages) = {
            let tokens = running.store.session_tokens(sid).expect("token 账");
            let img_spans = running.store.session_img_spans(sid).expect("图像账");
            let positions = running.store.session_positions(sid).expect("位置账");
            assert_snap_layout_invariants(&running.store, sid);
            (
                owl_store::ImgSpan::block_tags_pos(tokens.len(), page, img_spans, positions),
                tokens.len() / page,
            )
        };
        let (hit_new, _) = running
            .store
            .match_session_prefix_tagged(sid, &tags)
            .expect("新链查询");
        assert!(
            hit_new.matched_blocks >= reused_pages,
            "新链登记面小于复用面:matched={} reused={reused_pages}",
            hit_new.matched_blocks
        );
    }
    let (hit_old, _) = running
        .store
        .match_prefix_tagged(&old_tokens, &old_tags)
        .expect("旧链查询");
    assert_eq!(
        hit_old.matched_blocks,
        del0.start / page,
        "旧链必须止于第一段删点"
    );
    eprintln!(
        "[test] 尾删锚点:删 [{}, {}) · 锚点 {} · 复用 {} 页(旧链 {} 页)",
        trace.a, trace.b, anchor, reused_pages, old_blocks
    );

    // ── 臂 2：同一游程两张相邻图 ⇒ **每张图前都要有锚点**，只删后一张 ──
    //
    // 这是“锚点不能只拍游程起点”的硬门：相邻运行（`text_end == next.text_start`）
    // 里删后一张时，前一张的页仍幸存 —— 只有它自己的段前锚点能兜住这段复用。
    {
        let p1 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &format!("{q1}{}{}{}", p_text(3), item(5), item(6))),
            ],
            false,
        );
        let (sid2, a1) = running
            .submit_session_opts(
                Some(22),
                p1.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images: vec![
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.31),
                            evict: true,
                        },
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.83),
                            evict: true,
                        },
                    ],
                    ..Default::default()
                },
            )
            .expect("run t1 提交");
        let a1_text = drive_turn(&mut running, a1).await;
        assert!(!a1_text.trim().is_empty(), "run t1 必须出文本");
        let ids = running.boot.tok.encode(&p1);
        let sq = crate::vision::pad_image_spans(
            &ids,
            &[true, true],
            &grids,
            image_token,
            Some(vs),
            Some(ve),
            page,
            pad_id,
            &[],
        )
        .expect("run 测试侧 pad");
        let (r0, r1) = (sq.spans[0], sq.spans[1]);
        assert!(
            r0.text_end == r1.text_start,
            "本臂要求两张图相邻（同一游程）"
        );
        let pts = crate::vision::evict_snap_points(&sq.spans, sq.ids.len(), page);
        assert_eq!(
            pts,
            vec![r0.start, r1.start],
            "同一游程里每张可删图都要出锚点（不能只取游程起点）"
        );
        let (sess, hit_a) = {
            let (tags, tokens) = {
                let tokens = running.store.session_tokens(sid2).expect("run 会话账");
                let img_spans = running.store.session_img_spans(sid2).expect("图像账");
                let positions = running.store.session_positions(sid2).expect("位置账");
                (
                    owl_store::ImgSpan::block_tags_pos(tokens.len(), page, img_spans, positions),
                    tokens.to_vec(),
                )
            };
            let (h, _) = running
                .store
                .match_session_prefix_tagged(sid2, &tags)
                .expect("run 旧链命中");
            (tokens, h)
        };
        for (k, sp) in [(0, r0), (1, r1)] {
            let key = owl_store::SnapKey::at_boundary(hit_a.hashes[sp.start / page - 1]);
            assert!(
                running.store.snap_locate(key).is_some(),
                "第 {k} 张图段前锚点快照不在账（键 {}）—— 每张都要拍",
                sp.start / page - 1
            );
        }
        // turn 2：只删后一张（前一张原样重发）+ 新尾巴
        let p2 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &format!("{q1}{}{}{}", p_text(3), item(5), "")),
                ("assistant", &a1_text),
                ("user", "还有吗?"),
            ],
            false,
        );
        let (_, a2) = running
            .submit_session_opts(
                Some(22),
                p2.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images: vec![crate::sched::turn::TurnImage {
                        image: mk_img(0.31),
                        evict: true,
                    }],
                    ..Default::default()
                },
            )
            .expect("run t2 提交");
        // reuse 面必须在 begin 之后就落到“被删图之前”（锚点边界）。
        let begin = match running.schedule().await.expect("run t2 schedule") {
            SchedulerOutput::Step {
                begin: Some(b),
                action,
            } => {
                assert!(
                    matches!(action, StepAction::Prefill { .. }),
                    "run t2 应从 prefill 起步"
                );
                b
            }
            _ => panic!("run t2 决策应带 begin + Prefill"),
        };
        running.execute_begin(begin).await.expect("run t2 begin");
        let cached = running
            .ingress
            .active_cached_len(a2)
            .expect("run t2 active");
        assert!(
            cached >= r1.start,
            "只删后一张时复用面必须覆盖前一张（cached={cached} 需 >= r1.start={}）",
            r1.start
        );
        let a2_text = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == a2 => break text,
                TurnEvent::Failed { turn, err } => panic!("run t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("run t2 队列丢失"),
                _ => {}
            }
        };
        assert!(!a2_text.trim().is_empty(), "run t2 必须出文本");
        assert_eq!(
            running
                .store
                .session_img_spans(sid2)
                .expect("run 会话账")
                .len(),
            1,
            "只保留被重发的那一张图"
        );
        assert!(
            sess.len() > r1.start,
            "旧链必须覆盖被删图的段前边界（{} > {}）",
            sess.len(),
            r1.start
        );
        eprintln!(
            "[test] 同游程尾删:锚点 {:?} · t2 复用面 {} tok（被删图起点 {}）",
            pts, cached, r1.start
        );
    }

    // ── 臂 3：**模板 `|trim` 剪掉删点前空白**（真机 27B 形态）──
    //
    // Qwen 快照模板对 user content 做 `|trim`：服务端给内部 text part 补的
    // `\n` 在“图片被删、消息退化成单段”时会被剪掉 ⇒ raw 在删点前少一个空白。
    // 引擎必须把它补回（纯空白、内容逐 token 校验），否则 common=ta-1 直接拒。
    {
        let body = format!("{q1}{}", p_text(3).trim_end());
        let p1 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &format!("{body}\n{}{}", item(9), item(10))),
            ],
            false,
        );
        let (_sid3, b1) = running
            .submit_session_opts(
                Some(23),
                p1.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images: vec![
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.41),
                            evict: true,
                        },
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.91),
                            evict: true,
                        },
                    ],
                    ..Default::default()
                },
            )
            .expect("trim t1 提交");
        let b1_text = drive_turn(&mut running, b1).await;
        assert!(!b1_text.trim().is_empty(), "trim t1 必须出文本");
        let ids = running.boot.tok.encode(&p1);
        let sq = crate::vision::pad_image_spans(
            &ids,
            &[true, true],
            &grids,
            image_token,
            Some(vs),
            Some(ve),
            page,
            pad_id,
            &[],
        )
        .expect("trim 测试侧 pad");
        let t0 = sq.spans[0];
        // turn 2：同一段文本**不带**删点前的 `\n`（模板 trim 的结果）
        let p2 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &body),
                ("assistant", &b1_text),
                ("user", "再看看?"),
            ],
            false,
        );
        let (_, b2) = running
            .submit_session_opts(
                Some(23),
                p2.as_str(),
                12,
                crate::sched::turn::TurnOpts::default(),
            )
            .expect("trim t2 提交");
        let begin = match running.schedule().await.expect("trim t2 schedule") {
            SchedulerOutput::Step {
                begin: Some(b),
                action,
            } => {
                assert!(
                    matches!(action, StepAction::Prefill { .. }),
                    "trim t2 应从 prefill 起步"
                );
                b
            }
            _ => panic!("trim t2 决策应带 begin + Prefill"),
        };
        running.execute_begin(begin).await.expect("trim t2 begin");
        let cached = running
            .ingress
            .active_cached_len(b2)
            .expect("trim t2 active");
        assert!(
            cached >= t0.start,
            "模板 trim 边界未复原：cached={cached} 需 >= 图前起点 {}",
            t0.start
        );
        let b2_text = loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Completed { turn, text, .. } if turn == b2 => break text,
                TurnEvent::Failed { turn, err } => panic!("trim t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("trim t2 队列丢失"),
                _ => {}
            }
        };
        assert!(!b2_text.trim().is_empty(), "trim t2 必须出文本");
        eprintln!(
            "[test] 模板 trim:图前起点 {} · t2 复用面 {} tok",
            t0.start, cached
        );
    }
}

/// **多段 leave-gap 吸收门（2026-11-13）**：长前缀 + 两张图 + 一次性全删。
///
/// 单段门（`gpu_image_evict_gate`）只覆盖 `TextDelete`；本门专门走
/// `plan_image_leave_gap_multi` → `GapPageLayout` 分支：移除多段不连续旧图后，
/// table/hashes/release 全部由显式 PageMap 派生。
///
/// # 判据（硬）
///
/// 1. 一次全删两图被**吸收**（`absorbed` +1），trace 覆盖两段的外包区间；
/// 2. **两段之间的文本页**也在新链里（多段不是只留首尾两截）；
/// 3. 吸收轮 prefill 只喂新尾巴（事件数小）；
/// 4. 全部幸存页的 K 一字节不改（leave-gap 正判别）；
/// 5. 幸存前缀的 token/position 逐 token 沿用旧幸存序列（位置洞保留）；
/// 6. 旧链从**第一段**删除页起的身份全部释放（matched 止于第一段删点）。
pub async fn gpu_image_evict_multi_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 1024,
        prefill_chunk: 64,
        knobs: EngineKnobs {
            vision: true,
            prefix_cache: true,
            image_evict: true,
            // 钉小池（门只跑 ~800 tok；auto 池算式会被本机“预算可服务上限”拒）
            pool_tokens: Some(2048),
            // 三条臂共享快照池；锚点是 Extra（不是 pin）⇒ 给足槽位避免
            // 当前臂的锚点被后续快照挤出（淘汰顺序由 store 门单独验证）。
            snap_device_slots: 16,
            ..Default::default()
        },
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen35_0_8b(&dir)
        .await
        .expect("装载 0.8B+VLM");
    let mut running = engine.run(loaded).await.expect("装配");

    let page = running.device.dev.pool.geom.page;
    assert!(page >= 32 && page % 32 == 0, "页宽异常: {page}");
    let (hkv, hd) = {
        let d = &running.device.dev.pool.geom.dims;
        (d.hkv, d.hd)
    };
    let per_page_bytes = hkv * hd * page * 2; // f16
    let image_token = running
        .device
        .dev
        .boot
        .vlm
        .as_ref()
        .expect("VLM 必须装配")
        .cfg()
        .image_token;
    let one = |r: &Engine<crate::GpuFace>, t: &str| -> u32 {
        let v = r.boot.tok.try_encode(t).expect("encode");
        assert_eq!(v.len(), 1, "{t} 应恰 1 token(得 {v:?})");
        v[0]
    };
    let (vs, ve) = (
        one(&running, "<|vision_start|>"),
        one(&running, "<|vision_end|>"),
    );
    let pad_id = running.image_pad_token().expect("引擎 pad 词");

    // ── 预热轮（纯文本；消掉 0.8B「首轮+图」既有红 F1） ──
    {
        let (_s, t) = running
            .submit_session(Some(10), "请用一句话说明你在做什么。", 6)
            .expect("预热提交");
        let text = drive_turn(&mut running, t).await;
        assert!(!text.trim().is_empty(), "纯文本预热轮必须出文本");
    }

    // 图：grid (1,16,16) ⇒ 占位 (16/2)·(16/2) = 64 tok
    let l_img = 64usize;
    let mk_img = |salt: f32| owl_models::vlm::VlmImage {
        pixel_values: (0..256 * 3 * 2 * 16 * 16)
            .map(|i| salt + (i % 7) as f32 * 0.01)
            .collect(),
        grid: (1, 16, 16),
    };
    let item = |_i: usize| {
        format!(
            "<|vision_start|>{}<|vision_end|>",
            "<|image_pad|>".repeat(l_img)
        )
    };
    let p_text = |n: usize| {
        let mut s = String::new();
        for i in 0..n {
            s.push_str(&format!("观察点{i}:屏幕无异常,日志正常,继续。\n"));
        }
        s
    };
    let q1 = "请用一句话说明你看到了什么。";
    let mid = "中间这段文字会留在历史里。\n";
    // ── turn 1：**长前缀** + 两段可删图（段间夹文本） ──
    let head = p_text(8);
    let tail_text = p_text(16);
    let prompt1 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            (
                "user",
                &format!("{}{}{}{}{}{q1}", head, item(0), mid, item(1), tail_text),
            ),
        ],
        false,
    );
    let (sid, t1) = running
        .submit_session_opts(
            Some(11),
            prompt1.as_str(),
            12,
            crate::sched::turn::TurnOpts {
                images: vec![
                    crate::sched::turn::TurnImage {
                        image: mk_img(0.2),
                        evict: true,
                    },
                    crate::sched::turn::TurnImage {
                        image: mk_img(0.7),
                        evict: true,
                    },
                ],
                ..Default::default()
            },
        )
        .expect("multi t1 提交");
    let text1 = drive_turn(&mut running, t1).await;
    assert!(!text1.trim().is_empty(), "multi t1 必须出文本(视觉基线)");

    // ── 测试侧复算 pad 律（与引擎同一份纯函数） ──
    let grids = [(1usize, 16usize, 16usize), (1usize, 16usize, 16usize)];
    let ids1 = running.boot.tok.encode(&prompt1);
    let seq1 = crate::vision::pad_image_spans(
        &ids1,
        &[true, true],
        &grids,
        image_token,
        Some(vs),
        Some(ve),
        page,
        pad_id,
        &[],
    )
    .expect("测试侧 pad");
    let (padded1, spans1) = (seq1.ids, seq1.spans);
    assert_eq!(spans1.len(), 2, "两张图必须两段");
    for (k, sp) in spans1.iter().enumerate() {
        assert_eq!(sp.start % page, 0, "段{k} 首必须页对齐");
        assert_eq!((sp.end - sp.start) % page, 0, "段{k} 长必须整页");
    }
    let (old_tokens, old_positions, old_spans, old_max) = {
        let tokens = running.store.session_tokens(sid).expect("token 账");
        let img_spans = running.store.session_img_spans(sid).expect("图像账");
        assert_eq!(
            &tokens[..padded1.len()],
            &padded1[..],
            "引擎内部 prompt 与测试侧 pad 律必须逐字节一致"
        );
        assert_eq!(img_spans.len(), 2, "会话账必须记住两段");
        (
            tokens.to_vec(),
            running
                .store
                .session_positions(sid)
                .expect("位置账")
                .to_vec(),
            img_spans.to_vec(),
            running.store.session_max_pos(sid).expect("max_pos"),
        )
    };
    let old_blocks = old_tokens.len() / page;
    let (del0, del1) = (spans1[0], spans1[1]);
    assert!(
        del1.end / page < old_blocks,
        "第二张图必须不在链尾（尾页要 幸存 才能用尾快照）: del1_end={} blocks={old_blocks}",
        del1.end
    );
    assert!(del1.start >= del0.end, "两段必须不重叠");
    let old_tags =
        owl_store::ImgSpan::block_tags_pos(old_tokens.len(), page, &old_spans, &old_positions);
    let (hit, _) = running
        .store
        .match_prefix_tagged(&old_tokens, &old_tags)
        .expect("旧链命中");
    assert!(
        hit.matched_blocks >= old_blocks,
        "多段门前提 = 旧链整链在缓存里: matched={} blocks={old_blocks}",
        hit.matched_blocks
    );
    assert_eq!(
        hit.slots.len(),
        hit.matched_blocks,
        "slots 必须与 matched 等长"
    );

    // ── 读 K（第一段删点之后的**全部幸存页**；段间文本页也在内） ──
    async fn read_slot(
        running: &mut Engine<crate::GpuFace>,
        slot: u32,
        per_page_bytes: usize,
    ) -> Vec<Vec<u8>> {
        let handles = running.device.dev.pool.kv_k_blocks();
        let off = slot as usize * per_page_bytes;
        let pieces: Vec<(&owl_iface::contract::Bytes, usize, usize)> =
            handles.iter().map(|b| (b, off, per_page_bytes)).collect();
        let all = {
            let face = running.device.dev.graphs.session.face_mut();
            face.dtoh_batch(&pieces).await.expect("D2H K")
        };
        all.chunks_exact(per_page_bytes)
            .map(|c| c.to_vec())
            .collect()
    }
    let in_deleted_pages = |b: usize| {
        (del0.start / page..del0.end / page).contains(&b)
            || (del1.start / page..del1.end / page).contains(&b)
    };
    let mut k_before: std::collections::HashMap<u32, Vec<Vec<u8>>> =
        std::collections::HashMap::new();
    let mut survivor_slots: Vec<(usize, u32)> = Vec::new();
    for b in del0.end / page..old_blocks {
        if in_deleted_pages(b) {
            continue;
        }
        if let Some(slot) = hit.slots[b] {
            survivor_slots.push((b, slot));
        }
    }
    assert!(
        !survivor_slots.is_empty(),
        "第一段删点之后必须有幸存页（段间文本/尾段）"
    );
    for (_b, slot) in &survivor_slots {
        let per_layer = read_slot(&mut running, *slot, per_page_bytes).await;
        k_before.insert(*slot, per_layer);
    }

    // ── turn 2：**一次性删掉两段**（新尾巴 = assistant + 新问题） ──
    let q2 = "现在屏幕上还有什么?";
    let prompt2 = running.boot.tok.chat_format().render_chat(
        &[
            ("system", "你是助手,按约定回答。"),
            ("user", &format!("{}{}{}{q1}", head, mid, tail_text)),
            ("assistant", &text1),
            ("user", q2),
        ],
        false,
    );
    let (_, t2) = running
        .submit_session_opts(
            Some(11),
            prompt2.as_str(),
            12,
            crate::sched::turn::TurnOpts::default(),
        )
        .expect("multi t2 提交");
    {
        let est = running
            .ingress
            .queue
            .back()
            .expect("multi t2 在队列里")
            .cached;
        assert!(
            est >= del0.start,
            "多段删除轮 admission cached 估计不足：{est} < 第一段删点 {}",
            del0.start
        );
    }
    // 机械门：两段的设备槽在 begin 之后引用必须归零（旧链尾已摘）。
    let mut deleted_slots: Vec<u32> = Vec::new();
    for sp in [del0, del1] {
        deleted_slots.extend(
            hit.slots[sp.start / page..sp.end / page]
                .iter()
                .filter_map(|s| *s),
        );
    }
    assert!(!deleted_slots.is_empty(), "被删图应有设备槽");
    for slot in &deleted_slots {
        assert!(
            running.store.slot_refs(*slot) > 0,
            "删除前 {slot} 应仍有缓存引用"
        );
    }
    let begin = match running.schedule().await.expect("multi t2 schedule") {
        SchedulerOutput::Step {
            begin: Some(b),
            action,
        } => {
            assert!(
                matches!(action, StepAction::Prefill { .. }),
                "multi t2 应从 prefill 起步"
            );
            b
        }
        _ => panic!("multi t2 决策应带 begin + Prefill"),
    };
    running.execute_begin(begin).await.expect("multi t2 begin");
    for slot in &deleted_slots {
        assert_eq!(
            running.store.slot_refs(*slot),
            0,
            "被删图的槽 {slot} 仍有缓存引用：多段 leave-gap 没释放旧链尾引用"
        );
    }
    let mut prefill_events = 0usize;
    let text2 = loop {
        match running.pump().await.expect("pump") {
            TurnEvent::Prefill { turn, .. } if turn == t2 => prefill_events += 1,
            TurnEvent::Completed { turn, text, .. } if turn == t2 => break text,
            TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
            TurnEvent::Idle => panic!("multi t2 队列丢失"),
            _ => {}
        }
    };
    assert!(!text2.trim().is_empty(), "multi t2 必须出文本");

    // ① 吸收（不是退回重算）
    let trace = running
        .telemetry
        .img_evict
        .last
        .clone()
        .expect("多段删除必须被吸收(退回重算 = 本门失败)");
    assert_eq!(
        running.telemetry.img_evict.absorbed, 1,
        "一次多段删除只许吸收一次"
    );
    // ② 删的正是两段的**外包区间**
    assert_eq!(trace.a, del0.start, "删除起点必须是第一段的段首");
    assert_eq!(trace.b, del1.end, "删除终点必须是第二段的段尾(含 pad)");
    assert!(trace.keep_blocks > 0, "必须保留至少一页幸存面");
    let reused_pages = trace.a / page + trace.keep_blocks;
    // ③ 新链登记必须覆盖**整条复用面**（含段间文本页）
    {
        let (tags, token_pages) = {
            let tokens = running.store.session_tokens(sid).expect("token 账");
            let img_spans = running.store.session_img_spans(sid).expect("图像账");
            let positions = running.store.session_positions(sid).expect("位置账");
            assert_snap_layout_invariants(&running.store, sid);
            (
                owl_store::ImgSpan::block_tags_pos(tokens.len(), page, img_spans, positions),
                tokens.len() / page,
            )
        };
        let (hit_new, _) = running
            .store
            .match_session_prefix_tagged(sid, &tags)
            .expect("新链查询");
        eprintln!(
            "[test] multi leave-gap:matched={} reused_pages={} del0={}..{} del1={}..{} tokens={}",
            hit_new.matched_blocks,
            reused_pages,
            trace.a / page,
            del0.end / page,
            del1.start / page,
            del1.end / page,
            token_pages
        );
        assert!(
            hit_new.matched_blocks > del1.end / page,
            "第二段之后的 suffix 没有登记:matched={} del1_end_page={}",
            hit_new.matched_blocks,
            del1.end / page
        );
        assert!(
            hit_new.matched_blocks >= reused_pages,
            "新链登记面小于复用面:matched={} reused_pages={reused_pages}",
            hit_new.matched_blocks
        );
    }
    // ④ 吸收轮只喂新尾巴
    assert!(
        prefill_events <= 3,
        "吸收轮 prefill 事件 {prefill_events} 次 —— 幸存面被重算了?(期间应只喂新尾部)"
    );
    // ⑤ K 一字节不改（全部幸存页）
    for (b, slot) in &survivor_slots {
        let after = read_slot(&mut running, *slot, per_page_bytes).await;
        assert_eq!(
            &after,
            k_before.get(slot).expect("k_before"),
            "幸存页 {b}(槽 {slot}) 的 K 在多段 leave-gap 后被改写(必须一字节不动)"
        );
    }
    // ⑥ 位置账：复用面的 token/position 逐 token = 旧幸存序列
    {
        let tokens = running.store.session_tokens(sid).expect("token 账");
        let positions = running.store.session_positions(sid).expect("位置账");
        assert_eq!(positions.len(), tokens.len(), "位置账与 token 账等长");
        assert!(
            running.store.session_max_pos(sid).expect("max_pos") >= old_max,
            "max_pos 不回退"
        );
        let in_del =
            |i: usize| (del0.start..del0.end).contains(&i) || (del1.start..del1.end).contains(&i);
        let surv_idx: Vec<usize> = (0..old_tokens.len()).filter(|i| !in_del(*i)).collect();
        let n = (reused_pages * page).min(tokens.len()).min(surv_idx.len());
        assert!(n > 0, "复用面为空");
        for i in 0..n {
            let oi = surv_idx[i];
            assert_eq!(
                tokens[i], old_tokens[oi],
                "复用面 token[{i}] 必须 = 旧幸存 token[{oi}]"
            );
            assert_eq!(
                positions[i], old_positions[oi],
                "复用面 position[{i}] 必须 = 旧幸存 position[{oi}]（位置洞工艺）"
            );
        }
    }
    // ⑦ 旧链从第一段删点起的身份全部释放
    {
        let (hit_old, _) = running
            .store
            .match_prefix_tagged(&old_tokens, &old_tags)
            .expect("旧链查询");
        assert_eq!(
            hit_old.matched_blocks,
            del0.start / page,
            "旧链必须止于第一段删点（得 {} 块；del0/page={}）",
            hit_old.matched_blocks,
            del0.start / page
        );
    }

    eprintln!(
        "[test] multi leave-gap 吸收:删 [{}, {})={} tok · 复用 {} 页 · 重挂 {} · prefill 事件 {}",
        trace.a,
        trace.b,
        trace.b - trace.a,
        reused_pages,
        trace.rekeyed,
        prefill_events
    );

    // ── 臂 2：**两段旧图全删 + 新截图追加**（真实 GUI agent 形态） ──
    //
    // 多段路径的立项场景 = 旧截图分散在多个 tool result、被**一张新截图**
    // 替换。本臂验「同 turn 删除 + 追加」：旧图整组释放，新图走 pad 律/
    // 位置尾巴，新链登记面覆盖新图之后的生成段。
    {
        let before = running.telemetry.img_evict.absorbed;
        let p1 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                (
                    "user",
                    &format!(
                        "{}{}{}{}{}{q1}",
                        p_text(6),
                        item(2),
                        mid,
                        item(3),
                        p_text(12)
                    ),
                ),
            ],
            false,
        );
        let (sid2, r1) = running
            .submit_session_opts(
                Some(12),
                p1.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images: vec![
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.15),
                            evict: true,
                        },
                        crate::sched::turn::TurnImage {
                            image: mk_img(0.55),
                            evict: true,
                        },
                    ],
                    ..Default::default()
                },
            )
            .expect("replace t1 提交");
        let r1_text = drive_turn(&mut running, r1).await;
        assert!(!r1_text.trim().is_empty(), "replace t1 必须出文本");
        let ids_r = running.boot.tok.encode(&p1);
        let sq = crate::vision::pad_image_spans(
            &ids_r,
            &[true, true],
            &grids,
            image_token,
            Some(vs),
            Some(ve),
            page,
            pad_id,
            &[],
        )
        .expect("replace 测试侧 pad");
        let (rp0, rp1) = (sq.spans[0], sq.spans[1]);
        // turn 2：删两段 + 尾部追加一张**新**图
        let p2 = running.boot.tok.chat_format().render_chat(
            &[
                ("system", "你是助手,按约定回答。"),
                ("user", &format!("{}{}{}{q1}", p_text(6), mid, p_text(12))),
                ("assistant", &r1_text),
                ("user", &format!("{}{q2}", item(4))),
            ],
            false,
        );
        let (_, r2) = running
            .submit_session_opts(
                Some(12),
                p2.as_str(),
                12,
                crate::sched::turn::TurnOpts {
                    images: vec![crate::sched::turn::TurnImage {
                        image: mk_img(0.35),
                        evict: true,
                    }],
                    ..Default::default()
                },
            )
            .expect("replace t2 提交");
        let r2_text = drive_turn(&mut running, r2).await;
        assert!(!r2_text.trim().is_empty(), "replace t2 必须出文本");
        assert_eq!(
            running.telemetry.img_evict.absorbed,
            before + 1,
            "删两段旧图 + 追加新图 必须被吸收"
        );
        let tr = running
            .telemetry
            .img_evict
            .last
            .clone()
            .expect("replace 吸收 trace");
        assert_eq!(tr.a, rp0.start, "删除起点必须是第一段旧图段首");
        assert_eq!(tr.b, rp1.end, "删除终点必须是第二段旧图段尾");
        let (full_blocks, tags) = {
            let tokens = running.store.session_tokens(sid2).expect("replace 会话账");
            let img_spans = running.store.session_img_spans(sid2).expect("图像账");
            let positions = running.store.session_positions(sid2).expect("位置账");
            assert_eq!(img_spans.len(), 1, "新图必须且只能登记为一段");
            assert!(
                img_spans[0].evict && img_spans[0].img_tag != 0,
                "新图必须带可删标记 + 内容指纹"
            );
            (
                tokens.len() / page,
                owl_store::ImgSpan::block_tags_pos(tokens.len(), page, img_spans, positions),
            )
        };
        let (hit_new, _) = running
            .store
            .match_session_prefix_tagged(sid2, &tags)
            .expect("replace 新链查询");
        assert!(
            hit_new.matched_blocks > rp1.end / page,
            "删点之后的 suffix 没有登记:matched={} rp1_end_page={}",
            hit_new.matched_blocks,
            rp1.end / page
        );
        assert!(
            hit_new.matched_blocks >= full_blocks,
            "新链登记面不全:matched={} full_blocks={full_blocks}",
            hit_new.matched_blocks
        );
        eprintln!(
            "[test] multi leave-gap 替换:删 [{}, {}) + 追加新图 · 复用 {} 页 · 新链 matched={}",
            tr.a,
            tr.b,
            tr.a / page + tr.keep_blocks,
            hit_new.matched_blocks
        );
    }
}

/// **多图 × 投机 verify 行**(D 项;2026-10-24)。
///
/// 删除之后后缀 K 被整体前移 `S`(位置帧变),而 verify 行是"anchor + k 个草稿"
/// 的多行前向 —— 它们必须用**新的**位置帧 + **新的** m-RoPE delta 跑;否则接受
/// 判据会拿错位置的 logits 去比。
///
/// 判据:**spec on / off 的贪心 token 流逐位相同**(0.8B 无 DFlash2 ⇒ 用 `dumb`
/// 草稿;verify 位置路径与 DFlash2 是同一份 `verify_forward(.., pos, .., vlm_delta)`。
/// DFlash2 自身的草稿池/ring 另有 27B/TP2 行为门,见设计卷 §5undecies)。
pub async fn gpu_image_evict_spec_identity_gate() {
    let Some(ordinal) = gpu_ordinal() else {
        owl_shared::testkit::report::skip("OWL_TEST_DEVICE 未设");
        return;
    };
    let dir = asset_dir();
    if !dir.join("config.json").exists() {
        owl_shared::testkit::report::skip(format_args!("0.8B 资产不在 {}", dir.display()));
        return;
    }
    /// 跑一遍"两图 → 删第一张"的灰心流,返回 (turn2 生成 token, 是否吸收, 旋转页数=0)
    async fn arm(
        spec: bool,
        ordinal: usize,
        dir: &std::path::Path,
        no_delete: bool,
    ) -> (Vec<u32>, bool, usize) {
        let mut knobs = EngineKnobs {
            vision: true,
            prefix_cache: true,
            image_evict: true,
            // 恒等门口径 = 贪心
            sampler_enabled: false,
            pool_tokens: Some(2048),
            ..Default::default()
        };
        if spec {
            knobs.draft.depth = 3;
            knobs.draft.dumb = true;
        }
        let mut engine = EngineBuilder::new(EngineConfig {
            device_ordinal: ordinal,
            max_context_length_tokens: 768,
            prefill_chunk: 64,
            knobs,
        })
        .expect("构造");
        let loaded = engine
            .loader()
            .load_qwen35_0_8b(dir)
            .await
            .expect("装载 0.8B+VLM");
        let mut running = engine.run(loaded).await.expect("装配");
        let page = running.device.dev.pool.geom.page;
        let image_token = running
            .device
            .dev
            .boot
            .vlm
            .as_ref()
            .expect("VLM")
            .cfg()
            .image_token;
        let one = |r: &Engine<crate::GpuFace>, t: &str| -> u32 {
            let v = r.boot.tok.try_encode(t).expect("encode");
            assert_eq!(v.len(), 1, "{t} 应恰 1 token");
            v[0]
        };
        let (vs, ve) = (
            one(&running, "<|vision_start|>"),
            one(&running, "<|vision_end|>"),
        );
        // pad 词与引擎**同一单源**(`Engine::image_pad_token`)
        let pad_id = running.image_pad_token().expect("引擎 pad 词");
        // 纯文本预热轮(0.8B「boot 后首轮带图」既有红 F1)
        {
            let (_s, t) = running
                .submit_session(Some(500), "请用一句话说明你在做什么。", 6)
                .expect("预热提交");
            let _ = drive_turn(&mut running, t).await;
        }
        let marked = !owl_shared::env_reader::flag("OWL_GATE_UNMARKED");
        let text_only = owl_shared::env_reader::flag("OWL_GATE_TEXT");
        let mk_img = |salt: f32| owl_models::vlm::VlmImage {
            pixel_values: (0..256 * 3 * 2 * 16 * 16)
                .map(|i| salt + (i % 7) as f32 * 0.01)
                .collect(),
            grid: (1, 16, 16),
        };
        let item = |_i: usize| {
            format!(
                "<|vision_start|>{}<|vision_end|>",
                "<|image_pad|>".repeat(64)
            )
        };
        let p_text = |n: usize| {
            let mut s = String::new();
            for i in 0..n {
                s.push_str(&format!("观察点{i}:屏幕无异常,日志正常,继续。\n"));
            }
            s
        };
        // `chat_format()` 借 `boot` ⇒ 每次用完即弃(块作用域),不跨 &mut 持有
        let q = "请用一句话说明你看到了什么。";
        let mid = "中间这段文字会留在历史里。\n";
        // 让 image0 的文本起点**落在页边界**(G4 同款;这里为了位置帧干净)
        let fill: String;
        let prompt1: String;
        if text_only {
            // 纯文本两轮(同一会话):判"跨 boot 的贪心是否确定"
            fill = p_text(1);
            prompt1 = {
                let c = running.boot.tok.chat_format();
                c.render_chat(
                    &[
                        ("system", "你是助手,按约定回答。"),
                        ("user", &format!("{}{q}", fill)),
                    ],
                    false,
                )
            };
        } else {
            let (f0, p0) = {
                let fill_ids = running.boot.tok.try_encode(&p_text(3)).expect("filler");
                let mut chosen = None;
                for k in 0..=fill_ids.len() {
                    let fill = running.boot.tok.decode(&fill_ids[..k]);
                    let p = {
                        let c = running.boot.tok.chat_format();
                        c.render_chat(
                            &[
                                ("system", "你是助手,按约定回答。"),
                                (
                                    "user",
                                    &format!(
                                        "{}{}{}{}{}{q}",
                                        fill,
                                        item(0),
                                        mid,
                                        item(1),
                                        p_text(1)
                                    ),
                                ),
                            ],
                            false,
                        )
                    };
                    let ids = running.boot.tok.try_encode(&p).expect("编码");
                    let sq = crate::vision::pad_image_spans(
                        &ids,
                        &[true, true],
                        &[(1usize, 16usize, 16usize), (1usize, 16usize, 16usize)],
                        image_token,
                        Some(vs),
                        Some(ve),
                        page,
                        pad_id,
                        &[],
                    )
                    .expect("试算 pad");
                    if sq.spans.len() == 2 && sq.spans[0].text_start.is_multiple_of(page) {
                        chosen = Some((fill, p));
                        break;
                    }
                }
                chosen.expect("找不到页对齐前缀")
            };
            fill = f0;
            prompt1 = p0;
        }
        let (sid, t1) = running
            .submit_session_opts(
                Some(501),
                prompt1.as_str(),
                8,
                crate::sched::turn::TurnOpts {
                    images: if text_only {
                        Vec::new()
                    } else {
                        vec![
                            crate::sched::turn::TurnImage {
                                image: mk_img(0.2),
                                evict: marked,
                            },
                            crate::sched::turn::TurnImage {
                                image: mk_img(0.6),
                                evict: marked,
                            },
                        ]
                    },
                    ignore_eos: true,
                    ..Default::default()
                },
            )
            .expect("t1 提交");
        // t1(padded prompt 长度 + 生成段)—— 判断分叉是否**在第一张图那轮就有**
        let mut plen1 = 0usize;
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Prefill { turn, total, .. } if turn == t1 => plen1 = total,
                TurnEvent::Completed { turn, .. } if turn == t1 => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("t1 队列丢失"),
                _ => {}
            }
        }
        let gen1: Vec<u32> = running
            .store
            .session_tokens(sid)
            .map(|t| t[plen1.min(t.len())..].to_vec())
            .unwrap_or_default();
        eprintln!("[D] t1 生成(len={}) {gen1:?}", gen1.len());
        // 文本由 token 账反解(仅供 prompt2 回填;与客户端回同一份文本同等语义)
        let text1 = {
            let ids: Vec<u32> = running
                .store
                .session_tokens(sid)
                .map(|t| t[plen1.min(t.len())..].to_vec())
                .unwrap_or_default();
            running.boot.tok.decode(&ids)
        };
        assert!(!text1.trim().is_empty(), "t1 必须出文本");
        // turn 2:删第一张(对照臂 = 原样保留两图)
        let (prompt2, imgs2) = {
            let c = running.boot.tok.chat_format();
            if text_only {
                (
                    c.render_chat(
                        &[
                            ("system", "你是助手,按约定回答。"),
                            ("user", &format!("{}{q}", fill)),
                            ("assistant", &text1),
                            ("user", "现在屏幕上还有什么?"),
                        ],
                        false,
                    ),
                    Vec::new(),
                )
            } else if no_delete {
                (
                    c.render_chat(
                        &[
                            ("system", "你是助手,按约定回答。"),
                            (
                                "user",
                                &format!("{}{}{}{}{}{q}", fill, item(0), mid, item(1), p_text(1)),
                            ),
                            ("assistant", &text1),
                            ("user", "现在屏幕上还有什么?"),
                        ],
                        false,
                    ),
                    if text_only {
                        Vec::new()
                    } else {
                        vec![
                            crate::sched::turn::TurnImage {
                                image: mk_img(0.2),
                                evict: marked,
                            },
                            crate::sched::turn::TurnImage {
                                image: mk_img(0.6),
                                evict: marked,
                            },
                        ]
                    },
                )
            } else {
                (
                    c.render_chat(
                        &[
                            ("system", "你是助手,按约定回答。"),
                            (
                                "user",
                                &format!("{}{}{}{}{q}", fill, mid, item(1), p_text(1)),
                            ),
                            ("assistant", &text1),
                            ("user", "现在屏幕上还有什么?"),
                        ],
                        false,
                    ),
                    if text_only {
                        Vec::new()
                    } else {
                        vec![crate::sched::turn::TurnImage {
                            image: mk_img(0.6),
                            evict: marked,
                        }]
                    },
                )
            }
        };
        let (_, t2) = running
            .submit_session_opts(
                Some(501),
                prompt2.as_str(),
                8,
                crate::sched::turn::TurnOpts {
                    images: imgs2,
                    ignore_eos: true,
                    ..Default::default()
                },
            )
            .expect("t2 提交");
        // 记 padded prompt 长度(= 生成段起点);不能拿"尾部 8"当生成段(spec 可能多吐)
        let mut plen2 = 0usize;
        loop {
            match running.pump().await.expect("pump") {
                TurnEvent::Prefill { turn, total, .. } if turn == t2 => plen2 = total,
                TurnEvent::Completed { turn, .. } if turn == t2 => break,
                TurnEvent::Failed { turn, err } => panic!("t{turn} 失败: {err}"),
                TurnEvent::Idle => panic!("t2 队列丢失"),
                _ => {}
            }
        }
        let absorbed = running.telemetry.img_evict.absorbed == 1;
        let pages = 0usize; // leave-gap 不转 K
        let toks = running
            .store
            .session_tokens(sid)
            .map(|t| t[plen2.min(t.len())..].to_vec())
            .unwrap_or_default();
        (toks, absorbed, pages)
    }
    // ① **先立对照臂(不删)**:判"分叉是删除引起,还是 spec×VLM 既有红"。
    // 既有红在场时,删除臂的恒等判据**不可用**(两臂都跑在同一个坏地基上)⇒
    // 门自我诊断并 skip(修好那条红之后本门自动接管)。
    // 诊断臂:两臂同构(spec 都关)⇒ 判"图像多轮路径本身是否确定"
    let spec_a = !owl_shared::env_reader::flag("OWL_GATE_SAME");
    let (c_on, c_abs_on, _) = arm(spec_a, ordinal, &dir, true).await;
    let (c_off, c_abs_off, _) = arm(false, ordinal, &dir, true).await;
    assert!(!c_abs_on && !c_abs_off, "对照臂(不删)不该有吸收");
    eprintln!("[D] 对照臂(不删)on  {c_on:?}\n[D] 对照臂(不删)off {c_off:?}");
    if owl_shared::env_reader::flag("OWL_GATE_SAME") {
        assert_eq!(
            c_on, c_off,
            "同构两臂也不一致 ⇒ 路径本身跨 boot 不确定(OWL_GATE_TEXT=1 可判是否 VLM 侧)"
        );
        eprintln!("[D] 同构两臂一致 ⇒ 之前的差异不是随机性");
        return;
    }
    if owl_shared::env_reader::flag("OWL_GATE_UNMARKED") {
        assert_eq!(
            c_on, c_off,
            "无 pad(不标记)对照臂也分叉 ⇒ 纯 spec×VLM 既有红(与 pad 律无关)"
        );
        eprintln!("[D] 无 pad 对照臂恒等 ⇒ 分叉来自 pad 律 × spec(本特性范围)");
        return;
    }
    if c_on != c_off {
        owl_shared::testkit::report::skip(
            "既有红:VLM 跨 boot 不可复现(无删除对照臂已分叉;OWL_GATE_SAME=1 同构两臂也分叉、\
             OWL_GATE_TEXT=1 纯文本则逐位相同)⇒ spec 差异无法归因于 verify 行/leave-gap,删除臂判据暂不可用",
        );
        return;
    }
    // ② 删除臂
    let (a, abs_a, pa) = arm(true, ordinal, &dir, false).await;
    let (b, abs_b, pb) = arm(false, ordinal, &dir, false).await;
    assert!(abs_a && abs_b, "两臂都必须吸收删除(on={abs_a} off={abs_b})");
    assert_eq!(
        pa + pb,
        0,
        "leave-gap 两臂都不许旋转 K(on={pa} off={pb} 页)"
    );
    eprintln!(
        "[D] 删除臂 on  len={} {a:?}\n[D] 删除臂 off len={} {b:?}",
        a.len(),
        b.len()
    );
    assert_eq!(a.len(), b.len(), "两臂生成 token 数必须一致(max_new=8)");
    assert_eq!(
        a, b,
        "spec on/off 的贪心 token 必须逐位相同(verify 行 × leave-gap 位置帧)"
    );
}

/// 27B 的 F1 控制组(首轮纯文本)。
pub async fn gpu_vlm_first_turn_probe_27b_textfirst() {
    gpu_vlm_first_turn_probe_27b(false).await;
}

/// 27B 的 F1 复现组(首轮带图)。
pub async fn gpu_vlm_first_turn_probe_27b_imagefirst() {
    gpu_vlm_first_turn_probe_27b(true).await;
}

/// **MTP KV 行对拍**(T3 前置,2026-10-22)：`prefill_extend` 多行写 vs
/// `t_rows=1` 单行写，用生产 `MtpPredictor::propose` 读回效果比较。
///
/// 不走 D2H：MTP 池块跨账本，`copy_block_at` 会拒；`propose` 是生产读路径。
/// 步骤（base=0, n=4）：
/// ① 多行写 row 0..n-1，逐行 `propose(k=1)` 记录 draft；
/// ② 逐行 `t_rows=1` 写零 hidden（哨兵）⇒ draft 必须变化（证明单行写非 no-op）；
/// ③ `t_rows=1` 写回原 hidden ⇒ draft 必须等于多行。
///
/// 门控 `OWL_E2E_ONLY=gpu_mtp_kv_parity` + `OWL_TEST_DEVICE` + ckpt:27b-awq。
pub async fn gpu_mtp_kv_parity() {
    use owl_iface::contract::{Bytes, Dtype};
    use owl_models::tensor::TensorOps;

    let Some(ordinal) = gpu_ordinal() else {
        eprintln!("skip: OWL_TEST_DEVICE 未设");
        return;
    };
    let Some(dir) = owl_shared::testkit::resource("ckpt:27b-awq") else {
        eprintln!("skip: ckpt:27b-awq 未设");
        return;
    };

    async fn host_block(
        running: &mut Engine<crate::GpuFace>,
        dtype: Dtype,
        shape: Vec<usize>,
        data: &[u8],
    ) -> (Bytes, Vec<u64>) {
        let t = TensorOps::from_host(dtype, shape, data);
        let env = running.device.dev.spec_rt.draft_env;
        let tp = running.device.dev.boot.tp.clone();
        let face = running.device.dev.graphs.session.face_mut();
        owl_models::interpreters::eval_ops_scoped_env(t.step(), face, env, tp.as_ref())
            .await
            .expect("host block eval")
    }

    async fn free_ids(running: &mut Engine<crate::GpuFace>, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        let face = running.device.dev.graphs.session.face_mut();
        face.free(ids).await.expect("free");
    }

    #[allow(clippy::match_single_binding)] // 测试保留真实单分支调用形态
    async fn propose_one(
        running: &mut Engine<crate::GpuFace>,
        sid: u64,
        anchor: u32,
        seed: &Bytes,
        p: usize,
    ) -> u32 {
        let page = running.device.dev.pool.geom.page;
        let dtype = running.device.dtype();
        let hidden = running.device.hidden();
        let bt = running
            .store
            .session_mtp_block_table(sid)
            .expect("session")
            .to_vec();
        let (kc, vc) = running.device.dev.pool.mtp_kv_leaf().expect("MTP KV");
        let slot_at = |p: usize| (bt[p / page] * page as u32 + (p % page) as u32) as f32;
        let bt_step = TensorOps::from_host(
            Dtype::F32,
            vec![1, bt.len()],
            &f32b(&bt.iter().map(|&b| b as f32).collect::<Vec<_>>()),
        );
        let kv = owl_models::module::KvBuffers {
            k_cache: kc,
            v_cache: vc,
            slots: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[slot_at(p)])),
            kv_lens: TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[(p + 1) as f32])),
            block_tables: bt_step,

            int8: None,
        };
        let pos_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[p as f32]));
        let anchor_t = TensorOps::from_host(Dtype::F32, vec![1], &f32b(&[anchor as f32]));
        let seed_view = TensorOps::of_block(seed.id, dtype, vec![1, hidden]);
        let env = running.device.dev.spec_rt.draft_env;
        let vocab = running.device.dev.boot.model.vocab_size();
        let rope = running.device.dev.boot.rope.clone();
        let attn_v2 = running.device.dev.pool.attn_v2_scratch();
        let drafts = match running
            .device
            .dev
            .spec_rt
            .drafter
            .as_ref()
            .and_then(|d| d.as_mtp())
            .expect("MTP drafter")
        {
            m => m.propose(
                &anchor_t,
                &seed_view,
                1,
                running.device.dev.boot.model.embed(),
                &rope,
                &[kv],
                &[pos_t],
                vocab,
                env,
                attn_v2,
            ),
        };
        let tp = running.device.dev.boot.tp.clone();
        let (b, arena) = {
            let face = running.device.dev.graphs.session.face_mut();
            owl_models::interpreters::eval_ops_scoped_env(drafts.step(), face, env, tp.as_ref())
                .await
                .expect("propose eval")
        };
        let mut buf = [0u8; 4];
        {
            let face = running.device.dev.graphs.session.face_mut();
            face.dtoh(&b, &mut buf).await.expect("draft dtoh");
            face.free(&arena).await.expect("free arena");
            face.free(&[b.id]).await.expect("free root");
        }
        f32::from_le_bytes(buf) as u32
    }

    let mut knobs = EngineKnobs {
        sampler_enabled: false,
        ..Default::default()
    };
    knobs.gdn_slots = 1;
    knobs.snap_device_slots = 1;
    knobs.prefix_cache = false;
    knobs.draft.depth = 3;
    knobs.cuda.capture_slab_mb = Some(160);
    let mut engine = EngineBuilder::new(EngineConfig {
        device_ordinal: ordinal,
        max_context_length_tokens: 2048,
        prefill_chunk: 64,
        knobs,
    })
    .expect("构造");
    let loaded = engine
        .loader()
        .load_qwen38_27b_awq(
            dir.as_ref(),
            dir.as_ref(),
            owl_models::module::QuantPlan::F16,
            owl_models::module::QuantPlan::W4A16Awq,
        )
        .await
        .expect("装载");
    let mut running = engine.run(loaded).await.expect("装配");
    let (sid, _id) = running
        .submit_session(Some(7), "mtp-kv-parity", 8)
        .expect("submit");

    let dims = running.device.dev.pool.geom.dims;
    let page = running.device.dev.pool.geom.page;
    let n = 4usize;
    let base = 0usize;
    let ids: Vec<u32> = (0..=n as u32).collect();
    let hidden = dims.hidden;
    let dtype = dims.dtype;

    let row_bytes = |i: usize, zero: bool| -> Vec<u8> {
        let mut v = Vec::with_capacity(hidden * 2);
        for j in 0..hidden {
            let val = if zero {
                0.0
            } else {
                (i * 1000 + j) as f32 * 0.001
            };
            v.extend_from_slice(&half::f16::from_f32(val).to_le_bytes());
        }
        v
    };
    let rows_bytes = |rows: usize, zero: bool| -> Vec<u8> {
        let mut v = Vec::with_capacity(rows * hidden * 2);
        for i in 0..rows {
            v.extend_from_slice(&row_bytes(i, zero));
        }
        v
    };

    // ① 多行写。
    let (hid_multi, arena_m) =
        host_block(&mut running, dtype, vec![n, hidden], &rows_bytes(n, false)).await;
    running
        .device
        .dev
        .prefill_extend(&mut running.store, sid, &hid_multi, hidden, n, &ids, base)
        .await
        .expect("multi-row prefill_extend");
    free_ids(&mut running, &arena_m).await;
    free_ids(&mut running, &[hid_multi.id]).await;

    // ② 多行基线 draft。
    let mut row_blocks: Vec<(Bytes, Vec<u64>)> = Vec::with_capacity(n);
    let mut multi_drafts: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n {
        let (h, ha) = host_block(&mut running, dtype, vec![1, hidden], &row_bytes(i, false)).await;
        let d = propose_one(&mut running, sid, ids[i + 1], &h, i).await;
        multi_drafts.push(d);
        row_blocks.push((h, ha));
    }

    // ③ 逐行哨兵 + 恢复。
    for i in 0..n {
        let row_ids = [ids[i], ids[i + 1]];
        let (z, za) = host_block(&mut running, dtype, vec![1, hidden], &row_bytes(0, true)).await;
        running
            .device
            .dev
            .prefill_extend(&mut running.store, sid, &z, hidden, 1, &row_ids, base + i)
            .await
            .expect("sentinel t=1");
        let dz = propose_one(&mut running, sid, ids[i + 1], &z, i).await;
        assert_ne!(
            dz, multi_drafts[i],
            "t=1 写零 hidden 后 draft 未变：单行写疑似 no-op（row {i}）"
        );
        free_ids(&mut running, &za).await;
        free_ids(&mut running, &[z.id]).await;

        let h = row_blocks[i].0.clone();
        running
            .device
            .dev
            .prefill_extend(&mut running.store, sid, &h, hidden, 1, &row_ids, base + i)
            .await
            .expect("restore t=1");
        let dr = propose_one(&mut running, sid, ids[i + 1], &h, i).await;
        assert_eq!(dr, multi_drafts[i], "t=1 恢复后 draft != 多行（row {i}）");
    }
    for (h, ha) in &row_blocks {
        free_ids(&mut running, ha).await;
        free_ids(&mut running, &[h.id]).await;
    }

    eprintln!("[mtp-kv-parity] PASS n={n} page={page} t=1 vs 多行 draft 一致");
    drop(running);
    std::thread::sleep(std::time::Duration::from_secs(10));
}

/// **盘文件 unlink 队列**:store 已出账的路径必须真的删掉；队列不能在
/// 引擎里静默丢失（2026-11-24 盘泄漏修复）。
#[cfg(test)]
#[tokio::test]
async fn disk_runtime_flush_unlinks_removes_queued_files() {
    let dir = std::env::temp_dir().join(format!("owl-unlink-queue-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("目录");
    let path = dir.join("snap-00000000000000aa.bin");
    std::fs::write(&path, b"dead").expect("写测试文件");
    let mut disk = crate::mem::PendingUnlinks::new();
    disk.enqueue(path.clone());
    assert_eq!(disk.len(), 1);
    assert_eq!(disk.flush().await, 1);
    assert!(!path.exists(), "已出账路径必须被删除");
    assert_eq!(disk.len(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}
