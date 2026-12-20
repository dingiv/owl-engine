# owl 启动初始化链路 / 新请求执行链路 — calltree 审查

> 目的：先对齐端到端调用树与职责边界，再讨论实现。本轮只做分析，不改生产代码。
> 基线：`packages/owl` HEAD `cb6ba520`（工作区 clean；8135 未重启、未 push）。
> 读法：按 `calltree` skill，一行一个调用节点；`...` 表示刻意未展开。

## 1. 模型 / 引擎启动初始化链路（server → 就绪）

```calltree
apps/server/src/main.rs/async_main()
    config/CliArgs::parse → ServerConfig::load_resolved → from_resolved  // 先定配置/选卡意图，未动 GPU
    logger/metrics init; signal watch; chat 模板快照装载
    owl_engine/service/mod.rs/EngineService::boot(BootSpec)
        spawn "engine-service" OS 线程: current_thread runtime → service_main()
            service/boot.rs/resolve(&spec) → devices::resolve_devices()
            for uuid in devices.uuids():
                gpu_lock::LockGuard::acquire(uuid)                          // 每 rank 一把卡锁
            service/boot.rs/assemble(&spec, &devices)
                load_arm_of + LoadIntent::of + TpOpts                       // 臂/意图换算在引擎内
                match world:
                    单卡:
                        EngineBuilder::new(cfg) → load_shard(rank0, world1)
                        EngineBuilder::run(loaded)                          // 见下
                    TP2:
                        EngineBuilder::new(rank0) + new_with_ledger(rank1)
                        parallel load_shard(rank0) / load_shard(rank1)
                        TpEngine::assemble_with(...) → tp.run()
                    Pipeline:
                        assemble_pipeline(...)                              // layer split 两段装配
            ready_tx.send(Ok(Booted))                                      // 此时引擎已 warmup+捕获完成
            service/pump.rs/run(&mut running, rx, stop, facts)              // 主循环见请求链路
                停服: flush_kv_on_shutdown → shutdown_tp → release locks
    if boot ok:
        TcpListener::bind → accept loop → spawn router::serve(conn)         // HTTP 暴露在引擎 ready 之后
    if stop:
        drop(listener) → service.shutdown() → ExitCode

/* 模型装载（load_shard 内部；单卡/TP 两 rank 共用） */
crates/engine/src/service/boot.rs/load_shard()
    EngineBuilder::loader()
        ModelLoader::new(...): slice/world/vocab_split/ple_table/head/dense/mtp/vision/rope
    match format/arm:
        Gguf + arch=="qwen4exp":
            loader.load_qwen4_gguf()
        Qwen4 FP8/AWQ:
            quant_residency_gate()                                     // residency<1 数值护栏等
            paged ?
                loader.load_qwen4_paged_with_cpu_adaptive()            // Qwen4 专家 paged runtime
            : loader.load_qwen4_with_ple()
        else:
            loader.load_arm(dir, arm, intent)
                match arm: load_awq / load_safetensors_intent / gguf_source / load_qwen4
                ModelLoader::load_source() / 家族 loader: split+full
                    模型容器/计划 → 权重上设备 → tokenizer → rope → vision → LoadedModel
    return LoadedModel { model, tokenizer, rope, vlm, ple, moe, spec, ... }

/* 引擎运行态装配（EngineBuilder::run） */
crates/engine/src/engine.rs/EngineBuilder::run(loaded)
    LoadedModel::into_parts() → (RankModel, tokenizer)
    boot_rank(...)                                                      // 设备半：在 Store 打开之前
        boot_knobs_check + boot_kvmem_check
        boot_env_and_spec()
            ModelDims / EnvProvider(硬件档/SM/几何/量化) + SpecRuntime(草稿域)
            kernel_cfg::apply + admit::check_env / kv_manifest_gate
        settle free → TP pool_share exchange → boot_pool_plan()
        StatePool::alloc_nb()/alloc()                                   // 主 KV/GDN + Qwen4 QSA/MTP 状态
        PleRuntime::load() if PLE
        GraphFleet::assemble()
            plan_session() + plan_verify(depth) + plan_fold/propose 族
            + DFlash2/MTP 图 + batch 图；捕获失败按档降级/硬拒
        post-capture free floor 门 + boot_post_check()
    into_running(...)                                                   // host 账本半：Store 在这里打开
        build_memory_plan(measured facts) → trim / vram closure audit
        Store::new(BankPlan{pages,block_bytes,layouts,mtp,...}, budget, AdmissionPolicy, layouts, ledger)
            MoE ledger init / eviction policy / snapshot layout attach
            attach disk → scan → plan_boot_disk_trim(store 决策) → engine 删计划文件
            adopt_disk_boot → adopt_disk_chains → restore_disk_sessions → reconcile_snapshot_layers
        attach_memory_plan + boot gates + msg_snap 分隔符解析
        Engine { boot, ingress, memory, device, telemetry }
    prewarm_pinned_staging()                                            // 首次大下沉的 pinned 分配搬出 TTFT
    Ok(Engine)
```

**启动链路的关键事实**：权重/池/图在 `boot_rank` 里先按实测显存分配并捕获；`Store::new` 在 `into_running` 才带着已定几何打开，之后接盘/裁剪/恢复盘上会话。**但容量/预算规划只归 store**：boot 池容量/页数必须由 store 的**纯 boot 规划入口**根据 engine 上报的机器/模型事实算好，engine 只按返回计划做物理分配并回报实际几何；`auto_pool_tokens`/`pool_cap`/`pool_fixed_terms` 等裸算式不得作为公开 API 交给 engine 自己拼。`plan_boot_disk_trim` 已由 store 出票、engine 只删。详见 `store-收口与统一交互链路-设计.md` §0。

## 2. 新请求执行链路（HTTP 请求 → 事件流 → turn 收尾）

```calltree
apps/server/src/view/router.rs/serve()
    http::read_request → permit_scope(path)
    router::handle(POST /v1/chat/completions) → service/chat.rs/chat()
        parse/validate ChatRequest; render ChatTpl; image/video preprocess + expand pads
        acquire_turn_slot(gate, queue_wait)                              // 服务面并发位（提交前）
        EngineClient::chat(session, prompt, max_new, TurnOpts, sink_tx)  // mpsc Request::Chat
        await sink_rx: Accepted / Rejected                               // 首帧契约
        loop select sink_rx / peer_fin / keepalive:
            StreamEvent::Turn(prefill/token/completed/failed) → SSE/JSON
            客户端断流/写失败 → close sink → EngineClient::cancel
    （旁路：/debug/load 直接 EngineClient::chat；/tokenize → Request::Tokenize）

crates/engine/src/service/pump.rs/run()
    select(stop.watch, rx.recv) → handle_req()
    Request::Chat → accept()
        Engine::submit_session_checked()                                // 见下
        成功: sinks[turn]=sink → deliver(StreamEvent::Accepted)
        失败: deliver(StreamEvent::Rejected)
    loop:
        drain rx.try_recv; 检查 closed sink → cancel_turn; orphan sink; ttft_gate
        running.pump().await                                            // 一次只推进一个动作
        Ok(TurnEvent::Idle) → 有 admission_pending 则 sleep 5ms 继续，否则回外层等请求
        Ok(ev) → dispatch(sinks, ev); terminal → remove sink + perf dump
        Err(PoolExhausted) → relieve_pressure() 后继续；其余非致命丢本 turn；fatal 收摊

crates/engine/src/running/admission.rs/Engine::submit_session_checked()
    tokenize: 协议 try_encode_chat 或 try_encode_prefix_cached / chat_wrap
    session 解析: 显式 session 键 或 match_idle_session(内容身份)
    image_pad_law / video_pad_law / prompt_positions
    memory.bank.plan_request_prefix(facts)                              // store 纯查询：cached/resident_cached
    budget_clamp(max_new) + reserve_new = max_new
    plan_turn_snap_layout(store) → commit_turn_snap_layout(store)      // 注意：提交阶段已有改账
    for key in layout.drop_keys: release_snap_for_session(...)          // 注意：提交阶段已释放旧快照
    ingress.enqueue(Turn { prompt_ids, positions, deletion, msg_snaps, ... })
    return (session_id, turn_id)

crates/engine/src/running/pump.rs/Engine::pump()
    flush_disk; drain_pending_dflash; pop pending event
    need = step_need(); if !Idle → store_hook(Acquire::Capacity)       // 需求驱动保洁
        StoreRuntime::store_acquire → pool_housekeeping_scoped()
            store plan_need / plan_snap_reclaim_step / plan_cold_reclaim_step...
            engine 执行搬运/提交 → 重 plan
    out = schedule()
        crates/engine/src/sched/scheduler.rs/Engine::schedule()
            candidate = ingress.startable_queue_idx()
            if active_len < max_batch:
                refresh_queued_cached_hit(store plan_queued_prefix)     // 排队期重算 cached/resident
                admission verdict(decide_slots)
                Admit → plan_admission_start():
                    plan_admission_decision(store) → plan_admission_recovery_stage()
                    loop stage: EvictThen/ColdReclaim/ForceRebuild/RejectHardware
                    commit_admission(store) → PlannedAdmission::Committed
                Queue/Reject/Hold → 留队/出队/事件
            if start_ok: start_one_planned(turn, applied)
                start_one_committed():
                    start_target(chunk 或整 prompt) + consolidate/rope 检查
                    plan_prefix_reuse / plan_image_leave_gap+apply / plan_fresh
                    ensure_start_chain():
                        计算 start_slots_needed → 不足时 pool_housekeeping_scoped
                        ensure_for_len + reserve_mtp_chain(store)
                    borrow GDN row / commit session prefix / 建立 active
                    → BeginPlan { session_id, gdn_slot, restore_key, reset_gdn, pending_loads, ... }
            相位决策 PhaseSched::next + batch_ok + spec ready
                → SchedulerOutput::Step { begin, action: Prefill|Decode|BatchDecode|SpecRound|BatchSpec }
                → SchedulerOutput::Idle（队列空且无 active）
    match out:
        Idle → idle_tick/trim/checkpoint/host_pressure/maintain（仍只经 store 计划）
        Step { begin, action }:
            if begin: execute_begin(BeginPlan)
                flush_disk/trim; snap disk ops; store_hook(Recall)       // GDN 快照 + 宿主 KV 回灌
                release old chains; seed lazy view; draft ring begin
                begin_dev(): reset GDN / restore snap / write persistent block table
            action:
                Prefill → execute_prefill(chunk_ids, base, is_last)
                    VLM prepare (首块) → ensure_for_len (虚拟化档) → ChunkHost build
                    model forward/graph enqueue（两 rank 并发）
                    !is_last: sync → return Prefill event
                    is_last: sample_and_emit(last_row)
                Decode → execute_decode(token, pos, kv_slot, gdn_slot, grew)
                    build step inputs → ensure/write bt → decode_dev()
                    fed++ → page-boundary tail snap → sample (device/host/cand)
                    sample_and_emit(nt)
                SpecRound → execute_spec_round(...)                       // prepare→verify→accept→fold/propose→events
                Batch* → execute_batch_* / execute_batch_spec_round(...)
            sample_and_emit() in exec/phases/emit.rs:
                EOS/budget/stop → complete(reason)
                else out.push(nt)/positions/next_rope_pos → TurnEvent::Token
            complete() in running/turn_runtime.rs:
                tail snap promote/capture → take active → commit_turn_ledger
                release turn snaps → store_hook(Release(TurnEnd))       // publish chain/release table/N4/disk 登记
                close_admission → Completed event（或入 pending events）
    dispatch(sinks, TurnEvent) → chat 的 sink_rx → SSE/JSON；terminal 后移除 sink
```

## 3. 审查结论：当前规划思路为什么一直改不对

### 3.1 把“局部函数/单个 plan API”当成了端到端边界

两条树显示：一次请求的事实和副作用穿过 **submit → queue refresh → admission recovery loop → start_one/ensure_start_chain → execute_begin → exec → sample/completed → store Release → pump dispatch**。同一个概念（`cached` / `resident_cached`、`restore_key`、`pending_loads`、`snap_rekeys`、`drop_keys`、`grant`、`restore_slot`）会在多个节点被读取、刷新或落账。

因此只改某个节点的局部判断，就会在其他节点留下第二套口径或半态。过去的典型症状——删图轮 `resident_cached` 修复要同时穿过 `plan_request_prefix`/`refresh_queued_cached_hit`/admission；leave-gap 的 snap rekey 要同时改 plan/apply/begin/commit；收尾对账必须在 `Release` 发布链之后——本质都是**没有先画出端到端链路和状态归属**，只修了眼前一处。

### 3.2 “plan 纯化”在 store 内做了，但 engine 侧仍残留混合阶段

当前树里仍有名字叫 `plan_*` 但实际执行提交/改账/策略的节点：

- `sched/scheduler.rs::plan_prefix_reuse` 末尾调用 `commit_session_prefix`；`plan_fresh` 调用 `reset_session_for_rebuild`；
- `sched/scheduler.rs::plan_admission_start` 内部跑 recovery 循环并调用 `commit_admission`；
- `running/store_runtime.rs::store_state_slot` 仍由 engine 组 `protect/hard` 集合、循环 `snap_victim_order`、决定 supersede/offload/force drop 的重试路径；`pool_housekeeping_scoped` 仍由 engine 组织冷会话回收循环和多轮重 plan；
- `start_one_committed` / `ensure_start_chain` 仍有本地容量算式（`start_slots_needed`、`max_hit/reserve/lazy_seed` 选择、强制腾位重试）并把结果再交给 store。

这些不一定都是立即要删的错，但说明**“plan_* 名字 = 纯决策，commit_* = 改账”还没有成为 engine 层的硬契约**。如果继续按函数名做局部修补，store/engine 边界会反复漏。正确切法是按“谁拥有什么决策”切：

- **store 拥有**：容量/准入判据、复用面与预留量、victim/回收顺序、快照保护与淘汰优先级、prefix/snap layout 决策、需要搬/丢/保留什么；
- **engine 拥有**：何时进入下一个阶段、执行 I/O / 图发射、把实际结果回报、turn 生命周期与事件序；
- engine 的“准备/启动”函数应显式命名并拆成 `prepare/decide`（纯查询或纯构造）→ `apply/commit`（执行并落账）；若函数名是 `plan_*` 就不得改 store 账或做 device I/O。
- **2026-12-22 用户裁决硬边界**：所有容量/预算/分配/规划决策全部下沉到 store；engine 只报事实、提生命周期钩子、执行物理 I/O、回报实际结果；**engine 不得计算容量/预算/上限/victim/重试策略，不得主动修改 store 状态**。store 必须回答"够不够、不够时移什么/去哪/多少/谁走"，而不是把裸算式（如 `auto_pool_tokens`/`pool_cap`/`pool_fixed_terms`）甩给 engine 自己拼。详见 `store-收口与统一交互链路-设计.md` §0。

### 3.3 启动链路的规划顺序必须固定：事实 → store 规划 → 物理分配/捕获 → 开账/对账

启动链中 `boot_rank` 先做池分配与图捕获，`Store::new` 后开账；store 之后再做盘裁剪/接盘/恢复。**Store 打开前不等于 engine 可以自己算容量**：容量/预算决策仍由 store 的纯 boot 规划入口完成，engine 只送事实、按返回计划做物理分配并回报实际几何。

修正后的启动规划约束（2026-12-22 硬边界）：

1. 先列清“Store 打开前必须知道的事实”（模型几何、量化、设备档、配置、图 slab 预留等）；这些只作为 store boot 规划入口的输入；
2. **所有池容量/预算/上限/页数/能否服务由 store 的纯 boot 规划入口计算**；engine 不得持有/拼装 `pool_cap`、`auto_pool_tokens`、`pool_fixed_terms`、预算输入包或自己决定阈值；
3. engine 只按 store 计划做物理分配、图捕获，并把实际几何/结果回报给 `Store::new` 开账/校验；
4. Store 打开后的一切“谁走谁留/多少/搬哪层/删谁”必须走 store 生命周期钩子；engine 只执行 store 给出的动作并回报实际结果，不直接修改 store 账；
5. 启动期新增盘/快照/裁剪行为必须画到 startup calltree 的具体节点，说明是 store 规划输入/计划还是 engine I/O；禁止把容量/策略塞在 engine 的扫描/装配循环里。

### 3.4 请求链路的修正规划：按阶段收敛副作用，而不是增加旁路

建议把后续任何请求面改动的规划模板固定为：

1. **Submit**：解析/分词/校验/会话与 turn 身份；不在这里做容量/布局的不可逆落账（当前 `commit_turn_snap_layout` + `drop_keys` 释放就发生在准入前，应列为下一项边界审查/收敛点：要么证明它必须是提交级事实，要么移到准入通过后的 start 阶段）。
2. **Queue**：只通过 store 纯查询刷新预算事实（`plan_queued_prefix` 一类），不重复写账。
3. **Admission**：store 给出唯一决策 + recovery stage 序列；engine 执行各 stage 的实际动作并回报，每轮用实际结果重新问 store；不在 scheduler 另写容量/优先级算式。
4. **Start/Begin**：store 给出的 prefix/snap/restore/loads/预留计划被封装成一个明确的启动计划；engine 执行 `ensure/allocate/restore` 后以 `BeginPlan` 进入设备执行；失败走单一围栏回滚。
5. **Exec**：只做图/模型执行、采样、事件产出；所有搬运只经 store plan→I/O→commit。
6. **Complete/Release**：先完成本 turn 的账与链收尾，再由统一 `Release` 发布链、释放表/行、做 N4，最后关闭准入；对账放在发布之后（这是此前 TTFT 事故的硬教训）。

### 3.5 下一步（先对齐再改代码）

1. 把本文件两条 calltree 作为基线；以后每个架构改动先在对应树节点上标 Owner（store/engine/models）和阶段（fact/plan/apply/commit/event）。
2. 做一张“决策所有权表”：逐一列出请求链路与启动链路中的容量、预留、复用面、保护面、victim、layout、rekey、drop、恢复点、账本闭合等决策；engine 仍本地计算的格子优先收敛回 store。
3. 先做无行为变化的命名/阶段拆分：engine 侧 `plan_prefix_reuse`/`plan_admission_start`/`plan_fresh` 等改成明确的准备/提交两段；store 的 `plan_*` 保持纯查询。用“存储 plan 不得调用 I/O/commit”的代码门或调用序测试守住。
4. 再按阶段修具体缺陷（优先审查 submit 阶段 snap layout/drop_keys 的提前副作用，以及 `store_state_slot`/`pool_housekeeping_scoped` 的 engine 侧策略残余），每步同时核 calltree 上所有消费者，不再只改单点。
5. 启动面新增能力前先回答：它在 `boot_rank` 之前、`Store::new` 之前还是之后？后者只能通过 store plan/commit；前者只能进不可变账本输入/启动后对账。

---

## 附：store 收口目标

基于本调用树识别出的 store 介入点与统一交互链路设计，见
`docs/arch/store-收口与统一交互链路-设计.md`。核心结论：engine 不再直接编排
store 的 plan/begin/commit 原语，所有运行态交互经统一 gateway；store 只暴露
生命周期动词与运行态 hooks。
