# owl-store 收口与 engine ↔ store 统一交互链路（设计与迁移账）

> 配套阅读：`docs/arch/引擎启动与新请求执行链路-calltree.md`（两条端到端链路）。
> 结论先行：**接口太多只是表象；根因是 engine 把 store 当成一组 plan/begin/commit 原语在用，
> 自己编排状态机与策略循环。** 收口方向 = store 提供少量**生命周期动词**（内部封装决策与
> 资源预留），engine 只上报事实/提钩子、执行设备/文件 I/O，并把实际结果回报给同一生命周期入口；
> 由 store 自行落账。所有运行态交互经同一 gateway，engine 不直接调用 commit/plan 原语。

## 0. 容量/预算/规划所有权（硬边界，2026-12-22 用户裁决）

> 这是本仓架构的一票否决条款。任何新接口、新功能、重构、修 bug 都必须先满足本节；
> 与本节冲突的既有代码必须回收/返工，不得再以"只收敛类型导出"或"只改函数名"代替。

1. **容量、预算、分配、规划全部归 store。**
   - 包括但不限于：池容量/上限与自动容量、逐 token/固定项容量账、启动显存预算、
     准入地板/上下文/预留/分配面、复用面与 cap、lazy/部分驻留策略、快照布局与槽位预算、
     victim/保护面/淘汰顺序、放不下时移/丢什么、从哪层移到哪层、移多少、MTP/GDN/草稿池容量、
     磁盘配额/淘汰/检查点/维护策略。
   - 这些都属于"当前机器状态 + 全局资源账"的决策。唯一负责任的模块是 `owl-store`。
   - **任何容量算式不得在 engine 侧计算或拼装**；engine 不得决定阈值、上限、优先级、victim、
     重试次数或成本/收益比较。store 也不得把这些算式作为公开 API 交回给 engine 自行执行。

2. **engine 只报事实、提生命周期钩子、执行物理动作、回报实际结果。**
   - 允许的输入是事实：模型/请求/配置/设备实测数字、token/位置/图像/页表等；
   - engine 只提出语义钩子（例如：新请求准入、turn 启动/推进、状态槽位需求、会话释放、空转维护、
     压力维护、召回/下沉/溢写/回灌），不得自己编排 plan→begin→commit 状态机；
   - store 在钩子内回答：**够不够**；不够时**下一步做什么**（移动哪些内容、从哪层到哪层、
     多少、保留/丢弃谁）；以及本次需要 engine 执行的动作；
   - engine 只做无法由 store 做的物理动作（GPU DMA/swap、设备槽置清、文件读写、图发射），
     然后把**实际结果**交回同一生命周期入口；由 store 更新自己的账。

3. **engine 不得主动修改 store 模块的状态。**
   - 禁止 engine 直接调用 `commit_*` / `attach_*` / `set_*` / `drop_*` / `plan_*` 去拼装、提交或
     改写 store 账本和策略状态；
   - 禁止 engine 先拆读 store 账本/预算，再在 engine 本地循环重试提交；
   - 唯一允许的交互面是 `StoreRuntime/StoreHook` 这类统一 gateway 的生命周期钩子与只读报告；
     store 在 gateway 内部自行完成决策、事务边界外的预留/回滚与实际结果落账；
   - 运行期生产代码中，非 gateway 模块零 store 决策/修改调用。

4. **Boot 也不能把容量规划留在 engine。**
   - 现有启动顺序是"engine 先分池/捕获，再 `Store::new` 开账"；这不能成为 engine 自行算容量的理由。
   - 正确形状：engine 收集不可变事实（设备实测 free/total/live、模型几何、量化、规格、配置、图 slab
     预留等），交给 store 的**纯 boot 容量规划入口**；store 返回确定的池容量/页数/预算计划与
     是否可服务/拒绝理由；engine 只按计划做物理分配，随后把实际几何回报给 store 开账/校验。
   - 禁止把 `auto_pool_tokens` / `pool_cap` / `pool_fixed_terms` 这类裸容量算式作为公开面让 engine
     自己组装；它们必须收进 store 的 boot 规划入口内部。

5. **钩子交互契约（固定形状）。**
   ```text
   engine: 报事实 + 提出某生命周期钩子
      ├─ store: 只读判断/规划 → 返回决策 + 下一步动作（够/不够；移什么、去哪、多少、谁走）
      ├─ engine: 只执行物理 I/O / 图动作
      └─ engine: 回报实际结果 → store 自行落账 / 给出下一拍动作（需要时由 engine 再问）
   ```
   - 一次调用不得要求 engine 自己来回复现策略循环；多步动作由 store 以明确计划/阶段返回，
     engine 只按序执行并回报实际结果。
   - `plan_*` 如保留命名，必须是 store 内部纯查询；engine 不得用它来编排第二套容量/淘汰逻辑。
   - 诊断/只读报告与生产决策接口分离；报告不是决策入口。

6. **违反后果（评审硬门）。**
   - 凡出现下列任一形态一律返工：
     - engine 计算容量/预算/上限/槽需求/floor/ctx/reserved/alloc/复用 cap/victim/重试策略；
     - engine 为某容量问题在本地拼多轮 plan/commit 循环；
     - 公开导出裸容量/预算算式或碎 DTO 让 engine 自己组合（如把 `PoolPlan` 的方法改成自由函数
       `auto_pool_tokens`、暴露 `pool_cap`/`pool_fixed_terms`/预算输入包）；
     - engine 在非 gateway 模块直接修改 store 账本或策略状态。

---

## 1. 审计现状（HEAD `cb6ba520` + 本轮第一刀前）

统计口径：`crates/store/src` 中 `impl Store` 的公开方法；engine 生产代码（不含测试）中对
`memory.bank.*` / `bank.*` 的直接调用。

| 指标 | 数值 |
|---|---:|
| `Store` 公开方法 | ~235 |
| engine 直接调用的不同 Store 方法 | ~180 |
| engine 直接调用点 | ~313 |
| 涉及 engine 文件 | 29 |

`StoreHook`（`Acquire / Release / Maintain / Recall`）本来被设计成唯一交互口，但实际只覆盖了
一部分；大量调用从 scheduler / admission / snapshot / checkpoint / eviction / coverage
直接伸手进 `Store`。这不是“函数拆得细不细”的审美问题，而是：

- 同一件事的策略同时散在 store 与 engine（谁算容量、谁选 victim、谁决定重试/让位/丢弃）；
- engine 先拿 plan 再自己循环/重试/补保护面/拼资源，store 无法保证决策与执行一致；
- 多个旁路共享同一批账，容易出现半态、重复口径、提交前副作用（见 calltree 审查 §3）。

## 2. store 应该介入的地方（按调用树）

| 链路节点 | 应由 store 决定的 | 应由 engine 做的 | 现状问题 |
|---|---|---|---|
| Boot 装配/接盘 | 容量/预算规划（含 `Store::new` 前由纯 boot planner 给出池容量/页数计划）、几何/预算账、快照与 KV 布局账、盘上内容 adopt/裁剪/会话恢复计划 | 收集并上报事实、选卡、按 store 计划做物理分配、图捕获、按 store 名单删文件并回报实际几何 | Store 打开在池/图捕获之后；**容量规划仍须在 store 侧纯 boot planner 完成**，不能把 `auto_pool_tokens`/`pool_cap` 等裸算式交给 engine 自己算 |
| 请求进入 submit / queue | 会话身份重合、前缀复用估值、快照布局/保留/drop 票 | 分词/模板/图像视频 pad、入队、执行释放 | submit 阶段已 `commit_turn_snap_layout` + 释放旧键；queue 又通过 `plan_queued_prefix` 刷新；同一请求被多套入口处理 |
| 准入 | 地板/保留/分配面、回收阶段（EvictThen/ColdReclaim/ForceRebuild/Queue/Reject）、提交 Grant/行 | 执行 store 给出的回收与 I/O、commit 实际结果 | engine `plan_admission_start` 自己算 `ctx/reserved/alloc/floor` 并编排 recovery loop 与多次重试 |
| turn start / prefix / leave-gap | 复用面、快照恢复键、布局、leave-gap 映射/rekey/drop、MTP 链预留、启动槽需求 | 执行设备槽分配、swap/盘操作、写块表 | engine `plan_prefix_reuse` 自己算 cap/max_hit/lazy seed 且末尾直接 `commit_session_prefix`；`plan_image_leave_gap` 大量 store 查询与 commit 混在 engine；`ensure_start_chain` 本地算槽并多轮强制腾位 |
| 运行态 recall / capacity / snapshot / checkpoint / transfer | victim/顺序/保护面、是否下沉或丢弃、宿主槽台、交换片、检查点计划 | DMA/swap/文件 I/O、设备槽清/置、事件序 | transfer 的 `plan_* + begin_* + commit_*` 拆成 3~4 次 Store 调用；engine 各自循环宿主让位；`store_state_slot` 在 engine 组装 protect/hard 并循环 `snap_victim_order`/drop |
| turn complete / abort / release | 账本提交、holder 释放、链发布、表释放、N4/行归还 | 清设备槽/暂存块、释放 VLM、事件与取消 | `complete` 分四步跨 store：`commit_turn_ledger → release_turn_snaps → StoreHook::Release → close_admission(finish_turn)` |
| 诊断/报告 | 只读报告/预览 | 打印/HTTP 投影 | 诊断接口与生产决策接口混在一个 `Store` 门面上，抬高公开面 |

## 3. 目标：一个 gateway + 少量生命周期动词

### 3.1 结构

```text
engine 运行面（scheduler/admission/exec/memory）  ──只调──▶  StoreRuntime / StoreHook（唯一 gateway）
                                                        │
                                                        ├─ 生命周期动词 / 运行态钩子
                                                        ▼
                                                owl-store 公开面（少量粗粒度 API）
                                                        │ 内部组合低层 core/子域
                                                        ▼
                                            device/file I/O 由 engine 顶层函数执行
                                                        │
                                                        └─ 实际结果回报同一生命周期入口 → store 内部落账（engine 不直接 commit/abort）
```

### 3.2 `Store` 公开接口的目标形状

> 这些是 **gateway 内部/生命周期动词**的目标形状，不是允许 engine 任意模块直接伸进去的碎 API；
> engine 只经统一 gateway 提钩子/回报实际结果，store 在钩子内自行改账。公开裸容量算式（如
> `auto_pool_tokens`/`pool_cap`/`pool_fixed_terms`）不属于公开面。

保留的公开面只分四类：

1. **boot 一次**：`Store::new`（几何/预算/layout/策略）、必要 attach/reconcile 计划。
2. **请求生命周期动词**（粗粒度）：
   - `plan_request_entry`（身份 + 前缀估值，纯查询，不提交布局）；
   - `admission_step`（返回下一步动作：EvictThen/冷回收/ForceRebuild/Queue/Reject/Admit）；
   - `plan_turn_start` + `commit_turn_start`（前缀/leave-gap/fresh + 快照布局 + MTP 链 + 启动槽需求，返回执行步骤与提交包）；
   - `finish_turn`（任意终局统一：账本、holder、发布、表释放、N4；返回设备清理动作）。
3. **运行态 hooks（统一走 `StoreRuntime`）**：
   - `Acquire`（容量/恢复/状态槽）、`Recall`、`Release`、`Maintain`（Idle/Pressure/HostPressure/Checkpoint/Disk）；
   - transfer/快照下沉/回灌等只以**一次 begin 返回执行片 + 资源台**，再 `commit/abort` 一次；
   - 策略循环（宿主让位、重试上限、victim 选择）在 store 内，不返回给 engine 编舞。
4. **只读报告/诊断**：`StoreReport`、预览类；与生产决策 API 分离。

目标：engine 生产代码中 **非 gateway 模块零 `bank.*` 直接调用**；`Store` 公开运行态方法从
200+ 收敛到约 20~30 个生命周期/钩子方法。

### 3.3 不可动摇的边界

- store：身份、账、策略、顺序、资源预留计划（`plan_*` 纯；`begin_*` 只做 store 自身宿主/槽台等**无设备 I/O** 的预留）；
- engine：设备/文件 I/O、设备槽物理映射、图/AR/流序、turn 生命周期与事件序；
- 无 open/commit/abort 事务对象、无回滚日志；`abort_*` 只是失败回账函数；
- 新加接口必须是“生命周期动词/一个 begin + 一个 commit”，不再往 `Store` 上加裸 getter 或碎原语。

## 4. 迁移顺序与已落第一刀

### 立即返工（2026-12-22 用户裁决后必须先做）

此前把 `PoolPlan::auto_tokens` 改成公开自由函数 `auto_pool_tokens`、并公开 `pool_cap` /
`pool_fixed_terms` / `PoolTokenTerms` / `PoolFixedTerms` / `BudgetInputs` / `MemoryPlanBoot`
供 engine 在 `StatePool::alloc` 拼容量，**属于错误方向的收口**。必须先改为：
- store 内部完成 boot 池容量规划（一个粗粒度规划入口，输入事实、输出确定计划/拒绝）；
- engine `StatePool::alloc` 只执行 store 返回的容量计划，不再计算任何容量/预算；
- 删除这些裸算式/预算组件类型的 root 导出，engine 不再按分量拼装。

随后按下列顺序继续迁移；每项完成都以第 0 节硬门与 `Store` 公开面收敛为验收。

### Phase A（本轮已落，行为保持）：transfer 的 plan+begin 合并 + 宿主让位策略收口到 store

改动：

- `Store::begin_onload(chains)`：一次完成 `plan_onload + begin_onload_plan`；
- `Store::begin_kv_offload_blocks(chains, protect)`：一次完成逐块下沉计划 + 宿主槽台预留；
  宿主满时的 `plan_host_relief → commit_host_relief` 重试循环收进 store；
- `Store::begin_read_blocks(chains)`：一次完成只读拷贝计划 + 宿主台预留；
- `Store::begin_snap_offload(key, slot)`：一次完成快照下沉计划 + 宿主让位循环 + 宿主台预留；
- `Store::begin_snap_onload(key, slot)`：一次完成回灌计划 + 宿主内容取出；
- `Store::drop_snap_asset_for_admit(key, force, dev_slot_present)`：丢弃快照的计划、
  设备槽事实校验、槽失守时强制重试与落账一次完成；
- 新增返回值 `SnapOffloadBegin { pieces, table }` / `SnapOnloadBegin { pieces, table }` /
  `SnapDropOutcome { Missing, Dropped { drop, slot_lost } }`；
- 删除 `Store` 公开的 `plan_onload` / `begin_onload_plan` / `plan_read_blocks` /
  `begin_read_blocks_plan` / `plan_snap_offload` / `plan_snap_onload` /
  `plan_kv_offload_blocks_scoped` / `plan_kv_offload_blocks` / `begin_kv_offload_blocks_plan` /
  `plan_host_relief` / `commit_host_relief` / `plan_snap_host_reclaim` /
  `plan_drop_snap` / `plan_drop_snap_forced` / `commit_drop_snap`（底层 `StoreCore` /
  `KvBlockStore` 的纯计划仍保留，供内部与无卡单测使用）；
- engine：`eviction.rs` 删除自己的宿主让位循环；`snapshot.rs` 删除两段宿主让位/重试循环
  与 drop 的三步 plan/commit；`checkpoint.rs` / `verdict.rs` / `store_runtime.rs` /
  `coverage/residency.rs` 改一次 begin。
- 结果：`Store` 公开方法 235 → 223；engine 直接调用面从 29 个文件里的 180→169 个方法
  （313→295 个调用点）；`cargo check -p owl-store -p owl-engine --all-targets` 通过；
  `owl-store --lib` 338 passed（唯一存量失败 `release_turn_table_keeps_history_guard`）；
  `snap_state` 5/5、`store_e2e` 19/19 通过。

### Phase B（进行中）：请求生命周期收口

**B0（已落）**：`Store::apply_turn_snap_layout` 合并 `plan_turn_snap_layout + commit_turn_snap_layout`（submit 与 turn 末 reconciler 改一次调用）；`Store::plan_admission_step` 合并 `plan_admission_for_request + plan_admission_recovery_stage`（evaluation 与 recovery stage 同源一次返回），scheduler 不再分两次问 store。公开方法 223 → 221。

**B1（已落）**：`Store::match_turn_start_prefix` 合并 turn 起点 `turn_prefix_candidate + reuse_face`（连同 `state_free` 一次返回）；`Store::release_turn_snaps` 收口 turn 全部快照 holder 释放（A5 槽/账预检 + 幂等缺失 + 丢弃清单一次返回，engine 只按返回项清槽/排 unlink）；把无外部消费者的 Store 方法收为 `pub(crate)` 或删除（`turn_prefix_candidate`/`turn_snap_keys`/`block_in_host_or_disk`/`session_prefix_hit`/`session_tail_hash`/`session_evict_anchor`/`rank_cold_sessions`/`protected_snaps_for_drop`/`session_prefix_covers_page`/`plan_snap_layout_over`/`stage_block_bytes` 等），公开方法 221 → 212，且所有剩余公开方法均有 engine/测试消费者。`cargo check -p owl-store -p owl-engine --all-targets` 通过；store lib 338 passed（唯一存量失败 `release_turn_table_keeps_history_guard`）；`snap_state` 5/5、`store_e2e` 19/19。

**待做**：

1. **submit 不再提交存储副作用**：`commit_turn_snap_layout` + `drop_keys` 释放从 submit 移到
   准入通过后的 `plan_turn_start/commit_turn_start`（或明确拆成“提交级纯事实/启动级落账”两段）。
2. **start 规划唯一产地**：把 `plan_prefix_reuse` / `plan_image_leave_gap` / `plan_fresh` /
   `ensure_start_chain` 中的容量、cap、lazy seed、rekey/drop 等决策迁入 `Store::plan_turn_start`；
   engine 只执行返回步骤和物理分配。
3. **admission 单入口收尾**：`plan_admission_start` 只负责执行 store 返回的 recovery step；不再由
   scheduler 自己算 floor/ctx/reserved/alloc 或实现第二次重试循环（当前已合并 evaluation/stage，容量算式仍待下沉）。

### Phase C：快照槽/传输/检查点的统一

1. 把 `store_runtime.rs::store_state_slot` 的 victim 循环、protect/hard 面、offload/drop 回退
   收成 `Store` 的快照槽 step（返回“用哪个槽/先执行哪个让位动作”），engine 只执行设备动作。
2. checkpoint / disk 维护纳入 `Maintain` 计划，删掉 engine 里直接调磁盘 plan/evict/commit 的组合。

### Phase D：完成/释放生命周期统一

- 将 `commit_turn_ledger + release_turn_snaps + StoreHook::Release + finish_turn` 合成一个粗粒度
  `finish_turn`/`Release` 载荷：先账/快照收口，再发布链/释放表/N4，最后关闭准入；engine 只提供
  实际写入前缀、设备句柄与清理动作回调。
- 之后 `commit_turn_ledger`、`release_snap_for_turn`、`finish_turn` 等不再对 engine 暴露。

### Phase E：接口门

- 把剩余仅供 engine 内部使用的 `Store::*` 改 `pub(crate)` 或收进生命周期动词；
- 静态门：`rg 'memory\.bank\.' crates/engine/src` 只允许出现在 `running/store_runtime.rs`
  （诊断/测试显式白名单）；engine 其它模块不得出现 `plan_*` 直接调用；
- 每个新行为必须在对应 calltree 节点上标注“store 决策/落账 / engine I/O 与回报结果”；engine 不直接修改 store。
