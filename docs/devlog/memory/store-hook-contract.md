# Store 钩子契约（现状审计 + 三钩子收敛设计）

> 2026-12-01 增补：**Recall 成为第四钩子**；`Acquire::Load` 与
> `StateAcquire::Resident` 已删除，KV+GDN 召回统一走 `StoreHook::Recall`。
> 详见文末「2026-12-01 增量」。

> 2026-10-25。状态：**Phase 1 + Phase 2 + Phase 3 + Phase 4 已落地**
> （Phase 1 行为保持；Phase 2 纯分配；Phase 3 H3/H6 + 状态快照域；
> Phase 4 账目/压力触发）。
> 目标：把 store 的“何时问、问什么、谁搬、搬完怎么记账”收成**一个契约**；
> 把当前散在 engine 的 19 个 store 调用点收编为 **3 个语义钩子**。
>
> 代码标记：**`FIXME(store-hook)` 已清零**。`coverage.rs` 的
> `plan_offload/plan_onload` 是显式 `diag-only(store-hook)`，不进生产链路。
>
> **类型/实现以 §7–§10 为准**；§3 的 `Acquire` 结构是草案。

---

## 0. 一句话

当前不是“钩子太多”，而是**同一件事有三套入口**：

1. `pool_housekeeping → StoreCore::plan_need → apply_verdict`（策略 + 三层搬运）；
2. `ensure_for_len`（同步槽兜底，绕过策略，可逐设备叶/丢宿主副本）；
3. `plan_onload` / `snap_onload` / `snap_offload`（直接搬运旁路）。

这三套入口共同覆盖 19 个生产点，导致状态机、metrics、账目、压力语义都分裂。
新版只保留 **Acquire / Release / Maintain**；2026-12-01 追加 **Recall**（会话召回唯一入口）。

---

## 1. 现状审计：19 个生产调用点（Phase 1 前）

> 本节是 Phase 1 前的审计底稿，保留用于解释“为什么要收”；
> 现役调用点见 §7.2。

口径：生产路径；不含测试、诊断探针（`coverage.rs` 的 plan 单独注明）。
“三层搬运”= KV/快照在 device / host / disk 之间移动；“槽兜底”= 只逐设备缓存叶，
不产生 host/disk 搬运。

### 1.1 正式 `Node`：4 类 / 6 个调用点

`Node` 定义在 `crates/engine/src/running.rs`，唯一入口 `RunningEngine::node()`。

| # | Node | 位置 | store 调用 | 搬运 |
|---|---|---|---|---|
| 1 | `Need`（Admit/Grow） | `pump()` | `step_need` → `pool_housekeeping` → `plan_need` → `apply_verdict`；准入判决在 `schedule::plan_admission_start` | 三层 |
| 2 | `Pressure` | `pump()` | 同上，`Need::kv(k, Pressure)` | 三层；`snap_bytes=0` |
| 3 | `Pressure` | `relieve_pressure()` | 同上，`PoolExhausted` 后的补救 | 三层；`snap_bytes=0` |
| 4 | `Idle` | `pump()` Idle 分支 | `pool_housekeeping`，带 `snap_bytes` | 三层 |
| 5 | `TurnEnd` | `exec/turn_end.rs` 弃置路径 | `n4_pool_sweep` / `n4_report_unreturned` / `n4_force_release` / `trim_pools` | 否；N4 归属/归还/trim |
| 6 | `TurnEnd` | `exec/turn_end.rs` 正常完成 | 同上 | 否 |

要点：

- `Need` 一个调用点承担 **H1 Admit + H2 Grow**；H1 现行分工（2026-11-27 单入口）：
  `scheduler::plan_admission_start` 一次判完地板/工作集、`decide_slots`
  （槽位/会话/退避）与 store `plan_admission → commit_admission`
  （容量/腾位/票）；pump 循环头只提供保洁需求，不再另做准入判决。
- `Pressure` 有两个调用点，且只带 KV 槽目标（`Need::kv`），**不搬快照**。
- `TurnEnd` 不是容量钩子；H3 的链登记在它之前由 `register_chain_owned` 完成。

### 1.2 旁路：13 个生产点

| # | 位置 | store 调用 | 类型 |
|---|---|---|---|
| 7 | `exec/phases.rs::execute_begin`（H4） | `pool_housekeeping` + `plan_onload` | host→device 回灌；绕过 `apply_verdict` |
| 8 | `scheduler.rs::decode_row_of` | `ensure_for_len` | 槽兜底 |
| 9 | `scheduler.rs::start_one` | `ensure_for_len` | 槽兜底 |
| 10 | `scheduler.rs::decode` 相位 | `ensure_for_len` | 槽兜底 |
| 11 | `exec/phases.rs::execute_prefill` | `ensure_for_len` | 槽兜底 |
| 12 | `exec/draft.rs` target 预增长 | `ensure_for_len` | 槽兜底 |
| 13 | `exec/draft.rs` target 跨页 | `ensure_for_len` | 槽兜底 |
| 14 | `exec/draft.rs` MTP propose 链 | `ensure_for_len` | 槽兜底 |
| 15 | `exec/draft.rs` MTP 覆盖 | `ensure_for_len` | 槽兜底 |
| 16 | `exec/draft.rs` MTP 批量行 | `ensure_for_len` | 槽兜底 |
| 17 | `exec/spec.rs` 快照受害者下沉 | `snap_offload` | 状态快照域 host |
| 18 | `exec/spec.rs` 快照回灌 | `snap_onload` | 状态快照域 device |
| 19 | `exec/spec.rs` 快照回灌（第二处） | `snap_onload` | 状态快照域 device |

另有**生命周期旁路**（不计入 19，但也绕过了统一 hook）：

- `exec/turn_end.rs::register_chain_owned`（H3）：更新 prefix tree，可能逐出缓存条目；
- `exec/turn_end.rs::release_turn_table` / `burn_ephemeral`（H6）：直接 decref，无 store event；
- `exec/coverage.rs` 的 `plan_offload_blocks` / `plan_onload`：诊断/选择层，非生产主路径。

### 1.3 调用图

```text
pump()
├─ step_need()                         # H1/H2 保洁需求（Admit/Grow）
├─ node(Node::Need)                    # 正式 ①
│  └─ pool_housekeeping
│     ├─ StoreCore::plan_need
│     └─ apply_verdict                 # host/disk/drop + onload
├─ pressure_probe()
│  └─ node(Node::Pressure)             # 正式 ②
├─ schedule()                          # 准入唯一判决 + 启动
│  ├─ plan_admission_start             # H1: floor/workset + store plan/commit
│  ├─ start_one → ensure_for_len       # 旁路 ①
│  ├─ decode_row_of → ensure_for_len   # 旁路 ②
│  └─ decode → ensure_for_len          # 旁路 ③
├─ Idle → node(Node::Idle)             # 正式 ③
└─ execute_begin
   ├─ pool_housekeeping                # H4 腾槽
   └─ plan_onload                      # H4 回灌（旁路 ④）

turn_end
├─ register_chain_owned                # H3（不是容量钩子）
├─ node(Node::TurnEnd)                 # 正式 ④（N4）
└─ release_turn_table                  # H6（无钩子）

spec
├─ snap_offload                        # 旁路 ⑤
└─ snap_onload ×2                      # 旁路 ⑥⑦
```

---

## 2. 为什么现在的状态机难维护

### 2.1 文档 H1–H7 与代码不是一一对应

| 文档钩子 | 代码现状 | 问题 |
|---|---|---|
| H1 Admit | `schedule::plan_admission_start` + `step_need`/`Node::Need` | 2026-11-27 已收成单判决；pump 只出保洁需求 |
| H2 Grow | `Node::Need` + 9 个 `ensure_for_len` | 一半走策略，一半走同步兜底 |
| H3 TurnEnd | `register_chain_owned` + `Node::TurnEnd` | 链登记不在 Node；Node 只做 N4 |
| H4 PrefixHit | `execute_begin` 直接 `pool_housekeeping` + `plan_onload` | 不是 Node；回灌绕过 `apply_verdict` |
| H5 Idle | `Node::Idle` | 唯一完整钩子 |
| H6 Release | `release_table` / `burn_ephemeral` | 没有 store event |
| H7 StateLeg | 仅 `Node::Idle` 有 `snap_bytes`；另有 `snap_*` 直通 | H1/H2/N6 的 `snap_bytes=0` |

### 2.2 三套入口

- **策略入口**：`plan_need` / `apply_verdict`（唯一执行臂 `pool_housekeeping`）。
- **槽兜底入口**：`ensure_for_len`，只逐设备叶，必要时 `drop_host_evicted`；
  不走 `plan_capacity` 的候选表/策略序，`ops.ensure_evicted` 是错位计数器。
- **直通入口**：H4 `plan_onload`、spec `snap_*`、coverage `plan_*`。

### 2.3 触发与需求错位

- N6 由驱动 `free < max(2*reserve, 1GiB)` 触发，但需求换算成“KV 槽”；
  固定池下沉不增加驱动 free，且 `Need::kv` 不搬快照 ⇒ N6 既救不了驱动压力，
  也救不了状态快照域压力。
- `Node::Need` 同时是“需求”和“触发”；H1/H2/H3 的时点被压进一个 Node。
- H3/H6 是生命周期事件，不是容量需求；把它们塞进容量状态机只会让状态更多。

---

## 3. 新版：3 个钩子

### 3.1 语义

```rust
pub enum StoreHook {
    /// 前场：任何需要设备资源/回灌的动作，先问 store。
    Acquire(Acquire),
    /// 生命周期：turn 结束 / session 关闭，资产从 Active 转 Cache/Free。
    Release(Release),
    /// 后场：空转/压力下的分层维护，目标量而不是缺口。
    Maintain(Maintain),
}
```

只有一个入口：

```rust
impl RunningEngine {
    async fn store_hook(&mut self, hook: StoreHook) -> Result<StoreOutcome>;
}
```

内部固定两相：

```text
plan(hook)  → Verdict   // 纯 host，零 I/O
apply(verdict) → Applied // 段边界，async，唯一执行臂
```

### 3.2 `Acquire`：前场需求 + 回灌

```rust
pub struct Acquire {
    /// 为什么问：准入 / 增长 / 前缀命中 / 状态快照域
    pub kind: AcquireKind, // Admit | Grow | Load | State
    /// 设备槽缺口（不是总量）
    pub slots: usize,
    /// 状态快照域设备字节缺口
    pub snap_bytes: usize,
    /// 需要 host/disk → device 的链（H4 回灌）
    pub load: Vec<ChainHash>,
    /// 不可动面（活跃 turn / 点名快照）
    pub protect: Protected,
}
```

`Acquire` 的返回不是裸 `()`，而是：

```rust
pub struct StoreOutcome {
    pub verdict: Verdict,   // out / in_ / deny
    pub applied: Applied,   // 实际搬了多少
    pub granted: Grant,     // 已确保可用的槽/字节（或 AdmissionVerdict）
}
```

纪律：

- **先 Acquire，后分配**。`ensure_for_len` 只做“纯分配”，不再驱逐；
  不够就是 `Acquire` 没给够，属于引擎错，不是 store 的兜底路径。
- H4 的回灌进入 `Acquire.load`，由 `apply_verdict.in_` 统一执行；
  不再直接 `plan_onload`。
- 状态快照域的 `snap_bytes` 是所有 Acquire 的一等字段，不再只在 Idle 里给。
- `AcquireKind::Admit` 可以返回 `Admit/EvictThen/Queue/Reject` 的 store 判决；
  与 `scheduler` 的策略判决合并成**一个** admission 出口（见 §5 待决）。

### 3.3 `Release`：生命周期

```rust
pub struct Release {
    pub kind: ReleaseKind, // TurnEnd | SessionClose | Abort
    pub turn: u64,
    pub session: u64,
    /// TurnEnd 时带上链资产：tokens / block_table / owner
    pub chain: Option<ChainAssets>,
}
```

职责：

- H3：`register_chain_owned` 的链登记、归属、缓存树更新；
- H6：`release_table` / `burn_ephemeral` 的引用归零；
- TurnEnd 的 N4 清点/未归还报告/force release/trim 仍归 store 的 release 执行臂；
- **不产生容量 evict**；只改变“谁可动/谁还在”的账。

`Release` 是同步记账 + 可选异步 trim；如果实现上需要 face，仍走 `store_hook`。

### 3.4 `Maintain`：后场

```rust
pub struct Maintain {
    pub reason: MaintainReason, // Idle | Pressure
    /// 目标腾出量（不是缺口）
    pub target_slots: usize,
    pub target_snap_bytes: usize,
    /// Pressure 用：硬余量判据（free − reserve），不再用 1 GiB 固定目标
    pub hard_headroom: Option<u64>,
}
```

职责：

- H5 Idle：冷资产下沉/清池；
- N6 Pressure：只在**硬余量真的不足**时触发；目标包含 KV + 快照；
- 固定池档如果“腾槽不增加驱动 free”，Pressure 只用于池内槽周转，
  不再伪装成驱动压力救援。

### 3.5 三钩子覆盖旧 19 点

| 旧点 | 新归属 |
|---|---|
| Node::Need（Admit/Grow） | `Acquire`（Admit/Grow） |
| Node::Pressure ×2 | `Maintain(Pressure)` |
| Node::Idle | `Maintain(Idle)` |
| Node::TurnEnd ×2 | `Release(TurnEnd/Abort)` |
| H4 pool_housekeeping + plan_onload | `Acquire(Load)` |
| scheduler 3 × ensure_for_len | `Acquire(Grow)` 预留后，`ensure_for_len` 纯分配 |
| prefill 1 × ensure_for_len | 同上 |
| draft 5 × ensure_for_len | `Acquire(Grow)`（target/MTP 目标并入 step_need 或 draft 前 Acquire） |
| spec snap_offload/onload ×3 | `Acquire(State)` / `Maintain(State)` |
| register_chain / release_table | `Release` |
| coverage plan_*（诊断） | 保持诊断，不进生产 `store_hook` |

收敛后：

- **语义钩子：3 个**；
- **生产调用点**：目标 ≤ 8 个（Acquire 3–4 + Release 2–3 + Maintain 2）；
- `plan_need` / `apply_verdict` / `plan_onload` / `snap_*` 只允许出现在
  `store_hook` 内部（grep 门）。

---

## 4. 迁移顺序（先契约，后行为）

### Phase 0：只标记，不改行为（本文件配套）

- 在所有 19 个生产点加 `FIXME(store-hook)`，写明当前归属与新钩子；
- 在 `Node` / `pool_housekeeping` / `ensure_for_len` / `pressure_probe` 加结构性 FIXME；
- 不改变任何调用顺序。

### Phase 1：引入 `StoreHook` 壳 —— ✅ 已完成（2026-10-25）

- 新增 `StoreHook` / `Acquire` / `Release` / `Maintain` / `StoreOutcome` 类型
  （`crates/engine/src/mem/store_hook.rs`）；
- `store_hook` 转发到现有 `pool_housekeeping` / `plan_onload` / N4 收尾，
  行为不变；
- 正式 Node 与 H4 已改为 `store_hook`；旧 `Node` **直接删除**（没有保留
  兼容壳，避免双入口）。

实施细节与偏差见 §7。

### Phase 2：消灭同步驱逐 —— ✅ 已完成（2026-10-25）

- `KvStore::ensure_for_len` / `KvBlockStore::ensure_for_len` 改为**纯分配**；
  不够 = 响亮 `Exhausted`（带「Acquire(Grow) 预留不足」文案）；
- `step_need` 的生成相位改用 `generation_target`，覆盖 verify + 轮末
  propose：DFlash2 `pos+2d+2` / MTP `pos+2d` / 裸 decode `pos+d+1`；
- MTP 腿 `cache=Off`/无宿主，本来就不产生同步驱逐；其 3 个
  `ensure_for_len` 已是纯分配，长度由 target 预留配对覆盖；
- 门：`ops.ensure_evicted == 0`（现在是回归 canary；`register_chain_offloaded`
  的树容量驱逐改记 `tree_evicted`）。

实施细节与实测见 §8。

### Phase 3：收编生命周期与状态快照域 —— ✅ 已完成（2026-10-25）

- H3 链登记/盘索引 + H6 表释放 + GDN 行归还 + 归属下行 + N4 全部进入
  `StoreHook::Release(TurnEnd)`；弃置走 `Release(Abort)`（H6/N4 同款，
  链不发布）；
- 状态快照域进入 `Acquire(State)`：
  - `StateAcquire::Slot`：拍摄选槽（受害者沉宿主/丢弃）；
  - `StateAcquire::Resident`：Gpu/Host/Disk 就位；
- `spec.rs` 的 `snap_offload/onload` 只保留执行定义，生产直呼清零；
- 收尾 grep 门（coverage 诊断例外）。

实施细节与实测见 §9。

### Phase 4：修触发与账目 —— ✅ 已完成（2026-10-25）

- **删除 pump 的 N6**（驱动 free < 1GiB 触发）；`Maintain::Pressure` 只在
  `PoolExhausted` 后的 `relieve_pressure` 使用，判据改成**池自由槽**，
  并先 `trim_pools` 真还驱动；
- `FixedAfter` 补 `spec_snap` / `replay_snap`（各 = 一行 GDN 状态）；
  `snapshot_pool_bytes` 也补 replay；
- Admission **保留两层**（批量策略 vs VRAM 地板），理由见 §5 Q1；
- metrics label 用纯单测钉住；e2e 计数门未强制（全局 metrics 易串扰）。

实施细节见 §10。

---

## 5. 待决问题

1. **Admission 判决**：2026-11-18 已收口——生产路径 = `decide_slots`
   （槽位/同会话/退避）+ store `plan_admission → commit_admission`
   （容量/腾位/票）；旧 `Admission::decide`/`capacity` 只作测试与 `/debug` 诊断。
2. **Draft/MTP 增长**：并入 `step_need` 的上界，还是在 draft 前单独
   `Acquire(Grow)`？前者简单，后者精确。
   **状态：已完成（Phase 2）**；采用前者：`step_need::generation_target`
   用一个 pump 步的最远位预留，draft/MTP 的 `ensure_for_len` 只纯分配。
   这样不在 draft 内新增钩子，避免同一轮两次问 store。
3. **StateLeg 是否独立**：作为 `Acquire.snap_bytes` 的一维，还是单独
   `Acquire(State)` / `Maintain(State)`？建议先作为维度，不增加第 4 钩子。
   **状态：已完成（Phase 3）**；采用 `Acquire::State(StateAcquire)`，
   不增加第 4 个 top-level 钩子。`Maintain::Pressure` 的 `snap_bytes`
   在 Phase 4 已接到 `relieve_pressure`（宿主有位时带一条快照目标）。
4. **Pressure 是否保留**：固定池档如果“腾槽不增驱动 free”，是否只保留
   `Maintain(Idle)` + `Acquire` 的 Deny，删除 N6？
   **状态：已关闭（Phase 4）**；删除 pump 的 N6 驱动-free 触发；
   `Maintain::Pressure` 只在 `PoolExhausted` 后按池自由槽收缩。
5. **TurnEnd 的 trim**：`trim_pools` 是 release 的一部分，还是单独的
   `Maintain(Trim)`？建议归 Release，避免第 4 钩子。
   **状态：已归 `Release`**（Phase 1 的 N4 实现内）。

---

## 6. 验收门

- **grep 门**：`plan_need` / `apply_verdict` / `plan_onload` / `snap_onload` /
  `snap_offload` 只出现在 `store_hook` 实现内；engine 其他位置零直呼。
  **Phase 4 通过（生产面）**：`plan_need` / `apply_verdict` 只在
  `store_hook` 家族；`plan_onload` 仅剩 `coverage.rs` 的 `diag-only`
  诊断；`snap_onload/offload` 的调用只在 `running.rs` 的 store_hook 内
  （`spec.rs` 仅保留执行定义）。`FIXME(store-hook)` = 0。
- **无同步驱逐门**：生产 e2e 的 `ops.ensure_evicted == 0`；
  非零即有人把逐缓存重新塞回分配路径。**Phase 2 通过**：
  纯分配实现 + store/engine 单测 + CPU mock + DFlash2/MTP 恒等门。
- **钩子覆盖门**：每个 e2e 场景断言实际发生的
  `store.hook.{acquire,release,maintain}` 计数与预期一致。
  **Phase 1 已换 metrics 名**：`store.node.*` → `store.hook.*`；
  Phase 4 用 `labels_are_stable` 钉住全部 label。e2e 计数断言未强制
  （metrics 全局，多场景串扰；需要时单测里串行读）。
- **状态机门**：`StoreHook` 只有 3 个变体；新增场景只能加 `kind`，
  不得新增第 4 个 top-level 钩子（除非另行评审）。**Phase 1 通过**。

---

## 7. Phase 1 实施记录（2026-10-25）

### 7.1 实际类型

```rust
// crates/engine/src/mem/store_hook.rs
pub(crate) enum StoreHook {
    Acquire(Acquire),
    Release(Release),
    Maintain(Maintain),
}

pub(crate) enum Acquire {
    Capacity(Need),          // kind 由 Need.why 表达：Admit / Grow
    Load(LoadRequest),       // session + Vec<(块表下标, ChainHash)>
}

pub(crate) enum Release { TurnEnd(u64), Abort(u64) }

pub(crate) enum Maintain {
    Idle(usize),
    Pressure { slots: usize, snap_bytes: usize },
    HostPressure { slots: usize },
}

pub(crate) struct StoreOutcome {
    pub applied: Applied,       // 容量/维护的实际搬运计数
    pub loaded_blocks: usize,   // Load 实际回灌块数
}
```

与草案的偏差：

- 不单独设 `AcquireKind`：`Need.why` 已经是 kind 的唯一真源，避免两个字段漂移；
  `Acquire::Capacity` 收到 `Idle/Pressure` 时**响亮拒**（`EngineInvariant`）。
- ~~`Acquire::Load`~~（2026-12-01 已删除；由 `Recall` 取代）用 `LoadRequest` 而不是把 `slots/load/protect` 混在一个结构里：
  当前只有一种回灌载荷，字段更少、非法状态更少。
- `Maintain::Pressure` 保留 `snap_bytes` 字段（测试与 N6 两域目标用）。
- `Maintain::HostPressure { kv_slots, snap_slots }` 只出 `Sink::Disk`
  （宿主冷面 → 盘），不产生 GPU→Host；`Need.host_kv_slots` /
  `Need.host_snap_slots` 是分域目标（快照单位与 KV 块不同，不能合并）。
  Disk 票的 `span` = **从 root 起的前缀块数**；长链超过单次配额时
  只搬前缀，盘上仍是连续可重建前缀。

### 7.2 已迁移调用点

| 旧点 | 新调用 | 文件 |
|---|---|---|
| `Node::Need`（pump H1/H2） | `StoreHook::capacity(need)` | `running.rs` |
| `Node::Pressure`（pump N6 / relieve） | `StoreHook::pressure(k)` | `running.rs` |
| `Node::Idle`（pump H5） | `StoreHook::idle(k)` | `running.rs` |
| `Node::TurnEnd`（complete/abandon） | `StoreHook::turn_end / abort` | `turn_end.rs` |
| H4 `pool_housekeeping + plan_onload` | `StoreHook::load(session, blocks)` | `phases.rs` → `running.rs` |

`Node` enum 已删除，`store.node.*` metrics 已改名为
`store.hook.{acquire,release,maintain}.*`。

### 7.3 仍未收编（Phase 1 时点；后由 Phase 4 关闭）

- Phase 4 的 N6 / `FixedAfter` / admission 已在 §10 处理。

> Phase 2 的 9 个 `ensure_for_len` 已收口；其中 3 个 MTP 点因腿
> `cache=Off` 本来就不产生同步驱逐，未新增钩子。

### 7.4 验证

- `cargo check -p owl-engine --tests`：通过（仅存量 `SnapDiskOp::Drop` dead-code 警告）。
- `cargo check -p server`：通过。
- `cargo test -p owl-engine --lib -- --test-threads=1`：**157 passed / 0 failed**。
- `OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate -- --test-threads=1`：
  **6 passed / 0 failed**（H1 先腾后进、池墙拒、无兜底驱逐）。
- `OWL_CPU_MOCK=1 OWL_OFFLOAD_PROBE=1 OWL_E2E_ONLY=offload_probe \
   cargo test -p owl-engine --features e2e --test engine_e2e -- --test-threads=1`：
  **1 passed**；轮 4 真实走 H4：`回灌 2 块/1 命令 · 兜底驱逐 0`。
- 测试夹具修正：`store_admission_gate::non_strict_dense_floor_is_allowed...`
  显式给 `pool_tokens = 16 × 32`（与它自己的“本档 16 页”注释一致；
  自动池推导是另一条线，不在本门范围）。
- 行为保持：H4 的回灌顺序、`note_stage_in` 计时起点、N4 的 trim/expire 时序、
  Idle 的 snap 目标计算均逐段保留。唯一可见变化是 metrics 名与
  `StoreHook` 单入口。

---

## 8. Phase 2 实施记录（2026-10-25）

### 8.1 纯分配

- `KvStore::ensure_for_len`：只做 `need = ceil(target/page)` 与 free 槽检查；
  不再调用 `tree.evict_device`、不再 `drop_host_evicted`，返回 `StoreResult<()>`。
- `KvBlockStore::ensure_for_len`：只转发纯分配 + 链名错误映射；
  `ops.ensure_evicted` 不再有任何自增点（回归 canary，恒 0）。
- 错误文案：`KV 块池纯分配不足…Acquire(Grow) 预留不足（同步驱逐已删除…）`。
- `register_chain_offloaded` 的 `cache_cap` 树驱逐改记 `KvBlockOps::tree_evicted`，
  不再污染 `ensure_evicted`。

### 8.2 生成目标上界

`RunningEngine::generation_target(pos)`（`running.rs`）：

| 档位 | 公式 | 来源 |
|---|---|---|
| 裸 decode / Dumb | `pos + d + 1` | verify 行 |
| MTP | `pos + 2d` | verify + 轮末 propose `pos+m+d`（m≤d） |
| DFlash2 | `pos + 2d + 2` | propose `fp+block`，`fp=pos+m+1`、`block=d+1`、m≤d |

`step_need` 的生成相位直接用该上界；`schedule`/`prefill`/draft/MTP 的
`ensure_for_len` 都只消费已预留的 free 槽。

MTP 腿是独立页池、`cache=Off`、`host_bytes=0`：其 `ensure_for_len` 从
Phase 2 前就不会产生同步驱逐（树无可逐候选）。Phase 2 只验证其长度
不超过 target 的配对上界，**不新增 draft 内钩子**（避免同一轮二次问 store）。

### 8.3 9 个生产点归属

| 点 | 归属 | 处理 |
|---|---|---|
| scheduler `decode_row_of` | target | 纯分配；`generation_target` 覆盖 |
| scheduler `start_one` | target | 纯分配；H1/H2 预留覆盖 |
| scheduler `decode` 相位 | target | 纯分配；`pos+spec+1` ≤ `generation_target` |
| prefill `execute_prefill` | target | 纯分配；`fed+chunk` 预留覆盖 |
| draft DFlash2 graph round | target | 纯分配；`pos+2d+2` 覆盖 |
| draft DFlash2 eager propose | target | 纯分配；`pos+2d+2` 覆盖 |
| draft MTP `mtp_chain_bt` | MTP | 本来就是纯分配（cache=Off）；长度配对覆盖 |
| draft MTP `propose_graph_step` | MTP | 同上 |
| draft MTP `prefill_extend` | MTP | 同上；`base+t_rows` 与 prefill 目标同源 |

### 8.4 验证（本工作树）

- `cargo test -p owl-store --lib -- --test-threads=1`：**136 passed / 0 failed**。
- `cargo test -p owl-engine --lib -- --test-threads=1`：**158 passed / 0 failed**
  （新增 `generation_target` 公式钉子）。
- `cargo check -p server`：通过。
- `OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate -- --test-threads=1`：
  **6 passed / 0 failed**。
- `OWL_CPU_MOCK=1 OWL_OFFLOAD_PROBE=1 OWL_E2E_ONLY=offload_probe \
   cargo test -p owl-engine --features e2e --test engine_e2e -- --test-threads=1`：
  **1 passed**；`回灌 2 块/1 命令 · 同步驱逐 canary 0`。
- `OWL_TEST_DEVICE=42:00.0 OWL_E2E_ONLY=dflash2 \
   cargo test -p owl-engine --features e2e --test engine_e2e -- --test-threads=1`：
  **1 passed**；DFlash2 depth=7，15 轮，AL=1.40，greedy spec ≡ no-spec 逐位一致；
  并断言 `ops.ensure_evicted == 0`。
- `OWL_TEST_DEVICE=42:00.0 OWL_E2E_ONLY=spec_identity_gate_27b \
   cargo test -p owl-engine --features e2e --test engine_e2e -- --test-threads=1`：
  **1 passed**；MTP depth=3，13 轮 / sum_m=23，greedy spec ≡ no-spec 逐位一致；
  并断言 `ops.ensure_evicted == 0`。
- 测试改造：`kv/mod.rs` 的 4 个“靠 `ensure_for_len` 逐缓存”用例改为显式
  `evict_cached` / `evict_device_cached`（测试专用），保留原判据；
  `kv_block_store.rs` 的关宿主压力用例改为显式 `evict_cached(1)`。

### 8.5 剩余（Phase 2 时点）

- Phase 4 已在 §10 完成。

---

## 9. Phase 3 实施记录（2026-10-25）

### 9.1 类型

```rust
// crates/engine/src/mem/store_hook.rs
pub(crate) enum Acquire {
    Capacity(Need),
    Load(LoadRequest),
    State(StateAcquire),
}

pub(crate) enum StateAcquire {
    Slot { key: SnapKey },      // 拍摄选槽（受害者沉宿主/丢弃）
    Resident { key: SnapKey },  // Gpu/Host/Disk 就位
}

pub(crate) struct Release {
    pub kind: ReleaseKind,      // TurnEnd | Abort
    pub turn: u64,
    pub session: u64,
    pub gdn_slot: usize,
    pub ephemeral: bool,
}

pub(crate) struct StoreOutcome {
    pub applied: Applied,
    pub loaded_blocks: usize,
    pub state_slot: Option<u32>, // State 就位/选槽结果
}
```

### 9.2 H3/H6 收编

`StoreHook::Release` 现在按原 `complete`/`abandon_active` 的顺序执行：

```text
TurnEnd:
  H3  register_chain_owned → write_chain_index → index_probe 排空
  H6  burn_ephemeral / release_turn_table
  GDN return_row
  set_ctx_after_turn
  N4  pool_sweep → report_unreturned → force_release → trim_pools
Abort:
  跳过 H3
  H6  burn_ephemeral / release_turn_table（失败只 WARN，继续收尾）
  GDN return_row（失败只 WARN）
  set_ctx_after_turn
  N4（失败只 WARN，跳过 trim）
```

`complete()` 只保留 `commit_turn` / `set_img_spans`，然后一次
`Release(TurnEnd)`；`abandon_active()` 只保留墙钟 EWMA，然后一次
`Release(Abort)`。H3/H6 的 FIXME 已清零。

### 9.3 状态快照域收编

- `spec::snap_ensure_slot` / `snap_ensure_resident` 现在都是
  `store_hook` 的**薄包装**：只负责取 `StoreOutcome.state_slot`；
- `snap_offload` / `snap_onload` 仍是执行定义（在 `spec.rs`），但生产直呼
  只在 `running.rs` 的 `store_state_slot` / `store_state_resident` 内；
- `capture_gdn_snap` 的「选槽」也走 `StateAcquire::Slot`，因此实际收编
  的是 **4 个**状态点（原审计的 3 个 `snap_*` + capture 的选槽）。

### 9.4 验证

- `cargo test -p owl-engine --lib -- --test-threads=1`：**159 passed / 0 failed**
  （新增 `state_hook_slot_offload_and_resident_roundtrip`）。
- `OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate`：
  **6 passed / 0 failed**。
- CPU offload probe：**1 passed**，H4 回灌 2 块/1 命令，canary 0。
- DFlash2 / MTP 27B 恒等门：各 **1 passed**，canary 0。
- `cargo check -p server`：通过。

**已知预存失败（与本刀无关）**：`cpu_mock_state_snapshot_probe` 在
`snap_max=1 + churn` 断言处失败（宿主 0 条）。在**主工作树基线**
（Phase 3 前，`dc5194b3`）复跑同样失败，故判定为存量测试/配置漂移，
不是状态钩子回归。本刀新增的 `state_hook_slot_offload_and_resident_roundtrip`
直接覆盖了 `StateAcquire::Slot` + `Resident` 两条新路径。

### 9.5 剩余（Phase 3 时点）

- Phase 4 已在 §10 完成。

---

## 10. Phase 4 实施记录（2026-10-25）

### 10.1 `FixedAfter` 补账

`state.rs::FixedAfter` 新增两项：

```text
spec_snap   = spec_mode != Off && paged ? n_gdn × gdn_slot_elems × 4 : 0
replay_snap = query_replay && paged     ? n_gdn × gdn_slot_elems × 4 : 0
```

两项各自等于**一行 GDN 状态**（27B ≈ 151.9 MiB）。此前：

- `FixedAfter` 只算 `gdn_snap`（前缀快照池），漏掉 spec/replay；
- `snapshot_pool_bytes` 只算 `spec_snap`，漏掉 replay。

后果：`pool_cap` / `[ctx-max]` 虚高约 4,860 tok/份（27B），3090 档实际
ctx 上限被高估。现在 `pool_cap` 与 `snapshot_pool_bytes` 都按真分配扣账。

`fixed_after_matches_production_and_keeps_historical_total` 增加断言：
`spec_snap == gdn_snap`、`replay_snap == gdn_snap`、total 增量 = 2×一行。

### 10.2 N6 删除与 `Maintain::Pressure` 重定义

- **删除 pump 的 N6**：不再按 `free < max(2×reserve, 1GiB)` 每拍触发；
  固定池下沉不增加驱动 free，原逻辑只制造 churn。
- `Maintain::Pressure` 只在 `PoolExhausted` 后的 `relieve_pressure` 使用：
  1. 复用池排空（`drain_temp_pool`，真还驱动）；
  2. `trim_pools` 把已 free 缓存页还驱动；
  3. 按**PressureSignals + 低/高水位**算目标：`free < low ⇒ high − free`
     （`runtime.pressure_low_pct` / `pressure_high_pct`，cap 64）；宿主有位
     且设备上有快照时带一条 `snap_bytes`；
  4. 宿主腿低于独立低水位且盘有位时，先发 `Maintain::HostPressure { slots }`
     （只出 `Sink::Disk`，**跳过 GPU→Host**；目标补到独立高水位），再发
     `Maintain::Pressure` 做池内收缩。
- `StoreHook::pressure_with_snap` / `host_pressure` 是两个显式构造；
  `pressure(slots)` 仍不保留（pump 不再用，避免死代码）。
- `idle_compact=false`（缺省）时空转不预搬；显式 true 才按同一套水位触发
  `Maintain::Idle` / `HostPressure`。
- 每请求分域配额：`host_pressure_request_slots`（KV）/
  `host_pressure_request_snaps`（快照）；8 并发最坏总量 = 8× 各自配额。
- server actor 的注释已同步为“池排空 + trim + 压力/宿主收缩”。

### 10.3 Admission 判决（2026-11-18 收口）

- `scheduler::Admission::decide_slots` = 槽位/同会话/退避；
- store `plan_admission` = 容量/腾位计划（纯 dry-run）；
- store `commit_admission` = 按实际值落 Grant + admission + GDN 行；
- **2026-11-27 收口**：`admission_gate` 已删除。地板/工作集校验、冷会话淘
  汰、同会话零复用兜底与 Queue 超时全部收进 `scheduler::plan_admission_start`；
  pump 循环头只保留 `step_need → pool_housekeeping` 的保洁需求。
- `Admission::capacity` / `decide` 只保留为 `/debug` 诊断与测试对照，不再进入
  生产决策。`StoreHook::Capacity` 不再发 Grant。
- 原 H1 的两个 `FIXME(store-hook)` 已删除；`FIXME(store-hook)` 全局归零。

### 10.4 metrics

- `store_hook::label_tests::labels_are_stable` 钉住全部 9 个 label：
  `acquire.admit/grow/load/state.slot/state.resident`、
  `release.turn_end/abort`、`maintain.idle/pressure`。
- e2e 的“每个场景断言计数”未强制：metrics 是进程全局，并行/多场景会串扰；
  需要时在单测里串行读。当前以 label 稳定 + 单 hook 入口为门。

### 10.5 验证

- `cargo test -p owl-engine --lib -- --test-threads=1`：**160 passed / 0 failed**
  （新增 `labels_are_stable`）。
- `OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate`：
  **6 passed / 0 failed**。
- CPU offload probe：**1 passed**，H4 回灌 2 块/1 命令，canary 0。
- DFlash2 / MTP 27B 恒等门：各 **1 passed**，canary 0。
- `cargo check -p server`：通过。
- 预存 `cpu_mock_state_snapshot_probe` 失败仍与本刀无关（主树基线同样失败，
  见 §9.4）。

### 10.6 剩余

- 无阻塞项；`FIXME(store-hook)` = 0。
- 可选后续：e2e `store.hook` 计数断言（串行 metrics 场景）、
  `cpu_mock_state_snapshot_probe` 存量修复独立案。

---

## 11. 2026-10-26 接管收尾：rebase 到 main

Phase 1–4 的 WIP 原先停在 `dc5194b3`（落后 main 12 个提交）。本轮已 rebase 到
`a23eae04`，只解两处冲突：

- `running.rs`：保留 main 的 `NeedWhy::Idle` 守卫，同时按 Phase 4 删除 pump N6；
- `docs/README.md`：同时保留 leave-gap 交接条目与本文“Phase 1–4 complete”。

rebase 后复验（2026-10-26）：

```text
cargo test -p owl-engine --lib -- --test-threads=1     168 passed / 0 failed
cargo test -p owl-store  --lib -- --test-threads=1     136 passed / 0 failed
OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate
                                                        6 passed / 0 failed
OWL_CPU_MOCK=1 OWL_OFFLOAD_PROBE=1 OWL_E2E_ONLY=cpu_mock_offload_probe
                                                        1 passed（H4 回灌 2 块/1 命令）
OWL_E2E_ONLY=gpu_image_evict_gate                       1 passed
OWL_E2E_ONLY=gpu_image_evict_spec_identity_gate         1 passed
OWL_E2E_ONLY=gpu_spec_identity_gate                     1 passed（DFlash2/0.8B）
cargo check -p server                                   passed
```

**未复验**：27B DFlash2 / MTP 恒等门。当前 3090 卡被其他进程占用（约
13.7 GiB/卡），无法给 27B 双卡/单卡测试留出足够余量；Phase 4 时点曾各
1 passed。待卡空闲后补跑。

`FIXME(store-hook)` 仍为 0；生产面直呼 `plan_need` / `plan_onload` / `snap_*`
已收口到 `store_hook`，`coverage.rs` 的 `plan_*` 保持显式 diag-only。


---

## 11. 2026-11-27 收尾：单入口 / Disk I/O 去结构 / 跨域腾位

### 11.1 准入单入口

- 删除 `RunningEngine::admission_gate`；`scheduler::plan_admission_start` 成为
  唯一准入判决入口。
- 顺序改为 **先下沉、再驱逐**：`EvictThen` 先走 `store_hook` 搬块；搬完仍不足
  才按 session LRU 淘汰冷会话。旧顺序会把本可下沉的整条前缀直接丢掉。
- 同会话零复用（210k 换任务）与 Queue 超时仍在这一处判；`Reject { code, reason }`
  把稳定错误码（`no_memory` / `evict_timeout` / `queue_timeout`）交给调度器。
- `admit_wait` 只用于计时/超时，不再作为“跳过准入重判”的闸（旧 `admit_blocked`
  在删除 gate 后会让 Queue 的 turn 永远不再被重判）。
- 准入 `ctx_tokens` 只算 `prompt 新增 + min(max_new, 2048) + depth`；完整
  `max_new` 仍由 `reserved_slots` 单独校验，避免 160k 会话把整链下沉。

### 11.2 Disk I/O 去结构

- `DiskIo { pending_unlinks }` 已删除；待删文件队列独立为
  `disk_runtime::PendingUnlinks`。
- `spill_kv` / `spill_snap` / `fill_*` / `write_chain_index` 全部改为无状态
  自由函数，调用方显式传 `&mut StoreCore`（`spill_snap` 还显式传 `&mut PendingUnlinks`）。
- `owl-store` 仍只出计划/记账；引擎是唯一执行面。

### 11.3 盘池跨域腾位（P3 第一刀；2026-12-01 语义反转）

- 共享盘池被 KV 占满时，KV 溢写可逐冷 GDN 快照
  （`store.disk.cross_evict.snap`），但**快照溢写不再逐 KV**：KV 是跨重启
  恢复的唯一内容，快照只是可重算加速面（用户裁决 2026-12-01）。
- 新门 `snapshot_spill_does_not_evict_kv_when_disk_full`：盘池先用 KV 填满，
  再写 0x5AAA 大快照，断言快照留在宿主、KV 数量一个不变。
- 当前保护面 = 活跃 session；关停刷盘另有 `protect_sessions + protect_chain
  + protect_snaps` 三重保护（见 `checkpoint.rs`）。
- **2026-11-27 ABA 收口**：`StateStore::session_persistent_snap_at` 按状态账
  取最深 Durable 快照（含 History），`reconcile_idle_session_pairs` 优先用它；
  `displace_snap_for_admit` 在快照准入/槽位兜底时先 `snap_offload` 到宿主，
  失败才真丢；`idle_session_snap_anchors` 保护每个空闲会话最后一个 Durable
  快照（上限 `snap_capacity - 1`）。
- **3×200K 过度删除修复**：`evict_cold_sessions_for_admission` 的
  `want_free` 旧口径 `free + need_pages` 把 free 算了两遍，导致最早会话被
  尾删到只剩 1 块；改为 `need_pages.min(total)`（绝对空闲目标）。
  `evict_session_pair` 同时改为有持久锚点时只丢 `at` 之后的部分。
  另外 `evict_cold_sessions` 只削**设备尾**（宿主块尾删不增加 slots_free，
  链尾在宿主则跳过）。修复后 3×200K A3 `cached=199040/199101`（HIT，3.50s），
  不再 32。242K ABA（A→A 追问→B→A 追问）已从 A3 MISS 修到
  **A3 cached=242272 / 3.15s**。真机探针 =
  `apps/server/tests/aba_prefix_probe.py`。

### 11.4 回归

```text
cargo check -p owl-engine --tests                         PASS
cargo test -p owl-engine --lib evict                      23/23 PASS
cargo test -p owl-engine --lib prefix                     14/14 PASS
cargo test -p owl-engine --lib graceful_shutdown           2/2 PASS
cargo test -p owl-engine --lib disk                        10/10 PASS
OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate  7/7 PASS
python3 apps/server/tests/aba_prefix_probe.py --prompt-words 140000  # 242K A3 HIT 242272
```

`disk_chain_index_enables_cross_restart_reuse` 与两条 admission 门已按
“最近会话前缀保护 / 先下沉后驱逐”的新语义更新（2026-12-02 又按实际
KV 块 ≈4.8MiB 调大测试宿主/盘预算，避免按 384KiB 旧假设得到 disk=0）：
- 单会话整链被 `latest_block_hashes` 保护时不再下沉 ⇒ 测试先切到无整块历史的
  第二会话；
- admission 会先把冷会话可动块下沉宿主，池不必等到满；门改为验“无不可动面 +
  新 turn 准入 + 同步驱逐 canary 0”。

### 11.5 剩余

- `Store` 的 `sessions`/`core`/`mtp_blocks` 字段保持私有；`plan_prefix_reuse`、image leave-gap 重绑尚未搬进 Store。
- `store_state_slot` 的 TTFT 保护仍可直接丢设备快照（预填首 token 预算紧且无
  预热宿主块时）；这是显式取舍，不是静默旁路。
- 盘池跨域未做最近会话 tail/persistent 快照点名保护。

---

## 12. 2026-11-28 结构修复：请求作用域保护 + 可执行 EvictThen

> 本文 §11.4 的 `latest_block_hashes` 全链保护已被本节替换；183K 自锁现场
> 见同日 `server` 日志与 `crates/engine/src/tests.rs` 两条 stale-prefix 门。

### 12.1 病根（不是某个候选函数）

现场账：

```text
session history     183005 tok / 5718 KV blocks
admission cache     2.96 GiB（refs==1，全部算“可驱逐”）
session_held        0
plan short          2247 页
latest_block_hashes 保护该会话整条 5718 块链
evict_cold_sessions 把 queued session 当 busy 排除
=> 字节账说能腾，plan_need 实际 0 票，准入每拍重试
```

三个不变量同时失守：

1. **容量账 ≠ 执行候选**：`evictable_bytes` 是 `refs==1` 的字节账，
   `plan_need` 还要过保护面/链完整性/宿主余位；两者不是同一集合。
2. **保护面没有请求作用域**：`latest_block_hashes()` 保护“最近会话整链”，
   单会话时正好把申请者自己的 stale tail 钉死。
3. **无进展不留终局**：`EvictThen` 的 `deny` 被 `pool_housekeeping` 吞成
   `Ok(Applied::default())`，准入看到“没搬”却继续下一拍。

### 12.2 新契约

#### A. `plan_admission` 接受 `&Protected`

`StoreCore::plan_admission` / `SessionBank::plan_admission` 多一个 `protect` 参数。
`EvictThen` 不再只看 `evictable_bytes()`：`executable_evict_then()` 用**同一份**
`Protected` 跑一次 `plan_need`；`deny != None` 或回收单为空 ⇒ 直接
`Reject`/`Queue`，绝不输出一个搬不动的 `EvictThen`。

#### B. 保护面 = 请求作用域

`RunningEngine::admission_protect(turn)`：

- 活跃 turn 的会话链；
- **本次 queued turn 实际 `match_prefix_tagged` 命中的前缀**（不是 `cached`
  估值，也不是整条历史）；
- 显式快照锚点。

`pool_housekeeping` 不再使用 `latest_block_hashes()` 的整条最近会话链。
排队请求的旧链尾部 = stale tail，允许被本次请求回收。

`StoreHook::capacity_scoped(need, protect)` 把 dry-run 的同一份保护面交给
执行臂；`pool_housekeeping_scoped` 不再重算成另一份。

#### C. 无活跃 turn 不留队

单线程引擎里，能释放容量的未来事件只有 active turn 结束。`active.is_empty()`
时 `Queue`/`EvictThen` 的下一拍与这一拍账相同 ⇒ `plan_admission_start` 直接
`Reject(no_memory)`，不再等客户端超时。

### 12.3 门

```text
cargo test -p owl-store --lib evict_then_is_rejected_when_all_candidates_are_protected
cargo test -p owl-engine --lib admission_evicts_same_session_stale_prefix \
  -- --test-threads=1
OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate -- --test-threads=1
cargo test -p owl-engine --lib -- --test-threads=1   # 268/268
```

### 12.4 剩余

- `cached` 仍是提交时估值；`reserved_slots` 以它为准，若估值偏大仍可能
  在 `ensure_start_chain` 撞真实缺口（不是本次自锁；后续应把 `ReuseFace`
  的 matched blocks 作为准入预算真源）。
- `latest_tail_snap` / `latest_persistent_snap` 仍用于快照保护；KV 面已不再
  使用全链保护。

---

## 13. 2026-11-28 TTFT 收口：gapped 链跨 turn 复用 + Idle pin

### 13.1 现场

200K 会话、`cached≈198K` 的 GUI agent 请求：

```text
ttft      ≈ 8.4–9.4s
prefill   ≈ 2.8–4.1s
gap       ≈ 5.5s（started_ms 之前）
```

`/debug/vram` 同时出现：

```text
faces.grants: load 6392 slots + temp 6392
kvmem: matched=3316 m_raw=3265
```

即：大量时间花在**首 token 前的前缀加载**，不是 prefill 计算。

### 13.2 根因

图像滑窗走 `leave-gap` 后：

- `s.local_chain = true`，块表/身份是 gapped 链；
- `release_turn_table` 在 turn 末释放 `block_table` 并 `chain.reset()`；
- 下一轮 `session_local_hit()` 要求 `block_table` 非空 ⇒ 返回 None；
- 退回共享树时命中面只到删点（`matched=3316`，约 104K token）；
- 后缀 116K 每轮重新 prefill，同时把命中面当成 host/disk 回灌。

旧代码的 `latest_block_hashes` 全链 pin 掩盖了其中一部分，但它是准入
自锁的根因（§12），不能直接恢复。

### 13.3 修复

1. **gapped 链从 hashes 重建**（`sched/scheduler.rs::plan_prefix_reuse`）：
   `block_table` 已释放时，用保留的 `s.block_hashes` + store 层账
   (`carrier_of`) 重建 `ChainHit`；位置/图像指纹仍逐块复核。
   实测：`session-local 从 hashes 重建 blocks=6899`，
   `cached=220000`，`setup prep=3.4ms`。
2. **Idle-only 最近会话 pin**（`running.rs::pool_housekeeping_scoped`）：
   `NeedWhy::Idle` 用最近会话整链 pin，避免空转整理把刚用完的 200K 前缀
   下沉/搬盘；**准入路径仍用 `admission_protect(turn)` 的实际复用前缀**，
   不使用全链 pin，零复用自锁不会回归。
3. **FI 哑输出每次现分配**（`engine.rs::fi_plan_out_on` /
   `launch_fi_plan_sync`）：按 face 指针缓存会在图重捕后复用旧账本块，
   触发 `flashinfer_fi_plan_sync: 槽 0 的块不在本账本`；改为每次 alloc +
   launch 后 free，同 COMPUTE 流保序。§14 已删除缓存字段本身。
4. **终态 usage.cached 精确覆盖**（`apps/server/src/service/chat.rs`）：
   gapped/leave-gap 轮 `Accepted` 估值常为 0；Completed 时直接用
   `TurnStats.cached_tokens` 覆盖（不是只取 max），客户端不再把 220K
   命中的 TTFT 误报成 cached=0。
5. 新增 info 级分解：
   ```text
   [ttft] turn N setup: prep=... ensure=...
   [ttft] turn N end: tail=... total_setup_release=...
   ```

### 13.4 验证

- `cargo test -p owl-engine --lib -- --test-threads=1` 268/268
- `cargo test -p owl-store --lib` 221/221
- `OWL_CPU_MOCK=1 ... store_admission_gate` 7/7
- 真机 220K（干净盘池冷预热后）：

  ```text
  turn 5: ttft=801ms  prefill=249ms/7tok  cache=220768/220775 (100.0%)
          setup prep=3.65ms ensure=53µs  matched=6899
  turn 6: ttft=403ms  prefill=191ms/7tok  cache=220768/220775 (100.0%)
          setup prep=3.71ms ensure=52µs  matched=6899
  ```

  不再出现 `回灌 6899 块 / 3.57GiB`、`matched=3316`、`fi.plan.sync` 500。

操作备注：旧 `.local/owl-disk-pool-3080.int8-v2-token-major` 存在跨重启
宿主/盘副本缺失（`宿主副本缺失`、`不在宿主层`），已备份为
`.bak-20261128-ttft`，服务从干净盘池启动。

---

## 14. 2026-11-28 N4 源侧归还：短轮 / 图捕获 / peer 竞技场

### 14.1 现场

短轮（`max_tokens=1`）或 DFlash2 spec 轮收尾，N4 每轮仍点名：

```text
turn 2: marlin_gemm_w4a16_bf16 ×10 / 819200B
        owl_dflash_select_bf16 ×1 / 7196B
turn 4: owl_image_scatter_f16 ×1 / 27033600B
        vlm.merged.peer ×1 / 27033600B
```

这些块都能被 `n4_force_release` 结清，但来源方没有主动归还；其中
`marlin`/`select` 是 **peer rank 的 scoped 竞技场**被 `r1?` 丢弃，
`vlm` 是 `VlmPrepared` 没有 Drop 的 turn 域根块，`concat` 是延迟 encode
根块在短轮跨过了下一次 `pump`。

### 14.2 修复

1. **捕获窗归属 = System**（`handle.rs::birth_owner`）：
   懒捕获发生在 turn 内时，窗内块仍沿用 `Turn(t)`，N4 会把图输出当临时块
   并强制释放；窗内块 = `Graph` 类 = `System` 归属，生命周期归
   `graph_destroy`。
2. **DFlash2 tap 根块**：
   - 正常 turn 终局在 N4 前 `drain_pending_dflash_all()`（补 encode，
     保住跨 turn 草稿 KV）；
   - 中断路径 `discard_pending_dflash_all()`；
   - `propose` 的 `seed_hidden` 只给 MTP（DFlash2 不消费），DFlash2 的
     `[1, hidden]` 末行窄块当场 free。
3. **peer scoped 竞技场**（`exec/draft.rs`）：
   `join2` 的 peer 结果 `(root, arena)` 不再只 `r1?` 丢弃；当场 free
   peer root + arena，主 rank 的 `(root, arena)` 仍按原路释放。
4. **VLM merged**（`exec/turn_end.rs`）：
   `VlmPrepared` 无 Drop，turn 终局逐 rank free `merged` 根 + 竞技场；
   必须在 `store_hook(TurnEnd)` 之前，避免 N4 先看到。
5. **全图族 eager 输出**（`graph_fleet.rs::release_eager_outputs`）：
   turn 收尾从只交还 `session` 扩到 verify/fold/propose/batch/dflash/
   dflash_select；捕获图 no-op。
6. `fi_plan_out` 的 `HashMap` 字段删除（现已每次 alloc + free，不再缓存）。
7. `usage.cached` 在 Completed 用 `TurnStats.cached_tokens` **精确覆盖**
   （不是只取 max）。

### 14.3 验证

```text
cargo test -p owl-engine --lib -- --test-threads=1   268/268
cargo test -p owl-store --lib                        221/221
OWL_CPU_MOCK=1 ... store_admission_gate               7/7
cargo test -p owl-store --test snap_state               5/5
```

真机（8135，3080 TP2）：

```text
短 54 tok / max1        → 无 N4
短 56 tok / max16 spec  → 无 N4；spec rounds=12
1 图 944 tok / max1     → 无 N4；vlm-cost direct copy
220K 冷启动             → 164.5s（一次性），N4 2 块 VLM 旧代码
220K warm follow-up     → 1.33s wall；ttft=295ms；cached=220768/220775
```

剩余：

- 冷 220K 首次 prefill 仍 ~164s；warm TTFT 已 295ms；
- 盘池有数千块“孤儿内容”告警（保留，配额由 LRU 回收）；
- Store 访问器收口（380 处 `bank.*`）仍未完成。

### 14.4 诊断口径澄清

无请求的新进程 `/debug/vram` 即出现：

```text
handle.open_window_blocks = 605
handle.window_unclosed = 0
```

`open_window_blocks` 的实现是 **捕获窗 id + `Ctx.graphs` 待销毁归还 id** 之和，
不是“未关闭窗”计数。`graph_begin/end` 逐笔配对（boot 日志实测 depth 0），
605 = 两 rank 图租约的一部分（`graph_destroy` 时统一补 free）。之前把它误读为
window 残留；已补注释，不是泄漏。

### 14.5 手工门（2026-11-28 晚）

#### ABA 80k words（可容纳两会话）

```text
A1: prompt=138507 cached=32     wall=84.13s
A2: prompt=138529 cached=138496 wall=1.28s
B1: prompt=138534 cached=32     wall=84.83s
A3: prompt=138549 cached=138496 wall=0.53s
A3 HIT (cached=138496/138549, 门限=69274)
```

#### 前缀复用 / 追问门

`prefix_reuse_probe.py --spec auto`：

```text
T1 prompt=88 cached=32
T2 prompt=287 cached=224
T3 prompt=287 cached=224
T4 prompt=1737 cached=32
T5 prompt=1737 cached=1728
G4 全绿（spec-on/content 级）
```

#### ABA 242k words（单槽容量压力）：已过

干净盘池后先做 A1/A2，B 准入时实现 **idle 前缀下沉**：

```text
[store] 准入兜底:idle 前缀下沉 session=0x6323... 腾 7571 页（free 2647→10218）
```

官方探针：

```text
A1: prompt=242280 cached=242272 wall=0.35s   # 盘上前缀已命中
A2: prompt=242302 cached=242272 wall=0.31s
B1: prompt=242368 cached=77856  wall=146.80s
A3: prompt=242322 cached=242272 wall=2.46s
A3 HIT (cached=242272/242322, 门限=121161)
elapsed=150.08s
```

实现：

1. `evict_cold_sessions_for_admission` 先选 idle LRU 会话，走
   `offload_idle_session_prefix`：用 `s.block_hashes` +
   `plan_kv_offload_blocks` 把设备块搬到宿主，保留 session/block_hashes/
   GDN 快照；失败才退回旧淘汰臂。
2. `plan_prefix_reuse` 的 session-local 从 hashes 重建时，**Host 不再 break**：
   设备块给真槽，Host 给 `None`，由既有 `pending_loads` 回灌。
   Disk 仍不承诺（旧盘池副本可能缺失）。

这样 B 能跑，A3 从宿主回灌，cached 242272。

盘池当前已从干净状态重建盘池当前已从干净状态重建；旧 21G 盘池备份在
`.local/owl-disk-pool-3080.int8-v2-token-major.bak-20261128-manual`。


### 14.6 三级缓存回归：盘命中已实测

同一盘池、唯一 51,764-token prompt：

```text
冷（盘无该前缀）: wall=25.89s cached=32
重启后同 prompt:  wall=1.29s  cached=51744/51764 (100%)
```

回灌分相：

```text
回灌 1617 块 / 837 MiB
盘→宿主 86 ms (10.24 GB/s)
plan 1 ms
宿主→设备 796 ms (1.10 GB/s)
合计 882 ms
```

因此默认路径 = **GPU → Host → Disk，三级都未命中才 prefill**。
`164.5s / 220K` 发生在“盘池被移走后的空盘池”条件，不是默认持久缓存行为。


---

## 15. Store 边界收口 + 盘池治理（2026-11-28）

### 15.1 Store 访问器

删除：

```text
sessions / sessions_mut / mtp_blocks / mtp_blocks_mut / core（历史旧访问器已删除）
```

engine 生产与测试全部改走 `Store::*` 语义方法；读写账、
快照、索引、准入 Grant、磁盘计划都在 Store 门面内。

`StoreCore` 不暴露底层字段访问器，`disk_runtime` 的 fill/spill 改为
`&mut Store`，文件 I/O 仍在 engine 的 `disk_io`；Store 只做
plan/commit，不持有文件句柄、不做文件 I/O。

### 15.2 孤儿回收

boot 索引重建后：

- 盘用 ≤ 预算：孤儿保留 + INFO；
- 盘用 > 预算：按 mtime 从最老回收直到 ≤ 90% 预算。

实测一次回收 `5835 块 / 6040 MiB`，盘用从 26519 → 20479 MiB。

### 15.3 宿主副本缺失

`note_host_drop_missing` 不再每批 WARN：

- 普通批次 INFO，计数保留在 `/debug/vram.host_drop_missing`；
- 累计跨 1024 的整数倍才 WARN；
- Idle 拍先 `reconcile_host_presence`，清掉无 Host/Disk 内容的幽灵条目。

### 15.4 验证

```text
cargo test -p owl-engine --lib -- --test-threads=1   269/269 PASS
cargo test -p owl-store --lib                        221/221 PASS
```

### 15.5 Store clean code 第四刀（2026-11-29）

删除 engine/store 之间的三把原始 split-borrow 后门：

```text
Store::with_session_core
Store::with_session_core_mtp
Store::with_session_mtp
```

改为三个语义口：

```text
Store::session_prefix_hit(...) -> SessionPrefixHit
Store::commit_session_prefix(...)
Store::commit_image_gap(ImageGapCommit)
```

- `session_prefix_hit` 只读：内容树命中 + session-local 命中 + gapped
  position/tag 逐块截断；不再把 `&mut StoreCore` / `&mut KvBlockStore` 借给 engine。
- `commit_session_prefix` 在 Store 内完成驻留块 incref、旧 target/MTP 表
  释放、`reopen_chain` 与新表/哈希/链尾写入。
- `commit_image_gap` 收走 leave-gap 删除后的会话重写；engine 只算
  `ImageGapCommit` 的值。
- `AgentSession::local_chain_hit` 下沉（原 engine 私有 helper），
  image leave-gap 与 prefix reuse 共用同一份 session-local 判据。
- MTP 链收进 `SessionStore`（`mtp_blocks: KvBlockStore` + `mtp_ring`，方法直接走块账房）。
- `Store::admission_mut()` 删除，测试旧路径改走
  `register_active_turn()`；`reopen_session_chain()` 删除。

回归：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
OWL_CPU_MOCK=1 cargo test -p owl-engine --test store_admission_gate  7/7 PASS
cargo test -p owl-store --test snap_state                5/5 PASS
cargo test -p owl-engine --lib prefix                  15/15 PASS
```

服务验证（3080 TP2 / 8135 / PID 见 `/tmp/owl-8135-store-clean.pid`）：

```text
health 200（13s 就绪）
同 prompt 两轮：cached 32 → 736/742
```

下一步（未开工）：`Store` 仍是大门面。按域拆 `sessions / snapshot /
kv / disk / admission`，让 engine 直接持有 `store.snapshot.*` /
`store.kv.*`，而不是继续在 `Store` 上追加 1:1 转发方法。

### 15.6 Store→Engine 记账 API 收口（2026-11-29）

原则：**engine 不再持有 `&mut AgentSession`，也不再直接改任何账字段。**
Store 是会话账/块表/链游标/快照布局的唯一写入口。

删除的 engine 可达口：

```text
Store::session_mut
Store::session_mut_opt
Store::release_table
Store::release_mtp_table
Store::set_mtp_table
Store::release_turn_grants
Store::return_state_row
Store::drop_snap_host
Store::drop_snap_account
Store::mtp_ring
```

替换成语义口：

```text
patch_block_slots              stage-in / offload 回滚
commit_block_table_prefix      coverage 视图 sink/in
truncate_session_tail          prune_branch + truncate_prefix 一次落账
commit_mtp_table               替换 MTP 表（先还旧表）
release_session_chains         失败回滚/重建的双链归还
advance_session_chain          chain 游标 + block_hashes 同屋推进
commit_turn_ledger             turn 收口 tokens/位置/图像/快照布局
commit_written_prefix          Abort 已写前缀落账
commit_session_positions       位置账（压实/测试）
```

生命周期收口：

- `Store::finish_turn` 现在是 Grant + admission + GDN 行的**唯一**归还口；
  `store_release` 不再提前 `release_turn_grants` / `return_state_row`；
- 快照整体丢弃统一走 `drop_snap_asset`（宿主 + 盘 + 状态账 + 盘路径回执），
  不再 `drop_snap_host + drop_snap_account` 两步各改一半；
- MTP 表替换统一走 `commit_mtp_table`，旧表先释放，失败恢复旧表；
- 尾删统一走 `truncate_session_tail`，只按树实际丢掉的块截会话账，
  杜绝“树没丢、账先截”。

验收：

```text
rg "session_mut" crates/engine/src          -> 0
rg "release_table|release_mtp_table" engine -> 0
rg "drop_snap_host|drop_snap_account" engine -> 0
cargo test -p owl-store --lib                221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1 269/269 PASS
OWL_CPU_MOCK=1 ... store_admission_gate      7/7 PASS
cargo test -p owl-store --test snap_state      5/5 PASS
cargo test -p owl-engine --lib prefix        15/15 PASS
```

服务验证（3080 TP2 / 8135 / PID 71488，日志
`/tmp/owl-8135-api-closed2.log`）：

```text
health 200（13s 就绪）
同 prompt 两轮：cached=736/742
```

剩余收口（未开工）：`Store` 仍是 1:1 转发大门面；下一步按
`sessions / snapshot / kv / disk / admission` 拆子结构，并让
`disk_runtime` 依赖 `DiskLedger` 而不是整个 `&mut Store`。

### 15.7 Store 文件拆分（2026-11-29）

行为不变，只拆文件：

```text
session.rs                 Store 组合根 + 生命周期状态机
session/protect.rs         保护面 / 冷会话排序
session/snap_layout.rs     跨会话+账本的快照布局
session/sessions.rs        SessionStore（SessionTable + MTP 块账房）
session/tests.rs           会话账测试
session/bank_tests.rs      Store 双链/生命周期测试
```

纪律（2026-12-22 收口后）：

- 子域字段公开（`Store::{sessions,core}` / `StoreCore::{kv_blocks,snapshot,disk,gate}`），
  调用方直接访问子域，由持有状态的子域暴露方法；
- `Store` / `StoreCore` 只保留跨账域组合语义，不设纯转发 facade。

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
```

下一步仍是真正的对象拆分（`SessionStore / SnapshotStore / DiskStore`），
文件拆分只是把“大文件”降到可读范围。

### 15.8 第一个真正子结构：SessionStore（2026-11-29）

`Store` 不再直接拥有 `SessionTable + MTP 块账房`：

```text
Store
├── sessions: SessionStore
│   ├── table: SessionTable
│   └── mtp_blocks: KvBlockStore + mtp_ring
└── core: StoreCore
```

`SessionStore` 负责：

- 会话表读写/迭代/LRU/前缀匹配投影；
- MTP 增长/替换/归还；
- 与会话账同屋的原子操作入口（`ensure_mtp_for_len` /
  `commit_mtp_table`）。

`Store` 只保留组合与跨域复合操作。engine 仍无法拿到
`&mut SessionStore`；字段私有，语义口不变。

文件：

```text
session/sessions.rs   155 行
session.rs           1867 行（从 1881 再降）
```

验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
OWL_CPU_MOCK=1 ... store_admission_gate                7/7 PASS
cargo test -p owl-store --test snap_state                5/5 PASS
```

服务验证（3080 TP2 / 8135 / PID 133161，日志
`/tmp/owl-8135-session-store.log`）：

```text
health 200（26s 就绪）
同 prompt 两轮：cached=736/742
```

下一步：把 `StateStore + snap_host + snap_disk + layouts` 收成
`SnapshotStore`，再把 `disk` 从 `StoreCore` 收成 `DiskStore`。

### 15.9 第二个真正子结构：SnapshotStore（2026-11-29）

`StoreCore` 不再散持 6 个快照字段，改成一个从属账房：

```text
StoreCore
├── kv_blocks: KvBlockStore
├── snapshot: SnapshotStore
│   ├── state: StateStore
│   ├── host: HostTier<SnapKey>
│   ├── disk: Option<DiskTier<SnapKey>>
│   ├── layout / layout_peer
│   └── bytes
├── disk: Option<DiskTier<ChainHash>>
├── index / ledger / policy / admission / reservations / budget / evict
├── world
└── plan
```

边界：

- `StoreCore` 仍是跨域组合根；子域字段公开，调用方直接访问；
- `SnapshotStore` 持有 `state: StateStore` + `host: HostTier`（均公开）与布局/字节；
  纯状态/宿主方法直接调用 `snapshot.state.*` / `snapshot.host.*`；
- 需要 `kv_blocks/world/evict/disk` 的跨域搬运计划仍留 `StoreCore`；
- 测试契约不变。

文件：

```text
store_core/snapshot.rs   350 行（35 个快照语义方法）
store_core.rs            415 行
store_core/state.rs      706 行（StoreCore 委托 + 跨域搬运计划）
store_core/disk.rs       712 行
```

验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
```

服务验证（3080 TP2 / 8135 / PID 257050，日志
`/tmp/owl-8135-snapshot-methods.log`）：

```text
health 200（28s 就绪）
同 prompt 两轮：cached=736/742
```

下一步：把 `store_core/state.rs` 剩余需要 `kv_blocks/world/evict` 的搬运计划收进
`SnapshotStore` 的显式参数接口（或留 `StoreCore` 作为跨域编排），然后做
`DiskStore`（KV 盘 + 快照盘 + shared budget）。

### 15.10 第三个真正子结构：DiskStore（2026-11-29）

`StoreCore` 不再分别持有 KV 盘层和快照盘层：

```text
StoreCore
├── kv_blocks
├── snapshot: SnapshotStore   // 已无 disk 字段
├── disk: DiskStore
│   ├── kv: Option<DiskTier<ChainHash>>
│   └── snap: Option<DiskTier<SnapKey>>
└── ...
```

边界：

- `DiskStore` 拥有两域盘层；共享预算仍在 `DiskTier` 内部的
  `SharedTierBudget`，不在 `StoreCore` 另记一份；
- `SnapshotStore` 不再持盘层；
- `drop_snap_asset` / 重键 / 捕获幽灵清理回到 `StoreCore`，因为它们需要
  同时看 `SnapshotStore` 与 `DiskStore`；
- 纯盘层访问/计划/记账方法已迁到 `impl DiskStore`（30 个）；
  `attach` / `adopt` / `adopt_boot` 也已下沉为 `DiskStore` 入口；
  `store_core/disk.rs` 只留跨域编排和需要 `StateStore` 的方法。

文件：

```text
store_core/disk_store.rs  317 行（30 个盘层方法 + attach/adopt）
store_core/snapshot.rs    237 行
store_core/state.rs       789 行
store_core/disk.rs        628 行（StoreCore 编排 + 盘层委托）
```

验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
```

服务验证（3080 TP2 / 8135 / PID 343141，日志
`/tmp/owl-8135-disk-attach.log`）：

```text
health 200（18s 就绪）
同 prompt 两轮：cached=736/742
```

下一步：处理 `AdmissionStore`（policy + admission + reservations +
budget + evict），把 `StoreCore` 的准入状态机收成一个子结构。

### 15.11 第四个子结构：AdmissionStore（2026-11-29）

`StoreCore` 不再散持准入状态机：

```text
StoreCore
├── kv_blocks
├── snapshot: SnapshotStore
├── disk: DiskStore
├── gate: AdmissionStore
│   ├── policy
│   ├── admission
│   ├── reservations
│   ├── budget
│   ├── evict
│   └── bulk_drop_when_tier_full
├── index / ledger
├── world
└── plan
```

边界：

- `AdmissionStore` 拥有准入策略、活跃 turn 账、Grant 票账、卡级预算、
  驱逐策略和整枝塌缩开关；
- 纯票账/准入账方法已迁入 `impl AdmissionStore`（9 个）：
  `register_active_turn`、`reserve_direct`、`consume_capacity`、
  `release_grant`、`release_turn_grants`、`reserved_slots`、
  `reserved_bytes`、`in_flight_turns`、`evictable_bytes`；
- `plan_admission` / `commit_admission` / `finish_turn` 仍留 `StoreCore`，
  因为它们需要 `KvBlockStore`、`SnapshotStore` 或磁盘余量；
- engine 仍只走 `Store` 语义口。

文件：

```text
store_core/admission_store.rs  119 行
store_core/admin.rs            517 行
store_core.rs                  407 行
```

验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
```

服务验证（3080 TP2 / 8135 / PID 358702，日志
`/tmp/owl-8135-admission-store.log`）：

```text
health 200（21s 就绪）
同 prompt 两轮：cached=736/742
```

### 15.12 Disk I/O 窄接口：DiskLedger（2026-11-29）

`engine::mem::disk_runtime` 不再接收整个 `&mut Store`：

```text
before: fn spill_kv(store: &mut Store, ...)
after:  fn spill_kv(store: &mut impl DiskLedger, ...)
```

`DiskLedger` 只暴露盘层 I/O 真正需要的面：

```text
KV 盘 / 快照盘：contains / block_bytes / budget / used / root / live_paths
                 plan_* / commit_* / touch
宿主：host_contains / block / take / put / fill / relief_blocks
快照宿主：snap_host_contains / take / put
层账：set_snap_tier
身份：tail_hash_tagged
```

实现：

```text
impl DiskLedger for Store
```

于是 `disk_runtime` 的依赖面从 225 个 Store 方法收窄到约 40 个盘层/宿主方法；
它不能再看会话表、准入账、快照语义账或执行 I/O 之外的状态。

文件：

```text
crates/store/src/disk_ledger.rs  255 行（trait + Store 实现）
```

验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
```

服务验证（3080 TP2 / 8135 / PID 377456，日志
`/tmp/owl-8135-disk-ledger.log`）：

```text
health 200（26s 就绪）
同 prompt 两轮：cached=736/742
```

### 15.13 收官快照（2026-11-29）

对象拆分收尾后的状态：

```text
Store
├── sessions: SessionStore       (SessionTable + mtp_blocks: KvBlockStore + mtp_ring)
└── core: StoreCore
    ├── kv_blocks: KvBlockStore
    ├── snapshot: SnapshotStore  (state + host + layouts + bytes)
    ├── disk: DiskStore          (kv + snap)
    ├── gate: AdmissionStore     (policy + admission + reservations + budget + evict)
    ├── index / ledger / world / plan
```

engine 边界：

```text
engine → Store → 复合生命周期/语义口
engine::mem::disk_runtime → &mut impl DiskLedger（约 40 个盘层/宿主方法）
engine 不再拿 &mut AgentSession / KvBlockStore / StoreCore / 盘层内部账
```

提交：

```text
d34e0087 refactor(store,engine): split store ledgers and converge accounting APIs
2bce6b6a fix(server,iface): finalize cached usage and own capture-window blocks by System
9d026a43 refactor(store): extract AdmissionStore from StoreCore
a4ec6ce7 refactor(store,engine): narrow disk I/O to DiskLedger
```

最终验证：

```text
cargo test -p owl-store --lib                         221/221 PASS
cargo test -p owl-engine --lib -- --test-threads=1     269/269 PASS
OWL_CPU_MOCK=1 ... store_admission_gate                7/7 PASS
cargo test -p owl-store --test snap_state                5/5 PASS
```

服务：`8135` / PID `377456` / `health=200` / `active=0`。

剩余工程债（不影响当前结构正确性）：

1. `Store` 仍有约 225 个公开方法，主要是 1:1 转发；
2. engine 仍统一经 `Store::*` 访问快照/盘/准入，尚未直接使用
   `store.snapshot.*` / `store.disk.*` / `store.gate.*`；
3. 后续可逐步删转发方法，让 `Store` 只保留组合根与跨域生命周期。


---

## 2026-12-01 增量：Recall 成为第四钩子

- 新增 `StoreHook::Recall(RecallRequest { session, turn, snap, blocks })`：
  **同一 session** 的 GDN 快照与 KV 待回灌块一次召回；先快照、后 KV，
  任一个账域失败整体失败。
- 删除 `Acquire::Load`、`StateAcquire::Resident` 与
  `Engine::snap_ensure_resident`；`execute_begin` 已改为一次 `Recall`。
- 过期侧新增 `Memory::expire_session(session, ExpireScope)` 唯一入口；
  `evict_session_pair` / `evict_session_above_anchor` /
  `evict_queued_session_cache` 收成私有实现。
- 过期锚点取 `msg_snap` 与 `tail_snap` 中较新者
  (`Store::latest_reusable_snap_at`)，避免 155k Tail 被 80k History 截断。
- 未收口与已知边界见
  [`store.md` §37](store.md#37-会话生命周期-api-收口2026-12-01施工中)。
