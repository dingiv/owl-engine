# owl-store(状态存储)模块约束

> **来源**:`docs/devlog/memory/store.md`(立项卷,唯一权威;本文件只做落地约束的浓缩)。
> **code-master 标记**:本 crate 的约束写在这里与各文件头;行内偏离用 `// CMA:`。

## 这个 crate 是什么

引擎**状态(KV / 线性注意力状态 / 快照)的三层存储与召回**:GPU 池 → host pinned → 磁盘。
它回答三个问题:**东西在哪(repository view)**、**这一步该看到什么(selection)**、
**放不下时丢谁(eviction)** —— 不做前向计算、不认识模型层。

**它是账本 + 策略状态机，不是 I/O 层**：只出 `plan_*` 描述（要搬哪些块、
腾多少、丢谁），由 engine 执行真正的 DMA/文件读写，成功后 engine 把**实际结果**
回报给同一生命周期入口，由 store 内部 `commit_*` 改账（engine 不直接调用 `commit_*`
修改 store 状态）。没有 open/commit/abort 事务，没有回滚日志。

> **容量/预算/规划唯一所有权（2026-12-22 用户裁决，硬边界）**
> - **store 管全部容量与规划**：boot 池容量/上限、显存预算、准入 floor/ctx/reserved/alloc、
>   复用面/cap/lazy 策略、快照槽位/布局预算、victim/淘汰顺序/保护面、放不下时移/丢什么、
>   从哪层到哪层/移多少、GDN/MTP/草稿池/磁盘配额与维护策略——全部在 store 内计算并决策。
> - **engine 不算容量、不编排策略、不主动改 store**：engine 只上报事实（实测设备/模型/配置/
>   请求/位置/图像等）、提出生命周期钩子、执行物理 I/O（DMA/swap/文件/图发射）、回报实际结果。
>   store 在钩子内回答"够不够；不够时下一步移什么、去哪、多少、谁走"；engine 不得直接调用
>   `commit_*` / `attach_*` / `set_*` / `plan_*` 等碎接口拼装或修改 store 状态。
> - **不得公开裸容量算式/预算拼装件**：`auto_pool_tokens` / `pool_cap` / `pool_fixed_terms` /
>   `PoolTokenTerms` / `PoolFixedTerms` / `BudgetInputs` 之类只能作为 store 内部实现或
>   粗粒度 boot 规划钩子的内部细节，不得作为公开 API 让 engine 自己算/拼。
> - **boot 也一样**：engine 上报不可变事实 → store 纯 boot 规划入口返回容量/页数/预算计划
>   （或拒绝）→ engine 仅按计划做物理分配并回报实际几何 → store 开账/校验。
> - 只要某个函数/类型是在帮 engine 计算容量、预算、上限、victim、重试或多个 plan/commit 步骤，
>   它就不属于 `owl_store` 的公开面。详见 `docs/arch/store-收口与统一交互链路-设计.md` §0。

## 结构(裁决②:两域独立 + 一层关系)

```
StoreCore(store 组合核心)  身份映射 · 召回语义(Exact / ContextOnly)· 换出单合并 · 报告口径
├─ KvStore       attention KV 块账房 = 槽池(SlotPool)+ 内容身份前缀树(PrefixTree)
│                (迁自 BlockManager/PrefixCache 的 host 账;设备叶子仍归 engine)
└─ StateStore    GDN 快照与行账(snap 身份 = 块边界内容身份)
公共: tier(三层账/预算) · policy(驱逐与准入策略对象) · host(宿主承载) · plan(纯描述)
      · pool_budget(池容量/逐 token/固定项纯算式，2026-11-18)
```

**分支账已删除（2026-12-03 D1）**：B0–B5 的 `BranchId` / `BranchState` /
`KvStore.branch_leaf` / `SnapHolder::Branch` 全部移除。生命周期回到
**会话级 `Session` holder**；KV 尾归属只由内容树与 `owners`（诊断）表达。
原因：引擎对分支账零引用，但 `sync_active_branch` 仍在每请求/每次推进链的
热路径上克隆历史；B6 已撤回公开 `session`/`branch`，内容路由由前缀树自然分叉。

### 模块布局（2026-12-22 按域分文件夹，顶层只留 lib.rs）

`src/` 顶层只有 `lib.rs`（模块声明 + 根导出）；每个领域一个文件夹、入口统一
写 `mod.rs`，实现细节继续封装在领域内的子模块。外部只经 `lib.rs` 根导出或
`Store`/`StoreCore` 公共方法访问：

```text
src/lib.rs            crate 唯一门面（mod 声明 + 根导出）
src/utils/            基础类型与只读报告
  error.rs            StoreError / StoreResult
  id.rs               ChainHash / SnapKey / PrefixId
  report.rs           StoreReport / EventBook 等报告 DTO 与 StoreCore 实现
src/pool/             存储池组合根（原 store + state 池侧）
  mod.rs              Store / StoreCore + 跨域组合
  boot.rs / facts.rs  装配与只读事实
  plan.rs             MemoryPlan 显存计划
  snapshot.rs         SnapshotStore（快照宿主/布局/盘侧账）
  snapshot_ops.rs     StoreCore 快照搬运/回收/布局计划
  tests.rs + tests/   StoreCore 测试
src/gdn/              GDN 状态账与快照语义
  mod.rs              StateStore（行/快照语义、Snap* 类型）
  plan.rs             GDN 快照布局规划
src/kv/               KV 块账房
  mod.rs              KvBlockStore / 配置 / 计划 DTO
  store.rs            低层 KvStore（槽池 + 内容前缀树）
  chain.rs / slot.rs / tree.rs
  ops.rs              StoreCore 的 KV 跨域计划
src/kvmem/            KVMem 选择层（原 select）
  mod.rs              索引 / 打分 / 选择预算
  ops.rs              StoreCore 的索引账
src/tier/             三层账与级联/卸载
  mod.rs              Tier / TierBudget / LedgerBook / 报告行
  host.rs / disk.rs   宿主层 / 磁盘层
  disk/               store(账房) / ops(StoreCore 计划) / index(链索引) / trim(boot 缩容)
  hooks.rs + hooks/core.rs   GPU→Host→Disk→Drop 级联计划
  shared_budget.rs    共享层预算
src/policy/           策略 / 准入 / 预算
  mod.rs              驱逐/队列策略
  admission.rs        准入 DTO（AdmissionPlan/Applied/Protected）
  gate.rs / ops.rs / reservations.rs   AdmissionGate / 准入落账 / 票账
  pressure.rs         压力策略
  budget.rs           预算分解与容量式（同文件）
src/session/          客户端会话账与生命周期
  mod.rs + agent/table/tags/boot/ingress/leave_gap/protect/reclaim/snap_layout/sessions/turn_gate/tests
src/moe/              MoE 专家分布账
  mod.rs + audit.rs
```

依赖方向：`lib.rs` → 领域 `mod.rs` 门面 → 领域子模块 → 更底层公共类型；
子模块不反向引用门面实现，不把内部计划/策略类型暴露到根导出；外部消费只认
`lib.rs` 的根导出和 `Store`/`StoreCore` 的公共方法。

### KV 三层迁移的统一计划（2026-12-03）

所有 KV 跨层迁移必须先由 store 出计划，engine 只执行 I/O 并回 `commit_*`：

```text
StoreCore::plan_host_spill(need, protect) -> HostSpillPlan { snaps, chains }
  → engine spill_snap / spill_kv（逐项 I/O）
  → store.commit_*（盘账 + StateStore/树账同步）
```

`evict_cold_sessions` 不再允许把“已经在 Host/Disk、无设备块”的 victim 走
`ZeroReuse` 整链 drop；这会把树里仍可复用的 234 块清掉。零复用前必须用
会话 tokens 做公共前缀硬门。

宿主让位时，**盘上已有同键副本**的快照不能走 `drop_snap_force`：那会把
holder/role 和状态账一起删掉，盘文件变成无主死文件。正确动作 = 释放宿主
副本 + 状态层降为 `Tier::Disk`（零 I/O）；只有盘上也没有副本才整体出账。
溢写候选的链间次序必须与 `host_prune_candidates` 同源：最冷叶先走，
不能使用 `tree.leaves()` 的哈希迭代序。

**boot 缩容也只允许部分删**：只有 tail 未被更长索引续写的**叶**参与；
从叶向根走，遇到 `parent -> ≥2 个不同 child` 的**分叉**立即停手；单 child
的前缀不是分叉，可继续沿同一枝删。删 KV 边界时同步删该边界快照。禁止
按 `ChainIndex` 删整条链。所有叶都停在分叉点仍超预算 ⇒ WARN + 指标，
**继续启动**：Disk 只是 cache，不是单请求的 KV 资源；运行时写盘再按 LRU
腾位。

策略唯一产地 = `crates/store/src/boot_trim.rs::plan_boot_disk_trim`；
`Store::plan_boot_disk_trim` 用盘层几何提供页宽、KV/快照单块字节与预算
（`BootDiskGeometry`）。页宽与账域不一致的 `ChainIndex` 在 store 内过滤，
不参与树/分叉判定。同一内容重复索引按 tail 去重。engine 只扫目录、交
`key + mtime`、按计划删除文件，
不参与排序/淘汰决策。

**swap 是 store 的语义，不是 engine 的临时拼接**：
`plan_swap_kv` 出 A 设备↔B 宿主两段 DMA 片；engine 用临时宿主块执行
`Out(A→temp)` / `In(B→A 槽)`，`commit_swap` 原子换绑（槽引用保持 1），
B 原宿主缓冲释放预算给 A。这样宿主满时也不会 drop 请求自己的前缀。

**迁出 victim 时保护请求自己的待回灌前缀**：`plan_kv_offload_blocks_scoped`
的 `protect` 必须同时包含“本批要沉的块”和请求 B 的 `block_hashes`；宿主
让位只能动保护面之外。否则 B 在宿主、A 在设备时，为给 A 腾宿主会 drop B，
B 请求只能 cold 重算（死在医院门口）。只剩保护面 ⇒ 先尝试 `SwapKvPlan`：
store 出 A 设备 ↔ B 宿主两段片，engine 用一批临时宿主块破环（D2H A→temp、
H2D B→A 槽），`commit_swap` 原子换绑（槽引用保持 1）；仍不行才 `Exhausted`，
上层改走 victim 的设备尾删/其它 victim。

**boot 同时恢复会话账**：盘上没有 `session_id`，`ChainIndex` 的 token 前缀
+ tail `ChainHash` 派生稳定内部 id，`Store::restore_disk_sessions` 把
tokens/block_hashes/prompt_boundary/last_use 放回 `SessionTable` 并登记
owner。否则重启后 admission 的 `session_prefix` 为 0，盘上内容会被当 cold。

`reconcile_snapshot_layers` **配对优先于层修复**：盘上快照只有 KV 边界
仍在时才补登记；Host/Disk 快照的边界 KV 已不在树/盘时整体出账，不再留
“state 有、KV 边界无”的假锚点。Gpu 孤儿留给 engine 清槽，不在这里强删。

### `Session` 文件切分（2026-12-03）

`session.rs` 只留 `Store` 生命周期组合与提交包；会话账按域下沉：

```text
session/agent.rs   AgentSession / ImgSpan / Pos3（token、位置、图像、快照布局）
session/table.rs   SessionTable / SessionAssets / carry_msg_snap_keys（身份匹配、LRU）
session/           Store 组合根、SessionStore、跨账域 protect/snap_layout/boot facade
session/sessions.rs SessionStore（会话表 + MTP 从属账房）
```

对外只暴露 `owl_store` 根导出（`Store`、会话/账本类型、生命周期钩子输入输出）；
`session` 等子模块私有，子模块不引入第二套账。engine 只经 `Store` 公共方法查询账本
并提交实际结果，不再直接访问 `Store.sessions` / `Store.core` 字段。

**已立**(S3-3,§10-§19):
```
KvBlockStore(engine 侧块账入口)= KvStore(身份+槽账)+ HostTier(宿主物理)+ 计划面
                              ↑ 布局由 engine 注册(id 级 + epoch);engine 执行搬运(swap 单命令)
StoreCore   = store 组合核心(S3b 已接线):两域关联 / 准入 / 搬运计划;子域字段公开,
        调用方直接访问 kv_blocks / snapshot / disk / gate, 本层只留跨域语义方法
```

## 谁在用(2026-10-17,S3-3 全刀之后;交互契约全文见设计卷 §10、钩子 §14、需求驱动 §17)

`owl-engine` 的 `Store` 持 `SessionStore`（会话表 + MTP 块账房）与 `StoreCore`；`KvStore` 是 `StoreCore` 内部件。
engine 侧原来的 `blocks.rs` / `prefix_cache.rs` **已整文件删除**(§9.5)。

已经通的:

- **换出/回灌**(§16/§17.7):链级**整条**下沉(链头段也进宿主 ⇒ 命中面从链头就是宿主格)
  + `onload_blocks` **一条命令搬 N 块**;store 只出计划，engine 用
  `DeviceClient::swap` 执行(CUDA 单命令 / CPU 池化解码)，再把实际结果交回
  `commit_offload/commit_onload`;
- **需求驱动保洁**(§17):engine 钩子 H1/H2 用与 `schedule` **同源算式**算 need;
  `ensure_for_len` 的同步驱逐降为兜底(报告面 `ops.ensure_evicted` 监控);
- **无卡验证**:`tests/store_e2e.rs`(端到端三门口 + 链级粒度,0.00s)
  与 engine 侧 `cpu_mock_smoke`(boot/装载/warmup/图捕获/turn)。

旧口径更正(2026-11-16):

- 盘层**已接线**(S6:`attach_disk` / `adopt_disk_*` / spill / fill),不再是"未接线";
- 历史挂账清单集中在本包 `docs/devlog/memory/store.md` **§20**。

### 验收场景（真机端到端）

无卡单测 + 计划面台账见 `tests/README.md`；真机多会话/树形/容量墙场景：

```text
A/B/C 三会话轮转          tools/fixture/snap_recall.py perf
树形分叉 + 叶追问         tools/fixture/snap_recall.py tree
三池灌满后回问            tree --pressure N --pressure-tokens M
池满不拒绝（需求 ≤ 池）    perf --ctx-tokens 50000/60000
双会话并发门              tools/fixture/two_session_concurrency.py
召回正确性对拍            snap_recall.py probe / probe_compare
```

场景拓扑、判据与 2026-12-04 实测数据见 `tests/README.md` §七。

### 现行 API（2026-12-22 硬边界之后）

```text
engine 报事实 + 提生命周期钩子（统一 gateway）
    ↓
store 在钩子内规划/判断（纯 host，无 I/O）→ 返回决策与动作（够不够；移什么/去哪/多少/谁走）
    ↓
engine 只执行物理 I/O（swap / dtoh / htod / 文件读写）并回报实际结果
    ↓
store 在生命周期入口内部落账（engine 不直接调用 commit_* / plan_* 改账）
```

> 历史小节中“engine 调 plan_*/commit_*”的描述仅用于理解底层分层；**对 engine 的接口约束以
> `docs/arch/store-收口与统一交互链路-设计.md` §0（2026-12-22）为准**。

例子：

```text
StoreCore::plan_admission(...) -> AdmissionPlan     // 不建 Grant、不改 admission
StoreCore::plan_need(need)     -> Verdict            // 搬哪些 KV、丢哪些缓存
    engine 执行 swap/drop
StoreCore::commit_offload/onload(实际块)             // 只改账
StoreCore::commit_admission(实际 floor/槽数)          // Grant + admission + GDN 行
```

`plan_*` 任意次调用零副作用；`commit_*` 不吃 plan，只收实际值。
没有 open/commit/abort 事务；`abort_*` 只是失败后的账回滚函数。

## 律(违反即 `// CMA:` 标记)

1. **分层单向**:本 crate 只依赖 `owl-iface`(契约面/描述类型)+ `owl-shared`(工具面)+
   **`libc`(仅内存布局提示:宿主块 `madvise(MADV_HUGEPAGE)`,2026-10-19 记注于
   `crates/store/Cargo.toml`)**;
   **禁止**依赖 `owl-cuda` / `owl-engine` / `owl-models` 内部(engine → store 单向)。
   **生产代码零 `DeviceClient`**：store 不持有 face、不调 `swap/dtoh/htod`、不读写文件。
   补注(**测试面例外**):dev-dependency 允许 `owl-cpu` —— 它只是测试编排用的
   契约面真实现体，不是 store 运行期依赖；`owl-cuda` / `owl-engine` 连测试面也不许拉
   (那会造成环)。
2. **账与叶子分家**:store 持**身份 + 账 + 宿主物理**;**设备叶子句柄的所有权归 engine**
   (store 只经 `KvLeaves` 口引用,不持有 `Bytes` 所有权 —— 避免双主人)。
3. **搬运只在段边界**:换入/换出只能发生在 piecewise 段接缝 / pump 间隙 / prefill 分块之间
   (捕获窗禁 htod/dtoh);本 crate 的接口**不接受**"随时搬"的调用形状。
4. **保留额不可驱逐**:活跃 turn 的 `dense_floor` 是保留面;驱逐只能动
   ①idle 会话缓存/快照 ②活跃 turn 的弹性余量。
5. **`Strict` 不许静默降级**:零耐受 turn 在显存不足时**响亮拒绝**(或按策略排队),
   绝不允许改走近似召回。
6. **判定口禁副作用**:`probe` 一类的查询必须零分配零设备动作
   (对全量 Want 逐个问的声扫同理 —— 见坑册 §40)。
7. **store 不做 I/O**:本 crate 只出 `plan_*` / 算账 / 改账；真正的设备/宿主/磁盘
   I/O 是 **engine 的顶层自由函数**（`engine::io`）。store 结构体方法保持自肃，
   只改自身字段；不设全局态、不设线程局部态。
   `abort_*` 只是 I/O 失败后的**账回滚函数**，不是事务状态。
8. **身份律**:store 里"是谁"一律用**内容身份**(`ChainHash`),**物理槽号不入身份** ——
   槽可回收复用,拿槽号当键 = 槽复用后假命中(设计要求见 §9.1)。
   槽是**绑定**(`SlotPool` 发号、前缀树持 `Option<u32>` 绑定),可随手沉/换。
9. **引用配对在账域内自洽**:缓存持有的那一份引用由 `KvStore` 自己增/减
   (登记 → `incref`,逐出 → `decref`)—— 调用方不再手工配 `for id in inserted { incref }` 的双写。
10. **指针 / ID 律**(裁决⑫):裸指针只有 server 持;本 crate 与 models/engine 一样**只持
    id + 元数据** —— 不持裸指针,不持 `Bytes` 所有权(布局由 engine **注册**进来,id 级 + `epoch`)。
11. **三分工**(2026-11-18 现行):engine = 决策 + I/O 执行(地址/DMA/文件) ·
    **本 crate = 账本 + 策略 + 计划**(东西在哪/该看到什么/放不下丢谁/搬什么) ·
    backend = 设备命令面。store 不知道 I/O 何时发生，也不持有执行句柄。
12. **载体三层**:`Carrier{Device(SlotId) | Host(HostId) | Disk(FileOff)}` —— 身份与载体**正交**,
    换层只换 `Carrier` + 台账挪一行。`Disk` 已接线（S6：`attach_disk` / `adopt_disk_*` /
    spill / fill）；盘上-only 的 `slot=None` 不等于 Host，报告/候选必须走 `StoreCore::carrier_of`
    或 `KvBlockStore` 的宿主内容过滤。
13. **批面为搬运计划唯一规范**:单件 = `n = 1` 的糖;store 出批计划，
    engine 执行一条批命令(实现共享一条路径)。批的 N 有上限并切块。
14. **段边界独占**：`plan_*` 只接受"段边界"的调用形状;调用点不得持会话借用
    (先收集工作单,再独占执行)。真正的 I/O 由 engine 在段边界发起；捕获窗内
    server 对 Swap 类命令**响亮拒**。
15. **需求驱动(§12.4/§17;2026-10-16)**：保洁只由**真需求**触发(准入 Δ_j / prefill 增量 /
    decode 上界 / 空转零需求),**禁用常数水位**预搬;需求算式必须与调度决策**单源**
    (engine 的 `step_need` ↔ `reuse_face`/`prefill_step_chunk`);`ensure_for_len` 的同步
    驱逐是**兜底**,触发即计入 `KvBlockOps::ensure_evicted`(非零 = 保洁不足的指纹);
    需求上界宁可**多算**(多腾不丢内容),**少算才丢内容** —— 方向性错误不对称。
16. **store 只管账本，engine 通过 Store 接口问账(2026-12-22 收口)**：`Store` 的
    `sessions` / `core` 字段为 `pub(crate)`；engine 生产路径与测试都只经 `Store`
    公共方法（生命周期钩子 / 账本查询 / 实际结果提交）访问 store，不再直接伸进
    `bank.core.*` / `bank.sessions.*`。`owl_store` 根导出是唯一对外面，内部子模块私有；
    不引入 connector 机制，store 不认 I/O 执行器。
    2026-11-16 第一刀已落:engine 的 `spill_kv` / `spill_snap` / `fill_kv` /
    `fill_kv_window` / `fill_snap` / `write_chain_index` / `ensure_host_resident`
    已抽到 `engine::mem::disk_runtime` 的无状态自由函数(接收 `&mut StoreCore`；唯一跨调用状态 = `PendingUnlinks`)；
    store 继续只出计划/记账。盘层淘汰已接 session 感知：
    `StoreCore::kv_disk_plan_evict_sessions` / `snap_disk_plan_evict_sessions`
    先避开活跃 session，不够才回落到活跃面；`StoreReport.disk_sessions` 给出
    逐 session 的盘上 KV/快照账。三级级联（GPU → Host → Disk → Drop）的候选
    出序也统一带会话档：`order_candidates`（KV/状态）与 `order_snap_victims`
    （快照）都是“冷会话先、会话内再按角色（Transient → History → Tail）与 LRU/LRFU”。
    2026-11-16 第二刀已落:`Store` 的 `sessions`/`core`/`mtp_blocks`/`mtp_ring`
    已私有化；2026-11-27 再收口：`parts()`/`parts_mut()` 已删除（353 处归零），
    engine 走 `plan_admission`/`commit_admission`/`finish_turn` 等复合语义口。
    `AgentSession::rebase` / `reopen_chain` 都是消费式（销毁旧账 → 新账放回），
    `reset` 已收为私有。
    **2026-11-29 第四刀：受控闭包归零**。删除 `with_session_core` /
    `with_session_core_mtp` / `with_session_mtp` 三个 split-borrow 后门；
    前缀查询拆成 `session_prefix_hit`（只读，返回 `SessionPrefixHit`）+
    `commit_session_prefix`（加引用/释放旧 target+MTP/重开链），
    leave-gap 删除走 `commit_image_gap(ImageGapCommit)`。MTP 链从
    `Store` 的 `mtp_blocks + mtp_ring` 收进 `SessionStore` 的 MTP 块账房；
    `admission_mut()` 改为语义口 `register_active_turn()`；
    死方法 `reopen_session_chain()` 删除。
    **2026-11-29 第五刀：engine 的 `&mut AgentSession` 归零**。删除
    `Store::session_mut*` / `release_table` / `release_mtp_table` /
    `set_mtp_table` / `release_turn_grants` / `return_state_row` /
    `drop_snap_host` / `drop_snap_account` / `mtp_ring`。新增语义口：
    `patch_block_slots`、`commit_block_table_prefix`、
    `truncate_session_tail`（按 `prune_branch` 实际丢弃数截账）、
    `commit_mtp_table`、`release_session_chains`、
    `advance_session_chain`、`commit_turn_ledger`、
    `commit_written_prefix`、`commit_session_positions`。
    `finish_turn` 成为 Grant + admission + GDN 行唯一归还口；
    快照整体丢弃统一走 `drop_snap_asset`。
    **2026-11-29 文件拆分**：`session.rs` 仅留状态机/生命周期；测试落
    `session/{tests,bank_tests}.rs`。**2026-12-22 收口**：删除纯转发会话包装、
    `MTP 块账房` 统一进 `SessionStore`；`Store`/`StoreCore`/`SnapshotStore` 子域字段公开，调用方直接访问。
    **2026-11-29 对象拆分第一刀**：`SessionTable + MTP 块账房` 收进
    `SessionStore`（`session/sessions.rs`），`Store` 字段改为
    `sessions: SessionStore + core: StoreCore`；MTP 增长/替换/归还成为
    SessionStore 的同屋方法。
    **2026-11-29 对象拆分第二刀**：`StoreCore` 的 `state/snap_host/snap_disk/
    snap_layout/snap_layout_peer/snap_bytes` 六个字段收进 `SnapshotStore`
    (`state/store.rs`)；`StoreCore` 字段变为 `snapshot + disk + ...`。纯快照
    方法已迁入 `impl SnapshotStore`（35 个），`state/ops.rs` 只留委托与
    需要 `kv_blocks/world/evict` 的跨域搬运计划。
    **2026-11-29 对象拆分第三刀**：新增 `DiskStore`（KV 盘 + 快照盘），
    `StoreCore` 字段变为 `snapshot + disk: DiskStore + ...`；`SnapshotStore` 不再
    持盘层，`drop_snap_asset`/重键等跨快照-盘方法回到 `StoreCore` 编排。
    纯盘层访问/计划/记账 30 个方法 + `attach/adopt/adopt_boot` 已迁入
    `impl DiskStore`。
    `impl DiskStore`。
    **2026-11-29 对象拆分第四刀**：新增 `AdmissionStore`（policy +
    admission + reservations + budget + evict + bulk），`StoreCore` 字段变为
    `gate: AdmissionStore`；纯票账/准入账 9 个方法已迁入
    `impl AdmissionStore`。
    `impl AdmissionStore`。
    **盘 I/O 接口收口**：`DiskLedger` trait 已删除（账本能力全部收进 `Store`
    的具名方法）；`engine::mem::disk_runtime` 改为直接接收 `&mut Store`，
    只做 I/O 编排与计划/结果往返。
    2026-11-16 第三刀：报告面拆 `disk_blocks`（`KvStats`/`KvBlockStats`），
    `StoreCore::report`/`kv_block_stats` 从 DiskTier 扣除盘上-only；checkpoint 的 store
    侧计划收为 `StoreCore::plan_checkpoint_kv`（连续前缀 + 真实 carrier + 配额），
    engine 只执行 D2H/宿主 clone/spill；写盘循环再收进
    `disk_runtime::{spill_host_blocks,spill_device_table}`；死代码
    `checkpoint_tail_snap` 已删。运行期盘满 = 内容留宿主，下一拍压力决定 Drop
    （指标 `store.disk.*_full`）。下一步：配置段收口。

**2026-12-03 错误面收口（store review F5–F10）**：
- `abort_offload` / `abort_onload` / `abort_snap_*` 统一返回 `StoreResult`，
  **不短路**（每条都走完，半删 = 假账），返回第一处错误；引擎侧回滚再失败
  单独 `log_error`，不掩盖原错误。
- 容量/预算读数（host/disk/snap 的 `free_slots`、`plan_need`、
  `plan_admission`）遇锁中毒或账错一律 `Err` 上抛，不再 `.ok()` /
  `unwrap_or` 回退到本地口径。
- `EvictPolicy::order` / `note_recall` 返回 `StoreResult`；LRFU 一次取锁
  快照全部 KS，打分表中毒不再静默按 0 处理。
- 查询面只把 `Unknown`（不在账）映射为 `None`，其余错误上抛。
- 树绑定摘除走 `PrefixTree::take_slot`（校验与改写在同一次查表，失败零副作用）；
  均匀性出序不再用 `expect` 证明内部点存在。
- **D2（同日）**：`tier::book_lock` 改为 `StoreResult<MutexGuard>`，中毒 =
  `Invariant`（不再 `into_inner` 续用）；`AllocLedger::on_alloc/on_free/on_move`
  与 `loan_state/loan_name` 改为 `Result<_, String>`；`DeviceHandle` 的
  `send_events` / `emit_moves` / `emit_free` 同步返回 `ModelError`，分配、归还、
  换层、图窗回收路径逐点上抛。`Store::report()` 随之返回 `StoreResult`。
