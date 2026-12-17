# KV 前缀树：引用模型与驱逐设计

> 2026-11-29 立项 / 2026-11-30 首轮真机验收。状态：**设计卷 + 首轮落地**；
> T0/T1/T2、S1/S2/S3、T4 的 idle 分支塌缩已落工作树
> `feat/evict-priority`；快照锚点完整分支计划与更大规模 150K 压测仍待做。
> 关联：`store.md §32.5`、`store-hook-contract.md §12`。
> 触发：3080 TP2 / GUI agent / 116K 请求 `no_memory`；日志
> `evictable_bytes=4.09GB` 但执行候选 0，`/debug/vram` 同时存在
> 149K idle 会话与 115K 当前会话。

---

## 0. 一句话

KV 缓存不是“块数组”，是**按内容身份组织的前缀树**。驱逐必须同时满足
**叶节点 + 外部引用为 1 + 不越过保护/快照边界**；只看 `evictable_bytes`
或“会话 idle”都不够。当前实现已有树和叶规则，但缺少**引用分类、分支级
可执行账、idle 会话先解引用**，所以会出现“账面 4GB、执行 0 票”。

---

## 1. 当前实现事实（代码口径）

| 事实 | 落点 |
|---|---|
| 节点 = 内容身份 `ChainHash` | `kv/tree.rs::Entry` |
| `parent` + `children` = 结构树 | `Entry.parent` / `Entry.children` |
| 只有 `children == 0` 才是叶 | `PrefixTree::leaves()` |
| `slot: Option<u32>` = 设备绑定；`None` = host/disk | `Entry.slot` |
| `slot_refs` = 外部引用（会话块表/共享链） | `KvStore::slot_refs` / `pool.refs` |
| 叶驱逐前必须 `slot_refs == 1` | `droppable_tail_span` / `prune_branch` |
| 链尾向根逐块塌缩 | `PrefixTree::prune_branch` |
| 共享祖先不是叶，结构上不可逐 | `leaves()` |
| 快照/保护面按边界点名 | `protected_tail_span` |

**关键区分**：

```text
children > 0          → 结构上非叶，不能逐（逐父节点会孤儿化子树）
slot_refs > 1         → 外部还有人用（会话表/共享链），不能逐
slot = None           → 内容不在设备，逐它不腾设备槽
```

`evictable_bytes` 是**字节账**，不是“执行候选”。`plan_need` 才是执行面；
两者不能互相替代。

---

## 2. 失败现场（2026-11-29）

```text
sessions:
  149,376 tok  idle, last_use=1, 无快照
  115,680 tok  current, last_use=129

full budget = current ctx + max_new(32768)
short       = 319 页
evictable_bytes = 4.09GB
executable candidates = 0
→ no_memory
```

日志：

```text
chain_unavailable = 2
chain_all_host    = 2
droppable_tail_span = 0
轮零余位 10845 槽 / 最小可沉链 None
轮二候选 0 条
```

根因不是“idle 不能卸载”，而是：

1. idle 会话仍持有块表/共享引用 ⇒ 树节点 `slot_refs > 1`；
2. 尾块不是 `children==0` 的干净设备叶；
3. `evict_cold_sessions` 对“非空 idle + 无可削设备尾”直接跳过；
4. full budget 仍按 `ctx + max_new` 预留，最后短 319 页；
5. **准入兜底的目标仍只取地板页数**（`prompt + min(max_new, 2048)`），
   地板已放得下时 `want_free <= free` 直接早退 ⇒ 完整预算缺的 319 页
   永远等不到 idle 会话被淘汰。

---

## 3. 不变量（树驱逐的正确性底线）

1. **叶律**：只有 `children == 0` 的节点可离开树。
2. **引用律**：设备叶还必须 `slot_refs == 1`；共享前缀不可删。
3. **根连续律**：一个会话保留的前缀必须从根连续；只能从链尾向内削。
4. **保护律**：活跃/排队 turn 的复用前缀、显式锚点、快照边界不可 Drop；
   可以 Host/Disk 降级（软保护）。
5. **快照配对律**：KV 与 GDN 快照不能单边消失；有持久锚点时只丢 `at`
   之后的部分。
6. **不孤儿**：父节点被子节点引用时不得逐；子节点先走，父才可能变叶。
7. **不假账**：计划/执行后的引用计数、槽数、tier 账必须闭合；失败不得
   留半态。

---

## 4. 引用分类（建议的显式模型）

当前只有 `children` + `slot_refs` 两个数，足以执行，但不足以诊断。
建议在诊断/计划面暴露并可逐步持久化为：

```text
NodeRefs {
  children: u32,       // 结构引用（树）
  tables: u32,         // 会话 block_table
  sessions: u32,       // 会话链持有（非表）
  snapshots: u32,      // GDN 快照边界
  pins: u32,           // active/queued/显式锚点
  temp: u32,           // 在飞搬运/临时租约
}
```

执行判据：

```text
evictable_leaf = children == 0
              && slot.is_some()
              && tables + sessions + snapshots + pins + temp == 0
```

第一阶段不必改存储结构：先用现有 `slot_refs` + `children` 做**只读归因**
（日志/`/debug/vram`），确认每个不可逐叶的原因；再决定是否拆账。

---

## 5. 树驱逐算法（目标形态）

### 5.1 候选

```text
for leaf in tree.leaves():
    if leaf.slot.is_none():        skip  // host/disk，不腾设备槽
    if leaf.slot_refs != 1:        skip  // 共享/被表/快照/在飞钉住
    yield candidate(leaf)
```

### 5.2 分支优先级

同一叶集合上按：

```text
keep_score = class_weight
           + session_recency_weight
           + block_recency_weight
           + recall_weight
```

先驱逐低分。`class` 至少区分：

```text
Transient < Cache < RecentSession < Anchor < QueuedPrefix < ActiveTurn
```

会话级 LRU 用**会话最近使用**，不是“该会话最老叶”：

```text
session_recency = max(last_use of that session's live leaves)
```

### 5.3 三级下沉

```text
GPU → Host → Disk → Drop
```

- Host/Disk 是**内容保留**；Drop 才真丢；
- 每层只处理该层叶；
- 不跨层直接 Drop（除非 Host/Disk 都无位）；
- Host 票只搬设备尾段，`span <= need + headroom`；禁止整链放大；
- Drop 只逐未越过保护/快照边界的设备叶。

### 5.4 塌缩

删除/下沉叶后：

```text
parent.children -= 1
if parent.children == 0:
    parent 变成新叶 → 下一轮才可继续向根塌缩
```

同一轮不能越过刚变成叶的父节点做“隐式整枝”。

### 5.5 无候选时的退路

```text
1. 释放 idle 会话的块表引用（无持久快照才允许）→ 重新 plan
2. 仍无候选：
   - 若只是 max_new 预留放不下：可显式 clamp/排队，不伪装成可驱逐
   - 若 ctx 本身放不下：合法 Reject/Queue，日志必须列出共享/保护/宿主占比
3. 禁止每拍重复同一个“搬不动的 EvictThen”
4. **兜底目标必须用完整预算**：`max(floor_pages, reserved_slots)`，不是 floor；
   否则“地板够、完整预算不够”的区间会早退成 `no_memory`。
```

---

## 6. idle 会话：先解引用，再 prune

旧实现：

```text
idle + 非空 + droppable_tail_span==0 → continue
```

问题是它把“会话账”当成“树引用”，没有先释放块表。目标顺序：

```text
1. 确认无 active/queued turn
2. 确认无持久快照（否则走配对淘汰）
3. reset_session_for_rebuild：清 block_table / 会话链引用
4. prune_branch(tail, span)：从尾向内
5. 遇到 refs>1 的共享前缀自动停
6. sync_pool_account
```

这正是当前工作树新增的兜底路径。  
注意：如果整条旧链都与当前会话共享，`prune` 会 0 页停下；这是正确结果，
不是 bug——此时只能靠其它分支/降级 max_new，不能硬删共享前缀。

---

## 7. 快照与保护

- 持久快照锚点 `at`：KV 只能保留到 `at`，`at` 之后才可尾删；
- 有快照的旧会话**不允许**走“无快照 idle 整链回收”；
- 活跃/排队前缀是**软保护**：Host/Disk 可降级，Drop 不可越过；
- 共享前缀的 `refs>1` 是比保护更强的结构约束：任何软权重都不能让
  `children` 或共享表引用消失。

---

## 8. 可执行账（必须修）

`evictable_bytes` 只能是**可执行叶字节**，或者拆成：

```text
resident_bytes        // 设备占用
shared_bytes          // refs>1 / 非叶
pinned_bytes          // 保护/快照/在飞
host_bytes            // host 副本
disk_bytes            // disk 副本
evictable_leaf_bytes  // 真正可出票
```

`plan_admission_full` 不能用 `cache_bytes` 直接推导“有 4GB 可搬”；必须用
`plan_need` 的候选数与 span 作为执行判据。日志至少包含：

```text
need / free / shared / pinned / host / disk / leaves / out / out_span / deny
```

---

## 9. 诊断面

`/debug/vram` 增加/保持：

```text
tree.nodes / tree.leaves / tree.shared_nodes
refs_hist: children / tables / snapshots / pins
evictable_leaf_bytes
shared_prefix_bytes
idle_sessions / idle_no_snapshot_sessions
last_plan: need / protect / out / span / deny
```

日志：

```text
[tree-evict] session=... tail=... children=... refs=...
             tier=... shared_prefix=... reason=...
```

这样下一次 `no_memory` 能直接回答：

- 是共享前缀不可删？
- 是快照钉住？
- 是设备尾在 host/disk？
- 还是 max_new 预留本身过大？

---

## 10. 验收门

单元（✅ = 本轮已落）：

```text
✅ only_leaf_can_be_evicted
✅ shared_prefix_refs_gt1_blocks_prune
✅ parent_becomes_leaf_after_child_removed
✅ tree_account_excludes_shared_prefix_from_executable_bytes
✅ tree_account_marks_pinned_device_leaf
✅ prune_session_collapses_all_branches_then_shared_prefix
✅ idle_no_snapshot_releases_table_refs_before_prune
✅ admission_cold_eviction_targets_full_budget_not_floor
✅ snapshot_anchor_prevents_drop_below_boundary
✅ host_span_is_tail_capped
✅ tier_order_gpu_host_disk_drop
```

真机：

```text
两个会话共享前缀：只释放独占尾，当前前缀不丢
149K idle + 115K current：不再 no_memory；日志显示 shared/pinned 归因
150K GUI agent：out_span <= need+64，回灌 <= 2×新增页
```

---

## 11. 施工序

| 阶段 | 内容 | 状态 |
|---|---|---|
| T0 | 树/引用只读归因：children、slot_refs、shared/pinned 日志 | **已落**（`KvDiag.tree` / `/debug/vram`） |
| T1 | 可执行账拆分：`evictable_leaf_bytes` / `executable_bytes`；兜底目标改 `reserved_slots` | **已落**（工作树） |
| T2 | idle 无快照会话先解引用再 prune（含无链尾/断链） | **已落**（工作树） |
| T3 | 分支 score + 软保护 + 尾段 Host 票 | **部分落**（S2/S3） |
| T4 | 共享前缀/快照锚点的完整分支计划 | **已落**（`prune_session_to_depth` 保留锚点前缀；idle 锚点回收不越界） |
| T5 | 双会话/三会话长上下文 ABA 压测 | **首轮通过**（80k/60k words；138k/104k tok） |

---

## 12. 开放问题

1. `children` 是否应计入 `slot_refs`，还是继续作为结构引用独立记账？
2. 快照锚点是钉住单个边界块，还是钉住根到边界的整条路径？
3. 跨会话共享前缀的“会话归属”应记在链尾还是每个节点？
4. max_new 预留是否需要按可用容量 clamp；还是保持完整预算、合法 Reject？
5. 分支塌缩是否允许跨轮批量，避免长链每轮只削少量叶？

---

## 13. 结论

**idle 不等于可卸载；共享引用/非叶/宿主尾都会让卸载单位不存在。**
正确顺序是：

```text
先识别树结构 → 释放会话引用 → 只逐叶 → 遇共享停 → 逐层降级 → 无候选再
明确 clamp/queue/reject
```

本次 `no_memory` 的直接修复是 T2 + 兜底目标改完整预算；T0/T1 已把
“账面很大、执行 0 票”变成可归因账；T4 的 idle 多叶塌缩已补上，
**快照锚点**分支仍需继续（有持久锚点的 idle 会话不能走整链清）。

---

## 14. 2026-11-29 首轮落地补记

### 14.1 可执行账（T0/T1）

`KvStore::tree_account()` 产出 `TreeAccount`：

```text
nodes / leaves / shared_nodes
bound_leaves / evictable_leaves / pinned_leaves
evictable_leaf_bytes      // 设备叶 && refs == 1
executable_bytes          // Σ min(collapsible_span, droppable_tail_span)
shared_prefix_bytes       // children > 0 的设备块
```

`evictable_leaf_bytes` 是**直接出票面**；`executable_bytes` 是**叶→分叉点**
整枝塌缩上界（按叶去重，共享前缀不算两次）。`/debug/vram.kv_diag.tree`
直接暴露这组数，准入拒绝文案也带 `设备叶 / 整枝` 两个数。

### 14.2 兜底目标（本次 `no_memory` 的直接修复）

`evict_cold_sessions_for_admission` 的目标从

```text
want_free = floor.floor_pages(new_ctx_tokens)
```

改成

```text
budget_pages = max(floor_pages, reserved_slots)
want_free    = min(budget_pages, total)
```

`reserved_slots` = `ctx + max_new` 的完整预算。这样“地板已够、完整预算仍短”
的区间不再早退；idle 会话才会真的被解引用/下沉/淘汰。

### 14.3 idle 解引用补强（T2）

`evict_cold_sessions` 现在覆盖三条无设备尾路径：

```text
session_tail_hash == None 且非空、无快照  → reset + prune
tail 在树但 chain_blocks == 0、无快照     → reset + prune
device_span == 0、无快照                  → reset + prune
```

`evict_queued_session_cache` 的 `span == 0` 也不再直接返回 `false`，而是
先 `reset_session_for_rebuild` 解引用，再让调用方重 plan。

### 14.4 门

```text
owl-store --lib 230/230
owl-store --tests 18/18 (store_e2e) + 5/5 (snap_state)
owl-engine admission_* 7/7
```

新增：

```text
tree_account_excludes_shared_prefix_from_executable_bytes
tree_account_marks_pinned_device_leaf
prune_session_collapses_all_branches_then_shared_prefix
prune_session_to_depth_keeps_anchor_prefix
idle_anchor_eviction_keeps_snapshot_prefix
admission_cold_eviction_targets_full_budget_not_floor
```

全量 `owl-engine --lib` 在本机跑到后段被 SIGKILL（既有 GPU 测试内存压力，
非本轮用例失败）；`admission_*` 与新增门全绿。


---

## 15. 2026-11-30 真机长上下文 ABA 验收

环境：3080 TP2 / 262144 ctx / `max_tokens=32768` / GDN chunked AOT 构建。
服务：8135，release `server`；每轮探针读 `/debug/vram` 并校验
`kv_diag.tree` 不变量。

### 15.1 两会话 ABA（`aba`）

`--prompt-words 80000 --max-tokens 32768 --expect-hit`

```text
A1  prompt=138507 cached=32     out=69   wall=85.95s
A2  prompt=138536 cached=138496 out=114  wall=1.18s
B1  prompt=138534 cached=32     out=439  wall=97.29s
A3  prompt=138565 cached=138496 out=140  wall=4.13s
```

- A3 HIT（cached 138496 / prompt 138565）；
- 无 `no_memory`；
- 每轮 `tree` 不变量 OK；
- B1 触发 idle 前缀下沉 3870 块到宿主；A3 回灌 4327 块 / 2240 MiB
  （1.84s），属于预期的复用回灌，不是整链驱逐放大；
- `腾位计划` 的 Admit `out_span` = 460/469，均小于 `need_slots`。

### 15.2 三会话轮番（`abca`）

`--prompt-words 60000 --max-tokens 32768`

```text
A1  prompt=103812 cached=32     out=122 wall=60.46s
A2  prompt=103836 cached=103808 out=103 wall=1.23s
B1  prompt=104031 cached=32     out=108 wall=60.03s
C1  prompt=103946 cached=32     out=858 wall=70.44s
A3  prompt=103862 cached=103808 out=223 wall=3.34s
```

- A3 HIT（cached 103808 / prompt 103862）；
- 三会话入口/退出全部成功，无 `no_memory`；
- 最终 `free=58/8267`，仍保持完整树账；
- A3 回灌 1542 块 / 798 MiB（356ms）；
- `out_span` = 1020/1545，均小于 `need_slots`，未触发整链放大 WARN。

### 15.3 首轮修复前的对照

同一 `aba` 压测在 T4 前于 B1 直接 HTTP 429 `no_memory`，日志：

```text
淘汰最冷空闲会话 1 个 / 腾 0 页
完整预算放不下且回收不可执行：... 设备叶 0 / 整枝 0
```

根因 = 同一会话 A 的多条叶只从 `session_tail_hash` 削一条，停在分叉点，
共享设备前缀永不变叶。T4 的 `prune_session` 改成“逐轮收集该会话所有叶 →
逐叶 prune → 父节点变叶后继续”，同场景 B1 成功。

### 15.4 结论

- “地板够、完整预算不够”早退已修；
- 多叶 idle 会话可整分支回收（`prune_session`）；
- 2/3 会话长上下文 ABA 无 `no_memory`，返回会话缓存命中；
- 短对话 `cached` 持平不是驱逐回退：引擎对“已驻留前缀追加 ≤4 页”跳过
  页对齐（`SMALL_TAIL_ALIGN_SKIP_PAGES`）以省 TTFT；`session_identity_probe`
  默认改为断言不倒退（11/11 PASS），`--long-append` 追加 >4 页 filler 时
  A3 严格增长（11/11 PASS，实测 32 → 320）；
- 快照锚点钉住的 idle 会话：`prune_session_to_depth` 只削锚点之后的
  KV 尾/分支，保留 `[0, at)` + 锚点快照；锚点回收不再整链清。
- 新增门：`idle_anchor_eviction_keeps_snapshot_prefix`（CPU mock，PASS）与
  `prune_session_to_depth_keeps_anchor_prefix`（store，PASS）；
  `owl-store --lib` 230/230、`owl-engine admission_*` 7/7。
