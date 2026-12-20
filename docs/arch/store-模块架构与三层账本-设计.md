# owl-store：模块架构、三层账本与迁移协议（设计正本）

> 版本 v1.0（2026-12-03）。本文是 **owl-store 的架构正本**，不是 API 手册：
> 解释“为什么这样分层、一次请求如何走、账本如何与真实内容保持同步、什么时候
> 允许卸载/召回/丢弃”。
>
> **2026-12-22 容量所有权硬边界**：所有容量/预算/分配/规划决策（含 boot 池容量、
> 准入、预留、复用面、victim/淘汰/移动量与目标层、快照槽位预算、磁盘配额/维护等）
> 唯一归 store；engine 只报事实、提生命周期钩子、执行物理 I/O、回报实际结果，
> **不得计算容量算式、不得自己编排 plan/commit 状态机、不得主动修改 store 账本**。
> 完整条款见 `docs/arch/store-收口与统一交互链路-设计.md` §0（一票否决，任何"收口"不得只藏类型而把策略留在 engine）。
>
> 配套阅读：
> - `crates/store/arch.md`：落地约束与代码律的浓缩
> - `docs/devlog/memory/store.md`：立项卷与逐刀施工记录
> - `docs/arch/服务的线程与循环模型.md`：I/O 在哪些线程/步边界发生

---

## 一、一句话定义

**owl-store 是引擎状态的三层账本 + 迁移策略状态机。**

它回答四个问题：

1. 东西现在在哪？（GPU / Host / Disk）
2. 这一次请求应该看到哪一段？（前缀命中 / 召回 / Exact）
3. 空间不够时，先搬谁、搬多少、丢谁？
4. 搬完之后，三层账本与真实内容是否仍然一一对应？

它**不做前向计算，不认识模型层，不做 I/O**。

```text
store：容量/预算/规划决策 + 算账 / 出计划 / 改账（钩子内部完成，不把裸算式甩给 engine）
engine：报事实 + 提钩子 + 执行 DMA、D2H/H2D、文件读写 + 回报实际结果
backend：CUDA / CPU 命令面
```

**边界铁律**：engine 不知道"池该多大、预算多少、还差多少、该逐谁、该移到哪层"；
它只提出生命周期钩子，由 store 回答"够不够 / 下一步移什么、去哪、多少 / 接下来做什么"。
禁止 engine 计算容量/预算/规划或主动修改 store 账本（细则见 `store-收口与统一交互链路-设计.md` §0）。

真正的内容块是分散的；**运行时中央账本只有一份**，在 `owl-store`。

---

## 二、结构：两域独立 + 一层关系

```text
StoreCore（store 组合核心）
├─ KV 块账房：KvBlockStore
│   ├─ KvStore       槽池 SlotPool + 内容身份前缀树 PrefixTree
│   ├─ HostTier<ChainHash>   宿主物理副本
│   └─ 布局 / 计划 / 引用账
├─ 状态快照域：StateStore
│   ├─ GDN 行（活跃 turn 借还）
│   ├─ 快照 StateStore（SnapKey → 层 / holder / 角色）
│   └─ SnapshotStore（state + host + disk + layout）
├─ 盘层：DiskStore
│   ├─ DiskTier<ChainHash>  KV 盘
│   └─ DiskTier<SnapKey>    快照盘
└─ 策略/准入：AdmissionStore
    ├─ Budget / Admission
    ├─ Reservation / Grant
    └─ EvictPolicy

Store（engine 侧会话账组合根）
├─ SessionStore（SessionTable + MTP 块账房）
└─ StoreCore
```

### 子域职责

| 子域 | 负责 | 不负责 |
|---|---|---|
| `SessionStore` | 会话身份、token 历史、块表、MTP 从属链 | 设备 I/O、前缀树 |
| `KvBlockStore` / `KvStore` | KV 身份、槽引用、前缀树、宿主物理 | 文件 I/O、模型层 |
| `StateStore` | GDN 行、快照身份、holder、角色/温度 | 设备槽物理映射（engine） |
| `SnapshotStore` | 快照账 + 快照宿主 + 快照盘布局 | 跨域编排 |
| `DiskStore` | KV/快照盘层预算、resident 账、adopt/spill/fill/evict 计划 | 真正读写文件 |
| `AdmissionStore` | 预算、准入、Grant、驱逐策略 | 搬内容 |
| `StoreCore` | 两域关联、召回/下沉/换层计划、跨域对账 | 直接碰设备/文件 |

---

## 三、身份：一切跨层关系的内容锚

### 3.1 KV 块身份

```text
ChainHash = hash_block(parent, block_tokens, block_tag)
```

- 身份是**内容**，不是槽号；
- 槽号只是 `SlotPool` 的绑定，可回收、可复用；
- 跨 Host/Disk/重启，身份不变。

### 3.2 GDN 快照身份

```text
SnapKey = SnapKey::at_boundary(ChainHash)
```

快照不是“某个设备槽的状态”，而是**某个 KV 内容边界上的 GDN 状态**。

因此：

```text
snapshot.key.boundary() == KV block ChainHash
```

这是 KV 与 GDN 的**天然关联键**，不需要第二张外键表。

### 3.3 正向 / 反向查询

```rust
// 快照 -> 对应 KV 边界在哪一层/哪个载体
StoreCore::snap_kv_pair(key) -> StoreResult<Option<SnapKvPair>>

// KV 块 -> 有没有对应的 GDN 快照
StoreCore::snap_for_kv(chain) -> Option<(SnapKey, Tier)>
```

`SnapKvPair`：

```text
snap_tier: Gpu / Host / Disk
kv:        Device(slot) / Host / Disk
```

- `snap_kv_pair(key) == None`：快照本身不在账；
- `snap_kv_pair(key) == Err(Unknown)`：快照在账，但对应 KV 边界已经不在树/盘
  —— **孤儿快照**，不能参与 restore；
- `snap_for_kv(chain) == None`：这个 KV 边界没有 GDN 快照，只能全量重算或
  从更早的快照边界复用。

### 3.4 配对保证

关联不是靠调用方自觉，而是靠四道门：

1. `SnapKey` 由边界 `ChainHash` 构造，身份层天然绑定；
2. `check_snapshot_invariants` 检查“快照无 KV 边界（配对失守）”；
3. `reconcile_snapshot_layers` 对无 KV 边界的快照出账并 WARN；
4. boot（`adopt_disk_chains` 之后）与每次 `apply_verdict` 之后都做配对对账。

> 注意：capture 发生在 KV 内容树发布之前，因此不能在 capture 时硬性要求
> “树里已有这个 hash”。capture 用**当前会话链**建立快照 key；配对保证放在
> 树发布之后的 boot/驱逐对账。

---

## 四、三层账本与真实内容

### 4.1 三层

```text
Gpu   ：设备池槽（SlotPool 发号；内容叶子归 engine 持有）
Host  ：pinned 宿主块（HostTier；按 block 计）
Disk  ：目录配额（DiskTier；按块文件计）
```

### 4.2 运行时中央账本

`KvStore` 的树条目：

```text
entry {
  slot: Option<u32>,   // Some = GPU 绑定；None = 不在 GPU
  parent / children
  last_use / refs
}
```

`slot = None` 只说明“不在设备”，**不能单独判断 Host 还是 Disk**：

- `HostTier` 有副本 ⇒ Host；
- `DiskTier` 有文件 ⇒ Disk；
- 两边都没有 ⇒ 幽灵条目，必须清掉。

`StoreCore::carrier_of(chain)` 是统一口径：

```text
Device(slot) / Host / Disk
```

### 4.3 为什么槽号不能入账本身份

槽可回收复用。若拿槽号当 key：

```text
旧会话槽 7 = 内容 A
槽 7 回收后又分配给内容 B
旧账仍说“内容 A 在槽 7” ⇒ 读取 B = 静默错值
```

因此槽只是绑定；身份永远是 `ChainHash`。

---

## 五、迁移协议：plan / commit，无事务

### 5.1 唯一形状

```text
store.plan_*   → 纯 host 描述：搬哪些、腾多少、丢谁
engine I/O     → swap / dtoh / htod / read / write
store.commit_* → engine 报实际完成结果，store 改账
```

- `plan_*` 任意次调用零副作用；
- `commit_*` 不吃 plan，只接受“实际搬了哪些块”；
- 没有 open/commit/abort 事务对象，没有回滚日志；
- `abort_*` 是 I/O 失败后的**账回滚函数**，不是事务状态。

### 5.2 分层顺序（硬律）

```text
Device → Host        plan_kv_offload / commit_offload
                      snap_offload / commit_snap_offload

Host → Disk          plan_host_spill
                      spill_snap / spill_kv
                      commit_snap_spill / kv_disk_commit_spill

Drop                只有 Disk 也放不下才允许
                      host_relieve / drop_cached
```

**禁止**：

- Device 直接写 Disk（驱逐路径；checkpoint 的复制语义是例外，见 §8）；
- Host 满时直接 Drop，绕过 Disk；
- 未出 plan 就调用 `swap_all_ranks`；
- 只改内容、不改树/宿主/盘账。

### 5.3 部分卸载：按缺口，不按整会话

新请求进入/需要腾槽时：

```text
short = want_free - slots_free
```

只从 idle 会话**链尾**搬 `short` 块：

```text
tail = session.block_hashes.last()
tail_blocks = bank.tail_device_blocks(tail, short)
plan = bank.plan_kv_offload_blocks(tail_blocks)
engine.swap(Out)
commit_offload(actual_blocks)
```

对应 API：

```text
offload_idle_tails_until(...)
offload_idle_session_prefix(..., Some(short))
```

不整会话 close，不整链 prune；保留从根开始的前缀。

### 5.4 配对卸载

部分卸载前先做快照侧：

```text
offload_session_snaps
  → GPU 快照 → Host（Durable）
  → Transient 按定义丢弃
  → 再搬 KV 尾
```

不允许“KV 尾已走、快照还在原地”或“快照走了、KV 还在”的半边资产。

### 5.5 Host 满时的顺序

```text
plan_host_spill(need, protect)
  snaps  : Host 快照 → Disk
  chains : Host KV   → Disk
  → 然后再 Device → Host
```

`snap_offload` 自己也做前置检查：

```text
Host 快照槽为 0
  → snap_host_spill_candidates
  → spill_snap(Host → Disk)
  → 再 plan_snap_offload
  → 只有 Disk 失败才走最后 Drop
```

**盘上已有同键副本**时不需要再写一次盘：直接释放宿主副本，并把状态层
降为 `Tier::Disk`（holder/role 原样保留）。只有盘上也没有副本，才允许
整体 `force drop`。这条与 `abort_snap_onload` 的“盘副本是权威”同律。

---

## 六、一次请求的完整账本路径

### 6.1 进入

```text
submit
  → 会话身份 / token 历史
  → 计算 prompt 的内容身份/块边界
  → 查前缀树：全在 / 部分在 / 不在
```

三种情况都要先做同一件事：

1. 计算**实际可复用的 KV 前缀**（不是提交时的 `cached` 估值）；
2. 计算**缺口**：
   ```text
   missing_kv_pages + generation_pages（32K 级别的生成区）
   ```
3. 把本次命中前缀放进 `Protected.chains`，把恢复快照放进 `Protected.snaps`；
4. 按缺口精确腾位，不做“整会话全清”。

单请求同样走这条账：`reserved = 未驻留 prompt + max_new`（full 生成预算，
不是 2K 地板）。只要这个值 ≤ 当前显存池，准入必须先腾位/下沉，不得
返回 429；只有连单请求本体的 KV 都放不下才是真的硬件容量不足。

### 6.2 召回

```text
Device 命中：直接复用槽
Host 命中：plan_onload → swap In → commit_onload
Disk 命中：fill_kv_window（Disk→Host）→ plan_onload → swap In
```

`plan_onload` 先做**零副作用预检**：

```text
slots_free >= chains.len() ?
```

不够则返回 `Exhausted`，不能先 `host.take` 一半再失败。engine 侧
`store_load` 会：

1. 按本批链保护面重新腾位；
2. 从 idle 尾部部分卸载；
3. 重试；
4. 仍不够才上抛。

### 6.3 生成与收口

```text
turn 内：block_table 持设备槽
turn 末：release_turn_table 归还槽
         block_hashes 保留为 session-local 身份快路
         快照 holder 按 Session/Turn 释放
```

活跃 turn 期间：

- 活跃会话链、布局快照、`last_snap` 进入 `Protected`；
- Turn holder 硬 pin 快照；
- idle 维护也不能把 active/queued 资产当冷缓存。

### 6.4 退款 / 失败

- `ensure_for_len` 先消费 Grant，失败时退款；
- `plan_onload` 失败时把已取的 Host 内容放回；
- `commit_offload/onload` 失败时走 `abort_*` 回滚账；
- 回滚自身失败 = 真不变量破坏，响亮上抛，不伪装可重试。

---

## 七、驱逐与保护

### 7.1 候选面

```text
KV 设备叶 + 引用 = 1
快照：无 holder / 单 Session 软 holder（Turn pin 不参与）
```

### 7.2 出序

```text
冷会话先于热会话
会话内：Transient → History → Tail
同档：EvictPolicy（LRU / LRFU）
```

### 7.3 请求作用域保护

`admission_protect` 只保护真实资产：

1. 所有 active turn 的会话链与快照锚点；
2. 当前 queued/startable turn **实际命中的复用前缀**；
3. 当前 turn 的 `restore_key` / `pending_loads`。

不保护“最近会话整条历史”这种粗粒度面，否则单请求会自锁。

但**迁出 victim 时的 host 让位**必须单独保护“请求自己待回灌的前缀”：

```text
A 在设备、B 在宿主，新请求就是 B
  → plan_kv_offload_blocks_scoped(A, protect = A ∪ B.block_hashes)
  → 宿主让位只能动 protect 之外
  → 只剩 B（保护面）⇒ Exhausted，保留 B
  → 上层改走 A 的设备尾删/其它 victim
```

否则会为了给 A 腾宿主而 drop B，B 请求明明有 KV Cache 却 cold 重算。
**真正的 A↔B swap 走 `SwapKvPlan`**：store 出“A 设备槽 ↔ B 宿主块”的
两段 DMA 片；engine 每批最多 16 块额外申请临时宿主块（当前约 16×542720B ≈ 8.3MiB），先 D2H A→temp，再 H2D B→A
槽，最后 `commit_swap` 原子换绑（槽引用数保持 1），B 的宿主缓冲回收给 A。
没有 scratch 时不做“假 swap”，宁可报 Exhausted 也不能 drop B 的待回灌前缀。

### 7.4 zero-reuse 硬门

同一 session 的新 prompt 可能完全换内容。旧路径以 `cached=0` 直接整链
`ZeroReuse` 清理；现在必须先用 token 公共前缀复核：

```text
common_prefix(session.tokens, queued.prompt_ids) >= 一页
  ⇒ 拒绝 zero-reuse
```

并且：

```text
victim 已经没有设备块（整条在 Host/Disk）
  ⇒ 不从缓存面 drop；换下一个 victim
```

### 7.5 Drop 的最后一级

```text
offload / spill 都没有票
  → host_relieve / drop_cached
```

Host 分支对“宿主副本缺失”幂等：仍然摘树，计入 `host_drop_missing`；
不能让树留下 Host 幽灵等下一次召回才 500。

---

## 八、快照生命周期

### 8.1 holder

```text
SnapHolder = Session(id) | Turn(id)

holders 非空 ⇒ 内容不可 Drop
holders 为空 ⇒ 才是无主缓存
```

- `Session` 软 holder：可下沉 Host/Disk；
- `Turn` 硬 pin：活跃恢复点/capture 目标，不可 Drop、不可被 admission Replace。

### 8.2 角色与温度

```text
Tail    最近尾锚点（最后淘汰）
History 中段历史点（先淘汰）
Transient 生成段边界（逐出即丢，不写盘）
```

共享快照温度 = 所有 holder 的 `holder_use` 最大值；不是单一 `last_use`。

### 8.3 存储层

```text
Gpu / Host / Disk 三态
Host→Disk 用复制/搬家语义；Disk 是内容权威副本之一
```

快照盘文件通过 `SnapKey` 文件名恢复；boot 扫描后补登记 Disk。

### 8.4 配对审计

见 §3.4。任何“盘上有快照、state 不在账”/“state 说 Gpu、设备无槽”/
“快照无 KV 边界”都必须被：

- `check_snapshot_invariants` 报告；
- `reconcile_snapshot_layers` 修正或出账；
- `audit_snapshot_invariants` WARN + 指标。

`reconcile_snapshot_layers` 现在**配对优先于层修复**：盘上快照只有在
`snap_kv_pair(boundary)` 仍存在时才补登记；Host/Disk 快照的边界 KV
已不在树/盘时，整体出账（Host 副本 + 盘账 + 状态账），不再留下
“state 有、KV 边界无”的可复用假锚点。Gpu 孤儿不在这里强删（设备槽归
engine 清），由不变量报告暴露。

---

## 九、磁盘层：扫描、adopt、缩容

### 9.1 boot 扫描

```text
scan_dir_sync  → (key, path, bytes)
scan_index_sync → ChainIndex
```

`ChainIndex` 是“内容 → token 序列”的唯一重建依据；只有内容文件没有索引，
无法重建父子链。

### 9.2 adopt

```text
adopt_disk_boot（不按预算裁）
  → 内容全量入账
  → 按索引逐块重算 ChainHash
  → 遇到缺文件即截断（连续前缀）
  → 注册 Disk 快照到 StateStore
  → reconcile 配对
  → restore_disk_sessions：用 tail ChainHash 派生稳定内部 id，
     把 tokens/block_hashes/prompt_boundary/last_use 放回 SessionTable
     并 set_chain_owner
```

盘上没有 `session_id`；重启后的“磁盘上的 C”不是靠名字恢复，而是靠
`ChainIndex` 的 token 前缀 + tail `ChainHash` 重建出可被
`match_idle_session` 命中的会话账。没有这一步，admission 会
`session_prefix=0`，盘上明明有 C 也会按 cold 处理。

boot 不在扫描阶段按扫描序裁，否则可能先砍掉链根，整链不可重建。

### 9.3 缩容

如果上次盘是 10G、这次配置 5G：

```text
先扫全量 → 计算 used > budget
  → ① 无索引引用的孤儿 KV（最老 mtime）
  → ② 只从“叶”链尾向内部分剔块（历史 checkpoint 是前缀，不是叶）：
       遇到分叉节点（父节点有 ≥2 个不同 child）立即停手；
       单 child 的前缀不是分叉，可继续沿同一条枝删；
       删 KV 边界时同步删该边界上的快照
  → ③ 剩余最老快照
  → ④ 仍超预算 ⇒ WARN 后继续启动（磁盘是 cache，不是请求资源）
```

**禁止整链删除**。树形前缀的根/分叉节点仍被新链引用，整链删除会把
新链一起截断；只允许从各链尾向内削独占块。分叉点以上一个字节都不动，
剩余链仍从根连续。

**磁盘超预算不是启动拒绝理由**。Disk 只是跨重启的 cache；只要单请求的
KV 需求（未驻留 prompt + 生成预算）≤ 当前显存池，就必须能服务。boot 把
能安全删的缓存删掉后，余量仍超预算时只 WARN + 指标，继续 adopt；运行时
写盘再按 LRU 腾位，不阻断请求。

多分叉树不需要单独建“分叉对象”：每条 `ChainIndex` 就是一条 root→leaf
路径；只有 tail 没有被更长索引续写的**叶**参与淘汰（历史 checkpoint 是
同一枝的前缀，不是独立叶）。叶按 index mtime 全局升序，从叶往根走，
第一个**有 ≥2 个不同 child** 的节点就是该叶的停手线；只有一个 child 的
前缀不是分叉，可以继续删。先处理最老叶，但**不把某个分叉整条抽干再碰
下一个**——同一分叉下的新叶仍按自己的 age 参与全局排序，否则会破坏
LRU。

策略唯一产地是 `crates/store/src/boot_trim.rs::plan_boot_disk_trim`；
`Store::plan_boot_disk_trim` 从盘层几何取页宽、KV/快照单块字节与预算
（`BootDiskGeometry`）。engine 只扫描目录、交 `key + mtime`、按计划删除
文件，不参与遍历/排序/淘汰决策。页宽与账域不一致的 `ChainIndex` 在 store
内被过滤，不能参与树/分叉判定（adopt 本来也会跳过它）。

### 9.4 graceful shutdown

SIGTERM / Normal 退出：

```text
pump 停 → flush_kv_on_shutdown
  → active + idle 会话的连续前缀
  → KV checkpoint（设备/宿主）
  → 边界快照
  → host.flush_disk
```

Fatal/Panic 不做刷盘，避免在故障路径上叠加 I/O 风险。

---

## 十、日志与可观测性

所有迁移日志都是 **DEBUG**，按批次/动作打，不进逐块热路径：

```text
[kv-move] verdict ...
[kv-move] idle-offload ...
[kv-move] recall ...
[kv-move] commit-offload / commit-onload
[kv-move] host-spill-before-offload
[kv-move] admit-plan ...
[kv-move] ensure-start ...
[kv-move] core-ensure / alloc-plan / kv-block-ensure
[snap-move] host-full:spill ...
```

关键指标：

```text
store.host.spill_before_drop
store.host.snap_spill_before_drop
store.ledger.ghost_dropped
store.snap.peer_slot_repaired
store.snap.invariant_violation
store.host.relief_blocks
store.host.relief_unknown
```

> `kv.evicted` 只统计树/槽驱逐；Host 分支的 `drop_cached` 走 `drop_entry`，
> 额外看 `host_drop_missing` / `host_relief_blocks`，不能只看 `evicted`。

---

## 十一、实测基线

### 11.1 3×100k 文本，20G 档

```text
A/B/C 首轮冷启动
follow-up cached 99.9%
kv.evicted=0
```

### 11.2 3×200k + 小会话

发现：

- 前两轮 99%+；
- 第三轮 A/F 掉到 53%/49%；
- 根因：Host 满时 `host_relieve` 直接 drop KV，Disk 有余量未先 spill。

对应修复：`plan_host_spill` / `spill_host_kv_for_offload` / 快照前置 spill。

### 11.3 3×50k，缩放档

```text
KV 120k token / Host 4G / Disk 8G
A/B/C 主会话多数 99%+
```

部分批次仍会在极限压力下选择整段重算（cache=0，但不是 500）；
这是容量策略的剩余调优点，不是账本漏记。

### 11.4 关停 / 重启

```text
优雅关停：6 会话 / 2986 块 / 3090 MiB
盘上：KV 5.4 GiB + 快照 2.7 GiB
重启：KV 5255/5255、快照 18/18、17 链
首轮 A/B/C 99%–100%
```

### 11.5 缩容

```text
8G 盘 → 4G 盘
8022 MiB → 2877 MiB
```

> 这组数字来自旧“整链删除”实现，已废弃。现行策略只从链尾剔独占块，
> 遇到分叉点停手（单 child 前缀不算分叉）；缩容后的最终数字待新策略复测。

---

## 十二、未决与边界

1. **极限压力下的整段重算**：3×50k + 小会话在 4G Host / 8G Disk 下仍可能
   出现某个会话第三轮 cache=0。没有 500、没有账本错，但还不是“全部召回”。
2. **已有的 `cached` 估值 vs 真实命中**：准入时 `cached` 是提交估值，最终以
   `session_prefix_hit` / `match_prefix_tagged` 的真实命中为准；两者不一致时
   必须重新算缺口。
3. **快照角色持久化**：盘上快照只存内容，不存 role/session/holder；重启后按
   Durable 恢复，深度/角色依赖重新布局。
4. **capture 与树发布的时序**：capture 早于树发布，不能把“树里已有边界”作为
   capture 硬门；配对检查放在发布后的对账。
5. **checkpoint 复制语义**：`checkpoint` 可以把设备/宿主内容复制到盘，这是
   备份/加速面，不是驱逐迁移；不要和“Device→Disk 直搬”的禁律混淆。

---

## 十三、代码地图

```text
crates/store/src/
├─ store_core.rs              store 组合核心 + 跨域类型
├─ store_core/boot.rs         open / 几何 / MemoryPlan
├─ store_core/admin.rs        准入 / Grant / plan_need
├─ store_core/kv.rs           KV 前缀 / 计划 / 召回
├─ store_core/state.rs        GDN / 快照 / 配对 / 对账
├─ store_core/disk.rs         KV + 快照盘层 adopt/spill/fill/evict
├─ store_core/snapshot.rs     SnapshotStore
├─ store_core/disk_store.rs   DiskStore + DiskLedger
├─ session.rs          Store 会话生命周期组合根
├─ session/agent.rs    AgentSession
├─ session/table.rs    SessionTable
├─ session/           Store 组合根 / SessionStore / 跨账域 protect、snap_layout
├─ kv/                 SlotPool / PrefixTree / ChainCursor
├─ kv_block_store.rs              KvBlockStore + plan/commit 自由函数
├─ host.rs             HostTier
├─ state.rs            StateStore 快照/行
├─ disk.rs             DiskTier
├─ hooks.rs            候选排序 / plan_capacity / Verdict
└─ policy.rs           LRU / LRFU / 驱逐面
```

engine 侧只做：

```text
swap_all_ranks / dtoh / htod / 文件 read/write
  → store.plan_* 取计划
  → 执行
  → store.commit_* 回账
```

**任何 KV / GDN 内容迁移，都必须经过 `StoreCore` 的 plan/commit；不允许旁路。**

---

## 十四、设计律（摘要）

1. 内容身份（`ChainHash`）是唯一身份，槽号/文件偏移只是载体。
2. 快照身份是 KV 边界身份（`SnapKey::at_boundary`），正向/反向都可查。
3. 一域一账；跨域关系在 `StoreCore`，不在 engine 里拼账。
4. `plan_*` 零副作用；`commit_*` 只按实际结果改账。
5. 迁移只允许 Device→Host→Disk；Drop 是最后一层。
6. 部分卸载从链尾开始，按精确缺口，不整会话清空。
7. 快照与 KV 配对卸载；孤儿快照必须被对账出账。
8. 活跃/排队/命中前缀是保护面，不是可驱逐冷缓存。
9. 任何“树说 Host/Disk、两边都没有”的幽灵必须当场摘掉，不能等到召回 500。
10. 缩容在 adopt 前按“孤儿 → 叶链尾部分 → 老快照”裁剪；遇到分叉节点
    立即停手，单 child 前缀可继续删，不整链删除。
