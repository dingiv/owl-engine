# 在飞前缀发布：同前缀请求在首请求 decode 期间命中

**日期**：2026-11-25  
**现场**：双 3080 20G / TP2 / Qwen3.8-27B / DFlash2 d7 / 8135

## 症状

两个完全相同的长 prompt（实测 210K token）先后进入：

- 第一个请求 prefill 完成并开始输出；
- 第二个请求进入时 `cached_tokens=0`（或只有一页），整段重算；
- 第一个请求结束后，第三个相同请求才接近满命中。

用户现场观察到的关键点：**第一个请求已经完整 prefill、开始输出，第二个仍不命中**。  
这说明问题不是“缓存被淘汰”，而是 **prefill 完成后、turn 结束前，目标链根本没有进入共享前缀树**。

## 根因

1. 目标链只在 `turn_end` 的 `store_release → publish_turn_chain` 登记。
   - `crates/engine/src/running.rs::publish_turn_chain`
2. 轮内增量登记 `register_chain_inc_tagged` 只对 `select_partial` 档开启。
   - `crates/engine/src/exec/spec.rs`（原 `if self.boot.cfg.knobs.select_partial`）
   - 3080 档 `select_partial=false`。
3. 因此第一个请求在 decode 期间，245K/210K 的 KV 只存在
   `ActiveTurn.block_table`，共享树里没有 `ChainHash`：
   - 第二个请求的 `match_prefix_tagged()` 看不见；
   - host/disk 层也没有可召回的目录项（尚未成为 cache-owned 条目）。
4. 第二个请求在 `session_busy` 时提交，`cached_hit` 被冻结为 0；
   准入按全量 prompt 预留，210K 场景直接 `no_memory`，或结束后仍按全量估算。

## 修复

### 1. prefill 页边界发布在飞目标链

`crates/engine/src/exec/spec.rs::capture_gdn_snap_tail`：

- 原来仅 `select_partial` 时登记；
- 现在 `prefix_cache=true` 且当前仍是 prefill 段
  （`fed <= prompt_len`、无 rope gap、非 session-local gapped 链）时，
  每个页边界把新增整块 `register_chain_inc_tagged(parent0, ...)` 进共享树；
- 生成段仍只在 `turn_end` 发布，避免把不稳定生成尾写进共享树。

指标：`store.chain.inc.blocks`（210K prompt 实测 6,565 块）。

### 2. 准入前重算排队请求的命中面

`crates/engine/src/sched/scheduler.rs::refresh_queued_cached_hit`：

- 在 `facts_of_queued` / `plan_admission` 之前，用
  `match_prefix_tagged + reuse_face` 重算一次；
- 只升不降地更新 `Turn.cached`；
- 删图/leave-gap 仍走原 `plan_image_leave_gap`，不在这里估值。

这样第二个 210K 请求在首请求仍在 decode 时，准入只按新增 token 预留，
可以共享首请求已发布的 prompt 链，而不是因 `cached=0` 被 `no_memory` 拒绝。

## 实测

### 8,949 token 相同请求

```text
第一个（冷）：cached=32，4.06s
第二个（首请求 active）：cached=8,928 / 8,949，416ms
第三个（串行）：cached=8,928，519ms
```

### 210,141 token 相同请求

```text
第一个（冷）：cached=32，162s
第二个（首请求 active，忽略 EOS 生成 300 tok）：
  cached=210,112 / 210,141，14.4s
```

第二个在第一个 turn 尚未结束时启动并完成，证明：
**prefill 发布 + 准入重算后，200K 级同前缀请求可以在首请求 decode 期间命中。**

## 注意

- 200K 级两个请求不能各自完整占一份池；命中后第二者只新增生成段，
  共享 prompt 链的块引用，因此可以并发。
- 仍保留 `session_busy` 的保守初值；准入前刷新是唯一新增的预算修正点。
- 生成段不提前发布是刻意保守：客户端回填生成文本后前缀会变，提前发布
  容易制造不可复用的尾部条目。

## 附：快照节奏修复与 100K 子前缀

检查中发现 `SNAP_EVERY` 的周期计数借用了 `sel.boundaries()`，而该计数只在
`coverage_analyze()` 中推进；3080 现役档 `select_decode=false` /
`coverage_probe=false` ⇒ 周期锚点实际从未拍，只剩首块 + 末边界 + 消息边界。

修复：
- `SelectRuntime` 增加独立的 `prefill_boundaries` 计数（`note_prefill_boundary`）；
- `phases.rs` 的 `snap_keep` / `index_now` 改用该计数，不再依赖选择面。

实测（8,519 tok 完整 prompt，随后发它的 4,294 tok 前缀）：

```text
完整：cached=32（冷）
4,294 前缀：cached=4,128（命中 4,128 边界快照）
```

所以 100K 子前缀现在会命中到 **100K 之前最近的 4K 快照边界**
（约 98,304），尾部约 1.7K 重算；精确 100K 仍需要 100K 处恰好有快照。

淘汰模拟 demo：

```bash
cargo test -p owl-engine --lib snapshot_management_eviction_demo -- --nocapture
```

输出要点：前 30 张全部是 Tail（后端稠密）；第 9 张开始时 4K 旧点滑出
8 张尾窗并 `Tail → History`；第 31 张起 `admit_snap` 从 History 内部
按相邻 gap 和最小的密集处淘汰（均匀布局下为 8,192、16,384、24,576…），
当前 Tail 与首尾端点保留。最终 `live=30 / history=22 / tail=8 /
evicted_was_tail=10`。另有 dense cluster 段：20K/20.4K/20.8K 中优先淘汰
20.4K，而不是最老的 4K。

## 附：快照配置三件套

`[store.gdn]` 现在用三个独立计数描述快照预算（不再需要隐式比例）：

| 键 | 含义 |
|---|---|
| `snap_session_cap` | 单会话持久快照总数（Tail + History，所有层） |
| `snap_tail_keep` | 其中最近连续保留的稠密 Tail 张数 |
| `snap_session_device_cap` | 其中最多同时驻留 GPU 的持久快照张数（0 = 不额外限制） |
| `snap_host_prewarm` | boot/idle 预落页的宿主落脚块数（0 = 不预热；见 2026-11-25 TTFT 优化） |

全局 `snap_device_slots` 仍是整个 GPU 快照池的槽数；
`snap_session_device_cap` 是“单会话最多占其中多少张”的护栏。

校验：

- `snap_session_device_cap > 0` 时必须 `<= snap_session_cap` 且 `<= snap_device_slots`；
- `image_evict=true` 时还必须 `>= snap_tail_keep`（Tail 连续段必须全在 GPU）；
- 超限时只在该会话的 GPU History 内部按 gap 密度淘汰；GPU History 空后才动 GPU Tail；
  宿主/盘副本不参与这一层替换。

当前 3080 档：`snap_device_slots=12 / snap_session_cap=30 / snap_tail_keep=6 /
snap_session_device_cap=8 / snap_host_prewarm=12`。
