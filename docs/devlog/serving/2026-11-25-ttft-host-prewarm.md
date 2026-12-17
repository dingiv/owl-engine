# 2026-11-25 TTFT 优化：宿主快照块预热与热块下沉

> 范围：OWL 3080 TP2（8135，`Qwen3.8-27B` AWQ-INT4 + DFlash2 d7）。
> 目标：不再因为 prefill 槽满就无条件丢旧快照，同时不把宿主大块缺页重新塞进 TTFT。
> 状态：**第一阶段已落地并通过三会话实测**。

## 1. 问题

原 TTFT 保护（2026-11-18）：

```text
prefill 且首 token 预算 <= 8s
+ 设备快照槽满
=> 直接丢设备最冷快照，不落宿主
```

它是为一次 `srv.swap.out.put` 5.8s 加的。后续复核确认：

- 159 MiB 的 D2H 裸拷贝只有几十 ms（实测 `srv.swap.out.dma` p99 ~200ms 以内）；
- 5.8s 的慢点在 **pageable 宿主块的首次分配/逐页缺页 + 内存压力**；
- 把“宿主分配异常”泛化成“prefill 槽满就丢缓存”，会用前缀命中率兜底，代价过大。

2026-11-25 先尝试直接删除保护门，3080 上立刻回归：

```text
prefill 槽满 -> 正常 host/disk 票
-> HostBlock::zeroed(159MiB pageable)
-> 首次写缺页
-> 首 token 严重超时
```

因此不能简单删保护门，必须先把宿主落脚路径变快。

## 2. 方案

### 2.1 宿主快照块预热

`HostTier` 增加：

```rust
HostBlock::prefault()       // 逐页写 0，把匿名零页落实到物理页
HostTier::prewarm(target)   // 保证 free list 有 target 块已落页
HostTier::free_buffers()    // 只数已预热的空转块（不等于预算余量）
```

`StoreCore` 暴露 `prewarm_snap_host` / `snap_host_free_buffers`。

配置：

```toml
[store.gdn]
snap_host_prewarm = 12   # 必须 <= snap_device_slots；0 = 关
```

3080 档：

```text
snap_device_slots = 12
snap_host_prewarm = 12
```

12 块 × 151.9 MiB ≈ **1.8 GiB** 宿主内存。boot 时一次性落页；之后每次 turn
收尾最多补 2 块，把成本摊到没有首 token 在等的窗口。

### 2.2 热块优先的保护门

`store_state_slot` 中：

```text
tight_prefill:
  有预热宿主块 -> 正常 host/disk 下沉（不再丢缓存）
  无预热宿主块 -> 保留原来的保护性丢弃
```

也就是说，直接丢弃从“首选”降为“热块也用完后的最后兜底”。

新增指标：

```text
store.snap.prefill_offload    # 紧 prefill 下沉耗时直方图
store.snap.host_prewarm       # 预热新建块数
store.snap.prefill_drop       # 仍走到最后兜底的次数
```

## 3. 实测

机器：3080 TP2，配置 `snap_device_slots=12 / snap_session_device_cap=8 /
snap_session_cap=30 / snap_tail_keep=6 / snap_host_prewarm=12`。

### 3.1 boot

```text
[INFO] 状态快照域三层化:快照 12 槽 × 79626240B/条 · 共享宿主总池 13312.0MiB
[INFO] 快照宿主预热:目标 12 块 · 本次新建 12 块 · 151.9MiB/块
```

进程 RSS 增加约 1.8 GiB；`AnonHugePages` 同步增长，说明预热块已落页。

### 3.2 三会话压力

构造三个不同前缀会话，制造“全局 12 槽满 + 第三会话紧 prefill”：

| 会话 | prompt token | TTFT | prefill |
|---|---:|---:|---:|
| s1 冷 | 71,033 | 33.73s | 33.60s / 2113 t/s |
| s2 冷 | 42,536 | 20.08s | 18.24s / 2330 t/s |
| s3 紧 prefill | 4,342 | **2.18s** | 1.96s / 2204 t/s |

指标：

```text
prefill.bnd       p99 = 34.6ms
store.snap.prefill_offload count=2 avg=32.6ms p99=33.1ms
store.snap.prefill_drop    0
```

日志中不再出现：

```text
TTFT 保护:prefill 首 token 预算 <=8000ms,快照槽满 ... 直接丢设备最冷 ...
```

对比改造前同机基线：

```text
prefill.bnd p99 = 293ms
srv.swap.out.put p99 = 88ms（另有 5.8s 异常尾部）
```

紧 prefill 的宿主下沉现在稳定在 **~33ms**，不再触发秒级 TTFT。

## 4. 代价与边界

- 宿主多驻留约 1.8 GiB 预热块；对 13 GiB 共享宿主池约 14%。
- boot 多一次落页；turn 收尾最多补 2 块（约几十~百毫秒级尾延迟）。
- 预热块耗尽后仍会走保护性丢弃（`store.snap.prefill_drop`），这是下一阶段的入口。
- 当前仍是**同步** D2H；真正的零丢弃需要：
  - handoff 设备槽（当前 capture 不等 victim 槽）；
  - TP2 双 rank 的异步完成屏障；
  - 预分配宿主环 + 超时/失败回退。

## 5. 代码位置

- `crates/store/src/host.rs`：`prefault` / `prewarm` / `free_buffers`
- `crates/store/src/store_core/state.rs`：`prewarm_snap_host` / `snap_host_free_buffers`
- `crates/engine/src/engine.rs`：配置映射、boot 预热、校验
- `crates/engine/src/running.rs`：turn 收尾回补、热块优先、下沉耗时指标
- `crates/shared/src/config/mod.rs`：`[store.gdn].snap_host_prewarm`
- `profiles/qwen38_27b-3080_tp2.toml`：`snap_host_prewarm = 12`

## 6. 下一步

1. 用真实 pi agent 流量观察 `store.snap.prefill_drop` 是否归零；
2. 若仍出现，再上 handoff 槽 + TP2 异步 D2H；
3. 评估把 `snap_host_prewarm` 推广到 3090 / 4080 档（按设备槽数取小）。
