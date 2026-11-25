# 2026-11-25 硬预算误拒：池内 free 页必须计入可用量

> 现场：3080 TP2，单请求在飞，前端收到
> `PoolExhausted: vram-hard-budget(驱动 free − reserve) 需 10485760B 余 7995392B`。
> 状态：**已修**；未提交。

## 1. 现场

日志：

```text
硬预算拒发 10485760B / 10.0MiB:PoolExhausted: vram-hard-budget(驱动 free − reserve)
需 10485760B 余 7995392B
‖ 池 used=19359MiB / reserved=19648MiB
‖ 驱动 free=29MiB/total=20105MiB
‖ 引擎 live=38380MiB
```

同一时刻：

```text
池 reserved - used = 289MiB   ← 默认池里已有可复用 free 页
驱动 free          = 29MiB
```

`cudaMallocAsync` 会先吃默认池的 free 页，不会消耗驱动 free；判据却只算：

```text
avail = 驱动 free - reserve
```

于是 10MiB 的分配被拒，尽管池里有 289MiB 可复用。这不是“真的没空间”，
是硬预算门漏算了池内 free。

## 2. 修复

`crates/backends/cuda/src/state.rs`：

```text
driver_avail = free_est - reserve
pool_free    = pool_reserved - pool_used
avail        = driver_avail + pool_free
```

- 池 free 是**已向驱动映射、可直接复用**的内存，不消耗驱动 free；
- 只有 `n_bytes > driver_avail` 时才读池账（池账是 4 次
  `cuMemPoolGetAttribute`，不能塞回每次 alloc 的热路径）；
- 错误文案改为
  `vram-hard-budget(驱动 free − reserve + 池 free)`，避免再误读成“驱动完全没空间”。

新增纯函数/测试：

```text
VramGuard::alloc_avail(free_est, reserve, pool_free)
vram_guard_counts_pool_free_pages
```

覆盖现场数值：

```text
free=8MiB, reserve=20MiB, pool_free=289MiB
=> avail=289MiB（10MiB 请求通过）
```

## 3. 硬压力兜底

`crates/engine/src/running.rs::pressure_need`：

```text
driver_below_reserve() ⇒ 即使池水位看起来健康，也目标淘汰一条 GPU 快照
```

并把 `Need.snap_bytes` 从单 rank 的 `snap_bytes()` 改为一条快照总字节
`snap_file_bytes()`（TP2 两平面）。这样：

- `relieve_pressure` 不再只报“目标腾 0 快照”；
- 真的撞硬墙时，至少先释放一条 GPU 快照（可下沉宿主/盘，失败才丢）；
- 下一次分配可以从新腾出的池 free 页继续。

## 4. 验证

```text
cargo check -p owl-cuda -p owl-engine        通过
cargo test -p owl-cuda vram_guard_counts...  1 passed
cargo test -p owl-store prewarm              2 passed
cargo build --release -p server              通过
```

现场 8135 已重启到包含该修复的 release；boot 快照预热 12 块。

## 5. 仍待观察

- 真实长会话/多会话压到下仍要确认 `vram-budget` 不再出现；
- 若池 free 也为 0，`PoolExhausted` 仍然是正确终态；但此时
  `relieve_pressure` 会先淘汰 GPU 快照，不会只报 0 目标；
- 后续可把 `vram_guard_with_reclaim` 与 `relieve_pressure` 的
  “快照淘汰 → trim → 复判”做成同一条循环，覆盖当前 turn 内的大额分配。
