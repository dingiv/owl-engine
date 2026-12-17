# 27B TP2 长上下文卡死：单 rank OOM → TP AR 失步（2026-12-15）

## 现场

双 3080（01:00=rank0/o3，C1:00=rank1/o4）`qwen38_27b-3080_tp2.toml`（DFlash2 d6，
int8 KV，chunk 2048，reserve 1024 MiB）在 agent 长任务 ~100K 上下文卡死。

复现（8145 / 原 114 请求序列）：`/tmp/owl8135-repro.log` 中 rank0 在
prefill chunk 的中间节点后停止 `[tp] AR 注入`，rank1 继续发完剩余 55 个 AR；
随后卡在 `owl_comm_ar_stage_f8_f16` 的 5s 超时链，`cuLaunchKernel` 流队列满。
原持有指标：`tp.ar.r0=66590 / tp.ar.r1=66713`（rank1 多 123 个 AR），
且 `tp.ar.v1.kb320.F16.Prefill` 与 `.Unk` 并列 —— 后者同时暴露 `set_phase`
只设 dev 不设 peer 的相位 bug（peer 恒 `Unk`）。

真实错误在 551s 后才从 `join2` 返回：
`turn 失败:engine: alloc(134217728B / 128.0MiB): DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")`。
失败时 `池 used=19028MiB(高水 19416)/reserved=19584MiB`，驱动 free=65MiB。
根因：commit `200da887` 把持久解释器块池预算从 128 MiB 提到 1024 MiB
（为 PP 首段 host 发射成本）；该缓存块仍记在 server 账上，吃光了
`vram_activation_reserve=1024` 扣除图/warmup 458 MiB 后的运行时余量（566 MiB）。
满上下文 prefill 时一个大小为 71.3 MB 的 MLP 激活按 `size_class` 上取整到
128 MiB，在 rank0 上分配失败；rank0 `prefill_chunk_inner` 早退，rank1 继续发
匹配不上的 AR → 每 AR 5s 超时 × 55 → 551s 卡死并污染流队列。

## 修复

1. `crates/models/src/env.rs`：`block_pool_bytes` 改为按
   `vram_activation_reserve − POOL_GRAPH_WARMUP_RESERVE_MB` 的一半派生
   （`[64 MiB, 1 GiB]`；reserve=1024 → 283 MiB），不再固定吃 1 GiB。
2. `crates/models/src/interpreters/eval.rs::alloc_out`：分配失败时把解释器块池
   的空闲表整批 `drain()` 并真 free 到 server，随后重试一次（保底自救；
   live 块不动）。
3. `crates/engine/src/running/device.rs::set_phase`：同步设置 `peer` 的
   `RankDev.phase` 与 `peer.graphs` 相位，消除 TP 两 rank AR kv_blocks 选择
   （`ar2_cap` 384KiB vs 256KiB）的相位分叉。

## 验证

- release build 绿；`8145` 下 93K prompt 从零 prefill（`req-1797335658863152445`）
  200 完成（74.9s，ct=279），无 `alloc 失败` / `pump 错误`。
- `/debug/metrics` 中 `tp.ar.v1.*.F16.Unk` 消失（两 rank 同相位标签），
  `tp.ar.r0 == tp.ar.r1`。
- 低 reserve 压力试验（reserve 768/512）确认 OOM 路径不再静默；production
  8135 已用修复后的 `target/release/server` 重启并完成 smoke 请求（55 tok，0.35s）。

## 遗留

- 若将来出现非 OOM 的单 rank 错误，`join2` 仍会等对端把已入队 AR 逐个 5s 超时完
  （本次未改 AR 核错误传播/快速取消，属独立加固项）。
- 建议后续把「单 rank 失败 → 对端快速中止 + staging err 广播」做成 TP 协议层门。


## 二次复发与最终修法（2026-12-15 深夜）

第一轮修复（块池预算 / eval 重试 / 相位）后，pi 会话继续跑到 turn 82（prompt
135377，cached 133408，只新增 2545 tok）再次同一 OOM：

- `[vram-ledger] alloc 失败(134217728B / 128.0MiB)` ×2：第一次是池内
  `reserved−used≈485MiB` 碎片化导致 128MiB 连续块拿不到；eval 重试 drain 出
  136MiB 仍失败。rank0 再次早退 → rank1 AR 5s 超时链 → 卡死。
- 进一步查到：① 解释器块池把 71.3MB 的 MLP 中间块按 `next_power_of_two`
  放大到 **128MiB**（每次白占 ~56MB）；② `VLM_MERGED_CACHE_CAP_BYTES`
  256MiB/rank 在长 agent 会话里被历史截图吃满（实测 29 块 / 249MiB，而当前
  prompt 只需 3 张图 26MiB）；③ 默认 CUDA 池碎片化时 `stream.alloc` 直接
  OOM，虽然池里还有数百 MiB 空闲页。

最终修复：
- `crates/models/src/interpreters/planner.rs::size_class`：>16MiB 改按 8MiB
  粒度取整（71.3MB → 72MiB）。
- `crates/engine/src/vision/vlm.rs`：`VLM_MERGED_CACHE_CAP_BYTES` 256→128MiB。
- `crates/backends/cuda/src/server/mod.rs::handle_alloc_inner`：alloc OOM 时
  `sync_and_trim_pool()`（排空四流 + `cuMemPoolTrimTo(0)`）后重试一次，
  回收成功打 `vram-budget` INFO。
- 保留前轮 env.rs 块池预算（reserve 派生，1024 → 283MiB）、eval 重试、TP peer
  相位同步。

验证（生产 8135，新二进制，pi 会话现场）：
- `req-1797344819629867150`（prompt 135516）200，无 OOM；
- pi 客户端随后重试触发 turn 2（prompt 135586，cached=0 全量重建）**94.5s
  prefill 成功**，之后连续 turn 3..10 均 200（cache 99.3%），显存回落
  free 1086/1325 MiB；日志无 `alloc 失败` / `pump 错误` / 未结算。

## 追加：中间轮次 cache miss 的根因与修复（2026-12-16 凌晨）

现场：turn 98/127 等轮 `cached=0` 全量重建（prompt 150957，准入 `复用 10496 / 新增 142515`）。
日志：`[kvmem] session-local 从 hashes 重建(设备前缀) blocks=328`，随后
`[kvmem] 复用面:matched=328 m_raw=0`。

根因：并发测试（同一个 pi 进程产生 13 个临时 session）把池挤满，用户会话
的 KV 前缀被 offload/驱逐；`Store::session_prefix_hit` 重建 session-local 链时
对 `Carrier::Disk` **直接 break**（只接 Device/Host），于是设备前缀之后的块
全部被丢弃，只剩 328 块 → 全量重建。磁盘回灌链路（`fill_kv_window` →
`plan_onload`）本来已经存在，只是这里没让 Disk 进链。

修法：`crates/store/src/session.rs` 的 `session_prefix_hit` 把
`Carrier::Disk` 记为 `None` 占位（与 Host 同等交给 `pending_loads`），由
`execute_begin` 的磁盘回灌路径拉回宿主/设备；不再把 Disk 当断点。
验证：`cargo test -p owl-store --lib` **332 passed**；release build 绿。
