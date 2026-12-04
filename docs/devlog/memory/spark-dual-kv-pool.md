# Spark 双 KV 池：full base + sliding SWA（设计，2026-12-02）

> 状态：**P1 + P2a + P2b + P3 已落地（2026-12-03）。** 32k KV 池 4608 → 1331 MiB，
> 冷 32k / 1850 / 短上下文均过；前缀命中时回灌最近 512 tok 窗口，
> 32k 命中仍答 ORANGE（0.24s；回灌 512 tok）。
> 参考实现：`packages/llama.cpp-spark` 的 `llama_kv_cache_iswa`
> （Spark2_5 fork；1.7B/28 层；4B/36 层未在该 fork 显式验证）。

## 1. 问题

Spark-X2.6-4B 是 36 层 dense attention：

```text
27 × sliding(512) + 9 × full
```

当前 owl 的 `KvBank` 给**每个 full mixer 层**分配完整 `nb` 页，
36 层共享一个 `bt`：

```text
KV 池 = 36 × 32768 token × 147456 B/token ≈ 4.5 GiB
```

但 sliding 层只需要最近 512 个 key/value；其余历史永远不会被读到。
这是结构性浪费，不是调优问题。

## 2. 参考：llama.cpp 的 ISWA 双 cache

`src/llama-kv-cache-iswa.cpp`：

```text
kv_base:
  filter = !is_swa(layer)
  size   = kv_size（完整 ctx）

kv_swa:
  filter = is_swa(layer)
  size   = min(kv_size, n_swa * n_seq_max + n_ubatch)
           pad 到 256
```

`build_attn` 按 `is_swa(il)` 选择：

```text
is_swa(il) ? kv_swa : kv_base
is_swa(il) ? swa_mask : base_mask
```

即：

- 9 个 full 层用完整 base pool；
- 27 个 sliding 层共用一个 SWA pool；
- SWA pool 只保留窗口 + 当前 batch；
- 不是 27 个独立 512 池，也不是 27 个 32k 池。

32k 下的 owl 估算：

```text
full 9 层: 9 * 4096 B/token * 32768 ≈ 1.125 GiB
SWA 27 层（1024 cells）: 27 * 4096 * 1024 ≈ 108 MiB
合计 ≈ 1.23 GiB
```

相对当前 4.5 GiB，潜在节省 **3.1–3.3 GiB**。

## 3. 当前 owl 的绑定点

| 位置 | 现状 | 双池影响 |
|---|---|---|
| `crates/engine/src/mem/state.rs::KvBank` | `kvs: Vec<KvBlocks>`，每 full 层一对；`bt: Bytes` 全局一张 | 拆 `full_kvs` / `swa_kvs`，加 `bt_full` / `bt_swa` |
| `StatePool::alloc_pages` | 每层按同一 `nb_kv/page` 分配 | 按层池别分配不同页数 |
| `PoolPlan`/`AllocCtx` | 一个 `nb`/`nb_kv` | 增加 `swa_pages` / `swa_tokens` / `n_swa` |
| `Model::layer_ctx` | `kvi` 递增，取 `ctx.kvs[kvi]` | `ctx.kvs` 改为 36 项按层绑定，模型层不变 |
| `KvBuffers.block_tables` | full 链的 `bt` | sliding 层用 `bt_swa`，full 层用 `bt_full` |
| scheduler / store | 一条 full 链块表 | full 链仍一条；SWA 另维护窗口表 |
| prefix cache | `reuse_face` 复用整段 KV | full 层可复用；SWA 层只能复用/重算最近窗口 |

**关键边界**：`Model` 只认 `ForwardCtx.kv`，不认池别；池别由 engine 在
构造 `KvBuffers` 时绑定。这样 attention/decoder 不需要知道 Spark 的
`layer_windows`，也不会把「模型事实」和「池策略」混在一起。

## 4. 目标接口（草案）

### 4.1 池计划

```rust
pub(crate) struct KvPoolPlan {
    /// full mixer 层数（9）
    pub n_full: usize,
    /// sliding 层数（27）
    pub n_swa: usize,
    /// full 池页数（现有 nb）
    pub full_pages: usize,
    /// SWA 池页数 = ceil(swa_cells / page)
    pub swa_pages: usize,
    /// sliding 窗口 token 数（512）
    pub swa_window: usize,
    /// 当前 batch 最大 token 数（给 SWA 池留写余量）
    pub swa_batch: usize,
}
```

`swa_cells` 口径与 llama.cpp 对齐：

```text
swa_cells = min(full_pages * page,
                swa_window * pool_sessions + swa_batch)
            再按 page 向上取整
```

### 4.2 层绑定

`ModelSpec.layer_windows` 已是模型事实；engine 侧派生：

```rust
enum KvPoolKind { Full, Swa }

fn kv_pool_of(layer: usize, windows: &[usize]) -> KvPoolKind {
    if windows.get(layer).copied().unwrap_or(0) == 0 {
        KvPoolKind::Full
    } else {
        KvPoolKind::Swa
    }
}
```

`StatePool::kvs()` 返回按**模型层序**的 36 个 `KvBuffers`：

```text
layer 0..3  -> swa_kvs[0..]
layer 3     -> full_kvs[0]
...
```

`attention::layout` / `Model::layer_ctx` 不改；`kvi` 仍按 full mixer 递增，
只是 `kvs[kvi]` 已绑定到正确的池块和页表。

### 4.3 SWA 页表与槽

第一阶段建议 **窗口表 + 环形物理页**，不改 attention 核：

- `bt_swa` 是持久块（图指针稳定），内容按 chunk 重写；
- 对每个 query 行 `t`，窗口起点：

```text
w0 = max(0, pos[t] + 1 - swa_window)
```

- 窗口相对页 `j` 映射到逻辑页 `w0/page + j`，再映射到物理环页
  `logical_page % swa_pages`；
- 写入 slot = `pos % (swa_pages * page)`；
- `kv_lens` 传 `min(pos+1, swa_window)`；
- 现有 paged/FI 读核不改，只吃 `block_tables` + `kv_lens`。

这个方案把“窗口”表达成**页表内容**，而不是改核的寻址公式；代价是
`bt_swa` 每个 chunk 需要一次 host 侧表构造 + 设备写（与 `bt` 同量级）。

**待验证点**：prefill chunk 内不同 query 行的窗口表是否都需 [T, nb]
（现有 full `bt` 常为 [1, nb]）；若核只吃单表，需要按 chunk 末尾窗口建表
并用 mask 裁掉越窗行，或在 prefill 末页拆小 chunk。

### 4.4 前缀缓存

`reuse_face` 是 full 链的单源，不能直接套到 SWA：

- **full 层**：仍用现有内容树 + 块表复用，长前缀可整段命中；
- **SWA 层**：命中面 `m` 超过 512 时，不恢复旧 SWA KV；只重建最近
  `min(m, 512)` token 的窗口（或把这些 token 重新 prefill 一次）；
- 若命中面 `m <= 512`，SWA 窗口就是命中面本身，可以直接回灌；
- `cached_tokens` 仍按 full 层的复用面计；SWA 重算窗口不改变
  usage 语义，只影响 prefill 实际 token 数。

**P3 实现（2026-12-03）**：首个主 prefill chunk（`base == cached_start`）之前，
把 `[cached_start - min(cached_start, window), cached_start)` 重算一遍。
全层 K/V 写入同一会话链（full 层值确定、可覆盖），SWA 层得到正确最近窗口；
不推进 `fed` / 不改会话账。窗口长度 = `KvLayerPlan.window`（Spark 512）。
日志 `[swa-p3] 前缀窗口回灌`，指标 `kvmem.swa_recompute_tokens`。
限制：`select_partial` 的视图链带洞 ⇒ 跳过回灌并 WARN；VLM 图未覆盖。

## 5. 分阶段

### P1：分配与层绑定（不改行为） ✅ 2026-12-02

- 已加 `KvLayerPlan` / `KvPoolKind`；Spark = full 9 / swa 27，Qwen = full 16 / swa 0。
- `StatePool::alloc` 显式接收 `layer_windows`；`KvBank` 持有计划，boot 打印计划。
- P1 仍让所有层按 full 页数分配（`swa` 暂 = full），**显存/输出逐字不变**。
- 门：`kv_layer_plan_splits_full_and_swa_by_model_facts` 单测；Spark/Qwen boot 与输出通过。

### P2：SWA 池真缩容 + 环形页表（前置：图槽双化）

**2026-12-02 实测前置**：decode 图当前只有**一个** `kv_slot` 输入
（`exec/phases/decode.rs::decode_step_inputs`）和一个 `bt`/`sel_pt` 页表；
图内所有层共享。SWA 层需要 `slot_swa = slot % (swa_pages*page)` 和
`bt_swa = bt % swa_pages`，不能靠单个输入同时服务 full/SWA。
因此 P2 必须先加 **`kv_slot_swa` / `bt_swa` 图输入槽**（或按池拆图），
再缩 `swa_pages`；否则只能维持 `swa_pages = full_pages`（P1）。

**P2a（已落，2026-12-02）**：

- `KvBank.bt_swa` + `layer_pages`；
- `write_bt` 同步写 `bt_swa`（全链长度；P2b 起值为逻辑页 `i % swa_pages`）；
- decode 图增加 `kv_slot_swa`，prefill 增加 `slots_swa`；
- `KvBuffers` 按 `kv_is_swa` 选 `slots` / `block_tables`；
- P2a 仍 `swa_pages = full`，行为/显存不变（Spark 32k/前缀、Qwen smoke 通过）。

**P2b（已落，2026-12-03）**：

```text
swa_pages = ceil((window 512 + prefill_chunk 1024 + tail_merge 128 + page 32) / page) = 53
KV 池 = 9 full 层 × 128 MiB + 27 SWA 层 × 6.625 MiB = 1330.9 MiB
```

两个根因：

1. **K0 用了全量池物理槽**：`Attention::forward_prefill_decl` 取
   `ctx.kv_slots`（全量 chain 的物理槽）写 SWA 层；SWA cache 只有 53 页，
   长 prompt 的物理页号直接越界。改为按层取 `KvBuffers.slots`（engine
   已按 `kv_is_swa` 绑好逻辑环槽）。
2. **页表按物理页取模**：`bt_swa[i] = bt[i] % swa_pages` 与写入槽
   `physical_slot % swa_cells` 只在全量链从 0 连续时自洽；store 的块号
   带任意基址 / 非连续，短上下文碰巧过，长上下文错页。改为纯逻辑环：
   `bt_swa[i] = i % swa_pages`，写入 `slot = absolute_pos % swa_cells`。

实测（4080 / Spark-X2.6-4B / f16）：

```text
short capital (25 tok)                         -> Hefei
1.85k cold (1673ish text)                      -> ORANGE
32k cold (32760 tok)                           -> ORANGE, 6.85s
same 32k again (cached=32736)                  -> ORANGE, 0.11s
40-token decode after 1.8k                     -> 正常
KV 池                                          4608 -> 1330.875 MiB
进程 used                                      13074 -> 9838 MiB
Qwen38-27B 4080 smoke (2+2)                    -> 4
```

限制：

- `pool_sessions > 1` 时显式拒启（SWA 环需要逐会话基址；当前只做单会话）。
- 前缀缓存 P3 已按窗口回灌最近 512 tok；同尾/追加/分支命中安全。
  `select_partial` 视图链不参与（Spark × KVMem 已 boot 拒启）。
- `qkv_fuse=true` 已接 Spark：新增无 qk-norm 的 `owl_rope_kv_insert_f16_knhd`；
  per-head scalar gate 仍在 attention 后独立应用。

### P3：前缀缓存窗口感知 ✅ 2026-12-03

- full 层沿用 `reuse_face`；
- 首 prefill chunk 前回灌最近 `window` tok（Spark 512）；不推进 fed/会话账；
- 记录 `kvmem.swa_recompute_tokens`；
- 验收：32k cached=32736 仍答 ORANGE（回灌 512 tok，端到端 0.24s）；
  1.85k cached=1824 回灌 512 tok，仍答 ORANGE。
- 限制：Spark 档 KVMem 已 boot 拒启，无 `select_partial` 视图链；VLM 图未覆盖。

### P4：可选优化

- `swa_full` 诊断档：强制 SWA 池 = full，作为 A/B 对照；
- 共享 `bt_swa` 的 batch 表；
- 若核支持，改为 ring slot 直读，省掉每 chunk 表重写。

## 6. 验收

```text
P1:
  Spark/Qwen 短输出逐字不变
  weights/KV 账不漂移

P2 ✅:
  KV 占用 4608 -> 1330.9 MiB（32k / 53 页）
  32k cold ORANGE；1.85k cold ORANGE；短上下文不变
  32k repeat cached=32736 ORANGE
  T=576/W512 sliding probe PASS
  Qwen smoke 2+2 -> 4

P3 ✅:
  32k 满池 cached=32736 + ORANGE（回灌 512 tok，0.24s）
  1.85k cached=1824 + ORANGE（回灌 512 tok）
  `swa_recompute_tokens = 512/命中`
  Qwen full/DFlash2 短 smoke 不变
```

## 7. 风险 / 待决

1. **prefill 单表 vs 逐行表**：现有 `bt` 形状与核的行选择语义需先钉死；
2. **图捕获**：`bt_swa` 必须持久块、地址恒定，内容每 chunk 重写；
3. **store 账**：SWA 页不能进 full 链的 `slots_free`/`Need` 统计，
   否则 admission 会把窗口池当成完整池；
4. **eviction**：full 链驱逐不影响 SWA 环；SWA 环覆盖写不需要 host/disk；
5. **prefix cache**：SWA 命中面 >512 的恢复策略（重算 vs 回灌）必须显式，
   不能沿用 full 的 `reuse_face`；
6. **4B vs 1.7B**：llama.cpp fork 只显式覆盖 28 层；本设计以 4B 的
   `layer_windows` 为准，不依赖 fork 的 `LLM_TYPE`。
