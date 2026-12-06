# Qwen4 loader：bank 批量拷贝 + 冷盘预取（2026-12-05）

> 工作树 `packages/owl-worktrees/qwen4-35b-a3b`（分支 `feat/qwen4-35b-a3b`，未 commit）。
> 目标：CPU 只做装载/搬运，不在逐元素/逐行路径上付 trait、锁、madvise 税；
> 专家 FP8 仍由计算核原地消费，不做 CPU 解量化。

---

## 0. 一句话结论

Qwen4 官方 FP8 单 rank（18.99 GiB / 1131 键）装载：

```text
优化前   89.27s
第一刀   19.13s   bank 批量拷贝（down 列窗口不再逐行调 trait）
第二刀   12.71s   SafeTensors 后台 MADV_WILLNEED 预取
第三刀    7.02s   bank 批量口不再逐 expert DONTNEED（跨 rank 复用页缓存）
```

TP2 两 rank **并行**装载（生产 `service::boot` 本来就是双线程）：

```text
warm page cache：顺序 19.96s → 并行 9.78s → shard-aware 9.93s
cold disk：      顺序 107.26s → 并行 76.71s → shard-aware 31.09s
```

**shard-aware 预取**：每个 rank 只 `WILLNEED` 自己会拷的 expert 窗口
（gate/up 行窗口、down 列窗口），不再让 rank0 按全量 expert 预读；
`mincore` 按窗口判断 warm，≥90% resident 就跳过 `WILLNEED`（避免 warm 档
6 万段 syscall 的 2.4s 白付）。

**生产端到端（release server，正常启动、不清缓存）**：

```text
旧版（rank0 全量预取）：进程启动 → /health 200 = 8.96s
shard-aware 预取版：      进程启动 → /health 200 = 9.65s
  TP2 分片装载：9.28s（rank0 8.58s / rank1 7.52s，并行）
  TP2 装配完成：9.41s
```

最新 load-only 暖档（per-map `mincore` 跳过）9.71s；冷档 31.09s。

冷盘受单盘随机读限制（38GB 两 rank 本地窗口 + rank0 全量预取），并行仍有
1.4×；热页缓存下 CPU/DMA 并行收益接近 2×。

---

## 1. 病根（逐键分相实测）

`OWL_QWEN4_LOAD_TAP=1` 打开 `StderrTap` 后，baseline 的 89.27s 分布：

```text
convert   85.02s   ← 几乎全部
bank      86.26s   （240 个 bank）
  down    78.31s   （80 个 down 权重+scale；单 bank 1.9–2.5s）
  gate/up  7.95s
dense      3.01s
```

`down` 的 TP2 列窗口在 `Qwen4BankSource::copy_part` 里是：

```text
源 down [H, I_full] → 本地 [H, I_local]
每行只取 I_local 个连续列（I_local=256B），逐行调用
inner.copy_native_into(...)
```

于是每个 expert 2048 次、每个 bank 256 expert、40 层：
**约 1570 万次** trait 调用 + 索引锁 + `madvise`，每次只搬 256B。
这不是 FLOPs 重，而是**调用/页回收碎化**。

gate/up 虽然每 expert 一次 512KB 连续拷贝，但 `DONTNEED` 在每 expert 后
释放源页，下一次 bank/rank 又从盘上读；TP2 两个 rank 各读一遍。

---

## 2. 改动

### 2.1 `WeightSource::copy_native_many`（新批量口）

`crates/models/src/module.rs`

```rust
pub struct NativeCopy<'a> {
    pub key: &'a str,
    pub src_offset: usize, // 元素
    pub dst_offset: usize,
    pub rows: usize,
    pub row_len: usize,
    pub src_stride: usize, // 源行距；连续段 = row_len
    pub dtype: Dtype,
}
```

- 默认实现逐行调 `copy_native_into`（所有源可用）；
- mmap 源覆写：**索引锁只取一次**，每段只做一次页回收；
- 支持 `rows=1` 连续段与 `rows>1` 二维窗口。

### 2.2 `Qwen4BankSource` 整 bank 映射

`crates/models/src/formats/qwen4_bank.rs`

```text
gate/up: rows=1, row_len=local_part, src_stride=local_part,
         src_offset=slice_id * local_part
down:    rows=H, row_len=I_local, src_stride=I_full,
         src_offset=slice_id * I_local
scale:   同构，按 128 块网格（H/128 × I_local/128）
```

一次 bank 只构造 256 个 `NativeCopy`，交给源批量执行；半 expert 段仍回退
旧逐段路径（不猜边界）。128MB 装载分块与 expert part 对齐时也走批量口。

### 2.3 `SafeTensorsSource` 批量实现 + 预取

`crates/models/src/formats/safetensors.rs`

- `copy_native_many`：先整体验界（dtype/越界/目标尺寸），再逐行 memcpy；
- 批量口**不逐 expert `DONTNEED`**：Qwen4 两 rank 读同一份 60GB 检查点，
  rank0 释放的页 rank1 还要再读；本机 108GB RAM，保留页缓存更划算；
- `prefetch`：后台线程对每个将读物理条目发 `MADV_WILLNEED`，与 CPU 拷贝
  重叠；`prefetch_many` 按 `(key, src_offset, rows, stride)` 只预取本地窗口；
  `resident_ratio_range`（`mincore`）跳过已热区间；`prefetch_finish` 收线程。

`crates/models/src/formats/mmap.rs` 新增 `Mmap::willneed`（页对齐 +
`MADV_WILLNEED`）与 `Mmap::resident_ratio_range`（`mincore`，warm 跳过）。

---

## 3. 分刀实测

| 步骤 | 单 rank 键循环 | bank | down |
|---|---:|---:|---:|
| baseline | 89.27s | 86.26s | 78.31s |
| bank 批量 | 19.13s | 17.20s | 5.13s |
| + 预取 | 12.71s | 10.09s | 5.65s |
| + 不逐 expert DONTNEED | **7.02s** | **5.18s** | **2.57s** |

TP2 引擎门（load-only 集成门，warm cache）：

```text
[qwen4-load] rank0 9.34s
[qwen4-load] rank1 8.80s
[qwen4-load] total 9.78s parallel=true
```

生产 boot 的 `service/boot.rs` 在 `world=2` 时用 `std::thread::scope` 双线程
各跑一个 `current_thread` runtime 调 `load_rank`；本次只是把 Qwen4 测试门
从顺序装载改成同形并行。

---

## 3.1 PLE 20.48GB 表装载（2026-12-05，`qwen4_ple=true`）

PLE 表 = 128 shard × 1,250,028 行 × 128 维 F8，19,531 MiB，装进
`PleHostTable`（pinned host + UVA，零显存）。装载器改进：

```text
PleHostTable::bytes_mut / rows_mut   直接写 pinned host 段
                                     （去掉 160MB 堆 buf 的第二次拷贝）
128 shard 8 路并行直写               每线程写不相交行块
copy_native_into_retain              保留源页，后续启动可复用
```

**专用 loader**：`crates/engine/src/ple_table_loader.rs`（不再是
`exec/ple.rs` 里的一坨）。锚点账一行打全：

```text
[ple-table] qwen4: open 0.107s + scale 0.000s + host_alloc 15.14s
  + copy 5.81s = total 21.06s · 160003584×128 F8 / 128 shard × 19.1 GiB
  / 8 workers · 3.28 GiB/s · shard min/p50/max 163.9/357.2/812.1ms
  · slowest #0 812.1ms
```

**卡点定谳：`cuMemHostAlloc` 19.5GB = 15.14s（72%），不是磁盘、也不是拷贝。**
copy 已 5.81s / 3.28 GiB/s；8 路并行后单 shard p50 357ms，最慢 #0 812ms。
rank1 attach 0.00s（UVA 挂同一段，零读盘/零分配）。

完整 `qwen4_ple=true` 启动（release，正常启动）：

```text
文本权重（TP2 并行）  28–35s（页缓存状态影响大）
PLE 表                 21.06s（其中 host_alloc 15.14s）
TP2 装配完成           53.92s
端到端 / health        54.11s
```

对比 PLE off 的 ~9s：**PLE 表不是免费项**；20.48GB 表 + 20GB pinned
会挤压文本页缓存。nvidia-smi 仍显示每卡 ~20.2GB（权重+池），**PLE 表
不在显存**；host `Shared` 增加约 45GB（owner 段 + 两 rank 映射）。

下一步不是继续抠 memcpy，而是把 `host_alloc` 与文本权重加载**重叠**
（或更早分配），否则 15s 固定成本每次都付。

---

## 4. 为什么没有新增 GPU 解压核

Qwen4 官方 FP8 的 routed expert 是 **block-FP8 原字节**，计算核
（`gemm_f8w_a16_tc` / `gemv_f8w_f16`）在 MMA/GEMV 内直接做 e4m3→f16，
**装载期不需要解压**；dense BF16→F16 已走既有设备 cast（
`load_direct_device_cast` + `SemanticKernel::CastBf16F16`，CPU 只 memcpy）。
本轮新增的 CPU 工作量只有源页拷贝，没有逐元素计算；优化后残留的
`convert=3.94s` 也是 memcpy（15GB bank 源页 → pinned），不是解量化。

后续 PLE 20.48GB FP8 表若要上 GPU 解码，应单独走 PLE 的 host/device
布局与 lookup 核，不应塞进 bank 批量口。

---

## 5. 代价与边界

- 保留约 **19GB/rank** 文件页缓存（两 rank 共享同一份源页）；本机 108GB
  RAM 可容纳。若部署在内存更紧的机器，应把批量口的 `DONTNEED` 做成
  显式配置，而不是重新逐 expert 释放。
- `prefetch` 会预取 **完整 per-expert 张量**（Qwen4 bank 展开后约 30GB），
  比 rank 本地窗口多；换来 rank1 直接命中。若只想读本地窗口，需要给
  `prefetch` 加 range 轴，当前未做。
- 本次未改 `copy_native_into` 的逐键语义；其它模型/AWQ 路径不受影响。
- 半 expert 段、非 128 对齐的 expert part 不走批量口（回退旧路）。

---

## 6. 验收

```text
cargo test -p owl-models --lib formats::qwen4_bank
  → 10 passed（含新增 sharded_down_bank_takes_column_window）
cargo test -p owl-models --lib formats::qwen4_load
  → official_layout 三档 1125 wants / 240 banks
OWL_QWEN4_FP8=<dir> cargo test -p owl-models --test qwen4_bank_shard_check
  → 官方 gate 行窗口 / down 列窗口 / down scale 源字节门（host-only）
OWL_QWEN4_FP8=<dir> OWL_QWEN4_TP_DEV_A=... OWL_QWEN4_TP_DEV_B=... \
  cargo test -p owl-engine --test qwen4_tp_load_parallel
  → 双 rank 并行装载（load-only；warm 9.78s / cold 76.71s）
OWL_TEST_DEVICE=41:00.0 OWL_QWEN4_FP8=<dir> OWL_QWEN4_LOAD=1 \
  cargo test -p owl-models --lib formats::qwen4_load::official_load_smoke
  → 1131 键 / 18.99 GiB / 40 layers，7.02s
```

历史顺序口径的 `gpu_qwen4_35b_tp2_prefill` 曾验证 prefill（text="P"）；
当前 QSA `ctx` 接线由并行会话收口，本次 loader 验收改用 load-only 集成门。
