# TP select 非对称立案（2026-12-01）

> 状态：**OPEN / P0、P1、lm_head 双缓冲已完成；Marlin 草稿核另案（2026-12-01）**
> 触发：双 3080 TP2 / DFlash2 d7 / `max_concurrency=2` 下，rank0 比 rank1 多约 128 MiB，
> 且 `spec.propose.sel.read1` p50 约 2.9 ms。用户裁决：这不是可忽略的噪声，单独立案。
> 工作树：`packages/owl-worktrees/tp-select-asymmetry`，分支 `invest/tp-select-asymmetry`。

## 0. 一句话

rank0 独有 **DFlash2 select 图**；per-ring 拆图后变成 2 张，每张固定 64 MiB 捕获 slab
（实际峰值约 0.1 MiB），造成 **rank0/rank1 128 MiB 显存不对称 + rank0 串行 select +
rank1 在 select 段空转**。同时 `read1` 的 2.9 ms 不是 896 B 的 D2H 带宽，而是
**等 peer propose / D2H 同步**的复合账，必须拆开后再决定 P2P/host-mapped 是否值得做。

## 1. 现场事实

### 1.1 配置

```toml
[parallel]
mode = "tensor"
tp_vocab_split = true
tp_ar = "ar2"
tp_ar_f8 = true

[runtime]
max_concurrency = 2

[spec]
draft_path = ".../Qwen3.8-27B-DFlash2-W4A16"
# depth=7

[kvmem]
select_decode = false
select_partial = false
```

结论：**KVMem 虚拟化未开**；这里的 select 是 DFlash2 候选 selector，不是 KVMem
选择层。

### 1.2 显存账（`/debug/vram`，2026-12-01 实测）

```text
rank0 used 18800.125 MiB  free 1305.750 MiB
rank1 used 18657.312 MiB  free 1448.562 MiB
diff       142.812 MiB

allocator_untracked  rank0 728.743 / rank1 600.759  ⇒ +127.985
context              rank0 464.125 / rank1 449.312  ⇒ +14.812
weights_target       两 rank 均 10336.8
kv_pool              两 rank 均 4725.0
```

即：

```text
nvidia-smi 进程差 ≈ 128 MiB = allocator_untracked 差
/debug/vram used 差 ≈ 142.8 MiB = 128 + CUDA context 14.8
```

### 1.3 boot 图 slab 总账

```text
一个 rank:
session 64 + verify 64 + fold 64 + batch-fold 128
+ batch-verify 192 + dflash 256 = 768 MiB

另一个 rank:
... + dflash 128 = 640 MiB
```

差 = **128 MiB**，正好等于 rank0 的 2 张 select 图：

```text
2 rings × 64 MiB = 128 MiB
```

`select` 图实际峰值（boot 日志 `slab 峰值归因`）：

```text
0.0 ~ 0.1 MiB
```

64 MiB 是 `capture_slab_mb=0` 的固定兜底档，不是实际需求。

### 1.4 运行时指标（当前 8135，W1 单流，p50）

```text
spec.round                 31.335 ms
spec.propose.sel            3.589 ms   （11.5% of round）
  ├─ spec.propose.sel.step  0.466 ms   rank0 selector 图计算
  ├─ spec.propose.sel.read1 2.898 ms   peer topk 读取/同步
  └─ spec.propose.sel.read  0.220 ms   select 输出回读

spec.propose.launch        1.892 ms ×2/轮
spec.propose               5.632 ms
```

注意：`read1` 的实现只是：

```rust
peer.graphs.dflash_mut(ring).read_output_f32("topk").await?
```

`read_output_f32` 最终是 `face.dtoh(&out.block, &mut buf)`；因此 2.9 ms 不可能是
896 B 的搬运时间，候选解释是：

1. 等 peer propose 图完成（**straggler / launch skew**）；
2. D2H 同步/事件等待（空流/跨 face 顺序）；
3. 两者叠加。

**在拆账之前，不能把 2.9 ms 直接归因于“PCIe D2H”**，也不能直接上 P2P 改造。

### 1.5 P0 拆账实测（2026-12-01，perf 档）

仪器：本工作树 `cargo build --release -p server --features perf`，8135 双 3080
TP2 / W4A8 / DFlash2 d7 / `max_concurrency=2`。样本：W1 单流 128 tok；W2 双流
各 256 tok。下表为每 tag 的均值（p50 在括号内），单位 ms。
> P0 的 `sync` / 分 rank launch 计时是 **perf 档临时插桩**；结论入档后已回退，
> 生产/主干只保留 P1 的 slab 改动。

| tag | W1 | W2 |
|---|---:|---:|
| `spec.propose.sel.read1` | 2.901（2.900） | 2.930（2.917） |
| `spec.propose.sel.read1.sync` | **2.745（2.742）** | **2.776（2.762）** |
| `spec.propose.sel.read1.dtoh` | **0.155（0.154）** | **0.153（0.153）** |
| `spec.propose.launch.r0` | 1.712（1.706） | 1.594（1.613） |
| `spec.propose.launch.r1` | 1.809（1.792） | 1.678（1.743） |
| `spec.propose.sel.step` | 0.405（0.392） | 0.404（0.396） |
| `spec.propose.launch` | 1.835（1.829） | 1.983（1.823） |
| `spec.propose.harvest` | 3.533（3.526） | 3.561（3.554） |

判读：

```text
read1 = 2.901
  ├─ peer sync（等 peer 图完成） 2.745  = 94.6%
  └─ 896B D2H 本身              0.155  =  5.3%
launch.r0 / r1 的 host 回执差    0.097  =  3.3%
```

- **H2 成立、H3 不成立**：`read1` 的 2.9 ms 主要不是 PCIe D2H，而是
  **peer propose 图尚未算完**；D2H 仅 0.15 ms。两 rank 的 host 发射回执只差
  约 0.1 ms，不是“peer 晚入队”主导。
- `sync + dtoh = 2.900 ms`，与未拆账的 `read1` 逐位对齐 ⇒ perf 档插入的
  `sync` 只增加约 0.05 ms 的往返，没有改变总等待口径。
- W2 的 `read1` 与 W1 基本相同（2.93 vs 2.90），说明每 ring 的 peer 图完成
  等待没有因双流而摊薄；两个 ring 仍是串行 select。
- `sel.step` 只有 0.40 ms/ring；P2 合批的理论上限约 **0.4 ms/轮**（第二个
  ring），远小于 2.9 ms 的 peer 图等待。
- **P3（P2P/host-mapped topk）对这笔 2.9 ms 无效**：换传输只能动 0.15 ms
  的 D2H 尾项，不能消掉 peer propose 图的计算/完成等待。P3 暂缓。

### 1.6 P1 实测：select slab 64MiB → 4MiB/图（2026-12-01）

改动只落在 `plan_dflash_select`：`capture_slab_mb = 0`（full.toml 缺省）时，
select 图不再吃全局 64MiB 兜底档，单独用 **4MiB/图**；显式
`capture_slab_mb > 0` 仍原样尊重；`None` 仍走动态定尺。

先试过纯动态：warmup 峰值 ≈0MiB，但全局动态 floor 4MiB 经 `2×+2MiB`
放大成 **10MiB/图**，rank0/rank1 仍差 20MiB，达不到 ≤16MiB 门；故改用
4MiB 小固定档（仍为实测峰值的 ~40×）。

| 项 | 改前 | 改后 |
|---|---:|---:|
| 单张 select slab | 64MiB | **4MiB** |
| rank0 dflash slab 合计 | 256MiB | **136MiB** |
| rank0/rank1 `allocator_untracked` 差 | 127.985MiB | **7.985MiB** |
| rank0/rank1 `used` 差 | 142.812MiB | **14.812MiB** |
| 两张 select 图捕获 | ✅ | ✅（两 rank 均 Captured） |

正确性/性能：

- 两 rank 的 select 图均捕获成功（boot `select 图捕获` 两条，+3.1s）；
- W1 同 prompt：`spec rounds=67 accepted=60 al=1.90 deg=0/127`；
- W2 两路：`al=2.23` / `al=1.86`，`deg=0/255`，无 NaN/无降级；
- W2 `spec.propose.sel.read1` 2.922ms（P0 2.917），`read1.sync` 2.763ms，
  `read1.dtoh` 0.155ms ⇒ **P1 不动延迟路径，只回收显存**；
- W2 `spec.batch.round_ms.w2` p50 42.05ms（P0 41.55ms，样本噪声内）。

### 1.7 propose 图 nsys node 定谳（2026-12-01）

P1 后 `read1.sync` 仍是 2.74ms；按 P0 的结论，它等的是 **peer propose 图完成**。
先取 CUPTI `gpu.graph` 账，发现 `read1.sync − 可确认核时 ≈0.9ms` 的“残差”；
再用 **nsys node timeline** 复核，残差消失 —— 那是 CUPTI 4096 样本上限/丢样
造成的**账少**，不是图启动税。

nsys 口径（W1 128 tok，gid 21/23 = 两 rank propose 图，66 次 replay）：

```text
propose graph span   p50 2.879 ms
kernel sum           p50 2.844 ms
inter-node gap       p50 0.034 ms   ← 不是 0.9ms
```

按 66 轮折算的单轮核时（gid 21，另一 rank 基本同值）：

| 核 | 发/轮 | ms/轮 |
|---|---:|---:|
| `owl_gemm_i8w_a16_tc_f16` | 1 | **0.942** |
| Marlin（草稿 5 层，两变体合计） | 50 | **0.993** |
| `owl_comm_ar_barrier_bf16` | 10 | 0.356 |
| `ampere_bf16_s16816gemm_..._64x6_tn` | 10 | 0.272 |
| `owl_naive_attn_nc_tiled_bf16` | 5 | 0.117 |
| `owl_dflash_conv_bf16` | 20 | 0.036 |
| `owl_norm_rope_bf16` | 15 | 0.034 |
| `owl_fused_add_rmsnorm_bf16` | 10 | 0.030 |
| `owl_topk16_split_f16` | 1 | 0.027 |
| 其余（cast/silu/reshape/merge/embed/…） | — | ~0.05 |
| **合计** | | **≈2.84** |

判读：

- 最大单核 `owl_gemm_i8w_a16_tc_f16` = **0.942ms/轮**，按
  `propose_block_split` 的 `lm_head_matmul` 每轮一次对齐，确认是
  **共享 target lm_head 的半表 GEMM**：`rows=124160`（半词表）× `cols=5120`
  × `tokens=8`，权重 **0.636 GB**。
- 该核带宽 = 0.636GB / 0.942ms ≈ **675 GB/s**；3080 20G 理论 ~760GB/s，
  已达 **~89%**，是 **HBM 屋顶**，不是“核写得烂”。纯核优化天花板约 0.1ms。
- 真正更大的 propose 项是 **Marlin 草稿 5 层 0.993ms**（W4A16，25+25 发），
  与 lm_head 合计 1.935ms（68%）。它不是“再量化”问题，而是既有 W4A16 核的
  形状/调度优化，另案。
- AR 0.356ms、BF16 层 GEMM 0.272ms、attention 0.117ms；图节点空隙只有
  0.034ms，**不要再往“节点融合/图启动税”方向追**。

#### 1.7.1 lm_head 核：双缓冲 cp.async（已验证保留）

在“不改量化（仍 W8A16）、不改选择算法”的前提下，只改
`cu/elems/gemm_i8w_a16_tc.cu` 的搬运/流水：

- `K_TILE 256 → 128`；
- A/B 双缓冲 + `cp.async.cg`（16B/发，`src-size=0` 零填充）；
- 无效 A 行（`tokens..16`）在两个 stage 中各清一次，不再每个 K tile
  重写 8 行零；
- `sm<80` 无 `cp.async` 时回退同步 16B 拷贝（语义不变）。

实测：

| 口径 | 旧 | 新 |
|---|---:|---:|
| standalone `tokens=8` | 972–984 µs | **933–948 µs** |
| standalone `tokens=16` | 986–1035 µs | **983 µs**（不退化） |
| engine lm_head（CUPTI，debug=false） | 941.4 µs | **928.0 µs（−1.4%）** |
| 等效带宽 | 675 GB/s | **685 GB/s** |

- 仍是 **W8A16**，没有新增量化；host 对拍 max|Δ|/max|ref| = 2.67e-4；
  `tokens=16 ≡ 2×tokens=8` 门**逐位相等**；
- 1.4% 是 engine 口径；standalone 的 3% 含更多噪声。相对 2.8ms 的
  propose 图只是小头，**不要指望它消掉 2.9ms 等待**。
- 余下天花板 ~0.1ms（675→760GB/s 理想值），已接近 HBM 屋顶，不再做
  无证据的核改写。


## 2. 根因链

1. DFlash2 的 selector 是**全表域**：`plan_dflash_select` 只建在 rank0
   （`crates/engine/src/graph/graph_fleet.rs`）。
2. `tp_vocab_split=true` 时，propose 图只出半表候选；rank0 必须合并两半后跑
   selector（`dflash_select_merged`，`crates/engine/src/exec/draft/round.rs`）。
3. 2026-11-24 `611b74db` 把 propose/select 改成 **per-ring 图**：
   `dflash_select` 从 `Option<GraphPlan>` 变成 `Vec<Option<GraphPlan>>`。
   `max_concurrency=2` ⇒ rank0 两张 select 图。
4. select 图用 `fixed_slab_mb(knobs)`：`capture_slab_mb=0` 时回退 64 MiB/图。
   实际峰值 0.1 MiB ⇒ **每图约 64 MiB 过度预留**。
5. TP 池两卡同尺寸 ⇒ rank0 多占 128 MiB，rank1 多出的 128 MiB free 不能单独扩池
   ⇒ 这是**有效容量损失**，不是“rank1 更空闲”。
6. select 只在 rank0 执行 ⇒ rank0 多 0.466 ms/轮计算，rank1 在这段空闲；双流时
   rank0 还要串行两个 ring 的 select。
7. `read1` 2.9 ms 是当前最大的单笔等待；需要先拆成 peer compute / launch / D2H。

## 3. 待验证假设

| ID | 假设 | 判据 | 实验 |
|---|---|---|---|
| H1 | 128 MiB 完全来自 2×64 MiB select slab | 小 slab 后差消失 | P1：**成立（差 7.985MiB）** |
| H2 | `read1=2.9ms` 主要是 peer propose 慢/晚启动 | 两 rank propose 完成时刻相差 ≈2.9ms | P0：**成立（peer 图未完成，sync 2.74ms）** |
| H3 | `read1=2.9ms` 主要是 D2H 同步开销 | peer 图已完成，D2H 本身仍慢 | P0：**不成立（D2H 0.15ms）** |
| H4 | 双 ring select 串行是双流主要气泡 | 合批 select 后 W2 round 下降 | P2（上限约 0.4ms/轮，优先级下调） |
| H5 | 单张 select 图实际只需 ≤2 MiB slab | 动态定尺捕获成功且峰值可复现 | P1：**峰值 ~0.1MiB 成立；采用 4MiB 档（未压到 2MiB）** |

## 4. 施工顺序（先测后改）

### P0：拆 `read1`（已完成，2026-12-01）

不改变行为，只加计时/事件（实现仅 `--features perf` 生效）：

- 在 `dflash_select_merged` 里拆：
  - peer propose launch 完成时刻；
  - peer graph output ready（事件/同步点）；
  - D2H 提交；
  - D2H 完成；
- 记录 rank0/rank1 的 `propose.launch` 与 `propose.harvest` 分 rank 账；
- 用一次 W1 + 一次 W2 样本确认 H2/H3，再决定 P3 形态。

验收：能回答“2.9ms 里 peer compute / launch / D2H 各多少”。

**结果：peer 图完成等待 2.745ms / D2H 0.155ms / host 发射差 0.097ms；
H2 成立、H3 不成立。P3 对这笔等待无效。**

### P1：select 图小固定档（已完成，2026-12-01）

`plan_dflash_select` 现在：

```rust
let select_slab_mb = match knobs.cuda.capture_slab_mb {
    Some(mb) if mb > 0 => Some(mb), // 运维显式档
    Some(_) => Some(4),            // full.toml 的 0 = 64MiB 兜底；select 单独 4MiB
    None => None,                  // 动态定尺
};
```

纯动态实测会被全局 4MiB floor 放大到 10MiB/图，故 `0` 档直接给 4MiB；
`reclaim_capture=true` 保留。

验收：**全部通过**

- 2 张 select 图捕获成功；
- 单图 slab = 4 MiB（总计 8 MiB）；
- `allocator_untracked` 差 127.985 → 7.985 MiB；
- `used` 差 142.812 → 14.812 MiB（只剩 context 差）；
- W1/W2 AL 正常（1.90 / 2.23 / 1.86），无降级。

风险：4MiB 仍是实测峰值（~0.1MiB）的 ~40×；若未来 selector 临时分配增长，
捕获会响亮失败而不是静默降级。回退档 = 8MiB/图（仍省 112MiB）。

### P2：两 ring select 合批

目标：rank0 一次处理两个 ring 的候选，消掉第二次 select 的 0.466 ms 与一次
ring 间同步。

候选形态：

- 一张 `dflash_select_batch` 图，输入 ring0/ring1 两套 topk+proj，输出两套 sel；
- 或一个融合核，按 ring 维并行；
- 保持 rank0-only；rank1 仍只出半表候选。

验收：W2 `spec.propose.sel.step` 不随 ring 线性增长；W2 round 不退化。
P0 已证明单 ring `sel.step` 仅 0.40ms，合批的绝对收益上限约 0.4ms/轮，
**排在 P1 之后，不是 2.9ms 等待的解**。

### P3：peer topk 传输（P0 已判定：暂缓）

候选：

- peer topk 直接 P2P 读（896 B，不需要 host 中转）；
- 或 peer 写入 host-mapped 小槽，rank0 直接读；
- 或把 `read1` 与 propose 的其他收尾重叠。

**P0 判决：不要做 P3 来解决这 2.9 ms**——peer 图完成等待 2.745ms，
D2H 仅 0.155ms；换传输不会消掉 peer 图的计算/完成等待。

## 5. 验收总门

- 显存：rank0/rank1 的 `allocator_untracked` 差 ≤16 MiB（仅 context 级）；
- 延迟：`spec.propose.sel.read1` p50 降到 ≤0.5 ms，或证明其被 compute 覆盖；
- 吞吐：W1 不退化，W2 不退化（目标提升）；
- 正确性：DFlash2 AL / accepted / 输出不变；视觉塔不受影响；
- 兼容：单卡、非 DFlash2、`tp_vocab_split=false` 路径逐字节不变。

## 6. 关联提交

```text
98bb6f7a 2026-10-05 feat: add dflash2 spec
4d5a19d7 2026-10-19 TP 词表切 + 草稿选择面半表化
4e39f947 2026-10-26 selector 下沉 captured graph
611b74db 2026-11-24 双 spec 并发隔离 + 按 ring DFlash 图（select 变 Vec）
1d2513ed / b18c188c 2026-11-27/28 M2 多路 spec 合批
0de5cc64 2026-12-01 TP2 vision tower（本立案前一笔）
```

## 7. 当前结论

- 128 MiB **不是野分配**：是 rank0 两个 select 图的固定捕获 slab；
- 但 **64 MiB/图的固定档明显过配**，是真实的有效容量损失；
- select 的 rank0-only 是设计约束，不是 bug；问题在于**没有把它的 graph slab、
  per-ring 串行和 peer 同步成本量化并收敛**；
- P0 已拆账：2.9 ms 中 peer 图完成等待 2.745 ms、D2H 0.155 ms；
  **不是 D2H 带宽问题，P3 暂缓**；
- P1 已完成：select slab 64→4MiB/图，rank 差 127.985→7.985MiB；
- propose 图 nsys 定谳：span 2.879ms ≈ kernel 2.844ms，节点空隙仅 0.034ms；
  最大项 = 共享 target lm_head `owl_gemm_i8w` 0.942ms（0.636GB，675GB/s，
  ~89% HBM 屋顶），其次 = Marlin 草稿 5 层 0.993ms；
- lm_head 已做 **W8A16 双缓冲 cp.async**：engine 0.941→0.928ms（−1.4%），
  不量化、算法不变；余下天花板 ~0.1ms。下一步若继续，应看既有 Marlin
  W4A16 草稿核（另案），不是再量化；
- P2 合批（上限约 0.4ms/轮，暂缓）> P3（已判定无效）。
