# 并发 decode：执行模型、验收与下一阶段（2026-11-28）

> **唯一活跃卷**。已合并原「执行模型重构-设计」「验收-2026-11-27」
> 「性能-2026-11-27」「下一阶段需求-2026-11-28」「架构审视」五卷。
> 工作树：`packages/owl-worktrees/m2-tp2-race`（`feat/m2`），
> 2026-11-29 收口：HEAD `8cc30a62`，worktree clean。
>
> 用户裁决：**不做 prefill 抢占**；线程模型保持「单 engine-executor +
> 每 rank 一条设备 server 线程 + tokio HTTP 任务」；生产/验收统一 `fi`
> （FlashInfer）；请求各自占 GDN 行 / KV 页链 / 草稿 ring，decode 时间片，
> prefill 排队。

---

## 0. 当前状态

> **2026-11-29 收口**：C2C3 / C2 / C3 / C3D 全过；**1.6× 尚未达到**
> （当前 147–170 t/s ≈ 1.45–1.58×）。通信已确认受本机 PCIe x8/x16
> 链路波动影响，**不再作为优化点**；x16 对 80KB 20.24µs / 120KB 24.68µs，
> x8 对 120KB 35µs。下一主任务 = **两阶段 finish**（目标 ≤7.5ms）。
> 完整算子账见
> [`docs/devlog/perf/owl-dual-decode-operator-profile-2026-11-29.md`](../perf/owl-dual-decode-operator-profile-2026-11-29.md)。

| 契约 | 结果 | 判读 |
|---|---|---|
| C1 活性 | 两路并发均 200；P1 52 请求全过；无挂起/5xx | 成立 |
| C2 到达瞬态 | p99 **139.2–141.1ms**（3 次，bound 175.8–176.2ms）；11-29 新主干 A p50 23.5ms / B TTFT 2.29s | **成立** |
| C2C3 初衷门 | B prefill 期间 A p50 **23.2–23.8ms**；B 首 token 后聚合 **156.6–177.8 t/s = 1.31–1.57× A solo** | **硬门成立**（aggregate > solo） |
| C3 decode 聚合 | W1/W2 p50 **24.21/33.19ms** ⇒ `R_overlap=1.46`；HTTP 双流四阶段矩阵 PASS | 成立 |
| C3D d5 聚合 | 2k/512 历史 1.58–1.75×；2026-11-29 最终 256 build **1.45–1.58×**（聚合 147–170 t/s） | 成立（性能报告）；1.6× 未达 |
| AL 守恒 | 同 prompt W1/W2 的 B 段 `spec-accept` 逐行一致（512 tok：d7 197 轮 / d5 208 轮；3000 tok：780/1090 轮） | **成立**（draft ring 修复） |
| C4 恢复 | `R_recover=0.994–1.004` | 成立 |
| C5 churn | 3 轮 12/12 200；A2 命中 96–99%；无逐轮恶化 | 成立 |
| E 准入/池 | 两路 74.7k/79.1k 同时驻留；host/evicted=0；第三路按 `admission_on_full` 立即 429 / 有界排队 | 成立（池=2×ctx） |
| C6 正确性 | 视觉/tools/断流/P1 52 全量；11-29 最终 build 复验 **N4=0 / ILLEGAL=0 / NaN=0 / panic=0 / 5xx=0** | **成立** |

当前调度常数（`crates/engine/src/sched/sched_policy.rs`）：

| 常数 | 值 | 作用 |
|---|---:|---|
| `PREFILL_SLICE_TOKENS` | 256 | 有 gen 时单片上限；无 gen 用满 `prefill_chunk` |
| `SLICE_EVERY` | 4 | 短 prefill（remaining ≤ 4096）每 4 拍 decode 插一片 |
| `SLICE_EVERY_LONG` | 2 | 长 prefill（remaining > 4096）每 2 拍，保 B TTFT |
| `PREFILL_INTERVAL_MS` | 100 | 慢 decode 兜底：上一片**完成**后 100ms 提前插片 |
| `PREFILL_CACHE_PRIORITY` | 2 | 同会话追问/前缀命中优先选新 owner |
| `PREFILL_AGING_SLICES/MAX` | 4 / 4 | 防长 prompt 被短请求饿死 |

---

## 1. 契约

| # | 契约 | 判据 |
|---|---|---|
| **C1** | 所有 in-flight 请求都推进；prefill 不饿死 decode，decode 不饿死 prefill；无死锁/挂起；断流不污染他人 | 每个 turn 无进展时间有上界；P1 0 挂起/0 5xx；`pump` 无错 |
| **C2** | 新请求 prefill 期间，在位 decode 可变慢但单次黑洞有界；prefill 同时推进 | `ITL_prefill_p99 ≤ solo_p99 + 150ms`；max 不出现系统性黑洞 |
| **C3** | 两路同时 decode 的聚合 > 单路（同内容/同 AL） | `R_overlap=2×T_W1/T_W2 ≥1.3` |
| **C4** | 一路结束后，剩余路恢复到单流速度（同位置/同 AL） | `R_recover ≥0.95` |
| **C5** | A→B→A 追问→C 的 churn 不累积退化 | 连续 3 轮 C1–C4 保持；0 挂起/5xx |
| **C6** | 无 ILLEGAL/NaN/静默错值；solo 确定性；并发不引入硬错误 | solo SHA 恒等；slot1 恒等；P1 52 全过 |

**测量口径**：decode 读数必须同时报 AL；C3 只用稳态重叠窗口，不用含 cold
prefill 的“窗口 ×c1”；C4 用同位置/同 AL 的 solo 窗；token 数只信 `usage`。

---

## 2. 执行模型

### 2.1 线程与流

- 单 `engine-executor` 独占 `RunningEngine`（非 Send）；
- 每 rank 一条设备 server 线程；
- 所有图（prefill/decode/verify/propose/fold）与热路径拷贝共用一条
  **STREAM_COMPUTE**，FIFO 串行；没有图间并发；
- HTTP 任务只提交/取事件，不碰设备。

「并发」只有五种形态：

| 形态 | 内容 | 同 forward |
|---|---|---|
| 行合批 | 裸 decode `BatchDecode`；spec verify W=1/2/4 | 是 |
| 时间片交织 | prefill 与 decode 按拍轮转 | 否 |
| 请求级 in-flight | 多 turn 各占 GDN/KV/草稿/配额 | 否 |
| TP2 rank 并行 | 每步两张 3090 Ti tensor parallel | 是 |
| 宿主/GPU 流水 | GPU 跑 verify/fold 时 host 做下一轮 prep/harvest | 否 |

### 2.2 相位调度

```text
all empty                 → Idle
全 gen                    → BatchSpec(W) / BatchDecode(W) / 单 turn
有 prefill + 有 gen       → 2 拍 decode 后插 1 片 prefill；
                            若上一片完成已过 100ms，拍数未到也提前插
有 prefill + 无 gen       → prefill 独占，用满 prefill_chunk
```

- **prefill 非抢占**：`prefill_owner` 从首片跑到末片；中途不换 owner。
  多 prefill 共用一个 session 图输入槽 / FI 表 / 末块 logits 面，逐片换人会串台
  （旧实测 AL 3.23→2.1）。
- **新 owner 选择**：`priority = cache_hit×2 + min(wait/4,4)` 降序 →
  剩余 token 升序 → turn id；等得久的按 aging 提升，但不抢占当前 owner。
- **时间预算从完成起算**：`prefill_in_flight` 在下一拍确认上一片完成，才把
  `last_prefill_at` 设为当前时刻。若从“发出决策”起算，prefill 自身 ~140ms
  会让下一拍立即再次命中 100ms ⇒ 连续 prefill 把 decode 冻住（首版实测 A
  单次 gap 1.76s，已修）。
- 片长仍由 `prefill_step_chunk_msg` 的页/消息边界/尾块规则决定；调度只给
  `chunk_cap`。`has_gen` 时 `cap=min(prefill_chunk,256)`，否则用满。
- 批门：全 gen、无投机降级/洞/宽度不符、无选择层视图、TP 批图在场；
  否则单 turn 回退。起 turn 与批同拍显式互斥。

### 2.3 正确性状态

- **`bt_owner`**：W1 decode 读单张持久 `bt_leaf`；`execute_begin` / decode
  跨页只写“当前执行者”链。`execute_decode` 在换 turn 或跨页时重写本 turn 表。
  修复前 prefill+decode 交织会静默读另一 turn 的页链。
- 共享输入/输出/GDN/FI 槽靠 turn 级资源分配 + 单流 FIFO 保序；C6 全量已覆盖
  视觉/tools/断流/P1 52（§3.3）。
- 并发文本不要求逐字节等于 solo；W1/W2 批宽切换有末位 logits 差异，
  偶发 argmax 翻转。正确性门 = solo 确定性 + slot1 恒等 + 无硬错误 + 文本连贯。

---

## 3. 验收结果

### 3.1 C2 到达瞬态

测试：A 已 decode，B 以 2.6k prompt 中途到达；记录 A 相邻 token 间隔。
`tools/fixture/concurrency_contract.py c2`。

| 节奏 | C2 p99 / max | B 墙钟（2.6k） | 手工 1.3k B TTFT | 同场景 A 完成 |
|---|---:|---:|---:|---:|
| 8 拍旧档 | 169–173 / 194–342ms | 3.3–4.0s | 2.42–2.56s | 3.08–3.42s |
| 2 拍 + 100ms（无池） | 163.2–175.9 / 202–675ms | 2.24–2.75s | 1.37–1.51s | 3.36–3.62s |
| **2 拍 + 128MiB 池（现役）** | **139.2–141.1 / 175–206ms**（3 次） | **1.87–1.94s** | **0.94–1.13s** | **2.94–3.13s** |
| 1 拍对照（无池） | 175.9 / 232ms | 2.08s | 1.27s | 3.9s |

- 128MiB 池把 tiny-T prefill 的逐节点阻塞发射攒成批：tail eval
  146→42–50ms，256 chunk 166→70ms；C2 p99 **139.2 / 140.0 / 141.1ms**，
  bound 175.8–176.2 ⇒ **余量 ~35ms**；max 175–206ms。
- **N1 1.2s 目标达成**：1.3k B TTFT 0.94 / 1.06 / 1.13s；
  2.6k B 墙钟 1.87–1.94s（目标 ≤2.5s）。
- **N2 `+120ms` 目标达成**：C2 相对 solo 约 +113–115ms。
- 旧“首片 burst / 尾块合并”作为反例：B 更快但 C2 p99 182–194ms，已回退。

### 3.2 C3 / C4 / C5 / E

- **C3**：W1/W2 p50 **24.21/33.19ms** ⇒ `R_overlap=1.46`；C5 的 W2 轮
  24.16/33.32ms ⇒ 1.45。均 ≥1.3。
- **C3 HTTP 双流相位矩阵**（`concurrency_contract.py c3`，2026-11-28）：
  2.2k/8.8k prompt 同时起跑，512/1024 tok 输出；两次独立复跑都真实观察到
  「双 prefill 阶段 → 一 prefill 一 decode → 双 decode → A 退场、B 继续」
  四阶段，A/B 均 200，B 在 A 退场后仍产出 241–342 个 token，post p50
  **24.1–24.3ms**（退场前 33.8–36.5ms），0 5xx/挂起。
  **口径注意**：prefill owner 非抢占 ⇒ “双 prefill”指两路都处于 prefill
  阶段、`active=2`，不是两路同时发射 prefill chunk；后一路等前一路末片。

### C2C3 端到端初衷门（2026-11-29）

`concurrency_contract.py c2c3`：A 已在 decode，B 冷 prefill 到达；B 首 token
后两路同时 decode，量：

- B prefill 期间 A 的 p50/p99 与 B TTFT；
- 重叠窗口 `A t/s + B t/s`；
- **硬门 = aggregate > A solo**（用户初衷）；**目标门 = aggregate ≥1.5× A solo**（报告项）。

新主干 `main@9cd34bda` / d5 / TP2 三跑：

| A solo | B prefill A p50/p99 | B TTFT | A/B 并发 | 聚合 | vs solo | 硬门 |
|---:|---:|---:|---:|---:|---:|---|
| 100.0 | 23.8 / 177.6ms | 2319ms | 65.5 / 91.1 | **156.6 t/s** | **1.57×** | PASS |
| 135.7 | 23.6 / 204.6ms | 2309ms | 93.6 / 84.1 | **177.8 t/s** | **1.31×** | PASS |
| 109.4 | 23.2 / 203.0ms | 2292ms | 74.9 / 89.2 | **164.1 t/s** | **1.50×** | PASS |

- A 的典型间隔与 solo 同级（p50 ~23ms）；p99 在 177–205ms，略高于
  `solo p99+150` 的单次尖峰口径，但不再是 prefill 独占时的 150ms 级 p50。
- 三跑硬门全过；1.5× 目标受 solo 采样（100–136 t/s）影响，1.31–1.57×
  波动，聚合绝对值稳定在 156–178 t/s。
- 结论：**“新请求 prefill 期间在位 decode 继续前进，随后双 decode 聚合
  高于单流”这一初衷已在 3090 TP2 上成立。**
- 最终 build（短 prefill 仍 256 片）复跑 2 次：B TTFT **2311/2349ms**，
  B prefill 期间 A p50 **23.6/23.7ms**，聚合 **154.2/144.0 t/s =
  1.40/1.38× A solo**；硬门仍全过。A solo 采样 104–110 t/s，目标 1.5×
  在单次采样下仍是 WARN。

### 长 prefill 512 片试点：NO-GO（2026-11-29）

C3 的 8.8k 长 prompt 固定走 256 片时，B 的 TTFT 约 8s；曾试
`remaining > 4096` 改用 512 片（片数减半、仍插 2 拍 decode）。

| 长片 | C3 B TTFT（多跑） | 判读 |
|---|---|---|
| 256 ×4 | 8058 / 8095 / 8070 / 8124ms | 基线，稳定 8.0–8.1s |
| 512 ×5 | 7202 / 7460 / 8036 / 8728 / **12405ms** | 中位 8036，无稳健收益；出现 12.4s 长尾 |

- 512 片把单次 prefill chunk 的 p99 抬到 **464ms**；在缓存/快照压力下
  B 的 TTFT 反而出现 12.4s 长尾，A 也出现整段窗口无 token 的异常。
- **不采纳**：长档继续 256 片。片数不是主要成本，单片的 GPU/缓存行为
  才是；不要用“加大片长换片数”的直觉。
- 代码已回到单一片长常量 `PREFILL_SLICE_TOKENS=256`，无长档分支。
- 最终 256 build 复跑 C3 两次：B TTFT **8070 / 8124ms**，
  before-exit p50 **35.9 / 35.2ms**，after-exit **24.2 / 23.4ms**，
  aggregate **135.6 / 136.4 t/s**；O(1) 稳定，长尾消失。

### C3D 双 decode 稳态性能（2026-11-28）

`concurrency_contract.py c3d`：同长 2k prompt 预热后两路同时 decode，测
per-stream / 聚合吞吐（spec on；AL 2.0–2.6）：

| 跑次 | solo A/B | 并发 A/B | 聚合 | 相对最佳 solo | per-stream 降幅 |
|---|---:|---:|---:|---:|---:|
| 512 tok | 96.4 / 91.4 | 61.4 / 71.8 | **133.2 t/s** | **1.38×** | −36% / −21% |
| 512 tok | 101.7 / 82.1 | 62.7 / 57.2 | **119.9 t/s** | **1.18×** | −38% / −30% |
| 1024 tok | 102.1 / 88.6 | 65.3 / 70.0 | **135.4 t/s** | **1.33×** | −36% / −21% |

- 双流聚合 **120–135 t/s**，相对最佳单流 **1.18–1.38×**；不是 2×。
- 单流各自降 **21–38%**，但总吞吐仍高于单流。
- 并发后 AL 略降（solo 2.0–2.6 → 并发 2.0–2.4）；这是聚合达不到 2× 的
  直接原因之一。
- C3 合同的硬门仍是引擎 p50 口径 `R_overlap=1.46`；C3D 是端到端报告项，
  不把单次 HTTP 采样当硬门。

#### d5 并发档（2026-11-28，当前 local c2 配置）

d7 的双 decode 聚合只有 1.18–1.38×。把草稿深度降到 **d5**（verify T=W·6、
propose block=6）后，4 次 2k/512 复测：

| solo A/B | 并发 A/B | 聚合 | 相对最佳 solo |
|---|---:|---:|---:|
| 96.5 / 92.9 | 78.8 / 90.4 | **169.3 t/s** | **1.75×** |
| 99.5 / 100.3 | 70.5 / 88.5 | **159.0 t/s** | **1.58×** |
| 96.3 / 94.3 | 62.3 / 92.1 | **154.4 t/s** | **1.60×** |
| 67.9 / 92.1 | 68.0 / 83.7 | **151.7 t/s** | **1.65×** |

- 2k 双 decode 稳定在 **1.58–1.75×**（目标 ≥1.5，理想 ≥1.6）。
- 8k/512：solo 90.8/91.4，并发 63.0/76.6，聚合 **139.5 t/s = 1.53×**。
- d3 = 1.47×；d6 波动 1.17–1.51×；d7 = 1.18–1.38× ⇒ **d5 是双 decode 的甜点**。
- 代价：单流长上下文 d7 更高（8k solo B 约 135 vs d5 约 91），所以
  **d5 只进 c2 并发档**（`profiles/parts/feature/dflash2-27b-d5.toml`），
  单流档保持 d7。
- C2 到达瞬态不因 d5 变好；但 11-29 自适应片间拍数（短 4/长 2）把
  2.6k 的 A during p50 拉回 solo 水平（TP2 23.7–28.4ms），B TTFT 2.41–2.58s。
- 2026-11-29 在外部 3080 服务占用 PCIe 时复测 d5 C3D：1.49–1.57×
  （历史干净环境 1.58–1.75×）；同 build 把 ring 预留临时改回 2048 仍为
  1.31/1.48 ⇒ 不是大 ring 回归，是环境波动。

#### 深度 A/B 与 W2 成本（2026-11-29，d5 维持）

在最终 build（单一片长 256、d5 默认）上重做深度 A/B；每档 2 跑 C3D：

| depth | 聚合 t/s | vs 最佳 solo |
|---|---:|---:|
| 4 | 147.7 / 154.7 | 1.43 / 1.49× |
| **5（默认）** | **162.8 / 132.4 / 139.2** | **1.58 / 1.32 / 1.37×** |
| 6 | 163.0 / 124.6 | 1.59 / 1.21× |

- d6 单跑能到 163，但第二跑跌到 124.6（AL 抖）；d4 没有更稳的收益；
  **d5 仍是双 decode 默认档**（历史 1.58–1.75×，当前环境 1.3–1.6×）。
- C3D 的随机词池会让每跑 AL 不同，聚合值必须连同 AL 看；不能只用单跑
  的比值判深度胜负。
- 最终 256 build 的 d5 复跑：**170.3 / 147.3 t/s**（1.50 / 1.46×）；
  170.3 那跑 A 的 solo 105.2、并发 99.2（几乎无损），说明上限确实存在，
  只是 AL/流的随机性会把单跑拉到 1.3–1.6×。

> **算子级归因（2026-11-29）**：CUPTI `--perf-level gpu` 已把 W2 的
> verify 增量拆开：AR barrier **+1.9ms/rank**（payload 60→120KB、
> 单节点 23→38µs）、GDN recurrence **+1.0ms**、target Marlin +0.9–2.0ms；
> 1.6× 的缺口 ≈ **2.9ms/轮**。`ar2push`/`fused`/AR f8 三档均无净收益，
> 下一步需改 AR-2 barrier 核或两阶段 finish。完整表与配置 A/B 见
> [`docs/devlog/perf/owl-dual-decode-operator-profile-2026-11-29.md`](../perf/owl-dual-decode-operator-profile-2026-11-29.md)。

`/debug/metrics` 的引擎侧轮成本（同一 boot 的累计，W=2 与 W=1 对照）：

| 段 | W1 p50 | W2 p50 |
|---|---:|---:|
| `spec.batch.round_ms` | 23.4ms | 32.2ms |
| `spec.batch.verify.sync` | 17.16ms | 20.12ms |
| `spec.batch.finish` | 4.31ms | 9.10ms |

判读：W2 把两路 target verify 合成一次 T=12 前向，verify 只比单路 T=6
多 **2.96ms**（不是 2×）；finish 9.10ms ≈ 两次单路 4.31ms，是逐 turn
accept/fold/emit/propose 的固有成本。**当前双 decode 已接近 batch verify
的成本曲线**，剩余差距主要是 AL 与两次 finish；没有“再合一次 batch”
能白拿的几毫秒。`stage_batch_all` 仅 0.6ms，batch fold 的历史实测也只
省 ~0.1ms，均不是杠杆。

#### draft ring 输出预留 + canonical 门（2026-11-29，AL 守恒）

**定谳**：W1/W2 的 AL 差异不是 batch verify。target verify 的 taps/logits 已
full-row 逐位一致；分叉发生在 DFlash2 草稿 KV 的 ring 窗口历史——上一轮
decode 把 prompt 的最后一个滑窗槽覆写后，下一次前缀命中时 ring 只剩
`[prompt_end + out - window, prompt_end + out)`，草稿可见前缀随上一轮生成长度漂移。

修复两刀：

1. **ring 容量加一轮输出预留**（`crates/models/src/layers/dflash2.rs`）：
   `draft_ring_slots = window(2048) + block_max(16) + output_reserve`。
   `output_reserve` = `[spec] draft_ring_output_reserve`（缺省 2048；
   c2 3090 档设 32768 = 覆盖整档 `max_generation_length`）。
   decode 写 `pos >= prompt_end` 时先占预留区，不覆写 prompt 的 2048 窗口。
   模型自身滑窗仍是检查点事实 2048；这里只加槽容量，核内约束仍是
   `ring_cap >= window + T`。缺省 32 页宽 ⇒ **4128 slots / 40.3 MiB/ring**；
   c2 档 32768 ⇒ **34848 slots / 340.3 MiB/ring**（4 会话约 1.36 GiB）。
2. **canonical 窗口门**（`crates/engine/src/running.rs::DraftRingTag::covers`）：
   复用必须满足 `tag.lo <= cached - 2048`，即 ring 覆盖草稿当前可见的完整
   窗口；只满足 `[lo, cached)` token 同源但缺窗口头 ⇒ **清零**，绝不拿半窗口
   草稿去 propose。

**验证**（同一 boot、同 prompt/session；先 warm 8 tok，再 W1 solo 512，再
W2 B-first + A 512）：

| 档 | W1 B rounds / accepted / AL | W2 B rounds / accepted / AL | `spec-accept` 逐行 |
|---|---:|---:|---|
| d7 | 197 / 314 / 2.59 | 197 / 314 / 2.59 | **完全一致**（drafts/ids/m） |
| d5 | 208 / 303 / 2.46 | 208 / 303 / 2.46 | **完全一致** |

同日 d5 C3D：solo 99.5/100.0，并发 68.8/93.2，聚合 **161.9 t/s = 1.62×**；
C3 四阶段 PASS（聚合 140.1 t/s）。2026-11-29 在外部 3080 服务占用 PCIe 的
环境下复测 d5：聚合 **1.49–1.57×**（两次 1.50/1.49，历史 1.57/1.62）；
同 build 把预留临时改回 2048 仍为 1.31/1.48 ⇒ 不是大 ring 的回归，是环境波动。

**长输出验证**（2026-11-29，reserve=4096 单 3090 / reserve=32768 TP2）：
同 prompt/session，W1 solo 3000 tok、W2 B-first + A：

| 档 | W1 B rounds / accepted / AL | W2 B rounds / accepted / AL | `spec-accept` |
|---|---:|---:|---|
| 单 3090 reserve=4096 | 780 / 2219 / 3.84 | 780 / 2219 / 3.84 | **逐行完全一致** |
| TP2 reserve=32768 | 1090 / 1909 / 2.75 | 1090 / 1909 / 2.75 | **逐行完全一致** |

**边界**：预留小于实际输出时，canonical 门仍会清零兜底（不会错用半窗口），
但 AL 不保证与短输出相同。c2 档把预留设成 `max_generation_length` 后，
任意合法输出都不会缺窗口头；20G/单流档保持 2048 以省显存。不要通过改模型
`sliding_window=2048` 绕过。

#### DFlash2 文本影子序列（2026-11-29，图片密集窗口）

**问题**：draft 的真实可见窗口是 2048 **token**，不是 2048 文本。若 prompt
以截图结尾（GUI tool result 的常见形态），这 2048 槽可能几乎全被 image token
占满；草稿看不到历史文字。若问题在图片前，target hidden 虽仍带文字信息，
但 draft 的注意力窗口没有文本 KV，AL 会掉。

**实现**（`crates/engine/src/exec/draft_text.rs` + view 接线）：

- `DraftTextPlan`：从 target prompt 剔除 `image_token` / image pad /
  `<|vision_start|>|end`，保留纯文本 token；`prefix[i]` = 原 prompt[..i]
  的文本 token 数（= 紧凑 position）。
- prefill：`draft_text::runs` 把 chunk 切成文本 run；`encode_dflash_chunk`
  只切这些行的 target taps，按 `run.text_base` 的紧凑 position 写入 draft ring。
  图片 turn 禁用整 chunk 延迟 encode（延迟账只有 target base）。
- decode：`target_pos` 继续走 target KV/块表；`draft_pos` 独立走紧凑文本
  position（`dflash_encode` / propose / `note_draft_covered`）。
- 账本：`DraftRingTag` / `seal` / `claim` 全改读 `draft_text_ids` + 文本输出；
  leave-gap 删图不改变文本顺序 ⇒ 文本 ring 可继续复用。
- 纯文本 plan：`ids == prompt`、`prefix[i] == i`，路径与旧实现逐字节同源。

**A/B**（单 3090 Ti / d7 / 3×1280×736 截图 / cold；AL 取服务端 turn 指标）：

| case | 旧（全序列 draft） | 新（文本影子） | 判读 |
|---|---:|---:|---|
| 长文本 + 3 图 + 问题在最后 | 2.63 | 2.66 | 持平略升 |
| 暗号在长文本开头 + 3 图 + 问暗号 | 2.38 | **2.54** | 文本参考生效 |
| 3 图 + 问题在最后 | 3.00 | 2.80 | 图片直读略降 |
| 问题在前、prompt 以 3 图结尾 | 3.50 | **6.50** | 最坏形态大幅修复 |
| 滑窗删图（keep=2，turn 3/4 删图） | — | AL 5.00 / 5.00 / 2.62 | ring 沿用，无清零 |

滑窗删图日志（新臂）：

```text
leave-gap: 删 [32,1088)=1056 tok/33 页 · 保留前缀 1 + 后缀 35 页 / 1152 tok
草稿 ring 沿用:slot=0 cached=1152/text=62 覆盖=[0,78)
```

**双 3090 TP2 门**（text-shadow binary，`spec-off` / `d5`）：

- **spec-off greedy 恒等**：`color-end`（问题在前、3 图结尾）与 `needle`
  （长文本暗号 + 3 图）两 case，新旧 binary 的 target 文本**逐字节相同**；
  JSON 仅 `wall_s` 不同。
- **纯文本 W1/W2**：同 prompt/session，先 solo 512 再 B-first + A；两段都是
  208 轮 / 303 accepted / AL **2.46**，`spec-accept` 逐行一致。
- **C3D d5**：两次 2k/512：聚合 **165.4 t/s = 1.43×**、**153.5 t/s = 1.50×**
  （best solo 115.3 / 102.5；冷/热 cache 两种起点）。
- **C3 相位**：四阶段 PASS，dual-decode 聚合 120.8 t/s；B 退场后继续。
- **TP2 滑窗删图**（4 轮 / keep=2 / 1024²）：turn 3/4 删图后 cached
  1088–1216、prefill 1136（只新图），AL 5.00 / 5.00 / 3.75，ring 沿用。

**2026-11-29 主干并发回归**（主干 N8 图缓存版）：

| 测试 | 结果 |
|---|---|
| `concurrency_vision.py attention`（图片 prompt W1/W2） | W1/W2 各 **83 轮** `spec-accept` **逐行一致** |
| `concurrency_vision.py dual`（needle + color 两路） | 两路 200；needle=`BLUE-FALCON-731`、color=`绿色` |
| `concurrency_vision.py delete`（两 session ×4 轮 / keep=2） | 全程 200、无跨 session 暗号、`草稿 ring 清零=0` |

> FI plan 哑输出最终按 **N8** 方案由图持有：`GraphPlan::fi_plan_out` 每图
> 分配一次，`close()` 释放；`launch_fi_plan_sync` 不 free。本分支 WIP 曾
> 试过“每次 alloc + launch 后 free”，会与图复用冲突，已丢弃，不并入。

**真机抓到的 off-by-one**：`draft_text_pos` 初版写成 `text_len + out.len()`，
首轮 anchor 被算成 `text_len+1`，导致 spec 诊断 `ids=[]` 越界 panic。
正确式 = `text_len + out.len() - 1`（`out.last()` 才是当前 anchor）。
诊断 `drafts[i]/ids[i]` 也已改 `get()`，短/空块不再 panic。

**受控删图 AL 实验**（双 3090 / d5 / 6 轮 / keep=3 / 256² 小图 +
长文本暗号；固定 assistant，旧/新 prompt 逐字节同）：

| turn | 事件 | 旧全序列 | 新文本影子 |
|---:|---|---:|---:|
| 1 | cold | 3.00 | 1.88 |
| 2–3 | 加图，无删 | 1.88 | 1.88 |
| 4 | 删 image0 | **1.67**（ring 清零） | **1.88**（ring 沿用） |
| 5 | 删 image1 | **1.50**（ring 清零） | **1.88**（ring 沿用） |
| 6 | 删 image2 | **1.67**（ring 清零） | **1.88**（ring 沿用） |

旧日志：`草稿 ring 不可沿用: token 不符 / 缺窗口头 ⇒ 清零`；
新日志：`草稿文本影子: prompt=... text=...` + `草稿 ring 沿用: cached=.../text=...`。
两臂 target cached 均 90.8–92.2%（leave-gap 吸收），差异只在 draft ring。
这说明用户观察到的“删图当轮 AL 瞬时下降”是 **draft ring token 序列变化导致清零**；
文本影子序列下文本 token 顺序不变，ring 继续复用，AL 不掉。

> ⚠️ **不要把这个 1.88 当 GUI 平均效果**：该实验是 16-token 固定暗号 + 固定
> assistant，greedy 下每轮 m 模式都是 `[5,2,0,0,0,0,0,0]`；turn 指标里的 `al`
> 是 **emitted/round**，`(7+8)/8 = 1.88`，不是 accepted/round。它只证明“删图后
> ring 是否清零”，不证明真实 agent 的平均 AL 提升。真实 GUI 日志（n=56）的 AL
> 分布是 min 1.40 / p25 2.98 / median **3.20** / p75 3.50 / max 5.15；旧 baseline
> 没有用同一批真实请求重放，暂时不能从这份日志单独量化提升幅度。

**边界/权衡**：文本影子让 draft 失去图片 token 直读；纯看图任务只小幅下降
（3.00→2.80），而 prompt 以图片结尾的文本依赖任务大幅上升（3.50→6.50）。
这不是“所有场景都更快”，而是“文本参考不再被截图挤掉”。若后续 GUI 真实
工作负载显示图片直读更重要，可考虑每图保留 1 个 summary token；但这会破坏
删图后的文本紧凑 position 不变性，需另做 position 稳定化。

**GUI OCR 读图（2026-11-29 受控复现）**：1280×736 截图 + 16 行 UI 文本，
要求 OCR。必须区分「OCR 文本段」和「ignore_eos 长尾」：

- **前 64 token（纯 OCR 文本）**：split=on/off 的 `spec-accept` **逐行相同**，
  都是 16 轮 / 47 accepted / 63 emitted ⇒ OCR 文本本身没有被 split 打掉。
- **256 token（`ignore_eos` 强制进入 special-token 长尾）**：split=on
  129 轮 / AL 0.98；split=off 77 轮 / AL 2.31。前 16 轮仍逐行相同，
  分叉从 pos≈1062 开始：target 进入 `248044–248069` 的 special-token 区，
  split=on 的 drafts 选成 `248069/248058/...`（上半词表错 token），
  split=off 的 drafts 与 target 对齐。

| 配置 | 256 tok wall（同 cache） | accepted/round | 判读 |
|---|---:|---:|---|
| TP2 d5，split=on | 3.00s | 0.98 | 长尾 special token 崩 |
| TP2 d5，split=off | **1.96s** | **2.31** | 长尾恢复 |
| TP2 d5，split=on + 全序列 draft | 3.66s（cold） | 1.09 | 给图也只 +0.1 AL |
| 单 3090 DFlash d5 | 3.30s（cold） | 2.24 | 无 split，长尾正常 |
| 单 3090 MTP d3 | 3.72s（cold） | 2.16 | MTP 也能用图像 hidden |

**判读修正**：之前把 60% 降速直接归因于“DFlash 不会读图”不准确。受控 OCR 的
文本段 AL 正常（2.94 accepted/round）；掉速出现在 **special-token/长尾**，
且只在 `tp_vocab_split=true` 下出现。根因面收窄到 **TP2 半表 draft
候选/selector 对上半词表（special token）的选择**，不是文本影子，也不是
DFlash 的 OCR 能力。真实 GUI 请求若在 OCR 文本段就掉速，需要该请求的
`spec-accept` 位置账才能定；当前证据指向长尾/tool-call/控制 token。

**与 vLLM / SGLang 的对照**（本地源码）：

- vLLM `use_local_argmax_reduction`：greedy draft 用 **per-rank local argmax
  + all-gather (max, global id)**，不做 top-k 半表合并；采样档要求全 logits。
- SGLang `_DflashDraftSampler`：tp>1 时 **per-rank shard (max, global id)
  → all-gather → first-max**，并明确“tie 与全词表 argmax 逐位一致”。
- owl DFlash 的生产路径是 **top-16 半表候选 → `TopkMergeHalves` → 全表
  selector 码本**；special token 落在上半表时，selector 的候选/码本对齐
  出现偏差（下半表普通文本正常）。修法二选一：
  1. greedy 档照 vLLM/SGLang 走 **local argmax + all-gather**（绕开候选合并）；
  2. 保留 selector 时，修 `TopkMergeHalves`/码本行的上半表映射，并加
     “upper-half special token” 单测（如 248044/248045/248046）。
- **临时规避**：GUI agent 单请求直接 `--set parallel.tp_vocab_split=false`，
  OCR 长尾恢复、文本 solo ~215 t/s；代价是双流 overlap 掉到 ~1.0×。


⚠️ spec 路径的 target 文本本来就不是逐字节稳定（同 build 同 prompt 的 cache
cold/hit 两次输出可不同）；text shadow 的正确性门仍是 **spec-off greedy 恒等**，
不能拿旧/新 binary 的输出文本差异当回归。

### C2 长 prefill 到达：基线、修复与残余

同一 boot、spec on，A 已在 decode，新请求 B 中途到达：

| B prompt | A solo | A while B prefill | A 降幅 | A during p99 | B TTFT |
|---:|---:|---:|---:|---:|---:|
| 2.6k | 93.5 t/s | 25.1 t/s | **−73.2%** | 208.2ms | 1.91s |
| 8.6k | 105.2 t/s | 18.4 t/s | **−82.5%** | **335.8ms** | 6.40s |

- 2.6k 档 p99 208ms，超过 C2 单次黑洞参考线 176ms；8.6k 档 335.8ms
  明显超界。B 退场后 A 会恢复（2.6k 档整体 decode 78.7 vs solo 93.8，
  −16.0%）。
- 根因方向：prefill owner 非抢占 + 2 拍/100ms 预算下，B 的 256-token
  prefill 片间 A 只拿到有限 decode 步；长 prefill 把 A 的“体感速度”压到
  1/4–1/5。
- 修复方向：更细的 prefill slice / 片间 decode 保底步数，不动
  “prefill 非抢占”裁决；2026-11-29 已落地自适应 4/2 拍（下节）。

**2026-11-29 修复：自适应片间拍数（短 4 / 长 2）**

`PREFILL_SLICE_TOKENS` 保持 256（实测 TP2 片 112–146ms；128 片虽只 ~64ms，
但片数翻倍 + 总 decode 配额使 B TTFT 2.7→5.1s；192 在 TP2 触发更密边界
事件，出现 2s 级尖峰，均否决）。片间 decode 拍数按**当前/下一个 prefill owner** 的剩余长度选：

- `remaining <= 4096` ⇒ **4 拍**（短 prefill 片数少，给 A 平滑）；
- `remaining > 4096` ⇒ **2 拍**（长 prefill 不把 B TTFT 拉到 20s 级）。

TP2 / 2.6k 新请求实测（同一 build）：

| 档 | A during p50 | A during p99 | A while-B | B TTFT |
|---|---:|---:|---:|---:|
| 基线 2 拍 / 256 | 152.6ms | 208.2ms | 24.6 t/s | 2.28s |
| 4 拍 / 256（单 3090 两跑） | 32.1–32.8ms | 205–230ms | 55.9–61.3 t/s | 2.65–2.73s |
| 4 拍 / 256（TP2 两跑） | **23.7–28.4ms** | 177.6–345.9ms | 35.2–39.7 t/s | **2.41–2.58s** |

- A 的典型间隔回到 solo 水平（TP2 solo p50 28.5ms），B TTFT 只涨 ~0.3–0.7s。
- p99 在 n<100 时实际是 max，受外部 3080 服务/ComfyUI PCIe 抖动影响大：
  同配置两跑 p99 可差 170ms；典型 p50 才是稳定判据。
- 长 prefill：4 拍时 C3 的 8.8k B TTFT 曾到 **21.8s**；自适应 2 拍后回到
  **3.5s**（C3 四阶段仍 PASS）。
- C2 仍不改“prefill 非抢占”；剩余尖峰属于单次 256-token 片本身（112–146ms）
  加 decode 抖动，不再通过继续缩片换取。
- **C4**：旧档 `R_recover=0.994 / 1.004 / 1.001`；2 拍档 **1.001**；
  post p50 23.9–24.5ms vs solo 同位置 23.9–24.3ms。
- **C5**：旧档 3 轮 12/12 200，A2 命中 96.2–98.7%，B post p50
  25.4/32.4/25.4ms；2 拍档 2 轮全 200，A1 TTFT 1.43–1.51s，A2 98.1–99.3%，
  post p50 33.0–33.1ms；无逐轮恶化。
- **E 准入/池**：两路 74.7k/79.1k prompt 同时驻留，`/debug/vram`
  host=0/evicted=0；第三路不再无界等（N7，见 §4）。未驱逐 owner。

### 3.3 C6 全量（2026-11-28 二轮；2026-11-29 增量复验）

环境：2×3090 Ti / TP2 / ctx 65536 / `max_concurrency=4` / prefix_cache=true /
FI；`roadmap.local/accept-2026-11-27/` 原配方复跑。

**2026-11-29 最终增量**（d5 / reserve=32768 / 自适应 4-2 拍 /
max_concurrency=4）：A 4/4、B 4/4 完成（颜色回忆 2–3/4，`think=false` 仍有
1 路按首轮“Reply OK only”回答 OK，属模型指令跟随，不是并发错）、
C 32/32 0 错误、D 4/4、E 8/8、F `Penguin`、G `Beijing`、
**P1 加压 20/20**；日志 **N4=0、ILLEGAL/NaN/panic=0、0 5xx**。

本轮还修了两个收尾/诊断缺陷：

- `draft_trace` 空草稿 `drafts=[]` 时按 `depth` 盲索引 panic → 改为
  `0..depth.min(drafts.len())` + ids 边界守卫，并加空/短 drafts 单测；
- 视觉 turn 的 `vlm.merged.copy/peer` 根块跨 chunk 存活但未显式归还，
  每图触发 2 块 N4 WARN → 在 turn_end/abandon 按 rank face 显式 free
  （缓存块 `Owner::Cache` 不动）；视觉复跑 N4 归零。


| # | 场景 | 结果 |
|---|---|---|
| A | 4 路混合长度（512/2048/8192/16384 词池） | **4/4**，3.3–17.2s |
| B | 4 会话 × 3 轮多轮 | **4/4 完成，颜色回忆 4/4** |
| C | P1 短 prompt ×4 并发×8 轮，每轮一路 3 chunk 断流 | **32/32，0 错误** |
| D | 同 prompt 4 路 | **4/4** |
| E | 断流后 8 连发 | **8/8** |
| F | 视觉 `bird.png`（`think=false`, max 128） | **`Penguin`** |
| G | tools `get_weather` | `finish=tool_calls`，`{"city":"Beijing"}` |
| H | 长输出 4 路 ×3 轮（1024 tok） | **12/12**，22–25s/轮 |
| I | P1 加压 4 并发×5 轮，每轮一路断流，2048 tok | **20/20** |

- P1 合计 **52 个同签名请求**（C 32 + I 20）全过。
- 全部日志 **0 ILLEGAL / 0 NaN / 0 pump 错误 / 0 EngineInvariant /
  0 5xx**；仅有客户端断流的预期 `事件投递失败` 与 N4 未归还块 WARN
  （N8 前；N8 后 targeted 复测已清零，见 §4）。
- 视觉默认 `max_tokens=32` 时思考链会截断答案（无错误）；验收用
  `think=false` + 128 tok，输出 `Penguin`。
- C6 结论：**2 拍档 + N5 后无硬错误；`bt_owner` 方向仍成立。**

### 3.4 测试台

```bash
uv run --no-project python tools/fixture/concurrency_contract.py c2 --port 8136
uv run --no-project python tools/fixture/concurrency_contract.py c3 --port 8136
uv run --no-project python tools/fixture/concurrency_contract.py c4 --port 8136
uv run --no-project python tools/fixture/concurrency_contract.py c5 --port 8136 --rounds 3
uv run --no-project python tools/fixture/concurrency_contract.py e --port 8136 \
    --long-tokens 74000 --long-count 3
uv run --no-project python tools/fixture/concurrency_contract.py n5 --port 8136
```

`c2` 判据 = 到达后 p99 ≤ solo p99 + 150ms；`c4` = `R_recover ≥0.95`；
`c5` = 3 轮 0 挂起/0 5xx；`e` = 长上下文同时驻留/排队不驱逐 owner；
`n5` = 慢客户端停读 + 正常 256 tok 完成，慢连接被弃置且正常 p99 ≤100ms。

---

## 4. 问题与下一阶段

### N1 / N2（已定谳并解决）

**根因（2026-11-28）**：不是计算墙，而是解释器**逐节点阻塞发射**。
生产 `InterpEnv.block_pool_bytes=0`（旧结论“池无收益”基于大 chunk GPU 已满）
⇒ `emit_launch` 无池时走 `face.launch().await`，每个节点一次命令往返；
tiny-T prefill 有 ~5k 节点，`eval_ops` 对 61 tok 实测 **146ms**，与 token 数
无关。大 chunk 的 GPU 计算把这段 host 税掩盖了。

**修法**：生产解释器块池改为 **128MiB**（`EnvProvider::from_config`；
`block_pool_bytes` 旧配置键仍退休，内部常数）。池命中时发射攒批、
`flush_pool` 一次提交；只延迟 free，不预分配，峰值上限 +128MiB。
旧“首片 burst / 尾块合并”实验因推高 C2 p99 已全部回退。

**实测（双 3090 Ti / FI / c2 / prefix on）**：

| 项 | 修前 | **128MiB 池** |
|---|---:|---:|
| tail 61–63 tok `eval` | 146–155ms | **42–50ms** |
| 256 tok chunk `eval` | ~166ms | **~70ms** |
| 1.3k 双请求 B TTFT | 1.36–1.51s | **0.94–1.13s** |
| 同场景 A 完成 | 3.36–3.62s | 2.94–3.13s |
| C2 p99（3 次） | 163–176ms | **139.2 / 140.0 / 141.1ms** |
| C2 max | 202–675ms | **206 / 175 / 180ms** |
| 2.6k B 墙钟 | 2.24–2.75s | **1.87–1.94s** |

- **N1 目标达成**：1.3k B TTFT ≤1.2s 三次全过（0.94/1.06/1.13s）；
  2.6k B 墙钟 ≤2.5s。
- **N2 +120ms 目标达成**：C2 相对 solo 约 **+113–115ms**（bound +150）。
- C6 在 128MiB 池下全量复跑：A 4/4、B 4/4、C 32/32、D 4/4、E 8/8、
  F `Penguin`、G tools Beijing、H 12/12、I 20/20；0 hard error/5xx；
  仅 N4 WARN 20 次（N8 前）。
- 池指标：hit 638k / miss 38.8k / spilled 1.1k；峰值按预算封顶。
- 旧“首片 burst / 尾块合并”只作为反例保留：它们降 B TTFT 但 C2 p99
  182–194ms，已回退。

### N3 短输出并发（2026-11-28 复测：已不亏）

N1 的 128MiB 解释器块池 / 2 拍调度落地后，旧“冷 64 tok 并发慢 9%”结论**不再成立**：

| 场景（2×3090 Ti / c2 / spec on / 64 tok 输出） | 顺序 | 并发 | 判读 |
|---|---:|---:|---|
| 短 prompt 64 tok，冷 | 1.378s（0.607+0.771） | **1.229s** | 并发快 **11%** |
| 同两 prompt，cache-hit 后 | 1.812s（0.922+0.890） | **1.211s** | 并发快 **33%** |

主因是旧的逐节点 launch 固定税已被块池消掉；W2 重叠不再被 prefill 的
~140ms/chunk 税吃掉。**不新增“短输出禁批”gate**（会反伤 cache-hit 场景）。

### N4 cache-hit

全命中结构上 `fed=cached_len`，直接 gen；≥95% 命中实测 TTFT **149–151ms**；
部分命中仍需 prefill 后缀，非抢占排队。不新增全命中专用快路。

### N5 慢客户端（已落地）

- `service/pump.rs::deliver` 改为 **`try_send`**；sink 满 ⇒ `Delivery::Full`，
  下一拍取消该 turn；sink 关闭 ⇒ `Delivery::Closed`，同路径弃置。
- 引擎线程**不再 await 单个 sink**；`client.slow` / `client.closed` 计数，
  日志 tag `client-slow`。终态事件若 sink 满，sink 被移除（客户端读到 EOF/Reset）。
- 回归：`sched_policy` 之外新增 `service::pump` 3 个单测（满/关/终态满），
  **3/3**。
- E2E（`concurrency_contract.py n5`）：慢客户端停读 + 正常 256 tok：
  正常 **200、p99 35.6–36.9ms**（纯 W2 ~33.4ms，约 +7–10%；solo 25.7ms），
  慢 turn 在 **4867/16384** token 处被 `client-slow` 弃置，连接终态；
  无全局停拍。

### N6 C6 全量（已落地）

2026-11-28 已完成：视觉 `Penguin`、tools Beijing、断流 32/32 + 20/20、
长输出 12/12；0 hard error/5xx。N4 未归还块 WARN 已由 N8 清零。

### N7 准入 queue/429/max_wait（已落地，2026-11-28）

**语义定谳**（`apps/server/src/service/chat.rs::acquire_turn_slot`）：

| `admission_on_full` | 服务面 permit | HTTP 终局 |
|---|---|---|
| `reject` | `try_acquire`，**零等待** | 429 `no_slot` + `Retry-After` |
| `queue:0` | `try_acquire`，零等待 | 429 `queue_timeout`（与 reject 可区分） |
| `queue:<ms>` | 最多等 `ms` | 等到位 → 正常提交；超时 → 429 `queue_timeout` |

- permit 在**渲染 / 图像预处理之前**获取：满员时不再白做 100k prompt 的
  渲染与视觉预处理。
- **删除了提交后的“未见 Prefill 即排队超时”定时器**。它把长 prompt 的
  首个 chunk 误当排队：1200 tok / 500ms 档实测把已经在跑的 turn 杀掉。
  提交后的池准入由引擎 `admission_gate` 自己的 `max_wait` 收口。
- 单测：`turn_slot_tests` 5/5（reject 立即、queue:0、queue 超时、
  释放后拿到、关闭与满员分离）。
- E2E（`max_concurrency=2`，3 路同时 1200 tok prompt / 64 tok 输出）：
  - `reject`：2×200（1.2/1.4s）+ **1×429 在 11ms**；
  - `queue:500`：2×200（2.7/3.0s）+ **1×429 在 512ms**；
  - 无第三路无界等待。

### N8 N4 未归还块清零（已落地，2026-11-28）

C6 日志里的 WARN 不是单个泄漏，而是四个独立真因：

1. **`fi.plan.sync.out` 每步现分配**（`GraphPlan::fi_plan_out`）：长 decode
   一个 turn 挂出数百个 2B 块。改为 **每张图缓存一个**，
   `Owner::System` + `AssetClass::Graph`，`GraphPlan::close()` 统一归还；
   每步分配也一并消失。
2. **DFlash2 fold 的副作用根**（`spec.rs` 两处 `fold_dev`）：
   `eval_ops_multi_scoped_env` 的 `keep_roots=true` 把 96 个根留在
   `Turn(t)`；根是“核就地写 GDN 池”的占位，没人读。改走
   `eval_ops_side_effect_env`，根与 arena 收尾全还。
3. **DFlash2 prefill 误留 MTP seed**：`seed_hidden` 只有 MTP 的
   `propose_first` 消费，DFlash2 的 `dflash_propose` 从不读。改为仅 MTP
   保留，否则每 turn 2 块 `owl_narrow_strided_f16`（20 KiB）。
4. **双 rank 首轮 eager propose 的 peer 结果丢弃**：`r1?` 只校验错误，
   `(root, arena)` 未还到 rank1 face ⇒ 每 turn 一整套草稿层残块
   （marlin×5 / conv / embed / norm / silu）。现在 peer 根+arena 在 rank1
   face 上显式 `free`。

**复测**（2×3090 Ti / TP2 / 512 tok × 2 路，spec on）：
N4 WARN **0**、N4 兜底释放 **0**；此前同场景为 13 块 / 1188 KiB 每 turn。
`GraphPlan` 单测新增“哑输出块按图缓存 + close 释放”。

**缺资产测试债**：工作树按 `docs/devlog/dev/README.md` 补齐
`crates/models/assets` 软链与 `testdata/` 本地面后，
`store_admission_gate` **7/7** 复验通过。全量 engine 套件未在本轮重跑。

#### 两阶段 finish 实测：NO-GO（2026-11-29）

已按“两路 accept 提前 → 两路 propose 先填槽/回放 → 逐路 harvest/fold/emit”
实现（试验 patch 留在本地 `roadmap.local/2026-11-29-两阶段finish-试验.patch`，
代码已回退）。W2 实测：

```text
finish.w2 p50      9.276 → 8.910ms（−0.37ms）
round_ms.w2 p50   32.372 → 31.457ms（含 verify 噪声）
harvest.t0         6.793ms（等两张 propose）
harvest.t1         1.326ms
launch.t0/t1       0.031 / 0.026ms
fill               0.115ms
```

根因：**所有图回放与热路径 H2D 共用单条 STREAM_COMPUTE（FIFO）**。
第二张 propose 入队后，turn0 的 harvest D2H 只能排在它后面 — 两路
propose 仍串行（约 2×3.4ms），两阶段只是把等待从 t1 挪到 t0；
fold/emit 的 host 侧又只有 ~0.1ms，没有可重叠的 1–3ms。**不要重开**，
除非先改执行模型（propose 独立流 + event 依赖，或 batch propose）。

**固定同 prompt C3D（2026-11-29）**：同一段 2k prompt 给 A/B，预热一次，
512 tok × 3 跑，聚合 **166.1 / 157.0 / 155.6 t/s = 1.451 / 1.500 / 1.497×**。
这确认当前 3090 TP2 / x8 链路的稳定上限约 **1.5×**，不是随机词池噪声。

**当前剩余优先级（2026-11-29 收口）**：

1. **P0 1.6× 目标**：固定同 prompt 上限 ~1.5×；下一杠杆三选一：
   **batch propose**（一张图吃两个 ring，唯一有望补 2.9ms 的代码项）、
   **硬件 x16 槽**（3090 41:00 当前 x8，可省 ~1.3ms/轮 AR）、
   **D1 草稿注意力核**；都不做则按 1.5× 收口。
2. **P1 断流轮 429 亚秒竞态**：reject/queue 各 19/20，决定服务面修 permit
   还是客户端按 `Retry-After` 重试；
3. **P3 文档**：交接已刷新到当前 HEAD，旧 20.29/29.49 是 x16 口径，不再作基线。

通信/AR 多 block/per-block、长 prefill 512、depth d4/d6、两阶段 finish
均已闭环，见 `owl-dual-decode-operator-profile-2026-11-29.md`。

---

## 5. 明确不做

1. **prefill 抢占 / 高优先级抢 owner**：chunk 边界换 owner 会串状态。
2. **P1a 混合步**（prefill+decode 同 forward）：已实测无收益，INT8 有收尾缺陷。
3. **batch fold**：19MiB/turn 带宽界，合 launch 只省 ~0.1ms。
4. **宽 8 / padded max**：c4 非目标，收益被按行计费/AL 抵消。
5. **device-side rep 逐行**：host 补偿已够。
6. **“窗口口径 c2×c1”作为 C3 门**：含 cold prefill，只按 C2 看。
7. **“solo vs c2 逐字节相同”作为硬门**：批宽末位差异，改用 C6 口径。

---

## 6. 历史标定与旧数据

### 6.1 切片标定

| 档 | C2 p99 | C2 max | B 墙钟（2.6k） | 结论 |
|---|---:|---:|---:|---|
| cap 256 + 8 拍 | 169–173ms | 194–342ms | 3.3–4.0s | 旧档 |
| cap 192 + 8 拍 | 167.8–170.4ms | 194–197ms | 4.43–4.74s | 降片长不降 p99 |
| cap 128 + 8 拍 | 169.0ms | 193ms | 6.75s | 更差 |
| **cap 256 + 2 拍 + 100ms** | **163.2–175.9ms** | 202–675ms | **2.24–2.75s** | 现役 |
| cap 256 + 1 拍 | 175.9ms | 232ms | 2.08s | B 更快但 A 3.9s，拒绝 |

### 6.2 旧吞吐（禁缓存 std；只作历史，不作 C3）

| len | c1 prefill/decode | c2 prefill/decode | c4 prefill/decode |
|---|---|---|---|
| 512 | 2394 / 190.8 | 1571 / 209.4 | 1212 / 193.3 |
| 2048 | 2714 / 150.7 | 2346 / 169.4 | 2070 / 145.1 |
| 8192 | 2634 / 130.6 | 2309 / 67.5 | 2054 / 56.1 |

判读：≤2048 c2 聚合 ×1.09；8192 c4 掉到 ×0.5 是 AL/按行计费算术，
不是调度 bug。跨 build 必须同报 AL，不能只比 decode t/s。

### 6.3 架构审视结论

旧「并发慢/坏」的主因是**执行模型**（batch 后贴的第二套执行、per-turn 图槽/
单例状态），调度是次因（两套门/宽度）。S1–S5 已把 W=1 也统一到批路径；
当前问题已转为 prefill 固定税与短输出并发，而不是“两套执行”；
N4 未归还块、准入语义、慢 sink 与 C6 已收口。

---

## 7. 复现

```bash
cd packages/owl-worktrees/m2-tp2-race
uv sync --project crates/kernels          # triton 3.7.1 AOT 环境
cargo build --release -p server

./target/release/server \
  -p profiles/qwen38_27b-3090_tp2.local.toml \
  --set runtime.max_context_length=65536 \
  --set runtime.max_concurrency=2 \
  --set server.bind=127.0.0.1:8136 \
  --log-level info
```

停服：`Ctrl-C` / `kill -INT <server pid>`；worker 会改名，按 `nvidia-smi`
查残留，不要 `pkill -f`。

代码坐标：

| 面 | 文件 |
|---|---|
| 相位/时间片/owner | `crates/engine/src/sched/sched_policy.rs` |
| 准入/批门/块长 | `crates/engine/src/sched/scheduler.rs` |
| prefill/decode 执行、`bt_owner` | `crates/engine/src/exec/phases.rs`、`running.rs` |
| spec 批/verify/fold | `crates/engine/src/exec/spec.rs`、`graph/graph_fleet.rs` |
| 测试台 | `tools/fixture/concurrency_contract.py` |
