# GGUF × KVMem 专项：问题清单与优化路线（2026-11-30）

> **2026-11-30 合并状态**：J8/J256 + P0 + 4×2048 split + iq3 GDN f16/单槽 Tail 修复均已合入 main（`ec303ac0`）。详见 `gguf-main-merge-2026-11-30.md`。


> 范围：单张 RTX 3090 Ti 24G，Qwen3.8-27B GGUF IQ3_S / IQ4_XS，
> KVMem 开/关，DFlash2 d7，视觉塔保持开启。
> 目标不是“再跑一遍 std”，而是把 **长上下文追问的 TTFT / decode**
> 和 **KVMem 的选择、换页、容量**拆到算子与配置层，找下一刀。
>
> 前序卷宗：
> - `single-3090-capacity-2026-11-30.md`：IQ3 249.9k / AWQ+KVMem 262k / IQ3+KVMem 262k
> - `single-3090-agent-followup-operator-2026-11-30.md`：64k/128k 追问 + CUPTI 算子账
> - `int8-vs-fp8-agent50-operator-profile-2026-11-19.md`：50k 追问的 INT8/FP8 算子占比

---

## 1. 一句话现状

- **64k 追问健康**：TTFT 160–510ms，decode 74–107 t/s，5 轮 cached 99.4–99.9%。
- **8/16/32k 不需要 KVMem**：追问 decode 与 dense 同级，冷 prefill 反而慢 3.6–3.9%；
  选择阶段只占冷 prefill 2.7–3.5%，追问阶段几乎为零。
- **J=8 小 m MMQ2 已复位**：P3 `tile_y` 守卫 + `m_pad` + I=64/128 线程；
  32k/128k 追问 decode +4–5%，verify GPU −5.1%，答案正确（见 §9）。
- **128k 追问曾出现隔轮重算**：快轮 TTFT 188–242ms，慢轮 3.3–6.3s；
  根因 = prompt 后第一张生成页边界没留 Durable/Tail 快照。
  **2026-11-30 已修**：128k 追问四轮 149–195ms、cached ≥99.93%（见 §7）。
- **262k KVMem 能跑**：IQ3 逻辑 262k / 物理 240k（1.09×，接近稠密）；
  AWQ 逻辑 262k / 物理 62.6k（4.19×，真正超卖）。
- **GGUF 的冷 prefill 是 attention + MMQ2 各约一半**；
  **追问快轮 decode 的 verify 约 48.5ms/轮**，其中 target GEMV 12.7–13.7ms，
  IQ4 INT8 attention 13.3ms（IQ3 FI 7.2ms）。
- **KVMem 选择层在 262k 是秒级开销**：262k 请求 `select.total` 34.6–35.9s，
  宿主换页 3.7–4.0s；128k 首轮 `select.total` 8.25s、`srv.swap.out.put` 8.84s，
  冷 TTFT 反而比 dense 高 9.5% ⇒ **128k 默认 dense，KVMem 只在 ≥200k/池不足时开**。

---

## 2. 已发现的问题清单

严重度：P0 = 阻断目标；P1 = 直接吃 TTFT/decode；P2 = 有收益但非主矛盾。

### GK-01（P0）128k 隔轮重算：Tail 快照/链游标没接上

**现象**

```text
IQ3 128k：T1 188ms → T2 6301ms → T3 240ms → T4 3674ms
IQ4 128k：T1 201ms → T2 5677ms → T3 242ms → T4 3328ms
64k：五轮全部 160–510ms，无慢轮
```

**证据**

```text
IQ3 T1: matched=3982 m_raw=3981 尾快照层=None → cached 127392
IQ3 T2: matched=3984 m_raw=3840 尾快照层=None → cached 122880
IQ3 T3: matched=3986 m_raw=3985 尾快照层=None → cached 127520
IQ3 T4: matched=3988 m_raw=3904 尾快照层=None → cached 124928
```

`m_raw` 是 `reuse_face` 裁到“最后一个有 GDN 快照的边界”后的块数；
慢轮 `m_raw` 掉到 3840/3904，尾部 4.6k/2.7k 被重算。

**最可疑代码点**

```text
crates/engine/src/exec/turn_end.rs
  at  = chain.blocks() * page
  fed = act.fed
  只有 at == fed 才 capture_snap_at_cursor(Tail)
```

快轮新增 81–90 token，`at` 页对齐 127392，`fed` 127473 ⇒ `at != fed` ⇒ 跳过补拍；
下一轮回退到旧快照重算，慢轮结束才补拍 ⇒ 快/慢隔轮振荡。

**已排除**

| 旋钮 | 结果 |
|---|---|
| `snap_device_slots 2 → 4` | 仍隔轮 |
| `snap_tail_keep 2 → 4` | 仍隔轮 |
| `max_context_length 140k → 160k` | 仍隔轮 |
| 64k 上下文 | 不出现 |

**下一步**

1. 在 `turn_end` 增加 `at < fed` 的页游标补拍路径，保持“快照边界 = GDN 态边界”不变量。
2. 若 GDN 态只能落在 `fed`，则需把 partial page 的状态推进/对齐，不能静默拍错态。
3. 回归门：128k 连续 5 轮 `cached/prompt ≥ 99%`，且 T1–T4 TTFT p50 ≤ 300ms。

---

### GK-02（P1）短后缀长上下文 attention 是 TTFT 地板

**现象**：128k 快轮 TTFT 190–242ms，GPU prefill 168–189ms；
新增只有 69–90 token，却要扫 127k KV。

| 项 | IQ3 | IQ4 |
|---|---:|---:|
| eager prefill | 168ms | 189ms |
| attention 主体 | FI 约 56ms | `owl_int8_prefill_paged_split` **86ms** |
| 短后缀 GEMM | `iq3s_j64` 33ms | `iq4xs_j64` 42ms |

IQ4 的 `owl_int8_prefill_paged_split` 16 发 × 5.4ms/层；
这是 IQ4 快轮 TTFT 的第一大项。

**候选**

- T=64/96 专用短后缀 prefill attention（decode-style GQA / split-K）；
- IQ4 INT8 split 核的 tile/CTA 形状；
- 短后缀 GEMM 的 j64 → j128 或 QKV/MLP 融合。

**预期**：TTFT 190–240ms → 150–200ms（−15~25%）。

---

### GK-03（P1）IQ4 INT8 decode attention 明显高于 IQ3 FI

**现象**：128k 快轮 verify 每轮：

```text
IQ3: FI attention 7.2ms/轮
IQ4: owl_int8_decode_pth4_pc_split 13.3ms/轮
```

两边 verify 总时接近（48.3 vs 48.8ms/轮），但 IQ4 的 attention 是最大单项之一。
若 INT8 decode attention 能做到 FI 量级（7ms），每轮省 ~6ms：

```text
round 61.7 → 55.7ms
decode 65.7 → ~73 t/s（+11%）
```

**候选**：INT8 GQA decode 的 FI 风格核；K scale / V token-major 布局一起处理，
不能只换核。质量门必须覆盖 1k/8k needle 与多 nonce。

---

### GK-04（P1）KVMem 选择层/换页开销在长上下文是秒级

**2026-11-30 首轮 128k 基线（IQ3 + KVMem，workspace 4096，max_ctx 140k，GPU2）**

| 轮 | TTFT | prefill | decode | AL | cached | KVMem 账 |
|---|---:|---:|---:|---:|---:|---|
| T0 冷 | 133.3s | 133.2s / 956 t/s | **9.3 t/s** | 2.60 | 0% | `select.total` 8.25s；`srv.swap.out.put` 8.84s；`spec.bnd.snap` 2.95s |
| T1 快 | 178ms | 168ms | **64.7 t/s** | 3.70 | 99.94% | verify 48.3ms/轮；propose 4.9ms |
| T2 慢 | 6.87s | 6.86s / 680 t/s | **15.2 t/s** | 6.00 | 96.34% | `srv.swap.out.put` 1.92s；`spec.bnd.full/snap` 1.91s；`spec.finish` 1.97s |
| T3 快 | 215ms | 206ms | **65.3 t/s** | 3.70 | 99.93% | verify 48.0ms/轮；propose 4.85ms |
| T4 慢 | 4.06s | 4.05s / 679 t/s | **57.3 t/s** | 3.67 | 97.85% | `select.total` 465ms；`prefill.bnd` 474ms |

对照同上下文 **dense**（无 KVMem）：

```text
冷：121.8s / 1046 t/s / decode 39.3
T1：188ms / 60.9 t/s；T2：6.30s / 87.4；T3：240ms / 61.1；T4：3.67s / 52.4
```

读法：

- KVMem 快轮 decode **+5~8%**（64.7/65.3 vs 60.9/61.1），TTFT 也略低（178/215 vs 188/240）。
- 但冷轮 **TTFT +9.5%**（133.3 vs 121.8s），且首轮 decode 被
  `spec.bnd.snap`/fold 拖到 9.3 t/s；慢轮 T2 的 decode 也被
  boundary snapshot + swap 拖到 15.2 t/s。
- 128k 时物理池足以装下上下文，KVMem 的 **选择/下沉税**
  没有换来容量收益；**128k 建议 dense，KVMem 只在 ≥200k 或池不足时开**。
- 128k 的 `select.total` 冷轮 8.25s（约 6% prefill），比 262k 的 35s 小；
  真正的大头是 `srv.swap.out.put` 8.84s + `spec.bnd.snap` 2.95s。

**已有证据（262k）**

| 档 | select.total | 宿主换页 | 说明 |
|---|---:|---:|---|
| AWQ + KVMem 262k | 34.6s | 3.7s | 4.19× 超卖，7181 块下沉 |
| IQ3 + KVMem 262k | 35.9s | 3.7s | 1.09×，接近稠密仍付选择税 |

`select.score` 占选择层 30–32s，`select.view` 1.4–3.8s；
262k prefill 184–357s，选择层约 10–20%。

**待测（128k）**

- KVMem on 时 128k 追问的 `select.*` 是否仍秒级；
- `recall_every=1` 能否放到 2/4 而不掉质量；
- `workspace_per_req=4096` 与 8192 的 TTFT/decode/质量三角；
- `index_gpu`、`score_mode`、`select_graph_alpha` 的真实收益。

**候选**

1. 选择层按 chunk 错峰（已有 262k 经验：Q 每 16 chunk、索引每 4 chunk）。
2. 低风险降频：`recall_every=1 → 2`，先量质量门再定。
3. 复用选择结果/视图，避免短追问每轮全量重算 score。
4. `workspace` 按任务形状分档（≤48k 4096；48–80k 8192；≥80k 12288/16384）。

---

### GK-05（P1）IQ3 262k + KVMem 几乎稠密，KVMem 收益小

**证据**

```text
IQ3 + KVMem 262k：物理池 240,000 tok / 逻辑 262,144 = 1.09×
AWQ + KVMem 262k：物理池  62,624 tok / 逻辑 262,144 = 4.19×
```

IQ3 12G 权重本来就能装下 ~240k KV；262k 时 KVMem 只多 9% 逻辑空间，
却仍付选择层/视图开销。IQ3 的 KVMem 价值应在 **128k/196k 留余量**，
或把 workspace 降到 2048/4096 换覆盖率。

**下一步**

- 画 IQ3 KVMem 的 `ctx × workspace × pool` 三角；
- 给出“何时开 KVMem”的判据，而不是默认全开。

---

### GK-06（P2）GGUF 冷 prefill：attention 与 MMQ2 各半

**128k 冷轮 GPU 总时**

| 模型 | GPU | 第一大项 | 第二大项 |
|---|---:|---|---|
| IQ3 | 102.3s | FI **47.6s / 46.6%** | MMQ2 约 43.3s / 42.3% |
| IQ4 | 87.2s | INT8 prefill **39.6s / 45.4%** | MMQ2 约 38.1s / 43.7% |

冷 prefill 不是单一算子问题；要动就动 **长上下文 attention**（同时惠及短后缀）
或 **MMQ2 大 m**。GGUF 的 IQ3/IQ4 混合块型意味着 MMQ2 家族很多小核，
融合/排序可能比单核优化更有效。

---

### GK-07（P2）target GEMV / propose / fold 是 decode 的固定税

**128k 快轮每轮**

```text
target GEMV 12.7–13.7ms
propose      4.3ms
fold         2.3–2.4ms
GDN          1.7–1.9ms
host round  61.1–61.7ms
```

target GEMV 接近权重带宽，优化空间约 5–10%；propose+fold 合计 6.5ms，
融合/减少一次 fold 可省 1–2ms/轮（decode +2~3%）。不是主矛盾，但可作为 P2 尾刀。

---

### GK-08（P2）KVMem 配置敏感：workspace/reserve/slots 会直接决定 OOM

**262k IQ3 + KVMem 实测**

- 第一版 `workspace=8192 / reserve=512 / gdn=2 slots`：
  262k 长请求 prefill 末段 OOM（`owl_concat_rows_f16` 120MiB，free 32MiB）。
- 改为 `workspace=4096 / reserve=1024 / gdn=1 slot` + `capture_slab_mb=80` 后通过。
- 这说明 KVMem 的“配置面”本身是性能/稳定性变量，不是静态档。

**下一步**：把 `workspace/reserve/chunk/slots` 做成显式矩阵，
记录 pool/cap/TTFT/OOM 边界，禁止再用 `--set` 现场摸。

---

## 3. 专项目标与验收

### 目标

1. 128k GGUF + KVMem 追问：**5 轮 cached ≥99%，TTFT p50 ≤300ms**。
2. 128k decode：IQ3 ≥61 t/s、IQ4 ≥66 t/s（不因 KVMem 退化超过 10%）。
3. 200k/262k 容量：IQ3/IQ4 逻辑 262k 可 boot、可完成长请求，质量门不塌。
4. 选择层开销：128k 追问 `select.total` 降到 **<1s/轮**（若当前是秒级）。
5. 给出“何时开 KVMem”的判据（模型/ctx/workspace/宿主）。

### 非目标

- 不重做 MTP（DFlash2 是现役）。
- 不追 1.6× 双流（已封板 1.5×）。
- 不在本轮改量化格式/模型权重。
- 不为单点吞吐牺牲 1k/8k needle 质量门。

---

## 4. 测试矩阵

| 维度 | 取值 |
|---|---|
| 模型 | IQ3_S（FP8 KV）、IQ4_XS（INT8 KV） |
| KVMem | off / on |
| 上下文 | 64k / 128k / 200k / 262k（能力点） |
| workspace | 4096 / 8192 / 16384 |
| recall_every | 1 / 2 / 4 |
| host | 10 GiB（固定） |
| 并发 | 1（先单会话；并发另案） |
| 追问 | 1 冷 + 4 短追问，同 session，输出 20–40 tok |
| 仪器 | `/debug/agent`、`/debug/perf/epoch/json`、`gpu.kern/gpu.graph`、`select.*`、`srv.seg.swap` |

### 每档必记

```text
boot: [ctx-max] / [pool] 超卖档 / turn-ws / slab 总账
冷轮: TTFT, prefill t/s, GPU 总时, 图/ eager 占比
追问: 每轮 cached%, TTFT, decode t/s, AL, spec rounds
KVMem: select.total/score/view/reconcile, host swap, stage-in
错误: OOM / PoolExhausted / 弃置 turn / 快照保护冲突
```

---

## 5. 施工顺序（建议）

### Phase 0：P0 修复 + 回归门（✅ 2026-11-30 已结）

- 修 `turn_end` 的 Tail 补拍边界；
- 加 128k 五轮回归：cached≥99%、TTFT p50≤300ms；
- 复测 IQ3/IQ4（KVMem off）确认隔轮消失。
- 代码在 `feat/gguf-kvmem-optimize` worktree，未并入 main；结果见 §7。

### Phase 1：GGUF+KVMem 128k 基线

- IQ3+KVMem、IQ4+KVMem（新建 IQ4 KVMem 档）各跑 5 轮；
- 记录 `select.*` 与 host swap；
- 确认 KVMem 是否把 128k 的 TTFT 从 0.2s 推高，以及慢轮是否更糟。

### Phase 2：KVMem 选择层

- `recall_every` 1/2/4；
- workspace 4096/8192/12288；
- 选择层错峰/复用；
- 质量门：72k 可见性 gate + 1k/8k needle。

### Phase 3：短后缀 attention / GGUF 核

- IQ4 `owl_int8_prefill_paged_split` T=64/96；
- IQ3 FI 短 T tile；
- 短后缀 j64→j128 / QKV 融合；
- 目标 TTFT −15~25%。

### Phase 4：decode 尾刀

- IQ4 INT8 decode attention FI 化；
- target GEMV / propose-fold 融合；
- 只收有回归门的收益。

---

## 6. 当前第一动作

1. **Phase 0 已完成**：128k 五轮回归通过，隔轮重算消失。
2. **Phase 1 已起跑**：IQ3+KVMem 128k 基线已跑（见 §2 GK-04）；
   下一步补 IQ4+KVMem，并确认 P0 修复后 KVMem 的慢轮是否也消失。
3. 再决定 Phase 2 的 `recall_every/workspace` 取值。

> 结论：**隔轮重算已修，128k 的 TTFT 回到了 150–200ms。**
> 现在可以开始干净的 KVMem 选择层/换页基线，而不是在 6s 慢轮上做归因。

---

## 7. P0 修复结案（2026-11-30）

**代码位置**：`feat/gguf-kvmem-optimize` worktree（未并入 main）

```text
crates/engine/src/exec/phases.rs
  + first_generation_boundary(fed, prompt_len, page)
  + 单行 decode / 合批 decode 的页边界快照：
    prompt 后第一张页边界 → Durable + Tail
    其余生成段边界仍 Transient + History

crates/engine/src/exec/spec.rs
  + spec 轮内页边界同样按“第一张”升级
```

**为什么有效**

快轮新增 81–90 token，`fed` 不是页边界；旧逻辑只拍 `at == fed` 的
Tail，下一轮只能回退到 4.6k 前的 Durable 锚点。
现在在 **prompt 后的第一个生成页边界**（如 127488）拍一张
Durable/Tail：它的 GDN 态与边界严格一致，下一轮可直接复用，
只重算最后几十个 token。

**128k 回归（全部应答正确）**

| 档 | 修前 T1–T4 TTFT | 修后 T1–T4 TTFT | 修后 cached |
|---|---|---|---|
| IQ3 dense | 188 / 6301 / 240 / 3674 ms | **149 / 158 / 160 / 162 ms** | 99.95–99.96% |
| IQ4 dense | 201 / 5677 / 242 / 3328 ms | **175 / 195 / 180 / 180 ms** | 99.93–99.97% |
| IQ3 + KVMem | 178 / 6865 / 215 / 4061 ms | **150 / 157 / 159 / 161 ms** | 99.95–99.96% |

冷轮也顺带改善：

```text
IQ3 dense：121.8s → 118.8s，1073 t/s
IQ4 dense：113.7s → 112.4s，1134 t/s
IQ3+KVMem：133.3s → 128.0s，996 t/s；首轮 decode 9.3 → 48.7 t/s
```

> 这说明旧 KVMem 首轮 9.3 t/s 的“boundary snapshot 卡顿”主要也是
> 同一张 Tail 快照的连锁效应，不是 INT8/FP8 kernel 本身。

**测试**

```text
cargo test -p owl-engine --lib first_generation_boundary  → 1 passed
```

**下一步**

- 补 IQ4 + KVMem 128k，确认 P0 后 KVMem 快轮/冷轮是否仍值得开；
- 再进 Phase 2：`recall_every` / `workspace` / host swap 的选择层优化；
- 所有后续代码继续只在 `gguf-kvmem` worktree 改。

---

## 8. 三阶段监控与短上下文基线（2026-11-30 晚）

> 用户定调：KVMem 档的性能面不是两阶段，而是三阶段：
> **prefill → selection → decode**；decode 要专门结合 DFlash。

### 8.1 选择阶段已有计时，且本轮补了细粒度拆分

现有 tag（`/debug/metrics/select` / `/debug/perf/epoch/json`）：

| tag | 含义 |
|---|---|
| `select.total` | 一次召回点选择阶段总墙钟 |
| `select.index` | 索引采集（设备 K 回读 + host 逆 RoPE + 累加） |
| `select.qface` | query 面取回（块边界 Q dtoh） |
| `select.qderope` | query 逆 RoPE |
| `select.qmass` / `select.mass` | 质量诊断采样（生产通常 0） |
| `select.score` | 打分（生产快路） |
| `select.paper` | 论文口径对照（诊断） |
| `select.pick` | 预算 + sink/recent 选择 |
| `select.view` | 视图装配总墙钟 |
| `select.reconcile` | 下沉/回灌调和 |
| `select.rec.*` | 下沉/回灌的 plan/swap/commit 细分 |

本轮新增：

```text
select.view.assemble   视图页表构造 + 预算裁剪（host）
select.view.write      write_select_view_all（设备写；含同流等待）
```

代码：

```text
crates/engine/src/sched/select.rs      note_view_assemble / note_view_write
crates/engine/src/exec/coverage.rs     view 装配段拆两拍
```

### 8.2 短上下文：KVMem 冷轮 +3.6~3.9%，追问无稳定收益

同 prompt / 同 DFlash d7 / 32k 档，IQ3：

| ctx | dense 冷 TTFT | KVMem 冷 TTFT | KVMem `select.total` | `select.score` | 选择占冷 prefill |
|---:|---:|---:|---:|---:|---:|
| 8k | 5.13s / 1577 t/s | 5.31s / 1523 t/s | 141ms | 124ms | 2.7% |
| 16k | 10.52s / 1529 t/s | 10.90s / 1476 t/s | 381ms | 344ms | 3.5% |
| 32k | 21.89s / 1466 t/s | 22.73s / 1412 t/s | 800ms | 730ms | 3.5% |

追问四轮（TTFT / decode）：

| ctx | dense | KVMem |
|---:|---|---|
| 8k | 113ms / 86.9 t/s | 108ms / 93.0 t/s |
| 16k | 137ms / 90.2 t/s | 141ms / 91.9 t/s |
| 32k | 114ms / 109.4 t/s | 112ms / 113.9 t/s |

⇒ **≤32k 时 KVMem 的追问收益在噪声内，冷 prefill 反而慢 3.6–3.9%。**
**短上下文默认 dense**；KVMem 只在 ≥200k / 池不足时开。  
这也意味着：短上下文追问的优化重点不是选择阶段，而是 **DFlash decode**。

### 8.3 `recall_every` 实验：score 降了，view 写等待涨了

32k KVMem：

| recall_every | 冷 TTFT | `select.total` | `select.score` | `select.view.write` | 答案 |
|---:|---:|---:|---:|---:|---|
| 1 | 22.73s | 0.80s | 0.73s | 1.4ms | 5/5 |
| 2 | 22.29s | 4.56s | 0.41s | **4.12s** | 5/5 |
| 4 | 22.16s | 6.35s | 0.21s | **6.11s** | 5/5 |

128k KVMem：

| recall_every | 冷 TTFT | `select.total` | `select.score` | `select.view.write` | 答案 |
|---:|---:|---:|---:|---:|---|
| 1 | 128.0s | 9.19s | 8.64s | 9.5ms | 正确 |
| 2 | **122.5s** | 25.71s | **4.14s** | **21.29s** | 正确 |

**关键读法**：

- `select.view.write` 是 `write_select_view_all` 在 **Compute 流**上的 H2D，前面排着
  GPU prefill ⇒ 它测到的是“等 GPU”，不是 host 拷贝。`select.total` 因此**不是关键路径**。
- `select.score` 从 8.64s → 4.14s，冷 TTFT 反而从 128.0 → 122.5s；
  真正的收益来自 **host 打分减半**，而 view 写等待与 GPU prefill 重叠。
- `recall_every=2/4` 在 32k/128k 的回答本轮全对，但只是单 prompt；
  长上下文质量门（72k 可见性 + 1k/8k needle）未跑，不能直接转默认。

### 8.4 三阶段当前刀口

| 阶段 | 现状 | 下一刀 |
|---|---|---|
| **prefill** | 8/16/32k 选择占 2.7–3.5%；128k 6.4%；262k 10–19% | 长上下文先降 `select.score`（re2），再谈 attention/MMQ2 |
| **selection** | 计时完整；`select.score` 是 host 主项；`view.write` 是等 GPU | ① re2 质量门；② 视图写异步化/事件化，别让 host 等 Compute 流 |
| **decode（DFlash）** | 32k：verify 42ms/轮、propose 5ms、fold 2.3ms、decode 111–118 t/s；128k：verify 48.8ms、propose 4.3ms、decode 65.7 t/s | ① 短上下文先打 verify/propose；② 长上下文再打 IQ4 INT8 attention / target GEMV |

### 8.5 下一步顺序

1. **短上下文追问**：保持 dense，优化 DFlash decode（verify 42ms/轮、propose 5ms）。
2. **长上下文 prefill**：`recall_every=2` + 质量门；选择阶段 score/视图写优化。
3. **长上下文 decode**：DFlash + KVMem 视图；IQ4 INT8 attention / target GEMV。
4. **中长上下文追问**：把 P0 回归门扩到 64k/128k/200k，确认缓存与选择税。

> 当前结论：**短上下文不要用 KVMem；长上下文 KVMem 的选择税主要来自
> `select.score` 的 host 打分，`view.write` 的“秒级”是等 GPU 的假象。**
> 下一步先把短上下文 DFlash decode 的 verify/propose 拆开打。

### 8.6 32k DFlash 算子账：短上下文 decode 的 75% 是 target GEMV

32k KVMem，CUPTI `gpu.graph`，快轮 T1（6 轮 / 34 tok）：

| 段 | 总时 | 每轮 |
|---|---:|---:|
| verify（gid 5） | 242.4ms | **40.4ms** |
| propose（gid 11） | 23.7ms | 4.0ms |
| fold（gid 8） | 16.8ms | 2.8ms |
| host `spec.round` | 297ms | 49.5ms |

verify 内部（每轮）：

| 核 | ms/轮 | 占 verify |
|---|---:|---:|
| `owl_mmq2_iq3s_j16` | **12.05** | 29.8% |
| `owl_mmq2_iq3xxs_j16` | 5.83 | 14.4% |
| `owl_mmq2_iq4xs_j16` | 4.85 | 12.0% |
| `owl_mmq2_iq2s_j16` | 2.32 | 5.7% |
| GDN recurrence | 1.91 | 4.7% |
| **FI verify attention** | **1.89** | **4.7%** |
| `owl_mmq2_q5k_j16` | 1.56 | 3.9% |
| `owl_gguf_gemm_tile_iq1s` | 1.27 | 3.1% |
| `owl_mmq2_q2k_j16` | 1.18 | 2.9% |
| `owl_mmq2_iq2xs_j16` | 1.18 | 2.9% |

⇒ **32k 时 target GEMV/MMQ2 家族约 30ms/轮 = verify 的 75%；attention 只有 1.9ms。**
短上下文 DFlash decode 是**权重带宽/小 m MMQ2** 问题，不是 attention 问题。
到 128k 时 FI attention 才涨到 7.2ms/轮，target GEMV 仍约 30ms，decode 从 111 降到 66。

已有一个现成杠杆：**J=8 档**（2026-11-30 已复位，见 §9）。

```text
J=16（旧档，m=8 时 8/16 有用行）
J=8  （P3 tile_y 越界守卫 + m_pad 后重新启用；I=64/128 线程）
```

⇒ 短上下文 DFlash 的第一刀是 **m=8 专用小 m MMQ2**，不是先动 attention。
propose 只有 4ms/轮，fold 2.8ms/轮，优先级在 J=8 之后。

### 8.7 当前结论

1. **选择阶段计时是齐的**；`select.score` 是 host 主项，`select.view.write`
   的“秒级”是等 Compute 流，不是拷贝。
2. **≤32k 不需要 KVMem**：冷 prefill 慢 3.6–3.9%，追问同级；短上下文优化
   应直接走 dense + DFlash decode。
3. **短上下文 DFlash decode 的主项是 target GEMV（75%）**；J=8 是明确杠杆。
4. **128k KVMem**：`recall_every=2` 冷 TTFT 128.0→122.5s（−4.3%），
   `select.score` 8.64→4.14s；但质量门未跑，暂不转默认。
5. 长上下文 decode 再叠加 attention（IQ4 INT8 PTH 13.3ms/轮）与选择税；
   顺序仍是：J=8/短 m MMQ2 → 选择 score 质量门 → IQ4 attention。


---

## 9. J=8 小 m MMQ2 复位（2026-11-30 晚）

### 9.1 根因与修法

历史撤档原因 = `tile_y` 越界：

```text
mmq.cuh 的 tile_y 循环按 J*MMQ_TILE_Y_K 取整到 nthreads
J=8 → 288 int，nthreads=256 ⇒ 末轮读 512 int（越 224 int = 896 B）
上游 y 在大 arena 里有富余；本仓 y 是精确尺寸独立缓冲 ⇒ 长 ctx/虚拟化档踩未映射页
```

现在已经有两道守卫：

1. `mmq.cuh` P3：`tile_y[l] = (l < J*MMQ_TILE_Y_K) ? by0[l] : 0;`
2. wrapper `m_pad = ceil(m/J)*J` + 量化手补齐行写 0

因此 J=8 可以安全复位。本轮补的：

```text
crates/kernels/src/family/gguf.rs
  mmq2_j: m ≤ 8 → 8；9..16 → 16；…
  mmq2_entry_for: 11 型都挂 J=8
  mmq2_i: j ≤ 16 → I=64（J=8/J=16 同小 tile 覆盖）
  mmq2_smem_for: j ≤ 16 → I=64
  + 单测 mmq2_tiny_j8_geometry_and_entry

crates/kernels/cu/gguf/gguf_mmq2.cu
  + owl_mmq2_{q8_0,q4k,q5k,q6k,iq4xs,iq3s,iq3xxs,q3k,iq2s,iq2xs,iq2xxs}_j8

crates/kernels/cu/gguf/vendor2/mmq-config-ampere.cuh
  J=8 行从 I=128/256 线程改为 I=64/128 线程、occupancy 2
  （与 J=16 的小 tile 覆盖同律；I=128 时 CTA 太少，实测更慢）

crates/kernels/src/ops/gguf.rs + driver.rs
  J8 KernelSpec + static KernelMeta + driver match
```

### 9.2 实测

32k KVMem，DFlash d7，同 prompt：

| 档 | T1 decode | T2 decode | 说明 |
|---|---:|---:|---|
| J=16（旧） | 111.1 t/s | 118.1 t/s | 基线 |
| J=8 / I=128 | 103.4 | 110.3 | **更慢**（CTA 太少） |
| **J=8 / I=64** | **116.2** | **122.1** | **+4.5% / +3.4%** |

128k KVMem：

| 档 | T1 decode | T2 decode |
|---|---:|---:|
| J=16 | 57.1 t/s | 103.3 t/s |
| **J=8 / I=64** | **59.6** | **107.9** |

CUPTI 32k verify（6 轮）：

```text
verify 总时 242.4ms → 230.0ms（−5.1%）
iq3s 72.3 → 68.7ms
iq3xxs 35.0 → 34.1ms
iq4xs 29.1 → 26.2ms
q5k 9.35 → 8.46ms
```

短上下文 DFlash 的 target GEMV 占比高，J8 的收益是实打实的，但只有
**4–5%**，不是历史记录的 7%（历史 I/配置不同，旧数不可直接套）。

### 9.3 正确性与验证

- 32k / 128k 追问答案全部正确，无 crash / 无 NaN。
- `cargo test -p owl-kernels --lib mmq2_tiny_j8_geometry_and_entry` 通过。
- compute-sanitizer 加 `--kernel-name regex=owl_mmq2_.*_j8` 过滤后，
  **未报 J8 核越界**；sanitizer 本身被无关的 `owl_mean_k_block_fp8`
  和 cudaMallocAsync/H2D “use-before-alloc” 假阳性打断（该路径另案）。
  ⇒ J8 的最终门仍是 live 32k/128k + 后续长 ctx 回归，不能把
  sanitizer 的“没报”当成完整干净证明。

### 9.4 J8 质量与 128k 长上下文

needle（KVMem 32k 档，J8，`max_tokens=512`）：

```text
1k  : 首次空答(transient) / 重跑 RETRIEVED
2k  : RETRIEVED
4k  : RETRIEVED
8k  : RETRIEVED
32k : RETRIEVED
```

128k KVMem，J8，`recall_every=2`，5 轮追问：

| 轮 | TTFT | decode | AL | cached | 答案 |
|---|---:|---:|---:|---:|---|
| T0 冷 | 124.0s | 50.8 t/s | 3.00 | 0% | ✅ |
| T1 | 149ms | 59.3 | 3.36 | 99.96% | ✅ |
| T2 | 157ms | 106.9 | 6.00 | 99.96% | ✅ |
| T3 | 159ms | 74.9 | 4.11 | 99.95% | ✅ |
| T4 | 162ms | 69.5 | 4.13 | 99.95% | ✅ |

⇒ J8 下 128k 5 轮全对、无慢轮；`recall_every=2` 在这个 prompt 上
没有质量退化，冷 TTFT 124.0s。仍需 72k 可见性门 + 多 nonce 才能转默认。

### 9.5 IQ4 长上下文：FP8 KV 的 DFlash AL 红利

同一 IQ4 / J8 / 113.5k prompt / 固定 128 输出 / greedy：

| KV | TTFT | prefill | decode | AL | rounds | 每轮 |
|---|---:|---:|---:|---:|---:|---:|
| INT8 | 97.35s | 1166.1 t/s | **61.21 t/s** | 3.205 | 39 | 53.2ms |
| **FP8** | 99.02s | 1146.5 t/s | **84.61 t/s** | **4.133** | **30** | **49.9ms** |

读法：

- FP8 的 prefill 只慢 1.7%、TTFT 只慢 1.7%；
- decode +38%，其中 **AL 从 3.205 → 4.133（+29%）** 是主项，每轮时间也 −6.2%；
- 128k 追问 3 轮 FP8 也更快（AL 5.38/6.33 vs INT8 4.17/6.00），答案正确；
- FP8 的 KV 字节/token 是 32768，INT8 是 33920（+scale），所以 FP8 没有空间劣势。

⚠️ 这不是“std 短上下文的 +7% AL 噪声”：这是 113.5k 固定 128 输出的受控 A/B，
但仍是单 prompt / 单 nonce。

**但 prefill 不是 FP8 的胜利：**

| KV | 113.5k prefill | 127.4k 冷 prefill |
|---|---:|---:|
| **INT8** | **1166.1 t/s** | **1140.7 t/s** |
| FP8 | 1146.5 t/s | 1098.4 t/s |

⇒ FP8 的 prefill 反而慢 **1.7–3.8%**。  
**主线仍保持 INT8**：INT8 是 prefill 胜者；FP8 只作为“长上下文 decode/AL 副臂”，
不转默认。若以后要开，只按 decode 形状选，不能拿它替换 prefill 档。

### 9.6 下一步（主线 INT8）

1. **INT8 长上下文 decode 第一刀：pth8（8 行 pack）**。  
   现役 pth4 对 verify B=8 分两个 CTA，同一页链的 K/V 读两遍；
   pth8 若把 8 行放一个 CTA，K/V 只读一遍，目标把 128k 的
   `owl_int8_decode_pth4_pc_split` 13.3ms/轮压到 8–10ms。
2. 次级：pth4 `nparts` 扫描（21/11/42）——当前 4 kv_head × 21 × 2 group
   = 168 blocks/84 SM；先量再定。
3. J8 后短上下文：propose 的 `owl_naive_attn_nc_tiled_bf16` + q5k 或 fold 融合。
4. FP8 只做副臂：prefill 已定谳慢 1.7–3.8%，不换默认；
   若要看 decode/AL，再补 1k/8k/128k needle + 多 nonce。
5. `recall_every=2` 先做多 nonce/可见性门，再决定是否进长上下文 profile。

### 9.7 INT8 prefill split-KV 2048 A/B

原先 `alloc_prefill_split` 是 `8 parts × 1024 tok`，只覆盖 `t ≤ 1024`；
2048 chunk 全走 plain `owl_int8_prefill_paged`。改成同 scratch 字节数的
`4 parts × 2048`，让 2048 chunk 也走 split-KV：

| 档 | 128k 冷 TTFT | prefill |
|---|---:|---:|
| plain 2048（原） | 112.6s | 1131.8–1140.7 t/s |
| **split 2048 / 4 parts** | **109.5s** | **1163.8 t/s** |
| split 2048 / 8 parts | 109.7s | 1162.1 t/s |
| split 4096 / 2 parts（chunk 4096） | 113.8s | 1120.1 t/s |

⇒ **split 2048/4 约 +2% prefill**；8 parts 无额外收益，4096 更差。
保留 `4 × 2048`（scratch 字节数与旧 `8 × 1024` 相同，无额外显存）。

### 9.8 PTH4 `nparts` A/B

| nparts | 128k T1 decode | T2 decode |
|---:|---:|---:|
| **21（现役）** | **74.0 t/s** | **105.3 t/s** |
| 11 | 64.9 | 92.1 |

⇒ 21 明确更好，回退。pth4 的下一步不是 nparts，而是 **pth8 8 行 pack**。

### 9.9 INT8 vs FP8 的 prefill 定谳

CUPTI 113k 冷 prefill：

```text
INT8 GPU 86.4s：int8_prefill_paged 39.5s + MMQ2 约 41s
FP8  GPU 91.4s：FI prefill          47.6s + MMQ2 约 39s
```

- INT8 attention 比 FP8 FI **快 17%**；
- 但 MMQ2 占四成，且与 KV dtype 无关；INT8 的 MMQ2 这轮还慢 ~2s；
- 所以整卡 prefill 只领先 **3–5%**，不是“高一截”。

要扩大领先，必须动 `owl_int8_prefill_paged`（39.5s）本身：
tile/8-warp/Br128 或 split 形状，而不是再调 chunk/parts。
**decode 要匹配 FP8，必须先做 pth8**；但 AL 3.21 vs 4.13 是 KV 质量差，
pth8 只能补每轮时间，补不了 AL，需另开 INT8 KV 质量案。
