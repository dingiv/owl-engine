# INT8 长上下文三阶段优化设计（2026-11-30）

> 目标：在单张 3090 Ti 24G 上，把 **INT8 KV** 做成真正优于 FP8 的长上下文档：
>
> 1. **prefill 明显高于 FP8**（不是现在的 3–5%，目标 ≥10%）；
> 2. **decode 比肩 FP8**（113k 从 61 t/s 提到 ≥80 t/s）；
> 3. **AL 不塌**（113k 从 3.21 提到 ≥4.0，接近 FP8 的 4.13）；
> 4. 保留 DFlash2 d7、KVMem、视觉塔；128k Agent 追问 5 轮 cached≥99.9%。
>
> 本文只做设计与定位，不改代码。代码工作区：
> `packages/owl-worktrees/gguf-kvmem`（`feat/gguf-kvmem-optimize`）。

---

## 1. 现状证据（113–128k，单 3090 Ti）

### 1.1 INT8 vs FP8

同 IQ4 / J8 / 113.5k prompt / 固定 128 输出 / greedy：

| KV | prefill | TTFT | decode | AL | rounds |
|---|---:|---:|---:|---:|---:|
| INT8 | **1166.1 t/s** | 97.35s | **61.21 t/s** | 3.205 | 39 |
| FP8 | 1146.5 t/s | 99.02s | **84.61 t/s** | 4.133 | 30 |

CUPTI 113k 冷 prefill：

| 项 | INT8 | FP8 |
|---|---:|---:|
| attention | **39.5s** (`owl_int8_prefill_paged`) | 47.6s (FI) |
| MMQ2 家族 | 约 41s | 约 39s |
| GPU 总时 | **86.4s** | 91.4s |

定谳：

- INT8 attention 比 FP8 FI **快 17%**；
- 但 MMQ2 占约 40%，且与 KV dtype 无关；
- 所以整卡 prefill 只领先 **3–5%**；
- decode 的 **每轮**只慢 6%（53.2 vs 49.9ms），真正差距是 **AL 3.21 vs 4.13（−22%）**。

### 1.2 三阶段口径

| 阶段 | 指标 | 当前 |
|---|---|---|
| prefill | TTFT / prefill t/s / GPU 核时 | INT8 仅 +3–5% vs FP8 |
| selection | `select.total/score/view` | 128k 冷轮 8–9s；跟随 prefill，不是主矛盾 |
| decode | `spec.round/verify/propose`、AL | INT8 pth4 13.3ms/轮；AL 3.21 |
| 质量 | needle / 多 nonce / 追问答案 | INT8 长上下文 AL 明显低 |

---

## 2. 工作流 A：MMQ2 家族 prefill 性能定位

### 2.1 已知账（113k 冷 prefill，CUPTI）

| 核 | INT8 总时 | FP8 总时 |
|---|---:|---:|
| `owl_mmq2_iq3s_j128` | 9.79s | 9.25s |
| `owl_mmq2_iq4xs_j128` | 9.37s | 8.87s |
| `owl_mmq2_q4k_j128` | 6.10s | 5.76s |
| `owl_mmq2_q5k_j128` | 5.02s | 4.70s |
| `owl_mmq2_iq3xxs_j128` | 3.59s | 3.42s |
| `owl_mmq2_iq2s_j128` | 1.88s | 1.79s |
| `owl_mmq2_q3k_j128` | 1.76s | 1.68s |

MMQ2 家族合计约 **40–41s / 86–91s**。  
INT8 的 MMQ2 比 FP8 慢约 **2s（5%）**，但两者权重/形状相同，理论上不该有 dtype 差。

### 2.2 待验证假设（按优先级）

| 假设 | 判据 | 实验 |
|---|---|---|
| **H1 测量污染**：FP8/INT8 两次 run 的时钟/温度/顺序不同 | 交替 A/B ×3，GPU clock 记录 | 同进程/同 boot 交替跑两档；CUPTI 同 tag 对比 |
| **H2 激活量化/布局差**：INT8 的 `owl_mmq2_quant_*` 或 q8_1 布局多一次 pass | 量化核时间/次数 | CUPTI 看 quant + silu + concat 的差值 |
| **H3 tile/J 选择差**：m=2048 时 J=128，但不同 KV dtype 的 chunk/边界不同 | 核 count/grid | 固定 `prefill_chunk=2048`、同 prompt、同 split 配置 |
| **H4 权重带宽未打满**：MMQ2 每核实际 GB/s 远低于 936GB/s | 每核 bytes / time | 实际权重字节账 × kernel 次数；算 GB/s 与 TFLOPS |
| **H5 小核碎片**：IQ3_S 混型多，J128 的 tile 高度不齐 | 每核 p50/p99 | 按型统计单发 µs、tile 数、尾块占比 |

### 2.3 设计目标

- MMQ2 家族 41s → **35s（−15%）**；
- 不改变权重/量化，只改 tile/融合/调度；
- 与 KV dtype 解耦：优化后 INT8 和 FP8 都受益，INT8 的 prefill 领先扩大到 **≥10%**。

### 2.4 候选刀口

1. **J128 tile 形状**：m=2048、n 逐张量；检查 I/CTA/occupancy 是否仍有空转。
2. **激活量化融合**：`quant` + `silu` + `concat` 是否可少一趟 HBM。
3. **persistent/stream-k**：当前每 tile 一 CTA；长 prefill 下发射/调度占比。
4. **按型 fuse**：IQ3_S 档的 IQ2/IQ3 小核能否合并权重读。
5. **禁止**在没有 GB/s/TFLOPS 证据前改 MMA 指令序列。

---

## 3. 工作流 B：PTH8（8 行 verify pack）

### 3.1 现状

`owl_int8_decode_pth4_pc_split`：

```text
B = depth+1 = 8 行
grid = (Hkv=4, ceil(B/4)=2, nparts=21) = 168 blocks
一个 CTA 只服务 4 行；两组 CTA 读同一页链的 K/V
→ K/V HBM 流量 ×2
→ 128k 实测 13.3ms/轮
```

`nparts` A/B：

| nparts | 128k T1 | T2 |
|---:|---:|---:|
| **21（现役）** | **74.0 t/s** | **105.3 t/s** |
| 11 | 64.9 | 92.1 |

⇒ nparts 不是杠杆；21 保持。

### 3.2 PTH8 设计

```text
一个 CTA 服务 8 行（b0..b7）
grid = (Hkv=4, 1, nparts=21) = 84 blocks（正好一波 84 SM）
K/V 页链只读一遍
QK 两趟 m16：rows 0..3 / rows 4..7
PV 八份 acc；V fragment 每 tile 构造一次
逐行 len/mask 独立（kv_lens 可不同）
```

### 3.3 SMEM / 线程预算（需实测钉死）

pth4 当前 `SMEM_BYTES=92,544`。pth8 增量估算：

| 项 | pth4 | pth8（估） |
|---|---:|---:|
| Q tile | 32×D int8 | 64×D int8（+8KB） |
| P tile | 32×72×2 | 64×72×2（+4.6KB） |
| score | 32×TILE×4 | 64×TILE×4（+8KB，TILE=64） |
| m/l | 32×4×2 | 64×4×2（+0.25KB） |
| K/V/scale | 同 | 同 |
| **合计** | **92.5KB** | **约 113–120KB** |

3090 Ti 实测 **100KB shared/SM、99KB/block opt-in**（不是 164KB）；
PTH8 现方案 114,944B 超过 99KB，`cudaFuncSetAttribute` 直接拒。

**2026-11-30 资源复核实测（先读，结论已改）**：pth4 真实是
**137 regs / 384 threads / 92,544B smem**，不是 256 threads。
PTH8 编译探针（R=8/384 threads）实测 **166 regs / STACK 8B**，寄存器门过；
但 SMEM 需 **114,944B**，超过 3090 Ti 的 **99KB/block opt-in**，
`cudaFuncSetAttribute` 直接 `CUDA_ERROR_INVALID_VALUE`。
⇒ **PTH8 现方案 NO-GO**；要继续只能 TILE=32（≈70KB）或单 K/V 缓冲（≈80KB）
重做 SMEM 形状。详见 `pth8-feasibility-2026-11-30.md`。

### 3.4 正确性契约

- 相邻 8 行必须共享同一页链（DFlash verify 同前缀）；`kv_lens` 逐行不同。
- `bt8` 行 stride、page 索引、`base_pos` 与 pth4 同口径。
- 输出 partial `[8,Hq,nparts,D]` + stat `[8,Hq,nparts,2]`，reduce 不变。
- B<8 回退 pth4；非 hd256/page32 回退。
- 门：pth8 vs pth4 `max|d|` / cos；1k/8k/128k needle；128k 5 轮追问；
  compute-sanitizer（过滤 J8/pth8）。

### 3.5 目标

```text
13.3ms/轮 → 8–10ms/轮
decode 61 → 70–76 t/s（仅 kernel 收益）
```

注意：pth8 补不了 AL；AL 3.21 是质量案（工作流 C）。

---

## 4. 工作流 C：INT8 KV 质量（AL）

### 4.1 现象

113k 固定 128 输出：

```text
INT8 AL 3.205 / 39 rounds / decode 61.2
FP8  AL 4.133 / 30 rounds / decode 84.6
```

每轮时间只差 6%，**主要差距是 AL**。  
128k 追问同样：INT8 AL 4.17/6.00，FP8 5.38/6.33。

### 4.2 当前 INT8 布局

```text
K: int8 [nb, page, hkv, D]，K scale fp32 per-token/head
V: int8 per-page packed，V scale fp32 per-page/head/64-dim
P: uint8 per-row/per-tile scale（prefill）
```

### 4.3 假设

| 假设 | 实验 | 成本 |
|---|---|---|
| **V per-page/64 scale 太粗**（长 ctx 误差累积） | V f16 shadow / V per-token scale | 显存 +V；需第二套 scale |
| **K per-token scale 仍不够**（outlier channel） | K per-64-group scale | +scale 平面；布局改 |
| **P uint8 量化** | P f16（仅 verify） | 带宽 +；先小范围 |
| **KV 量化误差伤 draft 接受** | 同 target 下对比 pth4/pth8 AL | 不改质量，只验证 |
| **FP8 的 per-tensor scale 反而更稳** | K FP8 / V INT8 混合 | 两套布局；大 |

### 4.4 目标与门

- 113k AL ≥ **4.0**（接近 FP8 4.13）；
- decode ≥ **80 t/s**；
- needle 1k/8k/128k 全 RETRIEVED；多 nonce 不崩；
- 显存不超过当前 INT8 + 10%（V shadow 单独评估）。

### 4.5 建议顺序

1. 先做 **V f16 shadow**（改动最小，直接验证 V scale 假设）；
2. 再试 **K per-64-group scale**；
3. 最后才考虑 K/V 混合精度（FP8 K + INT8 V）。

---

## 5. 三阶段验收矩阵

| 阶段 | 指标 | 及格 | 目标 |
|---|---|---|---|
| prefill | 113k INT8 | ≥1200 t/s | **≥1260 t/s（比 FP8 +10%）** |
| prefill | 128k 冷 TTFT | ≤110s | ≤105s |
| selection | 128k `select.total` | ≤9s | ≤5s |
| decode | 113k decode | ≥70 t/s | **≥80 t/s** |
| decode | 128k 追问 decode | ≥65 t/s | ≥75 t/s |
| 质量 | 113k AL | ≥3.8 | **≥4.0** |
| 质量 | needle 1k/8k/128k | 全中 | 全中 + 多 nonce |
| Agent | 128k 5 轮追问 | cached≥99% | cached≥99.9%，TTFT p50≤300ms |
| 稳定 | 无 IMA/NaN/OOM | 必须 | 必须 |

---

## 6. 里程碑

### M1：MMQ2 定位（1–2 天）

- CUPTI 同 boot 交替 A/B；H1–H5 逐条排除；
- 给出每核 GB/s/TFLOPS 表；
- 若 H1 成立（只是时钟/顺序），立即修正测量口径，不写代码。

### M2：MMQ2 优化（3–5 天）

- tile/融合/persistent 中选 1–2 个有数据支撑的；
- 门：MMQ2 41s → ≤35s，数值不变，prefill ≥1260 t/s。

### M3：PTH8（3–5 天）

- 先做 SMEM/寄存器原型，单层 parity；
- 再上 128k 全链，门：13.3 → ≤10ms/轮，decode ≥70 t/s。

### M4：INT8 质量（3–5 天）

- V shadow / K G64 两臂；
- 门：AL ≥4.0，decode ≥80，needle 全绿。

### M5：合流

- KVMem 128k/262k、DFlash d7、视觉塔；
- 128k 5 轮追问缓存/质量门；
- 只在 `gguf-kvmem` worktree 改，main 不动。

---

## 7. 风险与回退

| 风险 | 回退 |
|---|---|
| MMQ2 改动破坏数值 | 保留 `j128` 原臂，按型开关；CUPTI + 输出对拍 |
| PTH8 SMEM 超 164KB / occupancy 掉 | 回退 pth4；或 2-stage P/score |
| V shadow 显存挤爆 24G | 只在 128k 长上下文档 opt-in，默认关 |
| K G64 scale 布局改动大 | 先做 K-only 实验档，不动默认 |
| AL 提升但输出质量变差 | 多 nonce/needle/PPL 门，不只看 AL |

---

## 8. 代码地图（后续实现位置）

```text
MMQ2:
  crates/kernels/cu/gguf/gguf_mmq2.cu
  crates/kernels/src/family/gguf.rs
  crates/kernels/src/driver.rs
  crates/kernels/src/ops/gguf.rs

PTH8:
  crates/kernels/cu/attn/int8_decode.cu        # pth4 现状
  crates/kernels/src/ops/attn.rs
  crates/kernels/src/driver.rs
  crates/models/src/layers/attention.rs        # pack 选择/回退

INT8 quality:
  crates/models/src/layers/attention.rs
  crates/engine/src/mem/state.rs               # K/V scale 平面
  crates/kernels/cu/attn/int8_prefill.cu
  crates/kernels/cu/attn/int8_decode.cu
  crates/store/src/...                         # scale 布局/快照

测量:
  tools/agent_followup_profile.py
  tools/fixture/needle_eval.py
  /debug/metrics, /debug/perf/epoch/json/gpu.kern
```

---

## 9. 第一动作

1. 先做 **M1 MMQ2 定位**：同 boot 交替 INT8/FP8，CUPTI 看 `owl_mmq2_*` 每核时间/次数，
   排除时钟/顺序/量化 pass 差异；不先改 kernel。
2. 同时准备 **PTH8 SMEM 草图**（pth4 92.5KB 基础上算 113–120KB），
   确认 164KB/occupancy 1 可行。
3. 质量案先开 **V f16 shadow** 的最小实验档，不动默认。
4. 任何一项进默认前，必须过 §5 的 prefill/decode/AL/needle/Agent 五道门。

---

## 10. M1 实测校正（2026-11-30 晚，先读）

M1 已完成，结论与本设计 §2.1 的旧账不同：

- `gpu.kern` 每 tag 只留 4096 样本；`owl_mmq2_iq4xs_j128` 实际 11,816 发，
  `drop=7,720`，旧表 9.4s 只是前 4096 发。按 `avg_ms × (count+drop)` 还原后，
  **MMQ2 家族 = INT8 53.5s / FP8 51.2s**，不是 41s。
- `IQ4_XS` 单型 **27.1s**，占 MMQ2 的 51%；约 **115 TFLOPS**、14.9GB/s，
  不是 HBM 带宽 bound；核资源 254 regs / 256 threads / 1 CTA。
- INT8/FP8 的 MMQ2 计数、J/I、量化布局完全相同；2.3s 差来自 **320W 功耗墙**：
  INT8 运行 SM p50 1620MHz，FP8 1725–1740MHz。**H1 成立，H2/H3/H4 否**。
- 当前 prefill：INT8 1186.4 t/s vs FP8 1138.1 t/s（+4.2%）；
  GPU Σ = MMQ2 53.5s + attention 31.1s + 其他 7.7s。

⇒ M2 的“41→35s”目标失效；按真实 53.5s，-15% = 45.5s。
若只做 IQ4_XS 27.1→22s，可省 5.1s，覆盖到 1260 t/s 的大部分缺口。
完整数据、时钟采样与复现见 `gguf-prefill-m1-2026-11-30.md`。

NCU 当前不可用（`ERR_NVGPUCTRPERM`，无 GPU 性能计数器权限）；
后续以 CUPTI 时间 + SASS/资源用量 + 对照实验定位。

**IQ4_XS 深挖第一探（同日）**：强制 J=64 跑 m=2048 触发 illegal address，已回退；
SASS 静态账显示 288 PRMT / 1024 FFMA / 254 regs，反量化按 16 个 m tile 重复，
仅 PRMT 就约占 62% 发射槽 ⇒ **27.1s 已接近 IQ4_XS 码本地板**。
微优化预计 <3%；要达 1260 需换 5-bit 预填格式、放开 320W 功耗墙，或做
J>128 + shared 累加器的研究型核。详见 `gguf-prefill-m1-2026-11-30.md` §8。

**J=256 原型已落地（同日，已改代码）**：完整 2048 chunk 走 J=256
（反量化 16→8 次/m-tile），最后不齐 chunk 仍 J128；启用 IQ4_XS/IQ3_S/
IQ3_XXS/Q3_K/IQ2_S/IQ2_XS，Q4_K/Q5_K 因 stack 392/400B 关闭。
113k 冷 prefill 4 次 **1253.7–1275.3 t/s（均值 1266.0）**，
TTFT 89.0–90.5s，MMQ2 48.8–49.4s（原 53.5s）；1k/8k/131k needle 全中，
4k spec-off 与 J128 逐字相同，J64 尾块无 crash。
**设计目标 1260 均值达成（3/4 次过线），但热态余量只有 ~0.5%。**
详见 `gguf-j256-2026-11-30.md`。
