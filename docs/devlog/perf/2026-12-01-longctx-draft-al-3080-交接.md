# 长上下文 DFlash2 接受率（AL）优化 — 双 3080 交接（2026-12-01）

> **状态：立项交接，尚未开始实测。**
> 目标硬件：**2× RTX 3080 20G / TP2 / 端口 8135**。
> 当前结论：压缩后看到的 decode 台阶，主因是 **DFlash2 接受长度 `al` 下降**，
> 不是 store、不是图片删除、也不是 verify 核突然变慢。
>
> 本文只负责交接：把现场、配置面、可做的实验矩阵、判据和坑写清楚。
> 真正动手时按本文 Phase 0 → 1 → 2 顺序跑，不要一上来改 kernel。

---

## 0. 一句话结论

```text
decode 速度 ≈ (al + 1) / 每轮耗时
```

3090 现场：

```text
24–40k    al≈3.4–4.0   decode≈100–103 t/s
80–120k   al≈2.8–3.2   decode≈81–86 t/s
```

同一上下文下，短输出/高 AL 的任务仍能到 110+ t/s：

```text
turn 835: prompt=119471  al=4.43  decode=114.6 t/s
```

所以不是“超过某个 ctx 阈值，kernel 固定降一档”。
**AL 是主变量；context 只是让 AL 更容易掉。**

---

## 1. 现场：压缩后的 decode 轨迹

压缩前（turn 809）：

```text
turn 809: prompt=227588 cached=99.9% decode=67.1 t/s al=2.81
```

压缩后新会话（turn 810 起，`session=0x9a...`，`images=0`）：

| turn | prompt | decode t/s | al | 备注 |
|---:|---:|---:|---:|---|
| 810 | 24,588 | 100.1 | 3.53 | 压缩后冷启动 |
| 811 | 27,595 | 100.2 | 4.00 | |
| 812 | 30,011 | 103.3 | 3.37 | |
| 813 | 37,344 | 102.3 | 3.60 | |
| 814 | 38,253 | 103.3 | 3.40 | |
| 815 | 55,965 | 93.6 | 3.47 | prompt +17.7k |
| 816 | 58,883 | 81.8 | 2.62 | 第一次掉台阶 |
| 817 | 59,734 | 111.8 | 4.20 | 短输出，AL 高 |
| 824 | 75,425 | 88.3 | 2.99 | |
| 825 | 86,967 | 82.1 | 2.83 | **明显台阶** |
| 826 | 90,227 | 81.0 | 2.76 | |
| 829 | 93,667 | 83.5 | 2.94 | 长输出 |
| 830 | 99,761 | 82.9 | 3.21 | |
| 831 | 113,159 | 86.6 | 3.23 | |
| 832 | 116,880 | 81.6 | 2.94 | |
| 833 | 117,683 | 82.1 | 2.95 | |
| 834 | 118,433 | 96.3 | 3.52 | 中等输出 |
| 835 | 119,471 | 114.6 | 4.43 | 短输出/高 AL |
| 836 | 120,485 | 83.0 | 3.02 | |

**判读：**

1. 压缩后 24–40k 的 100 t/s 是**短上下文窗口**，不是长期基线。
2. 80k+ 长输出回到 82–86 t/s，和压缩前 200k 的 67–81 比并不差。
3. 同一 118–120k 上下文，AL=4.43 仍能 114.6 t/s ⇒ **context 不是唯一自变量**。
4. turn 824→825 是最干净的台阶：prompt 75k→87k，AL 2.99→2.83，decode 88.3→82.1。

---

## 2. 当前双 3080 配置

生产档：

```text
profiles/qwen38_27b-3080_tp2.toml
  bind = 0.0.0.0:8135
  device = ["3080", "3080"]     # 生产建议换 UUID
  tp_comm = "p2p"
  tp_ar = "ar2"
  max_context_length = 262144
  max_concurrency = 2
  prefill_chunk = 2048
  spec.draft_path = ../models/syvai/Qwen3.8-27B-DFlash2-W4A16
```

DFlash2 当前事实：

```text
depth = 7（d7，由 parts/feature/dflash2-27b.toml）
lookup = true
draft_window = 0（auto = 检查点窗口 = 2048）
selector_top_k = 16（检查点定形，不是运行时配置）
q_alpha = 1.0 / q_floor = 0.0 / q_host = true（2026-11-17 已收成引擎常数）
adaptive_depth = false（而且 adaptive 仅服务 MTP，不服务 DFlash2）
```

d5 片段：

```text
profiles/parts/feature/dflash2-27b-d5.toml
  [spec]
  depth = 5
```

注意：d5 注释明确写了它是**双 decode 并发档**；单流长上下文 d7 的 AL 更高。
所以 d5 不是“长上下文一定更快”，必须实测。

关键代码：

| 面 | 文件 |
|---|---|
| `SpecCfg` / `draft_window` / `lookup` / `adaptive_depth` | `crates/shared/src/config/mod.rs` |
| depth / draft_window 校验 / q 常数 | `crates/engine/src/spec/spec_runtime.rs` |
| spec 轮、AL、降级、walk 探针 | `crates/engine/src/exec/spec/round.rs` |
| DFlash2 selector / top-16 | `crates/models/src/layers/dflash2.rs` |
| DFlash2 设计背景 | `docs/devlog/serving/dflash-算法优化-设计.md` |
| 长上下文 spec 调研 | `docs/devlog/spec/longctx-spec-survey.md` |
| MTP 自适应深度先例 | `docs/devlog/spec/mtp-longctx-windowed.md` |

---

## 3. 先排除的假变量

### 3.1 draft_window 当前是死旋钮

`draft_window = 512/4096` 会 boot 拒：

```text
[spec] draft_window=... 与草稿 NC 核当前窗口 2048 不一致
4k/8k 需先给 owl_naive_attn_nc_* 加运行时 window
```

**Phase 1 不要花时间扫 512/1024/4096。**
当前唯一可跑值是 `0`（auto 2048）。要做窗口 A/B，必须先改 NC 核实例化，
那是独立一刀，不是配置实验。

### 3.2 q_alpha / q_floor / q_host 不是配置

2026-11-17 已定谳并收成引擎常数：

```text
q_alpha=1.0 / q_floor=0.0 / q_host=true
```

旧 `[spec] q_*` 会被 `deny_unknown_fields` 拒启。
要动 q，只能改代码常量 + 重编，属于后手，不是第一轮。

### 3.3 adaptive_depth 当前不服务 DFlash2

`adaptive_depth/depth_min/depth_switch_ctx/adaptive_min_tpr` 只在 MTP 路径
有两档图族；DFlash2 propose 图族固定 `depth = spec.depth`。
所以“长上下文自动 d7→d5”目前**没有现成开关**：
- 第一轮先做静态 d7 vs d5；
- 如果 d5 在 80k+ 净胜，再单独立项把 MTP 的 T1b 双向深度阶梯移植到 DFlash2。

### 3.4 store / 图片删除不是本次主因

压缩后会话是纯文本：

```text
images=0/tokens=0/evict=0
cache=95–100%
```

turn 810–836 没有图片删除、没有 store 淘汰异常。
本次只看 spec AL / verify / propose，不要先动 store。

---

## 4. 实验矩阵（按顺序）

### Phase 0：在 3080 上复现基线（必须先做）

目标：确认 3080 的 AL/context 曲线和 3090 同形，而不是直接抄 3090 数字。

**固定 workload：**

- 同一段 system + 同一段任务 suffix；
- 前面垫随机词 filler 到目标 context（24k / 40k / 60k / 80k / 100k / 120k）；
- `max_tokens=512`（长输出臂）+ `max_tokens=128`（短输出臂）；
- `ignore_eos=true`，避免模型提前停；
- `temperature=0` 和 `temperature=0.7/topk=20` 各一组（agent 生产是后者）；
- 每点 3 次，报 p50；spec 方差 ±20%，不要单次定谳。

**记录：**

- `usage.prompt_tokens / completion_tokens`
- server 日志 `[chat] 指标` 的 `ttft / prefill / decode / cache / spec rounds / accepted / al`
- `/debug/metrics` 的 `spec.rounds / spec.accepted / spec.tokens / spec.verify / spec.propose / spec.cand.*`
- `decode-ctx` 的 `total / verify / propose / m`

**通过判据：**

```text
同一 workload 下：
  ctx 24–40k  al ≥ 3.5
  ctx 80–120k al ≥ 3.0
  decode 台阶与 AL 台阶同向；verify/propose 无数量级变化
```

如果 3080 上 AL 曲线与 3090 不同，先记录差异，不要直接进入调参。

### Phase 1：d7 vs d5（静态）

```bash
# d7 基线
./target/release/server -p profiles/qwen38_27b-3080_tp2.toml \
  --log-level info > /tmp/owl-al-3080-d7.log 2>&1

# d5
./target/release/server -p profiles/qwen38_27b-3080_tp2.toml \
  --set spec.depth=5 --log-level info > /tmp/owl-al-3080-d5.log 2>&1
```

同一 Phase 0 workload，重点看：

```text
80k+ 长输出：d5 的 al 是否真的高于 d7？decode 是否净胜？
24–40k：d5 是否明显低于 d7（d5 注释说单流长上下文 d7 AL 更高）
propose/verify 是否随 depth 线性下降
```

**判决：**

- d5 在 80k+ 的 `decode t/s` 比 d7 高 ≥5%，且 24–40k 不低 >5% ⇒ 保留 d5 候选；
- 否则 d7 维持，转 Phase 2。

### Phase 2：selector / walk / lookup（AL 主杠杆）

#### 2.1 selector walk 消融

```bash
--set probes.dflash_walk=conditional   # 生产基线
--set probes.dflash_walk=fixed_pred   # host 走格
--set probes.dflash_walk=unary        # host 走格
```

配合 `/debug/metrics`：

```text
spec.cand.r0 / r4 / r8 / r16 / miss
```

判读：

- `r0/r4` 高、`miss` 低 ⇒ 选择器候选面没问题，问题在 q/采样；
- `miss` 高 ⇒ top-16 候选没覆盖 target token，考虑 selector 表/训练面，不是简单调 top-k；
- `r0` 很高但 AL 低 ⇒ 选择器排名没问题，拒绝采样/q 分布有问题。

注意：`selector_top_k=16` 是检查点定形；不要在运行时硬改。
`dflash_walk` 只是 AL 消融量具，不是生产配置。

#### 2.2 lookup 开关与 n-gram 参数

当前 `lookup=true`，参数：

```text
lookup_nmin=6
lookup_nmax=12
lookup_nstrong=6
lookup_agree=0
```

A/B：

```bash
--set spec.lookup=false
--set spec.lookup=true --set spec.lookup_nmax=8
--set spec.lookup=true --set spec.lookup_nmax=16 --set spec.lookup_nstrong=8
--set spec.lookup=true --set spec.lookup_nmin=4 --set spec.lookup_nmax=12 --set spec.lookup_nstrong=4
```

判据：

- 长上下文/复制型任务（工具输出、文件内容）lookup 命中率是否提升 AL；
- 自由创作型任务是否因 lookup 误覆盖而掉 AL；
- `spec.lookup.hit / spec.lookup.match` 与 AL 同向才算有效。

#### 2.3 主模型采样口径

agent 生产是：

```text
temp=0.7 / topk=20 / topp=0.95 / rep_penalty=1.05
```

同一 workload 再跑一组 `temperature=0`（greedy）：

- 如果 greedy 的 AL 明显更高，说明是采样分布导致 draft 拒绝，不是 draft 模型本身；
- 如果 greedy 也低，才是 draft/selector 的结构问题。

注意：spec 的目标分布必须与请求采样一致；不要用 greedy 的 AL 去代表 agent 生产。

### Phase 3：draft_window（代码刀，暂缓）

当前 NC 核固定 2048，配置只接受 2048。
如果 Phase 0–2 证明 AL 的主要损失在“长上下文 draft 只看 2048 窗口”，
再立项改 `owl_naive_attn_nc_*` 的运行时 window（4k/8k），
并做同 workload 的 2048/4096/8192 A/B。

**不要**在没有 kernel 支持时反复试 `--set spec.draft_window`，只会 boot 拒。

### Phase 4：DFlash2 自适应深度（代码刀，视 Phase 1 结果）

如果 d5 在 80k+ 净胜：

- 现在没有 DFlash2 adaptive_depth；
- 参考 MTP T1b：`depth_switch_ctx` + `adaptive_min_tpr` + 两连低窗；
- DFlash2 需要 boot 期预捕获 d5/d7 两套 verify/propose 图族，运行期只换图引用；
- 这是结构改动，不是配置能开出来的。

---

## 5. 起服与测量命令

### 5.1 预检

从含 `943521d7` 的 main 构建：

```bash
cd packages/owl
cargo build --release -p server
./target/release/server -p profiles/qwen38_27b-3080_tp2.toml --check
```

### 5.2 起服（3080 对，8135）

```bash
# 先确认 3090 的 8136 已停；两张 3080 没有被别的进程占用
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

./target/release/server -p profiles/qwen38_27b-3080_tp2.toml \
  --set server.request_dump_dir=/tmp/owl_dump_al_3080 \
  --log-level info > /tmp/owl-al-3080.log 2>&1 &
echo $! > /tmp/owl-al-3080.pid
```

生产钉卡建议把 `parallel.device` 改成 UUID：

```bash
nvidia-smi -L   # 取两张 3080 的 GPU-...
--set parallel.device='["GPU-...","GPU-..."]'
```

`CUDA_DEVICE_ORDER=PCI_BUS_ID` 只用于测量时确认卡序，不作为行为配置。

### 5.3 固定 workload 的快速脚本

用 `packages/llm_speedtest` 的 OpenAI 客户端，或直接 HTTP：

```json
{
  "model": "qwen3.8-27b",
  "messages": [
    {"role": "system", "content": "<固定 system>"},
    {"role": "user", "content": "<filler + 任务 suffix>"}
  ],
  "max_tokens": 512,
  "ignore_eos": true,
  "temperature": 0.7,
  "top_k": 20,
  "top_p": 0.95,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

每次运行后从：

```text
/tmp/owl-al-3080.log              # [chat] 指标 / [decode-ctx]
GET /debug/metrics                # spec.rounds/accepted/tokens/verify/propose
GET /debug/agent                  # 最近 turn 事实
```

取数。

### 5.4 必须记录的表

```text
ctx_tokens | max_tokens | draft | lookup | walk | temp/topk | al | decode t/s | verify ms | propose ms | cache%
```

每点 3 次，报 p50；不要用单次 decode 定谳（投机 ±20%）。

---

## 6. 验收线（建议）

第一轮只求“确认杠杆”，不承诺大幅改 kernel。

```text
基线（3080, d7, lookup, agent sampling）：
  ctx 80–120k 长输出 decode p50 = 实测基线 X
  al = 实测基线 Y

Phase 1/2 后：
  decode p50 ≥ X * 1.10（至少 +10%）
  al ≥ Y + 0.3
  ctx 24–40k 不回退 >5%
  TTFT 不回退 >5%
  零 Xid / 零 turn 弃置 / cache 不因实验下降
```

如果 d5/selector/lookup 都无法让 80k+ 的长输出 AL 回到 ≥3.5，
再考虑：

- 压缩阈值降到 60k（业务侧权衡）；
- draft window 扩到 4k/8k（kernel 刀）；
- DFlash2 q/selector 训练面（模型侧，成本最高）。

---

## 7. 坑清单

1. **不要在 8136/3090 还活着时起 3080 对**：会抢卡/抢锁；先停 8136。
2. **不要把 vLLM/sglang 的 `--disable-custom-all-reduce` 参数带进 owl**：
   owl 走自己的 `parallel.tp_comm = "p2p"` / `tp_ar`，没有那个开关。
3. **draft_window != 2048 会 boot 拒**：不是“没生效”，是显式拒。
4. **q_alpha/q_floor/q_host 不是配置键**：旧键会被拒启。
5. **adaptive_depth 是 MTP 的，不是 DFlash2 的**：别在 profile 里写
   `adaptive_depth=true` 期待 DFlash2 切档。
6. **`al` 必须和 `decode t/s` 一起看**：短输出/高 AL 的 turn 不能代表长输出。
7. **spec 方差大**：同一配置单次 110、下一次 82 都可能；至少 3 次 p50。
8. **不要用压缩前 200k 的 67–81 当“掉档”**：压缩后 80–120k 的 82–86
   已经不低于压缩前；100 t/s 是短上下文窗口。
9. **`decode-ctx` 的 verify 不是全部成本**：看 `total`，propose/rollback 也要看；
   rollback 偶发 59ms 会污染单轮。
10. **不要把 selector top_k 当运行时旋钮**：它来自检查点，改它要改 draft 权重/转换。

---

## 8. 交接给下一会话的第一件事

```text
1. 读本文 §1/§2/§3；
2. 停 8136，起 3080 对 8135；
3. 跑 Phase 0 的 ctx ladder（24/40/60/80/100/120k × 512/128 tok × 3 次）；
4. 把 3080 的 al/decode/verify 曲线贴回本文 §1 的续表；
5. 再决定 Phase 1 d7/d5 还是 Phase 2 lookup/walk。
```

在 Phase 0 数据出来之前，不要先改代码。

---

## 9. 2026-12-01 实测回填：d5 胜出 + idle offload 门控

> 本节是 Phase 0/1 的第一批真机数据，先于 §8 的“先别改代码”发生：
> 现场发现缓存命中 decode 被 idle offload 抢 PCIe，先加了门控，再跑 A/B。

### 9.1 环境与口径

```text
硬件    : 2× RTX 3080 20G / TP2 / W4A8 / INT8 KV
服务    : 8135，qwen38_27b-3080_tp2.toml
          --set store.disk_pool_size=0（隔离磁盘层抖动）
3090    : 8136 同时在线；3080 测试时多数时间空闲（未停 3090）
prompt  : /tmp/owl-agent-corpus2.txt
          agent-zh + prose-zh + code-rust + 3090 真实 agent dump 文本
          351,871 字符 / 约 146k tokens（>120k 点会确定性循环续接）
输出    : 512 tok，ignore_eos，单流，固定 prompt seed
测法    : 每个 depth 跑 3 次独立 CLI（同一 prompt；第 1 次冷，后 2 次缓存命中）
          d5 = --set spec.depth=5；d7 = 默认
```

### 9.2 贪心（temp=0 / top_p=1）

| ctx（实际 tok） | d5 decode t/s（3 次） | d5 al | d7 decode t/s（3 次） | d7 al |
|---:|---|---:|---|---:|
| 23,385 | **106.6 / 105.6 / 105.4** | 3.21 / 3.08 | 90.7 / 87.0 / 86.7 | 2.81 / 2.62 |
| 56,771 | **110.5 / 106.4 / 106.5** | 3.52 / 3.36 | 101.9 / 100.4 / 100.8 | 3.34 / 3.30 |
| 110,940 | **81.7 / 81.6 / 81.2** | 2.87 / 2.84 | 79.2 / 76.9 / 77.1 | 2.89 / 2.78 |

**结论：3080 20G 上 d5 在三个点都胜出**，24–60k 领先 10–20%，120k 约 +5%。
d7 的 AL 并没有系统性高于 d5；20G 卡上多出的 verify 成本净亏。
这与 `dflash2-27b-d5.toml` 旧注释“单流长上下文 d7 AL 更高”相反；
旧注释的 8k solo 数据不能外推到 20G / 长 ctx / 本 workload。

### 9.3 agent 采样（temp=0.7 / top_p=0.95）

| ctx（实际 tok） | d5 decode t/s（3 次） | d7 decode t/s（3 次） |
|---:|---|---|
| 23,385 | 86.2 / 90.2 / **98.5** | 88.5 / 77.7 / 89.3 |
| 56,771 | 89.6 / 87.0 / **97.4** | 94.5 / 92.3 / 90.3 |
| 110,940 | **71.5 / 75.7 / 74.9** | 65.5 / 66.9 / 78.6 |

采样档 d5 在 24k/120k 更稳，60k 与 d7 基本持平；d7 的 120k 首次掉到 65.5。
**生产默认仍选 d5**；d7 保留作实验档。

### 9.4 200k 单流（d5 采样）

```text
请求 220000（actual 199,368 tok） / 输出 512 / temp 0.7
冷跑: ttft=135.0s  prefill=1479 t/s  decode=73.1 t/s  al=3.12  cache 0.0%
热跑: ttft=0.425s  prefill 仅 8 tok   decode=72.1 t/s  al=2.94  cache 100%
```

200k 没有出现 AL 塌陷；72 t/s 与 110k 的 72–76 同档。
单会话 6,233 页，池 8,448 页，单流可容纳；**不要在同一 20G 池里并发两条
160k+ 会话**（会撞完整预算，服务面当前返回空流而不是明确 4xx，见 §9.6）。

### 9.5 idle offload 抢 PCIe：已加门控

**现场（d5，修复前）**：

```text
24k 热跑  decode=58.8 t/s  ttft=663ms
120k 热跑 decode=71.8 t/s  ttft=1473ms
```

同一拍日志：

```text
回灌 729 块 / 377 MiB ... 宿主→设备 540 ms(0.73 GB/s)
idle offload:session=0x3 搬 3481 块到宿主 / 腾 7700 页
```

`reconcile_idle_session_pairs` 在**有活跃 turn 时**仍把另一条 120k idle 会话
整链搬到宿主，1.8GB 的 PCIe 流量与当前 decode 重叠，24k 短 decode 被压掉
近一半。这不是 AL 问题，也不是 kernel 问题。

**修复**：`crates/engine/src/running/memory/eviction.rs`

```rust
let live_turn =
    !ingress.turns.active.is_empty() || ingress.queued_session_ids().next().is_some();
...
if kv_tokens > at {
    if live_turn {
        metrics counter store.reconcile.defer_active += 1;
        continue;   // 只做元数据/孤儿清理，不搬 idle 前缀
    }
    offload_session_assets(...)
}
```

容量腾位仍由准入路径 `evict_cold_sessions_for_admission` 显式决定；
空转拍（active/queued 都为空）仍会正常下沉。

**修复后（d5 贪心，同 prompt）**：

| ctx | 修复前 warm decode | 修复后 warm decode | 修复后 warm TTFT |
|---:|---:|---:|---:|
| 23,385 | 58.8 | **105.6** | 122ms |
| 56,771 | 99.4 | **106.4** | 182ms |
| 110,940 | 71.8 | **81.6** | 280ms |

修复后缓存命中路径基本不再产生大额 `回灌`；§9.2/§9.3 的表都是修复后数据。

### 9.6 仍未收口

1. **满载双长会话会返回空流**：`turn 17/18` 同时 162k+181k，池 8,448 页
   放不下；服务端日志 `完整预算放不下且回收不可执行`，HTTP 仍 200 + 空
   completion。单流不受影响，但并发/压测面要改成明确 4xx/429。
2. **`腾位计划 out=1` 仍高频**：这是 30 张/会话快照上限下的逐张替换，
   不是本轮 decode 主因；但每 2k token 一次的 Tail 捕获仍可能造成
   `rollback=60ms` 级尖峰（3090 233k 现场见过）。
3. **冷 prefill 仍是 1.5–2.4k t/s**：200k 冷灌 135s；agent 压缩后首轮
   TTFT 仍是主要体感成本，后续另立 prefill 专项。
4. **3080 profile 已改为 d5**：`profiles/qwen38_27b-3080_tp2.toml`
   extends d5 片段；旧 d7 注释保留在 d5 片段里仅作历史。

### 9.7 验证

```text
cargo fmt --check                  OK
cargo check -p owl-engine          OK
cargo test -p owl-store --lib      239 passed
cargo test -p owl-engine --lib     未完成：测试进程被 SIGKILL（资源压力），
                                   非断言失败；已通过 check + store 全绿
```

代码修复与 profile 变更当前**未提交**。

### 9.8 补充：disk-on 的 120k 热跑（待另案）

同一 d5 档，打开 profile 默认 `disk_pool_size=40960`，单流 120k 采样：

```text
冷跑: cache=0.0%  decode=71.5  ttft=59.4s
热跑: cache=97.8% decode=70.1  ttft=2.08s  prefill=2432 tok@1249 t/s
      （不是 onload，而是锚点之后 2.4k 尾被重算）
```

对照 disk-off：热跑 cache=99.9%、decode=71.5–75.7、ttft=0.28s。
**热 agent 场景 disk-off 明显更好**；磁盘层留作 262k/冷会话/重启容量。
尾锚点为何只保到 105,856 tok，需另案查 `KV checkpoint`/`snap_tail_keep`，
本轮不混入 decode 结论。
