# MoE 条件 FFN 与专家分层 —— Strata 设计启示

> 版本 v0.1（2026-12-04）。状态：调研 + 设计裁决，不是施工完成记录。
>
> 对象：owl 接入 Qwen4-35B-A3B 时，**路由层（Router）与专家层（ExpertBank）**
> 的架构位置、执行边界和分层策略。
>
> 外部参考：`外部存档 Strata`（跑 Qwen3.8-Flash-Next 的 C++/CUDA 引擎）。
> 相邻卷：[`../../arch/qwen4-35b-a3b-core-design.md`](../../arch/qwen4-35b-a3b-core-design.md)、
> [`qwen4-ngram-ple.md`](qwen4-ngram-ple.md)。
>
> **一句话**：Strata 最值得抄的不是 router 公式，而是把 MoE 拆成
> `route → dispatch → combine` 三段，并让 expert 成为**可按层放置、缓存、预取**
> 的一等资源。

---

## 0. 为什么是 Strata

Strata 跑的是 Qwen3.8-Flash-Next：

```text
48 层 × 512 experts，每 token 激活 10 个
24,576 个 expert 总量
12GB 显卡 + 系统 RAM + SSD
```

它和我们的 Qwen4 目标形状高度同源：

| | Strata / Qwen3.8-Flash-Next | owl / Qwen4-35B-A3B |
|---|---|---|
| 主干 | GDN + QSA + hyper-connection | GDN + QSA + hyper-connection |
| MoE | 48 层 × 512，top-10 | 40 层 × 256，top-8 |
| PLE | 有，表在 SSD | 有，20.5B FP8 表在 host |
| 硬件 | 单 GPU + CPU + RAM | 双 GPU TP2（首版） |
| 量化 | GGUF Q2/IQ | 官方 FP8（只量化 experts + PLE） |

所以 Strata 的**调度思想**可以借，**常量和实现**不能直接搬。

---

## 1. Strata 的 MoE 执行链

它的核心不是“在 FFN 里加一个 Linear”，而是每层拆成两段图：

```text
GPU pre[l]:
  mixer（Attention / GDN）
  hyper-connection read
  router GEMV（BF16）
  softmax + top-k + renormalize
  doorbell publish（x / ids / weights → pinned host）
  shared expert

Host:
  读 doorbell
  对每个 routed expert:
    VRAM expert cache 命中 → GPU 算
    miss → CPU pool 算
    miss 且不在 RAM → 从文件/SSD 预取
  CPU 与 GPU 并行

GPU post[l]:
  combine(parts, weights)
  hyper-connection write
```

对应外部存档中的：

```text
include/strata/core/expert_cache.hpp
include/strata/core/expert_source.hpp
include/strata/kernels/router_top10.hpp
src/core/layer.cpp          # moe_route / moe_finish
src/core/session.cpp        # 每层 pre/post 两张图
```

---

## 2. 五个可迁移机制

### 2.1 Router 是独立阶段，不是隐藏的 Linear

Strata 明确把 router 当成一个 stage：

```text
logits = router_gemv(x)          # BF16
softmax over ALL experts
stable top-k（同分取小 index）
renormalize
ids / weights
```

它给 router 单独写 fused kernel，原因是延迟：

- router 只有 2.6MB，但普通“一 thread 一行”的 GEMV 实测 **0.2711ms**，
  约为内存下限的 65 倍；
- 改成 row-split GEMV 后才回到合理量级。

对我们的 Qwen4：

```text
router: 2048 → 256，BF16，top-8
```

它不大，但每层都有，且 decode 是延迟敏感路径。**不能拿普通 F16 GEMV 糊过去。**

### 2.2 Router 后必须有明确的“dispatch 边界”

Strata 在 router 之后把 `x / ids / weights` 写到 pinned host，然后：

- GPU 继续算 shared expert；
- CPU pool 同时算 miss experts；
- GPU post 图再 combine。

它不是“为了 CPU 而 CPU”，而是承认：

> **route 与 combine 之间允许插入一个外部 dispatch 阶段。**

我们的首版如果全部 experts 在 GPU 上，这个边界可以完全在设备内；但只要未来
要支持 host/disk expert tier，这个边界就必须提前存在于接口里。否则后面会把
整个 FFN 重写一遍。

### 2.3 Expert cache 必须按层配额

Strata 的 expert cache 一开始是全局 slot，先到先得，结果：

```text
--expert-cache 256
  命中 1781 / 60000 = 2.97%
```

因为前 256 个 `(layer, expert)` 几乎全落在最前面几层，后面的层永远没有 slot。

改成每层独立配额：

```text
每层 8 个 slot  → 21.4%
每层 64 个 slot → 70.4%
```

这是一个非常硬的教训：

> **expert cache 的容量不是问题，分配单位才是问题。**

如果 owl 以后做 expert offload，必须使用 **per-layer quota**，不能一个全局
LRU 从第 0 层开始填。

### 2.4 Route-aware lookahead

Strata 在 CPU 算第 `l` 层时，用第 `l+1` 层的 router 对当前层的 MoE 输入做一次
预测，提前 warm 下一层可能用到的文件页。

它只做 **warm**：

```text
prediction → 页预热
real route → 仍然按真实 top-k
```

预测错了只是多读几页，不会改变结果。这个思路对 owl 有两个用途：

1. 未来 host/disk expert tier 的预取；
2. 即使全 GPU，也可以用它统计 expert 热度，构建 profile。

### 2.5 Routing profile 与自适应 cache

Strata 支持：

```text
--dump-routing trace.bin
tools/make_profile.py
--expert-profile
--expert-profile-save
```

启动时按历史 routing 频率填 VRAM cache；请求之间做自适应 swap；退出时保存
学到的 profile。

Agent 场景的 expert 分布通常比通用 benchmark 更偏斜，**profile 比通用 LRU
更有价值**。owl 应该尽早有 routing trace，而不是等 expert cache 做完再补。

---

## 3. Strata 的实测数字（只作量级参考）

| 事实 | 数字 |
|---|---:|
| CPU 每 token 的 expert 字节 | 663.6 MB |
| 内存带宽 | ~40 GB/s |
| CPU expert 时间 | 16.2 ms / ~53 ms token |
| CPU work 暴露比例 | 96%（残差链严格串行） |
| 4,105 slot 的留一法命中率 | 0.6447 |
| 全局 256 slot 命中率 | 2.97% |
| 8 slot/layer | 21.4% |
| 64 slot/layer | 70.4% |
| router GEMV（2.6MB，普通行核） | 0.2711 ms |
| router BF16→F16 误差 | 8.1e-3，足以翻转选择 |
| doorbell 发布 | 0.050 ms（图内 39.8ms） |

这些数字不是我们的机器，也不是 Qwen4 的数字；它们只说明**数量级和瓶颈形状**：

- expert 字节是 CPU 路径的真实成本；
- router 的延迟被低估时，会变成每层固定税；
- cache 命中率对分配策略极度敏感；
- GPU/CPU 混合的舍入差异是真实存在的。

---

## 4. 映射到 owl

### 4.1 位置：MLP 槽，不是 TokenMixer

现有稠密 `DecoderLayer`：

```text
input_ln → mixer → residual → post_ln → mlp → residual
```

但 **Qwen4 检查点里没有 `input_layernorm` / `post_attention_layernorm`**
（真机索引中这两类张量数量都是 0）。Qwen4 用 `attn_hyper_connection` /
`mlp_hyper_connection` 的 grouped `hc_norm` 取代它们。因此：

> **不要改现有 `DecoderLayer` 去硬塞 HC；新增 `Qwen4DecoderLayer`。**

Qwen4 单层：

```text
h [T, 4H]
  → attn_hc.mix（grouped hc_norm + lowrank gate）
  → mixer（QSA / GDN）
  → h += mixer_out × attn_injection
  → mlp_hc.mix
  → FeedForward
       SparseMoe:
         Router（BF16）
         ExpertBank
         SharedExpert
         Combine
  → h += ffn_out × mlp_injection
```

`FeedForward` 是新的 MLP 槽接缝；`Dense(Mlp)` 只用于对照/测试，Qwen4 生产走
`SparseMoe`。**不要**把 router 放进 `TokenMixer`：它不混合序列位置，它只决定
token 走哪些 expert。

### 4.2 首版：全 GPU，不引入门铃

2×3090 Ti 48GB 可以容纳：

```text
FP8 experts   约 33GB
BF16 dense    约 6.65GB
PLE           20.5GB（host）
```

每卡约 19GB 权重 + KV/workspace，先不做 expert offload。

首版执行链：

```text
GPU:
  router BF16
  top-8
  device-side dispatch
  grouped FP8 W8A16 expert GEMM
  combine
  shared expert
```

没有 host 同步，没有 CPU pool；所有中间索引都是 device 张量，图可捕获。

### 4.3 第二版：2×3080 才需要分层

2×3080 40GB 对 FP8 全量太紧，届时才有必要引入：

```text
per-layer expert cache
host/disk expert tier
router 后门铃
CPU miss 计算
route-aware prefetch
```

但 **expert cache 不要塞进 `owl-store` 的 KV 账本**。它有独立的：

- 身份（layer, expert）；
- 量化格式（FP8/W4A8/Q4）；
- 生命周期（按 profile/请求热更新）；
- 淘汰策略（per-layer quota）。

建议单独做 `ExpertTier` / `ExpertCache`，只复用 store 的 host/disk 预算原语，
不复用 KV 的 `plan_*` 语义。

### 4.4 TP2：先 tensor-parallel expert，不做 expert-parallel

首版：

```text
每个 rank 持有全部 256 个 expert
但每个 expert 的 intermediate 512 按 TP=2 切半
router 两 rank 复制，top-k 必须一致
down 后走现有 allreduce
```

理由：

- 复用现有 TP2 通信和账本；
- 不需要 all-to-all；
- 每卡 expert 权重正好减半；
- 先验证 Qwen4 正确性，再考虑 expert-parallel / peer tier。

Strata 的 layer split / peer expert tier 是另一种形态，适合“单卡装不下、第二卡
当 expert tier”；owl 已经有 TP2，不应在首版同时引入两种并行。

### 4.5 Router 必须保持 BF16

Strata 的实测：router 用 F16 代替 BF16 会产生 `8.1e-3` 误差并翻转 expert 选择。

Qwen4 检查点里 router 是 BF16。owl 的 `F16` 生产路径不能顺手把 router 转 F16：

- router logits 用 BF16 权重 + F32 累加；
- top-k 在同分时按 index 稳定排序；
- 权重归一化按 HF 语义（`norm_topk_prob=true`），不照搬 Strata 的 `2^-14` clamp。

### 4.6 失败必须响亮

Strata 的注释写得很直白：

> 一个静默漏掉 routed experts 的 run，不是“慢”，而是另一个模型。

owl 的 MoE 也必须 fail-closed：

- expert 权重/scale 缺失 → 装载期拒；
- top-k 结果越界 → turn 失败；
- dispatch 有 entry 没有落到 GPU/CPU → 不允许“当作零”继续；
- graph 捕获不完整 → 不出图，退 eager，不允许半图。

---

## 5. 设计裁决

| # | 问题 | 裁决 | 理由 |
|---|---|---|---|
| 1 | Router 放在哪 | `FeedForward` 内的 `Router` | 它是 conditional FFN，不是序列 mixer |
| 2 | 首版是否 CPU 混合 | 否 | 2×3090 可全 GPU；先正确性 |
| 3 | router dtype | BF16 / F32 累加 | 选择敏感，F16 会翻 expert |
| 4 | expert 并行方式 | TP2 切 intermediate | 复用现有 allreduce，无 all-to-all |
| 5 | expert cache 归属 | 独立 `ExpertTier` | 生命周期/量化/策略都不同于 KV |
| 6 | cache 分配 | per-layer quota | 全局先到先得实测 2.97% |
| 7 | profile | 早做 routing trace | agent 分布偏斜，profile 优于 LRU |
| 8 | 失败语义 | fail-closed | 静默漏 expert = 另一个模型 |

---

## 6. 分阶段

### P0：事实与参考（已完成）

- `Qwen4Cfg` / `Qwen4Manifest` / `qwen4_fp8` / `qwen4_ref`；
- 真机清单：64,361 tensors，30,720 expert 权重 + 30,720 scales，128 PLE shards；
- HC/MoE CPU 参考。

### P1：全 GPU MoE（首版目标）

- `FeedForward` 枚举；
- `Router`（BF16 GEMV + top-8 + norm）；
- `ExpertBank`（FP8 W8A16 grouped GEMM）；
- `SharedExpert`；
- `Combine`；
- 2×3090 FP8，纯文本，图可捕获。

### P2：分层 MoE（2×3080 / 大模型）

- per-layer expert cache；
- host/disk tier；
- router 后门铃；
- CPU miss 计算；
- route-aware prefetch；
- profile 保存/加载。

### P3：多卡/多会话

- expert-parallel 或 peer tier 的 A/B；
- 多会话 expert cache 竞争；
- 与 PLE / MTP / vision 的组合。

---

## 7. 验收门

1. **Router 选择门**：同 prompt 下，owl top-8 ids 与 HF/vLLM oracle 逐个一致
   （BF16 权重，F32 logits）。
2. **Expert 数值门**：FP8 解量化 + W8A16 GEMM 与 CPU 参考在单 expert 上对拍。
3. **MoE 整层门**：CPU 参考 `moe_token` 与 GPU 路径同输入，输出在容差内；
   shared expert / gate 单独对拍。
4. **TP2 一致性门**：两 rank 的 top-k ids 相同；allreduce 后输出与单卡参考一致。
5. **失败门**：缺 expert / 缺 scale / 越界 id 必须报错，不允许零填充继续。
6. **性能门**：首版 decode 不要求超过稠密，但 router + dispatch 不能成为
   每层 >1ms 的固定税；先测 `route / expert / combine` 三段。

---

## 8. 不照搬的部分

- Strata 的 512 experts / top-10 / 2^-14 clamp 是 Qwen3.8-Flash-Next 的常量；
- Strata 的 CPU pool / pinned RAM 是为单卡 + 大 RAM 设计，owl 首版不用；
- Strata 的单请求会话模型不适合 owl 的多会话；
- Strata 的 expert cache 与 GGUF blob 布局绑定，owl 的 FP8/W4A8 布局不同；
- Strata 的 layer split / peer GPU 不是 owl TP2 的替代品。

---

## 9. 风险

1. **静态图 vs 动态路由**：top-k 是数据相关；首版必须确认 grouped GEMM 和
   top-k 核可捕获，否则先 eager。
2. **Router 延迟**：每层一次 BF16 GEMV + top-k，decode 下会累积；需要专用
   小核，不能用普通 GEMM 糊。
3. **2×3080 的 expert tier**：如果以后做 CPU/disk，expert cache 的账本和
   KV store 必须隔离，否则会把两类生命周期混在一起。
4. **TP2 的 top-k 一致性**：两 rank 的 router 权重必须一致，否则 allreduce
   前就会分叉。
5. **确定性**：GPU/CPU 混合路径会有舍入差异；temperature=0 的恒等门要单独
   定义，不能拿混合路径直接当逐位门。

---

## 10. 结论

Strata 给的是一条**结构化路线**：

```text
route（router 独立）
  → dispatch（expert 可分层）
  → combine（按本层 weights）
```

owl 不需要在首版复制它的 CPU offload，但应该从第一天把这三个阶段和
`FeedForward` 接缝留出来。这样：

- 2×3090 可以全 GPU 先跑对；
- 2×3080 可以后接 expert tier；
- Qwen4 的 MoE 不会污染 attention/GDN/KV/store 的既有边界。
