# Hemmingway-1.5 agent 循环 — 采样栈质量立案（2026-12-02）

> **状态：研究中，尚未定谳。**
> 工作树：`packages/owl-worktrees/hemingway-quality`
> 分支：`invest/hemingway-quality`
> 目标模型：`cyankiwi/Hemmingway-1.5-AWQ-INT4`
> 现象：前端 agent 在 owl 上出现重复 tool_call 固定点；同一前端接 vLLM 时不复现。

---

## 0. 一句话结论（当前）

不是“模型一定会循环”，而是 **owl 的采样栈与 vLLM 不是同一分布**，且这个差异会随
模型/上下文放大成不同的固定点：

```text
vLLM:  T=1.0  top_k=20  top_p=.95  rep_penalty=1.0
owl :  T=0.7  top_k=20  top_p=.95  rep_penalty=1.05
```

另外 owl 的 top-p 是 **截断质量均匀摊回**，不是 vLLM 的 **保留项按比例重归一化**。
这两点都不是“参数相同”。

---

## 1. 现场证据

### 1.1 前端请求没有采样字段

当前 8135 的前端 dump（`/tmp/owl_dump/req-...-19647-0.json`）里：

```json
"temperature": null
"top_p": null
"top_k": null
"chat_template_kwargs": {
  "enable_thinking": true,
  "preserve_thinking": true
}
```

所以采样值完全由引擎侧默认决定：

| 参数 | vLLM 实际 | owl 实际 |
|---|---|---|
| temperature | **1.0**（模型 `generation_config`） | **0.7**（profile） |
| top_k | 20 | 20 |
| top_p | 0.95 | 0.95 |
| rep_penalty | **1.0（不施加）** | **1.05（最近 256 token）** |

vLLM 启动日志：

```text
Default vLLM sampling parameters have been overridden by the model's
generation_config.json: {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}
```

owl profile：

```toml
[sampling]
mode = "sampling"
temp = 0.7
topk = 20
topp = 0.95
rep_penalty = 1.05
```

Hemmingway 的 `generation_config.json` 本身是：

```json
{"temperature": 1.0, "top_k": 20, "top_p": 0.95}
```

没有 rep penalty。

### 1.2 `preserve_thinking` 不是这轮的唯一差异

前端请求显式带 `preserve_thinking=true`。vLLM 的模板补丁只翻转**默认值**，
显式 true 仍然回放历史 thinking。因此“vLLM 不循环”不能简单归因于模板补丁；
这轮必须把采样栈作为一等嫌疑。

### 1.3 169k 前端请求的实跑结果（未复现循环）

把 8135 最新 226 消息前端请求原样改 model 后打到 owl 8136：

| 臂 | sampling | prompt | completion | 结果 |
|---|---|---:|---:|---|
| baseline | T=.7 / rep=1.05 | 169,205 | 439 | 新 `gear claim`，未循环 |
| matched | T=1.0 / rep=1.0 | 169,205 | 370 | 新 `gear claim`，未循环 |

两臂都是 `history_calls_seen=0`、`new_call_count=1`。耗时约 100s。

**结论：这份 226 消息请求不是 Hemmingway 的循环复现件。**
循环是输入/工具历史相关的，不能拿“任意长请求”代替复现件。

---

## 2. 采样栈差异

### 2.1 top-p：均匀摊尾 vs 比例重归一

owl `crates/engine/src/sampler.rs::distribution`：

```rust
let tail: f32 = cand[cut..].iter().map(|(p, _)| p).sum();
let spread = tail / cut as f32;
for (p, _) in keep.iter_mut() {
    *p += spread;
}
```

vLLM `apply_top_k_top_p_pytorch`：

```text
top-p 尾部 logits 置 -inf
→ softmax
→ 保留项按 1/(1-tail) 比例重归一化
```

二者数学上不等价。用合成 logits 做的初步量化：

```text
随机 100 词表 / top_k=20 / top_p=.95 / 10,000 组：
  max total-variation = 0.0229
简单 6 头 + 14 尾分布 / top_p=.90：
  TV = 0.0389
  owl  : [.2286, .1888, .1562, .1295, .1077, .0898, .0199×5]
  vLLM : [.2437, .1995, .1633, .1337, .1095, .0896, .0121×5]
```

这不是“实现细节”：top-p 尾部越厚，低概率 token 被 owl 抬得越多。
它是否会单独造成循环尚未证明，但它是 **可测量的分布偏离**，不能继续声称
“与 vLLM 同语义”。

历史文档已经承认这是“重均摊而非重归一”
（`docs/devlog/serving/dflash-算法优化-设计.md`），但采样注释仍写
“vLLM 同语义”，两个说法需要统一。

### 2.2 temperature 0.7 vs 1.0

同样两个候选、logit gap=2：

```text
T=0.7 → top1 = 0.9457
T=1.0 → top1 = 0.8808
```

T=0.7 明显更尖。对“已经想重复”的 tool_call 路径，这等于降低逃逸概率。
Qwen 的 3090 profile 用 0.7 是历史调参；Hemmingway 的模型卡默认是 1.0。

### 2.3 `rep_penalty=1.05` 是 owl 单方偏离

owl 的惩罚：

```text
最近 256 个已提交 token（去重）
在 temperature/top-k 之前改 logits
正 logit 除 rep，负 logit 乘 rep
```

vLLM 在请求不带 `repetition_penalty` 时完全不施加。前端请求不带该字段。

代码注释自己也记录了风险：

```text
默认 1.0（关）；1.15 之下长思考/长输出必崩；1.0 恢复正常
```

1.05 落在“可能无害、也可能压坏 tool-call 边际”的灰区。

---

## 3. 已排除 / 未排除

| 变量 | 状态 | 说明 |
|---|---|---|
| W4A8 vs W4A16 | 未排除 | 旧 142k A/B 中 W4A16 也循环；但不是当前复现件 |
| INT8/FP8/F16 KV | 未排除 | 旧 142k A/B 中三者都循环；当前只测 INT8 |
| DFlash2 d5/d7 | 未排除 | 旧 142k A/B spec-off 也循环；当前 DFlash5 |
| `preserve_thinking` | 部分排除 | 显式 true 时 vLLM 也回放；旧 A/B false 可解 |
| 采样 temp/rep | **主嫌疑** | 见 §2；需要循环复现件做 A/B |
| top-p 重均摊 | **真实偏离** | 见 §2.1；需要修/对拍 |

---

## 4. 下一步实验（按顺序）

### E0 先拿到循环复现件

前端接 owl 8136（profile 已开 request dump）：

```text
/tmp/owl_dump_hemmingway_awq
```

要求：

```text
同一份 body
preserve_thinking=true
max_tokens 固定
重复 2 次，确认至少 1 次出现同一 tool signature 连续 ≥3
```

没有复现件之前，不再用“任意长请求”推断根因。

### E1 采样 A/B（固定同一复现件）

```text
A: T=.7  rep=1.05  （当前 profile）
B: T=.7  rep=1.0   （只去 rep）
C: T=1.0 rep=1.05  （只升 temp）
D: T=1.0 rep=1.0   （匹配 vLLM）
```

判据：

```text
same_call_max
trailing_same
new_call_count
finish_reason
completion / reasoning tokens
```

### E2 top-p 对拍

先加一个**不依赖 GPU**的 host 测试：

```text
owl::distribution(logits, cfg)
  vs
reference: top-k → softmax → top-p mask → softmax
```

输出 max TV / top-1 翻转率；只有确认偏差量级后，再决定是否改生产语义。

### E3 引擎变量

若 E1 仍循环，再切：

```text
spec.depth=0
kv=fp8 / f16
W4A16
```

按旧 A/B 的结论，这些优先级低于采样。

---

## 5. 验收线

1. 同一复现件在 D 臂（T=1.0 / rep=1.0）不再出现同一 signature 连续 ≥3。
2. 若 D 臂仍循环，E2 的 top-p 对拍必须给出明确偏差报告，不允许继续猜。
3. 任何采样语义改动必须带 CPU 对拍测试，且不影响 greedy spec 恒等门。
4. 不以“换模型”作为修复。

---

## 6. 当前环境

```text
vLLM 8133     已停
owl 8135      双 3080 / Qwen3.8-27B / 仍在跑（外部会话，勿动）
owl 8136      双 3090 Ti / Hemmingway AWQ / 本次研究
```

⚠️ 当前 AWQ 资产是纯文本 `Qwen3_5ForCausalLM`，没有视觉塔；前端带图会 400。
研究请求必须剥图，或改用 GGUF + borrowed mmproj 的 vision 档。

owl 8136 当前为**原始 profile 臂**（T=.7 / rep_penalty=1.05），用于接前端复现；
请求 dump 落 `/tmp/owl_dump_hemmingway_awq`。

matched 臂（T=1.0 / rep=1.0）用同一 profile 追加：

```text
--set sampling.temp=1.0 --set sampling.rep_penalty=1.0
```
