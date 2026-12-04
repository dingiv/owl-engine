# hf_oracle —— 跨实现 logits 对拍三件套

引擎输出与 HF 参考"看着不一样"时用的取证面。**不是质量门**，是归因工具：
它回答的是"差在哪一步、差多大、差在哪个变量上"，而不是"模型好不好"。

立档案例：`docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`
（2026-12-03，Spark-X2.6-4B 长文 near-tie 分叉 → 定谳为 decode v2 滑窗分区重叠）。

## 文件

| 文件 | 作用 |
|---|---|
| `drive_owl.py` | 发一轮请求 → 收 `[probes] prompt_dump` 渲染件 → `/tokenize` 拿**引擎真实 ids** → 从服务日志解析逐步 top-K |
| `oracle_hf.py` | 吃同一份 ids，HF 贪心 N 步，逐步落 top-K（id / 值 / piece）；三臂 = `ref` / `fp16res` / `bf16` |
| `diff_steps.py` | 对齐比较：`summary`（每 tag 一行，看阈值）/ `table`（每步一行，看分布） |
| `redact.py` | 模板控制串脱敏（诊断件里必然带这些串，回显会打断会话——所有打印都走它） |

只用标准库 + `transformers`（仅 `oracle_hf.py`）。数据一律落 `--outdir`（缺省 `/tmp`）。

## 服务端前置

```bash
./target/release/server -p profiles/<档>.toml --log-level debug \
  --set probes.logit_dump=/tmp/ld.jsonl \   # ← id 级正口径（不想要就去掉，退 piece）
  --set probes.debug=true --set probes.dflash_probe=true --set probes.prompt_dump=true \
  --set store.prefix_cache=false          # 归因数值时用冷路径，别把 P3 回灌混进来
```

| 开关 | 给什么 |
|---|---|
| `probes.logit_dump` | **id 级 top-32 JSONL**（`{phase,boot,turn,step,pos,k,top:[[id,val],…]}`）；prefill 末行 + 每个 decode 步都有 ⇒ 唯一可算的口径 |
| `probes.debug` | `logits-dump tN sK: 值:'piece' \| …`（**s1..s15**，即第 2~16 个生成 token；piece + 2 位小数 ⇒ 只能看不能算） |
| `probes.dflash_probe` | `pf-probe … argmax(top2)=<id> gap=.. top=(<id> v1) (v2)` = **prefill 末行 = s0**（没开 `logit_dump` 时才靠它） |
| `probes.prompt_dump` | `/tmp/owl-prompt-<ms>.txt` = 引擎真正编码的那串文本（消掉"两边模板不同"这一整类假案） |
| `store.prefix_cache=false` | 冷路径；开着的话命中会触发 SWA 窗口回灌，混进第二个变量 |

## 用法（一轮完整归因）

```bash
P=<带 transformers 的 python>       # 工作区惯例:/tmp/spark-oracle/bin/python
S=<HF 快照目录>                      # 例:../../models/XHToken/Spark-X2.6-4B

# 1) owl 侧采样(n 由 reps×~10 + pad 精调;1 个 newline = 1 token)
#    --logit-dump = 服务端 [probes] logit_dump 的**同一个路径**
$P tools/fixture/hf_oracle/drive_owl.py --log /tmp/srv.log --tag A60 --reps 60 --logit-dump /tmp/ld.jsonl
$P tools/fixture/hf_oracle/drive_owl.py --log /tmp/srv.log --tag A62 --reps 97 --pad 9 --logit-dump /tmp/ld.jsonl

# 2) HF 侧同一份 ids(双臂;fp16res 用来否证"residual 精度"这类归因)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<目标卡 UUID> \
  $P tools/fixture/hf_oracle/oracle_hf.py --src "$S" --arm ref    --tags A60,A62
CUDA_DEVICE_ORDER=PCI_BUS_ID $P tools/fixture/hf_oracle/oracle_hf.py --src "$S" --arm fp16res --tags A60,A62

# 3) 比较
$P tools/fixture/hf_oracle/diff_steps.py summary --tags A60,A62 --arms ref fp16res
$P tools/fixture/hf_oracle/diff_steps.py table   --tag  A60      --arms ref
```

**口径自动选**：`drive_owl` 收了 JSONL ⇒ `steps.json` 每步带 `ids` ⇒
`diff_steps` 输出 `口径=id`（`nsh` 应该跑满 topk 长度）；没收 ⇒
`口径=piece`，尾候选值不可当真。

## 读法（三条硬口径）

1. **`@s0Δ` 与 decode 的 Δ 要分开看**：s0 来自 prefill 末行，decode 来自图槽。
   两者差一个量级 ⇒ 问题在 decode 核（本案就是这么定性的）；一起差 ⇒ 权重/量化/rope。
2. **分叉之后的 maxΔ 无意义**：前缀已经不同，共有候选是巧合。
   `diff_steps.py summary` 只统计分叉**之前**的 maxΔ，`table` 里 `nsh` 骤降就是这个信号。
3. **别拿 needle 当数值门**：检索型任务对"最近 token 被稀释"不敏感（峰值远高于背景）。
   本案 8k/30k/32k needle 全绿，而散文在 margin 0.04~0.16 处翻车，两者并存毫不矛盾。

## 定位范式（本案用到的三步，通用）

- **单变量否证**：先造 HF 变体臂（只改一行 residual 提升），把"执行精度"这类
  现成解释当场判死，别让它长在文档里。
- **括号法定阈值**：固定 prompt 构造只变长度，看 Δ 在哪两个长度之间跳变
  （本案 526→536，对应 `ctx ≥ window + page = 544`）——**跳变 = 结构开关，
  平滑 = 数值累积**，这一步就分流了。
- **锐利预言**：从根因算式推出一个"别的路径给不出"的点位再打它。
  本案：窗口起点恰落分区边界（`ctx ≡ 0 mod 512`）时各分区区间完全重合 ⇒
  重复被 softmax 归一化吸收 ⇒ 扰动塌回地板。实测 ctx=1024→0.123、
  1025→0.592、1536→0.122 ⇒ 定谳。

## 已知局限（改进挂账）

- ~~`logits-dump` 只有 piece + 2 位小数 ⇒ 只能看不能算~~
  **已解（2026-12-03）**：`[probes] logit_dump` 落 id + f32 值，
  `drive_owl.py --logit-dump` 合并进 `steps.json` ⇒ id 级严格对照。
  代价 = 每 decode 步多一次全表 D2H（vocab×4B），所以只作诊断、生产恒空。
- **词表切档（TP `head_split`）下 prefill 行是本 rank 半表的局部 id**
  （decode 路走 host 拼接全表 ⇒ 全局 id）；TP 首 token 对拍请用 decode 路口径。
- 复用 oracle 前**必校 ids 逐字相同**：本案踩过“pad 差 2 个 newline
  ⇒ 尾部一个 token 不同 ⇒ maxΔ 全是假数”（表看起来完全正常，只有 nsh 不告警）。
- 变体臂的补丁锚点写死在 `oracle_hf.py`（`inputs_embeds.float()`）；
  换模型快照要先确认锚点存在，脚本会响亮报错而不是静默跑原样。

> 用它判“换核有没有换错”的完整口径（含 golden 门、8k id 级命令、假案三问）：
> `packages/owl/roadmap.local/2026-12-03-交接-FlashInfer-decode-接入.md` §4/§7。
