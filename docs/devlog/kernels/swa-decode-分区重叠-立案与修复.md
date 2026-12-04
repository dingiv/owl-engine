# SWA decode 分区重叠——立案与修复（2026-12-03）

> **结论一句话**：`pagedattention_f16.cu` 的滑窗优化把分区的**上界**跟着被窗口
> 抬高的**下界**一起平移，导致相邻分区区间重叠；v2 reduce 按 `exp_sum` 加权归并
> ⇒ 重叠段在 softmax 里被计多遍，净效果 = **最近的 token 被稀释**。
> 症状是"长上下文生成与 HF 在 near-tie 处分叉"，**与 F16 residual 无关**（已否证）。
> 修复后 8k（9036 tok）16 步贪心与 HF **逐字一致**，逐步 logits 偏差
> 从 0.4~2.0 降到 **0.03~0.10**（= f16 + 2 位小数打印的噪声地板）。

---

## 一、现象与初判（为什么一度被记成"F16 执行 vs HF F32 residual"）

- Spark-X2.6-4B 接入对拍：短上下文（25 tok）逐字一致；
  588/838 tok 前 9~10 token 一致，之后在 `brown` / `and` 这类 **margin 0.04~0.16**
  的近平局处分叉；8k 普通段落同样分叉，而 8k/30k/32k needle 全过。
- HF 参考实现 `modeling_spark.py` 里 `hidden_states = inputs_embeds.float()`
  ⇒ residual 全程 fp32，而 owl 走 f16 —— 于是**先入为主**地把分叉归因给执行精度。

## 二、否证 residual 假设（成本最低的对照）

造第三个 oracle 臂：只改那一行
（`inputs_embeds.float()` → `inputs_embeds.to(embedding.weight.dtype)`），
即 **HF 也用 f16 residual**，其余（norm/rope/gate/softmax 的 fp32 内部计算）不动。

| prompt tokens | HF fp32-residual | HF f16-residual | owl |
|---:|---|---|---|
| 346 / 496 / 516 / 536 | 16 tok 一致 | **16 tok 一致** | 一致 |
| 566 / 646 / 746 | `…quick brown fox…` | **同左** | `…quick and agile…` ✗ |

两臂 top-1 值只差 ~0.01~0.02。⇒ **residual dtype 不是变量**，假设作废。

## 三、括号法定位阈值

固定 prompt 构造（系统 + `The quick brown fox…` × N + 提问），只变 N，
测 owl 与 HF 在**同一份 ids**上的逐步 top-8：

| n | 首个分叉步 | 分叉前 maxΔ | prefill 末行(s0)Δ |
|---:|---:|---:|---:|
| 346 | — | 0.118 | 0.001 |
| 496 | — | 0.164 | 0.016 |
| 516 | — | 0.200 | 0.008 |
| 526 | — | 0.191 | 0.018 |
| **536** | — | **1.681** | 0.014 |
| **546** | 14 | **1.748** | 0.009 |
| **566** | 12 | 1.574 | 0.018 |
| **646** | 12 | 1.349 | 0.011 |
| **746** | 12 | 1.737 | 0.008 |

两条硬事实：

1. **prefill 末行在所有长度上都准（Δ≤0.03）** ⇒ 窗口的 *prefill* 语义与数值都对；
2. **decode 步在 n=526→536 之间跳变** ⇒ 结构性开关，不是随 ctx 累积的噪声。

`window=512 / page(BLOCK_SIZE)=32` ⇒ **544 = 512 + 32** 是要害：
窗口起点的块号 `gsb = (ctx - 512) / 32` 第一次 >0 正是 ctx=544
（n=536 的第 8 个 decode 步 ctx=544）——与实测跳变点吻合到个位。

## 四、代码解剖

```text
crates/kernels/cu/attn/pagedattention_f16.cu
  paged_attention_kernel_f16()          ← 主核(grid = heads × seqs × partitions)
    global_start_token_idx = seq_len - sliding_window
    global_start_block_idx = gsb / BLOCK_SIZE
    start_block_idx = partition_idx * num_blocks_per_partition
    start_block_idx = MAX(start_block_idx, global_start_block_idx)   ← 下界收缩(对的)
    end_block_idx   = MIN(start_block_idx + num_blocks_per_partition, nsb)
                                                    ^^^^^^^^^^^^^^^ ← 上界跟着平移(错的)
  paged_attention_v2_reduce_kernel_f16() ← 按 exp_sum 加权归并所有分区
```

以 `PARTITION_SIZE=512 / BLOCK_SIZE=32 / window=512` 代入（`num_blocks_per_partition=16`）：

| ctx | gsb | 各分区区间（块号） | 后果 |
|---|---|---|---|
| 512 | 0 | p0=[0,16) | 无重叠（≤543 全静默 ⇒ 实测 Δ0.1~0.2） |
| 552 | 1 | p0=[1,17) p1=[16,18) | **块 16 双计**（token 512..543） |
| 762 | 7 | p0=[7,23) p1=[16,24) | **块 16..22 双计**（224 token） |
| 1024 | 16 | p0=[16,32) p1=[16,32) | **完全重合 ⇒ 均匀重复被归一化吸收 ⇒ 无误差** |
| 1035 | 16 | p0=p1=[16,32) p2=[32,33) | 最新 11 token 只有单份权重 ⇒ **被稀释一半** |

**双计 = 非重叠段相对被压**，而"最新 token"恰好是非重叠段的主力
（滑窗里越靠后越重要），所以症状是"注意力对最近上下文的敏感度下降"。

## 五、理论特有的锐利预言（修复前就打到了）

上表倒数第二行给出一个**别的路径都给不出**的预言：
当窗口起点恰落在分区边界（ctx ≡ 0 mod 512 且 ≥1024）时，各分区区间完全一致，
扰动应当**塌回噪声地板**；ctx 再 +1 立刻恢复。

用 newline 填充把 n 精调到 1023（首个 decode 步 ctx 恰 = 1024）：

| 步 | ctx | maxΔ |
|---|---|---|
| **1** | **1024** | **0.123** ← 静默 |
| 2 | 1025 | 0.592 |
| 3 | 1026 | 1.581 |
| 6 | 1029 | 2.000 |

再到第二个静默点 n=1535（ctx=1536，三分区完全重合）：step1 maxΔ = **0.122**。

两个独立静默点 + 阈值算式到个位 ⇒ 根因定谳，无需再猜。

## 六、修复

同文件三处（**只对 `sliding_window > 0` 生效**；window=0 时
`gsb=0` ⇒ `start = partition_first`、`end = partition_last`，逐字节等价旧行为）：

1. **分区上界恒由 `partition_idx` 决定**，窗口只收缩下界：
   `start = MAX(partition_first, gsb)` / `end = partition_last`（不再平移 end）⇒ 分区天然互斥；
2. **整段越窗的分区写"空记录"**（`max_logits=-FLT_MAX` / `exp_sum=0`）再退出，
   不许裸 `return`——`max_logits/exp_sums/tmp_out` 是**持久工作区**，槽里是上一轮残值，
   reduce 会把垃圾当成一个真分区归并进输出；
3. **reduce 跳过空分区**：不参与全局 max（残值可能是 +FLT_MAX，会把所有权重压成 0）、
   不读它的 `tmp_out`（残值可能是 NaN，`0 × NaN = NaN` 会污染整行）；
   判据用 `exp_sum == 0`——真分区的 `exp_sum ≥ 1`（至少含自身那个 exp(0)），哨兵安全。
4. 顺带把**全遮分区**也归入空记录（`qk_max == -FLT_MAX` 时旧算式会得到
   `exp_sum = num_tokens` 的**假分区**：`-FLT_MAX - (-FLT_MAX) = 0 → exp = 1`）。

## 七、修后实测

同一批 tag、同一份 ids、同一 oracle（HF fp16/fp32-residual）：

| tag | n | 修前 maxΔ | 修后 maxΔ | 修前首分叉 | 修后首分叉 |
|---|---:|---:|---:|---:|---:|
| 346 | 346 | 0.118 | 0.118 | — | — |
| 496 | 496 | 0.164 | 0.164 | — | — |
| 536 | 536 | 1.681 | **0.221** | — | — |
| 566 | 566 | 1.574 | **0.162** | 12 | **—** |
| 646 | 646 | 1.349 | **0.116** | 12 | **—** |
| 746 | 746 | 1.737 | **0.075** | 14 | 14(marg 0.03 真近平局) |
| 1034 | 1034 | 1.459 | **0.139** | 1 | **—** |
| 1023 | 1023 | 2.000 | **0.373** | — | — |
| **8k** | **9036** | (0.4~2.0) | **0.034~0.098** | 12 | **—（16/16 逐字一致）** |

8k 样本：修前 `…This quick **and agile** fox is` → 修后
`…This quick **brown** fox is a` = HF 逐字。

### 七之二：附带提速（分区不再重复做工）

修复不只是正确性：旧写法把分区 0 的区间平移到与分区 1 重合 ⇒ **多算一整段
窗口外的块**。以 ctx=1035 / window=512 为例：旧 = 16+16+1 = 33 块，新 = 16+1 = 17 块。
实测（同机同档，`llm_speedtest --flavor std`，5 点 × 3 轮，输出 256，单并发）：

| 指标 | 2026-12-02 基线 | 修后(2026-12-03) | Δ |
|---|---:|---:|---:|
| decode t/s（均值） | 54.9 | **60.7** | **+10.5%** |
| decode t/s（8192 档） | 51.0~51.4 | **59.5~59.8** | +16% |
| prefill t/s（均值） | 5639 | 5383 | −4.5% |

⚠️ **口径**：旧基线表是在双 KV(P2b)/P3 之前采的，prefill 那一栏**不能**归给本补丁
（本补丁只动 decode v2 核，window=0 时代码逐字节等价）；要定 prefill 的变化
需要同二进制 A/B。decode 一栏方向与本补丁机理一致，但同样混入了 qkv_fuse(+~2%)。

生产档（默认配置，非诊断档）复验：32k 冷 6.73s → `ORANGE`；同会话第二轮
cached=31968 / 0.23s → `ORANGE`（一致）；短上下文 `…is **Hefei**.` 正常；
15/15 零 Xid 零报错。

## 八、为什么门没抓到（以及后来补的门）

当时的三道门各有盲区：
- `chunked_prefill_sliding_probe.rs` 对的是 **prefill** 核（host f32 参考），
  且 T=576 / window=512 —— 窗口起点仍在块 0 内 ⇒ 重叠分支根本不触发；
- decode v2 核**没有**等价的"窗口 + 多分区"host 参考门；
- 质量门看的是 needle（检索型任务对"最近 token 被稀释"不敏感，
  因为 needle 的注意力峰值远高于均匀背景）——所以 8k/30k/32k needle 全绿
  与"散文分叉"并存，一点不矛盾。

**补门（2026-12-03，已落）**：`crates/kernels/tests/decode_sliding_multipart_probe.rs`
—— 覆盖 `ctx ∈ {512,543,544,545,1024,1025,1536} × window ∈ {512}` + `ctx1024×window0`
对照，判据 = 与 host f32 参考 `max|Δ| ≤ 1e-2`，并把"窗口起点在分区边界 ⟺
均匀重复 ⟺ 无扰动"写成断言；详见 §十 第 1 条（含**第一版假绿**与双向变异取证）。

## 九、影响面与遗留

- **受影响**：所有走 `decode_arm = v2` 且带滑窗的模型（Spark 全系；
  任何 `layer_windows` 非零的档）。Qwen/GDN 侧 window=0 ⇒ 代码路径不变。
- **不受影响**：prefill（FI / paged chunked）、verify 臂、v1 单分区路。
- **另案已闭（2026-12-03）：`[kernel] decode_arm = "xqa"` 为何“不生效”** ——
  不是 SWA 旁路，而是 **XQA 能力契约**（`mem/state.rs::xqa_caps`）不过：
  要求 **fp8 e4m3 池 + hd256 + page32 + GQA 组 6**，而 Spark = f16 池 + 组 4
  （入库 fatbin 按 `headGrp=6` 编）。旧行为 = 池侧只 WARN“该面关闭”，
  运行期 `ctx.xqa = None` 静默回落 v2，而 boot 摘要照旧打印 `decode=xqa`
  ⇒ “A/B 过 xqa”是假事实。**收口**：`alloc_xqa` 把拒因带回池
  （`xqa_decline`），`boot_arm_check`（engine.rs）在**装配期拒启**，并把契约
  缺项**穷举**报完（旧写法只报第一个）；`fi` 臂同门（需 fp8 池 + FI 表件）。
  实测：Spark 档 `--set kernel.decode_arm=xqa` → exit 1，同时报“池量化 + GQA 组”
  两项；Qwen 档（fi + fp8）启动不受影响（实测答 “4”）。
- `[kernel] decode_arm = "fi"` 需 `fi_plan = "baked"`（原有配置门）+ fp8 池
  （新加的装配门）。
- 排查工具：**已收编** `tools/fixture/hf_oracle/`（`drive_owl.py` /
  `oracle_hf.py` / `diff_steps.py` / `redact.py` + README），用法与服务端
  前置开关见其 README。本轮数据样本存
  `packages/owl/roadmap.local/artifacts/swa-decode-2026-12-03/`（见其 MANIFEST）。
  **教训**：跨实现比 top-8 必须带 **id** —— piece 有歧义（` the` / `the`），
  2 位小数又把 0.1 量级的差异抹平，`logits-dump` 只能看不能算。
  → **已闭（2026-12-03）**：`[probes] logit_dump="<path>"` 落 JSONL
  （`{phase,boot,turn,step,pos,k,top:[[id,val],…]}`，top-32，覆盖 prefill 末行
  与每个 decode 步）；`drive_owl.py --logit-dump` 直接吃它，
  `diff_steps.py` 自动切到 `口径=id`。
  8k 重测（id 级）：每步 16/16 候选全对，maxΔ **0.023~0.133**，argmax 全等。

## 十、收尾清单（2026-12-03）

**已落位**

| 项 | 位置 |
|---|---|
| 补丁 | `crates/kernels/cu/attn/pagedattention_f16.cu`（四点；window=0 逐字节等价旧行为） |
| 本卷宗 | `docs/devlog/kernels/swa-decode-分区重叠-立案与修复.md`（已入 `docs/README.md` §D） |
| 错误台账 | `docs/devlog/kernels/kernel-error-ledger.md` §二 E16 + §五 两条缺口 |
| 取证工具 | `tools/fixture/hf_oracle/`（四件 + README；已端到端复跑验收） |
| **xqa 静默降级收口** | `mem/state.rs`（`alloc_xqa` 带回拒因 + `xqa_caps` 穷举缺项）+ `engine.rs::boot_arm_check`（装配期**拒启**，fi 臂同门） |
| **id 级对拍出口** | `[probes] logit_dump` + `crates/engine/src/perf/logit_dump.rs`（带 4 个单测）+ 三处调用点（prefill 末行 / decode 两条采样路 + greedy 路）+ `RankDev.logit_dump` |
| 数据样本 | `packages/owl/roadmap.local/artifacts/swa-decode-2026-12-03/`（before/after/oracle + MANIFEST） |
| 上游结论更正 | `docs/devlog/models/spark-x2.6-4b-接入与对拍.md`（“F16 residual / 长文记软账”已作废，长文改按**硬门**记账） |

**工具落位后的回归**（`TOOL` tag，n=646）：16/16 与 HF 逐字一致，逐步
maxΔ 0.045~0.116 —— 即当年那个“588/646 长文第 12 token 翻转”的原始案例，
在修复后不再翻转（双方均 `brown`，HF margin 0.16 / owl 0.13）。

**本卷零缺口（三刀同日闭，前两刀见 §十之二，第一刀即下）**

1. ✅ **decode v2 核「窗口 × 多分区」host 参考门**（原 E16 缺口；接 FI 换核前置）：
   `crates/kernels/tests/decode_sliding_multipart_probe.rs`
   —— 生产 fatbin 直发主核 + reduce，host f32 参考门 1e-2；
   case = `ctx∈{512,543,544,545,1024,1025,1536}×w512` + `ctx1024×w0` 对照；
   `exp_sums/max_logits/tmp_out` 每例**预脏化**（含 NaN / ±FLT_MAX）。

   **这道门自己的教训（第一版是假绿）**：随机 q/K/V 下，旧算术的 `exp_sums`
   已经从 7 变 8（重复确实发生），最终输出却与正确值**逐位相同** —— 重复块的
   质量恰好与其余部分相当。⇒ 加**敏感度自证**：宿主先按旧算术算出每 token 的
   入账次数 `mult`，按 `mult` 分组把两组总质量调平（`qk_B - qk_A = ln(nA/nB)`）
   且 V 取反号，再断言 `|want - want_buggy| > 1e-2`；均匀重复
   （`ctx % 512 == 0`）则断言**恰好不变**（归一化不变性）。实测敏感度 3.3e-1。
   **双向变异都验过红**：① 旧“上界跟下界平移”⇒ `max|Δ|=3.328e-1`；
   ② 保留修好的算术但撤掉空记录/reduce 跳过 ⇒ `NaN`（`ctx=1024` 的整段越窗分区）。
   修后 8 例全绿，`max|Δ| ≤ 1.1e-4`（f16 输出地板）。

### 十之二、同日收口的另外两件事（原挂账，已闭）

**① `decode_arm="xqa"` 静默降级 → 装配期拒启**

定谳：不是 SWA 旁路，而是 XQA 能力契约不过 —— 要求 **fp8 e4m3 池 + hd256 +
page32 + GQA 组 6**，Spark 是 f16 池 + 组 4（入库 fatbin 按 `headGrp=6` 编）。
旧行为：池侧只 WARN"该面关闭"，运行期 `ctx.xqa = None` **静默回落 v2**，
boot 摘要照旧打印请求值 ⇒ "我们 A/B 过 xqa"成了假事实。

收口三点：
- `mem/state.rs::alloc_xqa` 把拒因带回池（`KvBank.xqa_decline`），
  `xqa_caps` 由"首个不满足就 return"改为**穷举缺项**（改对一个再撞下一个的坑）；
- `engine.rs::boot_arm_check`：请求了 xqa/fi 而池面不支持 ⇒ **装配期拒启**，
  理由直接引用池的原话（契约单源，不重算）；
- `fi` 臂同门（需 fp8 池 + FI 表件）。

实测：Spark 档 `--set kernel.decode_arm=xqa` → **exit 1**，一次报全
"池量化 = None(契约要求 fp8 e4m3) / GQA 组 = 4(契约要求 6)"；
Qwen 档（`decode=fi` + fp8 池）启动与推理不受影响。

**② `[probes] logit_dump`：id 级 JSONL 出口**

```json
{"phase":"prefill|decode","boot":1,"turn":-1,"step":0,"pos":645,"k":32,
 "top":[[1046,-0.53760],[118963,-6.91797], …]}
```

- 覆盖 **prefill 末行（首 token）** 与**每个 decode 步**（不再受 16 步限制）；
- 三处调用点覆盖 decode 的两条采样路 + greedy 路（在 `sample()` 改分布之前取），
  关档时**连全表 D2H 都不付**（`LogitDump::off()` 先问）；
- 模块自带 4 个单测（关档响亮失败 / NaN 剔除 / 降序不变式 / f16 臂与 f32 一致），
  `cargo test -p owl-engine --lib logit_dump` 4/4 绿；
- 消费端已切：`drive_owl.py --logit-dump` 合并进 `steps.json`，
  `diff_steps.py` 自动打 `口径=id`。

**id 级 8k 重测（9036 tok）**：每步 16/16 候选全对，maxΔ **0.023~0.133**，
argmax 全等 —— 之前 piece 口径报的 0.034~0.098 其实是"2 位小数分辨率"造成的
低估，真值是 id 级的 0.02~0.13。

**踩到的坑（已写进工具 README）**：LD8k 第一次跑出 maxΔ 2.7，原因是
`--pad` 与 oracle 那份差 2 个 newline ⇒ 尾部一个 token 不同；`nsh` 仍报 16/16，
**没有任何告警**。所以复用 oracle 前必须逐字校 `ids` 相同。
> 下一件事（换核）的交接：`packages/owl/roadmap.local/2026-12-03-交接-FlashInfer-decode-接入.md`
> —— 含“FI 现在其实只有 prefill 核 / decode 用 T=1 跑 / plan 无 window”的真实形状，
> 以及本卷这道门如何当换核的 golden。

另：prefill std 5639→5383（−4.5%）**未归因**——旧表采于双 KV/P3 之前，
跨版本不可比，而本补丁不改 prefill 路径。要定它需同二进制 A/B，
或等新基线重采后销案。
