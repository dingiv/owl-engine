# Qwen4-35B-A3B 核心架构设计

> 版本 v0.5（2026-12-04 深夜二段）。状态：**事实面 + PLE P0–P3 + HC 数值门 +
> Qwen4Model 4-stream 骨架 + QSA CPU 参考 + QSA sparse attention CUDA 核
> + Qwen4Qsa 层（投影/qk-norm/主 RoPE/indexer/top-k）已完成**；
> GPU indexer 两核已验收；QSA paged-KV D1 metadata + D2 prepare 已完成；
> D3 paged select / D4 paged attention 核已验收并接 ops/driver；
> D5 `QsaBank` 已落但未接 profile；paged Qwen4Qsa 已有 D3
> `select_paged`，paged attention 半因 K0→D4 依赖边未接；
> FP8 block W8A16 GEMM/GEMV + MoE router/dispatch 组件已验收，
> 但 `SparseMoe` 仍是占位；D6、PLE P4、loader、引擎接线尚未完成。
>
> 当前 `Qwen4Model::forward` 在占位未清时**显式毒化**（`blockers()`
> 可见 PLE/QSA/MoE 三项）；它还不是可生产执行的模型。
>
> 目标：在 owl 上跑 Qwen4-35B-A3B。首版 **2×3090 Ti 24G / FP8 / 纯文本 /
> 无 MTP / 无视觉**；第二版再压到 2×3080 20G 并补 MTP/视觉。
>
> 关系：
> - Strata 启示：[`../devlog/models/moe-routing-strata-inspired.md`](../devlog/models/moe-routing-strata-inspired.md)
> - PLE 参考：[`qwen4-ngram-ple.md`](../devlog/models/qwen4-ngram-ple.md)
> - 总纲：[`charter.md`](../devlog/canon/charter.md)

---

## 0. 一句话

Qwen4 不是“Qwen3.8 加一个 MoE”，而是同时引入了：

```text
GDN + QSA 混合注意力
4 条 residual stream 的 hyper-connection
256 experts / top-8 + shared 的 conditional FFN
layer-2 的 n-gram PLE 侧通道
1M 原生上下文
```

owl 的增量必须落在这四个接缝上，不能把现有 attention/GDN/KV/store 全部推翻。

---

## 1. 模型事实（本地 FP8 检查点）

来源：本地 `Qwen4-35B-A3B-FP8` 的 `config.json`、`model.safetensors.index.json`
与 safetensors header；HF/vLLM/SGLang 公开实现交叉核对。

### 1.1 主干

| 项 | 值 |
|---|---|
| 总参数 / 激活 | 35B / 约 3.8B |
| PLE | 约 20.5B，独立 host 表 |
| MTP | 1 层，约 2B |
| 层数 | 40 |
| 层型 | `10 × (3 × GDN + 1 × QSA)` |
| hidden | 2048 |
| 上下文 | 1,048,576 |
| 词表 | 248,320 |
| 位置 | m-RoPE，partial rotary 0.25（64 / 256） |

### 1.2 GDN（30 层）

```text
num_key_heads   = 16
num_value_heads = 32
key_head_dim    = 128
value_head_dim  = 128
conv_kernel     = 4
output gate     = sigmoid
```

### 1.3 QSA（10 层）

```text
Q heads        = 16
KV heads       = 2
head_dim       = 256
partial RoPE   = 64
q output gate  = sigmoid（q_proj 出 2×heads×head_dim）
indexer        = 4 Q heads / 1 KV head × 128
compress ratio = 4 token / group
budget         = 2048 token = 512 groups
tail           = 最多 3 token
```

QSA 只在 full-attention 层有 KV；GDN 层只有 recurrent state。这也是 1M
上下文能放进消费级显存的结构原因。

### 1.4 MoE（40 层）

```text
routed experts = 256
top-k          = 8
shared expert  = 1
intermediate   = 512
norm_topk_prob = true
shared gate    = sigmoid
```

### 1.5 Hyper-connection（40 层）

```text
hc_count   = 4
hc_lowrank = 256
```

每条 residual stream 宽 2048；层间状态是 `[T, 4×2048]`。每个 attention/MLP
block 前把 4 条 stream 混合成单流，block 输出再按每条 stream 的 injection gate
写回。

### 1.6 PLE（layer 2）

```text
ple_layer_ids   = [2]（1-based）
ngram_size      = 3
heads_per_ngram = 8
ngram heads     = 16
head_dim        = 128
ple_embed_dim   = 2048
vocab base      = 10,000,000
table           = 约 20.5B 参数，F8_E4M3
```

### 1.7 检查点权重

本地完整目录：33 个 safetensors，60.16GB 逻辑权重，64,361 个 tensor。

| 类别 | 字节 | dtype |
|---|---:|---|
| expert 权重（含 MTP experts） | 33.02GB | F8_E4M3 |
| PLE 表 | 20.48GB | F8_E4M3 |
| BF16 dense（QSA/GDN/HC/router/shared/embed/lm_head/vision/MTP dense） | 6.65GB | BF16 |
| expert `weight_scale_inv` | 8.06MB | F32 |
| PLE 三个 I64 buffer | 280B | I64 |

**关键结论：官方 FP8 档只量化 routed experts 和 PLE 表；其余全部 BF16。**
所以首版不需要给全模型写 FP8 GEMM，只需要 expert W8A16 + PLE host 查表。

---

## 2. 执行图

### 2.1 单层

Qwen4 检查点没有 `input_layernorm` / `post_attention_layernorm`；norm 由
`attn_hyper_connection.hc_norm` 与 `mlp_hyper_connection.hc_norm` 承担。

```text
h [T, 4H]
  │
  ├─ ple（仅 layer 1，0-based）
  │
  ├─ attn_hyper_connection.mix
  │     hc_norm → down → silu → up → sigmoid → gated mean
  │     → x_attn [T, H]
  │
  ├─ mixer
  │     GDN 或 QSA
  │
  ├─ combine
  │     h += mixer_out × injection_attn
  │
  ├─ mlp_hyper_connection.mix
  │     → x_ffn [T, H]
  │
  ├─ FeedForward
  │     Dense(Mlp) 或 SparseMoe
  │
  └─ combine
        h += ffn_out × injection_ffn
```

### 2.2 MoE 子图

```text
x [T, H]
  │
  ├─ router: BF16 GEMV → logits [T, 256]
  │     softmax → top-8 → renormalize
  │     ids [T, 8], weights [T, 8]
  │
  ├─ ExpertBank
  │     对每个 token 的 8 个 expert：
  │       down(silu(gate·x) * up·x)
  │     → parts [T, 8, H]
  │
  ├─ Combine
  │     out = Σ weights[t,j] * parts[t,j]
  │
  └─ SharedExpert
        sigmoid(shared_gate·x) * down(silu(gate·x) * up·x)
        out += shared
```

首版 **route / dispatch / expert / combine 全在设备上**，没有 host 门铃。

### 2.3 全模型

```text
ids
 → embed
 → 40 × DecoderLayer（GDN/QSA + HC + MoE）
 → hyper_connection_mixer（最终单流）
 → norm
 → lm_head
 → logits
```

最终 mixer 把 4 条 stream 合成单流；`lm_head` 只吃单流。

---

## 3. 组件设计

### 3.1 模型声明

新增 `Qwen4Cfg`（已实现）：

```text
text: hidden/layers/heads/head_dim/layer_types
      gdn / qsa / moe / hc
      ple / mtp / vision
quant: method=fp8, block=128×128
```

接缝：

```text
ModelSpec
  ├─ dense arm（现有）
  └─ Qwen4 arm
       ffn: Dense | SparseMoe
       hc_count / hc_lowrank
       qsa: Option<QsaCfg>
       ple: Option<PleCfg>
```

不要把 Qwen4 的所有字段塞进一个“万能 ModelSpec”。按域拆：

```text
MoeSpec
QsaSpec
HyperSpec
PleCfg（已有）
```

### 3.2 FeedForward

```rust
enum FeedForward {
    Dense(Mlp),
    SparseMoe(SparseMoe),
}
```

`DecoderLayer` 只持有 `FeedForward`，不感知 router/expert 细节。

### 3.3 Router

```text
Router {
    gate: Linear(hidden, num_experts, BF16)
}
```

前向：

```text
logits = x @ gateᵀ          # BF16 权重，F32 累加
probs  = softmax(logits)
topk   = stable top-k
weights = topk / sum(topk)  # norm_topk_prob=true
```

**dtype 纪律**：router 权重保持 BF16，不转 F16。Strata 实测 F16 router 有
8.1e-3 误差并能翻转 expert 选择。

### 3.4 ExpertBank

首版：TP2 切 intermediate。

```text
每个 rank：256 experts × 3 投影
gate/up: [256, 512/2, 2048]
down:    [256, 2048, 512/2]
```

执行：

```text
device 上按 expert 分组 token
grouped FP8 W8A16 GEMM
down 后 allreduce
```

关键：**不在 Rust 里为每个 expert 展开 256 个图节点**。expert 权重是数据，
dispatch 是 device 张量；生产路径用 grouped GEMM 核。

### 3.5 SharedExpert

```text
shared_gate: Linear(H, 1)
shared: gate/up/down（intermediate 512，TP 切半）
out += sigmoid(shared_gate·x) * shared_mlp(x)
```

shared expert 每 token 都算，不能省。

### 3.6 QSA

QSA 层是现有 Full Attention 的替换，不是新 mixer 类型。

```text
q_proj: [2×16×256, 2048]（value + gate）
k_proj: [2×256, 2048]
v_proj: [2×256, 2048]
o_proj: [2048, 16×256]
q_norm/k_norm: [256]
indexer.index_qk_proj: [640, 2048]
indexer.q/k_layernorm: [128]
```

KV：

```text
只给 10 个 QSA 层分配 KV
KV dtype 首版 FP8 / BF16（按 profile）
GDN 层不分配 KV，只分配 recurrent state
```

indexer：

```text
raw key cache: [token, 1, 128] BF16
compressed key cache: [group, 1, 128] FP8/BF16
每个 query 选 512 个 group
→ 展开为最多 2048 + 3 个 token index
→ sparse paged attention
```

首版 QSA 的正确性优先：先实现朴素 gather 版，再换 split-K 稀疏核。

**CUDA 验收已落（2026-12-04）**：`owl_qsa_sparse_attention_f16` 吃
`q/k/v/gate + selection/valid`，一 block 一 `(t,h)`，f32 在线 softmax，
GQA + per-(head,dim) sigmoid gate；HF 5.26 真几何 fixture
（T=32/Hq=16/Hkv=2/D=256）`max_abs=1.328e-4`。selection 行必须扫完整
`budget+tail` 宽（`-1` 可出现在有效 tail 之前）。GPU indexer 两核已验收；QSA 层投影/qk-norm/主 RoPE/indexer 已在
`Qwen4Qsa` 落地；QSA paged-KV 先走 vLLM 路线（raw ring + compressed 复用主 block
table）；D1 metadata + D2 prepare + D3 paged select + D4 paged attention
已落并接 ops/driver；D5 QsaBank 已落，尚无 profile 调用 `attach_qsa`。

### 3.7 GDN

复用现有 GDN 层，差异：

- `output_gate_type = sigmoid`（现有 Qwen3.5 是 silu）；
- `num_value_heads = 32`（Qwen3.8 27B 是 48）；
- conv_dim = 2×2048 + 4096 = 8192；
- recurrent state 仍 f32，按 session 槽管理。

### 3.8 PLE

复用 `feat/qwen4-ple` 的 P0–P3：

```text
PleCfg / NgramLayout / PleTable
PleLayer（gate + dilated conv）
PleHostTable（pinned host FP8）
lookup / gate / conv 核
```

P4 待做：

- 128 个 shard 流式装载；
- 插入 layer 2；
- conv state 入 StatePool；
- spec 回滚；
- 与 graph capture 对齐。

### 3.9 MTP / 视觉（后置）

首版不装载：

- MTP：1 层 QSA+MoE，等主模型正确后再接；
- 视觉：27 层 ViT，patch 16 / merge 2 / temporal 2，等文本稳定后接。

MTP 之外还可以接 `RadixArk/Qwen4-35B-A3B-Dflash2` 草稿；owl 已有 DFlash2
基础设施，但 Qwen4 的 QSA 草稿几何需要另做。

---

## 4. 权重与装载

### 4.1 清单

已实现 `Qwen4Manifest`：

- 扫描 33 个 safetensors header；
- 校验 30,720 个主模型 expert 权重 + 30,720 个 scale；
- 校验 128 个 PLE shard；
- 校验 10 QSA / 30 GDN 层集；
- 校验 HC / router / shared / embed / lm_head / PLE 小权重；
- 真机清单已过。

### 4.2 FP8 expert

```text
weight: [out, in] F8_E4M3
scale_inv: [ceil(out/128), ceil(in/128)] F32
dequant: out[r,c] = e4m3(w[r,c]) * scale_inv[r/128,c/128]
```

CPU 参考已实现（`qwen4_fp8`）。GPU 侧首版：

```text
FP8 weight + F16/BF16 activation
→ W8A16 GEMM（反量化在 GEMM tile 内）
```

不在装载期把 33GB FP8 展开成 66GB F16；那会直接放不下。

### 4.3 BF16 dense

QSA/GDN/HC/router/shared/embed/lm_head 保持 BF16。现有 loader 的 BF16→F16
路径不能无差别套用：

- router 必须 BF16/F32；
- HC norm / gate 建议 F32 累加；
- 其余可按现有生产 dtype 走，但要有逐项 dtype 门。

### 4.4 PLE host 表

```text
PleHostTable: pinned host-mapped F8_E4M3
20.48GB，零设备常驻
查表核直接读 host alias（UVA）
```

PLE 表不进入 `owl-store` 的 KV 账本；它有自己的 host 预算和生命周期。

### 4.5 Tokenizer

Qwen4 使用 tiktoken BPE + 官方 `encoding_qwen4.py` 参考编码器；旧 Qwen Jinja
模板不能直接复用。

设计纪律：

- 不把模板文本读进推理上下文；
- 正式门用官方编码器/数值 ID 对拍；
- 首版可用 `tokenizer-compat` 做纯文本冒烟，但必须标注“token IDs 可能与官方
  不一致”，不能作为最终门；
- 特殊 token 只按数字 ID 使用，不在代码里散落字符串常量。

---

## 5. 内存与 TP2

### 5.1 2×3090 Ti 48GB（首版）

```text
GPU 权重（文本，无 MTP/vision）:
  experts FP8      约 32.2GB
  dense BF16       约 6.0GB
  scales           约 8MB
  → 每卡约 19.1GB

KV/workspace:
  QSA 10 层 × FP8 KV + GDN state + graph/activation
  → 每卡约 2~3GB

总计每卡约 21~22GB / 24GB
```

可行，但没有大量余量；MTP/vision 后置是必要的。

### 5.2 2×3080 20G（第二版）

```text
FP8 权重约 38GB + runtime/KV
→ 40GB 总显存装不下
```

路线：

1. W4A8 AWQ（约 9GB/卡）——需要离线量化和精度门；
2. 或 expert tier：FP8 experts 部分驻 GPU，其余 host/disk + CPU；
3. 或 GGUF Q4_K_M（需另下模型并实现 Qwen4 GGUF 路径）。

首版不解决 3080；2×3090 先跑对。

### 5.3 TP2 切分

```text
GDN: key/value heads 切半；head_dim 不切
QSA: Q/KV heads 切半；head_dim 不切
MoE: intermediate 512 切半；router 复制
HC: hidden 不切；lowrank 不切（小）
PLE: host 表共享；key/value 投影按 TP 切
lm_head: 现有 vocab split 可选
```

### 5.4 不做的事

首版不做：

- expert-parallel / all-to-all；
- CPU expert pool；
- expert cache；
- layer split；
- 多会话 expert 竞争。

这些都属于第二版 2×3080 / 大模型路线。

---

## 6. 图与执行

### 6.1 首版全设备

```text
Graph:
  router → topk → dispatch → grouped GEMM → combine
```

所有中间量（ids / weights / group offsets / counts）都是 device 张量。
host 不读 top-k，不做同步。

### 6.2 捕获风险

- top-k 是数据相关，但形状固定；可捕获的前提是核内不做 D2H；
- grouped GEMM 的 group count 必须来自 device 张量，不能 host 回读；
- 如果首版核不支持动态 group count，先 eager 跑 MoE，其他层仍可图；
- **不允许半图**：捕获失败就整段 eager，不允许“部分 expert 在图内、部分在图外”。

### 6.3 未来分层

如果第二版引入 host/CPU expert：

```text
pre[l]  图：mixer + HC + router + doorbell
host    ：expert cache / CPU pool
post[l] 图：combine + HC write
```

这与 Strata 的两图切分同构；首版不实现，但接口要允许。

---

## 7. 分阶段

### M0：事实与门（已完成）

- `Qwen4Cfg` 官方配置解析；
- `Qwen4Manifest` 真机 64,361 tensor 校验；
- `qwen4_fp8` block-FP8 CPU 参考；
- `qwen4_ref` HC/MoE CPU 参考；
- PLE P0–P3 移植。

### M1：CPU 参考补齐

- QSA indexer / sparse attention CPU 参考；
- GDN sigmoid gate 与 Qwen4 形状；
- HC + MoE + PLE 整层 CPU 链；
- 与 HF tiny config 对拍。

### M2：Loader + FP8 W8A16

- Qwen4 expert source（按 expert 读 FP8 + scale）；
- FP8 W8A16 GEMM（小形状 → 真 expert）；
- BF16 dense loader；
- PLE host 表装载；
- 2×3090 内存账。

### M3：QSA GPU

- indexer compressed cache；
- top-k group 选择；
- sparse paged attention（先 gather，后 split-K）；
- 10 层 KV 分配；
- prefill/decode 对拍。

### M4：引擎接线（2×3090 纯文本）

- `FeedForward::SparseMoe`；
- HC 4-stream 状态；
- QSA + GDN 混合调度；
- TP2 allreduce；
- 图捕获；
- 首 token 硬门。

### M5：扩展

- 2×3080 量化/expert tier；
- MTP / DFlash2；
- vision；
- 多会话 / expert profile。

---

## 8. 验收门

1. **配置门**：`Qwen4Cfg` 对官方 config 全字段通过。
2. **清单门**：`Qwen4Manifest` 对 33 shard 全量通过；缺 expert / 缺 scale 拒。
3. **FP8 门**：单 expert 解量化 + W8A16 与 CPU 参考对拍。
4. **Router 门**：top-8 ids 与 HF/vLLM oracle 逐个一致（BF16/F32）。
5. **MoE 门**：CPU 参考 vs GPU 路径，shared / combine 分开对拍。
6. **HC 门**：4-stream mix/combine 与 CPU 参考一致。
7. **QSA 门**：indexer 选择集合一致；sparse attention 与 dense reference 对拍。
8. **GDN 门**：sigmoid gate + 32 V heads 与 HF 对拍。
9. **PLE 门**：n-gram ids 逐位；lookup/gate/conv 与 CPU 参考一致。
10. **TP2 门**：两 rank top-k 一致；allreduce 后输出与单卡参考一致。
11. **首 token 门**：同一 prompt，owl greedy 首 token 与 HF 一致。
12. **失败门**：任何缺 expert / 越界 / 未接线都响亮拒，不允许零填充继续。

---

## 9. 风险与开放问题

1. **QSA 是最大未知**：indexer + 稀疏 paged attention 没有现成 owl 核；
   首版需要朴素正确版，性能版另立。
2. **FP8 W8A16 on sm86**：没有原生 FP8 MMA；需要 tile 内反量化，
   decode 是否够快需实测。
3. **Router 延迟**：40 层 × BF16 GEMV + top-8；必须专用小核。
4. **HC 的图与内存**：4 条 stream 让残差状态 ×4；graph/activation 账要重算。
5. **PLE host 随机读**：20.5GB 表，每 token 16 行；PCIe 随机延迟需实测。
6. **Tokenizer**：官方 tiktoken 与 tokenizer-compat 的 ID 差异；正式门必须用
   官方编码器。
7. **2×3080 路线**：FP8 放不下；W4A8 量化质量/工作量、expert tier 的复杂度
   都要另立。
8. **确定性**：如果未来引入 CPU/GPU 混合 expert，temperature=0 的逐位门
   需要重新定义。

---

## 10. 当前代码状态

已落地（本工作树）：

```text
crates/models/src/formats/qwen4.rs           # Qwen4Cfg
crates/models/src/formats/qwen4_manifest.rs   # 64,361 tensor 清单
crates/models/src/formats/qwen4_fp8.rs        # block-FP8 CPU 解量化
crates/models/src/formats/qwen4_ref.rs        # HC / MoE CPU 参考
crates/models/src/layers/hyper.rs             # 4-stream HC 容器（形状门）
crates/models/src/layers/moe.rs               # SparseMoe（route→dispatch→grouped FP8→combine→shared）
crates/models/src/layers/qwen4.rs             # Qwen4DecoderLayer（QSA 暂用 Full 占位）
crates/models/src/qwen4/                     # QSA CPU 参考入口（平行任务）
crates/models/src/ple/                        # PLE P0/P1
crates/models/src/layers/ple.rs               # PLE 层容器
crates/kernels/cu/ple/                        # lookup/gate/conv
crates/engine/src/mem/ple_host.rs             # host FP8 表
```

2026-12-04 深夜新增（MoE 数值与数据流，全部有 GPU 门）：

```text
crates/kernels/cu/elems/gemm_f8w_a16_tc.cu    # FP8(e4m3) 块缩放 W8A16 MT GEMM
crates/kernels/cu/elems/gemv_f8w_f16.cu       # 同算术的 decode 形态 GEMV
crates/kernels/cu/elems/moe_router.cu         # softmax → stable top-k → renorm
crates/kernels/cu/elems/moe_dispatch.cu       # offsets / dispatch / combine
crates/models/src/qwen4/expert_gemm.rs        # expert GEMM/GEMV 声明面
crates/models/src/layers/moe.rs               # route/offsets/dispatch/combine
crates/kernels/tests/gemm_f8w_a16_tc_mt.rs    # 4 门（数值/M 分块/越界/GEMV）
crates/kernels/tests/moe_router_probe.rs      # 2 门（参考对齐/同值序）
crates/kernels/tests/moe_dispatch_probe.rs    # 1 门（铺平序+反查表+combine）
crates/kernels/tests/gemm_f8w_a16_tc_mt_bench.rs
docs/devlog/models/qwen4-moe-fp8-kernels.md   # 实测/坑/选型记录
```

2026-12-04 深夜第二段（**MoE 全链数值闭环**）：

```text
crates/kernels/cu/elems/gemm_f8w_a16_tc.cu   owl_moe_expert_gemm_f8w_f16（grid.y=expert）
crates/kernels/cu/elems/gemv_f8w_f16.cu      owl_moe_expert_gemv_f8w_f16（block.y=dispatch 行）
crates/kernels/cu/elems/moe_dispatch.cu      owl_moe_combine_f16
crates/models/src/qwen4/expert_gemm.rs       moe_expert_gemm / moe_expert_gemv
crates/kernels/tests/moe_expert_gemm_probe.rs
crates/kernels/tests/moe_layer_probe.rs      ← **整层 MoE 门**（route→…→combine）
```

2026-12-04 晚第三段（**checkpoint bank 拼装**）：

```text
crates/models/src/formats/qwen4_bank.rs  Qwen4BankSource（per-expert→连续 bank）
crates/models/src/formats/qwen4_load.rs  Qwen4 loader 入口（bank + eval_load）
crates/models/src/formats/safetensors.rs F8_E4M3 原生通道 / Qwen4 I64 元数据跳过
                                          / BF16→F32（router/shared_gate）
```

真机门：官方 checkpoint 的 4-expert gate bank 逐字节等于源；router F32
与 scale bank 逐字节一致；官方 40 层布局 **1125 wants / 240 banks** 在
shard **0/1、0/2、1/2** 三档全部命中；TP2 rank0 真机装载 **18.95 GiB /
40 层**。`SparseMoe` 全链（F32 router → dispatch → grouped FP8 → combine →
shared sigmoid gate）已接，`wired()==true`。另修正：Qwen4 无独立 final
norm（最终 norm = `hyper_connection_mixer.hc_norm`）。

尚未落地：

```text
engine Qwen4 profile（`load_qwen4` 已接；两 rank 起机 + eager prefill 已出
token；PLE P4 / QSA paged KV 未接，当前 profile 为 `qwen4_ple=false` smoke）
PLE P4 / QSA paged 模型接线 / D6
tokenizer adapter
MTP / vision
```

下一步顺序：**Qwen4 loader（`SafeTensorsSource::open_dir_allow_metadata`
+ `Qwen4BankSource`）→ ModelSource / engine profile**。
