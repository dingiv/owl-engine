# 算子来源审计与可借鉴清单 —— owl / SGLang / Strata

> 版本 v0.1（2026-12-06）。状态：**参考文档 + 调研裁决**，不是施工记录。
>
> 对象：owl 当前的 CUDA 算子来源，以及 Qwen4 路径上 SGLang / Strata 已经做过、
> 我们可以借的融合边界。
>
> 外部参考：`外部存档 SGLang`、`外部存档 Strata`。
> 相邻卷：[`moe-routing-strata-inspired.md`](../models/moe-routing-strata-inspired.md)、
> [`qwen4-moe-fp8-kernels.md`](../models/qwen4-moe-fp8-kernels.md)、
> [`qwen4-ngram-ple.md`](../models/qwen4-ngram-ple.md)、
> [`../../../THIRD_PARTY.md`](../../../THIRD_PARTY.md)。

---

## 0. 一句话结论

**owl 的算子不是全自研。**

- attention / 量化 GEMM / GGUF / FlashInfer / XQA / Marlin / CUTLASS 大量来自上游；
- Qwen4 专属的 QSA / PLE / Paged Experts、逐元素、通信、装载面以自研为主；
- SGLang 的 Qwen4 专属算子少而精（PLE gate/ngram）；
- **Strata 是目前最值得对标的 Qwen4 引擎**：`fused_gr`（HC）、`native_router`、
  `native_moe`、`s2_expert_grouped`、`verify_kernels` 几乎逐条对应我们的性能短板。

---

## 1. owl 算子归属审计

权威清单是 [`THIRD_PARTY.md`](../../../THIRD_PARTY.md) §2 / §3。按所有权分四类：

### 1.1 FROZEN / vendored（上游代码，不改语义）

| 树 | 上游 | 用途 |
|---|---|---|
| `crates/kernels/cu/flashinfer/include/**` | FlashInfer v0.7.2.post1 | paged-prefill 头文件闭包；4 处注册改动 |
| `crates/kernels/cu/xqa/**` | NVIDIA XQA（经 vllm-ampere-optimized） | Ampere XQA |
| `crates/kernels/cu/marlin/vllm_marlin/**` | vLLM Marlin + avesed int8-m8 | W4A16 / W4A8 Marlin（OWNED derived） |
| `crates/kernels/cu/gguf/vendor/**` | llama.cpp MMQ | GGUF Q4/IQ 专家 GEMM |
| `crates/kernels/cu/flash_attn/vendor/**` | vLLM vendored FA2 | FA2 hdim96 forward |
| `crates/kernels/cu/cutlass/include/**` | NVIDIA CUTLASS | FA2 / NVFP4 共享头闭包 |
| `crates/kernels/triton/fla/**` | Flash Linear Attention | GDN chunked 六核（AOT） |

### 1.2 ported / OWNED（语义来自上游，已改成我们的 ABI）

| 上游 | 落地 |
|---|---|
| vLLM | `cu/ln/fused_add_rmsnorm.cu`、`cu/ln/silu_and_mul.cu`、`cu/fused/qknorm_insert.cu`、`cu/elems/quant_int8_row.cu`、`marlin_host.cu` |
| SGLang（DFlash2 分支） | `cu/attn/naive_attn_nc.cu`、`cu/dflash/dflash_conv.cu`、`cu/dflash/dflash_select.cu`、`cu/elems/dflash_topk.cu` |
| lmdeploy / TurboMind | `cu/gdn/gdn_chunk_scalar.cu` |
| NInfer | `cu/elems/sigmoid_gate_mul_f16.cu` |
| xinfer | `cu/marlin/**`、`src/family/marlin/**`、engine crate 结构 |
| llama.cpp / ggml | `cu/gguf/gguf_mmq*.cu`、`gguf_quant.cu`、`gguf_rows.cu`、`formats/gguf/iq_tables.rs` |

### 1.3 自研为主

```text
crates/kernels/cu/elems/     逐元素 / 量化 / GEMV / MoE 辅助核（多数）
crates/kernels/cu/ln/        RMSNorm / silu_and_mul（部分 ported）
crates/kernels/cu/comm/      AR stage / reduce / fused / barrier
crates/kernels/cu/probe/     诊断探针
crates/kernels/cu/attn/qsa_* Qwen4 QSA
crates/kernels/cu/ple/       Qwen4 PLE
crates/kernels/cu/elems/moe_paged.cu  Paged Experts
crates/models/src/layers/hyper.rs      HC 组合（当前是组合式，不是融合核）
```

计数：`crates/kernels/cu` 下约 **108 个 `.cu`**（不含 vendor 头），
其中 `elems` 32、`attn` 19、`gdn` 10、`gguf` 9、`marlin` 8、`comm` 4。
**“没有溯源头的文件”才是我们自己的实现**；有 `溯源:` / `ported from` 的文件
按上游许可证保留归属。

### 1.4 结论

- 不是“全自研”，也不应该追求“全自研”；
- 关键是**边界清楚**：FROZEN 不改语义，ported 保留归属，自研核可以自由演进；
- 当前 Qwen4 性能短板不在“有没有自研”，而在**融合边界**：
  - HC 仍是 4-stream 的一长串 elementwise；
  - router / top-k / plan 仍是多核；
  - MoE combine / shared gate 仍是多核；
  - paged page-in 仍是按段 CTA。

---

## 2. SGLang 的 Qwen4 专属算子

SGLang 的 Qwen4 支持主要落在 Python/Triton，而不是一组 Qwen4 专用 CUDA 核。
但有两处非常针对 Qwen4 的融合，值得直接对照。

### 2.1 `qwen4_gate.py`

```text
python/sglang/kernels/ops/elementwise/qwen4_gate.py
```

两个 Triton 核：

#### `fused_qwen4_gate_value`

```text
gate  [T, HC=4, 1]  BF16
value [T, H]        BF16
out   [T, HC, H]
```

每个 `(token, stream)` 一个 program：

```text
transformed = bf16(sqrt(max(abs(gate), 1e-6)) * sign(gate))
activated   = bf16(sigmoid(transformed))
out         = activated * value
```

注意它保留了 **BF16 rounding 边界**（`round_bf16_to_fp32`），不是直接
`float` 一路算到底。

#### `fused_qwen4_gate_reduce`

```text
key   [T, HC, H]
query [T, HC, H]
value [T, H]
```

每个 `(token, stream)` 一个 program：

```text
product = bf16(key * query)
gate    = bf16(sum(product) * H^-0.5)
gate    = bf16(sqrt(max(abs(gate),1e-6)) * sign(gate))
out     = bf16(sigmoid(gate)) * value
```

这就是 Qwen4 PLE / HC 的 gate 链：**归约 + sqrt/sign + sigmoid + value 广播**
收进一个核。

对我们的意义：

- 我们的 PLE gate 目前是 `gate_f16` + 多个逐元素核；
- 可以先把 **gate_reduce + gate_value** 收成 1–2 个核；
- 但 SGLang 的常量是 `H=2560, HC=4`，我们官方 Qwen4 配置是
  `H=2048, HC=4`，**不能直接搬常量**。

### 2.2 `qwen4_ngram.py`

```text
python/sglang/kernels/ops/embeddings/qwen4_ngram.py
```

一个核算 16 个 n-gram head：

```text
3-token context
64-bit multiply/xor
EOS 段边界（token_1/token_0 遇 EOS 时把前驱压成 EOS）
head < 8 ? mixed : mixed_3
id = mixed % vocab_size[head] + offset[head]
```

这是 PLE 的 n-gram hash 设备端融合。我们的 `models/src/ple/hash.rs` 目前是
CPU/分步实现；如果要减少每个 token 的 host 往返，这个核是直接参考。

### 2.3 SGLang 的 MoE/attention 并不是 Qwen4 专用

- MoE 主体走 Triton `fused_moe_triton_kernels.py` / `sgl-kernel` / FlashInfer；
- attention 走 FlashInfer / FA3 / FA4 / Triton；
- Qwen4 专属部分主要是 **PLE gate + ngram**，以及模型层的 HC 组合。

所以 SGLang 给我们的价值是 **“小融合”**：PLE gate/ngram 这两个核；
不是一整套 Qwen4 专家执行链。

---

## 3. Strata 的 Qwen4 算子：更接近我们的短板

`外部存档 Strata` 是 MIT 的 C++/CUDA 引擎，明确支持 Qwen4-35B-A3B
（以及 Qwen3.6-35B-A3B / Flash-Next）。它的 kernel 目录比 SGLang 更贴近
我们现在的 Qwen4 执行面。

### 3.1 `gr.hpp` / `fused_gr.cu`：HC read/write 融合（最高优先级）

路径：

```text
engine/include/strata/kernels/gr.hpp
engine/include/strata/kernels/fused_gr.hpp
engine/src/kernels/cuda/fused_gr.cu
```

`gr.hpp` 的注释直接记录了旧版 `gr_read` 的事故：

```text
1 block × 256 threads
2.67 ms/call × 96 calls/token = 262 ms/token
3.8 tok/s
比 643 GB/s 内存地板慢 134×
```

根因不是带宽、不是 SM 时钟，而是 **单 SM 的 issue throughput**：
一个 block 串行处理 ~8.4M 次 6–8 指令的迭代，只有 48 个 SM 中的 1 个在干活。

修法：

```text
fused_gr_down:
  - 每个 stream 一个 block 做 norm（hc 个 block）
  - warp-per-output-row 做 down 投影
  - 同一 kernel 里算 inject 投影
fused_gr_up:
  - warp-per-output-row 做 up 投影
  - sigmoid gate + 4 stream 求平均
gr_write:
  R_out[c] = R[c] + block_out * 2*sigmoid(inject[c]/HC)
```

`fused_gr.hpp` 进一步把 read 收成 **两个 kernel**，并把上一半的 write 折进
down 的输入：

```text
fused_gr_down:
  R' = R + bo_prev * 2 sigmoid(inj_prev / hc)   （apply 时）
  rs[c] = rsqrt(mean(R'[c]^2) + eps)
  xn = R' * w_norm * rs
  lo[k] = silu((w_down[k] · xn) / hc)
  inject[c] = w_inject[c] · xn
fused_gr_up:
  R <- R'（本 block 的列）
  mixed[d] = mean_c xn[c,d] * sigmoid(w_up[c*H+d] · lo)
```

它还支持：

- `n_tok = 1..8` 的 multi read：权重只读一遍；
- persistent 变体（80 resident blocks，两次 grid barrier）；
- Q8_0 权重变体 + Q8 activation image；
- 多 token 的 bitwise 单 token 等价检查。

对我们的意义：

```text
我们的 HyperConnection::mix / combine 目前是：
  4×narrow + 4×rmsnorm + 4×matmul + 3×add + scale + silu
  + matmul_up + 4×narrow + 4×sigmoid + 4×mul + 3×add + scale
  + 4×matmul(inject) + 4×sigmoid + 4×scale + 4×headgate
  + 4×mul + 4×add
```

按 40 层 × 2 个 HC 计，这是每步几千个 elementwise node。Strata 的
`fused_gr_down` / `fused_gr_up` / `gr_write` 正是我们缺的那一层。

几何差异：

| | Strata | owl Qwen4 |
|---|---|---|
| H | 2560 | 2048 |
| HC | 4 | 4 |
| hc_lr | 320 | 256 |
| 权重 | BF16 | F16 |
| 激活 | F32/BF16 契约 | F16 |

**借的是几何与融合边界，不是常量。**

**已落地（2026-12-06）**：先搬了 inject 段，新增
`crates/kernels/cu/elems/hc_inject_f16.cu`（`owl_hc_inject_f16`）：

```text
旧：4×matmul + 4×scale + 4×sigmoid + 4×scale + 4×headgate
新：1 发 → out [HC,T,H]，再按 stream 做 zero-copy slice_view
```

溯源头写在 `.cu` 文件里；`THIRD_PARTY.md` §3 已登记。
full graph gen=32 实测约 **20.9 → 19.0–19.2ms/step**。
下一步才是完整的 `fused_gr_down` / `fused_gr_up`。

### 3.2 `native_router.cu`：top-k 融合与 resident plan

路径：

```text
engine/include/strata/kernels/native_router.hpp
engine/src/kernels/cuda/native_router.cu
```

Qwen4 形状：

```text
route_topk<256, 8>
  一个 warp 处理一个 token
  8 个 token / block
  softmax(256) + stable top-8 + renormalize
```

qwen4-opt 变体：

```text
route_topk_logits
  先 top-8（logits 上做）
  再只对 8 个 selected logits 做 softmax
  8 次 expf 而不是 256 次
  专家选择与 route_topk 相同，权重在 fp32 舍入内
```

还有：

```text
resident_plan / resident_hits_plan
  router + all-resident plan 单核融合
  entry 的 dst/tok/order 在设备端生成
```

对我们的意义：

我们目前是：

```text
owl_matmul_nt_f32(router)
owl_moe_router_f32
owl_moe_offsets_f32
owl_moe_dispatch_f32
owl_moe_paged_plan_f32
```

至少可以把 **router top-k + offsets + plan** 收成一个核；paged 档的 plan
本来就在设备端，收益更直接。

### 3.3 `native_moe.cu`：combine + shared gate 融合

路径：

```text
engine/include/strata/kernels/native_moe.hpp
engine/src/kernels/cuda/native_moe.cu
```

它把 MoE 收尾做成：

```text
native_moe_combine_multi
native_moe_combine_multi_hits        # hit-add 与 combine 融合
native_moe_combine_multi_hits_gated  # shared expert 的 sigmoid gate 也在这里
```

`combine_k10_vec4` 用 `float4` 读 parts / shared / output；
`hits` 变体用共享 `hit_mask` 做 per-row 加速；`gated` 变体把
`sigmoid(shared_gate)` 直接折进 combine。

我们的对应链：

```text
owl_moe_paged_combine_f16
+ HeadGateExpand
+ GateMul
+ Add
```

可以合成一个 `combine + shared_gate` 核，减少 2–3 发/层。

### 3.4 `s2_expert_grouped.cu` / `verify_kernels.cu`：paged experts 的 page-in 与 grouped 执行

路径：

```text
engine/include/strata/kernels/s2_expert_grouped.hpp
engine/src/kernels/cuda/s2_expert_grouped.cu
engine/include/strata/kernels/verify_kernels.hpp
engine/src/kernels/cuda/verify_kernels.cu
```

Strata 的设计目标和我们 paged experts 很像：

```text
resident hits + CPU misses
每层 4 发，而不是每 expert 一发
page_in 用 16B coalesced load，按容量 cap 搬
resident_plan 在设备端生成
route_tail_renorm 在设备端处理 miss 的 tail
```

`verify_kernels.hpp` 里的 page-in 语义：

```text
dst + k * blob_bytes，16B coalesced load
按 capacity 申请一段连续 destination
```

我们 paged 目前是：

```text
plan
copy (per expert / 6 段)
slot_ids
offsets
dispatch
gather
gemv ×3
unpermute
combine
```

`copy` 是每层 6 段 × CTA 的写法，和 Strata 的“按容量把 miss expert 的 blob
连续 page-in”相比，发射数和地址计算都更多。这个方向可以降低 paged 的
load/step 开销。

### 3.5 其他可看的 Strata 核

| 路径 | 内容 | 对我们的意义 |
|---|---|---|
| `fused_gdn.cu` / `megakernel_gdn.cu` | GDN 多核融合 / persistent | 我们 GDN 每层 6+ 小核 |
| `native_qsa_*.cu` / `qsa_*.cu` | QSA indexer / score / prompt / decode | 和我们 QSA 面直接对应 |
| `ple.cu` / `native_ple_postops.cu` | PLE 的 GPU 半边：key/value、gate、conv、postops | 我们 PLE 目前是 lookup/conv/gate 分核 |
| `pdl.hpp` | Programmatic Dependent Launch | 相邻核间隙 |
| `loop_adapter.cu` | 图循环/持久核适配 | 减少 launch 数 |
| `native_gr_norm.cu` / `native_gr_postops.cu` | HC 的 norm / postops 单核 | HC 融合的中间形态 |

---

## 4. 对照表：我们的算子 → 可借的核

| 我们的面 | 当前实现 | SGLang / Strata 对应 | 借法 |
|---|---|---|---|
| HC mix | `layers/hyper.rs` 一串 elementwise | Strata `fused_gr_down` / `fused_gr_up` | 2–3 核/ HC，warp-per-row + per-stream norm |
| HC combine | `hyper.rs` mul+add | Strata `gr_write` | 1 核/hc，`R + block_out * 2*sigmoid(inj/HC)` |
| PLE gate | `ple/gate_f16` + elementwise | SGLang `fused_qwen4_gate_value/reduce` | 归约 + sqrt/sign/sigmoid + value 广播一核 |
| PLE ngram | `models/src/ple/hash.rs` | SGLang `qwen4_ngram` | 16 head hash 一核 |
| Router | `owl_matmul_nt_f32` + `moe_router` | Strata `route_topk<256,8>` | top-8 + renormalize 一核；可再并 offsets |
| Paged plan | `moe_paged_plan` + offsets/dispatch | Strata `resident_plan` | router + plan 融合 |
| MoE combine | `moe_paged_combine` + shared gate/mul/add | Strata `combine_multi_hits_gated` | combine + shared gate 一核 |
| Paged page-in | `moe_paged_copy` 6 段/层 | Strata `page_in` capacity blob | 连续 blob + 16B，少发射 |
| GDN | 6+ 小核 | Strata `fused_gdn` / `megakernel_gdn` | 先融 postops，再考虑 persistent |
| QSA | `qsa_indexer` / `qsa_sparse` | Strata `native_qsa_*` | 对照 score/indexer 融合 |
| 邻核间隙 | 独立 launch | Strata `pdl.hpp` | 图外/图内 PDL 试验 |

---

## 5. 建议优先级

结合我们当前 full graph 实测（2×3090 Ti，Qwen4，gen=32）：

```text
21.25–21.52 ms/step / 46.5–47 tok/s
```

其中 HC 相关 elementwise 约 **10ms/step（两卡）**，AR 与 GEMM 仍是另外两块。

### P1：fused HC read/write

```text
目标：把 HC 的 ~10ms/step 两卡压到 3–5ms
做法：Strata gr.hpp 的几何
  - 每 stream 一个 norm block
  - warp-per-output-row 做 down/up
  - 一个 mean block
  - combine 折进 write
约束：H=2048/HC=4/LR=256，F16，不是 Strata 的 2560/4/320 BF16
```

### P2：router top-k + offsets + plan

```text
目标：少 2–3 发/层
做法：route_topk 一核；paged 档再并 plan
注意：Qwen4 是 256/8，不是 Flash-Next 的 512/10
```

### P3：MoE combine + shared gate

```text
目标：少 2 发/层
做法：combine + sigmoid(shared_gate) + add 一核
```

### P4：paged page-in

```text
目标：降低 paged load/step 的 copy 发射数
做法：capacity-based 连续 blob + 16B coalesced load
```

### P5：GDN / QSA / PDL

```text
先融 postops；persistent / PDL 作为后续
```

---

## 6. 许可与归属纪律

- **SGLang**：Apache-2.0；Qwen4 gate/ngram 若移植，保留版权头 +
  `THIRD_PARTY.md` §3 行。
- **Strata**：MIT；`fused_gr` / `native_router` / `native_moe` /
  `s2_expert_grouped` 若移植，保留版权头 + `NOTICE` + §3 行。
- 当前状态：**本文只是参考，没有复制代码**；因此只在 §5 登记引用，
  不冒充已落地。
- 不要直接搬 Strata 的常量（2560/4/320、Q2/Q4、BF16 激活契约）；
  我们的是 2048/4/256、FP8/F16、F16 激活。
- 任何“看起来像”的上游语义（router 公式、RMSNorm 归约、rope 布局）
  也按现有 `THIRD_PARTY.md` §5 的 referenced-upstream 处理。

---

## 7. 参考路径

> 完整“参考算子名单”（SGLang / Strata，含每个算子的参考点）见
> [`THIRD_PARTY.md`](../../../THIRD_PARTY.md) §5.1；下面是按主题的路径索引。

```text
外部存档 SGLang:
  python/sglang/kernels/ops/elementwise/qwen4_gate.py
  python/sglang/kernels/ops/embeddings/qwen4_ngram.py
  python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py

外部存档 Strata:
  engine/include/strata/kernels/gr.hpp
  engine/include/strata/kernels/fused_gr.hpp
  engine/src/kernels/cuda/fused_gr.cu
  engine/include/strata/kernels/native_router.hpp
  engine/src/kernels/cuda/native_router.cu
  engine/include/strata/kernels/native_moe.hpp
  engine/src/kernels/cuda/native_moe.cu
  engine/include/strata/kernels/s2_expert_grouped.hpp
  engine/src/kernels/cuda/s2_expert_grouped.cu
  engine/include/strata/kernels/verify_kernels.hpp
  engine/src/kernels/cuda/verify_kernels.cu
  engine/include/strata/kernels/fused_gdn.hpp
  engine/src/kernels/cuda/fused_gdn.cu
  engine/include/strata/kernels/pdl.hpp
```

我们的对应面：

```text
crates/models/src/layers/hyper.rs
crates/models/src/layers/moe.rs
crates/models/src/layers/moe/paged.rs
crates/kernels/cu/elems/moe_paged.cu
crates/kernels/cu/elems/moe_router.cu
crates/kernels/cu/elems/gemv_f8w_f16.cu
crates/kernels/cu/attn/qsa_*
crates/kernels/cu/ple/*
crates/kernels/cu/gdn/*
```
