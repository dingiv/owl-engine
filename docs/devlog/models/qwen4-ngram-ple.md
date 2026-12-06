# Qwen4 N-gram Embedding (PLE): reference port and pre-implementation plan

> Status: **P0/P1 complete (2026-11-12); P2/P3 complete (2026-11-15); P4 next**.
> Scope of this round: the **N-gram/PLE module only**, config-gated and inert by
> default. QSA / gated residual (hyper-connections) / MoE are a separate track.
>
> Sources (public, checked 2026-11-12):
> - `Qwen/Qwen3.8-Flash-Next` model card + `config.json` + `tech_report.pdf`
>   (HF; the open-weight preview of the Qwen4 architecture).
> - vLLM `vllm/models/qwen4_exp/` (`ngram_embedding.py`, `ple_layer.py`,
>   `common/ops/ple.py`) and `docs/features/engram.md`.
> - Leaked Qwen4-27B dense shape (Intel XPU kernel PR + NInfer design notes,
>   summarized by the Xolotl `docs/QWEN4.md`); **not official**.

---

## 0. One-page verdict

The public Qwen4 architecture preview adds **one N-gram embedding layer**
(a.k.a. PLE in the Qwen4Exp code path) to a GDN + QSA + gated-residual
backbone. It is **not** a replacement for attention; it is a conditional-memory
side channel:

- layer placement: `ple_layer_ids = [2]` (1-based) — one layer, before the
  second decoder block;
- table: 16 hash heads × ~20M prime-bucketed rows × 160 dims
  = **320,001,536 rows / 51.2B params** (BF16 in the official checkpoint);
- lookup: token-suffix n-grams (bigram + trigram) → 16 rows → concat to 2560;
- fusion: `kv_proj` → per-branch gated value + dilated depthwise short conv;
  the output is added to the multi-stream (hyper-connection) residual state.

**Caveat on 27B**: the official model card's `Qwen3.8-27B` row has no N-gram
params, and the leaked `Qwen4-27B` dense config says `PLE = none`
(64 layers: GDN×3 + QSA, 4 hyper-connection streams, MTP). If the 27B release
does include PLE, it will be visible in `config.json` (`ple_layer_ids`); the
module below is config-gated, so it stays inert until then.

Hardware math for our box (123 GB RAM, ~89 GB available):

| table format | size | verdict |
|---|---:|---|
| BF16 (official) | 102.4 GB | does not fit pinned host |
| FP8 E4M3 | 51.2 GB | fits, tight |
| NVFP4 / MXFP4 | 25.6 GB | comfortable |

Therefore the pre-implementation targets **FP8 first** (P2), with NVFP4 as a
second storage format. The official BF16 checkpoint must be streamed and
quantized on load (or disk-offloaded); it cannot be held as-is.

---

## 1. Algorithm (exact, from vLLM)

### 1.1 n-gram ids

For a token at position `t`, with `N = ngram_size` (3) and `HpN =
heads_per_ngram` (8), there are `(N-1)*HpN = 16` heads. Order `n ∈ {2, 3}`
uses the current token and `n-1` predecessors:

```text
mixed_n = XOR_{s=0..n-1} source(t-s) * multiplier[s]
id[g]   = offset[g] + mixed_n mod prime_size[g]
```

- `multiplier[s] = 2 * (splitmix64(seed + 10007*dense_layer_id
  + GAMMA*(s+1)) mod half_bound) + 1`, with
  `half_bound = max(1, ((2^63-1)/vocab) / 2)`;
- `prime_size` / `offset`: head `g` gets the `(g+1)`-th prime strictly greater
  than `ngram_vocab_size_base - 1`; offsets are contiguous from 0;
- **EOS segmentation**: if the current token is EOS, or a predecessor is EOS,
  that and all older positions are filled with `eos_token_id`; n-grams never
  cross an EOS boundary;
- integer semantics: PyTorch int64 multiplication wraps (two's complement);
  `torch.remainder` is floored → `i64::wrapping_mul` + `i64::rem_euclid`.

The official `config.json`:

```json
{"ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 20000000,
 "ple_embed_dim": 2560, "ple_layer_ids": [2], "ple_conv_kernel_size": 4,
 "hc_count": 4, "hidden_size": 2560, "eos_token_id": 248044,
 "split_ngram_parts": 128, "make_ngram_vocab_size_divisible_by": 128}
```

This yields 16 heads × 160 = 2560, total rows 320,001,446, padded to
320,001,536 (128 shards × 2,500,012 rows) — exactly the checkpoint layout.

### 1.2 Fusion

```text
emb   = concat(lookup(id[0..16]))             # [T, 2560]
key   = key_proj(emb)                         # [T, hc_count*H] = [T, 10240]
value = value_proj(emb)                       # [T, H]          = [T, 2560]

for each branch c:
    d       = <RMSNorm(key_c), RMSNorm(hidden_c)> / sqrt(H)
    g       = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
    gated_c = g * value
    conv_in = RMSNorm(gated_c)                # per-branch, (1+w)

conv_out = SiLU(depthwise_conv(conv_in))      # K=4, dilation=ngram_size=3
out      = hidden + gated + conv_out           # hidden = outer residual
```

- RMSNorm is zero-centered: `x * rsqrt(mean(x²)+eps) * (1+w)`;
- the short conv is depthwise with a cross-step state of
  `(K-1)*dilation = 9` values per channel; decode reads state taps
  `0, 3, 6` and the current token at tap 9; prefill works per chunk and
  writes back the last 9 inputs;
- speculative decoding must roll the conv state back to the last accepted
  token (vLLM's `slot_off`); this is a P3 gate.

### 1.3 Checkpoint layout

`model.safetensors.index.json` (Qwen3.8-Flash-Next) shows one PLE layer at
`model.language_model.layers.1.ple` (0-based decoder index 1):

```text
ple.key_proj.weight                      BF16 [10240, 2560]
ple.value_proj.weight                    BF16 [2560, 2560]
ple.norm_key.weight                      BF16 [10240]
ple.norm_query.weight                    BF16 [10240]
ple.norm_conv.weight                     BF16 [10240]
ple.conv1d.weight                        BF16 [10240, 1, 4]
ple.ple_embedding.layer_multipliers      I64  [3]
ple.ple_embedding.ngram_heads_vocab_sizes I64 [16]
ple.ple_embedding.ngram_heads_offsets    I64 [16]
ple.ple_embedding.ngram_embedding.shard_<i>.weight
                                         BF16 [2,500,012, 160] × 128
```

`key_proj` + `value_proj` are fused by vLLM into `kv_proj` with output sizes
`[10240, 2560]`; `key` is branch-major (`[T, hc*H]`).

---

## 2. owl mapping

### 2.1 Existing assets we can reuse

| need | owl asset |
|---|---|
| pinned host-mapped allocation visible to both devices | `DeviceClient::host_alloc` (`crates/backends/cuda/src/state.rs`, `HostMapped{MAPPED|PORTABLE}` + device alias) |
| graph capture with fixed-shape buffers | `crates/engine/src/graph`, `graph_plan` |
| TP2 collectives | `crates/engine/src/parallel/tp.rs` |
| FP8 KV / FP8 arithmetic | `crates/kernels` fp8 family, `Dtype::F8E4M3` |
| host/disk tier accounting | `crates/store`, `memory/store.md` |

### 2.2 New surface (P0/P1)

```text
crates/models/src/ple/
  mod.rs      module map + reference semantics
  config.rs   PleCfg::from_text_config (strict shape validation)
  hash.rs     splitmix64 / primes / multipliers / layout / ngram_ids
  fp8.rs      E4M3FN encode/decode + per-tensor quantization
  table.rs    PleTable (FP8 host table) + lookup
  math.rs     ple_gate + DilatedConvState
crates/models/tests/fixtures/ple_golden.json         synthetic golden vectors
crates/models/tests/fixtures/ple_flash_next_hash.json official checkpoint hash buffers
tools/ple_golden.py   Python port used to generate the golden vectors
```

P2 adds (2026-11-15):

```text
crates/kernels/cu/ple/lookup_fp8.cu        owl_ple_lookup_fp8(ids, table, n_ids, dim, scale, out)
crates/kernels/src/ops/ple.rs              KernelSpec 声明(单一 static 提升点 + 签名互证单测)
crates/kernels/src/client/ple.rs           PleLookupCall builder / parse / 事实校验
crates/engine/src/mem/ple_host.rs          PleHostTable(host_alloc + 行流式写 + release)
crates/engine/tests/ple_lookup_gate.rs     G1 逐位对拍 / G2 账 / G3 零显存 / G4 51.2 GB
```

P3 adds (2026-11-15):

```text
crates/kernels/cu/ple/gate_f16.cu          owl_ple_gate_f16(门控 + 双 RMSNorm,f16 入/出)
crates/kernels/cu/ple/conv_f16.cu          owl_ple_conv_{prefill,step}_f16(dilated depthwise + SiLU)
crates/kernels/src/ops/ple.rs              +3 声明(签名互证 / 状态 f32 面单测)
crates/kernels/src/client/ple.rs           PleGateCall / PleConvCall(几何取 driver::ple 单源)
crates/kernels/src/driver.rs               `ple.{gate,conv_prefill,conv_step}` 选核臂
crates/models/src/layers/ple.rs            PleLayer 容器(weights + forward/forward_step + Loadable)
crates/models/src/reference.rs             gate/conv 的 CPU 参考臂 + **SliceView offset 修复**
crates/engine/tests/ple_p3_gate.rs         G1 gate 对拍 / G2 conv 对拍 / G3 prefill≡stepwise / G4 确定性
crates/shared/src/config/mod.rs            `[ple]`(enabled / table)+ validate + 单测
crates/engine/src/{loader,engine}.rs       开关 × 检查点事实对账(三态)+ 旋钮搬运
```

The golden vectors are generated from the same Python port and cover:

- multipliers, prime sizes/offsets, total/padded rows (Flash-Next shape);
- id cases: basic / EOS in current / EOS in context / two requests /
  all-EOS context / EOS at first token;
- gate: 3 tokens × 2 branches, `H=4`;
- conv: `C=8, K=4, dilation=3, T=5`, including state after the chunk.

### 2.3 Not in this round

- **QSA** (micro-block sparse attention + indexer) and **gated residual /
  hyper-connections** — needed for a real Qwen4-27B dense, separate track;
- **MoE** (needed for a Flash-Next-style model);
- ETP sharding of the table across TP ranks (P4);
- loader wiring for the 128 BF16 shards (P4);
- spec rollback of the short-conv state (P3).

### 2.4 P1 result (2026-11-12)

`cargo test -p owl-models --lib ple::` → **22/22 green** (CPU only; no GPU, no
weights). Covered: config shape validation, splitmix64/prime/multiplier
derivation, Flash-Next padded-row math (320,001,536 = 128 × 2,500,012),
bit-exact n-gram ids (6 EOS/request cases), FP8 E4M3FN encode/decode and
per-tensor quantization, table lookup, gate, dilated conv, prefill == stepwise,
and **official-checkpoint buffer parity**: the three I64 buffers fetched from
`Qwen/Qwen3.8-Flash-Next` via HTTP Range (`layer_multipliers`,
`ngram_heads_vocab_sizes`, `ngram_heads_offsets`) match the synthesized layout
bit-for-bit.

The golden gate caught three port errors that would otherwise have shipped as
silent "runs but AL is low":

1. a current-token EOS must **not** reset its own predecessors (only a
   predecessor EOS truncates older positions);
2. the prefill conv tap index is `h - state_len`, not `j + h - state_len`;
3. E4M3FN `exp=15` is a valid finite binade (256..448); only `exp>15`
   saturates to 448.

### 2.5 P2 result (2026-11-15)

**形态**:一块 `cudaHostAlloc(MAPPED|PORTABLE)` 的 pinned host 段装 FP8 表,
查表核直接按设备别名(UVA)读 host 内存,**零 H2D 拷贝、零设备显存**;
一个核完成 "ids → 行 → E4M3FN 解码 → × scale → f16"(不做两段 staging ——
与 §3.1 原设计的偏离见下)。

实测(3080 20G,`sm_86`,debug 构建):

```text
[ple-G1] 表 512×160 = 81920B;scale = 2.232143e0
[ple-G2] host 账 = 81920B / 1 映射 ✓
[ple-G3] vram.live 不变 = 0B ✓
[ple-G1] 8 ids × 160 维逐位一致 ✓(含重复 id 与末行)
[ple-G2] 释放后 host 账归零 ✓
[ple-G4] 分配 47.68 GiB 用时 28.3s
[ple-G4] host 账 = 47.68 GiB / 1 映射 ✓
[ple-G4] 释放后归零 ✓
[ple-G5] 双卡 UVA 直读同一 host 段:两 rank 与 CPU 逐位一致 ✓(3080 对,2.1s)
[ple-G5] 两 rank host 账归零 ✓
```

要点:

- **逐位一致**:核内 `__nv_cvt_fp8_to_halfraw(_, __NV_E4M3)` 与 host
  `models::ple::fp8` 同语义;E4M3 值在 f16 里可精确表示,`f32 × scale` 与
  `__float2half_rn` 与 Rust `half::f16::from_f32` 同为 RNE ⇒ 0 ULP 差异;
- **51.2 GB 可行**:官方形状 320,001,536 × 160 = 47.68 GiB(十进制 51.2 GB)
  单段分配 28.3 s 通过;**本机 `ulimit -l` 只有 8 MiB,但 `cuMemHostAlloc`
  不受该限制**(驱动自管锁页)—— 早前注释里"锁页内存耗尽?检查 ulimit -l"
  只在异常路径上成立,不作为容量预算;
- **收益面**:host 段不进 `vram.live`(G3 硬断言),即 PLE 表对 24G/20G 卡的
  显存预算**零成本**;代价是查表流量走 PCIe(host→GPU 读),
  P3 接线后用真机 AL/吞吐读数定档;
- **AOT 资产**:`.cu` 经 build.rs 的 `const SRC` 扫描自动进 cubin 资产清单
  (`cu/ple/lookup_fp8.cu → ple__lookup_fp8.fatbin`),零运行期 NVRTC;
  声明表 ⇔ `.cu` 签名的互证单测住 `ops/ple.rs`(全量门 `tests/op_tables.rs`
  当前被一条存量 `owl_v_pack_int8_prefill` 的旧账卡红,与本算子无关);
- **双卡共享成立**:rank0 `host_alloc` + rank1 `host_attach` 同一段,两卡
  各自发射查表核、结果都与 CPU 逐位一致(G5)—— `TP 行切分` 留 P3。

### 2.6 P3 result (2026-11-15)

**形态**:`[ple]` 配置门 + 三个 GPU 核(gate / conv prefill / conv step)+
`PleLayer` 层容器(F16 生产 / F32 供 CPU 参考对拍)。**引擎接线未做**(P4)。

实测(3080 20G,`sm_86`,debug):

```text
[ple-G1 hc=1] gate 输出与 CPU 参考一致(worst 相对差 1.98e-4)✓
[ple-G1 hc=4] gate 输出与 CPU 参考一致(worst 相对差 2.85e-4)✓
[ple-G2] prefill 输出 + 状态推进与 CPU 参考一致(worst 1.07e-4)✓
[ple-G3] prefill ≡ stepwise(6 步)逐位一致(输出 + 终态)✓
[ple-G4] 同输入两次发射逐字节一致 ✓
[ple-layer] 5×4 整层 CPU 参考链一致 ✓(emb→kv_proj→gate→conv→残差)
```

配置三态(`[ple] enabled` × 检查点 `ple_layer_ids`)都有机器门:
缺省关放行且不读 PLE 面;开了但检查点没有 = 拒;有但引擎未接线 = 拒
(错误点名层号与 P4)。GGUF/AWQ + `enabled = true` 在 `validate()` 直接拒。

**两处定义性裁决**:

1. **gate 融合、conv 分核**:`g = sigmoid(sign(d)·sqrt(max(|d|,1e-6)))` 需要
   sign/sqrt/max 三个本仓没有的逐元素算子,且归约顺序必须与 host 参考锁定
   ⇒ gate 一个核出 `[T, 2C]`(前半 gated、后半 conv_input);conv 因有跨步
   状态,prefill / step 各一核(状态 f32 原地推进,与 GDN 同律)。
2. **层容器不实现 `Module`**:`Module::forward(xs, ctx)` 装不下 `emb` 与
   `state/slot`;硬塞进 `ForwardCtx` = 提前决定引擎接线形态。P3 暴露
   `PleLayer::forward` / `forward_step` 显式入参;`Module` 接线在 P4 与
   StatePool / 快照 / spec 回滚一起裁决。

**顺手修掉的一处存量 bug**:`crates/models/src/reference.rs` 的
`Op::SliceView` 旧实现**只换形状不切数据**(offset ≠ 0 时静默返回父块) ——
PLE 层门当场把 `conv_input` 读成了 `gated`。现在按 `offset_elems` 真切 +
越界结构化错(任何依赖 slice_view 的 CPU 参考路径都受益)。

**已知边界**:conv 的原地状态推进在 CPU 参考面**不持久化**(`reduce` 是
纯求值;单次求值不受影响),多步状态只由 GPU/引擎路径把关(G3 已锁)。

**与 §3.1 原设计的偏离**:原计划"lookup 写原始字节 → 第二个核反量化",
实际做成**单核融合反量化**(直接输出 f16)。理由:FP8 解码是几个位运算,
融合后省一次 device 写+读与一个核,且输出形状固定、无宿主工作 ⇒ 图捕获
友善;两段式留给 P3 若真出现"多消费者共享 staging"的需求再拆。

---

## 3. Construction plan

| phase | deliverable | gate |
|---|---|---|
| **P0** | golden vectors (`tools/ple_golden.py`) | regenerate == checked-in JSON |
| **P1** | pure-CPU Rust reference (`ple/`) | `cargo test -p owl-models --lib ple` green; ids bit-exact vs golden |
| **P2** | pinned host FP8 table + UVA lookup kernel | ✅ GPU vs CPU per-row parity (0 ULP); `host_mapped_bytes` ledger = 51.2 GB; no device OOM (2026-11-15) |
| **P3** | PLE layer: kv_proj + gate + conv + residual; `hc_count=1/4` | ✅ 层 CPU 参考链一致;gate/conv GPU 对拍(hc=1/4);decode(step)≡ prefill **逐位**;确定性逐字节(2026-11-15)。graph 捕获与 spec 回滚随 P4 |
| **P4** | loader/config: `ple_layer_ids`, 128 shard streaming, BF16→FP8 quantize + optional cache | real checkpoint loads; missing key = structured reject; table rows/shard math checked |
| **P5** | (separate) QSA + HC; MoE | not this round |

### 3.1 P2 design notes (host table)

> 落地形态以 §2.5 为准(单核融合反量化);本节保留原始推演。

- one host allocation, not one per rank: `host_alloc` gives a
  `MAPPED|PORTABLE` segment visible to both GPUs; TP row-sharding is logical
  (rank 0 owns rows `[0, R/2)`, rank 1 owns `[R/2, R)`), and the post-lookup
  all-reduce is the existing TP collective;
- the table is **read-only** after load; lookups are deterministic from token
  ids, so the prefetch can be issued while the preceding layer computes;
- FP8 rows stay packed in host memory; the lookup kernel writes raw bytes to a
  device staging buffer and a decode kernel (or fused copy) multiplies by the
  global scale. This mirrors vLLM's `_lookup_ple_embedding_from_pinned_kernel`
  + `dequantize`;
- graph capture: the staging buffer and ids are fixed-shape graph inputs; the
  host lookup itself runs on a side stream and is joined before the layer,
  exactly like vLLM's `start_prefetch` / `finalize_prefetch`.

### 3.2 P4 design notes (loader)

- the official table is BF16 and 102.4 GB; stream `shard_<i>.weight` in order,
  quantize to FP8 with a **single global scale** (or per-shard scale if we
  choose a different cache format), and write into the pinned segment; never
  materialize the full BF16 table;
- store the quantized table next to the model as an optional cache (like the
  xinfer load cache) so a restart does not re-read 102 GB;
- `layer_multipliers` / `ngram_heads_vocab_sizes` / `ngram_heads_offsets` are
  loaded from the checkpoint and cross-checked against `NgramLayout::synthesize`
  (fail-fast on mismatch);
- missing shape keys reject at load; no silent fallback to BF16 (the budget
  would lie).

---

## 4. Open questions

1. **Does Qwen4-27B actually carry PLE?** Public evidence says no; the module
   is config-gated, so the answer only changes whether we wire it for that
   checkpoint.
2. **FP8 vs NVFP4 table** on sm86: FP8 storage is simple but decode is a
   multiply; NVFP4 halves host traffic but needs E2M1 + E4M3 block scales.
   P2 starts with FP8; NVFP4 is a second arm.
3. **Table sharing across TP ranks**: owl's single-process TP2 can share one
   host copy (vLLM uses per-rank shards). This is a host-memory win; the
   lookup traffic from two GPUs over PCIe must be measured.
4. **Greedy parity**: the PLE layer changes the hidden state, so the existing
   `spec-off` golden texts will change. New golden outputs must be generated
   with PLE on; this is a P4 gate, not a P1 gate.

---

## P4（2026-12-04 深夜，模型侧）

### 做了什么

| 件 | 内容 |
|---|---|
| `layers/ple.rs` | 权重从虚拟融合键 `ple.kv_proj` 改为**checkpoint 原生两键** `ple.key_proj [C,E]` + `ple.value_proj [H,E]`（零装载魔法；FLOPs 相同，多一次发射） |
| `kernels/cu/elems/concat.cu` | 新增 **`owl_concat_cols_f16`**：`n × [T,d] → [T, n·d]`（HC 4 流拼接；与 `concat_rows` 的行栈对偶） |
| `layers/qwen4_ple.rs` | `PleRun{emb,state,slots}` + `inject()`：4 流 → 列栈 → `PleLayer` → 按列窄切回 4 流；形状/精度违约**毒化** |
| `layers/qwen4.rs` | 字段 `ple` / `ple_layer`；`forward_streams_with_ple`；`blockers()` 改成"引擎输入未接"；`Loadable` 把 PLE 键挂到 `layers.{id-1}` 前缀 |

### 语义定谳

- 注入点 = `ple_layer_ids[0] - 1` 号 decoder 层**之后**（官方 1-based `[2]`
  ⇒ 0-based 索引 1；检查点键也正好在 `layers.1.ple.*`）。
- PLE 档**缺 emb/state/slots 必须响亮毒化**（不静默跳注入）。

### 门

```text
layers::qwen4::tests::official_ple_layer_wiring_if_env   （OWL_QWEN4_CONFIG）
  - ple_layer() == Some(1)
  - 6 个键命中：layers.1.ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}.weight
  - inject: 4 流 → 4 流、无 poison
  - forward_streams（不给 PleRun）⇒ 4 流全毒
kernels/tests/concat_cols_probe                          （GPU，逐位）
  T=1 / T=5 × 4 流 × H=32：不等 = 0
```

### 仍缺（引擎侧 P4 尾）

1. **每步 emb**：`engine::mem::ple_host` 的查表核输出 `[T,E]`（n-gram ids →
   UVA host 表）接进 `ForwardCtx`/runner；
2. **conv state**：`[slots, C, (K-1)·D]` f32 入 `StatePool`（按序列槽分配）；
3. **spec 回滚**：拒绝 draft 时 conv state 需回退（D6 卷同处）；
4. 表装载：128 shard 流式（`ple_host` 已有 20.48GB pinned 表实现，缺接线）。

### P4-c：conv 状态入 StatePool（2026-12-04）

```text
engine/src/mem/state.rs
  PleStatePlan { layers, channels(=C), state_len(=(K-1)·D), slots }
  PleStateBank { states: Vec<BlockN> }      // 每层 [slots, C, state_len] f32
  StatePool::attach_ple_state(face, plan)   // boot 后调用（与 attach_qsa 同律）
  StatePool::ple_states() / ple_state_bytes()
```

定谳三条：

1. **槽表与 GDN 同源**：`plan.slots` 必须等于 `PoolGeom.gdn_slots`
   （同一条序列在 GDN recurrence 与 PLE conv 用同一个 slot 号）；
   不同源 = 响亮 `Err`（`check_slots`）。
2. **固定小账**：`layers × slots × C × state_len × 4B`，不进块账、不进 prefix
   快照 —— conv 状态是"序列自己的进行态"，不是可共享前缀（与 QSA ring 同律）。
3. **重复 attach 拒**（与 `attach_qsa` 同一条防呆）。

门：

```text
mem::state::ple_state_tests
  layout/bytes：1 层 × 3 槽 × 8 ch × 9 历史 × 4B = 864B，叶子 [3,8,9] f32
  slots 不同源：Err（报文含 gdn_slots）
  零几何：四种组合全拒
```

剩余：**spec 回滚快照**（拒绝 draft 时 conv 状态要回退，D6 卷）与引擎每步
`emb` 的接线。

### P4-d：boot 装配 + 每步输入面（2026-12-05）

**1. boot 真会装配**（`engine/src/engine.rs` `boot_rank`，池分配后同相位）：

```rust
if let Some(q4) = rm.model.as_any().downcast_ref::<Qwen4Model>() {
    let facts = Qwen4StateFacts { hidden, hc, n_qsa_layers, idx_dim, compress, budget,
                                  ple: q4.ple().map(|p| PleStateFacts { .. }) };
    let extra = qwen4_extra_state(&facts, pool.geom.page, pool.geom.gdn_slots)?;
    attach_qwen4_state(&mut pool, &mut face, extra).await?;   // QSA → PLE
}
```

Qwen35 走不到（downcast 失败 = 不附加）。派生真源 = `mem::state::qwen4_extra_state`
（唯一 config→plan 适配点 `Qwen4StateFacts::from_cfg`）。

**2. 每步输入通道**：`ForwardCtx` 新增

```rust
pub ple: Option<&'a PleRun>,   // emb / state / slots（runner 所有权）
```

`Qwen4Model::forward_streams` 直接读 `ctx.ple` ⇒ 引擎每步填一次，模型的
`Module::forward` / `CausalModel::forward` 全链自动带 PLE；缺输入时在注入点
**毒化**（不静默跳过）。runner `layer_ctx` 已透传。

**3. 门**

```text
mem::qwen4_extra_state_tests    4 passed
  - 官方 config → facts → plans（10 QSA 层 / idx 128 / compress 4 / budget 2048 /
    PLE K=4 D=3 ⇒ 1 层 × 8192 ch × 9 历史 × 8 槽）
  - P0 smoke（enable_ple=false）⇒ 只派生 QSA
  - 非法几何四类全拒
mem::ple_state_tests            3 passed
owl-models lib                  474 passed（5 条既有红）
```

**仍缺（最后一段）**：runner 每步真正**产出** `PleRun`——
n-gram ids（`models::ple::ngram_ids`）→ `PleLookupCall`（host 表）→ `emb`，
再连同 `StatePool::ple_states()` 的层叶子与同源 slot 号塞进 `ctx.ple`。

### P4-e：每步输入产出器（`exec/ple.rs`，2026-12-05）

```rust
PleRuntime { cfg: PleCfg, layout: NgramLayout, table: PleHostTable }
  ::new(cfg, layout, table)      // 三重校验：heads 一致 / 表行 ≥ 布局行 / 表宽 = head_dim
  ::row_ids(tokens, context)     // ngram_ids → 逐条 < table.rows 校验
  ::emb(face, tokens, context)   // 行号 → PleLookupCall（读 pinned host 表）→ [T,E] f16 块
```

两个易错点写进了模块头注：
1. **跨 chunk 上下文**：trigram 需要前 2 个 token ⇒ `context.len() >= ngram_size-1`，
   不足 = `Err`（不静默补零；补零会查错行且不报错）；
2. **行号上界**：核内不查边界（越界读相邻 host 页）⇒ 本层逐条校验。

门（4/4）：

```text
exec::ple::tests
  row_ids_cover_all_heads_and_respect_table   T×heads 条、全部 < 表行
  row_ids_require_full_context                上下文不足 → Err（报文含 context）
  row_ids_stay_below_table_rows               "恰好够"的表：行号全 < rows
  table_too_small_for_layout_is_rejected      表行 < 布局行 → 构造期 Err
```

**接线还差的（引擎侧最后一段）**：
1. 引擎持有一份 `PleRuntime`（由 loader 产出：cfg + `NgramLayout`（checkpoint 的
   multipliers/sizes/offsets）+ `PleHostTable`）；
2. 4 个 `ForwardCtx` 构造点在步首取 token 链（`Ingress::tokens_upto(lo,hi)` +
   前 2 个 context）调 `emb()`，再从 `StatePool::ple_states()` 取层叶子、
   用**与 GDN 同一个** `gdn_slot` 组出 `PleRun`，塞 `ctx.ple = Some(&run)`
   （`run` 要活到 forward 调用结束 —— 先声明再借）。
