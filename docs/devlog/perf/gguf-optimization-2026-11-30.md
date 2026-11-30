# GGUF 单卡/双卡性能优化（2026-11-30）

> 基线：`main@fc3e61d6` + profile 修复（GGUF schema / capture slab 80）。
> 单卡 = 3090 Ti；双卡 = 2×3090 Ti TP2。
> 口径：`llm_speedtest`。A/B 先跑 spec-off 裸 decode，再跑 spec-on；
> spec-on 必须同 prompt / 同 nonce / greedy 才可判，避免 AL 噪声。

## 1. 最终结论

| 路径 | 结论 |
|---|---|
| 单卡 IQ4 KV | **保持 INT8**。裸 decode 与 FP8 同速；INT8 在 32k/64k 略快；只多 1152B/token（两张 scale），远小于 FP8+shadow |
| 单卡 IQ3 | 保持 FP8；decode 122.4 / prefill 1432.6，无更快同配置 |
| TP2 IQ4 | **`tp_vocab_split=true`**：decode 138.24 → 181.73（+31.5%），prefill 不变 |
| TP2 IQ3 | FP8 + **`tp_vocab_split=true`**：decode 146.63 → 191.77（+30.8%），prefill 不变 |
| MTP | d7 70.06 / d5 70.48 / d3 65.74；adaptive 仅长 ctx 有益（32k +4.4%）；adaptive boot 两处硬 bug 已修 |

**勘误**：本轮早先测得“单卡 IQ4 FP8 比 INT8 +7%”是 **AL 噪声**，
不是 KV 核差异；第二次 nonce 方向反转，已撤回，不据此切档。

> **2026-11-30 晚后续（长上下文复测）**：113.5k 固定 128 输出的 IQ4 A/B 中，
> FP8 AL 3.205→4.133、decode 61.2→84.6 t/s；短上下文的 AL 噪声结论不变，
> 但**长上下文 FP8 需按新证据重评**。见 `gguf-kvmem-optimization-2026-11-30.md` §9.5。

## 2. 单卡 INT8 vs FP8：裸吞吐

### 2.1 spec-off 裸 decode（同 prompt，greedy）

| 长度 | INT8 decode | FP8 decode | INT8 prefill | FP8 prefill |
|---:|---:|---:|---:|---:|
| 512 | **37.41** | 37.14 | **1296.3** | 1297.3 |
| 2048 | 38.28 | 38.20 | 1479.3 | 1480.3 |
| 8192 | 37.62–38.04 | 37.46–38.09 | 1559.7–1592.2 | 1550.5–1607.2 |
| 32768 | **36.61** | 36.22 | **1495.6** | 1478.4 |
| 65536 | **34.84** | 34.62 | **1341.6** | 1308.0 |

⇒ **INT8 与 FP8 的裸 decode 同速（512 还略快 0.7%），长 ctx 反而略好**。KV 核没有回归。

### 2.2 spec-on：差的是 AL，不是轮时间

同 nonce、greedy、2048/8192：

| KV | AL | round p50 | verify p50 | finish p50 | decode |
|---|---:|---:|---:|---:|---:|
| INT8（nonce A） | 3.51 | 44.68ms | 39.41ms | 5.15ms | 105.9 |
| FP8（nonce A） | 5.16 | 44.42ms | 38.90ms | 5.25ms | 133.3 |
| INT8（nonce B） | 5.23 | — | — | — | 130.7 |
| FP8（nonce B） | 4.68 | — | — | — | 121.0 |

两个 nonce 方向相反，round/verify/finish 基本同值 ⇒ **std 差值来自草稿接受率波动**，
不能归因于 INT8 KV 核。INT8 路径的 `QuantInt8QkF16 + K0/V append + PTH split + reduce`
在该形状下没有形成可见固定税。

### 2.3 空间账

```text
FP8 无 shadow: 32768 B/token
INT8        : 33920 B/token   (+1152 B/token)
  = 16 层 × (hkv=4 × 8 × 2B Kscale + hkv=4 × 2B Vscale)
FP8 + shadow: 更大（F16 shadow 另计）
```

⇒ INT8 符合“综合档”：比 FP8 无 shadow 稍费，但比 FP8+shadow 省；
裸性能同速、长 ctx 略优。

### 2.4 质量

- FP8 单卡 IQ4：1k/8k needle 均 RETRIEVED（作为对照臂）。
- INT8 是当前 profile 默认；沿用既有 1k/8k/长 ctx 质量门。
- 若后续要复测 INT8 在 speculative 下的 AL，应固定 greedy + 多 nonce，
  不能拿单次 std 的 decode 差异当结论。

### 2.5 算子级归因（CUPTI，decode-only）

单 3090 Ti / IQ4_XS / INT8 / DFlash d7，128 prompt + 128 output，
`probes.perf_level=gpu`，`/debug/perf/epoch/json/gpu.kern`：

| kernel | 次数 | GPU 总时 | 占比 |
|---|---:|---:|---:|
| `owl_mmq2_iq4xs_j16` | 4096 | 265.7ms | 27.5% |
| `owl_mmq2_iq3s_j16` | 1012 | 118.6ms | 12.3% |
| `owl_mmq2_q5k_j16` | 1144 | 116.1ms | 12.0% |
| `owl_gdn_recurrence_varlen_gqa_f16` | 2160 | 86.7ms | 9.0% |
| `owl_mmq2_q4k_j16` | 1210 | 55.9ms | 5.8% |
| `owl_int8_decode_pth4_pc_split` | 352 | 4.40ms | 0.46% |
| `owl_int8_decode_reduce` | 352 | 1.60ms | 0.17% |
| `owl_v_append_int8_paged`（修前） | 2816 | 4.57ms | 0.47% |
| `owl_reshape_and_cache_int8_k_only` | 352 | 1.34ms | 0.14% |
| `owl_quant_int8_qk_f16` | 352 | 1.32ms | 0.14% |

INT8 KV 全链（PTH4 + reduce + V append + K/V writer + Q quant）≈ **13.2ms**
/ 964ms ≈ **1.4%**。真正的大头是 GGUF MMQ2 GEMV/MLP（约 60%+）。
⇒ **继续优化 INT8 KV attention 本身，e2e 空间 <1%；要提速应打 MMQ2 small-m 或 AL。**

### 2.6 发现并修掉一个陈旧串行点：V append 逐 token launch

`paged_verify_int8_output` 里 V append 仍按旧 b16 页内 RMW 语义
`for t in 0..tokens` 串行发射；但 2026-11-04 起 V 已是 token-major
`[slot, Hkv, D]`，`owl_v_append_int8_paged` 原生支持 `T>1`，每个
(token, kv_head) 写自己的 slot，无 RMW。

修法：

- verify 一次发射覆盖全部 `tokens`：2816 → **352** 次/128 tok；
- `owl_v_append_int8_paged` 的驱动几何从旧 `grid=(T,Hkv,4)`、block=64
  改为 `grid=(T,Hkv,1)`、block=32（核只读 blockIdx.x/y 且只用前 32 线程，
  旧 z=4 是冗余 block）；
- `int8_pipeline_probe::v_append_token_major_matches_host` 扩成 T=4 /
  多 slot，host 参考按 half scale 对拍（原测试把 half scale 当 f32 读，
  本身是坏的，一并修）。

实测：

```text
VAppend GPU: 4.57ms -> 0.60ms / 128 tok
启动次数:    2816 -> 352
```

e2e decode 119.6–119.9 t/s，落在噪声内（节省 ~4ms/1s ≈ 0.4%）；
1k/8k needle 仍 RETRIEVED，greedy `2+2` 正常 stop。
收益小是因为 INT8 KV 本身只占 1.4%；但这是该路径唯一明确的代码级浪费，
已清掉。

## 3. 单卡 IQ3

`qwen38_27b-gguf-iq3_3090.toml` 保持 FP8：

```text
std 五点三轮：decode 122.39 / prefill 1432.59，15/15
```

IQ3 的卖点是 12GB 权重 / 224k 上下文，不是吞吐；单卡 IQ4 INT8 的
decode ~122 与其同级，但 prefill 更高、质量更好。

## 4. TP2：`tp_vocab_split` 是主杠杆

### 4.1 IQ4（INT8，std 五点三轮）

| 配置 | decode avg | prefill avg |
|---|---:|---:|
| `tp_vocab_split=false` | 138.24 | 2189.52 |
| **`tp_vocab_split=true`** | **181.73** | 2184.79 |

AL 约 5.30（同 nonce / 同 61 轮），收益来自 lm_head 半表分片，不是 AL。
逐点 decode（split=true）：
512 `110/237/111`、1024 `94/183/84`、2048 `207/243/235`、
4096 `217/218/191`、8192 `187/212/198`。

### 4.2 IQ3（FP8，std 五点三轮）

| 配置 | decode avg | prefill avg |
|---|---:|---:|
| `tp_vocab_split=false` | 146.63 | 2142.94 |
| **`tp_vocab_split=true`** | **191.77** | 2139.66 |

逐点 decode（split=true）：
512 `227/225/232`、1024 `230/222/225`、2048 `222/140/210`、
4096 `199/186/195`、8192 `82/86/195`。
**8192 两次掉到 81–86 t/s**，与 IQ3 3-bit 长上下文 AL 波动一致；
长上下文稳定优先 IQ4。

### 4.3 DFlash 复核（2026-11-30，V append 融合后）

| 路径 | decode | prefill | AL |
|---|---:|---:|---:|
| 单卡 IQ4 / d7 / INT8 | 120.28 | 1487.5 | 5.65 |
| TP2 IQ4 / d7 / vocab split | **184.11** | 2183.2 | 3.97 |
| TP2 IQ4 / d5 / vocab split | 152.21 | 2181.3 | 3.21 |

- TP2 d5 明显低于 d7（152.2 vs 184.1），**d7 必须保留**；
- 单卡与历史 121.67 同噪声带；TP2 比历史 181.73 +1.3%；
- DFlash 的 verify 是 target 权重带宽墙（单卡 ~44.6ms/轮），
  propose 只有 ~4.9ms、finish ~9.2ms；depth 已到结构上限 7，
  AL 单卡 5.6–7.7 / TP2 ~4–5。
- 继续提 DFlash 只能打 target GEMM/带宽或并发；draft 参数已接近上限。

### 4.4 质量/停止门

TP2 IQ4 + vocab split：1k needle `RETRIEVED`；greedy `2+2` 正常
`finish_reason=stop`。TP2 IQ3 同样 greedy stop，未复现历史“半表相同 ⇒ 永不 EOS”。

## 5. MTP 专项

### 5.1 算子账（CUPTI，128 prompt / 128 output）

MTP d7（IQ4_XS / INT8 / 单 3090）GPU 总时 **1508ms**，DFlash 同形 ~1043ms；
MTP 多出的 ~465ms 基本就是 propose 链。

| 段 | p50 |
|---|---:|
| round | 59.5ms |
| verify | 41.8ms |
| propose | 15.6ms（其中 `spec.propose.read` 11.5ms = 等 7 步图跑完） |
| finish | 16.5ms（含 propose；MTP 的 propose 在 fold 之后） |

INT8 KV 在 MTP 里仍只占 ~0.4%（pth4 5.6ms / reduce 2.2ms / writer ~2ms）。
大头是 MTP 的 7 步链：每步一个 MTP decoder layer + 共享 Q6K `output.weight`
GEMV，连续 7 次，属于权重带宽/串行链成本。

### 5.2 depth A/B（std 五点三轮，同 nonce）

| depth | decode avg | AL | 备注 |
|---:|---:|---:|---|
| 7 | 70.06 | 3.28 | 基准 |
| 5 | **70.48** | 2.92 | +0.6%，噪声内 |
| 3 | 65.74 | 2.24 | 明显低 |
| adaptive d7/d3（switch 4k） | 67.59 | 2.70 | std 更差 |
| adaptive d7/d3 @32k | **69.16** | — | 同 nonce d7 66.23 ⇒ **+4.4%** |

⇒ MTP depth 在 std 上不是有效杠杆；adaptive 只在长上下文（≥32k）有正收益。
MTP 仍显著低于 DFlash（~130 t/s），原因是 7 步 propose 串行链 + 低 AL，
不是 KV。

### 5.3 adaptive MTP 修复（2026-11-30）

adaptive 之前**无法 boot**，两个硬 bug：

1. `graph_fleet::plan_verify` 非 batch 直接拿 `verify_attn_v2_scratch()`
   （seqs=最大 depth），d3 时 `seqs=8 != tokens=4` 被模型门拒；
   改为 `prefix(rows)`（与批 verify 同律）。
2. fold 已改成“单图覆盖全部 rows”，但 adaptive 校验仍要求
   `fold.len() == depth`；d3 时 1/3 硬拒。改为 `fold.len() == 1`。

修复后 adaptive d7/d3 正常 boot、std 15/15、d3/d7 计数正常。

### 5.4 已知问题

- MTP `max_context_length=147456` + 65536 prompt 触发 **prefill 边界降级**
  （0 token，TTFT 46s），需另案；32k 正常。
- MTP propose 的 7 步链是串行带宽墙；要再快需要 draft 头量化/更小 head
  或降低 depth，不能靠 KV 核。

## 6. 负结果（不要再走）

| 试验 | 结果 |
|---|---|
| TP2 FP8 KV | 3 点 decode 147.64 vs INT8 150.24；8192 `118.9` vs `136.5` ⇒ 单卡 FP8 不搬到 TP2 |
| single `prefill_chunk=4096` | 172k 装不下；降 131k 后 prefill 1473 仍无收益 |
| single `prefill_chunk=3072` | 172k 装不下；FP8 下 boot 后 4096/8192 prompt **边界降级**（0 token） |
| TP2 `prefill_chunk=4096` | 4096/8192 prompt **边界降级**（0 token） |
| TP2 `prefill_chunk=3072` | 可 boot，但 prefill/decode 与 2048 持平 |
| TP2 `spec.depth=5` | AL 4.05 / decode 129.99，低于 d7 的 150.24（3 点） |
| TP2 `tp_ar_f8=false` | prefill 1816 vs 2270、decode 126 vs 150；AL 不变，回退 |
| single `gguf_mmvq_l2_mib=0/16` | decode 111.5/114.2，均不高于默认 4（114.2 同值） |
| single `gguf_tile=false` | decode 114.0，无收益 |
| single `gguf_mmq2=false` | decode 41.6 / prefill 941，灾难性回退；MMQ2 必须开 |
| MTP `mtp_window=4032 / sink=0 / min_ctx=4096` | AL 1.71、decode 51.4、8192 25.9 ⇒ 窗口丢上下文，NO-GO；全历史保留 |

## 7. 落地

- **INT8 verify V append 融合**：`crates/models/src/layers/attention.rs` 一次发射
  覆盖全部 tokens；`crates/kernels/src/driver.rs` 改 `grid=(T,Hkv,1)` / block=32；
  `int8_pipeline_probe` 的 T=4 多 slot 对拍已绿。

- `profiles/qwen38_27b-gguf_3090.toml`：**保持 `parts/pool/int8.toml`**；
  头注写入 spec-off 同速、长 ctx 略优、空间 +1152B/token 与 AL 噪声勘误。
- `profiles/qwen38_27b-gguf-iq3_3090.toml`：保持 FP8 + capture slab 80。
- TP2 本地档（ignored）：
  - `profiles/.local/qwen38_27b-gguf-iq4-tp2-d7.local.toml`
  - `profiles/.local/qwen38_27b-gguf-iq3-tp2-d7.local.toml`
  均设 `tp_vocab_split = true`、`tp_draft = true`、`capture_slab_mb = 80`。
- 不新增公共入口档；入口面仍保持五个。
- `tp_vocab_split=true` 已存在于 `profiles/qwen38_27b-3080_tp2.toml` 的 AWQ 档，
  本次把同一结论落到 GGUF 本地 TP2 档。
