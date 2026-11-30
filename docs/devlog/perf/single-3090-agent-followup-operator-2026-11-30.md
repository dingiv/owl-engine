# 单卡 3090 Ti：IQ3 / IQ4 长上下文 Agent 追问与算子归因（2026-11-30）

> **2026-11-30 合并状态**：P0 已随 iq3-262k 的快照修复合入 main。128k 1 槽 5 轮 TTFT 177–243ms、cached≥99.945%；详见 `gguf-main-merge-2026-11-30.md`。


> 场景：单张 RTX 3090 Ti 24G，Qwen3.8-27B GGUF，DFlash2 d7，视觉塔保持开启。
> 一个固定长上下文，连续 5 轮短追问（同一 session，客户端全量重发历史）。
> 重点：**TTFT、追问 decode、平均长上下文 decoder**，以及每轮 CUPTI 算子账。
>
> 仪器：`cargo build --release -p server --features perf,cupti` +
> `--perf-level gpu`；每轮取 `/debug/agent` 与
> `/debug/perf/epoch/json/gpu.kern` / `gpu.graph`。CUPTI 档与干净 host 档
> 的 TTFT 差异 <2%、decode 差异 5–8%，下表速度以 host 档为准，算子结构用同形状 CUPTI 档。
>
> **后续（2026-11-30）**：本文的 128k 隔轮重算已在
> `feat/gguf-kvmem-optimize` worktree 修复（prompt 后第一张生成页边界升为
> Durable/Tail）。修后 128k 追问四轮 TTFT 149–195ms、cached≥99.93%；
> 细节见 `gguf-kvmem-optimization-2026-11-30.md` §7。

---

## 1. 一句话结论

**64k 追问很健康：TTFT 160–510ms、decode 74–107 t/s、AL 4–6.6。**
**128k 出现“隔轮重算”：快轮 TTFT 188–242ms，慢轮 3.3–6.3s；**
慢轮不是算子慢，而是 **session-local 尾快照/链游标没接上**，导致
2.7–4.7k token 被重算。慢轮里 FI/INT8 prefill 占 53%/45%，MMQ2 占 37–45%；
只要把尾快照接上，128k 平均 TTFT 可从 **2.6s/2.36s 降到约 0.21/0.22s**。

---

## 2. 测试口径

- 固定上下文：64k（63.5k prompt）与 128k（127.4k prompt）。
- 上下文是 3,684 / 1,835 条巡检记录，5 个事实分别插在 5%/25%/50%/75%/95%：
  `ORION-17` / `7432` / `37 分钟` / `0.82` / `林工`。
- 5 轮追问，每轮要求“先结论，再用不超过 80 字说明依据”；
  `max_tokens=160`，`reasoning_effort=none`，greedy/temp 0。
- 同一 `session`，客户端每轮追加 assistant 回答 + 新 user 问题。
- DFlash2 d7、视觉塔均开启；本轮文本无图，视觉塔不在热路径。
- IQ3：FP8 KV；IQ4：INT8 KV（各自生产档默认）。
- 128k 时 `max_context_length` 临时设 140k；64k 设 80k；
  `snap_device_slots=2`。已验证 4 槽 / tail 4 / max_ctx 160k 不改变 128k 的隔轮现象。

---

## 3. 追问性能总表

### 3.1 冷启动（首轮全量 prefill）

| 模型 | ctx | prompt | TTFT | prefill | prefill t/s |
|---|---:|---:|---:|---:|---:|
| IQ3 | 64k | 63,509 | 49.7s | 49.6s | **1,280** |
| IQ4 | 64k | 63,509 | **47.3s** | 47.3s | **1,343** |
| IQ3 | 128k | 127,403 | 121.8s | 121.8s | **1,046** |
| IQ4 | 128k | 127,403 | **113.7s** | 113.6s | **1,121** |

IQ4 的冷 prefill 比 IQ3 快约 5–7%。

### 3.2 64k 追问（全部命中，无慢轮）

| 模型 | 轮 | TTFT | decode | AL | cached |
|---|---:|---:|---:|---:|---:|
| IQ3 | T1 | 177ms | 100.6 t/s | 5.83 | 99.81% |
| IQ3 | T2 | 353ms | 103.9 | 6.60 | 99.71% |
| IQ3 | T3 | 201ms | 90.2 | 5.83 | 99.85% |
| IQ3 | T4 | 434ms | 106.6 | 6.20 | 99.50% |
| **IQ3 平均** | | **291ms** | **100.3** | **6.12** | **99.7%** |
| IQ4 | T1 | 162ms | 74.3 | 4.00 | 99.80% |
| IQ4 | T2 | 332ms | 105.8 | 6.14 | 99.68% |
| IQ4 | T3 | 194ms | 104.0 | 6.14 | 99.86% |
| IQ4 | T4 | 509ms | 105.1 | 6.33 | 99.44% |
| **IQ4 平均** | | **299ms** | **97.3** | **5.65** | **99.7%** |

64k 两模型都稳定，IQ3 decode 略高，IQ4 TTFT 略低；差距在噪声/AL 范围。

### 3.3 128k 追问（隔轮重算）

| 模型 | 轮 | TTFT | prefill | decode | AL | cached | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| IQ3 | T1 | **188ms** | 178ms | 60.9 t/s | 3.70 | 99.94% | 快 |
| IQ3 | T2 | **6,301ms** | 6,292ms | 87.4 | 6.00 | 96.34% | 重算 4,662 tok |
| IQ3 | T3 | **240ms** | 230ms | 61.1 | 3.70 | 99.93% | 快 |
| IQ3 | T4 | **3,674ms** | 3,665ms | 52.4 | 3.67 | 97.85% | 重算 2,751 tok |
| **IQ3 快轮均** | | **214ms** | 204ms | **61.0** | **3.70** | 99.9% | |
| **IQ3 四轮均** | | **2,601ms** | | 65.4 | 4.84 | 98.5% | |
| IQ4 | T1 | **201ms** | 192ms | 66.1 | 4.17 | 99.95% | 快 |
| IQ4 | T2 | **5,677ms** | 5,668ms | 80.0 | 6.00 | 96.36% | 重算 4,638 tok |
| IQ4 | T3 | **242ms** | 233ms | 65.2 | 4.17 | 99.93% | 快 |
| IQ4 | T4 | **3,328ms** | 3,319ms | 70.1 | 5.25 | 97.88% | 重算 2,703 tok |
| **IQ4 快轮均** | | **222ms** | 213ms | **65.7** | **4.17** | 99.9% | |
| **IQ4 四轮均** | | **2,362ms** | | 70.3 | 4.90 | 98.5% | |

读法：

- 128k 快轮 decode：IQ3 **61.0**，IQ4 **65.7**；IQ4 快约 8%。
- 128k 慢轮 decode 反而更高（AL 6.0/5.25，轮数少），不要拿慢轮 decode 当常态。
- **TTFT 的主矛盾不是 decode，而是慢轮重算**：IQ3 6.3s/3.7s，
  IQ4 5.7s/3.3s；慢轮里 96.3%/97.8% 的 cached 已很高，但尾部
  4.6k/2.7k 被当作 miss 重算。

---

## 4. 128k 隔轮重算的现场证据

日志逐轮：

```text
IQ3 T1: matched=3982 m_raw=3981 尾快照层=None   → cached 127392
IQ3 T2: matched=3984 m_raw=3840 尾快照层=None   → cached 122880 (=3840×32)
IQ3 T3: matched=3986 m_raw=3985 尾快照层=None   → cached 127520
IQ3 T4: matched=3988 m_raw=3904 尾快照层=None   → cached 124928 (=3904×32)
```

`m_raw` 是 `reuse_face` 裁到“**最后一个有 GDN 快照的边界**”后的块数；
`matched` 是内容树命中。快轮 `m_raw≈matched`，慢轮 `m_raw` 掉到 3840/3904。
这不是 KV 载体缺失，而是**尾边界快照不在账**，`reuse_face` 只能一路回退。

已排除的旋钮：

| 试验 | 结果 |
|---|---|
| `snap_device_slots=2 → 4` | 仍隔轮重算 |
| `snap_tail_keep=2 → 4` | 仍隔轮重算 |
| `max_context_length 140k → 160k` | 仍隔轮重算 |
| 64k 上下文 | **不出现**，5 轮全部 99.4–99.9% cached |

现场最可疑的代码点：`crates/engine/src/exec/turn_end.rs` 的 turn 末 Tail 补拍：

```text
at  = chain.blocks() * page
fed = act.fed
只有 at == fed 时才 capture_snap_at_cursor(Tail)
```

快轮新增 81–90 token，`at` 是页对齐的 127392，`fed` 是 127473；
`at != fed ⇒ 跳过 Tail 补拍`。慢轮 prefill 了 4.6k/2.7k，下一次才补上快照，
于是形成“**快轮不拍 → 下一轮回退重算 → 慢轮拍 → 下一轮快**”的隔轮振荡。
4 槽/tail 4 不改变，说明不是槽数，而是**拍快照的边界条件**。

> 这是本轮最大的性能 bug 候选；修它不需要改算子，收益却最大。
> 修复方向：允许在 `at < fed` 时按页游标补拍，或把 partial page 的
> GDN 态推进到 `at`；必须保持 `reuse_face` 的“快照边界 = GDN 态边界”不变量。

---

## 5. 算子归因

### 5.1 冷 prefill：attention 与 MMQ2 各约一半

128k 冷轮，GPU 总时：

| 模型 | GPU 总时 | 第一大项 | 第二大项 |
|---|---:|---|---|
| IQ3 | 102.3s | FI prefill **47.6s / 46.6%** | MMQ2 家族约 **43.3s / 42.3%** |
| IQ4 | 87.2s | INT8 prefill **39.6s / 45.4%** | MMQ2 家族约 **38.1s / 43.7%** |

IQ3 的 FI 核是 `BatchPrefillWithPagedKVCacheKernel`；IQ4 是
`owl_int8_prefill_paged`。两边都不是“GEMM 独大”，长上下文 attention
和量化 GEMM 基本对半。

### 5.2 128k 快轮：decode 图是主体，短后缀 prefill 是 TTFT 地板

以 T1 为例：

| 项 | IQ3 | IQ4 |
|---|---:|---:|
| TTFT | 190ms | 204ms |
| prefill | 181ms | 194ms |
| decode | 609ms / 35 tok | 370ms / 23 tok |
| decode t/s（CUPTI 档） | 57.5 | 62.2 |
| AL / rounds | 3.70 / 10 | 4.17 / 6 |
| GPU 总时 | 717ms | 521ms |
| decode 图合计 | 549ms | 332ms |
| ├ verify | **483ms / 48.3ms 每轮** | **293ms / 48.8ms 每轮** |
| ├ propose | 42.6ms / 4.3ms | 25.5ms / 4.3ms |
| └ fold | 24.2ms / 2.4ms | 13.8ms / 2.3ms |
| eager prefill / 其它 | 168ms | 189ms |
| host `spec.round` | 61.1ms/轮 | 61.7ms/轮 |

**verify 每轮 top 核**（单位 ms/轮）：

| IQ3 | ms/轮 | IQ4 | ms/轮 |
|---|---:|---|---:|
| `owl_mmq2_iq3s_j16` | **12.7** | `owl_mmq2_iq4xs_j16` | **13.7** |
| FI verify attention | **7.2** | `owl_int8_decode_pth4_pc_split` | **13.3** |
| `owl_mmq2_iq3xxs_j16` | 6.2 | `owl_mmq2_iq3s_j16` | 5.5 |
| `owl_mmq2_iq4xs_j16` | 5.2 | `owl_mmq2_q5k_j16` | 4.1 |
| GDN recurrence | 1.85 | GDN recurrence | 1.73 |

读法：

- 两边 verify 每轮都约 **48.5ms**，decode 差异主要来自 **AL 4.17 vs 3.70**
  （IQ4 每轮多出 ~0.47 token，轮数从 10 降到 6）。
- IQ3 的 FI verify attention 7.2ms/轮；IQ4 的 PTH INT8 attention
  13.3ms/轮，是 IQ4 最大的单项之一。
- target GEMV 12.7–13.7ms/轮，已接近权重带宽；不是“随便换个 tile 就大幅下降”的项。
- propose + fold 合计只有 6.5–6.7ms/轮；不是主矛盾。

### 5.3 128k 慢轮：重算的 4.6k/2.7k 把 prefill 放大 30 倍

| 项 | IQ3 T2 | IQ4 T2 |
|---|---:|---:|
| 重算 | 4,662 tok | 4,638 tok |
| TTFT / prefill | 6,301 / 6,292ms | 5,677 / 5,668ms |
| GPU 总时 | 6,467ms | 5,749ms |
| eager prefill | 6,137ms | 5,529ms |
| FI / INT8 attention | **3,405ms / 55.5% eager** | **2,491ms / 45.1% eager** |
| INT8 split prefill | — | 384ms / 6.9% |
| MMQ2 家族 | 约 2,275ms / 37% | 约 2,176ms / 39% |
| decode 图 | 330ms | 220ms |

慢轮的算子结构与冷 prefill 同形：attention 约一半、MMQ2 约四成；
它不是“某个异常核”，而是**不该发生的重算**。

---

## 6. 优化候选排序

### P0：修尾快照边界（非算子，收益最大）

- 现象：128k 隔轮重算，TTFT 3.3–6.3s；64k 完全正常。
- 目标：快轮结束后在页对齐游标补拍 Tail，使下一轮 `m_raw≈matched`。
- 预期：128k 平均 TTFT 从 **2.60s/2.36s → ~0.21/0.22s**；
  慢轮消失，decode 回到 61/66 t/s 常态。
- 风险：必须保证快照边界与 GDN 态边界一致；不能在 partial page
  上静默拍错态。建议加一条“快轮后下一轮 cached 必 ≥ 99%”的回归门。

### P1：短后缀长上下文 attention（TTFT 地板）

快轮 TTFT 的 GPU 主体是 81/69 token 的 prefill：

- IQ3 eager prefill 168ms，其中 FI prefill 约 56ms；
- IQ4 eager prefill 189ms，其中 `owl_int8_prefill_paged_split` **86ms**
  （16 发 × 5.4ms/层），MMQ2 j64 约 42ms。

候选：

1. **T=64/96 专用短后缀 prefill 核**：当前 IQ4 split 核按 5.4ms/层扫
   127k KV；若用 decode-style GQA / split-K 形状，目标压到 3–4ms/层。
2. **IQ3 FI 短 T 形状**：FI 56ms 已优于 IQ4，但仍可试 `T=64/96` 的
   tile/CTA 配置；收益约 10–20ms。
3. **短后缀 GEMM tile**：IQ4 `iq4xs_j64` 42ms、IQ3 `iq3s_j64` 33ms；
   69–90 行时试 `j128` 或 QKV/MLP 融合，目标省 5–10ms。

预期：TTFT 190–240ms → 150–200ms（约 15–25%）。

### P2：IQ4 INT8 decode attention

- `owl_int8_decode_pth4_pc_split` 13.3ms/轮，IQ3 FI verify attention 7.2ms/轮。
- 若把 INT8 decode attention 做到 FI 量级，每轮省 ~6ms：
  round 61.7 → 55.7ms，decode 65.7 → **~73 t/s（+11%）**。
- 这是 IQ4 最大的单算子机会；但 INT8 KV 的 K scale/V token-major
  约束要一起处理，不能只换核。

### P3：target GEMV / propose / fold

- target GEMV 12.7–13.7ms/轮：权重带宽墙，优化空间约 5–10%，
  对应 decode +1–2%。
- propose + fold 6.5ms/轮：融合或减少一次 fold 可省 1–2ms/轮，
  decode +2–3%。
- GDN recurrence 1.7–1.9ms/轮；小项。

### P4：AL

- 128k：IQ4 AL 4.17 vs IQ3 3.70；AL 直接决定轮数。
- 若 IQ3 的 AL 提到 4.2，同 round 下 decode 约 +13%。
- 但 AL 对内容敏感，不能拿单 prompt 的 AL 当稳定指标；需要多 nonce 复测。

---

## 7. 结论

1. **64k 是健康的 agent 追问档**：TTFT 160–510ms，decode 74–107 t/s，
   两模型都可用；IQ3 decode 略高，IQ4 TTFT/冷 prefill 略好。
2. **128k 的瓶颈不是算子，而是隔轮尾快照重算**：快轮 0.19–0.24s，
   慢轮 3.3–6.3s；慢轮里 attention/MMQ2 的结构正常，问题在“不该重算”。
3. 修完 P0 后，再谈算子：**短后缀 attention（P1）** 是 TTFT 的第一杠杆，
   **IQ4 INT8 decode attention（P2）** 是 decode 的第一杠杆。
4. 本轮没有改引擎代码；所有测试档为 ignored 的 `profiles/.local/*`，
   原始 JSON/日志在 `/tmp/owl-followup-*`。下一步应把 P0 做成
   可复现回归（128k 连续 5 轮 cached ≥99%），再开 P1/P2 的核级 A/B。

---

## 8. 复现

```bash
cd packages/owl
cargo build --release -p server --features perf,cupti

# 128k 追问，CUPTI 算子账
python3 tools/agent_followup_profile.py \
  --profile profiles/.local/cap-iq3-249k-dflash.local.toml \
  --model qwen3.8-27b-gguf-iq3 \
  --ctx 127500 --turns 5 --max-ctx 140000 \
  --server-set store.gdn.snap_device_slots=2 \
  --out /tmp/owl-followup-iq3-128k \
  --log /tmp/owl-followup-iq3-128k.log \
  --perf-level gpu
```

关键观测：

```text
/debug/agent                       # ttft/decode/AL/cached
/debug/perf/epoch/json/gpu.kern    # 全核 GPU 时间
/debug/perf/epoch/json/gpu.graph   # gid 5=verify / 8=fold / 11=propose
```

停止服务按 PID `kill -TERM`，不要 `pkill -f`。
