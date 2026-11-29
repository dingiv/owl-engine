# 双流 decode 算子级归因（2026-11-29）

> 协议：2×3090 Ti / TP2 / 27B W4A8 / INT8 KV / DFlash2 d5 / 256 长片 /
> `max_concurrency=2` / reserve=32768。
> 仪器：`cargo build --release -p server --features perf,cupti` +
> `--perf-level gpu`，取 `/debug/perf/epoch/json` 的
> `gpu.graph.<gid>.<kernel>` 账。
> 口径警告：CUPTI 档本身有开销（本文 W2 round 37.6–40.5ms，普通档
> 32.2ms）；只拿**同一次 GPU 档内的 W1/W2 相对结构**，绝对速度仍看普通档。

## 1. 结论先行

**当前双流静稳定格 147–170 t/s ≈ 1.46–1.50×；1.6× 还差约 3ms/轮。**

按普通档 `spec.batch.round_ms`：

| | W1 p50 | W2 p50 |
|---|---:|---:|
| round | 23.4ms | 32.2ms |
| verify.sync | 17.16ms | 20.12ms |
| finish | 4.31ms | 9.10ms |

若两路 AL 近似相等，1.6× 要求：

```text
2·AL / round_W2  >= 1.6 · AL / round_W1
⇒ round_W2 <= 2·round_W1/1.6 = 29.3ms
⇒ 需要从 32.2ms 再削 ~2.9ms
```

CUPTI 逐核账把 W2 相对 W1 的 verify 增量拆出来，**最大单项正好是
AR（allreduce）**。

## 2. 逐核增量（CUPTI，单轮每 rank，单位 ms）

样本：同 prompt 的单流 64 tok 与双流 64 tok；W1 16 轮、W2 17 轮。
`gpu.graph.39/40` = W1 verify 两 rank；`gpu.graph.45/46` = W2 batch verify
两 rank。

| 核 | W1 r0 | W2 r0 | Δ r0 | W1 r1 | W2 r1 | Δ r1 |
|---|---:|---:|---:|---:|---:|---:|
| **AR barrier f16** | **1.85** | **4.88** | **+3.03** | **2.23** | **4.89** | **+2.66** |
| GDN recurrence | 0.57 | 1.66 | +1.08 | 0.71 | 1.71 | +1.00 |
| target Marlin | 5.82 | 7.87 | +2.05 | 7.00 | 7.89 | +0.89 |
| int8 pth4 attention | 0.14 | 0.45 | +0.31 | 0.18 | 0.47 | +0.29 |
| gemm_i8w | 0.46 | 0.76 | +0.29 | 0.58 | 0.83 | +0.24 |
| V append int8 | 0.09 | 0.29 | +0.20 | 0.11 | 0.29 | +0.18 |
| GDN conv | 0.29 | 0.47 | +0.18 | 0.36 | 0.48 | +0.12 |
| quant / norm / gemv / narrow / … | — | — | ~1.0 | — | — | ~0.6 |
| **图合计** | **10.84** | **18.81** | **+7.98** | **13.14** | **19.05** | **+5.91** |

- W2 verify 图每 rank **19ms**，W1 为 10.8/13.1ms；host `verify.sync`
  从 14.4–14.8ms 涨到 20.5–20.8ms，和 rank1 的 +5.9ms 同量级。
- ⚠️ 上表 gid 39/40 与 45/46 的节点数（80/96 vs 128）与 capture 的
  “B1/B2 都 128”不一致；该表只用于**同一次 CUPTI 账内的相对排序**，
  不作为“AR 节点数增加”的证据。
- **AR 是最大单项**，但“调用数翻倍”这个初判已被 capture 复查修正：
  - capture 的 warmup 账：B1/B2 都是 **128 个 AR 节点/rank**；
  - payload 从 **61440B（T=6）→ 122880B（T=12）**；
  - CUPTI 单节点 **23.2–23.8µs → 38.1–38.2µs**。
  - ⇒ 按 128 节点算，AR 总时 **2.9–3.0ms → 4.9ms/rank（+1.9ms）**。
  - CUPTI gid 39/40 的 80/96 节点数与 capture 对不上；gid→图族映射
    存在 CSE/rank 归并歧义，**不作为结论**，只保留单节点延迟/payload 的硬事实。
- GDN recurrence 同样不摊薄：W1 0.57/0.71ms → W2 1.66/1.71ms（约 2.5×）。

**判读**：batch verify 把两路 target 前向合成一次 T=12，Marlin 权重项
确实只涨 1–2ms（接近“读一遍权重”），但 **AR/GDN 这两条行并行/序列并行
的固定成本没有随 batch 摊薄**。因此 W2 的 verify 不是“2×W1 的 19ms”，
而是 **W1 的 12ms + 1.9ms AR + 1ms GDN + 2ms Marlin/其它**。

## 3. 目标 1.6× 的杠杆排序

1. **AR 单次延迟**（第一优先，但已不是“调旋钮”）
   - 现状 128 节点 × 38µs ≈ **4.9ms/rank**；payload 120KB，
     有效 P2P 吞吐 ~3.2GB/s（13.2GB/s 的 1/4）⇒ **延迟/屏障受限**，
     不是带宽打满。
   - 已试 `ar2push` / `fused` / AR f8（120KB 走 f8）三档，均无净收益；
     block 768/1024 直接 `LAUNCH_OUT_OF_RESOURCES`；加 `__launch_bounds__`
     强开 1024 能起，但 C3D 149/137/140，反而略差 ⇒ **不是 copy 线程数问题**。
   - 代码注释已指路：**SGLang 式 per-block signal plane / 多 block**
     是下一步；当前单 block 512 线程把 120KB 的 copy+add 压在一条
     block 上，38µs 里相当一部分是单 block 带宽/屏障延迟。
2. **两路 finish 的 propose 预发射/两阶段收割**
   - W2 finish 9.1ms ≈ 两次 W1 finish（4.31×2），当前是串行 turn finish。
   - 两路 propose 图（ring0/ring1）互相独立；若能在 fold/emit 前同时发射、
     之后再分别收割，理论省 1–3ms。风险高于 AR 项。
3. **GDN recurrence 的 12 行单次覆盖**
   - W2 1.66ms vs W1 0.57ms；若能按 `seq_cu=[0,6,12]` 一次 varlen
     覆盖，而不是 1.5× 调用，可省 ~0.5–1ms。
4. **Marlin/attention**：已接近权重带宽，不是主杠杆。

## 4. 本轮配置 A/B（都未过 1.6）

固定 seed `arfixed0909`，C3D 各 3 跑：

| 配置 | 聚合 t/s（3 跑） | 备注 |
|---|---|---|
| `tp_ar=ar2`（基线） | 154.0 / 140.0 / 144.1 | 中位 144.1 |
| `tp_ar=ar2push` | 154.7 / 140.9 / 143.5 | 无净收益 |
| `tp_ar=fused` | 145.7 / 135.2 / 137.7 | 更差 |
| `lookup_nmin=4,nmax=16,nstrong=4` | 155.6 / 140.5 / 139.9 | 无净收益 |
| AR f8 阈值 384KB→64KB（120KB W2 走 f8） | 155.5 / 141.5 / 139.1 | 无净收益；两核 f8 反而更吵 |
| AR-2 block 512→768/1024 | 启动失败 | 未加 `__launch_bounds__` 时 `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`；512 是寄存器上限 |
| AR-2 block 1024 + `__launch_bounds__(1024,1)` | 149.4 / 137.1 / 139.6 | 能起，但比 512 基线（154/140/144）略差；线程数不是杠杆 |
| depth 4 / 6（随机 prompt 初筛） | d4 147.7/154.7；d6 163.0/124.6 | d5 仍最稳 |

- **`tp_ar` 不是旋钮问题**：三档差异在噪声内，说明瓶颈在 AR payload/单次延迟，
  不是 AR2 的 pull/push 或 fused 选择。
- `tp_vocab_split=false` 侧记：solo 可到 214 t/s（AL 5.3），但双流
  overlap 聚合仅 ~212 t/s、相对最佳 solo ≈1.0×；batch 路径的 AL/调度
  形态不同，不能拿它当 1.6× 路线。

## 4.5 独立 AR 通道台（2026-11-29 追加）

不加载模型，直接跑 `ar_channel_bench`（2×3090 Ti，`OWL_ARB_AR2=1`，
`N=128`，f16）：

| 载荷 | AR-2 | 1-stage | 纯数据 S+R |
|---|---:|---:|---:|
| 60KB | 21.7–22.2µs | 21.75µs | ~7.1µs |
| 120KB | 35.3–35.5µs | 33.3µs | ~7.4µs |

阶段探针（AR-2 120KB，单 block）：

```text
start→credit ≈ 1.0µs
credit→copy  ≈ 4.1µs
copy→peer    ≈ 2.0µs
peer→end     ≈ 28.0µs   ← 读 peer staging + add + consumed + 收尾
```

**per-block signal plane 试点（弱收益）**：每个 block 独立一对
produced/consumed + 独立 credit，没有 block0、没有全局 add_done；
120KB 结果：

| grid | 60KB | 120KB |
|---:|---:|---:|
| 1（旧） | 21.64µs | 35.03µs |
| 2 | 21.94µs | **33.74µs** |
| 4 | 22.49µs | 34.70µs |
| 8 | — | 35.56µs（只测 120/240KB） |

- 最好只有 **−1.3µs（−3.7%）**，远小于“数据面 28µs 减半”的预期。
- 说明 `peer→end` 的 28µs **主要不是单 block 累加算力**；而是跨卡
  可见性/flag/调度等待，per-block 拆数据也摊薄不了。
- 因此 per-block signal plane 不是 1.6× 的足够杠杆；保留为已验证的
  次级候选，不入生产。

**朴素多 block（NO-GO）**：把 add 拆到 2/4 个 block，block0 保留
credit/produced/consumed，`+8` 放 add_done 计数；结果：

| grid | 60KB | 120KB |
|---|---:|---:|
| 1（旧） | 22.2µs | 35.5µs |
| 2 | 38.9µs | 57.0µs |
| 4 | 47.3µs | 59.7µs |

多 block 反而更慢 ⇒ **add 不是可并行摊薄的瓶颈**；`peer→end` 的 28µs
主要是跨卡可见性/协议收尾，不是单 block 拷贝带宽。线程 512→1024 也已证
更差（见 §4）。

⇒ 通信改装不能走“多 block / 多线程 / 多 slot”路线；剩下的是**协议单次
往返化**（CE 数据腿或单次 rendezvous），不是数据并行。

## 4.5.1 60KB→120KB 的攀升：不是纯延迟，是“固定 + 带宽”混合

当前 AR-2：

```text
60KB  = 21.7µs
120KB = 35.3µs
```

线性拟合：

```text
t ≈ 8.1µs + 0.227µs/KB
  ⇒ 数据项 ≈ 4.4GB/s
```

- 60KB：固定 ~8µs + 数据 ~13.6µs；
- 120KB：固定 ~8µs + 数据 ~27.2µs。
- 所以 120KB 时数据项已占 **~77%**，不是“纯延迟”。

历史 AR-2（3080 对，80/160KB）：

```text
t(80)  = 20.29µs
t(160) = 29.49µs
⇒ slope ≈ 0.115µs/KB（~8.7GB/s），fixed ≈ 11µs
```

**固定项接近，数据项差 2×**。当前 3090 对里 GPU1 的 PCIe link
是 **x8**（GPU2 x16），单 block 读 peer 的带宽约 4.4GB/s；历史
3080 对的 8.7GB/s 更像 x16/更宽链路。**这解释了“60→120 明显攀升”
和“历史 80/160 更快”**：不是同一带宽口径。

这也解释了 per-block signal plane 为什么只省 1.3µs：数据面本可
并行，但每 block 独立 flag 的跨卡等待把省下的带宽又吃回去。

## 4.6 与历史文档的“性能回归”核对（2026-11-29）

历史账（`allreduce-sglang-gap-2026-10-23.md` §6/§7，**2×3080**，
`ar_channel_bench`，N=64/K=200）：

| 载荷 | AR-2 历史 |
|---:|---:|
| 80KB | 20.29µs |
| 160KB | 29.49µs |

当前在 **2×3090 Ti（ordinal 1/2，PHB）** 同形状复跑：

| 载荷 | 当前 3090 Ti | 旧 commit `25fef615`（3090 Ti） | 当前 3080（0/4，NODE） |
|---:|---:|---:|---:|
| 80KB | 26.78µs | **26.94µs** | 27.65µs |
| 160KB | 44.26µs | **44.16µs** | 45.42µs |

- **旧 commit 与当前 HEAD 在同一个 3090 Ti 对上逐项一致 ⇒ 不是代码回归。**
- 当前 **3080 NODE 比 3090 PHB 略慢**（27.65 vs 26.78 / 45.42 vs 44.26），
  符合拓扑直觉；之前“3080 反超”是拿历史文档数字比出来的假象。
- 历史 20.29/29.49 在当前 3080 对（0/4）也**复现不出来**（27.65/45.42）。
  该数字更像当时的 PCIe link/电源/测量环境态，不宜再作为当前基线。
- 当前 PCIe link 空闲时是 Gen1，负载下会升到 Gen3；长 AR 测试中仍为
  34–35µs，所以 link 代际不是全部解释，但历史数字缺少 link/clock 记录，
  不能再用于回归判据。
- 结论：**源码无回归；历史 3080 的 20/29 不可复现，已从当前基线剔除。**

## 4.7 是否“两卡串行同步”？nsys 复核（2026-11-29）

担心实际链路是“rank0→rank1 同步完，再 rank1→rank0”的两段串行。用 nsys
`--cuda-graph-trace=node` 抓 AR-2 120KB × 128 节点 × 两 rank：

- 每 rank 256 条 `owl_comm_ar_barrier_f16`，单核 **35.04µs**；
- 两卡 kernel 时间轴**重叠 95.6%**（both-running 8.96ms / union 9.37ms）；
- 相邻 AR 核间隙中位 **64ns**；
- 首节点启动偏斜 132µs，之后即锁步。

⇒ **不是串行两段同步**。AR-2 是“各写本端 staging、各读对端 staging”的
对称 pull；两个方向同时发生。`ar2push`（改成各写对端）已测，无净收益。

真正的账仍是 §4.5 的阶段探针：

```text
peer→end ≈ 28µs（120KB，单 block 读 peer staging + add）
```

这段是**单 block 数据面**，不是串行 flag 往返；多 block 试点因协议税
更慢（§4.5），下一步应做 **per-block signal plane 的数据面并行**，
而不是再加一层双向同步。通信次数（128/轮）要降只能合并层/降 depth，
不是当前 AR 协议能单独解决的。

## 4.8 换卡对照：x8 vs x16 是决定性变量（2026-11-29）

用同一 `ar_channel_bench`，只换卡对：

| 卡对 | 链路 | AR-2 80KB | AR-2 120KB |
|---|---|---:|---:|
| 3090 Ti 1/2 | 41:00 **x8** + 42:00 x16 | 26.78µs | 35.03–35.53µs |
| 3080 0/4 | 01:00 **x8** + C1:00 x16 | 27.65µs | 45.42µs |
| **3090 2 + 3080 4** | **42:00 x16 + C1:00 x16** | **20.24µs** | **24.68µs** |

历史文档的 80KB **20.29µs** 在 x16 对上**精确复现**；x8 对则慢 +32%。
这不是代码/API 问题，是 **PCIe lane width**。

原始 CUDA 裸测（不经过 owl，120KB peer read）：

| 卡对 | vec grid=1 | vec grid=8 | CE copy |
|---|---:|---:|---:|
| 3090 1→2（x8/x16） | 21.85µs / 5.6GB/s | 22.10µs | 20.28µs / 6.1GB/s |
| 3090 2→3080 4（x16/x16） | **12.96µs / 9.5GB/s** | 13.40µs | **11.30µs / 10.9GB/s** |

- 多 block / 多线程在 x8 对上**完全不涨**（5.5GB/s 封顶）；
- 换到 x16 对，裸读和 AR-2 同时恢复历史水平；
- 所以之前“多 block 无效”“per-block 只省 3.7%”都是 **x8 链路封顶**，
  不是协议/API 算法本身的问题。

**可执行结论**：把两张 3090 Ti 都放到 x16 槽（当前 41:00 是 x8），
AR-2 120KB 从 35µs 回到 ~25µs；这是通信侧最大的单笔收益。
C3D 侧还需再叠 finish 才能到 1.6×，但通信不再是 35µs 的 x8 墙。

## 5. 下一步（需代码，不是配置）

1. 做 **AR-2 多 block + per-block signal plane**（SGLang 同族）：
   把 120KB copy/add 分到 2–4 个 block，目标单节点 38→28–30µs，
   省 ~1–1.3ms/轮。线程数已证无效（1024 反而略差），瓶颈在单 block
   的起止 flag/跨卡 rendezvous，不是 copy 吞吐。
2. 同时做两阶段 finish（两 propose 先发射、后收割），预期 −1–3ms/轮；
   两项叠加才有机会补上 2.9ms 缺口。
3. 每次改动必须同报 `spec.batch.round_ms.w2`、AL、C3D 聚合与 C6 关键回归；
   不能只看 HTTP 单跑比值。

## 6. 现场

- 服务已停；双 3090 已释放；普通 release 二进制已恢复（不带 perf/cupti）。
- GPU 档二进制/日志为临时实验，不入树。
- 代码无新增改动；本轮只新增本报告。

---

## 7. 两阶段 finish 实测：NO-GO（2026-11-29）

按“两路 accept 提前 → 两路 propose 先填槽/回放 → 逐路 harvest/fold/emit”
实现了试验版（patch 留在本地 `roadmap.local/2026-11-29-两阶段finish-试验.patch`，
代码已回退）。W2 普通档：

| 指标 | 串行 finish | 两阶段 finish |
|---|---:|---:|
| `spec.batch.finish.w2` p50 | 9.276ms | **8.910ms** |
| `spec.batch.round_ms.w2` p50 | 32.372ms | 31.457ms（verify 自噪） |
| W2 `harvest.t0` | ~3.6ms | **6.793ms** |
| W2 `harvest.t1` | ~3.6ms | 1.326ms |
| W2 `launch.t0/t1` | 0.19/0.19ms | 0.031/0.026ms |
| `fill` | — | 0.115ms |

根因不是 fill 排队（预填两路后 fill 已降到 0.115ms），而是**执行模型**：

- 所有图回放与热路径 H2D 共用一条 `STREAM_COMPUTE`（FIFO）；
- 第二张 propose 入队后，turn0 的 harvest D2H 只能排在它后面
  ⇒ `harvest.t0` 等两张 propose（6.8ms），`harvest.t1` 只剩残差；
- 两路 propose 仍串行（约 2×3.4ms），两阶段只是把等待从 t1 挪到 t0；
- fold/emit 的 host 侧 ~0.1ms，没有可重叠的 1–3ms。

**结论**：在单 STREAM_COMPUTE 下，两阶段 finish 净收益 ~0.3ms，达不到
7.5ms 目标。不要重开；除非改执行模型（propose 独立流 + event 依赖）
或做 **batch propose**（一张图吃两个 ring）。

### 固定同 prompt C3D 基线

随机词池的 C3D 比值受 AL 采样影响；补一组同文 A/B（2k prompt、512 tok、
预热一次、3 跑）：

| 跑次 | solo A/B | 并发 A/B | 聚合 | 比值 |
|---|---:|---:|---:|---:|
| 1 | 112.8 / 114.5 | 95.7 / 70.4 | **166.1** | 1.451× |
| 2 | 104.4 / 104.6 | 76.1 / 80.8 | **157.0** | 1.500× |
| 3 | 104.0 / 103.8 | 81.6 / 74.0 | **155.6** | 1.497× |

- 固定同文下聚合稳定在 **155.6–166.1 t/s，约 1.45–1.50×**；
- 这比随机词池的 1.58–1.60× 更能代表“同 AL”上限；
- 当前 3090 TP2 / x8 链路的稳定上限约 **1.5×**，1.6× 仍需结构性杠杆。

---

## 8. 二次归因：verify / propose / select（2026-11-29 晚）

> 同一普通档配置（d5 / 256 / TP2 / x8）。CUPTI 档内按 `gpu.graph.<gid>.<kernel>` 取账；
> 调用数按图内 AR 节点 / 128（每发）折算，绝对速度仍以普通档 `spec.batch.round_ms` 为准。
> 诊断面新增 `/debug/perf/json/<prefix>`，用于绕开全量 2000 行上限、按 `gpu.graph`/`gpu.kern` 分面取账。

### 8.1 图身份（capture 输出面）

| 图 | 输出面特征 | 判读 |
|---|---|---|
| W1 verify | `tap0..4, token, logits, cand` | 单路 target verify（T=6） |
| W2 batch verify | `tap0..4, logits, tok, tokv, cand, hid, r0..r383` | 双路 batch verify（T=12） |
| propose | `e0..4, topk, sel_proj` | 每个草稿 ring 一张 |
| select | `sel, mcand` | 两半候选合并 + selector |
| fold | `f0..f191` | GDN 记录直折 |
| decode | `logits, token` | 非 spec 主图（spec 档不在关键路径） |

### 8.2 W1 / W2 target verify（每发，单 rank）

按 AR 节点 128/发折算：W1 ≈ 27 发，W2 ≈ 28 发。

| 核 | W1 ms/发 | W2 ms/发 | Δ |
|---|---:|---:|---:|
| `owl_comm_ar_barrier_f16` | 2.83–2.95 | **4.70–4.94** | **+1.9–2.1** |
| `marlin_gemm_w4a8_awq`（target 主干） | 4.89 | 4.77 | −0.12（权重摊薄） |
| `owl_gdn_recurrence_varlen_gqa_f16` | 0.91 | **1.65** | +0.74 |
| `owl_gemm_i8w_a16_tc_f16` | 0.74 | 0.75 | ≈0 |
| `owl_gdn_conv_fwd_f16` | 0.46 | 0.47 | ≈0 |
| `owl_quant_int8_row_f16` | 0.36 | 0.34 | ≈0 |
| `owl_naive_attn_nc_tiled_bf16`（target int8） | ~0.3 | ~0.4 | +0.1 |
| 图合计 | **~12.3** | **~14.9–15.3** | **+2.6–3.0** |

判读：
- W2 的增量几乎全部是 **AR (+~2.0ms) + GDN recurrence (+0.74ms)**；
  Marlin/int8 attention 的权重项被 batch 摊薄，不再是增量。
- W2 每发 15ms 的 GPU 账里，AR 4.8–4.9、Marlin 4.8、GDN 1.7，
  三者合计 **73%**。AR 是 x8 链路硬件墙（§3/§4），Marlin 已接近权重带宽墙。

### 8.3 propose（每发，单 rank；两路 = 2×）

按 draft attention 5 层/发折算：~26 发（W1）/ ~51 发（W2 两 ring）。

| 核 | ms/发 | 占比 | 性质 |
|---|---:|---:|---|
| `marlin_gemm_w4a16_bf16`（50 发，草稿权重） | **0.86** | 30% | 5 层 ×10 个小 GEMM，权重带宽 |
| `owl_gemm_i8w_a16_tc_f16`（1 发） | **0.735** | 25% | 单发 int8 大 GEMM（lm_head 候选） |
| `owl_naive_attn_nc_tiled_bf16`（5 发） | **0.69** | 24% | v3 页粒度 draft attention |
| `owl_comm_ar_barrier_bf16`（10 发） | 0.27 | 9% | 草稿 TP allreduce |
| cutlass bf16 gemm（10 发） | 0.175 | 6% | selector/投影 |
| 其它（norm/rope/conv/…） | ~0.15 | 5% | — |
| **合计** | **~2.9** | 100% | 两路 ~5.8ms/轮 |

**精度归属（重要）**：主模型是 **W4A8**（`model.quant="w4a8"`，
target verify 的 Marlin 是 `marlin_gemm_w4a8_awq`）；草稿模型是独立
checkpoint **W4A16**（`models/syvai/Qwen3.8-27B-DFlash2-W4A16`，
`num_bits=4`、`input_activations=null`），所以 propose 图里的 50 发
Marlin 是 `marlin_gemm_w4a16_bf16`。这不是主模型退成 W4A16，而是
target 与 draft 两套精度并存；propose 图里的 int8 大 GEMM 则是 target
的 int8 lm_head，不是草稿权重。

判读：
- propose 的大头是 **权重带宽**（草稿 W4A16 Marlin + int8 lm_head 合计 55%），
  不是 draft attention（24%）；单改 attention 最多省 ~0.7ms/轮。
- int8 大 GEMM 0.735ms 读的是半词表 int8 权重（~389MB）⇒ ~0.53TB/s，
  已接近有效带宽；要再降只能改 W4 head 或 batch 两路。
- 两路各发一张 propose ⇒ 权重被读两遍；**batch propose（一张图吃两个 ring）**
  是唯一能把这 55% 摊薄的结构性杠杆。

### 8.4 已做的算子配置 A/B（不采纳）

| 配置 | 固定同 prompt C3D 聚合 | 判读 |
|---|---:|---|
| **v3 tiled，16 warps（现役）** | **166.1 / 157.0 / 155.6** | 基线 |
| 强制回 v2 `owl_naive_attn_nc_bf16_v2` | 126.6 / 111.2 / 109.9（CUPTI 档） | 明显更差；v3 已是正确选择 |
| v3 tiled，32 warps（1024 线程） | 147.6 / 132.4 / 130.0（CUPTI 档） | 更多 warp 未带来收益；16 warps 最优 |

结论：draft attention 的 **v3/16-warps** 已是当前最优档；继续在 v3 里加 warp 或
回退 v2 都不采纳。propose 的下一刀应是 **batch propose**，不是单核调参。

### 8.5 int4 头 A/B（opt-in，不转默认）

`--set model.head_quant=rtn-int4-g32`（其余同档）在同一固定同 prompt 协议下：

| 指标 | int8 头（现役） | int4 头 | Δ |
|---|---:|---:|---:|
| `spec.batch.round_ms.w2` p50 | 33.041 | **31.190** | −1.85ms |
| `spec.batch.verify.w2` p50 | 22.382 | **21.371** | −1.01ms |
| `spec.batch.finish.w2` p50 | 9.673 | **8.682** | −0.99ms |
| `spec.propose.harvest` p50 | 3.731 | **3.295** | −0.44ms |
| `spec.accepted / spec.rounds` | 1.563 | 1.542 | ≈同 |

- 速度是确定的：int4 头把 lm_head 权重读从 int8 减半，W2 round 约 −1.8ms。
- 但历史质量门（`tp2-decode-fast.md` §10.9）已判 **int4 头输出内容退化**
  （edit-heavy 退化成重复 `#` 注释），用户裁决默认保留 int8。本次 AL
  计数近似相等只说明采样接受率，不代表输出质量；**不转默认**。
- 即使转 int4，固定同 prompt 聚合仍只有 144–153 t/s（1.23–1.28×，单次噪声），
  离 1.6 仍远。⇒ int4 头不是 1.6 的答案，只能作为“质量可接受场景”的
  显式速度回退。
