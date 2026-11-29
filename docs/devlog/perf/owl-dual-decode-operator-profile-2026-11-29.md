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
