# GGUF 回归检查（2026-11-30）

> 目标：合并 `feat/m2` 后，复查 GGUF 选择档的 boot / DFlash2 / MTP。
> 基线：`main@fc3e61d6`，单 3090 Ti，Qwen3.8-27B UD-IQ4_XS（14.3GB），
> INT8 KV，FI + graph，max_context_length 172032（MTP 用 163840）。
> 工具：`llm_speedtest --flavor std --ignore-eos --prompt-nonce ...`。

## 1. 结论

| 项 | 结果 |
|---|---|
| GGUF 入口档 boot | **回归，已定位**：`full.toml` 漏两个 GDN 快照键；GGUF session 图 65.1MiB > 默认 64MiB slab |
| GGUF DFlash2 | **功能正常**，15/15 请求，AL 6.38–7.73；prefill 比历史档低 ~10%，decode 正常 |
| GGUF MTP | **功能正常**，15/15 请求，AL 2.94–6.02；短上下文 decode 明显低于 FP8 时代历史值，需按 KV/配置差异解读 |
| MTP 预算 | **新的已知风险**：MTP 图族 slab 实测 864MiB > `GRAPH_SLAB_BUDGET=320MiB`，boot 有 WARN |

## 2. 启动回归

### 2.1 配置 schema 缺键（修复）

`profiles/full.toml`、`qwen38_27b-gguf_3090.toml`、
`qwen38_27b-gguf-iq3_3090.toml`、`qwen38_27b-4080.toml` 均缺：

```text
store.gdn.snap_session_device_cap
store.gdn.snap_host_prewarm
```

表现：`server -p ... --check` 直接拒启，GGUF 档无法启动。
修法：`full.toml` 的 `[store.gdn]` 补 `0 / 0`，子档继承；入口档面不新增。

### 2.2 捕获 slab 定尺（修复）

修完 schema 后，`qwen38_27b-gguf_3090.toml` 仍在 session 图捕获失败：

```text
slab 峰值归因: 容量峰值 65.1MiB
[boot] 引擎装配失败: 捕获 slab 耗尽(块 owl_mmq2_q5k_j16):
需 3973120B(峰值 67108864 已满)
```

根因：`cuda.capture_slab_mb = 0` 是**固定 64MiB 档**（不是动态定尺）；
GGUF session 图实际峰值 65.1MiB，刚好越界。

修法：两个 GGUF 入口档显式 `cuda.capture_slab_mb = 80`。
IQ4 172k、IQ3 224k、MTP 160k 三种形状均已实测 boot 通过。
DFlash 图族总 slab 约 304–358MiB，仍落在 320MiB 保守预算附近。

## 3. DFlash2 性能

`main@fc3e61d6` + IQ4_XS + DFlash2 d7 + capture_slab=96（探索档）：
std 五点三轮，输出 256，15/15 成功。

| 点 | decode 三轮（t/s） | prefill（t/s） |
|---:|---|---:|
| 512 | 84.08 / 106.75 / 124.49 | 1272.72–1336.32 |
| 1024 | 115.18 / 129.23 / 123.41 | 1477.89–1509.90 |
| 2048 | 133.64 / 138.04 / 127.74 | 1445.17–1487.18 |
| 4096 | 127.83 / 115.75 / 127.71 | 1530.57–1563.27 |
| 8192 | 122.13 / 123.02 / 125.99 | 1536.63–1559.12 |

- decode avg **121.67 t/s**，8192 仍 **122–126 t/s**；
- AL 6.38–7.73，`deg=0/255`，无 5xx / panic；
- prefill avg **1475.86 t/s**，对比 `profiles/README.md` 历史 GGUF
  1633–1681 t/s，低约 **10%**；decode 未见同量级回归。
- 用修复后的 `capture_slab_mb=80` 入口档复跑 512/2048/8192：
  3/3 成功，prefill 1282/1437/1549，decode 64.5/124.0/102.8（输出 128）。

## 4. MTP 性能

同一 IQ4_XS，`spec.draft=mtp`、`depth=7`、`lookup=false`、
`max_context_length=163840`，std 五点三轮：

| 点 | decode 三轮（t/s） | prefill（t/s） |
|---:|---|---:|
| 512 | 60.54 / 45.95 / 63.48 | 1248.83–1323.06 |
| 1024 | 54.52 / 55.15 / 55.59 | 1457.92–1483.69 |
| 2048 | 90.91 / 89.57 / 81.55 | 1461.27–1488.90 |
| 4096 | 79.28 / 72.31 / 79.91 | 1551.46–1564.69 |
| 8192 | 69.03 / 74.86 / 74.34 | 1515.15–1565.97 |

- decode avg **69.80 t/s**，AL 2.94–6.02，15/15 成功；
- 与 2026-10-21 历史 GGUF MTP d7（FP8 KV）比：
  512 历史 100–109 → 当前 46–63；8192 历史 74.8–86.1 → 当前 69–75。
  **短上下文明显低**，长上下文接近；当前主池是 INT8 KV，历史是 FP8，
  不是同配置 A/B，不能直接判为代码回归。
- 当前 `spec.verify` p50 43.6ms、`spec.propose` 15.1ms；
  DFlash 同 target verify 44.6ms，说明 target 侧同量级，差异主要在
  MTP 草稿 AL/协议，不是 target 崩溃或静默失败。
- 简单问答（`2+2`）返回 `2+2等于4`，MTP 链路正常。

### MTP 复现命令

```bash
./target/release/server -p profiles/qwen38_27b-gguf_3090.toml \
  --set spec.draft=mtp --set spec.lookup=false \
  --set runtime.max_context_length=163840
```

### MTP 配置约束

1. `lookup=true` 是 DFlash2-only，MTP 档必须 `lookup=false`，否则 boot 响亮拒。
2. `max_context_length=172032` 在 MTP 下装不下：
   `cap−瞬态=168637 < 172032`；当前用 **163840**。
3. MTP 图族固定 slab 80MiB × 8 个 propose 桶 + session/verify/fold：
   实测 **864MiB > 320MiB**，boot WARN；本次 163840 仍有 1.66GiB free，
   但这是**请求级 OOM 风险**，需后续校准 `GRAPH_SLAB_BUDGET` 或按图族
   精确扣池。
