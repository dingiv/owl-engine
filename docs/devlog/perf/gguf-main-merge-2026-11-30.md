# GGUF 主线合并结案（2026-11-30）

> main 已 fast-forward 到 `2d483c76`：
> `merge: main refactor into gguf-kvmem`。
> 本次把 GGUF J256 / J8 / select.view 计时 / 工具合入主干；
> P0 durable-tail 与 4×2048 prefill split **暂缓**。

---

## 1. 已合入主干

```text
J256 MMQ2（IQ4_XS / IQ3_S / IQ3_XXS / Q3_K / IQ2_S / IQ2_XS）
J8 小 m MMQ2 复位（I=64 / 128 threads）
select.view.assemble / write 计时
vendor2 P4 登记（J8/J256 配置）
tools/agent_followup_profile.py（portable OWL 路径）
tools/fixture/gguf_prefill_ab.py
```

main 上 113k 冷 prefill（J256，**不含 4×2048 split**）：

```text
prefill 1252.6 t/s
TTFT    90.6s
```

worktree 里 J256 + 4×2048 split 曾测到 1266（4 次 1253.7–1275.3）；
split 暂缓后回落到 1252.6，仍比原 J128 的 1186.4 高约 5.6%。

质量门（J256）：

```text
1k / 8k / 131k needle：RETRIEVED
4k spec-off：与 J128 逐字相同
J64 尾块（2048+115）：无 crash
J256 核 sanitizer：过滤后无核报告
```

---

## 2. 暂缓项与原因

### 2.1 P0 durable-tail 快照

P0 已移植到 main 新模块（`phases/decode.rs`、`phases/batch.rs`、
`spec/round.rs`），但 128k 第 3 轮触发：

```text
快照槽选择把受保护的 SnapKey(...) 当 victim（池序回退越过保护面）
```

直接 500。main 的新快照策略（e905 重构后）对额外 Durable/Tail 的保护面
不兼容。补丁保存在：

```text
/tmp/gguf-p0-ported.patch
branch feat/gguf-p0-tail-snapshot（旧 base 版本）
```

### 2.2 4×2048 prefill split

`NPARTS=4 / MAX_T=2048` 单独也会触发同一个 128k 快照 500；
关掉后 128k 3 轮正常。原拆分逻辑在
`backup/gguf-kvmem-j256-premerge` 中保留。

**结论：先合 J256/J8；P0 与 split 等 main 快照保护面修好后再回灌。**

---

## 3. main 128k 现状（无 P0）

```text
T0 冷：TTFT 105.9s / 1204 t/s
T1    ：TTFT 222ms / cached 99.95%
T2    ：TTFT 5.32s / cached 96.36%
```

T2 慢轮仍是 P0 未合入的原症状；不是新回归。

---

## 4. 未提交项

```text
profiles/full.toml  +gdn_precision = "bf16"
```

这是前序 GDN 精度工作的未提交改动，与本次 GGUF 合并无关；
本次 docs commit 不包含它，需单独确认归属。

---

## 5. 复现

```bash
# main
cargo build --release -p server --features perf,cupti

python3 tools/fixture/gguf_prefill_ab.py \
  --kv int8 --ctx 113500 --tokens 128 --port 8140 \
  --device GPU-89dffb90-d810-7ce7-f649-60d781508f21 \
  --out /tmp/main-113k --log /tmp/main-113k.log \
  --context-file /tmp/owl-m1-113k/context.txt
```
