# GGUF / iq3 主线合并结案（2026-11-30）

> main 已 fast-forward 到 `ec303ac0`：
> `merge: iq3-262k GDN f16 + tail reuse`。
> J256/J8、P0 durable-tail、4×2048 prefill split、iq3 GDN f16 与
> 单槽 Tail 快照修复均已合入主干。

---

## 1. 已合入 main

### GGUF 性能

```text
J256 MMQ2（IQ4_XS/IQ3_S/IQ3_XXS/Q3_K/IQ2_S/IQ2_XS）
J8 小 m MMQ2（I=64/128 threads）
INT8 prefill split 4×2048
select.view.assemble / write 计时
vendor2 P4 登记
tools/agent_followup_profile.py（portable + --ignore-eos）
tools/fixture/gguf_prefill_ab.py
```

### iq3-262k 质量/长会话

```text
GDN chunked f16 精度（默认仍 bf16，profile 可 opt-in）
last_hidden_taps 零拷贝残差修复
P0：生成段第一页边界升 Durable/Tail
store_state_slot(allow_supersede) / Tail 捕获恢复优先
History 检查点无槽时 skip（不再 500）
submit 不提前 drop 旧 Tail
```

---

## 2. 关键实测

### 113k prefill

```text
J256 + split：1266 t/s（4 次 1253.7–1275.3，worktree 原始）
J256-only（无 split）：1252.6 t/s
原 J128：1186.4
```

### 128k 1 槽 5 轮（P0 + split，IQ4/bf16 GDN）

| 轮 | TTFT | cached |
|---:|---:|---:|
| T1 | 204ms | 99.961% |
| T2 | 205ms | 99.956% |
| T3 | 208ms | 99.951% |
| T4 | 243ms | 99.946% |

### 128k 1 槽 5 轮（f16 GDN）

cached **99.967–99.971%**，TTFT **202ms**，AL 4.3–5.17。

### 260k / 262k f16

```text
260k：冷 prefill 881.6 t/s
      二轮 cached 99.93% / TTFT 863ms
261k：冷 prefill 886.7 t/s
      二轮 98.84% / TTFT 5.6s（池容量边缘，见下）
```

262k 边缘回退不是快照 bug：

```text
池 cap 8192 页 − 工作集 40 = 8152 页
261k prompt = 8157 页；+160 输出 5 页 ⇒ 8162 页
⇒ 命中面裁到 8064 页，尾部重算
```

260k（8127 页左右）不触顶，完全复用。要 261k+ 满输出，需要
`prefill_chunk=768/896` 或更小 reserve 的独立档。

---

## 3. 为什么之前 P0/split 会 500，后来怎么闭环

main 的 `e905ab00` 把 `running/phases/spec` 拆成子模块后，旧 P0
直接触发：

```text
快照槽选择把受保护的 SnapKey(...) 当 victim
```

根因：单槽下 Tail 与 latest_persistent 同时在保护面，池 LRU 兜底
越过 store 序。iq3 提交的修复：

1. `store_state_slot(key, &[], allow_supersede)`：
   - Tail capture/restore 允许回收旧 Tail/消息锚点（先下沉保内容）；
   - History 检查点无槽返回 `None`，capture skip，不 500。
2. `capture_snap_at_boundary` 直接走 `try_snap_ensure_slot`，
   不再经 `snap_ensure_slot` 的 invariant error。
3. submit 时保留旧 Tail，等新 Tail 捕获时自然取代。
4. 4×2048 split 在同一条 Tail 路径下复测通过。

---

## 4. 质量/回归

```text
1k / 8k / 131k needle：RETRIEVED
4k spec-off：J256 与 J128 逐字相同
J64 尾块：无 crash
J256 核 sanitizer：过滤后无核报告
P0 128k：1 槽 5 轮 cached≥99.945%
260k f16：二轮 cached 99.93%
```

---

## 5. 仍未合入 / 已判死

```text
PTH8 现方案：NO-GO（SMEM 114.9KB > 3090 Ti 99KB/block）
V f16 shadow：pth4 SMEM 124.5KB，不可行
V per-64 scale：与 P8 prefill 折叠结构冲突
```

这些只保留文档/分析，不占主干代码。

---

## 6. 当前状态

```text
main: ec303ac0
worktree gguf-kvmem: ec303ac0
未 push
profiles/full.toml：gdn_precision 已随 iq3 合入
gguf-regression worktree：已删除
```
