# owl documentation index

> Navigation **and** per-document review ledger for the public repository.
>
> Status legend: `⬜ pending` / `✅ reviewed`. Reviewing one document means three things:
> ① de-identify (`/home/...` absolute paths, hardware identifiers) →
> ② reword out-of-repo references as "external archive" →
> ③ align conclusions with the current code (mark stale claims `> ⚠️ retracted`).
>
> **Code comments are out of scope** (maintainer decision, 2026-10-21).
>
> Layout (2026-10-22): every body document lives under `devlog/`, grouped by theme;
> filenames are ASCII slugs (no numbering, no dates). Cross-references inside
> documents are **name-only** by convention — no directory paths.
>
> **No hard-coded paths to things a reader cannot see.** References to anything
> outside this repository, or to git-ignored locations, are written with one of
> these markers instead of a path:
> `外部存档` (external archive) · `本地台账` (local work ledger) ·
> `本地实测档` (local measurement archive) · `本地原始数据` (local raw data) ·
> `/path/to/models/…` (weights you supply) · `<worktree>/…` (git worktree).

Progress: **0 / 101** reviewed.

Body documents are written in **Chinese**; this index and all meta documents
(`README`, `CONTRIBUTING`, `SECURITY`, `THIRD_PARTY.md`, `NOTICE`) are in **English**.

## Newcomer reading path (five documents, in order)

1. [`devlog/canon/charter.md`](devlog/canon/charter.md) — axioms and boundaries
2. [`devlog/dev/README.md`](devlog/dev/README.md) — how to change things, how to test
3. [`devlog/graph/graph-model-seam.md`](devlog/graph/graph-model-seam.md) — the graph/model seam
4. [`devlog/memory/store.md`](devlog/memory/store.md) — where state lives
5. [`devlog/dev/debug-tools.md`](devlog/dev/debug-tools.md) — where to look when it breaks

## A. Canon: charter, requirements, runtime model

- ⬜ [`devlog/canon/charter.md`](devlog/canon/charter.md) — **Charter**: axioms A1/A2, ownership boundaries, borrowed materials
- ⬜ [`devlog/canon/requirements.md`](devlog/canon/requirements.md) — Requirements specification (inherited from the frozen xinfer baseline)
- ⬜ [`devlog/canon/async-runtime.md`](devlog/canon/async-runtime.md) — Async model: four-layer architecture + declarative tensors
- ⬜ [`devlog/models/moe-routing-strata-inspired.md`](devlog/models/moe-routing-strata-inspired.md) — MoE 条件 FFN 与专家分层：Strata 的 route → dispatch → combine、per-layer expert cache、lookahead 与 profile 启示
- ✅ [`arch/服务的线程与循环模型.md`](arch/服务的线程与循环模型.md) — **线程与循环正本**:6 类线程(main/tokio · engine-executor · 每 rank 设备 server · 派发线程 · 装载期 runtime)+ 6 个循环的**粒度与退出条件**;步边界两项状态检查(停服 watch / `sink.is_closed()`);关停一条路径 + 三种退出码;刻意不做的五件事

## B. Graph execution and capture

- ⬜ [`devlog/graph/graph-model-seam.md`](devlog/graph/graph-model-seam.md) — Signal-Graph × model-layer seam
- ⬜ [`devlog/graph/prefill-graph.md`](devlog/graph/prefill-graph.md) — prefill CUDA Graph design and implementation
- ⬜ [`devlog/graph/fi-single-graph.md`](devlog/graph/fi-single-graph.md) — Graph-profile FI single-graph (boot plan / capture families)
- ⬜ [`devlog/graph/piecewise-graph.md`](devlog/graph/piecewise-graph.md) — Piecewise (breakable) capture graphs
- ⬜ [`devlog/graph/decode-out-of-graph.md`](devlog/graph/decode-out-of-graph.md) — decode out-of-graph round trip (large GPU-server change)
- ⬜ [`devlog/graph/prefill-bucket-qslot.md`](devlog/graph/prefill-bucket-qslot.md) — prefill buckets × KVMem: Q-slot blocking analysis

## C. Communication and tensor parallelism

- ⬜ [`devlog/comm/tp-overview.md`](devlog/comm/tp-overview.md) — TP from the math skeleton to each engine's reality
- ⬜ [`devlog/comm/tp2-prestudy.md`](devlog/comm/tp2-prestudy.md) — TP2 communication pre-study (constraints × contract × sequence)
- ⬜ [`devlog/comm/tp2-design.md`](devlog/comm/tp2-design.md) — TP2 construction design (commit slicing)
- ⬜ [`devlog/comm/tp2-log.md`](devlog/comm/tp2-log.md) — TP2 war log (full construction and battle accounts)
- ⬜ [`devlog/comm/tp2-roadmap.md`](devlog/comm/tp2-roadmap.md) — TP2 prefill/decode speedup roadmap
- ✅ [`devlog/comm/host-relay-2026-11-04.md`](devlog/comm/host-relay-2026-11-04.md) — TP2 host-relay fallback: pinned host-mapped staging, no P2P driver, graph-capturable; gates and limits

## D. Operators and kernels

- ⬜ [`devlog/kernels/operator-matrix.md`](devlog/kernels/operator-matrix.md) — Quantization-oriented operator family matrix
- ⬜ [`devlog/kernels/operator-contract.md`](devlog/kernels/operator-contract.md) — Operator contract authority (kernels dual-plane infrastructure)
- ⬜ [`devlog/kernels/attention-port.md`](devlog/kernels/attention-port.md) — attention-rs kernel port initiative
- ⬜ [`devlog/kernels/long-ctx-attention.md`](devlog/kernels/long-ctx-attention.md) — Long-context attention: paged-family port route
- ⬜ [`devlog/kernels/prefill-attention-swap.md`](devlog/kernels/prefill-attention-swap.md) — prefill attention kernel swap: candidates and unit tests
- ✅ [`devlog/kernels/compile-speed-fi-tu-split-2026-12-06.md`](devlog/kernels/compile-speed-fi-tu-split-2026-12-06.md) — FI/FA2 编译提速：模板白名单(32→4 套/TU)+ 按 head_dim 拆 TU；FI+FA2 阶段墙钟 183.7→35 s(5.2×)，运行时零回撤（SASS/探针/e2e 三重实证）
- ✅ [`devlog/kernels/fp16-pv-prefill-2026-11-02.md`](devlog/kernels/fp16-pv-prefill-2026-11-02.md) — FlashInfer FP16-PV prefill: sm86 GeForce, +20~26% f16 / +12~20% fp8 kernel, +6.5~7.5% 60k e2e
- ⬜ [`devlog/kernels/int8-kv-attention-project.md`](devlog/kernels/int8-kv-attention-project.md) — INT8 KV × Attention project: pth-flash-attn route + FlashInfer int8 route, shared cache/writer/planner, gates
- ⬜ [`devlog/kernels/fi-fp16-accum.md`](devlog/kernels/fi-fp16-accum.md) — FI prefill half-precision accumulate (`fi-fp16acc`): 30-series attention arithmetic width
- ⬜ [`devlog/kernels/w4a8-family.md`](devlog/kernels/w4a8-family.md) — W4A8 operator family
- ⬜ [`devlog/kernels/kernel-tag-catalog.md`](devlog/kernels/kernel-tag-catalog.md) — Operator tag catalog + build-time master table
- ⬜ [`devlog/kernels/kernel-admission.md`](devlog/kernels/kernel-admission.md) — Operator admission gates and block governance
- ⬜ [`devlog/kernels/kernel-error-ledger.md`](devlog/kernels/kernel-error-ledger.md) — Operator error ledger (history × prevention)
- ⬜ [`devlog/kernels/qwen3-mini-demo.md`](devlog/kernels/qwen3-mini-demo.md) — Qwen3.5-0.8B mini-demo implementation list
- ⬜ [`devlog/kernels/qwen38-operator-inventory.md`](devlog/kernels/qwen38-operator-inventory.md) — Qwen3.8-27B production operator inventory
- ✅ [`devlog/kernels/swa-decode-分区重叠-立案与修复.md`](devlog/kernels/swa-decode-分区重叠-立案与修复.md) — SWA decode partition-overlap case: sliding-window shifted the partition *end* with its start → adjacent partitions double-counted in the v2 reduce (recent tokens diluted); closed via HF logits oracle (`tools/fixture/hf_oracle/`), threshold bracketing at ctx≥544, and the ctx≡0 mod 512 quiet-point proof; fix keeps window=0 byte-identical, decode std 54.9→60.7 t/s
- ✅ [`devlog/kernels/fi-window-滑窗接入-M0-M2.md`](devlog/kernels/fi-window-滑窗接入-M0-M2.md) — FI sliding-window rollout: window_left through plan/run/plan_sync (i32 slot), `use_sliding_window` mask flag (E17: T=1 false green), boot-time logical-ring page table, second int_ws per window class; 8k id-level 16/16, decode 61.1→68.4 t/s, prefill 5383→8678 t/s

## E. Models, formats, loading, vision

- ⬜ [`devlog/models/candle-api-mapping.md`](devlog/models/candle-api-mapping.md) — candle Tensor API → owl translation map
- ⬜ [`arch/qwen4-35b-a3b-core-design.md`](arch/qwen4-35b-a3b-core-design.md) — Qwen4-35B-A3B 核心架构设计：40 层 GDN/QSA + HC + MoE + PLE，2×3090 FP8 首版与 2×3080 分层路线
- 🟡 [`devlog/models/qwen4-ngram-ple.md`](devlog/models/qwen4-ngram-ple.md) — Qwen4 n-gram PLE 参考移植与 P0–P3 结果；P4（loader/层接线/spec 回滚）未做
- 🟢 [`devlog/models/qwen4-moe-fp8-kernels.md`](devlog/models/qwen4-moe-fp8-kernels.md) — Qwen4 MoE 数值核：FP8(e4m3) 128×128 块缩放 W8A16 GEMM/GEMV、router（stable top-k）、dispatch/combine；验收门 + 单算子台 + 已知性能缺口
- 🟢 [`devlog/models/qwen4-loader-bank-bulk.md`](devlog/models/qwen4-loader-bank-bulk.md) — Qwen4 loader：bank 批量拷贝（down TP 列窗口不再逐行调 trait）+ 后台 MADV_WILLNEED；单 rank 89.3→7.0s、TP2 并行 warm 9.9s / cold 31.1s，CPU 只搬运、F8 原字节直上卡
- ⬜ [`devlog/models/interpreter-env.md`](devlog/models/interpreter-env.md) — Interpreter EnvProvider design and parameter enumeration
- ⬜ [`devlog/models/interpreter-tap.md`](devlog/models/interpreter-tap.md) — Interpreter node-level tap
- ⬜ [`devlog/models/loader-interpreter.md`](devlog/models/loader-interpreter.md) — Loader as model interpreter
- ⬜ [`devlog/models/load-speedup.md`](devlog/models/load-speedup.md) — Load-time speedup verdict round (27B AWQ)
- ⬜ [`devlog/models/load-speedup-tp2-handoff-20261024.md`](devlog/models/load-speedup-tp2-handoff-20261024.md) — Load-speed handoff: TP2 parallel load + per-device vram account (P0 done)
- ⬜ [`devlog/models/gguf-format.md`](devlog/models/gguf-format.md) — GGUF format support
- ⬜ [`devlog/models/new-format-checklist.md`](devlog/models/new-format-checklist.md) — New-format onboarding checklist
- ⬜ [`devlog/models/vision-tower.md`](devlog/models/vision-tower.md) — Vision tower integration + CPU parity harness
- ⬜ [`devlog/models/vision-wiring.md`](devlog/models/vision-wiring.md) — Vision tower × engine/serving wiring
- ⬜ [`devlog/models/vision-multi-image-handoff-20261024.md`](devlog/models/vision-multi-image-handoff-20261024.md) — Vision multi-image handoff: FA2 convergence, 4B MTP restore_spec_snap blocker
- ⬜ [`devlog/models/model-hot-swap.md`](devlog/models/model-hot-swap.md) — Model hot-swap proposal
- ⬜ [`devlog/models/spark-x2.6-4b-接入与对拍.md`](devlog/models/spark-x2.6-4b-接入与对拍.md) — Spark-X2.6-4B onboarding: dense 27 sliding + 9 full, fused qkv, state-free prefix cache, 32k full-pool hit
- ⬜ [`devlog/models/lora-lifecycle.md`](devlog/models/lora-lifecycle.md) — LoRA lifecycle proposal

## F. Speculative decoding

- ⬜ [`devlog/spec/spec-decode-survey.md`](devlog/spec/spec-decode-survey.md) — Survey of four speculative-decoding approaches
- ⬜ [`devlog/spec/dflash2-design.md`](devlog/spec/dflash2-design.md) — DFlash2 semantic verdict and landing
- ⬜ [`devlog/spec/mtp-design.md`](devlog/spec/mtp-design.md) — MTP speculative decoding
- ⬜ [`devlog/spec/mtp-confidence-cutoff.md`](devlog/spec/mtp-confidence-cutoff.md) — MTP confidence cutoff (T2 design and construction)
- ⬜ [`devlog/spec/mtp-draft-kv-catchup.md`](devlog/spec/mtp-draft-kv-catchup.md) — MTP draft KV catch-up (T3 pre-requisite design and construction)
- ⬜ [`devlog/spec/mtp-longctx-windowed.md`](devlog/spec/mtp-longctx-windowed.md) — MTP long-context anti-decay: Windowed-MTP + adaptive depth (T1a/T1b)
- ⬜ [`devlog/spec/mtp-longctx-handoff.md`](devlog/spec/mtp-longctx-handoff.md) — MTP long-context anti-decay: next-stage construction and handoff
- ⬜ [`devlog/spec/gguf-dflash2-survey.md`](devlog/spec/gguf-dflash2-survey.md) — DFlash2 speculative decoding on the GGUF line
- ⬜ [`devlog/spec/gguf-dflash2-roadmap.md`](devlog/spec/gguf-dflash2-roadmap.md) — GGUF DFlash2 speedup roadmap
- ⬜ [`devlog/spec/longctx-spec-survey.md`](devlog/spec/longctx-spec-survey.md) — Long-context spec-decode: our decay vs community approaches
- ✅ [`devlog/spec/spec-degrade-hysteresis-2026-11-03.md`](devlog/spec/spec-degrade-hysteresis-2026-11-03.md) — 投机降级"降了不回头":降级态探测消费 8~64 步前的**陈旧草稿** ⇒ 53 次探测全灭(`undegrad=0`,turn 内永久裸 decode);修草稿账 + 确认制(两连续低窗才降 / 探测命中必恢复 / 探测封顶 64→32);同形状 83.4→116.8 t/s。**2026-11-18 回归**:同步节流把步进计数器锁在 1 ⇒ 降级永不探测(50 t/s),已修 + 真机复验
- ✅ [`devlog/spec/spec-seed-stale-draft-2026-11-12.md`](devlog/spec/spec-seed-stale-draft-2026-11-12.md) — 冷启动 AL 损失:播种裸步不吃预产草稿账(错位一格必 m=0)+ 分母 ctx 重采门在短 ctx 下反复触发(48→62 即 +29%,首 turn 8 次裸步);修作废草稿 + 相对门/绝对下限(4096)/播种中不重采;冷 AL 6.50→7.91(热 7.97),输出 sha 不变

## G. Memory, KV and long context

- ⬜ [`devlog/memory/store.md`](devlog/memory/store.md) — store = GPU pool → host → disk three-tier **ledger/state machine**; `plan_*` describes, engine executes I/O, `commit_*` records actual results. Current contract: `crates/store/arch.md`.
- ⬜ [`devlog/memory/spark-dual-kv-pool.md`](devlog/memory/spark-dual-kv-pool.md) — Spark dual KV pool design: full base + sliding SWA pool, llama.cpp `kv_cache_iswa` reference, phases and gates
- ⬜ [`devlog/memory/kvmem-selection.md`](devlog/memory/kvmem-selection.md) — KVMem selection layer (B axis)
- ⬜ [`devlog/memory/longctx-attribution.md`](devlog/memory/longctx-attribution.md) — Long-context performance attribution, round one
- ⬜ [`devlog/memory/prefix-deletion.md`](devlog/memory/prefix-deletion.md) — Prefix-transparent deletion
- 🟡 [`devlog/memory/image-evict-leave-gap-交接.md`](devlog/memory/image-evict-leave-gap-交接.md) — Image eviction without delta-limit rebuilds: leave-gap positions, position ledger, consolidation, phased handoff（P0-P2 核心 + 0.8B spec 门已实现；P3 27B/TP2 与 P4 consolidation 未做）
- ✅ [`devlog/memory/2026-12-01-image-delete-prefix-reuse-复盘.md`](devlog/memory/2026-12-01-image-delete-prefix-reuse-复盘.md) — 图片无感删除/长会话前缀复用复盘（含晚复测 store 回归）：六层根因（客户端文案、模板 trim、快照锚点、KV/GDN 生命周期、store 容量、会话身份）、12 笔提交 review、N 图滑窗探针与 29 轮 99.9% 实测；**快照生命周期后续清单见 `store.md §38`**
- ⬜ [`devlog/memory/store-hook-contract.md`](devlog/memory/store-hook-contract.md) — Store hook contract: 19-point audit, Acquire/Release/Maintain + **Recall** (2026-12-01), Phase 1–4 complete; recall/expiry unified by session
- ✅ [`devlog/memory/2026-10-27-vram-scheduling-review.md`](devlog/memory/2026-10-27-vram-scheduling-review.md) — store × engine VRAM scheduling review: MemoryPlan / Grant / Reconciliation, code findings and V0–V5 migration（V0–V5 已落地，见 `store.md` §33–§36）
- ⬜ [`devlog/memory/kvarn-k4v4-施工文档.md`](devlog/memory/kvarn-k4v4-施工文档.md) — KVarN k4v4/g128 handoff: layout, kernels, page128 integration, phase gates
- ⬜ [`devlog/memory/kvarn-k4v4-落地可行性复核.md`](devlog/memory/kvarn-k4v4-落地可行性复核.md) — KVarN feasibility review: sink/tail lifecycle, store RTN/pack gap, page128 blast radius, 3090/3080 capacity math, k4v4 vs k4v2 verdict
- ⬜ [`devlog/memory/kv-quant-deep-dive.md`](devlog/memory/kv-quant-deep-dive.md) — KV quant deep dive: FP8 vs TQ k8v4 vs KVarN (quality/capacity/integration)
- ⬜ [`devlog/memory/fp8-baseline-2026-10-25.md`](devlog/memory/fp8-baseline-2026-10-25.md) — FP8 KV baseline: GSM8K 200, MMLU-Pro smoke, needle 240k, std (spec-off)
- ⬜ [`devlog/memory/2026-10-27-memory-plan-v0-v1.md`](devlog/memory/2026-10-27-memory-plan-v0-v1.md) — MemoryPlan V0/V1 + first schedulers refactor: single budget source, shared-prefix dedup, state-slot disk spill, Grant/Reservation ledger, active-snapshot guard, PressureSignals + idle-off-by-default, HostPressure disk-only tickets with low/high host watermarks and per-request KV/snapshot quotas, measured graph-slab backfill, GDN row owner attribution, multi-kind Grant ledger

## H. Serving, sessions and configuration

- ⬜ [`devlog/serving/agent-surface.md`](devlog/serving/agent-surface.md) — Agent serving surface (pi integration)
- ⬜ [`devlog/serving/constrained-tool-grammar/README.md`](devlog/serving/constrained-tool-grammar/README.md) — Constrained tool grammar project: prototype design, phases, decode-cost budget (design only; not implemented)
- ⬜ [`devlog/serving/agent-prefix-10k.md`](devlog/serving/agent-prefix-10k.md) — Agent 10K multi-turn prefix hit rate: snapshot verdict, message-boundary anchors, probe
- ✅ [`devlog/serving/dflash-算法优化-设计.md`](devlog/serving/dflash-算法优化-设计.md) — **DFlash2 算法对齐**(owl/sglang/vLLM 三家同骨架:selector lattice + 并行 draft + 链式 verify + 精确拒绝采样);优化点总表 + 便宜档施工(C1 罚历史只吃已提交、C2 q 走请求采样变换、C3 口径记账);**查出 TP2 档不走 q 路径(C4)**
- ✅ [`devlog/serving/multimodal-block-identity-立案.md`](devlog/serving/multimodal-block-identity-立案.md) — **多模态块身份缺失**:同文本换截图 ⇒ 整链命中 ⇒ 复用陈旧图像 KV(GUI agent 点不中,偏 30–40 px);修法 = 逐块图像指纹 `BlockTag`(纯文本身份逐位不变);含 4 点交叉验证、感知地板排除与两条门
- ⬜ [`devlog/serving/multi-session.md`](devlog/serving/multi-session.md) — Multi-session and concurrency
- ✅ [`devlog/spec/并发decode-执行模型与验收.md`](devlog/spec/并发decode-执行模型与验收.md) — **并发 decode 执行模型/验收**(唯一活跃卷):2 拍 + 100ms 完成起算 + 256 片、解释器 128MiB 块池、C1–C6、N1–N8（2026-11-28；N3 复测不亏，N7/N8 已收口）
- ⬜ [`devlog/serving/cross-session-batch.md`](devlog/serving/cross-session-batch.md) — Cross-session batched decode (B5.1)
- ⬜ [`devlog/serving/session-plan.md`](devlog/serving/session-plan.md) — Session orchestration surface
- ⬜ [`devlog/serving/config-ux.md`](devlog/serving/config-ux.md) — Configuration UX (fully explicit fields)
- ⬜ [`devlog/serving/server-engine-boundary-review-2026-11-15.md`](devlog/serving/server-engine-boundary-review-2026-11-15.md) — **server↔engine 边界评审(业务下沉立案)**:13k 行模块归属地图 + 5 组下沉候选(engine init / 泵策略 / 诊断快照 / 预检 / 视觉预处理)+ 分批与门
- ⬜ [`devlog/serving/spec-tailcap-gpu-spin-立案.md`](devlog/serving/spec-tailcap-gpu-spin-立案.md) — DFlash2 尾批裁剪 ⇒ verify 图档形状错配 ⇒ **设备核自旋整台钉死**(已修;含根因、复现与回归门)
- ⬜ [`devlog/serving/2026-10-26-leave-gap-frontend-handoff.md`](devlog/serving/2026-10-26-leave-gap-frontend-handoff.md) — leave-gap 前端联调交接:KV 引用解除、turn35 重复输出、turn38 压缩全量 prefill、视觉塔缓存复用
- ✅ [`devlog/serving/2026-11-26-agent-followup-ttft.md`](devlog/serving/2026-11-26-agent-followup-ttft.md) — agent 追问 TTFT 全案：split-KV 整块、RoPE 线程冗余修复、VLM host/塔重叠、图像指纹跨 clone 共享、image_evict 滑窗；native 1280×704 25 轮滑窗稳态中位 898ms（§18）
- ⬜ [`devlog/serving/2026-10-26-prefill-f16-shadow-3080实测.md`](devlog/serving/2026-10-26-prefill-f16-shadow-3080实测.md) — prefill FP8→F16 shadow:3080 TP2 +3~9%、1.265× attention、cap 预留修 OOM、相对数值门
- ✅ [`devlog/serving/2026-10-26-topk32-device-rep-penalty-handoff.md`](devlog/serving/2026-10-26-topk32-device-rep-penalty-handoff.md) — top-32 设备端 rep_penalty:H=256 committed history、固定图槽、先惩罚后 top-32、3080 A/B 与 kernel 对拍
- ⬜ [`devlog/serving/2026-10-26-prefill-longctx-attention-kv-thrash-handoff.md`](devlog/serving/2026-10-26-prefill-longctx-attention-kv-thrash-handoff.md) — 长上下文 prefill 交接:100k 内 FlashInfer attention 逼近硬件成本；200k 的 13s TTFT 主要是整链 KV 下沉/回灌（9s 级），准入/复用账待修；**2026-10-26 追加：下一会话只做 P0（准入/复用账）+ P2（f16 CTA64/换核），P1（capped f16 shadow）暂缓**
- ✅ [`devlog/serving/2026-11-03-abort-prefix-hit.md`](devlog/serving/2026-11-03-abort-prefix-hit.md) — 中断(断流/取消)后前缀缓存命中:Abort 不发布链 ⇒ 整段重算(5850 tok TTFT 2395→186 ms);中断落账 + `Release::publish`;生成段不入账(否则 `positioned` 关掉跨会话缓存)
- ✅ [`devlog/serving/2026-11-03-prefill-abort-keepalive.md`](devlog/serving/2026-11-03-prefill-abort-keepalive.md) — 长 prefill 期间断流引擎照跑完:流上零写入 ⇒ chunked 写不失败 ⇒ FIN 无人察觉(198495 tok 仍跑满);修**断流三源**(读半 `peek` FIN/RST 瞬时 + 保活帧兜无 FIN 掉线 + 投递失败)+ 中断点补拍边界快照(链发布了没快照 ⇒ `m_raw=1`)

## I. Performance and engineering (framework · device · pitfalls · bench reports)

- ⬜ [`devlog/perf/2026-12-01-longctx-draft-al-3080-交接.md`](devlog/perf/2026-12-01-longctx-draft-al-3080-交接.md) — 长上下文 DFlash2 AL 优化交接：压缩后 decode 台阶归因（AL 主变量）、双 3080 配置面、d7/d5/lookup/walk 实验矩阵与验收线
- ⬜ [`devlog/perf/perf-framework.md`](devlog/perf/perf-framework.md) — Performance framework: metrics + interpreter hooks
- ⬜ [`devlog/perf/optimization-candidates.md`](devlog/perf/optimization-candidates.md) — Optimization candidate ledger: prefill/decode candidates, verdicts, closed doors
- ⬜ [`devlog/perf/decode-cycle.md`](devlog/perf/decode-cycle.md) — decode cycle breakthrough (vLLM/SGLang comparison)
- ⬜ [`devlog/perf/hyperqwen-survey.md`](devlog/perf/hyperqwen-survey.md) — Single-24G-card 27B serving benchmark (gap verdict)
- ⬜ [`devlog/perf/device-command-ledger.md`](devlog/perf/device-command-ledger.md) — DeviceHandle: allocation ledger + command face
- ⬜ [`devlog/perf/stream-ordering.md`](devlog/perf/stream-ordering.md) — GPU-server cross-stream ordering
- ⬜ [`devlog/perf/alloc-naming.md`](devlog/perf/alloc-naming.md) — Named allocations + OOM dump
- ⬜ [`devlog/perf/log-framework.md`](devlog/perf/log-framework.md) — logger: event-stream outlet (level + tag + tee)
- ⬜ [`devlog/perf/test-architecture.md`](devlog/perf/test-architecture.md) — Test architecture (two classes, single entry point)
- ⬜ [`devlog/perf/test-macro.md`](devlog/perf/test-macro.md) — #[owl_test] procedural macro
- ⬜ [`devlog/perf/pitfalls-general.md`](devlog/perf/pitfalls-general.md) — Common development pitfalls
- ⬜ [`devlog/perf/pitfalls-cuda.md`](devlog/perf/pitfalls-cuda.md) — CUDA/Graph pitfall ledger
- ⬜ [`devlog/perf/owl-phase1-nn.md`](devlog/perf/owl-phase1-nn.md) — owl speed compilation (phase-1 nn path)
- ⬜ [`devlog/perf/qwen38-single-3090.md`](devlog/perf/qwen38-single-3090.md) — 27B single-card engine battle
- ⬜ [`devlog/perf/v1-fi-switch.md`](devlog/perf/v1-fi-switch.md) — All three attention phases moved to FI
- ⬜ [`devlog/perf/session-2026-10-14.md`](devlog/perf/session-2026-10-14.md) — 2026-10-14 prefill attention kernel swap: closing notes
- ⬜ [`devlog/perf/w4a16-prefill-bucket-ab.md`](devlog/perf/w4a16-prefill-bucket-ab.md) — W4A16 × prefill buckets A/B (no benefit, verdict)
- ⬜ [`devlog/perf/w4a8-prefill-bucket-ab.md`](devlog/perf/w4a8-prefill-bucket-ab.md) — W4A8 × prefill buckets A/B
- ⬜ [`devlog/perf/gguf-kvmem-decode-nsys.md`](devlog/perf/gguf-kvmem-decode-nsys.md) — GGUF × KVMem decode verdict (bandwidth wall)
- ⬜ [`devlog/perf/tp2-decode-fast.md`](devlog/perf/tp2-decode-fast.md) — TP2 decode fast path + W4A8 attribution + draft-pool ring (2026-10-22)
- ✅ [`devlog/perf/owl-dual-decode-operator-profile-2026-11-29.md`](devlog/perf/owl-dual-decode-operator-profile-2026-11-29.md) — 双 decode 算子归因：W1/W2 verify/propose、AR2 60/120KB 与 x8/x16、两阶段 finish NO-GO、OCR ignore_eos artifact（2026-11-29）
- ✅ [`devlog/perf/gguf-regression-2026-11-30.md`](devlog/perf/gguf-regression-2026-11-30.md) — GGUF IQ4_XS 回归：schema 缺键、64MiB 捕获 slab 越界、DFlash2/MTP std 与 MTP 图 slab 预算风险（2026-11-30）
- ✅ [`devlog/perf/gguf-optimization-2026-11-30.md`](devlog/perf/gguf-optimization-2026-11-30.md) — GGUF 单卡 INT8/FP8 裸测同速（std 差为 AL 噪声）、TP2 `tp_vocab_split` +31% decode；负结果与本地 TP2 档（2026-11-30）
- ✅ [`devlog/perf/single-3090-capacity-2026-11-30.md`](devlog/perf/single-3090-capacity-2026-11-30.md) — 单 3090 Ti 24G：IQ3 无 KVMem 真实上限 249.9k、AWQ+KVMem 262k 4.19× 超卖、IQ3+KVMem 262k 近稠密；均保留 DFlash2 d7 与视觉塔（2026-11-30）
- ✅ [`devlog/perf/single-3090-agent-followup-operator-2026-11-30.md`](devlog/perf/single-3090-agent-followup-operator-2026-11-30.md) — 单 3090 Ti：IQ3/IQ4 64k/128k 真实追问；128k 隔轮尾快照重算（TTFT 0.2s↔6.3s），CUPTI 拆 verify/propose/fold 与短后缀 attention 优化候选（2026-11-30）
- ✅ [`devlog/perf/int8-longctx-optimization-design-2026-11-30.md`](devlog/perf/int8-longctx-optimization-design-2026-11-30.md) — INT8 长上下文三阶段设计：MMQ2 prefill 定位、PTH8 8 行 pack、INT8 KV 质量/AL 案，含目标与验收门（2026-11-30）
- ✅ [`devlog/perf/gguf-prefill-m1-2026-11-30.md`](devlog/perf/gguf-prefill-m1-2026-11-30.md) — GGUF prefill M1：113k 交替 A/B，`gpu.kern` 4096 样本环截断还原后 MMQ2 实为 53.5s（IQ4_XS 27.1s），2.3s dtype 差 = 320W 功耗墙下 SM 时钟（INT8 1620 vs FP8 1740MHz），非核代码（2026-11-30）
- ✅ [`devlog/perf/gguf-j256-2026-11-30.md`](devlog/perf/gguf-j256-2026-11-30.md) — GGUF IQ4_XS J=256：完整 2048 chunk 反量化 16→8 次，113k prefill 4 次 **1253.7–1275.3 t/s（均值 1266）**、TTFT 89–90.5s，IQ3_S −18.8%；1k/8k/131k needle、4k spec-off parity、J64 尾块门全过；P0/split/iq3 快照修复已一起合入 main（2026-11-30）
- ✅ [`devlog/perf/gguf-main-merge-2026-11-30.md`](devlog/perf/gguf-main-merge-2026-11-30.md) — GGUF/iq3 主线合并结案：main `ec303ac0` 合入 J256/J8、P0、4×2048 split、GDN f16、单槽 Tail 快照修复；128k 1 槽 5 轮 cached 99.945–99.961%、260k f16 二轮 99.93%（2026-11-30）
- ✅ [`devlog/perf/pth8-feasibility-2026-11-30.md`](devlog/perf/pth8-feasibility-2026-11-30.md) — PTH8 资源复核：pth4 137 regs/384 threads/92.5KB；R=8 探针 166 regs/STACK 8B，但 SMEM 114.9KB > 3090 Ti 99KB/block opt-in，**现方案 NO-GO**；需 TILE=32 或单 K/V 缓冲重做（2026-11-30）
- ✅ [`devlog/perf/gguf-kvmem-optimization-2026-11-30.md`](devlog/perf/gguf-kvmem-optimization-2026-11-30.md) — GGUF × KVMem 专项：128k 隔轮重算 P0 修复、J=8 小 m MMQ2 复位（decode +4~5%）、IQ4 长上下文 FP8 AL 红利（113k decode 61→85 t/s）、短后缀 attention 与 Phase 0–4 路线（2026-11-30）
- ⬜ [`devlog/perf/dflash-optimization-handoff.md`](devlog/perf/dflash-optimization-handoff.md) — DFlash2 优化交接：lookup / W8A16 TC / 质量门 / NInfer K=1..15 (2026-10-23)
- 🟡 [`devlog/perf/tp-select-asymmetry-立案-2026-12-01.md`](devlog/perf/tp-select-asymmetry-立案-2026-12-01.md) — TP select 非对称：P0 拆账证实 2.9ms 是 peer propose 图完成等待（D2H 仅 0.15ms，P3 无效）；P1 select slab 64→4MiB/图，rank 差 127.985→7.985MiB；propose 图 nsys 定谳：span 2.879ms/kernel 2.844ms；lm_head W8A16 双缓冲 cp.async 0.941→0.928ms（−1.4%，仍 ~90% HBM 屋顶）（2026-12-01）

## J. Developer guide (how to change things)

- ⬜ [`devlog/dev/README.md`](devlog/dev/README.md) — Developer entry point (navigation for this directory)
- ⬜ [`devlog/dev/config.md`](devlog/dev/config.md) — Config chain: intent → derive → preflight → explain
- ⬜ [`devlog/dev/testing.md`](devlog/dev/testing.md) — Testing workflow v2
- ⬜ [`devlog/dev/fixtures.md`](devlog/dev/fixtures.md) — Fixtures and gating
- ⬜ [`devlog/dev/debug-tools.md`](devlog/dev/debug-tools.md) — Debugging quick reference
- ⬜ [`devlog/dev/profiling.md`](devlog/dev/profiling.md) — Profiler and measurement discipline

## K. Quality and agent behavior

- 🟡 [`devlog/quality/2026-12-02-hemmingway-loop-立案.md`](devlog/quality/2026-12-02-hemmingway-loop-立案.md) — Hemmingway agent loop quality立案：vLLM 与 owl 的有效采样差异（T=1.0/rep=1.0 vs T=.7/rep=1.05）、owl top-p 重均摊 vs vLLM 重归一化、复现件要求与 A/B 验收线（2026-12-02）
- 🟡 [`devlog/quality/2026-12-02-gguf-vs-w4a8-立案.md`](devlog/quality/2026-12-02-gguf-vs-w4a8-立案.md) — GGUF Q4_K_M vs AWQ W4A8 立案：GGUF d7 std（prefill 1874 / decode 134.8）与 AWQ d5 对照；真实前端 dump 已复现 `serp` 图 URL + `screenshot` 无解工具循环（纯文本模型），非 GGUF 格式特有；AWQ 外挂独立 SafeTensors 视觉塔已落地并实测（2026-12-02）
- 🟡 [`devlog/quality/2026-12-02-hemmingway-vision-numbered.md`](devlog/quality/2026-12-02-hemmingway-vision-numbered.md) — Hemmingway 视觉定位：12 个随机编号方块，中心点 12/12 命中、平均误差 5.22 px、计数与编号全对；自然图 4/4 按实际画面识别正确（资产文件名 cat/dog 错位）；现场 agent 长请求 `data:image=0`，前端把截图省略成 OCR/占位文本，导致点错（已定位为客户端能力声明问题）；首轮重复图片请求有 4 次 `SnapKey` 500（另案），2026-12-02
