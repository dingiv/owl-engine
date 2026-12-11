# MoE 专家账 + 换页审计（含内核事件环）— 2026-12-11

> 工作树：`packages/owl-worktrees/qwen4-D`（分支 feat/qwen4-gguf）。
> 目标：MoE 专家「多少在显存 / 多少在 host、每次换页顶掉了谁、顶得对不对」要能
> **被人看见**，而**决策仍留在 GPU 内核**（性能优先）。审计逻辑下沉到 store（账房）。

## 1. 三层分工（谁拥有什么）

| 层 | 位置 | 职责 |
|---|---|---|
| 内核 | `crates/kernels/cu/elems/moe_paged.cu` | 落户/驱逐 + 把已观测事实写进 host-mapped `stat` 块（零 D2H） |
| 账房 | `crates/store/src/{moe.rs, moe_audit.rs}` | 分布账（谁在哪）+ 审计账（它怎么动的、判定），**零 I/O、零设备** |
| 搬运 | `crates/engine/src/running/turn_runtime.rs::audit_moe_turn` | turn 末只读 host 映射块 → 喂 store → 打日志；不做判断 |

`store/plan.rs` 的报错文案同步改成「先看 census 再判」（三条判据），避免把
「账本外显存」误判成 MoE 漏页。

## 2. `stat` 块布局（host 声明，内核照抄）

`stat` 是 **host-mapped** 的 u32 块（`host_alloc`，GPU 直写、host 直读）：

```
[0]              n_miss（最近一步）
[1]              rows_miss
[2..10)          (n,rows)×{≤8,≤16,≤26,≤64} 分布
[10..16)         保留（0）
[16, 16+E)       专家路由行数累积（热度直方图；只有 plan 核累加）
base = 16+E
[base+0]         累计换页事件条数（单调；环写游标 = 条数 % 容量）
[base+1]         环容量（**host 写**；0 = 不记 —— 测试夹具）
[base+2]         记录步长（**host 写**，必须 ≥ 5）
[base+3+i*stride+{0..4}]  (step, in, out, out_lastuse, kind)
                 kind: 0 空闲槽改嫁 / 1 单波 LRU / 2 多波覆盖
```

**为什么容量/步长由 host 给**：两侧各写一份常量迟早不配对（内核写 5 字、host 按 4 字读
⇒ 越界写穿别的块）。现在只有一个产地：`PagedStat::{host_words,init_ring}`；
`host_alloc` 之后必须调 `init_ring`（`host_alloc` 不清零，内核不做校验）。

常量：`MOE_EVICT_STRIDE = 5`、`MOE_EVICT_CAP = 64`（每层 64 条；40 层 ≈ 51 KB）。

内核写点三处：单波 LRU 受害槽（kind=1）、多波空闲槽改嫁（kind=0）、多波覆盖（kind=2）。
只有 thread 0 写（落户本身串行）⇒ 无原子；**稳态全命中不写**（不进快路）。

## 3. 审计账（`owl_store::moe_audit`）

- `MoeAuditSample { turn, step, layer, miss, hot: Vec<u32>, evict_total, evict_ring }`
  —— engine 只搬原始字；`top_hot` 由账房自己从 `hot` 取（降序截断 5）。
- **去重**：内核环是累积态、采样是 turn 末快照 ⇒ 按每层 `evict_total` 的单调数取新增；
  `total` 倒退 = 重新 boot（`evict_resets` 计数），不重复入账。
- **缺口显式记账**：一个采样内新事件 > 环容量 ⇒ `moves_unseen`（不静默当「没发生」）。
- **顶掉更热**：`hot[out] > hot[in]` ⇒ `moves_hotter`。口径是 **turn 末累积值对账**，
  所以它是**策略提示**（LRU 的取舍是否偏热），不是错误。
- **未知 kind**：`MoeMoveKind::Unknown(w)`，计入 `moves_unknown`（布局脱钩的唯一信号），
  `verdict.malformed` 汇总它 + 形状不配对样本。
- **有界**：采样环 `cap`（boot 开 4096）+ 换页事件环同 cap；满了覆盖最老并计 `dropped / move_dropped`。
- 形状校验：`hot` 非空必须长 `== E`；`evict_ring.len() > evict_total` 直接判 malformed。

## 4. 打印（`[moe-audit]`，turn 末；`[probes] moe_audit` + `moe-audit` feature 双闸）

```
[moe-audit] turn 2: 采样 80 次（每 turn 每层一条）· **末步**换入合计 43 · 末步有换入的采样 26/80
  · 末步换入最多: 层5:5次 层3:4次 层22:3次 · 越界采样 0 · 环内 80 条（已过期覆盖 0 条）
  ‖ 换页事件（累计）3342（空闲槽 0 / LRU 3342 / 多波 0）· 顶掉更热的 311 次
  · 事件环内 3342 条（覆盖丢 0 条） · 未入账（一个采样内新事件超环容量）133 条
  ‖ 判定: 账在显存 7040 个 / 槽占用 7040 个 ⇒ 自洽 ; 越界 0 ; 换页异常 0 ; 热度面 有
[moe-audit] turn 2: 最热专家(累计路由行数): 层8/e151×1136 层24/e38×1121 ...
[moe-audit] turn 2: 换页 turn2 层39 · step 44 · 换入 e219（累计 1 行）← 顶出 e55（累计 8 行, 末次 step 23）· 单波 LRU〔比来者更热〕
```

**口径必须写清的两处**（踩过）：
1. `miss`（`stat[0]`）是**最近一步**的快照，不是 turn 累计 ⇒ 摘要写「**末步**换入合计」；
   turn 级真值看「换页事件（累计）」。
2. K=E 全驻留档**没有热度面**（plan 核不下发）⇒ 最热行显式打印「（无 —— 本档没有 plan 核…）」
   而不是空白/0；boot 期 `attach_paged` 已有 `[paged]` 警告。
3. turn 末 `adaptive` 重平衡搬的页**不是 plan 核做的** ⇒ 不进事件环；发生 >0 次时
   显式打 `[paged] turn N adaptive 重平衡: k 次换槽（不在内核换页事件环里）`。

## 5. 判据与实测

单元（`cargo test -p owl-store --lib moe_audit`，12 条全绿）：
环有界/过期/序号不重置、判定自洽、越界丢弃、形状不配对拒绝、峰值、
**按累计条数去重**、**超容量缺口计数**、**未知 kind 计异常**、**条数回退=重新 boot**、
**无热度面说明**、**环比 total 长 ⇒ malformed**。

内核独立门（真机 4080 / `plan_evict_ring`，`cargo test --release -p owl-kernels
--test moe_paged_plan_bench plan_evict_ring`，`OWL_TEST_DEVICE=3`）：
全命中不写（游标 0）；单波 1 条（step/in/out/out_lastuse/kind 逐字断言）；多波一轮
**128 条**（E−K，环容量 64 ⇒ 覆盖、游标 129）。

真机打印（396 行日志，4080，`--set probes.moe_audit=true`）：

| 档 | 几何 | 结果 |
|---|---|---|
| GGUF `gguf-4080.local.toml`（K=E） | 40×E256/K256 | 换页 0、热度「无」、账自洽 10240/10240 |
| AWQ `qwen4-35b-a3b-4080.toml --set store.moe.device_slots=176` | 40×E256/K176 | 2 turn 累计 **3342** 条事件（全 LRU）、顶掉更热 **311**、最热 e151×1136、账自洽 7040/7040 |

代价：审计只读 host 映射块（零 D2H、零同步），稳态全命中内核不写事件；
无换页档（K=E）开销 = 0。事件写本身在单发台子上测：1-miss 档 400 发
**2.604 µs/发（环开）vs 2.599 µs/发（环关）** ⇒ +5 ns/事件，噪声内
（发射固定成本 ~2.6 µs 占绝对多数）。

## 6. 已知缺口（未做）

1. **store 的 `plan_step/commit_step` 仍未接热路径**（换页决策在设备端 plan 核）；
   审计账只记账，不参与决策。
2. `adaptive` 重平衡的换槽不在事件环里（见 §4-3），只打次数。
3. 每层事件环 64 条：一个 turn 内超过 64 次的层会丢事件（`moves_unseen` 显式计数）；
   需要逐事件全量时把 `MOE_EVICT_CAP` 调大（每层 +40 B/条）。
4. K=E 档热度面恒 0（plan 核不下发）⇒ `profile`/`adaptive` 在 K=E 下无意义（boot 已警告）。
5. MTP 草稿层的专家 bank 未登记进 MoE 账（528 MiB，另议）。

## 7. 复现

```bash
# 编译（审计档）
cargo build --release -p server --no-default-features --features arch-sm89,moe-audit
# K=E 档（GGUF）
SKIP_STD=1 PORT=8189 bash roadmap.local/scripts/engines-4080/owl_4080.sh audit_gguf \
  profiles/gguf-4080.local.toml --set probes.moe_audit=true
# K<E 档（AWQ 分页，真换页）
SKIP_STD=1 PORT=8190 bash roadmap.local/scripts/engines-4080/owl_4080.sh audit_awq \
  profiles/qwen4-35b-a3b-4080.toml --set probes.moe_audit=true --set store.moe.device_slots=176
grep '\[moe-audit\]' /tmp/owl_serve_audit_awq.log
```
