# 快照密度模块 —— 召回性能 / 召回正确性对拍（2026-12-04）

> 工作树 `packages/owl-worktrees/hemingway-quality`（`fix/store-snapshot-lifetime`）。
> 3090 双卡被征用，本轮全程 **3080 双卡（20G ×2，TP2）**。
> 测试档 `profiles/_test-snap-density.local.toml`（8139）：ctx 120000 / 池 1940 MiB /
> host 8G / disk 8G / INT8 KV / greedy / spec off / vision off /
> `snap_device_slots=8`、`snap_tail_keep=8`、`snap_session_cap=30`。
> 工具：`tools/fixture/snap_recall.py`。

---

## 一、正确性：必须用「同进程自比」

**冷基线不能靠换 tag**：owl 的前缀缓存是内容寻址（跨会话共享块）。
只改开头的 tag 时，正文 12k 全部命中 —— 那不是冷跑（实测 `cached=8192`）。
冷基线只能由「清盘 + 新进程」给出。

**但跨进程冷跑本身不可复现**（本轮发现，见 §二）：同一 prompt、两次清盘新进程、
`cached=0` 的两次冷跑，输出在 ~40 token 处分歧。

所以正确性判据改为**同进程自比**：同 prompt、不同缓存路径（冷 vs 热、不同命中点），
按 greedy 逐字节比较（`content + reasoning_content`）。

### 1.1 结果（probe，density=128）

| 实验 | 命中 | 公共前缀 | 结论 |
|---|---|---|---|
| S1 尾锚点：冷跑(0) → 热跑(12128) | 12128 / 12164 tok | 513 / 513 字符全等 | **PASS** |
| S1 热跑 → 再热跑 | 12128 | 513 | **PASS** |
| S2 分叉：Fork 锚首次 → 再次 | 12128 | 382 | **PASS** |
| S3 中间网格点：12288 首次 → 再次 | 12288 | 495 | **PASS** |

S2/S3 的两次请求**命中长度不同**（各自链的尾锚 vs 旧锚），输出仍逐字节相同 ——
说明 GDN 递归态在不同恢复点给出同一续写。

### 1.2 跨重启

重启（盘保留）后：

```text
s1 第一次 cached=8192（盘锚点尚未全落）· 第二次 cached=12128（设备）
   ⇒ 两次输出相同
s3 第一次 cached=12288 · 第二次 cached=13984
   ⇒ 两次输出相同
```

即：**从盘恢复（8192/12288）与从设备恢复（12128/13984）输出一致**。
与"重启前进程内的输出"逐字节比较则不一致 —— 归因于 §二 的跨进程问题，不是快照错值。

---

## 二、新发现：跨进程 greedy 不可复现

```text
同 prompt（12162 tok）、清盘、新进程、cached=0：
  cold.json  → 输出 A
  cold2.json → 输出 B
公共前缀 121 字符（约 40 token），之后分歧（同一句思考的不同措辞）
```

同进程内多次请求完全一致（513 字符），所以不是采样器 RNG（greedy 走 argmax，
`sampler_on=false`），也不是快照错误。

候选根因（待查）：

```text
· KV 块的物理槽位分配随进程不同 ⇒ attention 归约顺序不同 ⇒ 浮点末位差异
  ⇒ greedy 在近似 tie 处翻转（前 40 token 全同，之后分叉，符合该形状）
· INT8 KV 反量化路径对块序的依赖
```

影响：**"跨进程逐字节一致"不能作为召回判据**；生产上同一 prompt 换进程重启
不保证同输出，但同进程内稳定。

---

## 三、召回性能：density 扫描

负载：3 会话 × 12k 文档，首轮带文档，之后每轮只追加短问答（agent 真实姿势），共 8 轮。
命中口径 = `cached / 上一轮 prompt`（本轮新增内容不该命中）。

| density | 命中 p50 | min | 耗时 p50 | 状态 |
|---|---|---|---|---|
| 64 | 99.5% | 99.0% | 1.66 s | ok |
| 128 | 99.4% | 99.0% | 1.80 s | ok |
| **256** | — | — | — | **HTTP 500（稳定复现 2/2）** |
| 512 | 99.5% | 98.7% | 1.62 s | ok |

（耗时 = 整请求墙钟，含 128 token decode ≈ 1.5–2.5 s；不是 TTFT。）

结论：**尾锚点主导的负载对密度不敏感**（64–512 都在 99.4–99.5%）。
这符合设计：密度服务的是回缩/分支/多会话轮转的**恢复点**，不是每轮尾锚。
density=256 的失败是槽位挤兑（§四），不是密度算错。

设计文档 §10.1（3090，3 会话 × 11.4K × 6 轮）的 98.8–99.7% 在 3080 上复现。

---

## 四、阻塞缺陷：槽位挤兑 → 硬 500

```text
[WARN] [executor] pump 错误: 快照槽选择拒绝: SnapKey(ChainHash(...))
[INFO] [executor] 弃置 turn 7(engine: 快照槽选择拒绝: ...)
→ HTTP 500
```

调用链：

```text
crates/engine/src/running/store_runtime.rs
  store_state_resident(key)            // Host/Disk → 回灌设备
    └ store_state_slot(key, &[key], true)
        for _ in 0..3:
            victim = snap_pick_slot(key, &snap_victim_order(&protect))
            └ Victim → displace + continue   // 3 次耗尽
        ⇒ Ok(None)                    // ← 硬失败
    ⇒ Err("快照槽选择拒绝")            // ← 500
```

触发条件：3 会话 × 12k、`snap_device_slots=8`、`density=256`。
density 64/128/512 同负载不触发（布局点更多 ⇒ 旧点被释放、槽周转更快）。

**与既有裁决冲突**：2026-12-01「缓存资产缺失 = 重算，不是拒绝服务；
唯一允许拒服务的是资源不足」。这里缓存恢复失败发生在 `begin` 之后，
绕过了 scheduler 的 `cache_asset_missing` 自检 ⇒ 直接 500。

修法（待做）：

```text
store_state_resident 返回 None ⇒ 上层退回 fresh（同 cache_asset_missing 路径），
清掉本 turn 已分配的 start 链，重算 prompt，不丢请求。
```

同轮观测到的其它告警（旧账，非本轮引入）：

```text
· [store] 快照无 KV 边界（配对失守）  每轮 2–3 条
· [store] 锚点落盘在边界 … 停(盘配额到顶) —— 8G 盘被 24k 链 checkpoint 填满
```

---

## 五、复现命令

```bash
# 正确性（同进程自比）
python3 tools/fixture/snap_recall.py probe
python3 tools/fixture/snap_recall.py probe_compare

# 跨重启：重启（保留 /tmp/owl_snap_disk*）后
python3 tools/fixture/snap_recall.py probe_restart
python3 tools/fixture/snap_recall.py probe_compare

# 性能（单档）
python3 tools/fixture/snap_recall.py perf --sessions 3 --turns 8 --ctx-tokens 12000

# 500 复现：density=256 + 上述 perf
```

清盘注意：引擎实际目录是 `disk_pool_dir` 加池后缀
（`/tmp/owl_snap_disk.int8-v2-token-major`），只清 `/tmp/owl_snap_disk` 会残留盘账
（实测 `adopt entries=2955`）。

---

## 六、结论与下一步

```text
✅ 密度模块的召回正确性成立：尾锚 / Fork / 中间网格 三种恢复点，
   同进程内与冷 prefill 逐字节一致；盘恢复与设备恢复输出一致。
✅ 召回性能在 3080 上复现设计值：3 会话轮转 99.4–99.5%，密度 64–512 无差异。
🔴 设备快照槽挤兑会 500（density=256 稳定复现）——必须先改成降级重算。
❓ 跨进程 greedy 不可复现（~40 token 后分歧）——另案，与快照无关。
```

下一步顺序：

1. 修 `store_state_resident` 的 None → fresh 降级（阻塞项，影响生产可用性）。
2. 修后复跑 density=256 的 perf，确认 500 消失、命中率回 99%+。
3. 设计文档 §10.9 的 6×40K 规模场景等 3090 归还后复测。

---

## 七、修复：加速面不许拒绝服务（2026-12-04 用户裁决）

用户裁决原文：

```text
"你单个请求，但凡你的请求的资源是足够的，你的这个请求能够被当前的这个显存池
 完全容纳，并且开始服务，那你为什么不进行这个调度呢？那说明你调度逻辑写的不对。"
```

### 7.1 根因（debug 日志定谳）

```text
[store] 腾位计划: why=Grow need_slots=0 snap_bytes=159252480 … disk=1(0) deny=None
[store]   逐票: snap Disk
[DEBUG] 钩子(Grow) 判 out=1 in=0 ⇒ … 快照 溢盘 0 / 跳过 1     ← ×3
[WARN]  pump 错误: 快照槽选择拒绝: SnapKey(...)
```

- 盘配额到顶（`锚点落盘…停(盘配额到顶)`）⇒ `spill_snap` 返回 false；
- `apply_verdict` 把它记成 `skipped_busy`，票**作废**；
- `store_state_slot` 的 `for _ in 0..3` 每轮重算同一张票、同一结果 ⇒ 耗尽 ⇒ `Ok(None)`；
- `store_state_resident` 把 `None` 变成 Err ⇒ turn 弃置 ⇒ HTTP 500。

`density=256` 时布局点更少、设备槽周转慢，2/2 稳定复现。

### 7.2 三处修复

```text
① crates/store/src/store_core/state.rs
   SnapDropPlan.forced + plan_drop_snap_forced()；commit_drop_snap 对 forced
   跳过 snap_drop_allowed / holder 子集复核（层一致性仍校验）。
   facade: Store::plan_drop_snap_forced()

② crates/engine/src/running/store_runtime.rs::store_state_slot
   · 硬面 = {本次恢复键} ∪ {活跃 turn 的 last_snap} ∪ extra_snaps —— 绝不丢；
   · 遍历全部槽位（cap*2+4 轮），被硬面/失败钉住的候选进入 protect，换下一个；
   · Turn pin 分支允许 supersede 时不再 return None，改为换候选；
   · 每步用 snap_used 前后差判“是否真腾出”；无进展 ⇒ forced drop 一张旧快照。

③ crates/engine/src/running/memory/verdict.rs（Snap→Disk）
   盘写不进去且仍在设备层 ⇒ forced drop（丢加速面），不再只 skipped；
   已在宿主/盘 ⇒ 只清设备镜像槽。票不再作废，重试因此有进展。
```

### 7.3 复测（3080，density=256，同一 3×12k×8 负载）

| 指标 | 修复前 | 修复后（两次清盘复跑） |
|---|---|---|
| HTTP 500 | **2/2** | **0/2** |
| 命中 p50 | — | 99.5%（min 99.0，无 <90% 轮） |
| 强制丢弃旧快照 | — | 12 次/轮（路径确实被走到） |
| 耗时 p50 | — | 1.48–1.55 s |

正确性回归（probe，同进程自比）：

```text
S1 冷(32) → 热(12128)             逐字节相同
S2 分叉 Fork 锚                   逐字节相同
S3 中间点 8192 → 再次 13984       逐字节相同（不同命中长度，同输出）
```

单测：

```text
cargo test -p owl-store --lib                          304 passed（+1 forced-drop）
cargo test -p owl-engine --lib snap                    11 passed / 2 failed
  ⇒ 合并前回归后 13/13 全绿（见 §九）
cargo clippy -p owl-store -p owl-engine --all-targets  干净（仅 owl-models 存量 warning）
```

### 7.4 剩余审计（缓存/恢复路径逐条）

| 路径 | 失败条件 | 现行为 | 判定 |
|---|---|---|---|
| 快照 Host/Disk → 设备槽 | 槽满 + 盘满 | 强制丢旧快照腾位 | ✅ 已修 |
| housekeeping Snap→Disk | 盘配额到顶 | 票降级 forced Drop | ✅ 已修 |
| 恢复键 plan 后被逐出 | 竞态 | `cache_asset_missing` ⇒ fresh | ✅ 已有 |
| KV 回灌块缺失（盘读失败/账病） | 内容真缺失 | Err | 真故障（非“资源够”） |
| `plan_onload` 二次腾位仍无槽 | KV 槽不足 | Err | 准入已预留 start 链 |
| 设备 swap 失败 | 硬件 | Err | 真故障 |

---

## 八、store 测试台账集中化（2026-12-04）

### 8.1 一个入口

```text
crates/store/tests/README.md          ← 测试地图（每个门在哪、断言什么）
crates/store/tests/store_scenarios.rs ← 计划面场景台账（S01–S12，秒级）
```

`store_scenarios.rs` 的纪律：**先打印计划，再断言票的形状**。
每个场景 `--nocapture` 直接看到：

```text
[plan:S01] out=2 in=0 deny=-
    Snap SnapKey(ChainHash(161)) Drop
    Kv   ChainHash(...) Host span=1
[layout:S09] points=[2048, 3840] roles=[Fork, Tail] eff=128 degraded=true missing=0
```

这正是线上排障时的第一手面：事故几乎都不是“最终账错了”，而是“票出得不对”。

### 8.2 新门抓到的两个计划面缺陷（已修）

```text
① Disk 票不记设备侧“腾出字节”
   轮 1.5 的 Snap::Disk 只加 got_host_snap，不加 got_snap ⇒
   设备快照缺口没凑够也不 deny（静默欠账）。S11 抓到。
   修：Disk 分支 `got_snap += c.bytes`（仅非 HostPressure）。

② deny 的乐观口径太宽
   旧：只要本轮出过一张 relief 票就不 deny（“下一拍还能继续”）。
   实际盘位只有 1、需求 3 张时，下一拍已无盘可写 ⇒ 缺口永远补不上。
   S11 抓到。
   修：`relief_has_next = (host_relief || host_relief_host) && (disk_kv > 0 || disk_snap > 0)`。
```

### 8.3 回归

```text
cargo test -p owl-store --lib                 304 passed
cargo test -p owl-store --test store_e2e       19 passed
cargo test -p owl-store --test store_scenarios 12 passed（S01–S12）
cargo test -p owl-store --test snap_state         5 passed
cargo clippy -p owl-store --all-targets         0 warning
cargo test -p owl-engine --lib snap            13/13 全绿（见 §九的合并回归）
```
## 九、合并主干前的回归（2026-12-04）

分支 rebase 到 `main` 后跑 `cargo test -p owl-engine --lib`（单线程）：
**312 基线全绿 → 本分支 8 红**。根因与修复：

```text
① apply_verdict 末尾无条件 reconcile_snapshot_layers()
   它把“无 KV 边界”的快照出账 —— 测试里手工注册的快照没有边界块，
   刚沉到 Host 就被删（8 红中的 6 个）。
   修：reconcile_snapshot_layers(drop_unpaired)；
       apply_verdict 传 false（只做层内容对账），boot/idle 传 true。

② boot 期 same 规则
   盘上快照回填后立刻被“无 KV 边界”出账 ⇒ disk_adopt 门红。
   修：boot 也传 false；配对失守交给召回路径（恢复不了 ⇒ fresh 重算）。

③ plan_boot_disk_trim 强制要求快照盘腿接线
   只开 KV 盘层的小档在 boot 直接 Invariant ⇒ 3 个 disk 门红。
   修：快照腿未接线且盘上无快照 ⇒ 占位值；盘上有快照却无腿仍响亮拒。
```

回归结果（合并后在 `main` 上复跑）：

```text
cargo test -p owl-store                        305 + 5 + 19 + 12 全绿
cargo test -p owl-engine --lib（全量单线程）   311 passed / 0 failed
cargo test -p owl-engine --lib snap            13 passed / 0 failed
cargo clippy -p owl-store -p owl-engine        干净
```

---

## 十、池满场景收口（2026-12-04）

用户裁决：**“池够就不允许拒绝单个服务”**。本轮把“执行期资源耗尽 ⇒ turn
弃置 500”这条出口完整查了一遍。

### 10.1 实测：池满时不再拒绝

3080 TP2，池 3750 块（ctx 120k），单请求需求均 ≤ 池：

| 场景 | 单请求 | 池里已有 | 结果 |
|---|---|---|---|
| 3 × 50k 不同内容 | 1563 块 | 池满（150k tok） | 全部成功，后续轮命中 99.9% |
| 3 × 60k 不同内容 | 1875 块 | 池满（180k tok） | 全部成功（43–44s 冷灌） |
| 单会话 60k → 90k → 60k | 1875/2812 块 | 上一轮旧链 | 全部成功，无 500 |
| 三池压力后 tiers | — | — | GPU 25.1G · 宿主 8108/8192 · 盘 720/8192 |

### 10.2 那条 500 的成因（已不复现）

旧脚本每轮重发正文 ⇒ 单会话链一路涨到 60k 且 `cached=0`；保护面把**自己的
旧链**整条钉住（`protect_chains=1905`），可逐面 ≈ 0 ⇒ `ensure_start_chain`
纯分配要 1900 块、空闲 0 ⇒ turn 弃置。

合并后的驱逐路径（`evict_cold_sessions` + 冷会话卸载）已覆盖：同样的
“不同内容、cached=0、池满”形状实测全部成功。

### 10.3 最后一道出口（代码收口）

`ensure_start_chain` 的第二次腾位仍失败时，现在明确二分：

```text
需求块数 > 池总量            ⇒ Err("容量不足：本请求需 N 块 > 池总量 M 块")
池够且本轮 cached == 0       ⇒ 先把本会话旧链归还缓存面
                              （reset_session_for_rebuild）
                             → evict_cold_sessions(need, 保护本会话)
                             → sync_pool_account → 重试 ensure_for_len
```

判据是用户裁决的直接翻译：**池装得下就必须腾出来服务**；只有真超池才拒，
且拒绝信息带具体数字（不是执行期弃置）。

单测/实测：engine 全量 313 全绿；真机 60k→90k→60k 走正常路径，
兜底日志 0 次（说明它是防御面，不是常用路径）。

### 10.4 顺带

```text
[WARN] 空转 checkpoint 失败: 资源耗尽:共享宿主层越界
       需 1085440B（驻留 5189488640 + 在飞 51 块）
```

3×60k 把 8G 宿主占满后，空转 checkpoint 落不下 —— 内容仍在设备/盘，
只少一次落盘机会，不影响服务。若要继续压，可把宿主池调大或让
checkpoint 在越界时安静跳过（现在已 WARN 不失败）。
