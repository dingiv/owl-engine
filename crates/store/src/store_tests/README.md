# store 测试地图（2026-12-04 集中整理）

> 目标：**一个入口**能回答“store 的某条规则有没有门、门在哪、断言什么”。
> 原则：**用计划（Verdict / SnapPlan）当判据**，不只断言最终账 ——
> 线上事故几乎都是“票出得不对”而不是“账记错”。
>
> 快速跑：

```bash
cargo test -p owl-store --lib                  # 域内单测（store_core/tests/*，304 项）
cargo test -p owl-store --test store_scenarios # 计划面场景台账（12 项，秒级）
cargo test -p owl-store --test store_e2e       # 无卡端到端（真字节搬运）
cargo test -p owl-store --test snap_state        # 状态快照域三层化
cargo test -p owl-engine --lib snap            # engine 执行臂（会真搬 mock 设备）
```

---

## 一、计划面场景台账（首选入口）

`tests/store_scenarios.rs` —— 每个场景先打印计划（`[plan:…]` / `[layout:…]`），
再断言**票的形状**。`--nocapture` 直接看调试日志。

| 编号 | 用例 | 断言 |
|---|---|---|
| S01 | `s01_stacked_pressure_drops_snapshots_never_denies` | 三池全满 + 可丢快照 ⇒ 不 deny；无 `Snap::Disk`；快照先于 KV |
| S02 | `s02_no_snapshot_disk_ticket_without_disk_room` | 盘位 0 绝不出 `Snap::Disk`（作废票 = 500 的根因） |
| S03 | `s03_snap_slot_pressure_drops_snaps_only` | 设备快照槽挤兑 ⇒ 只逐快照，KV 零票 |
| S04 | `s04_transient_is_dropped_first_and_never_offloaded` | Transient 只 Drop 且排最前 |
| S05 | `s05_protected_restore_point_never_ticketed` | 保护面（恢复点）绝不出现在 out |
| S06 | `s06_victim_order_is_history_then_tail_then_fork` | 出序 History → Tail → Fork |
| S07 | `s07_plan_is_deterministic_for_identical_state` | 同一状态重复 plan 逐字节稳定 |
| S08 | `s08_every_ticket_has_an_executable_tier` | 每张票都有可兑现的层（防作废票） |
| S09 | `s09_anchor_budget_squeeze_degrades_density_never_drops_anchors` | 预算压到锚点数 ⇒ 锚点全留 + `degraded` 如实 |
| S10 | `s10_grid_points_do_not_move_when_tail_grows` | 绝对网格跨轮稳定 + 间距均匀 |
| S11 | `s11_disk_tickets_never_overcommit_room` | 盘位 1 + 需求 3 ⇒ 只出 1 张，deny 报缺口 |
| S12 | `s12_noop_and_deny_are_explicit` | 零需求 noop；真凑不够时 deny 带具体数字 |

---

## 二、域内单测（`src/store_core/tests/`，按账域分）

### admin.rs —— 准入 / 预留 / 通用账

```text
admission_plan_is_dry_run_then_commit_changes_state
plan_admission_reports_non_admit_without_touching_store
admission_counts_full_grant_of_existing_turns
evict_then_is_rejected_when_all_candidates_are_protected
all_protected_without_host_is_rejected
finish_turn_releases_admission_grants_and_row
finish_orphan_turns_closes_entries_outside_live_set
ensure_for_len_consumes_grant_and_release_returns_it
ensure_for_len_refunds_grant_on_pool_exhaustion
open_rejects_unmeasured_budget_and_geometry
recall_semantics_are_the_store_core_business
grant_ledger_keeps_kinds_separate
```

### kv.rs —— KV 块账房（链 / 保护面 / 出序 / 搬运）

```text
tree_account_excludes_shared_prefix_from_executable_bytes
tree_account_marks_pinned_device_leaf
prune_session_collapses_all_branches_then_shared_prefix
prune_session_to_depth_keeps_anchor_prefix
plan_need_merges_both_domains_and_respects_protect
protected_prefix_caps_drop_span_and_blocks_whole_chain_offload
protected_active_turn_floor_is_never_evicted
evict_anchor_snapshot_is_extra_and_evictable
snap_victim_order_is_the_plan_order
plan_kv_offload_relieves_host_before_lending_slots
plan_kv_offload_blocks_relieves_host_before_lending_slots
cold_deep_branch_collapses_in_one_planning_round
drop_span_stays_one_when_a_content_preserving_tier_exists
bulk_flag_lets_a_tier_short_chain_collapse_in_one_round
prune_branch_stops_at_the_branch_point
kv_register_chain_owned_records_session_and_depth
swap_kv_moves_device_slot_from_out_to_incoming
swap_kv_works_when_host_is_exactly_full
partially_hosted_leaf_keeps_lru_priority
partially_hosted_device_prefix_goes_to_host_not_drop
```

### state.rs —— 状态快照域（快照生命周期 / 强制丢弃 / 配对）

```text
drop_snap_asset_clears_host_and_state
shared_host_snapshot_rekey_is_rejected_before_moving_content
release_shared_snapshot_keeps_content_until_last_holder
reuse_face_trims_to_snapshot_boundary_and_keeps_tail_for_prefill
rekey_snap_moves_host_content_without_copy
plan_need_moves_durable_snapshot_to_host_when_room
plan_drop_snap_is_side_effect_free_and_commit_rechecks_holders
forced_drop_plan_ignores_soft_holders_and_commit_drops_them   ← 2026-12-04 新增
plan_drop_snap_rejects_shared_and_invariant_reports_missing_host
soft_held_snapshot_prefers_host_then_drop_without_lower_tier
plan_need_never_offloads_transient_snapshot
snapshot_offload_evicts_kv_host_when_shared_pool_full
snap_offload_reuses_host_block_near_capacity
host_pressure_demotes_disk_backed_snapshot_instead_of_dropping_it
snap_kv_pair_queries_both_directions_and_reports_orphans
```

### disk.rs —— 盘腿（溢写 / adopt / 配额 / 不逐 KV）

```text
plan_need_spills_host_kv_to_disk_when_host_full
host_pressure_skips_gpu_to_host_and_emits_disk_only
host_free_slots_is_counted_in_chain_slots_under_tp
disk_block_is_the_host_slot_under_tp
host_fill_relieves_cold_copy_when_full
plan_need_prunes_cold_host_chain_to_make_room_for_device_chain
plan_need_spills_host_snapshot_to_disk_but_not_transient
host_pressure_keeps_kv_and_snapshot_goals_independent
host_chain_candidates_anchor_at_leaf_and_require_whole_chain
adopt_disk_chains_rebuilds_tree_from_index
disk_eviction_skips_active_sessions_first
adopt_disk_chains_uses_index_tags
adopt_disk_chains_truncates_at_missing_content
snap_disk_evict_forgets_state_only_when_disk_was_last_copy
snap_disk_drop_paths_are_handed_to_engine
abort_snap_onload_keeps_disk_tier_when_disk_copy_exists
host_stage_reserve_protects_whole_batch
host_stage_reserve_refuses_without_victims_without_partial_evict
plan_need_host_prune_respects_protected_pending_chain
offload_scoped_does_not_drop_pending_host_prefix
disk_backed_chain_drop_does_not_count_as_host_missing
dropped_disk_backed_chain_becomes_an_unlink_and_leaves_the_ledger
disk_backed_rebind_still_drops_stale_host_copy
host_spill_never_evicts_the_request_own_prefix_to_disk
plan_need_counts_spare_host_buffers_as_available
```

### report.rs —— 报告面

```text
report_surfaces_both_domains_and_faces
report_host_used_includes_kv_block_host_blocks
index_registers_into_the_ledger_and_balances
```

---

## 三、无卡端到端（`tests/store_e2e.rs` / `snap_kv_block_store.rs`）

`store_e2e.rs`（真字节搬运，engine 式编排样板）：

```text
offload_and_batch_reload_without_gpu
chain_offload_moves_head_to_tail_and_batch_reloads
per_block_offload_skips_live_block_without_vetoing_others
pressure_offloads_without_deficit_and_prefers_host
grow_need_is_absolute_free_slots_not_deficit
host_room_between_goal_and_chain_span_prunes_host_first
no_disk_tier_collapses_chain_that_cannot_fit_host
host_prune_uses_multi_block_span
host_room_target_sums_the_lru_prefix
busy_shared_prefix_collapses_unshared_tail_in_one_ticket
owned_recompute_leaves_no_host_ghost
single_session_offload_and_reload_roundtrip
two_sessions_alternate_offload_and_reload_roundtrip
two_active_sessions_block_migration_until_one_rotates_out
gpu_only_planner_drops_without_lower_tier
host_relief_evicts_snapshots_before_kv
three_pool_planner_spills_host_to_disk_before_dropping_device
snapshot_cascade_spills_host_before_dropping_gpu
two_tier_host_snapshot_relief_respects_role
```

`snap_kv_block_store.rs`（状态快照域三层化）：

```text
snapshot_offload_and_reload_is_byte_identical
snap_host_shares_kv_host_pool
transient_snapshot_is_not_offloadable
recapture_drops_stale_host_copy
host_eviction_respects_snap_role_before_lru
```

`cascade_100k.rs`：10 万 token 的三层级联压测（GPU→Host→Disk→Drop）。

---

## 四、engine 侧执行臂（store 出计划、engine 执行）

在 `crates/engine/src/tests.rs`，与 store 计划配对阅读：

```text
fault_drop_restore_snapshot_falls_back_to_fresh
restore_slot_under_pressure_evicts_instead_of_rejecting   ← 2026-12-04 新增
idle_node_offloads_device_snapshot_via_store_plan
snapshot_spill_does_not_evict_kv_when_disk_full
state_slot_spills_host_snapshot_to_disk_before_drop
snapshot_victim_follows_store_order
idle_anchor_eviction_keeps_snapshot_prefix
turn_records_session_ownership_for_kv_and_snaps
```

> ✅ 2026-12-04 合并前回归：13/13 全绿（`idle_node_offloads…` /
> `state_slot_spills…` 曾红，根因是 `apply_verdict` 末尾无条件按“无 KV 边界”
> 出账；改为 `reconcile_snapshot_layers(false)` 后转绿）。

---

## 五、真机对拍（`tools/fixture/snap_recall.py`）

计划面覆盖不到的部分（GDN 状态恢复、TTFT、跨重启）用真机：

```bash
python3 tools/fixture/snap_recall.py probe        # 同进程自比（S1 尾锚 / S2 分叉 / S3 中间点）
python3 tools/fixture/snap_recall.py probe_compare
python3 tools/fixture/snap_recall.py perf --sessions 3 --turns 8 --ctx-tokens 12000
```

证据与实测数据：`docs/devlog/serving/2026-12-04-snap-density-召回对拍.md`。

---

## 六、加新门的三条纪律

```text
1. 先 dump 计划再断言：失败时日志要能直接回答“出了什么票、为什么”。
2. 反例票与正例票同等重要：断言“不得出现 Snap::Disk（盘位 0）”
   比断言“出现了 Drop”更能防事故。
3. 一条门只锁一个计划性质；组合压力另开场景编号（Sxx），
   不要把五个性质塞进一个 assert 链。
```

---

## 七、真机端到端场景（A/B/C 多会话 · 树形分叉 · 三池灌满）

无卡单测覆盖“计划/账”；下面这组**真机**场景覆盖“多会话轮转 + 树形召回 +
容量墙”，统一入口 `tools/fixture/snap_recall.py`（与 store 账同口径）。
环境：3080 TP2 · ctx 120000（池 3750 块）· INT8 KV · spec/vision 关 · greedy ·
`snap_device_slots=8` / `tail_keep=8` / `density=128` / host 8G / disk 8G。

### E1 三会话轮转（A/B/C 各自追问）

```bash
python3 tools/fixture/snap_recall.py perf --sessions 3 --turns 8 --ctx-tokens 12000
```

```text
拓扑    A/B/C 各 12k 文档；首轮带文档，之后每轮只追加短问答
判据    后续轮命中（cached / 上一轮 prompt）≥ 99%；无 500
实测    p50 99.4–99.5% · min 99.0% · 耗时 p50 1.48–1.80s
```

### E2 树形分叉 + 叶追问（3 根 × 2 叶）

```bash
python3 tools/fixture/snap_recall.py tree \
    --sessions 3 --leaves 2 --turns 3 --ctx-tokens 12000
```

```text
拓扑    A/B/C 各一棵 12k 根，每根 2 片叶；叶优先轮转（A0,B0,C0,A1,B1,C1,…）
        root 末块有 2 个 child ⇒ Fork 锚；回问到某叶必须命中该叶自己的链
判据    每叶 cached ≥ 上一轮 prompt − 4 页（尾锚点小尾巴）；无 500
实测    p50 99.2% · min 98.9% · max 99.5% · 耗时 p50 1.97s
```

### E3 三池灌满后回问（压力面）

```bash
python3 tools/fixture/snap_recall.py tree \
    --sessions 3 --leaves 2 --turns 3 --ctx-tokens 12000 \
    --pressure 2 --pressure-tokens 30000
```

```text
拓扑    在 E2 之后灌 2 × 30k 无关 prompt（各 ~20s prefill），把设备/宿主/盘推满，
        再逐叶回问
实测    回问 p50 98.9% · min 98.8% · max 99.8%
        tiers: GPU 25.1G · 宿主 8108/8192 MiB · 盘 720/8192 MiB
        0 弃置 / 0 次“快照槽选择拒绝”
```

### E4 池满不拒绝（单请求需求 ≤ 池）

```bash
# 3 × 50k 不同内容（150k tok > 池 120k）
python3 tools/fixture/snap_recall.py perf --sessions 3 --turns 2 --ctx-tokens 50000
```

```text
判据    单请求需求 ≤ 池总量 ⇒ 必须服务（驱逐其它会话缓存 + 下沉宿主）
实测    3×50k → 全成功，后续轮命中 99.9%
        3×60k → 全成功（43–44s 冷灌）
        单会话 60k → 90k → 60k → 全成功，0 弃置
真超池  需求块数 > 池总量 ⇒ 明确“容量不足”错误（带 need/total 数字）
```

### E5 双会话并发门（原有脚本）

```bash
python3 tools/fixture/two_session_concurrency.py --port 8139
```

```text
P0 cold / P1 repeat / P2 cross / P3 grow / P4 recall / P5 final
判据（脚本内置）：同会话重复 ≥ 0.90；跨会话 ≥ 0.85；被下沉后召回 ≥ 0.85
```

### E6 召回正确性对拍（同进程自比）

```bash
python3 tools/fixture/snap_recall.py probe
python3 tools/fixture/snap_recall.py probe_compare
```

```text
S1 尾锚点        冷跑(0) → 热跑(12128)          逐字节一致
S2 分叉          Fork 锚首次 → 再次              逐字节一致
S3 中间网格点    12288 首次 → 13984（不同命中长度）逐字节一致
跨重启           盘恢复(8192/12288) → 设备恢复    两次输出相同
```

### 判读纪律

```text
1. 命中口径 = cached / 上一轮 prompt（不是本轮 prompt —— 新增内容本不该命中）
2. 冷基线必须“清盘 + 新进程”，换 tag 会把正文 12k 也命中（内容寻址）
3. 跨进程逐字节一致不可作判据（greedy 前 ~40 token 相同、之后可漂移）；
   正确性用“同进程自比”
4. 真机档必须先看 /debug/vram 三池：host/disk 满时的“下沉/丢弃”是设计行为
```
