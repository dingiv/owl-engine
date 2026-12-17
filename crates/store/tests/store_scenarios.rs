//! **store 迁移计划场景台账（2026-12-04）**
//!
//! 这一份文件只做一件事：**用 store 自己出的「迁移计划」当判据**。
//! 每个场景都把 plan 逐票打出来（`[plan:…]`，`--nocapture` 可见），再断言
//! 票的**形状**（sink / 张数 / 顺序 / 保护面）—— 因为线上事故几乎都不是
//! “最终账错了”，而是“**票出得不对**”：
//!
//! ```text
//! 2026-12-04  HTTP 500 的真根因：
//!   盘配额到顶 ⇒ Snap→Disk 票永远作废 ⇒ 三次重试同一张票 ⇒ 槽位死锁
//!   ⇒ 断言「所有 Disk 票都有可写的盘位」本可以在单测里拦住它。
//! ```
//!
//! ## 纪律
//!
//! - **只测 store**（`plan_capacity` / `snap_plan` / 账），不碰 engine / GPU；
//! - 每个场景先 `dump_plan` 再断言，失败时看日志即可定位；
//! - 断言“不出现什么票”与断言“出现什么票”同等重要（反例票最贵）。
//!
//! ## 场景表
//!
//! | 编号 | 场景 | 断言的核心 |
//! |---|---|---|
//! | S01 | 设备满 + 宿主满 + 盘满 + 可丢快照 | 不 deny；只出 Drop 票 |
//! | S02 | 盘位 0 时的快照票 | 不得出 `Snap::Disk`（作废票） |
//! | S03 | 盘满、KV 要位、宿主有快照 | KV 零票，快照先死 |
//! | S04 | Transient + Durable 混合 | Transient 只 Drop 且排最前 |
//! | S05 | 保护面（活跃 turn 的恢复点） | out 里绝不含它 |
//! | S06 | 多角色出序 | History → Tail → Fork（Fork 最后） |
//! | S07 | 同一状态重复 plan | 逐字节稳定（防抖动） |
//! | S08 | 所有出票都可兑现 | 无“计划有票、执行无层” |
//!
//! 其余 store 用例的地图见 `crates/store/tests/README.md`。

use owl_cpu::CpuFace;
use owl_iface::contract::Dtype;
use owl_iface::DeviceClient;
use owl_store::{
    plan_capacity, BlockClass, KvBlockStore, ChainHash, EvictOut, KvBlockConfig, LruPolicy, Need, NeedWhy,
    PieceSpec, PoolLayout, Room, SnapDurability, SnapKey, SnapRole, StateStore, Tier,
};

const PIECE_ELEMS: usize = 64;
const PIECE_BYTES: usize = PIECE_ELEMS * 4;
const PAGE_TOKENS: usize = 32;
const BLOCK_BYTES: usize = PIECE_BYTES * 2;

// ───────────────────────────── fixtures ─────────────────────────────

async fn pieces(face: &mut CpuFace, slots: usize) -> Vec<PieceSpec> {
    let mut out = Vec::new();
    for _ in 0..2 {
        let b = face
            .alloc(Dtype::F32, PIECE_ELEMS * slots, "plans")
            .await
            .expect("池块");
        out.push(PieceSpec {
            buf: b,
            stride_bytes: PIECE_BYTES,
        });
    }
    out
}

/// 开一条 KV 块账房并把设备槽**全部占满**（每条链 1 块）。
async fn saturate_device(
    face: &mut CpuFace,
    slots: usize,
    host_bytes: usize,
) -> (KvBlockStore, Vec<ChainHash>) {
    let ps = pieces(face, slots).await;
    let mut l = KvBlockStore::open(KvBlockConfig {
        slots,
        block_tokens: PAGE_TOKENS,
        block_bytes: BLOCK_BYTES,
        cache: owl_store::CachePolicy::Cap(slots + 4),
        host_bytes,
        class: BlockClass::KvPage,
        label: "scenarios",
    })
    .expect("构造块账房");
    l.attach_pool(PoolLayout {
        class: BlockClass::KvPage,
        epoch: 1,
        pieces: ps,
    })
    .expect("注册布局");
    let mut chains = Vec::new();
    for base in 0..slots {
        let toks: Vec<u32> =
            ((base * 4000) as u32..(base * 4000) as u32 + PAGE_TOKENS as u32).collect();
        let mut table = Vec::new();
        l.ensure_for_len(&mut table, toks.len()).expect("块表");
        l.register_chain(&toks, &table).expect("登记");
        let hit = l.match_prefix(&toks).expect("命中");
        l.release_table(&mut table).expect("归还");
        chains.extend(hit.hashes);
    }
    assert_eq!(l.slots_free(), 0, "设备应已占满");
    (l, chains)
}

fn room(host_kv: usize, host_snap: usize, disk_kv: usize, disk_snap: usize) -> Room {
    Room {
        host_enabled: true,
        host_kv_slots: host_kv,
        host_snap_slots: host_snap,
        disk_kv_slots: disk_kv,
        disk_snap_slots: disk_snap,
        disk_enabled: true,
        bulk_drop_when_tier_full: false,
    }
}

fn snap(
    state: &mut StateStore,
    raw: u64,
    tier: Tier,
    dur: SnapDurability,
    role: SnapRole,
    session: u64,
) -> SnapKey {
    let k = SnapKey::at_boundary(ChainHash::new(raw));
    state.register_snap_owned_role(k, BLOCK_BYTES, tier, dur, session, PAGE_TOKENS, role);
    k
}

/// **打印计划**（用户指定的第一手调试面）。`--nocapture` 时可见。
fn dump_plan(tag: &str, v: &owl_store::Verdict) {
    eprintln!(
        "[plan:{tag}] out={} in={} deny={}",
        v.out.len(),
        v.in_.len(),
        v.deny.as_deref().unwrap_or("-")
    );
    for o in &v.out {
        match o {
            EvictOut::Kv { chain, sink, span } => {
                eprintln!("    Kv   {chain:?} {sink:?} span={span}")
            }
            EvictOut::Snap { key, sink } => eprintln!("    Snap {key:?} {sink:?}"),
        }
    }
}

// ───────────────────────────── S01 ─────────────────────────────

/// **三池全满 + 只有快照可丢 ⇒ 不许 deny**（加速面替服务挡刀）。
#[tokio::test]
async fn s01_stacked_pressure_drops_snapshots_never_denies() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 2, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    // 宿主两张可用快照（软 holder ⇒ 允许 Drop）。
    snap(
        &mut state,
        0xA1,
        Tier::Host,
        SnapDurability::Durable,
        SnapRole::History,
        7,
    );
    snap(
        &mut state,
        0xA2,
        Tier::Host,
        SnapDurability::Durable,
        SnapRole::Tail,
        7,
    );

    // 宿主满、盘满、KV 也要 1 槽。
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(1, NeedWhy::Grow),
        &[],
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S01", &v);

    assert!(v.deny.is_none(), "有可丢面就不许 deny：{:?}", v.deny);
    assert!(!v.out.is_empty(), "必须有票");
    assert!(
        !v.out.iter().any(|o| matches!(
            o,
            EvictOut::Snap {
                sink: owl_store::Sink::Disk,
                ..
            }
        )),
        "盘位 0 不得出 Snap::Disk：{:?}",
        v.out
    );
    // 快照先于 KV 被逐（KV 是恢复面）。
    let first_kv = v.out.iter().position(|o| matches!(o, EvictOut::Kv { .. }));
    let last_snap = v
        .out
        .iter()
        .rposition(|o| matches!(o, EvictOut::Snap { .. }));
    if let (Some(k), Some(s)) = (first_kv, last_snap) {
        assert!(s < k, "快照必须先让位（snap_last={s} < kv_first={k}）");
    }
}

// ───────────────────────────── S02 ─────────────────────────────

/// **盘位 0 时不许出 `Snap::Disk` 票** —— 作废票会引爆重试死锁（2026-12-04 500）。
#[tokio::test]
async fn s02_no_snapshot_disk_ticket_without_disk_room() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 1, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    // 宿主有快照、宿主已满、盘位 0。
    snap(
        &mut state,
        0xB1,
        Tier::Host,
        SnapDurability::Durable,
        SnapRole::History,
        9,
    );
    snap(
        &mut state,
        0xB2,
        Tier::Host,
        SnapDurability::Durable,
        SnapRole::History,
        9,
    );

    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(1, NeedWhy::Grow),
        &[],
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S02", &v);

    assert!(
        !v.out.iter().any(|o| matches!(
            o,
            EvictOut::Snap {
                sink: owl_store::Sink::Disk,
                ..
            }
        )),
        "盘位 0 不得出 Snap::Disk（执行必作废）：{:?}",
        v.out
    );
    assert!(
        v.out.iter().any(|o| matches!(
            o,
            EvictOut::Snap {
                sink: owl_store::Sink::Drop,
                ..
            }
        )),
        "盘位 0 时快照只能 Drop：{:?}",
        v.out
    );
}

// ───────────────────────────── S03 ─────────────────────────────

/// **设备快照槽挤兑 + 盘/宿主全满 ⇒ 逐快照，KV 零票**。
///
/// 设备层 KV 槽与快照槽是两套独立槽位：快照挤兑只能由快照自己让位。
/// 本门锁死"别把 KV 卷进来"（KV 是恢复面）与"必须出 Drop 票、不许 deny"。
#[tokio::test]
async fn s03_snap_slot_pressure_drops_snaps_only() {
    let mut face = CpuFace::new();
    let (kv, chains) = saturate_device(&mut face, 2, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    for (i, raw) in [0xC1u64, 0xC2, 0xC3].into_iter().enumerate() {
        snap(
            &mut state,
            raw,
            Tier::Gpu,
            SnapDurability::Durable,
            SnapRole::History,
            10 + i as u64,
        );
    }
    let need = Need {
        slots: 0,
        snap_bytes: BLOCK_BYTES,
        host_kv_slots: 0,
        host_snap_slots: 0,
        why: NeedWhy::Grow,
    };
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        need,
        &chains,
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S03", &v);

    assert!(v.deny.is_none(), "有可丢快照就不许 deny：{:?}", v.deny);
    assert!(
        !v.out.iter().any(|o| matches!(o, EvictOut::Kv { .. })),
        "快照挤兑不得卷进 KV：{:?}",
        v.out
    );
    assert!(
        v.out.iter().any(|o| matches!(
            o,
            EvictOut::Snap {
                sink: owl_store::Sink::Drop,
                ..
            }
        )),
        "必须逐快照：{:?}",
        v.out
    );
}

// ───────────────────────────── S04 ─────────────────────────────

/// **Transient 快照只 Drop，且排最前**（生成段快照不下沉，§9.1(6)a）。
#[tokio::test]
async fn s04_transient_is_dropped_first_and_never_offloaded() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 2, BLOCK_BYTES * 4).await;
    let mut state = StateStore::new(1, 0);
    let t = snap(
        &mut state,
        0xD1,
        Tier::Gpu,
        SnapDurability::Transient,
        SnapRole::History,
        11,
    );
    let h = snap(
        &mut state,
        0xD2,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::History,
        11,
    );

    // 宿主有位：Durable 应该 Host，Transient 只能 Drop，且顺序在前。
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(1, NeedWhy::Grow),
        &[],
        &[],
        room(BLOCK_BYTES * 4, 4, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S04", &v);

    let idx_t = v
        .out
        .iter()
        .position(|o| matches!(o, EvictOut::Snap { key, .. } if *key == t));
    let idx_h = v
        .out
        .iter()
        .position(|o| matches!(o, EvictOut::Snap { key, .. } if *key == h));
    if let Some(i) = idx_t {
        assert!(
            matches!(
                v.out[i],
                EvictOut::Snap {
                    sink: owl_store::Sink::Drop,
                    ..
                }
            ),
            "Transient 只能 Drop：{:?}",
            v.out[i]
        );
        if let Some(j) = idx_h {
            assert!(i < j, "Transient 应排在 Durable 前");
        }
    } else {
        // 缺口被别的票覆盖也可以（只要 Transient 没被 Host/Disk）。
        assert!(
            !v.out.iter().any(
                |o| matches!(o, EvictOut::Snap { key, sink: owl_store::Sink::Host | owl_store::Sink::Disk } if *key == t)
            ),
            "Transient 绝不下沉：{:?}",
            v.out
        );
    }
}

// ───────────────────────────── S05 ─────────────────────────────

/// **保护面（活跃 turn 的恢复点）绝不出现在 out 票里**。
#[tokio::test]
async fn s05_protected_restore_point_never_ticketed() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 2, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    let keep = snap(
        &mut state,
        0xE1,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::Tail,
        12,
    );
    let spare = snap(
        &mut state,
        0xE2,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::History,
        12,
    );

    let need = Need {
        slots: 0,
        snap_bytes: BLOCK_BYTES,
        host_kv_slots: 0,
        host_snap_slots: 0,
        why: NeedWhy::Grow,
    };
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        need,
        &[],
        &[keep],
        room(0, BLOCK_BYTES * 4, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S05", &v);

    assert!(
        !v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Snap { key, .. } if *key == keep)),
        "保护面不得出票：{:?}",
        v.out
    );
    assert!(
        v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Snap { key, .. } if *key == spare)),
        "非保护的 History 应被选中：{:?}",
        v.out
    );
}

// ───────────────────────────── S06 ─────────────────────────────

/// **出序**：History → Tail → Fork（Fork 是分支唯一入口，最后被逐）。
#[tokio::test]
async fn s06_victim_order_is_history_then_tail_then_fork() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 3, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    let fork = snap(
        &mut state,
        0xF1,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::Fork,
        13,
    );
    let tail = snap(
        &mut state,
        0xF2,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::Tail,
        13,
    );
    let hist = snap(
        &mut state,
        0xF3,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::History,
        13,
    );

    let need = Need {
        slots: 0,
        snap_bytes: BLOCK_BYTES * 3,
        host_kv_slots: 0,
        host_snap_slots: 0,
        why: NeedWhy::Grow,
    };
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        need,
        &[],
        &[],
        room(0, BLOCK_BYTES * 8, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S06", &v);

    let order: Vec<SnapKey> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Snap { key, .. } => Some(*key),
            _ => None,
        })
        .collect();
    assert_eq!(
        order,
        vec![hist, tail, fork],
        "出序必须 History → Tail → Fork：{:?}",
        v.out
    );
}

// ───────────────────────────── S07 ─────────────────────────────

/// **同一状态重复 plan 必须逐字节稳定**（防“每拍抖一张票”）。
#[tokio::test]
async fn s07_plan_is_deterministic_for_identical_state() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 3, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    for (i, raw) in [0x11u64, 0x22, 0x33].into_iter().enumerate() {
        snap(
            &mut state,
            raw,
            Tier::Gpu,
            SnapDurability::Durable,
            SnapRole::History,
            20 + i as u64,
        );
    }
    let need = Need::kv(2, NeedWhy::Grow);
    let a = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        need,
        &[],
        &[],
        room(0, BLOCK_BYTES * 8, 0, 0),
    )
    .expect("plan A");
    let b = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        need,
        &[],
        &[],
        room(0, BLOCK_BYTES * 8, 0, 0),
    )
    .expect("plan B");
    dump_plan("S07-a", &a);
    dump_plan("S07-b", &b);
    assert_eq!(
        format!("{:?}", a.out),
        format!("{:?}", b.out),
        "计划必须稳定"
    );
    assert_eq!(a.deny, b.deny);
}

// ───────────────────────────── S08 ─────────────────────────────

/// **每一张出票都必须能兑现**：Disk 票有盘位、Host 票有宿主位。
///
/// 这条门专门防 2026-12-04 的 500：`Snap::Disk` 票在盘位 0 时仍被出，
/// 执行必然作废 ⇒ 重试死锁。
#[tokio::test]
async fn s08_every_ticket_has_an_executable_tier() {
    let mut face = CpuFace::new();
    let (kv, _chains) = saturate_device(&mut face, 2, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    snap(
        &mut state,
        0x71,
        Tier::Host,
        SnapDurability::Durable,
        SnapRole::History,
        31,
    );
    snap(
        &mut state,
        0x72,
        Tier::Gpu,
        SnapDurability::Durable,
        SnapRole::History,
        31,
    );

    for (disk_snap, disk_kv, host_kv, host_snap) in [(0usize, 0usize, 0usize, 0usize), (2, 2, 2, 2)]
    {
        let r = room(host_kv, host_snap, disk_kv, disk_snap);
        let v = plan_capacity(
            &kv,
            &state,
            &LruPolicy,
            Need::kv(1, NeedWhy::Grow),
            &[],
            &[],
            r,
        )
        .expect("plan_capacity");
        dump_plan(&format!("S08-d{disk_snap}"), &v);
        let n_disk_snap = v
            .out
            .iter()
            .filter(|o| {
                matches!(
                    o,
                    EvictOut::Snap {
                        sink: owl_store::Sink::Disk,
                        ..
                    }
                )
            })
            .count();
        let kv_disk_span: usize = v
            .out
            .iter()
            .filter_map(|o| match o {
                EvictOut::Kv {
                    sink: owl_store::Sink::Disk,
                    span,
                    ..
                } => Some(*span),
                _ => None,
            })
            .sum();
        let n_host_snap = v
            .out
            .iter()
            .filter(|o| {
                matches!(
                    o,
                    EvictOut::Snap {
                        sink: owl_store::Sink::Host,
                        ..
                    }
                )
            })
            .count();
        assert!(
            n_disk_snap <= r.disk_snap_slots,
            "Disk 快照票 {n_disk_snap} > 盘位 {}：{:?}",
            r.disk_snap_slots,
            v.out
        );
        assert!(
            kv_disk_span <= r.disk_kv_slots,
            "Disk KV span {kv_disk_span} > 盘位 {}：{:?}",
            r.disk_kv_slots,
            v.out
        );
        assert!(
            n_host_snap <= r.host_snap_slots,
            "Host 快照票 {n_host_snap} > 宿主位 {}：{:?}",
            r.host_snap_slots,
            v.out
        );
    }
    // 顺带：宿主满+盘满时 deny 必须是 None（有可丢面）。
    let v = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(1, NeedWhy::Grow),
        &[],
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S08-z", &v);
    assert!(v.deny.is_none(), "可丢面存在却 deny：{:?}", v.deny);
}

// ───────────────────────────── S09 / S10（布局规划面） ─────────────────────────────

fn snap_cfg(density_pages: usize, tail_keep: usize, cap: usize) -> owl_store::SnapPlanCfg {
    owl_store::SnapPlanCfg {
        density_pages,
        device_slots: 8,
        tail_keep,
        session_cap: cap,
        pin_fork: true,
    }
}

/// 打印布局计划（与 `dump_plan` 同用途：第一手调试面）。
fn dump_layout(tag: &str, p: &owl_store::SnapPlan) {
    eprintln!(
        "[layout:{tag}] points={:?} roles={:?} eff={} degraded={} missing={}",
        p.points, p.roles, p.effective_density_pages, p.degraded, p.missing_anchors
    );
}

/// **预算压到只剩锚点：锚点一个不少，间距降级并如实报 `degraded`**。
#[test]
fn s09_anchor_budget_squeeze_degrades_density_never_drops_anchors() {
    const PAGE: usize = 32;
    let tail = 120 * PAGE; // 3840 tok
    let fork = 64 * PAGE; // 2048 tok
    let cands: Vec<usize> = (4..=110).map(|k| k * PAGE).collect();
    let forks = [fork];
    let have = [fork]; // 分叉已拍 ⇒ 缺口口径应为 0

    // ① 预算 = 锚点数（tail + fork）：不应出任何 History。
    let cfg = snap_cfg(4, 2, 2);
    let input = owl_store::SnapPlanInput {
        page: PAGE,
        tail_at: tail,
        matched: 0,
        candidates: &cands,
        forks: &forks,
        have: &have,
        budget_slots: 2,
    };
    let p = owl_store::plan_snap_layout(&cfg, &input);
    dump_layout("S09-a", &p);
    assert_eq!(p.points, vec![fork, tail], "只留锚点");
    assert!(p.degraded, "池被削到只剩锚点 ⇒ 必须如实报 degraded");
    assert_eq!(p.missing_anchors, 0, "已拍的分叉不算缺口");

    // ①b 预算不限（0）⇒ 网格全保留、不降级。
    let free = owl_store::plan_snap_layout(
        &snap_cfg(4, 2, 0),
        &owl_store::SnapPlanInput {
            page: PAGE,
            tail_at: tail,
            matched: 0,
            candidates: &cands,
            forks: &forks,
            have: &have,
            budget_slots: 0,
        },
    );
    dump_layout("S09-free", &free);
    assert!(!free.degraded, "不限预算不应降级");
    assert!(free.points.len() > 2, "不限预算应保留网格/候选点");

    // ② 预算再压到 2 但间距放大：候选池被清空，锚点仍是两个。
    let cfg2 = snap_cfg(4, 0, 2);
    let p2 = owl_store::plan_snap_layout(&cfg2, &input);
    dump_layout("S09-b", &p2);
    assert_eq!(p2.points, vec![fork, tail], "锚点不参与配额竞争");

    // ③ 预算 1（比锚点还少）：锚点仍全部保留（设计：锚点优先于预算）。
    let cfg3 = snap_cfg(4, 0, 1);
    let p3 = owl_store::plan_snap_layout(&cfg3, &input);
    dump_layout("S09-c", &p3);
    assert!(
        p3.points.contains(&tail) && p3.points.contains(&fork),
        "锚点不许被预算削掉：{:?}",
        p3.points
    );
    assert!(p3.degraded, "预算不足必须报 degraded");
}

/// **绝对网格跨轮稳定**：链从 96 页长到 200 页，旧网格点原地不动。
#[test]
fn s10_grid_points_do_not_move_when_tail_grows() {
    const PAGE: usize = 32;
    let cfg = snap_cfg(8, 2, 0); // 每 8 页一个点
    let short = owl_store::plan_snap_layout(
        &cfg,
        &owl_store::SnapPlanInput {
            page: PAGE,
            tail_at: 96 * PAGE,
            matched: 0,
            candidates: &[],
            forks: &[],
            have: &[],
            budget_slots: 0,
        },
    );
    let long = owl_store::plan_snap_layout(
        &cfg,
        &owl_store::SnapPlanInput {
            page: PAGE,
            tail_at: 200 * PAGE,
            matched: 0,
            candidates: &[],
            forks: &[],
            have: &[],
            budget_slots: 0,
        },
    );
    dump_layout("S10-short", &short);
    dump_layout("S10-long", &long);
    for at in &short.points {
        assert!(
            long.points.contains(at),
            "旧网格点 {at} 在链增长后消失了：{:?}",
            long.points
        );
    }
    // 且相邻网格点间距严格 = density_pages（均匀）。
    for w in long.points.windows(2) {
        assert_eq!(w[1] - w[0], 8 * PAGE, "间距必须均匀：{:?}", long.points);
    }
}

// ───────────────────────────── S11 / S12（超发与报文） ─────────────────────────────

/// **票数不得超过层容量**：盘位 1、三张待沉快照 ⇒ 只出 1 张 Disk，deny 报清缺口。
#[tokio::test]
async fn s11_disk_tickets_never_overcommit_room() {
    let (kv, _chains) = saturate_device(&mut CpuFace::new(), 2, BLOCK_BYTES * 2).await;
    let mut state = StateStore::new(1, 0);
    for (i, raw) in [0x31u64, 0x32, 0x33].into_iter().enumerate() {
        snap(
            &mut state,
            raw,
            Tier::Host,
            SnapDurability::Durable,
            SnapRole::History,
            40 + i as u64,
        );
    }
    let need = Need {
        slots: 0,
        snap_bytes: BLOCK_BYTES * 3,
        host_kv_slots: 0,
        host_snap_slots: 0,
        why: NeedWhy::Grow,
    };
    let v = plan_capacity(&kv, &state, &LruPolicy, need, &[], &[], room(0, 0, 0, 1))
        .expect("plan_capacity");
    dump_plan("S11", &v);

    let disk = v
        .out
        .iter()
        .filter(|o| {
            matches!(
                o,
                EvictOut::Snap {
                    sink: owl_store::Sink::Disk,
                    ..
                }
            )
        })
        .count();
    assert_eq!(disk, 1, "盘位 1 ⇒ 最多一张 Disk 票：{:?}", v.out);
    let deny = v.deny.as_deref().unwrap_or("");
    assert!(!deny.is_empty(), "缺口没凑够必须 deny 并报数");
    assert!(
        deny.contains("短"),
        "deny 必须给出“短多少”（可读的账，不是笼统拒绝）：{deny}"
    );
}

/// **无需求 = noop；无票可出 = deny 带具体数字**（不许空拒绝）。
#[tokio::test]
async fn s12_noop_and_deny_are_explicit() {
    let (kv, chains) = saturate_device(&mut CpuFace::new(), 1, BLOCK_BYTES * 2).await;
    let state = StateStore::new(1, 0);

    // ① 零需求 ⇒ 无票、无 deny。
    let noop = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(0, NeedWhy::Grow),
        &[],
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S12-noop", &noop);
    assert!(noop.is_noop(), "零需求必须 noop：{:?}", noop);

    // ② 设备满 + 唯一 KV 全保护 + 无宿主/盘 ⇒ 真凑不够 ⇒ deny 带数字。
    let denied = plan_capacity(
        &kv,
        &state,
        &LruPolicy,
        Need::kv(1, NeedWhy::Grow),
        &chains,
        &[],
        room(0, 0, 0, 0),
    )
    .expect("plan_capacity");
    dump_plan("S12-deny", &denied);
    assert!(denied.out.is_empty(), "无票可出：{:?}", denied.out);
    let why = denied.deny.as_deref().unwrap_or("");
    assert!(why.contains("短"), "deny 必须报缺口数字：{why}");
    assert!(why.contains("KV 需求 1 槽"), "deny 必须说明需求方：{why}");
}
