use super::*;

/// **T0/T1 树形账**：共享前缀是 `children > 0`，不能算进可执行叶面。
///
/// `movable_bytes` 会把两块共享前缀也算成“可搬”（refs==1），旧准入就是
/// 拿这个数许诺 `EvictThen`；`tree_account` 必须只把两条叶尾算成可执行。
#[test]
fn tree_account_excludes_shared_prefix_from_executable_bytes() {
    let mut r = core(2);
    let shared = toks(64); // 2 块共享前缀
    let mut b = shared.clone();
    b.extend(900u32..932); // B 的第 3 块
    let mut c = shared.clone();
    c.extend(940u32..972); // C 的第 3 块
    for t in [&shared[..], &b[..], &c[..]] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }

    let a = r.kv_blocks.tree_account();
    assert_eq!(a.nodes, 4, "2 共享 + B/C 各 1 条尾巴：{a:?}");
    assert_eq!(a.leaves, 2, "只有 B/C 的尾巴是叶：{a:?}");
    assert_eq!(a.shared_nodes, 2, "共享前缀 2 块都是非叶：{a:?}");
    assert_eq!(a.bound_leaves, 2);
    assert_eq!(a.evictable_leaves, 2);
    assert_eq!(a.evictable_leaf_bytes, 2 * BLOCK_BYTES);
    assert_eq!(
        a.executable_bytes,
        2 * BLOCK_BYTES,
        "叶→分叉点只到各自尾巴，禁止把共享前缀算两次：{a:?}"
    );
    assert_eq!(
        a.shared_prefix_bytes,
        2 * BLOCK_BYTES,
        "共享前缀设备面必须单列：{a:?}"
    );
    assert_eq!(
        r.kv_blocks.movable_bytes(),
        4 * BLOCK_BYTES,
        "字节账仍会高估（旧口径），这正是需要 tree_account 的原因"
    );
}

/// 设备叶被会话持着（`refs == 2`）⇒ `pinned_leaves`，不能算可执行。
#[test]
fn tree_account_marks_pinned_device_leaf() {
    let mut r = core(1);
    let tokens = toks(64); // 2 块，表不归还 ⇒ 每块 refs=2
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记");

    let a = r.kv_blocks.tree_account();
    assert_eq!(a.leaves, 1);
    assert_eq!(a.bound_leaves, 1);
    assert_eq!(a.evictable_leaves, 0, "refs=2 不可直接 Drop：{a:?}");
    assert_eq!(a.pinned_leaves, 1, "应归到 pinned：{a:?}");
    assert_eq!(a.evictable_leaf_bytes, 0);
    assert_eq!(a.executable_bytes, 0);
    assert_eq!(
        a.shared_prefix_bytes, BLOCK_BYTES,
        "两块里只有父块是非叶：{a:?}"
    );
}

/// **T4 整会话分支塌缩**：同一会话的两条叶尾都走完后，父共享前缀才会
/// 变成新叶；只 prune 单个 `session_tail_hash` 会停在分叉点、腾 0 页。
#[test]
fn prune_session_collapses_all_branches_then_shared_prefix() {
    let mut r = core(2);
    let shared = toks(64); // 2 块共享前缀
    let mut b = shared.clone();
    b.extend(900u32..932);
    let mut c = shared.clone();
    c.extend(940u32..972);
    for t in [&b[..], &c[..]] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks
            .register_chain_owned_tagged(t, &table, 7, &[])
            .expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    assert_eq!(r.kv_blocks.tree_account().nodes, 4);
    assert_eq!(r.kv_blocks.slots_free(), 60, "4 块设备驻留");

    let dropped = r
        .kv_blocks
        .prune_session(7, usize::MAX)
        .expect("整会话 prune");
    assert_eq!(dropped, 4, "两条尾巴 + 共享前缀全部塌缩");
    assert_eq!(r.kv_blocks.tree_account().nodes, 0);
    assert_eq!(r.kv_blocks.slots_free(), 64);
}

/// **T4 锚点深度**：只削深度 > keep 的叶/分支，锚点前缀必须保留。
#[test]
fn prune_session_to_depth_keeps_anchor_prefix() {
    let mut r = core(2);
    let shared = toks(64); // 2 块锚点前缀
    let mut b = shared.clone();
    b.extend(900u32..932);
    let mut c = shared.clone();
    c.extend(940u32..972);
    for t in [&b[..], &c[..]] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks
            .register_chain_owned_tagged(t, &table, 7, &[])
            .expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    assert_eq!(r.kv_blocks.tree_account().nodes, 4);

    // keep=2 块 = 只保留共享前缀；两条尾巴都必须删。
    let dropped = r
        .kv_blocks
        .prune_session_to_depth(7, 2, usize::MAX)
        .expect("锚点 prune");
    assert_eq!(dropped, 2, "只丢深度 3 的两条尾巴");
    let a = r.kv_blocks.tree_account();
    assert_eq!(a.nodes, 2, "锚点前缀 2 块保留：{a:?}");
    assert_eq!(a.leaves, 1, "共享前缀变成叶");
    assert_eq!(a.executable_bytes, 2 * BLOCK_BYTES);
    assert_eq!(r.kv_blocks.slots_free(), 62);

    // 再 prune 同一锚点 = 幂等；不能继续删锚点。
    let again = r
        .kv_blocks
        .prune_session_to_depth(7, 2, usize::MAX)
        .expect("锚点 prune 幂等");
    assert_eq!(again, 0);
    assert_eq!(r.kv_blocks.tree_account().nodes, 2);

    // keep=1 才允许继续向根削一块。
    let dropped = r
        .kv_blocks
        .prune_session_to_depth(7, 1, usize::MAX)
        .expect("锚点下移");
    assert_eq!(dropped, 1, "keep=1 时只多削第 2 块");
    assert_eq!(r.kv_blocks.tree_account().nodes, 1);
    assert_eq!(r.kv_blocks.slots_free(), 63);
}

#[test]
fn plan_need_merges_both_domains_and_respects_protect() {
    let mut r = core(2);
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("会话表归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let b = r.kv_blocks.tail_hash(&tb, 1).expect("B 身份");
    let row = r
        .snapshot
        .state
        .borrow_row(crate::tier::Owner::Turn(1))
        .expect("借行");
    r.snapshot
        .state
        .return_row(row, Some(SnapKey::at_boundary(ChainHash::new(9))))
        .expect("快照");

    // 压力节点(= 零缺口也搬):KV 1 槽 + 状态快照域 162MB(一张快照)
    let v = r
        .plan_need(
            Need {
                slots: 1,
                snap_bytes: 162_000_000,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected {
                chains: vec![a],
                snaps: vec![],
                active_sessions: Vec::new(),
            },
        )
        .expect("计划");
    assert!(v.deny.is_none(), "可搬面充足:{:?}", v.deny);
    assert!(
        v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Kv { chain, .. } if *chain == b)),
        "B 是可沉链(A 被 protect):{v:?}"
    );
    assert!(
        v.out.iter().any(|o| o.is_snap()),
        "状态快照域必须同表出票:{v:?}"
    );
    assert!(
        v.out
            .iter()
            .all(|o| !matches!(o, EvictOut::Kv { chain, .. } if *chain == a)),
        "protect 的链绝不出票:{v:?}"
    );
}

/// **保护是块级，不是叶级**：链根被点名保护时，整链不得 offload；
/// 唯一的出路是从叶向内 Drop，且 span 必须停在保护块之前。
#[test]
fn protected_prefix_caps_drop_span_and_blocks_whole_chain_offload() {
    let mut r = core_no_host(1);
    let tokens = toks(256); // 8 块
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 256).expect("块表");
    // 同一会话自己的旧链：根块是本次复用前缀（保护），其余尾块可 Drop。
    r.kv_blocks
        .register_chain_owned_tagged(&tokens, &table, 7, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");

    let root = r.kv_blocks.tail_hash(&tokens, 1).expect("根块身份");
    let v = r
        .plan_need(
            Need {
                slots: 4,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected {
                chains: vec![root],
                snaps: vec![],
                active_sessions: vec![7],
            },
        )
        .expect("计划");
    assert!(v.deny.is_none(), "可丢尾 7 块，不应 deny:{:?}", v.deny);
    assert!(
        !v.out.iter().any(|o| matches!(
            o,
            EvictOut::Kv {
                sink: Sink::Host,
                ..
            }
        )),
        "根块被保护 ⇒ 整链不得下沉:{v:?}"
    );
    let drops: Vec<usize> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv {
                sink: Sink::Drop,
                span,
                ..
            } => Some(*span),
            _ => None,
        })
        .collect();
    assert!(
        drops.iter().any(|s| *s <= 7),
        "Drop span 必须被根块截住（≤7），得 {drops:?}"
    );
}

#[test]
fn protected_active_turn_floor_is_never_evicted() {
    let mut r = core(1);
    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记");
    let chain = r.kv_blocks.tail_hash(&tokens, 1).expect("身份");
    r.gate.admission.admit(1, 0, 0).expect("登记活跃 turn");
    r.gate
        .admission
        .set_floor(1, BLOCK_BYTES)
        .expect("实占更新");
    let v = r
        .plan_need(
            Need {
                slots: 1,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected {
                chains: vec![chain],
                snaps: vec![],
                active_sessions: Vec::new(),
            },
        )
        .expect("计划");
    assert!(
        v.out
            .iter()
            .all(|o| !matches!(o, EvictOut::Kv { chain: c, .. } if *c == chain)),
        "保留额被逐 = 不变量违反:{v:?}"
    );
}

/// **可删图锚点可淘汰门（2026-11-13）**：锚点是 `History` 角色、不进任何
/// 保护面 ⇒ 空间不足时**先于 Tail** 被逐出。这是“不搞 pin”的硬门：
/// 谁把锚点提到 `Dense` 或塞进 `Protected`，这里就红。
#[test]
fn evict_anchor_snapshot_is_extra_and_evictable() {
    use crate::state::SnapRole;
    let mut r = core(2);
    let anchor = SnapKey::at_boundary(ChainHash::new(0xA1));
    let dense = SnapKey::at_boundary(ChainHash::new(0xA2));
    // 同一会话：锚点 = History（capture 路径的角色），尾锚点 = Tail。
    r.snapshot.state.register_snap_owned_role(
        anchor,
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
        7,
        5,
        SnapRole::History,
    );
    r.snapshot.state.register_snap_owned_role(
        dense,
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
        7,
        6,
        SnapRole::Tail,
    );
    assert_eq!(r.snapshot.state.snap_role(anchor), Some(SnapRole::History));
    assert_eq!(
        r.snap_victim_order(&[]).expect("淘汰序").first(),
        Some(&anchor),
        "History 角色的锚点必须先进淘汰序（不是 pin）"
    );
    // 锚点不在 `Protected` 面里；只有**正在载入**的 key 才被显式挡住。
    assert_eq!(
        r.snap_victim_order(&[anchor]).expect("淘汰序"),
        vec![dense],
        "显式 protect（正在载入）才挡；引擎不会把锚点塞进 protect"
    );
}

/// **状态快照域出序唯一(§30.6-②)**:`snap_victim_order` 与 `plan_need` 的
/// `Snap` 票**同序**(事实档 + 策略),且 Transient 永远先走。
#[test]
fn snap_victim_order_is_the_plan_order() {
    // 本测试钉“纯 GPU 档”的出序；宿主开时 plan 会先出 Host 票，
    // 与 GPU victim 序不是同一张单（共享池语义见 plan_need 的 Host 分支）。
    let mut r = core_no_host(4);
    let k_old = SnapKey::at_boundary(ChainHash::new(1));
    let k_tr = SnapKey::at_boundary(ChainHash::new(2));
    let k_new = SnapKey::at_boundary(ChainHash::new(3));
    r.snapshot
        .state
        .register_snap(k_old, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    r.snapshot
        .state
        .register_snap(k_tr, BLOCK_BYTES, Tier::Gpu, SnapDurability::Transient);
    r.snapshot
        .state
        .register_snap(k_new, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);

    let order = r.snap_victim_order(&[]).expect("淘汰序");
    assert_eq!(
        order.first(),
        Some(&k_tr),
        "Transient 是事实档第一:{order:?}"
    );
    assert_eq!(
        order,
        vec![k_tr, k_old, k_new],
        "同档内按 last_use(先登记先走)"
    );

    // 与容量调度同序:plan_need 的 Snap 票(宿主关 ⇒ 全 Drop)必须逐条相同
    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: 3 * BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    let planned: Vec<SnapKey> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Snap { key, .. } => Some(*key),
            EvictOut::Kv { .. } => None,
        })
        .collect();
    assert_eq!(planned, order, "两处必须同一份判据:{v:?}");
}

/// **执行面兜底**：计划没预见（直接调 offload）时，宿主满要先逐最冷，
/// 不许 `Exhausted` 硬崩（旧行为：第二个长 turn 直接失败）。
#[test]
fn plan_kv_offload_relieves_host_before_lending_slots() {
    let mut i = inputs();
    i.host_bytes = BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let b = r.kv_blocks.tail_hash(&tb, 1).expect("B 身份");
    r.kv_blocks
        .attach_pool(crate::kv_block_store::PoolLayout {
            class: crate::kv_block_store::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv_block_store::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    r.kv_blocks
        .put_host(
            a,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("A 入宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        0,
        "宿主已满"
    );

    // 纯计划：宿主满时 begin 借台必须 Exhausted，不得在 plan 里偷偷丢宿主条目。
    let mut pure = r.plan_kv_offload(b).expect("纯计划可出片");
    assert!(matches!(
        r.begin_kv_offload(&mut pure),
        Err(StoreError::Exhausted(_))
    ));
    assert!(r.kv_blocks.host_contains(a), "plan/begin 失败不得改宿主账");
    // 让位本身也是 plan（纯）→ commit（实际改账）两步。
    let relief = r.plan_host_relief(1, &[]).expect("宿主让位计划");
    assert_eq!(relief.kv_chains, vec![a], "store 选最冷宿主链");
    assert!(r.kv_blocks.host_contains(a), "让位 plan 零副作用");
    let (kv, _snap) = r.commit_host_relief(&relief).expect("提交让位");
    assert_eq!(kv, 1);
    assert_eq!(
        r.kv_blocks.host_relief_blocks(),
        1,
        "让位块数入账（可观测）"
    );
    assert!(!r.kv_blocks.host_contains(a), "最冷宿主链已被丢");
    let mut p = r.plan_kv_offload(b).expect("让位后纯计划");
    r.begin_kv_offload(&mut p).expect("借台");
    assert_eq!(p.blocks.len(), 1, "B 的一整块拿到票");
    assert_eq!(p.table.len(), 1, "借到 1 个宿主槽台（未提交前 B 仍在设备）");
}

/// **逐块票的同一道活性兜底**（W2;2026-10-28）：选择层的下沉是**逐块**的
/// （`exec/coverage.rs`），旧实现直呼 `plan_offload_blocks` ⇒ 宿主被别的
/// 会话填满时 `Exhausted` 直接 500。这里钉住"逐块票也能先逐最冷再出票"。
#[test]
fn plan_kv_offload_blocks_relieves_host_before_lending_slots() {
    let mut i = inputs();
    i.host_bytes = BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    // 宿主只容一块 ⇒ B 下沉前必须让位
    cfg.host_bytes = BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let b = r.kv_blocks.tail_hash(&tb, 1).expect("B 身份");
    r.kv_blocks
        .attach_pool(crate::kv_block_store::PoolLayout {
            class: crate::kv_block_store::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv_block_store::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    r.kv_blocks
        .put_host(
            a,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("A 入宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        0,
        "宿主已满"
    );

    let mut pure = r.plan_kv_offload_blocks(&[b]).expect("纯计划");
    assert!(matches!(
        r.begin_kv_offload_blocks(&mut pure),
        Err(StoreError::Exhausted(_))
    ));
    assert!(r.kv_blocks.host_contains(a), "plan/begin 失败不得改宿主账");
    let relief = r.plan_host_relief(1, &[]).expect("宿主让位计划");
    assert_eq!(relief.kv_chains, vec![a]);
    r.commit_host_relief(&relief).expect("提交让位");
    assert_eq!(
        r.kv_blocks.host_relief_blocks(),
        1,
        "让位块数入账（可观测）"
    );
    assert!(!r.kv_blocks.host_contains(a), "最冷宿主链已被丢");
    let mut p = r.plan_kv_offload_blocks(&[b]).expect("让位后逐块纯计划");
    r.begin_kv_offload_blocks(&mut p).expect("借台");
    assert_eq!(p.blocks.len(), 1, "B 拿到一块票");
    assert_eq!(p.table.len(), 1, "借到 1 个宿主槽台（未提交前 B 仍在设备）");
}

/// **整枝塌缩**(2026-10-23):无宿主档下,一条 D 块冷链**一轮一张票、`span = D`**
/// —— 不再是"一轮一块"(旧行为见台账 2026-10-23)。
#[test]
fn cold_deep_branch_collapses_in_one_planning_round() {
    // **无宿主/无磁盘档**:只剩 Drop 轮(有宿主时同义:整链一张 span 票)
    let mut i = inputs();
    i.host_bytes = 0;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 0; // 两个账域的宿主预算必须一致(装配期交叉校验)
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.kv_blocks
        .attach_pool(crate::kv_block_store::PoolLayout {
            class: crate::kv_block_store::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv_block_store::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");

    let tokens = toks(8 * 32); // 8 块
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");

    let need = |slots: usize| crate::hooks::Need {
        slots,
        snap_bytes: 0,
        host_kv_slots: 0,
        host_snap_slots: 0,
        why: crate::hooks::NeedWhy::Pressure,
    };
    let v = r.plan_need(need(8), &Protected::default()).expect("计划");
    let tickets: Vec<_> = v
        .out
        .iter()
        .filter_map(|o| match o {
            crate::hooks::EvictOut::Kv {
                chain,
                sink: crate::hooks::Sink::Drop,
                span,
            } => Some((*chain, *span)),
            _ => None,
        })
        .collect();
    assert_eq!(tickets.len(), 1, "一条深链 ⇒ 一张票:{v:?}");
    assert_eq!(tickets[0].1, 8, "span = 整枝块数(一轮塌干净):{v:?}");
    // 执行
    let n = r
        .kv_blocks
        .prune_branch(tickets[0].0, tickets[0].1)
        .expect("整枝塌缩");
    assert_eq!(n, 8, "实际丢 8 块");
    // 缓存已空 ⇒ 再要也不会有 KV 票
    let v2 = r.plan_need(need(8), &Protected::default()).expect("计划");
    assert!(
        !v2.out
            .iter()
            .any(|o| matches!(o, crate::hooks::EvictOut::Kv { .. })),
        "缓存空 ⇒ 没有 KV 票:{v2:?}"
    );
}

/// **有分层时不许整枝丢**(2026-10-23):宿主/磁盘可为内容留一条命时,Drop 票
/// 保持逐块(让链先缩小到装得进宿主,再由下沉/搬盘接走);整枝塌缩只用于
/// **没有分层可搬**的档位。
#[test]
fn drop_span_stays_one_when_a_content_preserving_tier_exists() {
    let mut r = core(4); // host 8MiB ⇒ ~21 块;建一条 30 块的链(装不下)
    let tokens = toks(30 * 32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");

    let v = r
        .plan_need(
            crate::hooks::Need {
                slots: 30,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: crate::hooks::NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    let drops: Vec<usize> = v
        .out
        .iter()
        .filter_map(|o| match o {
            crate::hooks::EvictOut::Kv {
                sink: crate::hooks::Sink::Drop,
                span,
                ..
            } => Some(*span),
            _ => None,
        })
        .collect();
    assert!(!drops.is_empty(), "宿主装不下整链 ⇒ 应走 Drop:{v:?}");
    assert!(
        drops.iter().all(|s| *s == 1),
        "有分层时 Drop 必须逐块(内容优先保留):{v:?}"
    );
}

/// **整枝开关打开**(`bulk_drop_when_tier_full = true`):宿主装不下整链时,
/// 允许一张票丢整段(否则要 O(深度) 个调度轮)。
#[test]
fn bulk_flag_lets_a_tier_short_chain_collapse_in_one_round() {
    let mut r = core(4); // host ✓ ~21 槽;30 块链装不下
    r.gate.set_bulk_drop_when_tier_full(true);
    let tokens = toks(30 * 32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let v = r
        .plan_need(
            crate::hooks::Need {
                slots: 30,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: crate::hooks::NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    let drops: Vec<usize> = v
        .out
        .iter()
        .filter_map(|o| match o {
            crate::hooks::EvictOut::Kv {
                sink: crate::hooks::Sink::Drop,
                span,
                ..
            } => Some(*span),
            _ => None,
        })
        .collect();
    assert_eq!(drops, vec![30], "开关打开 + 装不下 ⇒ 一轮整枝:{v:?}");
    assert!(r
        .kv_blocks
        .prune_branch(r.kv_blocks.tail_hash(&tokens, 30).expect("尾"), 30)
        .is_ok());
}

/// **分叉点停住**:共享前缀 + 两条尾巴 ⇒ 塌缩一条尾巴**只丢它自己**,
/// 共享前缀不动(它还有另一个孩子)。
#[test]
fn prune_branch_stops_at_the_branch_point() {
    let mut r = core(4);
    let a = toks(2 * 32); // 共享前缀(2 块)
    let mut b = a.clone();
    b.extend((900u32..932).collect::<Vec<_>>()); // 第 3 个**整块**(分支 B)
    let mut c = a.clone();
    c.extend((940u32..972).collect::<Vec<_>>()); // 第 3 个整块(分支 C)
    for t in [&a[..], &b[..], &c[..]] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let tail_b = r.kv_blocks.tail_hash(&b, 3).expect("B 尾");
    let tail_c = r.kv_blocks.tail_hash(&c, 3).expect("C 尾");
    let tail_a = r.kv_blocks.tail_hash(&a, 2).expect("A 尾");
    assert_eq!(
        r.kv_blocks.collapsible_span(tail_b),
        1,
        "B 尾的父有 2 个孩子 ⇒ 只塌 1 块"
    );
    assert_eq!(
        r.kv_blocks.collapsible_span(tail_a),
        0,
        "共享前缀非叶 ⇒ 不可塌"
    );
    let n = r.kv_blocks.prune_branch(tail_b, 4).expect("塌缩 B");
    assert_eq!(n, 1, "分叉点停住:只丢 B 的尾巴");
    // B 只剩共享前缀;C 整链不受影响
    let hb = r.match_prefix(&b).expect("B 命中");
    assert_eq!(hb.0.matched_blocks, 2, "B 剩共享前缀");
    let hc = r.match_prefix(&c).expect("C 命中");
    assert_eq!(hc.0.matched_blocks, 3, "C 完整");
    // B 已走 ⇒ C 的尾巴成了"唯一子链":塌它时共享前缀跟着一起走(合法:
    // 逐掉唯一孩子后父成为叶)。3 块 = C 尾 + 共享 2 块。
    let n = r.kv_blocks.prune_branch(tail_c, 4).expect("塌缩 C");
    assert_eq!(n, 3, "唯一枝尽 ⇒ 共享前缀可整段塌(3 块)");
    assert_eq!(r.kv_blocks.collapsible_span(tail_a), 0, "共享前缀已不在树");
    assert_eq!(
        r.match_prefix(&a).expect("A 查询").0.matched_blocks,
        0,
        "缓存已空"
    );
}

/// **KV 归属门**:`register_chain_owned` 记会话;深度 = 从根到该块的块数。
#[test]
fn kv_register_chain_owned_records_session_and_depth() {
    let mut r = core(2);
    let tokens = toks(96); // 3 块
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 96).expect("块表");
    r.kv_blocks
        .register_chain_owned(&tokens, &table, 7)
        .expect("带归属登记");
    let tail = r.kv_blocks.tail_hash(&tokens, 3).expect("尾");

    assert_eq!(r.kv_blocks.session_of(tail), 7, "归属应记上");
    assert_eq!(r.kv_blocks.depth_of(tail), 3, "深度 = 从根到该块");
    // 无归属的块 = 0(不会被会话档提前);必须是**另一条链**(同一链首块已归 7)
    let other_tokens: Vec<u32> = (1000..1032).collect();
    let other = r.kv_blocks.tail_hash(&other_tokens, 1).expect("另一条");
    assert_eq!(r.kv_blocks.session_of(other), crate::policy::NO_SESSION);
}

/// **A 设备 ↔ B 宿主原子换绑**（2026-12-03）。
///
/// swap 不是“卸载 A 再回灌 B”：A 的槽直接转给 B，槽引用数保持 1；
/// A 的宿主内容来自临时区，B 的原宿主缓冲回收。验证树/层/引用三件。
#[test]
fn swap_kv_moves_device_slot_from_out_to_incoming() {
    let mut r = core(2);
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A");
    let b = r.kv_blocks.tail_hash(&tb, 1).expect("B");
    let mut off = r.plan_kv_offload_blocks(&[b]).expect("B 下沉纯计划");
    r.begin_kv_offload_blocks(&mut off).expect("借宿主槽台");
    r.kv_blocks
        .commit_offload(&off.blocks, off.table)
        .expect("B 入宿主");

    let plan = r.plan_swap_kv(&[a], &[b]).expect("swap 计划");
    assert_eq!(plan.out.len(), 1);
    assert_eq!(plan.incoming.len(), 1);
    assert_eq!(plan.out_pieces.len(), 1, "单卡一平面");
    assert_eq!(plan.in_pieces.len(), 1);

    let b_buf = r.kv_blocks.host_take(b).expect("取 B 宿主");
    let a_buf = crate::host::HostBlock::from_bytes(vec![0xA; BLOCK_BYTES]);
    r.kv_blocks
        .commit_swap(
            &plan.out,
            &[b],
            crate::host::SlotTable::one(a_buf),
            crate::host::SlotTable::one(b_buf),
        )
        .expect("swap 提交");

    assert_eq!(r.carrier_of(a), Ok(Carrier::Host), "A 转宿主");
    assert_eq!(r.carrier_of(b), Ok(Carrier::Device(0)), "B 接 A 的槽");
    assert!(r.kv_blocks.host_contains(a), "A 宿主内容在场");
    assert!(!r.kv_blocks.host_contains(b), "B 宿主缓冲已回收");
    assert_eq!(r.kv_blocks.slot_refs(0), 1, "槽引用数不增不减");
}

/// **宿主满一格时 swap 仍能落账**：B 的宿主缓冲先释放预算，A 的临时块
/// 再落宿主；不需要额外 host 槽。
#[test]
fn swap_kv_works_when_host_is_exactly_full() {
    let mut i = inputs();
    i.host_bytes = BLOCK_BYTES;
    let mut cfg = kv_cfg(4, 4);
    cfg.host_bytes = 0;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.kv_blocks
        .attach_pool(crate::kv_block_store::PoolLayout {
            class: crate::kv_block_store::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv_block_store::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A");
    let b = r.kv_blocks.tail_hash(&tb, 1).expect("B");
    let mut off = r.plan_kv_offload_blocks(&[b]).expect("B 下沉纯计划");
    r.begin_kv_offload_blocks(&mut off).expect("借宿主槽台");
    r.kv_blocks
        .commit_offload(&off.blocks, off.table)
        .expect("B 入宿主");
    assert_eq!(r.kv_blocks.host_free_slots().expect("宿主空闲"), 0);

    let plan = r.plan_swap_kv(&[a], &[b]).expect("swap 计划");
    let b_buf = r.kv_blocks.host_take(b).expect("取 B");
    r.kv_blocks
        .commit_swap(
            &plan.out,
            &[b],
            crate::host::SlotTable::one(crate::host::HostBlock::from_bytes(vec![0xA; BLOCK_BYTES])),
            crate::host::SlotTable::one(b_buf),
        )
        .expect("满宿主 swap 提交");
    assert_eq!(r.carrier_of(a), Ok(Carrier::Host));
    assert_eq!(r.carrier_of(b), Ok(Carrier::Device(0)));
    assert_eq!(r.kv_blocks.slot_refs(0), 1);
}

/// **部分下沉后的冷链仍是 LRU 候选**（2026-12-03 现场回归）。
///
/// A 的尾段已下沉到 Host，设备上只剩前缀；B 是后登记的完整设备链。
/// A 的树尾在 Host，但 A 仍是更冷的链，且设备前缀仍有可搬块。
/// 计划器必须先从 A 的设备前缀出 Host 票，再考虑 B；不能因为
/// “叶不在 GPU”把 A 整条跳过，反过来先搬 B。
#[test]
fn partially_hosted_leaf_keeps_lru_priority() {
    let mut r = core(2);
    let a = toks(128); // 4 块
    let b: Vec<u32> = (1000..1128).collect(); // 4 块
    for (t, session) in [(&a, 1u64), (&b, 2u64)] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks
            .register_chain_owned_tagged(t, &table, session, &[])
            .expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let tail_a = r.kv_blocks.tail_hash(&a, 4).expect("A 尾");
    let tail_b = r.kv_blocks.tail_hash(&b, 4).expect("B 尾");

    // A 的尾两块进 Host；设备上只剩 A 的前两块。
    let a_blocks = r.kv_blocks.chain_blocks(tail_a);
    for h in a_blocks.iter().skip(2) {
        r.kv_blocks
            .put_host(
                *h,
                crate::host::HostBlock::from_bytes(vec![0xA5; BLOCK_BYTES]),
            )
            .expect("A 尾段入宿主");
    }
    assert_eq!(r.kv_blocks.carrier_of(tail_a), Ok(Carrier::Host));
    assert!(r
        .kv_blocks
        .chain_blocks(tail_a)
        .iter()
        .take(2)
        .all(|h| { matches!(r.kv_blocks.carrier_of(*h), Ok(Carrier::Device(_))) }));

    // 压力票只要 2 槽：LRU 应先搬 A 的设备前缀；修前会把 A 跳过、先搬 B。
    let v = r
        .plan_need(
            Need {
                slots: 2,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    let tickets: Vec<ChainHash> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv { chain, .. } => Some(*chain),
            EvictOut::Snap { .. } => None,
        })
        .collect();
    assert_eq!(
        tickets.first(),
        Some(&tail_a),
        "A 是更冷的链，必须先出 A 的 Host 票；B 不能越过 A：{v:?}"
    );
    assert!(
        !tickets.contains(&tail_b),
        "2 槽缺口由 A 的设备前缀即可满足，不应动 B：{v:?}"
    );
    assert!(v.deny.is_none(), "可搬面足够，不应 deny：{v:?}");

    // 更大的缺口必须按 LRU 续上 B，而不是跳过 A 直接搬 B。
    let v6 = r
        .plan_need(
            Need {
                slots: 6,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("6 槽计划");
    let spans: Vec<(ChainHash, usize)> = v6
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv { chain, span, .. } => Some((*chain, *span)),
            EvictOut::Snap { .. } => None,
        })
        .collect();
    assert_eq!(
        spans,
        vec![(tail_a, 2), (tail_b, 4)],
        "LRU 必须先削 A 的 2 块设备前缀，再削 B 的 4 块：{v6:?}"
    );
}

/// **宿主有余量时，部分下沉的冷链必须出 Host 票，不得 Drop**
/// （2026-12-03 4G host / 8G disk / 3×40K 现场回归）。
///
/// 现场：`why=Admit` 的票是 `disk=1(1248) | drop=2(1249)` ——
/// 一条全在宿主的链被搬盘，另一条**部分下沉**的链的设备前缀被真丢，
/// 尽管宿主还有几千个空槽。本门锁住"有层可搬就不许 Drop"。
#[test]
fn partially_hosted_device_prefix_goes_to_host_not_drop() {
    let mut i = inputs();
    i.host_bytes = 64 << 20; // 宿主 64 块（远大于缺口）
    let mut cfg = kv_cfg(8, 8); // 设备 8 槽：容易被占满
    cfg.host_bytes = 64 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.kv_blocks
        .attach_pool(crate::kv_block_store::PoolLayout {
            class: crate::kv_block_store::BlockClass::KvPage,
            epoch: 0,
            pieces: vec![crate::kv_block_store::PieceSpec {
                buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
                stride_bytes: BLOCK_BYTES,
            }],
        })
        .expect("布局");

    // A：8 块，尾 6 块已下沉宿主（设备只剩 2 块前缀）—— 现场的"部分下沉"。
    let a = toks(256);
    let mut ta = Vec::new();
    r.kv_blocks.ensure_for_len(&mut ta, a.len()).expect("A 表");
    r.kv_blocks
        .register_chain_owned_tagged(&a, &ta, 1, &[])
        .expect("A 登记");
    r.kv_blocks.release_table(&mut ta).expect("A 归还");
    let tail_a = r.kv_blocks.tail_hash(&a, 8).expect("A 尾");
    for h in r.kv_blocks.chain_blocks(tail_a).iter().skip(2) {
        r.kv_blocks
            .put_host(
                *h,
                crate::host::HostBlock::from_bytes(vec![0x11; BLOCK_BYTES]),
            )
            .expect("A 尾入宿主");
    }
    // B：6 块全在宿主（现场那条被搬盘的链）。
    let b: Vec<u32> = (9000..9192).collect();
    let mut tb = Vec::new();
    r.kv_blocks.ensure_for_len(&mut tb, b.len()).expect("B 表");
    r.kv_blocks
        .register_chain_owned_tagged(&b, &tb, 2, &[])
        .expect("B 登记");
    r.kv_blocks.release_table(&mut tb).expect("B 归还");
    let tail_b = r.kv_blocks.tail_hash(&b, 6).expect("B 尾");
    for h in r.kv_blocks.chain_blocks(tail_b) {
        r.kv_blocks
            .put_host(
                h,
                crate::host::HostBlock::from_bytes(vec![0x22; BLOCK_BYTES]),
            )
            .expect("B 入宿主");
    }
    // C：2 块设备驻留（让设备占用达到 4 块，缺口 3 槽才有真实可搬面）。
    let c: Vec<u32> = (12000..12064).collect();
    let mut tc = Vec::new();
    r.kv_blocks.ensure_for_len(&mut tc, c.len()).expect("C 表");
    r.kv_blocks
        .register_chain_owned_tagged(&c, &tc, 3, &[])
        .expect("C 登记");
    r.kv_blocks.release_table(&mut tc).expect("C 归还");
    let free = r.kv_blocks.slots_free();
    assert!(free > 0 && free < 8, "设备接近满（free={free}）才构成缺口");

    let v = r
        .plan_need(
            Need {
                // 缺口 = 3 槽（> A 的 2 块设备前缀，逼计划器继续找候选）
                slots: free + 3,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Admit,
            },
            &Protected::default(),
        )
        .expect("计划");
    let drops: Vec<(ChainHash, usize)> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv {
                chain,
                sink: Sink::Drop,
                span,
            } => Some((*chain, *span)),
            _ => None,
        })
        .collect();
    assert!(
        drops.is_empty(),
        "宿主/盘都有位时不许真丢内容，得 drops={drops:?} 全部票={:?} deny={:?}",
        v.out,
        v.deny
    );
    let hosts: Vec<(ChainHash, usize)> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv {
                chain,
                sink: Sink::Host,
                span,
            } => Some((*chain, *span)),
            _ => None,
        })
        .collect();
    assert!(
        !hosts.is_empty(),
        "部分下沉链的设备前缀必须出 Host 票（不得 Drop），得 {hosts:?} deny={:?}",
        v.deny
    );
    assert!(
        hosts.iter().map(|(_, s)| *s).sum::<usize>() >= 3,
        "缺口 3 槽必须全部由 Host 票覆盖，得 {hosts:?}"
    );
    let _ = (tail_a, tail_b);
}
