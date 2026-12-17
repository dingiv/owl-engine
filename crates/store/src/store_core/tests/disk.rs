use super::*;

/// **第三层门(S6,逐层律)**:宿主满 ⇒ 把**宿主里最冷的**挪到磁盘
/// (腾宿主位,内容不丢);本轮**不出 Drop、不 deny**(留一拍)。
#[test]
fn plan_need_spills_host_kv_to_disk_when_host_full() {
    let mut i = inputs();
    i.disk_bytes = 4 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 1 << 20; // 宿主体量 = 单块(1MB)⇒ 满
    i.host_bytes = 1 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    let attach = r.attach_disk("/tmp/owl-disk-test-kv").expect("接盘");
    assert_eq!(attach.kv_slots, 4, "盘配额 4MB / 单块 1MB");
    // 两条链(各 1 块)都放进宿主 ⇒ 宿主满、设备无货
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let _b = r.kv_blocks.tail_hash(&tb, 1).expect("B 身份");
    // A 入宿主(宿主满);B 留设备(轮一沉不动它 —— 宿主没位)
    r.kv_blocks
        .put_host(
            a,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("A 入宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        0,
        "宿主体量 1 块 ⇒ 满"
    );
    assert_eq!(
        r.kv_blocks.kv_stats().host_blocks,
        1,
        "B 仍在设备(宿主只有 A)"
    );

    let v = r
        .plan_need(
            Need {
                slots: 1,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(v.deny.is_none(), "腾过宿主 ⇒ 本轮不 deny:{:?}", v.deny);
    let disk_tickets = v
        .out
        .iter()
        .filter(|o| {
            matches!(
                o,
                EvictOut::Kv {
                    sink: Sink::Disk,
                    span: 1,
                    ..
                }
            )
        })
        .count();
    assert_eq!(disk_tickets, 1, "应出一条「宿主 → 磁盘」票:{v:?}");
    assert!(
        v.out.iter().all(|o| o.sink() != Sink::Drop),
        "内容不丢优先:不得出 Drop 票:{v:?}"
    );
}

/// **HostPressure 专用票**：宿主满时只把宿主冷面挪盘，
/// **不得**把设备块继续往宿主塞（跳过 GPU→Host）。
#[test]
fn host_pressure_skips_gpu_to_host_and_emits_disk_only() {
    let mut i = inputs();
    i.disk_bytes = 4 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 1 << 20; // 宿主 1 块 ⇒ 满
    i.host_bytes = 1 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.attach_disk("/tmp/owl-disk-test-host-pressure")
        .expect("接盘");
    let ta = toks(32);
    let tb: Vec<u32> = (200..232).collect();
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A");
    let _b = r.kv_blocks.tail_hash(&tb, 1).expect("B");
    r.kv_blocks
        .put_host(
            a,
            crate::host::HostBlock::from_bytes(vec![9u8; BLOCK_BYTES]),
        )
        .expect("A 入宿主");
    assert_eq!(r.kv_blocks.host_free_slots().expect("空闲读数"), 0);

    let v = r
        .plan_need(Need::host(1, 0), &Protected::default())
        .expect("计划");
    assert!(v.deny.is_none(), "宿主有盘位 ⇒ 不拒:{:?}", v.deny);
    assert!(
        v.out.iter().all(|o| o.sink() != Sink::Host),
        "HostPressure 不得出 GPU→Host 票:{v:?}"
    );
    assert!(
        v.out.iter().any(|o| matches!(
            o,
            EvictOut::Kv {
                sink: Sink::Disk,
                span: 1,
                ..
            }
        )),
        "应把宿主冷块挪盘:{v:?}"
    );
    assert!(v.out.iter().all(|o| o.sink() != Sink::Drop), "{v:?}");
}

/// **宿主预算单位 = 链块（world × 单页）**：TP 下旧口径（除单平面页）高估
/// world 倍 ⇒ 计划按“有位”出票、`lend_slots` 半途撞 `Exhausted`
/// （双卡 1M 后第二个长 turn 的硬错，§23.11）。
#[test]
fn host_free_slots_is_counted_in_chain_slots_under_tp() {
    let mut i = inputs();
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 4 * 2 * BLOCK_BYTES; // 4 个链块（每块 = 两平面）
    i.host_bytes = 4 * 2 * BLOCK_BYTES;
    let mut r = StoreCore::open_world(
        i,
        AdmissionPolicy::new(1, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
        2,
    )
    .expect("装配 world=2");
    assert_eq!(r.kv_blocks.host_slot_bytes(), 2 * BLOCK_BYTES);
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        4,
        "预算 8MB / 链块 2MB"
    );
    let t = toks(32);
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
    r.kv_blocks.register_chain(&t, &table).expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let a = r.kv_blocks.tail_hash(&t, 1).expect("身份");
    r.kv_blocks
        .put_host(a, crate::host::HostBlock::zeroed(2 * BLOCK_BYTES))
        .expect("入宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        3,
        "一块 = 两个平面，不是两格"
    );
}

/// **盘块 = 宿主槽（world × 单页）**：TP 档也能接盘；溢写计划字节必须等于
/// 一条链的宿主槽（否则写到盘上的只有半个链块 ⇒ 回填必截断）。
#[test]
fn disk_block_is_the_host_slot_under_tp() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 2 * 2 * BLOCK_BYTES;
    i.host_bytes = 2 * 2 * BLOCK_BYTES;
    let mut r = StoreCore::open_world(
        i,
        AdmissionPolicy::new(1, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
        2,
    )
    .expect("装配 world=2");
    let at = r.attach_disk("/tmp/owl-disk-test-tp").expect("TP 接盘");
    assert_eq!(at.kv_slots, 4, "4 个链块");
    let a = ChainHash::new(42);
    let p = r.disk.kv.as_ref().expect("盘").plan_spill(a).expect("计划");
    assert_eq!(p.bytes, 2 * BLOCK_BYTES, "一个盘块 = 两个平面");
    r.disk
        .kv
        .as_mut()
        .expect("盘")
        .commit_spill(&p)
        .expect("落账");
    assert_eq!(
        r.disk
            .kv
            .as_ref()
            .expect("盘")
            .free_slots()
            .expect("盘空闲"),
        3
    );
}

/// **磁盘回填落宿主的兜底**：宿主满 ⇒ 先逐最冷（否则 onload 整单 `Exhausted`）。
#[test]
fn host_fill_relieves_cold_copy_when_full() {
    let mut i = inputs();
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = BLOCK_BYTES;
    i.host_bytes = BLOCK_BYTES;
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
    r.host_fill(
        b,
        crate::host::HostBlock::from_bytes(vec![9u8; BLOCK_BYTES]),
    )
    .expect("先逐最冷再落");
    assert!(r.kv_blocks.host_contains(b), "回填内容已落宿主");
    assert!(!r.kv_blocks.host_contains(a), "最冷副本已让位");
    assert_eq!(r.kv_blocks.host_relief_blocks(), 1, "让位入账");
}

/// **轮零：宿主满 ⇒ 先削最冷宿主链，再沉设备链**（不许直接丢新块）。
#[test]
fn plan_need_prunes_cold_host_chain_to_make_room_for_device_chain() {
    let mut i = inputs();
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = BLOCK_BYTES; // 宿主只装一个链块
    i.host_bytes = BLOCK_BYTES;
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

    let v = r
        .plan_need(
            Need {
                slots: 1,
                snap_bytes: 0,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(v.deny.is_none(), "腾过宿主 ⇒ 本轮不 deny:{:?}", v.deny);
    let drop_at = v
        .out
        .iter()
        .position(|o| matches!(o, EvictOut::Kv { sink: Sink::Drop, chain, .. } if *chain == a));
    let host_at = v
        .out
        .iter()
        .position(|o| matches!(o, EvictOut::Kv { sink: Sink::Host, chain, .. } if *chain == b));
    assert!(drop_at.is_some(), "应丢最冷宿主链:{v:?}");
    assert!(host_at.is_some(), "腾出宿主位后应下沉设备链:{v:?}");
    assert!(drop_at < host_at, "宿主让位票必须先执行:{v:?}");
}

/// **第三层门(S6)**:状态快照域宿主的 Durable 挪去盘;`Transient` **不写盘**。
#[test]
fn plan_need_spills_host_snapshot_to_disk_but_not_transient() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut cfg = kv_cfg(8, 8);
    cfg.host_bytes = i.host_bytes; // 状态快照域宿主 = 0(本测试直接造"已在宿主"的账)
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    r.attach_disk("/tmp/owl-disk-test-snap").expect("接盘");

    let k_dur = SnapKey::at_boundary(ChainHash::new(0xD1));
    let k_tr = SnapKey::at_boundary(ChainHash::new(0x77));
    r.snapshot
        .state
        .register_snap(k_dur, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    r.snapshot
        .state
        .register_snap(k_tr, BLOCK_BYTES, Tier::Host, SnapDurability::Transient);

    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: 2 * BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(v.deny.is_none(), "{:?}", v.deny);
    assert!(
        v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Snap { key, sink: Sink::Disk } if *key == k_dur)),
        "Durable 应出盘票:{v:?}"
    );
    assert!(
        v.out
            .iter()
            .all(|o| !matches!(o, EvictOut::Snap { sink: Sink::Disk, key } if *key == k_tr)),
        "Transient 不写盘:{v:?}"
    );
}

/// **HostPressure 两个账域同时低**：KV 票与快照票各自独立，互不折算。
#[test]
fn host_pressure_keeps_kv_and_snapshot_goals_independent() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = BLOCK_BYTES; // KV 宿主 1 块
    i.host_bytes = BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    r.attach_disk("/tmp/owl-disk-test-host-both").expect("接盘");
    let kv_tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
    r.kv_blocks
        .register_chain(&kv_tokens, &table)
        .expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let kv_tail = r.kv_blocks.tail_hash(&kv_tokens, 1).expect("KV 尾");
    r.kv_blocks
        .put_host(
            kv_tail,
            crate::host::HostBlock::from_bytes(vec![3u8; BLOCK_BYTES]),
        )
        .expect("KV 入宿主");
    let snap = SnapKey::at_boundary(ChainHash::new(0xF1));
    r.snapshot
        .state
        .register_snap(snap, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);

    let v = r
        .plan_need(Need::host(1, 1), &Protected::default())
        .expect("计划");
    assert!(v.deny.is_none(), "两个账域都有盘位 ⇒ 不拒:{:?}", v.deny);
    assert_eq!(
        v.out
            .iter()
            .filter(|o| matches!(
                o,
                EvictOut::Kv {
                    sink: Sink::Disk,
                    span: 1,
                    ..
                }
            ))
            .count(),
        1,
        "KV 应出 1 张前缀票:{v:?}"
    );
    assert_eq!(
        v.out
            .iter()
            .filter(|o| matches!(
                o,
                EvictOut::Snap {
                    sink: Sink::Disk,
                    ..
                }
            ))
            .count(),
        1,
        "快照应出 1 张票:{v:?}"
    );
    assert!(
        v.out
            .iter()
            .all(|o| o.sink() != Sink::Host && o.sink() != Sink::Drop),
        "HostPressure 不得 Host/Drop:{v:?}"
    );
}

/// **S6.1 候选门**:整链在宿主 ⇒ 以**叶**为锚出候选(span = 整链块数);
/// 链里有块在设备 = 不出票(否则盘上只有半链)。
#[test]
fn host_chain_candidates_anchor_at_leaf_and_require_whole_chain() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    // A = 前 1 块;B = A 的延伸(A→B)
    let ta = toks(32);
    let tb = toks(64);
    for t in [&ta, &tb] {
        let mut table = Vec::new();
        r.kv_blocks
            .ensure_for_len(&mut table, t.len())
            .expect("块表");
        r.kv_blocks.register_chain(t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
    }
    let a = r.kv_blocks.tail_hash(&ta, 1).expect("A");
    let b = r.kv_blocks.tail_hash(&tb, 2).expect("B");
    // 只把 A 放宿主 ⇒ 整链不在宿主(B 在设备)⇒ 无候选
    r.kv_blocks
        .put_host(
            a,
            crate::host::HostBlock::from_bytes(vec![1u8; BLOCK_BYTES]),
        )
        .expect("A 入宿主");
    assert!(
        r.kv_blocks.host_chain_candidates(&[]).is_empty(),
        "半链不出票"
    );
    // 再把 B 放宿主 ⇒ 候选 = (B, 2)
    r.kv_blocks
        .put_host(
            b,
            crate::host::HostBlock::from_bytes(vec![2u8; BLOCK_BYTES]),
        )
        .expect("B 入宿主");
    let c = r.kv_blocks.host_chain_candidates(&[]);
    assert_eq!(c.len(), 1, "{c:?}");
    assert_eq!(c[0].0, b, "锚必须是叶(B)");
    assert_eq!(c[0].1, 2, "span = 整链块数");
}

/// **S6.1 门:按盘上索引重建树**。内容在盘、索引完整 ⇒ 重建为**非设备层**
/// (`slot = None`),命中面按重建的树工作。
#[test]
fn adopt_disk_chains_rebuilds_tree_from_index() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    let tokens: Vec<u32> = (0..96).collect(); // 3 块 × 32
    let mut parent = ChainHash::new(0);
    for blk in tokens.chunks(32) {
        let h = crate::kv::hash_block(parent, blk, 0);
        parent = h;
        let plan = r.disk.kv.as_ref().expect("盘").plan_spill(h).expect("计划");
        r.disk
            .kv
            .as_mut()
            .expect("盘")
            .commit_spill(&plan)
            .expect("落账");
    }
    let idx = crate::disk_index::ChainIndex::new(32, tokens.clone()).expect("索引");
    let rep = r.adopt_disk_chains(&[idx]).expect("重建");
    assert_eq!((rep.chains, rep.blocks), (1, 3), "{rep:?}");
    assert_eq!(rep.kept.len(), 3);
    assert_eq!(
        r.kv_blocks.kv_stats().host_blocks,
        3,
        "重建条目应为非设备层"
    );
    // **tier 真相门**：盘上-only 不能被 engine 面报成 Host。
    let kv_blocks = r.kv_block_stats();
    assert_eq!(kv_blocks.disk_blocks, 3, "盘上链应计入 disk_blocks");
    assert_eq!(kv_blocks.host_blocks, 0, "盘上-only 不得计入 host_blocks");
    let stats = r.report().expect("报告");
    assert_eq!(stats.kv.disk_blocks, 3, "报告面应拆出盘块");
    assert_eq!(stats.kv.host_blocks, 0, "报告面盘上-only 不得算 Host");
    assert!(
        r.plan_checkpoint_kv(&tokens, &[], 8 << 20)
            .expect("plan")
            .is_none(),
        "整链已在盘 ⇒ 不应再产 checkpoint 写计划"
    );
    let (hit, recall) = r.match_prefix(&tokens).expect("命中");
    assert_eq!(hit.matched_blocks, 3, "命中面应按重建的树工作");
    assert_eq!(recall.kv_tier, Some(Tier::Disk), "盘上链必须报 Disk 层");
    assert_eq!(
        r.carrier_of(*hit.hashes.last().expect("尾块")),
        Ok(Carrier::Disk),
        "仅盘上有内容时必须报 Disk(不能把 slot=None 一律当 Host)"
    );
    // **会话感知的盘账**：归属来自内容树，而不是磁盘文件自己猜。
    r.kv_blocks.set_owner(7, &hit.hashes);
    let usage = r.disk_session_usage();
    assert_eq!(usage.len(), 1, "{usage:?}");
    assert_eq!(usage[0].session, 7);
    assert_eq!(usage[0].kv_blocks, 3);
    assert_eq!(usage[0].kv_bytes, 3 * (4 << 20) / 4, "盘块 = 单槽字节");
}

/// **盘层 session 感知淘汰**：活跃 session 的盘块最后才动。
#[test]
fn disk_eviction_skips_active_sessions_first() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    let ta = toks(32);
    let tb: Vec<u32> = (100..132).collect();
    let ha = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let hb = r.kv_blocks.tail_hash(&tb, 1).expect("B 身份");
    // A 先落盘（更老），B 后落盘（更新）。
    for h in [ha, hb] {
        let plan = r.disk.kv.as_ref().expect("盘").plan_spill(h).expect("计划");
        r.disk
            .kv
            .as_mut()
            .expect("盘")
            .commit_spill(&plan)
            .expect("落账");
    }
    let ia = crate::disk_index::ChainIndex::new(32, ta).expect("A 索引");
    let ib = crate::disk_index::ChainIndex::new(32, tb).expect("B 索引");
    r.adopt_disk_chains(&[ia, ib]).expect("重建树");
    // A 归活跃 session 7；B 无主。按纯 LRU 会先挑 A（更老）。
    r.kv_blocks.set_owner(7, &[ha]);
    let block = r.disk.kv_disk_block_bytes().expect("盘块");
    let plan = r.kv_disk_plan_evict_sessions(block, &[], &[7]);
    let victims: Vec<ChainHash> = plan.victims.iter().map(|(k, _)| *k).collect();
    assert!(
        victims.contains(&hb) && !victims.contains(&ha),
        "活跃 session 的盘块不应先被淘汰: {victims:?}"
    );
}

/// **活跃会话的盘块永不作为“最后来源”被淘汰**（严格排除，不回落）。
#[test]
fn disk_eviction_never_falls_back_to_active_sessions() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    let ta = toks(32);
    let ha = r.kv_blocks.tail_hash(&ta, 1).expect("A 身份");
    let plan = r
        .disk
        .kv
        .as_ref()
        .expect("盘")
        .plan_spill(ha)
        .expect("计划");
    r.disk
        .kv
        .as_mut()
        .expect("盘")
        .commit_spill(&plan)
        .expect("落账");
    let ia = crate::disk_index::ChainIndex::new(32, ta).expect("A 索引");
    r.adopt_disk_chains(&[ia]).expect("重建树");
    r.kv_blocks.set_owner(7, &[ha]);
    let block = r.disk.kv_disk_block_bytes().expect("盘块");
    let plan = r.kv_disk_plan_evict_sessions(block, &[], &[7]);
    assert!(plan.victims.is_empty(), "活跃会话盘块不得被淘汰: {plan:?}");
    assert_eq!(plan.freed_bytes, 0, "不足就返回短计划，绝不回落踢活跃会话");
}

/// **S6.1 带指纹重建**：盘上内容键由 `(tokens, tags)` 算出；索引必须
/// 用同一份 tags 重建，否则图像/位置链一块都对不上（2026-11-13）。
#[test]
fn adopt_disk_chains_uses_index_tags() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    let tokens: Vec<u32> = (0..96).collect();
    let tags = vec![0xAAu64, 0, 0xCC];
    let mut parent = ChainHash::new(0);
    for (blk, tag) in tokens.chunks(32).zip(&tags) {
        let h = crate::kv::hash_block(parent, blk, *tag);
        parent = h;
        let plan = r.disk.kv.as_ref().expect("盘").plan_spill(h).expect("计划");
        r.disk
            .kv
            .as_mut()
            .expect("盘")
            .commit_spill(&plan)
            .expect("落账");
    }
    let idx =
        crate::disk_index::ChainIndex::with_tags(32, tokens.clone(), tags.clone()).expect("索引");
    let rep = r.adopt_disk_chains(&[idx]).expect("重建");
    assert_eq!((rep.chains, rep.blocks), (1, 3), "{rep:?}");
    let (hit, _) = r.match_prefix_tagged(&tokens, &tags).expect("命中");
    assert_eq!(hit.matched_blocks, 3, "带指纹链必须完整命中");
    let (plain, _) = r.match_prefix_tagged(&tokens, &[]).expect("无指纹");
    assert_eq!(plain.matched_blocks, 0, "无指纹不得误命中带指纹链");
}

/// **S6.1 截断**:索引 3 块、盘上只有前 2 块 ⇒ 重建 2 块 + 记截断。
#[test]
fn adopt_disk_chains_truncates_at_missing_content() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut r = core_with_disk(&mut i, 4 << 20, 0);
    let tokens: Vec<u32> = (0..96).collect();
    let mut parent = ChainHash::new(0);
    for (k, blk) in tokens.chunks(32).enumerate() {
        let h = crate::kv::hash_block(parent, blk, 0);
        parent = h;
        if k < 2 {
            let plan = r.disk.kv.as_ref().expect("盘").plan_spill(h).expect("计划");
            r.disk
                .kv
                .as_mut()
                .expect("盘")
                .commit_spill(&plan)
                .expect("落账");
        }
    }
    let idx = crate::disk_index::ChainIndex::new(32, tokens.clone()).expect("索引");
    let rep = r.adopt_disk_chains(&[idx]).expect("重建");
    assert_eq!((rep.chains, rep.blocks), (1, 2), "{rep:?}");
    assert_eq!(rep.truncated.len(), 1, "应记一条截断");
    // 只有前缀命中(第 3 块不在树里 ⇒ 断链)
    let (hit, _) = r.match_prefix(&tokens).expect("命中");
    assert_eq!(hit.matched_blocks, 2);
}

/// **盘层逐出必须与状态账同源**（2026-11-24 现场回归）：
/// 盘层是最后一份内容（state tier = Disk）时，逐出盘条目必须同时摘状态账；
/// 否则 `state_locate` 继续报 Disk，img-evict 重挂会撞
/// `身份未登记:盘层重挂 ... 不在账`。
/// Host/Gpu 的盘副本只是冗余副本，逐出盘副本不得误删状态账。
#[test]
fn snap_disk_evict_forgets_state_only_when_disk_was_last_copy() {
    let mut i = inputs();
    i.disk_bytes = 2 * BLOCK_BYTES;
    let dir = std::env::temp_dir().join(format!("owl-disk-snap-evict-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        kv_cfg(8, 8),
        cell_for(&i),
    )
    .expect("装配");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    r.attach_disk(&dir).expect("接盘");

    let k_disk = SnapKey::at_boundary(ChainHash::new(0xE1));
    let k_host = SnapKey::at_boundary(ChainHash::new(0xE2));
    r.snapshot
        .state
        .register_snap(k_disk, BLOCK_BYTES, Tier::Disk, SnapDurability::Durable);
    r.snapshot
        .state
        .register_snap(k_host, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    for k in [k_disk, k_host] {
        let plan = r.snap_disk_plan_spill(k).expect("盘层计划");
        r.disk.snap_disk_commit_spill(&plan).expect("盘层落账");
    }
    assert_eq!(r.disk.snap_disk_resident_count(), 2);

    let freed = r
        .snap_disk_commit_evict(&[k_disk, k_host])
        .expect("盘层逐出");
    assert_eq!(freed, 2 * BLOCK_BYTES);
    assert_eq!(
        r.snapshot.state.locate(k_disk),
        None,
        "最后一份内容在盘上 ⇒ 逐出后状态账必须一起消失"
    );
    assert_eq!(
        r.snapshot.state.locate(k_host),
        Some(Tier::Host),
        "盘上只是冗余副本 ⇒ 逐出不得误删宿主状态账"
    );
    assert_eq!(r.disk.snap_disk_resident_count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// **出账必须把盘路径交出来**（2026-11-24 盘泄漏修复）：
/// store 零 I/O，`drop_snap_asset` / `register_snap_captured` 只能出账；
/// 若连路径都不返回，engine 就永远不知道该删哪个文件。
#[test]
fn snap_disk_drop_paths_are_handed_to_engine() {
    let mut i = inputs();
    i.disk_bytes = 4 * BLOCK_BYTES;
    let dir = std::env::temp_dir().join(format!("owl-disk-drop-path-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        kv_cfg(8, 8),
        cell_for(&i),
    )
    .expect("装配");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    r.attach_disk(&dir).expect("接盘");

    // ① 整体丢弃：Disk 条目必须返回 path，且盘/状态账都清。
    let k_drop = SnapKey::at_boundary(ChainHash::new(0xF1));
    r.snapshot
        .state
        .register_snap(k_drop, BLOCK_BYTES, Tier::Disk, SnapDurability::Durable);
    let plan = r.snap_disk_plan_spill(k_drop).expect("盘层计划");
    r.disk.snap_disk_commit_spill(&plan).expect("盘层落账");
    let dropped = r.drop_snap_asset(k_drop).expect("整体丢弃");
    assert_eq!(dropped.tier, Tier::Disk);
    assert!(
        dropped
            .disk_path
            .as_ref()
            .is_some_and(|p| p.ends_with("snap-00000000000000f1.bin")),
        "必须交出真实盘路径，实际 {:?}",
        dropped.disk_path
    );
    assert!(!r.disk.snap_disk_contains(k_drop));
    assert!(r.snapshot.state.locate(k_drop).is_none());

    // ② 同键重拍：旧盘副本是幽灵，也必须交 path 给 engine。
    let k_ghost = SnapKey::at_boundary(ChainHash::new(0xF2));
    r.snapshot
        .state
        .register_snap(k_ghost, BLOCK_BYTES, Tier::Disk, SnapDurability::Durable);
    let plan = r.snap_disk_plan_spill(k_ghost).expect("盘层计划");
    r.disk.snap_disk_commit_spill(&plan).expect("盘层落账");
    let (ghosts, ghost_path) = r
        .register_snap_captured(
            k_ghost,
            BLOCK_BYTES,
            SnapDurability::Durable,
            7,
            1,
            crate::state::SnapRole::History,
        )
        .expect("同键重拍");
    assert_eq!(ghosts, 1);
    assert!(ghost_path.is_some(), "旧盘副本路径必须交出来");
    assert!(!r.disk.snap_disk_contains(k_ghost));
    assert_eq!(r.snapshot.state.locate(k_ghost), Some(Tier::Gpu));

    let _ = std::fs::remove_dir_all(&dir);
}

/// **回灌失败时盘副本仍是权威**:不能把状态账删掉留一个盘上死文件。
#[test]
fn abort_snap_onload_keeps_disk_tier_when_disk_copy_exists() {
    let mut i = inputs();
    i.disk_bytes = 2 * BLOCK_BYTES;
    let dir = std::env::temp_dir().join(format!("owl-disk-abort-onload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        kv_cfg(8, 8),
        cell_for(&i),
    )
    .expect("装配");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    r.attach_disk(&dir).expect("接盘");

    let with_disk = SnapKey::at_boundary(ChainHash::new(0xAB1));
    let no_disk = SnapKey::at_boundary(ChainHash::new(0xAB2));
    for k in [with_disk, no_disk] {
        r.snapshot
            .state
            .register_snap(k, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    }
    let plan = r.snap_disk_plan_spill(with_disk).expect("盘层计划");
    r.disk.snap_disk_commit_spill(&plan).expect("盘层落账");
    r.abort_snap_onload(with_disk).expect("回滚");
    assert_eq!(
        r.snapshot.state.locate(with_disk),
        Some(Tier::Disk),
        "盘副本仍在 ⇒ 层账必须回 Disk"
    );
    assert!(r.disk.snap_disk_contains(with_disk), "盘副本不能被丢");
    r.abort_snap_onload(no_disk).expect("回滚");
    assert!(
        r.snapshot.state.locate(no_disk).is_none(),
        "无盘副本 ⇒ 内容确实丢了，条目要删"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// **2026-11-30 批量回填保护**：`host_stage_reserve` 必须把整批链放进保护集，
/// 只逐批外冷面；旧逐块 `host_fill` 会把同批先落的块当冷面逐掉，随后
/// `plan_onload` 必撞 `身份未登记:块 … 不在宿主层`。
#[test]
fn host_stage_reserve_protects_whole_batch() {
    let mut i = inputs();
    i.host_bytes = 2 * BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 2 * BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");

    let mut h = Vec::new();
    for n in [0u32, 100, 200, 300] {
        let t: Vec<u32> = (n..n + 32).collect();
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(&t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
        h.push(r.kv_blocks.tail_hash(&t, 1).expect("身份"));
    }
    // A/B 占满宿主；C/D 是本次批量回填的目标。
    for (k, v) in [(h[0], 7u8), (h[1], 9u8)] {
        r.kv_blocks
            .put_host(k, crate::host::HostBlock::from_bytes(vec![v; BLOCK_BYTES]))
            .expect("入宿主");
    }
    assert_eq!(r.kv_blocks.host_free_slots().expect("空闲读数"), 0);

    let free = r
        .host_stage_reserve(2, &[h[2], h[3]])
        .expect("整批预占应成功");
    assert!(free >= 2);
    assert!(!r.kv_blocks.host_contains(h[0]), "批外冷面 A 应让位");
    assert!(!r.kv_blocks.host_contains(h[1]), "批外冷面 B 应让位");
    for (k, v) in [(h[2], 11u8), (h[3], 13u8)] {
        r.kv_blocks
            .put_host(k, crate::host::HostBlock::from_bytes(vec![v; BLOCK_BYTES]))
            .expect("批量落地");
    }
    assert!(r.kv_blocks.host_contains(h[2]) && r.kv_blocks.host_contains(h[3]));
    assert_eq!(r.kv_blocks.host_free_slots().expect("空闲读数"), 0);
}

/// **预占不足 = 读盘前响亮拒**：保护集覆盖全部宿主内容时不得半落地。
#[test]
fn host_stage_reserve_refuses_without_victims_without_partial_evict() {
    let mut i = inputs();
    i.host_bytes = 2 * BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 2 * BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");

    let mut h = Vec::new();
    for n in [0u32, 100] {
        let t: Vec<u32> = (n..n + 32).collect();
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(&t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
        let k = r.kv_blocks.tail_hash(&t, 1).expect("身份");
        r.kv_blocks
            .put_host(
                k,
                crate::host::HostBlock::from_bytes(vec![3u8; BLOCK_BYTES]),
            )
            .expect("入宿主");
        h.push(k);
    }
    let err = r.host_stage_reserve(2, &h).expect_err("无批外冷面必须拒");
    assert!(
        matches!(err, crate::StoreError::Exhausted(_)),
        "必须是预占不足: {err:?}"
    );
    assert!(
        r.kv_blocks.host_contains(h[0]) && r.kv_blocks.host_contains(h[1]),
        "不得半逐"
    );
}

/// **保护面必须进入宿主削减候选**（2026-11-30 盘层现场）：
/// 旧 round-0 只防 `picked`，宿主满时会把调用方点名的待回灌块当冷面 Drop，
/// 后续 `plan_onload` 必撞 `身份未登记`。这里钉住“只逐批外冷面”。
#[test]
fn plan_need_host_prune_respects_protected_pending_chain() {
    let mut i = inputs();
    i.host_bytes = 2 * BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 2 * BLOCK_BYTES;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");

    let mut h = Vec::new();
    for n in [0u32, 100, 200] {
        let t: Vec<u32> = (n..n + 32).collect();
        let mut table = Vec::new();
        r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
        r.kv_blocks.register_chain(&t, &table).expect("登记");
        r.kv_blocks.release_table(&mut table).expect("归还");
        h.push(r.kv_blocks.tail_hash(&t, 1).expect("身份"));
    }
    // A(h[0]) 批外冷面；P(h[1]) = pending 待回灌保护面；B(h[2]) 仍在设备。
    for (k, v) in [(h[0], 5u8), (h[1], 7u8)] {
        r.kv_blocks
            .put_host(k, crate::host::HostBlock::from_bytes(vec![v; BLOCK_BYTES]))
            .expect("入宿主");
    }
    assert_eq!(r.kv_blocks.host_free_slots().expect("空闲读数"), 0);

    let protect = Protected {
        chains: vec![h[1]],
        snaps: Vec::new(),
        active_sessions: Vec::new(),
    };
    let v = r
        .plan_need(Need::kv(1, NeedWhy::Pressure), &protect)
        .expect("计划");
    assert!(v.deny.is_none(), "应能靠批外冷面腾位:{:?}", v.deny);
    assert!(
        v.out.iter().any(|o| matches!(
            o,
            EvictOut::Kv {
                chain,
                sink: Sink::Drop,
                ..
            } if *chain == h[0]
        )),
        "必须逐批外 A:{v:?}"
    );
    assert!(
        !v.out.iter().any(|o| matches!(
            o,
            EvictOut::Kv {
                chain,
                sink: Sink::Drop,
                ..
            } if *chain == h[1]
        )),
        "不得逐保护面 P:{v:?}"
    );
    assert!(r.kv_blocks.host_contains(h[1]), "P 必须仍在宿主");
}

/// **迁出 victim 时不得把请求自己的 host 前缀 drop 掉**（2026-12-03）。
///
/// 场景：A 在设备、B 在宿主，宿主只剩/只放了 B。旧 fallback 为给 A
/// 腾宿主会 `relieve_host_slots` 把 B drop，随后 B 的请求只能 cold 重算。
/// 带保护面的下沉计划必须在“只有保护面”时响亮 Exhausted，保留 B。
#[test]
fn offload_scoped_does_not_drop_pending_host_prefix() {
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
    r.kv_blocks
        .put_host(
            b,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("B 入宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲"),
        0,
        "宿主只有 B"
    );

    let mut pure = r
        .plan_kv_offload_blocks_scoped(&[a], &[b])
        .expect("纯计划可出片");
    let err = match r.begin_kv_offload_blocks(&mut pure) {
        Ok(()) => panic!("宿主被保护面 B 占满时借台必须响亮失败，不能 drop B"),
        Err(e) => e,
    };
    assert!(matches!(err, StoreError::Exhausted(_)), "得 {err:?}");
    assert!(r.kv_blocks.host_contains(b), "请求前缀 B 必须仍在宿主");
    assert_eq!(
        r.carrier_of(a),
        Ok(Carrier::Device(0)),
        "victim A 不动，交给上层改走尾删/其它 victim"
    );
}

/// **disk-only 条目摘树不算「宿主副本缺失」**（2026-12-03 现场 227 次误报）。
///
/// `slot = None` 有两种载体：Host 与 Disk。盘上有副本时，删树条目是正常收尾；
/// 只有**盘上也没有**才是内容失联（账漂），才该响亮计数。
#[test]
fn disk_backed_chain_drop_does_not_count_as_host_missing() {
    let mut i = inputs();
    i.disk_bytes = 4 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 4 << 20;
    i.host_bytes = 4 << 20;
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
    r.attach_disk("/tmp/owl-disk-test-missing").expect("接盘");

    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks
        .register_chain_owned_tagged(&tokens, &table, 7, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let tail = r.kv_blocks.tail_hash(&tokens, 1).expect("尾身份");

    // 设备 → 宿主的两个副本都做成"没有"，只剩盘。
    let host_copy = crate::host::HostBlock::from_bytes(vec![3u8; BLOCK_BYTES]);
    r.kv_blocks.put_host(tail, host_copy).expect("先落宿主");
    let plan = r.disk.kv_disk_plan_spill(tail).expect("盘写计划");
    let hb = r.kv_blocks.host_take(tail).expect("取宿主内容");
    drop(hb);
    r.kv_disk_commit_spill(&plan).expect("盘记账");
    assert!(r.kv_blocks.is_disk_backed(tail), "树上必须记下盘层副本");

    let before = r.kv_blocks.host_drop_missing();
    r.kv_blocks
        .drop_cached(tail)
        .expect("disk-only 摘树必须成功");
    assert_eq!(
        r.kv_blocks.host_drop_missing(),
        before,
        "盘上有副本 ⇒ 不许记『宿主副本缺失』"
    );

    // 对照：没有盘副本的 unbound 条目被删 ⇒ 必须计数（真账漂）。
    let other: Vec<u32> = (500..532).collect();
    let mut t2 = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut t2, other.len())
        .expect("块表");
    r.kv_blocks.register_chain(&other, &t2).expect("登记");
    r.kv_blocks.release_table(&mut t2).expect("归还");
    let tail2 = r.kv_blocks.tail_hash(&other, 1).expect("尾身份");
    r.kv_blocks
        .put_host(
            tail2,
            crate::host::HostBlock::from_bytes(vec![5u8; BLOCK_BYTES]),
        )
        .expect("落宿主");
    r.kv_blocks.host_take(tail2).expect("模拟内容丢失");
    let before2 = r.kv_blocks.host_drop_missing();
    r.kv_blocks.drop_cached(tail2).expect("幂等摘树");
    assert_eq!(
        r.kv_blocks.host_drop_missing(),
        before2 + 1,
        "无盘副本 + 宿主缺失 ⇒ 必须计数"
    );
}

/// **离树孤儿的盘文件必须出账并交给 engine 删除**（2026-12-03 现场回收 80 块）。
///
/// 树是身份索引：条目一离树、盘上副本就再也匹配不到。若不结算，这块内容会
/// 永久占着盘预算（现场 `by_session: {session: null, kv_blocks: 80}`）。
#[test]
fn dropped_disk_backed_chain_becomes_an_unlink_and_leaves_the_ledger() {
    let mut i = inputs();
    i.disk_bytes = 4 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 4 << 20;
    i.host_bytes = 4 << 20;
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
    r.attach_disk("/tmp/owl-disk-test-orphan").expect("接盘");

    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks
        .register_chain_owned_tagged(&tokens, &table, 3, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let tail = r.kv_blocks.tail_hash(&tokens, 1).expect("尾身份");

    // 设备 → 盘（内容只剩盘副本）。
    let plan = r.disk.kv_disk_plan_spill(tail).expect("盘写计划");
    r.kv_disk_commit_spill(&plan).expect("盘记账");
    assert_eq!(r.disk.disk_used_bytes(), BLOCK_BYTES, "盘上 1 块");

    // 树条目被 Drop（盘副本仍在）⇒ 孤儿。
    r.kv_blocks.drop_cached(tail).expect("摘树");
    assert_eq!(r.settle_disk_orphans().expect("结算"), 1);
    assert_eq!(r.disk.disk_used_bytes(), 0, "盘层必须出账");
    let unlinks = r.disk.take_unlinks();
    assert_eq!(unlinks.len(), 1, "必须把文件交给 engine 删除:{unlinks:?}");
    assert!(unlinks[0].to_string_lossy().contains(".bin"));
    assert!(r.disk.take_unlinks().is_empty(), "取走即清空");
}

/// **disk-backed 条目也要丢陈旧宿主副本**（2026-12-03：`host_duplicate_landings` 501）。
///
/// 修 `host_drop_missing` 误报时如果直接跳过 `host.evict`，陈旧宿主副本会留尸；
/// 之后同身份再次下沉就撞 `host.land` 的重复落地。正确做法 = **副本照丢，
/// 只有「缺失」计数看盘上有没有**。
#[test]
fn disk_backed_rebind_still_drops_stale_host_copy() {
    let mut i = inputs();
    i.disk_bytes = 4 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 4 << 20;
    i.host_bytes = 4 << 20;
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
    r.attach_disk("/tmp/owl-disk-test-dup").expect("接盘");

    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks
        .register_chain_owned_tagged(&tokens, &table, 7, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let tail = r.kv_blocks.tail_hash(&tokens, 1).expect("尾身份");

    // 内容落盘 + 宿主陈旧副本，然后同身份重绑到新设备槽（rebind 路径）。
    let plan = r.disk.kv_disk_plan_spill(tail).expect("盘写计划");
    r.kv_disk_commit_spill(&plan).expect("盘记账");
    r.kv_blocks
        .put_host(
            tail,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("陈旧宿主副本");

    let mut t2 = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut t2, tokens.len())
        .expect("块表");
    let before = r.kv_blocks.host_drop_missing();
    r.kv_blocks
        .register_chain(&tokens, &t2)
        .expect("同身份重绑");
    r.kv_blocks.release_table(&mut t2).expect("归还");

    assert!(
        !r.kv_blocks.host_contains(tail),
        "陈旧宿主副本必须丢，否则下次重复落地"
    );
    assert_eq!(
        r.kv_blocks.host_duplicate_landings(),
        0,
        "重绑不得留下重复落地指纹"
    );
    assert_eq!(
        r.kv_blocks.host_drop_missing(),
        before,
        "盘上有副本 ⇒ 丢陈旧副本不算『宿主缺失』"
    );
}

/// **宿主满时不许把请求自己的前缀搬盘**（2026-12-03 两长会话轮转现场）。
///
/// 现场：A/B 各 40K 轮转，宿主被快照挤满时计划把**当前请求自己的整链**
/// 搬盘，紧接着回灌又从盘读回来 —— 每轮多 93 ms 盘→宿主 + 630 MiB 写放大。
/// 保护面（`protect_chains`）与 host-prune 分支必须同律。
#[test]
fn host_spill_never_evicts_the_request_own_prefix_to_disk() {
    let mut i = inputs();
    i.disk_bytes = 8 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 2 << 20; // 宿主 2 块 ⇒ 很容易满
    i.host_bytes = 2 << 20;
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
    r.attach_disk("/tmp/owl-disk-test-protect-spill")
        .expect("接盘");

    // 请求者的链（4 块）整条在宿主；另一条冷链（2 块）也在宿主 ⇒ 宿主 2 块装不下。
    let mine: Vec<u32> = (0..128).collect();
    let other: Vec<u32> = (9000..9064).collect();
    let mut t = Vec::new();
    r.kv_blocks.ensure_for_len(&mut t, mine.len()).expect("表");
    r.kv_blocks
        .register_chain_owned_tagged(&mine, &t, 1, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut t).expect("归还");
    let tail_mine = r.kv_blocks.tail_hash(&mine, 4).expect("我的尾");
    let mut t2 = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut t2, other.len())
        .expect("表");
    r.kv_blocks
        .register_chain_owned_tagged(&other, &t2, 2, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut t2).expect("归还");
    let tail_other = r.kv_blocks.tail_hash(&other, 2).expect("冷尾");

    for (tail, n) in [(tail_mine, 4usize), (tail_other, 2usize)] {
        for h in r.kv_blocks.chain_blocks(tail).into_iter().take(n) {
            let _ = r.kv_blocks.put_host(
                h,
                crate::host::HostBlock::from_bytes(vec![1u8; BLOCK_BYTES]),
            );
        }
    }

    // 我的链在保护面里；压力票要求腾宿主位。
    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: 0,
                host_kv_slots: 4,
                host_snap_slots: 0,
                why: NeedWhy::HostPressure,
            },
            &Protected {
                chains: r.kv_blocks.chain_blocks(tail_mine),
                snaps: vec![],
                active_sessions: Vec::new(),
            },
        )
        .expect("计划");
    let spilled: Vec<ChainHash> = v
        .out
        .iter()
        .filter_map(|o| match o {
            EvictOut::Kv {
                chain,
                sink: Sink::Disk,
                ..
            } => Some(*chain),
            _ => None,
        })
        .collect();
    assert!(
        !spilled.contains(&tail_mine),
        "保护面内的链不得搬盘（会立刻读回来）：{spilled:?}"
    );
}

/// **计划面的宿主可用量必须包含空转缓冲**（2026-12-03 账目口径案）。
///
/// 现场：真实 resident 950 MiB / 池 8 GiB，空转表里有 1.4 GiB 可复用缓冲，
/// 但 `available_bytes()` 把它们算成"已用" ⇒ 计划面读到 4.3 MiB ⇒ 把 KV 整链
/// 判给磁盘，下一轮再从盘读回（每轮多 55–227 ms TTFT）。
#[test]
fn plan_need_counts_spare_host_buffers_as_available() {
    let mut i = inputs();
    i.host_bytes = 8 << 20; // 8 块预算
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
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

    // 4 块落宿主后全部 evict ⇒ 内容没了，但缓冲留在空转表（预算仍占）。
    let a: Vec<u32> = (0..128).collect();
    let mut t = Vec::new();
    r.kv_blocks.ensure_for_len(&mut t, a.len()).expect("表");
    r.kv_blocks
        .register_chain_owned_tagged(&a, &t, 1, &[])
        .expect("登记");
    r.kv_blocks.release_table(&mut t).expect("归还");
    let tail = r.kv_blocks.tail_hash(&a, 4).expect("尾");
    for h in r.kv_blocks.chain_blocks(tail) {
        r.kv_blocks
            .put_host(
                h,
                crate::host::HostBlock::from_bytes(vec![3u8; BLOCK_BYTES]),
            )
            .expect("入宿主");
    }
    for h in r.kv_blocks.chain_blocks(tail) {
        r.kv_blocks
            .evict_host_copy(h)
            .expect("逐宿主副本（缓冲进空转表）");
    }
    assert_eq!(r.kv_blocks.host_used_bytes(), 0);
    assert!(
        r.kv_blocks.host_free_bytes() >= 4 * BLOCK_BYTES,
        "空转表应有 4 块"
    );

    // 计划面可用量 = 预算余量 + 空转缓冲；旧口径只看前者 ⇒ 这里会读到 0。
    let spare = r.host_spare_bytes().expect("可用量");
    assert!(
        spare >= 4 * BLOCK_BYTES,
        "空转 4 块必须算进可用量（旧口径这里是 0）：{spare}"
    );
    let budget_left = r
        .kv_blocks
        .shared_host_budget()
        .expect("共享档")
        .lock()
        .expect("锁")
        .available_bytes();
    assert_eq!(
        spare - budget_left,
        4 * BLOCK_BYTES,
        "差额必须正好是空转的 4 块（旧口径会少算这 4 块）"
    );
}

/// **会话不是整包硬排除门**（2026-12-16 现场）：
///
/// 单会话请求旧链里，本次命中前缀之后仍有 stale tail。若按
/// `Protected.active_sessions` 把该会话所有 KV 候选整包过滤，则会出现
/// “完整预算欠 122 页 / 可驱逐字节 3.4GB / 候选 0 票”的假性 `回收不可执行`。
/// store 必须按块级 `Protected.chains` 与槽引用 `refs` 决定能否过期：
/// 保护前缀（这里 root）不动，前缀后的设备尾块可以下沉/驱逐。
#[test]
fn active_session_stale_tail_is_evictable_without_whole_session_veto() {
    let mut r = core(1);
    let tokens: Vec<u32> = (5000..5128).collect(); // 4 个整块
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 128).expect("块表");
    r.kv_blocks
        .register_chain_owned_tagged(&tokens, &table, 7, &[])
        .expect("登记会话 7 的旧链");
    r.kv_blocks.release_table(&mut table).expect("归还块表");

    let root = r.kv_blocks.tail_hash(&tokens, 1).expect("根块");
    let tail = r.kv_blocks.tail_hash(&tokens, 4).expect("链尾");
    let free = r.kv_blocks.slots_free();
    assert_eq!(free, 60, "4 个设备块在驻留");

    // 请求属于会话 7（在飞/排队），命中前缀只保护 root；尾段是 stale tail。
    let protect = Protected {
        chains: vec![root],
        snaps: vec![],
        active_sessions: vec![7],
    };
    let v = r
        .plan_need(Need::kv(free + 1, NeedWhy::Admit), &protect)
        .expect("计划");
    assert!(
        v.deny.is_none(),
        "同一会话的未保护旧尾必须可回收，不能因 active_sessions 整包拒绝: {:?}",
        v.deny
    );
    assert!(
        v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Kv { chain, sink: Sink::Host, .. } if *chain == tail)),
        "应优先把未保护设备尾段下沉宿主（内容不丢）: {:?}",
        v.out
    );
}
