use super::*;

/// **无状态模型的前缀复用**(2026-12-02 Spark-X2.6):
/// `row_bytes == 0` 时页边界自洽，`reuse_face` 不得再按 GDN 快照裁剪；
/// 完全对齐仍保留末块重算（非空 prefill）。
#[test]
fn reuse_face_state_free_keeps_prefix_without_snapshots() {
    let mut i = inputs();
    i.gdn_row_bytes = 0;
    let r = StoreCore::open(
        i,
        AdmissionPolicy::new(1, QueuePolicy::Reject),
        kv_cfg(64, 32),
        cell_for(&i),
    )
    .expect("装配");
    assert!(r.state_free(), "无 GDN 行 = 无状态模型");
    let page = 32usize;
    let hashes: Vec<ChainHash> = (1..=5u64).map(ChainHash::new).collect();
    let hit = ChainHit {
        matched_blocks: 5,
        slots: vec![Some(0); 5],
        hashes,
    };
    let recall = RecallHit {
        kv_tier: Some(Tier::Gpu),
        snap_tier: None,
        blocks: 5,
    };
    let (m, dev) = r.reuse_face(&hit, &recall, 5 * page + 7, page);
    assert_eq!((m, dev), (5, 5), "纯 attention 不以不存在的快照裁剪");
    let (m, _) = r.reuse_face(&hit, &recall, 5 * page, page);
    assert_eq!(m, 4, "完全对齐仍保留末块重算");
}

/// **快照键重挂**(前缀无感删除):宿主层连内容一起换身份(零搬运),
/// **准入替换的资产清理**:宿主内容 + 状态账一起消;未知键响亮拒。
#[test]
fn drop_snap_asset_clears_host_and_state() {
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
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
    let key = SnapKey::at_boundary(ChainHash::new(0xD9));
    r.snapshot
        .state
        .register_snap(key, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let buf = r.snapshot.host.acquire().expect("借缓冲");
    r.snapshot.host.put(key, buf).expect("驻留");
    assert_eq!(r.snapshot.host.used_bytes(), BLOCK_BYTES);

    let drop = r.drop_snap_asset(key).expect("整体丢弃");
    assert_eq!(
        drop.tier,
        Tier::Host,
        "丢弃前所在层要报出来(设备槽由引擎清)"
    );
    assert_eq!(drop.bytes, BLOCK_BYTES);
    assert!(drop.disk_path.is_none(), "宿主快照没有盘副本");
    assert!(r.snapshot.state.locate(key).is_none(), "状态账已消");
    assert!(r.snapshot.host.get(key).is_none(), "宿主内容已消");
    assert_eq!(r.snapshot.host.used_bytes(), 0);
    assert!(r.drop_snap_asset(key).is_err(), "未知键必须响亮拒");
}

/// A1：共享宿主快照不得原地 rekey；拒绝必须发生在搬内容之前。
#[test]
fn shared_host_snapshot_rekey_is_rejected_before_moving_content() {
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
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
    let old = SnapKey::at_boundary(ChainHash::new(0xDA));
    let new = SnapKey::at_boundary(ChainHash::new(0xDB));
    r.snapshot.state.register_snap_owned(
        old,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        7,
        1,
    );
    r.snapshot.state.register_snap_owned(
        old,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        8,
        1,
    );
    let buf = r.snapshot.host.acquire().expect("借缓冲");
    r.snapshot.host.put(old, buf).expect("驻留");

    assert!(!r.snapshot.rekey_snap(old, new), "共享 key 必须拒重挂");
    assert!(
        r.snapshot.host.get(old).is_some(),
        "拒绝必须发生在宿主搬运之前"
    );
    assert!(r.snapshot.host.get(new).is_none(), "不得出现新键内容");
    assert_eq!(r.snapshot.state.locate(old), Some(Tier::Host));
    assert!(r.snapshot.state.locate(new).is_none());
}

/// A2：释放共享快照只减引用；最后一个 holder 才清宿主/状态账。
#[test]
fn release_shared_snapshot_keeps_content_until_last_holder() {
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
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
    let key = SnapKey::at_boundary(ChainHash::new(0xDC));
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        7,
        1,
    );
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        8,
        1,
    );
    let buf = r.snapshot.host.acquire().expect("借缓冲");
    r.snapshot.host.put(key, buf).expect("驻留");

    let first = r.release_snap_for_session(7, key).expect("释放 A");
    assert!(first.released);
    assert_eq!(first.remaining, 1);
    assert!(first.dropped.is_none(), "还有 B holder，内容不能丢");
    assert!(r.snapshot.host.get(key).is_some());
    assert_eq!(r.snapshot.state.locate(key), Some(Tier::Host));

    let last = r.release_snap_for_session(8, key).expect("释放 B");
    assert!(last.released);
    assert_eq!(last.remaining, 0);
    assert!(last.dropped.is_some(), "最后一个 holder 必须物理出账");
    assert!(r.snapshot.host.get(key).is_none());
    assert!(r.snapshot.state.locate(key).is_none());
}

/// **复用面裁剪门（2026-11-13）**：`reuse_face` 是引擎复用面的**单源**
/// （末块重算 + 快照边界裁剪 + recall 快路），直接钉死三条语义：
/// ① 命中面恰好对齐 prompt ⇒ 末块留给 prefill（非空 chunk）；
/// ② 尾边界无快照 ⇒ 一路往回裁到最近在账的快照；
/// ③ recall 命中状态快照域且无需重算尾块 ⇒ 不裁（快路）；
/// ④ `dev` 只数设备槽（宿主占位 `None` 不算）。
#[test]
fn reuse_face_trims_to_snapshot_boundary_and_keeps_tail_for_prefill() {
    let mut r = core(1);
    let page = 32usize;
    let hashes: Vec<ChainHash> = (1..=5u64).map(ChainHash::new).collect();
    let hit = ChainHit {
        matched_blocks: 5,
        slots: vec![Some(0), Some(1), Some(2), None, None],
        hashes: hashes.clone(),
    };
    // `slot=None` 的合成格必须真的落宿主，否则会被新的载体校验判成幽灵。
    for h in [hashes[3], hashes[4]] {
        r.kv_blocks
            .host_put(h, crate::host::HostBlock::zeroed(BLOCK_BYTES))
            .expect("宿主驻留");
    }
    let recall = RecallHit {
        kv_tier: Some(Tier::Gpu),
        snap_tier: None,
        blocks: 5,
    };
    // ① 完全对齐 ⇒ 末块重算（哪怕快照就在末边界）。
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(hashes[3]),
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
    );
    let (m, dev) = r.reuse_face(&hit, &recall, 5 * page, page);
    assert_eq!(m, 4, "完全对齐必须保留末块重算");
    assert_eq!(dev, 3, "dev 只数设备槽（块 3/4 是宿主占位）");

    // ② 尾边界无快照 ⇒ 裁到最近在账的边界：只留边界 1 的快照。
    r.drop_snap_asset(SnapKey::at_boundary(hashes[3]))
        .expect("撤边界 3");
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(hashes[1]),
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
    );
    let (m, dev) = r.reuse_face(&hit, &recall, 5 * page + 7, page);
    assert_eq!(m, 2, "必须裁到最后一个有快照的边界（块 1 之后）");
    assert_eq!(dev, 2, "裁后的设备槽数");

    // ③ recall 命中状态快照域 + 无需重算 ⇒ 快路不裁。
    // 快路的 recall.snap_tier 对应**尾块** hashes[4]，先补上这张快照。
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(hashes[4]),
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
    );
    let recall_snap = RecallHit {
        kv_tier: Some(Tier::Gpu),
        snap_tier: Some(Tier::Gpu),
        blocks: 5,
    };
    let (m, dev) = r.reuse_face(&hit, &recall_snap, 5 * page + 7, page);
    assert_eq!(m, 5, "recall 命中快照 + 不对齐 ⇒ 不裁");
    assert_eq!(dev, 3);

    // ④ 完全对齐时快路不生效（仍要留末块）⇒ 仍走快照裁剪。
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(hashes[3]),
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
    );
    let (m, _) = r.reuse_face(&hit, &recall_snap, 5 * page, page);
    assert_eq!(m, 4, "对齐 ⇒ 末块重算优先于 recall 快路");

    // ⑤ 一个快照都不在账 ⇒ 复用面为 0（宁少不错）。
    let empty = ChainHit {
        matched_blocks: 5,
        slots: vec![Some(0); 5],
        hashes: (11..=15u64).map(ChainHash::new).collect(),
    };
    let (m, dev) = r.reuse_face(&empty, &recall, 5 * page + 7, page);
    assert_eq!((m, dev), (0, 0), "无快照边界 = 不可复用");

    // ⑥ **幽灵宿主格**：树/快照账都在，但 slot=None 且 Host/Disk 都没有
    // 内容（旧盘池跨重启现场）。必须按 cache miss 截到 0，不能让后续
    // `plan_onload` 以“不在宿主层”杀掉整个 turn。
    let ghost_hash = ChainHash::new(0xD1);
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(ghost_hash),
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
    );
    let ghost = ChainHit {
        matched_blocks: 1,
        slots: vec![None],
        hashes: vec![ghost_hash],
    };
    let ghost_recall = RecallHit {
        kv_tier: Some(Tier::Host),
        snap_tier: Some(Tier::Gpu),
        blocks: 1,
    };
    let (m, dev) = r.reuse_face(&ghost, &ghost_recall, page + 7, page);
    assert_eq!((m, dev), (0, 0), "载体缺失的宿主格必须降级为 cache miss");

    // ⑦ **幽灵快照**：KV 载体在宿主，但状态账说 Host、snap_host 里没有内容。
    // 旧逻辑只看 `state.locate().is_some()` ⇒ 会误判可复用，后续
    // `snap_ensure_resident` 再失败；这里必须同样裁到 0。
    let gs = ChainHash::new(0xD2);
    r.kv_blocks
        .host_put(gs, crate::host::HostBlock::zeroed(BLOCK_BYTES))
        .expect("KV 宿主驻留");
    r.snapshot.state.register_snap(
        SnapKey::at_boundary(gs),
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
    );
    let ghost_snap = ChainHit {
        matched_blocks: 1,
        slots: vec![None],
        hashes: vec![gs],
    };
    let ghost_snap_recall = RecallHit {
        kv_tier: Some(Tier::Host),
        snap_tier: Some(Tier::Host),
        blocks: 1,
    };
    let (m, _) = r.reuse_face(&ghost_snap, &ghost_snap_recall, page + 7, page);
    assert_eq!(m, 0, "快照账在但宿主内容缺失 ⇒ 必须 cache miss");
}

/// 设备层只动账(槽是池的活);目标已在账 / 账表不平 ⇒ 拒且原样不动。
#[test]
fn rekey_snap_moves_host_content_without_copy() {
    // 共享宿主池：KV 与快照同一本账（2026-11-18 裁决）
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    // 宿主层块粒度 = 一条快照字节(attach 前是占位 1 字节)
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    let old = SnapKey::at_boundary(ChainHash::new(0xA1));
    let new = SnapKey::at_boundary(ChainHash::new(0xA2));
    r.snapshot
        .state
        .register_snap(old, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let buf = r.snapshot.host.acquire().expect("借缓冲");
    r.snapshot.host.put(old, buf).expect("驻留");
    assert!(r.snapshot.rekey_snap(old, new), "宿主层重挂");
    assert_eq!(r.snapshot.state.locate(new), Some(Tier::Host), "账随键走");
    assert!(r.snapshot.host.get(old).is_none(), "旧键内容必须已换身份");
    assert!(r.snapshot.host.get(new).is_some(), "新键拿到同一份内容");
    assert_eq!(r.snapshot.host.used_bytes(), BLOCK_BYTES, "零搬运");
    // 设备层只动账
    let g_old = SnapKey::at_boundary(ChainHash::new(0xB1));
    let g_new = SnapKey::at_boundary(ChainHash::new(0xB2));
    r.snapshot
        .state
        .register_snap(g_old, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    assert!(r.snapshot.rekey_snap(g_old, g_new));
    assert_eq!(r.snapshot.state.locate(g_new), Some(Tier::Gpu));
    // 目标已在账 ⇒ 拒(不许覆盖)
    assert!(!r.snapshot.rekey_snap(g_new, new));
    // 账说宿主、驻留表里没有 ⇒ 拒(不许猜),且账原样不动
    let h = SnapKey::at_boundary(ChainHash::new(0xC1));
    r.snapshot
        .state
        .register_snap(h, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    assert!(!r
        .snapshot
        .rekey_snap(h, SnapKey::at_boundary(ChainHash::new(0xC2))));
    assert_eq!(
        r.snapshot.state.locate(h),
        Some(Tier::Host),
        "拒时必须原样不动"
    );
}

/// **两个账域同表(状态快照域 Host 方向)** §30:状态快照域宿主有位 ⇒ 快照出
/// `Snap{Host}` 票(不再只能等 capture 撞满时被 engine 池被动逐)。
#[test]
fn plan_need_moves_durable_snapshot_to_host_when_room() {
    let i = inputs();
    // KV 块账房只拿一半 host ⇒ 状态快照域有 4 MiB 宿主编
    let mut cfg = kv_cfg(8, 8);
    cfg.host_bytes = 4 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        cfg,
        cell_for(&i),
    )
    .expect("装配");
    // 注册状态快照域布局(一条快照 = 1 MiB)
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");
    assert!(
        r.snapshot.host.free_slots().expect("空闲读数") >= 1,
        "状态快照域宿主应可容至少一张"
    );
    let key = SnapKey::at_boundary(ChainHash::new(9));
    r.snapshot
        .state
        .register_snap(key, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);

    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(v.deny.is_none(), "宿主有位 ⇒ 不拒:{:?}", v.deny);
    assert!(
        matches!(v.out.as_slice(), [EvictOut::Snap { key: k, sink: Sink::Host }] if *k == key),
        "状态快照域应出 Host 票:{v:?}"
    );
}

/// A5：plan 零副作用；commit 才清 host/state；计划后新增 holder = Busy。
#[test]
fn plan_drop_snap_is_side_effect_free_and_commit_rechecks_holders() {
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 8 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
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
    let key = SnapKey::at_boundary(ChainHash::new(0xDD));
    r.snapshot
        .state
        .register_snap(key, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let buf = r.snapshot.host.acquire().expect("借缓冲");
    r.snapshot.host.put(key, buf).expect("驻留");

    let plan = r.plan_drop_snap(key).expect("drop 计划");
    assert_eq!(plan.tier, Tier::Host);
    assert!(r.snapshot.host.get(key).is_some(), "plan 不得动宿主");
    assert!(r.snapshot.state.locate(key).is_some(), "plan 不得动状态账");

    // 计划后新增软 holder ⇒ commit 必须拒，状态/宿主原样。
    r.snapshot
        .state
        .add_snap_holder(key, crate::state::SnapHolder::Session(7))
        .expect("计划后新增 holder");
    assert!(matches!(
        r.commit_drop_snap(&plan),
        Err(crate::error::StoreError::Busy(_))
    ));
    assert!(r.snapshot.host.get(key).is_some());
    assert_eq!(r.snapshot.state.locate(key), Some(Tier::Host));

    // 回到计划时的 holder 集合，commit 成功。
    r.snapshot
        .state
        .remove_snap_holder(key, crate::state::SnapHolder::Session(7))
        .expect("移除 holder");
    let dropped = r.commit_drop_snap(&plan).expect("commit");
    assert_eq!(dropped.tier, Tier::Host);
    assert!(r.snapshot.host.get(key).is_none());
    assert!(r.snapshot.state.locate(key).is_none());
}

/// **2026-12-04 用户裁决**：设备槽挤兑时加速面快照必须能被强制丢弃 ——
/// 共享/Turn 软 holder 不再阻断（硬面由调用方先剔除）。
#[test]
fn forced_drop_plan_ignores_soft_holders_and_commit_drops_them() {
    let mut r = core(1);
    let key = SnapKey::at_boundary(ChainHash::new(0xE1));
    // 两个共享 holder：普通计划必须拒。
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        7,
        1,
    );
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        8,
        1,
    );
    assert!(matches!(
        r.plan_drop_snap(key),
        Err(crate::error::StoreError::Busy(_))
    ));

    let plan = r.plan_drop_snap_forced(key).expect("强制计划");
    assert!(plan.forced);
    assert_eq!(plan.holders.len(), 2, "计划仍如实记录 holder");
    // 计划后新增 holder 也不阻断（forced）。
    r.snapshot
        .state
        .add_snap_holder(key, crate::state::SnapHolder::Session(9))
        .expect("新增 holder");
    let dropped = r.commit_drop_snap(&plan).expect("强制 commit");
    assert_eq!(dropped.tier, Tier::Host);
    assert!(r.snapshot.state.locate(key).is_none(), "账必须出清");
}

/// A5：共享 holder 不允许 drop 计划；三层账对账能报缺失 host。
#[test]
fn plan_drop_snap_rejects_shared_and_invariant_reports_missing_host() {
    let mut r = core(1);
    let key = SnapKey::at_boundary(ChainHash::new(0xDE));
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        7,
        1,
    );
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Host,
        SnapDurability::Durable,
        8,
        1,
    );
    assert!(matches!(
        r.plan_drop_snap(key),
        Err(crate::error::StoreError::Busy(_))
    ));

    let ghost = SnapKey::at_boundary(ChainHash::new(0xDF));
    r.snapshot
        .state
        .register_snap(ghost, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let issues = r.check_snapshot_invariants();
    assert!(
        issues.iter().any(|s| s.contains("state=Host 但宿主无内容")),
        "必须报 host 缺失:{issues:?}"
    );
}

/// A4：soft held 快照优先 Host/Disk；无下一层时单 Session 软 holder 允许 Drop。
#[test]
fn soft_held_snapshot_prefers_host_then_drop_without_lower_tier() {
    // 有宿主：soft held 快照应出 Host 票。
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut cfg = kv_cfg(8, 8);
    cfg.host_bytes = 4 << 20;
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
    let key = SnapKey::at_boundary(ChainHash::new(0xAD));
    r.snapshot.state.register_snap_owned(
        key,
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
        7,
        1,
    );
    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(
        v.out.iter().all(|o| !matches!(
            o,
            EvictOut::Snap {
                sink: Sink::Drop,
                ..
            }
        )),
        "有宿主时 soft held 快照不得 Drop:{v:?}"
    );
    assert!(
        v.out
            .iter()
            .any(|o| matches!(o, EvictOut::Snap { key: k, sink: Sink::Host } if *k == key)),
        "soft held 快照应下沉 Host:{v:?}"
    );

    // 无宿主：单 Session 软 holder 允许 Drop（force 失效；engine 侧是软引用）。
    let mut r2 = core_no_host(1);
    let key2 = SnapKey::at_boundary(ChainHash::new(0xAE));
    r2.snapshot.state.register_snap_owned(
        key2,
        BLOCK_BYTES,
        Tier::Gpu,
        SnapDurability::Durable,
        7,
        1,
    );
    let v2 = r2
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(
        v2.out
            .iter()
            .any(|o| matches!(o, EvictOut::Snap { key: k, sink: Sink::Drop } if *k == key2)),
        "无下一层时单软 holder 允许 Drop:{v2:?}"
    );
}

/// **Transient 只丢不沉**(事实档,§30.1):生成段快照即使宿主有位也不下沉。
#[test]
fn plan_need_never_offloads_transient_snapshot() {
    let i = inputs();
    let mut cfg = kv_cfg(8, 8);
    cfg.host_bytes = 4 << 20;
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
    let key = SnapKey::at_boundary(ChainHash::new(11));
    r.snapshot
        .state
        .register_snap(key, BLOCK_BYTES, Tier::Gpu, SnapDurability::Transient);

    let v = r
        .plan_need(
            Need {
                slots: 0,
                snap_bytes: BLOCK_BYTES,
                host_kv_slots: 0,
                host_snap_slots: 0,
                why: NeedWhy::Pressure,
            },
            &Protected::default(),
        )
        .expect("计划");
    assert!(
        v.out.iter().all(|o| !matches!(
            o,
            EvictOut::Snap {
                sink: Sink::Host,
                ..
            }
        )),
        "Transient 不得下沉:{v:?}"
    );
    assert!(
        v.out.iter().any(|o| matches!(
            o,
            EvictOut::Snap {
                sink: Sink::Drop,
                ..
            }
        )),
        "买不起宿主 ⇒ 仍有 Drop 票:{v:?}"
    );
}

/// 2026-11-18 共享池：快照下沉时若宿主被 **KV 副本**占满，必须让 KV 让位
/// （而不是让快照“沉不下就丢”）。
#[test]
fn snapshot_offload_evicts_kv_host_when_shared_pool_full() {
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
        .expect("KV 布局");
    r.attach_snap_layout(crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch: 1,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    })
    .expect("状态快照域布局");

    let toks = toks(32);
    let mut table = Vec::new();
    r.kv_blocks.ensure_for_len(&mut table, 32).expect("块表");
    r.kv_blocks.register_chain(&toks, &table).expect("登记链");
    r.kv_blocks.release_table(&mut table).expect("归还表");
    let kv = r.kv_blocks.tail_hash(&toks, 1).expect("KV 身份");
    r.kv_blocks
        .put_host(
            kv,
            crate::host::HostBlock::from_bytes(vec![7u8; BLOCK_BYTES]),
        )
        .expect("KV 占满宿主");
    assert_eq!(
        r.kv_blocks.host_free_slots().expect("空闲读数"),
        0,
        "共享池被 KV 占满"
    );

    let k = SnapKey::at_boundary(ChainHash::new(0x41));
    r.snapshot
        .state
        .register_snap(k, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    let _p = r.plan_snap_offload(k, 0).expect("纯计划可出片");
    assert!(
        r.begin_snap_offload().is_err(),
        "宿主满时 begin 必须 Exhausted，plan 不偷偷逐宿主"
    );
    let relief = r.plan_snap_host_reclaim(k).expect("快照下沉宿主让位计划");
    assert_eq!(relief.kv_chains, vec![kv], "store 选宿主 KV 冷块让位");
    assert!(r.kv_blocks.host_contains(kv), "plan 零副作用");
    r.commit_host_relief(&relief).expect("提交让位");
    let _pieces = r.plan_snap_offload(k, 0).expect("让位后快照计划");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    r.commit_snap_offload(k, table).expect("落账");
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Host));
    assert!(r.snapshot.host.get(k).is_some());
    assert!(!r.kv_blocks.host_contains(kv), "KV 宿主副本已被逐出");
    assert!(r.kv_blocks.host_relief_blocks() >= 1, "让位计数应入账");
}

/// 2026-11-18 TTFT 保护：宿主快照接近容量且无空转块时，下沉应**逐一条
/// 最冷宿主快照并复用其宿主块**，而不是在 prefill 关键路径上新分配大块。
#[test]
fn snap_offload_reuses_host_block_near_capacity() {
    let mut i = inputs();
    i.host_bytes = 4 * BLOCK_BYTES;
    let mut cfg = kv_cfg(64, 32);
    cfg.host_bytes = 4 * BLOCK_BYTES;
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

    let olds: Vec<SnapKey> = (0..3)
        .map(|n| SnapKey::at_boundary(ChainHash::new(0x50 + n)))
        .collect();
    for k in &olds {
        r.snapshot
            .state
            .register_snap(*k, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
        let buf = r.snapshot.host.acquire().expect("宿主块");
        r.snapshot.host.put(*k, buf).expect("驻留");
    }
    assert_eq!(r.snapshot.host.used_bytes(), 3 * BLOCK_BYTES);
    assert_eq!(r.snapshot.host.free_bytes(), 0, "空转表已空");

    let new = SnapKey::at_boundary(ChainHash::new(0x60));
    r.snapshot
        .state
        .register_snap(new, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    let relief = r.plan_snap_host_reclaim(new).expect("近满复用计划");
    assert_eq!(relief.snap_keys.len(), 1, "store 选一条最冷宿主快照复用");
    assert_eq!(r.snapshot.host.evicted_bytes(), 0, "plan 零副作用");
    r.commit_host_relief(&relief).expect("逐旧快照");
    let _pieces = r.plan_snap_offload(new, 0).expect("下沉计划");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    r.commit_snap_offload(new, table).expect("落账");

    assert_eq!(r.snapshot.host.used_bytes(), 3 * BLOCK_BYTES, "块数不增长");
    assert_eq!(
        r.snapshot.host.evicted_bytes(),
        BLOCK_BYTES as u64,
        "逐出一条旧宿主快照"
    );
    assert_eq!(r.snapshot.state.locate(new), Some(Tier::Host));
    assert_eq!(
        olds.iter()
            .filter(|k| r.snapshot.state.locate(**k).is_none())
            .count(),
        1,
        "只逐一条最冷旧快照"
    );
}

/// **盘副本是权威：宿主让位只能降层，不能把快照整体丢账**（2026-12-03）。
///
/// 现场形状：宿主预算 = 一条快照；旧快照 k1 已 Host→Disk，但仍占宿主
/// 副本；新快照 k2 需要宿主。旧路径 `host.evict + drop_snap_force` 把 k1
/// 的 state/holder 一起删掉，盘上文件成了无主死文件。正确终态 =
/// k1 状态降到 `Tier::Disk`、宿主副本释放，k2 正常落 Host。
#[test]
fn host_pressure_demotes_disk_backed_snapshot_instead_of_dropping_it() {
    let mut i = inputs();
    i.host_bytes = BLOCK_BYTES;
    i.disk_bytes = 4 * BLOCK_BYTES;
    let mut cfg = kv_cfg(8, 8);
    cfg.host_bytes = 0; // 宿主总预算全给状态快照域
    let dir = std::env::temp_dir().join(format!("owl-snap-host-demote-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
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
    r.attach_disk(&dir).expect("接盘");
    assert_eq!(r.snapshot.host.free_slots().expect("宿主空闲"), 1);

    let k1 = SnapKey::at_boundary(ChainHash::new(0x71));
    r.snapshot
        .state
        .register_snap(k1, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let buf = r.snapshot.host.acquire().expect("k1 宿主块");
    r.snapshot.host.put(k1, buf).expect("k1 驻留");
    let plan = r.snap_disk_plan_spill(k1).expect("k1 盘层计划");
    r.disk.snap_disk_commit_spill(&plan).expect("k1 盘层落账");
    assert!(r.disk.snap_disk_contains(k1), "k1 盘副本已存在");
    assert_eq!(r.snapshot.state.locate(k1), Some(Tier::Host));
    assert_eq!(r.snapshot.host.free_slots().expect("宿主空闲"), 0);

    let k2 = SnapKey::at_boundary(ChainHash::new(0x72));
    r.snapshot
        .state
        .register_snap(k2, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    let relief = r.plan_snap_host_reclaim(k2).expect("k2 宿主让位计划");
    assert_eq!(relief.snap_keys, vec![k1]);
    assert_eq!(r.snapshot.state.locate(k1), Some(Tier::Host), "plan 零副作用");
    r.commit_host_relief(&relief).expect("提交 k1 让位");
    let _pieces = r.plan_snap_offload(k2, 1).expect("k2 下沉计划");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    r.commit_snap_offload(k2, table).expect("k2 落主机");

    assert_eq!(
        r.snapshot.state.locate(k1),
        Some(Tier::Disk),
        "k1 盘副本仍在 ⇒ 状态必须降到 Disk，不能整体出账"
    );
    assert!(
        r.snapshot.host.get(k1).is_none(),
        "k1 宿主副本必须释放，否则腾不出槽"
    );
    assert!(r.disk.snap_disk_contains(k1), "k1 盘内容不能丢");
    assert_eq!(r.snapshot.state.locate(k2), Some(Tier::Host));
    assert_eq!(r.snapshot.host.used_bytes(), BLOCK_BYTES, "宿主只驻留 k2");

    let _ = std::fs::remove_dir_all(&dir);
}

/// **快照配对查询是双向的，且孤儿必须响亮**（2026-12-03）。
///
/// `SnapKey` 的身份就是 KV 边界 `ChainHash`，不需要第二张外键表：
/// - 正向：快照 → 快照层 + 边界 KV 载体；
/// - 反向：KV 边界 → 快照 key + 快照层；
/// - 快照在账、边界 KV 已不在树/盘 ⇒ `Err(Unknown)`（孤儿，不能 restore）。
#[test]
fn snap_kv_pair_queries_both_directions_and_reports_orphans() {
    let mut r = core(1);
    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记链");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let boundary = r.kv_blocks.tail_hash(&tokens, 1).expect("边界身份");

    let key = SnapKey::at_boundary(boundary);
    assert!(
        r.snap_kv_pair(key).expect("查询").is_none(),
        "未登记 = None"
    );
    assert!(r.snap_for_kv(boundary).is_none());

    r.snapshot
        .state
        .register_snap(key, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    let pair = r.snap_kv_pair(key).expect("查询").expect("在账");
    assert_eq!(pair.snap_tier, Tier::Gpu);
    assert!(
        matches!(pair.kv, Carrier::Device(_)),
        "边界 KV 应在设备层: {:?}",
        pair.kv
    );
    assert_eq!(
        r.snap_for_kv(boundary),
        Some((key, Tier::Gpu)),
        "反向查询必须命中同一 key/层"
    );

    let orphan_boundary = ChainHash::new(0xDEAD_BEEF);
    let orphan = SnapKey::at_boundary(orphan_boundary);
    r.snapshot
        .state
        .register_snap(orphan, BLOCK_BYTES, Tier::Disk, SnapDurability::Durable);
    assert!(
        matches!(r.snap_kv_pair(orphan), Err(StoreError::Unknown(_))),
        "快照在账但 KV 边界不在 ⇒ 必须报 Unknown，不能伪装成 None"
    );
    assert!(
        r.check_snapshot_invariants()
            .iter()
            .any(|s| s.contains("快照无 KV 边界")),
        "配对失守必须进入不变量报告"
    );
}

/// **孤儿快照清单**（2026-12-20 收口门）：配对律的另一半 —— 快照活过 KV 边界时
/// 必须能被**枚举出来**，否则 engine 侧永远收不到"该清谁"（旧实现：store 的
/// `reconcile_snapshot_layers(true)` 对 `Tier::Gpu` 明确"设备槽归 engine"，
/// 而 engine 从没清过 ⇒ 一次 boot 实测 26,490 项、`快照槽挤兑` 224 次）。
#[test]
fn snap_orphans_lists_unpaired_gpu_and_disk() {
    let mut r = core(1);
    // ① 成对：真登记一条 KV 链（边界块进设备树）+ 快照在 Gpu 层 ⇒ 不是孤儿
    let tokens = toks(32);
    let mut table = Vec::new();
    r.kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    r.kv_blocks.register_chain(&tokens, &table).expect("登记链");
    r.kv_blocks.release_table(&mut table).expect("归还");
    let boundary = r.kv_blocks.tail_hash(&tokens, 1).expect("边界身份");
    let paired = SnapKey::at_boundary(boundary);
    r.snapshot
        .state
        .register_snap(paired, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    // ② 孤儿：边界不存在 + 快照在 Gpu 层
    let orphan_gpu = SnapKey::at_boundary(ChainHash::new(0x0BAD_0001));
    r.snapshot
        .state
        .register_snap(orphan_gpu, BLOCK_BYTES, Tier::Gpu, SnapDurability::Durable);
    // ③ 孤儿：边界不存在 + 快照在 Disk 层
    let orphan_disk = SnapKey::at_boundary(ChainHash::new(0x0BAD_0002));
    r.snapshot.state.register_snap(
        orphan_disk,
        BLOCK_BYTES,
        Tier::Disk,
        SnapDurability::Durable,
    );

    let mut got: Vec<(SnapKey, Tier)> = r.snap_orphans();
    got.sort_by_key(|(k, _)| format!("{k:?}"));
    assert_eq!(got.len(), 2, "只该列出两个孤儿，成对的那个不能进: {got:?}");
    let keys: Vec<SnapKey> = got.iter().map(|(k, _)| *k).collect();
    assert!(keys.contains(&orphan_gpu), "设备层孤儿必须在清单里");
    assert!(keys.contains(&orphan_disk), "盘层孤儿必须在清单里");
    assert!(
        !keys.contains(&paired),
        "成对快照不是孤儿（否则收口会误删可用状态）"
    );
    // 层信息必须带出（engine 按层清：设备槽 vs 盘文件）
    assert_eq!(
        got.iter().find(|(k, _)| *k == orphan_gpu).map(|(_, t)| *t),
        Some(Tier::Gpu)
    );
}

/// **配对优先于层修复**：边界 KV 已不在树/盘时，Host 快照必须整体出账。
#[test]
fn reconcile_drops_unpaired_host_snapshot() {
    let mut r = core(1);
    let orphan = SnapKey::at_boundary(ChainHash::new(0xDEAD_5A17));
    r.snapshot
        .state
        .register_snap(orphan, BLOCK_BYTES, Tier::Host, SnapDurability::Durable);
    let buf = r.snapshot.host.acquire().expect("宿主块");
    r.snapshot.host.put(orphan, buf).expect("宿主驻留");

    let (repaired, fixed) = r.reconcile_snapshot_layers(true).expect("对账");
    assert_eq!(repaired, 0);
    assert_eq!(fixed, 1, "无 KV 边界的 Host 快照应出账");
    assert!(r.snapshot.state.locate(orphan).is_none(), "状态账已消");
    assert!(r.snapshot.host.get(orphan).is_none(), "宿主副本已消");
}

/// **两段（Layer Split）快照账**（2026-12-14 M3）：一条快照 = 两段切片之和。
///
/// 判据：`snap_bytes()`/`snap_file_bytes()` 含末段那半；`(首段,末段)` 诊断口
/// 与入参一致；单段档 `stage_slot_bytes == None`。为什么必须：只按首段记会让
/// 账**少一半**（与单卡不可比），宿主层一落地就装不下 —— 属静默失约。
#[test]
fn staged_snap_layout_accounts_both_stages() {
    let mut i = inputs();
    i.host_bytes = 16 << 20;
    let mut r = StoreCore::open(
        i,
        AdmissionPolicy::new(4, QueuePolicy::Reject),
        kv_cfg(64, 32),
        cell_for(&i),
    )
    .expect("装配");
    let layout = |epoch: u64| crate::kv_block_store::PoolLayout {
        class: crate::kv_block_store::BlockClass::GdnRow,
        epoch,
        pieces: vec![crate::kv_block_store::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: BLOCK_BYTES,
        }],
    };
    // 单段档：账 = 本段，诊断口 None。
    r.attach_snap_layout(layout(1)).expect("单段布局");
    assert_eq!(r.snapshot.snap_bytes(), BLOCK_BYTES, "单段：一条 = 本段");
    assert_eq!(r.snapshot.stage_bytes(), None, "单段档不出两段诊断口");
    // 两段档：首段 BLOCK_BYTES + 末段 3/4 ⇒ 账 = 和（world = 1）。
    let far = BLOCK_BYTES / 4 * 3;
    r.attach_snap_layout_staged(layout(2), far)
        .expect("两段布局");
    assert_eq!(
        r.snapshot.snap_bytes(),
        BLOCK_BYTES + far,
        "两段：一条 = 两段之和"
    );
    assert_eq!(
        r.snapshot.stage_bytes(),
        Some((BLOCK_BYTES, far)),
        "两段诊断口 = (首段,末段)"
    );
    assert_eq!(
        r.snap_file_bytes(),
        BLOCK_BYTES + far,
        "一条快照的总字节（world=1）随之翻倍的口径必须含末段"
    );
}
