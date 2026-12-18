//! **状态快照域三层化门(§25.2)**:快照 = 「槽 × 片」的一种块 —— 下沉/回灌用
//! **与 KV 块账房同一套机制**(plan → `face.swap` → commit),账在 `StateStore`。
//!
//! 无卡可跑(`CpuFace` 真字节搬运):
//! ① 设备 → 宿主 → 设备**逐字节一致**;②层账跟着走(`locate` / `snaps_in_tier`);
//! ③ 宿主满 = 响亮拒(零副作用);④回灌失败可回滚(缓冲放回宿主,内容不丢);
//! ⑤ **生成段(Transient)快照不可下沉** —— 逐出即丢,不占宿主带宽(§9.1(6)a)。

use owl_cpu::CpuFace;
use owl_iface::contract::{DeviceClient, Dtype, HeapRegion, PinnedRegion, SwapDir};
use owl_store::{
    AdmissionPolicy, BlockClass, BudgetInputs, ChainHash, KvBlockConfig, PieceSpec, PoolLayout,
    QueuePolicy, SnapDurability, SnapKey, SnapRole, StoreCore, StoreError, Tier,
};

const ROW_BYTES: usize = 64; // 一条"行宽"(片步长)
const ROWS: usize = 2; // 两片(模拟两层 × 1 quad)
const SNAP_BYTES: usize = ROW_BYTES * ROWS;

async fn snap_pieces(face: &mut CpuFace, slots: usize) -> Vec<PieceSpec> {
    let mut out = Vec::new();
    for _ in 0..ROWS {
        // 每片 = 一条缓冲,长 = 槽数 × 行宽(KV 块账房同构:池矩阵)
        let b = face
            .alloc(Dtype::F32, (ROW_BYTES / 4) * slots, "snap")
            .await
            .expect("快照池");
        out.push(PieceSpec {
            buf: b,
            stride_bytes: ROW_BYTES,
        });
    }
    out
}

fn core(host_bytes: usize) -> StoreCore {
    let inputs = BudgetInputs {
        v_card_bytes: 8 << 30,
        weights_bytes: 1 << 30,
        runtime_floor_bytes: 64 << 20,
        draft_pool_bytes: 0,
        gdn_row_bytes: 1 << 20,
        kv_bytes_per_token: 32 * 1024,
        page_tokens: 32,
        host_bytes,
        disk_bytes: 0,
        kv_face_bytes: 8 * (1 << 20),
    };
    let kv_cfg = KvBlockConfig {
        slots: 8,
        block_tokens: 32,
        block_bytes: 1 << 20,
        cache: owl_store::CachePolicy::Cap(8),
        host_bytes: 0, // KV 块账房关宿主:host 总量全给状态快照域(本测只看状态快照域)
        class: BlockClass::KvPage,
        label: "snap-test",
    };
    let cell = (owl_store::TierBudget {
        host_bytes: inputs.host_bytes,
        disk_bytes: inputs.disk_bytes,
    })
    .into_shared_ledger();
    StoreCore::open(
        inputs,
        AdmissionPolicy::new(2, QueuePolicy::Reject),
        kv_cfg,
        cell,
    )
    .expect("装配")
}

async fn seed(face: &mut CpuFace, ps: &[PieceSpec], slot: u32, seed: u8) {
    for p in ps {
        let pat: Vec<u8> = (0..p.stride_bytes)
            .map(|i| seed.wrapping_add(i as u8))
            .collect();
        let lease: Box<dyn PinnedRegion + Send> = Box::new(HeapRegion(pat));
        face.upload_pinned_async(
            lease,
            &p.buf,
            slot as usize * p.stride_bytes,
            p.stride_bytes,
        )
        .await
        .expect("seed");
    }
}

async fn read_slot(face: &mut CpuFace, ps: &[PieceSpec], slot: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for p in ps {
        let mut d = vec![0u8; p.stride_bytes];
        face.dtoh_at(&p.buf, slot as usize * p.stride_bytes, &mut d)
            .await
            .expect("读槽");
        out.extend_from_slice(&d);
    }
    out
}

fn key(n: u64) -> SnapKey {
    SnapKey::at_boundary(ChainHash::new(n))
}

#[tokio::test]
async fn snapshot_offload_and_reload_is_byte_identical() {
    let mut face = CpuFace::new();
    let ps = snap_pieces(&mut face, 4).await;
    let mut r = core(SNAP_BYTES); // 宿主预算 = 一条快照(门③才好判)
    r.attach_snap_layout(PoolLayout {
        class: BlockClass::GdnRow,
        epoch: 0,
        pieces: ps.clone(),
    })
    .expect("注册状态快照域布局");
    assert_eq!(r.snapshot.snap_bytes(), SNAP_BYTES);

    // 槽 0 上有一条快照(设备层)
    let k = key(7);
    seed(&mut face, &ps, 0, 0x11).await;
    let before = read_slot(&mut face, &ps, 0).await;
    r.snapshot
        .state
        .register_snap(k, SNAP_BYTES, Tier::Gpu, SnapDurability::Durable);
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Gpu));
    assert_eq!(r.snapshot.state.snaps_in_tier(Tier::Gpu), (1, SNAP_BYTES));

    // ① 下沉:设备槽 0 → 宿主(一条 swap 搬 N 片)
    let pieces = r.plan_snap_offload(k, 0).expect("下沉计划");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    let conn = face
        .swap(SwapDir::Out, &pieces[0], Box::new(table))
        .await
        .expect("swap(Out)");
    let table = owl_store::SlotTable::reclaim(conn).expect("回执取台");
    r.commit_snap_offload(k, table).expect("下沉记账");
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Host), "层应下沉");
    assert_eq!(r.snapshot.host.used_bytes(), SNAP_BYTES, "宿主层应真有驻留");
    assert_eq!(r.snapshot.state.snaps_in_tier(Tier::Host), (1, SNAP_BYTES));

    // ② 回灌:宿主 → 设备槽 2(另一槽 ⇒ 证明内容跟着走,不是原地)
    let pieces = r.plan_snap_onload(k, 2).expect("回灌计划");
    let table = r.begin_snap_onload(k).expect("取宿主内容");
    let conn = face
        .swap(SwapDir::In, &pieces[0], Box::new(table))
        .await
        .expect("swap(In)");
    let table = owl_store::SlotTable::reclaim(conn).expect("回执取台");
    r.commit_snap_onload(k, table).expect("回灌记账");
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Gpu), "层应回设备");
    assert_eq!(r.snapshot.host.used_bytes(), 0, "宿主层应清空");
    assert_eq!(
        read_slot(&mut face, &ps, 2).await,
        before,
        "**逐字节一致**(门④)"
    );

    // ③ 宿主层满 ⇒ **政策 = 逐最冷腾位**(2026-10-19 改;旧 = 响亮拒 ⇒ 调用方
    //    回落"丢**新**快照" ⇒ 实测把整条链的旧边界挤死,部分前缀复用面 29%)。
    //    预算 = 一条 ⇒ 第二条装不下 ⇒ 逐最冷(此处只有 k2)后新条目落位。
    let k2 = key(8);
    r.snapshot
        .state
        .register_snap(k2, SNAP_BYTES, Tier::Gpu, SnapDurability::Durable);
    let p1 = r.plan_snap_offload(k2, 3).expect("第一条");
    let t1 = r.begin_snap_offload().expect("借宿主槽台");
    let c1 = face
        .swap(SwapDir::Out, &p1[0], Box::new(t1))
        .await
        .expect("swap");
    r.commit_snap_offload(k2, owl_store::SlotTable::reclaim(c1).expect("台"))
        .expect("落账");
    assert_eq!(
        r.snapshot.host.free_slots().expect("宿主空闲"),
        0,
        "预算 = 一条 ⇒ 此刻宿主满"
    );
    let k3 = key(9);
    r.snapshot
        .state
        .register_snap(k3, SNAP_BYTES, Tier::Gpu, SnapDurability::Durable);
    let p3 = r.plan_snap_offload(k3, 1).expect("宿主满 ⇒ 纯计划仍可出片");
    let relief = r.plan_snap_host_reclaim(k3).expect("store 选宿主让位");
    assert_eq!(relief.snap_keys, vec![k2]);
    r.commit_host_relief(&relief).expect("提交让位");
    let t3 = r.begin_snap_offload().expect("借宿主槽台");
    let c3 = face
        .swap(SwapDir::Out, &p3[0], Box::new(t3))
        .await
        .expect("swap");
    r.commit_snap_offload(k3, owl_store::SlotTable::reclaim(c3).expect("台"))
        .expect("落账");
    assert_eq!(
        r.snapshot.state.locate(k2),
        None,
        "最冷条目 k2 应被逐(内容整体丢)"
    );
    assert_eq!(
        r.snapshot.state.locate(k3),
        Some(Tier::Host),
        "新条目应落宿主"
    );
    assert!(
        r.snapshot.host.evicted_bytes() >= SNAP_BYTES as u64,
        "逐出量应入账(观测面)"
    );

    // ④ 回灌失败可回滚:缓冲放回宿主(内容不丢)
    let _pieces = r.plan_snap_onload(k3, 0).expect("回灌计划");
    let _table = r.begin_snap_onload(k3).expect("取宿主内容");
    // 失败路径:台子随失败的 connector 消失 ⇒ 条目删(不留假账)
    r.abort_snap_onload(k3).expect("回滚");
    assert_eq!(r.snapshot.state.locate(k3), None, "内容已丢 ⇒ 条目一并删");
    assert_eq!(r.snapshot.host.used_bytes(), 0, "宿主账同步清");
}

/// 2026-11-18 共享池：KV 与快照不再预切分片，两个账域看到同一个宿主总预算。
#[tokio::test]
async fn snap_host_shares_kv_host_pool() {
    let mut face = CpuFace::new();
    let ps = snap_pieces(&mut face, 2).await;
    let mut r = core(1 << 20); // host 总量 1MiB,全给状态快照域(KV 块账房分片 0)
    r.attach_snap_layout(PoolLayout {
        class: BlockClass::GdnRow,
        epoch: 0,
        pieces: ps.clone(),
    })
    .expect("布局");
    assert_eq!(r.snapshot.host.budget_bytes(), 1 << 20);
    assert_eq!(
        r.snapshot.host.free_slots().expect("宿主空闲"),
        (1 << 20) / SNAP_BYTES
    );
    assert_eq!(
        r.kv_blocks.host_budget_bytes(),
        1 << 20,
        "两个账域共享同一总池"
    );
}

/// ⑤ **生成段(Transient)快照不可下沉**:逐出即丢,不占宿主带宽。
/// 判据 = 响亮拒(指名道姓)+ 零副作用(层/宿主账都不动)⇒ 引擎会走"沉不下⇒丢"路。
#[tokio::test]
async fn transient_snapshot_is_not_offloadable() {
    let mut face = CpuFace::new();
    let ps = snap_pieces(&mut face, 2).await;
    let mut r = core(1 << 20);
    r.attach_snap_layout(PoolLayout {
        class: BlockClass::GdnRow,
        epoch: 0,
        pieces: ps.clone(),
    })
    .expect("布局");
    let k = key(11);
    seed(&mut face, &ps, 0, 0x22).await;
    r.snapshot
        .state
        .register_snap(k, SNAP_BYTES, Tier::Gpu, SnapDurability::Transient);
    assert_eq!(
        r.snapshot.state.snap_durability(k),
        Some(SnapDurability::Transient)
    );
    assert_eq!(r.snapshot.state.snaps_transient(), 1);
    // 宿主预算**充足**,但 Transient 一律拒(不是"装不下",是"不值得搬")
    let err = match r.plan_snap_offload(k, 0) {
        Ok(_) => panic!("Transient 必须拒"),
        Err(e) => e,
    };
    assert!(matches!(err, StoreError::Invariant(_)), "得 {err:?}");
    assert_eq!(
        r.snapshot.state.locate(k),
        Some(Tier::Gpu),
        "拒后层不动(零副作用)"
    );
    assert_eq!(r.snapshot.host.used_bytes(), 0, "宿主账不动");
    // 前缀段(Durable)同槽同预算 = 照旧可沉(证明拒的是档不是环境)
    let kd = key(12);
    r.snapshot
        .state
        .register_snap(kd, SNAP_BYTES, Tier::Gpu, SnapDurability::Durable);
    r.plan_snap_offload(kd, 1).expect("Durable 可沉");
}
/// ⑥ **同名边界快照重拍不留幽灵**(2026-10-28 定谳)。
///
/// 病灶:同一条 token 链重算(turn 裁尾重算 / 同 prompt 再次到达同一边界)
/// 会得到**同一个 `SnapKey`**。若该键此前已下沉到宿主(内容还在),而拍摄侧
/// 直接 `state.register_snap_owned(.., Tier::Gpu)`,层账变 Gpu 但宿主副本留着
/// ⇒ 之后任何 Host 下沉走到 `snap_host.put` 都撞「块 … 已在宿主层」⇒ 整个
/// turn 500(实测:同 prompt 第 3 次请求必现)。
///
/// 门:重拍后宿主账必须清零,且**能再沉一次**(端到端的"毒化解除"判据)。
#[tokio::test]
async fn recapture_drops_stale_host_copy() {
    let mut face = CpuFace::new();
    let ps = snap_pieces(&mut face, 4).await;
    let mut r = core(1 << 20);
    r.attach_snap_layout(PoolLayout {
        class: BlockClass::GdnRow,
        epoch: 0,
        pieces: ps.clone(),
    })
    .expect("布局");
    let k = key(21);
    seed(&mut face, &ps, 0, 0x33).await;
    r.register_snap_captured(
        k,
        SNAP_BYTES,
        SnapDurability::Durable,
        7,
        4,
        owl_store::SnapRole::History,
    )
    .expect("首拍");
    // 沉到宿主(此刻宿主真有内容)
    let pieces = r.plan_snap_offload(k, 0).expect("下沉计划");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    let conn = face
        .swap(SwapDir::Out, &pieces[0], Box::new(table))
        .await
        .expect("swap");
    r.commit_snap_offload(k, owl_store::SlotTable::reclaim(conn).expect("台"))
        .expect("落账");
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Host));
    assert_eq!(r.snapshot.host.used_bytes(), SNAP_BYTES);

    // 重拍同一边界(同键):幽灵必须当场丢
    let (ghosts, ghost_path) = r
        .register_snap_captured(
            k,
            SNAP_BYTES,
            SnapDurability::Durable,
            7,
            4,
            owl_store::SnapRole::History,
        )
        .expect("重拍");
    assert_eq!(ghosts, 1, "应丢掉一份旧副本");
    assert!(ghost_path.is_none(), "本场景只有宿主副本，无盘路径");
    assert_eq!(
        r.snapshot.host.used_bytes(),
        0,
        "宿主账必须清零(否则是幽灵)"
    );
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Gpu), "层账回到设备");

    // 再沉一次:病灶版在这里抛「已在宿主层」
    let pieces = r.plan_snap_offload(k, 1).expect("重拍后可再沉(零幽灵)");
    let table = r.begin_snap_offload().expect("借宿主槽台");
    let conn = face
        .swap(SwapDir::Out, &pieces[0], Box::new(table))
        .await
        .expect("swap");
    r.commit_snap_offload(k, owl_store::SlotTable::reclaim(conn).expect("台"))
        .expect("再沉落账(不得撞不变量)");
    assert_eq!(r.snapshot.state.locate(k), Some(Tier::Host));
}

/// ⑦ **宿主满时的淘汰也必须遵守 SnapRole**（2026-11-13）。
///
/// 宿主梯旧实现直接 `EvictPolicy::order`，绕过了 `Tail/History` 角色：
/// 一条更老的 Tail 尾锚点会比一条更新的 History 先被逐掉。门用
/// “Tail 更老 + History 更新”构造，正确序必须先走 History。
#[tokio::test]
async fn host_eviction_respects_snap_role_before_lru() {
    let mut face = CpuFace::new();
    let ps = snap_pieces(&mut face, 4).await;
    let mut r = core(2 * SNAP_BYTES);
    r.attach_snap_layout(PoolLayout {
        class: BlockClass::GdnRow,
        epoch: 0,
        pieces: ps.clone(),
    })
    .expect("布局");

    let k_tail = key(31);
    let k_history = key(32);
    let k_new = key(33);
    r.register_snap_captured(
        k_tail,
        SNAP_BYTES,
        SnapDurability::Durable,
        7,
        1,
        SnapRole::Tail,
    )
    .expect("登记 Tail");
    r.register_snap_captured(
        k_history,
        SNAP_BYTES,
        SnapDurability::Durable,
        7,
        2,
        SnapRole::History,
    )
    .expect("登记 History");

    for (k, slot) in [(k_tail, 0u32), (k_history, 1u32)] {
        let pieces = r.plan_snap_offload(k, slot).expect("下沉计划");
        let table = r.begin_snap_offload().expect("借宿主槽台");
        let conn = face
            .swap(SwapDir::Out, &pieces[0], Box::new(table))
            .await
            .expect("swap(Out)");
        r.commit_snap_offload(k, owl_store::SlotTable::reclaim(conn).expect("台"))
            .expect("下沉落账");
    }
    assert_eq!(
        r.snapshot.host.free_slots().expect("宿主空闲"),
        0,
        "宿主应已满"
    );

    r.register_snap_captured(
        k_new,
        SNAP_BYTES,
        SnapDurability::Durable,
        7,
        3,
        SnapRole::History,
    )
    .expect("登记新 History");
    let _ = r.plan_snap_offload(k_new, 2).expect("纯计划");
    let relief = r
        .plan_snap_host_reclaim(k_new)
        .expect("store 按角色出让位票");
    r.commit_host_relief(&relief).expect("提交让位");

    assert_eq!(
        r.snapshot.state.locate(k_history),
        None,
        "更新的 History 必须先于更老的 Tail 被逐"
    );
    assert_eq!(
        r.snapshot.state.locate(k_tail),
        Some(Tier::Host),
        "Tail 是最后淘汰角色，不应先走"
    );
}
