use super::*;

#[test]
fn session_delta_and_commit() {
    let mut st = SessionTable::new();
    let (id, s) = st.get_or_create(None).expect("建会话");
    assert_eq!(id, 0);
    assert_eq!(s.history_len, 0);

    // turn1: prompt 10 + 生成 2
    assert_eq!(s.delta_range(10), Some((0, 10)));
    let pos1: Vec<[i32; 3]> = (0..12).map(|i| [i, i, i]).collect();
    s.commit_turn(12, pos1.len()).expect("收口 turn1");
    assert_eq!(s.history_len, 12);

    // turn2: 全量 14 token（历史 12 + 新消息 2）
    assert_eq!(s.delta_range(14), Some((12, 14)));
    let pos2: Vec<[i32; 3]> = (0..15).map(|i| [i, i, i]).collect();
    s.commit_turn(15, pos2.len()).expect("收口 turn2");
    assert_eq!(s.history_len, 15);

    // turn3: 纯生成续段(无新增 prompt) → None
    assert_eq!(s.delta_range(15), None);
    assert!(s.fits(15, 8, 32));
    assert!(!s.fits(15, 24, 32));

    s.reset();
    assert_eq!(s.history_len, 0);
    assert_eq!(s.delta_range(14), Some((0, 14)));
}

#[test]
fn session_table_lifecycle() {
    let mut st = SessionTable::new();
    let (a, _sa) = st.get_or_create(Some(7)).expect("显式 id");
    assert_eq!(a, 7, "显式 id 直取");
    let (b, _sb) = st.get_or_create(None).expect("自动分配");
    assert_eq!(b, 8, "自动分配递增");
    // **S2b**:建会话不再受"行上限"约束(行是 turn 的资源)——
    // 会话只受缓存面/宿主预算约束(§2.3 目标形态)
    assert!(st.get_or_create(None).is_ok(), "会话数不再有硬上限");
    assert!(st.get(7).is_some());
    st.close(7).expect("close");
    assert!(st.get(7).is_none());
    assert!(st.close(7).is_err(), "重复 close 报错");
    // 复活:close 后同 id 重建 = 零缓存新会话(重新绑格)
    let (_, s) = st.get_or_create(Some(7)).expect("复活");
    assert_eq!(s.history_len, 0);
}
/// E5:LRU 逐出候选 + 已存在会话复用不占格(2026-10-10 实录修复)
#[test]
fn session_lru_victim_and_reuse() {
    let mut st = SessionTable::new();
    for i in 0..4u64 {
        st.get_or_create(Some(100 + i)).expect("建");
    }
    // 触达 100 与 102(变新鲜);101 是最老 → 候选(会话级 LRU 仍可用于
    // 将来的"显式上限"策略;S2b 后它不再是行耗尽的重试路径)
    st.get_or_create(Some(100)).expect("复用");
    st.get_or_create(Some(102)).expect("复用");
    assert_eq!(st.lru_victim(), Some(101), "101 未再触达 = 最老");
    st.get_or_create(Some(999)).expect("S2b:新会话不再受行上限");
    // 会话级 LRU 仍可作为**将来显式上限**的候选源(现在没人调 —— 见 §28)
    st.get_or_create(Some(102)).expect("复用既有会话 = 成功");
    // 逐出后新会话可入
    let v = st.lru_victim().expect("有候选");
    st.close(v).expect("close");
    st.get_or_create(Some(999)).expect("逐出后可建");
}

/// **整链身份→载体槽表**：缺块 = cache miss（`None`），不能升级成错误。
#[test]
fn full_chain_slots_missing_block_is_cache_miss() {
    let missing = crate::ChainHash::new(0xDEAD_BEEF_DEAD_BEEF);
    let got = full_chain_slots(0, &[missing], |_| {
        Err(crate::StoreError::Unknown("missing".into()))
    })
    .expect("缺块不是存储错误");
    assert!(got.is_none(), "缺块时整链 hit 必须不可用");
}

/// Host/Disk 是可回灌载体，必须映射成占位槽而不是“不可用”。
#[test]
fn full_chain_slots_host_and_disk_are_pending() {
    let h = crate::ChainHash::new(7);
    for carrier in [crate::Carrier::Host, crate::Carrier::Disk] {
        let got = full_chain_slots(0, &[h], |_| Ok(carrier)).expect("载体查询");
        assert_eq!(got, Some(vec![None]), "carrier={carrier:?}");
    }
}
