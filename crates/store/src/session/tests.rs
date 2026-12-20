use super::*;

#[test]
fn session_delta_guard_and_commit() {
    let mut st = SessionTable::new();
    let (id, s) = st.get_or_create(None).expect("建会话");
    assert_eq!(id, 0);
    assert_eq!(s.tokens.len(), 0);

    // turn1:全量 10 token → 零缓存守卫恒真,全量 prefill;收口账本
    // = prompt(10) + 生成(2)
    let p1: Vec<u32> = (0..10).collect();
    assert!(s.guard(&p1));
    assert_eq!(s.delta_range(10), Some((0, 10)));
    let pos1: Vec<[i32; 3]> = (0..12).map(|i| [i, i, i]).collect();
    s.commit_turn(&p1, &[90, 91], &pos1).expect("收口 turn1");
    assert_eq!(s.tokens.len(), 12);
    assert_eq!(s.tokens, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 90, 91]);

    // turn2:全量 14 token(历史 12 + 新消息 2)→ 前缀命中,只 prefill
    // [12,14);收口后再推进
    let mut p2 = p1.clone();
    p2.extend([90, 91, 7, 7]);
    assert!(s.guard(&p2), "历史逐 id 一致应命中");
    assert_eq!(s.delta_range(14), Some((12, 14)));
    let pos2: Vec<[i32; 3]> = (0..15).map(|i| [i, i, i]).collect();
    s.commit_turn(&p2, &[42], &pos2).expect("收口 turn2");
    assert_eq!(s.tokens.len(), 15);

    // turn3:纯生成续段(无新增 prompt)→ None
    assert_eq!(s.delta_range(15), None);
    assert!(s.fits(15, 8, 32));
    assert!(!s.fits(15, 24, 32));

    // 前缀失配(客户端改写历史/模板漂移)→ 守卫拒 → 回退全量
    let mut bad = p2.clone();
    bad[3] = 999;
    assert!(!s.guard(&bad));
    s.reset();
    assert!(s.tokens.is_empty());
    assert!(s.guard(&bad), "重置后零缓存守卫恒真(全量重算)");

    // 截短的历史(prompt 比账本还短)也拒
    let pos2: Vec<[i32; 3]> = (0..p2.len())
        .map(|i| [i as i32, i as i32, i as i32])
        .collect();
    s.commit_turn(&p2, &[], &pos2).expect("收口 turn3");
    assert!(!s.guard(&p2[..8]));
}

/// **生成段不参与 guard（2026-12-17 长任务 TTFT 修复）**：
/// 客户端按模板回填的 assistant/tool 文本与本进程保存的原始生成 token 不一定
/// 逐 id 相同；只要下一轮 prompt 覆盖上一轮 prompt 边界并保持该前缀不变，
/// 就必须认作同一会话（否则尾快照丢失，长上下文每轮整段重算）。
#[test]
fn guard_ignores_generated_tail_and_checks_prompt_boundary() {
    let mut s = AgentSession::new(1, 0);
    let prompt: Vec<u32> = (0..64).collect();
    let generated = vec![900u32, 901, 902]; // 旧生成段
    let pos: Vec<[i32; 3]> = (0..67).map(|i| [i, i, i]).collect();
    s.commit_turn(&prompt, &generated, &pos).expect("收口");

    // 下一轮客户端重渲染：历史 prompt 段不变，但旧生成尾被模板重写成别的 id
    let mut next = prompt.clone();
    next.extend([77u32, 78, 79]);
    assert!(s.guard(&next), "上一轮 prompt 边界一致就必须认作同一会话");

    // 模板尾部 1~4 token 的差异也允许（与 match_prefix 同口径）
    let mut tail_diff = prompt.clone();
    tail_diff[63] = 777;
    tail_diff.extend([77u32, 78]);
    assert!(s.guard(&tail_diff), "尾部接缝容差内仍认同一会话");

    // prompt 段中段被改写 / 截短仍必须拒绝
    let mut bad = next.clone();
    bad[10] = 999;
    assert!(!s.guard(&bad), "prompt 中段分叉必须拒");
    assert!(!s.guard(&prompt[..32]), "短于上一轮 prompt 边界必须拒");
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
    assert_eq!(s.tokens.len(), 0);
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
