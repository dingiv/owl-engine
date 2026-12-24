use super::*;

/// T4 结案门(2026-10-15):显式 close 必须双链同还 —— MTP 链曾漏还
/// (与 evict/burn 不对称,mtp 模式下显式关会话 = 页池泄漏)。
fn plan(nb: usize, page: usize, mtp: bool, prefix_cache: bool) -> BankPlan {
    let reuse = true;
    BankPlan {
        nb,
        page,
        block_bytes: 1 << 20,
        mtp_block_bytes: 1 << 20,
        paged: true,
        mtp,
        mtp_ring: false,
        mtp_reuse: reuse,
        prefix_cache,
        host_bytes: 0,
        world: 1, // 测试：单卡平面（TP 宿主账域的 world 语义由 store 门覆盖）
        stages: 1,
        stage_block_bytes: Vec::new(),
    }
}

/// **双段（layer split）账本门**（2026-12-13 B1）：store 必须对“两段但单本账”
/// 的三类非法组合响亮拒，而不是拿单本字节去算两段预算。
#[test]
fn bank_rejects_unaccounted_layer_split() {
    let mut p = plan(8, 32, false, false);
    p.stages = 2;
    p.stage_block_bytes = vec![1 << 20, 1 << 20];
    // 合法：两段同页字节、world=1、无宿主层
    check_stage_accounting(&p).expect("两段同字节 + world=1 + 无宿主层 = 合法");

    // ① 宿主层未接线
    let mut host = plan(8, 32, false, false);
    host.stages = 2;
    host.stage_block_bytes = vec![1 << 20, 1 << 20];
    host.host_bytes = 1 << 20;
    assert!(
        check_stage_accounting(&host).is_err(),
        "stages>1 + host_bytes>0 必须拒"
    );

    // ② TP×PP
    let mut tp = plan(8, 32, false, false);
    tp.stages = 2;
    tp.stage_block_bytes = vec![1 << 20, 1 << 20];
    tp.world = 2;
    assert!(
        check_stage_accounting(&tp).is_err(),
        "stages>1 × world>1 必须拒"
    );

    // ③ 少报一段字节 / 保守口径不是 max
    let mut short = plan(8, 32, false, false);
    short.stages = 2;
    short.stage_block_bytes = vec![1 << 20];
    assert!(
        check_stage_accounting(&short).is_err(),
        "两段只报一段字节必须拒"
    );

    // ④ 口径 = **主位（首段）**，不是 max：其余段只作诊断（拿它当保守上限会与
    //    per-token 预算矛盾）。所以 block_bytes == stage[0] 且 stage[1] 更大 = 合法。
    let mut diag = plan(8, 32, false, false);
    diag.stages = 2;
    diag.stage_block_bytes = vec![1 << 20, 2 << 20];
    check_stage_accounting(&diag).expect("block_bytes == 主位 ⇒ 合法（其余段只作诊断）");

    // ⑤ 真正该拒的是**块账与主位不一致**（预算会按错误的一本账域算）。
    let mut mismatched = plan(8, 32, false, false);
    mismatched.stages = 2;
    mismatched.stage_block_bytes = vec![2 << 20, 1 << 20];
    assert!(
        check_stage_accounting(&mismatched).is_err(),
        "block_bytes ≠ stage_block_bytes[0] 必须拒"
    );
}

/// 测试用装配:布局 = 单片段(只跑账,不跑搬运)
fn bank_of(p: BankPlan) -> Store {
    let target = PoolLayout {
        class: BlockClass::KvPage,
        epoch: 0,
        pieces: vec![crate::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: p.block_bytes,
        }],
    };
    let mtp = p.mtp.then(|| PoolLayout {
        class: BlockClass::KvPage,
        epoch: 0,
        pieces: vec![crate::PieceSpec {
            buf: owl_iface::contract::Bytes::new(0, 1, owl_iface::contract::Dtype::F32, 1),
            stride_bytes: p.mtp_block_bytes,
        }],
    });
    // 测试用预算:固定池档(池面 = 块字节 × 槽;准入按池墙判)
    let inputs = crate::BudgetInputs {
        v_card_bytes: 8 << 30,
        weights_bytes: 1 << 30,
        runtime_floor_bytes: 64 << 20,
        draft_pool_bytes: 0,
        gdn_row_bytes: 1 << 20,
        kv_bytes_per_token: (p.block_bytes / p.page.max(1)).max(1),
        page_tokens: p.page.max(1),
        host_bytes: p.host_bytes,
        disk_bytes: 0,
        kv_face_bytes: p.nb * p.block_bytes,
    };
    let cell = (crate::TierBudget {
        host_bytes: inputs.host_bytes,
        disk_bytes: inputs.disk_bytes,
    })
    .into_shared_ledger();
    Store::new(
        p,
        inputs,
        4,
        owl_shared::config::AdmissionOnFullCfg::Reject,
        target,
        mtp,
        cell,
    ).expect("装配KV 块账房")
}

/// **release_turn_table 不得清历史**：turn 末释放设备表后，guard 仍能
/// 用 tokens 判断客户端重发的历史是否连续（实际复用面另由内容树决定）。
#[test]
fn release_turn_table_keeps_history_guard() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let (id, s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    // prompt 必须长于 `MATCH_TAIL_TOLERANCE`：guard 允许尾部 4 token 的模板
    // / BPE 接缝容差，4-token 短串整段都落在容差窗里，分叉不会被拒。
    let toks = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let pos: Vec<[i32; 3]> = toks.iter().map(|t| [*t as i32; 3]).collect();
    s.commit_turn(&toks, &[], &pos).expect("收口历史");
    bank.release_turn_table(id).expect("释放设备表");
    let s = bank.sessions.session(id).expect("会话仍在");
    assert!(s.guard(&toks), "历史连续 ⇒ guard 真");
    assert!(
        !s.guard(&[1, 9, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        "历史中段分叉（容差窗外）⇒ guard 假"
    );
    assert_eq!(s.tokens.len(), 12, "tokens 历史不得被 release 清掉");
}

/// **段边界同步缺会话必须响亮拒**：不能把空槽集当成“该 turn 没有块”。
#[test]
fn sync_pool_account_missing_session_is_loud() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let err = bank
        .sync_pool_account(&[(1, 0xDEAD)])
        .expect_err("缺失会话必须拒");
    assert!(
        matches!(err, ModelError::EngineInvariant { .. }),
        "得 {err:?}"
    );
}

/// **close 必须释放快照归属**（会话 id 可复用，旧归属不能串台）。
#[test]
fn close_detaches_snapshots() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let (id, _) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let key = crate::SnapKey::at_boundary(crate::ChainHash::new(0x51));
    bank.core.snapshot.state.register_snap_owned(
        key,
        4096,
        crate::Tier::Gpu,
        crate::SnapDurability::Durable,
        id,
        1,
    );
    assert_eq!(bank.core.snapshot.state.snap_session(key), Some((id, 1)));
    bank.close(id).expect("close");
    assert_eq!(
        bank.core.snapshot.state.snap_session(key),
        Some((crate::policy::NO_SESSION, 1)),
        "关闭后快照归属必须转无主"
    );
}

/// **重建复合口**：双链归还 + 账本换新；旧 tokens/L1 不得残留，id 保留。
#[test]
fn reset_session_for_rebuild_replaces_account() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let mtp_before = bank.sessions.mtp_free_slots();
    let tgt_before = bank.core.kv_blocks.slots_free();
    let (id, s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let toks = [1u32, 2, 3, 4];
    let pos: Vec<[i32; 3]> = toks.iter().map(|t| [*t as i32; 3]).collect();
    s.commit_turn(&toks, &[], &pos).expect("收口历史");
    s.tail_snap = Some(crate::SnapKey::at_boundary(crate::ChainHash::new(0x77)));
    s.position_epoch = 3;
    bank.core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 24)
        .expect("target 块");
    bank.sessions.ensure_mtp_for_len(id, 9).expect("mtp 块");

    bank.reset_session_for_rebuild(id).expect("重建");

    let s = bank.sessions.session(id).expect("会话 id 保留");
    assert_eq!(s.id, id);
    assert!(s.tokens.is_empty(), "旧历史必须销毁");
    assert!(s.positions.is_empty(), "旧位置账必须销毁");
    assert!(s.tail_snap.is_none(), "旧 L1 资产必须销毁");
    assert!(s.block_table.is_empty(), "新账从空设备表起步");
    assert!(s.mtp_block_table.is_empty(), "MTP 表同清");
    assert_eq!(s.position_epoch, 4, "重建代数递增");
    assert_eq!(
        bank.core.kv_blocks.slots_free(),
        tgt_before,
        "target 链归还"
    );
    assert_eq!(bank.sessions.mtp_free_slots(), mtp_before, "MTP 链归还");
}

/// **临时会话 turn 末连草稿链一起还**（2026-12-13 §41.7）：`get_or_create(None)`
/// 的会话不会有下一轮 ⇒ 草稿链（单链容量的独立页池，且不可按内容复用）必须
/// 在本 turn 收尾归还；显式 id 的会话（真对话）照旧跨 turn 保留。
#[test]
fn release_turn_table_drops_ephemeral_mtp_chain_only() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let mtp_before = bank.sessions.mtp_free_slots();

    // ① 临时会话（客户端没给会话 id）
    let (eid, s) = bank.sessions.get_or_create(None).expect("建临时会话");
    assert!(s.ephemeral, "None ⇒ 临时会话");
    bank.core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 24)
        .expect("target 块");
    bank.sessions.ensure_mtp_for_len(eid, 9).expect("mtp 块");
    assert!(bank.sessions.mtp_free_slots() < mtp_before, "mtp 已占用");
    bank.release_turn_table(eid).expect("turn 末归还");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        mtp_before,
        "临时会话的草稿链必须在 turn 末归还（否则单链池会被死链吃干）"
    );
    assert!(
        bank.sessions
            .session(eid)
            .expect("临时会话仍在账")
            .mtp_block_table
            .is_empty(),
        "草稿链表清空"
    );

    // ② 显式会话（真对话）：草稿链跨 turn 保留（下一轮续写要用）
    let (sid, s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    assert!(!s.ephemeral, "Some(id) ⇒ 非临时");
    bank.core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 24)
        .expect("target 块");
    bank.sessions.ensure_mtp_for_len(sid, 9).expect("mtp 块");
    let used = bank.sessions.mtp_free_slots();
    assert!(used < mtp_before, "mtp 已占用");
    bank.release_turn_table(sid).expect("turn 末归还");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        used,
        "显式会话的草稿链不许在 turn 末归还（续写质量靠它）"
    );
    assert!(
        !bank
            .sessions
            .session(sid)
            .expect("显式会话在账")
            .mtp_block_table
            .is_empty(),
        "显式会话草稿链表保留"
    );

    // ③ 开着内容身份复用（prefix_cache）时：临时会话也可能被
    //    `match_idle_session` 按内容重新捡起 ⇒ 草稿链**必须保留**。
    let mut reuse = bank_of(plan(64, 8, true, true));
    let before = reuse.sessions.mtp_free_slots();
    let (rid, s) = reuse.sessions.get_or_create(None).expect("建临时会话");
    assert!(s.ephemeral);
    reuse
        .core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 24)
        .expect("target 块");
    reuse.sessions.ensure_mtp_for_len(rid, 9).expect("mtp 块");
    let used = reuse.sessions.mtp_free_slots();
    assert!(used < before);
    reuse.release_turn_table(rid).expect("turn 末归还");
    assert_eq!(
        reuse.sessions.mtp_free_slots(),
        used,
        "prefix_cache 开着时草稿链不许在 turn 末归还（空闲会话可能被内容身份重新捡起）"
    );
}

#[test]
fn close_releases_both_chains() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let mtp_before = bank.sessions.mtp_free_slots();
    let tgt_before = bank.core.kv_blocks.slots_free();

    let (id, s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    assert_eq!(id, 7);
    // target 链 2 块(24 tok / 块 8)+ MTP 链 1 块(9 tok)
    bank.core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 24)
        .expect("target 块");
    bank.sessions.ensure_mtp_for_len(id, 9).expect("mtp 块");
    assert!(bank.sessions.mtp_free_slots() < mtp_before, "mtp 已占用");

    bank.close(id).expect("close");
    assert_eq!(bank.sessions.mtp_free_slots(), mtp_before, "MTP 链必须归还");
    assert_eq!(
        bank.core.kv_blocks.slots_free(),
        tgt_before,
        "target 链归还"
    );
    assert!(bank.sessions.get(id).is_none(), "账本移除");
}

/// 无 mtp 模式回归:0 块页池,release 空表 = no-op,close 正常。
#[test]
fn close_without_mtp_is_noop_on_empty_chain() {
    let mut bank = bank_of(plan(32, 8, false, true));
    let (id, s) = bank.sessions.get_or_create(Some(1)).expect("建会话");
    bank.core
        .kv_blocks
        .ensure_for_len(&mut s.block_table, 8)
        .expect("target 块");
    bank.close(id).expect("close");
    assert!(bank.sessions.get(id).is_none());
}

/// L1 键沿用:append 位置对齐;截短/回撤丢弃;缺键 = None。
#[test]
fn carry_msg_snap_keys_aligns_by_offset() {
    let a = crate::SnapKey::at_boundary(crate::ChainHash::new(1));
    let b = crate::SnapKey::at_boundary(crate::ChainHash::new(2));
    let old_points = vec![32usize, 64, 96];
    let old_keys = vec![Some(a), None, Some(b)];
    assert_eq!(
        carry_msg_snap_keys(&old_points, &old_keys, &[32, 64, 96, 128]),
        vec![Some(a), None, Some(b), None],
        "append:旧边界沿用,新边界等本 turn 拍"
    );
    assert_eq!(
        carry_msg_snap_keys(&old_points, &old_keys, &[32, 64]),
        vec![Some(a), None],
        "截短:只保留仍在 new 里的位置"
    );
    assert_eq!(
        carry_msg_snap_keys(&old_points, &old_keys, &[32, 80]),
        vec![Some(a), None],
        "回撤后位置变了:旧 96 不沿用"
    );
    assert_eq!(
        carry_msg_snap_keys(&old_points, &[Some(a)], &[32, 64]),
        vec![Some(a), None],
        "old_keys 短于 old_points 时按缺键处理(不 panic)"
    );
}

/// **内容身份三态**（`match_prefix`；2026-11-16）。
///
/// 判据 = **短的一方被完整覆盖**：同一条对话的续写（会话账 ⊑ prompt）
/// 命中；只在模板前缀上相同的无关对话不命中（真机定谳：只按"≥ 一页"判
/// 会让所有请求串到 MRU 会话）。
#[test]
fn match_prefix_requires_full_coverage_of_the_shorter_side() {
    let mut st = SessionTable::new();
    let a_toks: Vec<u32> = (0..40).collect();
    let b_toks: Vec<u32> = (0..40).chain(100..140).collect();
    {
        let (_, a) = st.get_or_create(Some(1)).expect("A");
        a.tokens = a_toks.clone();
        a.prompt_boundary = a_toks.len();
        let (_, b) = st.get_or_create(Some(2)).expect("B");
        b.tokens = b_toks.clone();
        b.prompt_boundary = b_toks.len();
    }
    let busy = std::collections::HashSet::new();

    // A 的续写（prompt = A 账 + 新 12 token）：A 被完整覆盖 ⇒ 命中 A；
    // B 只覆盖到第 40 个（prompt 52 > 40 + 容差）⇒ 不构成完整覆盖 ⇒ 不参与。
    let mut p = a_toks.clone();
    p.extend(7..19);
    assert_eq!(st.match_prefix(&p, 32, &busy), Some((1, 40)));

    // **接缝容差**：BPE 会在"会话账末尾 + 新消息"的接缝处重合并（末尾
    // 几个 token 变号）⇒ 允许末尾 `MATCH_TAIL_TOLERANCE` 个对不上。
    let mut seam = a_toks.clone();
    let n = seam.len();
    seam[n - 2] = 999;
    seam[n - 1] = 998;
    let (seam_id, seam_n) = st
        .match_prefix(&seam, 32, &busy)
        .expect("接缝容差：2 个 token 变号仍应认到会话");
    assert_eq!(seam_n, 38, "命中长度 = 分歧点（38）");
    assert!(
        seam_id == 1 || seam_id == 2,
        "A/B 都被覆盖 ⇒ 按 MRU 取（实际 {seam_id}）"
    );

    // B 的续写：B（80）完整覆盖，A（40）也覆盖但短 ⇒ 取更长 / 更具体。
    let mut pb = b_toks.clone();
    pb.extend([9]);
    assert_eq!(st.match_prefix(&pb, 32, &busy), Some((2, 80)));

    // 全新对话（只有 4 token 公共前缀）⇒ 不完整覆盖 ⇒ None。
    assert_eq!(st.match_prefix(&[0, 1, 2, 3, 99], 32, &busy), None);
    // 空 prompt ⇒ None（没有身份证据）。
    assert_eq!(st.match_prefix(&[], 32, &busy), None);
    // **模板前缀撞车**：C 与 prompt 只共享 A 那 40 个 token（= 系统提示），
    // 之后各自展开 40 个不同 token ⇒ 不算同一条对话（C 出局），
    // 而 A 账（40）被 prompt 完整覆盖 ⇒ 命中 A（截短续写）。
    let mut p2: Vec<u32> = a_toks.clone();
    p2.extend(700..740);
    let (_, c) = st.get_or_create(Some(3)).expect("C");
    c.tokens = a_toks.iter().copied().chain(500..540).collect();
    c.prompt_boundary = c.tokens.len();
    assert_eq!(st.match_prefix(&p2, 32, &busy), Some((1, 40)));
}

/// 忙会话不参与匹配（尾账正在写，是未来态）。
#[test]
fn match_prefix_accepts_divergence_at_image_span() {
    let mut st = SessionTable::new();
    // 旧账：40 个文本 token + 10 个图像 token + 10 个尾巴。
    let mut old: Vec<u32> = (0..40).collect();
    old.extend(500..510);
    old.extend(40..50);
    {
        let (_, s) = st.get_or_create(Some(11)).expect("建会话");
        s.tokens = old.clone();
        s.prompt_boundary = old.len();
        s.img_spans = vec![ImgSpan {
            start: 40,
            end: 50,
            text_start: 40,
            text_end: 50,
            pad_before: 0,
            pad_after: 0,
            grid: (1, 1, 1),
            evict: true,
            img_tag: 0x1234,
        }];
    }
    let busy = std::collections::HashSet::new();

    // 图像内容变化：公共前缀 = 40，正好落在图像段内 ⇒ 仍认作同一会话。
    let mut changed_image: Vec<u32> = (0..40).collect();
    changed_image.extend(600..610);
    changed_image.extend(40..50);
    assert_eq!(
        st.match_prefix(&changed_image, 32, &busy),
        Some((11, 40)),
        "图像段内分叉应保留会话身份"
    );

    // 文本内容在图像前变化：公共前缀 = 20，不在任何图像段内 ⇒ 不认。
    let mut changed_text: Vec<u32> = (0..20).collect();
    changed_text.extend(700..720);
    changed_text.extend(600..610);
    changed_text.extend(40..50);
    assert_eq!(st.match_prefix(&changed_text, 32, &busy), None);
}

#[test]
fn match_prefix_accepts_long_prefix_with_evictable_image() {
    let mut st = SessionTable::new();
    // 3.2 万 token 公共前缀 + 图像后的尾巴变化：分叉点不在图像段内，
    // 但 ≥85% 覆盖且旧账有可删图 ⇒ 保留会话身份。
    const N: usize = 32 * 1024 + 100;
    let mut old: Vec<u32> = (0..N as u32).collect();
    old.extend(900..1000);
    {
        let (_, s) = st.get_or_create(Some(12)).expect("建会话");
        s.tokens = old.clone();
        s.prompt_boundary = old.len();
        s.img_spans = vec![ImgSpan {
            start: 10,
            end: 20,
            text_start: 10,
            text_end: 20,
            pad_before: 0,
            pad_after: 0,
            grid: (1, 1, 1),
            evict: true,
            img_tag: 0x5678,
        }];
    }
    let busy = std::collections::HashSet::new();
    let mut prompt: Vec<u32> = (0..N as u32).collect();
    prompt.extend(800..1000);
    assert_eq!(st.match_prefix(&prompt, 32, &busy), Some((12, N)));
}

#[test]
fn match_prefix_skips_busy_sessions() {
    let mut st = SessionTable::new();
    let toks: Vec<u32> = (0..64).collect();
    {
        let (_, s) = st.get_or_create(Some(5)).expect("建会话");
        s.tokens = toks.clone();
        s.prompt_boundary = toks.len();
    }
    let mut busy = std::collections::HashSet::new();
    busy.insert(5u64);
    assert_eq!(st.match_prefix(&toks, 32, &busy), None, "忙会话不得被匹配");
    busy.clear();
    assert_eq!(st.match_prefix(&toks, 32, &busy), Some((5, 64)));
}

/// 图像 pad 不算身份：会话账是 padded 序列，客户端 prompt 是原文。
#[test]
fn match_prefix_compares_visible_tokens_only() {
    let mut st = SessionTable::new();
    {
        let (_, s) = st.get_or_create(Some(1)).expect("建会话");
        // 可见 = [1,2,3,4,5]；[900,901] 是图像 pad 块。
        s.tokens = vec![1, 2, 3, 900, 901, 4, 5];
        s.pads = vec![(3, 5)];
        s.prompt_boundary = s.tokens.len();
    }
    let busy = std::collections::HashSet::new();
    // 可见账 = [1..5]（5 tok）被 prompt 完整覆盖 ⇒ 命中。
    assert_eq!(st.match_prefix(&[1, 2, 3, 4, 5, 6], 3, &busy), Some((1, 5)));
    // 坏 pad 账（越界）不得拼接出假命中：公共前缀止于 pad 之前（3 tok）
    // ⇒ 盖不住"短的一方"（5）⇒ None（宁可不认，也不认错）。
    st.session_mut(1).expect("会话").pads = vec![(3, 99)];
    assert_eq!(st.match_prefix(&[1, 2, 3, 4, 5, 6], 3, &busy), None);
}

/// **生成段不参与身份**（真机定谳 2026-11-16）：会话账 = 上一轮 prompt +
/// 模型生成的尾部；客户端回填的是按文本重渲染的 prompt ⇒ 尾部对不上是
/// **常态**。身份判据只要求覆盖到上一轮的 **prompt 边界**。
#[test]
fn match_prefix_ignores_generated_tail() {
    let mut st = SessionTable::new();
    let prompt: Vec<u32> = (0..64).collect();
    let generated: Vec<u32> = (900..924).collect(); // 模型产物（客户端回填后不同）
    {
        let (_, s) = st.get_or_create(Some(1)).expect("建会话");
        s.tokens = prompt.iter().copied().chain(generated).collect();
        s.prompt_boundary = prompt.len();
    }
    let busy = std::collections::HashSet::new();
    // 续写：上一轮 prompt + 新的用户消息（客户端重渲染 ⇒ 生成段不出现）
    let mut next = prompt.clone();
    next.extend([700, 701, 702]);
    assert_eq!(
        st.match_prefix(&next, 32, &busy),
        Some((1, 64)),
        "覆盖到 prompt 边界即算同一条会话"
    );
    // 未收口的会话（prompt_boundary = 0）不得参与匹配
    {
        let (_, s) = st.get_or_create(Some(2)).expect("建会话");
        s.tokens = (0..64).collect();
        s.prompt_boundary = 0;
    }
    assert_eq!(
        st.match_prefix(&next, 32, &busy),
        Some((1, 64)),
        "未收口会话出局，仍命中已收口的那条"
    );
}

/// **前缀命中路径的 reset 必须保留 L1 资产**；只有 `rebase`（真换链）
/// 才清 tail/msg keys。否则旧 tail 永远等不到降级，Tail 角色会积累。
#[test]
fn reset_preserves_l1_assets_but_rebase_clears_them() {
    let mut st = SessionTable::new();
    let (_, s) = st.get_or_create(Some(7)).expect("建会话");
    let k = crate::SnapKey::at_boundary(crate::ChainHash::new(9));
    s.tail_snap = Some(k);
    s.tail_at = Some(64);
    s.msg_snaps = vec![32, 64];
    s.msg_snap_roles = vec![crate::SnapRole::History, crate::SnapRole::Tail];
    s.msg_snap_keys = vec![Some(k), None];
    s.local_chain = true;

    s.reset();
    assert_eq!(s.tail_snap, Some(k), "命中续写不得丢 tail 归属");
    assert_eq!(s.tail_at, Some(64), "命中续写不得丢 tail offset");
    assert_eq!(s.msg_snaps, vec![32, 64], "命中续写不得丢布局点");
    assert_eq!(s.msg_snap_keys, vec![Some(k), None], "键沿用不得断");
    assert!(s.local_chain, "命中续写仍持 gapped 链");

    let s = s.clone().rebase();
    assert!(!s.local_chain, "真换链必须解除 gapped 表保留");
    assert!(s.tail_snap.is_none(), "真换链清 tail");
    assert!(s.tail_at.is_none(), "真换链清 tail offset");
    assert!(s.msg_snaps.is_empty(), "真换链清布局点");
    assert!(s.msg_snap_roles.is_empty(), "真换链清角色");
    assert!(s.msg_snap_keys.is_empty(), "真换链清键");
}

/// **过期锚点取最新可复用边界**（2026-12-01）：旧 msg_snap 在 64，Tail 在
/// 128 时必须返回 128；否则 128 以上 KV 会被误裁成 64。
#[test]
fn latest_reusable_snap_prefers_newer_tail_over_old_msg_snap() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let (_id, s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let old = crate::SnapKey::at_boundary(crate::ChainHash::new(0x11));
    let tail = crate::SnapKey::at_boundary(crate::ChainHash::new(0x22));
    s.msg_snaps = vec![64];
    s.msg_snap_roles = vec![crate::SnapRole::History];
    s.msg_snap_keys = vec![Some(old)];
    s.tail_at = Some(128);
    s.tail_snap = Some(tail);
    assert_eq!(
        s.persistent_snap_at(),
        Some((64, old)),
        "持久口径仍取 msg_snap"
    );
    assert_eq!(
        s.latest_reusable_snap_at(),
        Some((128, tail)),
        "过期口径必须取更新的 Tail"
    );
}

fn img_span(text_start: usize, text_end: usize) -> ImgSpan {
    ImgSpan {
        start: text_start,
        end: text_end,
        text_start,
        text_end,
        pad_before: 0,
        pad_after: 0,
        grid: (1, 1, 1),
        evict: true,
        img_tag: 0,
    }
}

/// **图像内容变化不得让会话身份断掉**（2026-12-01）。
///
/// 两轮文本骨架相同、只换截图：严格 token 前缀只到第一张图，必须由
/// 文本投影匹配接住；否则每轮新建会话，图片无感删除永远拿不到旧 spans。
#[test]
fn match_prefix_text_only_accepts_image_content_change() {
    let mut st = SessionTable::new();
    let mut old: Vec<u32> = (0..40).collect();
    old.extend(900..910);
    old.extend(40..60);
    old.extend(910..920);
    old.extend(60..80);
    {
        let (_, s) = st.get_or_create(Some(1)).expect("建会话");
        s.tokens = old;
        s.prompt_boundary = s.tokens.len();
        s.img_spans = vec![img_span(40, 50), img_span(70, 80)];
    }
    let busy = std::collections::HashSet::new();

    let mut next: Vec<u32> = (0..40).collect();
    next.extend(800..810);
    next.extend(40..60);
    next.extend(810..820);
    next.extend(60..80);
    // 现有 `at_image` 快路只认到图像起点（40 tok）；投影必须能给出完整文本骨架。
    assert_eq!(st.match_prefix(&next, 32, &busy), Some((1, 40)));
    let projected: Vec<u32> = (0..80).collect();
    assert_eq!(
        st.match_prefix_text_only(&projected, 32, &busy),
        Some((1, 80)),
        "文本投影完整覆盖 ⇒ 同一会话"
    );
}

/// 文本骨架在图像后分叉 ⇒ 投影覆盖不住旧账，不得认错。
#[test]
fn match_prefix_text_only_rejects_diverged_text_after_image() {
    let mut st = SessionTable::new();
    let mut old: Vec<u32> = (0..40).collect();
    old.extend(900..910);
    old.extend(40..60);
    {
        let (_, s) = st.get_or_create(Some(2)).expect("建会话");
        s.tokens = old;
        s.prompt_boundary = s.tokens.len();
        s.img_spans = vec![img_span(40, 50)];
    }
    let busy = std::collections::HashSet::new();
    let mut projected: Vec<u32> = (0..40).collect();
    projected.extend(700..720);
    assert_eq!(st.match_prefix_text_only(&projected, 32, &busy), None);
}

/// D1 回归：生产 capture 落账必须登记**会话级** holder（分支账已删除）。
#[test]
fn capture_registers_session_holder() {
    let mut bank = bank_of(plan(64, 8, true, true));
    let (id, _s) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let key = crate::SnapKey::at_boundary(crate::ChainHash::new(0xB9));
    bank.register_snap_captured(
        key,
        4096,
        crate::SnapDurability::Durable,
        id,
        2,
        crate::SnapRole::Tail,
    )
    .expect("capture 入账");

    let holders = bank.core.snapshot.state.snap_holders(key).expect("在账");
    assert!(
        holders.contains(&crate::SnapHolder::Session(id)),
        "capture 必须挂 Session holder: {holders:?}"
    );
    assert!(
        bank.core
            .snapshot
            .state
            .session_snap_keys(id)
            .contains(&key),
        "会话并集可见"
    );

    let core = bank
        .core
        .release_snap_for_session(id, key)
        .expect("释放会话 holder");
    assert!(core.dropped.is_some(), "最后一个 holder 释放必须出账");
    assert_eq!(bank.core.snapshot.state.locate(key), None);
}

/// 滑窗删最老图：删除后的文本投影与旧账完全一致，仍应认作同一会话。
#[test]
fn match_prefix_text_only_accepts_oldest_image_deletion() {
    let mut st = SessionTable::new();
    let mut old: Vec<u32> = (0..20).collect();
    old.extend(900..910);
    old.extend(20..40);
    old.extend(910..920);
    old.extend(40..60);
    {
        let (_, s) = st.get_or_create(Some(3)).expect("建会话");
        s.tokens = old;
        s.prompt_boundary = s.tokens.len();
        s.img_spans = vec![img_span(20, 30), img_span(50, 60)];
    }
    let busy = std::collections::HashSet::new();
    let projected: Vec<u32> = (0..60).collect();
    assert_eq!(
        st.match_prefix_text_only(&projected, 32, &busy),
        Some((3, 60))
    );
}

/// **草稿链的内容寻址复用**（2026-12-11）。
///
/// 背景：草稿链页池只有一份满 ctx 的量（`mtp_pages = nb`），而"每个新会话都
/// 重建整条链"会让 235k 追问需要 2×7360 页（池 8192）⇒ 首请求即拒。草稿链的
/// 前缀内容与 target 一样是纯函数（同 token 前缀 ⇒ 同 hidden ⇒ 同链行），
/// 所以按"页尾 ChainHash"借页即可。
///
/// 这条测试钉三件事：
/// 1. 链长到页边界即**登记**（键 = 该边界页的 hash）；
/// 2. 同 key 领走 ⇒ **同一批物理页**（所有权转移，页数不翻倍）；
/// 3. 别的 key 进来 ⇒ 丢弃条目并**归还它持有的引用**（不然池被永远占着）。
#[test]
fn mtp_chain_prefix_reuse_by_content() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let free0 = bank.sessions.mtp_free_slots();
    let (a, _) = bank.sessions.get_or_create(Some(11)).expect("会话 A");
    // 4 个满页（page = 8）+ 对应内容身份
    let hashes: Vec<crate::ChainHash> = (0..4).map(|i| crate::ChainHash::new(0x500 + i)).collect();
    {
        let s = bank.sessions.session_mut(a).expect("A");
        s.block_hashes = hashes.clone();
    }
    let table = bank.sessions.ensure_mtp_for_len(a, 32).expect("链增长");
    assert_eq!(table.len(), 4, "32 tok / page 8 = 4 页");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        free0 - 4,
        "登记只加引用，不多领页"
    );

    // 同 key：领走同一批物理页（所有权转移 ⇒ 页数不变、引用计数不变）
    let taken = bank
        .sessions
        .mtp_chain_take(hashes[3], 4)
        .expect("take")
        .expect("同 key 必须命中");
    assert_eq!(taken, table, "必须是同一批物理页（不是重建）");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        free0 - 4,
        "转移所有权不改变占用"
    );
    // A 放手后页仍被领走方持有（姿势 = 把表 take 出来再还，不是还克隆体）
    let mut a_table = {
        let s = bank.sessions.session_mut(a).expect("A");
        std::mem::take(&mut s.mtp_block_table)
    };
    bank.sessions.mtp_release_table(&mut a_table).expect("还 A");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        free0 - 4,
        "领走方还持有 ⇒ 页不许回池"
    );
    let mut taken2 = taken.clone();
    bank.sessions.mtp_release_table(&mut taken2).expect("还 B");
    assert_eq!(bank.sessions.mtp_free_slots(), free0, "两方都放手才回池");

    // **m < 条目长度**（真实形态：条目随生成长过命中边界）⇒ 按第 m 页身份对齐
    let table = bank.sessions.ensure_mtp_for_len(a, 32).expect("链再增长");
    let part = bank
        .sessions
        .mtp_chain_take(hashes[2], 3)
        .expect("take")
        .expect("m=3 必须按第 3 页身份命中");
    assert_eq!(part, table[..3].to_vec(), "只借前 3 页");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        free0 - 4,
        "第 4 页的引用随条目一起归还，页仍由 A 持有"
    );
    let mut part2 = part.clone();
    bank.sessions.mtp_release_table(&mut part2).expect("还 B");
    let mut a_table = {
        let s = bank.sessions.session_mut(a).expect("A");
        std::mem::take(&mut s.mtp_block_table)
    };
    bank.sessions.mtp_release_table(&mut a_table).expect("还 A");
    assert_eq!(bank.sessions.mtp_free_slots(), free0, "全部回池");

    // 别的 key：条目必须被丢弃并归还它自己的那份引用
    let table = bank.sessions.ensure_mtp_for_len(a, 32).expect("链再增长");
    assert_eq!(bank.sessions.mtp_free_slots(), free0 - 4);
    let miss = bank
        .sessions
        .mtp_chain_take(crate::ChainHash::new(0x7777), 4)
        .expect("take");
    assert!(miss.is_none(), "异 key 不许命中");
    let mut a_table = {
        let s = bank.sessions.session_mut(a).expect("A");
        std::mem::take(&mut s.mtp_block_table)
    };
    assert_eq!(a_table, table);
    bank.sessions.mtp_release_table(&mut a_table).expect("还 A");
    assert_eq!(
        bank.sessions.mtp_free_slots(),
        free0,
        "异 key 丢弃条目后，A 一放手就应回池（缓存没漏引用）"
    );
}

/// **草稿链腾位**（2026-12-11）：池不够时按 LRU 放掉空闲会话的链，忙会话一根不动。
#[test]
fn mtp_release_idle_frees_only_idle_chains() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let free0 = bank.sessions.mtp_free_slots();
    let (a, _) = bank.sessions.get_or_create(Some(21)).expect("A");
    let (b, _) = bank.sessions.get_or_create(Some(22)).expect("B");
    bank.sessions.ensure_mtp_for_len(a, 24).expect("A 链"); // 3 页
    bank.sessions.ensure_mtp_for_len(b, 16).expect("B 链"); // 2 页
    bank.sessions.session_mut(a).expect("A").last_use = 10;
    bank.sessions.session_mut(b).expect("B").last_use = 20;
    assert_eq!(bank.sessions.mtp_free_slots(), free0 - 5);

    // 语义 = "空闲页要 ≥ want"（与 `evict_cold_sessions` 同尺）。要 61 页：
    // 先放最老的 B（2 页）就够，A（忙）一根不动。
    let busy: std::collections::HashSet<u64> = [a].into_iter().collect();
    let freed = bank
        .sessions
        .mtp_release_idle(free0 - 3, &busy)
        .expect("腾位");
    assert_eq!(freed, 2, "只该放掉空闲的 B");
    assert_eq!(bank.sessions.mtp_free_slots(), free0 - 3);
    assert!(
        bank.sessions
            .session(b)
            .expect("B")
            .mtp_block_table
            .is_empty(),
        "B 的链应已放掉（会话身份与 target 链仍在）"
    );
    assert_eq!(
        bank.sessions.session(a).expect("A").mtp_block_table.len(),
        3,
        "忙会话的链一根不动"
    );
}

/// **复用锚点必留门**（2026-12-21）：leave-gap 轮 submit 不按 offset carry
/// 旧键（`msg_snap_keys` 全 None），但本 turn 起跑复用的边界快照必须进布局；
/// 否则 turn 末对账会把它当“布局外旧键”出账 ⇒ 下一轮同前缀 `cached=0`
/// （真机 109k prompt 重算 75~110s，客户端超时断流）。
#[test]
fn turn_snap_layout_keeps_reuse_anchor_without_offset_carry() {
    let mut bank = bank_of(plan(64, 8, true, true));
    let (id, _) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let key = crate::SnapKey::at_boundary(crate::ChainHash::new(0xAAAA));
    bank.core.snapshot.state.register_snap_owned(
        key,
        1,
        crate::Tier::Gpu,
        crate::SnapDurability::Durable,
        id,
        3,
    );
    assert!(
        bank.core
            .snapshot
            .state
            .reclassify_snap_for_session(id, key, crate::SnapRole::Tail),
        "预置：快照应登记到会话"
    );
    {
        let s = bank.sessions.get_mut(id).expect("会话账");
        s.msg_snaps = vec![96];
        s.msg_snap_keys = vec![Some(key)];
        s.tail_at = Some(96);
        s.tail_snap = Some(key);
        s.tokens = (0..128).map(|i| i as u32).collect();
    }
    let out = bank
        .plan_turn_snap_layout(
            id,
            &crate::TurnSnapLayoutInput {
                page: 32,
                tail_at: 160,
                matched: 96,
                candidates: &[96, 128, 160],
                working: None,
                old_tail: Some((96, key)),
                reuse_anchor: Some((96, key)),
                // leave-gap：坐标不可映射 ⇒ 不 carry、不 drop
                offset_carry: false,
                carry_until: 128,
            },
        )
        .expect("布局");
    let i = out.points.binary_search(&96).expect("复用锚点必须在布局里");
    assert_eq!(out.keys[i], Some(key), "复用锚点的键必须保留: {out:?}");
    assert!(
        !out.drop_keys.contains(&key),
        "复用锚点不得进 drop 票: {out:?}"
    );
    assert!(out.points.contains(&160), "尾锚点必须保留: {out:?}");
}

/// **快照布局 plan 纯 / commit 改账**（2026-12-22）：
/// `plan_turn_snap_layout` 不得改角色/holder；engine 调用 commit 后才落账。
#[test]
fn turn_snap_layout_plan_is_pure_and_commit_reclassifies() {
    let mut bank = bank_of(plan(64, 8, true, true));
    let (id, _) = bank.sessions.get_or_create(Some(7)).expect("建会话");
    let key = crate::SnapKey::at_boundary(crate::ChainHash::new(0xBEEF));
    bank.core.snapshot.state.register_snap_owned_role(
        key,
        1,
        crate::Tier::Gpu,
        crate::SnapDurability::Durable,
        id,
        3,
        crate::SnapRole::History,
    );
    {
        let s = bank.sessions.get_mut(id).expect("会话账");
        s.msg_snaps = vec![96];
        s.msg_snap_keys = vec![Some(key)];
        s.tail_at = Some(96);
        s.tail_snap = Some(key);
        s.tokens = (0..96).map(|i| i as u32).collect();
    }
    let mut out = bank
        .plan_turn_snap_layout(
            id,
            &crate::TurnSnapLayoutInput {
                page: 32,
                tail_at: 96,
                matched: 96,
                candidates: &[96],
                working: None,
                old_tail: Some((96, key)),
                reuse_anchor: None,
                offset_carry: true,
                carry_until: 0,
            },
        )
        .expect("布局");
    assert_eq!(
        bank.core.snapshot.state.snap_role(key),
        Some(crate::SnapRole::History),
        "plan 必须零副作用：角色仍为 History"
    );
    let i = out.points.iter().position(|p| *p == 96).expect("96 在布局");
    assert_eq!(out.keys[i], Some(key));
    bank.commit_turn_snap_layout(id, &mut out)
        .expect("提交布局");
    assert_eq!(
        bank.core.snapshot.state.snap_role(key),
        Some(crate::SnapRole::Tail),
        "commit 后角色才改为布局角色"
    );
    assert!(
        bank.core
            .snapshot
            .state
            .snap_holders(key)
            .is_some_and(|h| h.contains(&crate::SnapHolder::Session(id))),
        "commit 必须登记会话 holder"
    );
}

/// **会话回收计划纯查询/策略在 store**（2026-12-22）：
/// host 关时选最冷会话做尾删（保留前缀），`plan_*` 不改账；engine 只执行。
#[test]
fn cold_reclaim_plan_is_pure_and_selects_tail_trim() {
    use crate::{ChainHash, ColdReclaimOp, ColdReclaimStep};
    let page = 32usize;
    let mut bank = bank_of(plan(64, page, false, true));
    let (sid, _) = bank.sessions.get_or_create(Some(1)).expect("建会话");
    let blocks = 8usize;
    let tokens: Vec<u32> = (0..(blocks * page) as u32).collect();
    let positions: Vec<[i32; 3]> = tokens
        .iter()
        .enumerate()
        .map(|(i, _)| [i as i32, i as i32, i as i32])
        .collect();
    let mut table = Vec::new();
    bank.core
        .kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    bank.core
        .kv_blocks
        .register_chain_tagged(&tokens, &table, &[])
        .expect("登记链");
    let tail = bank
        .core
        .kv_blocks
        .tail_hash(&tokens, blocks)
        .expect("链尾");
    {
        let s = bank.sessions.session_mut(sid).expect("会话");
        s.tokens = tokens.clone();
        s.positions = positions;
        s.block_hashes = Vec::new();
        s.block_table = table.clone();
        s.last_use = 1;
    }
    // 用真实链身份填 block_hashes（从树链），并按 turn 收口归还设备表：
    // 空闲会话只留缓存树一份槽引用 ⇒ droppable_tail_span 才看得到设备尾。
    {
        let hashes: Vec<ChainHash> = bank.core.kv_blocks.chain_blocks(tail);
        assert_eq!(hashes.len(), blocks);
        let s = bank.sessions.session_mut(sid).expect("会话");
        s.block_hashes = hashes;
    }
    bank.release_turn_table(sid).expect("归还设备表");
    let free = bank.slots_free();
    let want = free + 2;
    let step = bank
        .plan_cold_reclaim_step(want, 0, page, &[], &[])
        .expect("回收计划");
    let ColdReclaimStep::ReclaimSession(plan) = step else {
        panic!("host 关 ⇒ 不应出 OffloadIdleTail: {step:?}");
    };
    assert_eq!(plan.session, sid);
    assert!(!plan.try_offload, "host 关不尝试下沉");
    assert_eq!(
        plan.fallback,
        vec![
            ColdReclaimOp::TruncateTail {
                keep_tokens: 6 * page,
                tail: Some(tail),
            },
            ColdReclaimOp::FinishTailReclaim,
        ],
        "缺口 2 页 ⇒ 尾删到剩 6 块并收尾"
    );
    assert_eq!(bank.slots_free(), free, "plan 必须零副作用");
}

/// **删图轮 leave-gap 复用估算/保护面回归门**（2026-12-17）：
/// 旧实现 `plan_request_prefix` 把删图/位置洞轮 `resident_cached` 置 0，
/// 且保护面把整条旧链全保护 → 准入把旧链 + 全量 prompt 双算，长上下文撞
/// `hardware_capacity`。本门钉：
/// 1. 复用面按 leave-gap 页映射（前缀 + 幸存 suffix）算，resident 只数 Device 块；
/// 2. `plan_queued_prefix` 对删图轮也能刷新（不再返回 None）；
/// 3. 保护面只保护真正会复用的旧页 + 恢复点快照，不整链全保护。
#[test]
fn leave_gap_prefix_plan_counts_reused_suffix_and_protects_only_reused() {
    use crate::{ChainHash, SnapDurability, SnapKey, TextDelete, Tier};
    let page = 32usize;
    let mut bank = bank_of(plan(64, page, false, true));
    let (sid, _) = bank.sessions.get_or_create(Some(1)).expect("建会话");
    let old_blocks = 8usize;
    let tokens: Vec<u32> = (0..(old_blocks * page) as u32).collect();
    let positions: Vec<[i32; 3]> = tokens
        .iter()
        .map(|t| [*t as i32, *t as i32, *t as i32])
        .collect();
    let mut table = Vec::new();
    bank.core
        .kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    bank.core
        .kv_blocks
        .register_chain_tagged(&tokens, &table, &[])
        .expect("登记旧链");
    let mut parent = ChainHash::new(0);
    let hashes: Vec<ChainHash> = (0..old_blocks)
        .map(|b| {
            parent = crate::ChainHash::hash_block(parent, &tokens[b * page..(b + 1) * page], 0);
            parent
        })
        .collect();
    // 旧链全部边界拍快照（设备层）
    for (b, h) in hashes.iter().enumerate() {
        bank.core.snapshot.state.register_snap_owned(
            SnapKey::at_boundary(*h),
            1 << 20,
            Tier::Gpu,
            SnapDurability::Durable,
            sid,
            b,
        );
    }
    {
        let s = bank.sessions.session_mut(sid).expect("会话");
        s.tokens = tokens.clone();
        s.positions = positions.clone();
        s.img_spans.clear();
        s.block_hashes = hashes.clone();
        s.block_table = table.clone();
        s.local_chain = true;
        s.tail_snap = Some(SnapKey::at_boundary(hashes[old_blocks - 1]));
        s.tail_at = Some(tokens.len());
    }
    // 删除第 2..4 页（整页），新 prompt = 幸存页拼接 + 新 tail token（同页对齐）
    let del = TextDelete {
        a: 2 * page,
        b: 4 * page,
        text_a: 2 * page,
        text_b: 4 * page,
    };
    let mut new_prompt: Vec<u32> = tokens[..del.a].to_vec();
    new_prompt.extend_from_slice(&tokens[del.b..]);
    let new_positions: Vec<[i32; 3]> = new_prompt
        .iter()
        .enumerate()
        .map(|(i, _)| [i as i32, i as i32, i as i32])
        .collect();
    let plan = bank
        .plan_request_prefix(
            page,
            true,
            Some(sid),
            &new_prompt,
            &[],
            &new_positions,
            false,
            true,
            Some(del.a),
            &[del],
            false,
        )
        .expect("plan_request_prefix");
    assert_eq!(
        plan.resident_cached,
        6 * page,
        "复用前缀+幸存 suffix 都应计 resident"
    );
    assert_eq!(plan.cached, 6 * page, "cached 不得虚高到把删掉的页也算进来");

    let qplan = bank
        .plan_queued_prefix(
            page,
            true,
            Some(sid),
            &new_prompt,
            &[],
            &new_positions,
            false,
            true,
            Some(del.a),
            &[del],
        )
        .expect("plan_queued_prefix")
        .expect("删图轮也必须可刷新（不得返回 None）");
    assert_eq!(qplan.resident_cached, 6 * page);
    assert_eq!(qplan.cached, 6 * page);

    let turn = 4242;
    bank.note_turn_queued(
        turn,
        sid,
        page,
        &new_prompt,
        &[],
        &new_positions,
        false,
        Some(del.a),
        &[del],
        &[],
        &[],
        &[],
    )
    .expect("note_turn_queued");
    let protect = bank
        .protect_admission(page, true, turn)
        .expect("protect_admission");
    let mut expect_hashes: Vec<ChainHash> = Vec::new();
    for b in [0usize, 1, 4, 5, 6, 7] {
        expect_hashes.push(hashes[b]);
    }
    for h in &expect_hashes {
        assert!(protect.chains.contains(h), "复用旧页必须在保护面");
    }
    for b in [2usize, 3] {
        assert!(
            !protect.chains.contains(&hashes[b]),
            "被删除页不得整链全保护（否则准入双算）"
        );
    }
    assert!(
        protect
            .snaps
            .contains(&SnapKey::at_boundary(hashes[old_blocks - 1])),
        "leave-gap 恢复点快照必须在保护面"
    );
}

/// **生成尾跨页不得整条拒绝 leave-gap**：`block_hashes` 只在 prefill 边界
/// 推进；assistant 输出把 tokens 推过页界后，`tokens/page` 比 hash 账多 1 页。
/// 旧实现 `block_hashes.len() < old_blocks ⇒ None` 会整条不吸收；正确行为是
/// 只复用已 hash 的整页前缀（未 hash 尾页由新 prefill 重算）。
#[test]
fn leave_gap_plan_clamps_to_hashed_blocks_when_generated_tail_crosses_page() {
    use crate::{ChainHash, GapRestore, SnapKey, TextDelete};
    let page = 32usize;
    let mut bank = bank_of(plan(64, page, false, true));
    let (sid, _) = bank.sessions.get_or_create(Some(1)).expect("建会话");
    let hashed_blocks = 8usize;
    let total_blocks = 9usize; // 第 9 页 = 生成尾跨页、尚未进 block_hashes
    let tokens: Vec<u32> = (0..(total_blocks * page) as u32).collect();
    let mut table = Vec::new();
    bank.core
        .kv_blocks
        .ensure_for_len(&mut table, tokens.len())
        .expect("块表");
    bank.core
        .kv_blocks
        .register_chain_tagged(&tokens, &table, &[])
        .expect("登记旧链");
    let mut parent = ChainHash::new(0);
    let hashes: Vec<ChainHash> = (0..hashed_blocks)
        .map(|b| {
            parent = crate::ChainHash::hash_block(parent, &tokens[b * page..(b + 1) * page], 0);
            parent
        })
        .collect();
    let tail = SnapKey::at_boundary(hashes[hashed_blocks - 1]);
    {
        let s = bank.sessions.session_mut(sid).expect("会话");
        s.tokens = tokens.clone();
        s.block_hashes = hashes.clone();
        s.tail_snap = Some(tail);
        s.tail_at = Some(hashed_blocks * page);
    }
    let del = TextDelete {
        a: 2 * page,
        b: 4 * page,
        text_a: 2 * page,
        text_b: 4 * page,
    };
    let mut new_prompt: Vec<u32> = tokens[..del.a].to_vec();
    new_prompt.extend_from_slice(&tokens[del.b..]);
    let plan = bank
        .plan_leave_gap_reuse(sid, &new_prompt, &[del], page, |k| k == tail)
        .expect("生成尾跨页也必须能吸收删图");
    assert_eq!(plan.old_blocks, hashed_blocks, "只复用已 hash 的整页");
    assert_eq!(plan.cached_tokens, 6 * page, "0,1 + 4,5,6,7 共 6 页");
    assert_eq!(plan.layout.restore, GapRestore::TailSnapshot);
}

/// **图像段不可被前缀切点截半**：`clamp_prefix_outside_images` 必须把落
/// 在图像段内部的切点退到段首；`truncate_prefix` 同律（真机 400：
/// abort 落账半张图后 `positions_after_splice: 图像段跨越尾巴起点`）。
#[test]
fn truncate_prefix_never_cuts_inside_image_span() {
    let spans = [img_span(16, 32), img_span(48, 70)];
    let pads = [(16usize, 18usize)];
    assert_eq!(super::clamp_prefix_outside_images(&spans, &pads, 8), 8);
    assert_eq!(super::clamp_prefix_outside_images(&spans, &pads, 16), 16);
    assert_eq!(
        super::clamp_prefix_outside_images(&spans, &pads, 17),
        16,
        "pad 块内切点必须退到块首"
    );
    assert_eq!(
        super::clamp_prefix_outside_images(&spans, &pads, 24),
        16,
        "段内切点必须退到段首"
    );
    assert_eq!(super::clamp_prefix_outside_images(&spans, &pads, 32), 32);
    assert_eq!(super::clamp_prefix_outside_images(&spans, &pads, 60), 48);

    let mut s = AgentSession::new(1, 0);
    s.tokens = (0..64).collect();
    s.positions = (0..64).map(|i| [i as i32; 3]).collect();
    s.block_hashes = vec![crate::ChainHash::new(1); 4];
    s.img_spans = vec![img_span(16, 48)];
    s.truncate_prefix(32, 16).expect("截前缀");
    assert_eq!(s.tokens.len(), 16, "必须退到图像段起点，不留下半张图");
    assert!(s.img_spans.is_empty(), "被截掉的图像 span 不得残留");
    assert_eq!(s.block_hashes.len(), 1);
}

/// **session 历史数组只能经 store 动词写入**：`commit_written_prefix` 从
/// store 自持 turn_gate 读布局，自行 clamp 合法切点、过滤 span/pad/布局并校验。
#[test]
fn commit_written_prefix_clamps_and_filters_in_store() {
    let mut bank = bank_of(plan(8, 32, false, false));
    let sid = bank.get_or_create(Some(1)).expect("建会话");
    let prompt: Vec<u32> = (0..96).collect();
    let positions: Vec<[i32; 3]> = (0..96).map(|i| [i as i32; 3]).collect();
    let span = ImgSpan {
        start: 32,
        end: 64,
        text_start: 8,
        text_end: 40,
        pad_before: 0,
        pad_after: 0,
        grid: (1, 1, 1),
        evict: true,
        img_tag: 1,
    };
    let k0 = crate::SnapKey::at_boundary(crate::ChainHash::new(0xA0));
    let k1 = crate::SnapKey::at_boundary(crate::ChainHash::new(0xA1));
    let turn = 77;
    bank.note_turn_queued(
        turn,
        sid,
        32,
        &prompt,
        &[],
        &positions,
        false,
        None,
        &[],
        &[0, 32, 48, 64],
        &[
            crate::SnapRole::History,
            crate::SnapRole::Tail,
            crate::SnapRole::Tail,
            crate::SnapRole::Tail,
        ],
        &[Some(k0), Some(k1), None, None],
    )
    .expect("queued 布局");
    bank.note_turn_active(turn, sid, None, 0)
        .expect("活跃化");
    let written = bank
        .commit_written_prefix(
            sid,
            WrittenPrefixCommit {
                turn,
                prompt_ids: &prompt,
                requested_written: 48, // 落在图像段 [32,64) 内部
                positions: &positions,
                img_spans: vec![span],
                img_pads: Vec::new(),
            },
        )
        .expect("中断落账");
    bank.note_turn_finished(turn);
    assert_eq!(written, 32, "store 必须把切点退到图像段起点");
    assert_eq!(bank.session_tokens(sid).expect("tokens").len(), 32);
    assert_eq!(bank.session_positions(sid).expect("pos").len(), 32);
    assert!(bank.session_img_spans(sid).expect("spans").is_empty());
    assert_eq!(bank.session_msg_snaps(sid).expect("snaps"), &[0, 32]);
    assert_eq!(bank.session_tail(sid).expect("tail"), Some((32, k1)));
}

/// **turn_gate 自持 queued/active 快照布局**：engine 不再保存镜像数组，
/// 所有读写都经 store 动词；非法布局更新必须响亮拒且不污染旧账。
#[test]
fn turn_gate_owns_queued_and_active_snapshot_layout() {
    let mut bank = bank_of(plan(8, 32, false, false));
    let sid = bank.get_or_create(Some(1)).expect("建会话");
    let prompt: Vec<u32> = (0..64).collect();
    let positions: Vec<[i32; 3]> = (0..64).map(|i| [i, i, i]).collect();
    let k0 = crate::SnapKey::at_boundary(crate::ChainHash::new(0xB0));
    let k1 = crate::SnapKey::at_boundary(crate::ChainHash::new(0xB1));

    bank.note_turn_queued(
        9,
        sid,
        32,
        &prompt,
        &[],
        &positions,
        false,
        None,
        &[],
        &[0, 32],
        &[crate::SnapRole::Tail, crate::SnapRole::History],
        &[Some(k0), None],
    )
    .expect("queued 布局登记");
    assert_eq!(bank.queued_turn_snap_points(9), Some(&[0usize, 32][..]));

    // 非法（非升序）queued 更新：响亮拒且不得替换旧布局。
    assert!(bank
        .note_turn_queued(
            9,
            sid,
            32,
            &prompt,
            &[],
            &positions,
            false,
            None,
            &[],
            &[0, 64, 32],
            &[crate::SnapRole::Tail; 3],
            &[None; 3],
        )
        .is_err());
    assert_eq!(
        bank.queued_turn_snap_points(9),
        Some(&[0usize, 32][..]),
        "失败更新不得污染已入队布局"
    );

    // queued → active：布局原样迁移，起跑恢复点同时成为 last/reuse 锚点。
    bank.note_turn_active(9, sid, Some(k0), 32)
        .expect("queued → active");
    assert_eq!(bank.queued_turn_snap_points(9), None);
    assert_eq!(bank.active_turn_snap_points(9), Some(&[0usize, 32][..]));
    assert_eq!(
        bank.active_turn_snap_role(9, 32),
        Some(crate::SnapRole::History)
    );
    assert_eq!(bank.active_turn_last_snap(9), Some((32, k0)));
    assert_eq!(bank.active_turn_reuse_anchor(9), Some((32, k0)));

    // 运行中更新（capture / L1 回填）只走 store 动词。
    bank.note_turn_active_snap_point(9, 64)
        .expect("追加布局点");
    bank.note_turn_active_snap_key(9, 32, k1)
        .expect("回填布局键");
    bank.note_turn_active_last_snap(9, k1, 64)
        .expect("更新 last_snap");
    let layout = bank.active_turn_snap_layout(9).expect("活跃布局");
    assert_eq!(layout.points, vec![0, 32, 64]);
    assert_eq!(layout.keys, vec![Some(k0), Some(k1), None]);
    assert_eq!(bank.active_turn_last_snap(9), Some((64, k1)));

    // 三列不等长的收口布局：校验失败不得改旧账。
    assert!(bank
        .commit_active_turn_snap_layout(
            9,
            &[0, 48],
            &[crate::SnapRole::Tail],
            &[None, None],
            None,
            None,
        )
        .is_err());
    let unchanged = bank.active_turn_snap_layout(9).expect("活跃布局仍在");
    assert_eq!(unchanged.points, layout.points);
    assert_eq!(unchanged.roles, layout.roles);
    assert_eq!(unchanged.keys, layout.keys);

    bank.note_turn_finished(9);
    assert_eq!(bank.active_turn_snap_points(9), None);
    assert_eq!(bank.active_turn_last_snap(9), None);
}

/// **会话 0 是合法首会话 id**：强制重建最后兜底不能因 `session == 0` 跳过；
/// 且该兜底必须真执行 reset+prune（不能只下沉 Host 后提前返回）。
#[test]
fn force_rebuild_accepts_session_zero_and_resets() {
    let mut bank = bank_of(plan(64, 8, true, false));
    let (id, _) = bank.sessions.get_or_create(None).expect("建会话");
    assert_eq!(id, 0, "自动分配首会话 = 0");
    let p = bank.plan_force_rebuild_step(0).expect("session 0 必须可强制重建");
    assert!(!p.try_offload, "最后兜底必须直接重建，不能只下沉后提前返回");
    use crate::ColdReclaimOp;
    assert!(p.fallback.iter().any(|op| matches!(op, ColdReclaimOp::ResetForRebuild)));
    assert!(p.fallback.iter().any(|op| matches!(op, ColdReclaimOp::PruneAll)));
}
