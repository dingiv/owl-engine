//! **Boot 池容量规划**（2026-12-22 硬边界）：engine 只报机器/模型/配置事实，
//! store 决定池容量、页数、SWA 页数与是否可服务；engine 只按返回计划做物理分配。

use crate::policy::budget::{
    PoolCapInputs, PoolFixedInputs, PoolFixedTerms, PoolTokenTerms, pool_cap_tokens,
};
use crate::pool::plan::auto_pool_tokens;
use crate::utils::error::{StoreError, StoreResult};

/// engine 上报的 boot 容量事实（只含机器/模型/配置实测与声明，不含容量策略）。
#[derive(Clone, Copy, Debug)]
pub struct BootPoolFacts {
    /// 单请求上下文长度（token，页对齐后的 max_context_length）。
    pub seq_tokens: usize,
    /// 自动池并发份数（max_batch；>=1）。
    pub sessions: usize,
    /// 手工池容量覆写（None/0 = 自动；测试/特殊档用）。
    pub manual_pool_tokens: Option<usize>,
    /// 允许池小于上下文（KVMem 超卖）。
    pub overcommit: bool,
    /// 是否 paged 池（legacy 档 page 口径不同）。
    pub paged: bool,
    /// 页宽（token/页；paged 档有效）。
    pub page_tokens: usize,
    /// prefill chunk token 数（瞬态预算/ SWA 环事实）。
    pub prefill_chunk: usize,
    /// 卡 total 字节（驱动实测）。
    pub vram_total_bytes: u64,
    /// 卡池前 free 字节（驱动实测）。
    pub vram_free_bytes: u64,
    /// 池前 live 基线；None = 回退 vram_live_bytes。
    pub live_baseline_bytes: Option<u64>,
    /// 池前 live 字节（设备账）。
    pub vram_live_bytes: u64,
    /// 显存治理预算占比（0 = 治理禁用；1.0 合法）。
    pub vram_budget: f64,
    /// 配置的单值预留（MiB；含计划图 slab 预留）。
    pub vram_reserve_mib: u64,
    /// TP rank 数（仅日志取证；不参与池容量算式）。
    pub tp_ranks: usize,

    /// full attention 层数（n_full）。
    pub n_full: usize,
    /// GDN 层数（n_gdn）。
    pub n_gdn: usize,
    /// KV 头数（sharded）。
    pub hkv: usize,
    /// head dim。
    pub hd: usize,
    /// GDN conv_q 维度 nk。
    pub nk: usize,
    /// GDN conv_q 通道 hk。
    pub hk: usize,
    /// GDN conv_v 维度 nv。
    pub nv: usize,
    /// GDN conv_v 通道 hv。
    pub hv: usize,
    /// KV 池元素字节（1/2；bool 已由引擎按 dtype 映射）。
    pub kv_elem_bytes: usize,
    /// KV 池是否 INT8（有 scale 平面预算项）。
    pub kv_is_i8: bool,
    /// 草稿池元素字节（DFlash2/MTP）。
    pub draft_kv_elem_bytes: usize,
    /// DFlash2 档（草稿 ring 固定项）。
    pub dflash: bool,
    /// DFlash2 几何（层数,hkv,hd；分片后事实；None = 非 DFlash/未知）。
    pub draft_geom: Option<(usize, usize, usize)>,
    /// DFlash2 ring 槽数（由模型布局事实给出；0 = 非 DFlash/paged off）。
    pub draft_ring_slots: usize,
    /// MTP 草稿链线性池标志（无 ring 时按 token 线性）。
    pub mtp_linear: bool,
    /// MTP ring 页数（有 ring 时固定项；None = 无 ring）。
    pub mtp_ring_pages: Option<usize>,
    /// spec 回滚快照是否分配（固定项）。
    pub spec_snapshot: bool,
    /// replay 回滚缓冲是否分配（固定项）。
    pub replay_snapshot: bool,
    /// GDN 并发格数。
    pub gdn_slots: usize,
    /// 设备快照槽数（固定项预算）。
    pub snap_device_slots: usize,
    /// sliding 层数（0 = 无 SWA）。
    pub swa_layers: usize,
    /// sliding window 上限（token）。
    pub swa_window: usize,
    /// prefill 尾块合并上限（token；SWA 环事实）。
    pub prefill_tail_merge: usize,
}

/// store 产出的 boot 池容量计划（engine 只按此做物理分配）。
#[derive(Clone, Copy, Debug)]
pub struct BootPoolPlan {
    pages: usize,
    pool_tokens: usize,
    swa_pages: usize,
    seq_tokens: usize,
    page_tokens: usize,
    paged: bool,
    overcommit: bool,
}

impl BootPoolPlan {
    /// 该段池页数（含尾页余量）。
    pub fn pages(&self) -> usize {
        self.pages
    }

    /// 池 token 容量（已按预算/自动档定形）。
    pub fn pool_tokens(&self) -> usize {
        self.pool_tokens
    }

    /// SWA 物理页数（0 = 无 sliding 层）。
    pub fn swa_pages(&self) -> usize {
        self.swa_pages
    }

    /// 流水线两段共享块号时，校验外部给出的 `nb` 在本段计划允许范围内。
    pub fn validate_shared_pages(&self, nb: usize) -> StoreResult<()> {
        let page = if self.paged {
            self.page_tokens.max(1)
        } else {
            self.seq_tokens.max(1)
        };
        let floor = if self.overcommit {
            1
        } else {
            self.seq_tokens.div_ceil(page)
        };
        if nb < floor {
            return Err(StoreError::Budget(format!(
                "流水线池: 两段取 min 后 nb={nb} 页 < 本段上下文下限 {floor} 页\
                 （seq_tokens={}）—— 两卡显存差太大装不下 max_context_length；\
                 修法：降 [runtime].max_context_length，或让两段层数/量化更均衡",
                self.seq_tokens
            )));
        }
        if nb > self.pages {
            return Err(StoreError::Budget(format!(
                "流水线池: 给定 nb={nb} 页 > 本段预算上限 {} 页（不允许超预算分配）",
                self.pages
            )));
        }
        Ok(())
    }
}

/// **boot 池容量规划（store 唯一产地）**。
///
/// 输入只有 engine 实测/声明事实；内部完成逐 token/固定项预算、显存治理 cap、
/// 自动/手工池容量、页数与 SWA 页数、边界校验。engine 不得再自己拼这些算式。
pub fn plan_boot_pool(f: BootPoolFacts) -> StoreResult<BootPoolPlan> {
    let page = if f.paged { f.page_tokens.max(1) } else { f.seq_tokens.max(1) };
    let sessions = f.sessions.max(1);
    let page_for_draft = if f.paged { f.page_tokens.max(1) } else { 32 };

    let main_kv = f.n_full
        .saturating_mul(2)
        .saturating_mul(f.hkv)
        .saturating_mul(f.hd)
        .saturating_mul(f.kv_elem_bytes)
        + if f.kv_is_i8 {
            f.n_full.saturating_mul(
                f.hkv
                    .saturating_mul(8)
                    .saturating_mul(2)
                    .saturating_add(
                        f.hkv
                            .saturating_mul(32)
                            .saturating_mul(2)
                            .saturating_div(32),
                    ),
            )
        } else {
            0
        };
    let draft_geom = f.draft_geom.unwrap_or((5, 8, 128));
    let draft_pool_linear = 0usize; // DFlash2 ring 固定项；线性项仅 MTP 链(下方)
    let mtp_chain = if f.mtp_linear {
        2usize
            .saturating_mul(f.hkv)
            .saturating_mul(f.hd)
            .saturating_mul(f.draft_kv_elem_bytes)
    } else {
        0
    };
    let per_tok = PoolTokenTerms::new(main_kv, draft_pool_linear, mtp_chain);
    let (dl, dh, dd) = draft_geom;
    let ring_per_tok = dl
        .saturating_mul(2)
        .saturating_mul(dh)
        .saturating_mul(dd)
        .saturating_mul(f.draft_kv_elem_bytes);
    let dflash_ring = if f.dflash {
        f.draft_ring_slots
            .saturating_mul(ring_per_tok)
            .saturating_mul(sessions)
    } else {
        0
    };
    let mtp_ring_bytes = f
        .mtp_ring_pages
        .map(|p| {
            p.saturating_mul(f.hkv)
                .saturating_mul(f.hd)
                .saturating_mul(page_for_draft)
                .saturating_mul(f.draft_kv_elem_bytes)
        })
        .unwrap_or(0);
    let draft_ring = dflash_ring.saturating_add(mtp_ring_bytes);
    let gdn_slot_elems = f
        .nk
        .saturating_mul(f.hk)
        .saturating_mul(3)
        .saturating_add(f.nv.saturating_mul(f.hv).saturating_mul(3))
        .saturating_add(f.nv.saturating_mul(f.hk).saturating_mul(f.hv));
    let fixed_after = PoolFixedTerms::from_inputs(PoolFixedInputs {
        gdn_layers: f.n_gdn,
        gdn_slots: f.gdn_slots,
        gdn_slot_elems,
        gdn_elem_bytes: std::mem::size_of::<f32>(),
        snap_device_slots: f.snap_device_slots,
        draft_ring_bytes: draft_ring,
        spec_snapshot: f.spec_snapshot,
        replay_snapshot: f.replay_snapshot,
    });
    let live_per_card = f.live_baseline_bytes.unwrap_or(f.vram_live_bytes);
    let reserve_bytes = f.vram_reserve_mib.saturating_mul(1 << 20);
    let pool_cap = pool_cap_tokens(PoolCapInputs {
        card_total_bytes: f.vram_total_bytes,
        card_free_bytes: f.vram_free_bytes,
        live_baseline_bytes: live_per_card,
        vram_budget: f.vram_budget,
        reserve_bytes,
        fixed_after_bytes: fixed_after.total(),
        per_token_bytes: per_tok.total(),
    })?;
    if let Some(cap) = pool_cap.as_ref() {
        owl_shared::log_info!(
            "vram-gov",
            "total={:.2}G free={:.2}G target={:.0}% reserve={}M fixed_after={:.2}G[{}](+scratch 未计: attn_v2/xqa/fi 表/bt) live={:.2}G(引擎账;仅参考;ranks={}) per_tok={}B[{}] ⇒ budget={:.2}G cap={} tok(manual={})",
            f.vram_total_bytes as f64 / 1073741824.0,
            f.vram_free_bytes as f64 / 1073741824.0,
            f.vram_budget * 100.0,
            f.vram_reserve_mib,
            fixed_after.total() as f64 / 1073741824.0,
            fixed_after.explain(),
            live_per_card as f64 / 1073741824.0,
            f.tp_ranks.max(1),
            per_tok.total(),
            per_tok.explain(),
            cap.budget_bytes as f64 / 1073741824.0,
            cap.cap_tokens,
            f.manual_pool_tokens.unwrap_or(0),
        );
    }
    let transient_mb = owl_shared::config::memory::prefill_transient_mb(f.prefill_chunk).max(1);
    let page_align = if f.paged { page } else { 0 };
    let ctx_max = pool_cap.as_ref().map(|c| c.cap_tokens.saturating_sub(page_align));
    let transient_tok_rep = ((transient_mb as usize) << 20)
        .saturating_div(per_tok.total().max(1))
        .max(1);
    let manual = f.manual_pool_tokens.filter(|n| *n > 0);
    let pool_tokens = match manual {
        Some(n) => pool_cap.as_ref().map_or(n, |c| n.min(c.cap_tokens)),
        None => match ctx_max {
            Some(m) => {
                let (pool, over) = auto_pool_tokens(
                    f.seq_tokens,
                    sessions,
                    m,
                    per_tok.total(),
                    transient_mb,
                    f.overcommit,
                )
                .map_err(StoreError::Budget)?;
                if over {
                    owl_shared::log_info!(
                        "pool",
                        "**超卖档**:max_context_length={} > ctx_max={} ⇒ 设备池 = cap − 瞬态余量({} MiB) = {} tok(超卖 {:.2}×);\
                         其余链块靠选择层下沉 host/disk",
                        f.seq_tokens,
                        m,
                        transient_mb,
                        pool,
                        f.seq_tokens as f64 / pool as f64
                    );
                } else if sessions > 1 {
                    let transient_tok = (((transient_mb as usize) << 20) / per_tok.total().max(1)).max(1);
                    owl_shared::log_info!(
                        "pool",
                        "**并发自动池**:max_context_length={} × {} = {} tok，\
                         cap={} − 瞬态 {} MiB({} tok) ⇒ 池 {} tok(占预算 {:.0}%)",
                        f.seq_tokens,
                        sessions,
                        f.seq_tokens.saturating_mul(sessions),
                        m,
                        transient_mb,
                        transient_tok,
                        pool,
                        100.0 * pool as f64 / m.max(1) as f64
                    );
                }
                pool
            }
            None => f.seq_tokens.saturating_mul(sessions),
        },
    };
    if let (Some(cap), Some(m)) = (pool_cap.as_ref(), ctx_max) {
        let cap_tok = cap.cap_tokens;
        let pool_mib = pool_tokens as u64 * per_tok.total() as u64 / (1 << 20);
        let pct = 100.0 * f.seq_tokens as f64 / m.max(1) as f64;
        owl_shared::log_info!(
            "ctx-max",
            "per_tok={}B(主池 {} + 草稿 {} + MTP 链 {}) ⇒ 预算 cap={} tok \
             − 瞬态 {} MiB({} tok) ⇒ **本档可服务 ctx ≈ {} tok**(不含瞬态的纯预算上限 {});\
             当前 max_context_length={}(占 {:.0}%)⇒ 池 {} tok / {} MiB{}",
            per_tok.total(),
            per_tok.main_kv,
            per_tok.draft_pool,
            per_tok.mtp_chain,
            cap_tok,
            transient_mb,
            transient_tok_rep,
            m,
            ctx_max.unwrap_or(cap_tok),
            f.seq_tokens,
            pct,
            pool_tokens,
            pool_mib,
            if manual.is_some() { "(手动)" } else { "(自动)" }
        );
    }
    let seq_blocks = f.seq_tokens.div_ceil(if f.paged { page } else { 1 });
    let mut nb = if f.paged { pool_tokens.div_ceil(page) } else { 1 };
    if !f.overcommit {
        nb = nb.max(seq_blocks);
    }
    if f.paged {
        nb = nb.saturating_add(1);
    }
    if let Some(cap) = pool_cap.as_ref() {
        let effective_page = if f.paged { page } else { f.seq_tokens };
        let effective = nb.saturating_sub(1).saturating_mul(effective_page);
        if !f.overcommit
            && effective
                > cap
                    .cap_tokens
                    .saturating_add(effective_page.saturating_sub(1))
        {
            return Err(StoreError::Budget(format!(
                "非超卖档池预算不足:seq_tokens={}(effective={} tok) > 治理器 cap={} tok;\
                 本档装不下整条上下文。修法:降 [runtime].max_context_length / 减少 fixed/激活,\
                 或显式开 [kvmem] 超卖。",
                f.seq_tokens, effective, cap.cap_tokens
            )));
        }
    }
    if f.paged && !f.overcommit {
        let worst = f.seq_tokens.div_ceil(page).saturating_add(1);
        if nb < worst {
            return Err(StoreError::Budget(format!(
                "池装不下最坏单请求:ceil(max_context_length/page)+1 = {worst} 块 > 池 {nb} 块\
                 （ctx={} tok / page={page}）。修法:降 [runtime].max_context_length、\
                 降 per_tok（池/草稿池）、或显式开 [kvmem] 超卖。",
                f.seq_tokens
            )));
        }
    }
    let swa_pages = if f.swa_layers > 0 {
        if sessions > 1 {
            return Err(StoreError::Budget(format!(
                "Spark SWA 环当前只支持单会话(pool_sessions={sessions};请把 max_concurrency 设为 1)"
            )));
        }
        let swa_page = if f.paged { page } else { 1 };
        let cells = f
            .swa_window
            .saturating_add(f.prefill_chunk.max(1))
            .saturating_add(f.prefill_tail_merge)
            .saturating_add(swa_page);
        cells.div_ceil(swa_page).max(1).min(nb)
    } else {
        0
    };
    Ok(BootPoolPlan {
        pages: nb,
        pool_tokens,
        swa_pages,
        seq_tokens: f.seq_tokens,
        page_tokens: page,
        paged: f.paged,
        overcommit: f.overcommit,
    })
}

/// **boot 工作集/准入地板派生事实**（engine 只报配置与池实况）。
#[derive(Clone, Copy, Debug)]
pub struct BootWorkspaceFacts {
    /// `[kvmem].workspace_per_req`（token）。
    pub workspace_tokens: usize,
    /// verify 视图 token 上限（0 = 跟随工作集）。
    pub verify_view_tokens: usize,
    /// 保底 sink 块数。
    pub select_sink: usize,
    /// 保底 recent 块数。
    pub select_recent: usize,
    /// sink token 配置（>0 时按页宽换算成块数）。
    pub select_sink_tokens: usize,
    /// recent token 配置。
    pub select_recent_tokens: usize,
    /// 分层抽样块数。
    pub select_stratified: usize,
    /// 诊断采样档（决定视图尾驻留宽度）。
    pub coverage_probe: bool,
    /// 召回节奏（chunk 数）。
    pub recall_every: usize,
    /// 显式准入地板 MiB（None = 工作集页数）。
    pub dense_floor_mib: Option<u64>,
    /// 是否开启 KVMem 虚拟化（非虚拟化档地板恒 Strict）。
    pub virtualization: bool,
    /// GDN 活跃并发格数。
    pub gdn_slots: usize,
    /// 已分配池页数（事实）。
    pub pool_pages: usize,
    /// 池页宽（token/页）。
    pub pool_page_tokens: usize,
    /// 实际 KV 单页字节（含 QSA 等实际布局，事实）。
    pub page_bytes: usize,
    /// prefill chunk token 数。
    pub prefill_chunk: usize,
    /// 池 token 口径值（日志/错误取证）。
    pub pool_tokens: usize,
    /// ram pool MiB（日志取证）。
    pub ram_pool_mib: usize,
}

/// **boot 工作集/准入地板计划**（store 唯一派生；engine 只消费结果）。
#[derive(Clone, Copy, Debug)]
pub struct BootWorkspacePlan {
    /// 换算后的 sink 块数。
    pub select_sink: usize,
    /// 换算后的 recent 块数。
    pub select_recent: usize,
    /// 召回预算总块数（含保底）。
    pub select_blocks: usize,
    /// 准入地板（页口径）。
    pub dense_floor: crate::policy::budget::TurnFloor,
    /// 每 turn 工作集页数。
    pub workspace_pages: usize,
    /// 每 turn 工作集字节。
    pub workspace_bytes: usize,
}

/// **索引采集节奏（chunk 数；上限 4）**——与工作集驻留/池下限同源。
pub fn index_cadence(recall_every: usize) -> usize {
    recall_every.clamp(1, 4)
}

/// **boot 工作集/地板规划（store 唯一产地）**：把 workspace token/配置派生为
/// 召回预算、准入地板、池下限校验，并产出可执行配置值；engine 不再计算。
pub fn plan_boot_workspace(f: BootWorkspaceFacts) -> StoreResult<BootWorkspacePlan> {
    let page = f.pool_page_tokens.max(1);
    let ws_pages = f.workspace_tokens.div_ceil(page).max(1);
    if f.verify_view_tokens > f.workspace_tokens {
        return Err(StoreError::Budget(format!(
            "boot: verify_view_tokens={} > workspace_per_req={} —— verify 只能裁剪、不能放大 decode 视图",
            f.verify_view_tokens, f.workspace_tokens
        )));
    }
    let select_sink = if f.select_sink_tokens > 0 {
        f.select_sink_tokens.div_ceil(page)
    } else {
        f.select_sink
    };
    let select_recent = if f.select_recent_tokens > 0 {
        f.select_recent_tokens.div_ceil(page)
    } else {
        f.select_recent
    };
    let keep = select_sink
        .saturating_add(select_recent)
        .saturating_add(f.select_stratified);
    if ws_pages < keep {
        return Err(StoreError::Budget(format!(
            "boot: 每 turn 工作集不自洽 —— workspace_per_req={} tok = {} 页 < 保底\
             (sink {} + recent {} + 分层 {} = {} 页);要么调大工作集,要么调小保底",
            f.workspace_tokens, ws_pages, select_sink, select_recent, f.select_stratified, keep
        )));
    }
    let select_blocks = ws_pages;
    let page_bytes = f.page_bytes.max(1);
    let ws_bytes = ws_pages.saturating_mul(page_bytes);
    let dense_floor = if !f.virtualization {
        crate::policy::budget::TurnFloor::Strict
    } else if let Some(mib) = f.dense_floor_mib {
        let bytes = (mib as usize).saturating_mul(1 << 20);
        crate::policy::budget::TurnFloor::Pages(bytes.div_ceil(page_bytes))
    } else {
        crate::policy::budget::TurnFloor::Pages(ws_pages)
    };
    if let crate::policy::budget::TurnFloor::Pages(n) = dense_floor {
        if n > ws_pages {
            return Err(StoreError::Budget(format!(
                "boot: dense_floor={n} 页 > 工作集 {ws_pages} 页 —— 地板/工作集配置自相矛盾；\
                 调大 [kvmem].workspace_per_req 或调小 [kvmem].dense_floor_mib"
            )));
        }
    }
    let chunk_pages = f.prefill_chunk.div_ceil(page).max(1);
    let index_cadence = index_cadence(f.recall_every);
    let view_tail_pages = if f.coverage_probe {
        chunk_pages.saturating_mul(f.recall_every.max(1))
    } else {
        chunk_pages
    };
    let index_tail_pages = chunk_pages.saturating_mul(index_cadence);
    let resident_tail_pages = view_tail_pages.max(index_tail_pages);
    let per_turn = ws_pages.max(1).saturating_add(resident_tail_pages);
    let n_active = f.gdn_slots.max(1);
    let need = per_turn.saturating_mul(n_active);
    owl_shared::log_info!(
        "turn-ws",
        "每 turn 工作集 = {} tok = {} 页 = {} KiB(页 {} tok / {} KiB)⇒ \
         常驻 {} 块 = 保底 sink {} + recent {} + 分层 {} + 召回 top-k {};准入地板 = {:?};\
         池下限 = {} 并发 × (工作集 {} + 驻留尾 {} 页[视图 {} / 索引 {}] = {} 页) = {} 页(池 {} 页){}",
        f.workspace_tokens, ws_pages, ws_bytes >> 10, f.pool_page_tokens, page_bytes >> 10,
        ws_pages, select_sink, select_recent,
        f.select_stratified.min(ws_pages.saturating_sub(select_sink + select_recent)),
        ws_pages.saturating_sub(select_sink + select_recent + f.select_stratified.min(ws_pages.saturating_sub(select_sink + select_recent))),
        dense_floor, n_active, ws_pages, resident_tail_pages, view_tail_pages, index_tail_pages,
        per_turn, need, f.pool_pages,
        if !f.virtualization { "(非虚拟化档:不做池下限校验)" } else if f.pool_pages >= need { " ✓" } else { " ✗" }
    );
    owl_shared::log_info!(
        "turn-ws",
        "verify 视图上限 = {} tok(0 = 跟随 workspace;只裁 verify,decode 不动)",
        if f.verify_view_tokens == 0 { f.workspace_tokens } else { f.verify_view_tokens }
    );
    if f.virtualization && f.pool_pages < need {
        return Err(StoreError::Budget(format!(
            "boot: 设备池 {} 页装不下 {n_active} 并发 × {per_turn} 页 = {need} 页\
             (每 turn = workspace_per_req {} tok = {} 页 + chunk {chunk_pages} 页;\
              其中工作集由 sink {} + recent {} + top-k {} 组成);\
             pool_tokens={} page={} —— 调大池 / 减工作集 / 降 gdn_slots\
             (响亮拒:跑起来必 Exhausted)",
            f.pool_pages, f.workspace_tokens, ws_pages, select_sink, select_recent, select_blocks,
            f.pool_tokens, f.pool_page_tokens
        )));
    }
    if f.virtualization {
        let usable = f.pool_pages.saturating_mul(f.pool_page_tokens);
        owl_shared::log_warn!(
            "boot",
            "KVMem 虚拟化档:**池 = {} tok / {} 页** vs 上下文 {} tok ⇒ 超卖 {:.2}×;\
             并发上限 {} × 每 turn {} 页(工作集 {} tok=sink{}+recent{}+top-k{} + chunk {}) = {need} 页;\
             每页 {} KiB;准入地板 = {:?} / turn;宿主 {} MiB",
            usable, f.pool_pages, f.workspace_tokens,
            f.workspace_tokens as f64 / usable.max(1) as f64,
            n_active, per_turn, f.workspace_tokens, select_sink, select_recent, select_blocks,
            chunk_pages, page_bytes / 1024, dense_floor, f.ram_pool_mib
        );
    }
    Ok(BootWorkspacePlan {
        select_sink,
        select_recent,
        select_blocks,
        dense_floor,
        workspace_pages: ws_pages,
        workspace_bytes: ws_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool_facts() -> BootPoolFacts {
        BootPoolFacts {
            seq_tokens: 1024,
            sessions: 1,
            manual_pool_tokens: None,
            overcommit: false,
            paged: true,
            page_tokens: 32,
            prefill_chunk: 512,
            vram_total_bytes: 24 << 30,
            vram_free_bytes: 20 << 30,
            live_baseline_bytes: None,
            vram_live_bytes: 0,
            vram_budget: 0.97,
            vram_reserve_mib: 1024,
            tp_ranks: 1,
            n_full: 4,
            n_gdn: 4,
            hkv: 4,
            hd: 256,
            nk: 16,
            hk: 128,
            nv: 48,
            hv: 128,
            kv_elem_bytes: 1,
            kv_is_i8: false,
            draft_kv_elem_bytes: 2,
            dflash: false,
            draft_geom: None,
            draft_ring_slots: 0,
            mtp_linear: false,
            mtp_ring_pages: None,
            spec_snapshot: false,
            replay_snapshot: false,
            gdn_slots: 2,
            snap_device_slots: 4,
            swa_layers: 0,
            swa_window: 0,
            prefill_tail_merge: 0,
        }
    }

    fn ws_facts() -> BootWorkspaceFacts {
        BootWorkspaceFacts {
            workspace_tokens: 640,
            verify_view_tokens: 0,
            select_sink: 2,
            select_recent: 4,
            select_sink_tokens: 0,
            select_recent_tokens: 0,
            select_stratified: 0,
            coverage_probe: false,
            recall_every: 1,
            dense_floor_mib: None,
            virtualization: true,
            gdn_slots: 1,
            pool_pages: 64,
            pool_page_tokens: 32,
            page_bytes: 1 << 20,
            prefill_chunk: 512,
            pool_tokens: 2048,
            ram_pool_mib: 512,
        }
    }

    #[test]
    fn pool_auto_scales_with_sessions_and_rejects_without_overcommit() {
        let mut f = pool_facts();
        f.sessions = 2;
        let p = plan_boot_pool(f).expect("自动池");
        assert_eq!(p.pool_tokens(), 2048, "2 会话 × 1024 ctx");
        assert_eq!(p.pages(), 2048usize.div_ceil(32) + 1, "尾部守页 +1");

        let mut f = pool_facts();
        f.vram_free_bytes = 2 << 30;
        assert!(plan_boot_pool(f).is_err(), "预算不足必须响亮拒");
        f.overcommit = true;
        let p = plan_boot_pool(f).expect("超卖档");
        assert!(p.pool_tokens() < p.pages() * 32);
    }

    #[test]
    fn shared_pages_validate_bounds() {
        let p = plan_boot_pool(pool_facts()).expect("plan");
        assert!(p.validate_shared_pages(p.pages()).is_ok());
        assert!(p.validate_shared_pages(p.pages() + 1).is_err());
        assert!(p.validate_shared_pages(0).is_err());
    }

    #[test]
    fn workspace_plan_derives_blocks_floor_and_cadence() {
        let p = plan_boot_workspace(ws_facts()).expect("ws");
        assert_eq!(p.workspace_pages, 20);
        assert_eq!(p.select_blocks, 20);
        assert_eq!(p.dense_floor, crate::policy::budget::TurnFloor::Pages(20));
        assert_eq!(index_cadence(16), 4);
        let mut f = ws_facts();
        f.dense_floor_mib = Some(2);
        assert_eq!(
            plan_boot_workspace(f).expect("ws").dense_floor,
            crate::policy::budget::TurnFloor::Pages(2)
        );
        let mut f = ws_facts();
        f.workspace_tokens = 64;
        assert!(plan_boot_workspace(f).is_err(), "工作集 < 保底必须拒");
        let mut f = ws_facts();
        f.pool_pages = 2;
        assert!(plan_boot_workspace(f).is_err(), "池下限必须拒");
    }
}
