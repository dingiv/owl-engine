//! **Boot 池容量规划**（2026-12-22 硬边界）：engine 只报机器/模型/配置事实，
//! store 决定池容量、页数、SWA 页数与是否可服务；engine 只按返回计划做物理分配。

use crate::policy::budget::{
    PoolCapInputs, PoolFixedInputs, PoolFixedTerms, PoolTokenTerms, pool_cap_tokens,
};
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

/// **自动池容量（并发感知；唯一产地）**。
///
/// 语义（`sessions = max_batch`）：
/// - `sessions == 1`：池 = 单会话 ctx（逐字节旧行为；不扣瞬态）；
/// - `sessions > 1`：池 = `min(cap − transient, seq × sessions)`；瞬态余量给
///   prefill activation / 图 warmup / 内核惰性保留；
/// - `seq > cap`：仅超卖档允许，池 = `cap − transient`（其余链块下沉）。
///
/// 返回 `(pool_tokens, overcommit_path)`。`Err` = 非超卖档连单请求都装不下
/// （boot 应当响亮拒，不许静默缩 ctx）。
pub(crate) fn auto_pool_tokens(
    seq_tokens: usize,
    sessions: usize,
    cap_tokens: usize,
    per_tok_bytes: usize,
    transient_mb: u64,
    overcommit: bool,
) -> std::result::Result<(usize, bool), String> {
    let sessions = sessions.max(1);
    let per_tok = per_tok_bytes.max(1);
    let transient_tok = (((transient_mb as usize) << 20) / per_tok).max(1);
    if seq_tokens > cap_tokens {
        if !overcommit {
            return Err(format!(
                "[store] 自动池装不下本档:max_context_length={}(+页对齐) > 预算可服务上限 ctx_max={}。\
                 本档 per_tok={}B。修法:降 [runtime].max_context_length、降 per_tok\
                 (池 fp8 / 减草稿池)、或开 [kvmem] 超卖(select_decode+select_partial+pool_overcommit)。",
                seq_tokens, cap_tokens, per_tok_bytes
            ));
        }
        return Ok((cap_tokens.saturating_sub(transient_tok).max(1), true));
    }
    if sessions == 1 {
        // **单会话同样要留瞬态**（2026-11-16）：以前直接返回 seq，池把
        // cap 里属于 prefill 工作区的那一段也吃了 ⇒ 运行期 free 卡在
        // reserve 上、工作区被拒发。现在与多会话同式：usable = cap − transient。
        let usable = cap_tokens.saturating_sub(transient_tok);
        if seq_tokens > usable {
            if !overcommit {
                return Err(format!(
                    "[store] 自动池装不下单请求:max_context_length={} > cap−瞬态={} (cap={} / 瞬态 {} MiB = {} tok)。\
                     修法:降 max_context_length、降 prefill_chunk、或开 [kvmem] 超卖。",
                    seq_tokens, usable, cap_tokens, transient_mb, transient_tok
                ));
            }
            return Ok((usable.max(1), true));
        }
        return Ok((seq_tokens, false));
    }
    let usable = cap_tokens.saturating_sub(transient_tok);
    let target = seq_tokens.saturating_mul(sessions);
    let pool = target.min(usable).max(1);
    if pool < seq_tokens && !overcommit {
        return Err(format!(
            "[store] 并发自动池装不下单请求:max_context_length={} > cap−瞬态={} \
             (cap={} / 瞬态 {} MiB = {} tok)。修法:降 max_context_length、\
             降 `prefill_chunk`、或开 [kvmem] 超卖。",
            seq_tokens, usable, cap_tokens, transient_mb, transient_tok
        ));
    }
    Ok((pool, false))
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
}
