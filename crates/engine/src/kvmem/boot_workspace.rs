//! **boot 工作集/准入地板规划**（Phase 1.4：自 Store pool/boot_plan.rs 迁回 engine + kvmem）。
//!
//! 只做请求工作集/选择层/准入地板派生与池下限校验；环境事实由 engine 报入。

use owl_store::{StoreError, StoreResult};
use owl_store::protocol::{TurnFloor};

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
    pub dense_floor: TurnFloor,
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
        TurnFloor::Strict
    } else if let Some(mib) = f.dense_floor_mib {
        let bytes = (mib as usize).saturating_mul(1 << 20);
        TurnFloor::Pages(bytes.div_ceil(page_bytes))
    } else {
        TurnFloor::Pages(ws_pages)
    };
    if let TurnFloor::Pages(n) = dense_floor {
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
    fn workspace_plan_derives_blocks_floor_and_cadence() {
        let p = plan_boot_workspace(ws_facts()).expect("ws");
        assert_eq!(p.workspace_pages, 20);
        assert_eq!(p.select_blocks, 20);
        assert_eq!(p.dense_floor, TurnFloor::Pages(20));
        assert_eq!(index_cadence(16), 4);
        let mut f = ws_facts();
        f.dense_floor_mib = Some(2);
        assert_eq!(
            plan_boot_workspace(f).expect("ws").dense_floor,
            TurnFloor::Pages(2)
        );
        let mut f = ws_facts();
        f.workspace_tokens = 64;
        assert!(plan_boot_workspace(f).is_err(), "工作集 < 保底必须拒");
        let mut f = ws_facts();
        f.pool_pages = 2;
        assert!(plan_boot_workspace(f).is_err(), "池下限必须拒");
    }
}
