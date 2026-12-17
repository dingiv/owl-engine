//! **MTP 链页表**（`mtp_blocks` 草稿池 + ring 策略）—— MTP 自己的代码（M2.5）。
//!
//! 为什么在 `draft/mtp/`：链页表是**两条 MTP 族**（27B `MtpPredictor` 与 Qwen4
//! 内建 MTP）共用的同一张 `mtp_blocks` 池账，语义上属于 MTP，不属于共享层。
//! 草稿塔族有自己的环窗口（`draft_ring`），**不走这里**。
//!
//! 页面语义（搬家前原注，勿改）：`ring.table(pages)` 的值是**物理环页号**；
//! 调用方仍按绝对位置 `bt[p/page] * page + p%page` 取 slot，所以写核/读核
//! 不需要第二套地址语义。ring 档不再调用 `ensure_for_len`，也不向 `mtp_blocks` 归还。

use owl_iface::contract::DeviceClient;

use crate::exec::mtp_ring::MtpRingPlan;
use crate::running::Engine;
use crate::session::Store;
use crate::Result;

/// **MTP 链页表**：线性档向 `mtp_blocks` 领页；ring 档只生成固定容量映射表。
pub(crate) fn table_for_session(
    bank: &mut Store,
    ring: Option<MtpRingPlan>,
    page: usize,
    sid: u64,
    cover: usize,
) -> Result<Vec<u32>> {
    if let Some(ring) = ring {
        let pages = cover.div_ceil(page.max(1));
        let table = ring.table(pages);
        bank.commit_mtp_table(sid, table.clone())?;
        Ok(table)
    } else {
        // MTP 块账房 cache=Off ⇒ 纯分配；长度由 generation_target 配对覆盖。
        bank.ensure_mtp_for_len(sid, cover)
    }
}

/// **本会话的链页表副本**（eager propose 路用 `from_host` 表，图不烘焙这条链）。
pub(crate) fn chain_bt<D: DeviceClient>(eng: &mut Engine<D>, cover: usize) -> Result<Vec<u32>> {
    let sid = eng.ingress.active_turn()?.session_id;
    table_for_session(
        &mut eng.memory.bank,
        eng.device.dev.spec_rt.mtp_ring(),
        eng.device.page(),
        sid,
        cover,
    )
}
