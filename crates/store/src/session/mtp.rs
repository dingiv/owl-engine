//! MTP 草稿链（独立页池 / 物理环）—— `Store` 的从属账房。
//!
//! MTP 链与 target 链几何独立：线性档从自己的 `BlockLeg` 领页；ring 档
//! 只维护 ring 映射表，不向块腿领页、也不归还。把这两个状态收在一个
//! 结构里，`Store` 不再同时持有 `leg_mtp + mtp_ring` 两个裸字段。

use crate::{BlockLeg, StoreResult};

/// MTP 草稿链账房。
pub struct MtpStore {
    /// 线性档的独立页池；ring 档 `slots = 0`，只作为空账存在。
    leg: BlockLeg,
    /// true = 物理环（表由 ring 映射维护，不领/不还块腿页）。
    ring: bool,
}

impl MtpStore {
    /// 装配（唯一入口；`leg` 的几何由 `Store::new` 按档位算好）。
    pub(crate) fn new(leg: BlockLeg, ring: bool) -> Self {
        Self { leg, ring }
    }

    /// 按草稿链需要增长块表（ring 档几何 slots=0，调用方不应走到这里）。
    pub fn ensure_for_len(&mut self, table: &mut Vec<u32>, cover: usize) -> StoreResult<()> {
        self.leg.ensure_for_len(table, cover)
    }

    /// 归还块表；ring 档只清表（页池固定，不归槽）。
    pub fn release_table(&mut self, table: &mut Vec<u32>) -> StoreResult<()> {
        if self.ring {
            table.clear();
            return Ok(());
        }
        self.leg.release_table(table)
    }

    /// 线性档空闲页数（诊断/测试；ring 档恒 0）。
    pub fn free_slots(&self) -> usize {
        self.leg.report().slots_free
    }

    /// 单页 token 数（= 主池页宽；两侧页号空间同尺是 MTP 链复用/压缩行
    /// 同尺的前提，见 `StatePool::mtp_pages == nb_kv` 的装配期硬断）。
    pub fn block_tokens(&self) -> usize {
        self.leg.block_tokens().max(1)
    }

    /// **内容寻址复用 · 借**：一页加引用（失败 = 该页已自由 ⇒ 整条前缀作废）。
    pub fn incref_page(&mut self, slot: u32) -> StoreResult<()> {
        self.leg.incref(slot)
    }

    /// **内容寻址复用 · 还**（缓存条目被替换/丢弃时归还它持有的引用）。
    pub fn decref_page(&mut self, slot: u32) -> StoreResult<()> {
        self.leg.decref(slot)
    }

    /// 页是否仍被持有（0 = 已回自由队列 ⇒ 缓存条目陈旧，不许借）。
    pub fn page_alive(&self, slot: u32) -> bool {
        self.leg.slot_refs(slot) > 0
    }

    /// 是否物理环档（ring 档没有线性链，复用面无意义）。
    pub fn is_ring(&self) -> bool {
        self.ring
    }
}
