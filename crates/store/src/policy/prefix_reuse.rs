//! **前缀复用面裁剪/懒回灌判据**（store 唯一产地；2026-12-22 硬边界）。
//!
//! 池余量、命中面 cap 与懒回灌保留窗都属于容量/复用策略，engine 只消费
//! store 给出的判据，不再自行推导。

/// 余量里的**安全边**（页）。很小 —— 它只是给"计划与执行之间的漂移"留的。
pub const RECLAIM_SAFETY_PAGES: usize = 8;

/// **池回收余量（页）—— 单源算式**。
///
/// 懒沉门槛与命中面裁剪必须用同一份算式（旧实现两处各算一套，导致 22.9k
/// prompt 的复用面被白砍到 256 块）。
///
/// `chunk_pages` = `ceil(prefill_chunk / page)`（调用方算好传入，避免两处
/// 对 `div_ceil` 的口径再分家）。
pub fn reclaim_margin(chunk_pages: usize) -> usize {
    chunk_pages.max(1) + RECLAIM_SAFETY_PAGES
}

/// **前缀命中面是否需要按池余量裁剪**（纯函数，单源）。
///
/// `max_hit = cap - reclaim_margin(chunk)` 是给「命中面之外还要新写一个
/// 完整 chunk」留的余量。但 turn 起点分配目标 = **整条 prompt**：
/// 只要 `prompt_pages <= cap`，命中面 + 尾部新写就装得下，不需要裁。
/// 只有 prompt 本身超过池容量（测试小池 / 超卖档）才需要裁剪；超卖档
/// 走懒回灌（`lazy_stage`），同样不适用本余量。
pub fn prefix_hit_needs_cap(
    lazy_stage: bool,
    m_raw: usize,
    max_hit: usize,
    prompt_pages: usize,
    cap: usize,
) -> bool {
    !lazy_stage && m_raw > max_hit && prompt_pages > cap
}

/// **懒回灌待回灌项的下标判据**（纯函数；单源）。
///
/// 命中面里只回灌「起点视图要读的那一批」：`sink 块` ++ `recent 窗`。
/// 上界 `i < m` 不是可选项：复用面 `m` 可能被裁到有快照的边界，尾部不在
/// 本 turn 块表里的块绝不能进回灌清单。
#[inline]
pub fn lazy_pending_keep(i: usize, m: usize, sink_blocks: usize, recent_lo: usize) -> bool {
    i < m && (i < sink_blocks || i >= recent_lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_margin_is_single_source() {
        assert_eq!(reclaim_margin(64), 72);
        assert_eq!(reclaim_margin(0), 1 + RECLAIM_SAFETY_PAGES);
        const _: () = assert!(RECLAIM_SAFETY_PAGES <= 16);
        assert!(!prefix_hit_needs_cap(false, 1009, 984, 1010, 1024));
        assert!(prefix_hit_needs_cap(false, 2000, 984, 3000, 1024));
        assert!(!prefix_hit_needs_cap(true, 2000, 984, 3000, 1024));
        assert!(!prefix_hit_needs_cap(false, 900, 984, 1100, 1024));
    }

    #[test]
    fn lazy_pending_keep_clamps_both_sides() {
        let (m, sink, recent_lo) = (2094usize, 2usize, 2062usize);
        assert!(!lazy_pending_keep(m, m, sink, recent_lo));
        assert!(!lazy_pending_keep(m + 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(m - 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(0, m, sink, recent_lo));
        assert!(!lazy_pending_keep(sink, m, sink, recent_lo));
        assert!(!lazy_pending_keep(recent_lo - 1, m, sink, recent_lo));
        assert!(lazy_pending_keep(recent_lo, m, sink, recent_lo));
        assert!((0..4).all(|i| lazy_pending_keep(i, 4, 2, 0)));
    }
}
