//! **图像 leave-gap 的纯布局面 + 复用估算**。
//!
//! `TextDelete` / `GapPageLayout` / `GapRestore` / `layout_multi_delete` 原先住在
//! `owl-engine::img_evict`；因为它们只做 token/页号的纯算术、且 store 的准入
//! 与保护面必须对「删图轮到底能复用哪些旧页」用**同一把尺子**，所以下沉到这里。
//! engine 侧 `img_evict` 原路径做 re-export，行为不变。
//!
//! 附加的 [`Store::leave_gap_reuse_plan`] 只读会话账/块账/快照账，返回：
//! - 真会复用的旧页哈希（保护面只保护这些，不再整条旧链全保护）；
//! - 其中设备驻留的 token 数（准入 `resident_cached` 扣减；否则旧链和新链
//!   双算会把池判成 `hardware_capacity`）；
//! - 恢复点快照键（保护面需要一并保住）。

use super::super::*;

/// 删除识别命中：要删的是**哪一段**（文本坐标）以及它在 padded 序列里的区间。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextDelete {
    /// padded 删除区间 `[a, b)`（整页；`new[..a] == old[..a]` 由重建保证）
    pub a: usize,
    /// padded 删除终点（不含）
    pub b: usize,
    /// 文本坐标的删除起点（诊断/日志）
    pub text_a: usize,
    /// 文本坐标的删除终点（诊断/日志）
    pub text_b: usize,
}

/// **多段 leave-gap 的页映射**（2026-11-13）。
///
/// 删除计划编译成显式页表，后续 hash/table/release/snapshot 都只读这一份，
/// 不再各自用 `survivors/common_pages/used_len` 反推坐标。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GapPageLayout {
    /// 新序列前 `used_pages` 页对应的旧页号（升序、无重复）。
    pub survivors: Vec<usize>,
    /// 新链第一个**需要重算身份**的页 = 第一段删除的页号。
    pub first_changed_page: usize,
    /// 按 token 公共前缀得到的安全复用上限（页）。
    pub target_pages: usize,
    /// 实际复用页数（再受 GDN 快照边界约束）。
    pub used_pages: usize,
    /// GDN 恢复点：旧尾快照，或某个旧边界上的快照。
    pub restore: GapRestore,
}

/// 多段删除后的 GDN 恢复来源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GapRestore {
    /// 旧链末尾的 Dense 尾锚点（仅当全部幸存页都保留）。
    TailSnapshot,
    /// 旧链某个边界上的快照（含被删页内的边界也可：GDN 态包含“删掉的记忆”）。
    OldBoundary(usize),
}

impl GapPageLayout {
    /// **编译多段删除计划**（对象入口；转调同模块纯函数）。
    pub fn multi_delete(
        old_blocks: usize,
        page: usize,
        ranges: &[TextDelete],
        common_tokens: usize,
        snap_pages: &[usize],
        tail_snap: bool,
    ) -> Result<Option<GapPageLayout>, String> {
        layout_multi_delete(
            old_blocks,
            page,
            ranges,
            common_tokens,
            snap_pages,
            tail_snap,
        )
    }

    /// 新链身份可从旧链直接沿用的页数。
    pub fn hash_prefix_pages(&self) -> usize {
        self.used_pages.min(self.first_changed_page)
    }

    /// 需要按新 prompt 重算身份的页区间。
    pub fn hash_recompute_pages(&self) -> std::ops::Range<usize> {
        let from = self.hash_prefix_pages();
        from..self.used_pages
    }
}

/// **编译多段删除计划**（纯函数，无设备/无 store）。
///
/// `snap_pages` = 旧链上有快照的边界页号（升序）；`tail_snap` = 旧链末尾
/// 是否有 Dense 尾锚点。返回 `None` = 没有可用恢复点（调用方退回普通复用/重建）。
///
/// 关键约束：
/// - `used_pages` 永远不超过 `target_pages`（token 公共前缀）；
/// - 尾快照**只在全部幸存页都保留时**可用；否则 GDN 态会包含缓存面之外的 token；
/// - 其余快照按“覆盖的幸存页数”截断 `used_pages`，绝不让恢复点越过缓存面。
pub fn layout_multi_delete(
    old_blocks: usize,
    page: usize,
    ranges: &[TextDelete],
    common_tokens: usize,
    snap_pages: &[usize],
    tail_snap: bool,
) -> Result<Option<GapPageLayout>, String> {
    if page == 0 || old_blocks == 0 || ranges.is_empty() {
        return Ok(None);
    }
    let old_len = old_blocks
        .checked_mul(page)
        .ok_or_else(|| "layout_multi_delete: old_blocks×page 溢出".to_string())?;
    let mut cursor = 0usize;
    for r in ranges {
        if r.a >= r.b || r.a % page != 0 || r.b % page != 0 || r.b > old_len {
            return Err(format!(
                "layout_multi_delete: 删除区间 [{},{}) 非整页/越界(old={old_len}, page={page})",
                r.a, r.b
            ));
        }
        if r.a < cursor {
            return Err(format!(
                "layout_multi_delete: 删除区间 [{},{}) 重叠/未升序(cursor={cursor})",
                r.a, r.b
            ));
        }
        cursor = r.b;
    }
    let deleted: Vec<(usize, usize)> = ranges.iter().map(|r| (r.a / page, r.b / page)).collect();
    let mut survivors = Vec::with_capacity(old_blocks);
    let mut d = 0usize;
    for b in 0..old_blocks {
        while d < deleted.len() && deleted[d].1 <= b {
            d += 1;
        }
        if d < deleted.len() && deleted[d].0 <= b && b < deleted[d].1 {
            continue;
        }
        survivors.push(b);
    }
    if survivors.is_empty() {
        return Ok(None);
    }
    let target_pages = survivors.len().min(common_tokens / page);
    if target_pages == 0 {
        return Ok(None);
    }
    let first_changed_page = deleted[0].0;

    // 尾快照代表“旧链全部幸存页 + 旧生成尾”。只有**最后一个旧页仍幸存**时才
    // 对齐：若尾部页被删，尾快照的 GDN 态包含新 prefix 之外的已删 token。
    if tail_snap && target_pages == survivors.len() && survivors.last() == Some(&(old_blocks - 1)) {
        return Ok(Some(GapPageLayout {
            survivors,
            first_changed_page,
            target_pages,
            used_pages: target_pages,
            restore: GapRestore::TailSnapshot,
        }));
    }

    // 非尾快照必须是**幸存页**上的边界：落到被删页 = GDN 态包含新 prefix
    // 之外的 token（即使它后面没有幸存页，也已经“算过头”）。
    //
    // **例外：删除起点本身**（2026-12-01）。边界 `first_changed_page` 的
    // GDN 态只覆盖它**之前**的页（新 prefix 的首段），不含被删图片；它虽然
    // 不是幸存页，但正是“删点前的完整前缀”。702b 把图前锚点从图片起点
    // 改成前一页后，图片恰好从页边界开始时（首图在 32/0 页）前一页被
    // `a > 0` 过滤 ⇒ 整个会话没有任何可用恢复点，删除永远不吸收。这里
    // 重新承认删除起点边界；图前锚点同时保留起点与前一页。
    let mut best: Option<(usize, usize)> = None; // (覆盖幸存页数, 旧页号)
    if first_changed_page > 0
        && target_pages >= first_changed_page
        && snap_pages.binary_search(&first_changed_page).is_ok()
    {
        best = Some((first_changed_page, first_changed_page));
    }
    for (idx, &p) in survivors.iter().enumerate().take(target_pages) {
        if snap_pages.binary_search(&p).is_ok() {
            let cand = idx + 1;
            if best.is_none_or(|(used, _)| cand > used) {
                best = Some((cand, p));
            }
        }
    }
    let Some((used_pages, old_page)) = best else {
        return Ok(None);
    };
    Ok(Some(GapPageLayout {
        survivors,
        first_changed_page,
        target_pages,
        used_pages,
        restore: GapRestore::OldBoundary(old_page),
    }))
}

/// leave-gap 删图轮的唯一计划结果（准入/保护/engine 执行共用同一套判据）。
#[derive(Clone, Debug)]
pub struct LeaveGapReusePlan {
    /// 页映射（幸存页、复用页数、恢复点）。
    pub layout: GapPageLayout,
    /// 旧链完整块数。
    pub old_blocks: usize,
    /// 删除后幸存页 token 与新 prompt 的公共前缀长度。
    pub common: usize,
    /// 旧链上有快照的边界页号（升序）。
    pub snap_pages: Vec<usize>,
    /// 旧尾锚点键（无 tail 时退到旧链最后一块身份）。
    pub tail_key: Option<SnapKey>,
    /// 尾锚点当前是否物理在场。
    pub tail_usable: bool,
    /// 本会话实际会复用的旧页哈希（保护面只保护这些）。
    pub hashes: Vec<ChainHash>,
    /// 可复用 token 数（用于 cached 估算/预算夹紧）。
    pub cached_tokens: usize,
    /// 其中**设备已驻留**的 token 数（准入 `resident_cached`）。
    pub resident_cached: usize,
    /// GDN 恢复点旧快照键（保护面需要保住它）。
    pub restore_snap: Option<SnapKey>,
}

impl Store {
    /// store 视角的「快照物理在场」（设备层的槽归属由 engine 保证；这里按
    /// 层账 + 宿主/盘内容判定；缺失就是不可用，不猜）。
    fn leave_gap_snap_present(&self, key: SnapKey) -> bool {
        match self.core.snapshot.state.locate(key) {
            Some(Tier::Gpu) => true,
            Some(Tier::Host) => self.snap_host_contains(key),
            Some(Tier::Disk) => self.snap_disk_contains(key),
            None => false,
        }
    }

    /// **删图轮留坑（leave-gap）计划**：store 出唯一页映射/复用面，
    /// engine 只按计划执行 I/O。
    ///
    /// `snap_present` = 快照物理在场判据（engine 侧会额外核对设备槽归属）；
    /// store 内部准入/保护路径传层账在场判据。
    pub fn plan_leave_gap_reuse(
        &self,
        session: u64,
        prompt_ids: &[u32],
        ranges: &[TextDelete],
        page: usize,
        snap_present: impl Fn(SnapKey) -> bool,
    ) -> Option<LeaveGapReusePlan> {
        if page == 0 || ranges.is_empty() {
            return None;
        }
        let s = self.sessions.get(session)?;
        // 可复用的旧页只到 `block_hashes`（链身份只在前缀 prefill 边界推进；
        // 生成尾跨页后 `tokens` 会比 hash 账多出整页，旧实现直接整条拒绝
        // leave-gap）。删点落在未 hash 尾页内仍由下方 `r.b > old_len` 拒绝。
        let old_blocks = s.block_hashes.len().min(s.tokens.len() / page);
        if old_blocks == 0 {
            return None;
        }
        let old_len = old_blocks.checked_mul(page)?;
        let mut prev_end = 0usize;
        for r in ranges {
            if r.a >= r.b || r.a % page != 0 || r.b % page != 0 || r.b > old_len || r.a < prev_end {
                return None;
            }
            prev_end = r.b;
        }
        if ranges
            .windows(2)
            .any(|w| w[0].text_a >= w[1].text_a || w[0].text_b > w[1].text_a)
        {
            return None;
        }
        let first = ranges.first()?;
        if first.a > prompt_ids.len() || s.tokens[..first.a] != prompt_ids[..first.a] {
            return None;
        }
        // 旧链每个块必须有载体（engine full_chain_slots 同判据：Unknown ⇒ 整条不吸收）。
        let mut snap_pages = Vec::new();
        for b in 0..old_blocks {
            let h = s.block_hashes[b];
            if self.carrier_of(h).is_err() {
                return None;
            }
            if snap_present(SnapKey::at_boundary(h)) {
                snap_pages.push(b);
            }
        }
        let tail_key = s
            .tail_snap
            .or_else(|| Some(SnapKey::at_boundary(s.block_hashes[old_blocks - 1])));
        let tail_usable = tail_key.is_some_and(&snap_present);

        // 删除后幸存页 token 与新 prompt 的公共前缀（不物化 survivor）。
        let mut common = 0usize;
        let mut prompt_pos = 0usize;
        for b in 0..old_blocks {
            if ranges.iter().any(|r| r.a / page <= b && b < r.b / page) {
                continue;
            }
            if prompt_pos >= prompt_ids.len() {
                break;
            }
            let lo = b * page;
            let mut k = 0usize;
            while k < page
                && prompt_pos + k < prompt_ids.len()
                && s.tokens[lo + k] == prompt_ids[prompt_pos + k]
            {
                k += 1;
            }
            common += k;
            prompt_pos += k;
            if k < page {
                break;
            }
        }
        let layout =
            match layout_multi_delete(old_blocks, page, ranges, common, &snap_pages, tail_usable) {
                Ok(Some(l)) => l,
                _ => return None,
            };
        let used = layout.used_pages.min(layout.survivors.len());
        if used == 0 {
            return None;
        }
        let reusable_old = &layout.survivors[..used];
        let mut hashes = Vec::with_capacity(used);
        let mut resident_pages = 0usize;
        for &old_idx in reusable_old {
            let h = s.block_hashes[old_idx];
            hashes.push(h);
            if matches!(self.carrier_of(h), Ok(Carrier::Device(_))) {
                resident_pages += 1;
            }
        }
        let resident_cached = resident_pages
            .saturating_mul(page)
            .min(prompt_ids.len())
            .min(s.tokens.len());
        let cached_tokens = used.saturating_mul(page).min(prompt_ids.len());
        let restore_snap = match layout.restore {
            GapRestore::TailSnapshot => tail_key,
            GapRestore::OldBoundary(old_page) => s
                .block_hashes
                .get(old_page)
                .copied()
                .map(SnapKey::at_boundary),
        };
        Some(LeaveGapReusePlan {
            layout,
            old_blocks,
            common,
            snap_pages,
            tail_key,
            tail_usable,
            hashes,
            cached_tokens,
            resident_cached,
            restore_snap,
        })
    }

    /// **删图轮留坑（leave-gap）复用估算**（store 内部路径：按层账判定快照在场）。
    pub(crate) fn leave_gap_reuse_plan(
        &self,
        session: u64,
        prompt_ids: &[u32],
        ranges: &[TextDelete],
        page: usize,
    ) -> Option<LeaveGapReusePlan> {
        self.plan_leave_gap_reuse(session, prompt_ids, ranges, page, |k| {
            self.leave_gap_snap_present(k)
        })
    }
}
