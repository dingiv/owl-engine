//! **DFlash2 草稿 ring 运行态**（§10.18；2026-11-30 从严 `Engine`
//! 收户）。
//!
//! 本户装 **草稿 ring 的沿用判定账**（`DraftRuntime`）与 **turn 域连续覆盖
//! 区间**（`DraftCover`）。两者生命周期不同：
//! - `DraftRuntime` 跨 turn：标签记录上一轮写下的 `[lo, upto)` token 原文；
//! - `DraftCover` 随 turn：prefill/encode 热路径每次写都扩区间，收尾交给
//!   `DraftRuntime::seal`。
//!
//! 为什么拆开：ring 标签是引擎级状态，覆盖区间是设备侧（`RankDev`）逐写
//! 推进的热账；同屋会让 RankDev 的设备方法反向依赖引擎级账。分开后
//! `seal` 仍是唯一收口点（`min(fed)` 在 `DraftRuntime::seal` 内做）。
//!
//! 纯 host，零设备 I/O；行数 = `gdn_slots`。

/// 一行草稿 ring 的「内容标签」：**这段草稿 KV 覆盖的是哪段 token**。
#[derive(Clone)]
struct DraftRingTag {
    /// 收尾那次 `claim` 拿到的写权代号
    gen: u64,
    /// 覆盖区间 `[lo, upto)`（ring 只装得下最近 `draft_ring_slots` 位 ⇒ lo 是
    /// 被环回挤掉的位置；`[0, lo)` 本来就不在 ring 里、也在草稿窗口之外）
    lo: usize,
    upto: usize,
    /// 该区间的 token 原文（**逐 token 比**，不用哈希 —— 最多 4128 个 u32）
    toks: Vec<u32>,
}

impl DraftRingTag {
    /// 新 turn 的 `[lo, cached)` 是否与本标签**逐 token 同源**，且覆盖了草稿
    /// 当前可见的整个滑窗。
    ///
    /// 只比 token 不够：ring 是环形槽，上一轮生成可能把 prompt 的窗口头挤掉；
    /// 此时 `[lo, cached)` 仍然同源，但 `[cached-window, lo)` 已经是别的绝对位置。
    /// 草稿 propose 会读这半个窗口 ⇒ drafts/AL 随历史漂移。
    fn covers(&self, prompt: &[u32], cached: usize) -> bool {
        if cached < self.lo || cached > self.upto || prompt.len() < cached {
            return false;
        }
        let canonical_lo = cached.saturating_sub(owl_models::layers::dflash2::DRAFT_SLIDING_WINDOW);
        if self.lo > canonical_lo {
            return false;
        }
        let n = cached - self.lo;
        n <= self.toks.len() && self.toks[..n] == prompt[self.lo..cached]
    }
}

/// **草稿 ring 的沿用判定账**（2026-11-27 §10.18）。
///
/// 背景：DFlash2 草稿 KV 是 per-ring、**turn 域**的（不随前缀缓存落盘/进快照）。
/// 前缀命中时只剩两条路：**清零**（安全，但草稿丢了前缀上下文 ⇒ 复制类
/// workload 实测 AL 6.85→4.48 / decode 250→170 t/s）或**沿用上一轮留下的 ring**。
///
/// 沿用的正确性靠三条，缺一不可：
/// ① **内容同源**：ring 里 `[lo, cached)` 那段 token 与本轮 prompt 的同一区间
///    **逐 token 相等**（草稿 K 带绝对 rope，位置不同就不可复用；区间是绝对
///    位置，天然把位置钉住）。
/// ② **窗口完整**：`lo <= cached - sliding_window`，即草稿当前可见的整个
///    滑窗都在 ring 的连续覆盖里；只有 token 同源但缺窗口头 ⇒ 清零。
/// ③ **没被别的 turn 动过**：`gen` = 行的写权代号，每次 turn 起点 +1；标签记的
///    是写下它的那次代号，不等 ⇒ 期间有别的 turn 用过这一行 ⇒ 一律清零。
#[derive(Default)]
struct DraftRingLedger {
    gen: Vec<u64>,
    tag: Vec<Option<DraftRingTag>>,
}

impl DraftRingLedger {
    fn new(rows: usize) -> Self {
        Self {
            gen: vec![0; rows.max(1)],
            tag: vec![None; rows.max(1)],
        }
    }

    /// 本 turn 取得 `row` 的写权，并回答「能否沿用上一轮留下的草稿 KV」。
    /// `Some((lo, upto))` = 可沿用（`[lo, cached)` 逐 token 同源，且覆盖完整
    /// 滑窗；ring 连续覆盖到 `upto`）。
    fn claim(
        &mut self,
        row: usize,
        prompt: &[u32],
        cached: usize,
        trace: bool,
    ) -> Option<(usize, usize)> {
        let gen = *self.gen.get(row)?;
        let tag = self.tag.get(row).cloned().flatten();
        let reuse = match &tag {
            Some(t) if t.gen == gen && cached > 0 && t.covers(prompt, cached) => {
                Some((t.lo, t.upto))
            }
            _ => None,
        };
        if trace && reuse.is_none() {
            let why = match tag {
                None => "无标签".to_string(),
                Some(t) if t.gen != gen => format!("写权代号不符(tag={} 现={gen})", t.gen),
                Some(_) if cached == 0 => "cached=0".to_string(),
                Some(t) if cached < t.lo => format!("cached={cached} < lo={}", t.lo),
                Some(t) if cached > t.upto => format!("cached={cached} > 覆盖={}", t.upto),
                Some(_) if prompt.len() < cached => "prompt 太短".to_string(),
                Some(t)
                    if t.lo
                        > cached
                            .saturating_sub(owl_models::layers::dflash2::DRAFT_SLIDING_WINDOW) =>
                {
                    format!(
                        "缺窗口头(lo={} canonical={})",
                        t.lo,
                        cached.saturating_sub(owl_models::layers::dflash2::DRAFT_SLIDING_WINDOW)
                    )
                }
                Some(t) => format!("token 不符(lo={} 长度={})", t.lo, t.toks.len()),
            };
            owl_shared::log_info!("spec-diag", "草稿 ring 不可沿用:slot={row} {why}");
        }
        self.tag[row] = None;
        self.gen[row] = gen.wrapping_add(1);
        reuse
    }

    /// 冷 turn（无前缀命中）：只取得写权、作废这一行上的旧标签。
    fn claim_cold(&mut self, row: usize) {
        if let Some(g) = self.gen.get_mut(row) {
            *g = g.wrapping_add(1);
        }
        if let Some(t) = self.tag.get_mut(row) {
            *t = None;
        }
    }

    /// turn 正常收尾：登记本 turn 在 `row` 上留下的连续覆盖（`fed` = prompt++out）。
    fn seal(
        &mut self,
        row: usize,
        prompt: &[u32],
        out: &[u32],
        lo: usize,
        upto: usize,
        ring_slots: usize,
    ) {
        let Some(gen) = self.gen.get(row).copied() else {
            return;
        };
        let fed = prompt.len() + out.len();
        // 只保留 `fed` 以内、且 ring 装得下的尾段
        let upto = upto.min(fed);
        let lo = lo.max(upto.saturating_sub(ring_slots.max(1)));
        if upto <= lo {
            self.tag[row] = None;
            return;
        }
        let mut toks = Vec::with_capacity(upto - lo);
        for p in lo..upto {
            toks.push(if p < prompt.len() {
                prompt[p]
            } else {
                out[p - prompt.len()]
            });
        }
        self.tag[row] = Some(DraftRingTag {
            gen,
            lo,
            upto,
            toks,
        });
    }

    /// turn 异常收尾（弃置/中断）：ring 内容不再可信。
    fn invalidate(&mut self, row: usize) {
        if let Some(t) = self.tag.get_mut(row) {
            *t = None;
        }
    }
}

/// 草稿 ring 覆盖区间的**唯一扩区间规则**（§10.18）：只有与前一区间相邻
/// （或首次）的写才扩；**跳开的写不扩** —— 那是洞，洞里是别的 turn 的残留
/// （降级档 `decode.sync` 8 步一跳就靠这条把洞挡在区间之外）。
/// `lo > upto` = 空集。纯 host，零设备 I/O。
pub(crate) fn draft_cover_extend(lo: &mut usize, upto: &mut usize, start: usize, len: usize) {
    let end = start + len;
    if *lo > *upto {
        *lo = start;
        *upto = end;
    } else if start <= *upto && end >= *lo {
        *lo = (*lo).min(start);
        *upto = (*upto).max(end);
    }
}

/// **草稿 ring 运行态**（引擎级；跨 turn 存活）。
///
/// 字段私有；调用方只表达 turn 生命周期的三个动作：
/// `begin`（claim + 覆盖区间重置）→ `extend`（每次写扩区间）→
/// `seal`/`invalidate`（收尾）。不再把 `lo/upto` 挂在 `RankDev` 上，
/// 也不再让 exec 直接改账。
pub(crate) struct DraftRuntime {
    ring: DraftRingLedger,
}

impl DraftRuntime {
    pub(crate) fn new(rows: usize) -> Self {
        Self {
            ring: DraftRingLedger::new(rows),
        }
    }

    /// turn 起点：取得行写权。
    ///
    /// 返回 `Some((lo, upto))` = 可沿用上一轮草稿 KV；`None` = 已清零。
    /// 覆盖区间由调用方交给 [`DraftCover::reset`]。
    pub(crate) fn begin(
        &mut self,
        row: usize,
        prompt: &[u32],
        cached: usize,
        reset_gdn: bool,
        trace: bool,
    ) -> Option<(usize, usize)> {
        if reset_gdn {
            self.ring.claim_cold(row);
            None
        } else {
            self.ring.claim(row, prompt, cached, trace)
        }
    }

    /// turn 正常收尾：把连续覆盖登记成下一轮可沿用的内容标签。
        // 结构性豁免：参数就是 seal 的调用面，拆结构体会在热路径多一层装箱。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seal(
        &mut self,
        row: usize,
        prompt: &[u32],
        out: &[u32],
        lo: usize,
        upto: usize,
        fed: usize,
        ring_slots: usize,
    ) {
        self.ring
            .seal(row, prompt, out, lo, upto.min(fed), ring_slots);
    }

    /// turn 异常收尾：ring 内容不再可信。
    pub(crate) fn invalidate(&mut self, row: usize) {
        self.ring.invalidate(row);
    }
}

/// **本 turn 的连续覆盖区间**（纯 host；每 rank 一份，读方只读 rank0）。
///
/// 与 [`DraftRuntime`] 分开：ring 标签账是引擎级、跨 turn 的；覆盖区间是
/// turn 域、在设备侧 prefill/encode 热路径上逐写推进。两者同屋会让
/// `RankDev` 的设备方法反向依赖引擎级 ring 账；分开后各自由最近的调用点
/// 更新，收尾时再交给 [`DraftRuntime::seal`]。
#[derive(Clone, Copy, Debug)]
pub(crate) struct DraftCover {
    lo: usize,
    upto: usize,
}

impl Default for DraftCover {
    fn default() -> Self {
        Self {
            lo: usize::MAX,
            upto: 0,
        }
    }
}

impl DraftCover {
    /// turn 起点：沿用区间或空集（空集 = `lo > upto`，首个写会重置）。
    pub(crate) fn reset(&mut self, reuse: Option<(usize, usize)>) {
        let (lo, upto) = reuse.unwrap_or((usize::MAX, 0));
        self.lo = lo;
        self.upto = upto;
    }

    /// 本 turn 的一次连续写：只有相邻（或首次）才扩区间。
    pub(crate) fn extend(&mut self, start: usize, len: usize) {
        draft_cover_extend(&mut self.lo, &mut self.upto, start, len);
    }

    /// 当前连续覆盖区间 `[lo, upto)`。
    pub(crate) fn cover(&self) -> (usize, usize) {
        (self.lo, self.upto)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一次「冷 turn → 收尾」的便捷封装：prompt = ids[..n_prompt]，其余是生成。
    fn seal_after_cold(
        led: &mut DraftRingLedger,
        row: usize,
        ids: &[u32],
        n_prompt: usize,
        lo: usize,
        upto: usize,
        ring_slots: usize,
    ) {
        led.claim_cold(row);
        led.seal(
            row,
            &ids[..n_prompt],
            &ids[n_prompt..],
            lo,
            upto,
            ring_slots,
        );
    }

    /// 覆盖区间规则：相邻才扩，跳开的写（降级档同步的洞）**不许**算进区间。
    #[test]
    fn cover_interval_never_spans_holes() {
        let mut c = DraftCover::default();
        c.extend(0, 72); // prefill 全段
        assert_eq!(c.cover(), (0, 72));
        // 正常 spec 轮：紧接其后 ⇒ 扩
        c.extend(72, 8);
        assert_eq!(c.cover(), (0, 80));
        // 降级档 8 步一跳：pos=88 与前段 [..80) 之间有洞 ⇒ 不扩
        c.extend(88, 1);
        assert_eq!(c.cover(), (0, 80), "洞里的行不属于本 turn，绝不能算已覆盖");
        // 洞被后续连续写补上 ⇒ 才可继续扩
        c.extend(80, 8);
        assert_eq!(c.cover(), (0, 88));
    }

    /// 首次写可以**不从 0 起**（清零档只 encode 了 `[cached, prompt)`）。
    #[test]
    fn cover_interval_starts_at_first_write() {
        let mut c = DraftCover::default();
        c.extend(64, 8);
        assert_eq!(c.cover(), (64, 72));
        // 往回邻接 ⇒ 下界跟着降
        c.extend(32, 32);
        assert_eq!(c.cover(), (32, 72));
    }

    /// 命中的正路：同源 token + `cached <= upto` ⇒ 沿用，并返回区间。
    #[test]
    fn claim_reuses_when_prefix_matches() {
        let mut led = DraftRingLedger::new(2);
        let ids: Vec<u32> = (0..100).collect();
        // prompt 72 位 + 生成 28 位 = fed 100；连续覆盖到 100
        seal_after_cold(&mut led, 0, &ids, 72, 0, 100, 2080);
        assert_eq!(
            led.claim(0, &ids[..72], 64, false),
            Some((0, 100)),
            "同源 ⇒ 沿用"
        );
        // 标签被这一次 claim 消费掉（同一行同一 turn 只判一次）
        assert_eq!(led.claim(0, &ids[..72], 64, false), None);
    }

    /// 判据的否定面：token 不同 / cached 超出覆盖 / 被别的 turn 动过 / 弃置。
    ///
    /// ⚠️ `cached` 永远 ≤ prompt 长度（引擎不变量）；这里只造**可能出现的**输入。
    #[test]
    fn claim_rejects_mismatch_and_foreign_write() {
        let mut led = DraftRingLedger::new(2);
        let ids: Vec<u32> = (0..100).collect();

        // ① token 不同（第 63 位不一致）
        seal_after_cold(&mut led, 0, &ids, 72, 0, 100, 2080);
        let mut bad = ids[..72].to_vec();
        bad[63] = 999;
        assert_eq!(led.claim(0, &bad, 64, false), None, "内容不同必须清零");

        // ② cached 超出覆盖上界（覆盖只到 60）
        seal_after_cold(&mut led, 0, &ids, 72, 0, 60, 2080);
        assert_eq!(
            led.claim(0, &ids[..72], 64, false),
            None,
            "cached>upto 必须清零"
        );

        // ③ cached == upto 是边界正例
        seal_after_cold(&mut led, 0, &ids, 72, 0, 64, 2080);
        assert_eq!(
            led.claim(0, &ids[..72], 64, false),
            Some((0, 64)),
            "cached==upto 可用"
        );

        // ④ 期间别的 turn 用过这一行（写权代号变了）
        seal_after_cold(&mut led, 0, &ids, 72, 0, 100, 2080);
        led.claim_cold(0);
        assert_eq!(
            led.claim(0, &ids[..72], 64, false),
            None,
            "写权代号不符必须清零"
        );

        // ⑤ 异常收尾（弃置）后不可沿用
        seal_after_cold(&mut led, 0, &ids, 72, 0, 100, 2080);
        led.invalidate(0);
        assert_eq!(
            led.claim(0, &ids[..72], 64, false),
            None,
            "弃置过的行必须清零"
        );
    }

    /// 区间被 ring 容量截尾：只保留装得下的尾段，且不被 `fed` 撑破。
    #[test]
    fn seal_clips_to_ring_and_fed() {
        let mut led = DraftRingLedger::new(1);
        let ids: Vec<u32> = (0..300).collect();
        // prompt 300 位、无生成；ring 只装 128 位、区间声明到 500（> fed=300）
        // ⇒ 应落 [172, 300)（头 172 位被环回挤掉，它们也在草稿窗口之外）
        seal_after_cold(&mut led, 0, &ids, 300, 0, 500, 128);
        let tag = led.tag[0].as_ref().expect("seal 后必须有标签");
        assert_eq!(
            (tag.lo, tag.upto),
            (172, 300),
            "upto 截到 fed，lo 按 ring 容量截头"
        );
        // cached 落在被截掉的头部（< lo）⇒ 不可沿用
        seal_after_cold(&mut led, 0, &ids, 300, 0, 300, 128);
        assert_eq!(led.claim(0, &ids, 100, false), None, "lo 以下无内容可用");
    }

    /// **canonical 窗口门**：ring 必须覆盖 `[cached-window, cached)`。
    /// 只有 `[lo, cached)` 同源、但窗口头被上一轮输出挤掉 ⇒ 不许沿用。
    #[test]
    fn claim_requires_full_canonical_window() {
        let mut led = DraftRingLedger::new(1);
        let ids: Vec<u32> = (0..4096).collect();

        // lo 早于 canonical(3000-2048=952) ⇒ 窗口完整
        seal_after_cold(&mut led, 0, &ids, 4096, 100, 3000, 4096);
        assert_eq!(
            led.claim(0, &ids, 3000, false),
            Some((100, 3000)),
            "lo <= canonical 可用"
        );

        // lo=1000 晚于 canonical=952：缺 48 个窗口头 token ⇒ 必须清零
        seal_after_cold(&mut led, 0, &ids, 4096, 1000, 3000, 4096);
        assert_eq!(
            led.claim(0, &ids, 3000, false),
            None,
            "缺窗口头必须清零，不能拿半窗口草稿去 propose"
        );
    }

    #[test]
    fn begin_cold_clears_tags() {
        let mut d = DraftRuntime::new(2);
        let prompt = [1u32, 2, 3];
        assert_eq!(d.begin(0, &prompt, 0, false, false), None);
        d.seal(0, &prompt, &[], 0, 3, 3, 16);
        assert_eq!(d.begin(0, &prompt, 3, true, false), None);
        assert_eq!(d.begin(0, &prompt, 3, false, false), None);
    }
}
