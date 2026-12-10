//! DFlash2 lookup-augmented drafting(LABD)—— 宿主侧后缀查找 + 草稿头融合。
//!
//! 语义锚 = vLLM `v1/worker/gpu/spec_decode/dflash2/lookup.py`(2026-10-22):
//! 把「当前 token 历史的后缀」在历史里最近一次出现的位置找出来,用那次出现
//! **后面跟着的 token** 覆盖草稿头。与 vLLM 的差异:
//!
//! - 这里只做 **head**(草稿器自己的 7 个位置),不做 tail 扩展(verify 图
//!   仍是 depth+1 定形;tail 需要更大的 verify 桶,另案);
//! - 宿主侧纯函数扫描(会话 token 本来就在 host),不新增 CUDA kernel;
//! - greedy spec 路径无需 point-mass/rejection 重写(草稿仍由 target verify)。
//!
//! 匹配规则(与 vLLM kernel 同式):
//! - 候选 = 历史中任意结束位 `e < total-1`,比较「以 e 结尾的 nmin 个 token」
//!   与「以 total-1 结尾的 nmin 个 token」;命中后向更早扩展,最多 nmax 个;
//! - 取最长匹配;等长取 e 更大(更近);
//! - 允许候选与后缀重叠(周期重复,如 `- item` 每行);
//! - 返回 `min(k, total-1-e)` 个后继 token(不足 k 个就只覆盖前 valid 个)。
//!
//! 融合规则(与 vLLM `_fuse_draft_kernel` 的 head 分支同式):
//! - `match_len >= nstrong` ⇒ 直接覆盖;
//! - 或 `match_len >= nmin && agree >= agree_min` ⇒ 覆盖(agree = 草稿与
//!   lookup 的前缀一致长度,按 valid 截断);
//! - 否则保留草稿。默认 `nstrong = nmin = 6`、`agree_min = 0` ⇒ 任意
//!   6-token 匹配都覆盖(与 vLLM 缺省一致)。

/// lookup 阈值(从 [`crate::spec_runtime::SpecRuntime`] 快照,避免热路径借 self)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LookupCfg {
    pub nmin: usize,
    pub nmax: usize,
    pub nstrong: usize,
    pub agree: usize,
    /// 拉宽（跳顶档）所需的后缀命中长度；**0 = 沿用旧语义 `>= depth_max`**。
    /// 2026-12-14：边际一行实测只有 0.289 ms（trace: T=3 8.97 / T=8 10.41），
    /// 而一个 token 值 ~3.8 ms ⇒ 只要放宽的命中够准，放宽就是正期望。
    pub widen_min: usize,
}

impl LookupCfg {
    pub(crate) fn from_runtime(rt: &crate::spec_runtime::SpecRuntime) -> Self {
        Self {
            nmin: rt.lookup_nmin,
            nmax: rt.lookup_nmax,
            nstrong: rt.lookup_nstrong,
            agree: rt.lookup_agree,
            widen_min: rt.lookup_widen_min,
        }
    }
}

/// 一次后缀查找的产物。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LookupProposal {
    /// 匹配点之后的 token(长度 = valid)
    pub tokens: Vec<u32>,
    /// 匹配到的后缀长度(nmin..=nmax)
    pub match_len: usize,
    /// 实际可供覆盖的 token 数(<= k;匹配点太靠近末尾时不足 k)
    pub valid: usize,
}

impl LookupProposal {
    /// **二选一档判据**（§21 步 1）：强匹配（`match_len >= nstrong`）才允许
    /// 整块接管草稿头。弱匹配仍需 DFlash2 的草稿参与融合（`agree` 判据），
    /// 不能单独接管。
    pub(crate) fn is_strong(&self, cfg: LookupCfg) -> bool {
        self.valid > 0 && self.match_len >= cfg.nstrong
    }

    /// **A3 短族预测**（2026-12-14）：本轮 propose 是否值得只跑 `chain = 0`
    /// （extend 写草稿 KV 链 + 1 次子集头），把草稿全交给**下一轮**的后缀接管。
    ///
    /// 谓词必须与接管口径同源（`acquire_drafts` 的 `is_strong || agree`），
    /// 否则预测错档：预测 take 但实际没 take ⇒ 只有 1 个真草稿（其余是重复
    /// 补齐）⇒ 白丢一轮 AL，由调用点的 `spec.propose.short` 计量。
    ///
    /// 预测口径 = 「下一轮**大概率**会被后缀接管」：
    /// - 强命中（`is_strong`）；或
    /// - 提案有 ≥2 位可选（`agree > 0` 档的多数情形：首猜一致就接管，
    ///   而 ≥2 位可选的提案绝大多数能在首猜上对上）。
    pub(crate) fn takeover_expected(cfg: LookupCfg, p: &LookupProposal) -> bool {
        p.is_strong(cfg) || (cfg.agree > 0 && p.valid >= 2)
    }

    /// 把提案铺成**全宽**草稿（`depth` 位）：前 `valid` 位取提案，其余按提案
    /// 自身**周期重复**补齐。理由：`valid < depth` 只发生在匹配点离末尾很近
    /// （重叠/周期文本）的情形，此时按周期外推就是最自然的猜测；尾部那几位
    /// 本来也只会白算一行 verify，不会改变已接受的 token。
    pub(crate) fn full_drafts(&self, depth: usize) -> Vec<u32> {
        let n = self.tokens.len().min(self.valid);
        let mut out = Vec::with_capacity(depth);
        if n == 0 {
            return out;
        }
        for i in 0..depth {
            out.push(self.tokens[i % n]);
        }
        out
    }

    /// **拉宽判据**（唯一的谓词，`plan_round_window` 与 `acquire_drafts` 共用）：
    /// `match_len >= widen_min`（`widen_min == 0` ⇒ 门槛 = `depth_max`，即旧语义）。
    /// 与 `is_strong` 分开：`is_strong` 是"接管草稿头"的判据，这里是"值得占宽窗口"。
    pub(crate) fn widen_eligible(&self, cfg: LookupCfg, depth_max: usize) -> bool {
        if self.valid == 0 || depth_max == 0 {
            return false;
        }
        let thr = if cfg.widen_min > 0 {
            cfg.widen_min.min(depth_max)
        } else {
            depth_max
        };
        self.match_len >= thr
    }
}

/// **本轮 verify 窗口的宽度选择**（长窗口机制的纯函数核，单测锚）。
///
/// 输入都是显式事实，不含隐状态：
/// - `base` = 阶梯/ctx 已经给出的档（`depth_for_pos` 或降档后的 `depth_min`）；
/// - `depth_max` = 预捕获的上限（0 或 <= `base` ⇒ 不变宽）；
/// - `match_len` = 后缀命中的长度（调用方已过 `is_strong` 门）。
///
/// 语义：**只跳到顶档，且要求命中盖满它** —— `match_len >= depth_max` 才用
/// `depth_max`，否则留在 `base`。两个理由：
/// 1. 预捕档集 = `{depth_min..=depth} ∪ {depth_max}`（中间档不捕，省 ~64MiB/图），
///    所以返回值必须**恰好**落在这两个点之一，不能按 `match_len` 逐级取；
/// 2. 长窗口的收益是「一次换满更多 token」，半截窗口只是多付小钱 ⇒ 宁可不动。
pub(crate) fn widen_depth(
    base: usize,
    depth_max: usize,
    match_len: usize,
    widen_min: usize,
) -> usize {
    let thr = if widen_min > 0 {
        widen_min.min(depth_max)
    } else {
        depth_max
    };
    if depth_max > base && match_len >= thr {
        depth_max
    } else {
        base
    }
}

/// 在 `hist` 里找「当前后缀」的最近一次出现,返回其后继 token。
///
/// `hist` 必须**包含当前最后喂入的 token**(即待预测位置的前一个 token);
/// `k` = 草稿头宽度(通常 7)。无匹配返回 `None`。
pub(crate) fn suffix_lookup(hist: &[u32], k: usize, cfg: LookupCfg) -> Option<LookupProposal> {
    let total = hist.len();
    // 与 vLLM 同门:至少要有 nmin 个后缀 + 1 个候选位。
    if k == 0 || cfg.nmin == 0 || cfg.nmax < cfg.nmin || total < cfg.nmin + 2 {
        return None;
    }
    let end_of_suffix = total - 1;
    let lo = cfg.nmin - 1;
    let suffix = &hist[end_of_suffix + 1 - cfg.nmin..=end_of_suffix];
    let mut best: Option<(usize, usize)> = None; // (match_len, end)

    // 从最近到最老扫候选结束位;等长时保留先遇到的(更近)。
    for e in (lo..end_of_suffix).rev() {
        let cand = &hist[e + 1 - cfg.nmin..=e];
        if cand != suffix {
            continue;
        }
        let mut n = cfg.nmin;
        while n < cfg.nmax {
            let (Some(ci), Some(si)) = (e.checked_sub(n), end_of_suffix.checked_sub(n)) else {
                break;
            };
            if hist[ci] != hist[si] {
                break;
            }
            n += 1;
        }
        let better = match best {
            None => true,
            Some((bn, be)) => n > bn || (n == bn && e > be),
        };
        if better {
            best = Some((n, e));
        }
    }

    let (match_len, end) = best?;
    // vLLM: valid = min(k, end_of_suffix - end);后继 token 从 end+1 起。
    let valid = k.min(end_of_suffix - end);
    if valid == 0 {
        return None;
    }
    let tokens = hist[end + 1..end + 1 + valid].to_vec();
    Some(LookupProposal {
        tokens,
        match_len,
        valid,
    })
}

/// 把 lookup 提案融合进草稿头(in-place)。返回是否发生了覆盖。
///
/// 只处理 head:调用方传入的 `drafts` 就是草稿器自己的 7 个位置。
pub(crate) fn fuse_lookup(drafts: &mut [u32], proposal: &LookupProposal, cfg: LookupCfg) -> bool {
    let valid = proposal.valid.min(proposal.tokens.len()).min(drafts.len());
    if valid == 0 {
        return false;
    }
    // agree = 草稿与 lookup 的前缀一致长度(按 valid 截断;同 vLLM)。
    let agree = (0..valid)
        .take_while(|&i| drafts[i] == proposal.tokens[i])
        .count();
    let take =
        proposal.match_len >= cfg.nstrong || (proposal.match_len >= cfg.nmin && agree >= cfg.agree);
    if !take {
        return false;
    }
    drafts[..valid].copy_from_slice(&proposal.tokens[..valid]);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(nmin: usize, nmax: usize) -> LookupCfg {
        LookupCfg {
            nmin,
            nmax,
            nstrong: nmin,
            agree: 0,
            widen_min: 0,
        }
    }

    #[test]
    fn widen_is_monotone_and_bounded() {
        // 关变宽 ⇒ 恒 base
        assert_eq!(widen_depth(2, 0, 12, 0), 2);
        // 弱命中（不越过 base）⇒ base
        assert_eq!(widen_depth(2, 4, 1, 0), 2);
        assert_eq!(widen_depth(2, 4, 2, 0), 2);
        // 命中盖满顶档才跳（中间档不捕，绝不返回未捕档）
        assert_eq!(widen_depth(2, 4, 3, 0), 2);
        assert_eq!(widen_depth(2, 4, 4, 0), 4);
        assert_eq!(widen_depth(2, 4, 9, 0), 4);
        // 从更低的 base 长上来（阶梯降档态）
        assert_eq!(widen_depth(2, 7, 6, 0), 2);
        assert_eq!(widen_depth(2, 7, 7, 0), 7);
        // depth_max <= base（关/非法）⇒ base
        assert_eq!(widen_depth(4, 4, 9, 0), 4);
        // widen_min > 0：门槛降到 widen_min（拉宽更积极）
        assert_eq!(widen_depth(2, 7, 3, 4), 2);
        assert_eq!(widen_depth(2, 7, 4, 4), 7);
        // widen_min > depth_max ⇒ 夹到 depth_max ⇒ **与旧语义等价**（不是关死）
        assert_eq!(widen_depth(2, 7, 7, 9), 7);
        assert_eq!(widen_depth(2, 7, 6, 9), 2);
        // widen_min 低于 nstrong 也允许（拉宽与"接管草稿头"是两个判据）
        assert_eq!(widen_depth(2, 7, 2, 2), 7);
    }

    #[test]
    fn repeats_earlier_continuation() {
        // 当前后缀 [A,B,C,D] 在历史前部出现过,后面跟着 X,Y,Z。
        let a = 10;
        let b = 20;
        let c = 30;
        let d = 40;
        let x = 50;
        let y = 60;
        let z = 70;
        let hist = [a, b, c, d, x, y, z, a, b, c, d];
        let p = suffix_lookup(&hist, 7, cfg(4, 8)).expect("命中");
        assert_eq!(p.match_len, 4);
        assert_eq!(p.valid, 7);
        assert_eq!(p.tokens, vec![x, y, z, a, b, c, d]);
    }

    #[test]
    fn allows_overlap_periodic() {
        // 周期 3 的重复;候选与后缀重叠,仍应提出 [1,2,3]。
        let hist = [1, 2, 3, 1, 2, 3, 1, 2, 3];
        let p = suffix_lookup(&hist, 4, cfg(3, 6)).expect("周期命中");
        assert!(p.match_len >= 5, "应扩到 >=5,得 {}", p.match_len);
        assert_eq!(p.valid, 3);
        assert_eq!(p.tokens, vec![1, 2, 3]);
    }

    #[test]
    fn no_match_returns_none() {
        let hist = [1, 2, 3, 4, 5, 6];
        assert!(suffix_lookup(&hist, 7, cfg(3, 8)).is_none());
        // 太短(不足 nmin+2)也拒。
        assert!(suffix_lookup(&[1, 2, 3, 4], 7, cfg(3, 8)).is_none());
    }

    #[test]
    fn prefers_longest_then_recent() {
        // 当前后缀 = [P,Q,A,B,C,D](末 6 个);老候选 6-token,近候选 4-token。
        let hist = [1, 2, 3, 4, 5, 6, 9, 3, 4, 5, 6, 8, 1, 2, 3, 4, 5, 6];
        let p = suffix_lookup(&hist, 7, cfg(4, 8)).expect("命中");
        assert_eq!(p.match_len, 6);
        assert_eq!(p.valid, 7);
        assert_eq!(p.tokens, vec![9, 3, 4, 5, 6, 8, 1]);
    }

    #[test]
    fn fuse_replaces_when_strong_or_agreeing() {
        let proposal = LookupProposal {
            tokens: vec![7, 8, 9],
            match_len: 6,
            valid: 3,
        };
        let mut drafts = vec![1, 2, 3, 4];
        assert!(fuse_lookup(&mut drafts, &proposal, cfg(6, 12)));
        assert_eq!(drafts, vec![7, 8, 9, 4]);

        // 弱匹配(低于 nmin)不覆盖。
        let weak = LookupProposal {
            tokens: vec![7, 8],
            match_len: 3,
            valid: 2,
        };
        let mut drafts = vec![1, 2, 3, 4];
        assert!(!fuse_lookup(&mut drafts, &weak, cfg(6, 12)));
        assert_eq!(drafts, vec![1, 2, 3, 4]);
    }

    #[test]
    fn fuse_short_match_requires_agreement() {
        let proposal = LookupProposal {
            tokens: vec![1, 2, 9],
            match_len: 6,
            valid: 3,
        };
        let mut cfg = cfg(6, 12);
        cfg.nstrong = 12;
        cfg.agree = 3;
        // 草稿前两位与 lookup 一致 => agree=2 < 3,不覆盖。
        let mut drafts = vec![1, 2, 3, 4];
        assert!(!fuse_lookup(&mut drafts, &proposal, cfg));
        assert_eq!(drafts, vec![1, 2, 3, 4]);
        // 三位全一致 => 覆盖。
        let mut drafts = vec![1, 2, 9, 4];
        assert!(fuse_lookup(&mut drafts, &proposal, cfg));
        assert_eq!(drafts, vec![1, 2, 9, 4]);
    }

    #[test]
    fn valid_caps_at_history_tail() {
        // 候选结束位 e=5、历史末位=8 => 只余 3 个后继 token。
        let hist = [9, 3, 1, 2, 3, 1, 2, 3, 1];
        let p = suffix_lookup(&hist, 7, cfg(4, 8)).expect("命中");
        assert_eq!(p.match_len, 5);
        assert_eq!(p.valid, 3);
        assert_eq!(p.tokens, vec![2, 3, 1]);
    }

    #[test]
    fn takeover_drafts_pad_period_and_cap() {
        // valid=2 不足 depth=4 => 按周期 [7,8] 补齐；depth 更小则截断。
        let p = LookupProposal {
            tokens: vec![7, 8],
            match_len: 6,
            valid: 2,
        };
        assert_eq!(p.full_drafts(4), vec![7, 8, 7, 8]);
        assert_eq!(p.full_drafts(1), vec![7]);
        // 满 valid：逐位原样。
        let full = LookupProposal {
            tokens: vec![1, 2, 3, 4],
            match_len: 6,
            valid: 4,
        };
        assert_eq!(full.full_drafts(4), vec![1, 2, 3, 4]);
        // 空提案：不接管、也铺不出草稿（调用方必须落回 DFlash2）。
        let empty = LookupProposal {
            tokens: vec![],
            match_len: 6,
            valid: 0,
        };
        assert!(!empty.is_strong(cfg(6, 12)));
        assert!(empty.full_drafts(4).is_empty());
    }

    #[test]
    fn takeover_expected_matches_acquire_predicate() {
        let mut c = cfg(6, 12);
        // 强命中 ⇒ 预测接管（与 nstrong 同源）。
        let strong = LookupProposal {
            tokens: vec![1, 2],
            match_len: 6,
            valid: 2,
        };
        assert!(LookupProposal::takeover_expected(c, &strong));
        // 弱命中 + agree 关 ⇒ 不预测（下一轮只在 is_strong 时接管）。
        let weak = LookupProposal {
            tokens: vec![1, 2, 3],
            match_len: 3,
            valid: 3,
        };
        assert!(!LookupProposal::takeover_expected(c, &weak));
        // 弱命中 + agree 开 + ≥2 位可选 ⇒ 预测接管（agree 档的多数情形）。
        c.agree = 1;
        assert!(LookupProposal::takeover_expected(c, &weak));
        // 只有 1 位可选 ⇒ 不预测（agree 分支很难对上）。
        let one = LookupProposal {
            tokens: vec![1],
            match_len: 3,
            valid: 1,
        };
        assert!(!LookupProposal::takeover_expected(c, &one));
        // 空提案 ⇒ 永不接管。
        let empty = LookupProposal {
            tokens: vec![],
            match_len: 6,
            valid: 0,
        };
        assert!(!LookupProposal::takeover_expected(c, &empty));
    }

    #[test]
    fn strong_requires_nstrong() {
        let weak = LookupProposal {
            tokens: vec![1],
            match_len: 5,
            valid: 1,
        };
        assert!(!weak.is_strong(cfg(6, 12)));
        let strong = LookupProposal {
            tokens: vec![1],
            match_len: 6,
            valid: 1,
        };
        assert!(strong.is_strong(cfg(6, 12)));
        // nstrong 显式抬高 => 6 匹配不再算强。
        let mut strict = cfg(6, 12);
        strict.nstrong = 12;
        assert!(!strong.is_strong(strict));
    }
}

// ===========================================================================
// 引擎侧接线（共享草稿源：后缀 lookup 与族无关，stored/MTP/DFlash 都吃）
// ===========================================================================
impl<D: owl_iface::contract::DeviceClient> crate::running::Engine<D> {
    // (`mcnt`/`mrec` 是本模块新增接线用到的记账；保持与 exec 其它处同源)
    /// **本轮的 suffix lookup 提案**（历史 = 文本影子 + out + 本轮块）。
    ///
    /// 搬家：2026-12-14 M4 从 `draft/dflash/propose.rs` 收上来（此前叫
    /// `dflash_lookup_for_tail`）——后缀命中与草稿族无关，不该住在某一族里。
    /// 当前请求的 token 历史 = `prompt_ids + out`(out 末位 = 当前 token) + 本轮 verify 块 `tail`(首轮空;轮末 = `toks` = ids[0..=m],末位 bonus)。
    /// 只在 `[spec] lookup = true` 且 DFlash2 档调用。
    pub(crate) fn lookup_for_tail(
        &self,
        tail: &[u32],
    ) -> crate::Result<Option<LookupProposal>> {
        if !self.device.dev.spec_rt.lookup {
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        let act = self.ingress.active_turn()?;
        // lookup 也只吃文本影子序列：图片占位不参与 n-gram。
        let mut hist = Vec::with_capacity(act.draft_text_ids.len() + act.out.len() + tail.len());
        hist.extend_from_slice(&act.draft_text_ids);
        hist.extend_from_slice(&act.out);
        hist.extend_from_slice(tail);
        let k = self.device.dev.spec_rt.depth();
        let cfg = LookupCfg::from_runtime(&self.device.dev.spec_rt);
        crate::exec::mcnt("spec.lookup.rounds", 1);
        let p = suffix_lookup(&hist, k, cfg);
        if let Some(p) = &p {
            crate::exec::mcnt("spec.lookup.match", p.match_len as u64);
        }
        crate::exec::mrec("spec.lookup", t0.elapsed());
        Ok(p)
    }

    /// **草稿头融合**（强命中直接覆盖；共享，族无关）。
    /// DFlash2 lookup 融合(草稿头;depth 截断)。仅 `lookup` 开启时由调用方传入。
    pub(crate) fn apply_lookup(
        &self,
        drafts: &mut [u32],
        lookup: Option<&LookupProposal>,
    ) {
        let Some(p) = lookup else { return };
        let k = self.device.dev.spec_rt.depth().min(drafts.len());
        if k == 0 {
            return;
        }
        if fuse_lookup(
            &mut drafts[..k],
            p,
            LookupCfg::from_runtime(&self.device.dev.spec_rt),
        ) {
            crate::exec::mcnt("spec.lookup.hit", 1);
        }
    }

    /// **后缀接管**（强命中时整块铺满草稿；`lookup_skip_propose` 档）。
    /// **suffix 接管草稿头**（§21 步 1；二选一档）：`lookup_skip_propose` 开启
    /// 且后缀**强匹配**（`match_len >= nstrong`）⇒ 直接返回铺满 `depth` 位的
    /// 宿主侧草稿，调用方不再收割 DFlash2（省 `read_sel` 的 D2H 等待）。
    ///
    /// **propose 图仍照常发射**：草稿 KV 链由它的 `enc` 段逐轮物化，跳过发射
    /// 会给后续 propose 的窗口写出洞（`dflash_graph_round_launch` 的 enc 机制）。
    /// 未命中/未开档 = None ⇒ 旧路（含既有融合）。
    pub(crate) fn suffix_takeover_drafts(
        &self,
        lookup: Option<&LookupProposal>,
        depth: usize,
    ) -> Option<Vec<u32>> {
        if !self.device.dev.spec_rt.lookup_skip_propose {
            return None;
        }
        let p = lookup?;
        let cfg = LookupCfg::from_runtime(&self.device.dev.spec_rt);
        p.is_strong(cfg).then(|| p.full_drafts(depth))
    }
}
