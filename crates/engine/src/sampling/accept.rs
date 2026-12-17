//! 投机采样接受 / 已提交 token 历史入账（纯逻辑）。

/// **采样接受的前缀长度**(A11,2026-10-14):首个 `drafts[i] != sampled[i]`
/// 的 `i`。语义 = 发射 `sampled[0..=m]`(前 m 个恰等于 drafts,末位是
/// 在拒绝点的重抽)。
///
/// 分布正确性(逐位归纳):发 x 的概率 =
///   P(s=draft)·1[x=draft] + P(s≠draft)·P(s=x | s≠draft) = p_target(x)
/// —— 即"抽-比"式投机采样,**不依赖草稿分布**(DFlash2 选择器只有 lattice
/// 码本、无全词表分布 ⇒ 无法用 p/q 比值式)。
pub(crate) fn spec_sampled_accept_prefix(drafts: &[u32], sampled: &[u32]) -> usize {
    drafts
        .iter()
        .zip(sampled.iter())
        .take_while(|(d, s)| d == s)
        .count()
}

/// **非 DFlash2（one-hot 草稿）采样接受的纯逻辑**:`sampled` = 逐行目标抽样
/// (长 `live+1`),返回 `(m, 提交序列)`。
///
/// 提交序列 = `sampled[0..=m]`:前 m 个恰等于 drafts(被接受),末位是拒绝点的
/// 重抽(可能全接受 ⇒ 末位 = 第 live 行抽样 = bonus)。
pub(crate) fn sample_accept(drafts: &[u32], sampled: &[u32]) -> (usize, Vec<u32>) {
    let m = spec_sampled_accept_prefix(drafts, sampled);
    (
        m,
        sampled[..=m.min(sampled.len().saturating_sub(1))].to_vec(),
    )
}

/// **惩罚历史入账**(`rep_penalty` 的成员集):只吃**已提交**的 token。
///
/// 2026-11-03 定谳:旧实现边抽样边 `hist.push`,把 `live+1` 个候选全部入账,
/// 而真正提交的只有 `m+1` 个 ⇒ 被拒/未提交的 token 也进了惩罚集
/// (`rep_penalty = 1.0` 时无感;开启后是语义错,与裸 decode 不一致)。
/// 统一走这里,新路径想漏也漏不了。
pub(crate) fn hist_commit(hist: &mut Vec<u32>, emitted: &[u32]) {
    hist.extend_from_slice(emitted);
}


#[cfg(test)]
mod spec_accept_tests {
    use super::spec_sampled_accept_prefix;

    /// 全同 ⇒ 全接受(深度 = drafts 长度)
    #[test]
    fn all_match_accepts_everything() {
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[1, 2, 3, 9]), 3);
    }

    /// 首个不等处停(末位是重抽,不参与接受)
    #[test]
    fn first_mismatch_stops() {
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[1, 7, 3, 4]), 1);
        assert_eq!(spec_sampled_accept_prefix(&[1, 2, 3], &[9, 2, 3, 4]), 0);
    }

    /// 边界:空草稿 / 采样表短于草稿(取较短者,不越界)
    #[test]
    fn bounds_are_safe() {
        assert_eq!(spec_sampled_accept_prefix(&[], &[1]), 0);
        assert_eq!(spec_sampled_accept_prefix(&[1, 2], &[1]), 1);
    }

    /// 🔴 **红包(2026-11-03)**:`hist` 只许吃**已提交** token。
    ///
    /// 修前:边抽样边 push(live+1 个全进惩罚集),而实际只提交 m+1 个
    /// ⇒ 被拒/未提交的 token 也进 `rep_penalty` 历史。修后:先判接受,
    /// 再按 emitted 入账。
    #[test]
    fn hist_only_gets_committed_tokens() {
        use super::{hist_commit, sample_accept};
        // drafts = [5,6,7];逐行抽样 = [5,6,9,10] ⇒ 第 2 位拒,bonus=9
        let drafts = [5u32, 6, 7];
        let sampled = [5u32, 6, 9, 10];
        let (m, emitted) = sample_accept(&drafts, &sampled);
        assert_eq!((m, emitted.as_slice()), (2, &[5u32, 6, 9][..]));
        let mut hist = vec![1u32];
        hist_commit(&mut hist, &emitted);
        assert_eq!(hist, vec![1, 5, 6, 9], "只有已提交 token 能进惩罚集");
        assert!(!hist.contains(&7), "未提交的 draft 不得入账");
        assert!(!hist.contains(&10), "被拒行之后的抽样不得入账");

        // 全接受:emitted = drafts + bonus(第 live 行抽样)
        let (m, emitted) = sample_accept(&drafts, &[5, 6, 7, 11]);
        assert_eq!((m, emitted.as_slice()), (3, &[5u32, 6, 7, 11][..]));
        let mut hist = Vec::new();
        hist_commit(&mut hist, &emitted);
        assert_eq!(hist, vec![5, 6, 7, 11]);
    }
}

