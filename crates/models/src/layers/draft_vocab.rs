//! **Draft 词表子集**（学 Strata `rt/draft_vocab.bin`，施工单 §1/§4）。
//!
//! MTP/草稿头的每步 logits 只在子集上算：head 行数 248,320 → 40,525
//! ⇒ 每步权重字节 0.508 GB → 0.083 GB（Strata 的 `en` 档实测；其
//! `STRATA_MTP_FULL_HEAD=1` 是测子集代价的诊断臂）。子集外的 token 永远
//! 不会被草稿提出——只影响 AL，不影响正确性（acceptance 仍走 target 全表）。
//!
//! 本模块只做**纯映射/选择**：gather 权重由装载侧做（见施工单 §16 之后）。

use crate::contract::ModelError;

/// 一份 draft 词表子集（`sub` 下标 → 真 token id）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVocab {
    ids: Vec<u32>,
}

impl DraftVocab {
    /// 构造：非空、无重复（顺序即子集行序，必须与 gather 出的 head 行一致）。
    pub fn new(ids: Vec<u32>) -> Result<Self, ModelError> {
        if ids.is_empty() {
            return Err(ModelError::Msg("DraftVocab: 空子集".into()));
        }
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != ids.len() {
            return Err(ModelError::Msg("DraftVocab: 子集内有重复 token".into()));
        }
        Ok(Self { ids })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// 子集行号 → 真 token id。
    pub fn token(&self, sub: usize) -> Option<u32> {
        self.ids.get(sub).copied()
    }

    /// 子集 logits 的 argmax → 真 token id。
    ///
    /// 非有限值按 `-inf` 处理（NaN 不参与比较）；logits 不足子集宽度 = None
    /// （响亮拒，不静默取前缀）。
    pub fn argmax_token(&self, logits: &[f32]) -> Option<u32> {
        if logits.len() < self.ids.len() {
            return None;
        }
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits[..self.ids.len()].iter().enumerate() {
            let v = if v.is_finite() { v } else { f32::NEG_INFINITY };
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        self.token(best)
    }
}

/// **子集 head 的按行 gather**（I8W：`row_bytes` 一行、per-row scale）。
///
/// `ids` 的顺序 = 子集行序（与 [`DraftVocab`] 一致）；越界 = 响亮拒。
pub fn gather_head_rows(
    rows: &[u8],
    row_bytes: usize,
    total_rows: usize,
    ids: &[u32],
) -> Result<(Vec<u8>, usize), ModelError> {
    if row_bytes == 0 || total_rows == 0 {
        return Err(ModelError::Msg("DraftVocab: head 行几何为 0".into()));
    }
    if rows.len() != row_bytes * total_rows {
        return Err(ModelError::Msg(format!(
            "DraftVocab: head 字节 {} ≠ {row_bytes}×{total_rows}",
            rows.len()
        )));
    }
    let mut out = Vec::with_capacity(ids.len() * row_bytes);
    for &id in ids {
        let id = id as usize;
        if id >= total_rows {
            return Err(ModelError::Msg(format!(
                "DraftVocab: 子集 token {id} 越界（head 行数 {total_rows}）"
            )));
        }
        let off = id * row_bytes;
        out.extend_from_slice(&rows[off..off + row_bytes]);
    }
    Ok((out, ids.len()))
}

/// 子集 head 的 per-row scale gather（与 [`gather_head_rows`] 同序）。
pub fn gather_head_scales(scales: &[f32], ids: &[u32]) -> Result<Vec<f32>, ModelError> {
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let v = scales.get(id as usize).copied().ok_or_else(|| {
            ModelError::Msg(format!(
                "DraftVocab: scale 行 {id} 越界（共 {}）",
                scales.len()
            ))
        })?;
        out.push(v);
    }
    Ok(out)
}

/// **按语料覆盖度选子集**（Strata `tools/draft_vocab.py --corpus --coverage` 同式）：
/// 按出现次数降序（并列取更小 id）累加，直到覆盖 `coverage` 的出现次数。
pub fn covering_ids(counts: &[(u32, u64)], coverage: f32) -> Result<Vec<u32>, ModelError> {
    if counts.is_empty() {
        return Err(ModelError::Msg("DraftVocab: 语料计数为空".into()));
    }
    if !(coverage > 0.0 && coverage <= 1.0) {
        return Err(ModelError::Msg(format!(
            "DraftVocab: coverage {coverage} 必须在 (0,1]"
        )));
    }
    let total: u64 = counts.iter().map(|(_, c)| *c).sum();
    if total == 0 {
        return Err(ModelError::Msg("DraftVocab: 语料总出现次数为 0".into()));
    }
    let mut sorted: Vec<(u32, u64)> = counts.to_vec();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // f32→f64 的 0.8 会变成 0.80000001 ⇒ 8.0000001.ceil()=9；减一个
    // 远小于一次出现次数的 epsilon，保持"恰好覆盖"语义。
    let target = (total as f64 * coverage as f64 - 1e-6).ceil().max(1.0) as u64;
    let mut acc = 0u64;
    let mut out = Vec::new();
    for (id, c) in sorted {
        if acc >= target {
            break;
        }
        acc += c;
        out.push(id);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_duplicates() {
        assert!(DraftVocab::new(vec![]).is_err());
        assert!(DraftVocab::new(vec![1, 2, 1]).is_err());
    }

    #[test]
    fn head_gather_follows_subset_order() {
        // 4 行 × 2 字节；子集 [2, 0] ⇒ [row2, row0]。
        let rows: Vec<u8> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let (got, n) = gather_head_rows(&rows, 2, 4, &[2, 0]).unwrap();
        assert_eq!(n, 2);
        assert_eq!(got, vec![4, 5, 0, 1]);
        assert!(gather_head_rows(&rows, 2, 4, &[4]).is_err());
        assert!(gather_head_rows(&rows, 2, 3, &[0]).is_err());
        let s = gather_head_scales(&[0.5, 1.0, 1.5, 2.0], &[2, 0]).unwrap();
        assert_eq!(s, vec![1.5, 0.5]);
    }

    #[test]
    fn covering_ids_picks_frequent_until_target() {
        // 总 10；coverage 0.8 ⇒ 覆盖到 8 次即停：[7 (5), 3 (3)]。
        let ids = covering_ids(&[(1, 1), (7, 5), (3, 3), (9, 1)], 0.8).unwrap();
        assert_eq!(ids, vec![7, 3]);
        // 并列次数取更小 id。
        let ids = covering_ids(&[(5, 2), (2, 2)], 0.5).unwrap();
        assert_eq!(ids, vec![2]);
        assert!(covering_ids(&[], 0.9).is_err());
        assert!(covering_ids(&[(1, 1)], 0.0).is_err());
    }

    #[test]
    fn argmax_maps_back_to_real_token() {
        // 子集行序 [10, 20, 30]（行 0 对应真 token 10）。
        let v = DraftVocab::new(vec![10, 20, 30]).unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v.token(1), Some(20));
        assert_eq!(v.token(3), None);
        assert_eq!(v.argmax_token(&[0.1, 0.9, 0.2]), Some(20));
        // NaN 按 -inf；全 NaN 退到行 0（合法草稿）。
        assert_eq!(v.argmax_token(&[f32::NAN, 0.5, f32::NAN]), Some(20));
        assert_eq!(v.argmax_token(&[f32::NAN, f32::NAN, f32::NAN]), Some(10));
        // 宽度不足 = 拒（不静默取前缀）。
        assert_eq!(v.argmax_token(&[1.0, 2.0]), None);
    }
}
