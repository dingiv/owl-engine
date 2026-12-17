//! 分布式采样候选表解析 / 合并 / 半表拼接（纯函数）。

use owl_iface::contract::ModelError;

type Result<T> = std::result::Result<T, ModelError>;

/// **候选合并**(分布式采样,2026-10-26):两 rank 各 32 个 `(val, idx)`
/// (半表域)→ 每行全局索引升序的并集(≤64)。
///
/// 为什么按**索引升序**:[`crate::sampling::sample_from_candidates`] 复用
/// `distribution` 的扫描序(index 升序 + 严格 `>`)才与全表路径逐位等价。
/// **单卡候选表解析**(2026-10-31):`[2·rows·K]` 扁平 → 每行 `(值, 全局索引)`
/// 按索引升序(与 [`merge_sample_cands`] 的产物**同一形态**,下游无需分支)。
///
/// 布局由 `topk32_of_logits` 定义:前 `rows·K` 是值、后 `rows·K` 是索引(as f32);
/// 单卡时 `vocab_offset = 0` ⇒ 索引已全局,不需再加偏移。
pub(crate) fn parse_local_cands(a: &[f32]) -> Vec<Vec<(f32, u32)>> {
    const K: usize = 32;
    let rows = a.len() / (2 * K);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut u: Vec<(f32, u32)> = Vec::with_capacity(K);
        for k in 0..K {
            u.push((a[r * K + k], a[rows * K + r * K + k] as u32));
        }
        u.sort_unstable_by_key(|&(_, i)| i);
        out.push(u);
    }
    out
}

pub(crate) fn merge_sample_cands(
    a: &[f32],
    b: &[f32],
    rows: usize,
    half_vocab: usize,
) -> Result<Vec<Vec<(f32, u32)>>> {
    const K: usize = 32;
    let need = 2 * rows * K;
    if a.len() < need || b.len() < need {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "分布式采样候选尺寸不符:a={} b={} 需 {}",
                a.len(),
                b.len(),
                need
            ),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut u: Vec<(f32, u32)> = Vec::with_capacity(2 * K);
        for k in 0..K {
            u.push((a[r * K + k], a[rows * K + r * K + k] as u32));
            u.push((
                b[r * K + k],
                b[rows * K + r * K + k] as u32 + half_vocab as u32,
            ));
        }
        u.sort_unstable_by_key(|&(_, i)| i);
        out.push(u);
    }
    Ok(out)
}


/// **半表行拼接**（P1.1 词表切；纯函数 —— 判据可单测）：
/// `[rows, half] × 2 → [rows, 2·half]`。
///
/// 列序 = **全局词表序**：rank0 持低半、rank1 持高半
/// （`TpPlan::shard_range` 语义 ⇒ `build_shard_pass` 给 rank0 的 span 从 0 起），
/// 故逐行 `a ++ b`。
///
/// 响亮拒：两半长度不等 / 不是半表宽的整倍（形状不符就拼接了
/// = 静默错词，比拒启难查一百倍）。
pub(crate) fn concat_head_rows(a: &[f32], b: &[f32], half: usize) -> crate::Result<Vec<f32>> {
    if half == 0 || a.len() != b.len() || !a.len().is_multiple_of(half) {
        return Err(owl_iface::contract::ModelError::EngineInvariant {
            what: format!(
                "词表切拼接：形状不符（半表宽 {half} / 本端 {} / 对端 {}）",
                a.len(),
                b.len()
            ),
        });
    }
    let rows = a.len() / half;
    let mut out = Vec::with_capacity(a.len() * 2);
    for r in 0..rows {
        out.extend_from_slice(&a[r * half..(r + 1) * half]);
        out.extend_from_slice(&b[r * half..(r + 1) * half]);
    }
    Ok(out)
}

/// **候选合并**（P1.1 × P2.1；纯函数 —— 判据可单测）：两 rank 各 `[rows, K]`
/// 值/索引 → **全局 top-K**。
///
/// - rank1（peer）的索引是**半表域** ⇒ 全局 id = 局部 id + `half`（rank0 低半）；
/// - 排序律与核同：**值降序、平局取小 id**（`topk` 族的既有语义）；
/// - 正确性依据：全局 top-K ⊆ 两半各自 top-K 的并集（截断性质）。
///
/// 响亮拒：形状不符（行数/K 不一致 / 长度不是 rows*K）。
pub(crate) fn merge_topk_two_halves(
    vals_a: &[f32],
    ids_a: &[f32],
    vals_b: &[f32],
    ids_b: &[f32],
    rows: usize,
    k: usize,
    half: usize,
) -> crate::Result<(Vec<f32>, Vec<u32>)> {
    let want = rows * k;
    if k == 0
        || vals_a.len() != want
        || vals_b.len() != want
        || ids_a.len() != want
        || ids_b.len() != want
    {
        return Err(owl_iface::contract::ModelError::EngineInvariant {
            what: format!(
                "候选合并：形状不符（rows {rows} k {k} / a {}/{} b {}/{}）",
                vals_a.len(),
                ids_a.len(),
                vals_b.len(),
                ids_b.len()
            ),
        });
    }
    let mut out_v = Vec::with_capacity(want);
    let mut out_i = Vec::with_capacity(want);
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(2 * k);
    for r in 0..rows {
        cand.clear();
        for j in 0..k {
            let ia = ids_a[r * k + j];
            if ia.is_finite() {
                cand.push((vals_a[r * k + j], ia as u32));
            }
            let ib = ids_b[r * k + j];
            if ib.is_finite() {
                cand.push((vals_b[r * k + j], ib as u32 + half as u32));
            }
        }
        // 值降序；平局取小 id（与核的 topk 语义同律）
        cand.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.1.cmp(&y.1))
        });
        for &(v, i) in cand.iter().take(k) {
            out_v.push(v);
            out_i.push(i);
        }
    }
    Ok((out_v, out_i))
}


#[cfg(test)]
mod topk_merge_tests {
    //! P1.1 候选合并单测（纯）
    use super::merge_topk_two_halves;

    /// rank0 低半 ++ rank1 高半：跨半的全局前三正确（含 id 偏移）
    #[test]
    fn merges_across_halves_with_offset() {
        // rows=1, k=2, half=100
        let va = [5.0, 1.0];
        let ia = [3.0, 4.0];
        let vb = [9.0, 2.0];
        let ib = [7.0, 8.0];
        let (v, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 2, 100).unwrap();
        assert_eq!(i, vec![107, 3], "全局 id = 局部 + half（rank1）");
        assert_eq!(v, vec![9.0, 5.0]);
    }

    /// 平局取小 id（与核同律）
    #[test]
    fn ties_prefer_smaller_id() {
        let va = [1.0];
        let ia = [5.0];
        let vb = [1.0];
        let ib = [2.0]; // 全局 102
        let (_, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 1, 100).unwrap();
        assert_eq!(i, vec![5], "平局 ⇒ 小 id 在前");
    }

    /// 非有限值（空候选槽）被跳过
    #[test]
    fn skips_non_finite() {
        let va = [f32::NEG_INFINITY, 3.0];
        let ia = [0.0, 9.0];
        let vb = [1.0, 2.0];
        let ib = [0.0, 1.0];
        let (_, i) = merge_topk_two_halves(&va, &ia, &vb, &ib, 1, 2, 100).unwrap();
        assert_eq!(i, vec![9, 101]);
    }

    /// 多行各自独立 + 形状不符响亮拒
    #[test]
    fn rows_independent_and_rejects_malformed() {
        let (va, ia) = ([3.0, 2.0], [1.0, 2.0]);
        let (vb, ib) = ([4.0, 1.0], [1.0, 2.0]);
        let (v, _) = merge_topk_two_halves(&va, &ia, &vb, &ib, 2, 1, 10).unwrap();
        assert_eq!(v, vec![4.0, 2.0], "行 0 取 B/行 1 取 A");
        assert!(merge_topk_two_halves(&va[..1], &ia, &vb, &ib, 2, 1, 10).is_err());
        assert!(merge_topk_two_halves(&va, &ia, &vb, &ib, 2, 0, 10).is_err());
    }
}

#[cfg(test)]
mod head_concat_tests {
    //! P1.1 半表拼接单测（纯）
    use super::concat_head_rows;

    /// 单行：rank0 低半 + rank1 高半 = 全局词表序
    #[test]
    fn single_row_low_then_high() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 5.0, 6.0];
        assert_eq!(
            concat_head_rows(&a, &b, 3).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    /// 多行（verify 形状）：每行各自拼接，不串行
    #[test]
    fn rows_concat_independently() {
        // rows = 2, half = 2
        let a = [1.0, 2.0, 3.0, 4.0]; // 行0=[1,2] 行1=[3,4]
        let b = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(
            concat_head_rows(&a, &b, 2).unwrap(),
            vec![1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0]
        );
    }

    /// 响亮拒：长度不等 / 非整倍 / 半表宽 0
    #[test]
    fn rejects_malformed() {
        assert!(concat_head_rows(&[1.0, 2.0], &[3.0], 2).is_err());
        assert!(concat_head_rows(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 2).is_err());
        assert!(concat_head_rows(&[], &[], 0).is_err());
    }
}

