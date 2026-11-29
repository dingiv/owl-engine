//! **DFlash2 文本影子序列**（2026-11-29）。
//!
//! 草稿模型只负责提草稿，target 负责 verify；它不需要和 target 共享
//! 绝对 position。图片 token / image pad / vision 边界不进入草稿序列，
//! 草稿只保留文本 token，并用 **紧凑文本 position** 编码。
//!
//! 这样 2048 窗口永远装最近 2048 个文本 token，而不是被截图占满。
//! leave-gap 删图只删图片 token，文本 token 顺序不变 ⇒ 文本 ring 仍可复用。
//!
//! 本模块只做 host 纯函数：token 过滤、prefix 账、prefill chunk 的文本 run
//! 切段。零设备 I/O、零 store 访问。

use owl_iface::contract::ModelError;

/// 一轮 prompt 的文本影子账。
///
/// - `ids` = 过滤后的文本 token（image / pad / vision 边界已剔除）
/// - `prefix` = 长度 `原 prompt + 1`；`prefix[i]` = `原 prompt[..i]` 里的
///   文本 token 数（= 该位置的紧凑文本 position）
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DraftTextPlan {
    pub ids: Vec<u32>,
    pub prefix: Vec<usize>,
}

/// **从 target prompt 建文本影子账**。
///
/// `special` = 图像/视频占位与 vision 边界 token；任何位置命中都剔除。
/// `spans` = 图像段（含 vision 边界/pad）；`pads` = 页对齐 pad 区间。
/// 区间越界 = 结构账错，返回 `ModelError`（不静默截断）。
pub(crate) fn plan(
    ids: &[u32],
    spans: &[crate::img_evict::ImgSpan],
    pads: &[(usize, usize)],
    special: &[u32],
) -> Result<DraftTextPlan, ModelError> {
    let n = ids.len();
    let mut skip = vec![false; n];
    let mut mark = |lo: usize, hi: usize, what: &str| -> Result<(), ModelError> {
        if lo > hi || hi > n {
            return Err(ModelError::EngineInvariant {
                what: format!("draft_text: {what} 区间 [{lo},{hi}) 越界(prompt {n})"),
            });
        }
        skip[lo..hi].fill(true);
        Ok(())
    };
    for sp in spans {
        mark(sp.start, sp.end, "image span")?;
    }
    for &(lo, hi) in pads {
        mark(lo, hi, "image pad")?;
    }
    if !special.is_empty() {
        for (i, id) in ids.iter().enumerate() {
            if special.contains(id) {
                skip[i] = true;
            }
        }
    }

    let mut out = Vec::with_capacity(n);
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0usize);
    for (i, &id) in ids.iter().enumerate() {
        if !skip[i] {
            out.push(id);
        }
        prefix.push(out.len());
    }
    Ok(DraftTextPlan { ids: out, prefix })
}

/// prefill chunk 内的一段连续文本 run。
///
/// `row0/row1` = chunk 内的行区间；`text_base` = 该 run 首 token 的紧凑文本
/// position（= `plan.prefix[chunk_base + row0]`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftTextRun {
    pub row0: usize,
    pub row1: usize,
    pub text_base: usize,
}

/// **把 prefill chunk 切成文本 run**（纯 host）。
///
/// 图片/pad 位置在 `prefix` 上表现为“不增长”，因此相邻文本 token 自然成段；
/// 每段用紧凑文本 position 连续编码，段与段之间在文本坐标上也是连续的。
pub(crate) fn runs(
    prefix: &[usize],
    base: usize,
    t: usize,
) -> Result<Vec<DraftTextRun>, ModelError> {
    let end = base
        .checked_add(t)
        .ok_or_else(|| ModelError::EngineInvariant {
            what: format!("draft_text: chunk base={base} + t={t} 溢出"),
        })?;
    if end >= prefix.len() {
        return Err(ModelError::EngineInvariant {
            what: format!(
                "draft_text: chunk [{base},{end}) 超出 prefix 账 {}",
                prefix.len().saturating_sub(1)
            ),
        });
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < t {
        if prefix[base + i + 1] == prefix[base + i] {
            i += 1;
            continue;
        }
        let row0 = i;
        while i < t && prefix[base + i + 1] > prefix[base + i] {
            i += 1;
        }
        out.push(DraftTextRun {
            row0,
            row1: i,
            text_base: prefix[base + row0],
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: usize, end: usize) -> crate::img_evict::ImgSpan {
        crate::img_evict::ImgSpan {
            start,
            end,
            text_start: start,
            text_end: end,
            grid: (1, 2, 2),
            evict: true,
            img_tag: 1,
            pad_before: 0,
            pad_after: 0,
        }
    }

    #[test]
    fn pure_text_is_identity() {
        let ids: Vec<u32> = (0..20).collect();
        let p = plan(&ids, &[], &[], &[]).expect("plan");
        assert_eq!(p.ids, ids);
        assert_eq!(p.prefix, (0..=20).collect::<Vec<_>>());
        assert_eq!(p.ids.len(), p.prefix.len() - 1);
        assert_eq!(p.prefix[17], 17);
        let r = runs(&p.prefix, 5, 6).expect("runs");
        assert_eq!(
            r,
            vec![DraftTextRun {
                row0: 0,
                row1: 6,
                text_base: 5
            }]
        );
    }

    #[test]
    fn image_span_pad_and_special_are_skipped() {
        // [t0, pad, pad, t1, img, img, t2, vision_start, t3]
        let ids = vec![10, 11, 11, 12, 99, 99, 13, 77, 14];
        let p = plan(&ids, &[span(4, 6)], &[(1, 3)], &[77, 99]).expect("plan");
        assert_eq!(p.ids, vec![10, 12, 13, 14]);
        assert_eq!(p.prefix, vec![0, 1, 1, 1, 2, 2, 2, 3, 3, 4]);
        assert_ne!(p.ids.len(), p.prefix.len() - 1);
        // chunk 1..8: pad / t1 / img / t2 / vision_start
        let r = runs(&p.prefix, 1, 7).expect("runs");
        assert_eq!(
            r,
            vec![
                DraftTextRun {
                    row0: 2,
                    row1: 3,
                    text_base: 1
                },
                DraftTextRun {
                    row0: 5,
                    row1: 6,
                    text_base: 2
                },
            ]
        );
    }

    #[test]
    fn deleting_an_image_keeps_text_ring_identity() {
        // 旧: [t0, t1, img×3, t2, t3]；新: 删掉图片段 ⇒ [t0, t1, t2, t3]
        let old_ids = vec![10, 11, 99, 99, 99, 12, 13];
        let new_ids = vec![10, 11, 12, 13];
        let old = plan(&old_ids, &[span(2, 5)], &[], &[99]).expect("old");
        let new = plan(&new_ids, &[], &[], &[99]).expect("new");
        assert_eq!(old.ids, new.ids, "删图不改变文本序列");
        // 文本 token 的紧凑 position 也不变 ⇒ draft ring 可继续复用
        assert_eq!(old.prefix[1], new.prefix[1], "t1");
        assert_eq!(old.prefix[5], new.prefix[2], "t2");
        assert_eq!(old.prefix[6], new.prefix[3], "t3");
    }

    #[test]
    fn invalid_span_is_loud() {
        let e = plan(&[1, 2, 3], &[span(2, 4)], &[], &[]).expect_err("越界必须拒");
        assert!(format!("{e:?}").contains("越界"), "{e:?}");
    }
}
