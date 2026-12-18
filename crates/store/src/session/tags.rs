//! 块身份的多模态/位置指纹（`owl_store::BlockTag` 的唯一产地）。

use super::{ImgSpan, Pos3};

impl ImgSpan {
    /// **块多模态指纹**（按页折叠；对象入口）。
    pub fn block_tags(token_len: usize, page: usize, spans: &[ImgSpan]) -> Vec<u64> {
        block_tags(token_len, page, spans)
    }

    /// **块多模态 + 位置指纹**（对象入口）。
    pub fn block_tags_pos(
        token_len: usize,
        page: usize,
        spans: &[ImgSpan],
        positions: &[Pos3],
    ) -> Vec<u64> {
        block_tags_pos(token_len, page, spans, positions)
    }
}

/// 按页折叠图像 span 指纹，生成每页的块 tag（无图像 span 时为空）。
pub fn block_tags(token_len: usize, page: usize, spans: &[ImgSpan]) -> Vec<u64> {
    if page == 0 || spans.iter().all(|s| s.img_tag == 0) {
        return Vec::new();
    }
    let n = token_len / page;
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0u64; n];
    for s in spans {
        if s.img_tag == 0 {
            continue;
        }
        let lo = s.start / page;
        let hi = s.end.saturating_sub(1) / page;
        for slot in out.iter_mut().take((hi + 1).min(n)).skip(lo) {
            *slot = fold_tag(*slot, s.img_tag);
        }
    }
    out
}

fn fold_tag(acc: u64, tag: u64) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    (acc ^ tag).wrapping_mul(PRIME).rotate_left(7)
}

/// 在 [`block_tags`] 之上叠加非默认位置指纹（位置全为默认时不额外改动）。
pub fn block_tags_pos(
    token_len: usize,
    page: usize,
    spans: &[ImgSpan],
    positions: &[Pos3],
) -> Vec<u64> {
    let mut tags = block_tags(token_len, page, spans);
    let n = token_len.checked_div(page).unwrap_or(0);
    if n == 0 || positions.len() < n * page {
        return tags;
    }
    let positioned = positions
        .iter()
        .take(n * page)
        .enumerate()
        .any(|(i, p)| *p != [i as i32; 3]);
    if !positioned {
        return tags;
    }
    if tags.is_empty() {
        tags.resize(n, 0);
    }
    for (b, slot) in tags.iter_mut().enumerate().take(n) {
        let mut acc = *slot;
        let mut block_positioned = false;
        for (off, p) in positions[b * page..(b + 1) * page].iter().enumerate() {
            let idx = b * page + off;
            if *p == [idx as i32; 3] {
                continue;
            }
            block_positioned = true;
            let sig = (p[0] as u32 as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(17)
                ^ (p[1] as u32 as u64)
                    .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                    .rotate_left(31)
                ^ (p[2] as u32 as u64)
                    .wrapping_mul(0x1656_67B1_9E37_79F9)
                    .rotate_left(47)
                ^ (idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
                | 1;
            acc = fold_tag(acc, sig);
        }
        if block_positioned {
            *slot = acc;
        }
    }
    tags
}
