//! 图像感知的页块身份（块指纹）计算。

use owl_store::Store;

/// 本轮块指纹（仅执行域内部使用）。
pub(crate) fn turn_block_tags(
    ingress: &crate::sched::turn::TurnLedger,
    store: &Store,
    sid: u64,
    page: usize,
) -> Vec<owl_store::BlockTag> {
    if let Some(act) = ingress.active_slice().iter().find(|a| a.session_id == sid) {
        let total = act.prompt_ids.len() + act.out.len();
        return owl_store::ImgSpan::block_tags_pos(total, page, &act.img_spans, &act.positions);
    }
    let (Ok(tokens), Ok(spans), Ok(positions)) = (
        store.session_tokens(sid),
        store.session_img_spans(sid),
        store.session_positions(sid),
    ) else {
        return Vec::new();
    };
    owl_store::ImgSpan::block_tags_pos(tokens.len(), page, spans, positions)
}

/// 同上，但把 spec 轮内已提交、尚未进 `act.out` 的尾 token 也算进块身份。
pub(crate) fn turn_block_tags_with_tail(
    ingress: &crate::sched::turn::TurnLedger,
    store: &Store,
    sid: u64,
    page: usize,
    tail: &[u32],
) -> Vec<owl_store::BlockTag> {
    let Some(act) = ingress.active_slice().iter().find(|a| a.session_id == sid) else {
        return turn_block_tags(ingress, store, sid, page);
    };
    let total = act.prompt_ids.len() + act.out.len() + tail.len();
    let mut positions = act.positions.clone();
    if positions.len() < total {
        let base = act.next_rope_pos;
        positions.extend((0..total - positions.len()).map(|i| [base.saturating_add(i as i32); 3]));
    }
    owl_store::ImgSpan::block_tags_pos(total, page, &act.img_spans, &positions)
}
