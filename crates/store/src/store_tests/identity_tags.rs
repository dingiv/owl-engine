//! 块身份（多模态/位置指纹）与 `KvStore` 前缀匹配的 store 内部门。
//!
//! 这些门原先放在 engine 的 `vision/img_evict.rs` 测试里，为了直接构造
//! `KvStore` 而把低层 `KvStore` 暴露到了 crate 外。`KvStore` 是
//! `StoreCore` 内部件（见 `arch.md`），门收回 store。

use crate::kv::KvStore;
use crate::{ImgSpan, Pos3};

const PAGE: usize = 32;

fn span(start: usize, end: usize, img_tag: u64) -> ImgSpan {
    ImgSpan {
        start,
        end,
        text_start: 0,
        text_end: 0,
        pad_before: 0,
        pad_after: 0,
        grid: (1, 8, 8),
        evict: true,
        img_tag,
    }
}

#[test]
fn different_image_content_never_shares_chain() {
    // text32 [img×64] text16 [img×64] text32 = 208 tok ⇒ 6 个整块
    let mut ids: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let s1 = ids.len();
    ids.extend(std::iter::repeat_n(99, 64));
    let e1 = ids.len();
    ids.extend((0..16).map(|i| 200 + i));
    let s2 = ids.len();
    ids.extend(std::iter::repeat_n(99, 64));
    let e2 = ids.len();
    ids.extend((0..32).map(|i| 300 + i));

    let spans = vec![span(s1, e1, 0), span(s2, e2, 0)];
    assert!(
        ImgSpan::block_tags(ids.len(), PAGE, &spans).is_empty(),
        "无指纹时必须是纯文本身份"
    );

    let mut spans_a = spans.clone();
    spans_a[0].img_tag = 0xAAAA_1111_2222_3333;
    spans_a[1].img_tag = 0xBBBB_4444_5555_6666;
    let mut spans_b = spans;
    spans_b[0].img_tag = 0xAAAA_1111_2222_3333;
    spans_b[1].img_tag = 0xCCCC_7777_8888_9999;
    let tags_a = ImgSpan::block_tags(ids.len(), PAGE, &spans_a);
    let tags_b = ImgSpan::block_tags(ids.len(), PAGE, &spans_b);

    let mut kv = KvStore::new(8, PAGE, 1 << 20, 16);
    let mut table = Vec::new();
    kv.ensure_for_len(&mut table, ids.len()).expect("块表");
    kv.register_chain_tagged(&ids, &table, &tags_a)
        .expect("登记 A");

    let hit_a = kv.match_prefix_tagged(&ids, &tags_a);
    assert_eq!(hit_a.matched_blocks, ids.len() / PAGE, "同图必须整链命中");
    let hit_b = kv.match_prefix_tagged(&ids, &tags_b);
    assert_eq!(
        hit_b.matched_blocks, 3,
        "换第二张图后复用面必须截到块 2 为止"
    );
    let hit_plain = kv.match_prefix_tagged(&ids, &[]);
    assert_eq!(
        hit_plain.matched_blocks, 1,
        "空 tags 只能复用纯文本块（宁少不错）"
    );
}

#[test]
fn position_signature_separates_gapped_and_compact_chains() {
    let ids: Vec<u32> = (0..4 * PAGE).map(|i| 1000 + i as u32).collect();
    let spans = vec![span(0, ids.len(), 0xA1)];
    let compact: Vec<Pos3> = (0..ids.len()).map(|i| [i as i32; 3]).collect();
    let old = ImgSpan::block_tags(ids.len(), PAGE, &spans);
    let compact_tags = ImgSpan::block_tags_pos(ids.len(), PAGE, &spans, &compact);
    assert_eq!(compact_tags, old, "紧凑位置必须逐字节复用旧身份");

    let mut gapped = compact.clone();
    for p in gapped.iter_mut().skip(2 * PAGE + 5) {
        p[0] += 100;
        p[1] += 100;
        p[2] += 100;
    }
    let gapped_tags = ImgSpan::block_tags_pos(ids.len(), PAGE, &spans, &gapped);

    let mut kv = KvStore::new(16, PAGE, 1 << 20, 16);
    let mut table = Vec::new();
    kv.ensure_for_len(&mut table, ids.len()).expect("块表");
    kv.register_chain_tagged(&ids, &table, &gapped_tags)
        .expect("登记 gapped 链");
    let hit = kv.match_prefix_tagged(&ids, &compact_tags);
    assert_eq!(
        hit.matched_blocks, 2,
        "紧凑位置只能复用洞前前缀，不得吃到 gapped 链"
    );
}
