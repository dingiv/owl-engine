//! **生成相位槽位上界**（store 唯一产地；2026-12-22 硬边界）。
//!
//! engine 只报投机档位/深度事实；verify 行与轮末 propose 链会越过产出预算
//! 继续长，因此准入 alloc 面必须与 `step_need`/`generation_target` 共用同一
//! 上界算式。算式留在这里，engine 不再自行推导。

/// 生成相位 spec 档位（只用于 [`generation_target_for`] 的纯算式）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationKind {
    /// 无投机（裸 decode / Dumb）。
    None,
    /// MTP：verify + 轮末 propose。
    Mtp,
    /// DFlash2：verify + propose block。
    DFlash2,
}

/// **一个 pump 步内生成相位可能长到的最远 token 位**（纯函数）。
///
/// - 裸 decode / Dumb：`pos + d + 1`（verify 行）；
/// - MTP：`pos + 2d`（verify + 轮末 propose `pos+m+d`，`m ≤ d`）；
/// - DFlash2：`pos + 2d + 2`（propose `fp+block`，`fp=pos+m+1`、
///   `block=d+1`、`m ≤ d`）。
pub fn generation_target_for(pos: usize, depth: usize, kind: GenerationKind) -> usize {
    if depth == 0 {
        return pos.saturating_add(1);
    }
    match kind {
        GenerationKind::DFlash2 => pos
            .saturating_add(depth.saturating_mul(2))
            .saturating_add(2),
        GenerationKind::Mtp => pos.saturating_add(depth.saturating_mul(2)),
        GenerationKind::None => pos.saturating_add(depth).saturating_add(1),
    }
}

/// **准入 alloc 面的 token 上界**（纯函数；与 `step_need` 同一口径）。
///
/// 产出预算约束的是**发射**位置（`pos ≤ prompt + max_new − 1`），但块表在
/// **最后一个 spec 轮**还要覆盖 verify 行与轮末 propose 链 —— 它们的位号
/// 翻过产出预算继续长。旧 alloc 面按 `prompt + max_new` 折算页宽，恰好在
/// "块边界对齐"的 prompt 上少算 1 页 ⇒ 生成到中途撞 `grant 额度不足`。
pub fn chain_alloc_tokens(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
) -> usize {
    let last_pos = prompt_tokens.saturating_add(max_new).saturating_sub(1);
    generation_target_for(last_pos, depth, kind)
}

/// **准入 alloc 面的页数上界**（store 唯一换算）。
pub fn chain_alloc_slots(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
    page: usize,
) -> usize {
    chain_alloc_tokens(prompt_tokens, max_new, depth, kind)
        .div_ceil(page.max(1))
        .max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_spec_round_growth_upper_bounds() {
        let pos = 100usize;
        let d = 7usize;
        assert_eq!(
            generation_target_for(pos, 0, GenerationKind::DFlash2),
            pos + 1,
            "depth=0 ⇒ 只有当前 token"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::None),
            pos + d + 1,
            "裸 decode / Dumb = verify 行"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::Mtp),
            pos + 2 * d,
            "MTP = verify + propose"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::DFlash2),
            pos + 2 * d + 2,
            "DFlash2 = verify + propose block"
        );
    }

    #[test]
    fn chain_alloc_covers_last_spec_round() {
        let (prompt, max_new, d, page) = (111_340usize, 16usize, 16usize, 32usize);
        let alloc = chain_alloc_slots(prompt, max_new, d, GenerationKind::DFlash2, page);
        assert_eq!(alloc, 3481, "块边界对齐的 prompt 必须覆盖末轮 propose 越界");
        let (p, m, d0) = (31usize, 1usize, 0usize);
        assert_eq!(chain_alloc_slots(p, m, d0, GenerationKind::None, page), 1);
        let d2 = 2usize;
        let alloc2 = chain_alloc_slots(p, m, d2, GenerationKind::DFlash2, page);
        assert_eq!(alloc2, 2);
    }
}
