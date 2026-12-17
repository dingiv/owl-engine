//! 生成长度预算 / 位置压实 / 槽位上界（纯函数）。

/// 生成相位 spec 档位（只用于 `generation_target_for` 的纯算式）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GenerationKind {
    None,
    Mtp,
    DFlash2,
}

/// **一个 pump 步内生成相位可能长到的最远 token 位**（纯函数；Phase 2）。
///
/// - 裸 decode / Dumb：`pos + d + 1`（verify 行）；
/// - MTP：`pos + 2d`（verify + 轮末 propose `pos+m+d`，`m ≤ d`）；
/// - DFlash2：`pos + 2d + 2`（propose `fp+block`，`fp=pos+m+1`、
///   `block=d+1`、`m ≤ d`）。
pub(crate) fn generation_target_for(pos: usize, depth: usize, kind: GenerationKind) -> usize {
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

/// **准入 alloc 面的 token 上界**(纯函数;与 `step_need`/`generation_target` **同一口径**)。
///
/// 为什么不能只算 `prompt + max_new`(2026-10-28 实测 `grant 额度不足` 的根因):
/// 产出预算约束的是**发射**位置(`pos ≤ prompt + max_new − 1`),但块表在
/// **最后一个 spec 轮**还要覆盖 verify 行与轮末 propose 链 —— 它们的位号
/// 翻过产出预算继续长(`pos + 2·depth + 2`,DFlash2)。旧 alloc 面按
/// `prompt + max_new` 折算页宽,恰好在"块边界对齐"的 prompt 上少算 1 页:
/// 111340 + 16 tok ⇒ 旧 3480 槽,实需 3481 槽 ⇒ 生成到第 12 个 token 时
/// 撞 `grant 额度不足` 而**整发 500**(台账 `26-10-28-位置定谳与三修` 同卷日志)。
///
/// 因此 alloc 面 = `generation_target_for(最后一个产出位)`，让"预留面"与
/// "增长面"共用同一个上界函数 —— 两处各算一次就是下一次同类事故。
pub(crate) fn chain_alloc_tokens(
    prompt_tokens: usize,
    max_new: usize,
    depth: usize,
    kind: GenerationKind,
) -> usize {
    let last_pos = prompt_tokens.saturating_add(max_new).saturating_sub(1);
    generation_target_for(last_pos, depth, kind)
}

/// **生成预算的最小保留量**(tok):剩余额度低于它 = 真溢出(连一个像样的
/// 工具调用/短答都放不下)⇒ 拒绝,让客户端压缩上下文。
///
/// 取 1024:pi 的工具调用单轮实测 200-500 tok(含 reasoning 可到 1k+),1k 是
/// "还能干活"的下限;低于它就算跑起来也是半截输出。
pub const _MIN_GEN_TOKENS: usize = 1024;

/// **预算收缩**(纯函数;2026-10-15;同日修复回归:下限检查误杀小预算档):
/// `base + max_new ≤ max_context_length` 是 KV 槽位硬约束,但**不因此拒绝** ——
/// 先按剩余额度收缩生成长度。
///
/// 语义两段(顺序有义,勿倒):
/// ① **请求本来就装得下 ⇒ 原样放行**(下限 `_MIN_GEN_TOKENS` 只约束
///    "需要收缩"的场景;曾无条件先查下限 ⇒ max_context_length < 1024 的档位
///    任何 submit 必拒 —— 全部 spec e2e 小预算门被误杀的根因);
/// ② 装不下 ⇒ 收缩:`room = max_context_length − base`;`room < _MIN_GEN_TOKENS`
///    ⇒ `Err((base, max_new))`(真溢出,客户端压缩上下文),否则
///    `Ok(room)`(此时 room < max_new,即收缩后额度)。
/// 预算收缩
pub fn budget_clamp(
    base: usize,
    max_new: usize,
    max_context_length: usize,
) -> std::result::Result<usize, (usize, usize)> {
    if base.saturating_add(max_new) <= max_context_length {
        return Ok(max_new);
    }
    let room = max_context_length.saturating_sub(base);
    if room < _MIN_GEN_TOKENS {
        return Err((base, max_new));
    }
    Ok(room)
}

/// **位置压实判定**（图片 leave-gap 的位置空洞用尽）。
///
/// `pos_hi` = 本 turn 已用到的最大 rope 位置（0 基）。本 turn 还要生成
/// `max_new` 枚 token ⇒ 会用到 `pos_hi+1 ..= pos_hi+max_new`；rope 表合法下标
/// 是 `0..pos_cap-1` ⇒ 安全条件 `pos_hi + max_new < pos_cap`。
///
/// 违反 ⇒ **本 turn 必须先压实**（位置账归零重算），否则核会越界读 rope 表
/// （`rope_f32.cu` 对 pos 无边界检查）。正常（非 gap）会话不可能触发：
/// token 预算保证 `pos_hi = n_tokens ≤ max_context_length < pos_cap`。
pub fn needs_consolidation(pos_hi: i32, max_new: usize, pos_cap: usize) -> bool {
    let pos_hi = pos_hi.max(0) as usize;
    pos_hi.saturating_add(max_new) >= pos_cap
}


#[cfg(test)]
mod budget_tests {
    //! 预算收缩单测(纯;工作区 pi 场景的实际数字)
    use super::{budget_clamp, _MIN_GEN_TOKENS};

    /// **位置压实触发边界**（2026-11-08 图片 gap 预留）：
    /// 安全条件 = `pos_hi + max_new < pos_cap`；`==` 已越界。
    #[test]
    fn consolidates_only_when_positions_would_overflow() {
        use super::needs_consolidation;
        // 262144 ctx + 0.5 预留 = 393216；leading gap 用到 393200 时：
        assert!(
            needs_consolidation(393_200, 16, 393_216),
            "末位 393216 越界"
        );
        assert!(
            !needs_consolidation(393_200, 15, 393_216),
            "末位 393215 安全"
        );
        // 边界：末位 = pos_cap-1 安全；= pos_cap 触发
        assert!(!needs_consolidation(98, 1, 100), "末位 99 安全");
        assert!(needs_consolidation(99, 1, 100), "末位 100 越界");
        assert!(!needs_consolidation(99, 0, 100), "prompt 末位 99 安全");
        assert!(needs_consolidation(100, 0, 100), "prompt 本身已越界");
        // 非 gap 会话：pos_hi = n_tokens ≤ max_context_length < pos_cap ⇒ 永不触发
        assert!(!needs_consolidation(262_144, 0, 393_216));
        // 负数/异常账不得 panic，按 0 处理
        assert!(!needs_consolidation(-5, 0, 10));
    }

    #[test]
    fn clamps_instead_of_rejecting() {
        // 工作区实测:prompt 26446 + 请求 8192 ⇒ 32768 装不下 → 收缩到 6322
        assert_eq!(budget_clamp(26446, 8192, 32768), Ok(32768 - 26446));
        // 装得下 ⇒ 原样(不动客户端请求)
        assert_eq!(budget_clamp(12723, 8192, 32768), Ok(8192));
        // 边界:刚好 = max_context_length ⇒ 可用 0 …… 但 0 < 下限 ⇒ 拒
        assert_eq!(budget_clamp(32768, 8192, 32768), Err((32768, 8192)));
        // 剩余恰好 = 下限 ⇒ 放行(边界语义:≥ 下限即可)
        assert_eq!(
            budget_clamp(32768 - _MIN_GEN_TOKENS, 8192, 32768),
            Ok(_MIN_GEN_TOKENS)
        );
        // 剩余 = 下限 − 1 ⇒ 拒(真溢出,客户端该压缩)
        assert_eq!(
            budget_clamp(32768 - _MIN_GEN_TOKENS + 1, 8192, 32768),
            Err((32768 - _MIN_GEN_TOKENS + 1, 8192))
        );
        // base 已 ≥ max_context_length(saturating)⇒ 拒,不 panic
        assert!(budget_clamp(99999, 8192, 32768).is_err());
        // 回归门(2026-10-15):**装得下 ⇒ 原样放行**,下限不倒查 ——
        // 小预算档(max_context_length < 1024)曾被无条件下限检查误杀,全部
        // spec e2e 门(spec_identity_gate 128 / awq27b 1024 / …)假红
        assert_eq!(budget_clamp(18, 48, 128), Ok(48));
        assert_eq!(budget_clamp(52, 16, 1024), Ok(16));
        assert_eq!(budget_clamp(0, 48, 64), Ok(48));
        // 装不下且 room < 下限 ⇒ 仍拒(round4 真溢出语义不变)
        assert_eq!(budget_clamp(18, 4096, 128), Err((18, 4096)));
    }
}

#[cfg(test)]
mod generation_target_tests {
    use super::{chain_alloc_tokens, generation_target_for, GenerationKind};

    /// Phase 2 的预留上界必须覆盖“verify + 轮末 propose”两段增长；
    /// 这些数字与 `draft.rs` 的 `fp/block`、`pos+m+depth` 同源。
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
            "MTP = verify + propose pos+m+d"
        );
        assert_eq!(
            generation_target_for(pos, d, GenerationKind::DFlash2),
            pos + 2 * d + 2,
            "DFlash2 = fp+block，m≤d"
        );
    }

    /// **alloc 面必须覆盖 spec 滑越**（2026-10-28 `grant 额度不足` 回归门）。
    ///
    /// 实测失败现场：`prompt=111340 / max_new=16 / depth=7 / DFlash2 /
    /// page=32`。最后一个产出位 = 111355，最后一个 spec 轮还要滑到
    /// `111355 + 16 = 111371` ⇒ 实需 `ceil(111371/32) = 3481` 槽；
    /// 旧式 `ceil((prompt+max_new)/32)` 只给 3480 ⇒ 生成到第 12 个 token 撞墙。
    #[test]
    fn alloc_face_covers_spec_round_overflow() {
        let (prompt, max_new, d, page) = (111_340usize, 16usize, 7usize, 32usize);
        let naive = prompt.saturating_add(max_new).div_ceil(page);
        let alloc = chain_alloc_tokens(prompt, max_new, d, GenerationKind::DFlash2).div_ceil(page);
        assert_eq!(naive, 3480, "旧式（少一页）");
        assert_eq!(alloc, 3481, "上界必须含 verify+propose 滑越");
        // 裸 decode（depth = 0）不滑越：与旧式**逐位相等**（不得白涨池占用）。
        for (p, m) in [(0usize, 1usize), (32, 32), (4096, 512), (111_340, 16)] {
            let alloc0 = chain_alloc_tokens(p, m, 0, GenerationKind::None).div_ceil(page);
            assert_eq!(
                alloc0,
                p.saturating_add(m).div_ceil(page).max(1),
                "depth=0 时 alloc 面 = 旧式（{p}+{m}）"
            );
        }
    }
}
