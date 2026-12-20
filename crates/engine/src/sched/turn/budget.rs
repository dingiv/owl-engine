//! 生成长度预算 / 位置压实 / 槽位上界（纯函数）。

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
