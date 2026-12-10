//! **内存模型**(`context = "max"` 的核心;纯函数,无 GPU / 无权重)。
//!
//! 与引擎治理器(`crates/engine/src/state.rs` 的 `[vram-gov]`)**同一算式**:
//!
//! ```text
//! target_total = total × vram_budget
//! fixed        = gdn_row × (gdn_slots + snap_device_slots) + 图 slab 640MiB + warmup 138MiB
//! budget       = target_total − reserve − fixed − live(权重/运行底价)
//! cap          = budget / per_tok                （治理器会夹池到这个上限）
//! usable       = budget − activation − stability_margin
//! cap          = budget / per_tok                （治理器上限;物理池 = min(cap, ctx×并发)）
//! ```
//!
//! 治理器**不**知道 `activation`(chunk 工作集)与长跑泄漏,所以手写档要么
//! 过保守、要么 160k 跑 15 轮后撞 reserve(2026-10-20 现场)。本模块把这两项
//! 显式建模,`--check` 把每一项依据打出来。
//!
//! ## 校准(2026-10-20,单 3090 Ti + 27B AWQ-INT4 / FP8 KV / spec off)
//!
//! | ctx | 池 | 结果 |
//! |---:|---:|---|
//! | 112k | 3.5G | std 15/15 绿 |
//! | 128k | 4.0G | **15/15 绿(档位取此)** |
//! | 144k | 4.5G | 15/15 绿 |
//! | 160k | 5.0G | ~15 轮后撞 reserve(存量 turn 临时块泄漏) |
//!
//! 取 `activation = 0.60 GiB`(512+512 桶档实测 0.4–0.6)、
//! `stability_margin = 1.30 GiB`(覆盖已实测的泄漏曲线 + 激活抖动)⇒ 解出
//! **128k**(与 `profiles/qwen38_27b-3090.toml` 同档,便于 A/B 对拍)。
//! P2 的校准探测会把这套数字写回硬件档。

use serde::Serialize;

use super::intent::ModelProfile;

/// 长跑稳定裕度(已知 turn 临时块泄漏 + 激活抖动;P2 校准探测后收紧)
pub const STABILITY_MARGIN_BYTES: u64 = 1_300 << 20;
/// `context = "max"` 的向下取整粒度(token;避免 147,584 这类数字)
pub const CONTEXT_ROUND_TOKENS: usize = 4096;

/// 固定项分解(与 `[vram-gov] fixed_after=[...]` 同口径)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct FixedParts {
    pub gdn_grid: u64,
    pub gdn_snap: u64,
}

impl FixedParts {
    pub fn total(&self) -> u64 {
        self.gdn_grid + self.gdn_snap
    }
}

/// 一次估算的完整输入(全部为**最终**配置值,不是意图)
#[derive(Clone, Copy, Debug)]
pub struct MemoryInputs {
    pub total_bytes: u64,
    pub vram_budget: f64,
    pub reserve_bytes: u64,
    pub model: &'static ModelProfile,
    pub spec_dflash: bool,
    /// 主 KV 池每元素字节数(f16=2;fp8/int8=1)。**不用布尔表达格式**。
    pub kv_bytes_per_elem: usize,
    pub gdn_slots: usize,
    pub snap_device_slots: usize,
    /// 并发会话数(非超卖档池 = 上下文 × sessions;每会话一份整上下文预算)
    pub sessions: usize,
    /// TP world(1/2;2 = 权/KV/GDN 按卡摊,视觉塔每 rank 全量)
    pub tp_world: usize,
    /// 本档是否装视觉塔(权重每 rank 全量)
    pub vision: bool,
    pub activation_bytes: u64,
    pub activation_note: &'static str,
    pub stability_margin_bytes: u64,
}

/// 估算结果(`--check` / `--print-config` / 启动摘要共用)
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MemoryEstimate {
    pub total_bytes: u64,
    pub vram_budget: String,
    pub target_total_bytes: u64,
    pub reserve_bytes: u64,
    pub weights_bytes: u64,
    pub fixed: FixedParts,
    pub fixed_bytes: u64,
    pub per_tok_main: u64,
    pub per_tok_draft: u64,
    pub per_tok: u64,
    pub activation_bytes: u64,
    pub activation_note: String,
    pub stability_margin_bytes: u64,
    /// 治理器预算(不含 activation/margin)
    pub budget_bytes: u64,
    /// 治理器池上限(= budget / per_tok;物理池不会超过它)
    pub cap_tokens: usize,
    pub pool_tokens: usize,
    pub pool_bytes: u64,
    pub context_tokens: usize,
    pub non_overcommit: bool,
    /// `budget − activation − margin − pool`
    pub slack_bytes: i64,
    pub calibrated: bool,
    pub notes: Vec<String>,
}

impl MemoryEstimate {
    /// 估算使用的总占用(含 activation/margin)
    pub fn used_bytes(&self) -> u64 {
        self.weights_bytes
            + self.fixed_bytes
            + self.pool_bytes
            + self.activation_bytes
            + self.stability_margin_bytes
    }
}

/// 激活面(按 chunk+tail 的桶档查表;上界超过 1024 = 无桶 eager)
///
/// 数值来自 2026-10-20 单 3090 Ti / 27B 实测(chunk 512 档峰 0.4–0.6G,
/// chunk 1024 档 0.8–1.2G,无桶 2048 块 ~1.6G);取各档上界。
// ── prefill 瞬态预算的**实测锚点**（2026-12-14，41:00 单 3090 Ti，MTP 档）──
//
// 探针：请求进行中每 20 ms 采 `/debug/vram` 的 `used_physical_mib`，取峰值 − 稳态。
//   chunk=2048，提示 1768 / 3490 tok ⇒ **448 / 448 MiB**（与提示长度无关）
//   chunk=1024，提示 3490 tok      ⇒ **224 MiB**
// ⇒ 实测瞬态 = `chunk × 7/32 MiB`（**零截距**，斜率 0.21875 MiB/tok 两档一致）。
//
// 旧公式 `chunk×11/32 + 192`（2048 ⇒ 896 / 1024 ⇒ 544）是实测的 **2.0~2.4×**，
// 而它**直接决定 ctx 上限**：可服务 ctx = 预算 cap − 瞬态（token 折算）。
// 过度保守 = 白丢一半上下文（41:00 实测 37.7k vs 58k）。
//
// 取值 = **实测 × 1.5**（覆盖 verify 宽窗口/batch/VLM 等未测面）：
//   `chunk × 21/64 + 64`（2048 ⇒ 736，1024 ⇒ 400）。
/// **prefill 瞬态预算**（代码派生；chunk 2048 ⇒ 736MiB，1024 ⇒ 400MiB）。
///
/// **两个消费者同一产地**：池容量求解（engine）与运行时 vram-guard 的"可用余量"
/// （cuda）。2026-11-16 前 guard 不扣它 ⇒ 池吃满后驱动 free 正好卡在 reserve 上，
/// prefill 工作区（marlin/图像 merge）被拒发、进而挂死（图像 prefill 自旋立案）。
///
/// **改这个函数必须同时更新上面的实测锚点**（`prefill_transient_covers_measurement`
/// 单测会把"估计 < 实测×1.4"当场判红）。
pub fn prefill_transient_mb(chunk_tokens: usize) -> u64 {
    // 实测 `chunk×7/32` × 1.5 + 64 MiB 固定余量（图执行尾差/碎片）
    (chunk_tokens as u64 * 21).div_ceil(64) + 64
}

/// **实测锚点**（MiB）：`(chunk, 实测峰值)` —— 单测据此守住"估计 ≥ 实测 × 1.4"。
pub const PREFILL_TRANSIENT_MEASURED_MB: &[(usize, u64)] = &[(1024, 224), (2048, 448)];

pub fn activation_for(chunk: usize, tail_merge: usize) -> (u64, &'static str) {
    // ① 上界超过桶阶梯顶 ⇒ 该块没有桶图,走 eager(1.6–1.8G);
    // ② 否则按**最大块**分档(512+512 仍按 512 档 —— 尾块合并只在末块发生,
    //    实测峰值由常规 512 块主导,见档位实测 0.4–0.6G)。
    let upper = chunk.saturating_add(tail_merge);
    let block = chunk.max(tail_merge);
    if upper > 1024 {
        (
            1_700 << 20,
            "chunk+tail>1024(无对应桶 ⇒ eager;激活约 1.6–1.8G)",
        )
    } else if block > 512 {
        (1_050 << 20, "最大块≤1024(1024 桶档;激活约 0.8–1.2G)")
    } else {
        (600 << 20, "最大块≤512(512 桶档;激活约 0.4–0.6G)")
    }
}

/// 治理器预算与固定项(纯算式;`context` 求解与实际校验共用)
/// 本档每卡权重(TP 摊分;视觉塔每 rank 全量)
pub fn weights_bytes(inp: &MemoryInputs) -> u64 {
    let p = inp.model;
    let world = inp.tp_world.max(1) as u64;
    let base = if world == 2 && p.weights_base_tp2_bytes > 0 {
        p.weights_base_tp2_bytes
    } else {
        p.weights_base_bytes / world
    };
    let draft = if inp.spec_dflash {
        if world == 2 && p.draft_weights_tp2_bytes > 0 {
            p.draft_weights_tp2_bytes
        } else {
            p.draft_weights_bytes / world
        }
    } else {
        0
    };
    base + draft
        + if inp.vision {
            p.vision_weights_bytes
        } else {
            0
        }
}

/// 本档每卡每 token KV(主池 + 草稿池都按 world 摊)
pub fn per_tok_bytes(inp: &MemoryInputs) -> u64 {
    let world = inp.tp_world.max(1) as u64;
    (inp.model.kv_bytes_per_token(inp.kv_bytes_per_elem)
        + if inp.spec_dflash {
            inp.model.draft_bytes_per_token()
        } else {
            0
        })
        / world
}

pub fn budget_parts(inp: &MemoryInputs) -> (FixedParts, u64, u64, usize) {
    let world = inp.tp_world.max(1) as u64;
    let gdn_row = inp.model.gdn_row_bytes() / world;
    let fixed = FixedParts {
        gdn_grid: gdn_row * inp.gdn_slots as u64,
        gdn_snap: gdn_row * inp.snap_device_slots as u64,
    };
    let target_total = (inp.total_bytes as f64 * inp.vram_budget) as u64;
    let weights = weights_bytes(inp);
    let spend = inp.reserve_bytes + fixed.total() + weights;
    let budget = target_total.saturating_sub(spend);
    let per_tok = per_tok_bytes(inp);
    let cap = (budget / per_tok.max(1)) as usize;
    (fixed, target_total, budget, cap)
}

/// `context = "max"` 求解(非超卖:ctx = pool;超卖:ctx = model_max,pool = 预算)
///
/// 返回 `(context_tokens, pool_tokens, cap_tokens)`。
/// 求解失败(预算装不下一个 4k 块)⇒ Err 带完整账目。
pub fn solve_max(
    inp: &MemoryInputs,
    model_max: usize,
    overcommit: bool,
) -> Result<(usize, usize, usize), String> {
    let (fixed, _target_total, budget, cap) = budget_parts(inp);
    let reserve_for_pool = inp.activation_bytes + inp.stability_margin_bytes;
    if budget <= reserve_for_pool {
        return Err(format!(
            "内存模型无解:治理器预算 {:.2}G ≤ 激活 {:.2}G + 稳定裕度 {:.2}G\n\
             (total {:.2}G × {:.0}% − reserve {:.2}G − fixed {:.2}G − weights {:.2}G)\n\
             建议:减小 prefill_chunk / 关闭 reuse / 换更小模型或更大卡",
            budget as f64 / GB,
            inp.activation_bytes as f64 / GB,
            inp.stability_margin_bytes as f64 / GB,
            inp.total_bytes as f64 / GB,
            inp.vram_budget * 100.0,
            inp.reserve_bytes as f64 / GB,
            fixed.total() as f64 / GB,
            crate::config::memory::weights_bytes(inp) as f64 / GB,
        ));
    }
    let usable = budget - reserve_for_pool;
    let per_tok = per_tok_bytes(inp);
    let sessions = inp.sessions.max(1) as u64;
    let raw = (usable / (per_tok.max(1) * sessions)) as usize;
    let rounded = raw / CONTEXT_ROUND_TOKENS * CONTEXT_ROUND_TOKENS;
    if rounded == 0 {
        return Err(format!(
            "内存模型无解:可用 {:.2}G / 每 token {}B < {} token(最小粒度)\n\
             建议:减小 prefill_chunk / 关闭 reuse / 降 kv 精度",
            usable as f64 / GB,
            per_tok,
            CONTEXT_ROUND_TOKENS
        ));
    }
    if overcommit {
        // 逻辑上下文可到模型上限;设备池只装工作集
        Ok((model_max, rounded.min(cap), cap))
    } else {
        // 池是**全局**容量:每个会话都可能吃满上下文 ⇒ pool = ctx × sessions
        let ctx = rounded.min(model_max);
        Ok((ctx, ctx.saturating_mul(inp.sessions.max(1)), cap))
    }
}

/// 用**最终**配置值算一份完整估算(显式 ctx 也走这里)
///
/// `context_tokens` 由 resolver 定;`pool_tokens` 只是逻辑下限(物理池 = min(cap, ctx×并发))。
/// 本函数只负责对账与告警。
pub fn estimate(
    inp: &MemoryInputs,
    context_tokens: usize,
    pool_tokens: usize,
    non_overcommit: bool,
) -> Result<MemoryEstimate, String> {
    let (fixed, target_total, budget, cap) = budget_parts(inp);
    let world = inp.tp_world.max(1) as u64;
    let per_tok_main = inp.model.kv_bytes_per_token(inp.kv_bytes_per_elem) / world;
    let per_tok_draft = if inp.spec_dflash {
        inp.model.draft_bytes_per_token() / world
    } else {
        0
    };
    let per_tok = per_tok_main + per_tok_draft;
    let pool_bytes = pool_tokens as u64 * per_tok;
    let mut notes: Vec<String> = Vec::new();

    // ① 上下文超出治理器池上限(硬):非超卖档池会被夹 ⇒ 请求到不了 max_context_length
    if non_overcommit && context_tokens > cap {
        return Err(format!(
            "上下文 {} tok 超过治理器池上限 {} tok(预算 {:.2}G / 每 token {}B)\n\
             —— 非超卖档池必须装得下整条上下文;请降 context / 减小 prefill_chunk / 关 reuse,\n\
             或改用 `[intent].kvmem = \"overcommit\"`(池小于上下文,需宿主腿)",
            context_tokens,
            cap,
            budget as f64 / GB,
            per_tok
        ));
    }
    // ② 逻辑池(上下文×并发)超过 cap:物理池会被夹到 cap;超卖档属预期
    // ③ 逻辑池小于 cap:物理池按逻辑池(上下文×并发)封顶,不再吃满整卡
    if pool_tokens > cap {
        notes.push(format!(
            "逻辑池 {} tok > 治理器上限 {} tok ⇒ 物理池自动取 {} tok(超卖档属预期)",
            pool_tokens, cap, cap
        ));
    }
    // ③ 稳定裕度不足(144k 实测可跑,但长跑泄漏可能撞 reserve;响亮告警)
    let slack = budget as i64
        - inp.activation_bytes as i64
        - inp.stability_margin_bytes as i64
        - pool_bytes as i64;
    if slack < 0 {
        notes.push(format!(
            "余量 {:.2}G < 激活+稳定裕度 {:.2}G(超出 {:.2}G)—— \
             短测通常可跑;长跑 turn 临时块泄漏可能撞 reserve(另案修 TurnEnd)",
            (budget as f64 - pool_bytes as f64) / GB,
            (inp.activation_bytes + inp.stability_margin_bytes) as f64 / GB,
            (-slack) as f64 / GB
        ));
    }
    if !inp.model.calibrated {
        notes.push(format!(
            "模型 {} 的权重字节为保守估计(未实测校准),context=max 可能偏小",
            inp.model.key
        ));
    }
    Ok(MemoryEstimate {
        total_bytes: inp.total_bytes,
        vram_budget: format!("{:.0}%", inp.vram_budget * 100.0),
        target_total_bytes: target_total,
        reserve_bytes: inp.reserve_bytes,
        weights_bytes: weights_bytes(inp),
        fixed,
        fixed_bytes: fixed.total(),
        per_tok_main,
        per_tok_draft,
        per_tok,
        activation_bytes: inp.activation_bytes,
        activation_note: inp.activation_note.to_string(),
        stability_margin_bytes: inp.stability_margin_bytes,
        budget_bytes: budget,
        cap_tokens: cap,
        pool_tokens,
        pool_bytes,
        context_tokens,
        non_overcommit,
        slack_bytes: slack,
        calibrated: inp.model.calibrated,
        notes,
    })
}

const GB: f64 = 1073741824.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::intent::{QWEN38_27B_AWQ, RTX_3090TI_24G};

    fn inputs(kv_1byte: bool, chunk: usize, tail: usize, snap_device_slots: usize) -> MemoryInputs {
        let (act, note) = activation_for(chunk, tail);
        MemoryInputs {
            total_bytes: RTX_3090TI_24G.total_bytes,
            vram_budget: 0.99,
            // 2026-11-16:图执行/warmup 已并入 vram_reserve(原 256+320+138)。
            reserve_bytes: 714 << 20,
            model: &QWEN38_27B_AWQ,
            spec_dflash: false,
            kv_bytes_per_elem: if kv_1byte { 1 } else { 2 },
            gdn_slots: 1,
            snap_device_slots,
            sessions: 1,
            tp_world: 1,
            vision: false,
            activation_bytes: act,
            activation_note: note,
            stability_margin_bytes: STABILITY_MARGIN_BYTES,
        }
    }

    /// 3090 Ti + 27B/fp8/spec off/512+512:`context="max"` 在合并预留后
    /// 解出 140k(仅估算器口径;物理池仍由引擎按 free 定)。
    #[test]
    fn max_context_solves_after_merged_reserve() {
        let inp = inputs(true, 512, 512, 0);
        let (fixed, _target, budget, cap) = budget_parts(&inp);
        // fixed 只剩真实 GDN 分配;图/warmup 在 reserve(714MiB)内。
        assert_eq!(
            fixed.total(),
            (148 << 20) + (1 << 19),
            "fixed = GDN 格+快照 148.5 MiB"
        );
        assert!(
            (budget as f64 / GB - 6.26).abs() < 0.02,
            "budget={:.3}G 应 ≈6.26G(2026-11-16 合并预留后)",
            budget as f64 / GB
        );
        assert!((200_000..210_000).contains(&cap), "cap={cap}");
        let (ctx, pool, _) = solve_max(&inp, QWEN38_27B_AWQ.geom.max_pos, false).expect("有解");
        assert_eq!(ctx, 143_360, "合并预留后:激活 0.60G + 裕度 1.30G");
        assert_eq!(pool, ctx, "非超卖档池 = 上下文");
    }

    /// 160k 必须被判为"裕度不足"(实测 15 轮后撞 reserve),但**不拒启**
    /// —— 显式覆盖是高级面,`--check` 只告警。
    #[test]
    fn explicit_160k_warns_but_does_not_reject() {
        let inp = inputs(true, 512, 512, 0);
        let e = estimate(&inp, 163_840, 163_840, true).expect("显式覆盖不拒");
        assert!(e.slack_bytes < 0, "160k 应余量不足:{e:?}");
        assert!(
            e.notes.iter().any(|n| n.contains("稳定裕度")),
            "{:?}",
            e.notes
        );
        assert_eq!(e.pool_bytes, 163_840 * 32768);
    }

    /// 上下文超过治理器上限 = 硬拒(非超卖档池会被夹 ⇒ 请求到不了 max_context_length)
    #[test]
    fn context_over_governor_cap_is_rejected() {
        let inp = inputs(true, 512, 512, 0);
        let cap = budget_parts(&inp).3;
        let e = estimate(&inp, cap + 4096, cap + 4096, true).expect_err("超 cap 必拒");
        assert!(e.contains("超过治理器池上限"), "{e}");
    }

    /// 并发会话:池是全局容量 ⇒ pool = ctx × sessions,单会话上下文按并发切分
    #[test]
    fn concurrency_splits_context_budget() {
        let mut inp = inputs(true, 512, 512, 0);
        inp.sessions = 2;
        let (ctx, pool, cap) = solve_max(&inp, QWEN38_27B_AWQ.geom.max_pos, false).expect("有解");
        assert_eq!(ctx, 69_632, "合并预留后:单会话 139k / 双会话 ≈69k");
        assert_eq!(pool, ctx * 2, "池必须装得下两条满上下文");
        assert!(pool <= cap, "pool={pool} cap={cap}");
        let e = estimate(&inp, ctx, pool, true).expect("估");
        assert_eq!(e.pool_tokens, 139_264);
        assert!(e.slack_bytes >= 0, "{e:?}");
    }

    /// 激活表:桶上界 >1024 必须走 eager 上界(切尾块 OOM 的回归门)
    #[test]
    fn activation_steps_at_bucket_top() {
        assert_eq!(activation_for(512, 0).0, 600 << 20);
        assert_eq!(activation_for(512, 512).0, 600 << 20);
        assert_eq!(activation_for(1024, 0).0, 1_050 << 20);
        assert_eq!(activation_for(1024, 1024).0, 1_700 << 20);
        assert!(activation_for(1024, 1024).1.contains("无对应桶"));
    }

    /// spec=dflash:草稿权重 + 草稿池都要进账(否则 context=max 会高估)
    #[test]
    fn dflash_accounts_draft_weights_and_pool() {
        let mut inp = inputs(true, 512, 512, 1);
        inp.spec_dflash = true;
        let e = estimate(&inp, 32768, 32768, true).expect("估");
        assert_eq!(e.per_tok_main, 32768);
        assert_eq!(e.per_tok_draft, 20480);
        assert_eq!(e.per_tok, 53248);
        assert_eq!(e.weights_bytes, (16_650 + 1_290) << 20);
        assert_eq!(
            e.fixed.gdn_snap, 155_713_536,
            "snap_device_slots=1 ⇒ 一条 148.5 MiB"
        );
    }
}

#[cfg(test)]
mod prefill_transient_tests {
    use super::*;

    /// **实测锚点门**：估计必须覆盖实测峰值 × 1.4（安全系数下限），
    /// 同时不许超过实测 × 2.2（过度保守会把 ctx 白丢一半）。
    /// 改公式或补新实测点都必须过这扇门。
    #[test]
    fn prefill_transient_covers_measurement() {
        for &(chunk, measured) in PREFILL_TRANSIENT_MEASURED_MB {
            let est = prefill_transient_mb(chunk);
            assert!(
                est as f64 >= measured as f64 * 1.4,
                "chunk={chunk}: 估计 {est}MiB < 实测 {measured}×1.4 —— 瞬态可能不够（会 OOM/拒发）"
            );
            assert!(
                (est as f64) <= measured as f64 * 2.2,
                "chunk={chunk}: 估计 {est}MiB > 实测 {measured}×2.2 —— 过度保守会白丢 ctx"
            );
        }
    }

    /// 单调性 + 与 chunk 线性的形状（写死一次，防有人改成常数/阶跃）。
    #[test]
    fn prefill_transient_is_linear_in_chunk() {
        assert!(prefill_transient_mb(1024) < prefill_transient_mb(2048));
        assert!(prefill_transient_mb(0) <= prefill_transient_mb(1));
    }
}
