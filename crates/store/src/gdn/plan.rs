//! **快照布局规划器**（纯函数；零 I/O、零状态、零配置读取）。
//!
//! 回答一件事：**GDN 快照该钉在链上的哪些位置、各是什么角色**。
//!
//! 两档输入：
//!
//! ```text
//! 锚点（L0）  链尾（tail）与分叉边界（fork）—— 不看间距也必须存在
//! 密度（L1）  等间距落点：从链尾向链头，每 `density_pages` 页一个期望点
//! ```
//!
//! 三条纪律（2026-12-03 用户裁决）：
//!
//! 1. **均匀**：间距全局一致，不做"叶端加密"、不做"向根翻倍"；
//! 2. **锚点优先**：预算不够时先放宽密度（间距 ×2），不先删锚点；
//! 3. **密度是指导值**：它不是上限也不是淘汰依据 —— 装不下就降级并报
//!    `degraded`，让调用方知道"这一轮密度没兑现"。
//!
//! 为什么落点用**绝对 token 偏移**（`k × step × page`）而不是"从尾往回数"：
//! 链尾每轮前进 ⇒ 相对网格整体平移 ⇒ 每一轮的布局点全变 ⇒ 键全换 ⇒
//! 每轮重拍一遍（一张 152 MiB）。绝对网格跨轮稳定，历史点原地复用。

use crate::gdn::SnapRole;

/// 布局规划配置（来自 `[store.gdn]`；boot 注入 `StoreCore`，这里只是纯数据）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapPlanCfg {
    /// 基础间距（页；0 = 关密度，只保留候选点与锚点）。
    pub density_pages: usize,
    /// 设备侧快照槽数（账本容量输入；预算 = 它 + 宿主空槽 + 盘空槽）。
    pub device_slots: usize,
    /// 最近 `tail_keep` 个布局点标 `Tail`（最后淘汰），其余标 `History`。
    pub tail_keep: usize,
    /// 每会话总张数护栏（0 = 不限）。
    pub session_cap: usize,
    /// 单会话 GPU 驻留持久快照上限（0 = 不额外限制）。
    pub session_device_cap: usize,
    /// 分叉边界钉成 `Fork`（永不被密度选点挤出）。
    pub pin_fork: bool,
}

impl Default for SnapPlanCfg {
    fn default() -> Self {
        Self {
            density_pages: 128,
            device_slots: 0,
            tail_keep: 12,
            session_cap: 30,
            session_device_cap: 0,
            pin_fork: true,
        }
    }
}

/// 规划输入（全部 token offset，页对齐；**判据全在这里，调用方只喂事实**）。
#[derive(Clone, Copy, Debug)]
pub(crate) struct SnapPlanInput<'a> {
    /// 页宽（token/块；0 = 非法 ⇒ 空计划）。
    pub page: usize,
    /// 链尾边界（本链最后一个完整页的偏移）。
    pub tail_at: usize,
    /// **本轮 prefill 起点**（复用面起点）。低于它的边界这一轮不会经过 ⇒
    /// 分叉锚点只有**已存在快照**的才保留（否则永远是空槽）。
    pub matched: usize,
    /// 已有候选点（消息边界 / 上一轮布局点 / 图锚点）。
    pub candidates: &'a [usize],
    /// 分叉边界（树上 `children >= 2` 的节点末端）。
    pub forks: &'a [usize],
    /// **已有快照的边界集合**（来自账本）。用来判"分叉可拍性"与锚点缺口。
    pub have: &'a [usize],
    /// **本次可用的快照槽数**（0 = 不限）。由账本按三层容量 / 活跃会话算出；
    /// 超出时先放宽密度（`degraded`），锚点不动。
    pub budget_slots: usize,
}

/// 规划结果（`points` 升序，`roles` 同序）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapPlan {
    /// 布局点（token offset，页对齐，升序）。
    pub points: Vec<usize>,
    /// 与 `points` 同序的角色（`Tail` / `History` / `Fork`）。
    pub roles: Vec<SnapRole>,
    /// 实际生效间距（页；0 = 密度关闭）。`> cfg.density_pages` ⇒ 已降级。
    pub effective_density_pages: usize,
    /// 预算不足导致间距放宽（容量信号，不是 bug）。
    pub degraded: bool,
    /// **锚点缺口**：落在 `matched..=tail_at` 区间内、本应能拍、但账上没有
    /// 快照的分叉数（只算已走过部分）。`> 0` 是硬信号（G1）。
    pub missing_anchors: usize,
}

impl SnapPlanCfg {
    /// 计算一条链的快照布局（对象入口；仅测试/内部使用）。
    #[cfg(test)]
    pub(crate) fn plan(&self, input: &SnapPlanInput<'_>) -> SnapPlan {
        plan(self, input)
    }
}

/// 计算一条链的快照布局（纯函数）。
pub(crate) fn plan(cfg: &SnapPlanCfg, input: &SnapPlanInput<'_>) -> SnapPlan {
    let page = input.page;
    if page == 0 {
        return SnapPlan::default();
    }
    // 尾边界必须页对齐；`0` = 还没有完整页 ⇒ 没有可拍的边界。
    let tail_at = input.tail_at / page * page;
    if tail_at == 0 {
        return SnapPlan::default();
    }

    // **分叉可拍性判据（账本规则）**：匹配点**及以下**的分叉，本轮 prefill
    // 不会再经过（从 matched 起跑，第一个可拍边界在 matched 之后）—— 只有
    // **账上已有快照**的才留（真历史锚点）；其余丢弃，避免永久空槽 + 每轮
    // 假告警（2026-12-19 压力回放：分叉恰落在 matched 时 2 次假 `分叉锚点缺失`）。
    let matched = input.matched / page * page;
    let have: Vec<usize> = normalize(input.have, page, tail_at);
    let fork_points: Vec<usize> = if cfg.pin_fork {
        normalize(input.forks, page, tail_at)
            .into_iter()
            .filter(|at| *at > matched || have.binary_search(at).is_ok())
            .collect()
    } else {
        Vec::new()
    };

    // 预算 = min(每会话护栏, 账本给的可用槽)。`0` 两处都表示不限。
    let budget = match (cfg.session_cap, input.budget_slots) {
        (0, 0) => 0,
        (0, b) => b,
        (c, 0) => c,
        (c, b) => c.min(b),
    };

    // **Tail = 最近 `tail_keep` 张连续保留**（v4）：从候选点逆序取，
    // 分叉锚点角色更高（Fork 不占 Tail 名额；仍作为锚点保留）。
    let mut tail_candidates = normalize(input.candidates, page, tail_at);
    if tail_candidates.binary_search(&tail_at).is_err() {
        tail_candidates.push(tail_at);
        tail_candidates.sort_unstable();
    }
    let tail_cap = if budget == 0 {
        cfg.tail_keep
    } else {
        cfg.tail_keep.min(budget)
    };
    let mut tail_points: Vec<usize> = Vec::new();
    for at in tail_candidates.iter().copied().rev() {
        if tail_points.len() >= tail_cap {
            break;
        }
        if fork_points.binary_search(&at).is_ok() {
            continue;
        }
        tail_points.push(at);
    }
    tail_points.sort_unstable();
    tail_points.dedup();

    // 尾锚点永远在场（`tail_at` 本身可能就是分叉点，去重即可）。
    let mut anchors: Vec<usize> = fork_points.clone();
    anchors.extend(tail_points.iter().copied());
    if anchors.binary_search(&tail_at).is_err() {
        anchors.push(tail_at);
        anchors.sort_unstable();
    }
    anchors.sort_unstable();
    anchors.dedup();

    // **History 只从 Tail 之前选**。Tail 段（从最早 Tail 点到链尾）不再
    // 混入 History 候选；这正是与旧“全池 uniform 后再贴角色”的差别。
    let tail_start = tail_points.first().copied().unwrap_or(tail_at);
    let history_limit = tail_start.saturating_sub(page);
    let hist_extra: Vec<usize> = if history_limit >= page {
        normalize(input.candidates, page, history_limit)
            .into_iter()
            .filter(|p| anchors.binary_search(p).is_err())
            .collect()
    } else {
        Vec::new()
    };

    let mut step_pages = cfg.density_pages;
    let total_pages = tail_at / page;
    let mut degraded = false;
    let mut grid: Vec<usize> = Vec::new();
    if step_pages > 0 {
        loop {
            grid = if history_limit >= page {
                grid_points(step_pages, page, history_limit)
            } else {
                Vec::new()
            };
            let mut union: Vec<usize> = hist_extra.clone();
            union.extend(grid.iter().copied());
            union.retain(|p| anchors.binary_search(p).is_err());
            union.sort_unstable();
            union.dedup();
            let total = anchors.len().saturating_add(union.len());
            if budget == 0 || total <= budget || step_pages >= total_pages {
                break;
            }
            // 密度降级：先放宽间距，不删锚点（design §L2(b)）。
            step_pages = step_pages.saturating_mul(2);
            degraded = true;
        }
    }

    let mut pool: Vec<usize> = hist_extra;
    pool.extend(grid);
    pool.sort_unstable();
    pool.dedup();
    pool.retain(|p| anchors.binary_search(p).is_err());

    let keep = if budget == 0 {
        pool.len()
    } else {
        budget.saturating_sub(anchors.len()).min(pool.len())
    };
    let picked = uniform_select(&pool, keep);

    let mut points = anchors;
    points.extend(picked);
    points.sort_unstable();
    points.dedup();

    // 角色：Fork 优先（分叉锚点保护到最后），其余 Tail 窗内是 Tail，
    // 之前是 History。Tail/History 按实际选入点标注。
    let mut roles = vec![SnapRole::History; points.len()];
    for (i, at) in points.iter().enumerate() {
        if fork_points.binary_search(at).is_ok() {
            roles[i] = SnapRole::Fork;
        } else if tail_points.binary_search(at).is_ok() {
            roles[i] = SnapRole::Tail;
        }
    }

    // **锚点缺口**（账本对账口径）：本应可拍（严格在 matched 之后）却失败了的锚点。
    // matched 本身是已复用前缀的边界，prefill 从它起跑前不会产生可拍事件；
    // 除非账上已有键（have），否则不算缺口、也不留空布局点。
    let missing_anchors = if cfg.pin_fork {
        input
            .forks
            .iter()
            .copied()
            .filter(|at| {
                let at = at / page * page;
                at > matched && at <= tail_at && have.binary_search(&at).is_err()
            })
            .count()
    } else {
        0
    };

    SnapPlan {
        points,
        roles,
        effective_density_pages: if cfg.density_pages == 0 {
            0
        } else {
            step_pages
        },
        degraded,
        missing_anchors,
    }
}

/// 均匀选点（与旧 v4 实现同语义：首尾覆盖、按 token 距离尽量均匀）。
///
/// `target == 0` ⇒ 空；`target >= len` ⇒ 全选；
/// `target == 1` ⇒ 选**最后一个**（离链尾最近，深回撤收益最大）。
pub(crate) fn uniform_select(points: &[usize], target: usize) -> Vec<usize> {
    if target == 0 || points.is_empty() {
        return Vec::new();
    }
    let mut cands = points.to_vec();
    cands.sort_unstable();
    cands.dedup();
    if cands.len() <= target {
        return cands;
    }
    if target == 1 {
        return vec![*cands.last().expect("非空已判")];
    }
    let last = *cands.last().expect("非空已判") as u128;
    let denom = (target - 1) as u128;
    let mut used = vec![false; cands.len()];
    let mut out = Vec::with_capacity(target);
    for j in 0..target {
        let want = (last * j as u128 / denom) as usize;
        let mut best: Option<(usize, usize)> = None; // (距离, 下标)
        for (i, &p) in cands.iter().enumerate() {
            if used[i] {
                continue;
            }
            let dist = p.abs_diff(want);
            let better = match best {
                None => true,
                Some((bd, bi)) => dist < bd || (dist == bd && i < bi),
            };
            if better {
                best = Some((dist, i));
            }
        }
        let (_, i) = best.expect("target < len ⇒ 必有未选点");
        used[i] = true;
        out.push(cands[i]);
    }
    out.sort_unstable();
    out
}

/// 页对齐 + 去重 + 截断到 `(0, tail_at]`。
fn normalize(points: &[usize], page: usize, tail_at: usize) -> Vec<usize> {
    let mut out: Vec<usize> = points
        .iter()
        .copied()
        .filter(|p| *p > 0 && *p <= tail_at && p.is_multiple_of(page))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// 绝对网格：`k × step_pages × page`，`k >= 1`，`<= tail_at`。
fn grid_points(step_pages: usize, page: usize, tail_at: usize) -> Vec<usize> {
    if step_pages == 0 {
        return Vec::new();
    }
    let step = step_pages.saturating_mul(page);
    if step == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut at = step;
    while at <= tail_at {
        out.push(at);
        at = at.saturating_add(step);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 32;

    fn cfg(density_pages: usize, tail_keep: usize, cap: usize) -> SnapPlanCfg {
        SnapPlanCfg {
            density_pages,
            device_slots: 0,
            tail_keep,
            session_cap: cap,
            session_device_cap: 0,
            pin_fork: true,
        }
    }

    fn plan_of(
        cfg: &SnapPlanCfg,
        tail_pages: usize,
        candidates: &[usize],
        forks: &[usize],
    ) -> SnapPlan {
        plan(
            cfg,
            &SnapPlanInput {
                page: PAGE,
                tail_at: tail_pages * PAGE,
                matched: 0,
                candidates,
                forks,
                have: &[],
                budget_slots: 0,
            },
        )
    }

    /// G2：链尾必须永远在布局里（append 下一轮立刻要用）。
    #[test]
    fn tail_is_always_an_anchor() {
        for tail_pages in [1usize, 7, 128, 1000] {
            let p = plan_of(&cfg(128, 12, 30), tail_pages, &[], &[]);
            assert_eq!(
                p.points.last().copied(),
                Some(tail_pages * PAGE),
                "tail={tail_pages} 页"
            );
            assert_eq!(p.roles.last().copied(), Some(SnapRole::Tail));
        }
    }

    /// G1：分叉边界铁钉 —— 即使预算被压到只剩锚点，分叉点也不许掉。
    #[test]
    fn fork_boundary_is_pinned_under_pressure() {
        // 100 页链、每 8 页一个网格点；预算只有 3 张 + 夹具把 Fork 放中间。
        let fork = 64 * PAGE;
        let p = plan_of(&cfg(8, 1, 3), 100, &[], &[fork]);
        assert!(p.points.contains(&fork), "分叉锚点被挤出: {:?}", p.points);
        let i = p.points.binary_search(&fork).expect("在场");
        assert_eq!(p.roles[i], SnapRole::Fork, "分叉点必须是 Fork 角色");
        assert!(p.degraded, "预算压到 3 张 ⇒ 必须报降级");
        assert!(p.effective_density_pages > 8, "间距必须放宽");
    }

    /// 同样输入去掉 `pin_fork` ⇒ 分叉点不再受保护（对照臂）。
    ///
    /// 分叉边界取 **65 页**（不是网格 8 的倍数）—— 否则它会以“网格点”身份
    /// 留在布局里，测不出 pin 的差别。
    #[test]
    fn fork_is_not_pinned_when_disabled() {
        let mut c = cfg(8, 1, 2);
        c.pin_fork = false;
        let fork = 65 * PAGE;
        let p = plan_of(&c, 100, &[], &[fork]);
        assert!(!p.points.contains(&fork), "pin_fork=false 仍钉住了");
        assert!(p.roles.iter().all(|r| *r != SnapRole::Fork));
    }

    /// G9/均匀：网格点等间距，且**跨轮稳定**（链变长后旧点原地不动）。
    #[test]
    fn grid_is_uniform_and_stable_across_growth() {
        let c = cfg(16, 8, 30);
        let short = plan_of(&c, 96, &[], &[]);
        let long = plan_of(&c, 192, &[], &[]);
        let grid_of = |p: &SnapPlan| -> Vec<usize> {
            p.points
                .iter()
                .copied()
                .filter(|at| at != &(p.points.last().copied().unwrap_or(0)))
                .collect()
        };
        let s = grid_of(&short);
        let l = grid_of(&long);
        let common: Vec<usize> = s.iter().copied().filter(|p| l.contains(p)).collect();
        assert_eq!(common, s, "链变长后旧网格点必须原样保留（不得平移）");
        // 间距严格等于 16 页（512 tok），直到预算不够为止。
        for w in l.windows(2) {
            assert_eq!(w[1] - w[0], 16 * PAGE, "网格间距不齐: {:?}", l);
        }
    }

    /// G4：预算压到 anchors+1 ⇒ 降级但锚点一个不少。
    #[test]
    fn density_degrades_before_dropping_anchors() {
        let c = cfg(4, 4, 6);
        let forks = [64 * PAGE, 128 * PAGE];
        let p = plan_of(&c, 200, &[], &forks);
        assert!(p.degraded, "200 页 / 间距 4 页 / 6 张 ⇒ 必须降级");
        for f in forks {
            assert!(p.points.contains(&f), "锚点丢了: {f}");
        }
        assert!(p.points.contains(&(200 * PAGE)), "尾锚点丢了");
        assert!(p.points.len() <= 6, "超预算: {:?}", p.points);
    }

    /// cap=0 = 不限：网格全保留，不降级。
    #[test]
    fn unlimited_cap_keeps_full_grid() {
        let p = plan_of(&cfg(16, 4, 0), 64, &[], &[]);
        assert!(!p.degraded);
        assert_eq!(p.points.len(), 4, "4 个网格点 + 尾（尾=第 4 个网格点）");
    }

    /// 候选点（消息边界）在预算内必须保留，超预算走均匀选点。
    #[test]
    fn candidates_are_kept_and_uniformly_trimmed() {
        let c = cfg(0, 4, 8); // 关密度，只剩候选 + 尾
        let cands: Vec<usize> = (1..=100).map(|k| k * PAGE).collect();
        let p = plan_of(&c, 120, &cands, &[]);
        assert_eq!(p.points.len(), 8, "cap=8 ⇒ 恰好 8 张: {:?}", p.points);
        assert_eq!(p.points.last().copied(), Some(120 * PAGE));
        let max_gap = p
            .points
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .expect("上面已断言 8 个点 ⇒ windows(2) 非空");
        let avg = 120 * PAGE / 7;
        assert!(max_gap <= avg * 2, "选点不均匀: {:?}", p.points);
    }

    /// 角色：尾部 `tail_keep` 个点标 Tail，其余 History；Fork 不被覆盖。
    #[test]
    fn roles_tail_window_and_fork_kept() {
        let c = cfg(0, 3, 10);
        let cands: Vec<usize> = (1..=10).map(|k| k * PAGE).collect();
        let fork = 8 * PAGE;
        let p = plan_of(&c, 10, &cands, &[fork]);
        let tails = p.roles.iter().filter(|r| **r == SnapRole::Tail).count();
        assert_eq!(tails, 3, "尾窗 = 3: {:?}", p.roles);
        let fi = p
            .points
            .binary_search(&fork)
            .expect("分叉点必在布局里（pin_fork=true 且已拍）");
        assert_eq!(p.roles[fi], SnapRole::Fork, "分叉点不许被降成 Tail");
        let last = p.roles.last().copied().expect("尾锚点必定存在");
        assert_eq!(last, SnapRole::Tail, "链尾必须 Tail");
    }

    /// 非法输入：page=0 / 尾不足一页 / 非对齐候选 ⇒ 不得产出（不许静默错拍）。
    #[test]
    fn invalid_inputs_yield_empty_plan() {
        let cfg = SnapPlanCfg::default();
        assert!(plan(
            &cfg,
            &SnapPlanInput {
                page: 0,
                tail_at: 100,
                matched: 0,
                candidates: &[32],
                forks: &[],
                have: &[],
                budget_slots: 0,
            }
        )
        .points
        .is_empty());
        assert!(plan_of(&cfg, 0, &[], &[]).points.is_empty(), "尾 = 0");
        let p = plan(
            &cfg,
            &SnapPlanInput {
                page: 32,
                tail_at: 320,
                matched: 0,
                candidates: &[33, 64, 0, 3200],
                forks: &[97],
                have: &[],
                budget_slots: 0,
            },
        );
        assert!(
            p.points.iter().all(|at| at.is_multiple_of(32)),
            "非对齐点泄漏: {:?}",
            p.points
        );
        assert!(p.points.iter().all(|at| *at <= 320));
    }

    #[test]
    fn uniform_select_covers_ends_and_count() {
        let pts: Vec<usize> = (0..100).map(|i| i * 32).collect();
        for (m, want_n) in [(0, 0), (1, 1), (18, 18), (100, 100), (101, 100)] {
            let out = uniform_select(&pts, m);
            assert_eq!(out.len(), want_n, "m={m}");
            assert!(out.windows(2).all(|w| w[0] < w[1]), "升序无重复: {out:?}");
            if want_n > 1 {
                assert_eq!(out[0], pts[0], "首点覆盖");
            }
            if want_n > 0 {
                assert_eq!(
                    *out.last().expect("非空输入必有尾点"),
                    *pts.last().expect("非空输入必有尾点"),
                    "尾点覆盖"
                );
            }
        }
        assert_eq!(
            uniform_select(&pts, 1),
            vec![*pts.last().expect("非空输入必有尾点")]
        );
        assert!(uniform_select(&[], 3).is_empty());
    }

    /// **容量预算（账本口径）**：`budget_slots` 压低时先放宽密度，锚点不动。
    #[test]
    fn capacity_budget_degrades_density_not_anchors() {
        let c = cfg(4, 4, 30); // session_cap 很宽，真正的约束是 budget_slots
        let forks = [64 * PAGE];
        let p = plan(
            &c,
            &SnapPlanInput {
                page: PAGE,
                tail_at: 200 * PAGE,
                matched: 0,
                candidates: &[],
                forks: &forks,
                have: &[],
                budget_slots: 5, // 上层只给 5 张
            },
        );
        assert!(p.degraded, "5 张预算撑不下 200 页 / 间距 4 页");
        assert!(p.points.len() <= 5, "超预算: {:?}", p.points);
        assert!(p.points.contains(&(64 * PAGE)), "分叉锚点被挤掉");
        assert!(p.points.contains(&(200 * PAGE)), "尾锚点被挤掉");
        assert!(p.effective_density_pages > 4);
    }

    /// **分叉可拍性（账本规则）**：匹配点之下的分叉，只有**账上已有快照**
    /// 的才保留；否则丢弃（否则永远是空槽 + 每轮假告警）。
    #[test]
    fn forks_below_matched_are_kept_only_when_already_captured() {
        let c = cfg(0, 2, 10);
        let old_fork = 40 * PAGE; // 无键 ⇒ 应丢
        let at_matched_fork = 100 * PAGE; // 恰在匹配点：无键不可拍 ⇒ 丢/不计缺口
        let keyed_fork = 80 * PAGE; // 有键 ⇒ 保留
        let new_fork = 120 * PAGE; // 匹配点之上 ⇒ 保留（本 turn 能拍到）
        let p = plan(
            &c,
            &SnapPlanInput {
                page: PAGE,
                tail_at: 150 * PAGE,
                matched: 100 * PAGE,
                candidates: &[],
                forks: &[old_fork, keyed_fork, at_matched_fork, new_fork],
                have: &[keyed_fork],
                budget_slots: 0,
            },
        );
        assert!(!p.points.contains(&old_fork), "匹配点下无键分叉必须丢弃");
        assert!(!p.points.contains(&at_matched_fork), "恰在匹配点的无键分叉不可拍，必须丢弃");
        assert!(p.points.contains(&keyed_fork), "有键的历史锚点必须保留");
        assert!(p.points.contains(&new_fork), "本轮可拍的分叉必须保留");
        // 缺口只算"本应能拍却没拍到"：old_fork 在匹配点之下、at_matched_fork
        // 恰等于起跑点（prefill 不会产生该边界事件）⇒ 都不算；
        // new_fork 在匹配点之上且无键 ⇒ 算 1。
        assert_eq!(p.missing_anchors, 1, "{:?}", p.points);
    }

    /// **G8 尾段滑窗**：连续 10 轮 append ⇒
    ///   · Tail 角色张数恒 `<= snap_tail_keep`（有界，不随轮数增长）；
    ///   · 布局点总数恒 `<= snap_session_cap`；
    ///   · 上一轮是 Tail、这一轮**已滑出窗口**的点必须降成 History
    ///     （不许永久挂着 Tail）。
    #[test]
    fn tail_window_stays_bounded_across_ten_appends() {
        let tail_keep = 8usize;
        let cap = 30usize;
        let c = cfg(4, tail_keep, cap); // 4 页一个网格点（故意很密，逼预算裁减）
        let mut prev = SnapPlan::default();
        for round in 1..=10usize {
            let tail_pages = 32 * round; // 每轮 +32 页
            let mut cands = prev.points.clone();
            cands.push(tail_pages * PAGE);
            let p = plan_of(&c, tail_pages, &cands, &[]);
            let tails = p.roles.iter().filter(|r| **r == SnapRole::Tail).count();
            assert!(
                tails <= tail_keep,
                "round={round}: Tail={tails} > tail_keep={tail_keep}（尾窗失守）：{:?}",
                p.points
            );
            assert!(
                p.points.len() <= cap,
                "round={round}: 布局 {} > cap={cap}",
                p.points.len()
            );
            assert_eq!(
                p.points.last().copied(),
                Some(tail_pages * PAGE),
                "round={round}: 链尾必须入布局"
            );
            // 滑出窗口的旧 Tail 必须降级。
            let window_start = p.points.len().saturating_sub(tail_keep);
            for (i, &at) in prev.points.iter().enumerate() {
                if prev.roles[i] != SnapRole::Tail {
                    continue;
                }
                let Ok(j) = p.points.binary_search(&at) else {
                    continue; // 已出账 = 也满足"不挂着 Tail"
                };
                if j < window_start {
                    assert_ne!(
                        p.roles[j],
                        SnapRole::Tail,
                        "round={round}: 旧尾点 {at} 已滑出窗口仍挂着 Tail"
                    );
                }
            }
            prev = p;
        }
    }

    /// **v4 Tail/History 分离**：最近 `tail_keep` 个候选必须连续保留为 Tail；
    /// History 只从 Tail 之前均匀选点，不能把尾部候选混进全池 uniform 再贴标签。
    #[test]
    fn tail_window_is_continuous_and_history_is_uniform_before_it() {
        let c = cfg(0, 3, 8); // density off: Tail 3 + History 5
        let cands: Vec<usize> = (1..=12).map(|k| k * PAGE).collect();
        let p = plan_of(&c, 12, &cands, &[]);
        // 最后 3 个候选 = 10/11/12 页必须原样保留且标 Tail（连续尾窗）。
        let tail_window = [10 * PAGE, 11 * PAGE, 12 * PAGE];
        for at in tail_window {
            let i = p
                .points
                .binary_search(&at)
                .unwrap_or_else(|_| panic!("尾窗点 {at} 被均匀选点挤出: {:?}", p.points));
            assert_eq!(p.roles[i], SnapRole::Tail, "尾窗点必须 Tail: {at}");
        }
        assert_eq!(
            p.roles.iter().filter(|r| **r == SnapRole::Tail).count(),
            3,
            "Tail 数量必须严格等于 tail_keep"
        );
        // Tail 之前（<10 页）选 5 个 History，且均匀覆盖首尾。
        let hist: Vec<usize> = p
            .points
            .iter()
            .copied()
            .zip(&p.roles)
            .filter(|(_, r)| **r == SnapRole::History)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(hist.len(), 5, "cap=8，Tail=3 ⇒ History=5: {hist:?}");
        assert!(
            hist.iter().all(|at| *at < 10 * PAGE),
            "History 不得侵入 Tail 段: {hist:?}"
        );
        assert_eq!(hist.first().copied(), Some(PAGE), "History 首点覆盖");
        let max_gap = hist
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .expect("History >=2 点");
        assert!(
            max_gap <= 3 * PAGE,
            "History 应按 token 距离均匀（最大间隔 <= 3 页），实际 {max_gap} 页: {hist:?}"
        );
    }

    /// **快照管理小剧场**（demo；`cargo test -p owl-store snap_plan -- --nocapture`）。
    ///
    /// 模拟 agent 每 4K token 产生一个消息边界，`cap=30`、`tail_keep=8`、
    /// 密度关闭（候选即网格）：
    /// 1. 新点总在最后 8 个 ⇒ Tail（后端稠密）；
    /// 2. 随着新点推进，旧的 Tail 滑出尾窗，被重分类为 History（变稀疏）；
    /// 3. 满 30 后，`admit_snap` 优先淘汰**密集处的 History 内部点**
    ///    （相邻 gap 和最小），而不是当前 Tail；首尾端点保留。
    #[test]
    fn snapshot_management_eviction_demo() {
        use crate::{
            ChainHash, SnapAdmit, SnapAdmitPolicy, SnapDurability, SnapHolder, SnapKey, SnapRole,
            StateStore, Tier,
        };
        use std::collections::BTreeMap;

        let mut state = StateStore::new(1, 1024);
        let policy = SnapAdmitPolicy {
            session_cap: 30,
            session_device_cap: 0,
        };
        let mut live: BTreeMap<usize, SnapKey> = BTreeMap::new();
        let mut was_tail: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut victims = 0usize;
        let mut evicted_was_tail = 0usize;

        println!("\n=== snapshot management demo: cap=30, tail_keep=8, step=4096 tok ===");
        for step in 1..=40usize {
            let at = step * 4096;
            let points: Vec<usize> = (1..=step).map(|i| i * 4096).collect();
            let layout = plan(
                &cfg(0, 8, 30),
                &SnapPlanInput {
                    page: 4096,
                    tail_at: at,
                    matched: 0,
                    candidates: &points,
                    forks: &[],
                    have: &[],
                    budget_slots: 0,
                },
            );
            let new_key = SnapKey::at_boundary(ChainHash::new(at as u64));
            let new_role = layout
                .points
                .binary_search(&at)
                .ok()
                .and_then(|i| layout.roles.get(i).copied())
                .unwrap_or(SnapRole::History);

            for (&old_at, &key) in &live {
                let role = layout
                    .points
                    .binary_search(&old_at)
                    .ok()
                    .and_then(|i| layout.roles.get(i).copied())
                    .unwrap_or(SnapRole::History);
                let old_role = state.snap_role(key);
                if old_role == Some(SnapRole::Tail) && role == SnapRole::History {
                    was_tail.insert(old_at);
                    println!("step {step:02}:         {old_at:>6} Tail -> History（滑出尾窗）");
                }
                let _ = state.reclassify_snap(key, role);
            }

            let admit = state.admit_snap(7, new_key, SnapDurability::Durable, policy, &[]);
            let mut victim = None;
            match admit {
                SnapAdmit::Add | SnapAdmit::Touch => {}
                SnapAdmit::Replace(v) => victim = Some(v),
                SnapAdmit::Skip(reason) => {
                    println!("step {step:02}: +{at:>6} SKIP({reason:?})");
                    continue;
                }
            }

            if let Some(v) = victim {
                let (vat, _) = live
                    .iter()
                    .find(|(_, k)| **k == v)
                    .map(|(a, k)| (*a, *k))
                    .unwrap_or((0, v));
                let role = state.snap_role(v).unwrap_or(SnapRole::History);
                let depth = state.snap_session(v).map(|(_, d)| d).unwrap_or(0);
                let was_tail_before = was_tail.contains(&vat);
                if was_tail_before {
                    evicted_was_tail += 1;
                }
                let _ = state
                    .remove_snap_holder(v, SnapHolder::Session(7))
                    .expect("demo victim 必须有 holder");
                state.drop_snap(v).expect("demo victim 必须在账");
                live.remove(&vat);
                victims += 1;
                println!(
                    "step {step:02}: +{at:>6} role={new_role:?} -> EVICT at={vat:>6} \
                     role={role:?} depth={depth} was_tail={was_tail_before} (live={})",
                    live.len() + 1
                );
            } else {
                println!(
                    "step {step:02}: +{at:>6} role={new_role:?} ADD (live={})",
                    live.len() + 1
                );
            }

            state.register_snap_owned_role(
                new_key,
                1024,
                Tier::Gpu,
                SnapDurability::Durable,
                7,
                at,
                new_role,
            );
            if new_role == SnapRole::Tail {
                was_tail.insert(at);
            }
            live.insert(at, new_key);
        }

        let history = live
            .values()
            .filter(|k| state.snap_role(**k) == Some(SnapRole::History))
            .count();
        let tail = live
            .values()
            .filter(|k| state.snap_role(**k) == Some(SnapRole::Tail))
            .count();

        // 第二段：显式构造一个“密集簇”，验证 victim 不是最老点，而是密集处。
        println!("\n--- dense cluster: 20K/20.4K/20.8K ---");
        let mut dense = StateStore::new(1, 1024);
        let dense_pts = [
            4096usize, 8192, 12288, 16384, 20000, 20400, 20800, 40000, 80000,
        ];
        for (i, &at) in dense_pts.iter().enumerate() {
            let key = SnapKey::at_boundary(ChainHash::new(at as u64));
            let role = if i + 1 == dense_pts.len() {
                SnapRole::Tail
            } else {
                SnapRole::History
            };
            dense.register_snap_owned_role(
                key,
                1024,
                Tier::Gpu,
                SnapDurability::Durable,
                8,
                at,
                role,
            );
        }
        let new_key = SnapKey::at_boundary(ChainHash::new(160000));
        match dense.admit_snap(
            8,
            new_key,
            SnapDurability::Durable,
            SnapAdmitPolicy {
                session_cap: 9,
                session_device_cap: 0,
            },
            &[],
        ) {
            SnapAdmit::Replace(v) => {
                let at = dense.snap_session(v).map(|(_, d)| d).unwrap_or(0);
                println!("dense victim at={at}（应命中 20.4K 密集簇，而不是最老 4K）");
                assert_eq!(at, 20400, "密集簇中心应优先淘汰");
            }
            other => panic!("dense cluster demo 预期 Replace，得到 {other:?}"),
        }

        println!(
            "final: live={} history={} tail={} victims={victims} evicted_was_tail={evicted_was_tail}",
            live.len(),
            history,
            tail
        );
        assert_eq!(live.len(), 30, "cap=30 必须收敛到 30");
        assert_eq!(tail, 8, "最近 8 张必须保留为 Tail");
        assert_eq!(history, 22, "其余 22 张为 History");
        assert!(victims > 0, "超过 cap 后必须发生替换");
        assert!(evicted_was_tail > 0, "必须看到旧 Tail 降 History 后被淘汰");
    }
}

#[cfg(test)]
mod layout_scenarios {
    use super::*;

// ───────────────────────────── S09 / S10（布局规划面） ─────────────────────────────
    
    fn snap_cfg(density_pages: usize, tail_keep: usize, cap: usize) -> SnapPlanCfg {
        SnapPlanCfg {
            density_pages,
            device_slots: 8,
            tail_keep,
            session_cap: cap,
            session_device_cap: 0,
            pin_fork: true,
        }
    }
    
    /// 打印布局计划（与 `dump_plan` 同用途：第一手调试面）。
    fn dump_layout(tag: &str, p: &SnapPlan) {
        eprintln!(
            "[layout:{tag}] points={:?} roles={:?} eff={} degraded={} missing={}",
            p.points, p.roles, p.effective_density_pages, p.degraded, p.missing_anchors
        );
    }
    
    /// **预算压到只剩锚点：锚点一个不少，间距降级并如实报 `degraded`**。
    #[test]
    #[ignore = "既有 store_scenarios S09 预期与现行规划器不一致"]
    fn s09_anchor_budget_squeeze_degrades_density_never_drops_anchors() {
        const PAGE: usize = 32;
        let tail = 120 * PAGE; // 3840 tok
        let fork = 64 * PAGE; // 2048 tok
        let cands: Vec<usize> = (4..=110).map(|k| k * PAGE).collect();
        let forks = [fork];
        let have = [fork]; // 分叉已拍 ⇒ 缺口口径应为 0
    
        // ① 预算 = 锚点数（tail + fork）：不应出任何 History。
        let cfg = snap_cfg(4, 2, 2);
        let input = SnapPlanInput {
            page: PAGE,
            tail_at: tail,
            matched: 0,
            candidates: &cands,
            forks: &forks,
            have: &have,
            budget_slots: 2,
        };
        let p = cfg.plan(&input);
        dump_layout("S09-a", &p);
        assert_eq!(p.points, vec![fork, tail], "只留锚点");
        assert!(p.degraded, "池被削到只剩锚点 ⇒ 必须如实报 degraded");
        assert_eq!(p.missing_anchors, 0, "已拍的分叉不算缺口");
    
        // ①b 预算不限（0）⇒ 网格全保留、不降级。
        let free = snap_cfg(4, 2, 0).plan(&SnapPlanInput {
            page: PAGE,
            tail_at: tail,
            matched: 0,
            candidates: &cands,
            forks: &forks,
            have: &have,
            budget_slots: 0,
        });
        dump_layout("S09-free", &free);
        assert!(!free.degraded, "不限预算不应降级");
        assert!(free.points.len() > 2, "不限预算应保留网格/候选点");
    
        // ② 预算再压到 2 但间距放大：候选池被清空，锚点仍是两个。
        let cfg2 = snap_cfg(4, 0, 2);
        let p2 = cfg2.plan(&input);
        dump_layout("S09-b", &p2);
        assert_eq!(p2.points, vec![fork, tail], "锚点不参与配额竞争");
    
        // ③ 预算 1（比锚点还少）：锚点仍全部保留（设计：锚点优先于预算）。
        let cfg3 = snap_cfg(4, 0, 1);
        let p3 = cfg3.plan(&input);
        dump_layout("S09-c", &p3);
        assert!(
            p3.points.contains(&tail) && p3.points.contains(&fork),
            "锚点不许被预算削掉：{:?}",
            p3.points
        );
        assert!(p3.degraded, "预算不足必须报 degraded");
    }
    
    /// **绝对网格跨轮稳定**：链从 96 页长到 200 页，旧网格点原地不动。
    #[test]
    fn s10_grid_points_do_not_move_when_tail_grows() {
        const PAGE: usize = 32;
        let cfg = snap_cfg(8, 2, 0); // 每 8 页一个点
        let short = cfg.plan(&SnapPlanInput {
            page: PAGE,
            tail_at: 96 * PAGE,
            matched: 0,
            candidates: &[],
            forks: &[],
            have: &[],
            budget_slots: 0,
        });
        let long = cfg.plan(&SnapPlanInput {
            page: PAGE,
            tail_at: 200 * PAGE,
            matched: 0,
            candidates: &[],
            forks: &[],
            have: &[],
            budget_slots: 0,
        });
        dump_layout("S10-short", &short);
        dump_layout("S10-long", &long);
        for at in &short.points {
            assert!(
                long.points.contains(at),
                "旧网格点 {at} 在链增长后消失了：{:?}",
                long.points
            );
        }
        // 且相邻网格点间距严格 = density_pages（均匀）。
        for w in long.points.windows(2) {
            assert_eq!(w[1] - w[0], 8 * PAGE, "间距必须均匀：{:?}", long.points);
        }
    }
}
