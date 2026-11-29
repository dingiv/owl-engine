//! **图治理域**:`GraphPlan`(图三态编排面)+ `graph_fleet`(全部图实例的族账)。
//!
//! 进这里的东西 = "图的形状、捕获三态、图族账";**执行**归 `exec/`,
//! **决策**归 `sched/`。执行路径的接缝纪律见
//! `docs/devlog/graph/graph-model-seam.md`。

pub(super) mod graph_fleet;
pub mod graph_plan;

/// **fold 单图的行容量上限**（批记录直折图按「批宽 × 每轮行数」捕获）。
///
/// 旧值散落在 `2 * SPEC_VERIFY_ROWS_MAX`（= 32，隐含 M2 只支持两路）。
/// 现在批宽的图按宽各捕一张，上限仍取同一硬件/核约束：fold 图内 conv/
/// recurrence 的行 tile ≤ 32 行；超过即拒绝捕获（响亮失败，不静默降级）。
pub(crate) const GRAPH_FOLD_ROWS_MAX: usize = 2 * owl_shared::config::SPEC_VERIFY_ROWS_MAX;
