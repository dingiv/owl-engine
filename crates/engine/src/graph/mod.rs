//! **图治理域**:`GraphPlan`(图三态编排面)+ `graph_fleet`(全部图实例的族账)。
//!
//! 进这里的东西 = "图的形状、捕获三态、图族账"；**执行**归 `sched/` 与
//! `spec/`，**决策**归 `sched/`。执行路径的接缝纪律见
//! `docs/devlog/graph/graph-model-seam.md`。

mod graph_fleet;
pub mod graph_plan;

pub(crate) use graph_fleet::*;

/// **fold 单图的行容量上限**（批记录直折图按「批宽 × 每轮行数」捕获）。
///
/// 旧值 = `2 * SPEC_VERIFY_ROWS_MAX`（32，隐含 M2 只支持两路）。M2 8 路
/// 满档 = `8 × (depth 7 + 1) = 64`；varlen 递推按 `cu` 选段执行，conv
/// 核按 32 行分 tile，64 行只是两张输入/输出视图，不是单序列 64 行。
/// 超过 64（例如 8 路 × depth 15）仍拒绝捕获，响亮失败不静默降级。
pub(crate) const GRAPH_FOLD_ROWS_MAX: usize = 64;
