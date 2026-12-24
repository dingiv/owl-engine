//! **跨批 swap 选择 cursor**（Phase 3：skip_out 集合归 Store 内部）。
//!
//! engine 只执行 Out/In 物理 swap 并 commit；批次选择与已处理集合在 Store。

use crate::{Carrier, ChainHash, StoreResult, SwapKvPlan};
use std::collections::HashSet;

/// Store 自持的 swap 批次选择 cursor。
#[derive(Debug, Default)]
pub(crate) struct SwapState {
    skip_out: HashSet<ChainHash>,
}

impl crate::Store {
    /// 开始一轮跨批 swap（清空已处理集合）。
    pub fn swap_cursor_start(&mut self) {
        self.swap_state.skip_out.clear();
    }

    /// 选出下一批可 swap 的 KV 链计划（已处理 out 自动排除）。
    pub fn swap_cursor_next_plan(
        &mut self,
        out_candidates: &[ChainHash],
        protect: &[ChainHash],
        limit: usize,
    ) -> StoreResult<Option<SwapKvPlan>> {
        let out: Vec<ChainHash> = out_candidates
            .iter()
            .copied()
            .filter(|h| {
                !self.swap_state.skip_out.contains(h)
                    && matches!(self.carrier_of(*h), Ok(Carrier::Device(_)))
            })
            .collect();
        let incoming: Vec<ChainHash> = protect
            .iter()
            .copied()
            .filter(|h| self.kv_host_contains(*h))
            .collect();
        let n = out.len().min(incoming.len()).min(limit);
        if n == 0 {
            return Ok(None);
        }
        let plan = self.core.plan_swap_kv(&out[..n], &incoming[..n])?;
        if plan.out.is_empty() {
            return Ok(None);
        }
        for (h, _) in &plan.out {
            self.swap_state.skip_out.insert(*h);
        }
        Ok(Some(plan))
    }
}
