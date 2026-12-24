//! **KV 只读出片（checkpoint 取料）生命周期入口**（Phase 3）。
//!
//! engine 只做 D2H/写盘并归还槽台；Store 负责借出只读槽台与回收。

use crate::{ChainHash, SlotTable, StoreResult};

/// 只读出片执行反馈。
pub enum ReadBlocksFeedback {
    /// 开始取料：返回搬运片与只读槽台。
    Start,
    /// D2H/写盘完成，归还槽台。
    Done {
        /// 只读槽台。
        table: SlotTable,
    },
}

/// 只读出片下一步。
pub enum ReadBlocksStep {
    /// 执行设备只读出片。
    Copy {
        /// 取料的块身份。
        chains: Vec<ChainHash>,
        /// 设备 → 宿主各平面的搬运片。
        pieces: Vec<Vec<owl_iface::contract::SwapPiece>>,
        /// 只读槽台。
        table: SlotTable,
    },
    /// 槽台已回收。
    Done,
}

impl crate::Store {
    /// 只读出片一步（Start → Copy；Done → 回收槽台）。
    pub fn read_blocks_step(
        &mut self,
        chains: &[ChainHash],
        feedback: ReadBlocksFeedback,
    ) -> StoreResult<ReadBlocksStep> {
        match feedback {
            ReadBlocksFeedback::Start => {
                let mut plan = self.core.kv_blocks.plan_read_blocks(chains)?;
                self.core.kv_blocks.begin_read_blocks_plan(&mut plan)?;
                Ok(ReadBlocksStep::Copy {
                    chains: plan.chains,
                    pieces: plan.pieces,
                    table: plan.table,
                })
            }
            ReadBlocksFeedback::Done { table } => {
                self.core.kv_blocks.recycle_read_plan(table);
                Ok(ReadBlocksStep::Done)
            }
        }
    }
}
