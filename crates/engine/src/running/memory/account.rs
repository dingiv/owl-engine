//! **驻留账务域**：活跃 turn 事实收集与准入收口（纯 engine 生命周期胶水）。
//!
//! 容量事实、压力目标、发布链等 store 决策已下沉 `owl_store::Store`；
//! 本模块只保留 engine 自己的 turn 状态簿记，并把事实传给 store。

use super::*;

impl Memory {
    /// **池账同步**(S3b §23.2):把活跃 turn 的 `(turn, session)` 事实交给 store，
    /// 由 store 自己从会话账与 KV 块账房推导可动面/持有面。
    pub(crate) fn sync_pool_account(&mut self, ingress: &crate::running::Ingress) -> Result<()> {
        let active: Vec<(u64, u64)> = ingress
            .turns
            .actives()
            .map(|a| (a.id, a.session_id))
            .collect();
        self.bank.sync_pool_account(&active)?;
        Ok(())
    }

    /// **准入账收口**(S3b §23.2):turn 终了 ⇒ 还保留额 + 重算可动面。
    /// 账里没有该 turn(如已拒/已清)= 幂等(不报错也不铎）。
    pub(crate) fn close_admission(&mut self, ingress: &mut crate::running::Ingress, turn_id: u64) {
        if turn_id == 0 {
            return;
        }
        // 准入状态机归还预留(幂等;complete/abandon/腿终局全走这里)
        ingress.note_finished(turn_id);
        // **store 单一围栏**：Grant + 准入账 + GDN 行一次归还（幂等）。
        // 不在这里逐项手还 —— 三本账同源，拆开就必然有半态（2026-11-06 真机）。
        match self.bank.finish_turn(turn_id) {
            Ok(r) => {
                if r.admission || r.grants > 0 || r.row.is_some() {
                    owl_shared::log_debug!(
                        "store",
                        "turn {turn_id} 终局归还：准入={} Grant={} 行={:?}",
                        r.admission,
                        r.grants,
                        r.row
                    );
                }
            }
            Err(e) => {
                owl_shared::log_warn!("store", "turn {turn_id} 终局归还失败（继续收尾）：{e}")
            }
        }
        if let Err(e) = self.sync_pool_account(ingress) {
            owl_shared::log_warn!("store", "准入账同步失败：{e}");
        }
    }
}
