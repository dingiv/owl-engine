//! **观测域**：B 轴选择账 / 保洁账 / 前缀删除观测账。
//!
//! 这一户不执行推理，只持跨 turn 的观测与节拍状态；诊断方法落在这里。

use crate::housekeeping::Housekeeping;
use crate::running::ImgEvictLedger;
use crate::select::SelectRuntime;

/// 观测域（选择层 / 保洁 / 删除观测）。
pub struct Telemetry {
    pub(crate) sel: SelectRuntime,
    pub(crate) hk: Housekeeping,
    pub(crate) img_evict: ImgEvictLedger,
}

impl Telemetry {
    pub(crate) fn new() -> Self {
        Self {
            sel: SelectRuntime::default(),
            hk: Housekeeping::default(),
            img_evict: ImgEvictLedger::default(),
        }
    }
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl Telemetry {
    /// 合批 decode 已执行的步数(B5.1 事实位;门用 —— 0 = 批路径没被走到)
    pub fn batch_steps(&self) -> u64 {
        self.hk.batch_steps()
    }
}
