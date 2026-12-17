//! **调度域**(S0 决策半):决策词汇 + 政策 + 选择层 + 保洁账。
//!
//! 分工:`scheduler` 产出 `SchedulerOutput`(词汇 + 决策逻辑);`sched_policy`
//! 是两个互不耦合的状态机(准入 / 相位,纯数据 + 零 I/O,事实由引擎每拍注入);
//! KVMem/B 轴在 `kvmem/`;`housekeeping` 收节拍与计数。
//! **执行**在 `prefill/` / `decode/` / `turn/` —— 本域无 I/O、不发命令。





mod attention;
mod decode;
mod prefill;
pub mod turn;
mod housekeeping;
#[allow(dead_code)] // 准入/相位状态机:接线中(见模块头)
mod sched_policy;
mod scheduler;

pub(crate) use attention::*;
pub(crate) use prefill::*;
pub(crate) use housekeeping::*;
pub(crate) use sched_policy::*;
pub(crate) use scheduler::*;
