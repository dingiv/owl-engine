//! 解释器集合(装载/计算等执行域变体;声明式范式的执行侧)。
//!
//! 模型层是纯声明(TensorOps 链 / LoaderOps 清单);**解释器 = 声明的
//! 落地封装**:把声明翻译为后端原语(alloc / lower / launch / htod),
//! 后端经 face 泛型注入(`owl-iface::contract::DeviceClient`),解释器
//! 本身零后端代码。毒值在解释器边界落地(结构化报错 + depth 归因)。
//!
//! | 变体 | 文件 | 职责 | 入口 |
//! |---|---|---|---|
//! | 计算(推理) | [`eval`] | TensorOps DAG 归约(CSE + 毒值落地 + C1 断言) | [`eval`] / [`eval_ops`] / [`eval_ops_tap`] |
//! | 装载 | [`crate::formats::load`] | Loadable::layout → 取数/变换/物化(流式分块 + 并发流水) | [`eval_load`] |
//! | 观测面(tap) | [`observe`] | 节点级单步调试的事件词汇与协议(挂在 eval 归约点) | [`observe::Tap`] / [`observe::StatsTap`] |
//! | 生成 | [`generate`] | 步循环域:GenSpec 声明 + 逐 step 驱动整模单树(采样/停机) | [`eval_generate`] |
//! | 内存规划 | [`planner`] | 块池:块粒度 slab 复用(best-fit + liveness 驱动;社区 port 自 llama.cpp ggml_gallocr) | [`planner::BlockPool`] |
//!
//! 新变体(图捕获回放、量化装载、其他平台)按域另起文件,公共词汇
//! 上提至本文件 —— 勿在变体间互相依赖。
//!
//! 后端契约 = `owl-iface::contract::DeviceClient`(线格式同源)。
//! 同步参考解释器(reduce/CpuInterpreter,对拍锚)见 [`crate::reference`]。
//! 毒值传播契约:构造期违约随链流动,`is_poisoned()` 可查,边界收割。
//!
//! **维度源头单一律(C1,2026-09-26 定案)**:一切维度推导只读声明
//! shape;`Bytes.len` 不参与语义(Block 叶子 len=0),仅边界断言。

pub mod eval;
pub mod generate;
pub mod observe;
pub mod planner;

pub use eval::{
    set_nan_scope,
    eval, eval_ops, eval_ops_env, eval_ops_multi, eval_ops_multi_env, eval_ops_multi_scoped_env,
    eval_ops_multi_scoped_env_slab, eval_ops_multi_scoped_env_slab_pool, eval_ops_scoped, eval_ops_scoped_env, eval_ops_scoped_env_slab, eval_ops_scoped_env_slab_pool,
    eval_ops_side_effect_env, eval_ops_side_effect_env_slab_pool,
    eval_ops_side_effect_env_pool, eval_ops_tap, HtodSlab, PoolRef,
};
// 段求值面(piecewise)已随 W5 退役(2026-10-18)—— 见 `eval.rs` 同名注。
pub use generate::{eval_generate, GenSpec, Sampling};
pub use observe::{BlockRef, BlockStats, NodeEvent, StatRecord, StatsTap, Tap, Want};

/// 装载域解释器已迁 [`crate::formats::load`](2026-09-30 加载域重组);
/// 本 shim 保历史调用面(`crate::interpreters::eval_load`)不动。
pub use crate::formats::load::eval_load;
