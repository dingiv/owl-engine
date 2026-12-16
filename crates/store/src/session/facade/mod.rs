//! `Store` 门面按域拆分（2026-11-29）。
//!
//! `core` = KV/容量/报告等基础面；`disk` = 盘层；`snap` = 状态腿快照；
//! `session` = 会话表只读投影。所有模块只 `impl Store`，字段仍私有。

mod core;
mod disk;
mod protect;
mod session;
mod snap;
