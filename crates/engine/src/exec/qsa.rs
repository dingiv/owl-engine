//! **Qwen4 QSA 每步 metadata 装配**（engine 侧入口；2026-12-05）。
//!
//! 实现在 `owl_models::layers::qwen4_qsa::step::QsaStepOwned`（2026-12-12
//! 上移：同一个物化点也被 Qwen4 MTP 草稿链使用，接口不设两套）：
//!
//! 1. 把引擎手里的 `(seq_lens, query_start, 物理块链)` 摊成
//!    `paged::build_metadata` 的入参；
//! 2. 把 meta 向量转成设备小表（`from_host`，与 GDN 表同律：每步一张，零 D2H）；
//! 3. 给出 [`QsaStepTables`] 的借用视图（ctx 只借、不拥有）。
//!
//! **不做**：页分配（store 的事）、prefix 命中（store 的事）、selection 回读
//! （核内闭环，零 D2H）。缺失输入一律 `Err`，不静默取 0 号页。

pub(crate) use owl_models::layers::qwen4_qsa::QsaStepOwned as QsaStep;
