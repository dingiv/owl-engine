//! store 低层集成门（原 `tests/*.rs`，drift 到 crate 内以隐藏仅测试使用的公开类型）。

#![allow(clippy::unwrap_used)]

mod cascade_100k;
mod identity_tags;
mod snap_state;
mod store_e2e;
mod store_scenarios;
