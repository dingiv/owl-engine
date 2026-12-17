//! 引擎通用小工具：块清零、类型转换、异步组合、文本增量、metrics 打点、I/O 原语。

mod block;
mod bytes;
mod convert;
#[allow(dead_code)] // E4 声明面（未接线）
mod e4_api;
mod future;
mod metrics;
mod mirror;
mod moves;
mod text;

pub(crate) use block::{zero_pool_block, zero_pool_block_queued};
pub(crate) use bytes::{f32b, fnv1a64, u32b};
pub(crate) use convert::u32s_as_f32;
pub(crate) use future::join2;
pub(crate) use metrics::{mcnt, mfact, mrec, mrec_at, now_ms};
pub(crate) use mirror::mirror2;
pub(crate) use text::{decode_delta, floor_boundary, safe_end};
