//! **内存 / 存储域**（GPU 池 → host pinned → 磁盘），以及快照/换出/回灌编排。
//!
//! - `state`：StatePool 设备状态块治理；
//! - `store_hook`：Store 三钩子请求/回执契约；
//! - `disk_io` / `disk_runtime`：磁盘执行与溢写/回填编排；
//! - `store_ops` / `store_runtime` / `pool_runtime` / `snapshot_runtime`：Engine 侧存储方法。


use owl_iface::contract::{DeviceClient, ModelError};

use crate::engine::{
    CheckpointStats, Engine,
};

type Result<T> = std::result::Result<T, ModelError>;

mod disk_io;
mod disk_runtime;
mod eviction;
mod expert_pool;
mod moe;
mod msg_boundary;
mod pending_out;
mod pool_runtime;
mod snapshot_runtime;
mod state;
mod store_hook;
mod store_ops;
mod store_runtime;
mod transfer;

pub(crate) use disk_io::*;
pub(crate) use disk_runtime::*;
pub(crate) use moe::*;
pub(crate) use msg_boundary::*;
pub(crate) use pending_out::*;
pub(crate) use pool_runtime::*;
pub(crate) use state::*;
pub(crate) use store_hook::*;

pub(crate) use expert_pool::*;
