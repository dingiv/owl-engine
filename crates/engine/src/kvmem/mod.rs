//! **KVMem 选择层**：B 轴运行态、视图/覆盖率探针与召回驻留统计。
//!
//! 所有 KVMem / B 轴相关代码集中在本目录；子模块私有，仅由此处暴露有限接口。

mod boot_workspace;
mod core;
mod coverage;
mod select;

use owl_iface::contract::{Bytes, DeviceClient, Dtype, ModelError};
use owl_models::TensorOps;


type Result<T> = std::result::Result<T, ModelError>;

pub(crate) use boot_workspace::*;
pub(crate) use core::*;
pub(crate) use coverage::*;
pub(crate) use select::*;
