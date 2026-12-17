//! **PP 段间 hand-off 的 runtime（ready/release 游标 + 探针）**（2026-12-16 M4-D2D）。
//!
//! 与 `client::handoff` 成对：线格式（槽序）唯一真源 = `ops::comm` 的
//! `CommHo*` 声明表；这里只做"按名取核 + 取址 + 发射"。
//!
//! 三臂：
//! - `owl_ho_publish`：`flags[idx] = seq`（数据写完之后发）；
//! - `owl_ho_wait`：自旋到 `flags[idx] >= seq`，超时把 `err[0]` 置 1（不挂死）；
//! - `owl_ho_bench_read`：探针，逐元素读 f16 归约（量"核从对端显存读"的带宽）。
//!
//! **几何由发射方给**（`LaunchMsg.grid/block`）：游标两臂都是单 block 32 线程
//! （一个写者/一个自旋者）；探针按带宽档扫 grid。游标席位数与槽位语义在
//! `client::handoff`（`SLOTS`/`FLAGS_WORDS`），这里只校验"打得进块里"。

use crate::contract::{Arg, Bytes, LaunchMsg, OpError, OpId};
use crate::device::{Exec, LaunchVal};
use crate::registry::{FamilyGuard, KernelFamily};
use std::sync::Arc;

type K = Arc<cudarc::driver::CudaFunction>;

pub struct CommHoRuntime {
    publish: K,
    wait: K,
    read: K,
}

impl CommHoRuntime {
    pub const ID: OpId = OpId(crate::family::comm::COMM_HANDOFF);
}

/// 取一个 block 参数（不按名取址：本族的线格式只有 1~2 个 block，且
/// `client::handoff` 的 builder 是唯一产地 —— 这里按位置取并做**类型自证**）
fn block_arg(msg: &LaunchMsg, i: usize, op: &str) -> Result<Bytes, OpError> {
    match msg.args.get(i) {
        Some(Arg::Block { id, dtype, rank }) => Ok(Bytes::new(*id, 0, *dtype, *rank)),
        other => Err(OpError::Contract {
            op: op.to_string(),
            field: "args",
            expect: format!("第 {i} 槽 = block（得 {other:?}）"),
            got: format!("args.len()={}", msg.args.len()),
        }),
    }
}

fn i32_arg(msg: &LaunchMsg, i: usize, op: &str) -> Result<i32, OpError> {
    match msg.args.get(i) {
        Some(Arg::I32(v)) => Ok(*v),
        other => Err(OpError::Contract {
            op: op.to_string(),
            field: "args",
            expect: format!("第 {i} 槽 = i32（得 {other:?}）"),
            got: format!("args.len()={}", msg.args.len()),
        }),
    }
}

fn u64_arg(msg: &LaunchMsg, i: usize, op: &str) -> Result<u64, OpError> {
    match msg.args.get(i) {
        Some(Arg::U64(v)) => Ok(*v),
        other => Err(OpError::Contract {
            op: op.to_string(),
            field: "args",
            expect: format!("第 {i} 槽 = u64（得 {other:?}）"),
            got: format!("args.len()={}", msg.args.len()),
        }),
    }
}

/// 游标块自证：`idx` 必须落在块内（u32 字数）
fn check_flags(op: &str, _flags: &Bytes, len_bytes: usize, idx: i32) -> Result<(), OpError> {
    let words = len_bytes / 4;
    if idx < 0 || idx as usize >= words {
        return Err(OpError::Contract {
            op: op.to_string(),
            field: "idx",
            expect: format!("0..{words}（flags 块 {len_bytes}B）"),
            got: idx.to_string(),
        });
    }
    Ok(())
}

impl KernelFamily for CommHoRuntime {
    fn id(&self) -> OpId {
        Self::ID
    }

    fn assemble(
        res: &mut dyn crate::device::DeviceRes,
        exec: &mut Exec,
    ) -> Result<Box<dyn KernelFamily>, OpError> {
        const SRC: &str = "cu/comm/handoff.cu";
        let me = Self {
            publish: exec.load_aot(res, SRC, crate::family::comm::handoff::PUBLISH, Self::ID)?,
            wait: exec.load_aot(res, SRC, crate::family::comm::handoff::WAIT, Self::ID)?,
            read: exec.load_aot(res, SRC, crate::family::comm::handoff::BENCH_READ, Self::ID)?,
        };
        Ok(FamilyGuard::boxed(me))
    }

    fn run(
        &mut self,
        msg: &LaunchMsg,
        res: &mut dyn crate::device::DeviceRes,
        exec: &mut Exec,
    ) -> Result<Bytes, OpError> {
        let name = msg.kernel.name.as_str();
        let grid = msg.grid;
        let block = msg.block;
        if name == crate::family::comm::handoff::PUBLISH {
            let flags = block_arg(msg, 0, "comm_ho_publish")?;
            let idx = i32_arg(msg, 1, "comm_ho_publish")?;
            let seq = i32_arg(msg, 2, "comm_ho_publish")?;
            let len = res.resolve_len(flags.id)?;
            check_flags("comm_ho_publish", &flags, len, idx)?;
            let p = res.resolve(flags.id)?;
            exec.launch(
                res,
                Self::ID,
                &self.publish,
                "ho_publish",
                grid,
                block,
                msg.shared_mem,
                &[
                    LaunchVal::Ptr(p),
                    LaunchVal::U32(idx as u32),
                    LaunchVal::U32(seq as u32),
                ],
            )?;
            return Ok(flags.clone());
        }
        if name == crate::family::comm::handoff::WAIT {
            let flags = block_arg(msg, 0, "comm_ho_wait")?;
            let idx = i32_arg(msg, 1, "comm_ho_wait")?;
            let seq = i32_arg(msg, 2, "comm_ho_wait")?;
            let err = block_arg(msg, 3, "comm_ho_wait")?;
            let timeout_ns = u64_arg(msg, 4, "comm_ho_wait")?;
            let len = res.resolve_len(flags.id)?;
            check_flags("comm_ho_wait", &flags, len, idx)?;
            if res.resolve_len(err.id)? < 4 {
                return Err(OpError::Contract {
                    op: "comm_ho_wait".into(),
                    field: "err",
                    expect: "err 块 ≥ 4B（超时写 u32）".into(),
                    got: format!("{}B", res.resolve_len(err.id)?),
                });
            }
            let (fp, ep) = (res.resolve(flags.id)?, res.resolve(err.id)?);
            exec.launch(
                res,
                Self::ID,
                &self.wait,
                "ho_wait",
                grid,
                block,
                msg.shared_mem,
                &[
                    LaunchVal::Ptr(fp),
                    LaunchVal::U32(idx as u32),
                    LaunchVal::U32(seq as u32),
                    LaunchVal::Ptr(ep),
                    LaunchVal::U64(timeout_ns),
                ],
            )?;
            return Ok(err.clone());
        }
        if name == crate::family::comm::handoff::BENCH_READ {
            let src = block_arg(msg, 0, "comm_ho_bench_read")?;
            let out = block_arg(msg, 1, "comm_ho_bench_read")?;
            let n = i32_arg(msg, 2, "comm_ho_bench_read")?;
            if n < 0 {
                return Err(OpError::Contract {
                    op: "comm_ho_bench_read".into(),
                    field: "n",
                    expect: "n ≥ 0".into(),
                    got: n.to_string(),
                });
            }
            if res.resolve_len(src.id)? < (n as usize) * 2 {
                return Err(OpError::Contract {
                    op: "comm_ho_bench_read".into(),
                    field: "src",
                    expect: format!("src ≥ n×2B（n={n}）"),
                    got: format!("{}B", res.resolve_len(src.id)?),
                });
            }
            let (sp, op) = (res.resolve(src.id)?, res.resolve(out.id)?);
            exec.launch(
                res,
                Self::ID,
                &self.read,
                "ho_bench_read",
                grid,
                block,
                msg.shared_mem,
                &[
                    LaunchVal::Ptr(sp),
                    LaunchVal::Ptr(op),
                    LaunchVal::U32(n as u32),
                ],
            )?;
            return Ok(out.clone());
        }
        Err(OpError::Contract {
            op: "comm_handoff".into(),
            field: "kernel.name",
            expect: "publish / wait / bench_read".into(),
            got: name.to_string(),
        })
    }
}
