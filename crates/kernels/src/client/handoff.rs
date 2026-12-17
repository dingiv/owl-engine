//! **PP 段间 hand-off 的客户端面**（2026-12-16 M4-D2D）。
//!
//! 线格式（与 `ops::comm` 的 `CommHo*` 声明表同序 —— 声明序 = 线序 = 唯一真源）：
//!
//! ```text
//! publish : [T flags, i32 idx, i32 seq]
//! wait    : [T flags, i32 idx, i32 seq, O err, sz timeout_ns]
//! read    : [T src,   O out, i32 n]
//! ```
//!
//! 用法（引擎侧，见 `exec/phases/prefill.rs::prefill_pp`）：
//! - 首段：把 chunk 出口的 4 条流抄进自己的 peer 槽后 `publish(flags, slot, seq)`；
//! - 末段：`wait(flags, slot, seq)` → 拉回本地 → 跑 stage1 → `publish(rel, slot, seq)`；
//! - 首段下一轮覆盖该槽前 `wait(rel, slot, seq_prev)`。
//!
//! 为什么游标在**首段**的 peer 块里（而不是各放一份）：跨卡**写**在
//! 本机驱动上被拒（`CUDA_ERROR_INVALID_VALUE`），只有"消费端拉"可行 ⇒
//! 末段要能读到首段写的游标，游标就必须住在首段的块里（末段经别名读）。

use crate::contract::{Arg, Bytes, Dtype, LaunchMsg, OpError};

/// 游标槽数（拿/放各一个 idx 空间互不重叠：ready 用 0..N，released 用 N..2N）
pub const SLOTS: usize = 4;
/// ready 游标块长度（u32）：`[ready0, ready1, released0, released1]`
pub const FLAGS_WORDS: usize = 2 * SLOTS;

/// `publish` 的发射消息（`flags[idx] = seq`）。
pub fn publish_msg(flags: &Bytes, idx: usize, seq: u32) -> Result<LaunchMsg, OpError> {
    if idx >= FLAGS_WORDS {
        return Err(OpError::Contract {
            op: "comm_ho_publish".into(),
            field: "idx",
            expect: format!("0..{FLAGS_WORDS}"),
            got: idx.to_string(),
        });
    }
    Ok(LaunchMsg {
        kernel: crate::contract::KernelSource {
            name: crate::family::comm::handoff::PUBLISH.to_string(),
            source: String::new(),
        },
        args: vec![
            Arg::block(flags.id, flags.dtype, flags.rank),
            Arg::I32(idx as i32),
            Arg::I32(seq as i32),
        ],
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_mem: 0,
        out_elems: FLAGS_WORDS,
    })
}

/// `wait` 的发射消息（自旋到 `flags[idx] >= seq`；超时写 `err[0]=1`）。
pub fn wait_msg(
    flags: &Bytes,
    idx: usize,
    seq: u32,
    err: &Bytes,
    timeout_ns: u64,
) -> Result<LaunchMsg, OpError> {
    if idx >= FLAGS_WORDS {
        return Err(OpError::Contract {
            op: "comm_ho_wait".into(),
            field: "idx",
            expect: format!("0..{FLAGS_WORDS}"),
            got: idx.to_string(),
        });
    }
    Ok(LaunchMsg {
        kernel: crate::contract::KernelSource {
            name: crate::family::comm::handoff::WAIT.to_string(),
            source: String::new(),
        },
        args: vec![
            Arg::block(flags.id, flags.dtype, flags.rank),
            Arg::I32(idx as i32),
            Arg::I32(seq as i32),
            Arg::block(err.id, err.dtype, err.rank),
            Arg::U64(timeout_ns),
        ],
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_mem: 0,
        out_elems: 1,
    })
}

/// 探针 `read` 的发射消息（逐元素读 `src[0..n]` 归约进 `out[0]`）。
pub fn bench_read_msg(src: &Bytes, out: &Bytes, n: usize, grid: u32) -> LaunchMsg {
    LaunchMsg {
        kernel: crate::contract::KernelSource {
            name: crate::family::comm::handoff::BENCH_READ.to_string(),
            source: String::new(),
        },
        args: vec![
            Arg::block(src.id, Dtype::F16, 1),
            Arg::block(out.id, Dtype::F32, 1),
            Arg::I32(n as i32),
        ],
        grid: (grid.max(1), 1, 1),
        block: (256, 1, 1),
        shared_mem: 0,
        out_elems: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(id: u64, dtype: Dtype) -> Bytes {
        Bytes::new(id, 0, dtype, 1)
    }

    #[test]
    fn idx_out_of_range_is_loud() {
        let f = bytes(1, Dtype::U32);
        let e = bytes(2, Dtype::U32);
        assert!(publish_msg(&f, 0, 1).is_ok());
        assert!(publish_msg(&f, FLAGS_WORDS, 1).is_err(), "越界必须响亮拒");
        assert!(
            wait_msg(&f, FLAGS_WORDS, 1, &e, 5).is_err(),
            "越界必须响亮拒"
        );
    }

    #[test]
    fn slot_order_is_declared() {
        // 声明序 = 线序（F3 成对律）：publish 的线格式必须是 `IO,i32,i32`。
        use crate::spec::{token_of, Param};
        let want: Vec<&'static str> = [
            Param::t_inout("flags", Dtype::U32, 1),
            Param::i32("idx"),
            Param::i32("seq"),
        ]
        .iter()
        .map(token_of)
        .collect();
        let got = crate::ops::comm::COMM_HO_PUBLISH.slot_tokens();
        assert_eq!(got, want, "publish 声明序与线序漂了");
    }
}
