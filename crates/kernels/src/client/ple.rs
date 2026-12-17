//! PLE 查表算子客户端面(类型化 builder;models / engine 视角)。
//!
//! 线格式(唯一真源 = `ops::ple::PleLookupFp8::PARAMS`;按名取址):
//!
//! ```text
//! [T ids, T table, sz n_ids, sz dim, f32 scale, O out]
//! ```
//!
//! 语义见 `cu/ple/lookup_fp8.cu` 头注。两个**调用方必须自己守住**的事实
//! (builder 能查的都查了,查不了的写明在这里):
//!
//! 1. `table` 必须是 **pinned host-mapped 块**(`GpuClient::host_alloc` 的
//!    产物,或对端 `host_attach` 的同一段)。普通设备块也能发射(会读到
//!    设备显存),但那就不是 P2 的 host 表语义 —— 分配侧由
//!    `engine::mem::ple_host::PleHostTable` 收口,不要把裸 `Bytes` 直接喂进来;
//! 2. `ids` 里每个行号必须 `< rows`。核内不做边界检查(行号越界 = 读
//!    相邻 host 页,静默错值);生成侧(`models::ple::ngram_ids`)按
//!    prime 桶保证,装载侧按 `rows` 校验。

use crate::contract::{Arg, Bytes, Dtype, LaunchMsg, OpError};

/// 本算子的发射名(唯一真源 = `ops::ple::PleLookupFp8::ENTRY`)
pub const ENTRY: &str = "owl_ple_lookup_fp8";

/// 线程块宽度(1D 核;与 `auto_grid` 的 256 同口径)
const BLOCK: u32 = 256;

/// 一次 PLE 查表调用。
#[derive(Clone, Debug)]
pub struct PleLookupCall {
    /// 设备侧行号 `[n_ids]`(u32;每 token × heads 一条)
    ids: Bytes,
    /// pinned host-mapped FP8 表 `[rows, dim]`
    table: Bytes,
    /// 输出 f16 `[n_ids, dim]`
    out: Bytes,
    n_ids: u64,
    dim: u64,
    /// `n_ids × dim`(构造期 checked 一次;`to_launch` 不再重算乘法)
    out_elems: usize,
    scale: f32,
}

impl PleLookupCall {
    /// 构造并做**能查的形状/事实校验**(查不了的见模块头注)。
    pub fn new(
        ids: Bytes,
        table: Bytes,
        out: Bytes,
        n_ids: u64,
        dim: u64,
        scale: f32,
    ) -> Result<Self, OpError> {
        check_block("ids", &ids, Dtype::U32, n_ids)?;
        let out_elems = checked_out_elems(n_ids, dim)?;
        check_block("out", &out, Dtype::F16, out_elems as u64)?;
        if table.dtype != Dtype::F8E4M3 {
            return Err(OpError::Contract {
                op: ENTRY.into(),
                field: "slot",
                expect: "table: F8E4M3(PLE 表格式)".into(),
                got: format!("{:?}", table.dtype),
            });
        }
        if table.rank != 2 {
            return Err(OpError::Contract {
                op: ENTRY.into(),
                field: "slot",
                expect: "table: rank 2([rows, dim])".into(),
                got: format!("rank {}", table.rank),
            });
        }
        if dim == 0 || !table.len.is_multiple_of(dim as usize) {
            return Err(OpError::Contract {
                op: ENTRY.into(),
                field: "slot",
                expect: "table: 元素数是 dim 的整数倍([rows, dim] 扁平)".into(),
                got: format!("{} 元素 / dim {dim}", table.len),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(OpError::Contract {
                op: ENTRY.into(),
                field: "scale",
                expect: "有限正数(per-tensor 反量化缩放)".into(),
                got: format!("{scale}"),
            });
        }
        Ok(Self {
            ids,
            table,
            out,
            n_ids,
            dim,
            out_elems,
            scale,
        })
    }

    /// 组装发射消息(`grid` = 自动 1D:ceil(n_ids × dim / 256))。
    pub fn to_launch(&self) -> LaunchMsg {
        let out_elems = self.out_elems;
        let grid = ((out_elems as u32).div_ceil(BLOCK), 1, 1);
        LaunchMsg {
            kernel: crate::contract::KernelSource {
                name: ENTRY.to_string(),
                // 原生通道:source 字段承载**资产 id**(构建期 cubin 查表键),
                // 不是源文本(见 `state::ensure_kernel`)
                source: crate::ops::source(ENTRY).to_string(),
            },
            args: vec![
                Arg::block(self.ids.id, self.ids.dtype, self.ids.rank),
                Arg::block(self.table.id, self.table.dtype, self.table.rank),
                Arg::U64(self.n_ids),
                Arg::U64(self.dim),
                Arg::F32(self.scale),
                Arg::block(self.out.id, self.out.dtype, self.out.rank),
            ],
            grid,
            block: (BLOCK, 1, 1),
            shared_mem: 0,
            out_elems,
        }
    }

    /// 反序列化(7 槽;按名取址)。服务端/测试面用。
    pub fn parse(msg: &LaunchMsg) -> Result<(Self, Bytes), OpError> {
        let s = crate::client::NamedSlots::new(msg)?;
        let ids = s.flat_block("ids")?;
        let table = s.flat_block("table")?;
        let out = s.out_block("out", msg.out_elems)?;
        let (n_ids, dim) = (s.u64("n_ids")?, s.u64("dim")?);
        let out_elems = checked_out_elems(n_ids, dim)?;
        let me = Self {
            ids,
            table,
            out: out.clone(),
            n_ids,
            dim,
            out_elems,
            scale: s.f32("scale")?,
        };
        Ok((me, out))
    }
}

/// `n_ids × dim`:元素数必须能表示为 usize 且落在 1D grid 的 u32 范围内
/// (grid.x 上限 2^31-1;这里用 u32::MAX 作宽松上界,仍能响亮拒绝荒谬输入)。
fn checked_out_elems(n_ids: u64, dim: u64) -> Result<usize, OpError> {
    n_ids
        .checked_mul(dim)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= u32::MAX as usize)
        .ok_or_else(|| OpError::Contract {
            op: ENTRY.into(),
            field: "n_ids",
            expect: "n_ids × dim 可表示为 usize 且 ≤ u32::MAX".into(),
            got: format!("{n_ids} × {dim}"),
        })
}

/// 块事实校验:元素数 = `elems`、dtype 一致(`Bytes.len` 是**元素口径**,
/// 不是字节 —— 见 `contract_vocab::Bytes`)。
fn check_block(name: &'static str, b: &Bytes, dtype: Dtype, elems: u64) -> Result<(), OpError> {
    if b.dtype != dtype {
        return Err(OpError::Contract {
            op: ENTRY.into(),
            field: "slot",
            expect: format!("{name}: {dtype:?}"),
            got: format!("{:?}", b.dtype),
        });
    }
    if b.len != elems as usize {
        return Err(OpError::Contract {
            op: ENTRY.into(),
            field: "slot",
            expect: format!("{name}: {elems} 元素"),
            got: format!("{} 元素", b.len),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_rejects_bad_facts() {
        let ids = Bytes::new(1, 3, Dtype::U32, 1);
        let table = Bytes::new(2, 160 * 4, Dtype::F8E4M3, 2);
        let out = Bytes::new(3, 3 * 4, Dtype::F16, 2);
        let ok = |ids: Bytes, table: Bytes, out: Bytes, scale: f32| {
            PleLookupCall::new(ids, table, out, 3, 4, scale)
        };
        assert!(ok(ids.clone(), table.clone(), out.clone(), 0.5).is_ok());
        // scale 非正 / NaN
        assert!(ok(ids.clone(), table.clone(), out.clone(), 0.0).is_err());
        assert!(ok(ids.clone(), table.clone(), out.clone(), f32::NAN).is_err());
        // 输出长度不契约
        let bad_out = Bytes::new(3, 3 * 4 + 1, Dtype::F16, 2);
        assert!(ok(ids.clone(), table.clone(), bad_out, 0.5).is_err());
        // 表 dtype 不是 FP8
        let bad_table = Bytes::new(2, 640, Dtype::U8, 2);
        assert!(ok(ids.clone(), bad_table, out.clone(), 0.5).is_err());
        // 表 rank 错
        let flat_table = Bytes::new(2, 640, Dtype::F8E4M3, 1);
        assert!(ok(ids.clone(), flat_table, out.clone(), 0.5).is_err());
        // 表元素数不是 dim 的整数倍(行/维错配)
        let ragged = Bytes::new(2, 641, Dtype::F8E4M3, 2);
        assert!(ok(ids, ragged, out, 3.0).is_err());
    }

    #[test]
    fn launch_is_declaration_order() {
        let ids = Bytes::new(1, 2, Dtype::U32, 1);
        let table = Bytes::new(2, 160 * 4, Dtype::F8E4M3, 2);
        let out = Bytes::new(3, 2 * 4, Dtype::F16, 2);
        let msg = PleLookupCall::new(ids, table, out, 2, 4, 0.25)
            .expect("builder")
            .to_launch();
        assert_eq!(msg.kernel.name, ENTRY);
        assert_eq!(msg.args.len(), 6);
        assert!(matches!(msg.args[0], Arg::Block { id: 1, .. }));
        assert!(matches!(msg.args[1], Arg::Block { id: 2, .. }));
        assert!(matches!(msg.args[2], Arg::U64(2)));
        assert!(matches!(msg.args[3], Arg::U64(4)));
        assert!(matches!(msg.args[4], Arg::F32(v) if v == 0.25));
        assert!(matches!(msg.args[5], Arg::Block { id: 3, .. }));
        assert_eq!(msg.out_elems, 8);
        assert_eq!(msg.grid, (1, 1, 1));
        assert_eq!(msg.block, (BLOCK, 1, 1));
    }

    #[test]
    fn parse_roundtrips_builder() {
        let ids = Bytes::new(1, 2, Dtype::U32, 1);
        let table = Bytes::new(2, 160 * 4, Dtype::F8E4M3, 2);
        let out = Bytes::new(3, 2 * 4, Dtype::F16, 2);
        let msg = PleLookupCall::new(ids, table, out, 2, 4, 0.25)
            .expect("builder")
            .to_launch();
        let (call, parsed_out) = PleLookupCall::parse(&msg).expect("parse");
        assert_eq!(call.n_ids, 2);
        assert_eq!(call.dim, 4);
        assert_eq!(call.scale, 0.25);
        assert_eq!(call.table.id, 2);
        assert_eq!(parsed_out.id, 3);
    }
}

// ============================================================================
// §P3:gate / conv(prefill / step)—— 类型化 builder
// ============================================================================
//
// 几何单一真源 = `driver::ple::{gate,conv_prefill,conv_step}`(与解释器
// 运行期拾取同一条函数);本文件只摆槽位 + 做能查的事实校验。
// 全部 f16(激活/权重)+ f32(conv 状态);dtype 不符 = 结构化拒。

use crate::driver::DType as D;

/// 一次 PLE 门控调用(`owl_ple_gate_f16`)。
#[derive(Clone, Debug)]
pub struct PleGateCall {
    key: Bytes,
    value: Bytes,
    hidden: Bytes,
    nk: Bytes,
    nq: Bytes,
    ncw: Bytes,
    out: Bytes,
    tokens: usize,
    h: usize,
    hc: usize,
    eps: f32,
}

impl PleGateCall {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: Bytes,
        value: Bytes,
        hidden: Bytes,
        nk: Bytes,
        nq: Bytes,
        ncw: Bytes,
        out: Bytes,
        tokens: usize,
        h: usize,
        hc: usize,
        eps: f32,
    ) -> Result<Self, OpError> {
        let c = (h * hc) as u64;
        check_block("key", &key, Dtype::F16, (tokens as u64) * c)?;
        check_block("value", &value, Dtype::F16, (tokens as u64) * h as u64)?;
        check_block("hidden", &hidden, Dtype::F16, (tokens as u64) * c)?;
        check_block("nk", &nk, Dtype::F16, c)?;
        check_block("nq", &nq, Dtype::F16, c)?;
        check_block("ncw", &ncw, Dtype::F16, c)?;
        check_block("out", &out, Dtype::F16, (tokens as u64) * 2 * c)?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(OpError::Contract {
                op: crate::ops::ple::PLE_GATE_F16.entry.into(),
                field: "eps",
                expect: "有限正数".into(),
                got: format!("{eps}"),
            });
        }
        Ok(Self {
            key,
            value,
            hidden,
            nk,
            nq,
            ncw,
            out,
            tokens,
            h,
            hc,
            eps,
        })
    }

    pub fn to_launch(&self) -> LaunchMsg {
        let pick = crate::driver::ple::gate(D::F16, self.tokens, self.hc);
        built_launch(
            pick,
            vec![
                block_arg(&self.key),
                block_arg(&self.value),
                block_arg(&self.hidden),
                block_arg(&self.nk),
                block_arg(&self.nq),
                block_arg(&self.ncw),
                Arg::U64(self.tokens as u64),
                Arg::U64(self.h as u64),
                Arg::U64(self.hc as u64),
                Arg::F32(self.eps),
                block_arg(&self.out),
            ],
            self.tokens * self.hc * self.h * 2,
        )
    }
}

/// 一次 PLE conv(prefill 单序列 / step 多序列)调用。
///
/// `step = false`: `x [T, C]`、`slots [1]`;`step = true`: `x [B, C]`、`slots [B]`。
#[derive(Clone, Debug)]
pub struct PleConvCall {
    x: Bytes,
    w: Bytes,
    state: Bytes,
    slots: Bytes,
    out: Bytes,
    rows: usize,
    c: usize,
    k: usize,
    d: usize,
    state_len: usize,
    step: bool,
}

impl PleConvCall {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: Bytes,
        w: Bytes,
        state: Bytes,
        slots: Bytes,
        out: Bytes,
        rows: usize,
        c: usize,
        k: usize,
        d: usize,
        state_len: usize,
        step: bool,
    ) -> Result<Self, OpError> {
        let op = if step {
            crate::ops::ple::PLE_CONV_STEP_F16.entry
        } else {
            crate::ops::ple::PLE_CONV_PREFILL_F16.entry
        };
        if rows == 0 || c == 0 || k == 0 || d == 0 {
            return Err(OpError::Contract {
                op: op.into(),
                field: "rows",
                expect: "rows/C/K/D 必须 > 0".into(),
                got: format!("rows={rows} C={c} K={k} D={d}"),
            });
        }
        let slots_len = if step { rows as u64 } else { 1 };
        check_block("x", &x, Dtype::F16, (rows as u64) * c as u64)?;
        check_block("w", &w, Dtype::F16, (c as u64) * k as u64)?;
        check_block("slots", &slots, Dtype::F32, slots_len)?;
        check_block("out", &out, Dtype::F16, (rows as u64) * c as u64)?;
        if state.dtype != Dtype::F32 || state.rank != 3 {
            return Err(OpError::Contract {
                op: op.into(),
                field: "slot",
                expect: "state: f32 [slots, C, state_len]".into(),
                got: format!("{:?} rank {}", state.dtype, state.rank),
            });
        }
        if !state.len.is_multiple_of(c * state_len) {
            return Err(OpError::Contract {
                op: op.into(),
                field: "slot",
                expect: "state 元素数 = 槽数 × C × state_len".into(),
                got: format!("{} 元素 / C={c} state_len={state_len}", state.len),
            });
        }
        if state_len != (k - 1) * d {
            return Err(OpError::Contract {
                op: op.into(),
                field: "state_len",
                expect: "(K-1)·D".into(),
                got: format!("{state_len} ≠ ({k}-1)·{d}"),
            });
        }
        Ok(Self {
            x,
            w,
            state,
            slots,
            out,
            rows,
            c,
            k,
            d,
            state_len,
            step,
        })
    }

    pub fn to_launch(&self) -> LaunchMsg {
        let pick = if self.step {
            crate::driver::ple::conv_step(D::F16, self.c, self.rows)
        } else {
            crate::driver::ple::conv_prefill(D::F16, self.c)
        };
        let args = vec![
            block_arg(&self.x),
            block_arg(&self.w),
            block_arg(&self.state),
            block_arg(&self.slots),
            Arg::U64(self.rows as u64),
            Arg::U64(self.c as u64),
            Arg::U64(self.k as u64),
            Arg::U64(self.d as u64),
            Arg::U64(self.state_len as u64),
            block_arg(&self.out),
        ];
        // 标量槽序与声明一致(rows 在 step 文档里叫 B,同一个槽)
        built_launch(pick, args, self.rows * self.c)
    }
}

fn block_arg(b: &Bytes) -> Arg {
    Arg::block(b.id, b.dtype, b.rank)
}

/// `KernelPick` → 完整 `LaunchMsg`(名字/源码/几何全部来自声明 + driver)
fn built_launch(pick: crate::driver::KernelPick, args: Vec<Arg>, out_elems: usize) -> LaunchMsg {
    let source = crate::ops::source(pick.name).to_string();
    LaunchMsg {
        kernel: crate::contract::KernelSource {
            name: pick.name.to_string(),
            source,
        },
        args,
        grid: pick.shape.grid,
        block: pick.shape.block,
        shared_mem: pick.shape.smem,
        out_elems,
    }
}

#[cfg(test)]
mod tests_p3 {
    use super::*;

    /// builder 只做能查的事实(形状/槽数/几何);错一个就必须拒。
    #[test]
    fn p3_builders_reject_bad_facts() {
        let (t, h, hc) = (3usize, 2usize, 2usize);
        let c = h * hc;
        let key = Bytes::new(1, t * c, Dtype::F16, 2);
        let value = Bytes::new(2, t * h, Dtype::F16, 2);
        let hidden = Bytes::new(3, t * c, Dtype::F16, 2);
        let nk = Bytes::new(4, c, Dtype::F16, 1);
        let nq = Bytes::new(5, c, Dtype::F16, 1);
        let ncw = Bytes::new(6, c, Dtype::F16, 1);
        let out = Bytes::new(7, t * 2 * c, Dtype::F16, 2);
        assert!(PleGateCall::new(
            key.clone(),
            value.clone(),
            hidden.clone(),
            nk.clone(),
            nq.clone(),
            ncw.clone(),
            out.clone(),
            t,
            h,
            hc,
            1e-6
        )
        .is_ok());
        // value 宽度错(应是 t×H)
        assert!(PleGateCall::new(
            key.clone(),
            hidden.clone(),
            hidden.clone(),
            nk.clone(),
            nq.clone(),
            ncw.clone(),
            out.clone(),
            t,
            h,
            hc,
            1e-6
        )
        .is_err());
        // eps
        assert!(PleGateCall::new(
            key.clone(),
            value.clone(),
            hidden.clone(),
            nk.clone(),
            nq.clone(),
            ncw.clone(),
            out.clone(),
            t,
            h,
            hc,
            0.0
        )
        .is_err());

        // conv:state [1, C, 9] f32
        let (k, d, state_len) = (4usize, 3usize, 9usize);
        let x = Bytes::new(10, t * c, Dtype::F16, 2);
        let w = Bytes::new(11, c * k, Dtype::F16, 2);
        let state = Bytes::new(12, c * state_len, Dtype::F32, 3);
        let slots = Bytes::new(13, 1, Dtype::F32, 1);
        let out2 = Bytes::new(14, t * c, Dtype::F16, 2);
        assert!(PleConvCall::new(
            x.clone(),
            w.clone(),
            state.clone(),
            slots.clone(),
            out2.clone(),
            t,
            c,
            k,
            d,
            state_len,
            false
        )
        .is_ok());
        // state_len ≠ (K-1)·D
        assert!(PleConvCall::new(
            x.clone(),
            w.clone(),
            state.clone(),
            slots.clone(),
            out2.clone(),
            t,
            c,
            k,
            d,
            state_len + 1,
            false
        )
        .is_err());
        // state dtype 错(f16)
        let bad_state = Bytes::new(12, c * state_len, Dtype::F16, 3);
        assert!(PleConvCall::new(
            x.clone(),
            w.clone(),
            bad_state,
            slots.clone(),
            out2.clone(),
            t,
            c,
            k,
            d,
            state_len,
            false
        )
        .is_err());
    }

    /// 发射几何/槽序与声明一致(名字、参数个数、grid)
    #[test]
    fn p3_launch_shapes_and_order() {
        let (t, h, hc) = (3usize, 2usize, 2usize);
        let c = h * hc;
        let gate = PleGateCall::new(
            Bytes::new(1, t * c, Dtype::F16, 2),
            Bytes::new(2, t * h, Dtype::F16, 2),
            Bytes::new(3, t * c, Dtype::F16, 2),
            Bytes::new(4, c, Dtype::F16, 1),
            Bytes::new(5, c, Dtype::F16, 1),
            Bytes::new(6, c, Dtype::F16, 1),
            Bytes::new(7, t * 2 * c, Dtype::F16, 2),
            t,
            h,
            hc,
            1e-6,
        )
        .expect("gate builder")
        .to_launch();
        assert_eq!(gate.kernel.name, "owl_ple_gate_f16");
        assert_eq!(gate.args.len(), 11);
        assert_eq!(gate.grid, ((t * hc) as u32, 1, 1));
        assert_eq!(gate.block, (256, 1, 1));
        assert_eq!(gate.out_elems, t * 2 * c);

        let (k, d, state_len) = (4usize, 3usize, 9usize);
        let conv = PleConvCall::new(
            Bytes::new(10, t * c, Dtype::F16, 2),
            Bytes::new(11, c * k, Dtype::F16, 2),
            Bytes::new(12, 2 * c * state_len, Dtype::F32, 3),
            Bytes::new(13, 1, Dtype::F32, 1),
            Bytes::new(14, t * c, Dtype::F16, 2),
            t,
            c,
            k,
            d,
            state_len,
            false,
        )
        .expect("conv builder")
        .to_launch();
        assert_eq!(conv.kernel.name, "owl_ple_conv_prefill_f16");
        assert_eq!(conv.args.len(), 10);
        assert_eq!(conv.grid, (c.div_ceil(32) as u32, 1, 1));
        assert_eq!(conv.block, (32, 8, 1));
        // step:grid.y = B(上面 builder 的 rows=t 就是 B)
        let step = PleConvCall::new(
            Bytes::new(10, t * c, Dtype::F16, 2),
            Bytes::new(11, c * k, Dtype::F16, 2),
            Bytes::new(12, 2 * c * state_len, Dtype::F32, 3),
            Bytes::new(13, t, Dtype::F32, 1),
            Bytes::new(14, t * c, Dtype::F16, 2),
            t,
            c,
            k,
            d,
            state_len,
            true,
        )
        .expect("step builder")
        .to_launch();
        assert_eq!(step.kernel.name, "owl_ple_conv_step_f16");
        assert_eq!(step.grid, (c.div_ceil(32) as u32, t as u32, 1));
        assert_eq!(step.block, (32, 1, 1));
    }
}
