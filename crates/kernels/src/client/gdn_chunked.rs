//! GDN chunked 客户端面 —— 类型化调用框架(M3 旁路样板,2026-10-12)。
//!
//! 替代 models/layers/gdn.rs 的 25 行手摆 `Vec<Arg>`(契约腐烂案现场):
//! builder 按 shape 校验,槽序/dtype 编码/标量位型由本模块单源;
//! models 调用点只剩「拿什么喂它」的语义决策。
//!
//! **线格式契约**(与现役 foreign 链逐字节同构,旁路互读):
//! ```text
//! args = [Block q, Block k, Block v, Block beta, Block gate, Block state,
//!         Block out,                       ← 解释器追加
//!         U64 t, U64 slot, U64 nv, U64 nk, U64 kd, U64 scale_bits]
//! sig = "T,T,T,T,T,T,T,O,sz,sz,sz,sz,sz,sz,sz,sz"
//! ```
//! dtype 配方(生产):q/k/v/beta = f16,gate = f16(raw,handler 内铸
//! f32/bf16),state = f32 槽块 [slots, HV, KD, VD],out = f16。
//!
//! ⚠️ g 语义律:本面只产 **raw gate**;cumsum 产物是运行时私有态,
//! 客户端不可达(类型面堵死 raw/cumsum 混喂)。

use crate::contract::{Arg, Bytes, KernelSource, LaunchMsg, OpError};

/// 家族名(字面量住址 = `family::gdn_chunked`;models 经本常量引用)
pub const GDN_CHUNKED: &str = crate::family::gdn_chunked::GDN_CHUNKED_FWD;
/// 槽序签名(lower_kernel 对位;O = 输出槽)
pub const SIG: &str = "T,T,T,T,T,T,T,O,sz,sz,sz,sz,sz,sz,sz,sz";

/// `parse` 取用的槽名(声明序) —— F3 成对律;
/// `client::tests::parse_slots_are_exactly_declared` 逐字锁死。
pub const PARSE_SLOTS: &[&str] = &[
    "q",
    "k",
    "v",
    "beta",
    "gate",
    "state",
    "tables",
    "out",
    "t",
    "slot",
    "nv",
    "nk",
    "kd",
    "scale_bits",
    "nt",
    "gdn_precision",
];

/// raw 门控(f16;层侧 g 原块)—— 客户端面唯一产出的 g 形态
#[derive(Clone, Debug)]
pub struct GateRaw(pub Bytes);

/// GDN 状态槽寻址(state 池块 + slot 标量;池 [slots, HV, KD, VD] f32)
#[derive(Clone, Debug)]
pub struct StateSlot {
    pub pool: Bytes,
    pub slot: u32,
}

/// 形状 + 标量族(运行时常量;scale = kd^-0.5 由构造器推导,免手撸位型)
#[derive(Clone, Copy, Debug)]
pub struct GdnShape {
    pub t: u32,
    pub nv: u32,
    pub nk: u32,
    pub kd: u32,
}

impl GdnShape {
    /// attention scale(kd^-0.5;位型编码由本模块单源,调用点零手撸)
    pub fn scale(self) -> f32 {
        1.0 / (self.kd as f32).sqrt()
    }
    pub fn scale_bits(self) -> u64 {
        self.scale().to_bits() as u64
    }
    pub fn nt(self) -> u32 {
        self.t.div_ceil(64)
    }
}

/// 序列表块句柄 + 块数(P-6b;引擎按 `t_real` 写,FLA 语义见
/// `family::gdn_chunked::{CU_OFF, COFF_OFF, IDX_OFF}`)
#[derive(Clone, Debug)]
pub struct TablesSlot {
    pub tables: Bytes,
    /// `nt = ceil(t_real / BT)`
    pub nt: usize,
}

/// 类型化调用(字段私有;builder 装配,parse 重建)
#[derive(Clone, Debug)]
pub struct GdnChunkedCall {
    q: Bytes,
    k: Bytes,
    v: Bytes,
    beta: Bytes,
    gate: GateRaw,
    state: StateSlot,
    /// 序列表(cu|coff|idx;P-6b —— 引擎写,核读)
    tables: TablesSlot,
    shape: GdnShape,
    /// 0 = bf16（历史档），1 = f16（高精度档）；由 `[kernel] gdn_precision` 映射。
    precision: u64,
}

impl GdnChunkedCall {
    pub fn builder(shape: GdnShape) -> GdnChunkedCallBuilder {
        GdnChunkedCallBuilder {
            shape,
            q: None,
            k: None,
            v: None,
            beta: None,
            gate: None,
            state: None,
            tables: None,
            precision: 0,
        }
    }

    /// 输入槽(7 Block;顺序即契约 —— `tables` 是 P-6b 新增的序列表)
    pub fn ins_args(&self) -> [Arg; 7] {
        [
            Arg::block(self.q.id, self.q.dtype, self.q.rank),
            Arg::block(self.k.id, self.k.dtype, self.k.rank),
            Arg::block(self.v.id, self.v.dtype, self.v.rank),
            Arg::block(self.beta.id, self.beta.dtype, self.beta.rank),
            Arg::block(self.gate.0.id, self.gate.0.dtype, self.gate.0.rank),
            Arg::block(
                self.state.pool.id,
                self.state.pool.dtype,
                self.state.pool.rank,
            ),
            Arg::block(
                self.tables.tables.id,
                self.tables.tables.dtype,
                self.tables.tables.rank,
            ),
        ]
    }

    /// 标量值(models 侧 TensorOps::arg_usize 胶水用;序/编码单源)
    pub fn scalar_u64s(&self) -> [u64; 8] {
        let s = self.shape;
        [
            s.t as u64,
            self.state.slot as u64,
            s.nv as u64,
            s.nk as u64,
            s.kd as u64,
            s.scale_bits(),
            self.tables.nt as u64,
            self.precision,
        ]
    }

    /// 标量槽(8 sz;编码单源:scale = f32 位型入 U64)
    pub fn scalar_args(&self) -> [Arg; 8] {
        let s = self.shape;
        [
            Arg::U64(s.t as u64),
            Arg::U64(self.state.slot as u64),
            Arg::U64(s.nv as u64),
            Arg::U64(s.nk as u64),
            Arg::U64(s.kd as u64),
            Arg::U64(s.scale_bits()),
            Arg::U64(self.tables.nt as u64),
            Arg::U64(self.precision),
        ]
    }

    /// 反序列化唯一点:server 面从此读。**按名取址**(F3,2026-10-15):
    /// 槽名/槽序全取自声明表(`ops::gdn_chunked`),同型槽对调或名字漂移
    /// ⇒ **结构化拒**,不再有第二份槽序语义(旧“位置切片 + 个数断言”
    /// 的缺口已堵)。
    /// out = 解释器追加的输出块(O 槽)。BlockSlice 仅认零偏移
    /// (eval slice_view(0,..) 合法产物;非零偏移本面不适用 —— 与
    /// gdn_scalar 面同一口径,2026-10-12 review I-6 统一)。
    pub fn parse(msg: &LaunchMsg) -> Result<(Self, Bytes), OpError> {
        let s = crate::client::NamedSlots::new(msg)?;
        let shape = GdnShape {
            t: s.u64("t")? as u32,
            nv: s.u64("nv")? as u32,
            nk: s.u64("nk")? as u32,
            kd: s.u64("kd")? as u32,
        };
        let out = s.out_block("out", msg.out_elems)?;
        let call = Self {
            q: s.flat_block("q")?,
            k: s.flat_block("k")?,
            v: s.flat_block("v")?,
            beta: s.flat_block("beta")?,
            gate: GateRaw(s.flat_block("gate")?),
            state: StateSlot {
                pool: s.flat_block("state")?,
                slot: s.u64("slot")? as u32,
            },
            tables: TablesSlot {
                tables: s.flat_block("tables")?,
                nt: s.u64("nt")? as usize,
            },
            shape,
            precision: s.u64("gdn_precision")?,
        };
        Ok((call, out))
    }

    /// 完整发射消息(旁路直发形态;解释器路径用 ins_args/scalar_args)。
    /// out 由调用方传入(直发面无解释器代分配)。
    pub fn to_launch(&self, out: Bytes) -> LaunchMsg {
        let mut args: Vec<Arg> = Vec::with_capacity(16);
        args.extend(self.ins_args());
        args.push(Arg::block(out.id, out.dtype, out.rank));
        args.extend(self.scalar_args());
        LaunchMsg {
            kernel: KernelSource {
                name: GDN_CHUNKED.to_string(),
                source: String::new(),
            },
            args,
            grid: (0, 0, 0), // foreign 面:grid/block 由 runtime 单源(核内常量)
            block: (0, 0, 0),
            shared_mem: 0,
            // vd = kd(GDN 家族律,server 同式推导;零字面量 —— 2026-10-12 review G 案)
            out_elems: self.shape.t as usize * self.shape.nv as usize * self.shape.kd as usize,
        }
    }

    // ── 访问器(runtime 只读消费;字段私有防漂移)──
    pub fn precision(&self) -> u64 {
        self.precision
    }

    pub fn q(&self) -> &Bytes {
        &self.q
    }
    pub fn k(&self) -> &Bytes {
        &self.k
    }
    pub fn v(&self) -> &Bytes {
        &self.v
    }
    pub fn beta(&self) -> &Bytes {
        &self.beta
    }
    pub fn gate(&self) -> &GateRaw {
        &self.gate
    }
    pub fn state(&self) -> &StateSlot {
        &self.state
    }
    pub fn shape(&self) -> GdnShape {
        self.shape
    }
    pub fn tables(&self) -> &TablesSlot {
        &self.tables
    }
}

/// builder(字段名即契约;类型不对编译不过,长度不对构造期结构化报错)
pub struct GdnChunkedCallBuilder {
    shape: GdnShape,
    q: Option<Bytes>,
    k: Option<Bytes>,
    v: Option<Bytes>,
    beta: Option<Bytes>,
    gate: Option<GateRaw>,
    state: Option<StateSlot>,
    tables: Option<TablesSlot>,
    precision: u64,
}

impl GdnChunkedCallBuilder {
    fn check(&self, b: &Bytes, want_elems: usize, field: &'static str) -> Result<(), OpError> {
        // 全局硬律 numel > 0:形状派生长度为零 ⇒ 构造期结构化拒
        // (带槽名 + 块 id,§5.3 ExtentLaw 哨兵)
        crate::contract::require_numel(want_elems, field, GDN_CHUNKED, b.id)?;
        // Bytes.len = f32 元素口径账长;f16 块账长 = 元素数(C1 同律)。
        // len=0 = 叶子占位(裸 id),放行(测试域/特殊流)。
        if b.len != 0 && b.len != want_elems {
            return Err(OpError::Contract {
                op: GDN_CHUNKED.to_string(),
                field,
                expect: format!("{want_elems} elems (t·dim)"),
                got: format!("块 id={} len={}", b.id, b.len),
            });
        }
        Ok(())
    }

    pub fn q(mut self, b: &Bytes) -> Result<Self, OpError> {
        self.check(
            b,
            self.shape.t as usize * self.shape.nk as usize * self.shape.kd as usize,
            "q",
        )?;
        self.q = Some(b.clone());
        Ok(self)
    }

    pub fn k(mut self, b: &Bytes) -> Result<Self, OpError> {
        self.check(
            b,
            self.shape.t as usize * self.shape.nk as usize * self.shape.kd as usize,
            "k",
        )?;
        self.k = Some(b.clone());
        Ok(self)
    }

    pub fn v(mut self, b: &Bytes) -> Result<Self, OpError> {
        // vd = kd(GDN 家族律;零字面量,变架构随 GdnShape 单源)
        self.check(
            b,
            self.shape.t as usize * self.shape.nv as usize * self.shape.kd as usize,
            "v",
        )?;
        self.v = Some(b.clone());
        Ok(self)
    }

    pub fn beta(mut self, b: &Bytes) -> Result<Self, OpError> {
        self.check(b, self.shape.t as usize * self.shape.nv as usize, "beta")?;
        self.beta = Some(b.clone());
        Ok(self)
    }

    /// raw 门控(f16;[T, NV])
    pub fn gate_raw(mut self, b: &Bytes) -> Result<Self, OpError> {
        self.check(b, self.shape.t as usize * self.shape.nv as usize, "gate")?;
        self.gate = Some(GateRaw(b.clone()));
        Ok(self)
    }

    pub fn state(mut self, pool: &Bytes, slot: u32) -> Result<Self, OpError> {
        // 池账长 = slots·HV·KD·VD(f32 口径;VD = kd 家族律)。slots 不入
        // 契约,以整除性 + slot 越界两道校验替代(2026-10-12 review G 案:
        // 原空体 if 为死校验,静默放行已删除)。
        let slot_stride = self.shape.nv as usize * self.shape.kd as usize * self.shape.kd as usize;
        if pool.len != 0 {
            if !pool.len.is_multiple_of(slot_stride) {
                return Err(OpError::Contract {
                    op: GDN_CHUNKED.to_string(),
                    field: "state",
                    expect: format!("池长为 slot_stride({slot_stride}) 的整倍数"),
                    got: pool.len.to_string(),
                });
            }
            if slot as usize >= pool.len / slot_stride {
                return Err(OpError::Contract {
                    op: GDN_CHUNKED.to_string(),
                    field: "slot",
                    expect: format!("< {}(池长/stride)", pool.len / slot_stride),
                    got: slot.to_string(),
                });
            }
        }
        self.state = Some(StateSlot {
            pool: pool.clone(),
            slot,
        });
        Ok(self)
    }

    /// **序列表**入面(P-6b):`nt = ceil(t_real / BT)`;块长按
    /// `family::gdn_chunked::table_bytes(nt)` 起算(容差:块可以更大,
    /// 引擎按 `nt_cap` 定容 ⇒ 只校验"装得下")
    pub fn precision(mut self, precision: u64) -> Self {
        self.precision = precision;
        self
    }

    pub fn tables(mut self, b: &Bytes, nt: usize) -> Result<Self, OpError> {
        let need = crate::family::gdn_chunked::table_bytes(nt);
        if b.len != 0 && b.len < need {
            return Err(OpError::Contract {
                op: GDN_CHUNKED.to_string(),
                field: "tables",
                expect: format!("≥ {need} B (nt={nt};cu|coff|idx 布局)"),
                got: format!("块 id={} len={}", b.id, b.len),
            });
        }
        self.tables = Some(TablesSlot {
            tables: b.clone(),
            nt,
        });
        Ok(self)
    }

    pub fn build(self) -> Result<GdnChunkedCall, OpError> {
        let missing = [
            ("q", self.q.is_none()),
            ("k", self.k.is_none()),
            ("v", self.v.is_none()),
            ("beta", self.beta.is_none()),
            ("gate", self.gate.is_none()),
            ("state", self.state.is_none()),
            ("tables", self.tables.is_none()),
        ]
        .into_iter()
        .filter(|(_, miss)| *miss)
        .map(|(n, _)| n)
        .collect::<Vec<_>>()
        .join(",");
        if !missing.is_empty() {
            return Err(OpError::Contract {
                op: GDN_CHUNKED.to_string(),
                field: "builder",
                expect: "全部字段就位".into(),
                got: format!("缺 {missing}"),
            });
        }
        Ok(GdnChunkedCall {
            q: self.q.unwrap(),
            k: self.k.unwrap(),
            v: self.v.unwrap(),
            beta: self.beta.unwrap(),
            gate: self.gate.unwrap(),
            state: self.state.unwrap(),
            tables: self.tables.unwrap(),
            shape: self.shape,
            precision: self.precision,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Dtype;

    fn shape(t: u32) -> GdnShape {
        GdnShape {
            t,
            nv: 48,
            nk: 16,
            kd: 128,
        }
    }

    /// 测试块:事实按本面配方填(q/k/v/beta/gate = F16;state = F32 [slots,HV,KD,VD];out = F16 [t,nv,kd])
    fn dummy(id: u64, len: usize) -> Bytes {
        Bytes::new(id, len, Dtype::F16, 3)
    }

    /// 指定事实的测试块(beta/gate = F16x2;state = F32x4)
    fn dummy_f(id: u64, len: usize, dtype: Dtype, rank: u8) -> Bytes {
        Bytes::new(id, len, dtype, rank)
    }

    fn sample(t: u32) -> GdnChunkedCall {
        let s = shape(t);
        // 序列表(P-6b):nt 由真长度推(与生产同式),块长按 table_bytes(nt)
        let nt = (t as usize).div_ceil(crate::family::gdn_chunked::BT).max(1);
        GdnChunkedCall::builder(s)
            .q(&dummy(1, (s.t as usize) * 16 * 128))
            .unwrap()
            .k(&dummy(2, (s.t as usize) * 16 * 128))
            .unwrap()
            .v(&dummy(3, (s.t as usize) * 48 * 128))
            .unwrap()
            .beta(&dummy_f(4, (s.t as usize) * 48, Dtype::F16, 2))
            .unwrap()
            .gate_raw(&dummy_f(5, (s.t as usize) * 48, Dtype::F16, 2))
            .unwrap()
            .state(&dummy_f(6, 48 * 128 * 128, Dtype::F32, 4), 0)
            .unwrap()
            .tables(
                &dummy_f(
                    7,
                    crate::family::gdn_chunked::table_bytes(nt),
                    Dtype::U32,
                    1,
                ),
                nt,
            )
            .unwrap()
            .build()
            .unwrap()
    }

    /// roundtrip property:parse(to_launch(x)) == x(契约单源的结构锁)
    #[test]
    fn roundtrip_preserves_call() {
        let call = sample(128);
        let out = dummy(99, 128 * 48 * 128);
        let msg = call.to_launch(out.clone());
        let (back, out2) = GdnChunkedCall::parse(&msg).unwrap();
        assert_eq!(back.q().id, call.q().id);
        assert_eq!(back.k().id, call.k().id);
        assert_eq!(back.v().id, call.v().id);
        assert_eq!(back.beta().id, call.beta().id);
        assert_eq!(back.gate().0.id, call.gate().0.id);
        assert_eq!(back.state().pool.id, call.state().pool.id);
        assert_eq!(back.state().slot, call.state().slot);
        assert_eq!(back.tables().tables.id, call.tables().tables.id);
        assert_eq!(back.tables().nt, call.tables().nt);
        assert_eq!(back.shape().t, call.shape().t);
        assert_eq!(back.shape().scale_bits(), call.shape().scale_bits());
        assert_eq!(out2.id, out.id);
    }

    /// 线格式兼容:与现役 lower_kernel 产物逐字节对位
    /// (旁路战略:新旧链互读,M4 一键切换的前提)
    #[test]
    fn wire_compatible_with_legacy_lower() {
        let call = sample(64);
        let msg = call.to_launch(dummy(99, 64 * 48 * 128));
        assert_eq!(msg.kernel.name, GDN_CHUNKED);
        // 8 块(q/k/v/beta/gate/state/**tables**/out)+ **8 标量**(P-6b 七件 +
        // 7e1ed2b3 的中间量精度 `gdn_precision`—— 该 commit 只改了 client 与
        // PARAMS,漏了这两处断言 ⇒ 2026-12-07 补齐)
        let mut blocks = 0;
        let mut scalars: Vec<u64> = Vec::new();
        for a in &msg.args {
            match a {
                Arg::Block { .. } => blocks += 1,
                Arg::U64(v) => scalars.push(*v),
                other => panic!("线格式外元素: {other:?}"),
            }
        }
        assert_eq!(blocks, 8);
        assert_eq!(
            scalars,
            vec![64, 0, 48, 16, 128, shape(64).scale_bits(), 1, 0],
            "标量序/位型漂移(次末 = nt,t=64 ⇒ 1;末 = gdn_precision,0=bf16)"
        );
    }

    /// builder 长度校验:错块在构造期结构化报错(不进 GPU)
    #[test]
    fn builder_rejects_wrong_len() {
        let s = shape(64);
        let r = GdnChunkedCall::builder(s).q(&dummy(1, 999)); // 长度错:构造期即拒,链条在此断
        match r {
            Err(OpError::Contract { field: "q", .. }) => {}
            Err(e) => panic!("期望 q 长度 Contract 错,实得 {e}"),
            Ok(_) => panic!("期望 q 长度 Contract 错,实得 Ok"),
        }
    }

    /// 零长槽哨兵(§5.3 ExtentLaw):形状派生长度为零 ⇒ 构造期结构化拒,
    /// 错误带槽名 + 块 id(不是 panic、不是静默)。
    #[test]
    fn builder_rejects_zero_len_shape() {
        let s = GdnShape {
            t: 0,
            nv: 48,
            nk: 16,
            kd: 128,
        };
        let r = GdnChunkedCall::builder(s).q(&dummy(7, 0));
        let msg = match r {
            Err(e) => format!("{e}"),
            Ok(_) => panic!("期望 q 零长 Contract 错,实得 Ok"),
        };
        assert_eq!(
            msg,
            "contract gdn_chunked_delta_rule_fwd: q 期望 numel ≥ 1(零长块/槽 = 上游形状 bug) 实得 块 id=7 numel=0"
        );
    }
}
