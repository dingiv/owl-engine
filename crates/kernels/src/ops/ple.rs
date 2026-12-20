//! PLE(n-gram embedding)算子声明 —— **P2:host FP8 表 UVA 查表**。
//!
//! 族归属 = native(AOT 直发);语义真源 = `models::ple`(P1 纯 CPU 参考)。
//! 本表只钉三件事:
//!
//! 1. **槽序**(`PARAMS`):`ids`(设备 u32 行号)/ `table`(pinned host-mapped
//!    FP8 大表)/ `n_ids` / `dim` / `scale` / `out`(f16);
//! 2. **数值律**:输出必须有限(表里出现 NaN 字节 = 量化/装载面坏了,
//!    要在门内响亮红,而不是把 NaN 喂进后面 60 层);
//! 3. **捕获证据**:核内无宿主工作、输入形状固定 ⇒ 可入图(实际入图由
//!    P3 的层接线决定,这里声明的是事实,不是承诺)。
//!
//! 为什么 `table` 的 dtype 是 `F8E4M3` 而不是 `U8`:表是 FP8 格式的语义块
//! (2026-10-16 收窄纪律:fp8 必须点名格式,`U8` 只留真正不透明的字节块)。
//! `ids` 用 `U32` 同理 —— 行号是整数,不是"随便四字节"。

use owl_macros::kernel_tags;

use crate::contract::{Dtype, Law};
use crate::spec::{meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param};

/// 单一提升点(build.rs 扫描 `pub static … KernelMeta = meta_of::<…>()`)
pub static PLE_LOOKUP_FP8: KernelMeta = meta_of::<PleLookupFp8>();
pub static PLE_GATE_F16: KernelMeta = meta_of::<PleGateF16>();
pub static PLE_CONV_PREFILL_F16: KernelMeta = meta_of::<PleConvPrefillF16>();
pub static PLE_CONV_STEP_F16: KernelMeta = meta_of::<PleConvStepF16>();
pub static PLE_CONV_PREFILL_SPEC_F16: KernelMeta = meta_of::<PleConvPrefillSpecF16>();

/// `owl_ple_lookup_fp8` —— PLE 行查表 + FP8→f16 反量化(单核)。
///
/// 语义见 `.cu` 头注;与 `models::ple::PleTable::lookup_into` 逐元素等价
/// (GPU/CPU 逐行对拍门在 `crates/engine/tests/ple_lookup_gate.rs`)。
pub struct PleLookupFp8;

#[kernel_tags("dom.elem", "role.embed")]
impl KernelSpec for PleLookupFp8 {
    const ENTRY: &'static str = "owl_ple_lookup_fp8";
    const SRC: &'static str = "cu/ple/lookup_fp8.cu";
    const PARAMS: &'static [Param] = &[
        // 设备侧行号(`[n_ids]`,u32;每 token × heads 一条)
        Param::t_in("ids", Dtype::U32, 1),
        // FP8 E4M3FN 大表(`[rows, dim]`;物理住 pinned host-mapped 段,
        // 发射时由服务端解析成设备别名指针 —— 客户端只看到普通块句柄)
        Param::t_in("table", Dtype::F8E4M3, 2),
        Param::sz("n_ids"),
        Param::sz("dim"),
        Param::f32("scale"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_ple_gate_f16` —— 逐 branch 门控 + 双 RMSNorm(输出 `[T, 2C]`:
/// 前半 `gated`、后半 `conv_input`)。
///
/// 融合理由:`g = sigmoid(sign(d)·sqrt(max(|d|,1e-6)))` 需要 `sign/sqrt/max`
/// 三个本仓没有的逐元素算子;拆开既多三次全量读写,也会把"归约顺序"分散到
/// 多个核里(难以与 host 参考对拍)。一个核 = 一份固定归约序。
pub struct PleGateF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for PleGateF16 {
    const ENTRY: &'static str = "owl_ple_gate_f16";
    const SRC: &'static str = "cu/ple/gate_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("key", Dtype::F16, 2),
        Param::t_in("value", Dtype::F16, 2),
        Param::t_in("hidden", Dtype::F16, 2),
        Param::t_in("nk", Dtype::F16, 1),
        Param::t_in("nq", Dtype::F16, 1),
        Param::t_in("ncw", Dtype::F16, 1),
        Param::sz("T"),
        Param::sz("H"),
        Param::sz("hc"),
        Param::f32("eps"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_ple_conv_prefill_f16` —— 单序列 chunk 的 dilated depthwise conv + SiLU,
/// 跨步状态 `[slots, C, (K-1)·D]` 原地推进(f32 状态,与 GDN 同律)。
pub struct PleConvPrefillF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for PleConvPrefillF16 {
    const ENTRY: &'static str = "owl_ple_conv_prefill_f16";
    const SRC: &'static str = "cu/ple/conv_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_inout("state", Dtype::F32, 3),
        Param::t_in("slots", Dtype::F32, 1),
        Param::sz("T"),
        Param::sz("C"),
        Param::sz("K"),
        Param::sz("D"),
        Param::sz("state_len"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_ple_conv_step_f16` —— decode 单步(B 条序列 × 1 token,`slots[b]` 槽号)。
/// `owl_ple_conv_prefill_spec_f16` —— 投机 verify：写 conv 输出 + 全前缀状态候选，
/// 主 state 只读（不原地推进）。
pub struct PleConvPrefillSpecF16;

#[kernel_tags("dom.elem", "role.elem")]
impl KernelSpec for PleConvPrefillSpecF16 {
    const ENTRY: &'static str = "owl_ple_conv_prefill_spec_f16";
    const SRC: &'static str = "cu/ple/conv_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_in("state", Dtype::F32, 3),
        Param::t_in("slots", Dtype::F32, 1),
        Param::sz("T"),
        Param::sz("C"),
        Param::sz("K"),
        Param::sz("D"),
        Param::sz("state_len"),
        Param::t_inout("state_cand", Dtype::F32, 3),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub struct PleConvStepF16;

#[kernel_tags("dom.elem", "role.elem", "phase.decode")]
impl KernelSpec for PleConvStepF16 {
    const ENTRY: &'static str = "owl_ple_conv_step_f16";
    const SRC: &'static str = "cu/ple/conv_f16.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 2),
        Param::t_inout("state", Dtype::F32, 3),
        Param::t_in("slots", Dtype::F32, 1),
        Param::sz("B"),
        Param::sz("C"),
        Param::sz("K"),
        Param::sz("D"),
        Param::sz("state_len"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 本模块全部算子声明(新增算子必须进这张表 —— 门覆盖不到 = 没锁)
    const DECLARED: [&KernelMeta; 4] = [
        &PLE_LOOKUP_FP8,
        &PLE_GATE_F16,
        &PLE_CONV_PREFILL_F16,
        &PLE_CONV_STEP_F16,
    ];

    /// **声明表 ⇔ `.cu` 签名逐参互证**(单算子版)。
    ///
    /// 全量门在 `tests/op_tables.rs`(当前被一条存量 `owl_v_pack_int8_prefill`
    /// 的旧账卡红);本模块的互证不依赖那条存量,放在这里单独锁住。
    #[test]
    fn declarations_match_cu_signatures() {
        for meta in DECLARED {
            let text = crate::cu_sig::cu_text(meta.src);
            let actual = crate::cu_sig::parse_cu_sig(&text, meta.entry)
                .unwrap_or_else(|| panic!("{}: 源码里找不到同名入口", meta.entry));
            assert_eq!(
                meta.args_str().replace('O', "T"),
                actual,
                "{}: 参数表派生的槽序与 .cu 实签名不符",
                meta.entry
            );
        }
    }

    /// 输出槽必须落在 `.cu` 的指针位且是末位(裸指针尾参约定)
    #[test]
    fn out_slot_is_last_pointer() {
        for meta in DECLARED {
            let pos = meta
                .out_pos()
                .unwrap_or_else(|| panic!("{}: 无 O 槽", meta.entry));
            let text = crate::cu_sig::cu_text(meta.src);
            let actual = crate::cu_sig::parse_cu_sig(&text, meta.entry).expect("签名");
            let toks: Vec<&str> = actual.split(',').collect();
            assert_eq!(toks[pos], "T", "{}: O 槽必须是 .cu 指针位", meta.entry);
            assert_eq!(pos, toks.len() - 1, "{}: O 槽必须在末位", meta.entry);
        }
    }

    /// **状态块 dtype/law 的显式面**:conv 的 state 是 f32 原地块
    /// (与 GDN 同律;写成 f16 会静默丢精度,这里锁成声明事实)。
    #[test]
    fn conv_state_is_f32_inout() {
        use crate::spec::{ParamRole, ParamType};
        for meta in [&PLE_CONV_PREFILL_F16, &PLE_CONV_STEP_F16] {
            let state = meta
                .params
                .iter()
                .find(|p| p.name == "state")
                .unwrap_or_else(|| panic!("{}: 缺 state 槽", meta.entry));
            assert_eq!(
                state.role,
                ParamRole::InOut,
                "{}: state 必须 inout",
                meta.entry
            );
            assert_eq!(
                state.ty,
                ParamType::Tensor {
                    dtype: Dtype::F32,
                    rank: 3
                },
                "{}: state = f32 [slots, C, state_len]",
                meta.entry
            );
        }
    }
}
