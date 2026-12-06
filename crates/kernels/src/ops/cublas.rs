//! cuBLAS GEMM 元数据(foreign:FFI 直调;无 `.cu` 源)。
//!
//! 槽序此前只住两处:models 的 `lower_gemm` 手摆 `Vec<Arg>` 与
//! `client::cublas::parse_gemm` 的解析断言。现在**唯一真源 = 本表**
//! (槽序由 `PARAMS` 派生),server 侧 `check` 同时校验发射端。

use crate::contract::{Dtype, Law};
use crate::spec::{meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param};
use owl_macros::kernel_tags;

/// `cublas_gemm_f16` —— f16 GEMM(lm_head / 非量化线性层)
pub struct CublasGemmF16;

#[kernel_tags("dom.cublas", "role.gemm")]
impl KernelSpec for CublasGemmF16 {
    /// 执行家族(声明驱动路由;见 `KernelSpec::FAMILY`)
    const FAMILY: crate::contract::OpId = crate::contract::OpId(crate::family::cublas::GEMM_F16);
    const ENTRY: &'static str = crate::family::cublas::GEMM_F16;
    /// foreign(FFI):无 `.cu` 源
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 2),
        Param::t_in("b", Dtype::F16, 2),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("m"),
        Param::sz("k"),
        Param::sz("n"),
        // 转置标志(**不是变体选择**;cublas nt 形参)
        Param::sz("nt"),
    ];
    const SELFCHECK: Option<&'static dyn crate::bootcheck::BootCheck> =
        Some(&crate::ops::oracles::cublas_gemm::CublasGemmOracle);
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::NonDeterministic;
}

/// `cublas_gemm_bf16` —— BF16 GEMM(DFlash2 草稿投影)
pub struct CublasGemmBf16;

#[kernel_tags("dom.cublas", "role.gemm")]
impl KernelSpec for CublasGemmBf16 {
    /// 执行家族(声明驱动路由;见 `KernelSpec::FAMILY`)
    const FAMILY: crate::contract::OpId = crate::contract::OpId(crate::family::cublas::GEMM_F16);
    const ENTRY: &'static str = crate::family::cublas::GEMM_BF16;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::BF16, 2),
        Param::t_in("b", Dtype::BF16, 2),
        Param::t_out("out", Dtype::BF16, 2),
        Param::sz("m"),
        Param::sz("k"),
        Param::sz("n"),
        Param::sz("nt"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::NonDeterministic;
}

/// `cublas_gemm_f16_dst` —— **写列窗** f16 GEMM(W-2d;GGUF dequant+cuBLAS 臂)
pub struct CublasGemmF16Dst;

#[kernel_tags("dom.cublas", "role.gemm")]
impl KernelSpec for CublasGemmF16Dst {
    const FAMILY: crate::contract::OpId = crate::contract::OpId(crate::family::cublas::GEMM_F16);
    const ENTRY: &'static str = crate::family::cublas::GEMM_F16_DST;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 2),
        Param::t_in("b", Dtype::F16, 2),
        // out = **既有块**(`Op::CallDst` 的 dest);本核只写它的 `[off, off+n)` 列窗
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("m"),
        Param::sz("k"),
        Param::sz("n"),
        Param::sz("nt"),
        Param::sz("ldc"),
        Param::sz("off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::NonDeterministic;
}

/// `cublas_gemm_f16_bias` —— **bias 进 epilogue** 的 f16 GEMM（2026-12-07）。
///
/// `out[m,n] = a·b + bias[m]`（bias 沿 n 广播 = row-major 视图的每列偏置）。
/// 视觉塔的 111 发 `bias_add` 收进 GEMM 的 cuBLASLt epilogue（省一把发射 +
/// 一波带宽：bias_add 在 3520 patch 上是纯带宽核 ~7 ms）。
pub struct CublasGemmF16Bias;

#[kernel_tags("dom.cublas", "role.gemm")]
impl KernelSpec for CublasGemmF16Bias {
    const FAMILY: crate::contract::OpId = crate::contract::OpId(crate::family::cublas::GEMM_F16);
    const ENTRY: &'static str = crate::family::cublas::GEMM_F16_BIAS;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 2),
        Param::t_in("b", Dtype::F16, 2),
        // per-output-column 偏置（row-major 视图下的 [n_out]）
        Param::t_in("bias", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("m"),
        Param::sz("k"),
        Param::sz("n"),
        Param::sz("nt"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::NonDeterministic;
}

pub static GEMM_F16: KernelMeta = meta_of::<CublasGemmF16>();
pub static GEMM_F16_DST: KernelMeta = meta_of::<CublasGemmF16Dst>();
pub static GEMM_BF16: KernelMeta = meta_of::<CublasGemmBf16>();
pub static GEMM_F16_BIAS: KernelMeta = meta_of::<CublasGemmF16Bias>();

/// `cublas_gemm_f16_gelu_bias` —— bias + **GELU(erf)** epilogue（槽序同 bias 臂）。
pub struct CublasGemmF16GeluBias;

#[kernel_tags("dom.cublas", "role.gemm")]
impl KernelSpec for CublasGemmF16GeluBias {
    const FAMILY: crate::contract::OpId = crate::contract::OpId(crate::family::cublas::GEMM_F16);
    const ENTRY: &'static str = crate::family::cublas::GEMM_F16_GELU_BIAS;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("a", Dtype::F16, 2),
        Param::t_in("b", Dtype::F16, 2),
        Param::t_in("bias", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("m"),
        Param::sz("k"),
        Param::sz("n"),
        Param::sz("nt"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::NonDeterministic;
}

pub static GEMM_F16_GELU_BIAS: KernelMeta = meta_of::<CublasGemmF16GeluBias>();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::meta_of;

    /// 槽序与 models `lower_gemm` 的手摆序(逐字抄录为锚)一致
    #[test]
    fn gemm_slot_order_matches_handwritten_lower() {
        assert_eq!(meta_of::<CublasGemmF16>().args_str(), "T,T,O,sz,sz,sz,sz");
        assert_eq!(meta_of::<CublasGemmBf16>().args_str(), "T,T,O,sz,sz,sz,sz");
    }
}
