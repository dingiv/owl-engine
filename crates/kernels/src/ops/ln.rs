//! Norm / MLP 门控 生产算子元数据。

use crate::contract::{Dtype, Law};
use crate::spec::{meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param};
use owl_macros::kernel_tags;

/// `owl_rmsnorm_f16` —— RMSNorm(宏实例化;alpha 权重 + `w_off` 半段偏移)
pub struct RmsnormF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for RmsnormF16 {
    const ENTRY: &'static str = "owl_rmsnorm_f16";
    const SRC: &'static str = "cu/ln/rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("n"),
        Param::f32("eps"),
        Param::i32("w_off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// **`owl_rmsnorm_concat4_f16`** —— 4 条流各做 rmsnorm，**直写拼接缓冲**
/// `[T, 4n]`（Qwen4 hyper-connection；刀 A 附刀）。
///
/// 与 `owl_rmsnorm_f16` **逐位一致**（同归约、同 VEC 路、同 blockDim），
/// 只是把 5 发（4 norm + 1 concat）并成 1 发、省掉 15 MB 级的拼接往返。
pub struct RmsnormConcat4F16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for RmsnormConcat4F16 {
    const ENTRY: &'static str = "owl_rmsnorm_concat4_f16";
    const SRC: &'static str = "cu/ln/rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x0", Dtype::F16, 2),
        Param::t_in("x1", Dtype::F16, 2),
        Param::t_in("x2", Dtype::F16, 2),
        Param::t_in("x3", Dtype::F16, 2),
        Param::t_in("a0", Dtype::F16, 1),
        Param::t_in("a1", Dtype::F16, 1),
        Param::t_in("a2", Dtype::F16, 1),
        Param::t_in("a3", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("n"),
        Param::f32("eps"),
        Param::i32("w_off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static RMSNORM_CONCAT4_F16: KernelMeta = meta_of::<RmsnormConcat4F16>();

/// `owl_rmsnorm_bf16` —— 同上(BF16 域)
pub struct RmsnormBf16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for RmsnormBf16 {
    const ENTRY: &'static str = "owl_rmsnorm_bf16";
    const SRC: &'static str = "cu/ln/rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::t_in("alpha", Dtype::BF16, 1),
        Param::t_out("out", Dtype::BF16, 2),
        Param::i32("n"),
        Param::f32("eps"),
        Param::i32("w_off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_fused_add_rmsnorm_f16` —— residual 原地 += mixed(副作用律)+ rmsnorm·w
pub struct FusedAddRmsnormF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for FusedAddRmsnormF16 {
    const ENTRY: &'static str = "owl_fused_add_rmsnorm_f16";
    const SRC: &'static str = "cu/ln/fused_add_rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("mixed", Dtype::F16, 2),
        Param::t_inout("residual", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 1),
        Param::f32("eps"),
        Param::sz("n"),
        Param::i32("w_off"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_fused_add_rmsnorm_bf16` —— 同上(BF16 域)
pub struct FusedAddRmsnormBf16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for FusedAddRmsnormBf16 {
    const ENTRY: &'static str = "owl_fused_add_rmsnorm_bf16";
    const SRC: &'static str = "cu/ln/fused_add_rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("mixed", Dtype::BF16, 2),
        Param::t_inout("residual", Dtype::BF16, 2),
        Param::t_in("w", Dtype::BF16, 1),
        Param::f32("eps"),
        Param::sz("n"),
        Param::i32("w_off"),
        Param::t_out("out", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_silu_and_mul_f16` —— SwiGLU 门控 silu(g)⊙u(双输入单输出)
pub struct SiluAndMulF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for SiluAndMulF16 {
    const ENTRY: &'static str = "owl_silu_and_mul_f16";
    const SRC: &'static str = "cu/ln/silu_and_mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("g", Dtype::F16, 2),
        Param::t_in("u", Dtype::F16, 2),
        Param::sz("n"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_silu_and_mul_bf16` —— 同上(BF16 域)
pub struct SiluAndMulBf16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for SiluAndMulBf16 {
    const ENTRY: &'static str = "owl_silu_and_mul_bf16";
    const SRC: &'static str = "cu/ln/silu_and_mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("g", Dtype::BF16, 2),
        Param::t_in("u", Dtype::BF16, 2),
        Param::sz("n"),
        Param::t_out("out", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static RMSNORM_F16: KernelMeta = meta_of::<RmsnormF16>();
pub static RMSNORM_BF16: KernelMeta = meta_of::<RmsnormBf16>();

/// **`owl_rmsnorm_strided_f16`** —— 源行跨距 + 列偏移的 rmsnorm（2026-12-14）。
///
/// 与 [`RmsnormF16`] **逐位一致**（同行内累加序、同 block 归约、同 blockDim），
/// 唯一差别是行基址的**两级**寻址：`t·tok_stride + h·head_stride + src_off`
/// （`t = row/grp`、`h = row%grp`；旧核 = `row·n`）。`grp == 1` 退化成单级。
/// 调用点：QSA 的 q / k / indexer-q 直读**打包**的投影输出，
/// 省掉每层 `owl_narrow_strided_f16` 物化拷贝。
///
/// **不改现役 `RmsnormF16` 的 ABI**（那是热核，全模型都在用）；
/// 契约：`rows` 由 aux[0] 传入（不进签名）；`grp·head_stride` 与 `tok_stride`
/// 各自覆盖源的一块，越界由调用侧（`TensorOps::rmsnorm_tiled`）响亮拒。
pub struct RmsnormStridedF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for RmsnormStridedF16 {
    const ENTRY: &'static str = "owl_rmsnorm_strided_f16";
    const SRC: &'static str = "cu/ln/rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("alpha", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::i32("n"),
        Param::i32("tok_stride"),
        Param::i32("head_stride"),
        Param::i32("src_off"),
        Param::i32("grp"),
        Param::f32("eps"),
        Param::i32("w_off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static RMSNORM_STRIDED_F16: KernelMeta = meta_of::<RmsnormStridedF16>();
pub static FUSED_ADD_RMSNORM_F16: KernelMeta = meta_of::<FusedAddRmsnormF16>();
pub static FUSED_ADD_RMSNORM_BF16: KernelMeta = meta_of::<FusedAddRmsnormBf16>();
/// `owl_silu_and_mul_merged_f16` —— gate/up 合并块 `[rows,2*inter]` 单输入版
pub struct SiluAndMulMergedF16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for SiluAndMulMergedF16 {
    const ENTRY: &'static str = "owl_silu_and_mul_merged_f16";
    const SRC: &'static str = "cu/ln/silu_and_mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::sz("rows"),
        Param::sz("inter"),
        Param::t_out("out", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub struct SiluAndMulMergedBf16;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for SiluAndMulMergedBf16 {
    const ENTRY: &'static str = "owl_silu_and_mul_merged_bf16";
    const SRC: &'static str = "cu/ln/silu_and_mul.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::sz("rows"),
        Param::sz("inter"),
        Param::t_out("out", Dtype::BF16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static SILU_AND_MUL_F16: KernelMeta = meta_of::<SiluAndMulF16>();
pub static SILU_AND_MUL_BF16: KernelMeta = meta_of::<SiluAndMulBf16>();
pub static SILU_AND_MUL_MERGED_F16: KernelMeta = meta_of::<SiluAndMulMergedF16>();
pub static SILU_AND_MUL_MERGED_BF16: KernelMeta = meta_of::<SiluAndMulMergedBf16>();

// ============================================================================
// `ln.rs` 域 R1 补表
// (R1 补表 2026-10-13:声明从登记表派生,签名由 `op_tables` 门逐参互证)
// ============================================================================

/// `owl_rmsnorm_f32` —— rmsnorm.cu(R1 补表)
pub struct RmsnormF32;

#[kernel_tags("dom.norm", "role.norm")]
impl KernelSpec for RmsnormF32 {
    const ENTRY: &'static str = "owl_rmsnorm_f32";
    const SRC: &'static str = "cu/ln/rmsnorm.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F32, 2),
        Param::t_in("alpha", Dtype::F32, 1),
        Param::t_out("out", Dtype::F32, 2),
        Param::i32("n"),
        Param::f32("eps"),
        Param::i32("w_off"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static OWL_RMSNORM_F32: KernelMeta = meta_of::<RmsnormF32>();
