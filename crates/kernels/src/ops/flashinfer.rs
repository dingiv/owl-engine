//! FlashInfer prefill 元数据(foreign:预编 `.a` + adapter;无 `.cu` 源)。
//!
//! 生产档 **FI 恒启用**(tokens ≥ 128 接管 prefill),是主池的**主读者**
//! 之一 —— 池访问/布局声明必须与 K0 写者、chunked 读者对齐(同一份
//! `ShapeFamily`),否则"写者/读者布局不一致"这类案(E14)没有机器面。
//!
//! 槽序权威历史 = `client::fi_sig::SIG`;现在唯一真源 = 本表。

use crate::contract::{Dtype, Law};
use crate::spec::{
    meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param, ShapeFamily,
};
use owl_macros::kernel_tags;

/// `flashinfer_prefill_paged_fp8kv` —— paged prefill(fp8 e4m3 影子池)。
pub struct FiPrefillFp8kv;

#[kernel_tags("dom.flashinfer", "role.attn", "phase.prefill", "kv.main.fp8")]
impl KernelSpec for FiPrefillFp8kv {
    /// 执行家族(声明驱动路由;见 `KernelSpec::FAMILY`)
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::PREFILL_FI_FP8KV;
    /// foreign(预编 `.a`):无 `.cu` 源
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 2),
        // fp8 主池句柄:引擎叶子口径 = U32 扁平字节账(与 XQA 同律;
        // 池的 e4m3 字节语义由 `POOL` 的 `Dtype::F8E4M3` 承担)
        Param::t_in("k_cache", Dtype::U32, 1),
        Param::t_in("v_cache", Dtype::U32, 1),
        // FI plan 的 host 侧索引表(设备块承载;dtype 由 adapter 定义)
        Param::t_in("q_cu", Dtype::U32, 1),
        Param::t_in("indices", Dtype::U32, 1),
        Param::t_in("indptr", Dtype::U32, 1),
        Param::t_in("last_len", Dtype::U32, 1),
        // 依赖边(K0 写池先于 FI 读池;FI 不解引用,仅保序;假输出块 F16 [1])
        Param::t_in("wr", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("total_rows"),
        Param::sz("ctx_total"),
        Param::sz("t"),
        Param::sz("hq"),
        Param::sz("hkv"),
        Param::sz("hd"),
        Param::sz("page"),
        // f32 位型走私(显式 token):sm_scale
        Param::s("sm_scale_bits", crate::spec::ScalarTy::F32Bits),
        // 滑窗(−1 = 关;>= 0 = 可见 token 数 − 1);plan 与 run 必须同源。
        // 用 i32 槽(不是 sz):C ABI 是 int32;sz 槽会把 −1 变成 u64 宽位型,
        // 解析侧还得回绕 —— 直接 i32 免两套编码。
        Param::i32("window_left"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const POOL: &'static [crate::spec::PoolAccess] = &[crate::spec::PoolAccess::read(
        crate::spec::pools::KV_MAIN,
        crate::spec::LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[256],
        page: &[16, 32, 64, 128],
        grp: None,
        tile: None,
    };
}

/// `flashinfer_prefill_paged_fp8mma` —— **40 系原生 FP8 MMA** paged prefill。
///
/// 与 `FiPrefillFp8kv` 参数表/池声明/形状族逐字相同；区别只在入口：
/// driver 在 `Arch::Sm89` 上选本臂（Q/KV 均 e4m3，走 m16n8k32 MMA），
/// 其他代际仍选旧 `PREFILL_FI_FP8KV`。
pub struct FiPrefillFp8mma;

#[kernel_tags("dom.flashinfer", "role.attn", "phase.prefill", "kv.main.fp8")]
impl KernelSpec for FiPrefillFp8mma {
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::PREFILL_FI_FP8MMA;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 2),
        Param::t_in("k_cache", Dtype::U32, 1),
        Param::t_in("v_cache", Dtype::U32, 1),
        Param::t_in("q_cu", Dtype::U32, 1),
        Param::t_in("indices", Dtype::U32, 1),
        Param::t_in("indptr", Dtype::U32, 1),
        Param::t_in("last_len", Dtype::U32, 1),
        Param::t_in("wr", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("total_rows"),
        Param::sz("ctx_total"),
        Param::sz("t"),
        Param::sz("hq"),
        Param::sz("hkv"),
        Param::sz("hd"),
        Param::sz("page"),
        Param::s("sm_scale_bits", crate::spec::ScalarTy::F32Bits),
        // 滑窗(−1 = 关;>= 0 = 可见 token 数 − 1);plan 与 run 必须同源。
        // 用 i32 槽(不是 sz):C ABI 是 int32;sz 槽会把 −1 变成 u64 宽位型,
        // 解析侧还得回绕 —— 直接 i32 免两套编码。
        Param::i32("window_left"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const POOL: &'static [crate::spec::PoolAccess] = &[crate::spec::PoolAccess::read(
        crate::spec::pools::KV_MAIN,
        crate::spec::LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[256],
        page: &[16, 32, 64, 128],
        grp: None,
        tile: None,
    };
}

pub static PREFILL_FI_FP8MMA: KernelMeta = meta_of::<FiPrefillFp8mma>();

/// `flashinfer_prefill_paged_f16` —— paged prefill(**f16 主池**;fp8kv 孪生)。
///
/// 槽序与 fp8kv 版逐位同形(适配器同一 plan;只有池元素宽不同)——
/// 两者共享 `client::fi_sig::SIG`,故本表 PARAMS 除池 dtype 外逐字一致。
pub struct FiPrefillF16;

#[kernel_tags("dom.flashinfer", "role.attn", "phase.prefill", "kv.main.f16")]
impl KernelSpec for FiPrefillF16 {
    /// 执行家族(声明驱动路由;见 `KernelSpec::FAMILY`)
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::PREFILL_FI;
    /// foreign(预编 `.a`):无 `.cu` 源
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 2),
        // f16 主池:kNHD 分页视图(引擎叶子 = [nb, hkv, hd/x, page, x] / v [nb,hkv,hd,page])
        Param::t_in("k_cache", Dtype::F16, 5),
        Param::t_in("v_cache", Dtype::F16, 4),
        Param::t_in("q_cu", Dtype::U32, 1),
        Param::t_in("indices", Dtype::U32, 1),
        Param::t_in("indptr", Dtype::U32, 1),
        Param::t_in("last_len", Dtype::U32, 1),
        Param::t_in("wr", Dtype::F16, 1),
        Param::t_out("out", Dtype::F16, 2),
        Param::sz("total_rows"),
        Param::sz("ctx_total"),
        Param::sz("t"),
        Param::sz("hq"),
        Param::sz("hkv"),
        Param::sz("hd"),
        Param::sz("page"),
        Param::s("sm_scale_bits", crate::spec::ScalarTy::F32Bits),
        // 滑窗(−1 = 关;>= 0 = 可见 token 数 − 1);plan 与 run 必须同源。
        // 用 i32 槽(不是 sz):C ABI 是 int32;sz 槽会把 −1 变成 u64 宽位型,
        // 解析侧还得回绕 —— 直接 i32 免两套编码。
        Param::i32("window_left"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const POOL: &'static [crate::spec::PoolAccess] = &[crate::spec::PoolAccess::read(
        crate::spec::pools::KV_MAIN,
        crate::spec::LayoutTag::Knhd,
        Dtype::F16,
    )];
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F16),
        head_dim: &[128, 256],
        page: &[16, 32, 64, 128],
        grp: None,
        tile: None,
    };
}

pub static PREFILL_FI_F16: KernelMeta = meta_of::<FiPrefillF16>();

pub static PREFILL_FI_FP8KV: KernelMeta = meta_of::<FiPrefillFp8kv>();

// ============================================================================
// 视觉塔注意力:ragged **非因果** prefill(2026-10-15)
//   —— 复用 vendored FlashInfer FA2 家族核(`MaskMode::kNone`);
//      槽位与 native `vis::AttnFullF16` **逐字同构**(driver 按 dtype/图数选臂)。
// ============================================================================

/// `flashinfer_attn_ragged_f16` —— legacy 非因果 varlen(单图/多图;dense K/V;hd=64)；
/// 现由 FA2 `FA2_VARLEN_F16` 取代，driver 不再选择本臂。
pub struct FiAttnRaggedF16;

#[kernel_tags("dom.flashinfer", "role.attn", "phase.decode")]
impl KernelSpec for FiAttnRaggedF16 {
    /// 家族 id = **FI 族**(= `FiRuntime::ID`,其值就是 paged f16 的入口名 ——
    /// 族 id 与"首个入口名"同源的既定语汇,勿把它当算子名读)
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::ATTN_RAGGED_F16;
    /// foreign(预编 `.a` + 适配器胶水):无 `.cu` 资产
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::F16, 3),
        Param::t_in("v", Dtype::F16, 3),
        Param::t_in("cu_seqlens", Dtype::F32, 1),
        Param::t_out("out", Dtype::F16, 3),
        Param::sz("rows"),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::i32("n_seq"),
        Param::f32("scale"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static FI_ATTN_RAGGED_F16: KernelMeta = meta_of::<FiAttnRaggedF16>();

/// **vLLM 原版 FA2 varlen forward**（2026-10-23；hd=72→kHeadDim 96）。
/// 与 `FiAttnRaggedF16` **同槽位**（q/k/v/cu/out/rows/heads/head_dim/n_seq/scale）；
/// server 按 kernel 名分流到 `owl_fa2_varlen_fwd_f16`。
pub struct Fa2VarlenF16;
#[kernel_tags("dom.flashinfer", "role.attn", "phase.prefill")]
impl KernelSpec for Fa2VarlenF16 {
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::FA2_VARLEN_F16;
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::F16, 3),
        Param::t_in("v", Dtype::F16, 3),
        Param::t_in("cu_seqlens", Dtype::F32, 1),
        Param::t_out("out", Dtype::F16, 3),
        Param::sz("rows"),
        Param::sz("heads"),
        Param::sz("head_dim"),
        Param::i32("n_seq"),
        Param::f32("scale"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
pub static FA2_VARLEN_F16: KernelMeta = meta_of::<Fa2VarlenF16>();

/// **`flashinfer_fi_plan_sync`** —— FI plan 表同步(虚拟算子;2026-11-01)。
///
/// 语义:算 `(t, ctx_total, …)` 对应的调度表并刷进族内 `int_ws`。**不发射核**
/// (纯 host planner + 本族 workspace 的 H2D),与 `dom.cublas` 封装同形 ⇒
/// 走转发面(声明 → 准入 → 路由 → 族 `run`),而不是设备契约上的一条专属命令。
///
/// 为什么必须当算子看(用户裁决):它是**族内部的一次函数调用**,
/// 与 `PREFILL_FI` 同一份族状态;给它一条独立命令 = 设备层要为某个族背
/// 一张专表(capture_gate / trace_map / command.rs 各一处),而转发面本来
/// 就有这些表(而且按 `CAPTURE = NeedsHostPrep` **声明式**拒进图)。
///
/// 哑输出(`out`,1 元素 F16):转发面要求发射有块参与且 `out_elems ≥ 1`
/// (契约 4 + 几何通用律)。调用方备一次、**跨调用复用**(不逐次分配);
/// 本算子不写它。
pub struct FiPlanSync;

#[kernel_tags("dom.flashinfer", "role.attn", "phase.decode", "phase.verify")]
impl KernelSpec for FiPlanSync {
    const FAMILY: crate::contract::OpId =
        crate::contract::OpId(crate::family::flashinfer::PREFILL_FI);
    const ENTRY: &'static str = crate::family::flashinfer::PLAN_SYNC_FI;
    /// foreign:无 `.cu` 源(host 调用 + 族 workspace 搬运)
    const SRC: &'static str = "";
    const PARAMS: &'static [Param] = &[
        // O 槽(1 元素哑输出;契约 4:发射必产出块)
        Param::t_out("out", Dtype::F16, 1),
        Param::sz("t"),
        Param::sz("ctx_total"),
        Param::sz("hq"),
        Param::sz("hkv"),
        Param::sz("hd"),
        Param::sz("page"),
        // 滑窗槽(与 prefill 同名同编码:i32;plan 侧用它算 effective_kv_len)
        Param::i32("window_left"),
        // ── **批化**(2026-11-27 M2b)──
        // `b` = 序列数;`seq<i>` = `(页数 << 32) | 行数`(逐序列 q 行数 / KV 页数)。
        // 定长 8 槽而不是变长:槽数恒定 ⇒ 拓扑恒常、两档(单/批)同一张声明表;
        // 尾部未用项必须为 0(`run_plan_sync` 响亮拒脏尾)。
        Param::sz("b"),
        Param::sz("seq0"),
        Param::sz("seq1"),
        Param::sz("seq2"),
        Param::sz("seq3"),
        Param::sz("seq4"),
        Param::sz("seq5"),
        Param::sz("seq6"),
        Param::sz("seq7"),
    ];
    // 无核、无论值产物 ⇒ 有限性律不适用(输出块不写)
    const LAWS: &'static [Law] = &[];
    /// **需 host 侧算 plan ⇒ 不可进图**(准入面据此在捕获窗内响亮拒;
    /// 原来这条约束是 `Command::FiPlanSync` 的捕获负门硬编码)
    const CAPTURE: CaptureEvidence = CaptureEvidence::NeedsHostPrep;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static FI_PLAN_SYNC: KernelMeta = meta_of::<FiPlanSync>();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::meta_of;

    /// f16 孪生与 fp8kv 版**逐位同形**(同一 plan,只差池元素宽)
    #[test]
    fn fi_f16_mirrors_fp8kv_slots() {
        let a = meta_of::<FiPrefillFp8kv>();
        let b = meta_of::<FiPrefillF16>();
        assert_eq!(a.args_str(), b.args_str(), "FI f16 与 fp8kv 槽序必须同形");
    }

    /// 与旧权威串(`client::fi_sig::SIG`)逐字一致
    #[test]
    fn fi_slot_order_matches_legacy_sig() {
        assert_eq!(
            meta_of::<FiPrefillFp8kv>().args_str(),
            "T,T,T,T,T,T,T,T,O,sz,sz,sz,sz,sz,sz,sz,sz,i32"
        );
    }
}
