//! Qwen4 QSA 算子声明（2026-12-04）。
//!
//! 首个算子 = sparse GQA attention（indexer 选择由调用方预计算并预校验）。
//! 语义真值 = `owl-models/src/layers/qwen4/qsa/reference.rs::sparse_attention`。

use crate::contract::{Dtype, Law};
use crate::spec::{
    meta_of, pools, CaptureEvidence, Determinism, KernelMeta, KernelSpec, LayoutTag, Param,
    PoolAccess, ShapeFamily,
};
use owl_macros::kernel_tags;

/// `owl_qsa_sparse_attention_f16` —— 选中的 token 上做 causal GQA +
/// per-(head,dim) sigmoid gate。
///
/// 槽序 = `.cu` 签名：q/k/v/gate/selection/valid + (T,Hq,Hkv,D,W) + out。
/// selection/valid 用 U32 承载（内核按 `int` 读；非负索引契约）。
pub struct QsaSparseAttentionF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill", "phase.decode")]
impl KernelSpec for QsaSparseAttentionF16 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_f16";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::F16, 3),
        Param::t_in("v", Dtype::F16, 3),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_SPARSE_ATTENTION_F16: KernelMeta = meta_of::<QsaSparseAttentionF16>();

/// `owl_qsa_compress_groups_f16` —— 4-token group mean → zero-centered
/// RMSNorm(1+w) → group 首 token partial RoPE；输出 group_keys [G,D] f32。
pub struct QsaCompressGroupsF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaCompressGroupsF16 {
    const ENTRY: &'static str = "owl_qsa_compress_groups_f16";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("w", Dtype::F16, 1),
        Param::t_in("cos", Dtype::F16, 2),
        Param::t_in("sin", Dtype::F16, 2),
        Param::i32("T"),
        Param::i32("D"),
        Param::i32("R"),
        Param::i32("cos_stride"),
        Param::i32("G"),
        Param::f32("eps"),
        Param::t_out("group_keys", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_indexer_select_f16` —— q/group_keys → 稳定 top-k group → 展开
/// selection [T,W] + valid [T]。
///
/// 槽序：q/group_keys + (T,G,Hq,D,budget,compress,W,eps_unused) +
/// selection/valid。`selection` 是 scratch 输入，`valid` 是 CallDst 输出
/// （见 `qwen4::qsa_gpu::indexer_select`）——两输出同核写入。
pub struct QsaIndexerSelectF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectF16 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_f16";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("group_keys", Dtype::F32, 2),
        Param::i32("T"),
        Param::i32("G"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("eps_unused"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_COMPRESS_GROUPS_F16: KernelMeta = meta_of::<QsaCompressGroupsF16>();
pub static QSA_INDEXER_SELECT_F16: KernelMeta = meta_of::<QsaIndexerSelectF16>();

/// `owl_qsa_compress_groups_f32` —— 同上的 **f32 入口**（HF 参考链路 / 探针用：
/// HF 的 linear/norm 输出是 f32，不经 f16 往返才能与 oracle 对拍）。
/// 输出仍是 f32 group_keys，但入口 dtype 不同 ⇒ **独立 op_id**（driver 按
/// op 名拾取，dtype 只是槽声明）。
pub struct QsaCompressGroupsF32;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaCompressGroupsF32 {
    const ENTRY: &'static str = "owl_qsa_compress_groups_f32";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F32, 2),
        Param::t_in("w", Dtype::F32, 1),
        Param::t_in("cos", Dtype::F32, 2),
        Param::t_in("sin", Dtype::F32, 2),
        Param::i32("T"),
        Param::i32("D"),
        Param::i32("R"),
        Param::i32("cos_stride"),
        Param::i32("G"),
        Param::f32("eps"),
        Param::t_out("group_keys", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_indexer_select_f32` —— 同上的 f32 入口（q 为 f32）。
pub struct QsaIndexerSelectF32;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectF32 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_f32";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F32, 3),
        Param::t_in("group_keys", Dtype::F32, 2),
        Param::i32("T"),
        Param::i32("G"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("eps_unused"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_COMPRESS_GROUPS_F32: KernelMeta = meta_of::<QsaCompressGroupsF32>();
pub static QSA_INDEXER_SELECT_F32: KernelMeta = meta_of::<QsaIndexerSelectF32>();

/// `owl_qsa_rope_expand_f16` —— Rope 半表 [P,R/2] + pos [T] →
/// duplicated cos/sin [2,T,R]（QSA indexer 的 group RoPE 输入）。
pub struct QsaRopeExpandF16;

#[kernel_tags("dom.attn", "role.rope", "phase.prefill")]
impl KernelSpec for QsaRopeExpandF16 {
    const ENTRY: &'static str = "owl_qsa_rope_expand_f16";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("cos_half", Dtype::F16, 2),
        Param::t_in("sin_half", Dtype::F16, 2),
        Param::t_in("pos", Dtype::F32, 1),
        Param::i32("T"),
        Param::i32("half"),
        Param::i32("R"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_ROPE_EXPAND_F16: KernelMeta = meta_of::<QsaRopeExpandF16>();

/// `owl_qsa_prepare_raw_f16` —— 当前 chunk raw K → ring[slot]。
pub struct QsaPrepareRawF16;

#[kernel_tags("dom.attn", "role.kv_write", "phase.prefill")]
impl KernelSpec for QsaPrepareRawF16 {
    const ENTRY: &'static str = "owl_qsa_prepare_raw_f16";
    const SRC: &'static str = "cu/attn/qsa_prepare.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("ring_slots", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("D"),
        Param::t_out("ring", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_prepare_compress_f16` —— 跨 chunk group compress → compressed[slot]。
///
/// 输出 **f32**（对拍/探针档）；生产压缩 cache 是 f16（`QsaBank` 与主 KV 同
/// dtype），用 [`QsaPrepareCompressF16Out`]。
pub struct QsaPrepareCompressF16;

#[kernel_tags("dom.attn", "role.kv_write", "phase.prefill")]
impl KernelSpec for QsaPrepareCompressF16 {
    const ENTRY: &'static str = "owl_qsa_prepare_compress_f16";
    const SRC: &'static str = "cu/attn/qsa_prepare.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("carry", Dtype::F16, 3),
        Param::t_in("carry_len", Dtype::U32, 1),
        Param::t_in("k_norm", Dtype::F16, 1),
        Param::t_in("group_cos", Dtype::F16, 2),
        Param::t_in("group_sin", Dtype::F16, 2),
        Param::t_in("work_seq", Dtype::U32, 1),
        Param::t_in("work_group", Dtype::U32, 1),
        Param::t_in("work_slot", Dtype::U32, 1),
        Param::t_in("seq_base", Dtype::U32, 1),
        Param::t_in("query_start", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 0),
        Param::i32("T"),
        Param::i32("D"),
        Param::i32("R"),
        Param::i32("W"),
        Param::f32("eps"),
        Param::t_out("compressed", Dtype::F32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_prepare_compress_f16out` —— 同核的 **f16 输出**变体：
/// compressed cache 与主 KV 同 dtype（块账/prefix 快照按 f16 计）。
///
/// 语义/槽序与 f32 版逐字一致，只有末位输出块类型不同 ⇒ 独立 op id
/// （driver 按 op 名拾取，dtype 只是槽声明）。
pub struct QsaPrepareCompressF16Out;

#[kernel_tags("dom.attn", "role.kv_write", "phase.prefill", "phase.decode")]
impl KernelSpec for QsaPrepareCompressF16Out {
    const ENTRY: &'static str = "owl_qsa_prepare_compress_f16out";
    const SRC: &'static str = "cu/attn/qsa_prepare.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("carry", Dtype::F16, 3),
        Param::t_in("carry_len", Dtype::U32, 1),
        Param::t_in("k_norm", Dtype::F16, 1),
        Param::t_in("group_cos", Dtype::F16, 2),
        Param::t_in("group_sin", Dtype::F16, 2),
        Param::t_in("work_seq", Dtype::U32, 1),
        Param::t_in("work_group", Dtype::U32, 1),
        Param::t_in("work_slot", Dtype::U32, 1),
        Param::t_in("seq_base", Dtype::U32, 1),
        Param::t_in("query_start", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 0),
        Param::i32("T"),
        Param::i32("D"),
        Param::i32("R"),
        Param::i32("W"),
        Param::f32("eps"),
        Param::t_out("compressed", Dtype::F16, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
///
/// 两输出：`carry_out` 是 scratch 输入（核写），`carry_len_out` 是 CallDst
/// 输出（同一次发射）。
pub struct QsaCarryUpdateF16;

#[kernel_tags("dom.attn", "role.kv_write", "phase.prefill")]
impl KernelSpec for QsaCarryUpdateF16 {
    const ENTRY: &'static str = "owl_qsa_carry_update_f16";
    const SRC: &'static str = "cu/attn/qsa_prepare.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("query_start", Dtype::U32, 1),
        Param::t_in("seq_base", Dtype::U32, 1),
        Param::t_in("carry_in", Dtype::F16, 3),
        Param::t_in("carry_len_in", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 0),
        Param::i32("S"),
        Param::i32("D"),
        Param::i32("T"),
        Param::t_in("carry_out", Dtype::F16, 3),
        Param::t_out("carry_len_out", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_indexer_select_paged_f32` —— paged select 的 **f32 入口**
/// （compressed cache / q 都是 f32；探针与 HF fixture 用）。
/// `owl_qsa_spec_carry_candidates_f16` —— 投机 verify 的 carry 候选：
/// 对本块前 n 行（n=1..T）各算一份 carry，供部分接受后由 host 选 n=m+1。
pub struct QsaSpecCarryCandidatesF16;

#[kernel_tags("dom.attn", "role.kv_write", "phase.prefill", "phase.decode")]
impl KernelSpec for QsaSpecCarryCandidatesF16 {
    const ENTRY: &'static str = "owl_qsa_spec_carry_candidates_f16";
    const SRC: &'static str = "cu/attn/qsa_prepare.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("k", Dtype::F16, 2),
        Param::t_in("carry_in", Dtype::F16, 3),
        Param::t_in("carry_len_in", Dtype::U32, 1),
        Param::t_in("seq_base", Dtype::U32, 1),
        Param::t_in("dep", Dtype::F16, 0),
        Param::i32("S"),
        Param::i32("D"),
        Param::i32("T"),
        Param::t_in("carry_cand", Dtype::F16, 4),
        Param::t_out("carry_len_cand", Dtype::U32, 2),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub struct QsaIndexerSelectPagedF32;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectPagedF32 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_paged_f32";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F32, 3),
        Param::t_in("k_cache", Dtype::F32, 4),
        Param::t_in("block_table", Dtype::U32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("visible", Dtype::U32, 1),
        Param::t_in("logical_pos", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("G_max"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("states"),
        Param::i32("max_pages"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_INDEXER_SELECT_PAGED_F32: KernelMeta = meta_of::<QsaIndexerSelectPagedF32>();

/// `owl_qsa_indexer_select_paged_split_f16` —— **T≤8 的 group 维多 CTA top-k**
/// （2026-12-13 长档化）：grid=(T,S)，全局 scores + radix + per-token 软件栅栏；
/// G_max 可到 262K，decode/verify 不再需要按上下文分图桶。
pub struct QsaIndexerSelectPagedSplitF16;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.verify")]
impl KernelSpec for QsaIndexerSelectPagedSplitF16 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_paged_split_f16";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k_cache", Dtype::F16, 4),
        Param::t_in("block_table", Dtype::U32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("visible", Dtype::U32, 1),
        Param::t_in("logical_pos", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("G_max"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("states"),
        Param::i32("max_pages"),
        Param::t_in("scores", Dtype::F32, 2),
        Param::t_in("sel", Dtype::U32, 2),
        Param::t_in("ctr", Dtype::U32, 1),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_INDEXER_SELECT_PAGED_SPLIT_F16: KernelMeta =
    meta_of::<QsaIndexerSelectPagedSplitF16>();

/// `owl_qsa_indexer_select_paged_big_f16` —— **长上下文流式 top-k**
/// （smem = O(候选窗口)，与 G_max 无关；ctx 262k 用）。
pub struct QsaIndexerSelectPagedBigF16;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectPagedBigF16 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_paged_big_f16";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k_cache", Dtype::F16, 4),
        Param::t_in("block_table", Dtype::U32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("visible", Dtype::U32, 1),
        Param::t_in("logical_pos", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("G_max"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("states"),
        Param::i32("max_pages"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_INDEXER_SELECT_PAGED_BIG_F16: KernelMeta = meta_of::<QsaIndexerSelectPagedBigF16>();

/// `owl_qsa_indexer_select_paged_big_f32` —— 同上的 f32 入口（探针/fixture）。
pub struct QsaIndexerSelectPagedBigF32;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectPagedBigF32 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_paged_big_f32";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F32, 3),
        Param::t_in("k_cache", Dtype::F32, 4),
        Param::t_in("block_table", Dtype::U32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("visible", Dtype::U32, 1),
        Param::t_in("logical_pos", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("G_max"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("states"),
        Param::i32("max_pages"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_INDEXER_SELECT_PAGED_BIG_F32: KernelMeta = meta_of::<QsaIndexerSelectPagedBigF32>();

pub static QSA_PREPARE_RAW_F16: KernelMeta = meta_of::<QsaPrepareRawF16>();
pub static QSA_PREPARE_COMPRESS_F16: KernelMeta = meta_of::<QsaPrepareCompressF16>();
pub static QSA_PREPARE_COMPRESS_F16OUT: KernelMeta = meta_of::<QsaPrepareCompressF16Out>();
pub static QSA_CARRY_UPDATE_F16: KernelMeta = meta_of::<QsaCarryUpdateF16>();
pub static QSA_SPEC_CARRY_CANDIDATES_F16: KernelMeta = meta_of::<QsaSpecCarryCandidatesF16>();

/// `owl_qsa_indexer_select_paged_f16` —— compressed cache 走主 block table
/// 的 paged top-k + expand。
pub struct QsaIndexerSelectPagedF16;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.prefill")]
impl KernelSpec for QsaIndexerSelectPagedF16 {
    const ENTRY: &'static str = "owl_qsa_indexer_select_paged_f16";
    const SRC: &'static str = "cu/attn/qsa_indexer.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k_cache", Dtype::F16, 4),
        Param::t_in("block_table", Dtype::U32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("visible", Dtype::U32, 1),
        Param::t_in("logical_pos", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("G_max"),
        Param::i32("Hq"),
        Param::i32("D"),
        Param::i32("budget"),
        Param::i32("compress"),
        Param::i32("W"),
        Param::i32("states"),
        Param::i32("max_pages"),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_out("valid", Dtype::U32, 1),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// `owl_qsa_sparse_attention_paged_f16` —— 逻辑 token 经主 block table 翻成
/// 物理页的 sparse GQA。
pub struct QsaSparseAttentionPagedF16;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "phase.prefill")]
impl KernelSpec for QsaSparseAttentionPagedF16 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_f16";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        // 池的声明视图：K `[nb,hkv,hd/x,page,x]` / V `[nb,hkv,hd,page]`
        // （数据是 kNHD 扁平；shape 只做 dtype/rank 标注，C1）
        Param::t_in("k", Dtype::F16, 5),
        Param::t_in("v", Dtype::F16, 4),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        // 树序依赖边：承接 carry_update 的输出槽（`carry_len` U32；阶数无关、不解引用）
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("budget"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_INDEXER_SELECT_PAGED_F16: KernelMeta = meta_of::<QsaIndexerSelectPagedF16>();
pub static QSA_SPARSE_ATTENTION_PAGED_F16: KernelMeta = meta_of::<QsaSparseAttentionPagedF16>();

/// `owl_qsa_sparse_attention_paged_warp_f16` —— 同语义的 **warp-per-head** 档
/// （2026-12-05；只用于 T ≥ 2 的 prefill，decode 仍走旧档以保图锚）。
///
/// 动机（nsys，T=1024 chunk / 8 head/rank / 3080）：旧档每 key 一次
/// `__syncthreads()` 树归约 ⇒ 24.0 ms/层，占整模型 prefill GPU 时间 30.1%。
/// 本档一 warp 一 head、16 B 向量访存、warp shuffle 归约（零 block 同步）。
pub struct QsaSparseAttentionPagedWarpF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaSparseAttentionPagedWarpF16 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_warp_f16";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = QsaSparseAttentionPagedF16::PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_SPARSE_ATTENTION_PAGED_WARP_F16: KernelMeta =
    meta_of::<QsaSparseAttentionPagedWarpF16>();

/// `owl_qsa_sparse_attention_paged_tok8_f16` —— **token-per-warp 前填档**
/// （2026-12-07；QSA 15.5 ms/层的第二刀）。
///
/// grid=(ceil(T/8), Hq)、block=256：8 warp 各管一个 token，warp 内沿 key
/// 串行走 online softmax —— 零跨 warp 归约、零 smem，相邻 token 的 K/V 行
/// 落在同一 SM 的 L1（逐 token 摊薄 L2 流量）。
///
/// 语义与 [`QsaSparseAttentionPagedWarpF16`] 逐字相同（同 selection/budget/
/// block_table 口径、同 sigmoid gate），只是并行切分与累加序不同 ⇒ 数值等价
/// 到 f16 舍入（门 = 逐 token max|Δ| ≤ 2e-3，**不能要求逐位**）。
/// 选档：只对 T ≥ 8（`Driver::sparse_attention_paged`）。
pub struct QsaSparseAttentionPagedTok8F16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill")]
impl KernelSpec for QsaSparseAttentionPagedTok8F16 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_tok8_f16";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = QsaSparseAttentionPagedF16::PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_SPARSE_ATTENTION_PAGED_TOK8_F16: KernelMeta =
    meta_of::<QsaSparseAttentionPagedTok8F16>();

/// `owl_qsa_sparse_attention_paged_warp_int8` —— **INT8 KV 档**（2026-12-06；
/// 30 系生产主档）。
///
/// 池字节布局（单源 = `engine/exec/kvpage.rs` 的 INT8 码器）：
/// K `int8 [nb,page,Hkv,D]` + `Kscale f16 [nb,page,Hkv,8]`（32 维一组）；
/// V `int8 [nb,page,Hkv,D]` + `Vscale f16 [nb,page,Hkv]`（每 token/头）。
/// 语义/契约与 f16 warp 档逐字一致；decode 与 prefill 同核（INT8 档无图锚）。
pub struct QsaSparseAttentionPagedWarpInt8;

#[kernel_tags(
    "dom.attn",
    "role.attn",
    "phase.decode",
    "phase.prefill",
    "kv.main.int8"
)]
impl KernelSpec for QsaSparseAttentionPagedWarpInt8 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_warp_int8";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        // 池叶是 I8 扁平（`StatePool::kv_caches` int8 档不套 classic 标注）
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_SPARSE_ATTENTION_PAGED_WARP_INT8: KernelMeta =
    meta_of::<QsaSparseAttentionPagedWarpInt8>();

/// `owl_qsa_prefill_attn_int8_mma_f16` —— **prefill 张量核版**（2026-12-09）。
///
/// 与 [`QsaSparseAttentionPagedWarpInt8`] **同一 ABI / 同一语义**，只把
/// score 与 PV 从「一 warp 一头 + 5 次 shuffle 归约」换成 `mma.m16n8k16`
/// （8 warp 分 k 四等分算 score、分 32 维算 PV）。台子实测 1.38×
/// （`qsa_int8_attn_bench`：W=1024 时 5.17 → 3.74 ms）。
///
/// 形状前提（硬约束，模型侧按同款谓词分派）：`Hq==16 && Hkv==2 && D==256`
/// 且 `T>8`（decode 仍走 warp 核的 split-K 臂）。
pub struct QsaPrefillAttnInt8MmaF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill", "kv.main.int8")]
impl KernelSpec for QsaPrefillAttnInt8MmaF16 {
    const ENTRY: &'static str = "owl_qsa_prefill_attn_int8_mma_f16";
    const SRC: &'static str = "cu/attn/qsa_prefill_attn_mma.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_PREFILL_ATTN_INT8_MMA_F16: KernelMeta = meta_of::<QsaPrefillAttnInt8MmaF16>();

/// `owl_qsa_prefill_attn_int8_mma_s8_f16` —— **s8 档**（2026-12-09）：score 用
/// `mma.m16n8k32.s32.s8.s8.s32`（k32 正好 = K 的一个缩放组 ⇒ **K 不反量化**，
/// int8 原样进 smem；组 scale 按 C 的输出列乘进 f32 累加器）。Q 量化成 int8
/// （per-(token,head) absmax）是本档唯一数值改动，由 probe + 金标把守。
/// 台子：W=1024 时 5.20（标量）→ 3.75（f16 mma）→ **3.06 ms（1.70×）**。
pub struct QsaPrefillAttnInt8MmaS8;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill", "kv.main.int8")]
impl KernelSpec for QsaPrefillAttnInt8MmaS8 {
    const ENTRY: &'static str = "owl_qsa_prefill_attn_int8_mma_s8_f16";
    const SRC: &'static str = "cu/attn/qsa_prefill_attn_mma_s8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

/// `owl_qsa_prefill_attn_fp8_mma_f16` —— **fp8 KV 的 prefill 张量核版**（2026-12-13 W4）。
///
/// 与 [`QsaPrefillAttnInt8MmaF16`] 同体（score/PV 都走 `mma.m16n8k16`），
/// 只把 K/V 读入从「int8 × per-32 组 scale」换成「e4m3 裸字节 → half」——
/// fp8 池没有 scale 平面，所以**本 spec 少 kscale/vscale 两个参数**。
pub struct QsaPrefillAttnFp8MmaF16;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill", "kv.main.fp8")]
impl KernelSpec for QsaPrefillAttnFp8MmaF16 {
    const ENTRY: &'static str = "owl_qsa_prefill_attn_fp8_mma_f16";
    const SRC: &'static str = "cu/attn/qsa_prefill_attn_mma_fp8.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::U32, 1),
        Param::t_in("v", Dtype::U32, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[PoolAccess::read(
        pools::KV_MAIN,
        LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

/// `owl_qsa_prefill_attn_strata_i8v3_f16` —— **Strata i8v3 结构移植档**
/// （2026-12-12，B 线）：grid=(T,Hkv)、4 warp/CTA、每 warp 独占 64 维、
/// cp.async 双缓冲、CH=32 cell；score 用 owl 的单次 int8 MMA，PV 用 P 三字节
/// 拆分 + V int8 原样。ABI 与 s8 档完全一致。
pub struct QsaPrefillAttnStrataI8V3;

#[kernel_tags("dom.attn", "role.attn", "phase.prefill", "kv.main.int8")]
impl KernelSpec for QsaPrefillAttnStrataI8V3 {
    const ENTRY: &'static str = "owl_qsa_prefill_attn_strata_i8v3_f16";
    const SRC: &'static str = "cu/attn/qsa_prefill_attn_strata_i8v3.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_PREFILL_ATTN_FP8_MMA_F16: KernelMeta = meta_of::<QsaPrefillAttnFp8MmaF16>();
pub static QSA_PREFILL_ATTN_INT8_MMA_S8: KernelMeta = meta_of::<QsaPrefillAttnInt8MmaS8>();
pub static QSA_PREFILL_ATTN_STRATA_I8V3: KernelMeta = meta_of::<QsaPrefillAttnStrataI8V3>();
/// `owl_qsa_sparse_attention_paged_int8_split` —— INT8 decode 的跨 CTA split-K
/// 打分半：每 (t,kvh,split) 写 partial_out + m/l 到 `part`。
pub struct QsaSparseAttentionPagedInt8Split;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "kv.main.int8")]
impl KernelSpec for QsaSparseAttentionPagedInt8Split {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_int8_split";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::i32("splits"),
        Param::t_out("part", Dtype::F32, 1),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_SPARSE_ATTENTION_PAGED_INT8_SPLIT: KernelMeta =
    meta_of::<QsaSparseAttentionPagedInt8Split>();

/// `owl_qsa_sparse_attention_paged_int8_merge` —— 合并 splits、gate、写 out。
pub struct QsaSparseAttentionPagedInt8Merge;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "kv.main.int8")]
impl KernelSpec for QsaSparseAttentionPagedInt8Merge {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_int8_merge";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("part", Dtype::F32, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("splits"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: crate::spec::ShapeFamily = crate::spec::ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_SPARSE_ATTENTION_PAGED_INT8_MERGE: KernelMeta =
    meta_of::<QsaSparseAttentionPagedInt8Merge>();

/// `owl_qsa_sparse_attention_paged_warp_fp8` —— **FP8 KV 档**（2026-12-06；
/// 40 系生产主档 = Ada）。
///
/// 池叶 = **U32 扁平字节账**（`StatePool::kv_caches` fp8 分支,1 B/elem；
/// e4m3 语义由 `POOL` 的 `F8E4M3` 承担）。K/V 都是 kNHD `[nb,page,Hkv,D]`，
/// **无 scale**（写者 `owl_reshape_and_cache_fp8kv` 是 SATFINITE 直接转换）。
/// 语义/契约与 f16 warp 档逐字一致；decode 与 prefill 同核。
pub struct QsaSparseAttentionPagedWarpFp8;

#[kernel_tags(
    "dom.attn",
    "role.attn",
    "phase.decode",
    "phase.prefill",
    "kv.main.fp8"
)]
impl KernelSpec for QsaSparseAttentionPagedWarpFp8 {
    const ENTRY: &'static str = "owl_qsa_sparse_attention_paged_warp_fp8";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        // fp8 主池句柄:引擎叶子 = U32 扁平字节账（bytes/4 字）
        Param::t_in("k", Dtype::U32, 1),
        Param::t_in("v", Dtype::U32, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::t_in("dep", Dtype::U32, 0),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const POOL: &'static [PoolAccess] = &[PoolAccess::read(
        pools::KV_MAIN,
        LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_SPARSE_ATTENTION_PAGED_WARP_FP8: KernelMeta =
    meta_of::<QsaSparseAttentionPagedWarpFp8>();

/// **按 cell 分块的 QSA 稀疏注意力**（2026-12-08 自写）：一次 K/V 读供 G 个头，
/// 写 `part[n_chunks, Hkv, G, D+2]`（末两列 = m / l）。
pub struct QsaAttnChunkInt8;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "kv.main.int8")]
impl KernelSpec for QsaAttnChunkInt8 {
    const ENTRY: &'static str = "owl_qsa_attn_chunk_int8";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::I8, 1),
        Param::t_in("kscale", Dtype::F16, 1),
        Param::t_in("v", Dtype::I8, 1),
        Param::t_in("vscale", Dtype::F16, 1),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::i32("n_chunks"),
        Param::t_out("part", Dtype::F32, 1),
    ];
    const POOL: &'static [PoolAccess] = &[
        PoolAccess::read(pools::KV_MAIN, LayoutTag::Knhd, Dtype::I8),
        PoolAccess::read_aux(pools::KV_INT8_K_SCALE, Dtype::F16),
        PoolAccess::read_aux(pools::KV_INT8_V_SCALE, Dtype::F16),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::I8),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_ATTN_CHUNK_INT8: KernelMeta = meta_of::<QsaAttnChunkInt8>();

/// **FP8 KV：按 cell 分块**的 QSA decode 注意力（T=1；一次 K/V 读供 G 头）。
pub struct QsaAttnChunkFp8;

#[kernel_tags("dom.attn", "role.attn", "phase.decode", "kv.main.fp8")]
impl KernelSpec for QsaAttnChunkFp8 {
    const ENTRY: &'static str = "owl_qsa_attn_chunk_fp8";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("q", Dtype::F16, 3),
        Param::t_in("k", Dtype::U32, 1),
        Param::t_in("v", Dtype::U32, 1),
        Param::t_in("selection", Dtype::U32, 2),
        Param::t_in("valid", Dtype::U32, 1),
        Param::t_in("block_table", Dtype::F32, 2),
        Param::t_in("token_to_req", Dtype::U32, 1),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("W"),
        Param::i32("page"),
        Param::i32("max_pages"),
        Param::i32("n_chunks"),
        Param::t_out("part", Dtype::F32, 1),
    ];
    const POOL: &'static [PoolAccess] = &[PoolAccess::read(
        pools::KV_MAIN,
        LayoutTag::Knhd,
        Dtype::F8E4M3,
    )];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
    const SHAPE: ShapeFamily = ShapeFamily {
        kv_dtype: Some(Dtype::F8E4M3),
        head_dim: &[256],
        page: &[32],
        grp: None,
        tile: None,
    };
}

pub static QSA_ATTN_CHUNK_FP8: KernelMeta = meta_of::<QsaAttnChunkFp8>();

/// 上面的归并半：跨 chunk log-sum-exp + gate → f16 out。
pub struct QsaAttnMergeInt8;

// merge 只吃 chunk 输出 `part`（F32）与 gate，不触 KV 池 ⇒ 不带 kv.* facet
// （带了 `kv.main.int8` 会让 FP8 档的 tag_filter 把整核拒掉）。
#[kernel_tags("dom.attn", "role.attn", "phase.decode")]
impl KernelSpec for QsaAttnMergeInt8 {
    const ENTRY: &'static str = "owl_qsa_attn_merge_int8";
    const SRC: &'static str = "cu/attn/qsa_sparse_attention.cu";
    const PARAMS: &'static [Param] = &[
        Param::t_in("part", Dtype::F32, 1),
        Param::t_in("gate", Dtype::F16, 3),
        Param::i32("T"),
        Param::i32("Hq"),
        Param::i32("Hkv"),
        Param::i32("D"),
        Param::i32("n_chunks"),
        Param::i32("gstride"),
        Param::i32("gof"),
        Param::i32("gtok_stride"),
        Param::t_out("out", Dtype::F16, 3),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QSA_ATTN_MERGE_INT8: KernelMeta = meta_of::<QsaAttnMergeInt8>();
