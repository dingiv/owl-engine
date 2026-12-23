//! **GGUF 算子元数据**(2026-10-19 gguf 轮;设计 §四 L3)。
//!
//! 两条 H3 要求的落地:**逐型一条声明**(不许裸 int 路由)—— 每型一个
//! `KernelSpec`,`ENTRY` 取自 [`crate::family::gguf`] 的**唯一映射表**,
//! `SRC` 指向同一份 `.cu`(源里以宏实例出逐型入口)。
//!
//! 槽序 = `.cu` 实例行的形参序(`tests/op_tables.rs` 机器互证):
//!
//! ```text
//! gemm:      w[U8 块] , xq[U8 q8_1] , out[F16] , m,n,k,k_padded,out_off,out_ld
//! quant_act: x[F16/BF16] , xq[U8 q8_1] , kx, kx_padded
//! quant_act_tiled: x[F16/BF16] , tbl[U32] , xq[U8 q8_1] , kx, kx_padded
//! dequant_rows: w[U8 块] , ids[F32] , out[F16] , k , rows , vocab
//! ```
//!
//! `Dtype::U8` 是**正确选择**而非兜底:GGUF 块字节与 q8_1 块都是
//! "真正不透明的字节块"(2026-10-16 收窄纪律:fp8/int8 必须点名,其余
//! 不透明块才用 U8)。
//!
//! **`out_off`/`out_ld` 的存在理由**:GDN 的 `attn_qkv ⊕ attn_gate` 两段
//! **异型**(4B 实测 24/24 层 Q6_K vs Q4_K)⇒ 无法合成单一同型张量 ⇒ 分段
//! 发射,各写输出张量的不同列窗(设计 §十一 11.5)。

use crate::contract::Dtype;
use crate::spec::{meta_of, CaptureEvidence, Determinism, KernelMeta, KernelSpec, Param};
use owl_macros::kernel_tags;

/// `owl_gguf_gemm_q8_0` —— GGUF Q8_0 dequant-in-kernel GEMM(MMVQ)
pub struct GgufGemmQ8_0;
/// `owl_gguf_gemm_q8_0_scale_silu` —— Q8_0 MMVQ + scale·silu epilogue
pub struct GgufGemmQ8_0ScaleSilu;
/// `owl_gguf_gemm_q8_0_scale_silu_ks2` —— 同上前半/后半双 warp split-K
pub struct GgufGemmQ8_0ScaleSiluKs2;
/// `owl_gguf_gemm_q4k` —— Q4_K(超块 6bit scale/min 仿射)
pub struct GgufGemmQ4K;
/// `owl_gguf_gemm_q5k` —— Q5_K(5bit 权重 + 同套 scale/min)
pub struct GgufGemmQ5K;
/// `owl_gguf_gemm_q6k` —— Q6_K(6bit 权重;`d` 在**块尾**)
pub struct GgufGemmQ6K;
/// `owl_gguf_gemm_iq4nl` —— IQ4_NL(32 元素块 + 16 项码本)
pub struct GgufGemmIq4Nl;
/// `owl_gguf_gemm_iq4xs` —— IQ4_XS(256 超块 + 码本 + 4bit 尺度)
pub struct GgufGemmIq4Xs;
/// `owl_gguf_gemm_iq3xxs` —— IQ3_XXS(256 超块 + 4×i8 码本 + 符号表)
pub struct GgufGemmIq3Xxs;
/// `owl_gguf_gemm_iq3s` —— IQ3_S(256 超块 + 512 项码本)
pub struct GgufGemmIq3S;
/// `owl_gguf_gemm_q2k` —— Q2_K(27B UD 档)
pub struct GgufGemmQ2K;
/// `owl_gguf_gemm_q3k` —— Q3_K(27B UD 档)
pub struct GgufGemmQ3K;
/// `owl_gguf_gemm_iq2xxs` —— IQ2_XXS(27B UD 档)
pub struct GgufGemmIq2Xxs;
/// `owl_gguf_gemm_iq2xs` —— IQ2_XS(27B UD 档)
pub struct GgufGemmIq2Xs;
/// `owl_gguf_gemm_iq2s` —— IQ2_S(27B UD 档)
pub struct GgufGemmIq2S;
/// `owl_gguf_gemm_iq1s` —— IQ1_S(27B UD 档)
pub struct GgufGemmIq1S;

/// GEMM 公共参数表(四型同形;名字逐字对 `.cu` 实例行)
const GEMM_PARAMS: &[Param] = &[
    // 权重 = GGUF 块字节(**零解量化驻留**;行 = 权重的外维)
    Param::t_in("weights", Dtype::U8, 2),
    // 激活 = q8_1 块(`owl_gguf_quant_act_*` 的产物)
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("m"),
    Param::i32("n"),
    Param::i32("k"),
    Param::i32("k_padded"),
    Param::i32("out_off"),
    Param::i32("out_ld"),
];

macro_rules! gguf_gemm_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::GEMM_SRC;
            const PARAMS: &'static [Param] = GEMM_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            // 纯读:总分配口在池(激活 q8_1 缓冲由调用方传入)⇒ 无 host 工作
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

use crate::contract::Law;

const GEMM_SCALE_SILU_PARAMS: &[Param] = &[
    Param::t_in("weights", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("m"),
    Param::i32("n"),
    Param::i32("k"),
    Param::i32("k_padded"),
    Param::i32("out_off"),
    Param::i32("out_ld"),
    Param::f32("scale"),
];

#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufGemmQ8_0ScaleSilu {
    const ENTRY: &'static str = crate::family::gguf::GEMM_Q8_0_SCALE_SILU;
    const SRC: &'static str = crate::family::gguf::GEMM_SRC;
    const PARAMS: &'static [Param] = GEMM_SCALE_SILU_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufGemmQ8_0ScaleSiluKs2 {
    const ENTRY: &'static str = crate::family::gguf::GEMM_Q8_0_SCALE_SILU_KS2;
    const SRC: &'static str = crate::family::gguf::GEMM_SRC;
    const PARAMS: &'static [Param] = GEMM_SCALE_SILU_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

gguf_gemm_spec!(GgufGemmQ8_0, crate::family::gguf::GEMM_Q8_0);
gguf_gemm_spec!(GgufGemmQ4K, crate::family::gguf::GEMM_Q4K);
gguf_gemm_spec!(GgufGemmQ5K, crate::family::gguf::GEMM_Q5K);
gguf_gemm_spec!(GgufGemmQ6K, crate::family::gguf::GEMM_Q6K);
gguf_gemm_spec!(GgufGemmIq4Nl, crate::family::gguf::GEMM_IQ4NL);
gguf_gemm_spec!(GgufGemmIq4Xs, crate::family::gguf::GEMM_IQ4XS);
gguf_gemm_spec!(GgufGemmIq3Xxs, crate::family::gguf::GEMM_IQ3XXS);
gguf_gemm_spec!(GgufGemmIq3S, crate::family::gguf::GEMM_IQ3S);
gguf_gemm_spec!(GgufGemmQ2K, crate::family::gguf::GEMM_Q2K);
gguf_gemm_spec!(GgufGemmQ3K, crate::family::gguf::GEMM_Q3K);
gguf_gemm_spec!(GgufGemmIq2Xxs, crate::family::gguf::GEMM_Iq2Xxs);
gguf_gemm_spec!(GgufGemmIq2Xs, crate::family::gguf::GEMM_Iq2Xs);
gguf_gemm_spec!(GgufGemmIq2S, crate::family::gguf::GEMM_Iq2S);
gguf_gemm_spec!(GgufGemmIq1S, crate::family::gguf::GEMM_Iq1S);

// ---- **专家 GEMM（槽间接 MMVQ）**（2026-12-13；Qwen4 GGUF 点火）----------
//
// 槽序与 `.cu` 实例逐参对位：
//   `weights[U8,2]` = **槽 bank**〔`slots·rows`, `row_bytes`〕（逐槽整块）
//   `xq[U8,2]`      = dispatch 序的 q8_1 激活〔`entries`, `k_padded/32`〕
//   `off[F32,1]`    = 〔`slots+1`〕分组派发区间（本族统一接口）
//   `src_row[F32,1]`= 〔`entries`〕A 行 gather（`gsrc=0` 时不读）
//   `out[F16,2]`    = 〔`entries`, `out_ld`〕；`out_off` 选列窗
//   标量：n(=slots), entries, rows, k, k_padded, out_off, out_ld, gsrc

/// `owl_gguf_expert_gemm_iq4xs` —— 专家 GEMM（IQ4_XS）
pub struct GgufExpertGemmIq4Xs;
/// `owl_gguf_expert_gemm_q4k` —— 专家 GEMM（Q4_K）
pub struct GgufExpertGemmQ4K;
/// **per-entry 档**（decode）：`owl_gguf_expert_gemm_entry_iq4xs`
pub struct GgufExpertGemmEntryIq4Xs;
/// **per-entry 档**（decode）：`owl_gguf_expert_gemm_entry_q4k`
pub struct GgufExpertGemmEntryQ4K;
/// **dispatch 序 per-entry 档**（槽号由 `off[]` 二分得出）：
/// `owl_gguf_expert_gemm_disp_iq4xs`
pub struct GgufExpertGemmDispIq4Xs;
/// 同上（Q4_K）：`owl_gguf_expert_gemm_disp_q4k`
pub struct GgufExpertGemmDispQ4K;
/// 专家 GEMM（Q5_K；**Qwen4 MTP 块**的三件专家都是这一型）
pub struct GgufExpertGemmQ5K;
/// per-entry 档（decode）：`owl_gguf_expert_gemm_entry_q5k`
pub struct GgufExpertGemmEntryQ5K;
/// dispatch 序 per-entry 档（Q5_K）：`owl_gguf_expert_gemm_disp_q5k`
pub struct GgufExpertGemmDispQ5K;
/// 专家 GEMM（Q6_K；草稿子集头按单槽 bank 复用）
pub struct GgufExpertGemmQ6K;
/// per-entry 档（Q6_K）
pub struct GgufExpertGemmEntryQ6K;
/// dispatch 序 per-entry 档（Q6_K）
pub struct GgufExpertGemmDispQ6K;

/// `owl_gguf_expert_route_from_off` —— `off[]`(slots+1) → `route[]`(entries)
/// （entry→槽号；一发 1 CTA 的二分，见 `.cu` 头注）
pub struct GgufRouteFromOff;

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufRouteFromOff {
    const ENTRY: &'static str = crate::family::gguf::ROUTE_FROM_OFF;
    const SRC: &'static str = crate::family::gguf::EXPERT_GEMM_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("off", Dtype::F32, 1),
        Param::t_out("route", Dtype::F32, 1),
        Param::i32("n"),
        Param::i32("entries"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static GGUF_ROUTE_FROM_OFF: KernelMeta = meta_of::<GgufRouteFromOff>();
pub static EXPERT_GEMM_ENTRY2_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmEntry2Iq4Xs>();
pub static EXPERT_GEMM_ENTRY2_Q4K: KernelMeta = meta_of::<GgufExpertGemmEntry2Q4K>();
pub static EXPERT_GEMM_ENTRY2_Q5K: KernelMeta = meta_of::<GgufExpertGemmEntry2Q5K>();
pub static EXPERT_GEMM_ENTRY2_Q6K: KernelMeta = meta_of::<GgufExpertGemmEntry2Q6K>();

const EXPERT_GEMM_ENTRY_PARAMS: &[Param] = &[
    Param::t_in("weights", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    // entry → 专家/槽号（F32 承载；全驻留档 slot == expert）
    Param::t_in("route", Dtype::F32, 1),
    Param::t_in("src_row", Dtype::F32, 1),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("entries"),
    Param::i32("rows"),
    Param::i32("k"),
    Param::i32("k_padded"),
    Param::i32("out_off"),
    Param::i32("out_ld"),
    Param::i32("gsrc"),
];

macro_rules! gguf_expert_gemm_entry_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_GEMM_SRC;
            const PARAMS: &'static [Param] = EXPERT_GEMM_ENTRY_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntryIq4Xs,
    crate::family::gguf::EXPERT_GEMM_ENTRY_IQ4XS
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntryQ4K,
    crate::family::gguf::EXPERT_GEMM_ENTRY_Q4K
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntryQ5K,
    crate::family::gguf::EXPERT_GEMM_ENTRY_Q5K
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntryQ6K,
    crate::family::gguf::EXPERT_GEMM_ENTRY_Q6K
);

/// **两行/流水档**（M5-k）：同参表，grid.x 减半
pub struct GgufExpertGemmEntry2Iq4Xs;
pub struct GgufExpertGemmEntry2Q4K;
pub struct GgufExpertGemmEntry2Q5K;
pub struct GgufExpertGemmEntry2Q6K;
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntry2Iq4Xs,
    crate::family::gguf::EXPERT_GEMM_ENTRY2_IQ4XS
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntry2Q4K,
    crate::family::gguf::EXPERT_GEMM_ENTRY2_Q4K
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntry2Q5K,
    crate::family::gguf::EXPERT_GEMM_ENTRY2_Q5K
);
gguf_expert_gemm_entry_spec!(
    GgufExpertGemmEntry2Q6K,
    crate::family::gguf::EXPERT_GEMM_ENTRY2_Q6K
);

const EXPERT_GEMM_PARAMS: &[Param] = &[
    // 槽 bank：二维字节块（逐槽整块；槽内行宽由型定）
    Param::t_in("weights", Dtype::U8, 2),
    // dispatch 序的 q8_1 激活
    Param::t_in("xq", Dtype::U8, 2),
    // 分组派发区间（`off[slot]..off[slot+1]`）
    Param::t_in("off", Dtype::F32, 1),
    // A 行 gather（可空 = entry 自身行）
    Param::t_in("src_row", Dtype::F32, 1),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n"),
    Param::i32("entries"),
    Param::i32("rows"),
    Param::i32("k"),
    Param::i32("k_padded"),
    Param::i32("out_off"),
    Param::i32("out_ld"),
    // `gsrc` = A 行 gather 开关（运行时标量；本仓无空指针通道）
    Param::i32("gsrc"),
];

macro_rules! gguf_expert_gemm_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_GEMM_SRC;
            const PARAMS: &'static [Param] = EXPERT_GEMM_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            // 纯读：槽 bank / q8_1 缓冲均在池，核内零分配
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_expert_gemm_spec!(GgufExpertGemmIq4Xs, crate::family::gguf::EXPERT_GEMM_IQ4XS);
gguf_expert_gemm_spec!(GgufExpertGemmQ4K, crate::family::gguf::EXPERT_GEMM_Q4K);
gguf_expert_gemm_spec!(GgufExpertGemmQ5K, crate::family::gguf::EXPERT_GEMM_Q5K);
gguf_expert_gemm_spec!(GgufExpertGemmQ6K, crate::family::gguf::EXPERT_GEMM_Q6K);
// dispatch 序 per-entry 档：**参数表与 grouped 完全同形**（槽号从 `off[]` 来，
// 不需要 `route`）—— 因此直接复用 `EXPERT_GEMM_PARAMS` 与同一个 spec 宏。
gguf_expert_gemm_spec!(
    GgufExpertGemmDispIq4Xs,
    crate::family::gguf::EXPERT_GEMM_DISP_IQ4XS
);
gguf_expert_gemm_spec!(
    GgufExpertGemmDispQ4K,
    crate::family::gguf::EXPERT_GEMM_DISP_Q4K
);
gguf_expert_gemm_spec!(
    GgufExpertGemmDispQ5K,
    crate::family::gguf::EXPERT_GEMM_DISP_Q5K
);
gguf_expert_gemm_spec!(
    GgufExpertGemmDispQ6K,
    crate::family::gguf::EXPERT_GEMM_DISP_Q6K
);

// ---- **gate|up 一发（silu + 激活量化烘在内）**（2026-12-13 W23 = §40.3-B）----
//
// 槽序与 `.cu` 实例逐参对位：
//   `wg/wu[U8,2]` = **两个槽 bank**（同几何同型；gate / up）
//   `xq[U8,2]`    = dispatch 序的 q8_1 激活（gate/up 共享）
//   `off[F32,1]`  = 〔`slots+1`〕分组派发区间
//   `src_row[F32,1]` = 〔`entries`〕A 行 gather（`gsrc=0` 时不读）
//   `xq_out[U8,2]` = **act 的 q8_1**〔`entries`, `rows/32` 块〕—— 直接喂 down
//   标量：n(=slots), entries, rows, k, k_padded, gsrc

/// `owl_gguf_expert_gemm_gu_disp_iq4xs` —— gate|up 一发（IQ4_XS）
pub struct GgufExpertGemmGuDispIq4Xs;
/// 同上（Q4_K）
pub struct GgufExpertGemmGuDispQ4K;
/// 同上（Q5_K）
pub struct GgufExpertGemmGuDispQ5K;
/// 同上（Q6_K）
pub struct GgufExpertGemmGuDispQ6K;

const EXPERT_GU_PARAMS: &[Param] = &[
    // gate 槽 bank
    Param::t_in("wg", Dtype::U8, 2),
    // up 槽 bank（与 gate 同几何同型）
    Param::t_in("wu", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_in("off", Dtype::F32, 1),
    Param::t_in("src_row", Dtype::F32, 1),
    // 输出 = act 的 q8_1 块（`rows/32` 块/entry）
    Param::t_out("xq_out", Dtype::U8, 2),
    Param::i32("n"),
    Param::i32("entries"),
    Param::i32("rows"),
    Param::i32("k"),
    Param::i32("k_padded"),
    Param::i32("gsrc"),
];

macro_rules! gguf_expert_gu_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_GEMM_SRC;
            const PARAMS: &'static [Param] = EXPERT_GU_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            // 纯读：两个 bank / q8_1 缓冲均在池，核内零分配
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_expert_gu_spec!(
    GgufExpertGemmGuDispIq4Xs,
    crate::family::gguf::EXPERT_GU_DISP_IQ4XS
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuDispQ4K,
    crate::family::gguf::EXPERT_GU_DISP_Q4K
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuDispQ5K,
    crate::family::gguf::EXPERT_GU_DISP_Q5K
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuDispQ6K,
    crate::family::gguf::EXPERT_GU_DISP_Q6K
);

/// **route 档**（M5-i）：同 `_gu_disp_` 核体，`off` 位置传 `route[entries]`
pub struct GgufExpertGemmGuEntryIq4Xs;
pub struct GgufExpertGemmGuEntryQ4K;
pub struct GgufExpertGemmGuEntryQ5K;
pub struct GgufExpertGemmGuEntryQ6K;
gguf_expert_gu_spec!(
    GgufExpertGemmGuEntryIq4Xs,
    crate::family::gguf::EXPERT_GU_ENTRY_IQ4XS
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuEntryQ4K,
    crate::family::gguf::EXPERT_GU_ENTRY_Q4K
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuEntryQ5K,
    crate::family::gguf::EXPERT_GU_ENTRY_Q5K
);
gguf_expert_gu_spec!(
    GgufExpertGemmGuEntryQ6K,
    crate::family::gguf::EXPERT_GU_ENTRY_Q6K
);

// ---- **head 版 int8-MMA MMQ**(W-2f;设计 §二十二)---------------------------
//
// 槽序与 `.cu` 实例逐参对位:
//   量化:`x[F16,2], xq[U8,2], n_tokens(i32)=m_pad, m_real(i32), ne0(i32)`
//   GEMM:`weights[U8,2], xq[U8,2], out[F16,2], n(i32), m(i32), k(i32)`

/// `owl_mmq2_quant_q8_1_ds4`(激活 → q8_1_mmq;DS4 布局)
pub struct GgufMmq2QuantDs4;
/// `owl_mmq2_quant_q8_1_d4`(同上;D4 布局)
pub struct GgufMmq2QuantD4;
/// `owl_mmq2_quant_q8_1_d4_tiled`（D4 + 列序 gather 折叠）
pub struct GgufMmq2QuantD4Tiled;
/// `owl_gguf_silu_mul_quant_mmq2_d4`（silu(gate)⊙up + MMQ2 D4 量化单发）
pub struct GgufSiluMulQuantD4;
/// `owl_mmq2_quant_q8_1_ds4_bf16`(BF16 激活;DS4)
pub struct GgufMmq2QuantDs4Bf16;
/// `owl_mmq2_quant_q8_1_d4_bf16`(BF16 激活;D4)
pub struct GgufMmq2QuantD4Bf16;

const MMQ2_QUANT_PARAMS: &[Param] = &[
    // 名字逐字对 `.cu` 实例(`vx`/`vy`;2026-10-20 互证门修正)
    Param::t_in("vx", Dtype::F16, 2),
    Param::t_out("vy", Dtype::U8, 2),
    // 行向步长 = **m_pad**(ceil(m/J)·J);尾行由核写 0(2026-10-21)
    Param::i32("n_tokens"),
    // 真实 token 数(≥ 它的行 = 补齐行 ⇒ 写零)
    Param::i32("m_real"),
    Param::i32("ne0"),
];

macro_rules! gguf_mmq2_quant_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = MMQ2_QUANT_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_mmq2_quant_spec!(GgufMmq2QuantDs4, crate::family::gguf::MMQ2_QUANT_DS4);
gguf_mmq2_quant_spec!(GgufMmq2QuantD4, crate::family::gguf::MMQ2_QUANT_D4);

const MMQ2_QUANT_TILED_PARAMS: &[Param] = &[
    Param::t_in("vx", Dtype::F16, 2),
    Param::t_in("tbl", Dtype::U32, 1),
    Param::t_out("vy", Dtype::U8, 2),
    Param::i32("n_tokens"),
    Param::i32("m_real"),
    Param::i32("ne0"),
];
#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufMmq2QuantD4Tiled {
    const ENTRY: &'static str = crate::family::gguf::MMQ2_QUANT_D4_TILED;
    const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
    const PARAMS: &'static [Param] = MMQ2_QUANT_TILED_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

const MMQ2_SILU_QUANT_PARAMS: &[Param] = &[
    Param::t_in("gate", Dtype::F16, 2),
    Param::t_in("up", Dtype::F16, 2),
    Param::t_out("vy", Dtype::U8, 2),
    Param::i32("n_tokens"),
    Param::i32("m_real"),
    Param::i32("ne0"),
];
#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufSiluMulQuantD4 {
    const ENTRY: &'static str = crate::family::gguf::MMQ2_SILU_MUL_QUANT_D4;
    const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
    const PARAMS: &'static [Param] = MMQ2_SILU_QUANT_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
// BF16 变体的 PARAMS 只有输入 dtype 不同(F16 → BF16)
const MMQ2_QUANT_PARAMS_BF16: &[Param] = &[
    Param::t_in("vx", Dtype::BF16, 2),
    Param::t_out("vy", Dtype::U8, 2),
    Param::i32("n_tokens"),
    Param::i32("m_real"),
    Param::i32("ne0"),
];
macro_rules! gguf_mmq2_quant_spec_bf16 {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = MMQ2_QUANT_PARAMS_BF16;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}
gguf_mmq2_quant_spec_bf16!(
    GgufMmq2QuantDs4Bf16,
    crate::family::gguf::MMQ2_QUANT_DS4_BF16
);
gguf_mmq2_quant_spec_bf16!(GgufMmq2QuantD4Bf16, crate::family::gguf::MMQ2_QUANT_D4_BF16);

/// `owl_mmq2_q8_0_j128` 等 8 个(type × J)
pub struct GgufMmq2Q8_0J64;
/// 同上
pub struct GgufMmq2Q8_0J128;
/// 同上
pub struct GgufMmq2Q4KJ64;
/// 同上
pub struct GgufMmq2Q4KJ128;
/// 同上
pub struct GgufMmq2Q5KJ64;
/// 同上
pub struct GgufMmq2Q5KJ128;
/// 同上
pub struct GgufMmq2Q6KJ64;
/// 同上
pub struct GgufMmq2Q6KJ128;

/// `owl_mmq2_iq4xs_j64` —— IQ4_XS int8-MMA prefill(J=64)
pub struct GgufMmq2Iq4XsJ64;
/// 同上(J=128)
pub struct GgufMmq2Iq4XsJ128;
/// IQ4_XS / J=256（M2 原型；m % 256 == 0）
pub struct GgufMmq2Iq4XsJ256;
pub struct GgufMmq2IQ2XSJ256;
pub struct GgufMmq2IQ2SJ256;
pub struct GgufMmq2Q3KJ256;
pub struct GgufMmq2Iq3XxsJ256;
pub struct GgufMmq2Iq3SJ256;
/// `owl_mmq2_iq3s_j64` —— IQ3_S int8-MMA prefill(J=64)
pub struct GgufMmq2Iq3SJ64;
/// 同上(J=128)
pub struct GgufMmq2Iq3SJ128;
/// `owl_mmq2_iq3xxs_j64` —— IQ3_XXS int8-MMA prefill(J=64)
pub struct GgufMmq2Iq3XxsJ64;
/// 同上(J=128)
pub struct GgufMmq2Iq3XxsJ128;
pub struct GgufMmq2Q8_0J16;
pub struct GgufMmq2Q4KJ16;
pub struct GgufMmq2Q5KJ16;
pub struct GgufMmq2Q6KJ16;
pub struct GgufMmq2IQ4XSJ16;
pub struct GgufMmq2IQ3SJ16;
pub struct GgufMmq2IQ3XXSJ16;

/// J=8（m ≤ 8；DFlash verify depth+1 = 8 的零空转档；2026-11-30 复位）
pub struct GgufMmq2Q8_0J8;
/// Q8_0 J=8 双组 split-K（I=32×2 K 半段，4 warp/CTA，单发无 scratch）
pub struct GgufMmq2Q8_0J8Dual;
/// Q5_K J=8 双矩阵单发（同激活，打包行输出）
pub struct GgufMmq2Q5KPairLd;
/// Q8_0 J=8 组2 + CTA 内双组 split-K（同激活，arena 输出）
pub struct GgufMmq2Grp2Q8_0J8Dual;
/// **HC up(Q6_K) + mix + inject + q8_1 侧输出 单核**（2026-12-23）
pub struct GgufHcUpMixQ6KF16;

const HC_UP_MIX_Q6K_PARAMS: &[Param] = &[
    // ⚠️ 顺序即求值序：`xn`（normed，其生产者同时写侧输出 normed_xq）必须在
    // `low`（down，消费 normed_xq）之前求值，否则 down 会读到未写的 xq。
    Param::t_in("xn", Dtype::F16, 2),
    Param::t_in("low", Dtype::F16, 2),
    Param::t_in("w_up", Dtype::U8, 2),
    Param::t_in("winj", Dtype::F16, 2),
    Param::t_inout("inj", Dtype::F16, 2),
    Param::t_inout("xq", Dtype::U8, 2),
    Param::i32("t"),
    Param::i32("h"),
    Param::i32("k"),
    Param::t_out("out", Dtype::F16, 2),
];

#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm", "phase.decode", "phase.verify")]
impl KernelSpec for GgufHcUpMixQ6KF16 {
    const ENTRY: &'static str = crate::family::gguf::HC_UP_MIX_Q6K_F16;
    const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
    const PARAMS: &'static [Param] = HC_UP_MIX_Q6K_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static HC_UP_MIX_Q6K_F16: KernelMeta = meta_of::<GgufHcUpMixQ6KF16>();
/// **Q8_0 PAIR MMVQ 原型**（Strata native_mmvq_pair 照抄；NCOLS=4/ROWS=1）
pub struct GgufQ8_0PairM4F32;
pub struct GgufMmq2Q4KJ8;
pub struct GgufMmq2Q5KJ8;
pub struct GgufMmq2Q6KJ8;
pub struct GgufMmq2IQ4XSJ8;
pub struct GgufMmq2IQ3SJ8;
pub struct GgufMmq2IQ3XXSJ8;
pub struct GgufMmq2Q3KJ8;
pub struct GgufMmq2IQ2SJ8;
pub struct GgufMmq2IQ2XSJ8;
pub struct GgufMmq2IQ2XXSJ8;

/// J=16,SRAM 布局 = Q3_K / Q2_K(2026-10-21 第二刀;小 m 专用)
pub struct GgufMmq2Q3KJ16;
pub struct GgufMmq2IQ2SJ16;
pub struct GgufMmq2IQ2XSJ16;

/// **prefill 档补齐(2026-10-27)**:Q3_K / IQ2_S / IQ2_XS 的 J=64,128,
/// 以及新挂的 IQ2_XXS / IQ1_S / Q2_K 三型(J=16/64/128)。
pub struct GgufMmq2Q3KJ64;
pub struct GgufMmq2Q3KJ128;
pub struct GgufMmq2IQ2SJ64;
pub struct GgufMmq2IQ2SJ128;
pub struct GgufMmq2IQ2XSJ64;
pub struct GgufMmq2IQ2XSJ128;
pub struct GgufMmq2IQ2XXSJ16;
pub struct GgufMmq2IQ2XXSJ64;
pub struct GgufMmq2IQ2XXSJ128;
pub struct GgufMmq2IQ1SJ16;
pub struct GgufMmq2IQ1SJ64;
pub struct GgufMmq2IQ1SJ128;
pub struct GgufMmq2Q2KJ16;
pub struct GgufMmq2Q2KJ64;
pub struct GgufMmq2Q2KJ128;

const MMQ2_PARAMS: &[Param] = &[
    // 名字逐字对 `.cu` 实例(`vx`/`vy`;2026-10-20 互证门修正)
    Param::t_in("vx", Dtype::U8, 2),
    Param::t_in("vy", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n"),
    Param::i32("m"),
    Param::i32("k"),
];

macro_rules! gguf_mmq2_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = MMQ2_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

/// **多矩阵一发**（`grid=(max_nty,1,n_mats)`；每张矩阵的 n/k/指针从设备表取）。
///
/// 槽序：`w_tab[**void], xq_tab[**void], out_tab[**half], n_tab[i32], k_tab[i32], m[i32]`
pub struct GgufMmq2MmQ8_0J8;
pub struct GgufMmq2MmQ5KJ8;
pub struct GgufMmq2MmQ6KJ8;

const MMQ2_MM_PARAMS: &[Param] = &[
    Param::t_in("w_tab", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::t_in("ids", Dtype::U32, 1),
    Param::t_in("bounds", Dtype::U32, 1),
    Param::i32("n_mats"),
    Param::i32("n"),
    Param::i32("m"),
    Param::i32("k"),
    Param::i32("ld_dst"),
];

macro_rules! gguf_mmq2_mm_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = MMQ2_MM_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_mmq2_mm_spec!(GgufMmq2MmQ8_0J8, crate::family::gguf::MMQ2_MM_Q8_0_J8);

/// **异构组批**（2026-12-13 W26）：同 (型,k) 同激活、n 各不相同（QSA q|k|v）。
///
/// 槽序：`w0..w3[U8], xq[U8], out[F16], n0..n3, off0..off3, m, k, n_mats`
pub struct GgufMmq2Grp4hQ8_0J8;
pub struct GgufMmq2Grp4hQ5KJ8;
pub struct GgufMmq2Grp4hQ6KJ8;

const MMQ2_GRP4H_PARAMS: &[Param] = &[
    Param::t_in("w0", Dtype::U8, 2),
    Param::t_in("w1", Dtype::U8, 2),
    Param::t_in("w2", Dtype::U8, 2),
    Param::t_in("w3", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n0"),
    Param::i32("n1"),
    Param::i32("n2"),
    Param::i32("n3"),
    Param::i32("off0"),
    Param::i32("off1"),
    Param::i32("off2"),
    Param::i32("off3"),
    Param::i32("m"),
    Param::i32("k"),
    Param::i32("n_mats"),
];

macro_rules! gguf_mmq2_grp4h_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = MMQ2_GRP4H_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}
gguf_mmq2_grp4h_spec!(GgufMmq2Grp4hQ8_0J8, crate::family::gguf::MMQ2_GRP4H_Q8_0_J8);
gguf_mmq2_grp4h_spec!(GgufMmq2Grp4hQ5KJ8, crate::family::gguf::MMQ2_GRP4H_Q5K_J8);
gguf_mmq2_grp4h_spec!(GgufMmq2Grp4hQ6KJ8, crate::family::gguf::MMQ2_GRP4H_Q6K_J8);

gguf_mmq2_mm_spec!(GgufMmq2MmQ5KJ8, crate::family::gguf::MMQ2_MM_Q5K_J8);
gguf_mmq2_mm_spec!(GgufMmq2MmQ6KJ8, crate::family::gguf::MMQ2_MM_Q6K_J8);

/// **同输入组批一发**（2026-12-13 W24）：N 张同 (型, n, k) 的矩阵读**同一份**
/// `xq`，输出写 arena `[N·m, n]` 的第 z 行段。
///
/// 槽序：`w0[U8], w1[U8], (w2, w3 : N=4), xq[U8], out[F16], n, m, k, ld_dst`
/// —— 与 `gguf_mmq2.cu::OWL_MMQ2_GRP_WRAP` 逐参对位（`op_tables` 机器互证）。
pub struct GgufMmq2Grp2Q8_0J8;
/// Strata PAIR MMVQ 照抄版（Q8_0,N=2,m=4；输出 F16 arena）
pub struct GgufMmq2Grp2Q8_0J8Mmvq;
pub struct GgufMmq2Grp2Q5KJ8;
pub struct GgufMmq2Grp2Q6KJ8;
pub struct GgufMmq2Grp4Q8_0J8;
pub struct GgufMmq2Grp4Q5KJ8;
pub struct GgufMmq2Grp4Q6KJ8;

const MMQ2_GRP2_PARAMS: &[Param] = &[
    Param::t_in("w0", Dtype::U8, 2),
    Param::t_in("w1", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n"),
    Param::i32("m"),
    Param::i32("k"),
    Param::i32("ld_dst"),
];

const MMQ2_GRP4_PARAMS: &[Param] = &[
    Param::t_in("w0", Dtype::U8, 2),
    Param::t_in("w1", Dtype::U8, 2),
    Param::t_in("w2", Dtype::U8, 2),
    Param::t_in("w3", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n"),
    Param::i32("m"),
    Param::i32("k"),
    Param::i32("ld_dst"),
];

macro_rules! gguf_mmq2_grp_spec {
    ($t:ty, $entry:expr, $params:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
            const PARAMS: &'static [Param] = $params;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_mmq2_grp_spec!(
    GgufMmq2Grp2Q8_0J8,
    crate::family::gguf::MMQ2_GRP2_Q8_0_J8,
    MMQ2_GRP2_PARAMS
);
#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufMmq2Grp2Q8_0J8Mmvq {
    const ENTRY: &'static str = crate::family::gguf::MMQ2_GRP2_Q8_0_J8_MMVQ;
    const SRC: &'static str = crate::family::gguf::MMVQ_PAIR_SRC;
    const PARAMS: &'static [Param] = MMQ2_GRP2_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
gguf_mmq2_grp_spec!(
    GgufMmq2Grp2Q5KJ8,
    crate::family::gguf::MMQ2_GRP2_Q5K_J8,
    MMQ2_GRP2_PARAMS
);
gguf_mmq2_grp_spec!(
    GgufMmq2Grp2Q6KJ8,
    crate::family::gguf::MMQ2_GRP2_Q6K_J8,
    MMQ2_GRP2_PARAMS
);
gguf_mmq2_grp_spec!(
    GgufMmq2Grp4Q8_0J8,
    crate::family::gguf::MMQ2_GRP4_Q8_0_J8,
    MMQ2_GRP4_PARAMS
);
gguf_mmq2_grp_spec!(
    GgufMmq2Grp4Q5KJ8,
    crate::family::gguf::MMQ2_GRP4_Q5K_J8,
    MMQ2_GRP4_PARAMS
);
gguf_mmq2_grp_spec!(
    GgufMmq2Grp4Q6KJ8,
    crate::family::gguf::MMQ2_GRP4_Q6K_J8,
    MMQ2_GRP4_PARAMS
);

gguf_mmq2_spec!(GgufMmq2Q8_0J64, crate::family::gguf::MMQ2_Q8_0_J64);
gguf_mmq2_spec!(GgufMmq2Q8_0J128, crate::family::gguf::MMQ2_Q8_0_J128);
gguf_mmq2_spec!(GgufMmq2Q4KJ64, crate::family::gguf::MMQ2_Q4K_J64);
gguf_mmq2_spec!(GgufMmq2Q4KJ128, crate::family::gguf::MMQ2_Q4K_J128);
gguf_mmq2_spec!(GgufMmq2Q5KJ64, crate::family::gguf::MMQ2_Q5K_J64);
gguf_mmq2_spec!(GgufMmq2Q5KJ128, crate::family::gguf::MMQ2_Q5K_J128);
gguf_mmq2_spec!(GgufMmq2Q6KJ64, crate::family::gguf::MMQ2_Q6K_J64);
gguf_mmq2_spec!(GgufMmq2Q6KJ128, crate::family::gguf::MMQ2_Q6K_J128);
gguf_mmq2_spec!(GgufMmq2Iq4XsJ64, crate::family::gguf::MMQ2_IQ4XS_J64);
gguf_mmq2_spec!(GgufMmq2Iq4XsJ128, crate::family::gguf::MMQ2_IQ4XS_J128);
gguf_mmq2_spec!(GgufMmq2Iq4XsJ256, crate::family::gguf::MMQ2_IQ4XS_J256);
gguf_mmq2_spec!(GgufMmq2IQ2XSJ256, crate::family::gguf::MMQ2_IQ2XS_J256);
gguf_mmq2_spec!(GgufMmq2IQ2SJ256, crate::family::gguf::MMQ2_IQ2S_J256);
gguf_mmq2_spec!(GgufMmq2Q3KJ256, crate::family::gguf::MMQ2_Q3K_J256);
gguf_mmq2_spec!(GgufMmq2Iq3XxsJ256, crate::family::gguf::MMQ2_IQ3XXS_J256);
gguf_mmq2_spec!(GgufMmq2Iq3SJ256, crate::family::gguf::MMQ2_IQ3S_J256);
gguf_mmq2_spec!(GgufMmq2Iq3SJ64, crate::family::gguf::MMQ2_IQ3S_J64);
gguf_mmq2_spec!(GgufMmq2Iq3SJ128, crate::family::gguf::MMQ2_IQ3S_J128);
gguf_mmq2_spec!(GgufMmq2Iq3XxsJ64, crate::family::gguf::MMQ2_IQ3XXS_J64);
gguf_mmq2_spec!(GgufMmq2Iq3XxsJ128, crate::family::gguf::MMQ2_IQ3XXS_J128);
gguf_mmq2_spec!(GgufMmq2Q8_0J16, crate::family::gguf::MMQ2_Q8_0_J16);
gguf_mmq2_spec!(GgufMmq2Q4KJ16, crate::family::gguf::MMQ2_Q4K_J16);
gguf_mmq2_spec!(GgufMmq2Q5KJ16, crate::family::gguf::MMQ2_Q5K_J16);
gguf_mmq2_spec!(GgufMmq2Q6KJ16, crate::family::gguf::MMQ2_Q6K_J16);
gguf_mmq2_spec!(GgufMmq2IQ4XSJ16, crate::family::gguf::MMQ2_IQ4XS_J16);
gguf_mmq2_spec!(GgufMmq2IQ3SJ16, crate::family::gguf::MMQ2_IQ3S_J16);
gguf_mmq2_spec!(GgufMmq2IQ3XXSJ16, crate::family::gguf::MMQ2_IQ3XXS_J16);

gguf_mmq2_spec!(GgufMmq2Q8_0J8, crate::family::gguf::MMQ2_Q8_0_J8);
gguf_mmq2_spec!(GgufMmq2Q8_0J8Dual, crate::family::gguf::MMQ2_Q8_0_J8_DUAL);
const MMQ2_Q5K_PAIR_PARAMS: &[Param] = &[
    Param::t_in("vw1", Dtype::U8, 2),
    Param::t_in("vw2", Dtype::U8, 2),
    Param::t_in("vy", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n1"),
    Param::i32("n2"),
    Param::i32("m"),
    Param::i32("k"),
];
#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufMmq2Q5KPairLd {
    const ENTRY: &'static str = crate::family::gguf::MMQ2_Q5K_J8_PAIR_LD;
    const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
    const PARAMS: &'static [Param] = MMQ2_Q5K_PAIR_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

const MMVQ_PAIR_PARAMS: &[Param] = &[
    Param::t_in("w1", Dtype::U8, 2),
    Param::t_in("w2", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("y1", Dtype::F32, 0),
    Param::t_out("y2", Dtype::F32, 0),
    Param::i32("n_in"),
    Param::i32("n_out"),
];

#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufQ8_0PairM4F32 {
    const ENTRY: &'static str = "owl_gguf_q8_0_pair_m4_f32";
    const SRC: &'static str = crate::family::gguf::MMVQ_PAIR_SRC;
    const PARAMS: &'static [Param] = MMVQ_PAIR_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
const MMQ2_GRP2_Q8_0_DUAL_PARAMS: &[Param] = &[
    Param::t_in("w0", Dtype::U8, 2),
    Param::t_in("w1", Dtype::U8, 2),
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n"),
    Param::i32("m"),
    Param::i32("k"),
    Param::i32("ld_dst"),
];
#[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
impl KernelSpec for GgufMmq2Grp2Q8_0J8Dual {
    const ENTRY: &'static str = crate::family::gguf::MMQ2_GRP2_Q8_0_J8_DUAL;
    const SRC: &'static str = crate::family::gguf::MMQ2_SRC;
    const PARAMS: &'static [Param] = MMQ2_GRP2_Q8_0_DUAL_PARAMS;
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}
gguf_mmq2_spec!(GgufMmq2Q4KJ8, crate::family::gguf::MMQ2_Q4K_J8);
gguf_mmq2_spec!(GgufMmq2Q5KJ8, crate::family::gguf::MMQ2_Q5K_J8);
gguf_mmq2_spec!(GgufMmq2Q6KJ8, crate::family::gguf::MMQ2_Q6K_J8);
gguf_mmq2_spec!(GgufMmq2IQ4XSJ8, crate::family::gguf::MMQ2_IQ4XS_J8);
gguf_mmq2_spec!(GgufMmq2IQ3SJ8, crate::family::gguf::MMQ2_IQ3S_J8);
gguf_mmq2_spec!(GgufMmq2IQ3XXSJ8, crate::family::gguf::MMQ2_IQ3XXS_J8);
gguf_mmq2_spec!(GgufMmq2Q3KJ8, crate::family::gguf::MMQ2_Q3K_J8);
gguf_mmq2_spec!(GgufMmq2IQ2SJ8, crate::family::gguf::MMQ2_IQ2S_J8);
gguf_mmq2_spec!(GgufMmq2IQ2XSJ8, crate::family::gguf::MMQ2_IQ2XS_J8);
gguf_mmq2_spec!(GgufMmq2IQ2XXSJ8, crate::family::gguf::MMQ2_IQ2XXS_J8);
gguf_mmq2_spec!(GgufMmq2Q3KJ16, crate::family::gguf::MMQ2_Q3K_J16);
gguf_mmq2_spec!(GgufMmq2IQ2SJ16, crate::family::gguf::MMQ2_IQ2S_J16);
gguf_mmq2_spec!(GgufMmq2IQ2XSJ16, crate::family::gguf::MMQ2_IQ2XS_J16);
gguf_mmq2_spec!(GgufMmq2Q3KJ64, crate::family::gguf::MMQ2_Q3K_J64);
gguf_mmq2_spec!(GgufMmq2Q3KJ128, crate::family::gguf::MMQ2_Q3K_J128);
gguf_mmq2_spec!(GgufMmq2IQ2SJ64, crate::family::gguf::MMQ2_IQ2S_J64);
gguf_mmq2_spec!(GgufMmq2IQ2SJ128, crate::family::gguf::MMQ2_IQ2S_J128);
gguf_mmq2_spec!(GgufMmq2IQ2XSJ64, crate::family::gguf::MMQ2_IQ2XS_J64);
gguf_mmq2_spec!(GgufMmq2IQ2XSJ128, crate::family::gguf::MMQ2_IQ2XS_J128);
gguf_mmq2_spec!(GgufMmq2IQ2XXSJ16, crate::family::gguf::MMQ2_IQ2XXS_J16);
gguf_mmq2_spec!(GgufMmq2IQ2XXSJ64, crate::family::gguf::MMQ2_IQ2XXS_J64);
gguf_mmq2_spec!(GgufMmq2IQ2XXSJ128, crate::family::gguf::MMQ2_IQ2XXS_J128);
gguf_mmq2_spec!(GgufMmq2IQ1SJ16, crate::family::gguf::MMQ2_IQ1S_J16);
gguf_mmq2_spec!(GgufMmq2IQ1SJ64, crate::family::gguf::MMQ2_IQ1S_J64);
gguf_mmq2_spec!(GgufMmq2IQ1SJ128, crate::family::gguf::MMQ2_IQ1S_J128);
gguf_mmq2_spec!(GgufMmq2Q2KJ16, crate::family::gguf::MMQ2_Q2K_J16);
gguf_mmq2_spec!(GgufMmq2Q2KJ64, crate::family::gguf::MMQ2_Q2K_J64);
gguf_mmq2_spec!(GgufMmq2Q2KJ128, crate::family::gguf::MMQ2_Q2K_J128);

// ---- **行窗解量化**(W-2d;dequant+cuBLAS 的喂料手)———————————————
//
// 槽序:`w[U8 块], out[F16], n0(i32), rows(i32), k(i32)`
// —— 输出块是**调用方给的 scratch**(`Op::CallDst` 的 dest,不分配)。

/// `owl_gguf_dequant_range_q8_0`
pub struct GgufRangeQ8_0;
/// 同上(Q4_K)
pub struct GgufRangeQ4K;
/// 同上(Q5_K)
pub struct GgufRangeQ5K;
/// 同上(Q6_K)
pub struct GgufRangeQ6K;

const RANGE_PARAMS: &[Param] = &[
    // 名字逐字对 `.cu` 实例(`w`,不是 `weights`;2026-10-20 互证门修正)
    Param::t_in("w", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("n0"),
    Param::i32("rows"),
    Param::i32("k"),
];

macro_rules! gguf_range_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::SMEM_SRC;
            const PARAMS: &'static [Param] = RANGE_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_range_spec!(GgufRangeQ8_0, crate::family::gguf::RANGE_Q8_0);
/// `owl_gguf_dequant_range_iq4nl` —— IQ4_NL 行窗解量化
pub struct GgufRangeIq4Nl;
/// 同上(IQ4_XS)
pub struct GgufRangeIq4Xs;
/// 同上(IQ3_XXS)
pub struct GgufRangeIq3Xxs;
/// 同上(IQ3_S)
pub struct GgufRangeIq3S;
/// 行窗解量化(Q2_K)
pub struct GgufRangeQ2K;
/// 行窗解量化(Q3_K)
pub struct GgufRangeQ3K;
/// 行窗解量化(IQ2_XXS)
pub struct GgufRangeIq2Xxs;
/// 行窗解量化(IQ2_XS)
pub struct GgufRangeIq2Xs;
/// 行窗解量化(IQ2_S)
pub struct GgufRangeIq2S;
/// 行窗解量化(IQ1_S)
pub struct GgufRangeIq1S;

gguf_range_spec!(GgufRangeQ4K, crate::family::gguf::RANGE_Q4K);
gguf_range_spec!(GgufRangeQ5K, crate::family::gguf::RANGE_Q5K);
gguf_range_spec!(GgufRangeQ6K, crate::family::gguf::RANGE_Q6K);
gguf_range_spec!(GgufRangeIq4Nl, crate::family::gguf::RANGE_IQ4NL);
gguf_range_spec!(GgufRangeIq4Xs, crate::family::gguf::RANGE_IQ4XS);
gguf_range_spec!(GgufRangeIq3Xxs, crate::family::gguf::RANGE_IQ3XXS);
gguf_range_spec!(GgufRangeIq3S, crate::family::gguf::RANGE_IQ3S);
gguf_range_spec!(GgufRangeQ2K, crate::family::gguf::RANGE_Q2K);
gguf_range_spec!(GgufRangeQ3K, crate::family::gguf::RANGE_Q3K);
gguf_range_spec!(GgufRangeIq2Xxs, crate::family::gguf::RANGE_Iq2Xxs);
gguf_range_spec!(GgufRangeIq2Xs, crate::family::gguf::RANGE_Iq2Xs);
gguf_range_spec!(GgufRangeIq2S, crate::family::gguf::RANGE_Iq2S);
gguf_range_spec!(GgufRangeIq1S, crate::family::gguf::RANGE_Iq1S);

// ---- **内维列序 gather**(W-2e;`ssm_out` tiled → grouped)------------------------
//
// 槽序与 `.cu` 实例同形:`x[F16,2], tbl[U32,1], out[F16,2], rows, k`
// (表 = 32 元素块序表;`out[.., 32·i] = x[.., 32·tbl[i]]`)

/// `owl_gather_cols_f16`
pub struct GgufGatherCols;

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufGatherCols {
    const ENTRY: &'static str = crate::family::gguf::GATHER_COLS_F16;
    const SRC: &'static str = crate::family::gguf::SMEM_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_in("tbl", Dtype::U32, 1),
        Param::t_out("out", Dtype::F16, 0),
        Param::i32("rows"),
        Param::i32("k"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

// ---- **官方 MMQ**(W-2c;tensor-core prefill)———————————————
//
// 槽序 = 适配 TU `gguf_mmq.cu` 的形参序(6 参:3 张量 + 3 标量);几何由
// `family::gguf::mmq_geom` 按上游 ampere 档 `{x=4, y=32, nwarps=4}` 算。

/// `owl_gguf_mmq_q8_0`(llama.cpp `mul_mat_q<Q8_0>`)
pub struct GgufMmqQ8_0;
/// 同上(Q4_K)
pub struct GgufMmqQ4K;
/// 同上(Q5_K)
pub struct GgufMmqQ5K;
/// 同上(Q6_K)
pub struct GgufMmqQ6K;

const MMQ_PARAMS: &[Param] = &[
    Param::t_in("weights", Dtype::U8, 2),
    // 激活 q8_1(36B 块;**上游同代布局**,本仓 `GgufQuantAct*` 已产)
    Param::t_in("xq", Dtype::U8, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("k"),
    Param::i32("n"),
    Param::i32("m"),
];

macro_rules! gguf_mmq_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::MMQ_SRC;
            const PARAMS: &'static [Param] = MMQ_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_mmq_spec!(GgufMmqQ8_0, crate::family::gguf::MMQ_Q8_0);
gguf_mmq_spec!(GgufMmqQ4K, crate::family::gguf::MMQ_Q4K);
gguf_mmq_spec!(GgufMmqQ5K, crate::family::gguf::MMQ_Q5K);
gguf_mmq_spec!(GgufMmqQ6K, crate::family::gguf::MMQ_Q6K);

// ---- **smem 复用臂(W-2b;prefill 的算术杠杆)** ————————————————
//
// 与 MMVQ/复用臂**不同槽序**:本臂吃**原始 f16 激活**(不经 q8_1)——
// 少一发量化核,且比 q8_1 更准;权重仍是 GGUF 块字节。

/// `owl_gguf_gemm_smem_q8_0` —— smem 复用 GEMM(Q8_0)
pub struct GgufSmemQ8_0;
/// 同上(Q4_K)
pub struct GgufSmemQ4K;
/// 同上(Q5_K)
pub struct GgufSmemQ5K;
/// 同上(Q6_K)
pub struct GgufSmemQ6K;

/// smem 臂槽序(与 `gguf_smem.cu` 实例行逐参对位)
const SMEM_PARAMS: &[Param] = &[
    Param::t_in("weights", Dtype::U8, 2),
    Param::t_in("x", Dtype::F16, 2),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("m"),
    Param::i32("n"),
    Param::i32("k"),
    Param::i32("out_off"),
    Param::i32("out_ld"),
];

macro_rules! gguf_smem_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::SMEM_SRC;
            const PARAMS: &'static [Param] = SMEM_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_smem_spec!(GgufSmemQ8_0, crate::family::gguf::GEMM_SMEM_Q8_0);
gguf_smem_spec!(GgufSmemQ4K, crate::family::gguf::GEMM_SMEM_Q4K);
gguf_smem_spec!(GgufSmemQ5K, crate::family::gguf::GEMM_SMEM_Q5K);
gguf_smem_spec!(GgufSmemQ6K, crate::family::gguf::GEMM_SMEM_Q6K);

// ---- **复用臂(W-2;prefill)** ————————————————————————————————
//
// 与 MMVQ **同槽序**(`GEMM_PARAMS` 逐字相同)—— 两者是同一语义动作的两种
// 调度:MMVQ = 每 (行, token) 读一遍权重;复用臂 = 一行权重算 `TILE_MT` 个
// token。故声明面只差 `ENTRY`/`SRC`/`PARAMS` 之外的几何。

/// `owl_gguf_gemm_tile_q8_0` —— 权重复用 GEMM(Q8_0;W-2 prefill 臂)
pub struct GgufTileQ8_0;
/// 同上(Q4_K)
pub struct GgufTileQ4K;
/// 同上(Q5_K)
pub struct GgufTileQ5K;
/// 同上(Q6_K)
pub struct GgufTileQ6K;
/// 同上(`q2k`)
pub struct GgufTileQ2K;
/// 同上(`q3k`)
pub struct GgufTileQ3K;
/// 同上(`iq1s`)
pub struct GgufTileIQ1S;
/// 同上(`iq2xxs`)
pub struct GgufTileIQ2XXS;
/// 同上(`iq2xs`)
pub struct GgufTileIQ2XS;
/// 同上(`iq2s`)
pub struct GgufTileIQ2S;
/// 同上(`iq3xxs`)
pub struct GgufTileIQ3XXS;
/// 同上(`iq3s`)
pub struct GgufTileIQ3S;
/// 同上(`iq4nl`)
pub struct GgufTileIQ4NL;
/// 同上(`iq4xs`)
pub struct GgufTileIQ4XS;

macro_rules! gguf_tile_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::TILE_SRC;
            const PARAMS: &'static [Param] = GEMM_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_tile_spec!(GgufTileQ8_0, crate::family::gguf::GEMM_TILE_Q8_0);
gguf_tile_spec!(GgufTileQ4K, crate::family::gguf::GEMM_TILE_Q4K);
gguf_tile_spec!(GgufTileQ5K, crate::family::gguf::GEMM_TILE_Q5K);
gguf_tile_spec!(GgufTileQ6K, crate::family::gguf::GEMM_TILE_Q6K);
gguf_tile_spec!(GgufTileQ2K, crate::family::gguf::GEMM_TILE_Q2K);
gguf_tile_spec!(GgufTileQ3K, crate::family::gguf::GEMM_TILE_Q3K);
gguf_tile_spec!(GgufTileIQ1S, crate::family::gguf::GEMM_TILE_IQ1S);
gguf_tile_spec!(GgufTileIQ2XXS, crate::family::gguf::GEMM_TILE_IQ2XXS);
gguf_tile_spec!(GgufTileIQ2XS, crate::family::gguf::GEMM_TILE_IQ2XS);
gguf_tile_spec!(GgufTileIQ2S, crate::family::gguf::GEMM_TILE_IQ2S);
gguf_tile_spec!(GgufTileIQ3XXS, crate::family::gguf::GEMM_TILE_IQ3XXS);
gguf_tile_spec!(GgufTileIQ3S, crate::family::gguf::GEMM_TILE_IQ3S);
gguf_tile_spec!(GgufTileIQ4NL, crate::family::gguf::GEMM_TILE_IQ4NL);
gguf_tile_spec!(GgufTileIQ4XS, crate::family::gguf::GEMM_TILE_IQ4XS);

/// `owl_gguf_quant_act_f16` —— 激活 → q8_1 块(f16 入;MMVQ 喂料手)
pub struct GgufQuantActF16;
/// `owl_gguf_quant_act_bf16` —— 同上,bf16 入
pub struct GgufQuantActBf16;

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufQuantActF16 {
    const ENTRY: &'static str = crate::family::gguf::QUANT_ACT_F16;
    const SRC: &'static str = crate::family::gguf::QUANT_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        Param::t_out("xq", Dtype::U8, 2),
        Param::i32("kx"),
        Param::i32("kx_padded"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufQuantActBf16 {
    const ENTRY: &'static str = crate::family::gguf::QUANT_ACT_BF16;
    const SRC: &'static str = crate::family::gguf::QUANT_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::t_out("xq", Dtype::U8, 2),
        Param::i32("kx"),
        Param::i32("kx_padded"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

/// **专家 MMA 档**（2026-12-13 W3）：`owl_gguf_expert_mmq_iq4xs`。
///
/// 内核 = `vendor2` 的 `mul_mat_q` **MoE 分支**（`ids_dst` + `expert_bounds`）：
/// 每专家精确行区间 + 权重槽基址 + 输出散射，`grid=(rows/I, m_pad/J, slots)`。
pub struct GgufExpertMmqIq4Xs;
/// 同上（Q4_K）
pub struct GgufExpertMmqQ4K;
/// 列内循环版（P7；J=72 档，est ≤ 72 时用）
pub struct GgufExpertMmqJtIq4XsJ72;
/// 同上（Q4_K）
pub struct GgufExpertMmqJtQ4KJ72;
/// **多 J 分档版**（P8；核内按专家行数选 72/136/208）（IQ4_XS）
pub struct GgufExpertMmqJtbIq4Xs;
/// 同上（Q4_K）
pub struct GgufExpertMmqJtbQ4K;
/// **列内循环版**（P7；J=208，`grid=(rows/I,1,slots)`）
pub struct GgufExpertMmqJtIq4Xs;
/// 同上（Q4_K）
pub struct GgufExpertMmqJtQ4K;
/// 试验档（J=208；P5b）
pub struct GgufExpertMmqIq4XsJ208;
/// 同上（Q4_K）
pub struct GgufExpertMmqQ4KJ208;
/// 中 count 档（J=72；P5b）
pub struct GgufExpertMmqIq4XsJ72;
/// 同上（Q4_K）
pub struct GgufExpertMmqQ4KJ72;
/// 大 count 档（J=136；P5b）
pub struct GgufExpertMmqIq4XsJ136;
/// 同上（Q4_K）
pub struct GgufExpertMmqQ4KJ136;

const EXPERT_MMQ_PARAMS: &[Param] = &[
    // 槽 bank：逐槽整块（与 MMVQ 专家核同布局）
    Param::t_in("vx", Dtype::U8, 2),
    // MMQ 激活：`[k/128][m_pad]`，由 `owl_mmq2_quant_q8_1_{d4,ds4}` 产出
    Param::t_in("vy", Dtype::U8, 2),
    // 每槽 dispatch 行区间（int32 前缀和）
    Param::t_in("bounds", Dtype::U32, 1),
    // dispatch 行 → 输出行（本仓 = 恒等）
    Param::t_in("ids", Dtype::U32, 1),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("slots"),
    Param::i32("rows"),
    Param::i32("k"),
    Param::i32("m_pad"),
];

macro_rules! gguf_expert_mmq_jt_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm", "phase.prefill")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_MMQ_JT_SRC;
            const PARAMS: &'static [Param] = EXPERT_MMQ_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

macro_rules! gguf_expert_mmq_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm", "phase.prefill")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_MMQ_SRC;
            const PARAMS: &'static [Param] = EXPERT_MMQ_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

macro_rules! gguf_expert_mmq_jtb_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.gemm", "phase.prefill")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::EXPERT_MMQ_JTB_SRC;
            const PARAMS: &'static [Param] = EXPERT_MMQ_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

gguf_expert_mmq_spec!(GgufExpertMmqIq4Xs, crate::family::gguf::EXPERT_MMQ_IQ4XS);
gguf_expert_mmq_spec!(GgufExpertMmqQ4K, crate::family::gguf::EXPERT_MMQ_Q4K);
gguf_expert_mmq_jt_spec!(
    GgufExpertMmqJtIq4XsJ72,
    crate::family::gguf::EXPERT_MMQ_JT_IQ4XS_J72
);
gguf_expert_mmq_jt_spec!(
    GgufExpertMmqJtQ4KJ72,
    crate::family::gguf::EXPERT_MMQ_JT_Q4K_J72
);
gguf_expert_mmq_jt_spec!(
    GgufExpertMmqJtIq4Xs,
    crate::family::gguf::EXPERT_MMQ_JT_IQ4XS
);
gguf_expert_mmq_jt_spec!(GgufExpertMmqJtQ4K, crate::family::gguf::EXPERT_MMQ_JT_Q4K);
gguf_expert_mmq_jtb_spec!(
    GgufExpertMmqJtbIq4Xs,
    crate::family::gguf::EXPERT_MMQ_JTB_IQ4XS
);
gguf_expert_mmq_jtb_spec!(GgufExpertMmqJtbQ4K, crate::family::gguf::EXPERT_MMQ_JTB_Q4K);
gguf_expert_mmq_spec!(
    GgufExpertMmqIq4XsJ208,
    crate::family::gguf::EXPERT_MMQ_IQ4XS_J208
);
gguf_expert_mmq_spec!(
    GgufExpertMmqQ4KJ208,
    crate::family::gguf::EXPERT_MMQ_Q4K_J208
);
gguf_expert_mmq_spec!(
    GgufExpertMmqIq4XsJ72,
    crate::family::gguf::EXPERT_MMQ_IQ4XS_J72
);
gguf_expert_mmq_spec!(GgufExpertMmqQ4KJ72, crate::family::gguf::EXPERT_MMQ_Q4K_J72);
gguf_expert_mmq_spec!(
    GgufExpertMmqIq4XsJ136,
    crate::family::gguf::EXPERT_MMQ_IQ4XS_J136
);
gguf_expert_mmq_spec!(
    GgufExpertMmqQ4KJ136,
    crate::family::gguf::EXPERT_MMQ_Q4K_J136
);

pub static GEMM_Q8_0: KernelMeta = meta_of::<GgufGemmQ8_0>();
pub static GEMM_Q8_0_SCALE_SILU: KernelMeta = meta_of::<GgufGemmQ8_0ScaleSilu>();
pub static GEMM_Q8_0_SCALE_SILU_KS2: KernelMeta = meta_of::<GgufGemmQ8_0ScaleSiluKs2>();
pub static GEMM_Q4K: KernelMeta = meta_of::<GgufGemmQ4K>();
pub static GEMM_Q5K: KernelMeta = meta_of::<GgufGemmQ5K>();
pub static GEMM_Q6K: KernelMeta = meta_of::<GgufGemmQ6K>();
pub static GEMM_IQ4NL: KernelMeta = meta_of::<GgufGemmIq4Nl>();
pub static GEMM_IQ4XS: KernelMeta = meta_of::<GgufGemmIq4Xs>();
pub static GEMM_IQ3XXS: KernelMeta = meta_of::<GgufGemmIq3Xxs>();
pub static GEMM_IQ3S: KernelMeta = meta_of::<GgufGemmIq3S>();
pub static GEMM_Q2K: KernelMeta = meta_of::<GgufGemmQ2K>();
pub static GEMM_Q3K: KernelMeta = meta_of::<GgufGemmQ3K>();
pub static GEMM_IQ2XXS: KernelMeta = meta_of::<GgufGemmIq2Xxs>();
pub static GEMM_IQ2XS: KernelMeta = meta_of::<GgufGemmIq2Xs>();
pub static GEMM_IQ2S: KernelMeta = meta_of::<GgufGemmIq2S>();
pub static GEMM_IQ1S: KernelMeta = meta_of::<GgufGemmIq1S>();
// **专家 GEMM**（槽间接 MMVQ；2026-12-13）：Qwen4 routed expert
pub static EXPERT_GEMM_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmIq4Xs>();
pub static EXPERT_GEMM_Q4K: KernelMeta = meta_of::<GgufExpertGemmQ4K>();
pub static EXPERT_GEMM_ENTRY_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmEntryIq4Xs>();
pub static EXPERT_GEMM_ENTRY_Q4K: KernelMeta = meta_of::<GgufExpertGemmEntryQ4K>();
// dispatch 序 per-entry 档（2026-12-13 W1）：生产 decode 档
pub static EXPERT_GEMM_DISP_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmDispIq4Xs>();
pub static EXPERT_GEMM_DISP_Q4K: KernelMeta = meta_of::<GgufExpertGemmDispQ4K>();
pub static EXPERT_GEMM_Q5K: KernelMeta = meta_of::<GgufExpertGemmQ5K>();
pub static EXPERT_GEMM_ENTRY_Q5K: KernelMeta = meta_of::<GgufExpertGemmEntryQ5K>();
pub static EXPERT_GEMM_DISP_Q5K: KernelMeta = meta_of::<GgufExpertGemmDispQ5K>();
pub static EXPERT_GEMM_Q6K: KernelMeta = meta_of::<GgufExpertGemmQ6K>();
pub static EXPERT_GEMM_ENTRY_Q6K: KernelMeta = meta_of::<GgufExpertGemmEntryQ6K>();
pub static EXPERT_GEMM_DISP_Q6K: KernelMeta = meta_of::<GgufExpertGemmDispQ6K>();
/// **gate|up 一发**（2026-12-13 W23 = §40.3-B）
pub static EXPERT_GU_DISP_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmGuDispIq4Xs>();
pub static EXPERT_GU_DISP_Q4K: KernelMeta = meta_of::<GgufExpertGemmGuDispQ4K>();
pub static EXPERT_GU_DISP_Q5K: KernelMeta = meta_of::<GgufExpertGemmGuDispQ5K>();
pub static EXPERT_GU_DISP_Q6K: KernelMeta = meta_of::<GgufExpertGemmGuDispQ6K>();
pub static EXPERT_GU_ENTRY_IQ4XS: KernelMeta = meta_of::<GgufExpertGemmGuEntryIq4Xs>();
pub static EXPERT_GU_ENTRY_Q4K: KernelMeta = meta_of::<GgufExpertGemmGuEntryQ4K>();
pub static EXPERT_GU_ENTRY_Q5K: KernelMeta = meta_of::<GgufExpertGemmGuEntryQ5K>();
pub static EXPERT_GU_ENTRY_Q6K: KernelMeta = meta_of::<GgufExpertGemmGuEntryQ6K>();

// 专家 MMA 档（2026-12-13 W3）
pub static EXPERT_MMQ_IQ4XS: KernelMeta = meta_of::<GgufExpertMmqIq4Xs>();
pub static EXPERT_MMQ_Q4K: KernelMeta = meta_of::<GgufExpertMmqQ4K>();
pub static EXPERT_MMQ_JT_IQ4XS_J72: KernelMeta = meta_of::<GgufExpertMmqJtIq4XsJ72>();
pub static EXPERT_MMQ_JT_Q4K_J72: KernelMeta = meta_of::<GgufExpertMmqJtQ4KJ72>();
pub static EXPERT_MMQ_JT_IQ4XS: KernelMeta = meta_of::<GgufExpertMmqJtIq4Xs>();
pub static EXPERT_MMQ_JT_Q4K: KernelMeta = meta_of::<GgufExpertMmqJtQ4K>();
/// **多 J 分档版**（P8；2026-12-13 W14）
pub static EXPERT_MMQ_JTB_IQ4XS: KernelMeta = meta_of::<GgufExpertMmqJtbIq4Xs>();
pub static EXPERT_MMQ_JTB_Q4K: KernelMeta = meta_of::<GgufExpertMmqJtbQ4K>();
pub static EXPERT_MMQ_IQ4XS_J208: KernelMeta = meta_of::<GgufExpertMmqIq4XsJ208>();
pub static EXPERT_MMQ_Q4K_J208: KernelMeta = meta_of::<GgufExpertMmqQ4KJ208>();
pub static EXPERT_MMQ_IQ4XS_J72: KernelMeta = meta_of::<GgufExpertMmqIq4XsJ72>();
pub static EXPERT_MMQ_Q4K_J72: KernelMeta = meta_of::<GgufExpertMmqQ4KJ72>();
pub static EXPERT_MMQ_IQ4XS_J136: KernelMeta = meta_of::<GgufExpertMmqIq4XsJ136>();
pub static EXPERT_MMQ_Q4K_J136: KernelMeta = meta_of::<GgufExpertMmqQ4KJ136>();

pub static QUANT_ACT_F16: KernelMeta = meta_of::<GgufQuantActF16>();
pub static QUANT_ACT_BF16: KernelMeta = meta_of::<GgufQuantActBf16>();

// ---------------------------------------------------------------------------
// **激活量化的 tiled 变体**(v-head 列序;设计 §11.4 落点 A2)
//
// 为什么要它:GGUF 转换器把 `ssm_out` 的内维(v-head 轴)写成 ggml **tiled** 序
// (`conversion/qwen.py::_reorder_v_heads`),而 owl 的 GDN 核产出 **grouped** 序。
// 该置换**跨量化块**(`hv = 128` < `QK_K = 256`)⇒ 权重字节不可逆 ⇒ 在激活侧
// 做**等价置换**。落点选在本族(而非独立 gather 算子):量化核已在逐元素读
// 激活、按 32 元素块写 q8_1 —— 把“读哪个块”换成查表,零额外发射零额外趟数。
//
// 与“先 gather 再量化”**逐位等价**:置换单元 = 32 元素块,块内容不变 ⇒
// 量化(块内 max/和)不变。表 = U32[kx/32],由 host 侧 `transform::vhead_q8_blocks`
// 单一公式生成,以常驻显存形态由权重槽供给(`blk.N.ssm_out.perm` 虚拟键)。
// ---------------------------------------------------------------------------

/// `owl_gguf_quant_act_f16_tiled` —— 激活 → q8_1(f16 入;**按块表取源块**)
pub struct GgufQuantActF16Tiled;
/// 同上,bf16 入
pub struct GgufQuantActBf16Tiled;

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufQuantActF16Tiled {
    const ENTRY: &'static str = crate::family::gguf::QUANT_ACT_F16_TILED;
    const SRC: &'static str = crate::family::gguf::QUANT_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::F16, 2),
        // 块序表(`kx / 32` 项;源侧虚拟键生成、常驻显存)
        Param::t_in("tbl", Dtype::U32, 1),
        Param::t_out("xq", Dtype::U8, 2),
        Param::i32("kx"),
        Param::i32("kx_padded"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

#[kernel_tags("dom.gguf", "quant.gguf", "role.elem")]
impl KernelSpec for GgufQuantActBf16Tiled {
    const ENTRY: &'static str = crate::family::gguf::QUANT_ACT_BF16_TILED;
    const SRC: &'static str = crate::family::gguf::QUANT_SRC;
    const PARAMS: &'static [Param] = &[
        Param::t_in("x", Dtype::BF16, 2),
        Param::t_in("tbl", Dtype::U32, 1),
        Param::t_out("xq", Dtype::U8, 2),
        Param::i32("kx"),
        Param::i32("kx_padded"),
    ];
    const LAWS: &'static [Law] = &[Law::OutputFinite];
    const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
    const DETERMINISM: Determinism = Determinism::Deterministic;
}

pub static QUANT_ACT_F16_TILED: KernelMeta = meta_of::<GgufQuantActF16Tiled>();
pub static QUANT_ACT_BF16_TILED: KernelMeta = meta_of::<GgufQuantActBf16Tiled>();

// ---------------------------------------------------------------------------
// 行解量化(查表臂;`token_embd` 是量化表 —— 设计 §四 L3 / §11.5 ②)
//
// 槽序 = `.cu` 实例行形参序: `w[U8 块] , ids[F32] , out[F16] , k , rows , vocab`
// 几何 = `family::gguf::rows_geom`(`grid = (tokens, k/qk)`、`block = (该型块线程数)`)
// -----------------------------------------------------------------------------

/// `owl_gguf_dequant_rows_q4k` —— 量化表行解量化(Q4_K)
pub struct GgufRowsQ4K;
/// `owl_gguf_dequant_rows_q5k` —— 同上(Q5_K)
pub struct GgufRowsQ5K;
/// `owl_gguf_dequant_rows_q6k` —— 同上(Q6_K)
pub struct GgufRowsQ6K;

/// 行解量化公共参数表(三型同形;名字逐字对 `.cu` 实例行)
const ROWS_PARAMS: &[Param] = &[
    // 量化表(块字节;行 = 词表项)
    Param::t_in("w", Dtype::U8, 2),
    // 词表 id(f32 承载设备侧索引 —— 与 `owl_embed_*` 同约定)
    Param::t_in("ids", Dtype::F32, 0),
    Param::t_out("out", Dtype::F16, 0),
    Param::i32("k"),
    Param::i32("rows"),
    Param::i32("vocab"),
];

macro_rules! gguf_rows_spec {
    ($t:ty, $entry:expr) => {
        #[kernel_tags("dom.gguf", "quant.gguf", "role.elem", "phase.load")]
        impl KernelSpec for $t {
            const ENTRY: &'static str = $entry;
            const SRC: &'static str = crate::family::gguf::ROWS_SRC;
            const PARAMS: &'static [Param] = ROWS_PARAMS;
            const LAWS: &'static [Law] = &[Law::OutputFinite];
            const CAPTURE: CaptureEvidence = CaptureEvidence::NoHostWork;
            const DETERMINISM: Determinism = Determinism::Deterministic;
        }
    };
}

/// `owl_gguf_dequant_rows_iq4nl` —— IQ4_NL 查表臂
pub struct GgufRowsIq4Nl;
/// 同上(IQ4_XS)
pub struct GgufRowsIq4Xs;
/// 同上(IQ3_XXS)
pub struct GgufRowsIq3Xxs;
/// 同上(IQ3_S)
pub struct GgufRowsIq3S;
/// 行解量化(Q2_K)
pub struct GgufRowsQ2K;
/// 行解量化(Q3_K)
pub struct GgufRowsQ3K;
/// 行解量化(IQ2_XXS)
pub struct GgufRowsIq2Xxs;
/// 行解量化(IQ2_XS)
pub struct GgufRowsIq2Xs;
/// 行解量化(IQ2_S)
pub struct GgufRowsIq2S;
/// 行解量化(IQ1_S)
pub struct GgufRowsIq1S;

gguf_rows_spec!(GgufRowsQ4K, crate::family::gguf::ROWS_Q4K);
gguf_rows_spec!(GgufRowsQ5K, crate::family::gguf::ROWS_Q5K);
gguf_rows_spec!(GgufRowsQ6K, crate::family::gguf::ROWS_Q6K);
gguf_rows_spec!(GgufRowsIq4Nl, crate::family::gguf::ROWS_IQ4NL);
gguf_rows_spec!(GgufRowsIq4Xs, crate::family::gguf::ROWS_IQ4XS);
gguf_rows_spec!(GgufRowsIq3Xxs, crate::family::gguf::ROWS_IQ3XXS);
gguf_rows_spec!(GgufRowsIq3S, crate::family::gguf::ROWS_IQ3S);
gguf_rows_spec!(GgufRowsQ2K, crate::family::gguf::ROWS_Q2K);
gguf_rows_spec!(GgufRowsQ3K, crate::family::gguf::ROWS_Q3K);
gguf_rows_spec!(GgufRowsIq2Xxs, crate::family::gguf::ROWS_Iq2Xxs);
gguf_rows_spec!(GgufRowsIq2Xs, crate::family::gguf::ROWS_Iq2Xs);
gguf_rows_spec!(GgufRowsIq2S, crate::family::gguf::ROWS_Iq2S);
gguf_rows_spec!(GgufRowsIq1S, crate::family::gguf::ROWS_Iq1S);

pub static ROWS_Q4K: KernelMeta = meta_of::<GgufRowsQ4K>();
pub static ROWS_Q5K: KernelMeta = meta_of::<GgufRowsQ5K>();
pub static ROWS_Q6K: KernelMeta = meta_of::<GgufRowsQ6K>();
pub static ROWS_IQ4NL: KernelMeta = meta_of::<GgufRowsIq4Nl>();
pub static ROWS_IQ4XS: KernelMeta = meta_of::<GgufRowsIq4Xs>();
pub static ROWS_IQ3XXS: KernelMeta = meta_of::<GgufRowsIq3Xxs>();
pub static ROWS_IQ3S: KernelMeta = meta_of::<GgufRowsIq3S>();
pub static ROWS_Q2K: KernelMeta = meta_of::<GgufRowsQ2K>();
pub static ROWS_Q3K: KernelMeta = meta_of::<GgufRowsQ3K>();
pub static ROWS_IQ2XXS: KernelMeta = meta_of::<GgufRowsIq2Xxs>();
pub static ROWS_IQ2XS: KernelMeta = meta_of::<GgufRowsIq2Xs>();
pub static ROWS_IQ2S: KernelMeta = meta_of::<GgufRowsIq2S>();
pub static ROWS_IQ1S: KernelMeta = meta_of::<GgufRowsIq1S>();

// ---- 复用臂(W-2):四个 prefill 入口的元数据表项 ----
pub static TILE_Q8_0: KernelMeta = meta_of::<GgufTileQ8_0>();
pub static TILE_Q4K: KernelMeta = meta_of::<GgufTileQ4K>();
pub static TILE_Q5K: KernelMeta = meta_of::<GgufTileQ5K>();
pub static TILE_Q6K: KernelMeta = meta_of::<GgufTileQ6K>();
pub static TILE_Q2K: KernelMeta = meta_of::<GgufTileQ2K>();
pub static TILE_Q3K: KernelMeta = meta_of::<GgufTileQ3K>();
pub static TILE_IQ1S: KernelMeta = meta_of::<GgufTileIQ1S>();
pub static TILE_IQ2XXS: KernelMeta = meta_of::<GgufTileIQ2XXS>();
pub static TILE_IQ2XS: KernelMeta = meta_of::<GgufTileIQ2XS>();
pub static TILE_IQ2S: KernelMeta = meta_of::<GgufTileIQ2S>();
pub static TILE_IQ3XXS: KernelMeta = meta_of::<GgufTileIQ3XXS>();
pub static TILE_IQ3S: KernelMeta = meta_of::<GgufTileIQ3S>();
pub static TILE_IQ4NL: KernelMeta = meta_of::<GgufTileIQ4NL>();
pub static TILE_IQ4XS: KernelMeta = meta_of::<GgufTileIQ4XS>();

// ---- 行窗解量化的元数据表项 ----
pub static RANGE_Q8_0: KernelMeta = meta_of::<GgufRangeQ8_0>();
pub static RANGE_Q4K: KernelMeta = meta_of::<GgufRangeQ4K>();
pub static RANGE_Q5K: KernelMeta = meta_of::<GgufRangeQ5K>();
pub static RANGE_Q6K: KernelMeta = meta_of::<GgufRangeQ6K>();
pub static RANGE_IQ4NL: KernelMeta = meta_of::<GgufRangeIq4Nl>();
pub static RANGE_IQ4XS: KernelMeta = meta_of::<GgufRangeIq4Xs>();
pub static RANGE_IQ3XXS: KernelMeta = meta_of::<GgufRangeIq3Xxs>();
pub static RANGE_IQ3S: KernelMeta = meta_of::<GgufRangeIq3S>();
pub static RANGE_Q2K: KernelMeta = meta_of::<GgufRangeQ2K>();
pub static RANGE_Q3K: KernelMeta = meta_of::<GgufRangeQ3K>();
pub static RANGE_IQ2XXS: KernelMeta = meta_of::<GgufRangeIq2Xxs>();
pub static RANGE_IQ2XS: KernelMeta = meta_of::<GgufRangeIq2Xs>();
pub static RANGE_IQ2S: KernelMeta = meta_of::<GgufRangeIq2S>();
pub static RANGE_IQ1S: KernelMeta = meta_of::<GgufRangeIq1S>();

// ---- 内维列序 gather 的元数据表项(W-2e)----
pub static GATHER_COLS_F16: KernelMeta = meta_of::<GgufGatherCols>();

// ---- head 版 int8-MMA MMQ 的元数据表项(W-2f)----
pub static MMQ2_QUANT_DS4: KernelMeta = meta_of::<GgufMmq2QuantDs4>();
pub static MMQ2_QUANT_D4: KernelMeta = meta_of::<GgufMmq2QuantD4>();
pub static MMQ2_QUANT_D4_TILED: KernelMeta = meta_of::<GgufMmq2QuantD4Tiled>();
pub static MMQ2_QUANT_DS4_BF16: KernelMeta = meta_of::<GgufMmq2QuantDs4Bf16>();
pub static MMQ2_QUANT_D4_BF16: KernelMeta = meta_of::<GgufMmq2QuantD4Bf16>();
pub static SILU_MUL_QUANT_MMQ2_D4: KernelMeta = meta_of::<GgufSiluMulQuantD4>();
pub static MMQ2_Q8_0_J64: KernelMeta = meta_of::<GgufMmq2Q8_0J64>();
pub static MMQ2_Q8_0_J128: KernelMeta = meta_of::<GgufMmq2Q8_0J128>();
pub static MMQ2_Q4K_J64: KernelMeta = meta_of::<GgufMmq2Q4KJ64>();
pub static MMQ2_Q4K_J128: KernelMeta = meta_of::<GgufMmq2Q4KJ128>();
pub static MMQ2_Q5K_J64: KernelMeta = meta_of::<GgufMmq2Q5KJ64>();
pub static MMQ2_Q5K_J128: KernelMeta = meta_of::<GgufMmq2Q5KJ128>();
pub static MMQ2_Q6K_J64: KernelMeta = meta_of::<GgufMmq2Q6KJ64>();
pub static MMQ2_Q6K_J128: KernelMeta = meta_of::<GgufMmq2Q6KJ128>();
pub static MMQ2_IQ4XS_J64: KernelMeta = meta_of::<GgufMmq2Iq4XsJ64>();
pub static MMQ2_IQ4XS_J128: KernelMeta = meta_of::<GgufMmq2Iq4XsJ128>();
pub static MMQ2_IQ4XS_J256: KernelMeta = meta_of::<GgufMmq2Iq4XsJ256>();
pub static MMQ2_IQ2XS_J256: KernelMeta = meta_of::<GgufMmq2IQ2XSJ256>();
pub static MMQ2_IQ2S_J256: KernelMeta = meta_of::<GgufMmq2IQ2SJ256>();
pub static MMQ2_Q3K_J256: KernelMeta = meta_of::<GgufMmq2Q3KJ256>();
pub static MMQ2_IQ3XXS_J256: KernelMeta = meta_of::<GgufMmq2Iq3XxsJ256>();
pub static MMQ2_IQ3S_J256: KernelMeta = meta_of::<GgufMmq2Iq3SJ256>();
pub static MMQ2_IQ3S_J64: KernelMeta = meta_of::<GgufMmq2Iq3SJ64>();
pub static MMQ2_IQ3S_J128: KernelMeta = meta_of::<GgufMmq2Iq3SJ128>();
pub static MMQ2_IQ3XXS_J64: KernelMeta = meta_of::<GgufMmq2Iq3XxsJ64>();
pub static MMQ2_IQ3XXS_J128: KernelMeta = meta_of::<GgufMmq2Iq3XxsJ128>();
pub static MMQ2_Q8_0_J16: KernelMeta = meta_of::<GgufMmq2Q8_0J16>();
pub static MMQ2_Q4K_J16: KernelMeta = meta_of::<GgufMmq2Q4KJ16>();
pub static MMQ2_Q5K_J16: KernelMeta = meta_of::<GgufMmq2Q5KJ16>();
pub static MMQ2_Q6K_J16: KernelMeta = meta_of::<GgufMmq2Q6KJ16>();
pub static MMQ2_IQ4XS_J16: KernelMeta = meta_of::<GgufMmq2IQ4XSJ16>();
pub static MMQ2_IQ3S_J16: KernelMeta = meta_of::<GgufMmq2IQ3SJ16>();
pub static MMQ2_IQ3XXS_J16: KernelMeta = meta_of::<GgufMmq2IQ3XXSJ16>();
pub static MMQ2_Q3K_J16: KernelMeta = meta_of::<GgufMmq2Q3KJ16>();
pub static MMQ2_IQ2S_J16: KernelMeta = meta_of::<GgufMmq2IQ2SJ16>();
pub static MMQ2_IQ2XS_J16: KernelMeta = meta_of::<GgufMmq2IQ2XSJ16>();
// **多矩阵一发**（W22）：三个 J8 型 + 参数面探针
pub static MMQ2_MM_Q8_0_J8: KernelMeta = meta_of::<GgufMmq2MmQ8_0J8>();
pub static MMQ2_MM_Q5K_J8: KernelMeta = meta_of::<GgufMmq2MmQ5KJ8>();
pub static MMQ2_MM_Q6K_J8: KernelMeta = meta_of::<GgufMmq2MmQ6KJ8>();
// **同输入组批一发**（W24）：N=2/4 × 三型
pub static MMQ2_GRP2_Q8_0_J8: KernelMeta = meta_of::<GgufMmq2Grp2Q8_0J8>();
pub static MMQ2_GRP2_Q8_0_J8_MMVQ: KernelMeta = meta_of::<GgufMmq2Grp2Q8_0J8Mmvq>();
pub static MMQ2_GRP2_Q5K_J8: KernelMeta = meta_of::<GgufMmq2Grp2Q5KJ8>();
pub static MMQ2_GRP2_Q6K_J8: KernelMeta = meta_of::<GgufMmq2Grp2Q6KJ8>();
pub static MMQ2_GRP4_Q8_0_J8: KernelMeta = meta_of::<GgufMmq2Grp4Q8_0J8>();
pub static MMQ2_GRP4_Q5K_J8: KernelMeta = meta_of::<GgufMmq2Grp4Q5KJ8>();
pub static MMQ2_GRP4_Q6K_J8: KernelMeta = meta_of::<GgufMmq2Grp4Q6KJ8>();
// **异构组批**（W26）
pub static MMQ2_GRP4H_Q8_0_J8: KernelMeta = meta_of::<GgufMmq2Grp4hQ8_0J8>();
pub static MMQ2_GRP4H_Q5K_J8: KernelMeta = meta_of::<GgufMmq2Grp4hQ5KJ8>();
pub static MMQ2_GRP4H_Q6K_J8: KernelMeta = meta_of::<GgufMmq2Grp4hQ6KJ8>();
pub static MMQ2_Q8_0_J8: KernelMeta = meta_of::<GgufMmq2Q8_0J8>();
pub static MMQ2_Q8_0_J8_DUAL: KernelMeta = meta_of::<GgufMmq2Q8_0J8Dual>();
pub static MMQ2_GRP2_Q8_0_J8_DUAL: KernelMeta = meta_of::<GgufMmq2Grp2Q8_0J8Dual>();
pub static MMQ2_Q5K_PAIR_LD: KernelMeta = meta_of::<GgufMmq2Q5KPairLd>();
pub static MMVQ_PAIR_M4_F32: KernelMeta = meta_of::<GgufQ8_0PairM4F32>();
pub static MMQ2_Q4K_J8: KernelMeta = meta_of::<GgufMmq2Q4KJ8>();
pub static MMQ2_Q5K_J8: KernelMeta = meta_of::<GgufMmq2Q5KJ8>();
pub static MMQ2_Q6K_J8: KernelMeta = meta_of::<GgufMmq2Q6KJ8>();
pub static MMQ2_IQ4XS_J8: KernelMeta = meta_of::<GgufMmq2IQ4XSJ8>();
pub static MMQ2_IQ3S_J8: KernelMeta = meta_of::<GgufMmq2IQ3SJ8>();
pub static MMQ2_IQ3XXS_J8: KernelMeta = meta_of::<GgufMmq2IQ3XXSJ8>();
pub static MMQ2_Q3K_J8: KernelMeta = meta_of::<GgufMmq2Q3KJ8>();
pub static MMQ2_IQ2S_J8: KernelMeta = meta_of::<GgufMmq2IQ2SJ8>();
pub static MMQ2_IQ2XS_J8: KernelMeta = meta_of::<GgufMmq2IQ2XSJ8>();
pub static MMQ2_IQ2XXS_J8: KernelMeta = meta_of::<GgufMmq2IQ2XXSJ8>();
pub static MMQ2_Q3K_J64: KernelMeta = meta_of::<GgufMmq2Q3KJ64>();
pub static MMQ2_Q3K_J128: KernelMeta = meta_of::<GgufMmq2Q3KJ128>();
pub static MMQ2_IQ2S_J64: KernelMeta = meta_of::<GgufMmq2IQ2SJ64>();
pub static MMQ2_IQ2S_J128: KernelMeta = meta_of::<GgufMmq2IQ2SJ128>();
pub static MMQ2_IQ2XS_J64: KernelMeta = meta_of::<GgufMmq2IQ2XSJ64>();
pub static MMQ2_IQ2XS_J128: KernelMeta = meta_of::<GgufMmq2IQ2XSJ128>();
pub static MMQ2_IQ2XXS_J16: KernelMeta = meta_of::<GgufMmq2IQ2XXSJ16>();
pub static MMQ2_IQ2XXS_J64: KernelMeta = meta_of::<GgufMmq2IQ2XXSJ64>();
pub static MMQ2_IQ2XXS_J128: KernelMeta = meta_of::<GgufMmq2IQ2XXSJ128>();
pub static MMQ2_IQ1S_J16: KernelMeta = meta_of::<GgufMmq2IQ1SJ16>();
pub static MMQ2_IQ1S_J64: KernelMeta = meta_of::<GgufMmq2IQ1SJ64>();
pub static MMQ2_IQ1S_J128: KernelMeta = meta_of::<GgufMmq2IQ1SJ128>();
pub static MMQ2_Q2K_J16: KernelMeta = meta_of::<GgufMmq2Q2KJ16>();
pub static MMQ2_Q2K_J64: KernelMeta = meta_of::<GgufMmq2Q2KJ64>();
pub static MMQ2_Q2K_J128: KernelMeta = meta_of::<GgufMmq2Q2KJ128>();

// ---- MMQ 的元数据表项 ----
pub static MMQ_Q8_0: KernelMeta = meta_of::<GgufMmqQ8_0>();
pub static MMQ_Q4K: KernelMeta = meta_of::<GgufMmqQ4K>();
pub static MMQ_Q5K: KernelMeta = meta_of::<GgufMmqQ5K>();
pub static MMQ_Q6K: KernelMeta = meta_of::<GgufMmqQ6K>();

// ---- smem 复用臂的元数据表项 ----
pub static SMEM_Q8_0: KernelMeta = meta_of::<GgufSmemQ8_0>();
pub static SMEM_Q4K: KernelMeta = meta_of::<GgufSmemQ4K>();
pub static SMEM_Q5K: KernelMeta = meta_of::<GgufSmemQ5K>();
pub static SMEM_Q6K: KernelMeta = meta_of::<GgufSmemQ6K>();
