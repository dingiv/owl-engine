// 符号名按 `GEMM_<格式>` 保留格式原名(与 .cu 的 `owl_gguf_gemm_iq1s` 逐字对应;
// 改大小写会切断与核符号的肉眼可比性)⇒ 显式豁免,而非改名。
#![allow(non_upper_case_globals)]
//! GGUF 量化型族(**格式词汇 + 块几何 + 内核码唯一映射**;2026-10-19 gguf 轮)。
//!
//! 三件事一个住址(**设计 H3:禁裸 int 路由**):
//!
//! 1. **格式词汇** [`GgmlTy`] —— 判别值 = GGUF 文件头里的 `ggml_type` 编码,
//!    权威源 = llama.cpp `enum ggml_type`;
//! 2. **块几何** [`GgmlTy::block`] = (每块元素数, 每块字节数)—— 解析器算张量
//!    字节数与行跨度的**唯一依据**;数值逐条对 `llama.cpp/gguf-py` 的
//!    `GGML_QUANT_SIZES`(见本文件 `tests`,改表必须连测试一起改);
//! 3. **内核码** [`GgmlTy::kernel_code`] ↔ `GgmlTy` 的**双射** ——
//!    `cu/gguf/gguf_gemm.cu` 的 `quant_type` 分派、`ops/gguf.rs` 的准入声明、
//!    装载侧的"能不能跑"判定,全部引用本表,**不许第二份**。
//!
//! **零门零依赖**(族身份面;`family/mod.rs` 纪律:声明面零门,FFI/封装面随
//! feature 门)。
//!
//! # 命名
//!
//! Rust 侧用驼峰(`Q4K`/`Iq4Xs`),`name()` 给回 **GGUF 官方拼法**
//! (`Q4_K`/`IQ4_XS`)—— 诊断/对拍/日志一律用后者(与 `gguf-py` 逐字可比)。

use crate::contract::Dtype;

/// `QK_K`:K-quant 超块元素数(固定 256)。**禁 `GGML_QKK_64` 变体** ——
/// 那会凭空多一倍模板实例,且 GGUF 分发件一律 256。
pub const QK_K: usize = 256;

/// 均匀块元素数(Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/IQ4_NL/MXFP4)
pub const QK_32: usize = 32;

/// ggml 张量型(**GGUF 格式词汇**;判别值 = 文件里的编码)。
///
/// 覆盖到"能解析、能被响亮拒"为止 —— **不求全部可跑**:可跑性由
/// [`GgmlTy::kernel_code`] 回答(设计:解析与执行能力分离,解析不因
/// 型未知而失败)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlTy {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
}

/// 全表(顺序 = 编码序;诊断/枚举用)
pub const ALL: &[GgmlTy] = &[
    GgmlTy::F32,
    GgmlTy::F16,
    GgmlTy::Q4_0,
    GgmlTy::Q4_1,
    GgmlTy::Q5_0,
    GgmlTy::Q5_1,
    GgmlTy::Q8_0,
    GgmlTy::Q8_1,
    GgmlTy::Q2K,
    GgmlTy::Q3K,
    GgmlTy::Q4K,
    GgmlTy::Q5K,
    GgmlTy::Q6K,
    GgmlTy::Q8K,
    GgmlTy::Iq2Xxs,
    GgmlTy::Iq2Xs,
    GgmlTy::Iq3Xxs,
    GgmlTy::Iq1S,
    GgmlTy::Iq4Nl,
    GgmlTy::Iq3S,
    GgmlTy::Iq2S,
    GgmlTy::Iq4Xs,
    GgmlTy::I8,
    GgmlTy::I16,
    GgmlTy::I32,
    GgmlTy::I64,
    GgmlTy::F64,
    GgmlTy::Iq1M,
    GgmlTy::Bf16,
    GgmlTy::Tq1_0,
    GgmlTy::Tq2_0,
    GgmlTy::Mxfp4,
    GgmlTy::Nvfp4,
    GgmlTy::Q1_0,
    GgmlTy::Q2_0,
];

impl GgmlTy {
    /// 文件编码 → 词汇;未知编码 = `None`(**调用方响亮拒**,点名数字)
    pub fn from_code(code: u32) -> Option<Self> {
        ALL.iter().copied().find(|t| t.code() == code)
    }

    /// 词汇 → 文件编码
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// GGUF 官方拼法(诊断/对拍用;与 `gguf-py` 逐字可比)
    pub const fn name(self) -> &'static str {
        match self {
            GgmlTy::F32 => "F32",
            GgmlTy::F16 => "F16",
            GgmlTy::Q4_0 => "Q4_0",
            GgmlTy::Q4_1 => "Q4_1",
            GgmlTy::Q5_0 => "Q5_0",
            GgmlTy::Q5_1 => "Q5_1",
            GgmlTy::Q8_0 => "Q8_0",
            GgmlTy::Q8_1 => "Q8_1",
            GgmlTy::Q2K => "Q2_K",
            GgmlTy::Q3K => "Q3_K",
            GgmlTy::Q4K => "Q4_K",
            GgmlTy::Q5K => "Q5_K",
            GgmlTy::Q6K => "Q6_K",
            GgmlTy::Q8K => "Q8_K",
            GgmlTy::Iq2Xxs => "IQ2_XXS",
            GgmlTy::Iq2Xs => "IQ2_XS",
            GgmlTy::Iq3Xxs => "IQ3_XXS",
            GgmlTy::Iq1S => "IQ1_S",
            GgmlTy::Iq4Nl => "IQ4_NL",
            GgmlTy::Iq3S => "IQ3_S",
            GgmlTy::Iq2S => "IQ2_S",
            GgmlTy::Iq4Xs => "IQ4_XS",
            GgmlTy::I8 => "I8",
            GgmlTy::I16 => "I16",
            GgmlTy::I32 => "I32",
            GgmlTy::I64 => "I64",
            GgmlTy::F64 => "F64",
            GgmlTy::Iq1M => "IQ1_M",
            GgmlTy::Bf16 => "BF16",
            GgmlTy::Tq1_0 => "TQ1_0",
            GgmlTy::Tq2_0 => "TQ2_0",
            GgmlTy::Mxfp4 => "MXFP4",
            GgmlTy::Nvfp4 => "NVFP4",
            GgmlTy::Q1_0 => "Q1_0",
            GgmlTy::Q2_0 => "Q2_0",
        }
    }

    /// **块几何** = (每块元素数, 每块字节数)。
    ///
    /// 数值 = `gguf-py::GGML_QUANT_SIZES`(逐条;见 `tests::block_table_matches_gguf_py`)。
    /// 张量字节数 = `elems / block.0 * block.1`(元素数不整除块 = **调用方必须有为**,
    /// 本函数不兜)。
    pub const fn block(self) -> (usize, usize) {
        match self {
            // ---- 原生(逐元素)----
            GgmlTy::F32 => (1, 4),
            GgmlTy::F16 => (1, 2),
            GgmlTy::Bf16 => (1, 2),
            GgmlTy::F64 => (1, 8),
            GgmlTy::I8 => (1, 1),
            GgmlTy::I16 => (1, 2),
            GgmlTy::I32 => (1, 4),
            GgmlTy::I64 => (1, 8),
            // ---- 32 元素均匀块(scale ± min,或 4bit 索引)----
            GgmlTy::Q4_0 => (32, 2 + 16),
            GgmlTy::Q4_1 => (32, 2 + 2 + 16),
            GgmlTy::Q5_0 => (32, 2 + 4 + 16),
            GgmlTy::Q5_1 => (32, 2 + 2 + 4 + 16),
            GgmlTy::Q8_0 => (32, 2 + 32),
            GgmlTy::Q8_1 => (32, 4 + 4 + 32),
            GgmlTy::Iq4Nl => (32, 2 + 16),
            GgmlTy::Mxfp4 => (32, 1 + 16),
            // ---- 256 超块(K-quant:6bit scale/min;IQ:codebook 索引)----
            GgmlTy::Q2K => (QK_K, 2 + 2 + QK_K / 16 + QK_K / 4),
            GgmlTy::Q3K => (QK_K, 2 + QK_K / 4 + QK_K / 8 + 12),
            GgmlTy::Q4K => (QK_K, 2 + 2 + QK_K / 2 + 12),
            GgmlTy::Q5K => (QK_K, 2 + 2 + QK_K / 2 + QK_K / 8 + 12),
            GgmlTy::Q6K => (QK_K, 2 + QK_K / 2 + QK_K / 4 + QK_K / 16),
            GgmlTy::Q8K => (QK_K, 4 + QK_K + QK_K / 8),
            GgmlTy::Iq2Xxs => (QK_K, 2 + QK_K / 4),
            GgmlTy::Iq2Xs => (QK_K, 2 + QK_K / 4 + QK_K / 32),
            GgmlTy::Iq3Xxs => (QK_K, 2 + QK_K / 4 + QK_K / 8),
            GgmlTy::Iq1S => (QK_K, 2 + QK_K / 8 + QK_K / 16),
            GgmlTy::Iq3S => (QK_K, 2 + QK_K / 4 + QK_K / 8 + QK_K / 32 + 4),
            GgmlTy::Iq2S => (QK_K, 2 + QK_K / 4 + QK_K / 16),
            GgmlTy::Iq4Xs => (QK_K, 2 + 2 + QK_K / 2 + QK_K / 64),
            GgmlTy::Iq1M => (QK_K, QK_K / 8 + QK_K / 16 + QK_K / 32),
            GgmlTy::Tq1_0 => (QK_K, 2 + 4 * 13),
            GgmlTy::Tq2_0 => (QK_K, 2 + 64),
            // ---- 长尾(本仓无样本;几何仍如实登记,解析不因未知而崩)----
            GgmlTy::Nvfp4 => (64, 4 + 32),
            GgmlTy::Q1_0 => (128, 2 + 16),
            GgmlTy::Q2_0 => (64, 2 + 16),
        }
    }

    /// 原生(逐元素、无块结构) dtype —— 走 **元素装载路径**(f16 基线/cast 臂)。
    /// `None` = 量化块型(必须走 GGUF 内核族,禁元素路径)。
    pub const fn native_dtype(self) -> Option<Dtype> {
        match self {
            GgmlTy::F32 => Some(Dtype::F32),
            GgmlTy::F16 => Some(Dtype::F16),
            GgmlTy::Bf16 => Some(Dtype::BF16),
            _ => None,
        }
    }

    /// **M1 验收集**:有数值锚(本机存量模型 / 已下样本)的型。
    ///
    /// ⚠️ 与 [`Self::kernel_code`] 的区别:后者是"**代码**能跑",本项是
    /// "**我们有对拍证据**"。IQ 四型在两列都缺席的只有 `Iq4Xs`/`Iq3Xxs` 等
    /// (样本待下载;设计 §八 R3)⇒ 未在验收集的型**不得宣称支持**(本仓纪律:
    /// 无法验证 = 无法宣称)。
    pub const M1_VALIDATED: &'static [GgmlTy] = &[
        GgmlTy::F32,
        GgmlTy::F16,
        GgmlTy::Bf16,
        GgmlTy::Q8_0,
        GgmlTy::Q4K,
        GgmlTy::Q5K,
        GgmlTy::Q6K,
    ];
}

// ============================================================================
// §2 内核入口名(**唯一映射表**;H3:准入表与 driver 都引用这里)
// ============================================================================

/// 资产 id(`KernelSpec::SRC` 与 `load_aot` 同源)
pub const GEMM_SRC: &str = "cu/gguf/gguf_gemm.cu";
/// 激活量化源的资产 id
pub const QUANT_SRC: &str = "cu/gguf/gguf_quant.cu";

/// **专家 GEMM 资产 id**（2026-12-13；槽间接 MMVQ，Qwen4 GGUF 点火）
pub const EXPERT_GEMM_SRC: &str = "cu/gguf/gguf_expert.cu";
/// 专家 GEMM 入口（IQ4_XS；Qwen4 routed gate/up）
pub const EXPERT_GEMM_IQ4XS: &str = "owl_gguf_expert_gemm_iq4xs";
/// 专家 GEMM 入口（Q4_K；Qwen4 routed down）
pub const EXPERT_GEMM_Q4K: &str = "owl_gguf_expert_gemm_q4k";
/// **per-entry 专家 GEMM 入口**（decode 档：grid.y = entries）
pub const EXPERT_GEMM_ENTRY_IQ4XS: &str = "owl_gguf_expert_gemm_entry_iq4xs";
/// 同上（Q4_K）
pub const EXPERT_GEMM_ENTRY_Q4K: &str = "owl_gguf_expert_gemm_entry_q4k";
/// **entry→槽号 反查表**（`off[]` 前缀和 → `route[]`；2026-12-16 M5-g）：
/// 把 `disp` 档每 CTA 一次的二分收成一发 1 CTA。
pub const ROUTE_FROM_OFF: &str = "owl_gguf_expert_route_from_off";
/// **两行/流水档**（2026-12-16 M5-k）：一个 warp 同时算相邻两行（权重读 2× 连续）。
/// 只对**短行**（`row_bytes ≤ 576`）净赚：台子冷档 down(288 B/行) −8%、IQ4_XS@k512 −14%，
/// 长行（1088 B/行）+3%（回退单行档）。
pub const EXPERT_GEMM_ENTRY2_IQ4XS: &str = "owl_gguf_expert_gemm_entry2_iq4xs";
pub const EXPERT_GEMM_ENTRY2_Q4K: &str = "owl_gguf_expert_gemm_entry2_q4k";
pub const EXPERT_GEMM_ENTRY2_Q5K: &str = "owl_gguf_expert_gemm_entry2_q5k";
pub const EXPERT_GEMM_ENTRY2_Q6K: &str = "owl_gguf_expert_gemm_entry2_q6k";
/// 短行判据（字节）：`rows` 行宽 ≤ 它就值得一 warp 吃两行。
pub const EXPERT_ENTRY2_MAX_ROW_BYTES: usize = 576;
/// **dispatch 序 per-entry 专家 GEMM**（槽号由 `off[]` 二分得出，无需 route 张量）
pub const EXPERT_GEMM_DISP_IQ4XS: &str = "owl_gguf_expert_gemm_disp_iq4xs";
/// 同上（Q4_K）
pub const EXPERT_GEMM_DISP_Q4K: &str = "owl_gguf_expert_gemm_disp_q4k";
/// 专家 GEMM 入口（Q5_K；**Qwen4 MTP 块**的三件专家都是这一型）
pub const EXPERT_GEMM_Q5K: &str = "owl_gguf_expert_gemm_q5k";
/// per-entry 档（Q5_K）
pub const EXPERT_GEMM_ENTRY_Q5K: &str = "owl_gguf_expert_gemm_entry_q5k";
/// dispatch 序 per-entry 档（Q5_K）
pub const EXPERT_GEMM_DISP_Q5K: &str = "owl_gguf_expert_gemm_disp_q5k";
/// 专家 GEMM 入口（Q6_K；**草稿子集头**按单槽 bank 复用本族）
pub const EXPERT_GEMM_Q6K: &str = "owl_gguf_expert_gemm_q6k";
/// per-entry 档（Q6_K）
pub const EXPERT_GEMM_ENTRY_Q6K: &str = "owl_gguf_expert_gemm_entry_q6k";
/// dispatch 序 per-entry 档（Q6_K）
pub const EXPERT_GEMM_DISP_Q6K: &str = "owl_gguf_expert_gemm_disp_q6k";

// ---- **gate|up 一发（含 silu + 激活量化）**（2026-12-13 W23 = §40.3-B）----
//
// 一发 = gate 权重 + up 权重 + 同一份 q8_1 激活 → act 的 **q8_1**：
// 省掉 up 一发 + `silu_and_mul` 一发 + `quant_act` 一发（每层每步 4→1 发），
// 且两条权重流在同一 k 循环里交织（延迟互掩）。

/// gate|up 一发入口（IQ4_XS；Qwen4 routed gate/up 生产型）
pub const EXPERT_GU_DISP_IQ4XS: &str = "owl_gguf_expert_gemm_gu_disp_iq4xs";
/// 同上（Q4_K）
pub const EXPERT_GU_DISP_Q4K: &str = "owl_gguf_expert_gemm_gu_disp_q4k";
/// 同上（Q5_K；MTP 块）
pub const EXPERT_GU_DISP_Q5K: &str = "owl_gguf_expert_gemm_gu_disp_q5k";
/// 同上（Q6_K）
pub const EXPERT_GU_DISP_Q6K: &str = "owl_gguf_expert_gemm_gu_disp_q6k";
/// **gate|up 一发的 route 档**（2026-12-16 M5-i）：同一核体，槽号一次 load
/// （老 `_disp_` 档每 CTA 二分 `off[]`）。
pub const EXPERT_GU_ENTRY_IQ4XS: &str = "owl_gguf_expert_gemm_gu_entry_iq4xs";
pub const EXPERT_GU_ENTRY_Q4K: &str = "owl_gguf_expert_gemm_gu_entry_q4k";
pub const EXPERT_GU_ENTRY_Q5K: &str = "owl_gguf_expert_gemm_gu_entry_q5k";
pub const EXPERT_GU_ENTRY_Q6K: &str = "owl_gguf_expert_gemm_gu_entry_q6k";

/// **gate|up 一发的发射几何**（唯一产地；`.cu` 头注 = 同一契约）：
/// `grid = (rows/32, entries)`、`block = (32, 8)` ——
/// 一个 CTA 覆盖**恰好 32 行**（= 一个 q8_1 块）以完成块内 max/sum 归约。
///
/// `rows % 32 != 0` 是本档的硬约束（模型侧有门 ⇒ 不整除就回四发路）。
pub const GU_WARPS: u32 = 8;
/// q8_1 块的元素数（= CTA 覆盖的行数；与 `QK8_1` 同值，不随型变）
pub const GU_BLOCK_ROWS: usize = 32;

/// gate|up 一发的几何（picker 用；纯函数，零设备）
pub const fn expert_gu_geom(entries: usize, rows: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = (rows as u32).div_ceil(GU_BLOCK_ROWS as u32);
    let mut gx = gx;
    if gx == 0 {
        gx = 1;
    }
    let mut gy = entries as u32;
    if gy == 0 {
        gy = 1;
    }
    ((gx, gy, 1), (32, GU_WARPS, 1))
}

/// **专家 MMA 档资产 id**（2026-12-13 W3；`mul_mat_q` 的 MoE 分支，见 P5）
pub const EXPERT_MMQ_SRC: &str = "cu/gguf/gguf_expert_mmq.cu";
/// 列内循环版资产 id（P7）
pub const EXPERT_MMQ_JT_SRC: &str = "cu/gguf/gguf_expert_mmq_jt.cu";
/// **多 J 分档版**资产 id（P8；2026-12-13 W14）
pub const EXPERT_MMQ_JTB_SRC: &str = "cu/gguf/gguf_expert_mmq_jtb.cu";
/// 多 J 分档版入口（IQ4_XS）
pub const EXPERT_MMQ_JTB_IQ4XS: &str = "owl_gguf_expert_mmq_jtb_iq4xs";
/// 多 J 分档版入口（Q4_K）
pub const EXPERT_MMQ_JTB_Q4K: &str = "owl_gguf_expert_mmq_jtb_q4k";
/// 多 J 分档的**最大档**（smem 按它取；见 `gguf_expert_mmq_jtb.cu` 头注）
pub const EXPERT_MMQ_JTB_J_MAX: usize = 208;
/// 专家 MMA 入口（IQ4_XS）
pub const EXPERT_MMQ_IQ4XS: &str = "owl_gguf_expert_mmq_iq4xs";
/// 专家 MMA 入口（Q4_K）
pub const EXPERT_MMQ_Q4K: &str = "owl_gguf_expert_mmq_q4k";
/// 专家 MMA 入口（IQ4_XS，J=136 档）
pub const EXPERT_MMQ_IQ4XS_J136: &str = "owl_gguf_expert_mmq_iq4xs_j136";
/// 列内循环版入口（P7；IQ4_XS，J=72）
pub const EXPERT_MMQ_JT_IQ4XS_J72: &str = "owl_gguf_expert_mmq_jt_iq4xs_j72";
/// 列内循环版入口（P7；Q4_K，J=72）
pub const EXPERT_MMQ_JT_Q4K_J72: &str = "owl_gguf_expert_mmq_jt_q4k_j72";
/// 专家 MMA **列内循环版**入口（P7；IQ4_XS，J=208）
pub const EXPERT_MMQ_JT_IQ4XS: &str = "owl_gguf_expert_mmq_jt_iq4xs";
/// 同上（Q4_K）
pub const EXPERT_MMQ_JT_Q4K: &str = "owl_gguf_expert_mmq_jt_q4k";
/// 专家 MMA 入口（Q4_K，J=136 档）
pub const EXPERT_MMQ_Q4K_J136: &str = "owl_gguf_expert_mmq_q4k_j136";
/// 专家 MMA 的 J（A 行 tile 宽）—— **必须是 P5 里 stream_k=false 的那一档**
pub const EXPERT_MMQ_J: usize = 48;
/// 专家 MMA 的 I（权重行 tile 宽；与 P5 配置行一致）
pub const EXPERT_MMQ_I: usize = 128;
/// 中 count 档的 J（P5b；表里空档）
pub const EXPERT_MMQ_J_MID: usize = 72;
/// 大 count 档的 J（P5b；表里空档）
pub const EXPERT_MMQ_J_LARGE: usize = 136;
/// 试验档 J=208（空档）
pub const EXPERT_MMQ_J_XL: usize = 208;
/// 试验档入口（IQ4_XS）
pub const EXPERT_MMQ_IQ4XS_J208: &str = "owl_gguf_expert_mmq_iq4xs_j208";
/// 试验档入口（Q4_K）
pub const EXPERT_MMQ_Q4K_J208: &str = "owl_gguf_expert_mmq_q4k_j208";

/// 中档入口（IQ4_XS）
pub const EXPERT_MMQ_IQ4XS_J72: &str = "owl_gguf_expert_mmq_iq4xs_j72";
/// 中档入口（Q4_K）
pub const EXPERT_MMQ_Q4K_J72: &str = "owl_gguf_expert_mmq_q4k_j72";

/// **按每专家行数估选 J**（2026-12-13 W3b，实测定档）。
///
/// 背景：`grid.y = ceil(m_pad/J)`，而每个专家实际只有
/// `est = entries/slots` 行 ⇒ 其余列全是**空 CTA**（每列 CTA 只做一次早退，
/// 但一发里这样的列有几十上百个，实测占整发时间的 **60~80%**）。
///
/// 台子/nsys 定谳（chunk ≤ 2048 ⇒ `est ≤ 64`）：
/// J=48 阶梯 → 925 ms、J=136 → 733 ms、**J=208 → 694 ms**（2048-token chunk）。
/// J 越大列数越少（空 CTA 越少），代价是单 tile 里没用的行变多（每次只有
/// `est` 行有效）—— 在本档的空 CTA 主导区里，前者压倒后者。
///
/// 所以：`est ≤ 208`（覆盖 chunk ≤ 2048·top_k 的全部生产形态）一律走 208；
/// 更大的 `est`（超长 chunk）才回落到 136 以免 tile 太肥。
pub const fn expert_mmq_j(entries: usize, slots: usize) -> usize {
    if slots == 0 {
        return EXPERT_MMQ_J_LARGE;
    }
    if entries / slots <= EXPERT_MMQ_J_XL {
        EXPERT_MMQ_J_XL
    } else {
        EXPERT_MMQ_J_LARGE
    }
}

/// **专家 MMA 的几何**：`grid = (ceil(rows/I), ceil(m_pad/J), slots)`、`block = (32,8)`。
///
/// `m_pad` = `expert_mmq_m_pad(entries, j)`（激活缓冲的行数）。
pub fn expert_mmq_geom(
    rows: usize,
    m_pad: usize,
    slots: usize,
    j: usize,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = rows.div_ceil(EXPERT_MMQ_I).max(1) as u32;
    let gy = m_pad.div_ceil(j.max(1)).max(1) as u32;
    ((gx, gy, slots.max(1) as u32), (32, 8, 1))
}

/// 专家 MMA 的适用判据（缺一回退 grouped 标量档）。
pub const fn expert_mmq_ok(ty: GgmlTy, rows: usize, k: usize) -> bool {
    matches!(ty, GgmlTy::Iq4Xs | GgmlTy::Q4K)
        && rows.is_multiple_of(EXPERT_MMQ_I)
        && k.is_multiple_of(MMQ2_QK)
}

/// **列内循环版（P7）的 J 选择**（2026-12-13 W7）。
///
/// P7 之后不再有空 CTA，于是"tile 里没用的行"重新成为主税：
/// 每专家实际 `est = entries/slots` 行，J 越大白算越多。
/// ⇒ `est ≤ 72` 走 **J=72**（chunk ≤ 2048 的生产形态 est=64 ⇒ waste 1.125×，
/// 对比 J=208 的 3.25×）；更大的 est 才用 208。
pub const fn expert_mmq_jt_j(entries: usize, slots: usize) -> usize {
    if slots == 0 {
        return EXPERT_MMQ_J_MID;
    }
    if entries / slots <= EXPERT_MMQ_J_MID {
        EXPERT_MMQ_J_MID
    } else {
        EXPERT_MMQ_J_XL
    }
}

/// 激活/输出缓冲的补齐行数（**比 `mmq2_xq_tokens` 多留一个 tile**）。
///
/// 为什么多一个 tile：每个专家只占 `off[z]..off[z+1]` 这一段，但核的最后一个
/// m-tile 会**整窗读 J 行**（`tile_y` 无条件装 J 行）⇒ 末端专家会读到
/// `off[z+1] + J - 1` 行。缓冲按 `ceil(entries/J)·J` 铺就会越界（实测
/// 512-token prefill 直接 CUDA 700）。多留一个 J 的余量即可，多出来的行
/// 由量化核写 0、输出行丢弃（`combine` 只读前 `entries` 行）。
pub const fn expert_mmq_m_pad(entries: usize, j: usize) -> usize {
    (entries.div_ceil(j) + 1) * j
}

/// GEMM 入口(q8_0)
pub const GEMM_Q8_0: &str = "owl_gguf_gemm_q8_0";
/// Q8_0 MMVQ + scale_silu epilogue（HC down；逐位同 GEMM→scale_silu）
pub const GEMM_Q8_0_SCALE_SILU: &str = "owl_gguf_gemm_q8_0_scale_silu";
/// Q8_0 MMVQ + scale_silu **CTA 内双 K 半段**（HC down verify 专用；block 32×8）
pub const GEMM_Q8_0_SCALE_SILU_KS2: &str = "owl_gguf_gemm_q8_0_scale_silu_ks2";
/// GEMM 入口(Q4_K)
pub const GEMM_Q4K: &str = "owl_gguf_gemm_q4k";
/// GEMM 入口(Q5_K)
pub const GEMM_Q5K: &str = "owl_gguf_gemm_q5k";
/// GEMM 入口(Q6_K)
pub const GEMM_Q6K: &str = "owl_gguf_gemm_q6k";
/// GEMM 入口(IQ4_NL;32 元素块 + 16 项码本)
pub const GEMM_IQ4NL: &str = "owl_gguf_gemm_iq4nl";
/// GEMM 入口(IQ4_XS;256 超块 + 码本 + 4bit 尺度)
pub const GEMM_IQ4XS: &str = "owl_gguf_gemm_iq4xs";
/// GEMM 入口(IQ3_XXS;256 超块 + 4×i8 码本 + 符号表)
pub const GEMM_IQ3XXS: &str = "owl_gguf_gemm_iq3xxs";
/// GEMM 入口(IQ3_S;256 超块 + 512 项码本)
pub const GEMM_IQ3S: &str = "owl_gguf_gemm_iq3s";
/// GEMM 入口(Q2_K;27B UD 档)
pub const GEMM_Q2K: &str = "owl_gguf_gemm_q2k";
/// GEMM 入口(Q3_K;27B UD 档)
pub const GEMM_Q3K: &str = "owl_gguf_gemm_q3k";
/// GEMM 入口(IQ2_XXS;27B UD 档)
pub const GEMM_Iq2Xxs: &str = "owl_gguf_gemm_iq2xxs";
/// GEMM 入口(IQ2_XS;27B UD 档)
pub const GEMM_Iq2Xs: &str = "owl_gguf_gemm_iq2xs";
/// GEMM 入口(IQ2_S;27B UD 档)
pub const GEMM_Iq2S: &str = "owl_gguf_gemm_iq2s";
/// GEMM 入口(IQ1_S;27B UD 档)
pub const GEMM_Iq1S: &str = "owl_gguf_gemm_iq1s";

/// 激活 → q8_1 入口(f16 入)
pub const QUANT_ACT_F16: &str = "owl_gguf_quant_act_f16";
/// 激活 → q8_1 入口(bf16 入)
pub const QUANT_ACT_BF16: &str = "owl_gguf_quant_act_bf16";
/// **行解量化**入口(Q4_K;查表臂 —— `token_embd` 是量化表)
pub const ROWS_Q4K: &str = "owl_gguf_dequant_rows_q4k";
/// 行解量化入口(Q5_K)
pub const ROWS_Q5K: &str = "owl_gguf_dequant_rows_q5k";
/// 行解量化入口(Q6_K)
pub const ROWS_Q6K: &str = "owl_gguf_dequant_rows_q6k";
/// 行解量化入口(IQ4_NL)
pub const ROWS_IQ4NL: &str = "owl_gguf_dequant_rows_iq4nl";
/// 行解量化入口(IQ4_XS)
pub const ROWS_IQ4XS: &str = "owl_gguf_dequant_rows_iq4xs";
/// 行解量化入口(IQ3_XXS)
pub const ROWS_IQ3XXS: &str = "owl_gguf_dequant_rows_iq3xxs";
/// 行解量化入口(IQ3_S)
pub const ROWS_IQ3S: &str = "owl_gguf_dequant_rows_iq3s";
/// 行解量化入口(Q2_K)
pub const ROWS_Q2K: &str = "owl_gguf_dequant_rows_q2k";
/// 行解量化入口(Q3_K)
pub const ROWS_Q3K: &str = "owl_gguf_dequant_rows_q3k";
/// 行解量化入口(IQ2_XXS)
pub const ROWS_Iq2Xxs: &str = "owl_gguf_dequant_rows_iq2xxs";
/// 行解量化入口(IQ2_XS)
pub const ROWS_Iq2Xs: &str = "owl_gguf_dequant_rows_iq2xs";
/// 行解量化入口(IQ2_S)
pub const ROWS_Iq2S: &str = "owl_gguf_dequant_rows_iq2s";
/// 行解量化入口(IQ1_S)
pub const ROWS_Iq1S: &str = "owl_gguf_dequant_rows_iq1s";

/// 行解量化的资产 id
pub const ROWS_SRC: &str = "cu/gguf/gguf_rows.cu";

/// **权重复用 GEMM(prefill 臂)入口名**(W-2;设计 §十六)
pub const GEMM_TILE_Q8_0: &str = "owl_gguf_gemm_tile_q8_0";
/// 同上(Q4_K)
pub const GEMM_TILE_Q4K: &str = "owl_gguf_gemm_tile_q4k";
/// 同上(Q5_K)
pub const GEMM_TILE_Q5K: &str = "owl_gguf_gemm_tile_q5k";
/// 同上(Q6_K)
pub const GEMM_TILE_Q6K: &str = "owl_gguf_gemm_tile_q6k";
/// 同上(`q2k`;2026-10-21 UD 混型档)
pub const GEMM_TILE_Q2K: &str = "owl_gguf_gemm_tile_q2k";
/// 同上(`q3k`;2026-10-21 UD 混型档)
pub const GEMM_TILE_Q3K: &str = "owl_gguf_gemm_tile_q3k";
/// 同上(`iq1s`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ1S: &str = "owl_gguf_gemm_tile_iq1s";
/// 同上(`iq2xxs`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ2XXS: &str = "owl_gguf_gemm_tile_iq2xxs";
/// 同上(`iq2xs`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ2XS: &str = "owl_gguf_gemm_tile_iq2xs";
/// 同上(`iq2s`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ2S: &str = "owl_gguf_gemm_tile_iq2s";
/// 同上(`iq3xxs`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ3XXS: &str = "owl_gguf_gemm_tile_iq3xxs";
/// 同上(`iq3s`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ3S: &str = "owl_gguf_gemm_tile_iq3s";
/// 同上(`iq4nl`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ4NL: &str = "owl_gguf_gemm_tile_iq4nl";
/// 同上(`iq4xs`;2026-10-21 UD 混型档)
pub const GEMM_TILE_IQ4XS: &str = "owl_gguf_gemm_tile_iq4xs";
/// 复用臂的资产 id
pub const TILE_SRC: &str = "cu/gguf/gguf_tile.cu";

/// **复用臂的 token 窗宽**(= `gguf_tile.cu` 的编译期 `OWL_GGUF_TILE_MT`)。
///
/// 同一事实两处落地(`.cu` 的 `#define` 与这里)⇒ `cu_sig` 面单测互锁
/// (`tile_mt_matches_cu`):改一处不改另一处 = 网格与核内循环错位(静默错值)。
pub const TILE_MT: usize = 16;

/// **激活侧列置换**入口(v-head 反重排;设计 §11.4)
pub const QUANT_ACT_F16_TILED: &str = "owl_gguf_quant_act_f16_tiled";
/// 同上,bf16 入
pub const QUANT_ACT_BF16_TILED: &str = "owl_gguf_quant_act_bf16_tiled";

// ---- **head 版 int8-MMA MMQ**(W-2f;设计 §二十二)----------------------------
//
// 与 §十八 的 `../vendor/mmq.cu`(2024-05 同代,dp4a)根本差别:本臂走
// `mma.sync.m16n8k16.s8`(sm80+ 的 int8 张量核)⇒ 同机实测 103 TFLOPS 等效
// (llama.cpp 同形状),且**零权重搬运**(不吃 dequant→f16)。
pub const MMQ2_SRC: &str = "cu/gguf/gguf_mmq2.cu";
/// Strata-style Q8_0 PAIR MMVQ 原型的 CUDA 源（bench-first，未接生产）
pub const MMVQ_PAIR_SRC: &str = "cu/gguf/gguf_mmvq_pair.cu";

/// 激活量化 f16 → `block_q8_1_mmq`(DS4 布局:Q4_K/Q5_K —— 要 sum 抵 min)
pub const MMQ2_QUANT_DS4: &str = "owl_mmq2_quant_q8_1_ds4";
/// 同上(D4 布局:Q8_0/Q6_K)
pub const MMQ2_QUANT_D4: &str = "owl_mmq2_quant_q8_1_d4";
/// 同上(D4 + 内维 32 元素块表 gather 折叠)
pub const MMQ2_QUANT_D4_TILED: &str = "owl_mmq2_quant_q8_1_d4_tiled";
/// **silu(gate)⊙up + q8_1_mmq D4 单发**（shared MLP 去 silu_and_mul + quant）
pub const MMQ2_SILU_MUL_QUANT_D4: &str = "owl_gguf_silu_mul_quant_mmq2_d4";

/// `owl_mmq2_q8_0_j64`(J = 每 CTA 的 token 窗)
pub const MMQ2_Q8_0_J64: &str = "owl_mmq2_q8_0_j64";
/// 同上(J=128)
pub const MMQ2_Q8_0_J128: &str = "owl_mmq2_q8_0_j128";
/// Q4_K / J=64
pub const MMQ2_Q4K_J64: &str = "owl_mmq2_q4k_j64";
/// Q4_K / J=128
pub const MMQ2_Q4K_J128: &str = "owl_mmq2_q4k_j128";
/// Q5_K / J=64
pub const MMQ2_Q5K_J64: &str = "owl_mmq2_q5k_j64";
/// Q5_K / J=128
pub const MMQ2_Q5K_J128: &str = "owl_mmq2_q5k_j128";
/// Q6_K / J=64
pub const MMQ2_Q6K_J64: &str = "owl_mmq2_q6k_j64";
/// Q6_K / J=128
pub const MMQ2_Q6K_J128: &str = "owl_mmq2_q6k_j128";
/// IQ4_XS / J=64(2026-10-20;REQ-GGUF-04 ⇒ prefill 的 int8-MMA 臂)
pub const MMQ2_IQ4XS_J64: &str = "owl_mmq2_iq4xs_j64";
/// IQ4_XS / J=128
pub const MMQ2_IQ4XS_J128: &str = "owl_mmq2_iq4xs_j128";
/// IQ4_XS / J=256（M2 原型；仅 m % 256 == 0）
pub const MMQ2_IQ4XS_J256: &str = "owl_mmq2_iq4xs_j256";
/// IQ3_S / J=64
pub const MMQ2_IQ3S_J64: &str = "owl_mmq2_iq3s_j64";
/// IQ3_S / J=128
pub const MMQ2_IQ3S_J128: &str = "owl_mmq2_iq3s_j128";
/// 同上（J=256；M2 原型，m % 256 == 0）
pub const MMQ2_IQ3S_J256: &str = "owl_mmq2_iq3s_j256";
/// IQ3_XXS / J=64
pub const MMQ2_IQ3XXS_J64: &str = "owl_mmq2_iq3xxs_j64";
/// IQ3_XXS / J=128
pub const MMQ2_IQ3XXS_J128: &str = "owl_mmq2_iq3xxs_j128";
/// 同上（J=256；M2 原型，m % 256 == 0）
pub const MMQ2_IQ3XXS_J256: &str = "owl_mmq2_iq3xxs_j256";

/// 每 CTA 的权重行数(**J=16 档 = 64**、其余 = 128;与 `mmq-config-ampere` 同源)。
///
/// 2026-10-21 P6:verify 是 m=8 ⇒ J=16 ⇒ `ntx = 1` ⇒ CTA 数 = `n/I` 只有 40–136,
/// 84 SM 的机器大片空闲(实测 40 CTA 时每 SM 10.2 GB/s ≈ 份额上限 ⇒ 加深流水
/// 无用,**只能铺开 SM**)。把 J=16 档 I 减半(配 128 线程 / 4 warp)⇒ tile 数×2、
/// SM 覆盖×2,仍是"一发一 tile"**无 fixup / 无工作区**。
/// 不变量:`I = rows_per_warp(16) × nwarps` ⇒ 128 线程时 64、256 线程时 128。
pub const fn mmq2_i(m: usize) -> usize {
    if mmq2_j(m) <= MMQ2_SMALL_J {
        64
    } else {
        128
    }
}
/// 每 CTA 线程数(与 I 联动;`nthreads = 2·I`)
pub const fn mmq2_threads(m: usize) -> usize {
    mmq2_i(m) * 2
}
/// 全宽档(J ≥ 64)的 I
pub const MMQ2_I: usize = 128;
/// J=16 小 m 档的 I(P6:减半 ⇒ tile 数 ×2、SM 覆盖 ×2;`nthreads = 128`)
///
/// ⚠️ **再减到 32 不行**(2026-10-21 实测):`nthreads = 64` / 2 warp 时某个型的
/// `load_tiles` 在 I < 64 上越界(起机 warmup 即 CUDA 700,报在随后的 FI 调用点)。
/// 64 = `rows_per_warp(16) × 4 warp`,是这条路的**下界**(本档机器上正好 80 tile
/// 铺 80 SM)。
pub const MMQ2_SMALL_I: usize = 64;
/// 全宽档的线程数
pub const MMQ2_THREADS: usize = 256;
/// 激活块:`block_q8_1_mmq` 字节数(16B 头 + 128 int8)
pub const MMQ2_Q8_1_BLOCK_BYTES: usize = 144;
/// 激活块覆盖的 k 宽(元素)
pub const MMQ2_QK: usize = 128;
/// smem 的 X 面字节(X tile:I × sram_stride × 4;四种型的 sram_stride 都是 76)
pub const MMQ2_SMEM_X: usize = MMQ2_I * 76 * 4;

/// J=256 入口（`m % 256 == 0` 时启用）。
pub const fn mmq2_entry_j256(ty: GgmlTy) -> Option<&'static str> {
    Some(match ty {
        GgmlTy::Iq4Xs => MMQ2_IQ4XS_J256,
        GgmlTy::Iq3S => MMQ2_IQ3S_J256,
        GgmlTy::Iq3Xxs => MMQ2_IQ3XXS_J256,
        GgmlTy::Q3K => MMQ2_Q3K_J256,
        GgmlTy::Iq2S => MMQ2_IQ2S_J256,
        GgmlTy::Iq2Xs => MMQ2_IQ2XS_J256,
        _ => return None,
    })
}

/// 型 → (量化入口, MMQ 入口 J64/J128);`None` = 本臂未移植
pub const fn mmq2_entry_for(ty: GgmlTy, m: usize) -> Option<&'static str> {
    let (e8, e16, e64, e128) = match ty {
        GgmlTy::Q8_0 => (MMQ2_Q8_0_J8, MMQ2_Q8_0_J16, MMQ2_Q8_0_J64, MMQ2_Q8_0_J128),
        GgmlTy::Q4K => (MMQ2_Q4K_J8, MMQ2_Q4K_J16, MMQ2_Q4K_J64, MMQ2_Q4K_J128),
        GgmlTy::Q5K => (MMQ2_Q5K_J8, MMQ2_Q5K_J16, MMQ2_Q5K_J64, MMQ2_Q5K_J128),
        GgmlTy::Q6K => (MMQ2_Q6K_J8, MMQ2_Q6K_J16, MMQ2_Q6K_J64, MMQ2_Q6K_J128),
        GgmlTy::Iq4Xs => (
            MMQ2_IQ4XS_J8,
            MMQ2_IQ4XS_J16,
            MMQ2_IQ4XS_J64,
            MMQ2_IQ4XS_J128,
        ),
        GgmlTy::Iq3S => (MMQ2_IQ3S_J8, MMQ2_IQ3S_J16, MMQ2_IQ3S_J64, MMQ2_IQ3S_J128),
        GgmlTy::Iq3Xxs => (
            MMQ2_IQ3XXS_J8,
            MMQ2_IQ3XXS_J16,
            MMQ2_IQ3XXS_J64,
            MMQ2_IQ3XXS_J128,
        ),
        // 2026-10-21 第二刀:**只挂 J=16**(小 m)。m > 16 仍回 tile ——
        // MMQ 的 ntx = ceil(m/J) 按 token 窗重读权重,prefill 侧本刀不动。
        // 2026-10-21 第二刀只挂 J=16;2026-10-27(worktree iq3-perf)补齐 J=64/128:
        // UD-IQ3_S 里这六型占 18.5% 字节,prefill(m=2048)落 tile 臂吃掉 16% 核时。
        GgmlTy::Q3K => (MMQ2_Q3K_J8, MMQ2_Q3K_J16, MMQ2_Q3K_J64, MMQ2_Q3K_J128),
        GgmlTy::Iq2S => (MMQ2_IQ2S_J8, MMQ2_IQ2S_J16, MMQ2_IQ2S_J64, MMQ2_IQ2S_J128),
        GgmlTy::Iq2Xs => (
            MMQ2_IQ2XS_J8,
            MMQ2_IQ2XS_J16,
            MMQ2_IQ2XS_J64,
            MMQ2_IQ2XS_J128,
        ),
        GgmlTy::Iq2Xxs => (
            MMQ2_IQ2XXS_J8,
            MMQ2_IQ2XXS_J16,
            MMQ2_IQ2XXS_J64,
            MMQ2_IQ2XXS_J128,
        ),
        // IQ1_S **暂不挂**(2026-10-27):它的激活布局必须是 DS4
        // (`mmq.cuh::mmq_get_q8_1_ds_layout`,与 Q4_K/Q5_K 同族;按 D4 喂会出 inf)。
        // 改成 DS4 后**引擎输出连贯**,但本仓现有的对拍门拿不到可信参考:
        // `gpu_gguf_mmq2_small_m` 的参考臂(MMVQ / dp4a MMQ)在该形状给出
        // inf/全零 ⇒ 无法建立数值等价。**无法验证 = 无法宣称**,留 tile 臂
        // (该型在 UD-IQ3_S 里 2 张 / 0.3% 字节,代价 <0.5% prefill)。
        // 下一步:用 dequant+cuBLAS(`RANGE_IQ1S`)当参考,或逐元素对拍 tile 臂。
        GgmlTy::Iq1S => {
            let _ = (MMQ2_IQ1S_J16, MMQ2_IQ1S_J64, MMQ2_IQ1S_J128);
            return None;
        }
        // Q2_K **不挂**(2026-10-27 定位):它的激活布局是 **D2S6**
        // (`mmq.cuh::mmq_get_q8_1_ds_layout`),而本适配层的量化手只有 D4/DS4
        // 两族 ⇒ 硬接出 inf(实测 blk.3.attn_q m=8/64 两种激活都炸)。要开它得先
        // 加一支 D2S6 激活量化核;该型在 UD-IQ3_S 里占 1.0% 字节,暂留 tile 臂。
        GgmlTy::Q2K => {
            let _ = (MMQ2_Q2K_J16, MMQ2_Q2K_J64, MMQ2_Q2K_J128);
            return None;
        }
        _ => return None,
    };
    if m >= 256 && m.is_multiple_of(256) {
        if let Some(e) = mmq2_entry_j256(ty) {
            return Some(e);
        }
    }
    Some(if m <= MMQ2_TINY_J {
        e8
    } else if m <= MMQ2_SMALL_J {
        e16
    } else if m >= MMQ2_I {
        e128
    } else {
        e64
    })
}

/// **BF16 激活**的量化入口(2026-10-21;DFlash2 草稿线)
pub const MMQ2_QUANT_DS4_BF16: &str = "owl_mmq2_quant_q8_1_ds4_bf16";
/// 同上(D4 布局)
pub const MMQ2_QUANT_D4_BF16: &str = "owl_mmq2_quant_q8_1_d4_bf16";

/// 型 → 激活量化入口(DS4 = Q4_K/Q5_K;D4 = Q8_0/Q6_K;`bf16 = 激活 dtype`)
pub const fn mmq2_quant_entry_for(ty: GgmlTy) -> Option<&'static str> {
    mmq2_quant_entry_for_act(ty, false)
}

/// 同上,**按激活 dtype**(`bf16 = true` ⇒ BF16 变体;布局 DS4/D4 与型绑定不变)
pub const fn mmq2_quant_entry_for_act(ty: GgmlTy, bf16: bool) -> Option<&'static str> {
    let ds4 = match ty {
        GgmlTy::Q4K | GgmlTy::Q5K => true,
        GgmlTy::Q8_0 | GgmlTy::Q6K => false,
        // IQ 族:vendor2 的 MMQ 配置声明 `SRAM_LAYOUT_Q8_0` ⇒ 与 Q8_0 同(D4)
        GgmlTy::Iq4Xs | GgmlTy::Iq3S | GgmlTy::Iq3Xxs => false,
        // ⚠️ IQ1_S 是**例外**:`mmq.cuh::mmq_get_q8_1_ds_layout` 给它 DS4
        // (它的 vec_dot 不带 ds_layout 实参 ⇒ 走默认 DS4,与 Q4_K/Q5_K 同族)。
        // 2026-10-27 实测:按 D4 喂 ⇒ blk.0.ffn_up 出 inf。
        GgmlTy::Iq1S => true,
        // 2026-10-21:`SRAM_LAYOUT_Q3_K` / `Q2_K`(布局 = Q8_0 的 D4 变体)
        GgmlTy::Q3K | GgmlTy::Iq2S | GgmlTy::Iq2Xs | GgmlTy::Q2K => false,
        _ => return None,
    };
    Some(match (ds4, bf16) {
        (true, false) => MMQ2_QUANT_DS4,
        (true, true) => MMQ2_QUANT_DS4_BF16,
        (false, false) => MMQ2_QUANT_D4,
        (false, true) => MMQ2_QUANT_D4_BF16,
    })
}

/// **小 m 下限**(2026-10-21 实测重定;原 = 64,只服务 prefill)。
///
/// 为什么降到 4:`mul_mat_q` 的 J=64 分块对 `m < J` **本就带边界**(`ntx =
/// ceil(m/J)` + 核内行边界),数值与 MMVQ 相对差 ~6e-4(门 `gpu_gguf_mmq2_small_m`);
/// 而 MMVQ 的网格是 `(n/n_warps, m)` ⇒ **权重流量 = m × 权重字节数**。
/// 27B UD-IQ4_XS 实测(29 MB 的 IQ4_XS 张量):
///
/// | m | MMVQ | 复用臂(tile) | **MMQ2(J=64)** |
/// |---|---|---|---|
/// | 2 | 66 µs | — | 77 µs |
/// | 8 | 238 µs | 153 µs | **81 µs** |
/// | 32 | 941 µs | ~400 µs | **84 µs** |
/// | 64 | 1885 µs | 450 µs | **83 µs** |
///
/// ⇒ 交叉点在 m≈4(2 时 MMVQ 仍略胜),verify(depth+1 ∈ [2,8])与小块 prefill 的
/// 最优臂都是 **MMQ2**。m = 1(decode)不变:仍是 MMVQ(读一遍权重即地板)。
/// 2026-12-22：depth=2 的 verify 是 **m=3**；门槛 4 会把全部稠密投影踢回 MMVQ
/// （`grid.y=m` 重读权重 → verify 9.7→11.0ms）。放到 3，m=3 走 MMQ2。
pub const MMQ2_SMALL_M: usize = 3;

/// **小 m 档的 token 分块**(J=16;判据见 [`mmq2_j`])
pub const MMQ2_SMALL_J: usize = 16;

/// **J=8 档的上界**(2026-10-21 第三刀):verify 的块 = depth+1 = **8 行**,
/// 与 `mul_mat_q` 的最小 J 档(8)完全对齐 ⇒ 零 MMA 空转。
/// 判据区间:`m ≤ 8` 走 J=8;`9..=16` 走 J=16(草稿 propose 的 8 行同吃 J=8)。
pub const MMQ2_TINY_J: usize = 8;

/// 本臂适用门(单一产地;`linear.rs` 与门/测试同读这一份):
/// ① 型已移植 ② `m ≥ MMQ2_SMALL_M`(decode 仍给 MMVQ;见该常量文档的实测表)
/// ③ `n % mmq2_i(m) == 0`(J=16 档 64、其余 128;上游 `I` 就是 tile 宽)
/// ④ `k % 128 == 0`(激活块 128 值)
/// ⑤ 激活 dtype ∈ {F16, BF16}(BF16 = DFlash2 草稿执行域;量化手有对应变体)
pub const fn mmq2_ok(ty: GgmlTy, m: usize, n: usize, k: usize) -> bool {
    m >= MMQ2_SMALL_M && mmq2_ok_any_m(ty, m, n, k)
}

/// **几何门（不含 m 下限）** —— 给"大权重档在 m=2 也值得走 mmq2"用。
///
/// 判据的来由（2026-12-13 W21）：投机 verify 在 depth=1 时是 **m=2**，
/// 落在 `MMQ2_SMALL_M(4)` 以下 ⇒ 稠密 GEMM 走 MMVQ（`grid.y = m`，
/// **每个 token 各读一遍权重**）。对 `output.weight`（Q6_K，508 M 元素）
/// 而言这一遍就是 340 MB ⇒ m=2 白读 340 MB，而 40 层 `hc_*_up`（每张 2 M
/// 元素）的 MMVQ 是**延迟受限**（grid 只有 n/8 = 32 列 CTA），降门槛反而更慢
/// （实测 `GGUF_TILE_MIN_M=2` 让 round 12.21 → 12.98 ms，已回滚）。
/// ⇒ 只在"权重够大（≥ 64 M 元素）且 grid 够宽"时才放 m=2 进 mmq2。
pub const fn mmq2_ok_any_m(ty: GgmlTy, m: usize, n: usize, k: usize) -> bool {
    mmq2_entry_for(ty, m).is_some() && n.is_multiple_of(mmq2_i(m)) && k.is_multiple_of(MMQ2_QK)
}

/// **Q8_0 J=8 双组 split-K 准入**（台子实测：n≤4096 赚，n=8192 慢 7.5%）。
///
/// * 型必须是 Q8_0、`m ∈ 1..=8`（J=8 行窗）；
/// * `n % 32 == 0`（I=32 tile）、`k ≥ 512 && k % 512 == 0`（两段各 8 个 q8 块的整数倍，
///   否则 `kb_half` 非 ITER_K 倍数会越界读 xq）；
/// * `n ≤ 4096`：64~128 个 32 行 tile 才让 CTA 数 / SM 覆盖赢过 4-warp I=64 基线；
///   n=8192（256 CTA）实测反向 +7.5%（waves/occupancy 过头）。
pub const fn mmq2_q8_0_dual_ok(ty: GgmlTy, m: usize, n: usize, k: usize) -> bool {
    matches!(ty, GgmlTy::Q8_0)
        && m >= 1
        && m <= MMQ2_TINY_J
        && n.is_multiple_of(32)
        && n <= 4096
        && k >= 512
        && k.is_multiple_of(512)
}

/// **Q5_K J=8 双矩阵单发准入**：型 Q5_K、`m ∈ 1..=8`、`n1/n2 % 64 == 0`
/// （I=64）、`k % 256 == 0`（Q5_K 块宽）。
pub const fn mmq2_q5k_pair_ok(
    ty: GgmlTy,
    m: usize,
    n1: usize,
    n2: usize,
    k: usize,
) -> bool {
    matches!(ty, GgmlTy::Q5K)
        && m >= 1
        && m <= MMQ2_TINY_J
        && n1.is_multiple_of(64)
        && n2.is_multiple_of(64)
        && k.is_multiple_of(256)
}

/// **激活缓冲的补齐行数**(`m_pad = ceil(m/J)·J`;2026-10-21 修越界)。
///
/// 为什么必须补齐:MMQ 核每 tile **无条件读 J 行**(`load_tiles` 的
/// `tile_y` 循环按 `J·MMQ_TILE_Y_K` 取整到线程数),而 J 由 m 分段选
/// (`m≤8 ⇒ J=8`、`9..16 ⇒ 16`、`17..127 ⇒ 64`、`≥128 ⇒ 128`)。缓冲若按 **m**
/// 行铺,最后一个 k 块的最后一个 tile 就会读出缓冲尾(compute-sanitizer 实测
/// `owl_mmq2_iq4xs_j8` 越界 **896 B**):短 ctx 时落进同段 slab 无害,**长 ctx /
/// 虚拟化档的分配布局一变就踩未映射页 ⇒ CUDA 700 + 上下文毒化**。
/// 补齐行由量化核写 0(见 `gguf_mmq2.cu::quant_body` 的 `m_real` 分支)。
pub const fn mmq2_xq_tokens(m: usize) -> usize {
    let j = mmq2_j(m);
    m.div_ceil(j) * j
}

/// 激活缓冲字节数(`[k/128][m_pad]` × 144B)
pub const fn mmq2_xq_bytes(m: usize, k: usize) -> usize {
    (k / MMQ2_QK) * mmq2_xq_tokens(m) * MMQ2_Q8_1_BLOCK_BYTES
}

/// **MMQ 发射几何**(上游 stream-k 支的"一 tile/block"形态):
/// `grid = (ceil(n/I)·ceil(m/J), 1, 1)`、`block = (32, nthreads/32)`、
/// `smem = J·4(ids) + X 面 + PAD(J·144, nthreads·4)`。
/// `I`/`nthreads` **按 J 档**(`mmq2_i` / `mmq2_threads`)。
pub fn mmq2_geom(m: usize, n: usize, j: usize) -> ((u32, u32, u32), (u32, u32, u32), u32) {
    // ⚠️ 一维 grid:`ntiles = nty·ntx`(上游 stream-k 支在 tiles 效率 ≥90% 的形态 ——
    // 每 block 恰一个 tile、无 fixup)。核内用 blockIdx.x 走线性 tile 解码。
    let nty = n.div_ceil(mmq2_i(m)).max(1);
    let ntx = m.div_ceil(j).max(1);
    let gx = (nty * ntx) as u32;
    let gy = 1u32;
    let block = (32u32, (mmq2_threads(m) / 32) as u32, 1u32);
    // smem 由调用方按型取(`mmq2_smem_for`),此处给的只是 X 面 stride=76 的档
    ((gx, gy, 1), block, mmq2_smem(j) as u32)
}

/// smem 字节(与 `vendor2/mmq.cuh::mmq_get_nbytes_shared` 逐项同式;
/// 单测 `mmq2_smem_matches_formula` 钉住)
pub const fn mmq2_smem(j: usize) -> usize {
    // I / nthreads 按 J 档(J=16 ⇒ 64/128);与 config 表逐项同源
    let i = if j <= MMQ2_SMALL_J {
        MMQ2_SMALL_I
    } else {
        MMQ2_I
    };
    let threads = i * 2;
    let nbs_ids = j * 4;
    let nbs_y = j * MMQ2_Q8_1_BLOCK_BYTES;
    let pad_to = threads * 4;
    nbs_ids + i * 76 * 4 + nbs_y.div_ceil(pad_to) * pad_to
}

/// J 档(分派用;与 `mmq2_entry_for` 同一判据)
/// `owl_mmq2_q8_0_j16`(小 m;J=16)
pub const MMQ2_Q8_0_J16: &str = "owl_mmq2_q8_0_j16";
/// `owl_mmq2_q4k_j16`(小 m;J=16)
pub const MMQ2_Q4K_J16: &str = "owl_mmq2_q4k_j16";
/// `owl_mmq2_q5k_j16`(小 m;J=16)
pub const MMQ2_Q5K_J16: &str = "owl_mmq2_q5k_j16";
/// `owl_mmq2_q6k_j16`(小 m;J=16)
pub const MMQ2_Q6K_J16: &str = "owl_mmq2_q6k_j16";
/// `owl_mmq2_iq4xs_j16`(小 m;J=16)
pub const MMQ2_IQ4XS_J16: &str = "owl_mmq2_iq4xs_j16";
/// `owl_mmq2_iq3s_j16`(小 m;J=16)
pub const MMQ2_IQ3S_J16: &str = "owl_mmq2_iq3s_j16";
/// `owl_mmq2_iq3xxs_j16`(小 m;J=16)
pub const MMQ2_IQ3XXS_J16: &str = "owl_mmq2_iq3xxs_j16";
/// `owl_mmq2_q3k_j16`(小 m;J=16;SRAM 布局 = Q3_K)
pub const MMQ2_Q3K_J16: &str = "owl_mmq2_q3k_j16";
/// `owl_mmq2_iq2s_j16`(小 m;J=16;SRAM 布局 = Q3_K)
pub const MMQ2_IQ2S_J16: &str = "owl_mmq2_iq2s_j16";
/// `owl_mmq2_iq2xs_j16`(小 m;J=16;SRAM 布局 = Q3_K)
pub const MMQ2_IQ2XS_J16: &str = "owl_mmq2_iq2xs_j16";

// ---- J=8（m ≤ 8；DFlash verify depth+1 = 8 的零空转档；2026-11-30 复位）----
// 历史：2026-10-21 因 `tile_y` 越界撤档；现在 P3（`mmq.cuh` 的
// `l < J*MMQ_TILE_Y_K` 守卫）+ `m_pad` 已在，重新启用。配置表用
// I=128 / 256 线程（J=16 才是 I=64 / 128 线程）。
pub const MMQ2_Q8_0_J8: &str = "owl_mmq2_q8_0_j8";
/// Q8_0 J=8 **CTA 内双组 split-K**（I=32 × 2 个 K 半段 × 2 warp/组 = 4 warp/CTA）
pub const MMQ2_Q8_0_J8_DUAL: &str = "owl_mmq2_q8_0_j8_dual_k_f16";
/// Q8_0 J=8 组2 + CTA 内双组 split-K（同激活，arena 输出）
pub const MMQ2_GRP2_Q8_0_J8_DUAL: &str = "owl_mmq2_grp2_q8_0_j8_dual_k_f16";
/// Q5_K J=8 **双矩阵单发（同激活，打包行输出）**
pub const MMQ2_Q5K_J8_PAIR_LD: &str = "owl_mmq2_q5k_pair_ld_f16";
/// **HC up(Q6_K) + mix + inject + q8_1 侧输出 单核**（2026-12-23）
pub const HC_UP_MIX_Q6K_F16: &str = "owl_gguf_hc_up_mix_q6k_f16";
pub const MMQ2_Q4K_J8: &str = "owl_mmq2_q4k_j8";
pub const MMQ2_Q5K_J8: &str = "owl_mmq2_q5k_j8";
pub const MMQ2_Q6K_J8: &str = "owl_mmq2_q6k_j8";
pub const MMQ2_IQ4XS_J8: &str = "owl_mmq2_iq4xs_j8";
pub const MMQ2_IQ3S_J8: &str = "owl_mmq2_iq3s_j8";
pub const MMQ2_IQ3XXS_J8: &str = "owl_mmq2_iq3xxs_j8";
pub const MMQ2_Q3K_J8: &str = "owl_mmq2_q3k_j8";
pub const MMQ2_IQ2S_J8: &str = "owl_mmq2_iq2s_j8";
pub const MMQ2_IQ2XS_J8: &str = "owl_mmq2_iq2xs_j8";
pub const MMQ2_IQ2XXS_J8: &str = "owl_mmq2_iq2xxs_j8";

// ---- **多矩阵一发**（2026-12-13 W22；verify 的 CTA 饥饿）----
//
// 判据 = 单元台子 `gguf_mmq2_dense_bench`：MMQ2 的时间与 m 无关，只跟 CTA 数
// 走（8 CTA ⇒ 65 GB/s；192 CTA ⇒ 329 GB/s）；verify 一轮 250 发 q8_0 里绝大多数
// 是个位数 CTA 的小形状。⇒ 同型多矩阵并成一发，`grid=(max_nty,1,n_mats)`。
pub const MMQ2_MM_Q8_0_J8: &str = "owl_mmq2_mmx_q8_0_j8";
pub const MMQ2_MM_Q5K_J8: &str = "owl_mmq2_mmx_q5k_j8";
pub const MMQ2_MM_Q6K_J8: &str = "owl_mmq2_mmx_q6k_j8";

/// 多矩阵发：**扁平一维 grid**（每个 CTA = 一条 (矩阵, tile)）。
///
/// `total_ctas` = Σ over 矩阵 of `ceil(n/I)`（host 按 `mmq2_i(m)` 算，与单矩阵档
/// 同一产地）。**不铺空 CTA**：多铺的 CTA 会走进 `it*I ≥ n` 的越界写
/// （2026-12-13 实测：grid.x 按 max_n 铺 ⇒ memcheck 报 0x60 处越界写）。
pub fn mmq2_mm_geom(n: usize, m: usize, n_mats: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = n.div_ceil(mmq2_i(m)).max(1) as u32;
    (
        (gx, 1, n_mats.max(1) as u32),
        (32, (mmq2_threads(m) / 32) as u32, 1),
    )
}

/// 多矩阵发所需的**静态表**（`ids` + `bounds`），与 `(n_mats, m)` 绑定。
///
/// * `bounds`（n_mats+1 个 int32）：第 z 张吃 xq 的 `[bounds[z], bounds[z+1])` 行
///   ⇒ xq 必须**按矩阵分段**（每段 m_pad 行；同形状组读同一份激活时就是复制 m 行）。
/// * `ids`（n_mats·m 个 int32）：`ids[z*m + j]` = 第 z 张第 j 行落到 arena 的哪一行
///   ⇒ 本函数给 `z*m + j`，即 arena = `[n_mats·m, n]` 行主序、第 z 段就是第 z 张。
///
/// 判据由 `mmq2_mm_tables_layout` 单测钉住（2026-12-13：这四行语义错了三次才对齐，
/// `expert_bounds` 是 **n+1 个边界**、不是成对；`ncols_y` 是总行数、不是 m）。
pub fn mmq2_mm_tables(n_mats: usize, m: usize) -> (Vec<i32>, Vec<i32>) {
    let ids: Vec<i32> = (0..(n_mats * m) as i32).collect();
    let bounds: Vec<i32> = (0..=n_mats).map(|z| (z * m) as i32).collect();
    (ids, bounds)
}

/// 型 → 多矩阵入口（只挂 verify/decode 的 J=8 三型；其余 `None` = 不许走多矩阵）
pub const fn mmq2_mm_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(MMQ2_MM_Q8_0_J8),
        GgmlTy::Q5K => Some(MMQ2_MM_Q5K_J8),
        GgmlTy::Q6K => Some(MMQ2_MM_Q6K_J8),
        _ => None,
    }
}

// ---- **同输入组批一发**（2026-12-13 W24；dense 侧唯一真能合的组）----
//
// 与上面「多矩阵」（MoE 配方：指针表 + ids/bounds + 分段 xq）**不是同一个东西**：
// 本族要求 N 张矩阵**读同一份激活**（k/v、gate/up 就是这种），输出落同一块
// arena 的第 z 行段；激活不分段、无表、权重走核参数。判据见 `.cu` 的
// `OWL_MMQ2_GRP_WRAP` 注。
//
// 为什么只到 4：真实数据流里同输入同形的组最大就是 4（QSA 层 k/v/gate/up
// 分属两个**不同激活**：k/v 吃 attn 输入、gate/up 吃 attention 后的残差流，
// 同发不可能的边界就在这里）；组内必须 `n ≡ 0 (mod I)`、`k ≡ 0 (mod 128)`。
/// 组批入口（N=2 / N=4 × Q8_0/Q5K/Q6K，J=8）
pub const MMQ2_GRP2_Q8_0_J8: &str = "owl_mmq2_grp2_q8_0_j8";
/// Strata PAIR MMVQ 照抄版（Q8_0 N=2 / m=4 / 输出 F16 arena；m=4 固定）
pub const MMQ2_GRP2_Q8_0_J8_MMVQ: &str = "owl_gguf_q8_0_pair_m4_f16";
pub const MMQ2_GRP2_Q5K_J8: &str = "owl_mmq2_grp2_q5k_j8";
pub const MMQ2_GRP2_Q6K_J8: &str = "owl_mmq2_grp2_q6k_j8";
pub const MMQ2_GRP4_Q8_0_J8: &str = "owl_mmq2_grp4_q8_0_j8";
pub const MMQ2_GRP4_Q5K_J8: &str = "owl_mmq2_grp4_q5k_j8";
pub const MMQ2_GRP4_Q6K_J8: &str = "owl_mmq2_grp4_q6k_j8";

/// 组批发几何：`grid = (ceil(n/I), 1, N)`。
///
/// 与单矩阵档**同一产地**（`mmq2_i`/`mmq2_threads`）—— 逐型 I 不同，手抄会漂。
pub fn mmq2_grp_geom(n: usize, m: usize, n_mats: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = n.div_ceil(mmq2_i(m)).max(1) as u32;
    (
        (gx, 1, n_mats.max(1) as u32),
        (32, (mmq2_threads(m) / 32) as u32, 1),
    )
}

/// 组批准入（缺一回退到逐条 `GgufMmq2`，**不静默改语义**）。
///
/// ① 型 ∈ J=8 三型（其余型在 verify/decode 不出现，或 stream_k 仍开）；
/// ② `m ∈ 1..=J`（`grid.y = 1` ⇒ `jt = 0`，超过 J 会漏算）；
/// ③ `n ≡ 0 (mod I)`、`k ≡ 0 (mod 128)`（`fallback=false` 与 q8_1_mmq 布局的前提）；
/// ④ `n_mats ∈ 2..=4`（N=2/4 已实例化，其余 `None` = 响亮拒）。
/// **PAIR MMVQ 准入**（Strata `native_mmvq_pair` exact layout 移植版）。
/// Q8_0、N=2、m=4（NCOLS=4 固定）、`k >= 1024 && k % 32 == 0`（BPI=32 块/迭代且行内
/// 至少 1 轮）、`n > 0`。布局用 MMVQ q8_1（36B/32 值，按 token 行），不是 mmq2 布局。
pub const fn mmq2_grp2_pair_ok(ty: GgmlTy, m: usize, n: usize, k: usize, n_mats: usize) -> bool {
    matches!(ty, GgmlTy::Q8_0)
        && m == 4
        && n_mats == 2
        && n > 0
        && k >= 1024
        && k.is_multiple_of(32)
}

pub const fn mmq2_grp_ok(ty: GgmlTy, m: usize, n: usize, k: usize, n_mats: usize) -> bool {
    mmq2_grp_entry_for(ty, n_mats).is_some()
        && m >= 1
        && m <= MMQ2_TINY_J
        && n.is_multiple_of(mmq2_i(m))
        && k.is_multiple_of(MMQ2_QK)
}

/// (型, N) → 组批入口；不在已实例化集 = `None`。
pub const fn mmq2_grp_entry_for(ty: GgmlTy, n_mats: usize) -> Option<&'static str> {
    match (ty, n_mats) {
        (GgmlTy::Q8_0, 2) => Some(MMQ2_GRP2_Q8_0_J8),
        (GgmlTy::Q5K, 2) => Some(MMQ2_GRP2_Q5K_J8),
        (GgmlTy::Q6K, 2) => Some(MMQ2_GRP2_Q6K_J8),
        (GgmlTy::Q8_0, 4) => Some(MMQ2_GRP4_Q8_0_J8),
        (GgmlTy::Q5K, 4) => Some(MMQ2_GRP4_Q5K_J8),
        (GgmlTy::Q6K, 4) => Some(MMQ2_GRP4_Q6K_J8),
        _ => None,
    }
}

// ---- **异构组批**（2026-12-13 W26）：同 (型,k) 同激活、n 各不相同 ----
pub const MMQ2_GRP4H_Q8_0_J8: &str = "owl_mmq2_grp4h_q8_0_j8";
pub const MMQ2_GRP4H_Q5K_J8: &str = "owl_mmq2_grp4h_q5k_j8";
pub const MMQ2_GRP4H_Q6K_J8: &str = "owl_mmq2_grp4h_q6k_j8";

/// 型 → 异构组批入口（与同 n 组同集）
pub const fn mmq2_grp4h_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(MMQ2_GRP4H_Q8_0_J8),
        GgmlTy::Q5K => Some(MMQ2_GRP4H_Q5K_J8),
        GgmlTy::Q6K => Some(MMQ2_GRP4H_Q6K_J8),
        _ => None,
    }
}

/// 异构组批几何：`grid=(ceil(max_n/I), 1, N)`；空 CTA 由核内 `it*I >= n_z` 退场。
pub fn mmq2_grp4h_geom(
    max_n: usize,
    m: usize,
    n_mats: usize,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = max_n.div_ceil(mmq2_i(m)).max(1) as u32;
    (
        (gx, 1, n_mats.max(1) as u32),
        (32, (mmq2_threads(m) / 32) as u32, 1),
    )
}

/// 异构组批准入：每张 `n_z % I == 0`、`k % 128 == 0`、`m ≤ J`、`N ∈ 2..=4`、同型。
pub const fn mmq2_grp4h_ok(ty: GgmlTy, m: usize, k: usize, ns: &[usize]) -> bool {
    if mmq2_grp4h_entry_for(ty).is_none() || m < 1 || m > MMQ2_TINY_J || !k.is_multiple_of(MMQ2_QK)
    {
        return false;
    }
    if ns.len() < 2 || ns.len() > 4 {
        return false;
    }
    let i = mmq2_i(m);
    let mut idx = 0;
    while idx < ns.len() {
        if !ns[idx].is_multiple_of(i) {
            return false;
        }
        idx += 1;
    }
    true
}

/// 组批的**输出 arena 行数**（`N·m`；每张占 `[z·m, (z+1)·m)`）。
pub const fn mmq2_grp_rows(m: usize, n_mats: usize) -> usize {
    m * n_mats
}

/// Q3_K / J=64,128(2026-10-27 补;此前 m>16 落 tile 臂)
pub const MMQ2_Q3K_J64: &str = "owl_mmq2_q3k_j64";
pub const MMQ2_Q3K_J128: &str = "owl_mmq2_q3k_j128";
/// 同上（J=256；M2 原型，m % 256 == 0）
pub const MMQ2_Q3K_J256: &str = "owl_mmq2_q3k_j256";
/// IQ2_S / J=64,128
pub const MMQ2_IQ2S_J64: &str = "owl_mmq2_iq2s_j64";
pub const MMQ2_IQ2S_J128: &str = "owl_mmq2_iq2s_j128";
/// 同上（J=256；M2 原型，m % 256 == 0）
pub const MMQ2_IQ2S_J256: &str = "owl_mmq2_iq2s_j256";
/// IQ2_XS / J=64,128
pub const MMQ2_IQ2XS_J64: &str = "owl_mmq2_iq2xs_j64";
pub const MMQ2_IQ2XS_J128: &str = "owl_mmq2_iq2xs_j128";
/// 同上（J=256；M2 原型，m % 256 == 0）
pub const MMQ2_IQ2XS_J256: &str = "owl_mmq2_iq2xs_j256";
/// IQ2_XXS / J=16,64,128(2026-10-27 新挂;此前无 MMQ2 入口)
pub const MMQ2_IQ2XXS_J16: &str = "owl_mmq2_iq2xxs_j16";
pub const MMQ2_IQ2XXS_J64: &str = "owl_mmq2_iq2xxs_j64";
pub const MMQ2_IQ2XXS_J128: &str = "owl_mmq2_iq2xxs_j128";
/// IQ1_S / J=16,64,128(同上;SRAM 布局 = Q8_0)
pub const MMQ2_IQ1S_J16: &str = "owl_mmq2_iq1s_j16";
pub const MMQ2_IQ1S_J64: &str = "owl_mmq2_iq1s_j64";
pub const MMQ2_IQ1S_J128: &str = "owl_mmq2_iq1s_j128";
/// Q2_K / J=16,64,128(同上;SRAM 布局 Q2_K = stride 100)
pub const MMQ2_Q2K_J16: &str = "owl_mmq2_q2k_j16";
pub const MMQ2_Q2K_J64: &str = "owl_mmq2_q2k_j64";
pub const MMQ2_Q2K_J128: &str = "owl_mmq2_q2k_j128";

/// **X 面 SRAM stride**(每 I 行占多少个 32bit 槽;逐型不同)。
///
/// 值 = `vendor2/mmq.cuh::ggml_cuda_mmq_get_sram_stride` 逐型对照
/// (`MMQ_TILE_NE_K = 32`、`QI8_0 = QI8_1 = QI6_K = 8`):
/// - `Q8_0` / `Q8_1` / `Q6_K` ⇒ 76;
/// - **`Q3_K` 族(IQ2_S / IQ2_XS / Q3_K)** ⇒ `2·32 + 32/2 + 4` = **84**;
/// - **`Q2_K`** ⇒ `2·32 + 32 + 4` = **100**。
///
/// 漏这条 = smem 少算 ⇒ 核内越界(静默错值,不是崩);故与 `MMQ2_SMEM_X` 同源。
pub const fn mmq2_sram_stride_for(ty: GgmlTy) -> usize {
    match ty {
        GgmlTy::Q2K => 100,
        GgmlTy::Q3K | GgmlTy::Iq2S | GgmlTy::Iq2Xs => 84,
        _ => 76,
    }
}

/// smem 字节(**按型**取 X 面 stride;其余项与 [`mmq2_smem`] 同式)。
pub const fn mmq2_smem_for(ty: GgmlTy, j: usize) -> usize {
    // J ≤ 16（含 J=8）都走 SMALL_I=64 / nthreads=128（config 表与 mmq2_i 同源）。
    let i = if j <= MMQ2_SMALL_J {
        MMQ2_SMALL_I
    } else {
        MMQ2_I
    };
    let threads = i * 2;
    let nbs_ids = j * 4;
    let nbs_x = i * mmq2_sram_stride_for(ty) * 4;
    let nbs_y = j * MMQ2_Q8_1_BLOCK_BYTES;
    let pad_to = threads * 4;
    nbs_ids + nbs_x + nbs_y.div_ceil(pad_to) * pad_to
}

/// **token 分块 J**(唯一产地;`driver::gguf::mmq2` 与 `mmq2_entry_for` 同读)。
///
/// 三段(2026-10-21 实测重定):
/// - `m ≤ MMQ2_SMALL_J(16)` ⇒ **J=16**:m=8 时 J=64 有 8/64 有用行(4× MMA 浪费),
///   而 `ntx = ceil(m/J)` 两档都是 1 ⇒ **权重流量不变**,只砍无效算力;
/// - `m < 128` ⇒ J=64;`m ≥ 128` ⇒ J=128。
pub const fn mmq2_j(m: usize) -> usize {
    if m <= MMQ2_TINY_J {
        8
    } else if m <= MMQ2_SMALL_J {
        16
    } else if m >= MMQ2_I {
        128
    } else {
        64
    }
}

/// **按型取 J**：IQ4_XS 的 M2 原型在 `m % 256 == 0` 时走 J=256；
/// 其余型/形状仍走 [`mmq2_j`]。
pub const fn mmq2_j_for(ty: GgmlTy, m: usize) -> usize {
    if m >= 256 && m.is_multiple_of(256) && mmq2_entry_j256(ty).is_some() {
        return 256;
    }
    mmq2_j(m)
}

/// **激活量化的几何**:`grid = (n_tokens, ceil(k/(4·BLK)), 1)`、`block = (BLK,1,1)`
pub fn mmq2_quant_geom(m: usize, k: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    const BLK: usize = 128; // 与 `gguf_mmq2.cu::BLK` 同步（256 档实测无收益）
    let gy = k.div_ceil(4 * BLK).max(1) as u32;
    // 行向 = **m_pad**(尾行写零;见 `mmq2_xq_tokens`)
    ((mmq2_xq_tokens(m).max(1) as u32, gy, 1), (BLK as u32, 1, 1))
}

// ---- **行窗解量化**(W-2d;dequant+cuBLAS 臂的喂料手)--------------------------
/// `owl_gguf_dequant_range_q8_0`
pub const RANGE_Q8_0: &str = "owl_gguf_dequant_range_q8_0";
/// 同上(Q4_K)
pub const RANGE_Q4K: &str = "owl_gguf_dequant_range_q4k";
/// 同上(Q5_K)
pub const RANGE_Q5K: &str = "owl_gguf_dequant_range_q5k";
/// 同上(Q6_K)
pub const RANGE_Q6K: &str = "owl_gguf_dequant_range_q6k";
/// 同上(IQ4_NL)
pub const RANGE_IQ4NL: &str = "owl_gguf_dequant_range_iq4nl";
/// 同上(IQ4_XS)
pub const RANGE_IQ4XS: &str = "owl_gguf_dequant_range_iq4xs";
/// 同上(IQ3_XXS)
pub const RANGE_IQ3XXS: &str = "owl_gguf_dequant_range_iq3xxs";
/// 同上(IQ3_S)
pub const RANGE_IQ3S: &str = "owl_gguf_dequant_range_iq3s";
/// 同上(Q2_K)
pub const RANGE_Q2K: &str = "owl_gguf_dequant_range_q2k";
/// 同上(Q3_K)
pub const RANGE_Q3K: &str = "owl_gguf_dequant_range_q3k";
/// 同上(IQ2_XXS)
pub const RANGE_Iq2Xxs: &str = "owl_gguf_dequant_range_iq2xxs";
/// 同上(IQ2_XS)
pub const RANGE_Iq2Xs: &str = "owl_gguf_dequant_range_iq2xs";
/// 同上(IQ2_S)
pub const RANGE_Iq2S: &str = "owl_gguf_dequant_range_iq2s";
/// 同上(IQ1_S)
pub const RANGE_Iq1S: &str = "owl_gguf_dequant_range_iq1s";

/// 型 → 行窗解量化入口(`None` = 未移植)
pub const fn range_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(RANGE_Q8_0),
        GgmlTy::Q4K => Some(RANGE_Q4K),
        GgmlTy::Q5K => Some(RANGE_Q5K),
        GgmlTy::Q6K => Some(RANGE_Q6K),
        GgmlTy::Iq4Nl => Some(RANGE_IQ4NL),
        GgmlTy::Iq4Xs => Some(RANGE_IQ4XS),
        GgmlTy::Iq3Xxs => Some(RANGE_IQ3XXS),
        GgmlTy::Iq3S => Some(RANGE_IQ3S),
        GgmlTy::Q2K => Some(RANGE_Q2K),
        GgmlTy::Q3K => Some(RANGE_Q3K),
        GgmlTy::Iq2Xxs => Some(RANGE_Iq2Xxs),
        GgmlTy::Iq2Xs => Some(RANGE_Iq2Xs),
        GgmlTy::Iq2S => Some(RANGE_Iq2S),
        GgmlTy::Iq1S => Some(RANGE_Iq1S),
        _ => None,
    }
}

/// 行窗解量化几何(v2;`grid = ceil(rows·(k/GQ) / (NW·GPW))`、`block = (32, NW)`)。
///
/// **v1 → v2**(W-2e):v1 是 `grid = (rows, k/qk)`、`block = (32,1,1)`(一 CTA 一块,
/// 窄写),实测 Q8_0 388 / Q4_K 273 GB/s ⇒ 改成"组 = 256 元素 + 8 warp/CTA +
/// 16 B/lane 向量落盘"(详见 `.cu` 头注)。常量与 `cu/gguf/gguf_smem.cu`
/// `namespace owl_gguf_range` **逐项互锁**(单测 `range_geom_matches_cu`)。
pub const RANGE_NW: usize = 8;
/// 每 warp 组数
pub const RANGE_GPW: usize = 4;
/// 组宽(元素)= 512 B
pub const RANGE_GQ: usize = 256;

/// 本臂前置:`k % GQ == 0`(与 `.cu` 的 `gpr = k / GQ` 同一判据)。
pub const fn range_ok(ty: GgmlTy, k: usize) -> bool {
    range_entry_for(ty).is_some() && k.is_multiple_of(RANGE_GQ)
}

// 结构性豁免(2026-11-02 clippy 清理):
//   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
#[allow(clippy::type_complexity)]
pub fn range_geom(ty: GgmlTy, rows: usize, k: usize) -> Option<((u32, u32, u32), (u32, u32, u32))> {
    let (be, _) = ty.block();
    if range_entry_for(ty).is_none()
        || be == 0
        || !k.is_multiple_of(be)
        || !k.is_multiple_of(RANGE_GQ)
    {
        return None;
    }
    let total = (rows.max(1) * (k / RANGE_GQ)).max(1);
    let per_cta = RANGE_NW * RANGE_GPW;
    let gx = total.div_ceil(per_cta).max(1) as u32;
    Some(((gx, 1, 1), (32, RANGE_NW as u32, 1)))
}

// ---- **内维列序 gather**(W-2e;`ssm_out` 的 tiled → grouped)------------------
/// `owl_gather_cols_f16`(f16;`out[.., 32·i] = x[.., 32·tbl[i]]`)
pub const GATHER_COLS_F16: &str = "owl_gather_cols_f16";

/// gather 几何:`grid = (rows, 1, 1)`、`block = (256, 1, 1)`
pub fn gather_geom(rows: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    ((rows.max(1) as u32, 1, 1), (256, 1, 1))
}

// ---- **官方 MMQ**(W-2c;tensor-core prefill)--------------------------------
/// `owl_gguf_mmq_q8_0`(= llama.cpp `mul_mat_q<Q8_0>` 的 C 入口;见 `vendor/README.md`)
pub const MMQ_Q8_0: &str = "owl_gguf_mmq_q8_0";
/// 同上(Q4_K)
pub const MMQ_Q4K: &str = "owl_gguf_mmq_q4k";
/// 同上(Q5_K)
pub const MMQ_Q5K: &str = "owl_gguf_mmq_q5k";
/// 同上(Q6_K)
pub const MMQ_Q6K: &str = "owl_gguf_mmq_q6k";
/// MMQ 适配 TU 的资产 id(内核本体 = `vendor/mmq.cu`)
pub const MMQ_SRC: &str = "cu/gguf/gguf_mmq.cu";

/// MMQ 的 tile 档(**与 `vendor/common.cuh` 的 `OWL_MMQ_TENSOR_CORES` 互锁**;
/// 改一处必须改另一处 —— 网格与核内 tile 错位 = 静默错值,由数值门兜底)。
///
/// | 档 | Q8_0 | Q4_K/Q5_K | Q6_K | 备注 |
/// |---|---|---|---|---|
/// | **dp4a(本仓默认)** | {128,64,4} | {64,128,4} | {64,64,4} | 64-128 token/权重读 |
/// | 张量核 | {4,32,4} | {4,32,4} | {4,32,4} | 4 token/权重读 ⇒ 带宽墙 |
///
/// 实测(3090 Ti,27B,1001 tok):dp4a 档明显更快(见设计 §18.6)。
pub const MMQ_TENSOR_CORES: bool = false;

/// 型 → (mmq_x = 每 CTA token 数, mmq_y = 每 CTA 权重行数, nwarps)
pub const fn mmq_tile(ty: GgmlTy) -> (usize, usize, usize) {
    if MMQ_TENSOR_CORES {
        return (4, 32, 4);
    }
    match ty {
        GgmlTy::Q8_0 => (128, 64, 4),
        GgmlTy::Q4K | GgmlTy::Q5K => (64, 128, 4),
        GgmlTy::Q6K => (64, 64, 4),
        _ => (64, 64, 4),
    }
}

/// 型 → MMQ 入口名(`None` = 未移植/未 vendoring)
pub const fn mmq_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(MMQ_Q8_0),
        GgmlTy::Q4K => Some(MMQ_Q4K),
        GgmlTy::Q5K => Some(MMQ_Q5K),
        GgmlTy::Q6K => Some(MMQ_Q6K),
        _ => None,
    }
}

/// **MMQ 发射几何**(唯一产地;与 `vendor/mmq.cu` 的 `arch_config` 同一契约):
/// `grid = (ceil(n / MMQ_Y), ceil(m / MMQ_X))`,`block = (32, MMQ_NW)`,`smem = 0`
/// (tile 全是 `__shared__` 静态数组)。
pub fn mmq_geom(ty: GgmlTy, m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let (x, y, nw) = mmq_tile(ty);
    let gx = n.div_ceil(y).max(1) as u32; // 权重行方向(grid.x)
    let gy = m.div_ceil(x).max(1) as u32; // token 方向(grid.y,按 x 分窗)
    ((gx, gy, 1), (32, nw as u32, 1))
}

// ---- **smem 复用臂**(W-2b;prefill 的算术杠杆)------------------------------
/// `owl_gguf_gemm_smem_q8_0`
pub const GEMM_SMEM_Q8_0: &str = "owl_gguf_gemm_smem_q8_0";
/// 同上(Q4_K)
pub const GEMM_SMEM_Q4K: &str = "owl_gguf_gemm_smem_q4k";
/// 同上(Q5_K)
pub const GEMM_SMEM_Q5K: &str = "owl_gguf_gemm_smem_q5k";
/// 同上(Q6_K)
pub const GEMM_SMEM_Q6K: &str = "owl_gguf_gemm_smem_q6k";
/// smem 臂的资产 id
pub const SMEM_SRC: &str = "cu/gguf/gguf_smem.cu";

/// 型 → **smem 复用臂**入口名(`None` = 未移植)
pub const fn smem_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(GEMM_SMEM_Q8_0),
        GgmlTy::Q4K => Some(GEMM_SMEM_Q4K),
        GgmlTy::Q5K => Some(GEMM_SMEM_Q5K),
        GgmlTy::Q6K => Some(GEMM_SMEM_Q6K),
        _ => None,
    }
}

/// smem 臂的几何常量(**与 `cu/gguf/gguf_smem.cu` 的 `namespace` 互锁**;
/// 单测 `smem_geom_matches_cu` 逐项比对)。
pub const SMEM_MT: usize = 64;
/// 每 CTA 权重行窗
pub const SMEM_NT: usize = 64;
/// 每次 k 块(= 一个 K-quant 超块)
pub const SMEM_KC: usize = 256;
/// smem 行 padding(halfs;`STRIDE = KC + PAD`)
pub const SMEM_PAD: usize = 2;
/// 每 CTA warp 数(512 线程:1 CTA/SM 也有 16 warp 在飞)
pub const SMEM_NW: usize = 16;

/// smem 字节数(`(MT + NT) × (KC + PAD) × 2B` = 66048 > 48KB ⇒ 走 opt-in 通道)
pub const fn smem_bytes() -> usize {
    (SMEM_MT + SMEM_NT) * (SMEM_KC + SMEM_PAD) * 2
}

/// **smem 臂发射几何**:`grid = (ceil(n/NT), ceil(m/MT))`,`block = (32, NW)`,
/// `smem = smem_bytes()`(核内 `extern __shared__`)。
pub fn smem_geom(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let gx = (n.div_ceil(SMEM_NT)).max(1) as u32;
    let gy = (m.div_ceil(SMEM_MT)).max(1) as u32;
    ((gx, gy, 1), (32, SMEM_NW as u32, 1))
}

/// **已移植的型**(加型 = `.cu` 加一行实例 + 本表加一项 + `ops/gguf.rs` 加一条声明)
pub const PORTED: &[GgmlTy] = &[
    GgmlTy::Q8_0,
    GgmlTy::Q4K,
    GgmlTy::Q5K,
    GgmlTy::Q6K,
    // IQ 族(2026-10-20;REQ-GGUF-04):块解量化 + vec_dot 均在 `gguf.cuh`,
    // 本仓补的是入口/行窗/查表三条腿(见 ops/gguf.rs 的逐型声明)
    GgmlTy::Iq4Nl,
    GgmlTy::Iq4Xs,
    GgmlTy::Iq3Xxs,
    GgmlTy::Iq3S,
    GgmlTy::Q2K,
    GgmlTy::Q3K,
    GgmlTy::Iq2Xxs,
    GgmlTy::Iq2Xs,
    GgmlTy::Iq2S,
    GgmlTy::Iq1S,
];

/// **已移植「行解量化」的型**(查表臂 = `token_embd` 用)。
///
/// ⚠️ 与 [`PORTED`](GEMM 臂)**刻意分开**:两臂的能力集不是一回事 ——
/// Q8_0 有 GEMM(点积)入口,但本仓快照的 `gguf.cuh` **没有**
/// `dequantize_block_q8_0`(只有 `q2_K`..`q6_K` 五个块解量化)⇒ 量化表若是
/// Q8_0,**响亮拒**(设计纪律:解析得了 ≠ 跑得了)。
pub const ROWS_PORTED: &[GgmlTy] = &[
    GgmlTy::Q4K,
    GgmlTy::Q5K,
    GgmlTy::Q6K,
    // IQ 族:块解量化自带(32 线程),行解量化与 K-quant 同一条路
    GgmlTy::Iq4Nl,
    GgmlTy::Iq4Xs,
    GgmlTy::Iq3Xxs,
    GgmlTy::Iq3S,
    GgmlTy::Q2K,
    GgmlTy::Q3K,
    GgmlTy::Iq2Xxs,
    GgmlTy::Iq2Xs,
    GgmlTy::Iq2S,
    GgmlTy::Iq1S,
];

/// 型 → GEMM 入口名(**唯一映射**;`None` = 本仓未移植 ⇒ 调用方**响亮拒**)
pub const fn entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(GEMM_Q8_0),
        GgmlTy::Q4K => Some(GEMM_Q4K),
        GgmlTy::Q5K => Some(GEMM_Q5K),
        GgmlTy::Q6K => Some(GEMM_Q6K),
        GgmlTy::Iq4Nl => Some(GEMM_IQ4NL),
        GgmlTy::Iq4Xs => Some(GEMM_IQ4XS),
        GgmlTy::Iq3Xxs => Some(GEMM_IQ3XXS),
        GgmlTy::Iq3S => Some(GEMM_IQ3S),
        GgmlTy::Q2K => Some(GEMM_Q2K),
        GgmlTy::Q3K => Some(GEMM_Q3K),
        GgmlTy::Iq2Xxs => Some(GEMM_Iq2Xxs),
        GgmlTy::Iq2Xs => Some(GEMM_Iq2Xs),
        GgmlTy::Iq2S => Some(GEMM_Iq2S),
        GgmlTy::Iq1S => Some(GEMM_Iq1S),
        _ => None,
    }
}

/// 型 → **复用臂**入口名(`None` = 未移植 ⇒ 调用方回退 MMVQ,不静默)
pub const fn tile_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q8_0 => Some(GEMM_TILE_Q8_0),
        GgmlTy::Q4K => Some(GEMM_TILE_Q4K),
        GgmlTy::Q5K => Some(GEMM_TILE_Q5K),
        GgmlTy::Q6K => Some(GEMM_TILE_Q6K),
        GgmlTy::Q2K => Some(GEMM_TILE_Q2K),
        GgmlTy::Q3K => Some(GEMM_TILE_Q3K),
        GgmlTy::Iq1S => Some(GEMM_TILE_IQ1S),
        GgmlTy::Iq2Xxs => Some(GEMM_TILE_IQ2XXS),
        GgmlTy::Iq2Xs => Some(GEMM_TILE_IQ2XS),
        GgmlTy::Iq2S => Some(GEMM_TILE_IQ2S),
        GgmlTy::Iq3Xxs => Some(GEMM_TILE_IQ3XXS),
        GgmlTy::Iq3S => Some(GEMM_TILE_IQ3S),
        GgmlTy::Iq4Nl => Some(GEMM_TILE_IQ4NL),
        GgmlTy::Iq4Xs => Some(GEMM_TILE_IQ4XS),
        _ => None,
    }
}

/// **复用臂发射几何**(唯一产地;`cu/gguf/gguf_tile.cu` 头注 = 同一契约):
/// `grid = (ceil(n / n_warps), ceil(m / TILE_MT))`,`block = (32, n_warps, 1)`
pub const fn gemm_tile_geom(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let mut gx = (n as u32).div_ceil(N_WARPS);
    if gx == 0 {
        gx = 1;
    }
    let mut gy = (m as u32).div_ceil(TILE_MT as u32);
    if gy == 0 {
        gy = 1;
    }
    ((gx, gy, 1), (32, N_WARPS, 1))
}

/// MMVQ 发射几何(唯一产地;`cu/gguf/gguf_gemm.cu` 头注 = 同一契约):/// `grid = (ceil(n / n_warps), m)`,`block = (32, n_warps, 1)`。
///
/// `n_warps` 选 4:每 CTA 4 行输出(lane 覆盖 k_block 的步进 = `vdr*32/qi`);
/// 行数多时 CTA 数足够,行数少(小 n)也不至于一个 CTA 干太多行。
pub const N_WARPS: u32 = 4;

/// 几何(picker 用;纯函数,零设备)
pub const fn gemm_geom(m: usize, n: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    // const 上下文里 `Ord::max` 不稳(2026-10-19 实测)⇒ 手写下界
    let mut gx = (n as u32).div_ceil(N_WARPS);
    if gx == 0 {
        gx = 1;
    }
    let mut gy = m as u32;
    if gy == 0 {
        gy = 1;
    }
    ((gx, gy, 1), (32, N_WARPS, 1))
}

/// 行解量化入口名(**唯一映射**;`None` = 本仓未移植 ⇒ 调用方**响亮拒**)
pub const fn rows_entry_for(ty: GgmlTy) -> Option<&'static str> {
    match ty {
        GgmlTy::Q4K => Some(ROWS_Q4K),
        GgmlTy::Q5K => Some(ROWS_Q5K),
        GgmlTy::Q6K => Some(ROWS_Q6K),
        GgmlTy::Iq4Nl => Some(ROWS_IQ4NL),
        GgmlTy::Iq4Xs => Some(ROWS_IQ4XS),
        GgmlTy::Iq3Xxs => Some(ROWS_IQ3XXS),
        GgmlTy::Iq3S => Some(ROWS_IQ3S),
        GgmlTy::Q2K => Some(ROWS_Q2K),
        GgmlTy::Q3K => Some(ROWS_Q3K),
        GgmlTy::Iq2Xxs => Some(ROWS_Iq2Xxs),
        GgmlTy::Iq2Xs => Some(ROWS_Iq2Xs),
        GgmlTy::Iq2S => Some(ROWS_Iq2S),
        GgmlTy::Iq1S => Some(ROWS_Iq1S),
        _ => None,
    }
}

/// 行解量化的 **CTA 线程数**(逐型精确值 —— **不是**上界)。
///
/// 为什么精确:`gguf.cuh` 的块解量化是**协作式**(`threadIdx.x` 直接参与分工:
/// Q4_K/Q5_K 用 `tid/8`、`tid%8` 覆盖 `64*il + 4*ir` 域 ⇒ 必须 32;
/// Q6_K 用 `ip = tid/32`(0/1)⇒ 必须 64)。多一线程 = 越界写。
pub const fn rows_threads(ty: GgmlTy) -> usize {
    match ty {
        GgmlTy::Q6K => 64,
        // **Q5_K 的块解量化是 64 线程协作**（`tid/16` × `tid%16`，一块 4×16=64 线程，
        // 每线程写 `y[64·il + 2·ir]`/`+1` 与 `+32`/`+33`）—— `gguf.cuh` 头注原文
        // "assume 64 threads"。按 32 线程发（2026-12-13 前的 `_ => 32`）⇒
        // **每块只写了前 128 个元素**，后半段是槽里的未初始化值：
        // 实测 embed 查表 rel 0.64、与表几乎零相关（整模从首 token 崩的直因）。
        GgmlTy::Q5K => 64,
        // Q2_K/Q3_K 的块解量化按 `tid/32`、`tid/4` 分工 ⇒ 需 64 线程
        GgmlTy::Q2K | GgmlTy::Q3K => 64,
        _ => 32,
    }
}

/// 行解量化几何(唯一产地;`cu/gguf/gguf_rows.cu` 头注 = 同一契约):
/// `grid = (tokens, k / qk)`,`block = (rows_threads(ty), 1, 1)`
///
/// 返 `None` = 形态/型不成立(未移植型 / `k` 不是超块整数倍)—— **响亮拒**
/// 的真相在调用方:本函数不 panic(声明面零失败路径),调用方按 `None` 报错。
// 结构性豁免(2026-11-02 clippy 清理):
//   clippy::type_complexity —— 类型面 = 派发/表项签名,别名会挡住可读性
#[allow(clippy::type_complexity)]
pub const fn rows_geom(
    ty: GgmlTy,
    tokens: usize,
    k: usize,
) -> Option<((u32, u32, u32), (u32, u32, u32))> {
    if rows_entry_for(ty).is_none() {
        return None;
    }
    let (be, _) = ty.block();
    if be == 0 || !k.is_multiple_of(be) {
        return None;
    }
    let mut gx = tokens as u32;
    if gx == 0 {
        gx = 1;
    }
    let gy = (k / be) as u32;
    Some(((gx, gy, 1), (rows_threads(ty) as u32, 1, 1)))
}

/// **q8_1 块字节数 = 36**(CUDA/MMVQ 布局):`half2 ds`(`d`/`s` 各一个 half)+ `qs[32]`。
///
/// 两个**同名不同物**必须分清(2026-10-19 位级门实测抓出的坑):
///
/// | 布局 | 定义处 | 每块字节 | 用途 |
/// |---|---|---|---|
/// | **本仓激活缓冲** | `cu/gguf/gguf.cuh`(`ggml-common.h` 同源) | **36** | quant_act 写 / gemm 读 |
/// | GGUF *张量型* `Q8_1` | `gguf-py::GGML_QUANT_SIZES` | 40 | 文件里的同名张量型(本仓未用) |
///
/// `.cuh` 自带静态断言 `sizeof(block_q8_1) == 2*sizeof(ggml_fp16_t) + QK8_0`
/// (= `2*2 + 32`);本常量与它由单测 `q8_1_block_bytes_matches_cu_struct` 互锁。
/// **声明成 40 = 多占 11% 且留下未写的脏尾**(任何按声明形状读尾部的消费者会拿到垃圾)。
pub const Q8_1_BLOCK_BYTES: usize = 2 * 2 + QK_32;

/// 行解量化的**超块元素数**(核内 `nb = k / qk`;与 `rows_geom` 同一事实)
pub const fn rows_qk(ty: GgmlTy) -> Option<usize> {
    match ty {
        GgmlTy::Q4K | GgmlTy::Q5K | GgmlTy::Q6K => Some(QK_K),
        _ => None,
    }
}

/// 激活量化几何:`grid = (ceil(k_padded / 32), rows)`,`block = (32, 1, 1)`
pub const fn quant_act_geom(rows: usize, k_padded: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let mut gx = (k_padded as u32).div_ceil(32);
    if gx == 0 {
        gx = 1;
    }
    let mut gy = rows as u32;
    if gy == 0 {
        gy = 1;
    }
    ((gx, gy, 1), (32, 1, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 编码 ↔ 词汇双射(表里不许有重码)
    #[test]
    fn codes_are_bijective() {
        for (i, t) in ALL.iter().enumerate() {
            assert_eq!(GgmlTy::from_code(t.code()), Some(*t), "{:?} 反查失败", t);
            assert_eq!(
                ALL.iter().filter(|x| x.code() == t.code()).count(),
                1,
                "重码 {:?}",
                t
            );
            assert!(
                ALL[..i].iter().all(|x| x.code() != t.code()),
                "编码乱序/重复 {:?}",
                t
            );
        }
        assert_eq!(GgmlTy::from_code(4), None, "已移除的 Q4_2 必须查不到");
        assert_eq!(GgmlTy::from_code(31), None, "已移除的 Q4_0_4_4 必须查不到");
        assert_eq!(GgmlTy::from_code(999), None);
    }

    /// **可跑性映射的唯一性**:`entry_for` 与 `PORTED` 必须互证
    ///(逐型有名字 ∧ 名字不重复;未移植型 = `None` ⇒ 调用方响亮拒)
    #[test]
    fn runnable_mapping_is_bijective() {
        for t in ALL {
            match self::entry_for(*t) {
                Some(n) => {
                    assert!(PORTED.contains(t), "{:?} 有入口名却不在 PORTED", t);
                    assert!(
                        PORTED
                            .iter()
                            .filter(|x| self::entry_for(**x) == Some(n))
                            .count()
                            == 1,
                        "入口名 `{n}` 被多型共用"
                    );
                }
                None => assert!(!PORTED.contains(t), "{:?} 在 PORTED 却无入口名", t),
            }
        }
        assert_eq!(
            PORTED.len(),
            PORTED.iter().filter(|t| entry_for(**t).is_some()).count()
        );
    }

    /// **能力表 ↔ driver 映射不许漂**(2026-10-20;IQ 落地时抓到的第二套规范).
    ///
    /// 旧行为:`driver::gguf::{gemm,dequant_rows,dequant_range}` 各自**另写一份
    /// match** —— `PORTED`/`ROWS_PORTED` 加了型,driver 仍 `panic!("未移植")`。
    /// 本门对三张能力表逐型跑一遍 picker(构造期即炸,不等到 GPU 发射)。
    #[test]
    fn driver_dispatch_covers_the_capability_tables() {
        for ty in PORTED {
            let _ = crate::driver::gguf::gemm(*ty, 1, 64);
        }
        for ty in ROWS_PORTED {
            let qk = ty.block().0;
            let _ = crate::driver::gguf::dequant_rows(*ty, 1, qk * 2);
        }
        for ty in ALL {
            if range_entry_for(*ty).is_some() {
                let _ = crate::driver::gguf::dequant_range(*ty, 1, 512);
            }
            // MMQ2 臂:J=64/128 两档都要能被 driver 选中
            for m in [64usize, 128] {
                if mmq2_entry_for(*ty, m).is_some() {
                    let _ = crate::driver::gguf::mmq2(*ty, m, 256);
                }
            }
        }
    }

    /// **块几何表 = gguf-py `GGML_QUANT_SIZES`**(逐条硬编码;改表必须改这里)。
    ///
    /// 抄录自 `llama.cpp/gguf-py/gguf/constants.py`(2026-10-19 本机树)。
    #[test]
    fn block_table_matches_gguf_py() {
        let want: &[(GgmlTy, usize, usize)] = &[
            (GgmlTy::F32, 1, 4),
            (GgmlTy::F16, 1, 2),
            (GgmlTy::Q4_0, 32, 18),
            (GgmlTy::Q4_1, 32, 20),
            (GgmlTy::Q5_0, 32, 22),
            (GgmlTy::Q5_1, 32, 24),
            (GgmlTy::Q8_0, 32, 34),
            (GgmlTy::Q8_1, 32, 40),
            (GgmlTy::Q2K, 256, 84),
            (GgmlTy::Q3K, 256, 110),
            (GgmlTy::Q4K, 256, 144),
            (GgmlTy::Q5K, 256, 176),
            (GgmlTy::Q6K, 256, 210),
            (GgmlTy::Q8K, 256, 292),
            (GgmlTy::Iq2Xxs, 256, 66),
            (GgmlTy::Iq2Xs, 256, 74),
            (GgmlTy::Iq3Xxs, 256, 98),
            (GgmlTy::Iq1S, 256, 50),
            (GgmlTy::Iq4Nl, 32, 18),
            (GgmlTy::Iq3S, 256, 110),
            (GgmlTy::Iq2S, 256, 82),
            (GgmlTy::Iq4Xs, 256, 136),
            (GgmlTy::I8, 1, 1),
            (GgmlTy::I16, 1, 2),
            (GgmlTy::I32, 1, 4),
            (GgmlTy::I64, 1, 8),
            (GgmlTy::F64, 1, 8),
            (GgmlTy::Iq1M, 256, 56),
            (GgmlTy::Bf16, 1, 2),
            (GgmlTy::Tq1_0, 256, 54),
            (GgmlTy::Tq2_0, 256, 66),
            (GgmlTy::Mxfp4, 32, 17),
            (GgmlTy::Nvfp4, 64, 36),
            (GgmlTy::Q1_0, 128, 18),
            (GgmlTy::Q2_0, 64, 18),
        ];
        for (t, be, bb) in want {
            assert_eq!(t.block(), (*be, *bb), "{} 块几何不符", t.name());
        }
        assert_eq!(want.len(), ALL.len(), "全表条数不等(有型未登记)");
    }

    /// 实存两靶位的型都在可跑集;F32/Q6_K 等原生与 K-quant 各归其位
    #[test]
    fn targets_are_covered() {
        for (n, t) in [
            ("Q4_K", GgmlTy::Q4K),
            ("Q8_0", GgmlTy::Q8_0),
            ("Q6_K", GgmlTy::Q6K),
            ("Q5_K", GgmlTy::Q5K),
        ] {
            assert!(entry_for(t).is_some(), "{n} 应在已移植集(PORTED)");
            assert!(range_entry_for(t).is_some(), "{n} 应有行窗解量化入口");
        }
        // IQ 族(2026-10-20;REQ-GGUF-04):三条腿全在(GEMM / 行解量化 / 行窗)
        for (n, t) in [
            ("IQ4_XS", GgmlTy::Iq4Xs),
            ("IQ4_NL", GgmlTy::Iq4Nl),
            ("IQ3_XXS", GgmlTy::Iq3Xxs),
            ("IQ3_S", GgmlTy::Iq3S),
        ] {
            assert!(entry_for(t).is_some(), "{n} 应在已移植集(PORTED)");
            assert!(rows_entry_for(t).is_some(), "{n} 应有行解量化入口");
            assert!(range_entry_for(t).is_some(), "{n} 应有行窗解量化入口");
        }
        assert!(GgmlTy::F32.native_dtype().is_some());
        assert!(GgmlTy::Q4K.native_dtype().is_none(), "量化型不得走元素路径");
        // 未移植者必须**无入口** ⇒ 可跑性响亮拒(设计 R3)。
        // ⚠️ 2026-10-21 修正:原清单拿 IQ1_S/IQ2_XXS/Q2_K 当"未移植",IQ 族落地
        // (REQ-GGUF-04)后它们**已移植** ⇒ 陈旧断言。现在判据 = **PORTED 表自洽**:
        // 有入口 ⇔ 在 PORTED(加型只改一处,不会再有第二份清单漂移)。
        for t in ALL {
            assert_eq!(
                entry_for(*t).is_some(),
                PORTED.contains(t),
                "{:?}: 入口在场 ⇔ 在 PORTED(单一事实源)",
                t
            );
        }
        // 长尾型(**确实**未移植)抽点:必须无入口
        for t in [
            GgmlTy::Tq1_0,
            GgmlTy::Mxfp4,
            GgmlTy::Nvfp4,
            GgmlTy::Q1_0,
            GgmlTy::Q2_0,
            GgmlTy::Iq1M,
        ] {
            assert!(entry_for(t).is_none(), "{:?} 不该有入口(未移植)", t);
        }
    }

    /// **行解量化臂**(查表)的能力集:逐型有名字、名字不重、几何对齐
    ///
    /// 两条判据(都是“错就静默错值/越界写”的雷):
    /// ① `rows_threads` 必须与块解量化的协作分工**精确对齐**;
    /// ② `rows_geom` 对未移植型 / `k` 非超块整数倍一律 `None`。
    #[test]
    fn rows_arm_mapping_and_geometry() {
        for t in ALL {
            match rows_entry_for(*t) {
                Some(n) => {
                    assert!(
                        ROWS_PORTED.contains(t),
                        "{:?} 有行入口却不在 ROWS_PORTED",
                        t
                    );
                    assert!(
                        ROWS_PORTED
                            .iter()
                            .filter(|x| rows_entry_for(**x) == Some(n))
                            .count()
                            == 1,
                        "行入口名 `{n}` 被多型共用"
                    );
                }
                None => assert!(
                    !ROWS_PORTED.contains(t),
                    "{:?} 在 ROWS_PORTED 却无入口名",
                    t
                ),
            }
        }
        // ① 线程数(协作式分工的硬约束)
        assert_eq!(
            rows_threads(GgmlTy::Q4K),
            32,
            "Q4_K: tid/8 与 tid%8 覆盖 256 元素需 32 线程"
        );
        assert_eq!(rows_threads(GgmlTy::Q5K), 32);
        assert_eq!(
            rows_threads(GgmlTy::Q6K),
            64,
            "Q6_K: ip = tid/32 需 64 线程"
        );
        // ② 几何(4B token_embd = Q6_K: k=2560 ⇒ 10 块)
        let (g, b) = rows_geom(GgmlTy::Q6K, 5, 2560).expect("Q6_K 行几何");
        assert_eq!((g, b), ((5, 10, 1), (64, 1, 1)));
        assert!(
            rows_geom(GgmlTy::Q8_0, 5, 2560).is_none(),
            "Q8_0 无块解量化函数 ⇒ 行臂拒"
        );
        assert!(
            rows_geom(GgmlTy::Q6K, 5, 2500).is_none(),
            "k 非超块整数倍 ⇒ 拒"
        );
        assert_eq!(rows_qk(GgmlTy::Q4K), Some(QK_K));
        assert_eq!(rows_qk(GgmlTy::Q8_0), None);
    }

    /// **q8_1 激活块字节数**与 `.cuh` 的静态断言互锁(同名不同物的粒度钉子)
    #[test]
    fn q8_1_block_bytes_matches_cu_struct() {
        // 推导:`half2 ds`(d,s 各 half = 2+2)+ `qs[QK8_1]`(32)
        assert_eq!(
            Q8_1_BLOCK_BYTES,
            2 * 2 + QK_32,
            "q8_1 激活块 = half2 + qs[32]"
        );
        let t = crate::cu_sig::cu_text("cu/gguf/gguf.cuh");
        assert!(
            t.contains("sizeof(block_q8_1) == 2*sizeof(ggml_fp16_t) + QK8_0"),
            "`gguf.cuh` 的 block_q8_1 静态断言行变了 —— 同步 Q8_1_BLOCK_BYTES"
        );
        // 同名不同物:GGUF **张量型** Q8_1 仍是 40 B/块(gguf-py 表;本仓激活缓冲不用它)
        assert_eq!(
            GgmlTy::Q8_1.block(),
            (QK_32, 40),
            "文件格式的 Q8_1 是另一个布局"
        );
    }

    /// 跨架构关键常量(QK_K 固定 256;块几何自洽:`block.1 * 8 >= block.0`(≥1bit/元素))
    #[test]
    fn geometry_is_sane() {
        assert_eq!(QK_K, 256);
        for t in ALL {
            let (be, bb) = t.block();
            assert!(be > 0 && bb > 0, "{:?} 零几何", t);
            assert!(bb * 8 >= be, "{:?} 每元素 <1 bit({be} 元素 / {bb} 字节)", t);
            // 字节数必须能被元素数整除后的位宽整除域成立(fp16 尺度对齐)
            assert!(bb >= be / 8, "{:?} 块字节数低于下界", t);
        }
    }
    /// J=256 原型（2026-11-30）：入口/几何/smem 必须同源；Q4K/Q5K 因 stack 过深不启用。
    #[test]
    fn mmq2_j256_geometry_and_entry() {
        assert_eq!(mmq2_j_for(GgmlTy::Iq4Xs, 2048), 256);
        assert_eq!(mmq2_j_for(GgmlTy::Iq4Xs, 2112), 128);
        assert_eq!(mmq2_entry_for(GgmlTy::Iq4Xs, 2048), Some(MMQ2_IQ4XS_J256));
        assert_eq!(mmq2_entry_for(GgmlTy::Iq3S, 2048), Some(MMQ2_IQ3S_J256));
        assert_eq!(mmq2_entry_for(GgmlTy::Q4K, 2048), Some(MMQ2_Q4K_J128));
        assert_eq!(mmq2_j_for(GgmlTy::Q4K, 2048), 128);
        assert_eq!(mmq2_smem_for(GgmlTy::Iq4Xs, 256), 76800);
        let ((gx, gy, gz), (bx, by, bz), _) = mmq2_geom(2048, 5120, 256);
        assert_eq!((gy, gz), (1, 1));
        assert_eq!((bx, by, bz), (32, 8, 1));
        assert_eq!(gx, (5120 / 128) * (2048 / 256));
    }

    /// 多矩阵发的**表语义**（2026-12-13 定谳；这三行错了三次才对齐）：
    /// `bounds` 是 **n_mats+1 个边界**（不是成对），`ids` 把第 z 张的 m 行映射到
    /// arena 的 `[z*m, (z+1)*m)`；几何 `(nty,1,n_mats)`。
    #[test]
    fn mmq2_mm_tables_layout() {
        for &(nm, m) in &[(2usize, 4usize), (4, 4), (8, 4), (3, 1), (4, 8)] {
            let (ids, bounds) = mmq2_mm_tables(nm, m);
            assert_eq!(bounds.len(), nm + 1, "bounds 必须是 n_mats+1 个边界");
            assert_eq!(bounds[0], 0);
            assert_eq!(bounds[nm] as usize, nm * m);
            for z in 0..nm {
                assert_eq!(bounds[z] as usize, z * m);
                for j in 0..m {
                    assert_eq!(ids[z * m + j] as usize, z * m + j, "arena 段内行号必须连续");
                }
            }
            assert_eq!(ids.len(), nm * m);
            // 几何：tile 数按 n/ I，z 轴 = 矩阵数
            let ((gx, gy, gz), (bx, _, _)) = mmq2_mm_geom(512, m, nm);
            assert_eq!(
                (gx, gy, gz),
                (512u32.div_ceil(mmq2_i(m) as u32), 1, nm as u32)
            );
            assert_eq!(bx, 32);
        }
    }

    /// **组批几何/准入**（2026-12-13 W24）：入口集 × I 同源 × 段行数。
    ///
    /// 这三行是接线最容易漂的地方：`grid.x` 用 `mmq2_i(m)`（不是写死 64）、
    /// z 轴 = N（核靠 `fast_div_modulo(z, N)` 取 zt）、arena 行数 = N·m。
    #[test]
    fn mmq2_grp_geometry_and_entry() {
        for &(ty, n_mats, want) in &[
            (GgmlTy::Q8_0, 2usize, "owl_mmq2_grp2_q8_0_j8"),
            (GgmlTy::Q5K, 2, "owl_mmq2_grp2_q5k_j8"),
            (GgmlTy::Q6K, 2, "owl_mmq2_grp2_q6k_j8"),
            (GgmlTy::Q8_0, 4, "owl_mmq2_grp4_q8_0_j8"),
        ] {
            assert_eq!(mmq2_grp_entry_for(ty, n_mats), Some(want));
        }
        // 未实例化 = None（不是静默挑一个）
        assert_eq!(mmq2_grp_entry_for(GgmlTy::Q4K, 2), None);
        assert_eq!(mmq2_grp_entry_for(GgmlTy::Q8_0, 3), None);
        assert_eq!(mmq2_grp_entry_for(GgmlTy::Q8_0, 8), None);

        // 几何：gx 跟着 mmq2_i(m) 走（m≤8 ⇒ I=64），z = N，block = (32, 2·I/32)
        for m in [1usize, 4, 8] {
            let ((gx, gy, gz), (bx, by, bz)) = mmq2_grp_geom(512, m, 2);
            assert_eq!((gx, gy, gz), (512 / mmq2_i(m) as u32, 1, 2));
            assert_eq!((bx, by, bz), (32, (mmq2_threads(m) / 32) as u32, 1));
        }
        // 准入：组内 m ≤ J(8)、n % I == 0、k % 128 == 0、N ∈ {2,4}
        assert!(mmq2_grp_ok(GgmlTy::Q8_0, 4, 512, 2048, 2));
        assert!(
            !mmq2_grp_ok(GgmlTy::Q8_0, 9, 512, 2048, 2),
            "m > J 会漏算（grid.y = 1）"
        );
        assert!(!mmq2_grp_ok(GgmlTy::Q8_0, 4, 520, 2048, 2), "n 必须整除 I");
        assert!(
            !mmq2_grp_ok(GgmlTy::Q8_0, 4, 512, 1600, 2),
            "k 必须整除 128"
        );
        assert!(!mmq2_grp_ok(GgmlTy::Q4K, 4, 512, 2048, 2));
        assert_eq!(mmq2_grp_rows(4, 2), 8);
        assert_eq!(mmq2_grp_rows(4, 4), 16);
    }

    /// Q8_0 J=8 双组 split-K 准入门（n≤4096 才赚；k 必须 512 倍数；m≤8）。
    #[test]
    fn mmq2_q8_0_dual_gate() {
        assert!(mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 4, 2048, 4096));
        assert!(mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 4, 2048, 512));
        assert!(mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 4, 4096, 2048));
        assert!(!mmq2_q8_0_dual_ok(GgmlTy::Q5K, 4, 2048, 4096));
        assert!(!mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 9, 2048, 4096));
        assert!(!mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 4, 8192, 2048));
        assert!(!mmq2_q8_0_dual_ok(GgmlTy::Q8_0, 4, 2048, 768));
        assert!(mmq2_q5k_pair_ok(GgmlTy::Q5K, 4, 8192, 4096, 2048));
        assert!(!mmq2_q5k_pair_ok(GgmlTy::Q5K, 9, 8192, 4096, 2048));
        assert!(!mmq2_q5k_pair_ok(GgmlTy::Q8_0, 4, 8192, 4096, 2048));
        assert!(!mmq2_q5k_pair_ok(GgmlTy::Q5K, 4, 8192, 4100, 2048));
        assert!(!mmq2_q5k_pair_ok(GgmlTy::Q5K, 4, 8192, 4096, 300));
    }

    /// J=8 小 m 档（2026-11-30 复位）：J/I/线程/入口/几何必须同源。
    #[test]
    fn mmq2_tiny_j8_geometry_and_entry() {
        assert_eq!(mmq2_j(4), MMQ2_TINY_J);
        assert_eq!(mmq2_j(8), MMQ2_TINY_J);
        assert_eq!(mmq2_j(9), MMQ2_SMALL_J);
        assert_eq!(mmq2_i(8), MMQ2_SMALL_I);
        assert_eq!(mmq2_threads(8), 128);
        assert_eq!(mmq2_entry_for(GgmlTy::Iq3S, 8), Some(MMQ2_IQ3S_J8));
        assert_eq!(mmq2_entry_for(GgmlTy::Iq3S, 9), Some(MMQ2_IQ3S_J16));
        let ((gx, gy, gz), (bx, by, bz), smem) = mmq2_geom(8, 128, 8);
        assert_eq!((gy, gz), (1, 1));
        assert_eq!((bx, by, bz), (32, 4, 1));
        assert_eq!(gx, 2, "n=128 / I=64 ⇒ 2 个 y tile");
        assert!(smem > 0);
    }
}
